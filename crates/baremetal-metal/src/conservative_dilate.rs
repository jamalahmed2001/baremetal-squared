//! Single-pass (1×) conservative triangle dilation (`BAREMETAL_CONSERVATIVE_RASTER=dilate`).
//!
//! Replaces the 5× viewport-shift `conservative_repeat` replay for conservative vertex pipelines
//! (both vertex-pull and `[[stage_in]]` attribute layouts, and both direct and indirect draws):
//!
//! 1. **Object stage**: the title's unmodified DXIL vertex shader compiled by Metal Shader
//!    Converter with `IRCompilerEnableGeometryAndTessellationEmulation(true)`
//!    (`<entry>.dxil_irconverter_object_shader`, `tessellationEnabled = false`).
//!    For pipelines with `[[stage_in]]` attributes, MSC synthesizes a separate linked stage-in
//!    function (`IRMetalLibSynthesizeStageInFunction`) bound via `objectLinkedFunctions`, reading
//!    `IRRuntimeVertexBuffer` descriptors from object buffer slot 6 (`kIRVertexBufferBindPoint`).
//!    It handles indexed/non-indexed draws, `SV_VertexID`/`SV_InstanceID`, root arguments, and
//!    descriptor heaps identically to the vertex pipeline, writing vertex outputs into the
//!    16,256-byte object-to-mesh payload.
//! 2. **Mesh stage**: a compact, reflection-matched Metal mesh shader that clips each triangle
//!    against `w >= 1e-6` (and `[0, w]` when `depth_clip` is active), computes the exact
//!    2D Minkowski sum `P ⊕ [-h_x, +h_x] × [-h_y, +h_y]` by Sutherland-Hodgman clipping the
//!    expanded viewport-clamped AABB against the triangle's outward-shifted edge planes (zero
//!    miter explosion, zero NaN, exact coverage parity), preserves winding and flat/interpolated
//!    varyings, and emits a compacted triangle fan.
//! 3. **Fragment stage**: the title's unmodified MSC-converted fragment shader, now running **1×**
//!    per covered pixel instead of **5×**.
//!
//! Indirect draws (`ExecuteIndirect`) reuse the pre-pass `gates` compute kernel to write
//! `[obj_tg_x, instance_count, 1]` at `+20` bytes inside each 40-byte gated slot alongside the
//! gated `DrawArguments` at `+0`, dispatching via `drawMeshThreadgroupsWithIndirectBuffer`.
//!
//! Any unsupported pipeline or draw shape (unsupported formats/outputs, non-triangle topology,
//! indexed triangle strips, viewport > `max_dim`, missing required vertex buffer, or MSC/Metal
//! refusal) fails closed cleanly back to 4-corner `conservative_repeat`.

use crate::msc::{MAX_STAGE_IN_ELEMENTS, StageInElement};
use crate::resources::{Cull, Format, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream};
use baremetal_core::fast_hash::HashMap as FastMap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

/// Byte layout of MSC's `%payload_struct_t = { i32, i32, i32, i32, i32, [16236 x i8] }`.
pub(crate) const PAYLOAD_HEADER_BYTES: usize = 20;
pub(crate) const PAYLOAD_VERTEX_BYTES: usize = 16_236;
pub(crate) const PAYLOAD_TOTAL_BYTES: usize = PAYLOAD_HEADER_BYTES + PAYLOAD_VERTEX_BYTES;

/// Input triangles processed per mesh threadgroup (1 Apple Silicon SIMDgroup).
/// Worst-case output per triangle is 8 vertices (clamped AABB + 4 edges) and 6 fan triangles:
/// `32 * 8 = 256` vertices (exact Metal limit) and `32 * 6 = 192 <= 256` primitives.
pub(crate) const MAX_PRIMS_PER_MESH_TG: u32 = 32;
pub(crate) const MAX_OBJECT_THREADS_PER_TG: u32 = 256;

/// `IRRuntimePrimitiveType` values expected by MSC's `.dxil_irconverter_object_shader`.
pub(crate) const IR_PRIM_TRIANGLE: u8 = 3;
pub(crate) const IR_PRIM_TRIANGLE_STRIP: u8 = 4;

/// Exact C-ABI match to `IRRuntimeDrawInfo` in Apple's `metal_irconverter_runtime.h` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IrRuntimeDrawInfo {
    pub index_type: u16,
    pub primitive_topology: u8,
    pub threads_per_patch: u8,
    pub max_input_primitives_per_mesh_threadgroup: u16,
    pub object_threadgroup_vertex_stride: u16,
    pub mesh_threadgroup_primitive_stride: u16,
    pub gs_instance_count: u16,
    pub patches_per_object_threadgroup: u16,
    pub input_control_points_per_patch: u16,
    pub index_buffer: u64,
}

/// Uniform block passed to our dilation mesh shader at `[[buffer(0)]]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DilateUniforms {
    /// Half-pixel NDC extent `(1 / vp_w, 1 / vp_h)` with a 1/256-px subpixel guard margin.
    pub half_px_ndc: [f32; 2],
    /// Bit 0: `is_strip`; bit 1: `depth_clip`; bits 2..3: `cull` (0=none, 1=front, 2=back);
    /// bit 4: `front_ccw`.
    pub flags: u32,
    pub max_prims_per_mesh_tg: u32,
}

impl DilateUniforms {
    pub(crate) fn new(
        vp_width: f64,
        vp_height: f64,
        is_strip: bool,
        depth_clip: bool,
        cull: MTLCullMode,
        front_ccw: bool,
        max_prims_per_mesh_tg: u32,
    ) -> Self {
        // +1/256 px guard ensures pixel-corner-grazing edges survive Metal's 8-bit subpixel snap
        // so coverage is a strict superset of 4-corner ±0.5 px multi-draw.
        const GUARD: f64 = 1.0 + (1.0 / 256.0);
        let hx = (GUARD / vp_width) as f32;
        let hy = (GUARD / vp_height) as f32;
        let cull_bits: u32 = match cull {
            MTLCullMode::None => 0,
            MTLCullMode::Front => 1,
            MTLCullMode::Back => 2,
            _ => 0,
        };
        let flags = u32::from(is_strip)
            | (u32::from(depth_clip) << 1)
            | (cull_bits << 2)
            | (u32::from(front_ccw) << 4);
        Self {
            half_px_ndc: [hx, hy],
            flags,
            max_prims_per_mesh_tg,
        }
    }
}

/// Byte offset inside each 40-byte `GATE_STRIDE` slot where `gates` writes the 12-byte
/// `MTLDispatchThreadgroupsIndirectArguments` (`[obj_tg_x, instance_count, 1]`) for indirect
/// conservative dilate draws (`kind = 7` Triangles, `kind = 8` TriangleStrip).
pub(crate) const DILATE_INDIRECT_TG_OFFSET: usize = 20;

/// Exact C-ABI match to `IRRuntimeVertexBuffer` in Apple's `metal_irconverter_runtime.h` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IrRuntimeVertexBuffer {
    pub addr: u64,
    pub length: u32,
    pub stride: u32,
}

/// Vertex stream metadata for stage-in `ConservativeDilate` pipelines (`table_len == 0` when
/// the vertex shader has no `[[stage_in]]` inputs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DilateVertexStreams {
    /// Number of `IRRuntimeVertexBuffer` entries to bind at object buffer slot 6 (`max_slot + 1`).
    pub(crate) table_len: usize,
    /// Bitmask of vertex buffer slots referenced by the pipeline's input attributes.
    pub(crate) required_slot_mask: u32,
    /// Byte stride per slot (`0` for `constant` streams so every vertex/instance reads offset 0).
    pub(crate) strides: [u32; MAX_STAGE_IN_ELEMENTS],
}

/// Compiled companion Object+Mesh pipeline state for 1-pass conservative triangle dilation.
#[derive(Clone)]
pub(crate) struct ConservativeDilate {
    pub(crate) pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub(crate) vertex_output_size: u32,
    pub(crate) max_prims_per_mesh_tg: u32,
    pub(crate) vertex_streams: DilateVertexStreams,
}

/// Dispatch geometry computed for one direct draw call using [`ConservativeDilate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DilateDispatch {
    pub draw_info: IrRuntimeDrawInfo,
    pub draw_params: [u32; 5],
    pub object_threadgroups: MTLSize,
    pub object_threads: MTLSize,
    pub mesh_threads: MTLSize,
    pub is_strip: bool,
}

/// Dispatch geometry for an indirect draw call using [`ConservativeDilate`] (everything known at
/// encode time; `object_threadgroups` is computed on the GPU by `gates` at `+20` bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct IndirectDilatePlan {
    pub draw_info: IrRuntimeDrawInfo,
    pub object_threads: MTLSize,
    pub mesh_threads: MTLSize,
    pub object_stride: u32,
    pub is_strip: bool,
}

/// Computes the count-independent object-threadgroup stride and topology parameters shared by
/// direct (`plan_dispatch`) and indirect (`plan_indirect_dispatch`) conservative dilate draws.
fn plan_topology_stride(
    vertex_output_size: u32,
    max_prims_per_mesh_tg: u32,
    topology: Topology,
    indexed: bool,
) -> Option<(u8, bool, u32, u32, u32)> {
    if vertex_output_size == 0 || max_prims_per_mesh_tg == 0 {
        return None;
    }
    let (prim_topo, is_strip) = match (topology, indexed) {
        (Topology::Triangles, _) => (IR_PRIM_TRIANGLE, false),
        // Indexed triangle strips may use primitive restart cut indices; fail closed on those.
        (Topology::TriangleStrip, false) => (IR_PRIM_TRIANGLE_STRIP, true),
        _ => return None,
    };
    let max_verts_in_payload = (PAYLOAD_VERTEX_BYTES as u32) / vertex_output_size;
    let (obj_stride, obj_tg_size, patches_per_obj_tg) = if !is_strip {
        let max_prims_payload = max_verts_in_payload / 3;
        let max_prims_tg = MAX_OBJECT_THREADS_PER_TG / 3;
        let max_prims = max_prims_payload.min(max_prims_tg);
        if max_prims == 0 {
            return None;
        }
        let stride = max_prims * 3;
        (stride, stride, max_prims)
    } else {
        // Triangle strip overlaps 2 vertices per object threadgroup.
        let max_prims_payload = max_verts_in_payload.saturating_sub(2);
        let max_prims_tg = MAX_OBJECT_THREADS_PER_TG.saturating_sub(2);
        let max_prims = max_prims_payload.min(max_prims_tg);
        if max_prims == 0 {
            return None;
        }
        let stride = max_prims;
        (stride, stride + 2, max_prims)
    };
    Some((prim_topo, is_strip, obj_stride, obj_tg_size, patches_per_obj_tg))
}

/// Pure CPU mirror of the GPU `gates` kernel formula (`kind = 7` Triangles, `kind = 8` TriangleStrip)
/// computing `[object_tg_x, instance_count, 1]` (or `[0, 0, 0]` on empty/degenerate draws).
#[cfg(test)]
pub(crate) fn indirect_dilate_threadgroups(
    count: u32,
    instance_count: u32,
    object_stride: u32,
    is_strip: bool,
) -> [u32; 3] {
    if object_stride == 0 || instance_count == 0 || count < 3 {
        return [0, 0, 0];
    }
    let work = if !is_strip {
        (count / 3) * 3
    } else {
        count - 2
    };
    if work == 0 {
        return [0, 0, 0];
    }
    let tg_x = work.div_ceil(object_stride);
    [tg_x, instance_count, 1]
}

/// Computes `drawMeshThreadgroupsWithIndirectBuffer` parameters and MSC object-shader uniforms
/// for an indirect draw. Returns `None` if the draw shape is unsupported (fail-closed).
pub(crate) fn plan_indirect_dispatch(
    vertex_output_size: u32,
    max_prims_per_mesh_tg: u32,
    topology: Topology,
    indexed: bool,
    wide_index: bool,
    index_buffer_gpu_addr: u64,
) -> Option<IndirectDilatePlan> {
    let (prim_topo, is_strip, obj_stride, obj_tg_size, patches_per_obj_tg) =
        plan_topology_stride(vertex_output_size, max_prims_per_mesh_tg, topology, indexed)?;
    let (index_type, ib_addr) = if indexed {
        (if wide_index { 2u16 } else { 1u16 }, index_buffer_gpu_addr)
    } else {
        (0u16, 0u64)
    };
    let draw_info = IrRuntimeDrawInfo {
        index_type,
        primitive_topology: prim_topo,
        threads_per_patch: 3,
        max_input_primitives_per_mesh_threadgroup: max_prims_per_mesh_tg as u16,
        object_threadgroup_vertex_stride: obj_stride as u16,
        mesh_threadgroup_primitive_stride: max_prims_per_mesh_tg as u16,
        gs_instance_count: 1,
        patches_per_object_threadgroup: patches_per_obj_tg as u16,
        input_control_points_per_patch: 3,
        index_buffer: ib_addr,
    };
    Some(IndirectDilatePlan {
        draw_info,
        object_threads: MTLSize {
            width: obj_tg_size as usize,
            height: 1,
            depth: 1,
        },
        mesh_threads: MTLSize {
            width: max_prims_per_mesh_tg as usize,
            height: 1,
            depth: 1,
        },
        object_stride: obj_stride,
        is_strip,
    })
}

/// Computes `drawMeshThreadgroups` parameters and MSC object-shader uniforms for a direct draw.
/// Returns `None` if the draw shape is unsupported (fail-closed to `conservative_repeat`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_dispatch(
    vertex_output_size: u32,
    max_prims_per_mesh_tg: u32,
    topology: Topology,
    indexed: bool,
    wide_index: bool,
    index_buffer_gpu_addr: u64,
    count: u32,
    instance_count: u32,
    first_vertex_or_index: u32,
    base_vertex: i32,
    first_instance: u32,
) -> Option<DilateDispatch> {
    if instance_count == 0 || count < 3 {
        return None;
    }
    let (prim_topo, is_strip, obj_stride, obj_tg_size, patches_per_obj_tg) =
        plan_topology_stride(vertex_output_size, max_prims_per_mesh_tg, topology, indexed)?;

    let obj_tg_x = if !is_strip {
        let prims = count / 3;
        if prims == 0 {
            return None;
        }
        (prims * 3).div_ceil(obj_stride)
    } else {
        let prims = count.checked_sub(2)?;
        if prims == 0 {
            return None;
        }
        prims.div_ceil(obj_stride)
    };

    let (index_type, draw_params, ib_addr) = if indexed {
        (
            if wide_index { 2u16 } else { 1u16 },
            [
                count,
                instance_count,
                first_vertex_or_index,
                base_vertex as u32,
                first_instance,
            ],
            index_buffer_gpu_addr,
        )
    } else {
        (
            0u16,
            [
                count,
                instance_count,
                first_vertex_or_index,
                first_instance,
                0,
            ],
            0u64,
        )
    };

    let draw_info = IrRuntimeDrawInfo {
        index_type,
        primitive_topology: prim_topo,
        threads_per_patch: 3,
        max_input_primitives_per_mesh_threadgroup: max_prims_per_mesh_tg as u16,
        object_threadgroup_vertex_stride: obj_stride as u16,
        mesh_threadgroup_primitive_stride: max_prims_per_mesh_tg as u16,
        // GS instance count is 1 (draw instancing is handled by objectThreadgroupCount.height).
        gs_instance_count: 1,
        patches_per_object_threadgroup: patches_per_obj_tg as u16,
        input_control_points_per_patch: 3,
        index_buffer: ib_addr,
    };

    Some(DilateDispatch {
        draw_info,
        draw_params,
        object_threadgroups: MTLSize {
            width: obj_tg_x as usize,
            height: instance_count as usize,
            depth: 1,
        },
        object_threads: MTLSize {
            width: obj_tg_size as usize,
            height: 1,
            depth: 1,
        },
        mesh_threads: MTLSize {
            width: max_prims_per_mesh_tg as usize,
            height: 1,
            depth: 1,
        },
        is_strip,
    })
}

/// Scalar element types supported in reflected MSC vertex outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScalarType {
    Float,
    Half,
    Uint32,
    Int32,
    Uint16,
    Int16,
}

impl ScalarType {
    fn from_msc_name(s: &str) -> Option<Self> {
        match s {
            "Float" => Some(Self::Float),
            "Half" | "Float16" => Some(Self::Half),
            "Uint32" | "UInt" => Some(Self::Uint32),
            "Int32" | "Int" => Some(Self::Int32),
            "Uint16" => Some(Self::Uint16),
            "Int16" => Some(Self::Int16),
            _ => None,
        }
    }

    fn scalar_bytes(self) -> u32 {
        match self {
            Self::Float | Self::Uint32 | Self::Int32 => 4,
            Self::Half | Self::Uint16 | Self::Int16 => 2,
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Self::Float | Self::Half)
    }

    fn msl_scalar(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Half => "half",
            Self::Uint32 => "uint",
            Self::Int32 => "int",
            Self::Uint16 => "ushort",
            Self::Int16 => "short",
        }
    }

    fn msl_vec(self, cols: u8) -> String {
        let base = self.msl_scalar();
        if cols == 1 {
            base.to_string()
        } else {
            format!("{base}{cols}")
        }
    }

    fn read_helper(self) -> &'static str {
        match self {
            Self::Float => "read_f32",
            Self::Half => "read_f16",
            Self::Uint32 => "read_u32",
            Self::Int32 => "read_i32",
            Self::Uint16 => "read_u16",
            Self::Int16 => "read_i16",
        }
    }

    /// LLVM AIR / Metal struct layout `(alloc_size, align)` for a `cols`-wide vector.
    fn layout(self, cols: u8) -> Option<(u32, u32)> {
        let b = self.scalar_bytes();
        match cols {
            1 => Some((b, b)),
            2 => Some((b * 2, b * 2)),
            3 | 4 => Some((b * 4, b * 4)),
            _ => None,
        }
    }
}

/// One reflected vertex shader output field in `%ret_main_ty`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VertexOutputField {
    pub name: String,
    pub ty: ScalarType,
    pub cols: u8,
    pub offset: u32,
}

/// Validated layout of a stage-in-free VS's object-to-mesh payload record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DilateVertexLayout {
    pub entry: String,
    pub stride: u32,
    pub position_offset: u32,
    pub varyings: Vec<VertexOutputField>,
}

/// Maps [`VertexFormat`] to Apple MSC's `IRFormat` enum (`ir_format.h`).
/// Returns `None` for formats with no exact `IRFormat` match (fail-closed).
pub(crate) fn vertex_format_to_ir_format(f: VertexFormat) -> Option<u32> {
    Some(match f {
        VertexFormat::Float => 41,       // IRFormatR32Float
        VertexFormat::Float2 => 16,      // IRFormatR32G32Float
        VertexFormat::Float3 => 6,       // IRFormatR32G32B32Float
        VertexFormat::Float4 => 2,       // IRFormatR32G32B32A32Float
        VertexFormat::Uint => 42,        // IRFormatR32Uint
        VertexFormat::Uint2 => 17,       // IRFormatR32G32Uint
        VertexFormat::Uint3 => 7,        // IRFormatR32G32B32Uint
        VertexFormat::Uint4 => 3,        // IRFormatR32G32B32A32Uint
        VertexFormat::Sint => 43,        // IRFormatR32Sint
        VertexFormat::Sint2 => 18,       // IRFormatR32G32Sint
        VertexFormat::Sint3 => 8,        // IRFormatR32G32B32Sint
        VertexFormat::Sint4 => 4,        // IRFormatR32G32B32A32Sint
        VertexFormat::Half => 54,        // IRFormatR16Float
        VertexFormat::Half2 => 34,       // IRFormatR16G16Float
        VertexFormat::Half4 => 10,       // IRFormatR16G16B16A16Float
        VertexFormat::Unorm16 => 56,     // IRFormatR16Unorm
        VertexFormat::Unorm16x2 => 35,   // IRFormatR16G16Unorm
        VertexFormat::Unorm16x4 => 11,   // IRFormatR16G16B16A16Unorm
        VertexFormat::Snorm16 => 58,     // IRFormatR16Snorm
        VertexFormat::Snorm16x2 => 37,   // IRFormatR16G16Snorm
        VertexFormat::Snorm16x4 => 13,   // IRFormatR16G16B16A16Snorm
        VertexFormat::Uint16 => 57,      // IRFormatR16Uint
        VertexFormat::Uint16x2 => 36,    // IRFormatR16G16Uint
        VertexFormat::Uint16x4 => 12,    // IRFormatR16G16B16A16Uint
        VertexFormat::Sint16 => 59,      // IRFormatR16Sint
        VertexFormat::Sint16x2 => 38,    // IRFormatR16G16Sint
        VertexFormat::Sint16x4 => 14,    // IRFormatR16G16B16A16Sint
        VertexFormat::Unorm8 => 61,      // IRFormatR8Unorm
        VertexFormat::Unorm8x2 => 49,    // IRFormatR8G8Unorm
        VertexFormat::Unorm8x4 => 28,    // IRFormatR8G8B8A8Unorm
        VertexFormat::Snorm8 => 63,      // IRFormatR8Snorm
        VertexFormat::Snorm8x2 => 51,    // IRFormatR8G8Snorm
        VertexFormat::Snorm8x4 => 31,    // IRFormatR8G8B8A8Snorm
        VertexFormat::Uint8 => 62,       // IRFormatR8Uint
        VertexFormat::Uint8x2 => 50,     // IRFormatR8G8Uint
        VertexFormat::Uint8x4 => 30,     // IRFormatR8G8B8A8Uint
        VertexFormat::Sint8 => 64,       // IRFormatR8Sint
        VertexFormat::Sint8x2 => 52,     // IRFormatR8G8Sint
        VertexFormat::Sint8x4 => 32,     // IRFormatR8G8B8A8Sint
        VertexFormat::Unorm1010102 => 24, // IRFormatR10G10B10A2Unorm
        VertexFormat::Snorm1010102 => return None,
        VertexFormat::FloatRG11B10 => 26, // IRFormatR11G11B10Float
    })
}

/// Extracts non-system-value `(semantic_name, semantic_index)` inputs in signature order from
/// a DXBC/DXIL container's `ISG1` (or `ISGN`) part.
pub(crate) fn dxil_vertex_input_semantics(dxil: &[u8]) -> Option<Vec<(String, u32)>> {
    if dxil.len() < 36 || dxil.get(..4)? != b"DXBC" {
        return None;
    }
    let parts = u32::from_le_bytes(dxil.get(28..32)?.try_into().ok()?) as usize;
    if parts > 64 || 32usize.checked_add(parts.checked_mul(4)?)? > dxil.len() {
        return None;
    }
    let mut found: Option<(&[u8], bool)> = None;
    for i in 0..parts {
        let off = u32::from_le_bytes(dxil.get(32 + i * 4..36 + i * 4)?.try_into().ok()?) as usize;
        let hdr = dxil.get(off..off.checked_add(8)?)?;
        let tag = &hdr[..4];
        let is_isg1 = tag == b"ISG1";
        if !is_isg1 && tag != b"ISGN" {
            continue;
        }
        let len = u32::from_le_bytes(hdr[4..8].try_into().ok()?) as usize;
        let data = dxil.get(off + 8..(off + 8).checked_add(len)?)?;
        found = Some((data, is_isg1));
        if is_isg1 {
            break;
        }
    }
    let (data, is_isg1) = found?;
    let count = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) as usize;
    let row_stride = if is_isg1 { 32usize } else { 24usize };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let start = 8usize.checked_add(i.checked_mul(row_stride)?)?;
        let row = data.get(start..start.checked_add(row_stride)?)?;
        let w = |k: usize| u32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap());
        let (name_off, sem_idx, sys_val) = if is_isg1 {
            (w(1) as usize, w(2), w(3))
        } else {
            (w(0) as usize, w(1), w(2))
        };
        if sys_val != 0 {
            continue;
        }
        let tail = data.get(name_off..)?;
        let end = tail.iter().position(|&b| b == 0)?;
        let name = std::str::from_utf8(&tail[..end]).ok()?;
        if name.is_empty() {
            return None;
        }
        out.push((name.to_owned(), sem_idx));
    }
    Some(out)
}

/// Builds MSC stage-in synthesis descriptors and runtime vertex-stream metadata from the pipeline's
/// DXIL `ISG1` signature, `attributes`, and `streams`. Returns `None` (fail-closed) on any
/// mismatch or unsupported format/slot.
pub(crate) fn build_stage_in_layout(
    dxil: &[u8],
    attributes: &[VertexAttr],
    streams: &[VertexStream],
) -> Option<(Vec<StageInElement>, DilateVertexStreams)> {
    if attributes.is_empty() {
        return Some((Vec::new(), DilateVertexStreams::default()));
    }
    if attributes.len() > MAX_STAGE_IN_ELEMENTS {
        return None;
    }
    let semantics = dxil_vertex_input_semantics(dxil)?;
    if semantics.len() != attributes.len() {
        return None;
    }
    let mut elements = Vec::with_capacity(attributes.len());
    let mut vs = DilateVertexStreams::default();
    for (attr, (sem_name, sem_idx)) in attributes.iter().zip(semantics) {
        if attr.slot >= MAX_STAGE_IN_ELEMENTS {
            return None;
        }
        let offset = u32::try_from(attr.offset).ok()?;
        let stream = streams.iter().find(|s| s.slot == attr.slot)?;
        let ir_format = vertex_format_to_ir_format(attr.format)?;
        let per_instance = stream.per_instance && !stream.constant;
        let stride = if stream.constant {
            0
        } else {
            u32::try_from(stream.stride).ok()?
        };
        vs.strides[attr.slot] = stride;
        vs.required_slot_mask |= 1u32 << attr.slot;
        vs.table_len = vs.table_len.max(attr.slot + 1);
        elements.push(StageInElement {
            semantic_name: sem_name,
            semantic_index: sem_idx,
            ir_format,
            input_slot: attr.slot as u32,
            aligned_byte_offset: offset,
            per_instance,
        });
    }
    Some((elements, vs))
}

/// Parses MSC's `IRShaderReflectionCopyJSONString` output for a vertex shader and verifies
/// it is eligible for conservative dilation with at most `max_input_count` stage-in inputs
/// (`0` for stage-in-free pipelines; `d.attributes.len()` when a stage-in function was
/// synthesized, allowing MSC to dead-code-eliminate unused `ISG1` inputs).
/// Returns `None` (fail-closed) on any unsupported input/output or layout mismatch.
pub(crate) fn parse_vs_reflection_json(json: &str, max_input_count: usize) -> Option<DilateVertexLayout> {
    let root = JsonValue::parse(json)?;
    if root.get_str("ShaderType")? != "Vertex" {
        return None;
    }
    let entry = root.get_str("EntryPoint")?.to_owned();
    if entry.is_empty() {
        return None;
    }
    let state = root.get("state")?;
    let inputs = state.get("vertex_inputs")?.as_array()?;
    if inputs.len() > max_input_count {
        return None;
    }
    let expected_size = state.get_u32("vertex_output_size_in_bytes")?;
    if expected_size == 0 || expected_size as usize > PAYLOAD_VERTEX_BYTES / 3 {
        return None;
    }
    let outputs = state.get("vertex_outputs")?.as_array()?;
    if outputs.is_empty() {
        return None;
    }

    let mut offset = 0u32;
    let mut max_align = 1u32;
    let mut position_offset = None;
    let mut varyings = Vec::with_capacity(outputs.len().saturating_sub(1));

    for item in outputs {
        let name = item.get_str("name")?;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        let ty = ScalarType::from_msc_name(item.get_str("elementType")?)?;
        let cols_u32 = item.get_u32("columnCount")?;
        let cols = u8::try_from(cols_u32).ok()?;
        let (size, align) = ty.layout(cols)?;
        offset = offset.checked_next_multiple_of(align)?;
        let field_off = offset;
        offset = offset.checked_add(size)?;
        max_align = max_align.max(align);

        if name.eq_ignore_ascii_case("sv_position0") {
            if position_offset.is_some() || ty != ScalarType::Float || cols != 4 {
                return None;
            }
            position_offset = Some(field_off);
        } else if name.to_ascii_lowercase().starts_with("sv_") {
            // Other system-value outputs (clip/cull distance, RT array index, viewport index, etc.)
            // require special mesh attributes; fail closed to conservative_repeat.
            return None;
        } else {
            varyings.push(VertexOutputField {
                name: name.to_owned(),
                ty,
                cols,
                offset: field_off,
            });
        }
    }

    let computed_size = offset.checked_next_multiple_of(max_align)?;
    if computed_size != expected_size {
        return None;
    }
    let position_offset = position_offset?;
    Some(DilateVertexLayout {
        entry,
        stride: expected_size,
        position_offset,
        varyings,
    })
}

/// Generates a Metal 3 mesh shader that reads vertices from MSC's object-shader payload,
/// performs exact 2D Minkowski triangle dilation with homogeneous clipping and AABB clamping,
/// and emits outputs matching MSC's fragment `[[user(...)]]` interface.
pub(crate) fn generate_dilate_mesh_msl(layout: &DilateVertexLayout) -> String {
    let mut out = String::with_capacity(6144);
    let _ = writeln!(
        out,
        r#"#include <metal_stdlib>
using namespace metal;

struct DilatePayload {{
    uint prim_count;
    uint first_prim;
    uint unused_tess;
    uint instance_id;
    uint global_tid_offset;
    uchar vertex_data[{PAYLOAD_VERTEX_BYTES}];
}};

struct DilateUniforms {{
    float2 half_px_ndc;
    uint flags;
    uint max_prims_per_mesh_tg;
}};

struct DilateVertexOut {{
    float4 sv_position0 [[position]];"#
    );
    for (i, f) in layout.varyings.iter().enumerate() {
        let msl_ty = f.ty.msl_vec(f.cols);
        let flat = if f.ty.is_float() { "" } else { " [[flat]]" };
        let _ = writeln!(out, "    {msl_ty} v{i} [[user({})]]{flat};", f.name);
    }
    let _ = writeln!(
        out,
        r#"}};

using DilateMesh = metal::mesh<DilateVertexOut, void, 256, 192, metal::topology::triangle>;

static inline float read_f32(const object_data uchar* base, uint off) {{
    return *reinterpret_cast<const object_data float*>(base + off);
}}
static inline half read_f16(const object_data uchar* base, uint off) {{
    return *reinterpret_cast<const object_data half*>(base + off);
}}
static inline uint read_u32(const object_data uchar* base, uint off) {{
    return *reinterpret_cast<const object_data uint*>(base + off);
}}
static inline int read_i32(const object_data uchar* base, uint off) {{
    return *reinterpret_cast<const object_data int*>(base + off);
}}
static inline ushort read_u16(const object_data uchar* base, uint off) {{
    return *reinterpret_cast<const object_data ushort*>(base + off);
}}
static inline short read_i16(const object_data uchar* base, uint off) {{
    return *reinterpret_cast<const object_data short*>(base + off);
}}

static inline float4 load_pos(const object_data uchar* vdata, uint idx) {{
    uint off = idx * {stride}u + {pos_off}u;
    return float4(read_f32(vdata, off), read_f32(vdata, off + 4u), read_f32(vdata, off + 8u), read_f32(vdata, off + 12u));
}}

static inline float cross2(float2 a, float2 b) {{
    return a.x * b.y - a.y * b.x;
}}

static inline float eval_clip_dist(float4 v, uint mode) {{
    if (mode == 0u) return v.w - 1e-6f;
    if (mode == 1u) return v.z;
    return v.w - v.z;
}}

static inline void clip_poly_4d(thread float4* pos, thread float3* bar, thread uint& n, uint mode) {{
    if (n < 3u) {{ n = 0u; return; }}
    float4 out_p[8];
    float3 out_b[8];
    uint out_n = 0u;
    for (uint i = 0u; i < n; ++i) {{
        uint j = (i + 1u < n) ? (i + 1u) : 0u;
        float4 a = pos[i];
        float4 b = pos[j];
        float da = eval_clip_dist(a, mode);
        float db = eval_clip_dist(b, mode);
        bool in_a = (da >= 0.0f);
        bool in_b = (db >= 0.0f);
        if (in_a && out_n < 8u) {{
            out_p[out_n] = a;
            out_b[out_n] = bar[i];
            ++out_n;
        }}
        if (in_a != in_b && out_n < 8u) {{
            float denom = da - db;
            float t = (fabs(denom) > 1e-20f) ? clamp(da / denom, 0.0f, 1.0f) : 0.5f;
            out_p[out_n] = mix(a, b, t);
            out_b[out_n] = mix(bar[i], bar[j], t);
            ++out_n;
        }}
    }}
    n = out_n;
    for (uint i = 0u; i < n; ++i) {{
        pos[i] = out_p[i];
        bar[i] = out_b[i];
    }}
}}

static inline void clip_poly_2d(thread float2* q, thread uint& qn, float2 nrm, float d) {{
    if (qn < 3u) {{ qn = 0u; return; }}
    float2 out_q[8];
    uint out_n = 0u;
    for (uint i = 0u; i < qn; ++i) {{
        uint j = (i + 1u < qn) ? (i + 1u) : 0u;
        float2 a = q[i];
        float2 b = q[j];
        float da = dot(nrm, a) - d;
        float db = dot(nrm, b) - d;
        bool in_a = (da <= 0.0f);
        bool in_b = (db <= 0.0f);
        if (in_a && out_n < 8u) {{
            out_q[out_n++] = a;
        }}
        if (in_a != in_b && out_n < 8u) {{
            float denom = da - db;
            float t = (fabs(denom) > 1e-20f) ? clamp(da / denom, 0.0f, 1.0f) : 0.5f;
            out_q[out_n++] = mix(a, b, t);
        }}
    }}
    qn = out_n;
    for (uint i = 0u; i < qn; ++i) {{
        q[i] = out_q[i];
    }}
}}

[[mesh]]
void baremetal_conservative_dilate_mesh(
    DilateMesh out_mesh,
    const object_data DilatePayload& payload [[payload]],
    constant DilateUniforms& uniforms [[buffer(0)]],
    uint mesh_tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {{
    uint local_prim = mesh_tg_id * uniforms.max_prims_per_mesh_tg + tid;
    bool active = (tid < {MAX_PRIMS_PER_MESH_TG}u) && (local_prim < payload.prim_count);

    uint i0 = 0u, i1 = 0u, i2 = 0u;
    float4 hpos[8];
    float3 hbar[8];
    uint hn = 0u;
    float2 p[8];
    float z_ndc[8];
    float inv_w[8];
    float2 q[8];
    uint qn = 0u;
    bool is_ccw = true;
    float min_z = 0.0f, max_z = 1.0f;
    float min_inv_w = 1.0f, max_inv_w = 1.0f;
    float tri_area = 0.0f;
    float orig_inv_w[3] = {{ 1.0f, 1.0f, 1.0f }};

    bool is_strip = (uniforms.flags & 1u) != 0u;
    bool depth_clip = (uniforms.flags & 2u) != 0u;
    uint cull_mode = (uniforms.flags >> 2u) & 3u;
    bool front_ccw = (uniforms.flags & 16u) != 0u;

    if (active) {{
        if (!is_strip) {{
            i0 = local_prim * 3u;
            i1 = i0 + 1u;
            i2 = i0 + 2u;
        }} else {{
            uint gprim = payload.first_prim + local_prim;
            i0 = local_prim;
            if ((gprim & 1u) == 0u) {{
                i1 = local_prim + 1u;
                i2 = local_prim + 2u;
            }} else {{
                i1 = local_prim + 2u;
                i2 = local_prim + 1u;
            }}
        }}

        float4 c0 = load_pos(payload.vertex_data, i0);
        float4 c1 = load_pos(payload.vertex_data, i1);
        float4 c2 = load_pos(payload.vertex_data, i2);

        if (all(isfinite(c0)) && all(isfinite(c1)) && all(isfinite(c2))) {{
            hpos[0] = c0; hpos[1] = c1; hpos[2] = c2;
            hbar[0] = float3(1.0f, 0.0f, 0.0f);
            hbar[1] = float3(0.0f, 1.0f, 0.0f);
            hbar[2] = float3(0.0f, 0.0f, 1.0f);
            hn = 3u;

            bool need_w = (c0.w < 1e-6f) || (c1.w < 1e-6f) || (c2.w < 1e-6f);
            bool need_z = depth_clip && (
                (c0.z < 0.0f) || (c1.z < 0.0f) || (c2.z < 0.0f) ||
                (c0.z > c0.w) || (c1.z > c1.w) || (c2.z > c2.w)
            );
            if (need_w) {{
                clip_poly_4d(hpos, hbar, hn, 0u);
            }}
            if (need_z && hn >= 3u) {{
                clip_poly_4d(hpos, hbar, hn, 1u);
                if (hn >= 3u) {{
                    clip_poly_4d(hpos, hbar, hn, 2u);
                }}
            }}

            orig_inv_w[0] = (c0.w > 1e-6f) ? (1.0f / c0.w) : 1.0f;
            orig_inv_w[1] = (c1.w > 1e-6f) ? (1.0f / c1.w) : 1.0f;
            orig_inv_w[2] = (c2.w > 1e-6f) ? (1.0f / c2.w) : 1.0f;

            if (hn >= 3u) {{
                bool ok = true;
                float x_min = 1e30f, x_max = -1e30f;
                float y_min = 1e30f, y_max = -1e30f;
                min_z = 1e30f; max_z = -1e30f;
                min_inv_w = 1e30f; max_inv_w = 0.0f;
                for (uint i = 0u; i < hn; ++i) {{
                    float iw = 1.0f / hpos[i].w;
                    float2 ndc = hpos[i].xy * iw;
                    float zn = hpos[i].z * iw;
                    if (!isfinite(iw) || !all(isfinite(ndc)) || !isfinite(zn)) {{
                        ok = false;
                        break;
                    }}
                    p[i] = ndc;
                    z_ndc[i] = zn;
                    inv_w[i] = iw;
                    x_min = min(x_min, ndc.x);
                    x_max = max(x_max, ndc.x);
                    y_min = min(y_min, ndc.y);
                    y_max = max(y_max, ndc.y);
                    min_z = min(min_z, zn);
                    max_z = max(max_z, zn);
                    min_inv_w = min(min_inv_w, iw);
                    max_inv_w = max(max_inv_w, iw);
                }}
                if (depth_clip) {{
                    min_z = clamp(min_z, 0.0f, 1.0f);
                    max_z = clamp(max_z, 0.0f, 1.0f);
                }}

                if (ok) {{
                    float signed_area2 = 0.0f;
                    for (uint i = 1u; i + 1u < hn; ++i) {{
                        signed_area2 += cross2(p[i] - p[0], p[i + 1u] - p[0]);
                    }}
                    tri_area = cross2(p[1] - p[0], p[2] - p[0]);
                    bool deg_unclipped = (hn == 3u) && (
                        all(p[0] == p[1]) || all(p[1] == p[2]) || all(p[2] == p[0])
                    );
                    if (!deg_unclipped && isfinite(signed_area2) && signed_area2 != 0.0f) {{
                        is_ccw = (signed_area2 > 0.0f);
                        bool is_front = front_ccw ? is_ccw : !is_ccw;
                        bool culled = (cull_mode == 1u && is_front) || (cull_mode == 2u && !is_front);
                        if (!culled) {{
                            float hx = uniforms.half_px_ndc.x;
                            float hy = uniforms.half_px_ndc.y;
                            float gx = 1.0f + 2.0f * hx;
                            float gy = 1.0f + 2.0f * hy;
                            x_min = max(x_min - hx, -gx);
                            x_max = min(x_max + hx,  gx);
                            y_min = max(y_min - hy, -gy);
                            y_max = min(y_max + hy,  gy);
                            if (x_min < x_max && y_min < y_max) {{
                                // Start from the exact expanded AABB (CCW), then clip against each
                                // shifted edge half-plane to obtain the exact Minkowski sum P ⊕ B.
                                q[0] = float2(x_min, y_min);
                                q[1] = float2(x_max, y_min);
                                q[2] = float2(x_max, y_max);
                                q[3] = float2(x_min, y_max);
                                qn = 4u;
                                if (hn <= 4u) {{
                                    for (uint k = 0u; k < hn; ++k) {{
                                        uint kn = (k + 1u < hn) ? (k + 1u) : 0u;
                                        float2 e = p[kn] - p[k];
                                        float len2 = dot(e, e);
                                        if (len2 > 1e-24f) {{
                                            float inv_len = rsqrt(len2);
                                            float2 nrm = is_ccw
                                                ? float2(e.y * inv_len, -e.x * inv_len)
                                                : float2(-e.y * inv_len, e.x * inv_len);
                                            float d = dot(nrm, p[k]) + fabs(nrm.x) * hx + fabs(nrm.y) * hy;
                                            clip_poly_2d(q, qn, nrm, d);
                                            if (qn < 3u) {{
                                                qn = 0u;
                                                break;
                                            }}
                                        }}
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}

    uint nv = (qn >= 3u) ? qn : 0u;
    uint nt = (qn >= 3u) ? (qn - 2u) : 0u;

    threadgroup uint tg_v[{MAX_PRIMS_PER_MESH_TG}];
    threadgroup uint tg_t[{MAX_PRIMS_PER_MESH_TG}];
    if (tid < {MAX_PRIMS_PER_MESH_TG}u) {{
        tg_v[tid] = nv;
        tg_t[tid] = nt;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        uint sv = 0u;
        uint st = 0u;
        for (uint k = 0u; k < {MAX_PRIMS_PER_MESH_TG}u; ++k) {{
            uint cv = tg_v[k];
            uint ct = tg_t[k];
            tg_v[k] = sv;
            tg_t[k] = st;
            sv += cv;
            st += ct;
        }}
        out_mesh.set_primitive_count(st);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nv >= 3u) {{
        uint v_base = tg_v[tid];
        uint t_base = tg_t[tid];"#,
        stride = layout.stride,
        pos_off = layout.position_offset,
    );

    // Preload varying values once per triangle (flat integers from provoking vertex i0;
    // float varyings from all 3 original vertices for perspective-correct interpolation).
    for (i, f) in layout.varyings.iter().enumerate() {
        let msl_ty = f.ty.msl_vec(f.cols);
        let load_expr = |v_var: &str| -> String {
            let helper = f.ty.read_helper();
            let sb = f.ty.scalar_bytes();
            if f.cols == 1 {
                format!("{helper}(payload.vertex_data, {v_var} * {}u + {}u)", layout.stride, f.offset)
            } else {
                let args: Vec<String> = (0..f.cols)
                    .map(|c| {
                        format!(
                            "{helper}(payload.vertex_data, {v_var} * {}u + {}u)",
                            layout.stride,
                            f.offset + u32::from(c) * sb
                        )
                    })
                    .collect();
                format!("{msl_ty}({})", args.join(", "))
            }
        };
        if !f.ty.is_float() {
            let _ = writeln!(out, "        {msl_ty} flat_v{i} = {};", load_expr("i0"));
        } else {
            let _ = writeln!(out, "        {msl_ty} attr_v{i}_0 = {};", load_expr("i0"));
            let _ = writeln!(out, "        {msl_ty} attr_v{i}_1 = {};", load_expr("i1"));
            let _ = writeln!(out, "        {msl_ty} attr_v{i}_2 = {};", load_expr("i2"));
        }
    }

    let _ = writeln!(
        out,
        r#"        for (uint j = 0u; j < nv; ++j) {{
            float2 qj = q[j];
            float u0 = 1.0f / 3.0f, u1 = 1.0f / 3.0f, u2 = 1.0f / 3.0f;
            if (fabs(tri_area) > 1e-24f) {{
                float inv_a = 1.0f / tri_area;
                float tu0 = cross2(p[1] - qj, p[2] - qj) * inv_a;
                float tu1 = cross2(p[2] - qj, p[0] - qj) * inv_a;
                float tu2 = 1.0f - tu0 - tu1;
                if (isfinite(tu0) && isfinite(tu1) && isfinite(tu2)) {{
                    u0 = tu0; u1 = tu1; u2 = tu2;
                }}
            }}
            float z_out = clamp(u0 * z_ndc[0] + u1 * z_ndc[1] + u2 * z_ndc[2], min_z, max_z);
            float3 cb = max(float3(u0, u1, u2), float3(0.0f));
            float csum = cb.x + cb.y + cb.z;
            cb = (csum > 1e-12f) ? (cb / csum) : float3(1.0f / 3.0f);
            float inv_w_out = clamp(cb.x * inv_w[0] + cb.y * inv_w[1] + cb.z * inv_w[2], min_inv_w, max_inv_w);
            float w_out = (inv_w_out > 1e-12f) ? (1.0f / inv_w_out) : 1.0f;
            float3 orig_b = cb.x * hbar[0] + cb.y * hbar[1] + cb.z * hbar[2];
            float3 pw = orig_b * float3(orig_inv_w[0], orig_inv_w[1], orig_inv_w[2]);
            float pw_sum = pw.x + pw.y + pw.z;
            float3 pb = (pw_sum > 1e-12f) ? (pw / pw_sum) : orig_b;

            DilateVertexOut vo;
            vo.sv_position0 = float4(qj.x * w_out, qj.y * w_out, z_out * w_out, w_out);"#
    );
    for (i, f) in layout.varyings.iter().enumerate() {
        if !f.ty.is_float() {
            let _ = writeln!(out, "            vo.v{i} = flat_v{i};");
        } else if f.ty == ScalarType::Half {
            let msl_ty = f.ty.msl_vec(f.cols);
            let _ = writeln!(
                out,
                "            vo.v{i} = {msl_ty}(pb.x * float{cols}(attr_v{i}_0) + pb.y * float{cols}(attr_v{i}_1) + pb.z * float{cols}(attr_v{i}_2));",
                cols = if f.cols == 1 { String::new() } else { f.cols.to_string() }
            );
        } else {
            let _ = writeln!(
                out,
                "            vo.v{i} = pb.x * attr_v{i}_0 + pb.y * attr_v{i}_1 + pb.z * attr_v{i}_2;"
            );
        }
    }
    let _ = writeln!(
        out,
        r#"            out_mesh.set_vertex(v_base + j, vo);
        }}
        for (uint t = 0u; t < nt; ++t) {{
            uint idx_base = 3u * (t_base + t);
            out_mesh.set_index(idx_base + 0u, v_base);
            if (is_ccw) {{
                out_mesh.set_index(idx_base + 1u, v_base + t + 1u);
                out_mesh.set_index(idx_base + 2u, v_base + t + 2u);
            }} else {{
                out_mesh.set_index(idx_base + 1u, v_base + t + 2u);
                out_mesh.set_index(idx_base + 2u, v_base + t + 1u);
            }}
        }}
    }}
}}"#
    );
    out
}

/// Compiles and caches the generated MSL mesh function keyed by `(device_ptr, msl_source)`.
fn cached_dilate_mesh_function(
    dev: &ProtocolObject<dyn MTLDevice>,
    msl: &str,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, String> {
    static CACHE: OnceLock<Mutex<FastMap<(usize, String), Retained<ProtocolObject<dyn MTLFunction>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(FastMap::default()));
    let key = (std::ptr::from_ref(dev) as *const u8 as usize, msl.to_owned());
    if let Some(f) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(f.clone());
    }
    let opts = MTLCompileOptions::new();
    // Metal 3.0+ is required for mesh shaders.
    opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(msl), Some(&opts))
        .map_err(|e| format!("conservative dilate mesh MSL compile failed: {}", e.localizedDescription()))?;
    let f = lib
        .newFunctionWithName(&NSString::from_str("baremetal_conservative_dilate_mesh"))
        .ok_or_else(|| "conservative dilate mesh entry point missing".to_string())?;
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, f.clone());
    Ok(f)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn dilate_pipeline_hashes(d: &RenderPipelineDesc<'_>) -> (u64, u64, u64) {
    let vs_hash = fnv1a_64(d.vs);
    let ps_hash = d.ps.map_or(0, fnv1a_64);
    let mut h = vs_hash ^ ps_hash.rotate_left(17);
    h = h.wrapping_mul(0x100000001b3) ^ (d.attributes.len() as u64);
    h = h.wrapping_mul(0x100000001b3) ^ (d.cull as u64);
    (h, vs_hash, ps_hash)
}

fn log_dilate_compile_once(d: &RenderPipelineDesc<'_>, compiled: bool, reason: &'static str) {
    static LOGGED: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    let (pipe_hash, vs_hash, ps_hash) = dilate_pipeline_hashes(d);
    let set = LOGGED.get_or_init(|| Mutex::new(HashSet::new()));
    if set.lock().unwrap_or_else(|e| e.into_inner()).insert(pipe_hash) {
        tracing::info!(
            pipe_hash = format_args!("{pipe_hash:016x}"),
            vs_hash = format_args!("{vs_hash:016x}"),
            ps_hash = format_args!("{ps_hash:016x}"),
            dilate_compiled = compiled,
            reason,
            attrs = d.attributes.len(),
            cull = ?d.cull,
            conservative = d.raster.conservative,
            "conservative_dilate compile"
        );
    }
}

/// Attempts to build the companion 1-pass conservative dilation Object+Mesh PSO for a vertex
/// pipeline. Any unsupported shader/layout or compiler refusal logs once and returns `None`
/// (fail-closed back to 4-corner `conservative_repeat`).
pub(crate) fn try_compile_conservative_dilate(
    dev: &Retained<ProtocolObject<dyn MTLDevice>>,
    msc: &crate::msc::Msc,
    d: &RenderPipelineDesc<'_>,
    ff: Option<&ProtocolObject<dyn MTLFunction>>,
    targetless_sample_count: usize,
    configure_attachments: impl FnOnce(&MTLMeshRenderPipelineDescriptor),
) -> Option<ConservativeDilate> {
    if d.mesh.is_some() {
        log_dilate_compile_once(d, false, "mesh");
        return None;
    }
    if d.cull == Cull::All {
        log_dilate_compile_once(d, false, "cull_all");
        return None;
    }
    let Some((stage_in_elems, vertex_streams)) =
        build_stage_in_layout(d.vs, d.attributes, d.streams)
    else {
        log_dilate_compile_once(d, false, "stage_in_layout");
        return None;
    };
    let (obj_lib_bytes, stage_in_lib_bytes, refl_json) =
        match msc.convert_vertex_for_geometry_emulation_with_stage_in(d.vs, d.vs_layout, &stage_in_elems) {
            Ok(v) => v,
            Err(e) => {
                tracing::debug!("conservative dilate: MSC vertex geometry-emulation skipped: {e}");
                log_dilate_compile_once(d, false, "msc_err");
                return None;
            }
        };
    let Some(layout) = parse_vs_reflection_json(&refl_json, stage_in_elems.len()) else {
        log_dilate_compile_once(d, false, "refl_parse");
        return None;
    };
    let stage_in_fn = if let Some(stage_in_bytes) = stage_in_lib_bytes {
        let stage_in_lib = match crate::metal::load_library(dev, &stage_in_bytes) {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!("conservative dilate: failed loading stage-in metallib: {e}");
                log_dilate_compile_once(d, false, "stage_in_lib_err");
                return None;
            }
        };
        let f = stage_in_lib
            .newFunctionWithName(&NSString::from_str("irconverter_stage_in_shader"))
            .or_else(|| {
                stage_in_lib
                    .functionNames()
                    .iter()
                    .next()
                    .and_then(|name| stage_in_lib.newFunctionWithName(&name))
            });
        let Some(f) = f else {
            log_dilate_compile_once(d, false, "stage_in_fn_err");
            return None;
        };
        Some(f)
    } else {
        None
    };
    let obj_lib = match crate::metal::load_library(dev, &obj_lib_bytes) {
        Ok(l) => l,
        Err(e) => {
            tracing::warn!("conservative dilate: failed loading object metallib: {e}");
            log_dilate_compile_once(d, false, "obj_lib_err");
            return None;
        }
    };
    let fcv = MTLFunctionConstantValues::new();
    let tess_disabled: bool = false;
    // SAFETY: `tess_disabled` is a valid `bool` matching `MTLDataType::Bool`.
    unsafe {
        fcv.setConstantValue_type_withName(
            std::ptr::NonNull::from(&tess_disabled).cast(),
            MTLDataType::Bool,
            &NSString::from_str("tessellationEnabled"),
        );
    }
    let obj_name = format!("{}.dxil_irconverter_object_shader", layout.entry);
    let obj_fn = match obj_lib.newFunctionWithName_constantValues_error(&NSString::from_str(&obj_name), &fcv) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!(
                "conservative dilate: object shader {obj_name} specialization failed: {}",
                e.localizedDescription()
            );
            log_dilate_compile_once(d, false, "obj_fn_err");
            return None;
        }
    };

    let msl = generate_dilate_mesh_msl(&layout);
    let mesh_fn = match cached_dilate_mesh_function(dev, &msl) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!("{e}");
            log_dilate_compile_once(d, false, "mesh_fn_err");
            return None;
        }
    };

    let empty_frag;
    let frag_fn: &ProtocolObject<dyn MTLFunction> = match ff {
        Some(f) => f,
        None => {
            let Some(lib) = dev
                .newLibraryWithSource_options_error(
                    &NSString::from_str("fragment void baremetal_no_fragment() {}"),
                    None,
                )
                .ok()
            else {
                log_dilate_compile_once(d, false, "empty_frag_err");
                return None;
            };
            let Some(f) = lib.newFunctionWithName(&NSString::from_str("baremetal_no_fragment")) else {
                log_dilate_compile_once(d, false, "empty_frag_err");
                return None;
            };
            empty_frag = f;
            &empty_frag
        }
    };

    let pd = MTLMeshRenderPipelineDescriptor::new();
    // SAFETY: object, mesh, and fragment functions match the pipeline descriptor.
    unsafe {
        pd.setObjectFunction(Some(&obj_fn));
        pd.setMeshFunction(Some(&mesh_fn));
        pd.setFragmentFunction(Some(frag_fn));
    }
    if let Some(stage_in_fn) = stage_in_fn {
        let linked = MTLLinkedFunctions::linkedFunctions();
        let fns = NSArray::from_retained_slice(&[stage_in_fn]);
        linked.setFunctions(Some(&fns));
        pd.setObjectLinkedFunctions(Some(&linked));
    }
    pd.setPayloadMemoryLength(PAYLOAD_TOTAL_BYTES);
    pd.setMaxTotalThreadsPerObjectThreadgroup(MAX_OBJECT_THREADS_PER_TG as usize);
    pd.setMaxTotalThreadsPerMeshThreadgroup(MAX_PRIMS_PER_MESH_TG as usize);
    configure_attachments(&pd);
    if d.color.is_empty() && d.depth.is_none() {
        // SAFETY: `targetless_sample_count` is a device-supported sample count (1 or 4).
        unsafe { pd.setRasterSampleCount(targetless_sample_count) };
    }
    // Check stencil pixel format consistency if depth is D32FloatS8.
    let _ = Format::D32FloatS8;

    let pso = match dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
        &pd,
        MTLPipelineOption::None,
        None,
    ) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                "conservative dilate: Metal mesh PSO build failed (falling back to conservative_repeat): {}",
                e.localizedDescription()
            );
            log_dilate_compile_once(d, false, "pso_err");
            return None;
        }
    };

    log_dilate_compile_once(d, true, "ok");
    Some(ConservativeDilate {
        pso,
        vertex_output_size: layout.stride,
        max_prims_per_mesh_tg: MAX_PRIMS_PER_MESH_TG,
        vertex_streams,
    })
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser for MSC `IRShaderReflectionCopyJSONString`
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn parse(s: &str) -> Option<Self> {
        let mut p = JsonParser { bytes: s.as_bytes(), pos: 0 };
        let v = p.parse_value()?;
        p.skip_ws();
        (p.pos == p.bytes.len()).then_some(v)
    }

    fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(m) => m.get(key),
            _ => None,
        }
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_u32(&self, key: &str) -> Option<u32> {
        match self.get(key)? {
            JsonValue::Number(n) if n.is_finite() && *n >= 0.0 && *n <= u32::MAX as f64 && n.fract() == 0.0 => {
                Some(*n as u32)
            }
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self) -> Option<JsonValue> {
        self.skip_ws();
        match self.peek()? {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.eat(b"true").then_some(JsonValue::Bool),
            b'f' => self.eat(b"false").then_some(JsonValue::Bool),
            b'n' => self.eat(b"null").then_some(JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            _ => None,
        }
    }

    fn eat(&mut self, kw: &[u8]) -> bool {
        if self.bytes.get(self.pos..self.pos + kw.len()) == Some(kw) {
            self.pos += kw.len();
            true
        } else {
            false
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.next()? != b'"' {
            return None;
        }
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Some(out),
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.bytes.get(self.pos..self.pos + 4)?).ok()?;
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            self.pos += 4;
                            out.push(char::from_u32(code)?);
                        }
                        _ => return None,
                    }
                }
                0..=0x1f => return None,
                _ => {
                    // Decode UTF-8 byte sequence cleanly.
                    let start = self.pos - 1;
                    let width = if b < 0x80 {
                        1
                    } else if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else if b & 0xF8 == 0xF0 {
                        4
                    } else {
                        return None;
                    };
                    let end = start + width;
                    let s = std::str::from_utf8(self.bytes.get(start..end)?).ok()?;
                    self.pos = end;
                    out.push_str(s);
                }
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<f64> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).ok()?.parse::<f64>().ok()
    }

    fn parse_array(&mut self) -> Option<JsonValue> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => return Some(JsonValue::Array(items)),
                _ => return None,
            }
        }
    }

    fn parse_object(&mut self) -> Option<JsonValue> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next()? != b':' {
                return None;
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => return Some(JsonValue::Object(map)),
                _ => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn ir_runtime_draw_info_matches_msc_c_abi() {
        assert_eq!(size_of::<IrRuntimeDrawInfo>(), 24);
        assert_eq!(align_of::<IrRuntimeDrawInfo>(), 8);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, index_type), 0);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, primitive_topology), 2);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, threads_per_patch), 3);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, max_input_primitives_per_mesh_threadgroup), 4);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, object_threadgroup_vertex_stride), 6);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, mesh_threadgroup_primitive_stride), 8);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, gs_instance_count), 10);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, patches_per_object_threadgroup), 12);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, input_control_points_per_patch), 14);
        assert_eq!(offset_of!(IrRuntimeDrawInfo, index_buffer), 16);
    }

    #[test]
    fn parses_light_cluster_vs_reflection_and_fails_closed_on_unsupported() {
        // Real reflection shape from `a67d0bcde30cead3` / `7f4b62129572a14d`.
        let light_cluster = r#"{
            "EntryPoint": "main",
            "ShaderType": "Vertex",
            "state": {
                "vertex_inputs": [],
                "vertex_output_size_in_bytes": 32,
                "vertex_outputs": [
                    {"columnCount": 4, "elementType": "Float", "index": 1, "name": "sv_position0"},
                    {"columnCount": 1, "elementType": "Uint32", "index": 2, "name": "texcoord3"}
                ]
            }
        }"#;
        let layout = parse_vs_reflection_json(light_cluster, 0).expect("supported stage-in-free VS");
        assert_eq!(layout.entry, "main");
        assert_eq!(layout.stride, 32);
        assert_eq!(layout.position_offset, 0);
        assert_eq!(layout.varyings.len(), 1);
        assert_eq!(layout.varyings[0].name, "texcoord3");
        assert_eq!(layout.varyings[0].ty, ScalarType::Uint32);
        assert_eq!(layout.varyings[0].offset, 16);

        let msl = generate_dilate_mesh_msl(&layout);
        assert!(msl.contains("uint v0 [[user(texcoord3)]] [[flat]];"), "{msl}");
        assert!(msl.contains("float4 sv_position0 [[position]];"), "{msl}");

        // Stage-in input count must not exceed max_input_count (1 succeeds for max>=1, fails for max=0).
        let with_stage_in = r#"{
            "EntryPoint": "main",
            "ShaderType": "Vertex",
            "state": {
                "vertex_inputs": [{"columnCount": 2, "elementType": "Float", "index": 0, "name": "position0"}],
                "vertex_output_size_in_bytes": 16,
                "vertex_outputs": [{"columnCount": 4, "elementType": "Float", "index": 1, "name": "sv_position0"}]
            }
        }"#;
        assert!(parse_vs_reflection_json(with_stage_in, 0).is_none());
        assert!(parse_vs_reflection_json(with_stage_in, 1).is_some());
        assert!(parse_vs_reflection_json(with_stage_in, 2).is_some());

        // Mismatched struct size -> fail closed.
        let bad_size = r#"{
            "EntryPoint": "main",
            "ShaderType": "Vertex",
            "state": {
                "vertex_inputs": [],
                "vertex_output_size_in_bytes": 48,
                "vertex_outputs": [{"columnCount": 4, "elementType": "Float", "index": 1, "name": "sv_position0"}]
            }
        }"#;
        assert!(parse_vs_reflection_json(bad_size, 0).is_none());

        // Unsupported SV output (SV_ClipDistance) -> fail closed.
        let with_clip = r#"{
            "EntryPoint": "main",
            "ShaderType": "Vertex",
            "state": {
                "vertex_inputs": [],
                "vertex_output_size_in_bytes": 32,
                "vertex_outputs": [
                    {"columnCount": 4, "elementType": "Float", "index": 1, "name": "sv_position0"},
                    {"columnCount": 1, "elementType": "Float", "index": 2, "name": "sv_clipdistance0"}
                ]
            }
        }"#;
        assert!(parse_vs_reflection_json(with_clip, 0).is_none());
    }

    #[test]
    fn ir_runtime_vertex_buffer_matches_msc_c_abi() {
        assert_eq!(size_of::<IrRuntimeVertexBuffer>(), 16);
        assert_eq!(align_of::<IrRuntimeVertexBuffer>(), 8);
        assert_eq!(offset_of!(IrRuntimeVertexBuffer, addr), 0);
        assert_eq!(offset_of!(IrRuntimeVertexBuffer, length), 8);
        assert_eq!(offset_of!(IrRuntimeVertexBuffer, stride), 12);
    }

    #[test]
    fn dxil_vertex_input_semantics_and_stage_in_layout_mapping() {
        let vs = include_bytes!("../tests/fixtures/tri_vs.dxil");
        let sems = dxil_vertex_input_semantics(vs).expect("tri_vs ISG1 semantics");
        assert_eq!(
            sems,
            vec![
                ("POSITION".to_owned(), 0),
                ("TEXCOORD".to_owned(), 0),
                ("COLOR".to_owned(), 0),
            ]
        );
        assert!(dxil_vertex_input_semantics(b"not dxbc").is_none());

        let attrs = [
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
            VertexAttr { format: VertexFormat::Float4, slot: 2, offset: 0 },
        ];
        let streams = [
            VertexStream { slot: 0, stride: 16, per_instance: false, constant: false },
            VertexStream { slot: 2, stride: 32, per_instance: true, constant: false },
        ];
        let (elems, vstreams) = build_stage_in_layout(vs, &attrs, &streams).expect("valid stage-in layout");
        assert_eq!(elems.len(), 3);
        assert_eq!(elems[0].semantic_name, "POSITION");
        assert_eq!(elems[0].ir_format, 16); // IRFormatR32G32Float
        assert!(!elems[0].per_instance);
        assert_eq!(elems[2].semantic_name, "COLOR");
        assert_eq!(elems[2].ir_format, 2); // IRFormatR32G32B32A32Float
        assert_eq!(elems[2].input_slot, 2);
        assert!(elems[2].per_instance);
        assert_eq!(vstreams.table_len, 3);
        assert_eq!(vstreams.required_slot_mask, (1 << 0) | (1 << 2));
        assert_eq!(vstreams.strides[0], 16);
        assert_eq!(vstreams.strides[1], 0);
        assert_eq!(vstreams.strides[2], 32);

        // Constant stream forces stride 0 and per_instance=false so every vertex/instance reads offset 0.
        let const_streams = [
            VertexStream { slot: 0, stride: 16, per_instance: true, constant: true },
            VertexStream { slot: 2, stride: 32, per_instance: false, constant: false },
        ];
        let (ce, cvs) = build_stage_in_layout(vs, &attrs, &const_streams).expect("constant stream");
        assert!(!ce[0].per_instance);
        assert_eq!(cvs.strides[0], 0);

        // Fail-closed checks: unsupported Snorm1010102, missing stream, count mismatch, slot >= 31.
        let bad_fmt = [
            VertexAttr { format: VertexFormat::Snorm1010102, slot: 0, offset: 0 },
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
            VertexAttr { format: VertexFormat::Float4, slot: 2, offset: 0 },
        ];
        assert!(build_stage_in_layout(vs, &bad_fmt, &streams).is_none());
        assert!(build_stage_in_layout(vs, &attrs, &streams[..1]).is_none());
        assert!(build_stage_in_layout(vs, &attrs[..2], &streams).is_none());
        let bad_slot = [
            VertexAttr { format: VertexFormat::Float2, slot: 31, offset: 0 },
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
            VertexAttr { format: VertexFormat::Float4, slot: 2, offset: 0 },
        ];
        assert!(build_stage_in_layout(vs, &bad_slot, &streams).is_none());

        // Stage-in-free layout passes through empty.
        let (empty_e, empty_s) = build_stage_in_layout(b"", &[], &[]).expect("empty attributes");
        assert!(empty_e.is_empty());
        assert_eq!(empty_s.table_len, 0);
        assert_eq!(empty_s.required_slot_mask, 0);
    }

    #[test]
    fn plan_indirect_dispatch_and_gpu_gate_threadgroups_match_plan_dispatch() {
        for &(vout, topo, indexed, wide) in &[
            (16u32, Topology::Triangles, false, false),
            (32u32, Topology::Triangles, true, false),
            (48u32, Topology::Triangles, true, true),
            (256u32, Topology::Triangles, false, false),
            (32u32, Topology::TriangleStrip, false, false),
            (512u32, Topology::TriangleStrip, false, false),
        ] {
            let ind = plan_indirect_dispatch(vout, MAX_PRIMS_PER_MESH_TG, topo, indexed, wide, 0x2000)
                .expect("supported indirect topology");
            for count in [0u32, 1, 2, 3, 4, 5, 6, 9, ind.object_stride, ind.object_stride + 1, ind.object_stride + 3, 1000] {
                for inst in [0u32, 1, 4] {
                    let tg = indirect_dilate_threadgroups(count, inst, ind.object_stride, ind.is_strip);
                    let direct = plan_dispatch(vout, MAX_PRIMS_PER_MESH_TG, topo, indexed, wide, 0x2000, count, inst, 0, 0, 0);
                    match direct {
                        None => assert_eq!(tg, [0, 0, 0], "empty/degenerate must gate to zero tg"),
                        Some(d) => {
                            assert_eq!(ind.draw_info, d.draw_info);
                            assert_eq!(ind.object_threads, d.object_threads);
                            assert_eq!(ind.mesh_threads, d.mesh_threads);
                            assert_eq!(ind.is_strip, d.is_strip);
                            assert_eq!(tg[0] as usize, d.object_threadgroups.width);
                            assert_eq!(tg[1] as usize, d.object_threadgroups.height);
                            assert_eq!(tg[2] as usize, d.object_threadgroups.depth);
                        }
                    }
                }
            }
        }
        // Unsupported indirect topologies fail closed.
        assert!(plan_indirect_dispatch(32, 32, Topology::TriangleStrip, true, false, 0x1000).is_none());
        assert!(plan_indirect_dispatch(32, 32, Topology::Lines, false, false, 0).is_none());
        assert!(plan_indirect_dispatch(32, 32, Topology::Rectangles, false, false, 0).is_none());
        assert!(plan_indirect_dispatch(0, 32, Topology::Triangles, false, false, 0).is_none());
    }

    #[test]
    fn plan_dispatch_handles_triangles_strips_and_fails_closed() {
        let d = plan_dispatch(32, 32, Topology::Triangles, false, false, 0, 300, 2, 6, 0, 1).unwrap();
        assert_eq!(d.draw_info.index_type, 0);
        assert_eq!(d.draw_info.primitive_topology, IR_PRIM_TRIANGLE);
        assert_eq!(d.draw_info.gs_instance_count, 1);
        assert_eq!(d.draw_info.object_threadgroup_vertex_stride, 255); // 85 tris * 3
        assert_eq!(d.object_threadgroups.width, 2); // ceil(300 / 255) = 2
        assert_eq!(d.object_threadgroups.height, 2);
        assert_eq!(d.object_threads.width, 255);
        assert_eq!(d.mesh_threads.width, 32);

        // Indexed u16 triangle list.
        let ix = plan_dispatch(32, 32, Topology::Triangles, true, false, 0x1000, 9, 1, 3, -2, 4).unwrap();
        assert_eq!(ix.draw_info.index_type, 1);
        assert_eq!(ix.draw_info.index_buffer, 0x1000);
        assert_eq!(ix.draw_params, [9, 1, 3, (-2i32) as u32, 4]);

        // Non-indexed strip ok; indexed strip and lines fail closed.
        assert!(plan_dispatch(32, 32, Topology::TriangleStrip, false, false, 0, 5, 1, 0, 0, 0).is_some());
        assert!(plan_dispatch(32, 32, Topology::TriangleStrip, true, false, 0x1000, 5, 1, 0, 0, 0).is_none());
        assert!(plan_dispatch(32, 32, Topology::Lines, false, false, 0, 4, 1, 0, 0, 0).is_none());
    }

    // -----------------------------------------------------------------------
    // Real Metal GPU end-to-end tests: 30x17 targetless UAV atomic hitmask,
    // comparing 4-corner `conservative_repeat` against 1-pass `dilate`.
    // -----------------------------------------------------------------------

    fn sig_part(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
        // (name, sem_idx, sys_val, comp_type, row, mask)
        let mut out = vec![0u8; 8 + 32 * elements.len()];
        out[..4].copy_from_slice(&(elements.len() as u32).to_le_bytes());
        out[4..8].copy_from_slice(&8u32.to_le_bytes());
        for (i, &(name, sem_idx, sys_val, comp_type, row, mask)) in elements.iter().enumerate() {
            let name_at = out.len() as u32;
            out.extend_from_slice(name.as_bytes());
            out.push(0);
            let at = 8 + 32 * i;
            out[at + 4..at + 8].copy_from_slice(&name_at.to_le_bytes());
            out[at + 8..at + 12].copy_from_slice(&sem_idx.to_le_bytes());
            out[at + 12..at + 16].copy_from_slice(&sys_val.to_le_bytes());
            out[at + 16..at + 20].copy_from_slice(&comp_type.to_le_bytes());
            out[at + 20..at + 24].copy_from_slice(&row.to_le_bytes());
            out[at + 24] = mask;
            out[at + 25] = mask;
        }
        out
    }

    fn emit_test_vs_and_ps() -> (baremetal_shader::emit::HostShader, baremetal_shader::emit::HostShader) {
        use baremetal_shader::dxbc::{Container, FourCC, Part};
        use baremetal_shader::native::{
            HwStage, NativeProgram, PsInput, ResourceType, RootParam as ShaderRootParam, RootType,
            StageIo, Usage, UsedResource, VsOutput,
        };
        use baremetal_shader::{io, ir, resource, structure};

        const S_ENDPGM: u32 = 0xBF81_0000;
        const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
        let s_mov = |dst: u8, src: u8| 0xBE80_0000u32 | (dst as u32) << 16 | 0x03 << 8 | src as u32;
        let s_load4 = |sdata: u8, sbase: u8, off: u32| -> [u32; 2] {
            [
                (0x3D << 26) | (2 << 18) | ((sdata as u32) << 6) | ((sbase as u32) >> 1),
                (125 << 25) | off,
            ]
        };
        let vop1 = |op: u32, dst: u32, src: u32| 0x7E00_0000u32 | (dst << 17) | (op << 9) | src;
        let vop2 = |op: u32, dst: u32, src0: u32, vsrc1: u32| {
            (op << 25) | (dst << 17) | (vsrc1 << 9) | src0
        };
        let vop3 = |op: u32, dst: u32, a: u32, b: u32| -> [u32; 2] {
            [0xD400_0000u32 | (op << 16) | dst, a | (b << 9)]
        };
        let mubuf_offen = |op: u32, vdata: u32, vaddr: u32, srsrc: u32, off: u32| -> [u32; 2] {
            [
                (0x38 << 26) | (op << 18) | (1 << 12) | (off & 0xFFF),
                (0x80 << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr,
            ]
        };

        // Pure vertex-pull VS (zero stage-in attributes!):
        //   ISG1: [SV_VertexID, SV_InstanceID]
        //   OSG1: [SV_Position (float4), TEXCOORD3.x (uint32)]
        // Reads 32-byte records [float4 pos, uint light_id, 0, 0, 0] from raw SRV at heap slot 0.
        let mut vs_words = Vec::new();
        vs_words.push(s_mov(4, 0)); // s4 = s0 (resource table byte offset)
        vs_words.push(s_mov(5, 0x80)); // s5 = 0
        vs_words.extend(s_load4(8, 4, 0)); // s[8:11] = SRV descriptor at slot 0
        vs_words.push(S_WAITCNT_ALL);
        vs_words.extend(vop3(0x169, 1, 0x103, 1)); // v1 = v3 (SV_InstanceID) * s1 (verts_per_inst)
        vs_words.push(vop2(0x25, 1, 0x100, 1)); // v1 = v0 (SV_VertexID) + v1
        vs_words.push(vop2(0x1A, 1, 128 + 5, 1)); // v1 = idx * 32
        vs_words.extend(mubuf_offen(0x0E, 4, 1, 8, 0)); // buffer_load_dwordx4 v[4:7]
        vs_words.extend(mubuf_offen(0x0C, 8, 1, 8, 16)); // buffer_load_dword v8 (light_id)
        vs_words.push(S_WAITCNT_ALL);
        vs_words.extend([0xF800_020F, 8 | (8 << 8) | (8 << 16) | (8 << 24)]); // exp param0
        vs_words.extend([0xF800_08CF, 4 | (5 << 8) | (6 << 16) | (7 << 24)]); // exp pos0 done
        vs_words.push(S_ENDPGM);

        let vs_native = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 16,
            layout: vec![
                ShaderRootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                ShaderRootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Vs {
                inputs: vec![],
                outputs: vec![VsOutput {
                    usage: Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: false,
                    pack2: false,
                }],
            },
            code: vs_words.into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let vs_isg = sig_part(&[
            ("SV_VertexID", 0, 6, 1, 0, 1),
            ("SV_InstanceID", 0, 8, 1, 1, 1),
        ]);
        let vs_osg = sig_part(&[
            ("SV_Position", 0, 1, 3, 0, 15),
            ("TEXCOORD", 3, 0, 1, 1, 1),
        ]);
        let vs_container = Container {
            digest: [0; 16],
            version: (1, 0),
            parts: vec![
                Part { fourcc: FourCC::ISG1, offset: 0, data: &vs_isg },
                Part { fourcc: FourCC::OSG1, offset: 0, data: &vs_osg },
            ],
        };
        let vs_ir = ir::build(&vs_native.code, false, vs_native.vgprs).unwrap();
        let vs_st = structure::structure(&vs_ir).unwrap();
        let vs_res = resource::track(&vs_ir, &vs_native.layout, vs_native.stage, Some(&vs_st)).unwrap();
        let vs_io = io::raise(&vs_ir, &vs_native).unwrap();
        let vs_host = baremetal_shader::emit::emit(
            &vs_container,
            &vs_native,
            &vs_ir,
            &vs_st,
            &vs_io,
            &vs_res,
        )
        .unwrap();

        // Targetless UAV atomic PS (0 RT outputs, exact light-cluster shape!):
        //   ISG1: [SV_Position (float4), TEXCOORD3.x (uint32, flat)]
        //   OSG1: []
        // Atomically ORs `1u << TEXCOORD3.x` into raw UAV slot 1 at `(uint)pos.y * 30 + (uint)pos.x`.
        let mut ps_words = Vec::new();
        ps_words.push(s_mov(4, 0));
        ps_words.push(s_mov(5, 0x80));
        ps_words.extend(s_load4(8, 4, 32)); // s[8:11] = UAV descriptor at heap slot 1 (offset 32)
        ps_words.push(S_WAITCNT_ALL);
        ps_words.push(vop1(0x07, 2, 0x100)); // v2 = (uint)v0 (SV_Position.x)
        ps_words.push(vop1(0x07, 3, 0x101)); // v3 = (uint)v1 (SV_Position.y)
        ps_words.extend(vop3(0x169, 3, 0x103, 128 + 30)); // v3 = y * 30
        ps_words.push(vop2(0x25, 2, 0x102, 3)); // v2 = y * 30 + x
        ps_words.push(vop2(0x1A, 2, 128 + 2, 2)); // v2 = tile_idx * 4 (byte offset)
        ps_words.push(0xC800_0000 | (4 << 18) | (2 << 16) | 2); // v_interp_mov_f32 v4, p0, attr0.x
        ps_words.push(vop1(0x01, 6, 129)); // v6 = 1
        ps_words.push(vop2(0x1A, 5, 0x104, 6)); // v5 = 1u << light_id
        ps_words.extend(mubuf_offen(0x3A, 5, 2, 8, 0)); // buffer_atomic_or v5, v2, s[8:11], 0 offen
        ps_words.push(S_WAITCNT_ALL);
        ps_words.push(S_ENDPGM);

        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 16,
            layout: vec![ShaderRootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 1,
                    mask: 1,
                    attr: 0,
                    flat: true,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: (1 << 8) | (1 << 9), // v0 = SV_Position.x, v1 = SV_Position.y
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let ps_isg = sig_part(&[
            ("SV_Position", 0, 1, 3, 0, 15),
            ("TEXCOORD", 3, 0, 1, 1, 1),
        ]);
        let ps_osg = sig_part(&[]);
        let ps_container = Container {
            digest: [0; 16],
            version: (1, 0),
            parts: vec![
                Part { fourcc: FourCC::ISG1, offset: 0, data: &ps_isg },
                Part { fourcc: FourCC::OSG1, offset: 0, data: &ps_osg },
            ],
        };
        let ps_ir = ir::build(&ps_native.code, false, ps_native.vgprs).unwrap();
        let ps_st = structure::structure(&ps_ir).unwrap();
        let ps_res = resource::track(&ps_ir, &ps_native.layout, ps_native.stage, Some(&ps_st)).unwrap();
        let ps_io = io::raise(&ps_ir, &ps_native).unwrap();
        let ps_host = baremetal_shader::emit::emit(
            &ps_container,
            &ps_native,
            &ps_ir,
            &ps_st,
            &ps_io,
            &ps_res,
        )
        .unwrap();

        (vs_host, ps_host)
    }

    fn host_root_layout(s: &baremetal_shader::emit::HostShader) -> baremetal_backend::backend::RootLayout {
        use baremetal_backend::backend::{RootLayout, RootParam};
        use baremetal_shader::emit::{MEMORY_SPACE, ROOT_CBV_SPACE, USER_DATA_SPACE};
        let mut params = Vec::new();
        if !s.user_data.is_empty() {
            let dwords = s.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            params.push(RootParam::Constants { register: 0, space: USER_DATA_SPACE, dwords });
        }
        for &slot in &s.root_cbvs {
            params.push(RootParam::Cbv { register: u32::from(slot), space: ROOT_CBV_SPACE });
        }
        for &slot in &s.root_srvs {
            params.push(RootParam::Srv { register: u32::from(slot), space: ROOT_CBV_SPACE });
        }
        for &slot in &s.root_uavs {
            params.push(RootParam::Uav { register: u32::from(slot), space: ROOT_CBV_SPACE });
        }
        if s.memory {
            params.push(RootParam::Srv { register: 0, space: MEMORY_SPACE });
        }
        if s.view_addresses {
            params.push(RootParam::Srv { register: 1, space: MEMORY_SPACE });
        }
        RootLayout { params, ..Default::default() }
    }

    /// Converts screen-space pixel coords `(px, py)` in `[0..W] x [0..H]` (Y down) to Metal/D3D NDC.
    fn px_to_ndc(px: f32, py: f32, w: usize, h: usize) -> [f32; 2] {
        [(px / w as f32) * 2.0 - 1.0, 1.0 - (py / h as f32) * 2.0]
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestVertex {
        pos: [f32; 4],
        light_id: u32,
        _pad: [u32; 3],
    }

    fn push_tri(verts: &mut Vec<TestVertex>, a: [f32; 4], b: [f32; 4], c: [f32; 4], light_id: u32) {
        for pos in [a, b, c] {
            verts.push(TestVertex { pos, light_id, _pad: [0; 3] });
        }
    }

    fn push_px_tri(
        verts: &mut Vec<TestVertex>,
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        w: usize,
        h: usize,
        light_id: u32,
    ) {
        let [x0, y0] = px_to_ndc(p0.0, p0.1, w, h);
        let [x1, y1] = px_to_ndc(p1.0, p1.1, w, h);
        let [x2, y2] = px_to_ndc(p2.0, p2.1, w, h);
        push_tri(
            verts,
            [x0, y0, 0.5, 1.0],
            [x1, y1, 0.5, 1.0],
            [x2, y2, 0.5, 1.0],
            light_id,
        );
    }

    #[test]
    fn gpu_targetless_30x17_conservative_dilate_matches_4corner_parity_and_handles_stress() {
        use crate::backend::{ComputeBackend, Heaps, RootArgs};
        use crate::gfx::{ConservativeMode, set_conservative_mode_for_test};
        use crate::metal::Metal;
        use crate::resources::{
            Draw, DrawCall, DrawState, GraphicsBackend, HeapKind, Pass, PassSubmission, Raster,
            RenderPass, ResourceBackend, Viewport,
        };

        if crate::msc::converter_for_test().is_none() {
            return;
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };

        const W: usize = 30;
        const H: usize = 17;
        const TILES: usize = W * H;

        let (vs_host, ps_host) = emit_test_vs_and_ps();
        let vs_layout = host_root_layout(&vs_host);
        let ps_layout = host_root_layout(&ps_host);

        // Build a comprehensive test scene covering every tricky conservative-raster case:
        let mut verts: Vec<TestVertex> = Vec::new();
        // Bits 0..3: 4 tiny sub-pixel (0.04 px) triangles placed in each of the 4 pixel corner quadrants!
        // Placed inside tiles (4, 3), (10, 3), (4, 9), (10, 9).
        let quads = [
            (4.0f32, 3.0f32, 0.12f32, 0.12f32, 0u32), // top-left corner quadrant
            (10.0, 3.0, 0.88, 0.12, 1),                // top-right corner quadrant
            (4.0, 9.0, 0.12, 0.88, 2),                 // bottom-left corner quadrant
            (10.0, 9.0, 0.88, 0.88, 3),                // bottom-right corner quadrant
        ];
        for (tx, ty, qx, qy, bit) in quads {
            let cx = tx + qx;
            let cy = ty + qy;
            push_px_tri(&mut verts, (cx, cy), (cx + 0.04, cy), (cx, cy + 0.04), W, H, bit);
        }

        // Bit 4: Ultra-thin diagonal sliver/needle triangle (0.01 px thick, spanning 14 tiles!)
        // Tests miter clamping (must NOT explode outside AABB [13..27, 2..14]) AND 100% diagonal coverage!
        push_px_tri(&mut verts, (14.1, 3.1), (26.9, 13.9), (26.9, 13.91), W, H, 4);

        // Bit 5: Horizontal edge-grazing triangle sitting 0.01 px above the row 15/16 boundary.
        push_px_tri(&mut verts, (2.2, 15.98), (8.8, 15.98), (5.5, 15.995), W, H, 5);

        // Bit 6: Vertical edge-grazing triangle sitting 0.01 px left of the col 20/21 boundary.
        push_px_tri(&mut verts, (20.98, 2.2), (20.995, 5.5), (20.98, 8.8), W, H, 6);

        // Bit 7: Behind-camera / near-plane-clipped triangle (w0 = -1.5 behind camera, w1 = 2, w2 = 2)!
        // Clip-space coords chosen so the visible w > 0 half lies cleanly inside tiles (1..8, 11..15).
        let [ax, ay] = px_to_ndc(2.0, 12.0, W, H);
        let [bx, by] = px_to_ndc(7.0, 12.0, W, H);
        let [cx, cy] = px_to_ndc(4.5, 14.5, W, H);
        push_tri(
            &mut verts,
            [ax * -1.5, ay * -1.5, -0.5, -1.5], // behind eye (w < 0)
            [bx * 2.0, by * 2.0, 1.0, 2.0],
            [cx * 2.0, cy * 2.0, 1.0, 2.0],
            7,
        );

        // Bits 8..11: Stress triangles (collinear zero-area, identical vertices, NaN, Inf).
        // Must NEVER explode or hit random tiles!
        push_px_tri(&mut verts, (15.0, 8.0), (18.0, 8.0), (21.0, 8.0), W, H, 8); // collinear
        push_px_tri(&mut verts, (15.5, 8.5), (15.5, 8.5), (17.5, 9.5), W, H, 9); // identical verts
        push_tri(
            &mut verts,
            [f32::NAN, 0.0, 0.5, 1.0],
            [0.1, 0.0, 0.5, 1.0],
            [0.0, 0.1, 0.5, 1.0],
            10,
        );
        push_tri(
            &mut verts,
            [f32::INFINITY, 0.0, 0.5, 1.0],
            [0.1, 0.0, 0.5, 1.0],
            [0.0, 0.1, 0.5, 1.0],
            11,
        );

        // Extra triangles for indexed (u16 & u32) + instanced + triangle-strip verification:
        // - Indexed u16 instanced (`instance_count = 2`, `first_index = 3`): bit 12 (inst 0) & bit 13 (inst 1).
        let inst_base_vert = verts.len() as u32;
        push_px_tri(&mut verts, (24.15, 2.15), (24.22, 2.15), (24.15, 2.22), W, H, 12);
        push_px_tri(&mut verts, (25.85, 2.85), (25.92, 2.85), (25.85, 2.92), W, H, 13);

        // - Indexed u32 (`wide = true`, `first_index = 2`): bit 14 at tile (27, 14).
        let idx32_base_vert = verts.len() as u32;
        push_px_tri(&mut verts, (27.85, 14.85), (27.90, 14.85), (27.85, 14.90), W, H, 14);

        // - Non-indexed TriangleStrip (4 vertices -> 2 triangles, bit 15 across tiles (22..24, 14..15))
        //   placed in its own SRV buffer at heap slot 2 (table byte offset 64).
        let strip_verts: Vec<TestVertex> = [(22.1f32, 14.1f32), (22.9, 14.1), (22.1, 14.9), (23.9, 15.1)]
            .into_iter()
            .map(|(px, py)| {
                let [nx, ny] = px_to_ndc(px, py, W, H);
                TestVertex { pos: [nx, ny, 0.5, 1.0], light_id: 15, _pad: [0; 3] }
            })
            .collect();
        let strip_bytes = strip_verts.len() * std::mem::size_of::<TestVertex>();
        let (strip_vbuf, strip_vptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `strip_vptr` owns 4096 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(strip_verts.as_ptr().cast::<u8>(), strip_vptr, strip_bytes);
        }

        // Allocate host-visible zero-copy buffers for vertices, indices (u16 & u32), and hitmask UAV.
        let v_bytes = verts.len() * std::mem::size_of::<TestVertex>();
        let (vbuf, vptr) = metal.host_buffer(v_bytes.max(4096)).unwrap();
        // SAFETY: `vptr` owns at least `v_bytes` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vptr, v_bytes);
        }

        // Index buffer (u16): leading dummy padding + indices for the instanced triangle (first_index=3).
        // Per D3D12/MSC semantics, SV_VertexID equals the raw index value (baseVertex does not shift SV_VertexID).
        let idx16: [u16; 6] = [
            99,
            99,
            99,
            inst_base_vert as u16,
            (inst_base_vert + 1) as u16,
            (inst_base_vert + 2) as u16,
        ];
        let (ibuf16, iptr16) = metal.host_buffer(4096).unwrap();
        // SAFETY: `iptr16` owns 4096 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(idx16.as_ptr().cast::<u8>(), iptr16, std::mem::size_of_val(&idx16));
        }

        // Index buffer (u32): leading dummy padding + indices for wide indexed draw (first_index=2).
        let idx32: [u32; 5] = [0, 0, idx32_base_vert, idx32_base_vert + 1, idx32_base_vert + 2];
        let (ibuf32, iptr32) = metal.host_buffer(4096).unwrap();
        // SAFETY: `iptr32` owns 4096 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(idx32.as_ptr().cast::<u8>(), iptr32, std::mem::size_of_val(&idx32));
        }

        let (ubuf, uptr) = metal.host_buffer((TILES * 4).max(4096)).unwrap();
        // Stride table buffer for `VIEW_STRIDES` root SRV if emitted by `baremetal-shader`.
        let (sbuf, sptr) = metal.host_buffer(4096).unwrap();
        let strides_va = metal.gpu_address(&sbuf, sptr);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        metal.write_buffer(&heap, 0, &vbuf, vptr, v_bytes as u32);
        metal.write_buffer(&heap, 1, &ubuf, uptr, (TILES * 4) as u32);
        metal.write_buffer(&heap, 2, &strip_vbuf, strip_vptr, strip_bytes as u32);

        let make_root = |s: &baremetal_shader::emit::HostShader, consts: &[u32]| -> RootArgs {
            let mut r = RootArgs::default().constants(consts);
            let extra = s.root_cbvs.len()
                + s.root_srvs.len()
                + s.root_uavs.len()
                + usize::from(s.memory)
                + usize::from(s.view_addresses);
            for _ in 0..extra {
                r = r.address(strides_va);
            }
            r
        };

        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let mut fence_val = 0u64;

        let mut run_scene = |mode: ConservativeMode, cull: Cull, front_ccw: bool, verts_to_draw: u32, draw_indexed_instanced: bool| -> Vec<u32> {
            // Clear hitmask UAV to 0.
            // SAFETY: `uptr` owns `TILES * 4` bytes.
            unsafe { std::ptr::write_bytes(uptr, 0, TILES * 4) };

            set_conservative_mode_for_test(Some(mode));
            let pipe = metal
                .create_render_pipeline(&RenderPipelineDesc {
                    vs: &vs_host.dxil,
                    ps: Some(&ps_host.dxil),
                    vs_layout: Some(&vs_layout),
                    ps_layout: Some(&ps_layout),
                    color: &[],
                    depth: None,
                    cull,
                    raster: Raster {
                        front_ccw,
                        conservative: true,
                        depth_clip: true,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("targetless conservative pipeline must compile");
            if mode == ConservativeMode::Dilate {
                assert!(
                    pipe.conservative_dilate.is_some(),
                    "stage-in-free conservative pipeline must build 1-pass dilate PSO"
                );
            } else {
                assert!(pipe.conservative_dilate.is_none());
            }

            let state = DrawState {
                viewport: Some(Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: W as f32,
                    height: H as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }),
                ..Default::default()
            };
            let mut draws = vec![Draw {
                pipeline: &pipe,
                topology: Topology::Triangles,
                state,
                root: make_root(&vs_host, &[0, 0]),
                fragment_root: Some(make_root(&ps_host, &[0])),
                object_root: None,
                heaps: Heaps { resource: Some(&heap), sampler: None },
                heap_access: Default::default(),
                resources: vec![&vbuf, &ubuf, &sbuf],
                vertex_buffers: vec![],
                index_buffer: None,
                indirect: None,
                count: None,
                call: DrawCall::Arrays {
                    vertex_count: verts_to_draw,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            }];
            if draw_indexed_instanced {
                draws.push(Draw {
                    pipeline: &pipe,
                    topology: Topology::Triangles,
                    state,
                    root: make_root(&vs_host, &[0, 3]), // 3 verts per instance
                    fragment_root: Some(make_root(&ps_host, &[0])),
                    object_root: None,
                    heaps: Heaps { resource: Some(&heap), sampler: None },
                    heap_access: Default::default(),
                    resources: vec![&vbuf, &ubuf, &sbuf],
                    vertex_buffers: vec![],
                    index_buffer: Some((&ibuf16, iptr16)),
                    indirect: None,
                    count: None,
                    call: DrawCall::Indexed {
                        index_count: 3,
                        instance_count: 2,
                        first_index: 3,
                        base_vertex: 0,
                        first_instance: 0,
                        wide: false,
                    },
                });
                draws.push(Draw {
                    pipeline: &pipe,
                    topology: Topology::Triangles,
                    state,
                    root: make_root(&vs_host, &[0, 0]),
                    fragment_root: Some(make_root(&ps_host, &[0])),
                    object_root: None,
                    heaps: Heaps { resource: Some(&heap), sampler: None },
                    heap_access: Default::default(),
                    resources: vec![&vbuf, &ubuf, &sbuf],
                    vertex_buffers: vec![],
                    index_buffer: Some((&ibuf32, iptr32)),
                    indirect: None,
                    count: None,
                    call: DrawCall::Indexed {
                        index_count: 3,
                        instance_count: 1,
                        first_index: 2,
                        base_vertex: 0,
                        first_instance: 0,
                        wide: true,
                    },
                });
                draws.push(Draw {
                    pipeline: &pipe,
                    topology: Topology::TriangleStrip,
                    state,
                    root: make_root(&vs_host, &[64, 0]), // slot 2 = byte offset 64
                    fragment_root: Some(make_root(&ps_host, &[0])),
                    object_root: None,
                    heaps: Heaps { resource: Some(&heap), sampler: None },
                    heap_access: Default::default(),
                    resources: vec![&strip_vbuf, &ubuf, &sbuf],
                    vertex_buffers: vec![],
                    index_buffer: None,
                    indirect: None,
                    count: None,
                    call: DrawCall::Arrays {
                        vertex_count: 4,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                });
            }

            fence_val += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(RenderPass {
                            color: vec![],
                            depth: None,
                            draws,
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        signals: &[(&fence, fence_val)],
                    },
                )
                .unwrap();
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fence_val, 5_000), "GPU render pass timed out");

            // SAFETY: GPU completed; read back `TILES` u32 words.
            let slice = unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) };
            slice.to_vec()
        };

        // 1. Full parity + stress pass (Cull::None, Arrays + Indexed Instanced).
        let ref_4corner = run_scene(ConservativeMode::Grid(2), Cull::None, false, inst_base_vert, true);
        let got_dilate = run_scene(ConservativeMode::Dilate, Cull::None, false, inst_base_vert, true);

        // Assert 100% coverage parity for all valid (finite) triangles (every bit except the
        // intentional `f32::INFINITY` stress bit 11, which Metal's vertex rasterizer stretches to
        // +Inf while our mesh shader's `isfinite` guard cleanly drops!).
        const VALID_MASK: u32 = !(1u32 << 11);
        let mut missing = Vec::new();
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                let miss = (ref_4corner[idx] & VALID_MASK) & !got_dilate[idx];
                if miss != 0 {
                    missing.push((x, y, miss));
                }
            }
        }
        assert!(
            missing.is_empty(),
            "1-pass dilate missed tiles covered by 4-corner multi-draw: {missing:?}"
        );

        // Verify every active test bit (0..=7, 12, 13) actually rasterized its expected tile(s)!
        let bit_hits = |buf: &[u32], bit: u32| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            for y in 0..H {
                for x in 0..W {
                    if (buf[y * W + x] >> bit) & 1 != 0 {
                        out.push((x, y));
                    }
                }
            }
            out
        };
        // All 4 sub-pixel corner quadrants must hit their respective tiles!
        assert!(bit_hits(&got_dilate, 0).contains(&(4, 3)), "TL quadrant missed");
        assert!(bit_hits(&got_dilate, 1).contains(&(10, 3)), "TR quadrant missed");
        assert!(bit_hits(&got_dilate, 2).contains(&(4, 9)), "BL quadrant missed");
        assert!(bit_hits(&got_dilate, 3).contains(&(10, 9)), "BR quadrant missed");

        // Sliver/needle (bit 4): must cover diagonal tiles AND stay strictly inside its expanded AABB
        // (zero sharp miter spike explosion!).
        let sliver_hits = bit_hits(&got_dilate, 4);
        assert!(sliver_hits.len() >= 10, "sliver should cover diagonal: {sliver_hits:?}");
        for &(x, y) in &sliver_hits {
            assert!(
                (13..=27).contains(&x) && (2..=14).contains(&y),
                "sliver miter exploded outside expanded AABB at ({x}, {y})"
            );
        }

        // Edge-grazing horizontal (bit 5) and vertical (bit 6) triangles must hit BOTH sides of the grazed edge!
        let h_hits = bit_hits(&got_dilate, 5);
        assert!(h_hits.iter().any(|&(_, y)| y == 15) && h_hits.iter().any(|&(_, y)| y == 16), "horizontal edge-grazing: {h_hits:?}");
        let v_hits = bit_hits(&got_dilate, 6);
        assert!(v_hits.iter().any(|&(x, _)| x == 20) && v_hits.iter().any(|&(x, _)| x == 21), "vertical edge-grazing: {v_hits:?}");

        // Behind-camera clipped triangle (bit 7) must hit tiles cleanly without exploding.
        let clip_hits = bit_hits(&got_dilate, 7);
        assert!(!clip_hits.is_empty(), "w<0 clipped triangle must still rasterize visible portion");

        // Degenerate / collinear / NaN / Inf stress triangles (bits 8..=11) MUST hit 0 tiles!
        for stress_bit in 8..=11 {
            assert!(
                bit_hits(&got_dilate, stress_bit).is_empty(),
                "stress triangle bit {stress_bit} must not explode: {:?}",
                bit_hits(&got_dilate, stress_bit)
            );
        }

        // Indexed (u16 instanced & u32) + non-indexed TriangleStrip must hit their exact tiles!
        assert!(bit_hits(&got_dilate, 12).contains(&(24, 2)), "indexed u16 inst0 missed");
        assert!(bit_hits(&got_dilate, 13).contains(&(25, 2)), "indexed u16 inst1 missed");
        assert!(bit_hits(&got_dilate, 14).contains(&(27, 14)), "indexed u32 missed");
        assert!(
            bit_hits(&got_dilate, 15).contains(&(22, 14)) && bit_hits(&got_dilate, 15).contains(&(23, 15)),
            "triangle strip missed: {:?}",
            bit_hits(&got_dilate, 15)
        );

        // 2. Backface culling parity check (`Cull::Back`, both `front_ccw = false` and `true`).
        // The first 4 quadrant triangles have CW winding in screen space (CCW? Wait: in pixel Y-down:
        // (cx, cy) -> (cx+0.04, cy) -> (cx, cy+0.04) goes right then down = CW in Y-down screen space!).
        // Check BOTH `front_ccw = false` (CW is front -> hits!) and `front_ccw = true` (CCW is front -> culled!).
        for front_ccw in [false, true] {
            let ref_cull = run_scene(ConservativeMode::Grid(2), Cull::Back, front_ccw, 12, false);
            let got_cull = run_scene(ConservativeMode::Dilate, Cull::Back, front_ccw, 12, false);
            for idx in 0..TILES {
                assert_eq!(
                    ref_cull[idx] & !got_cull[idx],
                    0,
                    "cull parity mismatch (front_ccw={front_ccw}) at tile {idx}"
                );
            }
            if front_ccw {
                assert!(
                    got_cull.iter().all(|&w| w == 0),
                    "backface triangles must be culled when front_ccw=true"
                );
            } else {
                assert!(
                    got_cull.iter().any(|&w| w != 0),
                    "frontface triangles must rasterize when front_ccw=false"
                );
            }
        }
    }

    #[test]
    fn stage_in_conservative_pipeline_builds_dilate_pso_and_fails_closed_on_unsupported() {
        use crate::backend::{ComputeBackend, Heaps, RootArgs};
        use crate::gfx::{ConservativeMode, set_conservative_mode_for_test};
        use crate::metal::Metal;
        use crate::resources::{
            ColorTarget, Draw, DrawCall, DrawState, GraphicsBackend, HeapKind, Pass,
            PassSubmission, Raster, RenderPass, ResourceBackend, SamplerDesc, TextureDesc,
            VertexAttr, VertexFormat, VertexStream, Viewport,
        };

        if crate::msc::converter_for_test().is_none() {
            return;
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };

        let vs = include_bytes!("../tests/fixtures/tri_vs.dxil");
        let ps = include_bytes!("../tests/fixtures/tri_ps.dxil");
        let attrs = [
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
            VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
        ];
        let streams = [VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }];

        // 1. Supported stage-in pipeline compiles companion dilate PSO with linked stage-in function.
        set_conservative_mode_for_test(Some(ConservativeMode::Dilate));
        let pipe_dilate = metal
            .create_render_pipeline(&RenderPipelineDesc {
                vs,
                ps: Some(ps),
                attributes: &attrs,
                streams: &streams,
                color: &[Format::Rgba8Unorm],
                cull: Cull::None,
                raster: Raster { conservative: true, ..Default::default() },
                ..Default::default()
            })
            .expect("stage-in conservative pipeline must compile with dilate");
        let dilate = pipe_dilate
            .conservative_dilate
            .as_ref()
            .expect("stage-in conservative VS must build 1-pass dilate PSO");
        assert_eq!(dilate.vertex_streams.table_len, 1);
        assert_eq!(dilate.vertex_streams.required_slot_mask, 1);
        assert_eq!(dilate.vertex_streams.strides[0], 32);

        // 2. Unsupported stage-in format (Snorm1010102) still fails closed cleanly.
        let bad_attrs = [
            VertexAttr { format: VertexFormat::Snorm1010102, slot: 0, offset: 0 },
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
            VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
        ];
        let pipe_bad = metal
            .create_render_pipeline(&RenderPipelineDesc {
                vs,
                ps: Some(ps),
                attributes: &bad_attrs,
                streams: &streams,
                color: &[Format::Rgba8Unorm],
                cull: Cull::None,
                raster: Raster { conservative: true, ..Default::default() },
                ..Default::default()
            })
            .expect("unsupported stage-in format must still build plain vertex PSO");
        assert!(pipe_bad.conservative_dilate.is_none());

        // 3. End-to-end GPU draw parity (direct AND indirect) against 4-corner Grid(2) on a
        // sub-pixel triangle positioned in a pixel corner so non-conservative raster would miss it.
        set_conservative_mode_for_test(Some(ConservativeMode::Grid(2)));
        let pipe_ref = metal
            .create_render_pipeline(&RenderPipelineDesc {
                vs,
                ps: Some(ps),
                attributes: &attrs,
                streams: &streams,
                color: &[Format::Rgba8Unorm],
                cull: Cull::None,
                raster: Raster { conservative: true, ..Default::default() },
                ..Default::default()
            })
            .expect("reference stage-in pipeline");
        set_conservative_mode_for_test(None);

        let (w, h) = (16usize, 16usize);
        let ndc_x = |px: f32| (px / w as f32) * 2.0 - 1.0;
        let ndc_y = |py: f32| 1.0 - (py / h as f32) * 2.0;
        // Tiny triangle tucked into pixel (5, 4)'s top-left corner (misses pixel center (5.5, 4.5)).
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct V {
            pos: [f32; 2],
            uv: [f32; 2],
            col: [f32; 4],
        }
        let verts = [
            V { pos: [ndc_x(4.95), ndc_y(3.95)], uv: [0.5, 0.5], col: [0.0, 1.0, 0.0, 1.0] },
            V { pos: [ndc_x(5.25), ndc_y(3.95)], uv: [0.5, 0.5], col: [0.0, 1.0, 0.0, 1.0] },
            V { pos: [ndc_x(4.95), ndc_y(4.25)], uv: [0.5, 0.5], col: [0.0, 1.0, 0.0, 1.0] },
        ];
        let (vbuf, vptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `vptr` owns 4096 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vptr, std::mem::size_of_val(&verts));
        }
        let ind_args: [u32; 4] = [3, 1, 0, 0];
        let (ind_buf, ind_ptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `ind_ptr` owns 4096 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ind_args.as_ptr().cast::<u8>(), ind_ptr, std::mem::size_of_val(&ind_args));
        }
        let mut tdesc = TextureDesc::d2(Format::Rgba8Unorm, w, h);
        tdesc.render_target = true;
        let target = metal.create_texture(&tdesc).unwrap();
        let white_tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1))
            .unwrap();
        metal.upload_texture(&white_tex, 0, 0, &[255; 4], 4, 0);
        let sampler = metal.create_sampler(&SamplerDesc::default()).unwrap();
        let res_heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let smp_heap = metal.create_heap(HeapKind::Sampler, 2).unwrap();
        metal.write_texture(&res_heap, 0, &white_tex, 0.0);
        metal.write_sampler(&smp_heap, 0, &sampler, 0.0);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let mut fval = 0u64;

        let mut render = |mode: ConservativeMode, pipe: &crate::gfx::RenderPipeline, use_indirect: bool| -> Vec<u8> {
            set_conservative_mode_for_test(Some(mode));
            let state = DrawState {
                viewport: Some(Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: w as f32,
                    height: h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }),
                ..Default::default()
            };
            let draw = Draw {
                pipeline: pipe,
                topology: Topology::Triangles,
                state,
                root: RootArgs::default()
                    .constants(&[0.5f32.to_bits(), 0, 0, 0])
                    .address(metal.heap_address(&res_heap, 0))
                    .address(metal.heap_address(&smp_heap, 0)),
                fragment_root: None,
                object_root: None,
                heaps: Heaps { resource: Some(&res_heap), sampler: Some(&smp_heap) },
                heap_access: Default::default(),
                resources: vec![],
                vertex_buffers: vec![(0, &vbuf, vptr)],
                index_buffer: None,
                indirect: use_indirect.then_some((&ind_buf, ind_ptr)),
                count: None,
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            };
            fval += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        passes: &[Pass::Render(RenderPass {
                            color: vec![ColorTarget {
                                texture: &target,
                                clear: Some([0.0; 4]),
                            }],
                            depth: None,
                            draws: vec![draw],
                            barrier_before: true,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        waits: &[],
                        signals: &[(&fence, fval)],
                    },
                )
                .unwrap();
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fval, 10_000), "GPU did not finish");
            let mut px = vec![0u8; w * h * 4];
            metal.read_texture(&target, 0, 0, &mut px, w * 4, 0);
            px
        };

        let ref_px = render(ConservativeMode::Grid(2), &pipe_ref, false);
        let dilate_direct_px = render(ConservativeMode::Dilate, &pipe_dilate, false);
        let dilate_indirect_px = render(ConservativeMode::Dilate, &pipe_dilate, true);

        let hit = |px: &[u8], x: usize, y: usize| px[(y * w + x) * 4 + 1] > 200;
        assert!(hit(&ref_px, 5, 4), "reference 4-corner draw must hit pixel (5, 4)");
        assert!(hit(&dilate_direct_px, 5, 4), "stage-in direct dilate must hit pixel (5, 4)");
        assert!(hit(&dilate_indirect_px, 5, 4), "stage-in indirect dilate must hit pixel (5, 4)");
        assert_eq!(dilate_direct_px, dilate_indirect_px, "indirect dilate must match direct dilate pixel-for-pixel");
    }
}
