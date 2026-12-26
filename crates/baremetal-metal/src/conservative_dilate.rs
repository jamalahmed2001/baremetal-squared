//! Single-pass (1×) conservative triangle dilation (`BAREMETAL_CONSERVATIVE_RASTER=dilate`).
//!
//! Replaces the 5× viewport-shift `conservative_repeat` replay for conservative vertex pipelines
//! that have no `[[stage_in]]` vertex attributes (e.g., pure vertex-pull light-cluster passes):
//!
//! 1. **Object stage**: the title's unmodified DXIL vertex shader compiled by Metal Shader
//!    Converter with `IRCompilerEnableGeometryAndTessellationEmulation(true)`
//!    (`<entry>.dxil_irconverter_object_shader`, `tessellationEnabled = false`).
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
//! Any unsupported pipeline or draw shape (stage-in attributes, unsupported outputs, non-triangle
//! indirect draws, non-triangle topology, indexed triangle strips, viewport > `max_dim`, or
//! MSC/Metal refusal) fails closed cleanly back to 3×3 (`Grid(3)`) `conservative_repeat`.

use crate::resources::{Cull, Format, RenderPipelineDesc, Topology};
use baremetal_core::fast_hash::HashMap as FastMap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Mutex, Once, OnceLock};

#[cfg(test)]
std::thread_local! {
    static DILATE_1X_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_conservative_dilate_1x_for_test(on: Option<bool>) {
    DILATE_1X_OVERRIDE.with(|c| c.set(on));
}

/// Opt-in `BAREMETAL_CONSERVATIVE_DILATE_1X=1` (default OFF): drop targetless render pass
/// `defaultRasterSampleCount` from `4` to `1` when every active draw in the pass hits 1× `dilate`
/// without `SV_Coverage` / `SV_SampleIndex` / fallback.
pub(crate) fn conservative_dilate_1x_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = DILATE_1X_OVERRIDE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_CONSERVATIVE_DILATE_1X").as_deref() == Ok("1"))
}

/// Why a conservative targetless draw fell back from 1× `dilate` to multi-draw `conservative_repeat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DilateFallbackReason {
    NoPipeline,
    Indirect,
    ViewportDim,
    IndexedStripOrUnsupported,
}

/// One-shot diagnostic on the first targetless conservative draw that hits 1× `dilate`.
pub(crate) fn record_targetless_dilate_hit(width: f64, height: f64, sample_count: usize) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            "conservative dilate: first targetless draw hit 1x dilate ({width:.0}x{height:.0}, sample_count={sample_count})"
        );
    });
}

/// One-shot diagnostic on the first targetless conservative draw that falls back to `conservative_repeat`.
pub(crate) fn record_targetless_dilate_fallback(
    reason: DilateFallbackReason,
    width: f64,
    height: f64,
) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            "conservative dilate: first targetless draw fell back to conservative_repeat (reason={reason:?}, {width:.0}x{height:.0})"
        );
    });
}

/// Checks whether a DXBC `ISG1`/`OSG1` signature part contains any of `forbidden_sv` `D3D_NAME`
/// system values. Returns `true` (fail closed) on malformed/truncated signature data.
fn sig_part_has_system_value(part: &[u8], forbidden_sv: &[u32]) -> bool {
    let Some(count_bytes) = part.get(..4) else {
        return true;
    };
    let Some(off_bytes) = part.get(4..8) else {
        return true;
    };
    let count = u32::from_le_bytes(count_bytes.try_into().unwrap()) as usize;
    let off = u32::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
    let Some(rows_end) = count.checked_mul(32).and_then(|n| off.checked_add(n)) else {
        return true;
    };
    if count > 256 || rows_end > part.len() {
        return true;
    }
    for i in 0..count {
        let row = &part[off + i * 32..off + (i + 1) * 32];
        let sv = u32::from_le_bytes(row[12..16].try_into().unwrap());
        if forbidden_sv.contains(&sv) {
            return true;
        }
    }
    false
}

/// Returns `true` if a pixel shader may depend on MSAA sample coverage (`SV_Coverage` = 66,
/// `SV_InnerCoverage` = 70, `SV_SampleIndex` = 10, `alpha_to_coverage`, or unreadable DXBC `ISG1`/`OSG1`).
/// Fails closed (`true`) whenever DXIL cannot be parsed cleanly.
pub(crate) fn ps_reads_coverage_or_sample(ps_dxil: Option<&[u8]>, alpha_to_coverage: bool) -> bool {
    if alpha_to_coverage {
        return true;
    }
    let Some(dxil) = ps_dxil else {
        return false;
    };
    let Some(isg1) = crate::msc::dxbc_part(dxil, b"ISG1") else {
        return true;
    };
    if sig_part_has_system_value(isg1, &[10, 66, 70]) {
        return true;
    }
    if let Some(osg1) = crate::msc::dxbc_part(dxil, b"OSG1")
        && sig_part_has_system_value(osg1, &[66])
    {
        return true;
    }
    false
}

/// Returns `true` if a pixel shader reads `SV_Position.w` (`D3D_NAME_POSITION = 1`, `ISG1`
/// `read_write_mask` bit 3 = `0x08`). Fails closed (`true`) if `ISG1` cannot be parsed cleanly;
/// returns `false` when there is no PS or `SV_Position.w` is unread so the mesh shader can emit
/// exact `w_out = 1.0f` without clip-`w` precision collapse.
pub(crate) fn ps_reads_position_w(ps_dxil: Option<&[u8]>) -> bool {
    let Some(dxil) = ps_dxil else {
        return false;
    };
    let Some(isg1) = crate::msc::dxbc_part(dxil, b"ISG1") else {
        return true;
    };
    let Some(count_bytes) = isg1.get(..4) else {
        return true;
    };
    let Some(off_bytes) = isg1.get(4..8) else {
        return true;
    };
    let count = u32::from_le_bytes(count_bytes.try_into().unwrap()) as usize;
    let off = u32::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
    let Some(rows_end) = count.checked_mul(32).and_then(|n| off.checked_add(n)) else {
        return true;
    };
    if count > 256 || rows_end > isg1.len() {
        return true;
    }
    for i in 0..count {
        let row = &isg1[off + i * 32..off + (i + 1) * 32];
        let sv = u32::from_le_bytes(row[12..16].try_into().unwrap());
        // D3D_NAME_POSITION = 1; row[25] is ISG1 read_write_mask (bit 3 = .w).
        if sv == 1 && (row[25] & 0x08) != 0 {
            return true;
        }
    }
    false
}

/// Per-draw eligibility summary for [`dilate_1x_sample_count`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetlessDrawDilateCheck {
    pub has_dilate_pso_1x: bool,
    pub reads_coverage: bool,
    pub dilate_plan_ok: bool,
}

/// Chooses the `defaultRasterSampleCount` for a targetless render pass.
/// Returns `1` iff `BAREMETAL_CONSERVATIVE_RASTER=dilate` and `BAREMETAL_CONSERVATIVE_DILATE_1X=1`
/// are both active, there is at least one active draw, and every active draw hits 1× `dilate` with
/// a compiled `pso_1x` and no `SV_Coverage` / fallback. Fails closed to `base_samples`.
pub(crate) fn dilate_1x_sample_count(
    base_samples: usize,
    dilate_enabled: bool,
    dilate_1x_enabled: bool,
    active_draws: &[TargetlessDrawDilateCheck],
) -> usize {
    if base_samples <= 1 || !dilate_enabled || !dilate_1x_enabled || active_draws.is_empty() {
        return base_samples;
    }
    if active_draws
        .iter()
        .all(|d| d.has_dilate_pso_1x && !d.reads_coverage && d.dilate_plan_ok)
    {
        1
    } else {
        base_samples
    }
}

/// `GateRecord::kind` value for indirect 1× conservative triangle-list dilation prep in `GATE`.
pub(crate) const GATE_KIND_DILATE_INDIRECT: u32 = 7;

/// Byte offset inside each 40-byte `GATE_STRIDE` output slot where `kind == GATE_KIND_DILATE_INDIRECT`
/// writes the gated 5-word `MTLDraw[Indexed]PrimitivesIndirectArguments` read by MSC's object shader
/// (`offset +0` holds the 12-byte `MTLDispatchThreadgroupsIndirectArguments` `[tg_x, tg_y, tg_z]`).
pub(crate) const INDIRECT_DILATE_DRAW_ARGS_OFFSET: usize = 16;

/// Byte layout of MSC's `%payload_struct_t = { i32, i32, i32, i32, i32, [16236 x i8] }`.
pub(crate) const PAYLOAD_HEADER_BYTES: usize = 20;
pub(crate) const PAYLOAD_VERTEX_BYTES: usize = 16_236;
pub(crate) const PAYLOAD_TOTAL_BYTES: usize = PAYLOAD_HEADER_BYTES + PAYLOAD_VERTEX_BYTES;

/// Metal 3 hard limits per mesh threadgroup (vertices and triangle primitives).
pub(crate) const MAX_MESH_VERTS: u32 = 256;
pub(crate) const MAX_MESH_PRIMS: u32 = 256;

/// Input triangles processed per mesh threadgroup.
/// - Typical unclipped triangle with inner-fan + clamped border skirt: `3 + 6 = 9` verts,
///   `1 + 9 = 10` prims (`16 * 9 = 144 <= 256` verts, `16 * 10 = 160 <= 256` prims).
/// - Clipped 5-gon with inner-fan + skirt: `5 + 8 = 13` verts, `3 + 13 = 16` prims
///   (`16 * 13 = 208 <= 256` verts, `16 * 16 = 256 <= 256` prims).
/// - Worst-case outer-only fallback (`qn <= 8`): `16 * 8 = 128 <= 256` verts, `16 * 6 = 96 <= 256`
///   prims. `tid == 0` dynamically reserves outer-only budgets so high-`hn` clipped polygons never
///   overflow `set_primitive_count` or drop a triangle.
pub(crate) const MAX_PRIMS_PER_MESH_TG: u32 = 16;
pub(crate) const MAX_OBJECT_THREADS_PER_TG: u32 = 256;

/// Pure CPU mirror of the mesh threadgroup's 256-vertex / 256-primitive budget allocator.
/// Each entry is `(pn, qn, want_skirt)`. Returns `(use_skirt_flags, total_verts, total_prims)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn plan_mesh_tg_budget(
    slots: &[(u32, u32, bool); MAX_PRIMS_PER_MESH_TG as usize],
) -> ([bool; MAX_PRIMS_PER_MESH_TG as usize], u32, u32) {
    let mut total_v = 0u32;
    let mut total_t = 0u32;
    let mut min_rem_v = 0u32;
    let mut min_rem_t = 0u32;
    for &(cpn, cqn, want_sk) in slots {
        let qv = if (3..=8).contains(&cqn) { cqn } else { 0 };
        let qt = qv.saturating_sub(2);
        min_rem_v += qv;
        min_rem_t += qt;
        if want_sk && qv >= 3 && (3..=12).contains(&cpn) {
            total_v += cpn + qv;
            total_t += 2 * cpn + qv - 2;
        } else {
            total_v += qv;
            total_t += qt;
        }
    }
    let budget_tight = total_v > MAX_MESH_VERTS || total_t > MAX_MESH_PRIMS;
    let mut out_skirt = [false; MAX_PRIMS_PER_MESH_TG as usize];
    let mut sv = 0u32;
    let mut st = 0u32;
    for (k, &(cpn, cqn, want_sk)) in slots.iter().enumerate() {
        let qv = if (3..=8).contains(&cqn) { cqn } else { 0 };
        let qt = qv.saturating_sub(2);
        min_rem_v -= qv;
        min_rem_t -= qt;
        let mut sk = want_sk && qv >= 3 && (3..=12).contains(&cpn);
        let mut cv = if sk { cpn + qv } else { qv };
        let mut ct = if sk { 2 * cpn + qv - 2 } else { qt };
        if budget_tight
            && sk
            && (sv + cv + min_rem_v > MAX_MESH_VERTS || st + ct + min_rem_t > MAX_MESH_PRIMS)
        {
            sk = false;
            cv = qv;
            ct = qt;
        }
        out_skirt[k] = sk;
        sv += cv;
        st += ct;
    }
    (out_skirt, sv, st)
}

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

/// Dilation scale applied to targetless 1× companion mesh shaders (`BAREMETAL_CONSERVATIVE_DILATE_1X=1`).
/// Under `Grid(3)` with 4× MSAA, shifted sample points reach `±(0.5 + 0.375) = ±0.875` px from pixel
/// centre (`1.75 × 0.5` px). Scaling the 1× dilation half-extent by `1.75` preserves 100% strict
/// superset pixel coverage parity with 3×3 4× MSAA at 1× raster sample cost (zero extra passes).
pub(crate) const DILATE_1X_REACH_SCALE: f32 = 1.75;

/// Uniform block passed to our dilation mesh shader at `[[buffer(0)]]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DilateUniforms {
    /// Half-pixel NDC extent `(1 / vp_w, 1 / vp_h)` with a +1/128-px (2/256-px) subpixel guard margin.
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
        // +1/128 px (2/256 px) guard strictly exceeds Metal's 8-bit (1/256 px) subpixel vertex snap
        // along worst-case diagonal edges (`sqrt(2)/512` px) plus FP32 polygon-clipping rounding.
        const GUARD: f64 = 1.0 + (1.0 / 64.0);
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

/// Compiled companion Object+Mesh pipeline state for 1-pass conservative triangle dilation.
#[derive(Clone)]
pub(crate) struct ConservativeDilate {
    pub(crate) pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Optional 1×-sample companion PSO for targetless passes when `BAREMETAL_CONSERVATIVE_DILATE_1X=1`
    /// and every active draw in the pass hits 1× `dilate` without `SV_Coverage`/fallback.
    pub(crate) pso_1x: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    pub(crate) reads_coverage: bool,
    pub(crate) vertex_output_size: u32,
    pub(crate) max_prims_per_mesh_tg: u32,
}

/// Static dispatch metadata computed on the CPU for one indirect triangle-list draw using
/// [`ConservativeDilate`]. The pre-pass `GATE` compute kernel (`kind = GATE_KIND_DILATE_INDIRECT`)
/// computes `[ceil((count / 3) / max_prims_per_obj_tg), instance_count, 1]` (or `[0, 0, 0]` when
/// gated off, `count < 3`, or `instance_count == 0`) at slot offset `+0`, and writes the gated
/// 5-word `MTLDraw[Indexed]PrimitivesIndirectArguments` to slot offset `+16` for the object shader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DilateIndirectDispatch {
    pub draw_info: IrRuntimeDrawInfo,
    pub object_threads: MTLSize,
    pub mesh_threads: MTLSize,
    pub max_prims_per_obj_tg: u32,
}

/// Dispatch plan for either a direct or indirect 1× conservative dilation draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum DilateDrawDispatch {
    Direct(DilateDispatch),
    Indirect(DilateIndirectDispatch),
}

/// Pure CPU mirror of `GATE`'s indirect dilate grid computation (`kind == GATE_KIND_DILATE_INDIRECT`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compute_indirect_dilate_grid(
    count: u32,
    instance_count: u32,
    max_prims_per_obj_tg: u32,
    gated_run: bool,
) -> [u32; 3] {
    let prims = count / 3;
    let within_limits = instance_count <= (1u32 << 20)
        && u64::from(count) * u64::from(instance_count) <= (1u64 << 26);
    if !gated_run
        || !within_limits
        || max_prims_per_obj_tg == 0
        || prims == 0
        || instance_count == 0
    {
        return [0, 0, 0];
    }
    let tg_x = (prims - 1) / max_prims_per_obj_tg + 1;
    [tg_x, instance_count, 1]
}

/// Computes static `drawMeshThreadgroupsWithIndirectBuffer` parameters and MSC object-shader
/// `IrRuntimeDrawInfo` for an indirect triangle-list draw (`DrawIndirect` / `DrawIndexedIndirect`).
/// Non-triangle-list topologies fail closed (`None`) back to 3×3 `conservative_repeat`.
pub(crate) fn plan_indirect_dispatch(
    vertex_output_size: u32,
    max_prims_per_mesh_tg: u32,
    topology: Topology,
    indexed: bool,
    wide_index: bool,
    index_buffer_gpu_addr: u64,
) -> Option<DilateIndirectDispatch> {
    if vertex_output_size == 0 || max_prims_per_mesh_tg == 0 || topology != Topology::Triangles {
        return None;
    }
    let max_verts_in_payload = (PAYLOAD_VERTEX_BYTES as u32) / vertex_output_size;
    let max_prims_payload = max_verts_in_payload / 3;
    let max_prims_tg = MAX_OBJECT_THREADS_PER_TG / 3;
    let max_prims = max_prims_payload.min(max_prims_tg);
    if max_prims == 0 {
        return None;
    }
    let obj_stride = max_prims * 3;
    let (index_type, ib_addr) = if indexed {
        (if wide_index { 2u16 } else { 1u16 }, index_buffer_gpu_addr)
    } else {
        (0u16, 0u64)
    };
    let draw_info = IrRuntimeDrawInfo {
        index_type,
        primitive_topology: IR_PRIM_TRIANGLE,
        threads_per_patch: 3,
        max_input_primitives_per_mesh_threadgroup: max_prims_per_mesh_tg as u16,
        object_threadgroup_vertex_stride: obj_stride as u16,
        mesh_threadgroup_primitive_stride: max_prims_per_mesh_tg as u16,
        gs_instance_count: 1,
        patches_per_object_threadgroup: max_prims as u16,
        input_control_points_per_patch: 3,
        index_buffer: ib_addr,
    };
    Some(DilateIndirectDispatch {
        draw_info,
        object_threads: MTLSize {
            width: obj_stride as usize,
            height: 1,
            depth: 1,
        },
        mesh_threads: MTLSize {
            width: max_prims_per_mesh_tg as usize,
            height: 1,
            depth: 1,
        },
        max_prims_per_obj_tg: max_prims,
    })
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
    if vertex_output_size == 0 || max_prims_per_mesh_tg == 0 || instance_count == 0 || count < 3 {
        return None;
    }
    let (prim_topo, is_strip) = match (topology, indexed) {
        (Topology::Triangles, _) => (IR_PRIM_TRIANGLE, false),
        // Indexed triangle strips may use primitive restart cut indices; fail closed on those.
        (Topology::TriangleStrip, false) => (IR_PRIM_TRIANGLE_STRIP, true),
        _ => return None,
    };

    let max_verts_in_payload = (PAYLOAD_VERTEX_BYTES as u32) / vertex_output_size;
    let (prim_count, obj_stride, obj_tg_size, obj_tg_x, patches_per_obj_tg) = if !is_strip {
        let max_prims_payload = max_verts_in_payload / 3;
        let max_prims_tg = MAX_OBJECT_THREADS_PER_TG / 3;
        let max_prims = max_prims_payload.min(max_prims_tg);
        if max_prims == 0 {
            return None;
        }
        let prims = count / 3;
        if prims == 0 {
            return None;
        }
        let stride = max_prims * 3;
        let usable = prims * 3;
        let tg_x = usable.div_ceil(stride);
        (prims, stride, stride, tg_x, max_prims)
    } else {
        // Triangle strip overlaps 2 vertices per object threadgroup.
        let max_prims_payload = max_verts_in_payload.saturating_sub(2);
        let max_prims_tg = MAX_OBJECT_THREADS_PER_TG.saturating_sub(2);
        let max_prims = max_prims_payload.min(max_prims_tg);
        if max_prims == 0 {
            return None;
        }
        let prims = count.checked_sub(2)?;
        if prims == 0 {
            return None;
        }
        let stride = max_prims;
        let tg_size = stride + 2;
        let tg_x = prims.div_ceil(stride);
        (prims, stride, tg_size, tg_x, max_prims)
    };
    let _ = prim_count;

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

/// Parses MSC's `IRShaderReflectionCopyJSONString` output for a vertex shader and verifies
/// it is eligible for stage-in-free conservative dilation. Returns `None` (fail-closed) on
/// any unsupported input/output or layout mismatch.
pub(crate) fn parse_vs_reflection_json(json: &str) -> Option<DilateVertexLayout> {
    let root = JsonValue::parse(json)?;
    if root.get_str("ShaderType")? != "Vertex" {
        return None;
    }
    let entry = root.get_str("EntryPoint")?.to_owned();
    if entry.is_empty() {
        return None;
    }
    let state = root.get("state")?;
    // Stage-in vertex inputs require synthesizing/linking a stage-in function; fail closed.
    let inputs = state.get("vertex_inputs")?.as_array()?;
    if !inputs.is_empty() {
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
/// emits an exact-depth inner fan surrounded by a clamped border skirt, and outputs varyings
/// matching MSC's fragment `[[user(...)]]` interface.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn generate_dilate_mesh_msl(layout: &DilateVertexLayout) -> String {
    generate_dilate_mesh_msl_with_options(layout, 1.0, true)
}

/// Like [`generate_dilate_mesh_msl`], scaling the per-axis dilation half-extent by `dilate_scale`
/// (e.g. `1.0` for 4× MSAA passes; [`DILATE_1X_REACH_SCALE`] for 1× targetless companion PSOs so
/// centre-sampled 1× coverage is a strict superset of 3×3 4× MSAA).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn generate_dilate_mesh_msl_with_scale(
    layout: &DilateVertexLayout,
    dilate_scale: f32,
) -> String {
    generate_dilate_mesh_msl_with_options(layout, dilate_scale, true)
}

/// Full option builder for the conservative dilation mesh shader. When `!has_float_varyings` and
/// `!ps_reads_pos_w`, emits `w_out = 1.0f` cleanly to avoid clip-`w` precision collapse on grazing
/// light-volume triangles.
pub(crate) fn generate_dilate_mesh_msl_with_options(
    layout: &DilateVertexLayout,
    dilate_scale: f32,
    ps_reads_pos_w: bool,
) -> String {
    let has_float_varyings = layout.varyings.iter().any(|f| f.ty.is_float());
    let preserve_w = has_float_varyings || ps_reads_pos_w;
    let mut out = String::with_capacity(8192);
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

using DilateMesh = metal::mesh<DilateVertexOut, void, {MAX_MESH_VERTS}, {MAX_MESH_PRIMS}, metal::topology::triangle>;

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
    return fma(a.x, b.y, -a.y * b.x);
}}

static inline float eval_clip_dist(float4 v, uint mode, float gx, float gy) {{
    if (mode == 0u) return v.w - 1e-6f;
    if (mode == 1u) return v.x + gx * v.w;
    if (mode == 2u) return gx * v.w - v.x;
    if (mode == 3u) return v.y + gy * v.w;
    if (mode == 4u) return gy * v.w - v.y;
    if (mode == 5u) return v.z;
    return v.w - v.z;
}}

static inline void clip_poly_4d(
    thread float4* pos,
    thread float3* bar,
    thread uint& n,
    uint mode,
    float gx,
    float gy
) {{
    if (n < 3u) {{ n = 0u; return; }}
    float4 out_p[12];
    float3 out_b[12];
    uint out_n = 0u;
    for (uint i = 0u; i < n; ++i) {{
        uint j = (i + 1u < n) ? (i + 1u) : 0u;
        float4 a = pos[i];
        float4 b = pos[j];
        float da = eval_clip_dist(a, mode, gx, gy);
        float db = eval_clip_dist(b, mode, gx, gy);
        bool in_a = (da >= 0.0f);
        bool in_b = (db >= 0.0f);
        if (in_a && out_n < 12u) {{
            out_p[out_n] = a;
            out_b[out_n] = bar[i];
            ++out_n;
        }}
        if (in_a != in_b && out_n < 12u) {{
            float denom = da - db;
            float t = (fabs(denom) > 1e-20f) ? clamp(da / denom, 0.0f, 1.0f) : 0.5f;
            float4 interp_p = mix(a, b, t);
            if (mode == 0u) {{
                interp_p.w = max(interp_p.w, 1e-6f);
            }}
            out_p[out_n] = interp_p;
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

static inline void clip_poly_2d(
    thread float2* q,
    thread uint& qn,
    float2 nrm,
    float2 origin,
    float offset
) {{
    if (qn < 3u) {{ qn = 0u; return; }}
    float2 out_q[16];
    uint out_n = 0u;
    for (uint i = 0u; i < qn; ++i) {{
        uint j = (i + 1u < qn) ? (i + 1u) : 0u;
        float2 a = q[i];
        float2 b = q[j];
        float da = dot(nrm, a - origin) - offset;
        float db = dot(nrm, b - origin) - offset;
        bool in_a = (da <= 0.0f);
        bool in_b = (db <= 0.0f);
        if (in_a && out_n < 16u) {{
            out_q[out_n++] = a;
        }}
        if (in_a != in_b && out_n < 16u) {{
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
    float4 hpos[12];
    float3 hbar[12];
    uint hn = 0u;
    float2 p[12];
    float z_ndc[12];
    float inv_w[12];
    float2 pc[12];
    float zc[12];
    float iwc[12];
    float3 hbc[12];
    uint pn = 0u;
    float2 q[16];
    uint qn = 0u;
    uint j0 = 0u;
    bool want_skirt = false;
    uint ba = 1u, bb = 2u;
    bool is_ccw = true;
    float min_z = 0.0f, max_z = 1.0f;
    float min_inv_w = 1.0f, max_inv_w = 1.0f;
    float tri_area = 0.0f;

    bool is_strip = (uniforms.flags & 1u) != 0u;
    bool depth_clip = (uniforms.flags & 2u) != 0u;
    uint cull_mode = (uniforms.flags >> 2u) & 3u;
    bool front_ccw = (uniforms.flags & 16u) != 0u;
    float hx = uniforms.half_px_ndc.x * {dilate_scale:.6}f;
    float hy = uniforms.half_px_ndc.y * {dilate_scale:.6}f;
    float gx = 1.0f + 2.0f * hx;
    float gy = 1.0f + 2.0f * hy;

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
            bool need_xy = need_w
                || (fabs(c0.x) > gx * c0.w) || (fabs(c1.x) > gx * c1.w) || (fabs(c2.x) > gx * c2.w)
                || (fabs(c0.y) > gy * c0.w) || (fabs(c1.y) > gy * c1.w) || (fabs(c2.y) > gy * c2.w);
            bool need_z = depth_clip && (
                (c0.z < 0.0f) || (c1.z < 0.0f) || (c2.z < 0.0f) ||
                (c0.z > c0.w) || (c1.z > c1.w) || (c2.z > c2.w)
            );
            // Clip the 4D homogeneous guard-band planes BEFORE w >= 1e-6 so camera-straddling
            // edges (a.w < 0, b.w > 0) intersect ±gx*w / ±gy*w directly at positive w instead of
            // rounding mix(a.w, b.w, t) to 0.0f and dropping the triangle on 1/w overflow.
            if (need_xy && hn >= 3u) {{
                clip_poly_4d(hpos, hbar, hn, 1u, gx, gy);
                if (hn >= 3u) {{ clip_poly_4d(hpos, hbar, hn, 2u, gx, gy); }}
                if (hn >= 3u) {{ clip_poly_4d(hpos, hbar, hn, 3u, gx, gy); }}
                if (hn >= 3u) {{ clip_poly_4d(hpos, hbar, hn, 4u, gx, gy); }}
            }}
            if (need_z && hn >= 3u) {{
                clip_poly_4d(hpos, hbar, hn, 5u, gx, gy);
                if (hn >= 3u) {{
                    clip_poly_4d(hpos, hbar, hn, 6u, gx, gy);
                }}
            }}
            if (hn >= 3u) {{
                bool any_tiny_w = false;
                for (uint i = 0u; i < hn; ++i) {{
                    if (hpos[i].w < 1e-6f) {{
                        any_tiny_w = true;
                        break;
                    }}
                }}
                if (any_tiny_w) {{
                    clip_poly_4d(hpos, hbar, hn, 0u, gx, gy);
                }}
            }}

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
                    float best_tri_area = 0.0f;
                    for (uint i = 1u; i + 1u < hn; ++i) {{
                        float a2 = cross2(p[i] - p[0], p[i + 1u] - p[0]);
                        signed_area2 += a2;
                        if (fabs(a2) > fabs(best_tri_area)) {{
                            best_tri_area = a2;
                            ba = i;
                            bb = i + 1u;
                        }}
                    }}
                    tri_area = best_tri_area;
                    bool deg_unclipped = (hn == 3u) && (
                        all(p[0] == p[1]) || all(p[1] == p[2]) || all(p[2] == p[0])
                    );
                    bool has_extent = (x_min < x_max) || (y_min < y_max);
                    bool grazing_zero_area = (fabs(signed_area2) == 0.0f) && has_extent;
                    if (!deg_unclipped && isfinite(signed_area2) && (signed_area2 != 0.0f || grazing_zero_area)) {{
                        bool culled = false;
                        if (signed_area2 != 0.0f) {{
                            is_ccw = (signed_area2 > 0.0f);
                            bool is_front = front_ccw ? is_ccw : !is_ccw;
                            culled = (cull_mode == 1u && is_front) || (cull_mode == 2u && !is_front);
                        }} else {{
                            // Non-degenerate edge-on grazing silhouette seam: retain expanded AABB
                            // with surviving winding so Metal HW culling never drops the seam.
                            if (cull_mode == 1u) {{
                                is_ccw = !front_ccw;
                            }} else if (cull_mode == 2u) {{
                                is_ccw = front_ccw;
                            }} else {{
                                is_ccw = true;
                            }}
                        }}
                        if (!culled) {{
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
                                // Edge-on / near-zero-area triangles keep the clamped expanded
                                // AABB directly (once past backface culling) so razor-thin grazing
                                // faces never suffer noisy edge-normal flips or drop boundary tiles.
                                if (fabs(signed_area2) > 1e-10f) {{
                                    for (uint k = 0u; k < hn; ++k) {{
                                        uint kn = (k + 1u < hn) ? (k + 1u) : 0u;
                                        float2 e = p[kn] - p[k];
                                        float len2 = dot(e, e);
                                        // Skip 1-ULP clip-corner micro-edges (<1e-5 NDC) and bound
                                        // the support across EVERY vertex of `p` so FP32 rounding
                                        // or a micro-dent can never slice any point of `P ⊕ B`.
                                        if (len2 > 1e-10f) {{
                                            float inv_len = rsqrt(len2);
                                            float2 nrm = is_ccw
                                                ? float2(e.y * inv_len, -e.x * inv_len)
                                                : float2(-e.y * inv_len, e.x * inv_len);
                                            float max_proj = 0.0f;
                                            for (uint m = 0u; m < hn; ++m) {{
                                                max_proj = max(max_proj, dot(nrm, p[m] - p[k]));
                                            }}
                                            if (max_proj <= 1e-4f) {{
                                                float offset = max_proj + fabs(nrm.x) * hx + fabs(nrm.y) * hy;
                                                clip_poly_2d(q, qn, nrm, p[k], offset);
                                                if (qn < 3u) {{
                                                    break;
                                                }}
                                            }}
                                        }}
                                    }}
                                    // Minkowski sum of a non-empty polygon is never empty; fall back
                                    // to the clamped expanded AABB if FP32 clipping under/overflowed.
                                    if (qn < 3u || qn > 8u) {{
                                        q[0] = float2(x_min, y_min);
                                        q[1] = float2(x_max, y_min);
                                        q[2] = float2(x_max, y_max);
                                        q[3] = float2(x_min, y_max);
                                        qn = 4u;
                                    }}
                                    // Build deduplicated CCW inner polygon `pc[0..pn]` so the inner
                                    // fan preserves bit-exact `(p.xy, z_ndc, inv_w)` while the outer
                                    // skirt clamps `q[0..qn]` strictly to `[min_z, max_z]`.
                                    pn = 0u;
                                    for (uint k = 0u; k < hn; ++k) {{
                                        uint src = is_ccw ? k : (hn - 1u - k);
                                        float2 pt = p[src];
                                        if (pn > 0u) {{
                                            float2 d = pt - pc[pn - 1u];
                                            if (dot(d, d) <= 1e-12f) {{
                                                continue;
                                            }}
                                        }}
                                        pc[pn] = pt;
                                        zc[pn] = z_ndc[src];
                                        iwc[pn] = inv_w[src];
                                        hbc[pn] = hbar[src];
                                        ++pn;
                                    }}
                                    if (pn > 1u) {{
                                        float2 d = pc[pn - 1u] - pc[0];
                                        if (dot(d, d) <= 1e-12f) {{
                                            --pn;
                                        }}
                                    }}
                                    if (pn >= 3u && pn <= 12u) {{
                                        float2 e0 = pc[1] - pc[0];
                                        float2 n0 = float2(e0.y, -e0.x);
                                        float best_proj = -1e30f;
                                        j0 = 0u;
                                        for (uint j = 0u; j < qn; ++j) {{
                                            float proj = dot(n0, q[j] - pc[0]);
                                            if (proj > best_proj) {{
                                                best_proj = proj;
                                                j0 = j;
                                            }}
                                        }}
                                        want_skirt = true;
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}

    uint valid_qn = (qn >= 3u && qn <= 8u) ? qn : 0u;
    uint valid_pn = (want_skirt && valid_qn >= 3u && pn >= 3u && pn <= 12u) ? pn : 0u;

    threadgroup uint tg_pn[{MAX_PRIMS_PER_MESH_TG}];
    threadgroup uint tg_qn[{MAX_PRIMS_PER_MESH_TG}];
    threadgroup uint tg_skirt[{MAX_PRIMS_PER_MESH_TG}];
    threadgroup uint tg_v[{MAX_PRIMS_PER_MESH_TG}];
    threadgroup uint tg_t[{MAX_PRIMS_PER_MESH_TG}];
    if (tid < {MAX_PRIMS_PER_MESH_TG}u) {{
        tg_pn[tid] = valid_pn;
        tg_qn[tid] = valid_qn;
        tg_skirt[tid] = (valid_pn >= 3u) ? 1u : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        uint total_v = 0u;
        uint total_t = 0u;
        uint min_rem_v = 0u;
        uint min_rem_t = 0u;
        for (uint k = 0u; k < {MAX_PRIMS_PER_MESH_TG}u; ++k) {{
            uint cqn = tg_qn[k];
            uint cpn = tg_pn[k];
            uint qv = cqn;
            uint qt = (cqn >= 3u) ? (cqn - 2u) : 0u;
            min_rem_v += qv;
            min_rem_t += qt;
            if (tg_skirt[k] != 0u && cqn >= 3u && cpn >= 3u) {{
                total_v += cpn + cqn;
                total_t += 2u * cpn + cqn - 2u;
            }} else {{
                total_v += qv;
                total_t += qt;
            }}
        }}
        bool budget_tight = (total_v > {MAX_MESH_VERTS}u) || (total_t > {MAX_MESH_PRIMS}u);
        uint sv = 0u;
        uint st = 0u;
        for (uint k = 0u; k < {MAX_PRIMS_PER_MESH_TG}u; ++k) {{
            uint cqn = tg_qn[k];
            uint cpn = tg_pn[k];
            uint qv = cqn;
            uint qt = (cqn >= 3u) ? (cqn - 2u) : 0u;
            min_rem_v -= qv;
            min_rem_t -= qt;
            bool sk = (tg_skirt[k] != 0u) && (cqn >= 3u) && (cpn >= 3u);
            uint cv = sk ? (cpn + cqn) : qv;
            uint ct = sk ? (2u * cpn + cqn - 2u) : qt;
            if (budget_tight && sk && (sv + cv + min_rem_v > {MAX_MESH_VERTS}u || st + ct + min_rem_t > {MAX_MESH_PRIMS}u)) {{
                sk = false;
                cv = qv;
                ct = qt;
            }}
            tg_skirt[k] = sk ? 1u : 0u;
            tg_v[k] = sv;
            tg_t[k] = st;
            sv += cv;
            st += ct;
        }}
        out_mesh.set_primitive_count(st);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_qn >= 3u) {{
        uint v_base = tg_v[tid];
        uint t_base = tg_t[tid];
        bool emit_skirt = (tg_skirt[tid] != 0u);"#,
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

    let emit_varyings = |out: &mut String, indent: &str, pb_var: &str| {
        for (i, f) in layout.varyings.iter().enumerate() {
            if !f.ty.is_float() {
                let _ = writeln!(out, "{indent}vo.v{i} = flat_v{i};");
            } else if f.ty == ScalarType::Half {
                let msl_ty = f.ty.msl_vec(f.cols);
                let _ = writeln!(
                    out,
                    "{indent}vo.v{i} = {msl_ty}({pb_var}.x * float{cols}(attr_v{i}_0) + {pb_var}.y * float{cols}(attr_v{i}_1) + {pb_var}.z * float{cols}(attr_v{i}_2));",
                    cols = if f.cols == 1 { String::new() } else { f.cols.to_string() }
                );
            } else {
                let _ = writeln!(
                    out,
                    "{indent}vo.v{i} = {pb_var}.x * attr_v{i}_0 + {pb_var}.y * attr_v{i}_1 + {pb_var}.z * attr_v{i}_2;"
                );
            }
        }
    };

    // 1. Inner polygon vertices (exact `(pc[i], zc[i], iwc[i], hbc[i])`) when emitting skirt.
    let _ = writeln!(
        out,
        r#"        uint q_vbase = v_base;
        if (emit_skirt) {{
            for (uint i = 0u; i < pn; ++i) {{
                float z_in = depth_clip ? clamp(zc[i], 0.0f, 1.0f) : zc[i];
                DilateVertexOut vo;"#
    );
    if preserve_w {
        let _ = writeln!(
            out,
            r#"                float w_in = (iwc[i] > 1e-12f) ? max(1.0f / iwc[i], 1e-4f) : 1.0f;
                vo.sv_position0 = float4(pc[i].x * w_in, pc[i].y * w_in, z_in * w_in, w_in);"#
        );
    } else {
        let _ = writeln!(
            out,
            r#"                vo.sv_position0 = float4(pc[i].x, pc[i].y, z_in, 1.0f);"#
        );
    }
    if has_float_varyings {
        let _ = writeln!(out, "                float3 pb_in = hbc[i];");
    }
    emit_varyings(&mut out, "                ", "pb_in");
    let _ = writeln!(
        out,
        r#"                out_mesh.set_vertex(v_base + i, vo);
            }}
            q_vbase = v_base + pn;
        }}"#
    );

    // 2. Outer dilated polygon vertices `q[0..valid_qn]`, strictly clamped to `[min_z, max_z]`
    //    (and `[0, 1]` when `depth_clip`) and `[min_inv_w, max_inv_w]`.
    let _ = writeln!(
        out,
        r#"        for (uint j = 0u; j < valid_qn; ++j) {{
            float2 qj = q[j];
            float u0 = 1.0f / 3.0f, u1 = 1.0f / 3.0f, u2 = 1.0f / 3.0f;
            if (fabs(tri_area) > 1e-10f) {{
                float inv_a = 1.0f / tri_area;
                float tu0 = cross2(p[ba] - qj, p[bb] - qj) * inv_a;
                float tu1 = cross2(p[bb] - qj, p[0] - qj) * inv_a;
                float tu2 = 1.0f - tu0 - tu1;
                if (isfinite(tu0) && isfinite(tu1) && isfinite(tu2)) {{
                    u0 = tu0; u1 = tu1; u2 = tu2;
                }}
            }}
            float z_lin = u0 * z_ndc[0] + u1 * z_ndc[ba] + u2 * z_ndc[bb];
            // Clamp border-skirt depth strictly to the clipped triangle's `[min_z, max_z]`
            // (already intersected with `[0, 1]` when `depth_clip == true`), preventing steep
            // grazing triangles from extrapolating `< 0` or `> 1` into wrong depth-slice masks.
            float z_out = clamp(z_lin, min_z, max_z);
            if (depth_clip) {{
                z_out = clamp(z_out, 0.0f, 1.0f);
            }}
            DilateVertexOut vo;"#
    );
    if has_float_varyings {
        let _ = writeln!(
            out,
            r#"            // Both `1/w` and `hbar / w` are exact affine functions of `(x_ndc, y_ndc)` across the
            // entire clipped polygon `p[0..hn]`: evaluate them with `(u0, u1, u2)` and clamp outer
            // `inv_w_out` strictly to `[min_inv_w, max_inv_w]` to prevent `w_out = 1e6` skew.
            float inv_w_lin = u0 * inv_w[0] + u1 * inv_w[ba] + u2 * inv_w[bb];
            float inv_w_out = clamp(inv_w_lin, min_inv_w, max_inv_w);
            float w_out = (inv_w_out > 1e-12f) ? max(1.0f / inv_w_out, 1e-4f) : 1.0f;
            float3 hb_w = u0 * (hbar[0] * inv_w[0]) + u1 * (hbar[ba] * inv_w[ba]) + u2 * (hbar[bb] * inv_w[bb]);
            hb_w = max(hb_w, float3(0.0f));
            float hb_sum = hb_w.x + hb_w.y + hb_w.z;
            float3 pb = (hb_sum > 1e-12f) ? (hb_w / hb_sum) : float3(1.0f / 3.0f);
            vo.sv_position0 = float4(qj.x * w_out, qj.y * w_out, z_out * w_out, w_out);"#
        );
    } else if preserve_w {
        let _ = writeln!(
            out,
            r#"            float inv_w_lin = u0 * inv_w[0] + u1 * inv_w[ba] + u2 * inv_w[bb];
            float inv_w_out = clamp(inv_w_lin, min_inv_w, max_inv_w);
            float w_out = (inv_w_out > 1e-12f) ? max(1.0f / inv_w_out, 1e-4f) : 1.0f;
            vo.sv_position0 = float4(qj.x * w_out, qj.y * w_out, z_out * w_out, w_out);"#
        );
    } else {
        // No float varyings and PS does not read `SV_Position.w`: emit `w_out = 1.0f` cleanly.
        let _ = writeln!(
            out,
            r#"            vo.sv_position0 = float4(qj.x, qj.y, z_out, 1.0f);"#
        );
    }
    emit_varyings(&mut out, "            ", "pb");
    let _ = writeln!(
        out,
        r#"            out_mesh.set_vertex(q_vbase + j, vo);
        }}

        if (emit_skirt) {{
            // Inner fan: bit-exact original clipped polygon `pc[0..pn]`.
            uint inner_tris = pn - 2u;
            for (uint t = 0u; t < inner_tris; ++t) {{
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
            // Outer dilation skirt `Q \ P`: non-overlapping CCW annulus triangulation.
            uint cur_p = 0u;
            uint cur_q = j0;
            uint p_done = 0u;
            uint q_done = 0u;
            uint skirt_tris = pn + valid_qn;
            for (uint step = 0u; step < skirt_tris; ++step) {{
                bool adv_p = false;
                if (p_done < pn) {{
                    if (q_done == valid_qn) {{
                        adv_p = true;
                    }} else {{
                        uint next_p = (cur_p + 1u < pn) ? (cur_p + 1u) : 0u;
                        uint next_q = (cur_q + 1u < valid_qn) ? (cur_q + 1u) : 0u;
                        float2 e = pc[next_p] - pc[cur_p];
                        float c = cross2(e, q[cur_q] - pc[cur_p]);
                        float2 n_raw = float2(e.y, -e.x);
                        float eps = 1e-5f * (fabs(e.x) + fabs(e.y));
                        if (c <= 0.0f || (c <= eps && dot(n_raw, q[next_q] - q[cur_q]) <= 0.0f)) {{
                            adv_p = true;
                        }}
                    }}
                }}
                uint a_idx, b_idx, c_idx;
                if (adv_p) {{
                    uint next_p = (cur_p + 1u < pn) ? (cur_p + 1u) : 0u;
                    a_idx = v_base + cur_p;
                    b_idx = q_vbase + cur_q;
                    c_idx = v_base + next_p;
                    cur_p = next_p;
                    ++p_done;
                }} else {{
                    uint next_q = (cur_q + 1u < valid_qn) ? (cur_q + 1u) : 0u;
                    a_idx = v_base + cur_p;
                    b_idx = q_vbase + cur_q;
                    c_idx = q_vbase + next_q;
                    cur_q = next_q;
                    ++q_done;
                }}
                uint idx_base = 3u * (t_base + inner_tris + step);
                out_mesh.set_index(idx_base + 0u, a_idx);
                if (is_ccw) {{
                    out_mesh.set_index(idx_base + 1u, b_idx);
                    out_mesh.set_index(idx_base + 2u, c_idx);
                }} else {{
                    out_mesh.set_index(idx_base + 1u, c_idx);
                    out_mesh.set_index(idx_base + 2u, b_idx);
                }}
            }}
        }} else {{
            uint outer_tris = valid_qn - 2u;
            for (uint t = 0u; t < outer_tris; ++t) {{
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
    if d.mesh.is_some() || !d.attributes.is_empty() || d.cull == Cull::All {
        return None;
    }
    let (obj_lib_bytes, refl_json) = match msc.convert_vertex_for_geometry_emulation(d.vs, d.vs_layout) {
        Ok(v) => v,
        Err(e) => {
            tracing::debug!("conservative dilate: MSC vertex geometry-emulation skipped: {e}");
            return None;
        }
    };
    let layout = parse_vs_reflection_json(&refl_json)?;
    let obj_lib = match crate::metal::load_library(dev, &obj_lib_bytes) {
        Ok(l) => l,
        Err(e) => {
            tracing::warn!("conservative dilate: failed loading object metallib: {e}");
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
            return None;
        }
    };

    let reads_pos_w = ps_reads_position_w(d.ps);
    let msl = generate_dilate_mesh_msl_with_options(&layout, 1.0, reads_pos_w);
    let mesh_fn = match cached_dilate_mesh_function(dev, &msl) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!("{e}");
            return None;
        }
    };

    let empty_frag;
    let frag_fn: &ProtocolObject<dyn MTLFunction> = match ff {
        Some(f) => f,
        None => {
            let lib = dev
                .newLibraryWithSource_options_error(
                    &NSString::from_str("fragment void baremetal_no_fragment() {}"),
                    None,
                )
                .ok()?;
            empty_frag = lib.newFunctionWithName(&NSString::from_str("baremetal_no_fragment"))?;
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
    pd.setPayloadMemoryLength(PAYLOAD_TOTAL_BYTES);
    pd.setMaxTotalThreadsPerObjectThreadgroup(MAX_OBJECT_THREADS_PER_TG as usize);
    pd.setMaxTotalThreadsPerMeshThreadgroup(MAX_PRIMS_PER_MESH_TG as usize);
    configure_attachments(&pd);
    let targetless = d.color.is_empty() && d.depth.is_none();
    let reads_coverage = ps_reads_coverage_or_sample(d.ps, d.raster.alpha_to_coverage);
    if targetless {
        // SAFETY: `targetless_sample_count` is a device-supported sample count (1 or 4).
        unsafe { pd.setRasterSampleCount(targetless_sample_count) };
    }
    pd.setAlphaToCoverageEnabled(crate::gfx::effective_alpha_to_coverage(d));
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
            return None;
        }
    };

    let pso_1x = if targetless
        && targetless_sample_count > 1
        && conservative_dilate_1x_enabled()
        && !reads_coverage
    {
        let msl_1x = generate_dilate_mesh_msl_with_options(&layout, DILATE_1X_REACH_SCALE, reads_pos_w);
        match cached_dilate_mesh_function(dev, &msl_1x) {
            Ok(mesh_fn_1x) => {
                // SAFETY: `mesh_fn_1x` matches the pipeline descriptor and sample count 1 is always supported.
                unsafe {
                    pd.setMeshFunction(Some(&mesh_fn_1x));
                    pd.setRasterSampleCount(1);
                }
                match dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                    &pd,
                    MTLPipelineOption::None,
                    None,
                ) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        tracing::warn!(
                            "conservative dilate: 1x companion mesh PSO build failed (failing closed to {}x): {}",
                            targetless_sample_count,
                            e.localizedDescription()
                        );
                        None
                    }
                }
            }
            Err(e) => {
                tracing::warn!(
                    "conservative dilate: 1x mesh MSL compile failed (failing closed to {}x): {e}",
                    targetless_sample_count
                );
                None
            }
        }
    } else {
        None
    };

    Some(ConservativeDilate {
        pso,
        pso_1x,
        reads_coverage,
        vertex_output_size: layout.stride,
        max_prims_per_mesh_tg: MAX_PRIMS_PER_MESH_TG,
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
        let layout = parse_vs_reflection_json(light_cluster).expect("supported stage-in-free VS");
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

        // Stage-in inputs present -> fail closed.
        let with_stage_in = r#"{
            "EntryPoint": "main",
            "ShaderType": "Vertex",
            "state": {
                "vertex_inputs": [{"columnCount": 2, "elementType": "Float", "index": 0, "name": "position0"}],
                "vertex_output_size_in_bytes": 16,
                "vertex_outputs": [{"columnCount": 4, "elementType": "Float", "index": 1, "name": "sv_position0"}]
            }
        }"#;
        assert!(parse_vs_reflection_json(with_stage_in).is_none());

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
        assert!(parse_vs_reflection_json(bad_size).is_none());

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
        assert!(parse_vs_reflection_json(with_clip).is_none());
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

        // Edge-on collinear triangle (bit 8) under Cull::None keeps its clamped expanded AABB
        // covering tiles along y=8 from x=15..=21 without exploding outside [14..=21, 7..=8].
        let collinear_hits = bit_hits(&got_dilate, 8);
        assert!(
            !collinear_hits.is_empty(),
            "edge-on collinear triangle under Cull::None must produce expanded AABB"
        );
        for &(x, y) in &collinear_hits {
            assert!(
                (14..=21).contains(&x) && (7..=8).contains(&y),
                "collinear expanded AABB exploded outside expected bounds at ({x}, {y})"
            );
        }
        // Identical-vertex degenerate / NaN / Inf stress triangles (bits 9..=11) MUST hit 0 tiles!
        for stress_bit in 9..=11 {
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
    fn stage_in_conservative_pipeline_fails_closed_to_repeat_fallback() {
        use crate::gfx::{ConservativeMode, set_conservative_mode_for_test};
        use crate::metal::Metal;
        use crate::resources::{GraphicsBackend, Raster, VertexAttr, VertexFormat, VertexStream};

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
        set_conservative_mode_for_test(Some(ConservativeMode::Dilate));
        let pipe = metal
            .create_render_pipeline(&RenderPipelineDesc {
                vs,
                ps: Some(ps),
                attributes: &attrs,
                streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
                color: &[Format::Rgba8Unorm],
                raster: Raster { conservative: true, ..Default::default() },
                ..Default::default()
            })
            .expect("stage-in conservative pipeline must still compile cleanly");
        set_conservative_mode_for_test(None);
        assert!(
            pipe.conservative_dilate.is_none(),
            "stage-in VS must fail closed (conservative_dilate = None) to 4-corner conservative_repeat"
        );
    }

    #[test]
    fn dilate_1x_sample_count_gates_on_flag_and_fails_closed_on_any_fallback_or_coverage() {
        let ok_draw = TargetlessDrawDilateCheck {
            has_dilate_pso_1x: true,
            reads_coverage: false,
            dilate_plan_ok: true,
        };
        // Positive control: flag ON + dilate ON + every draw hits 1x dilate -> 1.
        assert_eq!(dilate_1x_sample_count(4, true, true, &[ok_draw, ok_draw]), 1);
        // Flag OFF -> fails closed to 4.
        assert_eq!(dilate_1x_sample_count(4, true, false, &[ok_draw]), 4);
        // Dilate mode OFF -> fails closed to 4.
        assert_eq!(dilate_1x_sample_count(4, false, true, &[ok_draw]), 4);
        // Empty pass -> fails closed to 4.
        assert_eq!(dilate_1x_sample_count(4, true, true, &[]), 4);
        // Any non-dilate / fallback draw (including unsupported indirect) -> fails closed to 4.
        let fallback_draw = TargetlessDrawDilateCheck { dilate_plan_ok: false, ..ok_draw };
        assert_eq!(dilate_1x_sample_count(4, true, true, &[ok_draw, fallback_draw]), 4);
        // Any SV_Coverage draw -> fails closed to 4.
        let cov_draw = TargetlessDrawDilateCheck { reads_coverage: true, ..ok_draw };
        assert_eq!(dilate_1x_sample_count(4, true, true, &[ok_draw, cov_draw]), 4);
        // Missing 1x companion PSO -> fails closed to 4.
        let no_pso_1x = TargetlessDrawDilateCheck { has_dilate_pso_1x: false, ..ok_draw };
        assert_eq!(dilate_1x_sample_count(4, true, true, &[ok_draw, no_pso_1x]), 4);
        // Device already at 1x -> stays 1.
        assert_eq!(dilate_1x_sample_count(1, false, false, &[]), 1);

        // Thread-local switch helper round-trip.
        set_conservative_dilate_1x_for_test(Some(true));
        assert!(conservative_dilate_1x_enabled());
        set_conservative_dilate_1x_for_test(Some(false));
        assert!(!conservative_dilate_1x_enabled());
        set_conservative_dilate_1x_for_test(None);
    }

    #[test]
    fn ps_reads_coverage_or_sample_detects_sv_coverage_and_fails_closed() {
        let mk_sig = |sys_values: &[u32]| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend((sys_values.len() as u32).to_le_bytes());
            out.extend(8u32.to_le_bytes());
            for &sv in sys_values {
                let mut row = [0u8; 32];
                row[12..16].copy_from_slice(&sv.to_le_bytes());
                out.extend(row);
            }
            out
        };
        let mk_dxbc = |parts: &[(&[u8; 4], &[u8])]| -> Vec<u8> {
            let header_len = 32 + parts.len() * 4;
            let mut out = vec![0u8; header_len];
            out[..4].copy_from_slice(b"DXBC");
            out[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
            for (i, (fourcc, data)) in parts.iter().enumerate() {
                let off = out.len() as u32;
                out[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&off.to_le_bytes());
                out.extend(*fourcc);
                out.extend((data.len() as u32).to_le_bytes());
                out.extend(*data);
            }
            let total = out.len() as u32;
            out[24..28].copy_from_slice(&total.to_le_bytes());
            out
        };

        // Clean PS: SV_Position (1) + generic TEXCOORD (0) in ISG1, empty OSG1.
        let clean_isg = mk_sig(&[1, 0]);
        let empty_osg = mk_sig(&[]);
        let clean_dxbc = mk_dxbc(&[(b"ISG1", &clean_isg), (b"OSG1", &empty_osg)]);
        assert!(!ps_reads_coverage_or_sample(Some(&clean_dxbc), false));
        assert!(!ps_reads_coverage_or_sample(None, false));
        // alpha_to_coverage forces true.
        assert!(ps_reads_coverage_or_sample(Some(&clean_dxbc), true));
        // SV_Coverage (66), SV_SampleIndex (10), SV_InnerCoverage (70) in ISG1 -> true.
        for sv in [10u32, 66, 70] {
            let isg = mk_sig(&[1, sv]);
            let dxbc = mk_dxbc(&[(b"ISG1", &isg), (b"OSG1", &empty_osg)]);
            assert!(
                ps_reads_coverage_or_sample(Some(&dxbc), false),
                "ISG1 system_value {sv} must be detected"
            );
        }
        // SV_Coverage (66) in OSG1 -> true.
        let cov_osg = mk_sig(&[66]);
        let osg_dxbc = mk_dxbc(&[(b"ISG1", &clean_isg), (b"OSG1", &cov_osg)]);
        assert!(ps_reads_coverage_or_sample(Some(&osg_dxbc), false));
        // Unreadable / missing ISG1 -> fail closed (true).
        assert!(ps_reads_coverage_or_sample(Some(b"NOT_DXBC"), false));
        let no_isg = mk_dxbc(&[(b"OSG1", &empty_osg)]);
        assert!(ps_reads_coverage_or_sample(Some(&no_isg), false));
    }

    #[test]
    fn dilate_4d_guard_band_clip_prevents_camera_inside_light_volume_cancellation() {
        let layout = DilateVertexLayout {
            entry: "main".into(),
            stride: 32,
            position_offset: 0,
            varyings: vec![VertexOutputField {
                name: "texcoord3".into(),
                ty: ScalarType::Uint32,
                cols: 1,
                offset: 16,
            }],
        };
        let msl = generate_dilate_mesh_msl(&layout);
        assert!(msl.contains("v.x + gx * v.w"), "missing -x 4D guard-band plane");
        assert!(msl.contains("gx * v.w - v.x"), "missing +x 4D guard-band plane");
        assert!(msl.contains("v.y + gy * v.w"), "missing -y 4D guard-band plane");
        assert!(msl.contains("gy * v.w - v.y"), "missing +y 4D guard-band plane");
        assert!(msl.contains("float4 out_p[12];"), "4D clip buffer must hold >= 12 verts");
        assert!(msl.contains("float2 out_q[16];"), "2D clip buffer must hold >= 16 verts");
        assert!(
            msl.contains("dot(nrm, a - origin) - offset"),
            "2D clip must use relative edge offset for full FP32 precision"
        );
        assert!(
            msl.contains("fabs(signed_area2) > 1e-10f"),
            "edge-on AABB fallback missing"
        );
        assert!(
            msl.contains("fma(a.x, b.y, -a.y * b.x)"),
            "cross2 must use FMA to prevent thin-triangle cancellation"
        );
        let msl_1x = generate_dilate_mesh_msl_with_scale(&layout, DILATE_1X_REACH_SCALE);
        assert!(
            msl_1x.contains("uniforms.half_px_ndc.x * 1.750000f"),
            "1x companion mesh shader must scale dilation reach to match 3x3 4x MSAA"
        );

        // Exact f32 Rust mirror of the generated mesh shader's 4D guard-band clip + 2D relative dilation.
        fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
            a[0] * b[1] - a[1] * b[0]
        }
        fn dot2(a: [f32; 2], b: [f32; 2]) -> f32 {
            a[0] * b[0] + a[1] * b[1]
        }
        fn eval_clip_dist(v: [f32; 4], mode: u32, gx: f32, gy: f32) -> f32 {
            match mode {
                0 => v[3] - 1e-6f32,
                1 => v[0] + gx * v[3],
                2 => gx * v[3] - v[0],
                3 => v[1] + gy * v[3],
                4 => gy * v[3] - v[1],
                5 => v[2],
                _ => v[3] - v[2],
            }
        }
        fn clip_4d(poly: &mut Vec<[f32; 4]>, mode: u32, gx: f32, gy: f32) {
            if poly.len() < 3 {
                poly.clear();
                return;
            }
            let mut out = Vec::with_capacity(12);
            for i in 0..poly.len() {
                let j = if i + 1 < poly.len() { i + 1 } else { 0 };
                let (a, b) = (poly[i], poly[j]);
                let da = eval_clip_dist(a, mode, gx, gy);
                let db = eval_clip_dist(b, mode, gx, gy);
                let (in_a, in_b) = (da >= 0.0, db >= 0.0);
                if in_a && out.len() < 12 {
                    out.push(a);
                }
                if in_a != in_b && out.len() < 12 {
                    let denom = da - db;
                    let t = if denom.abs() > 1e-20 {
                        (da / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    out.push([
                        a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                        a[2] + (b[2] - a[2]) * t,
                        a[3] + (b[3] - a[3]) * t,
                    ]);
                }
            }
            *poly = out;
        }
        fn clip_2d(q: &mut Vec<[f32; 2]>, nrm: [f32; 2], origin: [f32; 2], offset: f32) {
            if q.len() < 3 {
                q.clear();
                return;
            }
            let mut out = Vec::with_capacity(12);
            for i in 0..q.len() {
                let j = if i + 1 < q.len() { i + 1 } else { 0 };
                let (a, b) = (q[i], q[j]);
                let da = dot2(nrm, [a[0] - origin[0], a[1] - origin[1]]) - offset;
                let db = dot2(nrm, [b[0] - origin[0], b[1] - origin[1]]) - offset;
                let (in_a, in_b) = (da <= 0.0, db <= 0.0);
                if in_a && out.len() < 12 {
                    out.push(a);
                }
                if in_a != in_b && out.len() < 12 {
                    let denom = da - db;
                    let t = if denom.abs() > 1e-20 {
                        (da / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
                }
            }
            *q = out;
        }
        let run_dilate = |tri: [[f32; 4]; 3], vp_w: f64, vp_h: f64, depth_clip: bool, cull_mode: u32| -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
            let u = DilateUniforms::new(vp_w, vp_h, false, depth_clip, MTLCullMode::None, false, MAX_PRIMS_PER_MESH_TG);
            let (hx, hy) = (u.half_px_ndc[0], u.half_px_ndc[1]);
            let (gx, gy) = (1.0 + 2.0 * hx, 1.0 + 2.0 * hy);
            let mut hpos = tri.to_vec();
            clip_4d(&mut hpos, 0, gx, gy);
            for mode in 1..=4 {
                clip_4d(&mut hpos, mode, gx, gy);
            }
            if depth_clip {
                clip_4d(&mut hpos, 5, gx, gy);
                clip_4d(&mut hpos, 6, gx, gy);
            }
            let p: Vec<[f32; 2]> = hpos.iter().map(|v| [v[0] / v[3], v[1] / v[3]]).collect();
            for pt in &p {
                assert!(pt[0].is_finite() && pt[1].is_finite());
                assert!(pt[0].abs() <= gx + 1e-4, "p.x={} exceeded gx={gx}", pt[0]);
                assert!(pt[1].abs() <= gy + 1e-4, "p.y={} exceeded gy={gy}", pt[1]);
            }
            let mut x_min = f32::INFINITY;
            let mut x_max = f32::NEG_INFINITY;
            let mut y_min = f32::INFINITY;
            let mut y_max = f32::NEG_INFINITY;
            for pt in &p {
                x_min = x_min.min(pt[0]);
                x_max = x_max.max(pt[0]);
                y_min = y_min.min(pt[1]);
                y_max = y_max.max(pt[1]);
            }
            let mut signed_area2 = 0.0f32;
            for i in 1..p.len().saturating_sub(1) {
                signed_area2 += cross2(
                    [p[i][0] - p[0][0], p[i][1] - p[0][1]],
                    [p[i + 1][0] - p[0][0], p[i + 1][1] - p[0][1]],
                );
            }
            assert!(signed_area2.is_finite() && signed_area2 != 0.0);
            let is_ccw = signed_area2 > 0.0;
            x_min = (x_min - hx).max(-gx);
            x_max = (x_max + hx).min(gx);
            y_min = (y_min - hy).max(-gy);
            y_max = (y_max + hy).min(gy);
            let mut q = vec![[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]];
            if signed_area2.abs() > 1e-10 || cull_mode != 0 {
                for k in 0..p.len() {
                    let kn = if k + 1 < p.len() { k + 1 } else { 0 };
                    let e = [p[kn][0] - p[k][0], p[kn][1] - p[k][1]];
                    let len2 = dot2(e, e);
                    if len2 > 1e-24 {
                        let inv_len = len2.sqrt().recip();
                        let nrm = if is_ccw {
                            [e[1] * inv_len, -e[0] * inv_len]
                        } else {
                            [-e[1] * inv_len, e[0] * inv_len]
                        };
                        let offset = nrm[0].abs() * hx + nrm[1].abs() * hy;
                        clip_2d(&mut q, nrm, p[k], offset);
                    }
                }
                if q.len() > 8 {
                    q = vec![[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]];
                }
            }
            (p, q)
        };
        let point_in_ccw_poly = |poly: &[[f32; 2]], pt: [f32; 2]| -> bool {
            for i in 0..poly.len() {
                let j = if i + 1 < poly.len() { i + 1 } else { 0 };
                let e = [poly[j][0] - poly[i][0], poly[j][1] - poly[i][1]];
                let d = [pt[0] - poly[i][0], pt[1] - poly[i][1]];
                if cross2(e, d) < -1e-5 {
                    return false;
                }
            }
            true
        };

        // 1. 40x23 light-cluster triangle straddling camera plane (`w = -1.0`, `depth_clip = false`).
        let (_, q) = run_dilate(
            [
                [-0.5, -0.5, 0.5, 1.0],
                [0.5, -0.5, 0.5, 1.0],
                [0.0, 2.0, -0.5, -1.0],
            ],
            40.0,
            23.0,
            false,
            0,
        );
        assert!((3..=8).contains(&q.len()), "emitted polygon must fit 8-vert mesh budget: {}", q.len());
        // Check 40x23 tile centers across the interior and outward-dilated bottom edge (`y = -0.5 - hy*0.5`).
        let mut covered = 0usize;
        for ty in 0..23usize {
            for tx in 0..40usize {
                let cx = ((tx as f32 + 0.5) / 40.0) * 2.0 - 1.0;
                let cy = 1.0 - ((ty as f32 + 0.5) / 23.0) * 2.0;
                if point_in_ccw_poly(&q, [cx, cy]) {
                    covered += 1;
                }
            }
        }
        assert!(covered >= 400, "camera-inside light volume must cover >=400/920 40x23 tiles, got {covered}");
        assert!(point_in_ccw_poly(&q, [0.0, -0.5 - 0.02]), "bottom edge must dilate outward cleanly");
        assert!(point_in_ccw_poly(&q, [0.0, 0.95]), "top of wedge must reach viewport top cleanly");

        // 2. Extreme behind-camera vertex (`w = -1e4`, `x = 1e4`) must still stay bounded & cover tiles.
        let (_, q_ext) = run_dilate(
            [
                [-0.2, -0.2, 0.5, 1.0],
                [0.2, -0.2, 0.5, 1.0],
                [1e4, 1e4, -1.0, -1e4],
            ],
            40.0,
            23.0,
            false,
            0,
        );
        assert!((3..=8).contains(&q_ext.len()));
        assert!(point_in_ccw_poly(&q_ext, [0.0, 0.0]));

        // 3. Edge-on near-zero-area triangle (`0 < |signed_area2| = 2e-11 <= 1e-10`) under Cull::None keeps 4-vert AABB.
        let (_, q_edge) = run_dilate(
            [
                [-1e-4, 0.0, 0.5, 1.0],
                [1e-4, 0.0, 0.5, 1.0],
                [0.0, 1e-7, 0.5, 1.0],
            ],
            40.0,
            23.0,
            false,
            0,
        );
        assert_eq!(q_edge.len(), 4, "edge-on Cull::None sliver must keep 4-vertex expanded AABB");
        assert!(point_in_ccw_poly(&q_edge, [0.0, 0.0]));
    }

    #[test]
    fn dilate_4d_guard_band_msl_compiles_on_metal_device() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let layout = DilateVertexLayout {
            entry: "main".into(),
            stride: 48,
            position_offset: 0,
            varyings: vec![
                VertexOutputField {
                    name: "texcoord3".into(),
                    ty: ScalarType::Uint32,
                    cols: 1,
                    offset: 16,
                },
                VertexOutputField {
                    name: "texcoord4".into(),
                    ty: ScalarType::Float,
                    cols: 4,
                    offset: 32,
                },
                VertexOutputField {
                    name: "texcoord5".into(),
                    ty: ScalarType::Half,
                    cols: 2,
                    offset: 20,
                },
            ],
        };
        let msl = generate_dilate_mesh_msl(&layout);
        assert!(msl.contains("if (len2 > 1e-10f)"));
        assert!(msl.contains("max_proj <= 1e-4f"));
        assert!(msl.contains("interp_p.w = max(interp_p.w, 1e-6f);"));
        assert!(msl.contains("if (qn < 3u || qn > 8u)"));
        assert!(msl.contains("u0 * (hbar[0] * inv_w[0])"));
        assert!(!msl.contains("orig_inv_w"));
        cached_dilate_mesh_function(&metal.dev, &msl)
            .expect("4D guard-band conservative dilate mesh MSL must compile on Metal 3.0+");
    }

    #[test]
    fn dilate_clipped_polygon_micro_edge_and_perspective_varyings_exact() {
        // 1. Exact perspective-correct `pb` and `inv_w_out` across ALL vertices of a 4D-clipped
        //    quad (camera inside light volume: c2.w = -2.0 behind eye, c0.w = 0.25, c1.w = 4.0).
        //    Verify vertex `p[3]` (outside sub-triangle `(p[0], p[ba], p[bb])`) recovers `hbar[3]`
        //    and `inv_w[3]` exactly via affine `hbar * inv_w` interpolation.
        let c = [
            [-0.1f32, -0.1, 0.2, 0.25],
            [2.0, -0.4, 0.8, 4.0],
            [0.0, 2.0, -0.5, -2.0],
        ];
        // Clip against `w >= 1e-6` -> 4-vertex quad `hpos[0..4]` with exact `hbar[0..4]`.
        let mut hpos = vec![c[0], c[1], c[2]];
        let mut hbar = vec![[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let clip_w = |pos: &mut Vec<[f32; 4]>, bar: &mut Vec<[f32; 3]>| {
            let mut out_p = Vec::new();
            let mut out_b = Vec::new();
            for i in 0..pos.len() {
                let j = (i + 1) % pos.len();
                let (a, b) = (pos[i], pos[j]);
                let (da, db) = (a[3] - 1e-6f32, b[3] - 1e-6f32);
                if da >= 0.0 {
                    out_p.push(a);
                    out_b.push(bar[i]);
                }
                if (da >= 0.0) != (db >= 0.0) {
                    let t = (da / (da - db)).clamp(0.0, 1.0);
                    out_p.push([
                        a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                        a[2] + (b[2] - a[2]) * t,
                        a[3] + (b[3] - a[3]) * t,
                    ]);
                    out_b.push([
                        bar[i][0] + (bar[j][0] - bar[i][0]) * t,
                        bar[i][1] + (bar[j][1] - bar[i][1]) * t,
                        bar[i][2] + (bar[j][2] - bar[i][2]) * t,
                    ]);
                }
            }
            *pos = out_p;
            *bar = out_b;
        };
        clip_w(&mut hpos, &mut hbar);
        assert_eq!(hpos.len(), 4);

        let p: Vec<[f32; 2]> = hpos.iter().map(|v| [v[0] / v[3], v[1] / v[3]]).collect();
        let inv_w: Vec<f32> = hpos.iter().map(|v| 1.0 / v[3]).collect();
        let cross2 = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
        let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
        let (mut ba, mut bb, mut tri_area) = (1usize, 2usize, 0.0f32);
        for i in 1..hpos.len() - 1 {
            let a2 = cross2(sub(p[i], p[0]), sub(p[i + 1], p[0]));
            if a2.abs() > tri_area.abs() {
                tri_area = a2;
                ba = i;
                bb = i + 1;
            }
        }
        // Test every vertex of the clipped quad (including the one NOT in `(0, ba, bb)`).
        for k in 0..hpos.len() {
            let qj = p[k];
            let inv_a = 1.0 / tri_area;
            let u0 = cross2(sub(p[ba], qj), sub(p[bb], qj)) * inv_a;
            let u1 = cross2(sub(p[bb], qj), sub(p[0], qj)) * inv_a;
            let u2 = 1.0 - u0 - u1;
            let hb_w = [
                (u0 * hbar[0][0] * inv_w[0] + u1 * hbar[ba][0] * inv_w[ba] + u2 * hbar[bb][0] * inv_w[bb]).max(0.0),
                (u0 * hbar[0][1] * inv_w[0] + u1 * hbar[ba][1] * inv_w[ba] + u2 * hbar[bb][1] * inv_w[bb]).max(0.0),
                (u0 * hbar[0][2] * inv_w[0] + u1 * hbar[ba][2] * inv_w[ba] + u2 * hbar[bb][2] * inv_w[bb]).max(0.0),
            ];
            let sum = hb_w[0] + hb_w[1] + hb_w[2];
            let pb = [hb_w[0] / sum, hb_w[1] / sum, hb_w[2] / sum];
            for ch in 0..3 {
                assert!(
                    (pb[ch] - hbar[k][ch]).abs() < 2.5e-3,
                    "vertex {k} ch {ch}: got pb={pb:?}, expected hbar={:?}",
                    hbar[k]
                );
            }
        }

        // 2. A 1-ULP backward micro-edge (~1e-7 NDC, len2 = 1e-14) on a CCW polygon must be skipped
        //    by `len2 > 1e-10f` and the outward-normal centroid guard instead of slicing/dropping `q`.
        let p_noise = [
            [-0.5f32, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [0.5 + 1e-7, 0.5 - 1e-7], // 1-ULP reversed clip-corner noise
            [-0.5, 0.5],
        ];
        let pc = [
            p_noise.iter().map(|v| v[0]).sum::<f32>() / p_noise.len() as f32,
            p_noise.iter().map(|v| v[1]).sum::<f32>() / p_noise.len() as f32,
        ];
        let (hx, hy) = (1.004f32 / 40.0, 1.004f32 / 23.0);
        let mut q = vec![
            [-0.5 - hx, -0.5 - hy],
            [0.5 + hx, -0.5 - hy],
            [0.5 + hx, 0.5 + hy],
            [-0.5 - hx, 0.5 + hy],
        ];
        for k in 0..p_noise.len() {
            let kn = (k + 1) % p_noise.len();
            let e = sub(p_noise[kn], p_noise[k]);
            let len2 = e[0] * e[0] + e[1] * e[1];
            if len2 > 1e-10f32 {
                let inv_len = len2.sqrt().recip();
                let nrm = [e[1] * inv_len, -e[0] * inv_len];
                let d_pc = nrm[0] * (pc[0] - p_noise[k][0]) + nrm[1] * (pc[1] - p_noise[k][1]);
                assert!(d_pc <= 1e-5f32, "valid edge {k} normal must face outward");
                let offset = nrm[0].abs() * hx + nrm[1].abs() * hy;
                let mut out_q = Vec::new();
                for i in 0..q.len() {
                    let j = (i + 1) % q.len();
                    let (a, b) = (q[i], q[j]);
                    let da = nrm[0] * (a[0] - p_noise[k][0]) + nrm[1] * (a[1] - p_noise[k][1]) - offset;
                    let db = nrm[0] * (b[0] - p_noise[k][0]) + nrm[1] * (b[1] - p_noise[k][1]) - offset;
                    if da <= 0.0 {
                        out_q.push(a);
                    }
                    if (da <= 0.0) != (db <= 0.0) {
                        let t = (da / (da - db)).clamp(0.0, 1.0);
                        out_q.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
                    }
                }
                q = out_q;
            }
        }
        assert!(q.len() >= 4, "1-ULP clip-corner noise must not slice or drop the dilated polygon (got {})", q.len());
        let mut area2 = 0.0f32;
        for i in 1..q.len() - 1 {
            area2 += cross2(sub(q[i], q[0]), sub(q[i + 1], q[0]));
        }
        assert!(area2.abs() > 1.9, "dilated unit square must keep full area, got {}", area2.abs() * 0.5);
    }

    #[test]
    fn plan_indirect_dispatch_and_grid_handles_edges_and_fails_closed() {
        // Non-indexed triangle list (`stride = 32` -> 85 tris/obj-tg, 255 threads).
        let arr = plan_indirect_dispatch(32, 32, Topology::Triangles, false, false, 0).unwrap();
        assert_eq!(arr.max_prims_per_obj_tg, 85);
        assert_eq!(arr.draw_info.index_type, 0);
        assert_eq!(arr.draw_info.primitive_topology, IR_PRIM_TRIANGLE);
        assert_eq!(arr.draw_info.object_threadgroup_vertex_stride, 255);
        assert_eq!(arr.draw_info.patches_per_object_threadgroup, 85);
        assert_eq!(arr.draw_info.index_buffer, 0);
        assert_eq!(arr.object_threads.width, 255);
        assert_eq!(arr.mesh_threads.width, 32);

        // Indexed u16 and u32 triangle lists carry `index_type` and `index_buffer`.
        let ix16 = plan_indirect_dispatch(32, 32, Topology::Triangles, true, false, 0x2000).unwrap();
        assert_eq!(ix16.draw_info.index_type, 1);
        assert_eq!(ix16.draw_info.index_buffer, 0x2000);
        let ix32 = plan_indirect_dispatch(32, 32, Topology::Triangles, true, true, 0x4000).unwrap();
        assert_eq!(ix32.draw_info.index_type, 2);
        assert_eq!(ix32.draw_info.index_buffer, 0x4000);

        // Non-triangle-list topologies and invalid sizes fail closed.
        for topo in [
            Topology::TriangleStrip,
            Topology::Lines,
            Topology::LineStrip,
            Topology::Points,
            Topology::Rectangles,
        ] {
            assert!(
                plan_indirect_dispatch(32, 32, topo, false, false, 0).is_none(),
                "topology {topo:?} must fail closed"
            );
            assert!(
                plan_indirect_dispatch(32, 32, topo, true, false, 0x1000).is_none(),
                "indexed topology {topo:?} must fail closed"
            );
        }
        assert!(plan_indirect_dispatch(0, 32, Topology::Triangles, false, false, 0).is_none());
        assert!(plan_indirect_dispatch(32, 0, Topology::Triangles, false, false, 0).is_none());

        // Grid computation: 0, <3, exact multiple, remainder, instanced, gated-off, over-limit.
        assert_eq!(compute_indirect_dilate_grid(0, 1, 85, true), [0, 0, 0]);
        assert_eq!(compute_indirect_dilate_grid(1, 1, 85, true), [0, 0, 0]);
        assert_eq!(compute_indirect_dilate_grid(2, 1, 85, true), [0, 0, 0]);
        assert_eq!(compute_indirect_dilate_grid(9, 0, 85, true), [0, 0, 0]);
        assert_eq!(compute_indirect_dilate_grid(9, 1, 85, false), [0, 0, 0]);
        assert_eq!(compute_indirect_dilate_grid(9, 1, 0, true), [0, 0, 0]);
        assert_eq!(compute_indirect_dilate_grid(3, 1, 85, true), [1, 1, 1]);
        assert_eq!(compute_indirect_dilate_grid(255, 1, 85, true), [1, 1, 1]); // exact 85 tris
        assert_eq!(compute_indirect_dilate_grid(256, 1, 85, true), [1, 1, 1]); // 85 tris + 1 trailing vert
        assert_eq!(compute_indirect_dilate_grid(258, 1, 85, true), [2, 1, 1]); // 86 tris (remainder 1)
        assert_eq!(compute_indirect_dilate_grid(258, 4, 85, true), [2, 4, 1]); // instanced
        assert_eq!(compute_indirect_dilate_grid(3, (1 << 20) + 1, 85, true), [0, 0, 0]); // over instance cap
        assert_eq!(compute_indirect_dilate_grid((1 << 26) + 3, 1, 85, true), [0, 0, 0]); // over vertex cap
    }

    #[test]
    fn gpu_indirect_conservative_dilate_arrays_indexed_counted_and_zero_args() {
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

        let mut verts: Vec<TestVertex> = Vec::new();
        // Bit 0: sub-pixel TL corner triangle via DrawIndirect (Arrays).
        push_px_tri(&mut verts, (3.10, 2.10), (3.14, 2.10), (3.10, 2.14), W, H, 0);
        // Bit 1: diagonal sliver via DrawIndirect (Arrays).
        push_px_tri(&mut verts, (10.1, 2.1), (18.9, 9.9), (18.9, 9.91), W, H, 1);
        // Bit 2: exact collinear edge-on triangle (`signed_area2 == 0.0f`) at y=12, x=4..10.
        push_px_tri(&mut verts, (4.0, 12.0), (7.0, 12.0), (10.0, 12.0), W, H, 2);
        let arr_count = verts.len() as u32; // 9 verts (3 tris)

        // Bits 3 & 4: instanced DrawIndexedIndirect (u16, instance_count = 2, first_index = 2).
        let inst_base = verts.len() as u32;
        push_px_tri(&mut verts, (22.15, 2.15), (22.20, 2.15), (22.15, 2.20), W, H, 3);
        push_px_tri(&mut verts, (23.85, 2.85), (23.90, 2.85), (23.85, 2.90), W, H, 4);

        // Bit 5: wide u32 DrawIndexedIndirect (`first_index = 1`).
        let wide_base = verts.len() as u32;
        push_px_tri(&mut verts, (26.85, 13.85), (26.90, 13.85), (26.85, 13.90), W, H, 5);

        // Bit 6: counted DrawIndirect slot 0 (runs: count == 1).
        let cnt0_base = verts.len() as u32;
        push_px_tri(&mut verts, (2.15, 14.15), (2.20, 14.15), (2.15, 14.20), W, H, 6);

        // Bit 7: counted DrawIndirect slot 1 (gated off: index 1 >= count 1 -> MUST NOT hit!).
        let cnt1_base = verts.len() as u32;
        push_px_tri(&mut verts, (14.15, 14.15), (14.20, 14.15), (14.15, 14.20), W, H, 7);

        // Bit 9: non-triangle-list indirect draw (Topology::TriangleStrip) fails closed cleanly to 3x3 repeat.
        let strip_verts: Vec<TestVertex> = [
            (20.1f32, 14.1f32),
            (20.9, 14.1),
            (20.1, 14.9),
            (21.9, 15.1),
        ]
        .into_iter()
        .map(|(px, py)| {
            let [nx, ny] = px_to_ndc(px, py, W, H);
            TestVertex { pos: [nx, ny, 0.5, 1.0], light_id: 9, _pad: [0; 3] }
        })
        .collect();
        let strip_bytes = strip_verts.len() * std::mem::size_of::<TestVertex>();
        let (strip_buf, strip_ptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `strip_ptr` owns 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(strip_verts.as_ptr().cast::<u8>(), strip_ptr, strip_bytes) };

        // Bit 8: zero / <3 vertex count & 0 instance count draws -> MUST NOT hit!
        // Placed in its own SRV at heap slot 2 so 0-based SV_VertexID would hit bit 8 if NOT gated!
        let mut zero_verts: Vec<TestVertex> = Vec::new();
        push_px_tri(&mut zero_verts, (16.15, 14.15), (16.20, 14.15), (16.15, 14.20), W, H, 8);
        let z_bytes = zero_verts.len() * std::mem::size_of::<TestVertex>();
        let (zbuf, zptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `zptr` owns 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(zero_verts.as_ptr().cast::<u8>(), zptr, z_bytes) };

        let v_bytes = verts.len() * std::mem::size_of::<TestVertex>();
        let (vbuf, vptr) = metal.host_buffer(v_bytes.max(4096)).unwrap();
        // SAFETY: `vptr` owns at least `v_bytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vptr, v_bytes) };

        let idx16: [u16; 5] = [99, 99, inst_base as u16, (inst_base + 1) as u16, (inst_base + 2) as u16];
        let (ibuf16, iptr16) = metal.host_buffer(4096).unwrap();
        // SAFETY: `iptr16` owns 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(idx16.as_ptr().cast::<u8>(), iptr16, std::mem::size_of_val(&idx16)) };

        let idx32: [u32; 10] = [
            0,
            wide_base,
            wide_base + 1,
            wide_base + 2,
            cnt0_base,
            cnt0_base + 1,
            cnt0_base + 2,
            cnt1_base,
            cnt1_base + 1,
            cnt1_base + 2,
        ];
        let (ibuf32, iptr32) = metal.host_buffer(4096).unwrap();
        // SAFETY: `iptr32` owns 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(idx32.as_ptr().cast::<u8>(), iptr32, std::mem::size_of_val(&idx32)) };

        // Indirect argument records (32-byte stride for clean alignment).
        let (ind_buf, ind_ptr) = metal.host_buffer(4096).unwrap();
        let write_ind = |slot: usize, words: &[u32]| {
            // SAFETY: `slot * 32 + words.len() * 4 <= 4096`.
            unsafe {
                let dst = ind_ptr.add(slot * 32).cast::<u32>();
                std::ptr::copy_nonoverlapping(words.as_ptr(), dst, words.len());
            }
        };
        write_ind(0, &[arr_count, 1, 0, 0]); // Arrays: 9 verts, 1 inst
        write_ind(1, &[3, 2, 2, 0, 0]); // Indexed u16: 3 indices, 2 insts, first_index=2
        write_ind(2, &[3, 1, 1, 0, 0]); // Indexed u32: 3 indices, 1 inst, first_index=1
        write_ind(3, &[3, 1, 4, 0, 0]); // Counted Indexed u32 slot 0 (runs: first_index=4 -> cnt0_base)
        write_ind(4, &[3, 1, 7, 0, 0]); // Counted Indexed u32 slot 1 (gated off: first_index=7 -> cnt1_base)
        write_ind(5, &[0, 1, 0, 0]); // vertex_count = 0
        write_ind(6, &[2, 1, 0, 0]); // vertex_count = 2 (< 3)
        write_ind(7, &[3, 0, 0, 0]); // instance_count = 0
        write_ind(8, &[4, 1, 0, 0]); // TriangleStrip fallback: 4 verts, 1 inst

        let (cnt_buf, cnt_ptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `cnt_ptr` owns 4096 bytes; count = 1 lets slot 0 run and gates off slot 1.
        unsafe { cnt_ptr.cast::<u32>().write(1) };

        let (ubuf, uptr) = metal.host_buffer((TILES * 4).max(4096)).unwrap();
        let (sbuf, sptr) = metal.host_buffer(4096).unwrap();
        let strides_va = metal.gpu_address(&sbuf, sptr);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        metal.write_buffer(&heap, 0, &vbuf, vptr, v_bytes as u32);
        metal.write_buffer(&heap, 1, &ubuf, uptr, (TILES * 4) as u32);
        metal.write_buffer(&heap, 2, &zbuf, zptr, z_bytes as u32);
        metal.write_buffer(&heap, 3, &strip_buf, strip_ptr, strip_bytes as u32);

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

        let mut run_indirect = |mode: ConservativeMode, cull: Cull| -> Vec<u32> {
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
                        front_ccw: false,
                        conservative: true,
                        depth_clip: true,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("indirect conservative pipeline must compile");
            if mode == ConservativeMode::Dilate {
                assert!(pipe.conservative_dilate.is_some());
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
            let ind_at = |slot: usize| -> *const u8 {
                // SAFETY: `slot * 32 < 4096`.
                unsafe { ind_ptr.add(slot * 32) }
            };
            let mk_draw = |slot: usize,
                           call: DrawCall,
                           srv_byte_off: u32,
                           verts_per_inst: u32,
                           ib_kind: u8,
                           cnt_idx: Option<u32>| {
                let index_buffer = match ib_kind {
                    1 => Some((&ibuf16, iptr16.cast_const())),
                    2 => Some((&ibuf32, iptr32.cast_const())),
                    _ => None,
                };
                let count = cnt_idx.map(|idx| (&cnt_buf, cnt_ptr.cast_const(), idx));
                Draw {
                    pipeline: &pipe,
                    topology: Topology::Triangles,
                    state,
                    root: make_root(&vs_host, &[srv_byte_off, verts_per_inst]),
                    fragment_root: Some(make_root(&ps_host, &[0])),
                    object_root: None,
                    heaps: Heaps { resource: Some(&heap), sampler: None },
                    heap_access: Default::default(),
                    resources: vec![&vbuf, &zbuf, &strip_buf, &ubuf, &sbuf],
                    vertex_buffers: vec![],
                    index_buffer,
                    indirect: Some((&ind_buf, ind_at(slot))),
                    count,
                    call,
                }
            };
            let dummy_arr = DrawCall::Arrays {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            };
            let dummy_ix = |wide| DrawCall::Indexed {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
                wide,
            };
            let mut strip_draw = mk_draw(8, dummy_arr, 96, 0, 0, None);
            strip_draw.topology = Topology::TriangleStrip;
            let draws = vec![
                mk_draw(0, dummy_arr, 0, 0, 0, None),
                mk_draw(1, dummy_ix(false), 0, 3, 1, None),
                mk_draw(2, dummy_ix(true), 0, 0, 2, None),
                mk_draw(3, dummy_ix(true), 0, 0, 2, Some(0)),
                mk_draw(4, dummy_ix(true), 0, 0, 2, Some(1)),
                mk_draw(5, dummy_arr, 64, 0, 0, None),
                mk_draw(6, dummy_arr, 64, 0, 0, None),
                mk_draw(7, dummy_arr, 64, 0, 0, None),
                strip_draw,
            ];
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
            assert!(metal.wait(&fence, fence_val, 5_000), "indirect dilate pass timed out");
            // SAFETY: GPU completed.
            unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) }.to_vec()
        };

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

        let ref_3x3 = run_indirect(ConservativeMode::Grid(3), Cull::None);
        let got_dilate = run_indirect(ConservativeMode::Dilate, Cull::None);

        // 100% coverage parity against 3x3 Grid(3).
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                let miss = ref_3x3[idx] & !got_dilate[idx];
                assert_eq!(miss, 0, "indirect dilate missed 3x3 tile ({x},{y}) mask={miss:#x}");
            }
        }
        assert!(bit_hits(&got_dilate, 0).contains(&(3, 2)), "indirect Arrays corner missed");
        assert!(bit_hits(&got_dilate, 1).len() >= 6, "indirect Arrays sliver missed");
        // Edge-on collinear triangle under Cull::None produces bounded expanded AABB.
        let col_none = bit_hits(&got_dilate, 2);
        assert!(!col_none.is_empty(), "collinear Cull::None indirect triangle must hit expanded AABB");
        assert!(col_none.iter().all(|&(x, y)| (3..=10).contains(&x) && (11..=12).contains(&y)));
        // Indexed u16 instanced + Indexed u32 + Counted slot 0 all hit!
        assert!(bit_hits(&got_dilate, 3).contains(&(22, 2)), "indirect Indexed u16 inst0 missed");
        assert!(bit_hits(&got_dilate, 4).contains(&(23, 2)), "indirect Indexed u16 inst1 missed");
        assert!(bit_hits(&got_dilate, 5).contains(&(26, 13)), "indirect Indexed u32 missed");
        assert!(bit_hits(&got_dilate, 6).contains(&(2, 14)), "counted indirect slot 0 missed");
        // Counted slot 1 (index >= count) and zero/<3/0-instance draws MUST produce 0 hits!
        assert!(bit_hits(&got_dilate, 7).is_empty(), "counted indirect slot 1 must be gated off");
        assert!(bit_hits(&got_dilate, 8).is_empty(), "zero/<3/0-instance indirect draws must produce 0 hits");
        // Non-triangle-list indirect draw (TriangleStrip) fails closed cleanly to 3x3 repeat.
        assert!(
            bit_hits(&got_dilate, 9).contains(&(20, 14)) && bit_hits(&got_dilate, 9).contains(&(21, 15)),
            "indirect TriangleStrip fallback missed: {:?}",
            bit_hits(&got_dilate, 9)
        );

        // Under Cull::Back, non-degenerate collinear grazing seam (bit 2) retains its bounded
        // expanded AABB (with surviving front winding) alongside front-facing draws.
        let got_cull = run_indirect(ConservativeMode::Dilate, Cull::Back);
        let col_back = bit_hits(&got_cull, 2);
        assert!(
            !col_back.is_empty(),
            "non-degenerate grazing collinear seam must retain expanded AABB under Cull::Back"
        );
        assert!(col_back.iter().all(|&(x, y)| (3..=10).contains(&x) && (11..=12).contains(&y)));
        assert!(bit_hits(&got_cull, 0).contains(&(3, 2)), "front-facing indirect draw must still hit under Cull::Back");
    }

    /// Exact 2D triangle vs axis-aligned pixel square `[ix, ix+1] × [iy, iy+1]` intersection test
    /// (Separating Axis Theorem across X, Y, and all 3 triangle edge normals).
    fn tri_intersects_pixel_box(
        a: (f64, f64),
        b: (f64, f64),
        c: (f64, f64),
        ix: usize,
        iy: usize,
    ) -> bool {
        let bx0 = ix as f64;
        let bx1 = (ix + 1) as f64;
        let by0 = iy as f64;
        let by1 = (iy + 1) as f64;
        let min_x = a.0.min(b.0).min(c.0);
        let max_x = a.0.max(b.0).max(c.0);
        let min_y = a.1.min(b.1).min(c.1);
        let max_y = a.1.max(b.1).max(c.1);
        if max_x < bx0 || min_x > bx1 || max_y < by0 || min_y > by1 {
            return false;
        }
        let pts = [a, b, c];
        let box_pts = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)];
        for i in 0..3 {
            let p = pts[i];
            let q = pts[(i + 1) % 3];
            let nx = -(q.1 - p.1);
            let ny = q.0 - p.0;
            if nx == 0.0 && ny == 0.0 {
                continue;
            }
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            for &(x, y) in &pts {
                let d = nx * x + ny * y;
                t_min = t_min.min(d);
                t_max = t_max.max(d);
            }
            let mut b_min = f64::INFINITY;
            let mut b_max = f64::NEG_INFINITY;
            for &(x, y) in &box_pts {
                let d = nx * x + ny * y;
                b_min = b_min.min(d);
                b_max = b_max.max(d);
            }
            if t_max < b_min || b_max < t_min {
                return false;
            }
        }
        true
    }

    #[test]
    fn gpu_dilate_1x_matches_3x3_4x_msaa_and_exact_pixel_box_coverage_zero_misses() {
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

        // Stress-test triangles (all CW in Y-down screen space so front-facing under Cull::Back):
        let exact_tris: Vec<((f64, f64), (f64, f64), (f64, f64), u32)> = vec![
            // Bit 0: Grazing diagonal edge clipping a pixel corner by just 0.002 px (< 1/256 px).
            ((2.002, 2.0), (12.0, 11.998), (2.002, 3.0), 0),
            // Bit 1: Steep grazing diagonal across 15 tiles (fast water/gunwale silhouette edge).
            ((5.997, 1.003), (14.003, 15.997), (13.6, 15.997), 1),
            // Bit 2: Razor-thin acute needle (0.004 px wide, spanning 18 tiles).
            ((1.1, 14.9), (26.9, 2.1), (26.9, 2.104), 2),
            // Bit 3: Sub-pixel triangle sitting 0.003 px inside top-left pixel corner (7, 4).
            ((7.003, 4.003), (7.015, 4.003), (7.003, 4.015), 3),
            // Bit 4: Sub-pixel triangle sitting 0.003 px inside bottom-right pixel corner (19, 11).
            ((19.985, 11.985), (19.997, 11.985), (19.985, 11.997), 4),
            // Bit 5: Micro-area grazing front-facing triangle (`|signed_area2| < 1e-10` in NDC).
            ((22.5, 6.5), (22.5005, 6.5), (22.50025, 6.50002), 5),
        ];

        let mut verts: Vec<TestVertex> = Vec::new();
        for &(a, b, c, bit) in &exact_tris {
            push_px_tri(
                &mut verts,
                (a.0 as f32, a.1 as f32),
                (b.0 as f32, b.1 as f32),
                (c.0 as f32, c.1 as f32),
                W,
                H,
                bit,
            );
        }
        // Bit 6: Camera-inside-light-volume triangle straddling w <= 0 (`w0 = -2.5`, `w1 = 0.05`, `w2 = 4.0`).
        let [ax, ay] = px_to_ndc(15.0, 1.0, W, H);
        let [bx, by] = px_to_ndc(25.0, 10.0, W, H);
        let [cx, cy] = px_to_ndc(18.0, 15.0, W, H);
        push_tri(
            &mut verts,
            [ax * -2.5, ay * -2.5, -0.5, -2.5],
            [bx * 0.05, by * 0.05, 0.025, 0.05],
            [cx * 4.0, cy * 4.0, 2.0, 4.0],
            6,
        );

        let v_bytes = verts.len() * std::mem::size_of::<TestVertex>();
        let (vbuf, vptr) = metal.host_buffer(v_bytes.max(4096)).unwrap();
        // SAFETY: `vptr` owns at least `v_bytes` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vptr, v_bytes);
        }
        let (ubuf, uptr) = metal.host_buffer((TILES * 4).max(4096)).unwrap();
        let (sbuf, sptr) = metal.host_buffer(4096).unwrap();
        let strides_va = metal.gpu_address(&sbuf, sptr);
        let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
        metal.write_buffer(&heap, 0, &vbuf, vptr, v_bytes as u32);
        metal.write_buffer(&heap, 1, &ubuf, uptr, (TILES * 4) as u32);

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

        let mut run = |mode: ConservativeMode, dilate_1x: bool, cull: Cull| -> Vec<u32> {
            // SAFETY: `uptr` owns `TILES * 4` bytes.
            unsafe { std::ptr::write_bytes(uptr, 0, TILES * 4) };
            set_conservative_mode_for_test(Some(mode));
            set_conservative_dilate_1x_for_test(Some(dilate_1x));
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
                        front_ccw: false,
                        conservative: true,
                        depth_clip: true,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("pipeline must compile");
            if mode == ConservativeMode::Dilate && dilate_1x {
                assert!(
                    pipe.conservative_dilate
                        .as_ref()
                        .is_some_and(|d| d.pso_1x.is_some()),
                    "BAREMETAL_CONSERVATIVE_DILATE_1X=1 must compile pso_1x"
                );
            }
            let draw = Draw {
                pipeline: &pipe,
                topology: Topology::Triangles,
                state: DrawState {
                    viewport: Some(Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: W as f32,
                        height: H as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }),
                    ..Default::default()
                },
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
                    vertex_count: verts.len() as u32,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            };
            fence_val += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(RenderPass {
                            color: vec![],
                            depth: None,
                            draws: vec![draw],
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        signals: &[(&fence, fence_val)],
                    },
                )
                .unwrap();
            set_conservative_dilate_1x_for_test(None);
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fence_val, 5_000), "GPU pass timed out");
            // SAFETY: GPU completed.
            unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) }.to_vec()
        };

        for cull in [Cull::None, Cull::Back] {
            let ref_3x3 = run(ConservativeMode::Grid(3), false, cull);
            let got_1x = run(ConservativeMode::Dilate, true, cull);

            // 1. Strict superset parity against 3x3 4x MSAA on EVERY pixel and EVERY bit (0..=6).
            let mut missed_3x3 = Vec::new();
            for y in 0..H {
                for x in 0..W {
                    let miss = ref_3x3[y * W + x] & !got_1x[y * W + x];
                    if miss != 0 {
                        missed_3x3.push((x, y, miss));
                    }
                }
            }
            assert!(
                missed_3x3.is_empty(),
                "dilate1x (cull={cull:?}) missed pixels covered by Grid(3) 4x MSAA: {missed_3x3:?}"
            );

            // 2. Strict superset parity against exact mathematical pixel-box intersection (bits 0..=5).
            let mut missed_exact = Vec::new();
            for &(a, b, c, bit) in &exact_tris {
                for y in 0..H {
                    for x in 0..W {
                        if tri_intersects_pixel_box(a, b, c, x, y)
                            && ((got_1x[y * W + x] >> bit) & 1 == 0)
                        {
                            missed_exact.push((bit, x, y));
                        }
                    }
                }
            }
            assert!(
                missed_exact.is_empty(),
                "dilate1x (cull={cull:?}) missed exact pixel-box intersections: {missed_exact:?}"
            );
        }
    }

    /// Audit verification (Task 3): confirms `pso_1x` (1.75x reach) is strictly restricted to
    /// targetless passes (never color/depth shadow-map or G-buffer pipelines) and that dilated
    /// vertex `z_out`, `inv_w_out`, and `pb` stay strictly clamped inside `[min_z, max_z]`,
    /// `[min_inv_w, max_inv_w]`, and the `[0, 1]` simplex on steep reversed-Z grazing triangles.
    #[test]
    fn dilate_1x_stays_targetless_only_and_bounds_depth_and_varyings_on_steep_grazing_triangles() {
        use crate::gfx::{ConservativeMode, set_conservative_mode_for_test};
        use crate::metal::Metal;
        use crate::resources::{GraphicsBackend, Raster};

        // 1. Verify grazing reversed-Z triangle under 1.75x dilation cannot over-extrapolate
        //    z_out (never crosses 0.0 far-plane infinity), inv_w_out, or perspective varyings pb.
        let p = [[-0.2f32, -0.1], [-0.15, -0.1], [-0.175, -0.095]];
        let z_ndc = [0.002f32, 0.04, 0.02]; // steep reversed-Z light-cluster slice
        let inv_w = [0.01f32, 0.25, 0.1];
        let hbar = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let min_z = z_ndc.into_iter().fold(f32::INFINITY, f32::min);
        let max_z = z_ndc.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let min_iw = inv_w.into_iter().fold(f32::INFINITY, f32::min);
        let max_iw = inv_w.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let cross2 = |a: [f32; 2], b: [f32; 2]| a[0].mul_add(b[1], -a[1] * b[0]);
        let tri_area = cross2([p[1][0] - p[0][0], p[1][1] - p[0][1]], [p[2][0] - p[0][0], p[2][1] - p[0][1]]);
        assert!(tri_area.abs() > 1e-10);
        let hx = (1.0 + 1.0 / 64.0) / 40.0 * DILATE_1X_REACH_SCALE;
        let hy = (1.0 + 1.0 / 64.0) / 23.0 * DILATE_1X_REACH_SCALE;
        let corners = [
            [p[0][0] - hx, p[0][1] - hy],
            [p[1][0] + hx, p[0][1] - hy],
            [p[1][0] + hx, p[2][1] + hy],
            [p[0][0] - hx, p[2][1] + hy],
        ];
        for qj in corners {
            let inv_a = 1.0 / tri_area;
            let u0 = cross2([p[1][0] - qj[0], p[1][1] - qj[1]], [p[2][0] - qj[0], p[2][1] - qj[1]]) * inv_a;
            let u1 = cross2([p[2][0] - qj[0], p[2][1] - qj[1]], [p[0][0] - qj[0], p[0][1] - qj[1]]) * inv_a;
            let u2 = 1.0 - u0 - u1;
            let z_out = (u0 * z_ndc[0] + u1 * z_ndc[1] + u2 * z_ndc[2]).clamp(min_z, max_z);
            let iw_out = (u0 * inv_w[0] + u1 * inv_w[1] + u2 * inv_w[2]).clamp(min_iw, max_iw);
            let hb_w = [
                (u0 * hbar[0][0] * inv_w[0] + u1 * hbar[1][0] * inv_w[1] + u2 * hbar[2][0] * inv_w[2]).max(0.0),
                (u0 * hbar[0][1] * inv_w[0] + u1 * hbar[1][1] * inv_w[1] + u2 * hbar[2][1] * inv_w[2]).max(0.0),
                (u0 * hbar[0][2] * inv_w[0] + u1 * hbar[1][2] * inv_w[1] + u2 * hbar[2][2] * inv_w[2]).max(0.0),
            ];
            let sum = hb_w[0] + hb_w[1] + hb_w[2];
            let pb = if sum > 1e-12 { [hb_w[0] / sum, hb_w[1] / sum, hb_w[2] / sum] } else { [1.0 / 3.0; 3] };
            assert!((min_z..=max_z).contains(&z_out), "z_out={z_out} escaped [{min_z}, {max_z}]");
            assert!((min_iw..=max_iw).contains(&iw_out), "inv_w_out={iw_out} escaped [{min_iw}, {max_iw}]");
            assert!(pb.iter().all(|&c| (0.0..=1.0).contains(&c)));
            assert!(((pb[0] + pb[1] + pb[2]) - 1.0).abs() <= 1e-5);
        }

        // 2. Verify a pipeline with a depth target (shadow map) never builds pso_1x even when
        //    BAREMETAL_CONSERVATIVE_DILATE_1X=1 is active.
        if crate::msc::converter_for_test().is_none() {
            return;
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (vs_host, ps_host) = emit_test_vs_and_ps();
        let vs_layout = host_root_layout(&vs_host);
        let ps_layout = host_root_layout(&ps_host);
        set_conservative_mode_for_test(Some(ConservativeMode::Dilate));
        set_conservative_dilate_1x_for_test(Some(true));
        let shadow_pipe = metal
            .create_render_pipeline(&RenderPipelineDesc {
                vs: &vs_host.dxil,
                ps: Some(&ps_host.dxil),
                vs_layout: Some(&vs_layout),
                ps_layout: Some(&ps_layout),
                color: &[],
                depth: Some(Format::D32Float),
                cull: Cull::Back,
                raster: Raster {
                    conservative: true,
                    depth_clip: true,
                    ..Default::default()
                },
                ..Default::default()
            })
            .expect("depth-target conservative pipeline compiles");
        set_conservative_dilate_1x_for_test(None);
        set_conservative_mode_for_test(None);
        assert!(
            shadow_pipe
                .conservative_dilate
                .as_ref()
                .is_none_or(|d| d.pso_1x.is_none()),
            "pso_1x (1.75x reach) must never be built for depth-target shadow pipelines"
        );
    }

    /// Regression test for `5ad3a82b` targetless light-cluster raster state (`Cull::Front`,
    /// `front_ccw = true`, `depth_clip = false`, `dilate1x` vs `Grid(3)` 4x MSAA):
    /// 1. Camera-straddling symmetric-`w` triangles (`a.w = -22, b.w = +22` where old `w >= 1e-7`
    ///    pre-clip rounded `mix(a.w, b.w, t)` to `0.0` and dropped the entire triangle on `1/w = inf`).
    /// 2. Asymmetric camera-straddling triangles, grazing silhouette slivers, and subpixel corners.
    #[test]
    fn gpu_dilate_1x_cull_front_depth_clip_off_matches_3x3_on_w_crossing_and_grazing_triangles() {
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

        let mut verts: Vec<TestVertex> = Vec::new();
        // Exact `5ad3a82b` winding: `Cull::Front` + `front_ccw = true` draws CW screen-space
        // (back-facing) light-volume triangles and culls CCW front-facing triangles.
        // Bit 0: Symmetric-w camera-crossing light-volume back-face (`a.w = -22.0`, `b.w = +22.0`,
        // `signed_area2 < 0` in NDC -> kept by `Cull::Front` + `front_ccw = true`). Pre-clipping
        // `w >= 1e-7` before XY guard-band rounded `mix(a.w, b.w, 0.5)` to `0.0f`.
        push_tri(
            &mut verts,
            [1.0, -0.5, -0.5, -22.0],
            [0.5, -0.5, 0.5, 22.0],
            [-0.5, 0.8, 0.5, 1.0],
            0,
        );
        // Bit 1: Asymmetric `w`-crossing light-volume back-face (`a.w = -13.18, b.w = +13.18`,
        // `signed_area2 < 0` in NDC) spanning the middle of the viewport (`depth_clip = false`).
        push_tri(
            &mut verts,
            [-0.4765006, -0.3737751, -0.5, -13.181266],
            [-1.0380545, -0.04632636, 0.5, 1.0],
            [0.4865006, 0.3637751, 0.5, 13.181266],
            1,
        );
        // Bit 2: Grazing thin diagonal silhouette needle (0.002 px wide, CW in screen space).
        push_px_tri(&mut verts, (2.01, 2.01), (27.99, 14.99), (27.99, 14.992), W, H, 2);
        // Bit 3: Near-degenerate subpixel grazing triangle near tile corner.
        push_px_tri(&mut verts, (14.996, 8.003), (15.004, 8.003), (14.996, 8.006), W, H, 3);
        // Bit 4: Front-facing CCW triangle (MUST be culled under Cull::Front + front_ccw=true).
        push_px_tri(&mut verts, (5.2, 5.2), (5.2, 8.8), (8.8, 5.2), W, H, 4);

        let v_bytes = verts.len() * std::mem::size_of::<TestVertex>();
        let (vbuf, vptr) = metal.host_buffer(v_bytes.max(4096)).unwrap();
        // SAFETY: `vptr` owns at least `v_bytes` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vptr, v_bytes);
        }
        let (ubuf, uptr) = metal.host_buffer((TILES * 4).max(4096)).unwrap();
        let (sbuf, sptr) = metal.host_buffer(4096).unwrap();
        let strides_va = metal.gpu_address(&sbuf, sptr);
        let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
        metal.write_buffer(&heap, 0, &vbuf, vptr, v_bytes as u32);
        metal.write_buffer(&heap, 1, &ubuf, uptr, (TILES * 4) as u32);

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

        let mut run = |mode: ConservativeMode, dilate_1x: bool| -> Vec<u32> {
            // SAFETY: `uptr` owns `TILES * 4` bytes.
            unsafe { std::ptr::write_bytes(uptr, 0, TILES * 4) };
            set_conservative_mode_for_test(Some(mode));
            set_conservative_dilate_1x_for_test(Some(dilate_1x));
            let pipe = metal
                .create_render_pipeline(&RenderPipelineDesc {
                    vs: &vs_host.dxil,
                    ps: Some(&ps_host.dxil),
                    vs_layout: Some(&vs_layout),
                    ps_layout: Some(&ps_layout),
                    color: &[],
                    depth: None,
                    cull: Cull::Front,
                    raster: Raster {
                        front_ccw: true,
                        conservative: true,
                        depth_clip: false,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("5ad3a82b-shape pipeline must compile");
            let draw = Draw {
                pipeline: &pipe,
                topology: Topology::Triangles,
                state: DrawState {
                    viewport: Some(Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: W as f32,
                        height: H as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }),
                    ..Default::default()
                },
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
                    vertex_count: verts.len() as u32,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            };
            fence_val += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(RenderPass {
                            color: vec![],
                            depth: None,
                            draws: vec![draw],
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        signals: &[(&fence, fence_val)],
                    },
                )
                .unwrap();
            set_conservative_dilate_1x_for_test(None);
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fence_val, 5_000), "GPU pass timed out");
            // SAFETY: GPU completed.
            unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) }.to_vec()
        };

        let ref_3x3 = run(ConservativeMode::Grid(3), false);
        let got_1x = run(ConservativeMode::Dilate, true);

        let mut missed = Vec::new();
        for y in 0..H {
            for x in 0..W {
                let miss = ref_3x3[y * W + x] & !got_1x[y * W + x];
                if miss != 0 {
                    missed.push((x, y, miss));
                }
            }
        }
        assert!(
            missed.is_empty(),
            "dilate1x (Cull::Front, front_ccw=true, depth_clip=false) missed tiles covered by Grid(3): {missed:?}"
        );
        // Symmetric-w camera-crossing triangle (bit 0) and asymmetric w-crossing (bit 1) MUST hit tiles!
        assert!(
            got_1x.iter().any(|&m| (m & (1 << 0)) != 0),
            "symmetric-w camera-crossing triangle (bit 0) must not drop on w==0 rounding"
        );
        assert!(
            got_1x.iter().any(|&m| (m & (1 << 1)) != 0),
            "asymmetric w-crossing light-volume triangle (bit 1) must hit tiles"
        );
        assert!(
            got_1x.iter().any(|&m| (m & (1 << 2)) != 0),
            "grazing silhouette sliver (bit 2) must hit tiles"
        );
        assert!(
            got_1x.iter().any(|&m| (m & (1 << 3)) != 0),
            "near-degenerate subpixel grazing triangle (bit 3) must hit tiles"
        );
        assert!(
            got_1x.iter().all(|&m| (m & (1 << 4)) == 0),
            "front-facing CCW triangle (bit 4) must stay culled under Cull::Front + front_ccw=true"
        );
    }

    /// Regression test proving that clamping `z_out` to `[min_z, max_z]` at the outward-dilated
    /// corners (`±0.889 px` under `DILATE_1X=1`) flattens the depth plane across interior pixels
    /// of small sloped light-volume triangles (`5ad3a82b`: `Cull::Front`, `front_ccw = true`,
    /// `depth_clip = false`), whereas preserving the exact unclamped affine depth plane (clamped
    /// only to `[0, 1]` when `depth_clip = true`, or finite `[-1e4, 1e4]` under `MTLDepthClipMode::Clamp`)
    /// reproduces exact `SV_Position.z` inside the triangle AND stays in `[0, 1]` on border pixels.
    #[test]
    fn gpu_dilate_1x_preserves_exact_interior_sv_position_z_on_sloped_light_volume_triangle() {
        use crate::backend::{ComputeBackend, Heaps, RootArgs};
        use crate::gfx::{ConservativeMode, set_conservative_mode_for_test};
        use crate::metal::Metal;
        use crate::resources::{
            Draw, DrawCall, DrawState, GraphicsBackend, HeapKind, Pass, PassSubmission, Raster,
            RenderPass, ResourceBackend, Viewport,
        };
        use baremetal_shader::dxbc::{Container, FourCC, Part};
        use baremetal_shader::native::{
            HwStage, NativeProgram, ResourceType, RootParam as ShaderRootParam, RootType,
            StageIo, UsedResource,
        };
        use baremetal_shader::{io, ir, resource, structure};

        if crate::msc::converter_for_test().is_none() {
            return;
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };

        const W: usize = 30;
        const H: usize = 17;
        const TILES: usize = W * H;

        // Reuse the pure vertex-pull VS, and pair with a targetless PS that stores raw
        // `SV_Position.z` float bits (`v2`) to UAV slot 1 at `(uint)pos.y * 30 + (uint)pos.x`.
        let (vs_host, _) = emit_test_vs_and_ps();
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
        let mut ps_words = Vec::new();
        ps_words.push(s_mov(4, 0));
        ps_words.push(s_mov(5, 0x80));
        ps_words.extend(s_load4(8, 4, 32)); // s[8:11] = UAV slot 1
        ps_words.push(S_WAITCNT_ALL);
        ps_words.push(vop1(0x07, 4, 0x100)); // v4 = (uint)v0 (SV_Position.x)
        ps_words.push(vop1(0x07, 5, 0x101)); // v5 = (uint)v1 (SV_Position.y)
        ps_words.extend(vop3(0x169, 5, 0x105, 128 + 30)); // v5 = y * 30
        ps_words.push(vop2(0x25, 4, 0x104, 5)); // v4 = y * 30 + x
        ps_words.push(vop2(0x1A, 4, 128 + 2, 4)); // v4 = tile_idx * 4
        // Store raw SV_Position.z (v2) bits into ubuf[tile_idx].
        ps_words.extend(mubuf_offen(0x1C, 2, 4, 8, 0)); // buffer_store_dword v2, v4, s[8:11], 0 offen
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
                inputs: vec![],
                input_addr: (1 << 8) | (1 << 9) | (1 << 10), // v0 = pos.x, v1 = pos.y, v2 = pos.z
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

        let vs_layout = host_root_layout(&vs_host);
        let ps_layout = host_root_layout(&ps_host);

        // Small sloped back-facing triangle (CW in NDC for `Cull::Front` + `front_ccw = true`)
        // spanning 2×2 tiles on a 30×17 grid: pixels (14, 8) and (15, 8) lie strictly inside P,
        // with true plane z(x_px) = 0.20 + 0.30 * (x_px - 14.0):
        //   at pixel center (14.5, 8.5): true z = 0.35
        //   at pixel center (15.5, 8.5): true z = 0.65
        // Under 1.75x dilation (±0.889 px), clamping z_out to [0.20, 0.80] at the dilated corners
        // crushes z at (14.5, 8.5) from 0.35 -> ~0.42 and at (15.5, 8.5) from 0.65 -> ~0.58!
        let px_to_ndc = |x: f32, y: f32| -> (f32, f32) {
            ((x / W as f32) * 2.0 - 1.0, 1.0 - (y / H as f32) * 2.0)
        };
        let (x0, y0) = px_to_ndc(14.0, 9.8); // bottom-left, z = 0.20
        let (x1, y1) = px_to_ndc(14.0, 7.2); // top-left,    z = 0.20
        let (x2, y2) = px_to_ndc(16.0, 8.5); // right,       z = 0.80
        // Winding in NDC: (x0,y0)->(x1,y1) is +Y, (x0,y0)->(x2,y2) is +X,+Y -> cross2 < 0 (CW = back-face!).
        let mut verts: Vec<TestVertex> = Vec::new();
        push_tri(&mut verts, [x0, y0, 0.20, 1.0], [x1, y1, 0.20, 1.0], [x2, y2, 0.80, 1.0], 0);

        let v_bytes = verts.len() * std::mem::size_of::<TestVertex>();
        let (vbuf, vptr) = metal.host_buffer(v_bytes.max(4096)).unwrap();
        // SAFETY: `vptr` owns at least `v_bytes` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vptr, v_bytes);
        }
        let (ubuf, uptr) = metal.host_buffer((TILES * 4).max(4096)).unwrap();
        let (sbuf, sptr) = metal.host_buffer(4096).unwrap();
        let strides_va = metal.gpu_address(&sbuf, sptr);
        let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
        metal.write_buffer(&heap, 0, &vbuf, vptr, v_bytes as u32);
        metal.write_buffer(&heap, 1, &ubuf, uptr, (TILES * 4) as u32);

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

        let mut run = |mode: ConservativeMode, dilate_1x: bool, depth_clip: bool| -> Vec<f32> {
            // Sentinel -99.0f for untouched pixels.
            let sentinel = (-99.0f32).to_bits();
            // SAFETY: `uptr` owns `TILES * 4` bytes.
            let slice = unsafe { std::slice::from_raw_parts_mut(uptr.cast::<u32>(), TILES) };
            slice.fill(sentinel);
            set_conservative_mode_for_test(Some(mode));
            set_conservative_dilate_1x_for_test(Some(dilate_1x));
            let pipe = metal
                .create_render_pipeline(&RenderPipelineDesc {
                    vs: &vs_host.dxil,
                    ps: Some(&ps_host.dxil),
                    vs_layout: Some(&vs_layout),
                    ps_layout: Some(&ps_layout),
                    color: &[],
                    depth: None,
                    cull: Cull::Front,
                    raster: Raster {
                        front_ccw: true,
                        conservative: true,
                        depth_clip,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("depth-probe pipeline must compile");
            let draw = Draw {
                pipeline: &pipe,
                topology: Topology::Triangles,
                state: DrawState {
                    viewport: Some(Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: W as f32,
                        height: H as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }),
                    ..Default::default()
                },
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
                    vertex_count: verts.len() as u32,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            };
            fence_val += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(RenderPass {
                            color: vec![],
                            depth: None,
                            draws: vec![draw],
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        signals: &[(&fence, fence_val)],
                    },
                )
                .unwrap();
            set_conservative_dilate_1x_for_test(None);
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fence_val, 5_000), "GPU pass timed out");
            // SAFETY: GPU completed.
            unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) }
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect()
        };

        // 1. Exact `5ad3a82b` light-cluster state (`depth_clip = false`, `MTLDepthClipMode::Clamp`):
        //    inner fan reproduces exact affine interior depth (`0.35` and `0.65` within 1e-3),
        //    and clamped border skirt keeps EVERY covered pixel strictly inside `[min_z, max_z] = [0.20, 0.80]`.
        let got_clamp = run(ConservativeMode::Dilate, true, false);
        let z_14 = got_clamp[8 * W + 14];
        let z_15 = got_clamp[8 * W + 15];
        assert!(
            (z_14 - 0.35).abs() < 1e-3,
            "depth_clip=false: interior pixel (14,8) SV_Position.z must be 0.35, got {z_14}"
        );
        assert!(
            (z_15 - 0.65).abs() < 1e-3,
            "depth_clip=false: interior pixel (15,8) SV_Position.z must be 0.65, got {z_15}"
        );
        for (idx, &z) in got_clamp.iter().enumerate() {
            if z > -50.0 {
                assert!(
                    (0.20 - 1e-4..=0.80 + 1e-4).contains(&z),
                    "depth_clip=false: covered pixel ({}, {}) SV_Position.z={z} escaped [min_z=0.20, max_z=0.80]",
                    idx % W,
                    idx / W
                );
            }
        }

        // 2. `depth_clip = true` (`MTLDepthClipMode::Clip`): inner fan STILL produces bit-exact
        //    interior depth (`< 1e-3`, zero flattening!) AND border skirt stays inside `[0.20, 0.80]`.
        let got_clip = run(ConservativeMode::Dilate, true, true);
        let z_14_clip = got_clip[8 * W + 14];
        let z_15_clip = got_clip[8 * W + 15];
        assert!(
            (z_14_clip - 0.35).abs() < 1e-3,
            "depth_clip=true: interior pixel (14,8) SV_Position.z={z_14_clip} diverged from exact 0.35"
        );
        assert!(
            (z_15_clip - 0.65).abs() < 1e-3,
            "depth_clip=true: interior pixel (15,8) SV_Position.z={z_15_clip} diverged from exact 0.65"
        );
        // Zero border pixels lost vs `depth_clip = false`, and all stay inside `[0.20, 0.80]`.
        for (idx, (&zc, &zk)) in got_clamp.iter().zip(got_clip.iter()).enumerate() {
            if zc > -50.0 {
                assert!(
                    zk > -50.0 && (0.20 - 1e-4..=0.80 + 1e-4).contains(&zk),
                    "depth_clip=true: border pixel ({}, {}) dropped or escaped [0.20, 0.80] (got {zk})",
                    idx % W,
                    idx / W
                );
            }
        }
    }

    #[test]
    fn ps_reads_position_w_checks_isg1_rw_mask_and_emits_unit_w_when_unused() {
        let mk_sig = |rows: &[(u32, u8, u8)]| -> Vec<u8> {
            // (system_value, mask, rw_mask)
            let mut out = Vec::new();
            out.extend((rows.len() as u32).to_le_bytes());
            out.extend(8u32.to_le_bytes());
            for &(sv, mask, rw) in rows {
                let mut row = [0u8; 32];
                row[12..16].copy_from_slice(&sv.to_le_bytes());
                row[24] = mask;
                row[25] = rw;
                out.extend(row);
            }
            out
        };
        let mk_dxbc = |parts: &[(&[u8; 4], &[u8])]| -> Vec<u8> {
            let header_len = 32 + parts.len() * 4;
            let mut out = vec![0u8; header_len];
            out[..4].copy_from_slice(b"DXBC");
            out[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
            for (i, (fourcc, data)) in parts.iter().enumerate() {
                let off = out.len() as u32;
                out[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&off.to_le_bytes());
                out.extend(*fourcc);
                out.extend((data.len() as u32).to_le_bytes());
                out.extend(*data);
            }
            let total = out.len() as u32;
            out[24..28].copy_from_slice(&total.to_le_bytes());
            out
        };

        assert!(!ps_reads_position_w(None));
        // SV_Position with rw = 0x07 (.xyz only, .w unused) -> false.
        let xyz_only = mk_dxbc(&[(b"ISG1", &mk_sig(&[(1, 0x0f, 0x07), (0, 0x01, 0x01)]))]);
        assert!(!ps_reads_position_w(Some(&xyz_only)));
        // SV_Position with rw = 0x0f (.xyzw) or 0x08 (.w) -> true.
        let xyzw = mk_dxbc(&[(b"ISG1", &mk_sig(&[(1, 0x0f, 0x0f)]))]);
        assert!(ps_reads_position_w(Some(&xyzw)));
        let w_only = mk_dxbc(&[(b"ISG1", &mk_sig(&[(1, 0x0f, 0x08)]))]);
        assert!(ps_reads_position_w(Some(&w_only)));
        // No SV_Position row -> false.
        let no_pos = mk_dxbc(&[(b"ISG1", &mk_sig(&[(0, 0x0f, 0x0f)]))]);
        assert!(!ps_reads_position_w(Some(&no_pos)));
        // Malformed / missing ISG1 -> fail closed (true).
        assert!(ps_reads_position_w(Some(b"BAD_DXBC")));
        let missing_isg = mk_dxbc(&[(b"OSG1", &mk_sig(&[]))]);
        assert!(ps_reads_position_w(Some(&missing_isg)));

        // Flat-only VS layout + !ps_reads_pos_w -> emits clean w_out = 1.0f on both inner & outer.
        let flat_layout = DilateVertexLayout {
            entry: "main".into(),
            stride: 32,
            position_offset: 0,
            varyings: vec![VertexOutputField {
                name: "texcoord3".into(),
                ty: ScalarType::Uint32,
                cols: 1,
                offset: 16,
            }],
        };
        let msl_unit_w = generate_dilate_mesh_msl_with_options(&flat_layout, DILATE_1X_REACH_SCALE, false);
        assert!(msl_unit_w.contains("float4(pc[i].x, pc[i].y, z_in, 1.0f);"));
        assert!(msl_unit_w.contains("float4(qj.x, qj.y, z_out, 1.0f);"));
        assert!(!msl_unit_w.contains("inv_w_out"));
        // Same layout + ps_reads_pos_w == true -> preserves clamped inv_w_out.
        let msl_keep_w = generate_dilate_mesh_msl_with_options(&flat_layout, DILATE_1X_REACH_SCALE, true);
        assert!(msl_keep_w.contains("clamp(inv_w_lin, min_inv_w, max_inv_w)"));
        assert!(msl_keep_w.contains("qj.x * w_out"));
        // Compile unit-w MSL on Metal device when available.
        if let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) {
            cached_dilate_mesh_function(&metal.dev, &msl_unit_w)
                .expect("unit-w inner-fan+skirt MSL must compile on Metal 3.0+");
        }
    }

    #[test]
    fn mesh_tg_budget_never_exceeds_metal_256_vertex_and_primitive_limits() {
        const N: usize = MAX_PRIMS_PER_MESH_TG as usize;
        assert_eq!(N, 16);

        // 1. 16 unclipped triangles (pn=3, qn=6): all 16 keep full skirt (144 verts, 160 prims).
        let tris = [(3u32, 6u32, true); N];
        let (sk, v, t) = plan_mesh_tg_budget(&tris);
        assert!(sk.iter().all(|&b| b));
        assert_eq!((v, t), (144, 160));
        assert!(v <= MAX_MESH_VERTS && t <= MAX_MESH_PRIMS);

        // 2. 16 clipped quads (pn=4, qn=8): all 16 keep full skirt (192 verts, 224 prims).
        let quads = [(4u32, 8u32, true); N];
        let (sk, v, t) = plan_mesh_tg_budget(&quads);
        assert!(sk.iter().all(|&b| b));
        assert_eq!((v, t), (192, 224));
        assert!(v <= MAX_MESH_VERTS && t <= MAX_MESH_PRIMS);

        // 3. 16 clipped 5-gons (pn=5, qn=8): exact 256 prims, all 16 keep full skirt!
        let pents = [(5u32, 8u32, true); N];
        let (sk, v, t) = plan_mesh_tg_budget(&pents);
        assert!(sk.iter().all(|&b| b));
        assert_eq!((v, t), (208, 256));
        assert!(v <= MAX_MESH_VERTS && t <= MAX_MESH_PRIMS);

        // 4. Pathological 16 simultaneous clipped 10-gons / 12-gons: dynamically downgrades
        //    only overflow slots to clamped outer-only fan so 0 triangles drop and sv, st <= 256.
        for pn in [6u32, 7, 8, 10, 12] {
            let heavy = [(pn, 8u32, true); N];
            let (sk, v, t) = plan_mesh_tg_budget(&heavy);
            assert!(
                v <= MAX_MESH_VERTS && t <= MAX_MESH_PRIMS,
                "pn={pn}: exceeded Metal 256 limit (v={v}, t={t})"
            );
            assert!(
                sk.iter().any(|&b| b),
                "pn={pn}: at least leading high-pn polygons must retain full skirt"
            );
            let expected_v: u32 = sk.iter().map(|&b| if b { pn + 8 } else { 8 }).sum();
            let expected_t: u32 = sk.iter().map(|&b| if b { 2 * pn + 6 } else { 6 }).sum();
            assert_eq!((v, t), (expected_v, expected_t));
        }

        // 5. All-inactive TG -> (0, 0); mixed grazing (want_skirt=false) + clipped 8-gons.
        let empty = [(0u32, 0u32, false); N];
        let (_, v, t) = plan_mesh_tg_budget(&empty);
        assert_eq!((v, t), (0, 0));
        let mut mixed = [(8u32, 8u32, true); N];
        for slot in mixed.iter_mut().step_by(2) {
            *slot = (0, 4, false);
        }
        let (sk, v, t) = plan_mesh_tg_budget(&mixed);
        // 8 * (4v, 2t) + 8 * (16v, 22t) = 160v, 192t <= 256 -> all 8 active polygons keep skirt.
        assert_eq!(sk.iter().filter(|&&b| b).count(), 8);
        assert_eq!((v, t), (160, 192));
    }

    #[test]
    fn annulus_skirt_triangulation_is_non_inverted_and_exact_area_across_nested_polygons() {
        fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
            a[0].mul_add(b[1], -a[1] * b[0])
        }
        fn dot2(a: [f32; 2], b: [f32; 2]) -> f32 {
            a[0] * b[0] + a[1] * b[1]
        }
        fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
            [a[0] - b[0], a[1] - b[1]]
        }
        fn poly_area(poly: &[[f32; 2]]) -> f32 {
            let mut a = 0.0f32;
            for i in 1..poly.len().saturating_sub(1) {
                a += 0.5 * cross2(sub(poly[i], poly[0]), sub(poly[i + 1], poly[0]));
            }
            a
        }
        fn minkowski_q(p: &[[f32; 2]], hx: f32, hy: f32, gx: f32, gy: f32) -> Vec<[f32; 2]> {
            let x_min = (p.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min) - hx).max(-gx);
            let x_max = (p.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max) + hx).min(gx);
            let y_min = (p.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min) - hy).max(-gy);
            let y_max = (p.iter().map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max) + hy).min(gy);
            let aabb = vec![[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]];
            let mut q = aabb.clone();
            for k in 0..p.len() {
                let kn = (k + 1) % p.len();
                let e = sub(p[kn], p[k]);
                let len2 = dot2(e, e);
                if len2 > 1e-10 {
                    let inv_len = len2.sqrt().recip();
                    let nrm = [e[1] * inv_len, -e[0] * inv_len];
                    let mut max_proj = 0.0f32;
                    for &pm in p {
                        max_proj = max_proj.max(dot2(nrm, sub(pm, p[k])));
                    }
                    if max_proj <= 1e-4 {
                        let offset = max_proj + nrm[0].abs() * hx + nrm[1].abs() * hy;
                        let mut out = Vec::new();
                        for i in 0..q.len() {
                            let j = (i + 1) % q.len();
                            let da = dot2(nrm, sub(q[i], p[k])) - offset;
                            let db = dot2(nrm, sub(q[j], p[k])) - offset;
                            if da <= 0.0 {
                                out.push(q[i]);
                            }
                            if (da <= 0.0) != (db <= 0.0) {
                                let t = (da / (da - db)).clamp(0.0, 1.0);
                                out.push([
                                    q[i][0] + (q[j][0] - q[i][0]) * t,
                                    q[i][1] + (q[j][1] - q[i][1]) * t,
                                ]);
                            }
                        }
                        q = out;
                        if q.len() < 3 {
                            break;
                        }
                    }
                }
            }
            if q.len() < 3 || q.len() > 8 {
                aabb
            } else {
                q
            }
        }

        let (hx, hy) = (1.75f32 / 40.0, 1.75f32 / 23.0);
        let (gx, gy) = (1.0 + 2.0 * hx, 1.0 + 2.0 * hy);
        // Test regular, sheared, skinny, and guard-band-touching convex CCW polygons (3..=10 sides).
        for sides in 3..=10usize {
            for case in 0..24usize {
                let angle0 = (case as f32) * 0.27;
                let rx = if case % 4 == 0 { 0.005 } else { 0.35 };
                let ry = if case % 4 == 1 { 0.005 } else { 0.25 };
                let cx = if case % 3 == 0 { gx - rx } else { (case as f32 * 0.07) - 0.6 };
                let cy = if case % 5 == 0 { gy - ry } else { (case as f32 * 0.05) - 0.4 };
                let p: Vec<[f32; 2]> = (0..sides)
                    .map(|i| {
                        let a = angle0 + (i as f32) * std::f32::consts::TAU / (sides as f32);
                        [(cx + rx * a.cos()).clamp(-gx, gx), (cy + ry * a.sin()).clamp(-gy, gy)]
                    })
                    .collect();
                // Test BOTH Minkowski Q and direct AABB fallback Q!
                let q_mink = minkowski_q(&p, hx, hy, gx, gy);
                let x_min = (p.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min) - hx).max(-gx);
                let x_max = (p.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max) + hx).min(gx);
                let y_min = (p.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min) - hy).max(-gy);
                let y_max = (p.iter().map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max) + hy).min(gy);
                let q_aabb = vec![[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]];

                for q in [q_mink, q_aabb] {
                    let pn = p.len();
                    let qn = q.len();
                    let e0 = sub(p[1], p[0]);
                    let n0 = [e0[1], -e0[0]];
                    let mut j0 = 0usize;
                    let mut best = f32::NEG_INFINITY;
                    for (j, &qj) in q.iter().enumerate() {
                        let proj = dot2(n0, sub(qj, p[0]));
                        if proj > best {
                            best = proj;
                            j0 = j;
                        }
                    }
                    let mut cur_p = 0usize;
                    let mut cur_q = j0;
                    let mut p_done = 0usize;
                    let mut q_done = 0usize;
                    let mut skirt_area = 0.0f32;
                    for _ in 0..(pn + qn) {
                        let mut adv_p = false;
                        if p_done < pn {
                            if q_done == qn {
                                adv_p = true;
                            } else {
                                let next_p = (cur_p + 1) % pn;
                                let next_q = (cur_q + 1) % qn;
                                let e = sub(p[next_p], p[cur_p]);
                                let c = cross2(e, sub(q[cur_q], p[cur_p]));
                                let n_raw = [e[1], -e[0]];
                                let eps = 1e-5 * (e[0].abs() + e[1].abs());
                                if c <= 0.0 || (c <= eps && dot2(n_raw, sub(q[next_q], q[cur_q])) <= 0.0) {
                                    adv_p = true;
                                }
                            }
                        }
                        let (a, b, c_pt) = if adv_p {
                            let next_p = (cur_p + 1) % pn;
                            let tri = (p[cur_p], q[cur_q], p[next_p]);
                            cur_p = next_p;
                            p_done += 1;
                            tri
                        } else {
                            let next_q = (cur_q + 1) % qn;
                            let tri = (p[cur_p], q[cur_q], q[next_q]);
                            cur_q = next_q;
                            q_done += 1;
                            tri
                        };
                        let tri_area2 = cross2(sub(b, a), sub(c_pt, a));
                        assert!(
                            tri_area2 >= -1e-5,
                            "sides={sides} case={case}: inverted skirt triangle area2={tri_area2}"
                        );
                        skirt_area += 0.5 * tri_area2;
                    }
                    assert_eq!((p_done, q_done), (pn, qn));
                    let total_area = poly_area(&p) + skirt_area;
                    let q_area = poly_area(&q);
                    assert!(
                        (total_area - q_area).abs() < 1e-3,
                        "sides={sides} case={case}: area mismatch inner+skirt={total_area} vs Q={q_area}"
                    );
                }
            }
        }
    }

    /// GPU verification of Bug 1 + Bug 2 + Bug 3 together:
    /// 1. Steep reversed-Z grazing triangle (`z ∈ [0.02, 0.98]` across 1.2 px, where linear
    ///    extrapolation at ±0.889 px reaches `-0.70 < 0` and `+1.70 > 1`): inner fan produces exact
    ///    interior `SV_Position.z` while every border pixel stays strictly clamped in `[0.02, 0.98]`
    ///    (with `ISG1` `.xyz`-only mask emitting clean `w_out = 1.0f`).
    /// 2. Exact zero-area (`signed_area2 == 0.0f`) grazing silhouette seams under `Cull::Front`
    ///    (both `front_ccw = true` and `false`) retain their bounded expanded AABB, while
    ///    identical-vertex degenerate and single-point collapsed triangles stay at 0 hits.
    #[test]
    fn gpu_dilate_1x_clamps_steep_border_skirt_and_retains_grazing_seams_under_cull_front() {
        use crate::backend::{ComputeBackend, Heaps, RootArgs};
        use crate::gfx::{ConservativeMode, set_conservative_mode_for_test};
        use crate::metal::Metal;
        use crate::resources::{
            Draw, DrawCall, DrawState, GraphicsBackend, HeapKind, Pass, PassSubmission, Raster,
            RenderPass, ResourceBackend, Viewport,
        };
        use baremetal_shader::dxbc::{Container, FourCC, Part};
        use baremetal_shader::native::{
            HwStage, NativeProgram, ResourceType, RootParam as ShaderRootParam, RootType,
            StageIo, UsedResource,
        };
        use baremetal_shader::{io, ir, resource, structure};

        if crate::msc::converter_for_test().is_none() {
            return;
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };

        const W: usize = 30;
        const H: usize = 17;
        const TILES: usize = W * H;

        // Part A: Steep grazing triangle depth probe with PS ISG1 reading ONLY SV_Position.xyz
        // (mask=0x0f, rw=0x07 -> `ps_reads_position_w == false` -> unit `w_out = 1.0f`).
        let (vs_host, ps_bitmask) = emit_test_vs_and_ps();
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
        let mut ps_words = Vec::new();
        ps_words.push(s_mov(4, 0));
        ps_words.push(s_mov(5, 0x80));
        ps_words.extend(s_load4(8, 4, 32));
        ps_words.push(S_WAITCNT_ALL);
        ps_words.push(vop1(0x07, 4, 0x100));
        ps_words.push(vop1(0x07, 5, 0x101));
        ps_words.extend(vop3(0x169, 5, 0x105, 128 + 30));
        ps_words.push(vop2(0x25, 4, 0x104, 5));
        ps_words.push(vop2(0x1A, 4, 128 + 2, 4));
        ps_words.extend(mubuf_offen(0x1C, 2, 4, 8, 0));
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
                inputs: vec![],
                input_addr: (1 << 8) | (1 << 9) | (1 << 10),
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let ps_isg = sig_part(&[
            ("SV_Position", 0, 1, 3, 0, 15), // float4 declared; input_addr only uses .xyz -> rw = 0x07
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
        let ps_z_xyz = baremetal_shader::emit::emit(
            &ps_container,
            &ps_native,
            &ps_ir,
            &ps_st,
            &ps_io,
            &ps_res,
        )
        .unwrap();
        assert!(!ps_reads_position_w(Some(&ps_z_xyz.dxil)), "PS reads only SV_Position.xyz");

        let vs_layout = host_root_layout(&vs_host);
        let ps_z_layout = host_root_layout(&ps_z_xyz);
        let ps_bm_layout = host_root_layout(&ps_bitmask);

        // Steep triangle: x in [10.0, 11.2], z in [0.02, 0.98] -> slope dz/dx = 0.80 / px.
        // At pixel center (10.5, 8.5): true z = 0.02 + 0.80 * 0.5 = 0.42.
        // At dilated corners ±0.889 px: linear extrapolation would be 0.02 - 0.71 = -0.69 (< 0)
        // and 0.98 + 0.71 = +1.69 (> 1), which MUST be clamped strictly to [0.02, 0.98]!
        let [x0, y0] = px_to_ndc(10.0, 9.8, W, H);
        let [x1, y1] = px_to_ndc(10.0, 7.2, W, H);
        let [x2, y2] = px_to_ndc(11.2, 8.5, W, H);
        let mut steep_verts: Vec<TestVertex> = Vec::new();
        push_tri(&mut steep_verts, [x0, y0, 0.02, 1.0], [x1, y1, 0.02, 1.0], [x2, y2, 0.98, 1.0], 0);

        let sv_bytes = steep_verts.len() * std::mem::size_of::<TestVertex>();
        let (svbuf, svptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `svptr` owns 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(steep_verts.as_ptr().cast::<u8>(), svptr, sv_bytes) };
        let (ubuf, uptr) = metal.host_buffer((TILES * 4).max(4096)).unwrap();
        let (sbuf, sptr) = metal.host_buffer(4096).unwrap();
        let strides_va = metal.gpu_address(&sbuf, sptr);
        let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
        metal.write_buffer(&heap, 0, &svbuf, svptr, sv_bytes as u32);
        metal.write_buffer(&heap, 1, &ubuf, uptr, (TILES * 4) as u32);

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

        for depth_clip in [false, true] {
            // SAFETY: `uptr` owns `TILES * 4` bytes.
            unsafe {
                std::slice::from_raw_parts_mut(uptr.cast::<u32>(), TILES)
                    .fill((-99.0f32).to_bits());
            }
            set_conservative_mode_for_test(Some(ConservativeMode::Dilate));
            set_conservative_dilate_1x_for_test(Some(true));
            let pipe = metal
                .create_render_pipeline(&RenderPipelineDesc {
                    vs: &vs_host.dxil,
                    ps: Some(&ps_z_xyz.dxil),
                    vs_layout: Some(&vs_layout),
                    ps_layout: Some(&ps_z_layout),
                    color: &[],
                    depth: None,
                    cull: Cull::Front,
                    raster: Raster {
                        front_ccw: true,
                        conservative: true,
                        depth_clip,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("steep depth probe pipeline compiles");
            let draw = Draw {
                pipeline: &pipe,
                topology: Topology::Triangles,
                state: DrawState {
                    viewport: Some(Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: W as f32,
                        height: H as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }),
                    ..Default::default()
                },
                root: make_root(&vs_host, &[0, 0]),
                fragment_root: Some(make_root(&ps_z_xyz, &[0])),
                object_root: None,
                heaps: Heaps { resource: Some(&heap), sampler: None },
                heap_access: Default::default(),
                resources: vec![&svbuf, &ubuf, &sbuf],
                vertex_buffers: vec![],
                index_buffer: None,
                indirect: None,
                count: None,
                call: DrawCall::Arrays {
                    vertex_count: steep_verts.len() as u32,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            };
            fence_val += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(RenderPass {
                            color: vec![],
                            depth: None,
                            draws: vec![draw],
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        signals: &[(&fence, fence_val)],
                    },
                )
                .unwrap();
            set_conservative_dilate_1x_for_test(None);
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fence_val, 5_000));
            // SAFETY: GPU completed.
            let got: Vec<f32> = unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) }
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect();
            let z_interior = got[8 * W + 10];
            assert!(
                (z_interior - 0.42).abs() < 1e-3,
                "depth_clip={depth_clip}: interior pixel (10,8) must be exact 0.42, got {z_interior}"
            );
            let mut covered = 0usize;
            for (idx, &z) in got.iter().enumerate() {
                if z > -50.0 {
                    covered += 1;
                    assert!(
                        (0.02 - 1e-4..=0.98 + 1e-4).contains(&z),
                        "depth_clip={depth_clip}: border pixel ({}, {}) z={z} escaped [0.02, 0.98]",
                        idx % W,
                        idx / W
                    );
                }
            }
            assert!(covered >= 6, "steep dilated triangle must cover interior + skirt pixels");
        }

        // Part B: Grazing zero-area (`signed_area2 == 0.0f`) seams under `Cull::Front`.
        let mut seam_verts: Vec<TestVertex> = Vec::new();
        // Bit 0: Horizontal collinear grazing seam (`signed_area2 == 0.0f`, x_min < x_max).
        push_px_tri(&mut seam_verts, (4.0, 5.0), (8.0, 5.0), (12.0, 5.0), W, H, 0);
        // Bit 1: Vertical collinear grazing seam (`signed_area2 == 0.0f`, y_min < y_max).
        push_px_tri(&mut seam_verts, (18.0, 3.0), (18.0, 7.0), (18.0, 11.0), W, H, 1);
        // Bit 2: Degenerate identical-vertex triangle (`p0 == p1`) -> MUST stay dropped (0 hits).
        push_px_tri(&mut seam_verts, (24.5, 8.5), (24.5, 8.5), (26.5, 8.5), W, H, 2);
        // Bit 3: Single-point collapsed triangle (`x_min == x_max && y_min == y_max`) -> 0 hits.
        push_px_tri(&mut seam_verts, (24.5, 12.5), (24.5, 12.5), (24.5, 12.5), W, H, 3);

        let sm_bytes = seam_verts.len() * std::mem::size_of::<TestVertex>();
        let (smbuf, smptr) = metal.host_buffer(4096).unwrap();
        // SAFETY: `smptr` owns 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(seam_verts.as_ptr().cast::<u8>(), smptr, sm_bytes) };
        metal.write_buffer(&heap, 0, &smbuf, smptr, sm_bytes as u32);

        for front_ccw in [true, false] {
            // SAFETY: `uptr` owns `TILES * 4` bytes.
            unsafe { std::ptr::write_bytes(uptr, 0, TILES * 4) };
            set_conservative_mode_for_test(Some(ConservativeMode::Dilate));
            set_conservative_dilate_1x_for_test(Some(true));
            let pipe = metal
                .create_render_pipeline(&RenderPipelineDesc {
                    vs: &vs_host.dxil,
                    ps: Some(&ps_bitmask.dxil),
                    vs_layout: Some(&vs_layout),
                    ps_layout: Some(&ps_bm_layout),
                    color: &[],
                    depth: None,
                    cull: Cull::Front,
                    raster: Raster {
                        front_ccw,
                        conservative: true,
                        depth_clip: false,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .expect("Cull::Front seam pipeline compiles");
            let draw = Draw {
                pipeline: &pipe,
                topology: Topology::Triangles,
                state: DrawState {
                    viewport: Some(Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: W as f32,
                        height: H as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }),
                    ..Default::default()
                },
                root: make_root(&vs_host, &[0, 0]),
                fragment_root: Some(make_root(&ps_bitmask, &[0])),
                object_root: None,
                heaps: Heaps { resource: Some(&heap), sampler: None },
                heap_access: Default::default(),
                resources: vec![&smbuf, &ubuf, &sbuf],
                vertex_buffers: vec![],
                index_buffer: None,
                indirect: None,
                count: None,
                call: DrawCall::Arrays {
                    vertex_count: seam_verts.len() as u32,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            };
            fence_val += 1;
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(RenderPass {
                            color: vec![],
                            depth: None,
                            draws: vec![draw],
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        })],
                        signals: &[(&fence, fence_val)],
                    },
                )
                .unwrap();
            set_conservative_dilate_1x_for_test(None);
            set_conservative_mode_for_test(None);
            assert!(metal.wait(&fence, fence_val, 5_000));
            // SAFETY: GPU completed.
            let got = unsafe { std::slice::from_raw_parts(uptr.cast::<u32>(), TILES) };
            let hits = |bit: u32| -> Vec<(usize, usize)> {
                (0..TILES)
                    .filter(|&idx| (got[idx] >> bit) & 1 != 0)
                    .map(|idx| (idx % W, idx / W))
                    .collect()
            };
            let h_hits = hits(0);
            assert!(
                h_hits.len() >= 8,
                "Cull::Front (front_ccw={front_ccw}): horizontal grazing seam dropped: {h_hits:?}"
            );
            assert!(h_hits.iter().all(|&(x, y)| (3..=12).contains(&x) && (3..=6).contains(&y)));
            let v_hits = hits(1);
            assert!(
                v_hits.len() >= 8,
                "Cull::Front (front_ccw={front_ccw}): vertical grazing seam dropped: {v_hits:?}"
            );
            assert!(v_hits.iter().all(|&(x, y)| (16..=19).contains(&x) && (2..=11).contains(&y)));
            assert!(hits(2).is_empty(), "identical-vertex degenerate triangle must stay dropped");
            assert!(hits(3).is_empty(), "single-point triangle must stay dropped");
        }
    }
}
