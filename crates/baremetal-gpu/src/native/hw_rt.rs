//! Stage 4 HW RT: Xbox BVH → Metal AS feed (`BAREMETAL_HW_RT`; `vrt1`/`3` = C3.1 VRT1 images).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
pub const INPUTS_BYTES: usize = 24;
/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`.
pub const BUILD_DESC_BYTES: usize = 48;
/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`.
pub const BATCHED_DESC2_BYTES: usize = 80;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`.
pub const GEOMETRY_DESC_BYTES: usize = 56;
/// `D3D12_RAYTRACING_INSTANCE_DESC`.
pub const INSTANCE_DESC_BYTES: usize = 64;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC`.
pub const POSTBUILD_DESC_BYTES: usize = 16;

const LAYOUT_ARRAY: u32 = 0;
const LAYOUT_ARRAY_OF_POINTERS: u32 = 1;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE`.
pub mod kind {
    pub const TOP: u32 = 0;
    pub const BOTTOM: u32 = 1;
}

/// DXGI formats used by triangle geometry.
pub mod dxgi {
    pub const UNKNOWN: u32 = 0;
    pub const R32G32B32_FLOAT: u32 = 6;
    pub const R16G16B16A16_FLOAT: u32 = 10;
    pub const R16G16B16A16_SNORM: u32 = 13;
    pub const R32G32_FLOAT: u32 = 16;
    pub const R16G16_FLOAT: u32 = 34;
    pub const R16G16_SNORM: u32 = 37;
    pub const R32_TYPELESS: u32 = 39;
    pub const R32_UINT: u32 = 42;
    pub const R16_TYPELESS: u32 = 53;
    pub const R16_UINT: u32 = 57;
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8"))
}

/// Whether Stage 4 recording is armed (`BAREMETAL_HW_RT=1`/`safe`/`2`/`vrt1`/`3`). Cached once.
#[inline]
pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ARM.load(Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
            Some("1") | Some("safe") | Some("2") | Some("vrt1") | Some("3")
        )
    })
}

/// Whether `BAREMETAL_HW_RT=safe` or `2` (visibility/shadow walks only) is selected.
#[inline]
pub fn safe_mode() -> bool {
    static SAFE: OnceLock<bool> = OnceLock::new();
    *SAFE.get_or_init(|| {
        matches!(
            std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
            Some("safe") | Some("2")
        )
    })
}

/// Whether `BAREMETAL_HW_RT=vrt1` or `3` (MetalX C3.1 multi-slot Apple9 RTGI bridge).
#[inline]
pub fn vrt1_mode() -> bool {
    static VRT1: OnceLock<bool> = OnceLock::new();
    *VRT1.get_or_init(|| parse_vrt1_mode(std::env::var("BAREMETAL_HW_RT").ok().as_deref()))
}

/// `BAREMETAL_HW_RT=vrt1` / `3`.
#[inline]
pub fn parse_vrt1_mode(value: Option<&str>) -> bool {
    matches!(value, Some("vrt1") | Some("3"))
}

/// `BAREMETAL_RTGI_HALF_RATE`: `0` off (default); `1` = GI diffuse every 2nd frame; `2` = every 3rd.
#[inline]
pub fn rtgi_half_rate() -> u32 {
    static RATE: OnceLock<u32> = OnceLock::new();
    *RATE.get_or_init(|| parse_rtgi_half_rate(std::env::var("BAREMETAL_RTGI_HALF_RATE").ok().as_deref()))
}

/// Parse `BAREMETAL_RTGI_HALF_RATE` (`0`/`unset` → off).
#[inline]
pub fn parse_rtgi_half_rate(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Skip a non-shadow RTGI diffuse bounce update under [`rtgi_half_rate`] (no-op when rate is 0).
#[inline]
pub fn should_skip_rtgi_frame(frame: u64, is_gi_diffuse: bool) -> bool {
    should_skip_rtgi_frame_with(rtgi_half_rate(), frame, is_gi_diffuse)
}

/// Pure half-rate predicate (`rate` from [`parse_rtgi_half_rate`]).
#[inline]
pub fn should_skip_rtgi_frame_with(rate: u32, frame: u64, is_gi_diffuse: bool) -> bool {
    if !is_gi_diffuse || rate == 0 {
        return false;
    }
    // rate 1 → period 2 (every 2nd frame); rate 2 → period 3 (every 3rd).
    frame % u64::from(rate.saturating_add(1)) != 0
}

#[cfg(test)]
static TEST_ARM: AtomicBool = AtomicBool::new(false);

/// Arms the recorder for unit tests without relying on process-wide env caching.
#[cfg(test)]
pub fn arm_for_test() {
    TEST_ARM.store(true, Ordering::Relaxed);
}

#[cfg(test)]
pub fn disarm_for_test() {
    TEST_ARM.store(false, Ordering::Relaxed);
}

/// Triangle geometry inside a BLAS build.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HwRtGeometry {
    pub flags: u32,
    pub transform_va: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_va: u64,
    pub vertex_va: u64,
    pub vertex_stride: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwRtPostbuild {
    pub dest_va: u64,
    pub info_type: u32,
}

pub mod postbuild_info {
    pub const COMPACTED_SIZE: u32 = 0;
    pub const CURRENT_SIZE: u32 = 3;
    pub const SERIALIZATION: u32 = 2;
}

/// One `D3D12_RAYTRACING_INSTANCE_DESC` (64 bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwRtInstance {
    /// Row-major 3×4 affine matrix. Translation is `(transform[0][3], transform[1][3], transform[2][3])`.
    pub transform: [[f32; 4]; 3],
    pub instance_id: u32,
    pub mask: u8,
    pub contribution: u32,
    pub flags: u8,
    pub blas_va: u64,
}

impl HwRtInstance {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < INSTANCE_DESC_BYTES {
            return None;
        }
        let transform = std::array::from_fn(|r| {
            std::array::from_fn(|c| f32::from_bits(u32_at(bytes, 16 * r + 4 * c)))
        });
        let id = u32_at(bytes, 48);
        let contribution = u32_at(bytes, 52);
        Some(Self {
            transform,
            instance_id: id & 0x00ff_ffff,
            mask: (id >> 24) as u8,
            contribution: contribution & 0x00ff_ffff,
            flags: (contribution >> 24) as u8,
            blas_va: u64_at(bytes, 56),
        })
    }
}

/// Bottom-level build request.
#[derive(Clone, Debug, PartialEq)]
pub struct HwRtBlasBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub scratch_va: u64,
    pub flags: u32,
    pub geometries: Vec<HwRtGeometry>,
    pub postbuild: Vec<HwRtPostbuild>,
    pub rehydrate: bool,
}

/// Top-level build: instances resolved at drain (title VA kept for that).
#[derive(Clone, Debug, PartialEq)]
pub struct HwRtTlasBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub scratch_va: u64,
    pub flags: u32,
    /// Eager copy when already mapped (tests); drain re-reads via VA when empty.
    pub instances: Vec<HwRtInstance>,
    pub instance_descs_va: u64,
    pub instance_count: u32,
    pub instance_layout: u32,
    pub postbuild: Vec<HwRtPostbuild>,
    pub rehydrate: bool,
}

/// One recorded builder operation.
#[derive(Clone, Debug, PartialEq)]
pub enum HwRtCommand {
    Blas(HwRtBlasBuild),
    Tlas(HwRtTlasBuild),
    Copy { dst: u64, src: u64, mode: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawInputs {
    pub kind: u32,
    pub flags: u32,
    pub count: u32,
    pub layout: u32,
    pub descs: u64,
}

impl RawInputs {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < INPUTS_BYTES {
            return None;
        }
        Some(Self {
            kind: u32_at(bytes, 0),
            flags: u32_at(bytes, 4),
            count: u32_at(bytes, 8),
            layout: u32_at(bytes, 12),
            descs: u64_at(bytes, 16),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawBuildDesc {
    pub dest: u64,
    pub inputs: RawInputs,
    pub source: u64,
    pub scratch: u64,
}

impl RawBuildDesc {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < BUILD_DESC_BYTES {
            return None;
        }
        Some(Self {
            dest: u64_at(bytes, 0),
            inputs: RawInputs::parse(&bytes[8..8 + INPUTS_BYTES])?,
            source: u64_at(bytes, 32),
            scratch: u64_at(bytes, 40),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawBatchedDesc2 {
    pub build: RawBuildDesc,
    pub postbuild_count: u32,
    pub postbuild: u64,
    pub tail: [u64; 2],
}

impl RawBatchedDesc2 {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < BATCHED_DESC2_BYTES {
            return None;
        }
        Some(Self {
            build: RawBuildDesc::parse(&bytes[..BUILD_DESC_BYTES])?,
            postbuild_count: u32_at(bytes, 48),
            postbuild: u64_at(bytes, 56),
            tail: [u64_at(bytes, 64), u64_at(bytes, 72)],
        })
    }
}

/// Parse one geometry descriptor; AABBs / unknown types yield `None` (skipped cleanly).
pub fn parse_triangle_geometry(bytes: &[u8]) -> Option<HwRtGeometry> {
    if bytes.len() < GEOMETRY_DESC_BYTES {
        return None;
    }
    if u32_at(bytes, 0) != 0 {
        return None;
    }
    Some(HwRtGeometry {
        flags: u32_at(bytes, 4),
        transform_va: u64_at(bytes, 8),
        index_format: u32_at(bytes, 16),
        vertex_format: u32_at(bytes, 20),
        index_count: u32_at(bytes, 24),
        vertex_count: u32_at(bytes, 28),
        index_va: u64_at(bytes, 32),
        vertex_va: u64_at(bytes, 40),
        vertex_stride: u64_at(bytes, 48),
    })
}

/// Metal vertex attribute format for a DXGI vertex format, when supported.
/// Format 16 → Float3 (30) when Xbox decode is on; Float2 (29) legacy otherwise.
pub fn metal_vertex_format(dxgi_format: u32) -> Option<u32> {
    match dxgi_format {
        2 | dxgi::R32G32B32_FLOAT => Some(30), // Float3 (RGBA32F reads XYZ)
        dxgi::R16G16B16A16_FLOAT => Some(26),  // Half3
        11 => Some(24),                       // R16G16B16A16_UNORM -> UShort3Normalized
        dxgi::R16G16B16A16_SNORM => Some(23),  // Short3Normalized
        dxgi::R32G32_FLOAT if super::hw_rt_decode::enabled() => Some(30), // Float3 after Xbox decode
        dxgi::R32G32_FLOAT => Some(29),                                  // Float2 (legacy)
        dxgi::R16G16_FLOAT => Some(25),                                  // Half2
        dxgi::R16G16_SNORM => Some(22),                                  // Short2Normalized
        _ => None,
    }
}

/// Index width: 2 = u16, 4 = u32; `None` if unsupported (including empty / unknown).
pub fn index_stride(dxgi_format: u32) -> Option<u32> {
    match dxgi_format {
        dxgi::UNKNOWN => Some(0),
        dxgi::R16_UINT | dxgi::R16_TYPELESS => Some(2),
        dxgi::R32_UINT | dxgi::R32_TYPELESS => Some(4),
        _ => None,
    }
}

/// Whether this triangle geometry can be given to Metal as-is.
pub fn geometry_supported(g: &HwRtGeometry) -> bool {
    metal_vertex_format(g.vertex_format).is_some()
        && index_stride(g.index_format).is_some()
        && g.vertex_count > 0
        && g.vertex_va != 0
        && (g.index_format == dxgi::UNKNOWN || (g.index_count >= 3 && g.index_va != 0))
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
pub mod build_flags {
    pub const ALLOW_UPDATE: u32 = 0x1;
    pub const ALLOW_COMPACTION: u32 = 0x2;
    pub const PREFER_FAST_TRACE: u32 = 0x4;
    pub const PREFER_FAST_BUILD: u32 = 0x8;
    pub const MINIMIZE_MEMORY: u32 = 0x10;
    pub const PERFORM_UPDATE: u32 = 0x20;
}

/// True only for `PERFORM_UPDATE` (in-place refit). `ALLOW_UPDATE` alone still allows geom-sig dedup.
#[inline]
pub fn is_blas_update(flags: u32) -> bool {
    flags & build_flags::PERFORM_UPDATE != 0
}

/// Fast geometry-descriptor signature (VAs, counts, formats, strides, transform) — ignores build flags.
/// Address/count identity alone is not enough for PERFORM_UPDATE reuse; write gens are required too.
pub fn geometry_signature<'a>(geometries: impl IntoIterator<Item = &'a HwRtGeometry>) -> u64 {
    let mut h = 0xC6A4_A793_5BD1_E995u64;
    for g in geometries {
        h ^= g.vertex_va.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = h.rotate_left(13);
        h ^= g.index_va.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= (u64::from(g.vertex_count) << 32) ^ u64::from(g.index_count);
        h ^= (u64::from(g.vertex_format) << 16) ^ u64::from(g.index_format);
        h ^= g.vertex_stride.wrapping_mul(0x1656_67B1_9E37_79B9);
        h ^= g.transform_va;
        h ^= u64::from(g.flags);
    }
    h
}

fn array_len(size: usize, count: usize) -> Option<usize> {
    size.checked_mul(count)
}

/// Read `len` bytes at title VA via [`super::safe_read`]; never faults.
pub fn read_title(va: u64, len: usize) -> Option<Vec<u8>> {
    if va == 0 || len == 0 {
        return Some(Vec::new());
    }
    if len > isize::MAX as usize {
        return None;
    }
    let mut out = vec![0u8; len];
    if !super::safe_read(va as usize as *const u8, &mut out) {
        return None;
    }
    Some(out)
}

fn read_geometries(inputs: &RawInputs) -> Option<Vec<HwRtGeometry>> {
    let count = inputs.count as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    match inputs.layout {
        LAYOUT_ARRAY => {
            let all = read_title(inputs.descs, array_len(GEOMETRY_DESC_BYTES, count)?)?;
            Some(
                // Preserve 1:1 geometry indices: non-triangle/empty descriptors stay as empty placeholders.
                all.chunks_exact(GEOMETRY_DESC_BYTES)
                    .map(|b| parse_triangle_geometry(b).unwrap_or_default())
                    .collect(),
            )
        }
        LAYOUT_ARRAY_OF_POINTERS => {
            let table = read_title(inputs.descs, array_len(8, count)?)?;
            let mut out = Vec::with_capacity(count);
            for p in table.chunks_exact(8) {
                let va = u64_at(p, 0);
                let desc = read_title(va, GEOMETRY_DESC_BYTES)?;
                out.push(parse_triangle_geometry(&desc).unwrap_or_default());
            }
            Some(out)
        }
        _ => None,
    }
}

fn read_instances(inputs: &RawInputs) -> Option<Vec<HwRtInstance>> {
    let count = inputs.count as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    match inputs.layout {
        LAYOUT_ARRAY => {
            let all = read_title(inputs.descs, array_len(INSTANCE_DESC_BYTES, count)?)?;
            Some(
                all.chunks_exact(INSTANCE_DESC_BYTES)
                    .filter_map(HwRtInstance::parse)
                    .collect(),
            )
        }
        LAYOUT_ARRAY_OF_POINTERS => {
            let table = read_title(inputs.descs, array_len(8, count)?)?;
            let mut out = Vec::with_capacity(count);
            for p in table.chunks_exact(8) {
                let va = u64_at(p, 0);
                let desc = read_title(va, INSTANCE_DESC_BYTES)?;
                if let Some(i) = HwRtInstance::parse(&desc) {
                    out.push(i);
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn read_postbuild(va: u64, count: u32) -> Vec<HwRtPostbuild> {
    let n = count as usize;
    if n == 0 || va == 0 {
        return Vec::new();
    }
    let Some(len) = array_len(POSTBUILD_DESC_BYTES, n) else {
        return Vec::new();
    };
    let Some(bytes) = read_title(va, len) else {
        return Vec::new();
    };
    bytes
        .chunks_exact(POSTBUILD_DESC_BYTES)
        .map(|b| HwRtPostbuild {
            dest_va: u64_at(b, 0),
            info_type: u32_at(b, 8),
        })
        .collect()
}

/// Parse one build descriptor (`None` if unsupported kind). TLAS instances are
/// deferred to [`resolve_tlas_instances`] so a failed eager read cannot drop a batch.
pub fn parse_build(desc: &RawBuildDesc, rehydrate: bool) -> Option<HwRtCommand> {
    parse_build_with_postbuild(desc, Vec::new(), rehydrate)
}

pub fn parse_build_with_postbuild(
    desc: &RawBuildDesc,
    postbuild: Vec<HwRtPostbuild>,
    rehydrate: bool,
) -> Option<HwRtCommand> {
    match desc.inputs.kind {
        kind::BOTTOM => Some(HwRtCommand::Blas(HwRtBlasBuild {
            dest_va: desc.dest,
            source_va: desc.source,
            scratch_va: desc.scratch,
            flags: desc.inputs.flags,
            geometries: read_geometries(&desc.inputs).unwrap_or_default(),
            postbuild,
            rehydrate,
        })),
        kind::TOP => {
            let instances = read_instances(&desc.inputs).unwrap_or_default();
            Some(HwRtCommand::Tlas(HwRtTlasBuild {
                dest_va: desc.dest,
                source_va: desc.source,
                scratch_va: desc.scratch,
                flags: desc.inputs.flags,
                instances,
                instance_descs_va: desc.inputs.descs,
                instance_count: desc.inputs.count,
                instance_layout: desc.inputs.layout,
                postbuild,
                rehydrate,
            }))
        }
        _ => None,
    }
}

/// Resolve TLAS instance descriptors from title memory (drain path).
pub fn resolve_tlas_instances(build: &HwRtTlasBuild) -> Vec<HwRtInstance> {
    let inputs = RawInputs {
        kind: kind::TOP,
        flags: build.flags,
        count: build.instance_count,
        layout: build.instance_layout,
        descs: build.instance_descs_va,
    };
    let fresh = read_instances(&inputs).unwrap_or_default();
    if !fresh.is_empty() {
        return fresh;
    }
    build.instances.clone()
}

// --- MetalX C3.1 VRT1 structure images (title memory) ---------------------------------

/// Live top-level slots `1..=8` (slot 0 = empty TLAS / BLAS).
pub const VRT1_TOP_SLOTS: u32 = 8;
/// `'VRT1'` stub offset.
pub const VRT1_STUB: usize = 0x40;
/// Little-endian `'VRT1'`.
pub const VRT1_STUB_MAGIC: u32 = 0x3154_5256;
pub const VRT1_STUB_SLOT: usize = 0x44;
pub const VRT1_STUB_RESOURCE_ID: usize = 0x48;
pub const VRT1_STUB_GENERATION: usize = 0x50;
pub const VRT1_STUB_INSTANCES: usize = 0x54;
/// Empty 32-bit box node.
pub const VRT1_IMAGE_ROOT: usize = 0x100;
/// `(IMAGE_ROOT >> 3) | 5`.
pub const VRT1_ROOT_POINTER: u32 = 0x25;
pub const VRT1_INSTANCE_BASE: usize = 0x180;
/// Minimum writable span for a VRT1 image (header through instance/flag base).
pub const VRT1_MIN_IMAGE_BYTES: usize = VRT1_INSTANCE_BASE;
pub const VRT1_INSTANCE_STRIDE: usize = 128;
pub const VRT1_BOX_NODE_BYTES: usize = 128;
pub const VRT1_HEADER_VERSION: u32 = 6;
pub const VRT1_MARK_BLAS: u32 = 0x8000;
pub const VRT1_HEADER_ELEMENTS: usize = 0x0c;
pub const VRT1_HEADER_ROOT: usize = 0x30;
pub const VRT1_INSTANCE_FLAGS_OFFSET: usize = 52;
const VRT1_NONE: u32 = 0xffff_ffff;

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4"))
}

/// Bytes covered by a C3.1 image (`INSTANCE_BASE` + payload, 64-byte aligned for BLAS flags).
pub fn vrt1_image_len(top: bool, count: u32) -> usize {
    if top {
        VRT1_INSTANCE_BASE + VRT1_INSTANCE_STRIDE * count as usize
    } else {
        VRT1_INSTANCE_BASE + (count as usize).next_multiple_of(64)
    }
}

fn vrt1_empty_box() -> [u8; VRT1_BOX_NODE_BYTES] {
    let mut node = [0u8; VRT1_BOX_NODE_BYTES];
    for child in 0..4 {
        put_u32(&mut node, 4 * child, VRT1_NONE);
    }
    for float in 0..24 {
        put_u32(&mut node, 16 + 4 * float, f32::NAN.to_bits());
    }
    node
}

/// Inverse of affine 3×4 `[R|t]` → `[R⁻¹ | −R⁻¹t]` (singular → zero).
pub fn inverse_3x4(m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let r = |i: usize, j: usize| f64::from(m[i][j]);
    let cof = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        r(a, c) * r(b, d) - r(a, d) * r(b, c)
    };
    let det = r(0, 0) * cof(0, 0) + r(0, 1) * cof(0, 1) + r(0, 2) * cof(0, 2);
    if det == 0.0 || !det.is_finite() {
        return [[0.0; 4]; 3];
    }
    let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
    std::array::from_fn(|i| {
        let t = -(inv[i][0] * r(0, 3) + inv[i][1] * r(1, 3) + inv[i][2] * r(2, 3));
        [inv[i][0] as f32, inv[i][1] as f32, inv[i][2] as f32, t as f32]
    })
}

/// RDNA2 instance-node world-to-object 3x4 offset (`LoadInstances`):
/// translation `T` first at `+64, +68, +72`, then `R⁻¹` rows at `+76, +88, +100`.
pub const fn vrt1_w2o_offset(row: usize, col: usize) -> usize {
    if col == 3 {
        64 + 4 * row
    } else {
        76 + 12 * row + 4 * col
    }
}

/// RDNA2 128-byte instance node: object-to-world at +0..+48, id/flags/root/blas at +48..+64,
/// world-to-object at +64..+112, and TLAS `instance_index` at +112 (`+0x70`, read by all 24
/// Wide `image_bvh64_intersect_ray` RTGI hit-buffer shaders).
pub fn vrt1_instance_node(inst: &HwRtInstance) -> [u8; VRT1_INSTANCE_STRIDE] {
    vrt1_instance_node_at(inst, 0)
}

/// RDNA2 128-byte instance node at TLAS ordinal `instance_index` (written at `+112` / `+0x70`).
pub fn vrt1_instance_node_at(
    inst: &HwRtInstance,
    instance_index: u32,
) -> [u8; VRT1_INSTANCE_STRIDE] {
    let mut node = [0u8; VRT1_INSTANCE_STRIDE];
    for row in 0..3 {
        for col in 0..4 {
            put_u32(
                &mut node,
                16 * row + 4 * col,
                inst.transform[row][col].to_bits(),
            );
        }
    }
    put_u32(
        &mut node,
        48,
        inst.instance_id & 0x00ff_ffff | u32::from(inst.mask) << 24,
    );
    put_u32(
        &mut node,
        VRT1_INSTANCE_FLAGS_OFFSET,
        inst.contribution & 0x00ff_ffff | u32::from(inst.flags) << 24,
    );
    put_u32(&mut node, 56, VRT1_ROOT_POINTER);
    put_u32(&mut node, 60, (inst.blas_va >> 8) as u32);
    let w2o = inverse_3x4(&inst.transform);
    for row in 0..3 {
        for col in 0..4 {
            put_u32(&mut node, vrt1_w2o_offset(row, col), w2o[row][col].to_bits());
        }
    }
    put_u32(&mut node, 112, instance_index);
    node
}

fn write_vrt1_header(
    image: &mut [u8],
    slot: u32,
    elements: u32,
    instances: u32,
    len: usize,
    resource_id: u64,
    generation: u32,
) {
    let marks = if slot == 0 { VRT1_MARK_BLAS } else { 0 };
    put_u32(image, 0, VRT1_HEADER_VERSION | marks << 16);
    put_u32(image, 4, (len / 64 - 1) as u32);
    put_u32(image, 13 * 4, VRT1_INSTANCE_BASE as u32);
    if slot == 0 {
        put_u32(image, 14 * 4, 0x60);
    }
    put_u32(image, VRT1_HEADER_ELEMENTS, elements);
    put_u32(image, VRT1_HEADER_ROOT, VRT1_ROOT_POINTER);
    put_u32(image, VRT1_STUB, VRT1_STUB_MAGIC);
    put_u32(image, VRT1_STUB_SLOT, slot);
    put_u64(image, VRT1_STUB_RESOURCE_ID, resource_id);
    put_u32(image, VRT1_STUB_GENERATION, generation);
    put_u32(image, VRT1_STUB_INSTANCES, instances);
    image[VRT1_IMAGE_ROOT..VRT1_IMAGE_ROOT + VRT1_BOX_NODE_BYTES]
        .copy_from_slice(&vrt1_empty_box());
}

/// Write a C3.1 `'VRT1'` TLAS image into `dest_ptr[..avail]` (clamps instances; never past `avail`).
pub fn write_vrt1_tlas_image_bounded(
    dest_ptr: *mut u8,
    avail: usize,
    slot: u32,
    instances: &[HwRtInstance],
) -> bool {
    if dest_ptr.is_null() || !(1..=VRT1_TOP_SLOTS).contains(&slot) || avail < VRT1_MIN_IMAGE_BYTES {
        return false;
    }
    let max_inst = (avail - VRT1_INSTANCE_BASE) / VRT1_INSTANCE_STRIDE;
    let count = instances.len().min(max_inst);
    let len = vrt1_image_len(true, count as u32);
    debug_assert!(len <= avail);
    let mut image = vec![0u8; len];
    write_vrt1_header(
        &mut image,
        slot,
        count as u32,
        count as u32,
        len,
        0,
        1,
    );
    for (i, inst) in instances.iter().take(count).enumerate() {
        let at = VRT1_INSTANCE_BASE + i * VRT1_INSTANCE_STRIDE;
        image[at..at + VRT1_INSTANCE_STRIDE]
            .copy_from_slice(&vrt1_instance_node_at(inst, i as u32));
    }
    // SAFETY: caller guarantees `dest_ptr` writable for `avail`; `len <= avail`.
    unsafe {
        std::ptr::copy_nonoverlapping(image.as_ptr(), dest_ptr, len);
    }
    true
}

/// Write a C3.1 `'VRT1'` BLAS image into `dest_ptr[..avail]` (clamps flags; never past `avail`).
pub fn write_vrt1_blas_image_bounded(
    dest_ptr: *mut u8,
    avail: usize,
    geometry_flags: &[u8],
) -> bool {
    if dest_ptr.is_null() || avail < VRT1_MIN_IMAGE_BYTES {
        return false;
    }
    let mut count = geometry_flags.len().min(avail - VRT1_INSTANCE_BASE);
    while count > 0 && vrt1_image_len(false, count as u32) > avail {
        count -= 1;
    }
    let len = vrt1_image_len(false, count as u32);
    if len > avail {
        return false;
    }
    let mut image = vec![0u8; len];
    write_vrt1_header(&mut image, 0, count as u32, 0, len, 0, 1);
    image[VRT1_INSTANCE_BASE..VRT1_INSTANCE_BASE + count]
        .copy_from_slice(&geometry_flags[..count]);
    // SAFETY: caller guarantees `dest_ptr` writable for `avail`; `len <= avail`.
    unsafe {
        std::ptr::copy_nonoverlapping(image.as_ptr(), dest_ptr, len);
    }
    true
}

/// Exact-size wrapper around [`write_vrt1_tlas_image_bounded`] (slot `1..=8`).
pub fn write_vrt1_tlas_image(dest_va: u64, slot: u32, instances: &[HwRtInstance]) -> bool {
    if dest_va == 0 {
        return false;
    }
    let len = vrt1_image_len(true, instances.len() as u32);
    write_vrt1_tlas_image_bounded(dest_va as *mut u8, len, slot, instances)
}

/// Exact-size wrapper around [`write_vrt1_blas_image_bounded`] (slot `0`).
pub fn write_vrt1_blas_image(dest_va: u64, geometry_flags: &[u8]) -> bool {
    if dest_va == 0 {
        return false;
    }
    let len = vrt1_image_len(false, geometry_flags.len() as u32);
    write_vrt1_blas_image_bounded(dest_va as *mut u8, len, geometry_flags)
}

/// Whether Metal can natively take this command (skip XboxBvhBuilder DLL work).
pub fn command_metal_supported(cmd: &HwRtCommand) -> bool {
    match cmd {
        HwRtCommand::Blas(b) => {
            if b.geometries.iter().any(geometry_supported) {
                return true;
            }
            // Rehydrate with no inline geometry still aliases SourceAccelerationStructureData.
            b.rehydrate && b.source_va != 0
        }
        HwRtCommand::Tlas(t) => t.instance_count > 0 || !t.instances.is_empty(),
        HwRtCommand::Copy { .. } => true,
    }
}

/// Parse `count` BATCHED_DESC2 records at `descs` (title VA as pointer).
pub fn parse_batched(descs: *const u8, count: u32) -> Option<Vec<HwRtCommand>> {
    let count = count as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    let all = read_title(descs as u64, array_len(BATCHED_DESC2_BYTES, count)?)?;
    parse_batched_bytes(&all)
}

/// Parse BATCHED_DESC2 bytes; skip individual bad builds (do not drop the batch).
pub fn parse_batched_bytes(all: &[u8]) -> Option<Vec<HwRtCommand>> {
    if all.len() % BATCHED_DESC2_BYTES != 0 {
        return None;
    }
    let mut out = Vec::new();
    for bytes in all.chunks_exact(BATCHED_DESC2_BYTES) {
        let Some(desc) = RawBatchedDesc2::parse(bytes) else {
            continue;
        };
        let postbuild = read_postbuild(desc.postbuild, desc.postbuild_count);
        if let Some(cmd) = parse_build_with_postbuild(&desc.build, postbuild, false) {
            out.push(cmd);
        }
    }
    Some(out)
}

/// Parse rehydrate BuildDesc array; `extra[i]` fills source when `SourceAccelerationStructureData` is 0.
pub fn parse_rehydrate(
    descs: *const u8,
    count: u32,
    extra: *const u64,
) -> Option<Vec<HwRtCommand>> {
    let count = count as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    let all = read_title(descs as u64, array_len(BUILD_DESC_BYTES, count)?)?;
    let mut out = Vec::new();
    for (i, bytes) in all.chunks_exact(BUILD_DESC_BYTES).enumerate() {
        let Some(mut desc) = RawBuildDesc::parse(bytes) else {
            continue;
        };
        if desc.source == 0 && !extra.is_null() {
            // SAFETY: title passes `count` parallel source VAs (or readable zeroes).
            let src = unsafe { *extra.add(i) };
            if src != 0 {
                desc.source = src;
            }
        }
        if let Some(cmd) = parse_build(&desc, true) {
            out.push(cmd);
        }
    }
    Some(out)
}

/// Parse builds whose geometry/instance payloads are already in host slices (unit tests).
pub fn parse_build_from_parts(
    desc: &RawBuildDesc,
    geometry_blob: Option<&[u8]>,
    instance_blob: Option<&[u8]>,
    rehydrate: bool,
) -> Option<HwRtCommand> {
    match desc.inputs.kind {
        kind::BOTTOM => {
            let geometries = geometry_blob
                .unwrap_or(&[])
                .chunks_exact(GEOMETRY_DESC_BYTES)
                .filter_map(parse_triangle_geometry)
                .collect();
            Some(HwRtCommand::Blas(HwRtBlasBuild {
                dest_va: desc.dest,
                source_va: desc.source,
                scratch_va: desc.scratch,
                flags: desc.inputs.flags,
                geometries,
                postbuild: Vec::new(),
                rehydrate,
            }))
        }
        kind::TOP => {
            let instances: Vec<HwRtInstance> = instance_blob
                .unwrap_or(&[])
                .chunks_exact(INSTANCE_DESC_BYTES)
                .filter_map(HwRtInstance::parse)
                .collect();
            let count = if desc.inputs.count > 0 {
                desc.inputs.count
            } else {
                instances.len() as u32
            };
            Some(HwRtCommand::Tlas(HwRtTlasBuild {
                dest_va: desc.dest,
                source_va: desc.source,
                scratch_va: desc.scratch,
                flags: desc.inputs.flags,
                instance_descs_va: desc.inputs.descs,
                instance_count: count,
                instance_layout: desc.inputs.layout,
                instances,
                postbuild: Vec::new(),
                rehydrate,
            }))
        }
        _ => None,
    }
}

static PENDING: Mutex<Vec<HwRtCommand>> = Mutex::new(Vec::new());
static BATCHES: std::sync::OnceLock<Mutex<std::collections::HashMap<u64, Vec<HwRtCommand>>>> =
    std::sync::OnceLock::new();
static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);
static RECORDED: AtomicU64 = AtomicU64::new(0);
static RECORDED_BLAS: AtomicU64 = AtomicU64::new(0);
static RECORDED_TLAS: AtomicU64 = AtomicU64::new(0);
static SUMMARY: AtomicBool = AtomicBool::new(false);

fn batches() -> &'static Mutex<std::collections::HashMap<u64, Vec<HwRtCommand>>> {
    BATCHES.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn count_recorded(commands: &[HwRtCommand]) {
    let blas = commands
        .iter()
        .filter(|c| matches!(c, HwRtCommand::Blas(_)))
        .count() as u64;
    let tlas = commands
        .iter()
        .filter(|c| matches!(c, HwRtCommand::Tlas(_)))
        .count() as u64;
    RECORDED.fetch_add(commands.len() as u64, Ordering::Relaxed);
    RECORDED_BLAS.fetch_add(blas, Ordering::Relaxed);
    RECORDED_TLAS.fetch_add(tlas, Ordering::Relaxed);
    if !SUMMARY.swap(true, Ordering::Relaxed) || tlas > 0 {
        tracing::info!(
            blas,
            tlas,
            blas_total = RECORDED_BLAS.load(Ordering::Relaxed),
            tlas_total = RECORDED_TLAS.load(Ordering::Relaxed),
            "hw_rt: intercepted XboxBvhBuilder builds"
        );
    }
}

fn push(commands: Vec<HwRtCommand>) {
    if commands.is_empty() {
        return;
    }
    count_recorded(&commands);
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(commands);
}

#[cfg(target_os = "macos")]
fn push_on_list(list: *mut std::ffi::c_void, commands: Vec<HwRtCommand>) {
    if commands.is_empty() {
        return;
    }
    if list.is_null() {
        push(commands);
        return;
    }
    count_recorded(&commands);
    let id = NEXT_BATCH.fetch_add(1, Ordering::Relaxed);
    batches()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, commands);
    super::glue::record_hw_rt_batch(list as crate::object::This, id);
}

#[cfg(not(target_os = "macos"))]
fn push_on_list(_list: *mut std::ffi::c_void, commands: Vec<HwRtCommand>) {
    push(commands);
}

/// Take a per-list recorded batch by ID (empty if already taken or unknown).
pub fn take_batch(id: u64) -> Vec<HwRtCommand> {
    batches()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id)
        .unwrap_or_default()
}

/// Record a batched build at the exact position of `list`. Returns whether the DLL may be skipped.
pub fn record_bvh_batched_build_on(
    list: *mut std::ffi::c_void,
    descs: *const u8,
    count: u32,
) -> bool {
    if !enabled() {
        return false;
    }
    match parse_batched(descs, count) {
        Some(commands) if !commands.is_empty() => {
            let skip = commands.iter().all(command_metal_supported);
            push_on_list(list, commands);
            skip
        }
        Some(_) => false,
        None => {
            tracing::warn!(count, "hw_rt: unreadable BATCHED_DESC2; skipped");
            false
        }
    }
}

/// Record a batched build (unattached fallback / unit tests).
pub fn record_bvh_batched_build(descs: *const u8, count: u32) -> bool {
    record_bvh_batched_build_on(std::ptr::null_mut(), descs, count)
}

/// Record a rehydrate batch at the exact position of `list`.
pub fn record_bvh_rehydrate_on(
    list: *mut std::ffi::c_void,
    descs: *const u8,
    count: u32,
    extra: *const u64,
) -> bool {
    if !enabled() {
        return false;
    }
    match parse_rehydrate(descs, count, extra) {
        Some(commands) if !commands.is_empty() => {
            let skip = commands.iter().all(command_metal_supported);
            push_on_list(list, commands);
            skip
        }
        Some(_) => false,
        None => {
            tracing::warn!(count, "hw_rt: unreadable rehydrate descs; skipped");
            false
        }
    }
}

/// Record a rehydrate batch (unattached fallback / unit tests).
pub fn record_bvh_rehydrate(descs: *const u8, count: u32, extra: *const u64) -> bool {
    record_bvh_rehydrate_on(std::ptr::null_mut(), descs, count, extra)
}

/// Record a copy at the exact position of `list`.
pub fn record_bvh_copy_on(list: *mut std::ffi::c_void, dst: u64, src: u64, mode: u32) -> bool {
    if !enabled() {
        return false;
    }
    push_on_list(list, vec![HwRtCommand::Copy { dst, src, mode }]);
    true
}

/// Record a copy (unattached fallback / unit tests).
pub fn record_bvh_copy(dst: u64, src: u64, mode: u32) -> bool {
    record_bvh_copy_on(std::ptr::null_mut(), dst, src, mode)
}

/// Cumulative intercepted BLAS / TLAS build counts (diagnostics).
pub fn recorded_blas_tlas() -> (u64, u64) {
    (
        RECORDED_BLAS.load(Ordering::Relaxed),
        RECORDED_TLAS.load(Ordering::Relaxed),
    )
}

/// Drain pending commands (GPU feed path).
pub fn take_pending() -> Vec<HwRtCommand> {
    std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Push already-parsed commands (tests / live Metal bridge).
pub fn record_commands(commands: Vec<HwRtCommand>) {
    if !enabled() {
        return;
    }
    push(commands);
}

/// Total recorded commands since process start.
pub fn recorded() -> u64 {
    RECORDED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn triangles() -> [u8; GEOMETRY_DESC_BYTES] {
        let mut g = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut g, 0, 0);
        put32(&mut g, 4, 1);
        put64(&mut g, 8, 0x7000);
        put32(&mut g, 16, dxgi::R32_UINT);
        put32(&mut g, 20, dxgi::R32G32B32_FLOAT);
        put32(&mut g, 24, 36);
        put32(&mut g, 28, 24);
        put64(&mut g, 32, 0x1_0000);
        put64(&mut g, 40, 0x2_0000);
        put64(&mut g, 48, 12);
        g
    }

    fn instance(blas: u64, id: u32, tx: f32) -> [u8; INSTANCE_DESC_BYTES] {
        let mut b = [0u8; INSTANCE_DESC_BYTES];
        // identity 3x4 with tx translation
        for (i, v) in [1.0f32, 0.0, 0.0, tx, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .into_iter()
            .enumerate()
        {
            put32(&mut b, i * 4, v.to_bits());
        }
        put32(&mut b, 48, 0xff00_0000 | (id & 0x00ff_ffff));
        put32(&mut b, 52, 0x0400_0000); // flags=4, contribution=0
        put64(&mut b, 56, blas);
        b
    }

    fn build_desc(dest: u64, kind: u32, count: u32, descs: u64) -> [u8; BUILD_DESC_BYTES] {
        let mut d = [0u8; BUILD_DESC_BYTES];
        put64(&mut d, 0, dest);
        put32(&mut d, 8, kind);
        put32(&mut d, 12, 0);
        put32(&mut d, 16, count);
        put32(&mut d, 20, LAYOUT_ARRAY);
        put64(&mut d, 24, descs);
        put64(&mut d, 32, 0);
        put64(&mut d, 40, 0x5c_0000);
        d
    }

    fn batched(build: [u8; BUILD_DESC_BYTES]) -> [u8; BATCHED_DESC2_BYTES] {
        let mut b = [0u8; BATCHED_DESC2_BYTES];
        b[..BUILD_DESC_BYTES].copy_from_slice(&build);
        b
    }

    #[test]
    fn hw_rt_parses_batched_blas_triangle_geometry() {
        let geo = triangles();
        let build = build_desc(0xA000, kind::BOTTOM, 1, geo.as_ptr() as u64);
        // parse_build_from_parts avoids title safe_read for the geo blob
        let raw = RawBuildDesc::parse(&build).unwrap();
        let cmd = parse_build_from_parts(&raw, Some(&geo), None, false).unwrap();
        let HwRtCommand::Blas(b) = cmd else {
            panic!("{cmd:?}");
        };
        assert_eq!(b.dest_va, 0xA000);
        assert_eq!(b.geometries.len(), 1);
        let g = &b.geometries[0];
        assert_eq!(g.vertex_va, 0x2_0000);
        assert_eq!(g.index_va, 0x1_0000);
        assert_eq!(g.vertex_count, 24);
        assert_eq!(g.index_count, 36);
        assert_eq!(g.vertex_format, dxgi::R32G32B32_FLOAT);
        assert_eq!(g.index_format, dxgi::R32_UINT);
        assert_eq!(g.vertex_stride, 12);
        assert!(geometry_supported(g));
    }

    #[test]
    fn hw_rt_parses_batched_tlas_instance_descs() {
        let inst = instance(0xB100, 7, 3.0);
        let build = build_desc(0xC000, kind::TOP, 1, inst.as_ptr() as u64);
        let raw = RawBuildDesc::parse(&build).unwrap();
        let cmd = parse_build_from_parts(&raw, None, Some(&inst), false).unwrap();
        let HwRtCommand::Tlas(t) = cmd else {
            panic!("{cmd:?}");
        };
        assert_eq!(t.dest_va, 0xC000);
        assert_eq!(t.instances.len(), 1);
        let i = &t.instances[0];
        assert_eq!(i.blas_va, 0xB100);
        assert_eq!(i.instance_id, 7);
        assert_eq!(i.mask, 0xff);
        assert_eq!(i.flags, 4);
        assert_eq!(i.transform[0][3], 3.0);
    }

    #[test]
    fn hw_rt_batched_desc2_offsets() {
        let geo = triangles();
        let mut blob = Vec::new();
        blob.extend_from_slice(&batched(build_desc(0xA000, kind::BOTTOM, 1, 0)));
        let parsed = RawBatchedDesc2::parse(&blob).unwrap();
        assert_eq!(parsed.build.dest, 0xA000);
        assert_eq!(parsed.build.inputs.kind, kind::BOTTOM);
        assert_eq!(parsed.postbuild_count, 0);
        let _ = geo;
    }

    #[test]
    fn hw_rt_d3d12_as_type_top_is_zero() {
        // MetalX / D3D12: TOP_LEVEL = 0, BOTTOM_LEVEL = 1 (InstanceDescs at inputs+16).
        assert_eq!(kind::TOP, 0);
        assert_eq!(kind::BOTTOM, 1);
        let mut build = [0u8; BUILD_DESC_BYTES];
        put64(&mut build, 0, 0xC000);
        put32(&mut build, 8, kind::TOP);
        put32(&mut build, 16, 3);
        put32(&mut build, 20, LAYOUT_ARRAY);
        put64(&mut build, 24, 0xABCD_0000);
        let raw = RawBuildDesc::parse(&build).unwrap();
        assert_eq!(raw.inputs.kind, 0);
        assert_eq!(raw.inputs.descs, 0xABCD_0000);
        assert_eq!(raw.inputs.count, 3);
    }

    #[test]
    fn hw_rt_batched_keeps_blas_when_tlas_instances_unread() {
        // A TOP build with a null InstanceDescs VA must not drop a neighbouring BLAS.
        let geo = triangles();
        let mut blob = Vec::new();
        blob.extend_from_slice(&batched(build_desc(0xA000, kind::BOTTOM, 1, geo.as_ptr() as u64)));
        blob.extend_from_slice(&batched(build_desc(0xC000, kind::TOP, 2, 0)));
        let cmds = parse_batched_bytes(&blob).unwrap();
        assert!(cmds.iter().any(|c| matches!(c, HwRtCommand::Blas(_))));
        assert!(cmds.iter().any(|c| matches!(c, HwRtCommand::Tlas(_))));
        let HwRtCommand::Tlas(t) = cmds.iter().find(|c| matches!(c, HwRtCommand::Tlas(_))).unwrap() else {
            unreachable!()
        };
        assert_eq!(t.instance_count, 2);
        assert_eq!(t.instance_descs_va, 0);
        assert!(t.instances.is_empty());
    }

    #[test]
    fn hw_rt_recorder_noop_when_disarmed() {
        disarm_for_test();
        let before = recorded();
        record_commands(vec![HwRtCommand::Copy {
            dst: 1,
            src: 2,
            mode: 0,
        }]);
        assert_eq!(recorded(), before);
        assert!(take_pending().is_empty());
    }

    #[test]
    fn hw_rt_recorder_queues_when_armed() {
        arm_for_test();
        let _ = take_pending();
        record_commands(vec![HwRtCommand::Copy {
            dst: 0x10,
            src: 0x20,
            mode: 1,
        }]);
        let pending = take_pending();
        assert_eq!(pending.len(), 1);
        disarm_for_test();
    }

    #[test]
    fn hw_rt_skips_unsupported_aabb_geometry() {
        let mut g = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut g, 0, 1); // AABB
        assert!(parse_triangle_geometry(&g).is_none());
    }

    #[test]
    fn hw_rt_rehydrate_without_geometry_is_alias_supported() {
        let cmd = HwRtCommand::Blas(HwRtBlasBuild {
            dest_va: 0xB000,
            source_va: 0xA000,
            scratch_va: 0,
            flags: 0,
            geometries: Vec::new(),
            postbuild: Vec::new(),
            rehydrate: true,
        });
        assert!(command_metal_supported(&cmd));
        let no_source = HwRtCommand::Blas(HwRtBlasBuild {
            dest_va: 0xB000,
            source_va: 0,
            scratch_va: 0,
            flags: 0,
            geometries: Vec::new(),
            postbuild: Vec::new(),
            rehydrate: true,
        });
        assert!(!command_metal_supported(&no_source));
    }

    #[test]
    fn hw_rt_blas_update_flags_and_geometry_signature() {
        assert!(!is_blas_update(0));
        assert!(!is_blas_update(0x4)); // PREFER_FAST_TRACE only
        assert!(
            !is_blas_update(build_flags::ALLOW_UPDATE),
            "ALLOW_UPDATE alone is not an in-place refit"
        );
        assert!(is_blas_update(build_flags::PERFORM_UPDATE));
        assert!(is_blas_update(
            build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE
        ));

        let g = HwRtGeometry {
            flags: 1,
            transform_va: 0,
            index_format: dxgi::R16_UINT,
            vertex_format: dxgi::R32G32B32_FLOAT,
            index_count: 6,
            vertex_count: 4,
            index_va: 0x2000,
            vertex_va: 0x1000,
            vertex_stride: 12,
        };
        let a = geometry_signature(std::slice::from_ref(&g));
        let mut g2 = g.clone();
        g2.vertex_va = 0x1008;
        assert_ne!(a, geometry_signature(std::slice::from_ref(&g2)));
        // Build flags are not part of the geometry signature.
        assert_eq!(a, geometry_signature(std::slice::from_ref(&g)));
    }

    #[test]
    fn hw_rt_vrt1_mode_parse() {
        assert!(!parse_vrt1_mode(None));
        assert!(!parse_vrt1_mode(Some("1")));
        assert!(!parse_vrt1_mode(Some("safe")));
        assert!(parse_vrt1_mode(Some("vrt1")));
        assert!(parse_vrt1_mode(Some("3")));
    }

    #[test]
    fn hw_rt_write_vrt1_tlas_image_c31_layout() {
        let inst = HwRtInstance {
            transform: [
                [1.0, 0.0, 0.0, 3.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: 7,
            mask: 0xff,
            contribution: 2,
            flags: 4,
            blas_va: 0xB100,
        };
        let mut buf = vec![0u8; vrt1_image_len(true, 1)];
        assert!(write_vrt1_tlas_image(buf.as_mut_ptr() as u64, 3, &[inst]));
        assert_eq!(get_u32(&buf, VRT1_STUB), VRT1_STUB_MAGIC);
        assert_eq!(get_u32(&buf, VRT1_STUB_SLOT), 3);
        assert_eq!(get_u32(&buf, VRT1_HEADER_ROOT), VRT1_ROOT_POINTER);
        assert_eq!(get_u32(&buf, VRT1_HEADER_ELEMENTS), 1);
        // Empty 32-bit box at +0x100: four absent children.
        for i in 0..4 {
            assert_eq!(get_u32(&buf, VRT1_IMAGE_ROOT + 4 * i), VRT1_NONE);
        }
        let node = &buf[VRT1_INSTANCE_BASE..VRT1_INSTANCE_BASE + VRT1_INSTANCE_STRIDE];
        assert_eq!(get_u32(node, 48), 0xff00_0000 | 7);
        assert_eq!(get_u32(node, VRT1_INSTANCE_FLAGS_OFFSET), 0x0400_0002);
        assert_eq!(get_u32(node, 56), VRT1_ROOT_POINTER);
        assert_eq!(get_u32(node, 60), (0xB100 >> 8) as u32);
        // RDNA2 LoadInstances world-to-object layout: T at +64/+68/+72, R⁻¹ rows at +76/+88/+100.
        assert_eq!(f32::from_bits(get_u32(node, 64)), -3.0);
        assert_eq!(f32::from_bits(get_u32(node, 76)), 1.0);
        assert_eq!(buf.len(), VRT1_INSTANCE_BASE + VRT1_INSTANCE_STRIDE);
    }

    #[test]
    fn hw_rt_write_vrt1_blas_image_slot_zero() {
        let mut buf = vec![0u8; vrt1_image_len(false, 2)];
        assert!(write_vrt1_blas_image(buf.as_mut_ptr() as u64, &[1, 0]));
        assert_eq!(get_u32(&buf, VRT1_STUB), VRT1_STUB_MAGIC);
        assert_eq!(get_u32(&buf, VRT1_STUB_SLOT), 0);
        assert_eq!(get_u32(&buf, 0) >> 16, VRT1_MARK_BLAS);
        assert_eq!(get_u32(&buf, 14 * 4), 0x60);
        assert_eq!(&buf[VRT1_INSTANCE_BASE..VRT1_INSTANCE_BASE + 2], &[1, 0]);
    }

    #[test]
    fn hw_rt_write_vrt1_tlas_image_bounded_canary() {
        const CANARY: u8 = 0xA5;
        let inst = HwRtInstance {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: 1,
            mask: 0xff,
            contribution: 0,
            flags: 0,
            blas_va: 0x1000,
        };
        let instances = vec![inst; 10];

        // avail < header: no write, canaries intact.
        let avail_tiny = 0x100;
        let mut tiny = vec![CANARY; avail_tiny + 64];
        assert!(!write_vrt1_tlas_image_bounded(
            tiny.as_mut_ptr(),
            avail_tiny,
            1,
            &instances
        ));
        assert!(tiny.iter().all(|&b| b == CANARY));

        // avail = 0x200: one InstanceNode fits; bytes past avail stay canary.
        let avail = 0x200;
        let mut buf = vec![CANARY; avail + 64];
        assert!(write_vrt1_tlas_image_bounded(
            buf.as_mut_ptr(),
            avail,
            2,
            &instances
        ));
        assert_eq!(get_u32(&buf, VRT1_STUB), VRT1_STUB_MAGIC);
        assert_eq!(get_u32(&buf, VRT1_HEADER_ELEMENTS), 1);
        assert_eq!(get_u32(&buf, VRT1_STUB_INSTANCES), 1);
        assert!(
            buf[avail..].iter().all(|&b| b == CANARY),
            "bounded TLAS write must not touch canary past avail"
        );
    }

    #[test]
    fn hw_rt_write_vrt1_blas_image_bounded_canary() {
        const CANARY: u8 = 0x5A;
        let flags: Vec<u8> = (0..64).map(|i| i as u8).collect();

        let avail_tiny = 0x100;
        let mut tiny = vec![CANARY; avail_tiny + 32];
        assert!(!write_vrt1_blas_image_bounded(
            tiny.as_mut_ptr(),
            avail_tiny,
            &flags
        ));
        assert!(tiny.iter().all(|&b| b == CANARY));

        // Header only fits; padded flag payload would overflow — clamp to zero flags.
        let avail = 0x180;
        let mut buf = vec![CANARY; avail + 32];
        assert!(write_vrt1_blas_image_bounded(buf.as_mut_ptr(), avail, &flags));
        assert_eq!(get_u32(&buf, VRT1_STUB), VRT1_STUB_MAGIC);
        assert_eq!(get_u32(&buf, VRT1_HEADER_ELEMENTS), 0);
        assert!(
            buf[avail..].iter().all(|&b| b == CANARY),
            "bounded BLAS write must not touch canary past avail"
        );
    }

    #[test]
    fn hw_rt_rtgi_half_rate_helper() {
        assert_eq!(parse_rtgi_half_rate(None), 0);
        assert_eq!(parse_rtgi_half_rate(Some("0")), 0);
        assert_eq!(parse_rtgi_half_rate(Some("1")), 1);
        assert_eq!(parse_rtgi_half_rate(Some("2")), 2);
        // Default off: never skip.
        assert!(!should_skip_rtgi_frame_with(0, 0, true));
        assert!(!should_skip_rtgi_frame_with(0, 1, true));
        assert!(!should_skip_rtgi_frame_with(1, 0, false)); // shadows never skip
        // rate 1 → run frames 0,2,4…
        assert!(!should_skip_rtgi_frame_with(1, 0, true));
        assert!(should_skip_rtgi_frame_with(1, 1, true));
        assert!(!should_skip_rtgi_frame_with(1, 2, true));
        // rate 2 → run frames 0,3,6…
        assert!(!should_skip_rtgi_frame_with(2, 0, true));
        assert!(should_skip_rtgi_frame_with(2, 1, true));
        assert!(should_skip_rtgi_frame_with(2, 2, true));
        assert!(!should_skip_rtgi_frame_with(2, 3, true));
        // Process default (env unset) stays off.
        assert!(!should_skip_rtgi_frame(7, true));
        assert!(!should_skip_rtgi_frame(7, false));
    }

    #[test]
    fn vrt1_instance_node_rdna2_w2o_layout() {
        // Pure translation by (10, 20, 30): inverse has T = (-10, -20, -30) and R⁻¹ = I.
        let inst = HwRtInstance {
            transform: [
                [1.0, 0.0, 0.0, 10.0],
                [0.0, 1.0, 0.0, 20.0],
                [0.0, 0.0, 1.0, 30.0],
            ],
            instance_id: 7,
            mask: 0xff,
            contribution: 3,
            flags: 0x4,
            blas_va: 0x4000_1200,
        };
        let node = vrt1_instance_node(&inst);
        let f = |off: usize| f32::from_bits(get_u32(&node, off));
        // RDNA2 LoadInstances layout: O2W at +0..+48, T at +64/+68/+72, R⁻¹ rows at +76, +88, +100.
        assert_eq!([f(0), f(4), f(8), f(12)], [1.0, 0.0, 0.0, 10.0]);
        assert_eq!([f(16), f(20), f(24), f(28)], [0.0, 1.0, 0.0, 20.0]);
        assert_eq!([f(32), f(36), f(40), f(44)], [0.0, 0.0, 1.0, 30.0]);
        assert_eq!([f(64), f(68), f(72)], [-10.0, -20.0, -30.0]);
        assert_eq!([f(76), f(80), f(84)], [1.0, 0.0, 0.0]);
        assert_eq!([f(88), f(92), f(96)], [0.0, 1.0, 0.0]);
        assert_eq!([f(100), f(104), f(108)], [0.0, 0.0, 1.0]);
        assert_eq!(get_u32(&node, 112), 0);

        let mut buf = vec![0u8; vrt1_image_len(true, 3)];
        let list = [inst, inst, inst];
        assert!(write_vrt1_tlas_image_bounded(
            buf.as_mut_ptr(),
            buf.len(),
            1,
            &list
        ));
        for i in 0..3 {
            let at = VRT1_INSTANCE_BASE + i * VRT1_INSTANCE_STRIDE;
            assert_eq!(
                get_u32(&buf, at + 112),
                i as u32,
                "InstanceNode +0x70 must store TLAS instance_index for Wide RTGI shaders"
            );
        }
    }
}
