//! Drain Stage-4 BVH build requests into `BvhMetalCache` (PoolTable → MTLBuffer).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::addr::Mapping;
use super::host::NativeHost;
use super::hw_rt::{
    self, HwRtBlasBuild, HwRtCommand, HwRtGeometry, HwRtInstance, HwRtPostbuild, HwRtTlasBuild,
    geometry_supported, index_stride, metal_vertex_format, postbuild_info, resolve_tlas_instances,
};
use super::hw_rt_decode::{self, DecodePlan};
use super::title::Title;
use baremetal_metal::bvh_metal::{HwRtMetalBuffer, LiveInstance, LiveTriangleGeom};
use baremetal_metal::metal::{Buffer, Metal, Queue};

type MetalTitle = Title<Metal>;
type MetalHost = NativeHost<Metal>;

static FEED_FRAMES: AtomicU64 = AtomicU64::new(0);
static FEED_MISSED_BLAS: AtomicU64 = AtomicU64::new(0);
static FEED_TLAS_INSTANCES: AtomicU64 = AtomicU64::new(0);
static FEED_ALLOW_UPDATE: AtomicU64 = AtomicU64::new(0);
static FEED_PERFORM_UPDATE: AtomicU64 = AtomicU64::new(0);
static FEED_VRT1_SKIPPED_BOUNDS: AtomicU64 = AtomicU64::new(0);
static FEED_VRT1_COPIES: AtomicU64 = AtomicU64::new(0);
static FEED_DECODE_Q16: AtomicU64 = AtomicU64::new(0);
static FEED_DECODE_M53: AtomicU64 = AtomicU64::new(0);
static FEED_DECODE_ERR: AtomicU64 = AtomicU64::new(0);
static FEED_BLAS_EPOCH: AtomicU64 = AtomicU64::new(0);
static FEED_POSTBUILD: AtomicU64 = AtomicU64::new(0);
static FEED_TRANSFORM_GEOMS: AtomicU64 = AtomicU64::new(0);
static FEED_EMPTY_GEOMS: AtomicU64 = AtomicU64::new(0);
static FEED_Q16_TYPED_IDX: AtomicU64 = AtomicU64::new(0);
static FEED_PAST_VTX: AtomicU64 = AtomicU64::new(0);
static FEED_TLAS_TRUNC: AtomicU64 = AtomicU64::new(0);
static FEED_BLAS_TRUNC: AtomicU64 = AtomicU64::new(0);
static FEED_FLIP_NON_M53: AtomicU64 = AtomicU64::new(0);
static FEED_REHYD_EMPTY: AtomicU64 = AtomicU64::new(0);
static FEED_REHYD_GEOMS: AtomicU64 = AtomicU64::new(0);
static FEED_DIAG_TLAS_COUNT: AtomicU64 = AtomicU64::new(0);
static FEED_BLAS_REFIT_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Cadence/cull-far skips only — distinct from Metal `refit_skipped` (proven-unchanged reuse).
static FEED_BLAS_UNCHANGED_EPOCH_BUMPS: AtomicU64 = AtomicU64::new(0);
static FEED_FILTER_LOGS: AtomicU64 = AtomicU64::new(0);
static FEED_ORDER_ERRORS: AtomicU64 = AtomicU64::new(0);
static FEED_BUILD_ERRORS: AtomicU64 = AtomicU64::new(0);

/// Present-indexed world frame for Metal BLAS refit cadence (mirrors builder policy in glue.rs).
static METAL_BLAS_REFIT_FRAME: AtomicU64 = AtomicU64::new(0);
static METAL_BLAS_REFIT_LAST_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);
static METAL_BLAS_REFIT_DECIDED_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);
static METAL_BLAS_REFIT_SKIP_FRAME: AtomicBool = AtomicBool::new(false);

fn diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_HW_RT_DIAG").ok().as_deref() == Some("1"))
}
static FEED_FLAGS_DIAG: AtomicBool = AtomicBool::new(false);

/// `BAREMETAL_HW_RT_MAX_INSTANCES`: 0/unset = unlimited; N>0 caps TLAS after dynamic priority.
#[inline]
pub(crate) fn parse_hw_rt_max_instances(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("") | Some("0") => 0,
        Some(other) => other.parse::<usize>().ok().unwrap_or(0),
    }
}

/// `BAREMETAL_HW_RT_NEAR_RADIUS`: 0/unset = unlimited; R>0 keeps instances within R meters of center.
#[inline]
pub(crate) fn parse_hw_rt_near_radius(value: Option<&str>) -> f32 {
    match value.map(str::trim) {
        None | Some("") | Some("0") | Some("0.0") => 0.0,
        Some(other) => other
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0),
    }
}

/// `BAREMETAL_HW_RT_FAR_OPAQUE_RADIUS`: 0/unset = off; R>0 ForceOpaque beyond R m of a known anchor.
#[inline]
pub(crate) fn parse_hw_rt_far_opaque_radius(value: Option<&str>) -> f32 {
    parse_hw_rt_near_radius(value)
}

/// `BAREMETAL_HW_RT_STATIC_OPAQUE=1`: ForceOpaque on static TLAS only (default off).
#[inline]
pub(crate) fn parse_hw_rt_static_opaque(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE (Metal low-nibble 1:1).
pub(crate) const INSTANCE_FLAG_FORCE_OPAQUE: u8 = 0x4;
/// D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE.
pub(crate) const INSTANCE_FLAG_FORCE_NON_OPAQUE: u8 = 0x8;

/// Set ForceOpaque and clear ForceNonOpaque (Apple9 skips any-hit).
#[inline]
pub(crate) fn mark_instance_force_opaque(flags: u8) -> u8 {
    (flags & !INSTANCE_FLAG_FORCE_NON_OPAQUE) | INSTANCE_FLAG_FORCE_OPAQUE
}

/// `BAREMETAL_HW_RT_CULL_FAR_REFITS`: 0/unset = off; `1` skips far dynamic BLAS refits.
#[inline]
pub(crate) fn parse_hw_rt_cull_far_refits(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// `BAREMETAL_HW_RT_STATIC_CAP`: unset/empty = off; `N` (incl. `0`) caps static TLAS only.
#[inline]
pub(crate) fn parse_hw_rt_static_cap(value: Option<&str>) -> Option<usize> {
    match value.map(str::trim) {
        None | Some("") => None,
        Some(other) => other.parse::<usize>().ok(),
    }
}

/// `BAREMETAL_HW_RT_DYNAMIC_CAP`: unset/empty/`0`/invalid = off; `N>0` caps dynamic TLAS.
#[inline]
pub(crate) fn parse_hw_rt_dynamic_cap(value: Option<&str>) -> Option<usize> {
    match value.map(str::trim) {
        None | Some("") => None,
        Some(other) => other.parse::<usize>().ok().filter(|&n| n > 0),
    }
}

/// `BAREMETAL_HW_RT_ANCHOR_SMALL_TLAS`: default ON; `0` disables player/local-TLAS focus.
#[inline]
pub(crate) fn parse_hw_rt_anchor_small_tlas(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0"))
}

/// Max age (feed frames) for a recorded small-TLAS focus center.
pub(crate) const SMALL_TLAS_ANCHOR_MAX_AGE: u64 = 8;

/// Feed-side state for near-field TLAS focus (player/local hero TLAS anchor).
pub(crate) struct HwRtFeed {
    /// World translation of the most recent small (`1..=4`) dynamic/finite TLAS + feed frame.
    small_tlas_anchor: Option<([f32; 3], u64)>,
}

fn hw_rt_feed_state() -> &'static std::sync::Mutex<HwRtFeed> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<HwRtFeed>> = std::sync::OnceLock::new();
    STATE.get_or_init(|| {
        std::sync::Mutex::new(HwRtFeed {
            small_tlas_anchor: None,
        })
    })
}

#[inline]
fn anchor_small_tlas_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_hw_rt_anchor_small_tlas(
            std::env::var("BAREMETAL_HW_RT_ANCHOR_SMALL_TLAS")
                .ok()
                .as_deref(),
        )
    })
}

/// Fresh small-TLAS focus when `frame - anchor_frame <= max_age`; else `None` (median fallback).
#[inline]
pub(crate) fn fresh_small_tlas_anchor(
    anchor: Option<([f32; 3], u64)>,
    frame: u64,
    max_age: u64,
) -> Option<[f32; 3]> {
    let (pos, anchor_frame) = anchor?;
    (frame.saturating_sub(anchor_frame) <= max_age).then_some(pos)
}

/// Record world translation of a tiny local/hero TLAS (`1..=4` instances) as the focus center.
fn maybe_update_small_tlas_anchor(instances: &[LiveInstance], is_dynamic: &[bool], frame: u64) {
    let n = instances.len().min(is_dynamic.len());
    if !(1..=4).contains(&n) {
        return;
    }
    let has_dynamic = is_dynamic[..n].iter().any(|&d| d);
    let has_finite = instances[..n]
        .iter()
        .any(|i| instance_translation(&i.transform).is_some());
    if !has_dynamic && !has_finite {
        return;
    }
    let Some(center) = near_field_reference_center(&instances[..n], &is_dynamic[..n]) else {
        return;
    };
    let mut feed = hw_rt_feed_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    feed.small_tlas_anchor = Some((center, frame));
}

#[inline]
fn hw_rt_max_instances() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        parse_hw_rt_max_instances(std::env::var("BAREMETAL_HW_RT_MAX_INSTANCES").ok().as_deref())
    })
}

#[inline]
fn hw_rt_near_radius() -> f32 {
    static R: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        parse_hw_rt_near_radius(std::env::var("BAREMETAL_HW_RT_NEAR_RADIUS").ok().as_deref())
    })
}

#[inline]
fn hw_rt_far_opaque_radius() -> f32 {
    static R: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        parse_hw_rt_far_opaque_radius(
            std::env::var("BAREMETAL_HW_RT_FAR_OPAQUE_RADIUS").ok().as_deref(),
        )
    })
}

#[inline]
fn hw_rt_static_opaque() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_hw_rt_static_opaque(std::env::var("BAREMETAL_HW_RT_STATIC_OPAQUE").ok().as_deref())
    })
}

#[inline]
fn hw_rt_cull_far_refits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_hw_rt_cull_far_refits(std::env::var("BAREMETAL_HW_RT_CULL_FAR_REFITS").ok().as_deref())
    })
}

#[inline]
fn hw_rt_static_cap() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        parse_hw_rt_static_cap(std::env::var("BAREMETAL_HW_RT_STATIC_CAP").ok().as_deref())
    })
}

#[inline]
fn hw_rt_dynamic_cap() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        parse_hw_rt_dynamic_cap(std::env::var("BAREMETAL_HW_RT_DYNAMIC_CAP").ok().as_deref())
    })
}

/// True only when a near-field TLAS filter/cap will actually query cached BLAS local AABBs.
#[inline]
fn near_field_aabb_needed() -> bool {
    hw_rt_max_instances() > 0
        || hw_rt_near_radius() > 0.0
        || hw_rt_static_cap().is_some()
        || hw_rt_dynamic_cap().is_some()
}

/// Translation of a row-major 3×4 instance matrix (`(tx,ty,tz)` at column 3).
#[inline]
pub(crate) fn instance_translation(transform: &[[f32; 4]; 3]) -> Option<[f32; 3]> {
    let t = [transform[0][3], transform[1][3], transform[2][3]];
    t.iter().all(|v| v.is_finite()).then_some(t)
}

/// World-space static BLASes use near-origin instance translation; do not radius-cull them.
#[inline]
fn is_near_origin_translation(t: [f32; 3]) -> bool {
    t[0].abs() < 1e-3 && t[1].abs() < 1e-3 && t[2].abs() < 1e-3
}

/// Local-space axis-aligned bounds of a BLAS (`min`, `max` over finite vertices).
pub(crate) type LocalAabb = ([f32; 3], [f32; 3]);

fn blas_local_aabb_cache() -> &'static std::sync::Mutex<std::collections::HashMap<u64, Option<LocalAabb>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<u64, Option<LocalAabb>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Record local AABB for `blas_va` (`None` = tracked but unknown / non-finite → fail-closed keep).
#[inline]
pub(crate) fn cache_blas_local_aabb(blas_va: u64, bounds: Option<LocalAabb>) {
    let mut guard = blas_local_aabb_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.len() >= 65_536 {
        guard.clear();
    }
    guard.insert(blas_va, bounds);
}

/// Look up a cached local AABB. Missing / `None` entry → unknown (fail-closed).
#[inline]
pub(crate) fn blas_local_aabb(blas_va: u64) -> Option<LocalAabb> {
    let guard = blas_local_aabb_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.get(&blas_va).copied().flatten()
}

/// Conservative world AABB of a local AABB under a row-major 3×4 affine (Arvo center+extents).
#[inline]
pub(crate) fn transform_local_aabb(
    local_lo: [f32; 3],
    local_hi: [f32; 3],
    transform: &[[f32; 4]; 3],
) -> ([f32; 3], [f32; 3]) {
    let cx = 0.5 * (local_lo[0] + local_hi[0]);
    let cy = 0.5 * (local_lo[1] + local_hi[1]);
    let cz = 0.5 * (local_lo[2] + local_hi[2]);
    let ex = 0.5 * (local_hi[0] - local_lo[0]);
    let ey = 0.5 * (local_hi[1] - local_lo[1]);
    let ez = 0.5 * (local_hi[2] - local_lo[2]);
    let mut w_c = [0.0f32; 3];
    let mut w_e = [0.0f32; 3];
    for r in 0..3 {
        w_c[r] = transform[r][0] * cx
            + transform[r][1] * cy
            + transform[r][2] * cz
            + transform[r][3];
        w_e[r] = transform[r][0].abs() * ex
            + transform[r][1].abs() * ey
            + transform[r][2].abs() * ez;
    }
    (
        [w_c[0] - w_e[0], w_c[1] - w_e[1], w_c[2] - w_e[2]],
        [w_c[0] + w_e[0], w_c[1] + w_e[1], w_c[2] + w_e[2]],
    )
}

/// Squared Euclidean distance from `focus` to an AABB (`0` when inside).
#[inline]
pub(crate) fn aabb_dist_sq(lo: [f32; 3], hi: [f32; 3], focus: [f32; 3]) -> f32 {
    let mut d = 0.0f32;
    for a in 0..3 {
        let v = if focus[a] < lo[a] {
            lo[a] - focus[a]
        } else if focus[a] > hi[a] {
            focus[a] - hi[a]
        } else {
            0.0
        };
        d += v * v;
    }
    d
}

/// World-AABB distance² via Arvo transform; non-finite inputs → `0.0` (fail-closed).
#[inline]
pub(crate) fn transformed_aabb_dist_sq(
    local_lo: [f32; 3],
    local_hi: [f32; 3],
    transform: &[[f32; 4]; 3],
    focus: [f32; 3],
) -> f32 {
    if !local_lo
        .iter()
        .chain(local_hi.iter())
        .chain(focus.iter())
        .chain(transform.iter().flatten())
        .all(|v| v.is_finite())
    {
        return 0.0;
    }
    let (w_lo, w_hi) = transform_local_aabb(local_lo, local_hi, transform);
    aabb_dist_sq(w_lo, w_hi, focus)
}

/// AABB dist² for near-field sort/cull; missing bounds → `0.0` (fail-closed).
#[inline]
fn instance_near_field_dist_sq(inst: &LiveInstance, center: [f32; 3]) -> f32 {
    if instance_translation(&inst.transform).is_none() {
        return f32::INFINITY;
    }
    match blas_local_aabb(inst.blas_va) {
        Some((lo, hi)) => transformed_aabb_dist_sq(lo, hi, &inst.transform, center),
        None => 0.0,
    }
}

#[inline]
fn union_local_aabb(a: LocalAabb, b: LocalAabb) -> LocalAabb {
    (
        [a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
        [a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
    )
}

/// Min/max over finite float3s packed tightly (12 bytes each).
#[inline]
pub(crate) fn float3_bytes_aabb(bytes: &[u8]) -> Option<LocalAabb> {
    if bytes.len() < 12 {
        return None;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for chunk in bytes.chunks_exact(12) {
        let x = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            continue;
        }
        any = true;
        lo[0] = lo[0].min(x);
        lo[1] = lo[1].min(y);
        lo[2] = lo[2].min(z);
        hi[0] = hi[0].max(x);
        hi[1] = hi[1].max(y);
        hi[2] = hi[2].max(z);
    }
    any.then_some((lo, hi))
}

/// Min/max over finite XYZ floats at `stride` bytes per vertex.
fn strided_float3_aabb(base: *const u8, stride: usize, count: u32) -> Option<LocalAabb> {
    if stride < 12 || count == 0 {
        return None;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for i in 0..count as usize {
        // SAFETY: caller bounds-checked `base + i*stride + 12` within a readable buffer.
        let p = unsafe { base.add(i * stride) };
        let x = f32::from_le_bytes(unsafe { *p.cast::<[u8; 4]>() });
        let y = f32::from_le_bytes(unsafe { *p.add(4).cast::<[u8; 4]>() });
        let z = f32::from_le_bytes(unsafe { *p.add(8).cast::<[u8; 4]>() });
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            continue;
        }
        any = true;
        lo[0] = lo[0].min(x);
        lo[1] = lo[1].min(y);
        lo[2] = lo[2].min(z);
        hi[0] = hi[0].max(x);
        hi[1] = hi[1].max(y);
        hi[2] = hi[2].max(z);
    }
    any.then_some((lo, hi))
}

fn buffer_float3_aabb(
    contents: *const u8,
    length: usize,
    offset: usize,
    stride: usize,
    count: u32,
) -> Option<LocalAabb> {
    if stride < 12 || count == 0 || contents.is_null() {
        return None;
    }
    let last = offset
        .checked_add((count as usize - 1).checked_mul(stride)?)?
        .checked_add(12)?;
    if last > length {
        return None;
    }
    // SAFETY: `last <= length` and `contents` spans the Metal/host buffer.
    let base = unsafe { contents.add(offset) };
    strided_float3_aabb(base, stride, count)
}

fn buffer_affine_3x4(
    contents: *const u8,
    length: usize,
    offset: usize,
) -> Option<[[f32; 4]; 3]> {
    let end = offset.checked_add(48)?;
    if end > length || contents.is_null() {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(contents.add(offset), 48) };
    let mut m = [[0.0f32; 4]; 3];
    for r in 0..3 {
        for c in 0..4 {
            let i = (r * 4 + c) * 4;
            m[r][c] = f32::from_le_bytes(bytes[i..i + 4].try_into().ok()?);
        }
    }
    m.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

#[inline]
fn dist_sq_to(t: [f32; 3], center: [f32; 3]) -> f32 {
    let dx = t[0] - center[0];
    let dy = t[1] - center[1];
    let dz = t[2] - center[2];
    dx * dx + dy * dy + dz * dz
}

/// Opt-in opacity tiers: R=0/static off = no-op; far needs a known anchor; near flags untouched.
pub(crate) fn apply_opacity_tiers(
    instances: &mut [LiveInstance],
    is_dynamic: &[bool],
    far_opaque_radius: f32,
    static_opaque: bool,
    anchor: Option<[f32; 3]>,
) {
    let far_on = far_opaque_radius > 0.0 && far_opaque_radius.is_finite();
    if !far_on && !static_opaque {
        return;
    }
    let n = instances.len();
    let radius_sq = if far_on {
        far_opaque_radius * far_opaque_radius
    } else {
        0.0
    };
    for i in 0..n {
        let mut mark = false;
        if static_opaque && is_dynamic.get(i).is_some_and(|d| !*d) {
            mark = true;
        }
        if far_on {
            if let Some(center) = anchor {
                if let Some(t) = instance_translation(&instances[i].transform) {
                    if dist_sq_to(t, center) > radius_sq {
                        mark = true;
                    }
                }
            }
        }
        if mark {
            instances[i].flags = mark_instance_force_opaque(instances[i].flags);
        }
    }
}

/// [`apply_opacity_tiers`] plus sync guest/VRT1 flags on `resolved`.
pub(crate) fn apply_opacity_tiers_paired(
    live: &mut [LiveInstance],
    resolved: &mut [hw_rt::HwRtInstance],
    is_dynamic: &[bool],
    far_opaque_radius: f32,
    static_opaque: bool,
    anchor: Option<[f32; 3]>,
) {
    apply_opacity_tiers(live, is_dynamic, far_opaque_radius, static_opaque, anchor);
    let n = live.len().min(resolved.len());
    for i in 0..n {
        resolved[i].flags = live[i].flags;
    }
}

/// Median of a non-empty sorted slice (average of two middle values when even).
#[inline]
pub(crate) fn median_of_sorted(sorted: &[f32]) -> f32 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        let a = sorted[n / 2 - 1];
        let b = sorted[n / 2];
        (a + b) * 0.5
    }
}

/// Coordinate-wise median of finite points (resists distant outliers vs arithmetic mean).
#[inline]
pub(crate) fn coordinate_wise_median(points: &[[f32; 3]]) -> Option<[f32; 3]> {
    if points.is_empty() {
        return None;
    }
    let mut xs: Vec<f32> = points.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f32> = points.iter().map(|p| p[1]).collect();
    let mut zs: Vec<f32> = points.iter().map(|p| p[2]).collect();
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    xs.sort_by(cmp);
    ys.sort_by(cmp);
    zs.sort_by(cmp);
    Some([median_of_sorted(&xs), median_of_sorted(&ys), median_of_sorted(&zs)])
}

/// Median focus of dynamic finite translations; else median of all finite translations.
#[inline]
pub(crate) fn near_field_reference_center(
    instances: &[LiveInstance],
    is_dynamic: &[bool],
) -> Option<[f32; 3]> {
    let n = instances.len().min(is_dynamic.len());
    let mut dyn_pts: Vec<[f32; 3]> = Vec::new();
    for i in 0..n {
        if !is_dynamic[i] {
            continue;
        }
        if let Some(t) = instance_translation(&instances[i].transform) {
            dyn_pts.push(t);
        }
    }
    if let Some(c) = coordinate_wise_median(&dyn_pts) {
        return Some(c);
    }
    let mut all_pts: Vec<[f32; 3]> = Vec::new();
    for inst in &instances[..n] {
        if let Some(t) = instance_translation(&inst.transform) {
            all_pts.push(t);
        }
    }
    coordinate_wise_median(&all_pts)
}

fn sort_by_dist_then_idx(items: &mut [(f32, usize)]) {
    items.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
}

/// Cap static and/or dynamic TLAS instances to the N closest to focus.
/// `static_cap = Some(0)` drops all static; `None` keeps all of that class.
fn filter_static_dynamic_cap_indices(
    instances: &[LiveInstance],
    is_dynamic: &[bool],
    static_cap: Option<usize>,
    dynamic_cap: Option<usize>,
    focus_center: Option<[f32; 3]>,
) -> Vec<usize> {
    let n = instances.len().min(is_dynamic.len());
    let mut dyn_idxs: Vec<usize> = Vec::new();
    let mut static_idxs: Vec<usize> = Vec::new();
    for i in 0..n {
        if is_dynamic[i] {
            dyn_idxs.push(i);
        } else {
            static_idxs.push(i);
        }
    }

    let need_dyn_focus = matches!(dynamic_cap, Some(dcap) if dyn_idxs.len() > dcap);
    let need_static_focus =
        matches!(static_cap, Some(scap) if scap > 0 && static_idxs.len() > scap);
    let center = if need_dyn_focus || need_static_focus {
        Some(
            focus_center
                .or_else(|| near_field_reference_center(&instances[..n], &is_dynamic[..n]))
                .unwrap_or([0.0; 3]),
        )
    } else {
        None
    };

    let mut out: Vec<usize> = Vec::with_capacity(n);
    if let Some(dcap) = dynamic_cap {
        if let Some(center) = center.filter(|_| dyn_idxs.len() > dcap) {
            let mut cands: Vec<(f32, usize)> = dyn_idxs
                .into_iter()
                .map(|i| (instance_near_field_dist_sq(&instances[i], center), i))
                .collect();
            let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            };
            cands.select_nth_unstable_by(dcap, cmp);
            out.extend(cands[..dcap].iter().map(|&(_, i)| i));
        } else {
            out.extend(dyn_idxs);
        }
    } else {
        out.extend(dyn_idxs);
    }

    match static_cap {
        Some(0) => {}
        Some(scap) => {
            if let Some(center) = center.filter(|_| static_idxs.len() > scap) {
                let mut cands: Vec<(f32, usize)> = static_idxs
                    .into_iter()
                    .map(|i| (instance_near_field_dist_sq(&instances[i], center), i))
                    .collect();
                let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                    a.0.partial_cmp(&b.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.1.cmp(&b.1))
                };
                cands.select_nth_unstable_by(scap, cmp);
                out.extend(cands[..scap].iter().map(|&(_, i)| i));
            } else {
                out.extend(static_idxs);
            }
        }
        None => out.extend(static_idxs),
    }

    out.sort_unstable();
    out
}

/// Near-field TLAS budget: optional player-anchor focus (else median), radius cull, strict max.
/// When `static_cap` / `dynamic_cap` is set, those caps take priority over max/radius.
pub(crate) fn filter_near_field_indices(
    instances: &[LiveInstance],
    is_dynamic: &[bool],
    max_instances: usize,
    near_radius: f32,
    static_cap: Option<usize>,
    focus_center: Option<[f32; 3]>,
) -> Vec<usize> {
    filter_near_field_indices_with_caps(
        instances,
        is_dynamic,
        max_instances,
        near_radius,
        static_cap,
        None,
        focus_center,
    )
}

/// Like [`filter_near_field_indices`], with an optional dynamic-instance cap.
pub(crate) fn filter_near_field_indices_with_caps(
    instances: &[LiveInstance],
    is_dynamic: &[bool],
    max_instances: usize,
    near_radius: f32,
    static_cap: Option<usize>,
    dynamic_cap: Option<usize>,
    focus_center: Option<[f32; 3]>,
) -> Vec<usize> {
    let n = instances.len().min(is_dynamic.len());
    if n == 0 {
        return Vec::new();
    }
    if static_cap.is_some() || dynamic_cap.is_some() {
        return filter_static_dynamic_cap_indices(
            instances,
            is_dynamic,
            static_cap,
            dynamic_cap,
            focus_center,
        );
    }
    let unlimited_max = max_instances == 0;
    let unlimited_radius = !(near_radius > 0.0 && near_radius.is_finite());
    if unlimited_max && unlimited_radius {
        return (0..n).collect();
    }

    let center = focus_center
        .or_else(|| near_field_reference_center(&instances[..n], &is_dynamic[..n]))
        .unwrap_or([0.0; 3]);
    let radius_sq = if unlimited_radius {
        f32::INFINITY
    } else {
        near_radius * near_radius
    };

    let mut dynamic_all: Vec<(f32, usize)> = Vec::with_capacity(n);
    let mut static_all: Vec<(f32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let dist_sq = instance_near_field_dist_sq(&instances[i], center);
        if is_dynamic[i] {
            dynamic_all.push((dist_sq, i));
        } else {
            static_all.push((dist_sq, i));
        }
    }
    sort_by_dist_then_idx(&mut dynamic_all);
    sort_by_dist_then_idx(&mut static_all);

    let mut dynamic_cands: Vec<(f32, usize)> = if unlimited_radius {
        dynamic_all
    } else {
        let within: Vec<(f32, usize)> = dynamic_all
            .iter()
            .copied()
            .filter(|(d, _)| *d <= radius_sq)
            .collect();
        if within.is_empty() {
            // No dynamics inside radius: fall back to closest dynamics so we never drop all.
            dynamic_all
        } else {
            within
        }
    };
    let mut static_cands: Vec<(f32, usize)> = static_all
        .into_iter()
        .filter(|(d, i)| {
            match instance_translation(&instances[*i].transform) {
                Some(t) if is_near_origin_translation(t) => true,
                _ => *d <= radius_sq,
            }
        })
        .collect();

    let mut kept = if unlimited_max {
        let mut out: Vec<usize> = dynamic_cands.into_iter().map(|(_, i)| i).collect();
        out.extend(static_cands.into_iter().map(|(_, i)| i));
        out
    } else {
        // Strict budget: ~3/4 closest dynamic, remaining (~1/4) closest static; leftover → dynamic.
        let dynamic_cap = ((max_instances * 3) / 4).max(1);
        let take_dyn = dynamic_cands.len().min(dynamic_cap);
        let mut out: Vec<usize> = Vec::with_capacity(max_instances);
        out.extend(dynamic_cands.drain(..take_dyn).map(|(_, i)| i));
        let static_slots = max_instances.saturating_sub(out.len());
        let take_static = static_cands.len().min(static_slots);
        out.extend(static_cands.drain(..take_static).map(|(_, i)| i));
        let leftover = max_instances.saturating_sub(out.len());
        if leftover > 0 {
            out.extend(dynamic_cands.into_iter().take(leftover).map(|(_, i)| i));
        }
        debug_assert!(out.len() <= max_instances);
        out
    };

    if kept.is_empty() {
        // Radius / non-finite cull emptied the set: keep the closest finite instance, else index 0.
        let mut best: Option<(f32, usize)> = None;
        for i in 0..n {
            let dist_sq = instance_near_field_dist_sq(&instances[i], center);
            if !dist_sq.is_finite() {
                continue;
            }
            if best.map(|(d, _)| dist_sq < d).unwrap_or(true) {
                best = Some((dist_sq, i));
            }
        }
        kept.push(best.map(|(_, i)| i).unwrap_or(0));
        if !unlimited_max && kept.len() > max_instances {
            kept.truncate(max_instances);
        }
    }
    if !unlimited_max && kept.len() > max_instances {
        kept.truncate(max_instances);
    }
    kept
}

fn note_near_field_filter(
    kept: usize,
    total: usize,
    dynamic_kept: usize,
    static_kept: usize,
    anchored: bool,
) {
    let prev = FEED_FILTER_LOGS.fetch_add(1, Ordering::Relaxed);
    if prev == 0 || prev % 256 == 0 {
        tracing::info!(
            kept,
            total,
            dynamic_kept,
            static_kept,
            anchored,
            max_instances = hw_rt_max_instances(),
            near_radius = hw_rt_near_radius(),
            static_cap = ?hw_rt_static_cap(),
            dynamic_cap = ?hw_rt_dynamic_cap(),
            "hw_rt: near-field TLAS filter kept={kept} total={total} dynamic_kept={dynamic_kept} static_kept={static_kept} anchored={anchored}"
        );
    }
}

const MAX_TYPED_IDX_CACHE: usize = 4096;

/// Default feed frames at full rate before cadence / cull-far may skip dynamic BLAS refits.
pub(crate) const METAL_BLAS_REFIT_DEFAULT_WARMUP: u64 = 160;

fn kept_near_field_blas_keys() -> &'static std::sync::Mutex<std::collections::HashSet<u64>> {
    static KEYS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> =
        std::sync::OnceLock::new();
    KEYS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

fn update_kept_near_field_blas_keys(keys: impl IntoIterator<Item = u64>) {
    let mut guard = kept_near_field_blas_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.clear();
    guard.extend(keys);
}

/// Pure cull-far predicate: skip existing dynamic BLAS refits not in the last kept near-field TLAS.
#[inline]
pub(crate) fn should_skip_far_blas_refit_with(
    cull_far: bool,
    filtering_active: bool,
    frame: u64,
    warmup: u64,
    is_existing_dynamic: bool,
    kept_set_populated: bool,
    in_kept_tlas: bool,
) -> bool {
    if !cull_far || !filtering_active || !is_existing_dynamic {
        return false;
    }
    if frame < warmup || !kept_set_populated {
        return false;
    }
    !in_kept_tlas
}

fn should_skip_far_blas_refit(blas_va: u64, is_existing_dynamic: bool, frame: u64) -> bool {
    let filtering_active = hw_rt_max_instances() > 0
        || hw_rt_near_radius() > 0.0
        || hw_rt_static_cap().is_some()
        || hw_rt_dynamic_cap().is_some();
    let guard = kept_near_field_blas_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    should_skip_far_blas_refit_with(
        hw_rt_cull_far_refits(),
        filtering_active,
        frame,
        METAL_BLAS_REFIT_DEFAULT_WARMUP,
        is_existing_dynamic,
        !guard.is_empty(),
        guard.contains(&blas_va),
    )
}

/// `BAREMETAL_METAL_BLAS_REFIT_CADENCE`: 0/1/unset off; N≥2 → refit existing dynamic BLASes every Nth feed frame after warmup. Brand-new BLASes always build.
#[inline]
pub(crate) fn parse_metal_blas_refit_cadence(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        None | Some("") | Some("0") | Some("1") => 0,
        Some(other) => other.parse::<u32>().ok().filter(|&n| n >= 2).unwrap_or(0),
    }
}

#[inline]
fn metal_blas_refit_cadence() -> u32 {
    static CADENCE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CADENCE.get_or_init(|| {
        parse_metal_blas_refit_cadence(
            std::env::var("BAREMETAL_METAL_BLAS_REFIT_CADENCE")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure Metal BLAS refit-cadence predicate (`cadence` from [`parse_metal_blas_refit_cadence`]).
/// `frame` must be the present-indexed world frame (not a per-drain counter).
#[inline]
pub(crate) fn should_skip_metal_blas_refit_with(
    cadence: u32,
    frame: u64,
    warmup: u64,
    is_existing_dynamic: bool,
) -> bool {
    if cadence < 2 || !is_existing_dynamic {
        return false;
    }
    if frame < warmup {
        return false;
    }
    (frame - warmup) % u64::from(cadence) != 0
}

/// Advance the Metal BLAS refit world frame at most once per present index.
pub(crate) fn note_metal_blas_refit_world_frame(present: u64) -> u64 {
    let last = METAL_BLAS_REFIT_LAST_PRESENT.load(Ordering::Relaxed);
    if last == present {
        return METAL_BLAS_REFIT_FRAME.load(Ordering::Relaxed);
    }
    match METAL_BLAS_REFIT_LAST_PRESENT.compare_exchange(
        last,
        present,
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        Ok(_) => {
            if last == u64::MAX {
                METAL_BLAS_REFIT_FRAME.store(0, Ordering::Relaxed);
                0
            } else {
                METAL_BLAS_REFIT_FRAME.fetch_add(1, Ordering::Relaxed) + 1
            }
        }
        Err(_) => METAL_BLAS_REFIT_FRAME.load(Ordering::Relaxed),
    }
}

/// Latch the all-or-nothing cadence skip bit once per present (1/2/3 drains share one decision).
pub(crate) fn latch_metal_blas_refit_frame(present: u64, cadence: u32) -> bool {
    if METAL_BLAS_REFIT_DECIDED_PRESENT.load(Ordering::Relaxed) == present {
        return METAL_BLAS_REFIT_SKIP_FRAME.load(Ordering::Relaxed);
    }
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if METAL_BLAS_REFIT_DECIDED_PRESENT.load(Ordering::Relaxed) == present {
        return METAL_BLAS_REFIT_SKIP_FRAME.load(Ordering::Relaxed);
    }
    let frame = note_metal_blas_refit_world_frame(present);
    let skip = should_skip_metal_blas_refit_with(
        cadence,
        frame,
        METAL_BLAS_REFIT_DEFAULT_WARMUP,
        true,
    );
    METAL_BLAS_REFIT_SKIP_FRAME.store(skip, Ordering::Relaxed);
    METAL_BLAS_REFIT_DECIDED_PRESENT.store(present, Ordering::Relaxed);
    skip
}

/// Pure repartition helper: identical commands across `drains_per_present` share one latched decision.
#[cfg(test)]
pub(crate) fn metal_blas_refit_decisions_for_present_partition(
    cadence: u32,
    present_world_frame: u64,
    drains_per_present: usize,
    existing_dynamic_per_drain: &[usize],
) -> Vec<bool> {
    assert_eq!(existing_dynamic_per_drain.len(), drains_per_present);
    let skip_frame = should_skip_metal_blas_refit_with(
        cadence,
        present_world_frame,
        METAL_BLAS_REFIT_DEFAULT_WARMUP,
        true,
    );
    let mut out = Vec::new();
    for &n in existing_dynamic_per_drain {
        for _ in 0..n {
            out.push(skip_frame);
        }
    }
    out
}

fn note_skipped_metal_blas_refit(cadence: u32, frame: u64) {
    let prev = FEED_BLAS_REFIT_SKIPPED.fetch_add(1, Ordering::Relaxed);
    let total = prev + 1;
    if prev == 0 || total / 1024 > prev / 1024 {
        tracing::info!(
            skipped = total,
            cadence,
            frame,
            "metal BLAS refit cadence skipped refits"
        );
    }
}

/// Cached `max_idx + 1` for typed U16/U32 index buffers so `vf6_scan` never culls
/// valid Xbox triangles whose index reaches past the pool-bucket `VertexCount`.
fn typed_index_used(host: &MetalHost, g: &HwRtGeometry) -> Option<u32> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    let stride = index_stride(g.index_format)?;
    if stride == 0 || g.index_count < 3 || g.index_va == 0 {
        return None;
    }
    static CACHE: OnceLock<Mutex<HashMap<(u64, u32, u32), u32>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (g.index_va, g.index_count, g.index_format);
    if let Some(&used) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(used);
    }
    let bytes = read_title(host, g.index_va, index_len(g) as usize)?;
    let used = hw_rt_decode::index_max(&bytes, u64::from(stride))?.checked_add(1)?;
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_TYPED_IDX_CACHE {
        guard.clear();
    }
    guard.insert(key, used);
    Some(used)
}

/// Copy a VRT1 BLAS image from `src` to `dst` (or publish a fresh VRT1 BLAS stub at `dst`).
fn publish_vrt1_copy(host: &MetalHost, dst: u64, src: u64) {
    if !hw_rt::vrt1_mode() {
        return;
    }
    let Some((dst_ptr, dst_avail)) = resolve_vrt1_dest(host, dst) else {
        FEED_VRT1_SKIPPED_BOUNDS.fetch_add(1, Ordering::Relaxed);
        return;
    };
    if let Some((src_ptr, src_avail)) = resolve_vrt1_dest(host, src) {
        // SAFETY: both pointers validated for at least VRT1_MIN_IMAGE_BYTES.
        let hdr = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, hw_rt::VRT1_MIN_IMAGE_BYTES) };
        let magic = u32::from_le_bytes(hdr[0x40..0x44].try_into().unwrap_or([0; 4]));
        if magic == hw_rt::VRT1_STUB_MAGIC {
            let last_node = u32::from_le_bytes(hdr[4..8].try_into().unwrap_or([0; 4])) as usize;
            let image_len = (last_node + 1)
                .saturating_mul(64)
                .max(hw_rt::VRT1_MIN_IMAGE_BYTES)
                .min(src_avail)
                .min(dst_avail);
            // SAFETY: non-overlapping or overlapping title memory; use ptr::copy.
            unsafe {
                std::ptr::copy(src_ptr as *const u8, dst_ptr, image_len);
            }
            FEED_VRT1_COPIES.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    let _ = hw_rt::write_vrt1_blas_image_bounded(dst_ptr, dst_avail, &[]);
    FEED_VRT1_COPIES.fetch_add(1, Ordering::Relaxed);
}

/// Apply pending unattached Xbox BVH builds (fallback / unit tests). No-op when HW RT is off.
pub(crate) fn drain(title: &mut MetalTitle) {
    if !hw_rt::enabled() {
        return;
    }
    let pending = hw_rt::take_pending();
    if pending.is_empty() {
        return;
    }
    drain_commands(&title.host, pending);
}

/// `BAREMETAL_HW_RT_EMPTY_SCENE=1` (opt-in performance mode, default off): keep the warmed VRT1
/// shader bucket (`d301175c036e30ef`) while skipping Metal BLAS/TLAS builds and binding VRT1
/// slot 0 (`empty_top`) so RayQuery exits in 1 cycle; pair with `BAREMETAL_AMBIENT=estimate`.
#[inline]
fn hw_rt_empty_scene() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_HW_RT_EMPTY_SCENE").as_deref() == Ok("1"))
}

/// Guest VA ranges for `gone` pool ids from a cached PoolTable mapping snapshot.
/// `None` when no mapping covers those pools — caller must fail closed (keep AS).
pub(crate) fn released_pool_va_ranges_from_maps(
    gone: &[usize],
    maps: &[Mapping],
) -> Option<Vec<(u64, u64)>> {
    if gone.is_empty() {
        return Some(Vec::new());
    }
    let gone_set: baremetal_core::fast_hash::HashSet<usize> =
        gone.iter().copied().collect();
    let mut ranges: Vec<(u64, u64)> = maps
        .iter()
        .filter(|m| gone_set.contains(&m.pool) && m.len > 0)
        .map(|m| (m.at, m.at.saturating_add(m.len)))
        .collect();
    if ranges.is_empty() {
        return None;
    }
    ranges.sort_unstable_by_key(|&(lo, _)| lo);
    let mut out = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        if let Some((_, end)) = out.last_mut()
            && lo <= *end
        {
            *end = (*end).max(hi);
        } else {
            out.push((lo, hi));
        }
    }
    Some(out)
}

/// From `changed_since` half-open ranges, keep only parts not covered by current mappings
/// (`at`, `len`). `None` when nothing remains — fail closed (do not drop AS).
pub(crate) fn unmapped_parts_of_changed(
    changed: &[(usize, usize)],
    mapped_at_len: impl IntoIterator<Item = (usize, usize)>,
) -> Option<Vec<(u64, u64)>> {
    let mut mapped: Vec<(usize, usize)> = mapped_at_len
        .into_iter()
        .filter(|&(_, len)| len > 0)
        .map(|(at, len)| (at, at.saturating_add(len)))
        .collect();
    super::memory::coalesce_ranges(&mut mapped);
    let mut keep: Vec<(usize, usize)> = Vec::new();
    for &(mut lo, hi) in changed {
        if lo >= hi {
            continue;
        }
        for &(mlo, mhi) in &mapped {
            if mhi <= lo {
                continue;
            }
            if mlo >= hi {
                break;
            }
            if lo < mlo {
                keep.push((lo, mlo.min(hi)));
            }
            lo = lo.max(mhi);
            if lo >= hi {
                break;
            }
        }
        if lo < hi {
            keep.push((lo, hi));
        }
    }
    if keep.is_empty() {
        return None;
    }
    super::memory::coalesce_ranges(&mut keep);
    Some(keep.into_iter().map(|(a, b)| (a as u64, b as u64)).collect())
}

#[cfg(test)]
thread_local! {
    /// Times AS invalidate-for-released-pool ran on this thread.
    static RELEASED_POOL_AS_INVALIDATE_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static RELEASED_POOL_AS_INVALIDATE_RANGES: std::cell::RefCell<Vec<(u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn note_released_pool_as_invalidate(ranges: &[(u64, u64)]) {
    RELEASED_POOL_AS_INVALIDATE_CALLS.with(|c| c.set(c.get().saturating_add(1)));
    RELEASED_POOL_AS_INVALIDATE_RANGES.with(|r| r.borrow_mut().extend_from_slice(ranges));
}

#[cfg(test)]
pub(crate) fn take_released_pool_as_invalidate_calls() -> u32 {
    RELEASED_POOL_AS_INVALIDATE_RANGES.with(|r| r.borrow_mut().clear());
    RELEASED_POOL_AS_INVALIDATE_CALLS.with(|c| c.replace(0))
}

#[cfg(test)]
pub(crate) fn take_released_pool_as_invalidate_ranges() -> Vec<(u64, u64)> {
    RELEASED_POOL_AS_INVALIDATE_RANGES.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

/// Dest VAs that must be invalidated when cross-queue ordering fails (fail-closed).
pub(crate) fn order_failure_dest_vas(commands: &[HwRtCommand]) -> Vec<u64> {
    let mut out = Vec::with_capacity(commands.len());
    for cmd in commands {
        match cmd {
            HwRtCommand::Blas(b) => out.push(b.dest_va),
            HwRtCommand::Tlas(t) => out.push(t.dest_va),
            HwRtCommand::Copy { dst, .. } => out.push(*dst),
        }
    }
    out
}

/// Fail-closed: a failed build must drop any prior published VA (never keep stale geometry).
pub(crate) fn apply_build_outcome(published: &mut std::collections::HashSet<u64>, dest: u64, ok: bool) -> bool {
    if ok {
        published.insert(dest);
        false
    } else {
        published.remove(&dest);
        true
    }
}

/// Apply per-list ordered HW-RT batches right at their command-list position: waits for
/// preceding work on `queue` (skinning & instance-transform compute shaders) before reading
/// vertices/transforms and building/refitting Metal BLASes & TLASes.
pub(crate) fn drain_batches_on_host(
    host: &MetalHost,
    queue: Option<&Queue>,
    batch_ids: &[u64],
) {
    if !hw_rt::enabled() || batch_ids.is_empty() {
        return;
    }
    // Single Vec for all batches (avoid per-batch intermediate allocs).
    let mut commands = Vec::new();
    for &id in batch_ids {
        let batch = hw_rt::take_batch(id);
        if commands.capacity() < commands.len() + batch.len() {
            commands.reserve(batch.len());
        }
        commands.extend(batch);
    }
    if commands.is_empty() {
        return;
    }
    if hw_rt_empty_scene() {
        drain_commands(host, commands);
        return;
    }
    if let Some(q) = queue {
        static WAIT_IDLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cpu_wait = *WAIT_IDLE.get_or_init(|| {
            std::env::var("BAREMETAL_HW_RT_WAIT_IDLE").ok().as_deref() == Some("1")
        });
        if cpu_wait {
            q.wait_idle();
        } else if host.backend.hw_rt_order_after_queue(q).is_err() {
            FEED_ORDER_ERRORS.fetch_add(1, Ordering::Relaxed);
            for va in order_failure_dest_vas(&commands) {
                host.backend.hw_rt_invalidate_as(va);
            }
            maybe_log_feed(host, 0);
            return;
        }
    }
    drain_commands(host, commands);
}

fn drain_commands(host: &MetalHost, pending: Vec<HwRtCommand>) {
    if hw_rt_empty_scene() {
        if hw_rt::vrt1_mode() {
            let _ = host.backend.hw_rt_ensure_vrt1_slots();
        }
        for cmd in pending {
            match cmd {
                HwRtCommand::Blas(b) => {
                    write_postbuild(host, &b.postbuild, false, b.geometries.len() as u32);
                }
                HwRtCommand::Tlas(t) => {
                    if hw_rt::vrt1_mode() {
                        publish_vrt1_tlas(host, t.dest_va, 0, &[]);
                    }
                    write_postbuild(host, &t.postbuild, true, 0);
                }
                HwRtCommand::Copy { .. } => {}
            }
        }
        maybe_log_feed(host, 0);
        return;
    }
    let mut drained_instances = 0u64;
    for cmd in pending {
        match cmd {
            HwRtCommand::Blas(b) => {
                if feed_blas(host, &b).is_err() {
                    FEED_BUILD_ERRORS.fetch_add(1, Ordering::Relaxed);
                    host.backend.hw_rt_invalidate_as(b.dest_va);
                }
            }
            HwRtCommand::Tlas(t) => {
                match feed_tlas(host, &t) {
                    Ok(n) => drained_instances = drained_instances.saturating_add(n),
                    Err(()) => {
                        FEED_BUILD_ERRORS.fetch_add(1, Ordering::Relaxed);
                        host.backend.hw_rt_invalidate_as(t.dest_va);
                    }
                }
            }
            HwRtCommand::Copy { dst, src, .. } => {
                host.backend.hw_rt_copy_as(dst, src);
                publish_vrt1_copy(host, dst, src);
            }
        }
    }
    host.backend.hw_rt_flush_async_builds();
    FEED_TLAS_INSTANCES.fetch_add(drained_instances, Ordering::Relaxed);
    maybe_log_feed(host, drained_instances);
}

fn maybe_log_feed(host: &MetalHost, _drained_instances: u64) {
    let frame = FEED_FRAMES.fetch_add(1, Ordering::Relaxed);
    if frame % 64 != 0 {
        return;
    }
    let (blas_rec, tlas_rec) = hw_rt::recorded_blas_tlas();
    let (blas_live, tlas_live, tlas_instances, tlas_max_instances, blas_aliases) =
        host.backend.hw_rt_feed_stats();
    let missed = FEED_MISSED_BLAS.load(Ordering::Relaxed);
    let blas_deduped = host.backend.hw_rt_blas_deduped();
    let allow_update = FEED_ALLOW_UPDATE.load(Ordering::Relaxed);
    let perform_update = FEED_PERFORM_UPDATE.load(Ordering::Relaxed);
    let vrt1_skipped_bounds = FEED_VRT1_SKIPPED_BOUNDS.load(Ordering::Relaxed);
    let vrt1_copies = FEED_VRT1_COPIES.load(Ordering::Relaxed);
    let decode_q16 = FEED_DECODE_Q16.load(Ordering::Relaxed);
    let decode_m53 = FEED_DECODE_M53.load(Ordering::Relaxed);
    let decode_err = FEED_DECODE_ERR.load(Ordering::Relaxed);
    let postbuild = FEED_POSTBUILD.load(Ordering::Relaxed);
    let transform_geoms = FEED_TRANSFORM_GEOMS.load(Ordering::Relaxed);
    let empty_geoms = FEED_EMPTY_GEOMS.load(Ordering::Relaxed);
    let q16_typed_idx = FEED_Q16_TYPED_IDX.load(Ordering::Relaxed);
    let past_vtx = FEED_PAST_VTX.load(Ordering::Relaxed);
    let tlas_trunc = FEED_TLAS_TRUNC.load(Ordering::Relaxed);
    let blas_trunc = FEED_BLAS_TRUNC.load(Ordering::Relaxed);
    let flip_non_m53 = FEED_FLIP_NON_M53.load(Ordering::Relaxed);
    let rehyd_empty = FEED_REHYD_EMPTY.load(Ordering::Relaxed);
    let rehyd_geoms = FEED_REHYD_GEOMS.load(Ordering::Relaxed);
    let blas_refitted = host.backend.hw_rt_blas_refitted();
    let blas_refit_skipped = FEED_BLAS_REFIT_SKIPPED.load(Ordering::Relaxed);
    let blas_unchanged_skipped = host.backend.hw_rt_blas_refit_skipped();
    let blas_unchanged_epoch_bumps = FEED_BLAS_UNCHANGED_EPOCH_BUMPS.load(Ordering::Relaxed);
    let order_errors = FEED_ORDER_ERRORS.load(Ordering::Relaxed);
    let build_errors = FEED_BUILD_ERRORS.load(Ordering::Relaxed);
    tracing::info!(
        frame,
        blas_live,
        tlas_live,
        tlas_instances,
        tlas_max_instances,
        blas_aliases,
        missed_blas = missed,
        blas_deduped,
        blas_refitted,
        blas_refit_skipped,
        blas_unchanged_skipped,
        blas_unchanged_epoch_bumps,
        order_errors,
        build_errors,
        blas_recorded = blas_rec,
        tlas_recorded = tlas_rec,
        allow_update,
        perform_update,
        vrt1_skipped_bounds,
        vrt1_copies,
        decode_q16,
        decode_m53,
        decode_err,
        postbuild,
        transform_geoms,
        empty_geoms,
        q16_typed_idx,
        past_vtx,
        tlas_trunc,
        blas_trunc,
        flip_non_m53,
        rehyd_empty,
        rehyd_geoms,
        "hw_rt: feed frame={frame} blas_live={blas_live} tlas_live={tlas_live} tlas_instances={tlas_instances} tlas_max_instances={tlas_max_instances} blas_aliases={blas_aliases} missed_blas={missed} blas_deduped={blas_deduped} blas_refitted={blas_refitted} blas_refit_skipped={blas_refit_skipped} blas_unchanged_skipped={blas_unchanged_skipped} blas_unchanged_epoch_bumps={blas_unchanged_epoch_bumps} order_errors={order_errors} build_errors={build_errors} allow_update={allow_update} perform_update={perform_update} vrt1_skipped_bounds={vrt1_skipped_bounds} vrt1_copies={vrt1_copies} decode_q16={decode_q16} decode_m53={decode_m53} decode_err={decode_err} postbuild={postbuild} transform_geoms={transform_geoms} empty_geoms={empty_geoms} q16_typed_idx={q16_typed_idx} past_vtx={past_vtx} tlas_trunc={tlas_trunc} blas_trunc={blas_trunc} flip_non_m53={flip_non_m53} rehyd_empty={rehyd_empty} rehyd_geoms={rehyd_geoms}"
    );
}

fn write_postbuild(host: &MetalHost, postbuild: &[HwRtPostbuild], is_tlas: bool, elements: u32) {
    if postbuild.is_empty() {
        return;
    }
    let compact_size: u64 = if is_tlas {
        1024
    } else {
        (hw_rt::vrt1_image_len(false, elements) as u64)
            .next_multiple_of(1024)
            .max(1024)
    };
    for p in postbuild {
        if p.dest_va == 0 {
            continue;
        }
        match p.info_type {
            postbuild_info::COMPACTED_SIZE | postbuild_info::CURRENT_SIZE => {
                if let Ok((_buf, ptr)) = host.resolve(p.dest_va, 8) {
                    // SAFETY: resolved 8 writable bytes in title memory.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            compact_size.to_le_bytes().as_ptr(),
                            ptr as *mut u8,
                            8,
                        );
                    }
                    FEED_POSTBUILD.fetch_add(1, Ordering::Relaxed);
                }
            }
            postbuild_info::SERIALIZATION => {
                if let Ok((_buf, ptr)) = host.resolve(p.dest_va, 16) {
                    let pointers: u64 = if is_tlas { u64::from(elements) } else { 0 };
                    let mut out = [0u8; 16];
                    out[0..8].copy_from_slice(&compact_size.to_le_bytes());
                    out[8..16].copy_from_slice(&pointers.to_le_bytes());
                    // SAFETY: resolved 16 writable bytes in title memory.
                    unsafe {
                        std::ptr::copy_nonoverlapping(out.as_ptr(), ptr as *mut u8, 16);
                    }
                    FEED_POSTBUILD.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    }
}

fn content_hash_blas(b: &HwRtBlasBuild) -> u64 {
    // Exclude `PERFORM_UPDATE` so the initial `ALLOW_UPDATE` build and subsequent `PERFORM_UPDATE`
    // builds share the same `content_hash` when geometry descriptors and other build flags match.
    let stable_flags = b.flags & !hw_rt::build_flags::PERFORM_UPDATE;
    let mut h = b.dest_va ^ u64::from(stable_flags);
    for g in &b.geometries {
        h ^= g
            .vertex_va
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ g.index_va
            ^ g.transform_va.wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (u64::from(g.vertex_count) << 32)
            ^ u64::from(g.index_count);
    }
    h
}

fn content_hash_tlas(t: &HwRtTlasBuild, instances: &[HwRtInstance]) -> u64 {
    let mut h = t
        .dest_va
        .wrapping_add((instances.len() as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        ^ FEED_BLAS_EPOCH
            .load(Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for i in instances {
        h = h.rotate_left(7)
            ^ i.blas_va
            ^ (u64::from(i.instance_id) << 32)
            ^ (u64::from(i.contribution) << 8)
            ^ u64::from(i.mask)
            ^ (u64::from(i.flags) << 56);
        for row in &i.transform {
            let a = u64::from(row[0].to_bits()) | (u64::from(row[1].to_bits()) << 32);
            let b = u64::from(row[2].to_bits()) | (u64::from(row[3].to_bits()) << 32);
            h = h.rotate_left(13) ^ a ^ b.wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    h
}

fn resolve_buf(host: &MetalHost, va: u64, len: u64) -> Option<(std::rc::Rc<Buffer>, usize)> {
    let (buf, ptr) = host.resolve(va, len.max(1)).ok()?;
    let offset = (ptr as usize).checked_sub(buf.title_base() as usize)?;
    Some((buf, offset))
}

/// Resolve `dest_va` to a writable pointer + remaining capacity for a VRT1 image.
fn resolve_vrt1_dest(host: &MetalHost, dest_va: u64) -> Option<(*mut u8, usize)> {
    let min = hw_rt::VRT1_MIN_IMAGE_BYTES as u64;
    // Pool mapping: exact remaining writable bytes from PoolInfo.len − offset.
    if let Some((pool, ptr)) = host.memory().resolve(dest_va, min) {
        let offset = (ptr as usize).checked_sub(pool.base)?;
        let avail = pool.len.saturating_sub(offset);
        if avail < hw_rt::VRT1_MIN_IMAGE_BYTES {
            return None;
        }
        return Some((ptr as *mut u8, avail));
    }
    // Non-pool host buffer: use exact remaining buffer bytes so TLAS instance nodes are never truncated.
    let (buf, ptr) = host.resolve(dest_va, min).ok()?;
    let offset = (ptr as usize).checked_sub(buf.title_base() as usize)?;
    let avail = buf.byte_len().saturating_sub(offset);
    if avail < hw_rt::VRT1_MIN_IMAGE_BYTES {
        return None;
    }
    Some((ptr as *mut u8, avail))
}

fn publish_vrt1_blas(host: &MetalHost, dest_va: u64, flags: &[u8]) {
    match resolve_vrt1_dest(host, dest_va) {
        Some((ptr, avail)) => {
            if avail < hw_rt::vrt1_image_len(false, flags.len() as u32) {
                FEED_BLAS_TRUNC.fetch_add(1, Ordering::Relaxed);
            }
            let _ = hw_rt::write_vrt1_blas_image_bounded(ptr, avail, flags);
        }
        None => {
            FEED_VRT1_SKIPPED_BOUNDS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn publish_vrt1_tlas(host: &MetalHost, dest_va: u64, slot: u32, instances: &[HwRtInstance]) {
    match resolve_vrt1_dest(host, dest_va) {
        Some((ptr, avail)) => {
            let max_inst = (avail.saturating_sub(hw_rt::VRT1_INSTANCE_BASE))
                / hw_rt::VRT1_INSTANCE_STRIDE;
            if max_inst < instances.len() {
                FEED_TLAS_TRUNC.fetch_add(
                    (instances.len() - max_inst) as u64,
                    Ordering::Relaxed,
                );
            }
            if diag_enabled() {
                let n = FEED_DIAG_TLAS_COUNT.fetch_add(1, Ordering::Relaxed);
                if n < 10 || (n % 500 < 5) {
                    let mut cull_dis = 0u32;
                    let mut ccw = 0u32;
                    let mut f_op = 0u32;
                    let mut f_no = 0u32;
                    let mut zero_mask = 0u32;
                    let mut nonfin = 0u32;
                    let mut det_neg = 0u32;
                    for inst in instances {
                        if inst.flags & 1 != 0 { cull_dis += 1; }
                        if inst.flags & 2 != 0 { ccw += 1; }
                        if inst.flags & 4 != 0 { f_op += 1; }
                        if inst.flags & 8 != 0 { f_no += 1; }
                        if inst.mask == 0 { zero_mask += 1; }
                        if !inst.transform.iter().flatten().all(|v| v.is_finite()) {
                            nonfin += 1;
                        } else {
                            let m = &inst.transform;
                            let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
                            if det < 0.0 { det_neg += 1; }
                        }
                    }
                    tracing::info!(
                        "hw_rt: DIAG tlas#{n} dest={dest_va:#x} slot={slot} count={} avail={avail} max_inst={max_inst} flags=[cull_dis={cull_dis},ccw={ccw},op={f_op},nonop={f_no}] zero_mask={zero_mask} nonfin={nonfin} det_neg={det_neg}",
                        instances.len()
                    );
                }
            }
            let _ = hw_rt::write_vrt1_tlas_image_bounded(ptr, avail, slot, instances);
        }
        None => {
            FEED_VRT1_SKIPPED_BOUNDS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn vertex_len(g: &HwRtGeometry) -> u64 {
    u64::from(g.vertex_count)
        .saturating_mul((g.vertex_stride & 0x7fff).max(1))
        .max(12)
}

fn index_len(g: &HwRtGeometry) -> u64 {
    let stride = u64::from(index_stride(g.index_format).unwrap_or(0));
    u64::from(g.index_count).saturating_mul(stride).max(6)
}

fn note_blas_flags(flags: u32) {
    if flags & hw_rt::build_flags::ALLOW_UPDATE != 0 {
        FEED_ALLOW_UPDATE.fetch_add(1, Ordering::Relaxed);
    }
    if flags & hw_rt::build_flags::PERFORM_UPDATE != 0 {
        FEED_PERFORM_UPDATE.fetch_add(1, Ordering::Relaxed);
    }
    if !FEED_FLAGS_DIAG.swap(true, Ordering::Relaxed) {
        tracing::info!(
            flags,
            allow_update = flags & hw_rt::build_flags::ALLOW_UPDATE != 0,
            perform_update = flags & hw_rt::build_flags::PERFORM_UPDATE != 0,
            "hw_rt: feed first BLAS build flags (ALLOW_UPDATE=0x1 PERFORM_UPDATE=0x20)"
        );
    }
}

fn read_title(host: &MetalHost, va: u64, len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let (_buf, ptr) = host.resolve(va, len as u64).ok()?;
    // SAFETY: resolve proved `len` bytes readable at `ptr`.
    Some(unsafe { std::slice::from_raw_parts(ptr, len).to_vec() })
}

/// Title-resolved or Xbox-decoded geometry ready for `LiveTriangleGeom`.
enum ResolvedBlasGeom {
    /// 0-triangle placeholder to preserve 1:1 D3D12 `geometry_index` ordering.
    Empty { opaque: bool },
    Title {
        g: HwRtGeometry,
        vbuf: std::rc::Rc<Buffer>,
        voff: usize,
        vertex_count: u32,
        index: Option<(std::rc::Rc<Buffer>, usize)>,
        transform: Option<(std::rc::Rc<Buffer>, usize)>,
    },
    /// Fully decoded (format-16 vertices ± format-53 meshlet or title U16/U32 indices).
    Decoded {
        g: HwRtGeometry,
        vbuf: HwRtMetalBuffer,
        ibuf: Option<HwRtMetalBuffer>,
        title_index: Option<(std::rc::Rc<Buffer>, usize)>,
        vertex_count: u32,
        index_count: u32,
        transform: Option<(std::rc::Rc<Buffer>, usize)>,
    },
    /// Title Float3 vertices + decoded meshlet indices (format 53 only).
    TitleVertsDecodedIdx {
        g: HwRtGeometry,
        vbuf: std::rc::Rc<Buffer>,
        voff: usize,
        vertex_count: u32,
        ibuf: HwRtMetalBuffer,
        index_count: u32,
        transform: Option<(std::rc::Rc<Buffer>, usize)>,
    },
}

fn resolve_transform(host: &MetalHost, va: u64) -> Option<(std::rc::Rc<Buffer>, usize)> {
    if va == 0 {
        return None;
    }
    let hit = resolve_buf(host, va, 48);
    if hit.is_some() {
        FEED_TRANSFORM_GEOMS.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

fn geom_transform_affine(
    transform: &Option<(std::rc::Rc<Buffer>, usize)>,
) -> Option<[[f32; 4]; 3]> {
    let (buf, off) = transform.as_ref()?;
    let avail = buf.byte_len().saturating_sub(*off);
    // SAFETY: `off` came from resolve; `title_base+off` spans the 3×4 transform.
    let ptr = unsafe { buf.title_base().add(*off) };
    buffer_affine_3x4(ptr, avail, 0)
}

fn absorb_geom_aabb(
    acc: &mut Option<LocalAabb>,
    raw: Option<LocalAabb>,
    transform: &Option<(std::rc::Rc<Buffer>, usize)>,
) {
    let Some(raw) = raw else {
        return;
    };
    let geom = match geom_transform_affine(transform) {
        Some(m) => transform_local_aabb(raw.0, raw.1, &m),
        None => raw,
    };
    *acc = Some(match *acc {
        Some(prev) => union_local_aabb(prev, geom),
        None => geom,
    });
}

fn title_float3_aabb(
    vbuf: &Buffer,
    voff: usize,
    stride: usize,
    vertex_count: u32,
    vertex_format: u32,
) -> Option<LocalAabb> {
    if metal_vertex_format(vertex_format) != Some(30) {
        return None;
    }
    let avail = vbuf.byte_len().saturating_sub(voff);
    // SAFETY: `voff` from resolve; vertices lie in the mapped title/Metal buffer.
    let ptr = unsafe { vbuf.title_base().add(voff) };
    buffer_float3_aabb(ptr, avail, 0, stride, vertex_count)
}

fn publish_vrt1_blas_geoms(host: &MetalHost, dest_va: u64, geometries: &[HwRtGeometry]) {
    if geometries.len() <= 32 {
        let mut stack = [0u8; 32];
        for (i, g) in geometries.iter().enumerate() {
            stack[i] = (g.flags & 0xff) as u8;
        }
        publish_vrt1_blas(host, dest_va, &stack[..geometries.len()]);
    } else {
        let flags: Vec<u8> = geometries.iter().map(|g| (g.flags & 0xff) as u8).collect();
        publish_vrt1_blas(host, dest_va, &flags);
    }
}

fn feed_blas(host: &MetalHost, build: &HwRtBlasBuild) -> Result<(), ()> {
    note_blas_flags(build.flags);
    let any_supported = build.geometries.iter().any(geometry_supported);
    if build.rehydrate {
        if any_supported {
            FEED_REHYD_GEOMS.fetch_add(1, Ordering::Relaxed);
        } else {
            FEED_REHYD_EMPTY.fetch_add(1, Ordering::Relaxed);
        }
    }
    if !any_supported {
        if build.rehydrate && build.source_va != 0 {
            host
                .backend
                .hw_rt_copy_as(build.dest_va, build.source_va);
            publish_vrt1_copy(host, build.dest_va, build.source_va);
            write_postbuild(host, &build.postbuild, false, build.geometries.len() as u32);
            return Ok(());
        }
        return Err(());
    }
    let decode_on = hw_rt_decode::enabled();
    let is_update = hw_rt::is_blas_update(build.flags);
    let allow_update = build.flags & hw_rt::build_flags::ALLOW_UPDATE != 0;
    let geom_sig = hw_rt::geometry_signature(build.geometries.iter());
    if !is_update && !allow_update && host.backend.hw_rt_blas_matches(build.dest_va, geom_sig) {
        if hw_rt::vrt1_mode() {
            publish_vrt1_blas_geoms(host, build.dest_va, &build.geometries);
        }
        write_postbuild(host, &build.postbuild, false, build.geometries.len() as u32);
        return Ok(());
    }
    // Opt-in: skip existing PERFORM_UPDATE refits on cadence / cull-far; brand-new BLASes always build.
    // Cadence latches once per present so 1/2/3 drains in the same present share one decision.
    let cadence = metal_blas_refit_cadence();
    let existing = host.backend.hw_rt_has_blas(build.dest_va);
    let is_existing_dynamic = existing && is_update;
    let present = super::glue::presents();
    let world_frame = note_metal_blas_refit_world_frame(present);
    let skip_cadence = cadence >= 2
        && is_existing_dynamic
        && latch_metal_blas_refit_frame(present, cadence);
    let skip_far = should_skip_far_blas_refit(build.dest_va, is_existing_dynamic, world_frame);
    if skip_cadence || skip_far {
        if skip_cadence {
            note_skipped_metal_blas_refit(cadence, world_frame);
        } else {
            note_skipped_metal_blas_refit(0, world_frame);
        }
        if hw_rt::vrt1_mode() {
            publish_vrt1_blas_geoms(host, build.dest_va, &build.geometries);
        }
        write_postbuild(host, &build.postbuild, false, build.geometries.len() as u32);
        return Ok(());
    }
    let mut resolved = Vec::with_capacity(build.geometries.len());
    let mut non_empty = 0usize;
    let track_aabb = near_field_aabb_needed();
    let mut aabb_acc: Option<LocalAabb> = None;
    for g in &build.geometries {
        let opaque = g.flags & 1 != 0;
        if !geometry_supported(g) {
            FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
            resolved.push(ResolvedBlasGeom::Empty { opaque });
            continue;
        }
        let transform = resolve_transform(host, g.transform_va);
        if decode_on && hw_rt_decode::needs_decode(g) {
            let plan = DecodePlan::from_geometry(g);
            let sig = hw_rt_decode::content_signature(g);
            if plan.q16 {
                if let Some((vbuf, vertex_count, ibuf, index_count)) =
                    host.backend.hw_rt_get_decoded(sig)
                {
                    let (title_index, eff_index_count) = if ibuf.is_some() {
                        (None, index_count)
                    } else if index_stride(g.index_format).unwrap_or(0) > 0 && g.index_count >= 3 {
                        let Some(ib) = resolve_buf(host, g.index_va, index_len(g)) else {
                            FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                            resolved.push(ResolvedBlasGeom::Empty { opaque });
                            continue;
                        };
                        FEED_Q16_TYPED_IDX.fetch_add(1, Ordering::Relaxed);
                        (Some(ib), g.index_count)
                    } else {
                        (None, 0)
                    };
                    // Metal-only cache hit: no CPU verts here; prior BLAS AABB entry is kept on skip.
                    non_empty += 1;
                    resolved.push(ResolvedBlasGeom::Decoded {
                        g: g.clone(),
                        vbuf,
                        ibuf,
                        title_index,
                        vertex_count,
                        index_count: eff_index_count,
                        transform,
                    });
                    continue;
                }
            } else if let Some((ibuf, index_count, used_verts)) =
                host.backend.hw_rt_get_decoded_indices(sig)
            {
                let vertex_count = used_verts.max(g.vertex_count);
                if vertex_count > g.vertex_count {
                    FEED_PAST_VTX.fetch_add(1, Ordering::Relaxed);
                }
                let vlen = u64::from(vertex_count)
                    .saturating_mul((g.vertex_stride & 0x7fff).max(1))
                    .max(12);
                let Some((vbuf, voff)) = resolve_buf(host, g.vertex_va, vlen) else {
                    FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                    resolved.push(ResolvedBlasGeom::Empty { opaque });
                    continue;
                };
                if track_aabb {
                    absorb_geom_aabb(
                        &mut aabb_acc,
                        title_float3_aabb(
                            &vbuf,
                            voff,
                            (g.vertex_stride & 0x7fff) as usize,
                            vertex_count,
                            g.vertex_format,
                        ),
                        &transform,
                    );
                }
                non_empty += 1;
                resolved.push(ResolvedBlasGeom::TitleVertsDecodedIdx {
                    g: g.clone(),
                    vbuf,
                    voff,
                    vertex_count,
                    ibuf,
                    index_count,
                    transform,
                });
                continue;
            }
            let read = |va: u64, len: usize| read_title(host, va, len);
            let decoded = match hw_rt_decode::decode_cached(sig, &plan, &read, false) {
                Ok(d) => {
                    if plan.q16 {
                        FEED_DECODE_Q16.fetch_add(1, Ordering::Relaxed);
                    } else {
                        FEED_DECODE_M53.fetch_add(1, Ordering::Relaxed);
                    }
                    d
                }
                Err(_) => {
                    FEED_DECODE_ERR.fetch_add(1, Ordering::Relaxed);
                    FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                    resolved.push(ResolvedBlasGeom::Empty { opaque });
                    continue;
                }
            };
            let vertex_count = decoded.used.unwrap_or(g.vertex_count);
            let index_count = decoded
                .indices
                .as_ref()
                .map(|b| (b.len() / 2) as u32)
                .unwrap_or(0);
            if plan.q16 {
                let Some(verts) = decoded.vertices.as_deref() else {
                    FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                    resolved.push(ResolvedBlasGeom::Empty { opaque });
                    continue;
                };
                let Some((vbuf, ibuf)) = host.backend.hw_rt_ensure_decoded(
                    sig,
                    verts,
                    decoded.indices.as_deref(),
                ) else {
                    FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                    resolved.push(ResolvedBlasGeom::Empty { opaque });
                    continue;
                };
                let (title_index, eff_index_count) = if ibuf.is_some() {
                    (None, index_count)
                } else if index_stride(g.index_format).unwrap_or(0) > 0 && g.index_count >= 3 {
                    let Some(ib) = resolve_buf(host, g.index_va, index_len(g)) else {
                        FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                        resolved.push(ResolvedBlasGeom::Empty { opaque });
                        continue;
                    };
                    FEED_Q16_TYPED_IDX.fetch_add(1, Ordering::Relaxed);
                    (Some(ib), g.index_count)
                } else {
                    (None, 0)
                };
                if track_aabb {
                    absorb_geom_aabb(&mut aabb_acc, float3_bytes_aabb(verts), &transform);
                }
                non_empty += 1;
                resolved.push(ResolvedBlasGeom::Decoded {
                    g: g.clone(),
                    vbuf,
                    ibuf,
                    title_index,
                    vertex_count,
                    index_count: eff_index_count,
                    transform,
                });
                continue;
            }
            let Some(inds) = decoded.indices.as_deref() else {
                FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                resolved.push(ResolvedBlasGeom::Empty { opaque });
                continue;
            };
            let vertex_count = decoded.used.unwrap_or(g.vertex_count).max(g.vertex_count);
            if vertex_count > g.vertex_count {
                FEED_PAST_VTX.fetch_add(1, Ordering::Relaxed);
            }
            let vlen = u64::from(vertex_count)
                .saturating_mul((g.vertex_stride & 0x7fff).max(1))
                .max(12);
            let Some((vbuf, voff)) = resolve_buf(host, g.vertex_va, vlen) else {
                FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                resolved.push(ResolvedBlasGeom::Empty { opaque });
                continue;
            };
            let Some(ibuf) = host
                .backend
                .hw_rt_ensure_decoded_indices(sig, inds, vertex_count)
            else {
                FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                resolved.push(ResolvedBlasGeom::Empty { opaque });
                continue;
            };
            if track_aabb {
                absorb_geom_aabb(
                    &mut aabb_acc,
                    title_float3_aabb(
                        &vbuf,
                        voff,
                        (g.vertex_stride & 0x7fff) as usize,
                        vertex_count,
                        g.vertex_format,
                    ),
                    &transform,
                );
            }
            non_empty += 1;
            resolved.push(ResolvedBlasGeom::TitleVertsDecodedIdx {
                g: g.clone(),
                vbuf,
                voff,
                vertex_count,
                ibuf,
                index_count,
                transform,
            });
            continue;
        }
        if g.index_format != hw_rt::dxgi::R16_TYPELESS && (g.vertex_stride & 0x8000) != 0 {
            FEED_FLIP_NON_M53.fetch_add(1, Ordering::Relaxed);
        }
        let mut eff_vertex_count = g.vertex_count;
        if decode_on
            && let Some(used) = typed_index_used(host, g)
            && used > eff_vertex_count
        {
            eff_vertex_count = used;
            FEED_PAST_VTX.fetch_add(1, Ordering::Relaxed);
        }
        let eff_vlen = u64::from(eff_vertex_count)
            .saturating_mul((g.vertex_stride & 0x7fff).max(1))
            .max(12);
        let Some((vbuf, voff)) = resolve_buf(host, g.vertex_va, eff_vlen)
            .or_else(|| {
                eff_vertex_count = g.vertex_count;
                resolve_buf(host, g.vertex_va, vertex_len(g))
            })
        else {
            FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
            resolved.push(ResolvedBlasGeom::Empty { opaque });
            continue;
        };
        let index = if index_stride(g.index_format).unwrap_or(0) > 0 && g.index_count >= 3 {
            let Some(ib) = resolve_buf(host, g.index_va, index_len(g)) else {
                FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                resolved.push(ResolvedBlasGeom::Empty { opaque });
                continue;
            };
            Some(ib)
        } else {
            None
        };
        if track_aabb {
            absorb_geom_aabb(
                &mut aabb_acc,
                title_float3_aabb(
                    &vbuf,
                    voff,
                    (g.vertex_stride & 0x7fff) as usize,
                    eff_vertex_count,
                    g.vertex_format,
                ),
                &transform,
            );
        }
        non_empty += 1;
        resolved.push(ResolvedBlasGeom::Title {
            g: g.clone(),
            vbuf,
            voff,
            vertex_count: eff_vertex_count,
            index,
            transform,
        });
    }
    if non_empty == 0 {
        return Err(());
    }
    let dummy_vbuf = resolved
        .iter()
        .find_map(|r| match r {
            ResolvedBlasGeom::Title { vbuf, .. }
            | ResolvedBlasGeom::TitleVertsDecodedIdx { vbuf, .. } => Some(vbuf.metal_buffer()),
            ResolvedBlasGeom::Decoded { vbuf, .. } => Some(vbuf.as_ref()),
            ResolvedBlasGeom::Empty { .. } => None,
        })
        .ok_or(())?;
    let geoms: Vec<LiveTriangleGeom<'_>> = resolved
        .iter()
        .map(|r| match r {
            ResolvedBlasGeom::Empty { opaque } => LiveTriangleGeom {
                vertex: dummy_vbuf,
                vertex_offset: 0,
                vertex_stride: 12,
                vertex_count: 0,
                vertex_format: 30,
                index: None,
                index_stride: 0,
                index_count: 0,
                transform: None,
                opaque: *opaque,
            },
            ResolvedBlasGeom::Title {
                g,
                vbuf,
                voff,
                vertex_count,
                index,
                transform,
            } => LiveTriangleGeom {
                vertex: vbuf.metal_buffer(),
                vertex_offset: *voff,
                vertex_stride: (g.vertex_stride & 0x7fff) as usize,
                vertex_count: *vertex_count,
                vertex_format: metal_vertex_format(g.vertex_format).unwrap_or(30),
                index: index.as_ref().map(|(b, o)| (b.metal_buffer(), *o)),
                index_stride: index_stride(g.index_format).unwrap_or(0),
                index_count: g.index_count,
                transform: transform.as_ref().map(|(b, o)| (b.metal_buffer(), *o)),
                opaque: g.flags & 1 != 0,
            },
            ResolvedBlasGeom::Decoded {
                g,
                vbuf,
                ibuf,
                title_index,
                vertex_count,
                index_count,
                transform,
            } => {
                let (index, idx_stride) = if let Some(b) = ibuf.as_ref() {
                    (Some((b.as_ref(), 0usize)), if *index_count >= 3 { 2 } else { 0 })
                } else if let Some((b, o)) = title_index.as_ref() {
                    (Some((b.metal_buffer(), *o)), index_stride(g.index_format).unwrap_or(0))
                } else {
                    (None, 0)
                };
                LiveTriangleGeom {
                    vertex: vbuf.as_ref(),
                    vertex_offset: 0,
                    vertex_stride: 12,
                    vertex_count: *vertex_count,
                    vertex_format: 30,
                    index,
                    index_stride: idx_stride,
                    index_count: *index_count,
                    transform: transform.as_ref().map(|(b, o)| (b.metal_buffer(), *o)),
                    opaque: g.flags & 1 != 0,
                }
            }
            ResolvedBlasGeom::TitleVertsDecodedIdx {
                g,
                vbuf,
                voff,
                vertex_count,
                ibuf,
                index_count,
                transform,
            } => LiveTriangleGeom {
                vertex: vbuf.metal_buffer(),
                vertex_offset: *voff,
                vertex_stride: (g.vertex_stride & 0x7fff) as usize,
                vertex_count: *vertex_count,
                vertex_format: metal_vertex_format(g.vertex_format).unwrap_or(30),
                index: Some((ibuf.as_ref(), 0)),
                index_stride: 2,
                index_count: *index_count,
                transform: transform.as_ref().map(|(b, o)| (b.metal_buffer(), *o)),
                opaque: g.flags & 1 != 0,
            },
        })
        .collect();
    let unchanged_before = host.backend.hw_rt_blas_refit_skipped();
    host
        .backend
        .hw_rt_ensure_blas(
            build.dest_va,
            content_hash_blas(build),
            &geoms,
            geom_sig,
            is_update,
            build.flags & hw_rt::build_flags::ALLOW_UPDATE != 0,
        )
        .map_err(|_| ())?;
    let unchanged_hit = host.backend.hw_rt_blas_refit_skipped() > unchanged_before;
    // Keep prior AABB when this build had no readable verts (Metal decode-cache hit / non-float3).
    if track_aabb && (aabb_acc.is_some() || !existing) {
        cache_blas_local_aabb(build.dest_va, aabb_acc);
    }
    // Only bump the global BLAS epoch when a BLAS was actually built or refitted; unchanged skips
    // keep the exact same AS + RID, so TLAS dedup stays warm without busting content_hash_tlas.
    if !unchanged_hit {
        FEED_BLAS_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
    if hw_rt::vrt1_mode() {
        publish_vrt1_blas_geoms(host, build.dest_va, &build.geometries);
    }
    write_postbuild(host, &build.postbuild, false, build.geometries.len() as u32);
    Ok(())
}

/// Returns the number of instances published into the live TLAS.
fn feed_tlas(host: &MetalHost, build: &HwRtTlasBuild) -> Result<u64, ()> {
    let resolved = resolve_tlas_instances(build);
    if resolved.is_empty() {
        return Err(());
    }
    let max_instances = hw_rt_max_instances();
    let near_radius = hw_rt_near_radius();
    let static_cap = hw_rt_static_cap();
    let dynamic_cap = hw_rt_dynamic_cap();
    let far_opaque_radius = hw_rt_far_opaque_radius();
    let static_opaque = hw_rt_static_opaque();
    let filtering =
        max_instances > 0 || near_radius > 0.0 || static_cap.is_some() || dynamic_cap.is_some();
    let opacity_tiering = far_opaque_radius > 0.0 || static_opaque;
    let need_dynamic = filtering || opacity_tiering;

    // Keep 1:1 ordinal alignment with `publish_vrt1_tlas`; `build_live_tlas`
    // emits masked-out dummy descriptors for any unresolved BLAS.
    let mut live = Vec::with_capacity(resolved.len());
    let mut blas_vas = Vec::with_capacity(resolved.len());
    for i in &resolved {
        blas_vas.push(i.blas_va);
        live.push(live_instance(i));
    }
    let mut is_dynamic = Vec::new();
    let (present, missed) =
        host.backend
            .hw_rt_classify_tlas_instances(&blas_vas, need_dynamic, &mut is_dynamic);
    if missed > 0 {
        FEED_MISSED_BLAS.fetch_add(missed, Ordering::Relaxed);
    }
    if present == 0 {
        return Err(());
    }

    let frame = FEED_FRAMES.load(Ordering::Relaxed);
    if (1..=4).contains(&live.len()) {
        if is_dynamic.len() == live.len() {
            maybe_update_small_tlas_anchor(&live, &is_dynamic, frame);
        } else {
            let dyn_flags: Vec<bool> = live
                .iter()
                .map(|i| {
                    host.backend
                        .hw_rt_blas_is_dynamic(i.blas_va)
                        .unwrap_or(false)
                })
                .collect();
            maybe_update_small_tlas_anchor(&live, &dyn_flags, frame);
        }
    }

    let player_anchor = if live.len() > 4 && anchor_small_tlas_enabled() {
        let feed = hw_rt_feed_state()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        fresh_small_tlas_anchor(feed.small_tlas_anchor, frame, SMALL_TLAS_ANCHOR_MAX_AGE)
    } else {
        None
    };

    let (mut live, mut resolved, is_dynamic) = if filtering {
        let anchored = player_anchor.is_some();
        let kept = filter_near_field_indices_with_caps(
            &live,
            &is_dynamic,
            max_instances,
            near_radius,
            static_cap,
            dynamic_cap,
            player_anchor,
        );
        let dynamic_kept = kept.iter().filter(|&&i| is_dynamic[i]).count();
        let static_kept = kept.len().saturating_sub(dynamic_kept);
        note_near_field_filter(kept.len(), live.len(), dynamic_kept, static_kept, anchored);
        let live_f: Vec<LiveInstance> = kept.iter().map(|&i| live[i]).collect();
        let resolved_f: Vec<HwRtInstance> = kept.iter().map(|&i| resolved[i]).collect();
        let dyn_f: Vec<bool> = kept.iter().map(|&i| is_dynamic[i]).collect();
        if hw_rt_cull_far_refits() {
            update_kept_near_field_blas_keys(live_f.iter().map(|i| i.blas_va));
        }
        (live_f, resolved_f, dyn_f)
    } else {
        (live, resolved, is_dynamic)
    };

    if opacity_tiering {
        apply_opacity_tiers_paired(
            &mut live,
            &mut resolved,
            &is_dynamic,
            far_opaque_radius,
            static_opaque,
            player_anchor,
        );
    }

    if hw_rt::vrt1_mode() {
        let _ = host.backend.hw_rt_ensure_vrt1_slots();
    }
    host
        .backend
        .hw_rt_ensure_tlas(build.dest_va, content_hash_tlas(build, &resolved), &live)
        .map_err(|_| ())?;
    if hw_rt::vrt1_mode() {
        if let Some(slot) = host.backend.hw_rt_tlas_slot(build.dest_va) {
            publish_vrt1_tlas(host, build.dest_va, slot, &resolved);
        }
    }
    write_postbuild(host, &build.postbuild, true, resolved.len() as u32);
    Ok(live.len() as u64)
}

fn live_instance(i: &HwRtInstance) -> LiveInstance {
    LiveInstance {
        transform: i.transform,
        instance_id: i.instance_id,
        mask: i.mask,
        contribution: i.contribution,
        flags: i.flags,
        blas_va: i.blas_va,
    }
}

#[cfg(test)]
mod metal_blas_refit_cadence_tests {
    use super::{
        metal_blas_refit_decisions_for_present_partition, parse_metal_blas_refit_cadence,
        should_skip_metal_blas_refit_with, METAL_BLAS_REFIT_DEFAULT_WARMUP,
    };

    #[test]
    fn cadence_zero_or_one_never_skips() {
        assert_eq!(parse_metal_blas_refit_cadence(None), 0);
        assert_eq!(parse_metal_blas_refit_cadence(Some("")), 0);
        assert_eq!(parse_metal_blas_refit_cadence(Some("0")), 0);
        assert_eq!(parse_metal_blas_refit_cadence(Some("1")), 0);
        assert_eq!(parse_metal_blas_refit_cadence(Some("2")), 2);
        let warmup = METAL_BLAS_REFIT_DEFAULT_WARMUP;
        for frame in [0, warmup, warmup + 1, 999] {
            assert!(
                !should_skip_metal_blas_refit_with(0, frame, warmup, true),
                "cadence 0 must never skip frame {frame}"
            );
            assert!(
                !should_skip_metal_blas_refit_with(1, frame, warmup, true),
                "cadence 1 must never skip frame {frame}"
            );
        }
    }

    #[test]
    fn cadence_two_skips_odd_frames_after_warmup() {
        let warmup = METAL_BLAS_REFIT_DEFAULT_WARMUP;
        let cadence = 2u32;
        for frame in 0..warmup {
            assert!(
                !should_skip_metal_blas_refit_with(cadence, frame, warmup, true),
                "warmup frame {frame} must refit"
            );
        }
        // After warmup: even offsets run, odd offsets skip.
        assert!(!should_skip_metal_blas_refit_with(cadence, 160, warmup, true));
        assert!(should_skip_metal_blas_refit_with(cadence, 161, warmup, true));
        assert!(!should_skip_metal_blas_refit_with(cadence, 162, warmup, true));
        assert!(should_skip_metal_blas_refit_with(cadence, 163, warmup, true));
    }

    #[test]
    fn brand_new_blas_never_skips() {
        let warmup = METAL_BLAS_REFIT_DEFAULT_WARMUP;
        let cadence = 2u32;
        for frame in [0, warmup, warmup + 1, warmup + 7, 999] {
            assert!(
                !should_skip_metal_blas_refit_with(cadence, frame, warmup, false),
                "new BLAS must always build at frame {frame}"
            );
        }
    }

    #[test]
    fn cadence_repartition_1_vs_2_vs_3_drains_identical_decisions() {
        // Same present-indexed world frame: splitting N dynamic BLAS cmds across 1/2/3 drains
        // must yield identical per-command skip decisions (no lockstep batch starvation).
        let warmup = METAL_BLAS_REFIT_DEFAULT_WARMUP;
        let cadence = 2u32;
        let total_cmds = 6usize;
        for world_frame in [warmup, warmup + 1, warmup + 2, warmup + 7] {
            let one = metal_blas_refit_decisions_for_present_partition(
                cadence,
                world_frame,
                1,
                &[total_cmds],
            );
            let two = metal_blas_refit_decisions_for_present_partition(
                cadence,
                world_frame,
                2,
                &[3, 3],
            );
            let three = metal_blas_refit_decisions_for_present_partition(
                cadence,
                world_frame,
                3,
                &[2, 2, 2],
            );
            assert_eq!(one.len(), total_cmds);
            assert_eq!(one, two, "1 vs 2 drains must match at world_frame={world_frame}");
            assert_eq!(one, three, "1 vs 3 drains must match at world_frame={world_frame}");
            // Cadence-2 after warmup: even offset runs (false), odd skips (true).
            let expect_skip = (world_frame - warmup) % 2 != 0;
            assert!(
                one.iter().all(|&s| s == expect_skip),
                "all cmds in a present share one latched decision"
            );
        }
    }
}

#[cfg(test)]
mod cull_far_refit_tests {
    use super::{
        parse_hw_rt_cull_far_refits, should_skip_far_blas_refit_with, METAL_BLAS_REFIT_DEFAULT_WARMUP,
    };

    #[test]
    fn cull_far_parse_default_off() {
        assert!(!parse_hw_rt_cull_far_refits(None));
        assert!(!parse_hw_rt_cull_far_refits(Some("")));
        assert!(!parse_hw_rt_cull_far_refits(Some("0")));
        assert!(!parse_hw_rt_cull_far_refits(Some("2")));
        assert!(parse_hw_rt_cull_far_refits(Some("1")));
    }

    #[test]
    fn cull_far_skips_only_after_warmup_when_not_in_kept_tlas() {
        let warmup = METAL_BLAS_REFIT_DEFAULT_WARMUP;
        assert!(!should_skip_far_blas_refit_with(
            true, true, warmup - 1, warmup, true, true, false
        ));
        assert!(should_skip_far_blas_refit_with(
            true, true, warmup, warmup, true, true, false
        ));
        assert!(!should_skip_far_blas_refit_with(
            true, true, warmup, warmup, true, true, true
        ));
        assert!(!should_skip_far_blas_refit_with(
            true, true, warmup, warmup, false, true, false
        ));
        assert!(!should_skip_far_blas_refit_with(
            false, true, warmup, warmup, true, true, false
        ));
        assert!(!should_skip_far_blas_refit_with(
            true, false, warmup, warmup, true, true, false
        ));
        assert!(!should_skip_far_blas_refit_with(
            true, true, warmup, warmup, true, false, false
        ));
    }
}

#[cfg(test)]
mod near_field_filter_tests {
    use super::{
        aabb_dist_sq, blas_local_aabb, blas_local_aabb_cache, cache_blas_local_aabb,
        coordinate_wise_median, filter_near_field_indices, filter_near_field_indices_with_caps,
        fresh_small_tlas_anchor, instance_translation, near_field_reference_center,
        parse_hw_rt_anchor_small_tlas, parse_hw_rt_cull_far_refits, parse_hw_rt_dynamic_cap,
        parse_hw_rt_max_instances, parse_hw_rt_near_radius, parse_hw_rt_static_cap,
        transform_local_aabb, transformed_aabb_dist_sq, LocalAabb, SMALL_TLAS_ANCHOR_MAX_AGE,
    };
    use baremetal_metal::bvh_metal::LiveInstance;

    fn live(blas_va: u64, tx: f32, ty: f32, tz: f32) -> LiveInstance {
        LiveInstance {
            transform: [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, ty],
                [0.0, 0.0, 1.0, tz],
            ],
            instance_id: blas_va as u32,
            mask: 0xff,
            contribution: 0,
            flags: 0,
            blas_va,
        }
    }

    fn live_nan(blas_va: u64) -> LiveInstance {
        LiveInstance {
            transform: [
                [1.0, 0.0, 0.0, f32::NAN],
                [0.0, 1.0, 0.0, f32::INFINITY],
                [0.0, 0.0, 1.0, f32::NEG_INFINITY],
            ],
            instance_id: blas_va as u32,
            mask: 0xff,
            contribution: 0,
            flags: 0,
            blas_va,
        }
    }

    fn live_xform(blas_va: u64, transform: [[f32; 4]; 3]) -> LiveInstance {
        LiveInstance {
            transform,
            instance_id: blas_va as u32,
            mask: 0xff,
            contribution: 0,
            flags: 0,
            blas_va,
        }
    }

    fn reset_aabb_cache() {
        blas_local_aabb_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Degenerate local AABB at the origin → world distance equals translation distance.
    fn seed_point_aabbs(instances: &[LiveInstance]) {
        reset_aabb_cache();
        for inst in instances {
            cache_blas_local_aabb(inst.blas_va, Some(([0.0; 3], [0.0; 3])));
        }
    }

    fn set_aabb(blas_va: u64, bounds: LocalAabb) {
        cache_blas_local_aabb(blas_va, Some(bounds));
    }

    #[test]
    fn translation_is_column_three_of_row_major_3x4() {
        let m = [[1.0, 0.0, 0.0, 3.0], [0.0, 1.0, 0.0, 4.0], [0.0, 0.0, 1.0, 5.0]];
        assert_eq!(instance_translation(&m), Some([3.0, 4.0, 5.0]));
        assert!(instance_translation(&live_nan(1).transform).is_none());
    }

    #[test]
    fn parse_defaults_are_unlimited() {
        assert_eq!(parse_hw_rt_max_instances(None), 0);
        assert_eq!(parse_hw_rt_max_instances(Some("")), 0);
        assert_eq!(parse_hw_rt_max_instances(Some("0")), 0);
        assert_eq!(parse_hw_rt_max_instances(Some("256")), 256);
        assert_eq!(parse_hw_rt_near_radius(None), 0.0);
        assert_eq!(parse_hw_rt_near_radius(Some("0")), 0.0);
        assert_eq!(parse_hw_rt_near_radius(Some("32.5")), 32.5);
        assert_eq!(parse_hw_rt_near_radius(Some("-1")), 0.0);
        assert_eq!(parse_hw_rt_near_radius(Some("nan")), 0.0);
        assert!(!parse_hw_rt_cull_far_refits(None));
        assert!(parse_hw_rt_cull_far_refits(Some("1")));
        assert_eq!(parse_hw_rt_static_cap(None), None);
        assert_eq!(parse_hw_rt_static_cap(Some("")), None);
        assert_eq!(parse_hw_rt_static_cap(Some("0")), Some(0));
        assert_eq!(parse_hw_rt_static_cap(Some("32")), Some(32));
        assert_eq!(parse_hw_rt_static_cap(Some("64")), Some(64));
        assert_eq!(parse_hw_rt_static_cap(Some("128")), Some(128));
        assert_eq!(parse_hw_rt_static_cap(Some("nope")), None);
        assert!(parse_hw_rt_anchor_small_tlas(None));
        assert!(parse_hw_rt_anchor_small_tlas(Some("")));
        assert!(parse_hw_rt_anchor_small_tlas(Some("1")));
        assert!(!parse_hw_rt_anchor_small_tlas(Some("0")));
    }

    #[test]
    fn max_zero_and_radius_zero_leave_all_untouched() {
        let instances = [live(1, 0.0, 0.0, 0.0), live(2, 100.0, 0.0, 0.0), live(3, 200.0, 0.0, 0.0)];
        let is_dynamic = [true, false, false];
        let kept = filter_near_field_indices(&instances, &is_dynamic, 0, 0.0, None, None);
        assert_eq!(kept, vec![0, 1, 2]);
    }

    #[test]
    fn median_focus_resists_distant_outlier_vehicles() {
        // Dense cluster near origin + one far vehicle at x=10000. Mean ≈ 1111; median stays ~0.
        let mut instances = Vec::new();
        let mut is_dynamic = Vec::new();
        for i in 0..8 {
            instances.push(live(i + 1, i as f32 * 0.1, 0.0, 0.0));
            is_dynamic.push(true);
        }
        instances.push(live(99, 10_000.0, 0.0, 0.0));
        is_dynamic.push(true);
        let center = near_field_reference_center(&instances, &is_dynamic).unwrap();
        assert!(
            center[0].abs() < 1.0,
            "median x should stay near cluster, got {}",
            center[0]
        );
        let mean_x: f32 = instances
            .iter()
            .filter_map(|i| instance_translation(&i.transform).map(|t| t[0]))
            .sum::<f32>()
            / instances.len() as f32;
        assert!(mean_x > 1000.0, "sanity: arithmetic mean is outlier-pulled");
        let pts: Vec<[f32; 3]> = instances
            .iter()
            .filter_map(|i| instance_translation(&i.transform))
            .collect();
        let med = coordinate_wise_median(&pts).unwrap();
        assert!((med[0] - center[0]).abs() < 1e-5);
    }

    #[test]
    fn max_budget_keeps_closest_dynamic_and_static_to_median() {
        // Two dynamics at x=0 and x=10 → median x=5. Statics at 6, 8, 100.
        let instances = [
            live(10, 100.0, 0.0, 0.0), // static far
            live(1, 0.0, 0.0, 0.0),    // dynamic
            live(11, 6.0, 0.0, 0.0),   // static closest to median 5
            live(2, 10.0, 0.0, 0.0),   // dynamic
            live(12, 8.0, 0.0, 0.0),   // static next
        ];
        seed_point_aabbs(&instances);
        let is_dynamic = [false, true, false, true, false];
        let center = near_field_reference_center(&instances, &is_dynamic).unwrap();
        assert!((center[0] - 5.0).abs() < 1e-5);

        let kept = filter_near_field_indices(&instances, &is_dynamic, 4, 0.0, None, None);
        assert!(kept.len() <= 4);
        assert!(kept.contains(&1) && kept.contains(&3), "both nearby dynamics kept");
        assert!(kept.contains(&2), "closest static kept");
        assert!(!kept.contains(&0), "far static dropped by max budget");
    }

    #[test]
    fn max_ten_splits_fifty_dynamic_fifty_static_nearest_to_median() {
        let mut instances = Vec::with_capacity(100);
        let mut is_dynamic = Vec::with_capacity(100);
        // Dynamics: 0..49 at x = i (cluster + far tail). Statics: 50..99 at x = i.
        for i in 0..50u64 {
            instances.push(live(i + 1, i as f32, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..50u64 {
            instances.push(live(1000 + i, i as f32, 0.0, 0.0));
            is_dynamic.push(false);
        }
        seed_point_aabbs(&instances);
        let center = near_field_reference_center(&instances, &is_dynamic).unwrap();
        // Odd count 50 → median of sorted x is average of idx 24 and 25 → 24.5
        assert!((center[0] - 24.5).abs() < 1e-3);

        let kept = filter_near_field_indices(&instances, &is_dynamic, 10, 0.0, None, None);
        assert!(kept.len() <= 10);
        assert_eq!(kept.len(), 10);
        let dyn_kept: Vec<usize> = kept.iter().copied().filter(|&i| is_dynamic[i]).collect();
        let static_kept: Vec<usize> = kept.iter().copied().filter(|&i| !is_dynamic[i]).collect();
        assert_eq!(dyn_kept.len(), 7, "dynamic_cap = (10*3)/4 = 7");
        assert_eq!(static_kept.len(), 3, "remaining quarter for closest static");

        // Closest dynamics to 24.5 among 0..49: indices 24,25,23,26,22,27,21
        let mut expected_dyn = [24usize, 25, 23, 26, 22, 27, 21];
        expected_dyn.sort_unstable();
        let mut got_dyn = dyn_kept;
        got_dyn.sort_unstable();
        assert_eq!(got_dyn, expected_dyn.to_vec());

        // Closest statics: instance indices 50+24, 50+25, 50+23 = 74, 75, 73
        let mut expected_static = [74usize, 75, 73];
        expected_static.sort_unstable();
        let mut got_static = static_kept;
        got_static.sort_unstable();
        assert_eq!(got_static, expected_static.to_vec());
    }

    #[test]
    fn leftover_static_budget_flows_back_to_dynamic() {
        // max=10 → dynamic_cap=7; only 1 static → leftover 2 go to next-closest dynamics.
        let mut instances = Vec::new();
        let mut is_dynamic = Vec::new();
        for i in 0..20u64 {
            instances.push(live(i + 1, i as f32, 0.0, 0.0));
            is_dynamic.push(true);
        }
        instances.push(live(999, 0.0, 0.0, 0.0)); // static at origin
        is_dynamic.push(false);
        seed_point_aabbs(&instances);

        let kept = filter_near_field_indices(&instances, &is_dynamic, 10, 0.0, None, None);
        assert_eq!(kept.len(), 10);
        let dyn_kept = kept.iter().filter(|&&i| is_dynamic[i]).count();
        let static_kept = kept.iter().filter(|&&i| !is_dynamic[i]).count();
        assert_eq!(static_kept, 1);
        assert_eq!(dyn_kept, 9, "7 reserved + 2 leftover from unused static slots");
        assert!(kept.contains(&20), "the lone static must be kept");
    }

    #[test]
    fn world_space_static_near_origin_survives_radius_cull() {
        let focus = [1500.0, -800.0, 25.0];
        let instances = [
            live(1, 0.0, 0.0, 0.0),
            live(2, 2000.0, -800.0, 25.0),
            live(3, 1510.0, -800.0, 25.0),
            live(10, 1500.0, -800.0, 25.0),
        ];
        seed_point_aabbs(&instances);
        let is_dynamic = [false, false, false, true];
        let kept = filter_near_field_indices(
            &instances,
            &is_dynamic,
            0,
            40.0,
            None,
            Some(focus),
        );
        assert!(kept.contains(&0), "world-space static at [0,0,0] kept");
        assert!(!kept.contains(&1), "distant placed static culled");
        assert!(kept.contains(&2), "nearby placed static kept");
        assert!(kept.contains(&3), "dynamic at focus kept");
    }

    #[test]
    fn near_radius_filters_distant_dynamic_and_static_with_fallback() {
        // Three near dynamics pin the median at the origin so radius culls the far vehicle.
        let instances = [
            live(1, 0.0, 0.0, 0.0),     // dynamic near
            live(2, 1.0, 0.0, 0.0),     // dynamic near
            live(3, 2.0, 0.0, 0.0),     // dynamic near → median x=1
            live(4, 100.0, 0.0, 0.0),   // dynamic far
            live(10, 5.0, 0.0, 0.0),    // static within 10m of median
            live(11, 50.0, 0.0, 0.0),   // static far
            live(12, 9.0, 0.0, 0.0),    // static within 10m
        ];
        seed_point_aabbs(&instances);
        let is_dynamic = [true, true, true, true, false, false, false];
        let center = near_field_reference_center(&instances, &is_dynamic).unwrap();
        assert!(center[0].abs() < 2.0, "median stays near the cluster");
        let kept = filter_near_field_indices(&instances, &is_dynamic, 0, 10.0, None, None);
        assert!(kept.contains(&0) && kept.contains(&1) && kept.contains(&2));
        assert!(!kept.contains(&3), "far dynamic culled by radius");
        assert!(kept.contains(&4) && kept.contains(&6));
        assert!(!kept.contains(&5));

        // All dynamics outside radius → fall back to closest dynamics (never drop all).
        // Median of dynamics at 100/200 is 150; place static far from that median.
        let far_only = [
            live(1, 100.0, 0.0, 0.0),
            live(2, 200.0, 0.0, 0.0),
            live(10, 500.0, 0.0, 0.0),
        ];
        seed_point_aabbs(&far_only);
        let is_dynamic = [true, true, false];
        let kept = filter_near_field_indices(&far_only, &is_dynamic, 0, 10.0, None, None);
        assert!(kept.contains(&0) && kept.contains(&1), "dynamic fallback keeps closest dynamics");
        assert!(!kept.contains(&2), "far static stays culled");
    }

    #[test]
    fn non_finite_and_zero_dynamic_fallback_never_empty() {
        let instances = [live_nan(1), live_nan(2), live(3, 20.0, 0.0, 0.0)];
        seed_point_aabbs(&instances);
        let is_dynamic = [false, false, false];
        let kept = filter_near_field_indices(&instances, &is_dynamic, 1, 1.0, None, None);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0], 2, "only finite static survives radius+fallback");

        let all_nan = [live_nan(1), live_nan(2)];
        let is_dynamic = [false, false];
        let kept = filter_near_field_indices(&all_nan, &is_dynamic, 1, 5.0, None, None);
        assert_eq!(kept.len(), 1, "must not return empty on all-NaN input");
        assert!(kept[0] < all_nan.len());

        let kept = filter_near_field_indices(&all_nan, &is_dynamic, 0, 0.0, None, None);
        assert_eq!(kept, vec![0, 1]);
    }

    #[test]
    fn max_strictly_caps_even_when_dynamics_exceed_budget() {
        let instances = [
            live(1, 0.0, 0.0, 0.0),
            live(2, 1.0, 0.0, 0.0),
            live(3, 2.0, 0.0, 0.0),
            live(10, 0.5, 0.0, 0.0),
        ];
        seed_point_aabbs(&instances);
        let is_dynamic = [true, true, true, false];
        // Median of dynamics at 0/1/2 → 1.0
        let center = near_field_reference_center(&instances, &is_dynamic).unwrap();
        assert!((center[0] - 1.0).abs() < 1e-5);
        let kept = filter_near_field_indices(&instances, &is_dynamic, 2, 0.0, None, None);
        assert!(kept.len() <= 2);
        assert_eq!(kept.len(), 2);
        // dynamic_cap = max(1, (2*3)/4) = 1 → 1 closest dyn + 1 closest static
        let dyn_kept = kept.iter().filter(|&&i| is_dynamic[i]).count();
        let static_kept = kept.iter().filter(|&&i| !is_dynamic[i]).count();
        assert_eq!(dyn_kept, 1);
        assert_eq!(static_kept, 1);
        assert!(kept.contains(&3), "closest static at 0.5 kept");
        assert!(kept.contains(&1), "closest dynamic at x=1 (median) kept");
    }

    #[test]
    fn static_cap_zero_keeps_all_dynamic_drops_all_static() {
        let mut instances = Vec::with_capacity(150);
        let mut is_dynamic = Vec::with_capacity(150);
        for i in 0..50u64 {
            instances.push(live(i + 1, i as f32, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..100u64 {
            instances.push(live(1000 + i, i as f32, 0.0, 0.0));
            is_dynamic.push(false);
        }
        let kept = filter_near_field_indices(&instances, &is_dynamic, 0, 0.0, Some(0), None);
        assert_eq!(kept.len(), 50);
        assert!(kept.iter().all(|&i| is_dynamic[i]));
        let dyn_kept = kept.iter().filter(|&&i| is_dynamic[i]).count();
        let static_kept = kept.iter().filter(|&&i| !is_dynamic[i]).count();
        assert_eq!(dyn_kept, 50);
        assert_eq!(static_kept, 0);
    }

    #[test]
    fn static_cap_five_keeps_all_dynamic_and_closest_static_to_median() {
        let mut instances = Vec::with_capacity(150);
        let mut is_dynamic = Vec::with_capacity(150);
        for i in 0..50u64 {
            instances.push(live(i + 1, i as f32, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..100u64 {
            // Statics at x = i so closest to dynamic median 24.5 are indices 50+24.. 
            instances.push(live(1000 + i, i as f32, 0.0, 0.0));
            is_dynamic.push(false);
        }
        seed_point_aabbs(&instances);
        let center = near_field_reference_center(&instances, &is_dynamic).unwrap();
        assert!((center[0] - 24.5).abs() < 1e-3);

        let kept = filter_near_field_indices(&instances, &is_dynamic, 0, 0.0, Some(5), None);
        let dyn_kept: Vec<usize> = kept.iter().copied().filter(|&i| is_dynamic[i]).collect();
        let static_kept: Vec<usize> = kept.iter().copied().filter(|&i| !is_dynamic[i]).collect();
        assert_eq!(dyn_kept.len(), 50, "all dynamics kept");
        assert_eq!(static_kept.len(), 5);

        // Closest statics to median 24.5 among x=0..99: 24,25,23,26,22 → indices 74,75,73,76,72
        let mut expected_static = [74usize, 75, 73, 76, 72];
        expected_static.sort_unstable();
        let mut got_static = static_kept;
        got_static.sort_unstable();
        assert_eq!(got_static, expected_static.to_vec());
    }

    #[test]
    fn static_cap_none_with_unlimited_max_radius_keeps_all() {
        let mut instances = Vec::with_capacity(150);
        let mut is_dynamic = Vec::with_capacity(150);
        for i in 0..50u64 {
            instances.push(live(i + 1, i as f32, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..100u64 {
            instances.push(live(1000 + i, i as f32, 0.0, 0.0));
            is_dynamic.push(false);
        }
        let kept = filter_near_field_indices(&instances, &is_dynamic, 0, 0.0, None, None);
        assert_eq!(kept.len(), 150);
        assert_eq!(kept, (0..150).collect::<Vec<_>>());
    }

    #[test]
    fn player_anchor_keeps_hero_instances_over_city_median() {
        let mut instances = Vec::with_capacity(53);
        let mut is_dynamic = Vec::with_capacity(53);
        for i in 0..50u64 {
            instances.push(live(i + 1, 0.0, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..3u64 {
            instances.push(live(1000 + i, 1000.0, 0.0, 0.0));
            is_dynamic.push(true);
        }
        seed_point_aabbs(&instances);
        // Median of 53 dynamics ≈ 0 — without anchor, heroes at 1000 are dropped.
        let median_kept =
            filter_near_field_indices(&instances, &is_dynamic, 4, 0.0, None, None);
        assert!(
            !median_kept.contains(&50) && !median_kept.contains(&51) && !median_kept.contains(&52),
            "median focus must drop all three heroes"
        );

        let anchor = [1000.0, 0.0, 0.0];
        let kept =
            filter_near_field_indices(&instances, &is_dynamic, 4, 0.0, None, Some(anchor));
        assert!(kept.contains(&50) && kept.contains(&51) && kept.contains(&52));
        assert_eq!(kept.len(), 4);
    }

    #[test]
    fn stale_small_tlas_anchor_falls_back_to_median() {
        let anchor = ([1000.0, 0.0, 0.0], 0u64);
        assert_eq!(
            fresh_small_tlas_anchor(Some(anchor), SMALL_TLAS_ANCHOR_MAX_AGE, SMALL_TLAS_ANCHOR_MAX_AGE),
            Some([1000.0, 0.0, 0.0])
        );
        assert_eq!(
            fresh_small_tlas_anchor(
                Some(anchor),
                SMALL_TLAS_ANCHOR_MAX_AGE + 1,
                SMALL_TLAS_ANCHOR_MAX_AGE
            ),
            None
        );

        let mut instances = Vec::with_capacity(53);
        let mut is_dynamic = Vec::with_capacity(53);
        for i in 0..50u64 {
            instances.push(live(i + 1, 0.0, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..3u64 {
            instances.push(live(1000 + i, 1000.0, 0.0, 0.0));
            is_dynamic.push(true);
        }
        seed_point_aabbs(&instances);
        let focus = fresh_small_tlas_anchor(
            Some(([1000.0, 0.0, 0.0], 0)),
            9,
            SMALL_TLAS_ANCHOR_MAX_AGE,
        );
        assert!(focus.is_none());
        let kept = filter_near_field_indices(&instances, &is_dynamic, 4, 0.0, None, focus);
        // Median ≈ 0 → keep city cluster; heroes at 1000 dropped.
        assert!(!kept.contains(&50) && !kept.contains(&51) && !kept.contains(&52));
        assert!(kept.iter().all(|&i| i < 50));
    }

    #[test]
    fn player_anchor_static_cap_picks_walls_near_player() {
        let mut instances = Vec::with_capacity(70);
        let mut is_dynamic = Vec::with_capacity(70);
        // One hero dynamic at player anchor.
        instances.push(live(1, 1000.0, 0.0, 0.0));
        is_dynamic.push(true);
        // 50 distant statics at origin + 19 room walls near player anchor.
        for i in 0..50u64 {
            instances.push(live(100 + i, 0.0, 0.0, 0.0));
            is_dynamic.push(false);
        }
        for i in 0..19u64 {
            instances.push(live(200 + i, 1000.0 + i as f32 * 0.1, 0.0, 0.0));
            is_dynamic.push(false);
        }
        seed_point_aabbs(&instances);
        let kept = filter_near_field_indices(
            &instances,
            &is_dynamic,
            0,
            0.0,
            Some(8),
            Some([1000.0, 0.0, 0.0]),
        );
        assert!(kept.contains(&0), "hero dynamic kept");
        let static_kept: Vec<usize> = kept.iter().copied().filter(|&i| !is_dynamic[i]).collect();
        assert_eq!(static_kept.len(), 8);
        assert!(
            static_kept.iter().all(|&i| i >= 51),
            "static_cap with player anchor must pick room walls near player, got {static_kept:?}"
        );
    }

    #[test]
    fn parse_hw_rt_dynamic_cap_rules() {
        assert_eq!(parse_hw_rt_dynamic_cap(None), None);
        assert_eq!(parse_hw_rt_dynamic_cap(Some("")), None);
        assert_eq!(parse_hw_rt_dynamic_cap(Some("0")), None);
        assert_eq!(parse_hw_rt_dynamic_cap(Some("nope")), None);
        assert_eq!(parse_hw_rt_dynamic_cap(Some("128")), Some(128));
        assert_eq!(parse_hw_rt_dynamic_cap(Some("256")), Some(256));
    }

    #[test]
    fn static_cap_zero_with_dynamic_cap_keeps_closest_dynamics_to_player_anchor() {
        let mut instances = Vec::with_capacity(15);
        let mut is_dynamic = Vec::with_capacity(15);
        // 3 dynamics near player anchor + 7 distant dynamics.
        for i in 0..3u64 {
            instances.push(live(i + 1, 1000.0 + i as f32, 0.0, 0.0));
            is_dynamic.push(true);
        }
        for i in 0..7u64 {
            instances.push(live(10 + i, i as f32 * 10.0, 0.0, 0.0));
            is_dynamic.push(true);
        }
        // 5 static walls (must all be dropped by static_cap=0).
        for i in 0..5u64 {
            instances.push(live(100 + i, 1000.0 + i as f32 * 0.5, 0.0, 0.0));
            is_dynamic.push(false);
        }
        seed_point_aabbs(&instances);
        let kept = filter_near_field_indices_with_caps(
            &instances,
            &is_dynamic,
            0,
            0.0,
            Some(0),
            Some(3),
            Some([1000.0, 0.0, 0.0]),
        );
        assert_eq!(kept, vec![0, 1, 2]);
        assert!(kept.iter().all(|&i| is_dynamic[i]));
        assert_eq!(kept.iter().filter(|&&i| !is_dynamic[i]).count(), 0);
    }

    #[test]
    fn transformed_aabb_dist_sq_inside_is_zero() {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let d = transformed_aabb_dist_sq(
            [-10.0, -10.0, -10.0],
            [10.0, 10.0, 10.0],
            &identity,
            [1.0, 2.0, 3.0],
        );
        assert_eq!(d, 0.0);
        let (w_lo, w_hi) = transform_local_aabb([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0], &identity);
        assert_eq!(w_lo, [-1.0, -2.0, -3.0]);
        assert_eq!(w_hi, [1.0, 2.0, 3.0]);
        assert!((aabb_dist_sq([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]) - 4.0).abs() < 1e-5);
    }

    #[test]
    fn large_interior_room_survives_radius_despite_far_origin() {
        // Transform origin at x=200 (>80m from focus) but local AABB encloses the player.
        reset_aabb_cache();
        let focus = [0.0, 0.0, 0.0];
        let room = live(0xA11, 200.0, 0.0, 0.0);
        let prop = live(0xB0B, 200.0, 0.0, 0.0);
        set_aabb(0xA11, ([-220.0, -20.0, -10.0], [20.0, 20.0, 10.0]));
        set_aabb(0xB0B, ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]));

        let room_d = transformed_aabb_dist_sq(
            [-220.0, -20.0, -10.0],
            [20.0, 20.0, 10.0],
            &room.transform,
            focus,
        );
        assert_eq!(room_d, 0.0, "player inside room world AABB");

        let prop_d = transformed_aabb_dist_sq(
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            &prop.transform,
            focus,
        );
        assert!(
            (prop_d - 199.0_f32.powi(2)).abs() < 1e-2,
            "small prop AABB ends at x=199, dist_sq≈199² got {prop_d}"
        );

        let instances = [room, prop];
        let is_dynamic = [false, false];
        let kept = filter_near_field_indices(
            &instances,
            &is_dynamic,
            0,
            40.0,
            None,
            Some(focus),
        );
        assert!(kept.contains(&0), "enclosing room must survive near_radius=40");
        assert!(!kept.contains(&1), "distant small prop must be culled");
    }

    #[test]
    fn rotated_building_corner_within_radius_survives() {
        // R_y(90°)+T(25,0,0): local [0..80,-10..10,-30..10] → world x∈[-5,35], corner <30m.
        reset_aabb_cache();
        let transform = [
            [0.0, 0.0, 1.0, 25.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ];
        let local_lo = [0.0, -10.0, -30.0];
        let local_hi = [80.0, 10.0, 10.0];
        let (w_lo, w_hi) = transform_local_aabb(local_lo, local_hi, &transform);
        let focus = [0.0, 0.0, 0.0];
        let dist = aabb_dist_sq(w_lo, w_hi, focus);
        assert!(
            dist.sqrt() < 30.0,
            "rotated corner should reach within 30m, dist={} w_lo={w_lo:?} w_hi={w_hi:?}",
            dist.sqrt()
        );
        // Translation alone is >20m; AABB corner is closer so radius 20 still keeps it.
        assert!(instance_translation(&transform).unwrap()[0] > 20.0);

        let building = live_xform(0xC0DE, transform);
        set_aabb(0xC0DE, (local_lo, local_hi));
        let far = live(0xFA11, 500.0, 0.0, 0.0);
        set_aabb(0xFA11, ([-1.0; 3], [1.0; 3]));
        let instances = [building, far];
        let is_dynamic = [false, false];
        let kept = filter_near_field_indices(
            &instances,
            &is_dynamic,
            0,
            20.0,
            None,
            Some(focus),
        );
        assert!(kept.contains(&0), "rotated building AABB within 20m must survive");
        assert!(!kept.contains(&1), "500m prop culled");
    }

    #[test]
    fn distant_small_prop_culled_at_near_radius_40() {
        reset_aabb_cache();
        let prop = live(0xD15, 200.0, 0.0, 0.0);
        set_aabb(0xD15, ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]));
        let d = transformed_aabb_dist_sq(
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            &prop.transform,
            [0.0, 0.0, 0.0],
        );
        assert!((d - 199.0_f32.powi(2)).abs() < 1e-2);

        let hero = live(1, 0.0, 0.0, 0.0);
        set_aabb(1, ([-0.5; 3], [0.5; 3]));
        let instances = [hero, prop];
        let is_dynamic = [true, false];
        let kept = filter_near_field_indices(
            &instances,
            &is_dynamic,
            0,
            40.0,
            None,
            Some([0.0, 0.0, 0.0]),
        );
        assert!(kept.contains(&0));
        assert!(!kept.contains(&1), "prop at ~199m must be culled at radius 40");
    }

    #[test]
    fn missing_blas_bounds_fail_closed_kept() {
        reset_aabb_cache();
        // No AABB cached for either BLAS → dist_sq=0 → both survive radius cull.
        let far_unknown = live(0xBAD, 500.0, 0.0, 0.0);
        let near = live(1, 0.0, 0.0, 0.0);
        assert!(blas_local_aabb(0xBAD).is_none());
        assert!(blas_local_aabb(1).is_none());
        let instances = [far_unknown, near];
        let is_dynamic = [false, true];
        let kept = filter_near_field_indices(
            &instances,
            &is_dynamic,
            0,
            40.0,
            None,
            Some([0.0, 0.0, 0.0]),
        );
        assert!(
            kept.contains(&0),
            "unknown/None bounds must NEVER be radius-culled"
        );
        assert!(kept.contains(&1));
    }

    #[test]
    fn enclosing_room_sorts_first_under_static_cap() {
        reset_aabb_cache();
        let focus = [0.0, 0.0, 0.0];
        // Room origin far but AABB encloses focus → dist_sq=0.
        let room = live(0xA11, 200.0, 0.0, 0.0);
        set_aabb(0xA11, ([-220.0, -20.0, -10.0], [20.0, 20.0, 10.0]));
        // Closer origin but still outside radius box — point AABB at origin.
        let mut instances = vec![room];
        let mut is_dynamic = vec![false];
        for i in 0..10u64 {
            instances.push(live(100 + i, 30.0 + i as f32, 0.0, 0.0));
            set_aabb(100 + i, ([0.0; 3], [0.0; 3]));
            is_dynamic.push(false);
        }
        instances.push(live(1, 0.0, 0.0, 0.0));
        set_aabb(1, ([0.0; 3], [0.0; 3]));
        is_dynamic.push(true);

        let kept = filter_near_field_indices_with_caps(
            &instances,
            &is_dynamic,
            0,
            0.0,
            Some(3),
            None,
            Some(focus),
        );
        assert!(kept.contains(&0), "room with dist_sq=0 must be among closest statics");
        let static_kept: Vec<usize> = kept.iter().copied().filter(|&i| !is_dynamic[i]).collect();
        assert_eq!(static_kept.len(), 3);
        assert!(
            static_kept.contains(&0),
            "enclosing room (dist_sq=0) must win under static_cap"
        );
    }
}

#[cfg(test)]
mod released_pool_as_tests {
    use super::{
        released_pool_va_ranges_from_maps, take_released_pool_as_invalidate_calls,
        take_released_pool_as_invalidate_ranges, unmapped_parts_of_changed,
    };
    use crate::native::addr::Mapping;
    use crate::native::host::{DescriptorBackend, NativeHost};
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use std::sync::Arc;

    fn map(at: u64, len: u64, pool: usize) -> Mapping {
        Mapping {
            at,
            len,
            pool,
            base: 0,
            pool_len: len,
            offset: 0,
        }
    }

    #[test]
    fn released_pool_va_ranges_match_cached_maps_exactly() {
        let maps = [
            map(0x1000, 0x100, 1),
            map(0x2000, 0x200, 2),
            map(0x3000, 0x100, 1),
        ];
        let ranges = released_pool_va_ranges_from_maps(&[1], &maps).expect("resolvable");
        assert_eq!(ranges, vec![(0x1000, 0x1100), (0x3000, 0x3100)]);
    }

    #[test]
    fn released_pool_va_ranges_unresolvable_fail_closed() {
        let maps = [map(0x1000, 0x100, 1)];
        assert!(
            released_pool_va_ranges_from_maps(&[99], &maps).is_none(),
            "unknown pool must fail closed"
        );
        assert!(
            released_pool_va_ranges_from_maps(&[1], &[]).is_none(),
            "empty maps must fail closed"
        );
    }

    #[test]
    fn released_pool_adjacent_maps_coalesce() {
        let maps = [map(0x1000, 0x100, 7), map(0x1100, 0x100, 7)];
        let ranges = released_pool_va_ranges_from_maps(&[7], &maps).expect("resolvable");
        assert_eq!(ranges, vec![(0x1000, 0x1200)]);
    }

    #[test]
    fn unmapped_parts_drops_still_mapped_changed_ranges() {
        assert!(
            unmapped_parts_of_changed(&[(0x1000, 0x2000)], [(0x1000, 0x1000)]).is_none(),
            "fully remapped-but-still-mapped must fail closed"
        );
        assert_eq!(
            unmapped_parts_of_changed(&[(0x1000, 0x2000)], []),
            Some(vec![(0x1000, 0x2000)]),
            "gone mapping must remain"
        );
        assert_eq!(
            unmapped_parts_of_changed(&[(0x1000, 0x3000)], [(0x1800, 0x800)]),
            Some(vec![(0x1000, 0x1800), (0x2000, 0x3000)]),
            "partial still-mapped hole must keep only unmapped ends"
        );
    }

    #[test]
    fn descriptor_backend_default_release_hw_rt_as_for_ranges_is_noop() {
        let b = crate::native::host::mirror_tests::Recording::default();
        let _ = take_released_pool_as_invalidate_calls();
        b.release_hw_rt_as_for_ranges(&[(0x1000, 0x2000)]);
        assert_eq!(
            take_released_pool_as_invalidate_calls(),
            0,
            "non-Metal DescriptorBackend must no-op release_hw_rt_as_for_ranges"
        );
    }

    #[test]
    fn released_pool_forget_invokes_as_invalidate_when_ranges_resolve() {
        let Some(metal) =
            baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new())
        else {
            return;
        };
        let memory = Arc::new(PoolTable::default());
        let host = NativeHost::with_memory(metal, memory.clone());
        let pool = PoolInfo {
            id: 42,
            base: 0x40_0000,
            len: 0x2000,
            memory_entry: None,
        };
        memory.pool_created(&pool);
        memory.mapped(0x40_0000, 0x2000, &pool, 0);
        let _ = host.mapping_list();
        let _ = take_released_pool_as_invalidate_calls();

        memory.pool_released(&pool);
        let gone = host.released_pools();
        assert_eq!(gone, vec![42]);
        assert_eq!(
            take_released_pool_as_invalidate_calls(),
            1,
            "forget_released must invalidate AS for a resolvable released pool"
        );
    }

    #[test]
    fn released_pool_forget_fails_closed_without_cached_maps() {
        let Some(metal) =
            baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new())
        else {
            return;
        };
        let memory = Arc::new(PoolTable::default());
        let host = NativeHost::with_memory(metal, memory.clone());
        // Release without ever caching maps and with a generation that leaves no change log.
        let pool = PoolInfo {
            id: 7,
            base: 0x50_0000,
            len: 0x1000,
            memory_entry: None,
        };
        memory.pool_created(&pool);
        // No mapped() → pool_released notes no VA ranges; maps cache stays empty.
        let _ = take_released_pool_as_invalidate_calls();
        memory.pool_released(&pool);
        let _ = host.released_pools();
        assert_eq!(
            take_released_pool_as_invalidate_calls(),
            0,
            "unresolvable pool VA range must fail closed"
        );
    }

    #[test]
    fn released_pool_forget_fallback_releases_unmapped_changed_range() {
        let Some(metal) =
            baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new())
        else {
            return;
        };
        let memory = Arc::new(PoolTable::default());
        let host = NativeHost::with_memory(metal, memory.clone());
        // Sync release_generation so changed_since(prev) covers the map+release below.
        let _ = host.released_pools();
        let pool = PoolInfo {
            id: 55,
            base: 0x60_0000,
            len: 0x2000,
            memory_entry: None,
        };
        memory.pool_created(&pool);
        memory.mapped(0x60_0000, 0x2000, &pool, 0);
        // No mapping_list: cached maps stay empty → changed_since fallback.
        let _ = take_released_pool_as_invalidate_calls();
        memory.pool_released(&pool);
        let gone = host.released_pools();
        assert_eq!(gone, vec![55]);
        assert_eq!(
            take_released_pool_as_invalidate_ranges(),
            vec![(0x60_0000, 0x60_2000)],
            "fallback must release the unmapped VA"
        );
        assert_eq!(
            take_released_pool_as_invalidate_calls(),
            1,
            "fallback must release AS when the mapping is gone"
        );
    }

    #[test]
    fn released_pool_forget_fallback_skips_still_mapped_changed_va() {
        let Some(metal) =
            baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new())
        else {
            return;
        };
        let memory = Arc::new(PoolTable::default());
        let host = NativeHost::with_memory(metal, memory.clone());
        let _ = host.released_pools();
        let keep = PoolInfo {
            id: 8,
            base: 0x70_0000,
            len: 0x1000,
            memory_entry: None,
        };
        let gone_pool = PoolInfo {
            id: 9,
            base: 0x71_0000,
            len: 0x1000,
            memory_entry: None,
        };
        memory.pool_created(&keep);
        memory.mapped(0x70_0000, 0x1000, &keep, 0);
        // Remap same VA: change log entry, mapping still present.
        memory.mapped(0x70_0000, 0x1000, &keep, 0);
        memory.pool_created(&gone_pool);
        // Never-mapped release: enters forget AS path with empty resolvable ranges from maps.
        let _ = take_released_pool_as_invalidate_calls();
        memory.pool_released(&gone_pool);
        let gone = host.released_pools();
        assert_eq!(gone, vec![9]);
        assert_eq!(
            take_released_pool_as_invalidate_calls(),
            0,
            "remapped-but-still-mapped VA must not trigger AS release"
        );
    }
}

#[cfg(test)]
mod fail_closed_order_build_tests {
    use super::{apply_build_outcome, order_failure_dest_vas};
    use crate::native::hw_rt::{HwRtBlasBuild, HwRtCommand, HwRtTlasBuild};
    use std::collections::HashSet;

    fn empty_blas(dest_va: u64) -> HwRtCommand {
        HwRtCommand::Blas(HwRtBlasBuild {
            dest_va,
            source_va: 0,
            scratch_va: 0,
            flags: 0,
            geometries: Vec::new(),
            postbuild: Vec::new(),
            rehydrate: false,
        })
    }

    fn empty_tlas(dest_va: u64) -> HwRtCommand {
        HwRtCommand::Tlas(HwRtTlasBuild {
            dest_va,
            source_va: 0,
            scratch_va: 0,
            flags: 0,
            instances: Vec::new(),
            instance_descs_va: 0,
            instance_count: 0,
            instance_layout: 0,
            postbuild: Vec::new(),
            rehydrate: false,
        })
    }

    #[test]
    fn order_failure_lists_every_batch_dest_for_invalidation() {
        let cmds = [
            empty_blas(0xA),
            empty_tlas(0xB),
            HwRtCommand::Copy {
                dst: 0xC,
                src: 0xD,
                mode: 0,
            },
        ];
        assert_eq!(order_failure_dest_vas(&cmds), vec![0xA, 0xB, 0xC]);
    }

    #[test]
    fn failed_build_invalidates_prior_published_geometry() {
        let mut published = HashSet::from([0x111u64, 0x222]);
        assert!(
            !apply_build_outcome(&mut published, 0x111, true),
            "success must not report invalidate"
        );
        assert!(published.contains(&0x111));
        assert!(
            apply_build_outcome(&mut published, 0x111, false),
            "failure must invalidate"
        );
        assert!(
            !published.contains(&0x111),
            "stale geometry must not remain published after failed rebuild"
        );
        assert!(published.contains(&0x222));
    }

    #[test]
    fn failed_event_or_signal_blocks_reuse_of_batch_dests() {
        // Order failure → every dest dropped from the published set (fail-closed).
        let mut published = HashSet::from([0xAAu64, 0xBBu64, 0xCCu64]);
        let cmds = [empty_blas(0xAA), empty_tlas(0xBB)];
        for va in order_failure_dest_vas(&cmds) {
            assert!(apply_build_outcome(&mut published, va, false));
        }
        assert!(!published.contains(&0xAA));
        assert!(
            !published.contains(&0xBB)
        );
        assert!(
            published.contains(&0xCC),
            "unrelated VA must stay live"
        );
    }

    #[test]
    fn content_hash_blas_matches_across_perform_update_flag_and_tracks_changes() {
        use super::content_hash_blas;
        use crate::native::hw_rt::{build_flags, HwRtGeometry};

        let geom = HwRtGeometry {
            vertex_va: 0x1000,
            vertex_stride: 12,
            vertex_count: 64,
            vertex_format: 6,
            index_va: 0x2000,
            index_count: 96,
            index_format: 57,
            transform_va: 0x3000,
            flags: 1,
        };
        let initial = HwRtBlasBuild {
            dest_va: 0xDEAD_BEEF,
            source_va: 0,
            scratch_va: 0,
            flags: build_flags::ALLOW_UPDATE,
            geometries: vec![geom.clone()],
            postbuild: Vec::new(),
            rehydrate: false,
        };
        let mut update = initial.clone();
        update.flags = build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE;
        assert_eq!(
            content_hash_blas(&initial),
            content_hash_blas(&update),
            "initial ALLOW_UPDATE and PERFORM_UPDATE must share content_hash"
        );

        let mut changed_flags = update.clone();
        changed_flags.flags |= 0x4; // PREFER_FAST_TRACE
        assert_ne!(
            content_hash_blas(&update),
            content_hash_blas(&changed_flags),
            "non-update build flag changes must alter content_hash"
        );

        let mut changed_xform = update.clone();
        changed_xform.geometries[0].transform_va = 0x3030;
        assert_ne!(
            content_hash_blas(&update),
            content_hash_blas(&changed_xform),
            "transform_va changes must alter content_hash"
        );
    }
}

#[cfg(test)]
mod opacity_tier_tests {
    use super::{
        apply_opacity_tiers, mark_instance_force_opaque, parse_hw_rt_far_opaque_radius,
        parse_hw_rt_static_opaque, INSTANCE_FLAG_FORCE_NON_OPAQUE, INSTANCE_FLAG_FORCE_OPAQUE,
    };
    use baremetal_metal::bvh_metal::LiveInstance;

    fn live_flags(blas_va: u64, tx: f32, flags: u8) -> LiveInstance {
        LiveInstance {
            transform: [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: blas_va as u32,
            mask: 0xff,
            contribution: 0,
            flags,
            blas_va,
        }
    }

    #[test]
    fn parse_far_opaque_and_static_default_off() {
        assert_eq!(parse_hw_rt_far_opaque_radius(None), 0.0);
        assert_eq!(parse_hw_rt_far_opaque_radius(Some("")), 0.0);
        assert_eq!(parse_hw_rt_far_opaque_radius(Some("0")), 0.0);
        assert_eq!(parse_hw_rt_far_opaque_radius(Some("-5")), 0.0);
        assert_eq!(parse_hw_rt_far_opaque_radius(Some("20")), 20.0);
        assert_eq!(parse_hw_rt_far_opaque_radius(Some("15.5")), 15.5);
        assert!(!parse_hw_rt_static_opaque(None));
        assert!(!parse_hw_rt_static_opaque(Some("")));
        assert!(!parse_hw_rt_static_opaque(Some("0")));
        assert!(parse_hw_rt_static_opaque(Some("1")));
    }

    #[test]
    fn mark_force_opaque_clears_non_opaque() {
        assert_eq!(mark_instance_force_opaque(0), INSTANCE_FLAG_FORCE_OPAQUE);
        assert_eq!(
            mark_instance_force_opaque(INSTANCE_FLAG_FORCE_NON_OPAQUE),
            INSTANCE_FLAG_FORCE_OPAQUE
        );
        assert_eq!(
            mark_instance_force_opaque(INSTANCE_FLAG_FORCE_OPAQUE | INSTANCE_FLAG_FORCE_NON_OPAQUE),
            INSTANCE_FLAG_FORCE_OPAQUE
        );
        // Preserve unrelated low bits (cull disable / triangle winding).
        assert_eq!(mark_instance_force_opaque(0x3 | INSTANCE_FLAG_FORCE_NON_OPAQUE), 0x3 | INSTANCE_FLAG_FORCE_OPAQUE);
    }

    #[test]
    fn radius_zero_and_static_off_are_exact_noop() {
        let mut instances = [
            live_flags(1, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE),
            live_flags(2, 100.0, 0),
            live_flags(3, 200.0, INSTANCE_FLAG_FORCE_OPAQUE | INSTANCE_FLAG_FORCE_NON_OPAQUE),
        ];
        let before: Vec<u8> = instances.iter().map(|i| i.flags).collect();
        let is_dynamic = [true, false, true];
        apply_opacity_tiers(&mut instances, &is_dynamic, 0.0, false, Some([0.0; 3]));
        assert_eq!(
            instances.iter().map(|i| i.flags).collect::<Vec<_>>(),
            before
        );
        apply_opacity_tiers(&mut instances, &is_dynamic, 0.0, false, None);
        assert_eq!(
            instances.iter().map(|i| i.flags).collect::<Vec<_>>(),
            before
        );
    }

    #[test]
    fn near_instances_keep_exact_original_flags_including_non_opaque() {
        let mut instances = [
            live_flags(1, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // near dynamic (beard)
            live_flags(2, 10.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // near dynamic
            live_flags(3, 19.9, 0x3 | INSTANCE_FLAG_FORCE_NON_OPAQUE), // just inside R=20
            live_flags(4, 50.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // far dynamic foliage
            live_flags(5, 5.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // near static (untouched by far alone)
        ];
        let orig_near = [
            instances[0].flags,
            instances[1].flags,
            instances[2].flags,
            instances[4].flags,
        ];
        let is_dynamic = [true, true, true, true, false];
        apply_opacity_tiers(
            &mut instances,
            &is_dynamic,
            20.0,
            false,
            Some([0.0, 0.0, 0.0]),
        );
        assert_eq!(instances[0].flags, orig_near[0]);
        assert_eq!(instances[1].flags, orig_near[1]);
        assert_eq!(instances[2].flags, orig_near[2]);
        assert_eq!(instances[4].flags, orig_near[3]);
        assert_eq!(instances[3].flags, INSTANCE_FLAG_FORCE_OPAQUE);
    }

    #[test]
    fn far_instances_become_opaque_when_anchored() {
        let mut instances = [
            live_flags(1, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE),
            live_flags(2, 100.0, INSTANCE_FLAG_FORCE_NON_OPAQUE),
            live_flags(3, 100.0, 0),
        ];
        let is_dynamic = [true, true, false];
        apply_opacity_tiers(
            &mut instances,
            &is_dynamic,
            15.0,
            false,
            Some([0.0, 0.0, 0.0]),
        );
        assert_eq!(instances[0].flags, INSTANCE_FLAG_FORCE_NON_OPAQUE);
        assert_eq!(instances[1].flags, INSTANCE_FLAG_FORCE_OPAQUE);
        assert_eq!(instances[2].flags, INSTANCE_FLAG_FORCE_OPAQUE);
    }

    #[test]
    fn unanchored_far_radius_does_not_flip_flags() {
        let mut instances = [
            live_flags(1, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE),
            live_flags(2, 500.0, INSTANCE_FLAG_FORCE_NON_OPAQUE),
            live_flags(3, 500.0, 0),
        ];
        let before: Vec<u8> = instances.iter().map(|i| i.flags).collect();
        let is_dynamic = [true, true, false];
        apply_opacity_tiers(&mut instances, &is_dynamic, 20.0, false, None);
        assert_eq!(
            instances.iter().map(|i| i.flags).collect::<Vec<_>>(),
            before,
            "no anchor => far rule must be conservative no-op"
        );
    }

    #[test]
    fn static_opaque_marks_only_statics_leaves_dynamics() {
        let mut instances = [
            live_flags(1, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // dynamic near
            live_flags(2, 100.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // dynamic far foliage
            live_flags(3, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // static near wall
            live_flags(4, 200.0, 0), // static far
        ];
        let is_dynamic = [true, true, false, false];
        apply_opacity_tiers(&mut instances, &is_dynamic, 0.0, true, None);
        assert_eq!(instances[0].flags, INSTANCE_FLAG_FORCE_NON_OPAQUE);
        assert_eq!(instances[1].flags, INSTANCE_FLAG_FORCE_NON_OPAQUE);
        assert_eq!(instances[2].flags, INSTANCE_FLAG_FORCE_OPAQUE);
        assert_eq!(instances[3].flags, INSTANCE_FLAG_FORCE_OPAQUE);
    }

    #[test]
    fn combine_static_opaque_and_far_radius() {
        let mut instances = [
            live_flags(1, 0.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // near dynamic character
            live_flags(2, 80.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // far dynamic foliage
            live_flags(3, 5.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // near static (static rule)
            live_flags(4, 80.0, INSTANCE_FLAG_FORCE_NON_OPAQUE), // far static (both rules)
        ];
        let is_dynamic = [true, true, false, false];
        apply_opacity_tiers(
            &mut instances,
            &is_dynamic,
            20.0,
            true,
            Some([0.0, 0.0, 0.0]),
        );
        assert_eq!(instances[0].flags, INSTANCE_FLAG_FORCE_NON_OPAQUE, "near dynamic untouched");
        assert_eq!(instances[1].flags, INSTANCE_FLAG_FORCE_OPAQUE, "far dynamic via radius");
        assert_eq!(instances[2].flags, INSTANCE_FLAG_FORCE_OPAQUE, "near static via STATIC_OPAQUE");
        assert_eq!(instances[3].flags, INSTANCE_FLAG_FORCE_OPAQUE, "far static via either rule");
    }

    #[test]
    fn non_finite_translation_stays_untouched_under_far_rule() {
        let mut instances = [LiveInstance {
            transform: [
                [1.0, 0.0, 0.0, f32::NAN],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id: 1,
            mask: 0xff,
            contribution: 0,
            flags: INSTANCE_FLAG_FORCE_NON_OPAQUE,
            blas_va: 1,
        }];
        let is_dynamic = [true];
        apply_opacity_tiers(
            &mut instances,
            &is_dynamic,
            10.0,
            false,
            Some([0.0, 0.0, 0.0]),
        );
        assert_eq!(instances[0].flags, INSTANCE_FLAG_FORCE_NON_OPAQUE);
    }
}
