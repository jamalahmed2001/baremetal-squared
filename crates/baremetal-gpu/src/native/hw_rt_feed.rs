//! Drain Stage-4 BVH build requests into `BvhMetalCache` (PoolTable → MTLBuffer).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

fn diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_HW_RT_DIAG").ok().as_deref() == Some("1"))
}
static FEED_FLAGS_DIAG: AtomicBool = AtomicBool::new(false);

const MAX_TYPED_IDX_CACHE: usize = 4096;

/// Default feed frames at full rate before `BAREMETAL_METAL_BLAS_REFIT_CADENCE` may skip.
pub(crate) const METAL_BLAS_REFIT_DEFAULT_WARMUP: u64 = 160;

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
    let mut commands = Vec::new();
    for &id in batch_ids {
        commands.extend(hw_rt::take_batch(id));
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
        } else {
            host.backend.hw_rt_order_after_queue(q);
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
                let _ = feed_blas(host, &b);
            }
            HwRtCommand::Tlas(t) => {
                if let Ok(n) = feed_tlas(host, &t) {
                    drained_instances = drained_instances.saturating_add(n);
                }
            }
            HwRtCommand::Copy { dst, src, .. } => {
                host.backend.hw_rt_copy_as(dst, src);
                publish_vrt1_copy(host, dst, src);
            }
        }
    }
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
        "hw_rt: feed frame={frame} blas_live={blas_live} tlas_live={tlas_live} tlas_instances={tlas_instances} tlas_max_instances={tlas_max_instances} blas_aliases={blas_aliases} missed_blas={missed} blas_deduped={blas_deduped} blas_refitted={blas_refitted} blas_refit_skipped={blas_refit_skipped} allow_update={allow_update} perform_update={perform_update} vrt1_skipped_bounds={vrt1_skipped_bounds} vrt1_copies={vrt1_copies} decode_q16={decode_q16} decode_m53={decode_m53} decode_err={decode_err} postbuild={postbuild} transform_geoms={transform_geoms} empty_geoms={empty_geoms} q16_typed_idx={q16_typed_idx} past_vtx={past_vtx} tlas_trunc={tlas_trunc} blas_trunc={blas_trunc} flip_non_m53={flip_non_m53} rehyd_empty={rehyd_empty} rehyd_geoms={rehyd_geoms}"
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
    let mut h = b.dest_va ^ u64::from(b.flags);
    for g in &b.geometries {
        h ^= g
            .vertex_va
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ g.index_va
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
            let flags: Vec<u8> = build
                .geometries
                .iter()
                .map(|g| (g.flags & 0xff) as u8)
                .collect();
            publish_vrt1_blas(host, build.dest_va, &flags);
        }
        write_postbuild(host, &build.postbuild, false, build.geometries.len() as u32);
        return Ok(());
    }
    // Opt-in: skip existing PERFORM_UPDATE refits on cadence; brand-new BLASes always build.
    let cadence = metal_blas_refit_cadence();
    if cadence >= 2 {
        let existing = host.backend.hw_rt_has_blas(build.dest_va);
        let is_existing_dynamic = existing && is_update;
        let frame = FEED_FRAMES.load(Ordering::Relaxed);
        if should_skip_metal_blas_refit_with(
            cadence,
            frame,
            METAL_BLAS_REFIT_DEFAULT_WARMUP,
            is_existing_dynamic,
        ) {
            note_skipped_metal_blas_refit(cadence, frame);
            if hw_rt::vrt1_mode() {
                let flags: Vec<u8> = build
                    .geometries
                    .iter()
                    .map(|g| (g.flags & 0xff) as u8)
                    .collect();
                publish_vrt1_blas(host, build.dest_va, &flags);
            }
            write_postbuild(host, &build.postbuild, false, build.geometries.len() as u32);
            return Ok(());
        }
    }
    let mut resolved = Vec::with_capacity(build.geometries.len());
    let mut non_empty = 0usize;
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
    FEED_BLAS_EPOCH.fetch_add(1, Ordering::Relaxed);
    if hw_rt::vrt1_mode() {
        let flags: Vec<u8> = build
            .geometries
            .iter()
            .map(|g| (g.flags & 0xff) as u8)
            .collect();
        publish_vrt1_blas(host, build.dest_va, &flags);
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
    let mut missed = 0u64;
    let mut present = 0u64;
    // Keep 1:1 ordinal alignment with `publish_vrt1_tlas(&resolved)`; `build_live_tlas`
    // emits masked-out dummy descriptors for any unresolved BLAS.
    let mut live = Vec::with_capacity(resolved.len());
    for i in &resolved {
        if host.backend.hw_rt_has_blas(i.blas_va) {
            present += 1;
        } else {
            missed += 1;
        }
        live.push(live_instance(i));
    }
    if missed > 0 {
        FEED_MISSED_BLAS.fetch_add(missed, Ordering::Relaxed);
    }
    if present == 0 {
        return Err(());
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
    Ok(present)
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
        parse_metal_blas_refit_cadence, should_skip_metal_blas_refit_with,
        METAL_BLAS_REFIT_DEFAULT_WARMUP,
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
}
