//! Drain Stage-4 BVH build requests into `BvhMetalCache` (PoolTable → MTLBuffer).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::hw_rt::{
    self, HwRtBlasBuild, HwRtCommand, HwRtGeometry, HwRtInstance, HwRtPostbuild, HwRtTlasBuild,
    geometry_supported, index_stride, metal_vertex_format, postbuild_info, resolve_tlas_instances,
};
use super::hw_rt_decode::{self, DecodePlan};
use super::title::Title;
use baremetal_metal::bvh_metal::{HwRtMetalBuffer, LiveInstance, LiveTriangleGeom};
use baremetal_metal::metal::{Buffer, Metal};

type MetalTitle = Title<Metal>;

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
static FEED_FLAGS_DIAG: AtomicBool = AtomicBool::new(false);

const MAX_TYPED_IDX_CACHE: usize = 4096;

/// Cached `max_idx + 1` for typed U16/U32 index buffers so `vf6_scan` never culls
/// valid Xbox triangles whose index reaches past the pool-bucket `VertexCount`.
fn typed_index_used(title: &MetalTitle, g: &HwRtGeometry) -> Option<u32> {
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
    let bytes = read_title(title, g.index_va, index_len(g) as usize)?;
    let used = hw_rt_decode::index_max(&bytes, u64::from(stride))?.checked_add(1)?;
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_TYPED_IDX_CACHE {
        guard.clear();
    }
    guard.insert(key, used);
    Some(used)
}

/// Copy a VRT1 BLAS image from `src` to `dst` (or publish a fresh VRT1 BLAS stub at `dst`).
fn publish_vrt1_copy(title: &MetalTitle, dst: u64, src: u64) {
    if !hw_rt::vrt1_mode() {
        return;
    }
    let Some((dst_ptr, dst_avail)) = resolve_vrt1_dest(title, dst) else {
        FEED_VRT1_SKIPPED_BOUNDS.fetch_add(1, Ordering::Relaxed);
        return;
    };
    if let Some((src_ptr, src_avail)) = resolve_vrt1_dest(title, src) {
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

/// Apply pending Xbox BVH builds to the Metal AS cache. No-op when HW RT is off.
pub(crate) fn drain(title: &mut MetalTitle) {
    if !hw_rt::enabled() {
        return;
    }
    let pending = hw_rt::take_pending();
    if pending.is_empty() {
        maybe_log_feed(title, 0);
        return;
    }
    let mut drained_instances = 0u64;
    for cmd in pending {
        match cmd {
            HwRtCommand::Blas(b) => {
                let _ = feed_blas(title, &b);
            }
            HwRtCommand::Tlas(t) => {
                if let Ok(n) = feed_tlas(title, &t) {
                    drained_instances = drained_instances.saturating_add(n);
                }
            }
            HwRtCommand::Copy { dst, src, .. } => {
                title.host.backend.hw_rt_copy_as(dst, src);
                publish_vrt1_copy(title, dst, src);
            }
        }
    }
    FEED_TLAS_INSTANCES.fetch_add(drained_instances, Ordering::Relaxed);
    maybe_log_feed(title, drained_instances);
}

fn maybe_log_feed(title: &MetalTitle, _drained_instances: u64) {
    let frame = FEED_FRAMES.fetch_add(1, Ordering::Relaxed);
    if frame % 64 != 0 {
        return;
    }
    let (blas_rec, tlas_rec) = hw_rt::recorded_blas_tlas();
    let (blas_live, tlas_live, tlas_instances, tlas_max_instances, blas_aliases) =
        title.host.backend.hw_rt_feed_stats();
    let missed = FEED_MISSED_BLAS.load(Ordering::Relaxed);
    let blas_deduped = title.host.backend.hw_rt_blas_deduped();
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
    let blas_refitted = title.host.backend.hw_rt_blas_refitted();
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
        "hw_rt: feed frame={frame} blas_live={blas_live} tlas_live={tlas_live} tlas_instances={tlas_instances} tlas_max_instances={tlas_max_instances} blas_aliases={blas_aliases} missed_blas={missed} blas_deduped={blas_deduped} blas_refitted={blas_refitted} allow_update={allow_update} perform_update={perform_update} vrt1_skipped_bounds={vrt1_skipped_bounds} vrt1_copies={vrt1_copies} decode_q16={decode_q16} decode_m53={decode_m53} decode_err={decode_err} postbuild={postbuild} transform_geoms={transform_geoms} empty_geoms={empty_geoms} q16_typed_idx={q16_typed_idx} past_vtx={past_vtx}"
    );
}

fn write_postbuild(title: &MetalTitle, postbuild: &[HwRtPostbuild], is_tlas: bool, elements: u32) {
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
                if let Ok((_buf, ptr)) = title.host.resolve(p.dest_va, 8) {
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
                if let Ok((_buf, ptr)) = title.host.resolve(p.dest_va, 16) {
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

fn resolve_buf(title: &MetalTitle, va: u64, len: u64) -> Option<(std::rc::Rc<Buffer>, usize)> {
    let (buf, ptr) = title.host.resolve(va, len.max(1)).ok()?;
    let offset = (ptr as usize).checked_sub(buf.title_base() as usize)?;
    Some((buf, offset))
}

/// Resolve `dest_va` to a writable pointer + remaining capacity for a VRT1 image.
fn resolve_vrt1_dest(title: &MetalTitle, dest_va: u64) -> Option<(*mut u8, usize)> {
    let min = hw_rt::VRT1_MIN_IMAGE_BYTES as u64;
    // Pool mapping: exact remaining writable bytes from PoolInfo.len − offset.
    if let Some((pool, ptr)) = title.host.memory().resolve(dest_va, min) {
        let offset = (ptr as usize).checked_sub(pool.base)?;
        let avail = pool.len.saturating_sub(offset);
        if avail < hw_rt::VRT1_MIN_IMAGE_BYTES {
            return None;
        }
        return Some((ptr as *mut u8, avail));
    }
    // Non-pool host buffer: use exact remaining buffer bytes so TLAS instance nodes are never truncated.
    let (buf, ptr) = title.host.resolve(dest_va, min).ok()?;
    let offset = (ptr as usize).checked_sub(buf.title_base() as usize)?;
    let avail = buf.byte_len().saturating_sub(offset);
    if avail < hw_rt::VRT1_MIN_IMAGE_BYTES {
        return None;
    }
    Some((ptr as *mut u8, avail))
}

fn publish_vrt1_blas(title: &MetalTitle, dest_va: u64, flags: &[u8]) {
    match resolve_vrt1_dest(title, dest_va) {
        Some((ptr, avail)) => {
            let _ = hw_rt::write_vrt1_blas_image_bounded(ptr, avail, flags);
        }
        None => {
            FEED_VRT1_SKIPPED_BOUNDS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn publish_vrt1_tlas(title: &MetalTitle, dest_va: u64, slot: u32, instances: &[HwRtInstance]) {
    match resolve_vrt1_dest(title, dest_va) {
        Some((ptr, avail)) => {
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

fn read_title(title: &MetalTitle, va: u64, len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let (_buf, ptr) = title.host.resolve(va, len as u64).ok()?;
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

fn resolve_transform(title: &MetalTitle, va: u64) -> Option<(std::rc::Rc<Buffer>, usize)> {
    if va == 0 {
        return None;
    }
    let hit = resolve_buf(title, va, 48);
    if hit.is_some() {
        FEED_TRANSFORM_GEOMS.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

fn feed_blas(title: &mut MetalTitle, build: &HwRtBlasBuild) -> Result<(), ()> {
    note_blas_flags(build.flags);
    let any_supported = build.geometries.iter().any(geometry_supported);
    if !any_supported {
        if build.rehydrate && build.source_va != 0 {
            title
                .host
                .backend
                .hw_rt_copy_as(build.dest_va, build.source_va);
            publish_vrt1_copy(title, build.dest_va, build.source_va);
            write_postbuild(title, &build.postbuild, false, build.geometries.len() as u32);
            return Ok(());
        }
        return Err(());
    }
    let decode_on = hw_rt_decode::enabled();
    let is_update = hw_rt::is_blas_update(build.flags);
    let allow_update = build.flags & hw_rt::build_flags::ALLOW_UPDATE != 0;
    let geom_sig = hw_rt::geometry_signature(build.geometries.iter());
    if !is_update && !allow_update && title.host.backend.hw_rt_blas_matches(build.dest_va, geom_sig) {
        if hw_rt::vrt1_mode() {
            let flags: Vec<u8> = build
                .geometries
                .iter()
                .map(|g| (g.flags & 0xff) as u8)
                .collect();
            publish_vrt1_blas(title, build.dest_va, &flags);
        }
        write_postbuild(title, &build.postbuild, false, build.geometries.len() as u32);
        return Ok(());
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
        let transform = resolve_transform(title, g.transform_va);
        if decode_on && hw_rt_decode::needs_decode(g) {
            let plan = DecodePlan::from_geometry(g);
            let sig = hw_rt_decode::content_signature(g);
            if plan.q16 {
                if let Some((vbuf, vertex_count, ibuf, index_count)) =
                    title.host.backend.hw_rt_get_decoded(sig)
                {
                    let (title_index, eff_index_count) = if ibuf.is_some() {
                        (None, index_count)
                    } else if index_stride(g.index_format).unwrap_or(0) > 0 && g.index_count >= 3 {
                        let Some(ib) = resolve_buf(title, g.index_va, index_len(g)) else {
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
                title.host.backend.hw_rt_get_decoded_indices(sig)
            {
                let vertex_count = used_verts.max(g.vertex_count);
                if vertex_count > g.vertex_count {
                    FEED_PAST_VTX.fetch_add(1, Ordering::Relaxed);
                }
                let vlen = u64::from(vertex_count)
                    .saturating_mul((g.vertex_stride & 0x7fff).max(1))
                    .max(12);
                let Some((vbuf, voff)) = resolve_buf(title, g.vertex_va, vlen) else {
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
            let read = |va: u64, len: usize| read_title(title, va, len);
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
                let Some((vbuf, ibuf)) = title.host.backend.hw_rt_ensure_decoded(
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
                    let Some(ib) = resolve_buf(title, g.index_va, index_len(g)) else {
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
            let Some((vbuf, voff)) = resolve_buf(title, g.vertex_va, vlen) else {
                FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
                resolved.push(ResolvedBlasGeom::Empty { opaque });
                continue;
            };
            let Some(ibuf) = title
                .host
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
        let mut eff_vertex_count = g.vertex_count;
        if decode_on
            && let Some(used) = typed_index_used(title, g)
            && used > eff_vertex_count
        {
            eff_vertex_count = used;
            FEED_PAST_VTX.fetch_add(1, Ordering::Relaxed);
        }
        let eff_vlen = u64::from(eff_vertex_count)
            .saturating_mul((g.vertex_stride & 0x7fff).max(1))
            .max(12);
        let Some((vbuf, voff)) = resolve_buf(title, g.vertex_va, eff_vlen)
            .or_else(|| {
                eff_vertex_count = g.vertex_count;
                resolve_buf(title, g.vertex_va, vertex_len(g))
            })
        else {
            FEED_EMPTY_GEOMS.fetch_add(1, Ordering::Relaxed);
            resolved.push(ResolvedBlasGeom::Empty { opaque });
            continue;
        };
        let index = if index_stride(g.index_format).unwrap_or(0) > 0 && g.index_count >= 3 {
            let Some(ib) = resolve_buf(title, g.index_va, index_len(g)) else {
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
    title
        .host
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
        publish_vrt1_blas(title, build.dest_va, &flags);
    }
    write_postbuild(title, &build.postbuild, false, build.geometries.len() as u32);
    Ok(())
}

/// Returns the number of instances published into the live TLAS.
fn feed_tlas(title: &mut MetalTitle, build: &HwRtTlasBuild) -> Result<u64, ()> {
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
        if title.host.backend.hw_rt_has_blas(i.blas_va) {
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
        let _ = title.host.backend.hw_rt_ensure_vrt1_slots();
    }
    title
        .host
        .backend
        .hw_rt_ensure_tlas(build.dest_va, content_hash_tlas(build, &resolved), &live)
        .map_err(|_| ())?;
    if hw_rt::vrt1_mode() {
        if let Some(slot) = title.host.backend.hw_rt_tlas_slot(build.dest_va) {
            publish_vrt1_tlas(title, build.dest_va, slot, &resolved);
        }
    }
    write_postbuild(title, &build.postbuild, true, resolved.len() as u32);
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
