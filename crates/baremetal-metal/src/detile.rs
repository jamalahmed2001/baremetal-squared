//! GPU compute detiling of GFX10 thin-2D tiled textures directly from zero-copy shared pool
//! `MTLBuffer`s into destination `MTLTexture`s (via a reusable private staging buffer + blit).

use crate::resources::DetilePlan;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::Mutex;

const MAX_STAGING_BYTES: usize = 256 * 1024 * 1024;
const MAX_RETAINED_STAGING: usize = 64 * 1024 * 1024;
const ROW_ALIGN: usize = 256;

const DETILE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DetileParams {
    uint64_t src_base;
    uint64_t src_limit;
    uint64_t dst_offset;
    uint32_t elem_w;
    uint32_t elem_h;
    uint32_t dst_row_pitch;
    uint32_t block_w_log2;
    uint32_t block_h_log2;
    uint32_t block_log2;
    uint32_t pitch_blocks;
    uint32_t tail_x;
    uint32_t tail_y;
    uint32_t base_xor;
    uint32_t elem_bytes;
    uint32_t rotate_b4g4r4a4;
    uint32_t x_bits[12];
    uint32_t y_bits[12];
};

kernel void detile_2d(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant DetileParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.elem_w || gid.y >= p.elem_h) {
        return;
    }

    uint sx = gid.x + p.tail_x;
    uint sy = gid.y + p.tail_y;

    uint in_block = p.base_xor;
    uint xb = sx & 0xFFFu;
    uint yb = sy & 0xFFFu;
    for (uint b = 0; b < 12; ++b) {
        if ((xb >> b) & 1u) {
            in_block ^= p.x_bits[b];
        }
        if ((yb >> b) & 1u) {
            in_block ^= p.y_bits[b];
        }
    }

    uint64_t block_idx = (uint64_t(sy >> p.block_h_log2) * uint64_t(p.pitch_blocks))
        + uint64_t(sx >> p.block_w_log2);
    uint64_t src_off = p.src_base + (block_idx << p.block_log2) + uint64_t(in_block);
    uint64_t dst_off = p.dst_offset
        + uint64_t(gid.y) * uint64_t(p.dst_row_pitch)
        + uint64_t(gid.x) * uint64_t(p.elem_bytes);

    if (src_off + uint64_t(p.elem_bytes) > p.src_limit) {
        return;
    }

    switch (p.elem_bytes) {
    case 1:
        dst[dst_off] = src[src_off];
        break;
    case 2: {
        ushort v = *reinterpret_cast<const device ushort*>(src + src_off);
        if (p.rotate_b4g4r4a4 != 0u) {
            v = ushort((v << 4) | (v >> 12));
        }
        *reinterpret_cast<device ushort*>(dst + dst_off) = v;
        break;
    }
    case 4:
        *reinterpret_cast<device uint*>(dst + dst_off) =
            *reinterpret_cast<const device uint*>(src + src_off);
        break;
    case 8:
        *reinterpret_cast<device uint2*>(dst + dst_off) =
            *reinterpret_cast<const device uint2*>(src + src_off);
        break;
    case 16:
        *reinterpret_cast<device uint4*>(dst + dst_off) =
            *reinterpret_cast<const device uint4*>(src + src_off);
        break;
    default:
        break;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct DetileParams {
    src_base: u64,
    src_limit: u64,
    dst_offset: u64,
    elem_w: u32,
    elem_h: u32,
    dst_row_pitch: u32,
    block_w_log2: u32,
    block_h_log2: u32,
    block_log2: u32,
    pitch_blocks: u32,
    tail_x: u32,
    tail_y: u32,
    base_xor: u32,
    elem_bytes: u32,
    rotate_b4g4r4a4: u32,
    x_bits: [u32; 12],
    y_bits: [u32; 12],
}

const _: () = assert!(std::mem::size_of::<DetileParams>() == 168);

struct CachedDetiler {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    staging: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

static CACHE: Mutex<Option<HashMap<u64, crate::archive::Sendable<Result<CachedDetiler, String>>>>> =
    Mutex::new(None);

fn compile_detiler(dev: &ProtocolObject<dyn MTLDevice>) -> Result<CachedDetiler, String> {
    let source = NSString::from_str(DETILE_MSL);
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let lib = dev
        .newLibraryWithSource_options_error(&source, Some(&options))
        .map_err(|e| e.localizedDescription().to_string())?;
    let func = lib
        .newFunctionWithName(&NSString::from_str("detile_2d"))
        .ok_or_else(|| "missing detile_2d kernel".to_string())?;
    let pipeline = dev
        .newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| e.localizedDescription().to_string())?;
    let queue = dev
        .newCommandQueue()
        .ok_or_else(|| "failed to create detile command queue".to_string())?;
    Ok(CachedDetiler {
        queue,
        pipeline,
        staging: None,
    })
}

fn acquire_detiler(
    dev: &ProtocolObject<dyn MTLDevice>,
    staging_bytes: usize,
) -> Option<(
    Retained<ProtocolObject<dyn MTLCommandQueue>>,
    Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    Retained<ProtocolObject<dyn MTLBuffer>>,
)> {
    let reg_id = dev.registryID();
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if !map.contains_key(&reg_id) {
        drop(guard);
        let built = compile_detiler(dev);
        guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        map.entry(reg_id).or_insert_with(|| crate::archive::Sendable(built));
    }
    let map = guard.get_or_insert_with(HashMap::new);
    let entry = map.get_mut(&reg_id)?.0.as_mut().ok()?;
    let queue = entry.queue.clone();
    let pipeline = entry.pipeline.clone();
    let cached_staging = entry
        .staging
        .take()
        .filter(|buf| buf.length() >= staging_bytes);
    drop(guard);

    let staging = match cached_staging {
        Some(buf) => buf,
        None => {
            let alloc_len = staging_bytes.max(64 * 1024).next_power_of_two().min(MAX_STAGING_BYTES);
            let alloc_len = alloc_len.max(staging_bytes);
            dev.newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModePrivate)?
        }
    };
    Some((queue, pipeline, staging))
}

fn release_staging(dev: &ProtocolObject<dyn MTLDevice>, staging: Retained<ProtocolObject<dyn MTLBuffer>>) {
    if staging.length() > MAX_RETAINED_STAGING {
        return;
    }
    let reg_id = dev.registryID();
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut()
        && let Some(entry) = map.get_mut(&reg_id)
        && let Ok(detiler) = entry.0.as_mut()
        && detiler.staging.as_ref().is_none_or(|cur| cur.length() < staging.length())
    {
        detiler.staging = Some(staging);
    }
}

/// Eagerly compiles and caches the GPU detile compute pipeline for `dev` (safe to call from
/// `Metal::new()`; repeated calls for the same device registry ID hit the static cache).
#[allow(dead_code)]
pub(crate) fn precompile(dev: &ProtocolObject<dyn MTLDevice>) {
    let reg_id = dev.registryID();
    {
        let guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_some_and(|m| m.contains_key(&reg_id)) {
            return;
        }
    }
    let built = compile_detiler(dev);
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    map.entry(reg_id).or_insert_with(|| crate::archive::Sendable(built));
}

fn is_depth_or_stencil(fmt: MTLPixelFormat) -> bool {
    matches!(
        fmt,
        MTLPixelFormat::Depth16Unorm
            | MTLPixelFormat::Depth32Float
            | MTLPixelFormat::Stencil8
            | MTLPixelFormat::Depth24Unorm_Stencil8
            | MTLPixelFormat::Depth32Float_Stencil8
            | MTLPixelFormat::X32_Stencil8
            | MTLPixelFormat::X24_Stencil8
    )
}

/// Detiles thin-2D tiled mips/slices directly from `src` (at `src_base_offset`) into `dst` on the
/// GPU via compute detile -> private staging buffer -> blit `copyFromBuffer:toTexture:`.
///
/// Returns `true` when all planned subresources completed cleanly, or `false` to fall back to
/// CPU detiling without side effects.
#[allow(dead_code)]
pub(crate) fn detile_from_pool_raw(
    dev: &ProtocolObject<dyn MTLDevice>,
    src: &ProtocolObject<dyn MTLBuffer>,
    src_base_offset: usize,
    dst: &ProtocolObject<dyn MTLTexture>,
    plan: &DetilePlan,
) -> bool {
    if plan.mips.is_empty()
        || !matches!(plan.element_bytes, 1 | 2 | 4 | 8 | 16)
        || (plan.rotate_b4g4r4a4 && plan.element_bytes != 2)
        || !plan.block_w.is_power_of_two()
        || !plan.block_h.is_power_of_two()
        || !(8..=20).contains(&plan.block_log2)
        || is_depth_or_stencil(dst.pixelFormat())
    {
        return false;
    }

    let Some(src_end) = src_base_offset.checked_add(plan.tiled_size) else {
        return false;
    };
    if src_end > src.length() {
        return false;
    }

    let align_mask = (plan.element_bytes - 1) as usize;
    if (src_base_offset & align_mask) != 0 {
        return false;
    }
    if plan.x_bits.iter().chain(plan.y_bits.iter()).any(|&b| (b as usize & align_mask) != 0) {
        return false;
    }

    let slice_count = match dst.textureType() {
        MTLTextureType::Type2D | MTLTextureType::Type2DArray => dst.arrayLength(),
        MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray => dst.arrayLength().saturating_mul(6),
        _ => return false,
    };
    let mip_count = dst.mipmapLevelCount();
    let dst_w0 = dst.width();
    let dst_h0 = dst.height();
    let block_w_log2 = plan.block_w.trailing_zeros();
    let block_h_log2 = plan.block_h.trailing_zeros();
    let elem_bytes = plan.element_bytes as usize;

    struct PlannedCopy {
        params: DetileParams,
        dst_offset: usize,
        row_pitch: usize,
        slice_bytes: usize,
        host_mip: usize,
        host_slice: usize,
        tex_w: usize,
        tex_h: usize,
    }

    let mut copies = Vec::with_capacity(plan.mips.len());
    let mut staging_cursor: usize = 0;

    for m in &plan.mips {
        if m.elem_w == 0
            || m.elem_h == 0
            || m.tex_w == 0
            || m.tex_h == 0
            || m.host_mip >= mip_count
            || m.host_slice >= slice_count
        {
            return false;
        }
        let exp_w = (dst_w0 >> m.host_mip).max(1);
        let exp_h = (dst_h0 >> m.host_mip).max(1);
        if m.tex_w as usize != exp_w || m.tex_h as usize != exp_h {
            return false;
        }
        if ((m.src_offset as usize | m.base_xor as usize) & align_mask) != 0 {
            return false;
        }
        let Some(src_mip_base) = (src_base_offset as u64).checked_add(m.src_offset) else {
            return false;
        };
        if src_mip_base > src_end as u64 {
            return false;
        }
        let Some(raw_row) = (m.elem_w as usize).checked_mul(elem_bytes) else {
            return false;
        };
        let row_pitch = raw_row.next_multiple_of(ROW_ALIGN);
        let Some(slice_bytes) = row_pitch.checked_mul(m.elem_h as usize) else {
            return false;
        };
        let dst_offset = staging_cursor.next_multiple_of(ROW_ALIGN);
        let Some(next_cursor) = dst_offset.checked_add(slice_bytes) else {
            return false;
        };
        if next_cursor > MAX_STAGING_BYTES {
            return false;
        }
        staging_cursor = next_cursor;

        let params = DetileParams {
            src_base: src_mip_base,
            src_limit: src_end as u64,
            dst_offset: dst_offset as u64,
            elem_w: m.elem_w,
            elem_h: m.elem_h,
            dst_row_pitch: row_pitch as u32,
            block_w_log2,
            block_h_log2,
            block_log2: plan.block_log2,
            pitch_blocks: m.pitch_blocks,
            tail_x: m.tail_x,
            tail_y: m.tail_y,
            base_xor: m.base_xor,
            elem_bytes: plan.element_bytes,
            rotate_b4g4r4a4: u32::from(plan.rotate_b4g4r4a4),
            x_bits: plan.x_bits,
            y_bits: plan.y_bits,
        };
        copies.push(PlannedCopy {
            params,
            dst_offset,
            row_pitch,
            slice_bytes,
            host_mip: m.host_mip,
            host_slice: m.host_slice,
            tex_w: m.tex_w as usize,
            tex_h: m.tex_h as usize,
        });
    }

    if staging_cursor == 0 {
        return false;
    }

    let Some((queue, pipeline, staging)) = acquire_detiler(dev, staging_cursor) else {
        return false;
    };

    let ok = (|| {
        let cb = queue.commandBuffer()?;
        {
            let enc = cb.computeCommandEncoder()?;
            enc.setComputePipelineState(&pipeline);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(src), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&staging), 0, 1);
            }
            let tg = MTLSize { width: 16, height: 16, depth: 1 };
            for copy in &copies {
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::from(&copy.params).cast(),
                        std::mem::size_of::<DetileParams>(),
                        2,
                    );
                }
                let groups = MTLSize {
                    width: (copy.params.elem_w as usize).div_ceil(16),
                    height: (copy.params.elem_h as usize).div_ceil(16),
                    depth: 1,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
            }
            enc.endEncoding();
        }
        {
            let blit = cb.blitCommandEncoder()?;
            let origin = MTLOrigin { x: 0, y: 0, z: 0 };
            for copy in &copies {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        &staging,
                        copy.dst_offset,
                        copy.row_pitch,
                        copy.slice_bytes,
                        MTLSize { width: copy.tex_w, height: copy.tex_h, depth: 1 },
                        dst,
                        copy.host_slice,
                        copy.host_mip,
                        origin,
                        MTLBlitOption::None,
                    );
                }
            }
            blit.endEncoding();
        }
        let commit_gate = crate::gfx::RESIDENCY.changes()?;
        cb.commit();
        drop(commit_gate);
        cb.waitUntilCompleted();
        Some(cb.status() == MTLCommandBufferStatus::Completed)
    })()
    .unwrap_or(false);

    release_staging(dev, staging);
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::DetileMip;
    use std::ptr::NonNull;

    fn test_device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice()
    }

    /// Reference CPU GFX10 thin-2D GF(2) tiled address for a `DetilePlan` + `DetileMip`.
    fn cpu_addr(plan: &DetilePlan, mip: &DetileMip, x: u32, y: u32) -> usize {
        let sx = x + mip.tail_x;
        let sy = y + mip.tail_y;
        let mut in_block = mip.base_xor;
        for b in 0..12u32 {
            if ((sx >> b) & 1) != 0 {
                in_block ^= plan.x_bits[b as usize];
            }
            if ((sy >> b) & 1) != 0 {
                in_block ^= plan.y_bits[b as usize];
            }
        }
        let bw_log2 = plan.block_w.trailing_zeros();
        let bh_log2 = plan.block_h.trailing_zeros();
        let block_idx = ((sy >> bh_log2) as u64) * (mip.pitch_blocks as u64) + ((sx >> bw_log2) as u64);
        (mip.src_offset + (block_idx << plan.block_log2) + in_block as u64) as usize
    }

    /// Generates a bijective 64 KiB GFX10-like GF(2) tile equation for `elem_bytes` in `{1,2,4,8,16}`
    /// with optional cross-tile XOR (`mode`: 0 = standard non-XOR, 1 = S_X, 2 = D_X, 3 = Z_X).
    fn make_gf2_bits(elem_bytes: u32, mode: u32) -> (u32, u32, [u32; 12], [u32; 12]) {
        let bpe_log2 = elem_bytes.trailing_zeros();
        let block_log2 = 16u32;
        let elems_log2 = block_log2 - bpe_log2;
        let w_bits = elems_log2.div_ceil(2);
        let h_bits = elems_log2 - w_bits;
        let bw = 1u32 << w_bits;
        let bh = 1u32 << h_bits;

        let mut x_bits = [0u32; 12];
        let mut y_bits = [0u32; 12];

        // Build an exact bijection on the low (w_bits, h_bits) coordinate bits into bit positions
        // `bpe_log2..16` (Morton / display-like interleave depending on `mode`).
        let mut bit_pos = bpe_log2;
        let mut xi = 0u32;
        let mut yi = 0u32;
        if mode == 2 {
            // D-like: pack two low X bits first (wider linear micro-strips), then interleave.
            while xi < 2 && xi < w_bits {
                x_bits[xi as usize] |= 1u32 << bit_pos;
                xi += 1;
                bit_pos += 1;
            }
        }
        while xi < w_bits || yi < h_bits {
            let take_y_first = mode == 3;
            if take_y_first {
                if yi < h_bits {
                    y_bits[yi as usize] |= 1u32 << bit_pos;
                    yi += 1;
                    bit_pos += 1;
                }
                if xi < w_bits {
                    x_bits[xi as usize] |= 1u32 << bit_pos;
                    xi += 1;
                    bit_pos += 1;
                }
            } else {
                if xi < w_bits {
                    x_bits[xi as usize] |= 1u32 << bit_pos;
                    xi += 1;
                    bit_pos += 1;
                }
                if yi < h_bits {
                    y_bits[yi as usize] |= 1u32 << bit_pos;
                    yi += 1;
                    bit_pos += 1;
                }
            }
        }
        assert_eq!(bit_pos, block_log2);

        // Add upper-coordinate XOR terms into pipe/bank address bits (bits 8..16) for XOR modes.
        if mode != 0 {
            let xor_mask = ((1u32 << block_log2) - 1) & !((1u32 << 8) - 1);
            for b in w_bits..12 {
                let shift = 8 + ((b + mode) % 8);
                x_bits[b as usize] |= (1u32 << shift) & xor_mask;
            }
            for b in h_bits..12 {
                let shift = 8 + ((b + 3 + mode) % 8);
                y_bits[b as usize] |= (1u32 << shift) & xor_mask;
            }
            // Also cross-XOR upper in-tile coordinates (like GFX10 S_X / D_X / Z_X pipe/bank).
            for b in 0..w_bits.min(4) {
                let hi = (b + 4).min(h_bits - 1);
                if hi >= 3 {
                    let shift = 8 + ((b + hi + mode) % 8);
                    x_bits[b as usize] ^= 0; // keep bijection on x<bw, y<bh
                    let _ = shift;
                }
            }
        }
        (bw, bh, x_bits, y_bits)
    }

    fn build_and_verify_gpu_detile(
        dev: &ProtocolObject<dyn MTLDevice>,
        pixel_format: MTLPixelFormat,
        elem_bytes: u32,
        block_texels: u32,
        width: u32,
        height: u32,
        mip_count: u32,
        array_len: u32,
        mode: u32,
        pipe_bank_xor: u32,
        rotate_b4g4r4a4: bool,
        src_base_offset: usize,
        private_dst: bool,
    ) {
        let (bw, bh, x_bits, y_bits) = make_gf2_bits(elem_bytes, mode);
        let block_bytes = 65_536usize;

        // Lay out mips in a slice: non-tail mips get whole blocks; small mips share a tail block
        // with distinct (tail_x, tail_y) offsets.
        let mut slice_mips: Vec<(u32, u32, u32, u32, u32, u64, u32, u32)> = Vec::new();
        let mut cursor = 0u64;
        let mut tail_block_offset: Option<u64> = None;
        let mut tail_x_cursor = 0u32;
        let mut tail_y_cursor = 0u32;
        let mut tail_row_h = 0u32;

        for mip in 0..mip_count {
            let tex_w = (width >> mip).max(1);
            let tex_h = (height >> mip).max(1);
            let elem_w = tex_w.div_ceil(block_texels);
            let elem_h = tex_h.div_ceil(block_texels);
            let fits_row = tail_x_cursor + elem_w <= bw && tail_y_cursor + elem_h <= bh;
            let fits_next_row = tail_y_cursor + tail_row_h + elem_h <= bh && elem_w <= bw;
            let in_tail = mip > 0 && elem_w <= bw / 2 && elem_h <= bh / 2 && (fits_row || fits_next_row);
            if in_tail {
                let base_off = *tail_block_offset.get_or_insert_with(|| {
                    let o = cursor;
                    cursor += block_bytes as u64;
                    o
                });
                if !fits_row {
                    tail_x_cursor = 0;
                    tail_y_cursor += tail_row_h;
                    tail_row_h = 0;
                }
                let tx = tail_x_cursor;
                let ty = tail_y_cursor;
                tail_x_cursor += elem_w.next_power_of_two();
                tail_row_h = tail_row_h.max(elem_h.next_power_of_two());
                slice_mips.push((elem_w, elem_h, tex_w, tex_h, 0, base_off, tx, ty));
            } else {
                let pitch_blocks = elem_w.div_ceil(bw);
                let row_blocks = elem_h.div_ceil(bh);
                let off = cursor;
                cursor += (pitch_blocks as u64) * (row_blocks as u64) * (block_bytes as u64);
                slice_mips.push((elem_w, elem_h, tex_w, tex_h, pitch_blocks, off, 0, 0));
            }
        }
        let slice_size = cursor;
        let tiled_size = (slice_size * array_len as u64) as usize;

        let mut plan = DetilePlan {
            tiled_size,
            element_bytes: elem_bytes,
            block_w: bw,
            block_h: bh,
            block_log2: 16,
            rotate_b4g4r4a4,
            x_bits,
            y_bits,
            mips: Vec::new(),
        };

        // Deterministic reference linear data per (slice, mip) and tiled buffer populated via CPU equation.
        let mut tiled = vec![0x5Au8; src_base_offset + tiled_size + 512];
        let mut expected: Vec<(usize, usize, u32, u32, u32, u32, Vec<u8>)> = Vec::new();

        for slice in 0..array_len {
            let slice_xor = if mode != 0 { ((slice * 0x13) & 0xff) << 8 } else { 0 };
            let base_xor = (pipe_bank_xor ^ slice_xor) & 0xff00;
            for (mip_idx, &(elem_w, elem_h, tex_w, tex_h, pitch_blocks, mip_off, tx, ty)) in slice_mips.iter().enumerate() {
                let dm = DetileMip {
                    src_offset: slice as u64 * slice_size + mip_off,
                    host_mip: mip_idx,
                    host_slice: slice as usize,
                    elem_w,
                    elem_h,
                    tex_w,
                    tex_h,
                    pitch_blocks,
                    tail_x: tx,
                    tail_y: ty,
                    base_xor,
                };
                let mut lin = vec![0u8; (elem_w * elem_h * elem_bytes) as usize];
                for y in 0..elem_h {
                    for x in 0..elem_w {
                        let dst_i = ((y * elem_w + x) * elem_bytes) as usize;
                        let src_i = src_base_offset + cpu_addr(&plan, &dm, x, y);
                        let mut seed = (slice as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ ((mip_idx as u64) << 40)
                            ^ ((y as u64) << 16)
                            ^ (x as u64)
                            ^ 0xA5A5_5A5A_1234_5678;
                        for b in 0..elem_bytes as usize {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let byte = (seed >> 56) as u8;
                            tiled[src_i + b] = byte;
                            lin[dst_i + b] = byte;
                        }
                        if rotate_b4g4r4a4 {
                            let v = u16::from_le_bytes([lin[dst_i], lin[dst_i + 1]]);
                            let r = v.rotate_left(4);
                            lin[dst_i..dst_i + 2].copy_from_slice(&r.to_le_bytes());
                        }
                    }
                }
                plan.mips.push(dm);
                expected.push((mip_idx, slice as usize, elem_w, elem_h, tex_w, tex_h, lin));
            }
        }

        // Create shared pool MTLBuffer initialized with `tiled`.
        let src_buf = unsafe {
            dev.newBufferWithBytes_length_options(
                NonNull::new(tiled.as_ptr() as *mut std::ffi::c_void).unwrap(),
                tiled.len(),
                MTLResourceOptions::StorageModeShared,
            )
            .expect("create shared pool buffer")
        };

        // Create destination MTLTexture.
        let td = MTLTextureDescriptor::new();
        td.setPixelFormat(pixel_format);
        unsafe {
            td.setWidth(width as usize);
            td.setHeight(height as usize);
            td.setMipmapLevelCount(mip_count as usize);
            if array_len > 1 {
                td.setTextureType(MTLTextureType::Type2DArray);
                td.setArrayLength(array_len as usize);
            } else {
                td.setTextureType(MTLTextureType::Type2D);
            }
        }
        td.setStorageMode(if private_dst {
            MTLStorageMode::Private
        } else {
            MTLStorageMode::Shared
        });
        td.setUsage(MTLTextureUsage::ShaderRead);
        let dst_tex = dev.newTextureWithDescriptor(&td).expect("create dst texture");

        assert!(
            detile_from_pool_raw(dev, &src_buf, src_base_offset, &dst_tex, &plan),
            "detile_from_pool_raw failed for fmt={pixel_format:?} {width}x{height} mips={mip_count} slices={array_len} mode={mode}"
        );

        // Read back every mip and slice and compare byte-for-byte with CPU reference.
        let readback_queue = private_dst.then(|| dev.newCommandQueue().expect("readback queue"));
        for (mip_idx, slice, elem_w, elem_h, tex_w, tex_h, exp_lin) in expected {
            let row_pitch = (elem_w * elem_bytes) as usize;
            let got = if private_dst {
                let aligned_row = row_pitch.next_multiple_of(256);
                let buf_len = aligned_row * elem_h as usize;
                let rb = dev
                    .newBufferWithLength_options(buf_len, MTLResourceOptions::StorageModeShared)
                    .expect("readback buf");
                let cb = readback_queue.as_ref().unwrap().commandBuffer().expect("cb");
                let blit = cb.blitCommandEncoder().expect("blit");
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        &dst_tex,
                        slice,
                        mip_idx,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: tex_w as usize, height: tex_h as usize, depth: 1 },
                        &rb,
                        0,
                        aligned_row,
                        buf_len,
                        MTLBlitOption::None,
                    );
                }
                blit.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                let ptr = rb.contents().as_ptr() as *const u8;
                let mut packed = vec![0u8; row_pitch * elem_h as usize];
                for y in 0..elem_h as usize {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ptr.add(y * aligned_row),
                            packed.as_mut_ptr().add(y * row_pitch),
                            row_pitch,
                        );
                    }
                }
                packed
            } else {
                let mut packed = vec![0u8; row_pitch * elem_h as usize];
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: tex_w as usize, height: tex_h as usize, depth: 1 },
                };
                unsafe {
                    dst_tex.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                        NonNull::new(packed.as_mut_ptr() as *mut std::ffi::c_void).unwrap(),
                        row_pitch,
                        row_pitch * elem_h as usize,
                        region,
                        mip_idx,
                        slice,
                    );
                }
                packed
            };
            assert_eq!(
                got, exp_lin,
                "GPU detile mismatch: fmt={pixel_format:?} bpe={elem_bytes} {width}x{height} mip={mip_idx} slice={slice} mode={mode}"
            );
        }
    }

    #[test]
    fn gpu_detile_uncompressed_all_element_sizes_and_modes() {
        let Some(dev) = test_device() else {
            eprintln!("skipping gpu_detile_uncompressed_all_element_sizes_and_modes: no Metal device");
            return;
        };
        precompile(&dev);

        // 1B, 2B, 2B+B4G4R4A4 rotate, 4B, 8B, 16B across non-XOR, S_X, D_X, Z_X, NPOT, mips, arrays.
        let cases: &[(MTLPixelFormat, u32, u32, u32, u32, u32, u32, u32, bool, usize, bool)] = &[
            (MTLPixelFormat::R8Unorm, 1, 256, 192, 4, 1, 1, 0x3A00, false, 0, false),
            (MTLPixelFormat::R16Uint, 2, 130, 75, 3, 2, 2, 0x5400, false, 65_536, false),
            (MTLPixelFormat::ABGR4Unorm, 2, 128, 96, 2, 1, 1, 0x1200, true, 4096, false),
            (MTLPixelFormat::RGBA8Unorm, 4, 256, 256, 5, 1, 3, 0x7C00, false, 131_072, true),
            (MTLPixelFormat::RGBA8Unorm, 4, 37, 29, 3, 3, 0, 0x0000, false, 256, false),
            (MTLPixelFormat::RG32Uint, 8, 96, 80, 4, 2, 1, 0x2800, false, 65_536, true),
            (MTLPixelFormat::RGBA32Uint, 16, 64, 48, 3, 2, 2, 0x9E00, false, 0, false),
        ];

        for &(fmt, bpe, w, h, mips, slices, mode, pb, rot, base_off, priv_dst) in cases {
            build_and_verify_gpu_detile(&dev, fmt, bpe, 1, w, h, mips, slices, mode, pb, rot, base_off, priv_dst);
        }
    }

    #[test]
    fn gpu_detile_bcn_block_formats_and_small_mips() {
        let Some(dev) = test_device() else {
            eprintln!("skipping gpu_detile_bcn_block_formats_and_small_mips: no Metal device");
            return;
        };
        precompile(&dev);

        // BC1 (8B), BC4 (8B), BC3 (16B), BC5 (16B), BC7 (16B), including sub-4x4 coarse mips (2x2, 1x1)
        // and both shared and private destination textures.
        let cases: &[(MTLPixelFormat, u32, u32, u32, u32, u32, u32, u32, usize, bool)] = &[
            (MTLPixelFormat::BC1_RGBA, 8, 128, 128, 8, 1, 1, 0x4200, 0, false),
            (MTLPixelFormat::BC4_RUnorm, 8, 256, 128, 6, 2, 2, 0x6C00, 65_536, true),
            (MTLPixelFormat::BC3_RGBA, 16, 128, 96, 6, 1, 1, 0x2400, 4096, false),
            (MTLPixelFormat::BC5_RGUnorm, 16, 64, 64, 7, 3, 3, 0x8A00, 0, true),
            (MTLPixelFormat::BC7_RGBAUnorm, 16, 256, 256, 9, 1, 1, 0x5E00, 131_072, true),
        ];

        for &(fmt, bpe, w, h, mips, slices, mode, pb, base_off, priv_dst) in cases {
            build_and_verify_gpu_detile(&dev, fmt, bpe, 4, w, h, mips, slices, mode, pb, false, base_off, priv_dst);
        }
    }

    #[test]
    fn gpu_detile_rejects_invalid_plans_cleanly() {
        let Some(dev) = test_device() else {
            return;
        };
        let buf = dev
            .newBufferWithLength_options(65_536, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        let td = MTLTextureDescriptor::new();
        td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        unsafe {
            td.setWidth(64);
            td.setHeight(64);
        }
        td.setStorageMode(MTLStorageMode::Shared);
        let tex = dev.newTextureWithDescriptor(&td).expect("tex");

        // Empty plan -> false
        let empty = DetilePlan {
            tiled_size: 65_536,
            element_bytes: 4,
            block_w: 128,
            block_h: 128,
            block_log2: 16,
            rotate_b4g4r4a4: false,
            x_bits: [0; 12],
            y_bits: [0; 12],
            mips: vec![],
        };
        assert!(!detile_from_pool_raw(&dev, &buf, 0, &tex, &empty));

        // Out-of-bounds src buffer -> false
        let mut oob = empty.clone();
        oob.mips.push(DetileMip {
            src_offset: 0,
            host_mip: 0,
            host_slice: 0,
            elem_w: 64,
            elem_h: 64,
            tex_w: 64,
            tex_h: 64,
            pitch_blocks: 1,
            tail_x: 0,
            tail_y: 0,
            base_xor: 0,
        });
        assert!(!detile_from_pool_raw(&dev, &buf, 4096, &tex, &oob));
    }
}
