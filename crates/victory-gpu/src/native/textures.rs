//! Title textures on the native host: the console's tiled layouts (`victory_formats::texture`)
//! detiled from title memory into backend textures.
//!
//! A title texture lives in title memory in the console's swizzled layout; the backend's texture is
//! Apple's own. Each texture the host samples is detiled into a linear staging buffer and uploaded,
//! mip by mip and slice by slice, when the memory's content changed since the last time (a hash of
//! the memory, taken when work is submitted). Render targets and depth targets are the GPU's: they
//! start empty and are not read from memory. With `VICTORY_TEXTURE_BACK=1`, textures compute writes
//! are retiled back into title memory ([`Back`]).
//!
//! shortcut: the detile runs on the CPU (`Layout::detile`, the code the D3D12 host uses too) and
//! a thread hashes the memory of every sampled texture round after round (see `Watch`); a compute detile that reads the
//! pool buffer directly and a per-page change test (what `watch.rs` gives the D3D12 host) are the
//! next step. A change detiles the whole texture.
//!
//! A submission's textures are read, hashed and detiled on a few threads without the host's lock
//! ([`prepare`]). Probe snapshots (`Title::probe_jobs`) and final uploads/metadata updates
//! (`Title::sync_apply`) hold it; probe reads (`read_probes`) also run outside it. The locked
//! reference probe path remains available through `VICTORY_SYNC_PROBES_OFFLOCK=0`. Under the lock that work stopped every thread of a title that
//! streams (hundreds of MiB of textures a second), for most of each second.

use super::descriptors::format;
use super::host::NativeHost;
use super::memory::PoolTable;
use super::list::NativeList;
use super::title::Title;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use victory_backend::resources::*;
use victory_formats::texture::{Dimension, Layout};

/// `D3D12_RESOURCE_FLAGS`.
const RENDER_TARGET: u32 = 1;
const DEPTH_STENCIL: u32 = 2;
const UNORDERED_ACCESS: u32 = 4;
const DENY_SHADER_RESOURCE: u32 = 8;

#[cfg(target_os = "macos")]
mod attachments;
#[cfg(target_os = "macos")]
pub(crate) mod bake;
#[cfg(target_os = "macos")]
pub(super) mod over_memory;

/// Submissions a texture a heap-indexed draw named stays exempt from being given up (`bake.rs`).
pub(crate) const HEAP_READ_KEEP: u64 = 64;

/// Behaviour of this file switched by a variable (docs/outfit-notes.md). Each is off unless its
/// variable is `1`, except those in `DEFAULT_ON`, which are on unless it is `0`. Read once from
/// the environment; a test turns one on for its own thread ([`force`]).
pub(super) mod switch {
    /// `VICTORY_PLACED_SHARE=1`: a placed view over the memory of a texture the GPU writes shows
    /// that texture whenever one host texture can show both ([`super::Title::alias_placed`]).
    /// Off: run T2 (2026-11-27) crashed the title with it.
    pub const SHARE: u32 = 1;
    /// `VICTORY_COPY_FULL` (on unless `0`): a GPU copy to or from a level the host texture was
    /// made without gives the texture all its levels ([`super::Title::full_levels`]). Run T1
    /// (2026-11-27): faces with eyes and hair, the best picture so far.
    pub const COPY_FULL: u32 = 2;
    /// Switches on unless their variable is `0`.
    const DEFAULT_ON: u32 = COPY_FULL;
    /// `VICTORY_BAKE_SOURCES=1`: before a draw that takes its textures from the heap at indices
    /// in its constants, those textures are made, shown and read again (`bake.rs`).
    pub const BAKE_SOURCES: u32 = 4;
    /// `VICTORY_REMIRROR=1`: a texture made again is shown again by every entry that showed it
    /// ([`super::Title::realize`]).
    pub const REMIRROR: u32 = 8;
    const NAMES: [(&str, u32); 4] = [
        ("VICTORY_PLACED_SHARE", SHARE),
        ("VICTORY_COPY_FULL", COPY_FULL),
        ("VICTORY_BAKE_SOURCES", BAKE_SOURCES),
        ("VICTORY_REMIRROR", REMIRROR),
    ];

    #[cfg(test)]
    thread_local! { static FORCED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }

    pub fn on(bit: u32) -> bool {
        static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let env = *ENV.get_or_init(|| {
            let bits = NAMES
                .iter()
                .filter(|(n, b)| match std::env::var(n) {
                    Ok(v) => v == "1" || (DEFAULT_ON & b != 0 && v != "0"),
                    Err(_) => DEFAULT_ON & b != 0,
                })
                .fold(0, |a, (_, b)| a | b);
            if bits != 0 {
                let on: Vec<&str> = NAMES.iter().filter(|(_, b)| bits & b != 0).map(|(n, _)| *n).collect();
                tracing::info!(?on, "texture switches on");
            }
            bits
        });
        #[cfg(test)]
        if FORCED.with(|f| f.get()) & bit != 0 {
            return true;
        }
        #[cfg(test)]
        if FORCED_OFF.with(|f| f.get()) & bit != 0 {
            return false;
        }
        env & bit != 0
    }

    #[cfg(test)]
    thread_local! { static FORCED_OFF: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }

    /// Restores a thread's forced switches when it goes ([`force`], [`force_off`]).
    #[cfg(all(test, target_os = "macos"))]
    pub struct Guard(&'static std::thread::LocalKey<std::cell::Cell<u32>>, u32);

    #[cfg(all(test, target_os = "macos"))]
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.with(|f| f.set(self.1));
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    fn guard(cell: &'static std::thread::LocalKey<std::cell::Cell<u32>>, bits: u32) -> Guard {
        Guard(cell, cell.with(|f| f.replace(f.get() | bits)))
    }

    /// Turns `bits` on for this thread until the guard goes.
    #[cfg(all(test, target_os = "macos"))]
    pub fn force(bits: u32) -> Guard {
        guard(&FORCED, bits)
    }

    /// Turns `bits` off for this thread until the guard goes (for switches on by default).
    #[cfg(all(test, target_os = "macos"))]
    pub fn force_off(bits: u32) -> Guard {
        guard(&FORCED_OFF, bits)
    }
}

/// The other format of a pair that differs in the sRGB curve alone: one host texture shows both
/// (Metal makes a view of either over the other; it aborts on a block-compressed view of any
/// other format, so nothing else block-compressed may share).
fn srgb_pair(f: Format) -> Option<Format> {
    Some(match f {
        Format::Rgba8Unorm => Format::Rgba8UnormSrgb,
        Format::Rgba8UnormSrgb => Format::Rgba8Unorm,
        Format::Bgra8Unorm => Format::Bgra8UnormSrgb,
        Format::Bgra8UnormSrgb => Format::Bgra8Unorm,
        Format::Bc1 => Format::Bc1Srgb,
        Format::Bc1Srgb => Format::Bc1,
        Format::Bc3 => Format::Bc3Srgb,
        Format::Bc3Srgb => Format::Bc3,
        Format::Bc7 => Format::Bc7Srgb,
        Format::Bc7Srgb => Format::Bc7,
        _ => return None,
    })
}

/// Submissions after the one that wrote an object of [`Title::alias_copies`] whose lists' end
/// copies its texture into the views'. More than one: a copy recorded into the object is noted when
/// it is recorded, and its list may be submitted later.
const ALIAS_DUE: u64 = 3;

/// Copies into placed views of another format made ([`Title::alias_copy_list`]).
pub(super) static ALIAS_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Which texture a key names now ([`Tracked::serial`]).
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// GPU copies skipped because a level they name was left off the host texture
/// (`VICTORY_TEXTURE_DROP_TOP_MIP`), and textures given all their levels for a copy instead
/// ([`Title::full_levels`]) with their bytes in title memory.
#[cfg(target_os = "macos")]
pub(super) static LEVEL_COPIES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// A title texture as the title made it: its description and where its memory is.
#[derive(Clone)]
pub struct TextureInfo {
    pub dimension: Dimension,
    /// DXGI format number, the console's (before `pc_format`).
    pub format: u32,
    pub width: u32,
    pub height: u32,
    /// Array length, or depth for 3D.
    pub depth_or_layers: u32,
    pub flags: u32,
    /// The layout of plane 0 (depth, for depth and stencil).
    pub layout: Layout,
    pub memory: *const u8,
    pub size: usize,
}

impl TextureInfo {
    pub fn render_target(&self) -> bool {
        self.flags & (RENDER_TARGET | DEPTH_STENCIL) != 0
    }

    /// A placed R9G9B9E5 view `placed` can show this R32_UINT object's host texture: the same
    /// memory and the same texels (extent, layers, samples). Levels and tile mode may differ; see
    /// [`Title::alias_placed`].
    fn shows_placed(&self, placed: &TextureInfo) -> bool {
        self.format == 42
            && placed.format == 67
            && self.memory == placed.memory
            && self.flags & DEPTH_STENCIL == 0
            && self.dimension == placed.dimension
            && (self.width, self.height, self.depth_or_layers) == (placed.width, placed.height, placed.depth_or_layers)
            && self.layout.desc.samples == placed.layout.desc.samples
    }

    /// A placed view `placed` can show this GPU-written texture's host texture
    /// (`VICTORY_PLACED_SHARE`): the same memory and texels (extent, layers, samples), in the
    /// same host format or its sRGB partner, and no more levels than this one has. The rule of
    /// the D3D12 path's `resource::alias_source` for the pairs that can share; the others (a
    /// block-compressed view of plain texels) cannot on Metal.
    fn shows_placed_wide(&self, placed: &TextureInfo) -> bool {
        let formats = match (format(self.format), format(placed.format)) {
            (Some(a), Some(b)) => a == b || srgb_pair(a) == Some(b),
            _ => false,
        };
        formats
            && self.memory == placed.memory
            && (self.flags | placed.flags) & DEPTH_STENCIL == 0
            && self.dimension == placed.dimension
            && (self.width, self.height, self.depth_or_layers) == (placed.width, placed.height, placed.depth_or_layers)
            && self.layout.desc.samples == placed.layout.desc.samples
            && placed.layout.mips.len() <= self.layout.mips.len()
    }

    /// Whether placed view `placed` holds the same bytes as this texture in a format no host view
    /// of it can take (`VICTORY_PLACED_SHARE`): plain texels of a compressed block's size (a GPU
    /// encoder's output, written for unordered access) under a block-compressed view, the same
    /// memory and tiling, as many texels as the view has blocks. The D3D12 path's
    /// `resource::alias_source` rule for the pairs Metal cannot view across (it aborts on a
    /// block-compressed view of another format): its texture is copied into the view's
    /// ([`Title::alias_copy_list`]).
    fn copies_into_placed(&self, placed: &TextureInfo) -> bool {
        let (Some(a), Some(b)) = (format(self.format), format(placed.format)) else { return false };
        let ((aw, ab), (bw, bb)) = (a.block(), b.block());
        let bw = bw as u32;
        aw == 1
            && bw > 1
            && ab == bb
            && !a.is_depth()
            && self.flags & DEPTH_STENCIL == 0
            && self.memory == placed.memory
            && self.dimension == placed.dimension
            && self.width == placed.width.div_ceil(bw)
            && self.height.max(1) == placed.height.max(1).div_ceil(bw)
            && self.depth_or_layers == placed.depth_or_layers
            && self.layout.desc.samples == placed.layout.desc.samples
            && self.layout.desc.swizzle == placed.layout.desc.swizzle
    }

    /// Texels of level `mip` (width, height, depth).
    fn level_dims(&self, mip: usize) -> [usize; 3] {
        [
            (self.width as usize >> mip).max(1),
            (self.height.max(1) as usize >> mip).max(1),
            self.layout.subresource_depth(mip as u32).max(1) as usize,
        ]
    }

    /// Whether the GPU may write it by what the title made it as: a render target or one for
    /// unordered access.
    fn written_kind(&self) -> bool {
        self.flags & (RENDER_TARGET | UNORDERED_ACCESS) != 0 && self.flags & DEPTH_STENCIL == 0
    }

    /// The backend's description of it; `None` for formats or shapes the host does not know.
    pub fn desc(&self) -> Option<TextureDesc> {
        let depth = self.flags & DEPTH_STENCIL != 0;
        let mut format = format(self.format)?;
        // A typeless 32-bit float is a depth target when the texture is one.
        if depth && format == Format::R32Float {
            format = Format::D32Float;
        }
        if depth && format == Format::R16Unorm {
            format = Format::D16Unorm;
        }
        let (dim, d) = match self.dimension {
            Dimension::Tex3d => (TexDim::D3, self.depth_or_layers as usize),
            _ if self.depth_or_layers > 1 => (TexDim::D2Array, self.depth_or_layers as usize),
            _ => (TexDim::D2, 1),
        };
        Some(TextureDesc {
            dim,
            format,
            width: self.width as usize,
            height: self.height.max(1) as usize,
            depth_or_layers: d,
            mips: self.layout.mips.len().max(1),
            render_target: self.render_target(),
            unordered_access: self.flags & UNORDERED_ACCESS != 0,
            shader_resource: self.flags & DENY_SHADER_RESOURCE == 0,
        })
    }

    /// Top mip levels left off the host texture (0 or 1; see [`drop_top_mip`]).
    pub fn dropped_levels(&self) -> usize {
        dropped_levels(
            drop_top_mip_levels(),
            self.render_target() || self.flags & UNORDERED_ACCESS != 0,
            self.dimension == Dimension::Tex3d,
            self.layout.mips.len(),
            self.width.max(self.height),
        )
    }

    /// [`Self::desc`] without the dropped top levels: what the host texture is made as.
    pub fn host_desc(&self) -> Option<TextureDesc> {
        self.host_desc_with(self.dropped_levels())
    }

    /// [`Self::desc`] without its top `n` levels.
    pub fn host_desc_without(&self, n: usize) -> Option<TextureDesc> {
        self.host_desc_with(n)
    }

    /// Host texture description matching `self`, leaving `dropped` leading mips off (minimum 1
    /// host mip).
    pub fn host_desc_with(&self, dropped: usize) -> Option<TextureDesc> {
        let mut desc = self.desc()?;
        let n = dropped.min(desc.mips.saturating_sub(1));
        desc.width = (desc.width >> n).max(1);
        desc.height = (desc.height >> n).max(1);
        desc.mips -= n;
        Some(desc)
    }

}

/// Approximate Metal allocation size in bytes for `desc` across all mip levels and slices.
pub(super) fn host_texture_bytes(desc: &TextureDesc) -> u64 {
    let (block, bytes) = desc.format.block();
    // Depth+stencil's host footprint is the depth plane only (stencil is separate).
    let block_bytes = if matches!(desc.format, Format::D32FloatS8) { 5 } else { bytes as u64 };
    let mips = desc.mips.max(1);
    let (slices, depth_base) = match desc.dim {
        TexDim::D3 => (1usize, desc.depth_or_layers.max(1)),
        TexDim::D2Array => (desc.depth_or_layers.max(1), 1usize),
        TexDim::D2 => (1usize, 1usize),
    };
    let mut per_slice = 0u64;
    for mip in 0..mips {
        let w = (desc.width >> mip).max(1);
        let h = (desc.height >> mip).max(1);
        let d = (depth_base >> mip).max(1) as u64;
        let bw = w.div_ceil(block) as u64;
        let bh = h.div_ceil(block) as u64;
        per_slice = per_slice.saturating_add(bw * bh * block_bytes * d);
    }
    per_slice.saturating_mul(slices as u64)
}

/// Largest side (texels) from which a sampled texture loses its top level under [`drop_top_mip`].
const DROP_TOP_MIP_MIN_SIDE: u32 = 1024;
/// Largest side (texels) from which, with `VICTORY_TEXTURE_DROP_TOP_MIP=2`, a second level goes too.
const DROP_SECOND_MIP_MIN_SIDE: u32 = 4096;

/// `VICTORY_TEXTURE_DROP_TOP_MIP=<n>` (off by default): large sampled textures are made on the host
/// without their top levels, for hosts whose unified memory cannot hold the title's full set (an
/// iPad's ~9 GiB before it swaps). `1`: the top level of textures whose larger side is at least
/// 1024 texels (about 75% of each one's memory). `2`: also a second level of those at least 4096
/// (about 94% of each of those). **Cannot meet pixel parity** with the flag off: those levels are
/// what close-up / explicit-LOD / culling samples read. Prefer the texture byte budget and
/// unmapped-leading-mip trim for memory without a wrong picture. Render targets, UAV and 3D
/// textures are never touched; `VICTORY_COPY_FULL` restores full levels when a GPU copy names one.
pub fn drop_top_mip_levels() -> usize {
    #[cfg(test)]
    if DROP_TOP_MIP_FORCED.with(std::cell::Cell::get) {
        return 1;
    }
    static LEVELS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LEVELS.get_or_init(|| match std::env::var("VICTORY_TEXTURE_DROP_TOP_MIP").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! { static DROP_TOP_MIP_FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// Force [`drop_top_mip_levels`] to 1 on this thread until the guard drops (pr437real test helper).
#[cfg(all(test, target_os = "macos"))]
pub(super) fn force_drop_top_mip() -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DROP_TOP_MIP_FORCED.with(|f| f.set(false));
        }
    }
    DROP_TOP_MIP_FORCED.with(|f| f.set(true));
    Guard
}

/// Levels to leave off a sampled-only 2D texture, given the setting (0 to 2): one when it is
/// large and has a level below its top, two when the setting allows it and it is very large with
/// two levels below its top. A texture always keeps at least one level.
fn dropped_levels(setting: usize, written_by_gpu: bool, volume: bool, mips: usize, largest_side: u32) -> usize {
    if setting == 0 || written_by_gpu || volume {
        return 0;
    }
    if setting >= 2 && mips >= 3 && largest_side >= DROP_SECOND_MIP_MIN_SIDE {
        2
    } else {
        usize::from(mips >= 2 && largest_side >= DROP_TOP_MIP_MIN_SIDE)
    }
}

/// Number of leading title mip levels (`dropped_levels()` or more) that should be left off `info`
/// right now because leading fine mips above the tail have zero mapped pages in `pools`. Outside
/// pools (`!pools.any_mapped(memory, size)`), falls back to `info.dropped_levels()`.
pub(super) fn unmapped_leading_mips(info: &TextureInfo, pools: &PoolTable) -> usize {
    let floor = info.dropped_levels();
    let Some(desc) = info.desc() else {
        return floor;
    };
    if info.render_target()
        || desc.format.is_depth()
        || info.flags & UNORDERED_ACCESS != 0
        || info.dimension == Dimension::Tex3d
        || !info.layout.addressable()
        || desc.mips < 2
        || !pools.any_mapped(info.memory as u64, info.size as u64)
    {
        return floor;
    }
    let slices = info.layout.slices.max(1) as usize;
    let slice_size = info.layout.slice_size as usize;
    let limit = info.layout.first_tail_mip.min(desc.mips as u32 - 1);
    let mut unmapped = 0usize;
    for mip in 0..limit {
        let mip_start = info.layout.mips[mip as usize].offset as usize;
        let mip_end = if mip > 0 {
            info.layout.mips[mip as usize - 1].offset as usize
        } else {
            slice_size
        };
        if mip_start >= mip_end {
            break;
        }
        let len = (mip_end - mip_start) as u64;
        let mapped = (0..slices).any(|s| {
            pools.any_mapped(info.memory as u64 + (s * slice_size + mip_start) as u64, len)
        });
        if mapped {
            break;
        }
        unmapped += 1;
    }
    unmapped.max(floor).min(desc.mips - 1)
}

/// A view's title mip range `(first, count)` on a host texture made without its top `dropped`
/// levels (`host_mips` left): the same levels where they exist, else the nearest host level.
pub fn host_mip_range(first: usize, count: usize, dropped: usize, host_mips: usize) -> (usize, usize) {
    if dropped == 0 || host_mips == 0 {
        return (first, count);
    }
    let end = (first + count.max(1)).saturating_sub(dropped).clamp(1, host_mips);
    let start = first.saturating_sub(dropped).min(end - 1);
    (start, end - start)
}

/// Uploads and change probes must see the same bytes, including across holes in title memory.
/// False if they could not be read at once (a hole: zeros there). When `known_partial` says an
/// earlier whole read of this texture met an unmapped or protected range, skips the initial
/// whole-range kernel read that would copy the readable prefix and then fail at the hole, and
/// returns `true` again once every page is readable.
fn read_texture_bytes_known(at: *const u8, out: &mut [u8], known_partial: bool) -> bool {
    #[cfg(target_os = "macos")]
    return read_texture_chunk(
        at,
        out,
        known_partial,
        super::safe_read,
        victory_platform::mem::next_region,
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = known_partial;
        let read = super::safe_read(at, out);
        if !read {
            out.fill(0);
        }
        read
    }
}

#[cfg(target_os = "macos")]
fn read_texture_chunk(
    at: *const u8,
    out: &mut [u8],
    known_partial: bool,
    mut read: impl FnMut(*const u8, &mut [u8]) -> bool,
    mut next_region: impl FnMut(usize) -> Option<victory_platform::mem::Region>,
) -> bool {
    use victory_platform::mem::{Protect, page_size};

    if out.is_empty() {
        return true;
    }
    let base = at.addr();
    let page = page_size();
    let single_page = out.len() <= page - base % page;
    if (!known_partial || single_page) && read(at, out) {
        return true;
    }
    if single_page {
        out.fill(0);
        return false;
    }
    let Some(end) = base.checked_add(out.len()) else {
        out.fill(0);
        return false;
    };
    let mut flush_readable = |start: usize, stop: usize, out: &mut [u8], whole: &mut bool| {
        if start >= stop {
            return;
        }
        if !read(start as *const u8, &mut out[start - base..stop - base]) {
            *whole = false;
            // The mapping may have changed after the query. Salvage this span page by page.
            let mut pos = start;
            while pos < stop {
                let n = (page - pos % page).min(stop - pos);
                let part = &mut out[pos - base..pos - base + n];
                if !read(pos as *const u8, part) {
                    part.fill(0);
                }
                pos += n;
            }
        }
    };
    let mut cur = base;
    let mut whole = true;
    let mut run_start: Option<usize> = None;
    while cur < end {
        let Some(region) = next_region(cur) else {
            break;
        };
        let start = cur.max(region.base);
        let stop = end.min(region.base.saturating_add(region.len));
        if start >= stop {
            break;
        }
        if cur < start {
            if let Some(rs) = run_start.take() {
                flush_readable(rs, cur, out, &mut whole);
            }
            out[cur - base..start - base].fill(0);
            whole = false;
        }
        if region.protect.0 & Protect::READ.0 == 0 {
            if let Some(rs) = run_start.take() {
                flush_readable(rs, start, out, &mut whole);
            }
            out[start - base..stop - base].fill(0);
            whole = false;
        } else if run_start.is_none() {
            run_start = Some(start);
        }
        cur = stop;
    }
    if let Some(rs) = run_start.take() {
        flush_readable(rs, cur, out, &mut whole);
    }
    if cur < end {
        out[cur - base..].fill(0);
        whole = false;
    }
    whole
}

/// Default prepare uses `safe_read` (unmap mid-read without TITLE). `VICTORY_MAPPED_READ` pins
/// via `mapped_read::read_whole`; `VICTORY_TEX_READ_DIRECT` alone uses gen fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TexReadDirectMode {
    Off,
    Use,
    Check,
}

fn tex_read_direct_mode() -> TexReadDirectMode {
    static MODE: std::sync::OnceLock<TexReadDirectMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        // `VICTORY_MAPPED_READ` extends the same idea (host-map direct reads) to remirror too;
        // for prepare it prefers the no-zero-fill whole-map path below.
        if matches!(
            std::env::var("VICTORY_MAPPED_READ").ok().as_deref(),
            Some("check")
        ) {
            return TexReadDirectMode::Check;
        }
        if matches!(
            std::env::var("VICTORY_MAPPED_READ").ok().as_deref(),
            Some(v) if v != "" && v != "0"
        ) {
            return TexReadDirectMode::Use;
        }
        match std::env::var("VICTORY_TEX_READ_DIRECT").ok().as_deref() {
            None | Some("" | "0") => TexReadDirectMode::Off,
            Some("check") => TexReadDirectMode::Check,
            Some(_) => TexReadDirectMode::Use,
        }
    })
}

fn read_span_safe(span_at: usize, dst: &mut [u8]) -> bool {
    if super::safe_read(span_at as *const u8, dst) {
        true
    } else {
        let _ = read_texture_bytes_known(span_at as *const u8, dst, true);
        false
    }
}

/// Direct copy of a PoolTable-mapped title span. Caller rechecks generation after the whole read.
fn read_span_direct(span_at: usize, dst: &mut [u8]) -> bool {
    // SAFETY: span_at..+dst.len() was listed as mapped; generation fail-closed after the pass.
    unsafe {
        std::ptr::copy_nonoverlapping(span_at as *const u8, dst.as_mut_ptr(), dst.len());
    }
    true
}

fn read_mapped_safe(memory: &PoolTable, at: usize, out: &mut [u8]) -> Option<bool> {
    memory.read_mapped_with(at, out, read_span_safe)
}

/// Direct path: memcpy mapped spans; `None` means fail closed to `safe_read` (generation moved
/// or no pool mapping). With `VICTORY_MAPPED_READ`, only via [`mapped_read::read_whole`] (pin).
fn read_mapped_direct(memory: &PoolTable, at: usize, out: &mut [u8]) -> Option<bool> {
    if super::mapped_read::wanted() {
        return super::mapped_read::read_whole(memory, at, out);
    }
    let before = memory.generation();
    let whole = memory.read_mapped_with(at, out, read_span_direct)?;
    direct_accept(memory, before, whole)
}

fn direct_accept(memory: &PoolTable, before: u64, whole: bool) -> Option<bool> {
    if memory.generation() != before {
        None
    } else {
        Some(whole)
    }
}

/// Reads `[at, at + out.len())` of title memory: coalescing mapped spans through [`PoolTable`]
/// first when a pool backs the range (one fault-checked `safe_read` per contiguous mapped span and
/// zero syscalls over unmapped fine-mip holes), else through [`read_texture_bytes_known`].
///
/// `VICTORY_TEX_READ_DIRECT=1`: memcpy mapped spans (no `mach_vm_read_overwrite`); generation
/// change fails closed to `safe_read`. `=check`: both paths; mismatch keeps safe bytes.
fn read_bytes(memory: Option<&PoolTable>, at: usize, out: &mut [u8], known_partial: bool) -> bool {
    #[cfg(target_os = "macos")]
    if super::title_tex_release::wanted() {
        // Host reader gate (detile / Job::read / texture scan / probes): restore before touch.
        super::title_tex_release::ensure_present(at, out.len());
    }
    let Some(memory) = memory else {
        return read_texture_bytes_known(at as *const u8, out, known_partial);
    };
    match tex_read_direct_mode() {
        TexReadDirectMode::Off => {
            if let Some(whole) = read_mapped_safe(memory, at, out) {
                return whole;
            }
        }
        TexReadDirectMode::Use => {
            if let Some(whole) = read_mapped_direct(memory, at, out) {
                return whole;
            }
            if let Some(whole) = read_mapped_safe(memory, at, out) {
                return whole;
            }
        }
        TexReadDirectMode::Check => {
            // MAPPED_READ=check implies this arm: compare under one pin with a stable re-read so a
            // title write between two unpinned passes is not reported as a stale-view bug.
            if super::mapped_read::wanted() {
                if let Some(whole) = super::mapped_read::check_read_whole(memory, at, out) {
                    return whole;
                }
            } else {
                let mut direct_buf = vec![0u8; out.len()];
                let safe = read_mapped_safe(memory, at, out);
                let direct = read_mapped_direct(memory, at, &mut direct_buf);
                match (safe, direct) {
                    (Some(sw), Some(dw)) => {
                        if out != direct_buf.as_slice() || sw != dw {
                            // Stable re-read before treating as real mismatch (compare race).
                            let mut safe2 = vec![0u8; out.len()];
                            let mut direct2 = vec![0u8; out.len()];
                            let s2 = read_mapped_safe(memory, at, &mut safe2);
                            let d2 = read_mapped_direct(memory, at, &mut direct2);
                            if s2 == Some(true) && d2 == Some(true) && safe2 == direct2 {
                                out.copy_from_slice(&safe2);
                                return true;
                            }
                            tracing::error!(
                                at = format_args!("{at:#x}"),
                                len = out.len(),
                                "VICTORY_TEX_READ_DIRECT=check mismatch; using safe_read"
                            );
                            if let Some(true) = s2 {
                                out.copy_from_slice(&safe2);
                                return true;
                            }
                        }
                        return sw;
                    }
                    (Some(sw), None) => {
                        tracing::error!(
                            at = format_args!("{at:#x}"),
                            "VICTORY_TEX_READ_DIRECT=check direct failed closed; using safe_read"
                        );
                        return sw;
                    }
                    (None, _) => {}
                }
            }
        }
    }
    read_texture_bytes_known(at as *const u8, out, known_partial)
}

/// Reads `len` bytes of title memory (zeros where it cannot be read: a page the title never mapped).
pub fn read_memory(at: *const u8, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let _ = read_into(None, at as usize, &mut out, false);
    out
}

/// Fills `out` from title memory at `at`, with zeros where it cannot be read; whether some of it
/// could not be read at once (`VICTORY_TRACE_TEXTURE_SYNC=1` counts those textures).
fn read_into(memory: Option<&PoolTable>, at: usize, out: &mut [u8], known_partial: bool) -> bool {
    !read_bytes(memory, at, out, known_partial)
}

/// Host texels as title memory holds them: the reverse of [`to_host`].
fn from_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        for t in texels.as_chunks_mut::<2>().0 {
            *t = u16::from_le_bytes(*t).rotate_right(4).to_le_bytes();
        }
    }
}

/// Title texels as the host format holds them: DXGI `B4G4R4A4_UNORM` (115) has blue in the low
/// nibble and alpha in the top one, Metal's `ABGR4Unorm` alpha low and red top. The host's own
/// writes and reads agree with each other, so only bytes from title memory are converted.
pub fn to_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        for t in texels.as_chunks_mut::<2>().0 {
            *t = u16::from_le_bytes(*t).rotate_left(4).to_le_bytes();
        }
    }
}

/// One mip of one slice, detiled: what `ResourceBackend::upload_texture` takes.
struct Level {
    mip: usize,
    slice: usize,
    texels: Vec<u8>,
    row: usize,
    slice_pitch: usize,
}

fn is_all_zero(bytes: &[u8]) -> bool {
    let (chunks, tail) = bytes.as_chunks::<64>();
    chunks.iter().all(|&c| c == [0u8; 64]) && tail.iter().all(|&b| b == 0)
}

/// `VICTORY_GPU_DETILE=0`: CPU `Layout::detile` + `replaceRegion`. Default on: plan
/// [`Layout::runs`] and let the backend copy from wrapped title pages.
fn gpu_detile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GPU_DETILE").as_deref() != Ok("0"))
}

/// `VICTORY_TEXTURE_DIRTY=0`: probe every hot/blank key. Default on: skip probes whose
/// title range is outside [`PoolTable`] dirty ranges (and write-watch clean when armed).
fn texture_dirty_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEXTURE_DIRTY").as_deref() != Ok("0"))
}

/// Whether a probe must read this texture: pool dirty overlaps, or write-watch says dirty /
/// unarmed. Pool-clean + write-clean (or no write oracle) ⇒ skip — scanner covers residual
/// in-place writes when the write oracle is off.
fn probe_needed(
    dirty: &super::memory::DirtyRanges,
    skip: &super::change_proportional::TextureSkip,
    key: usize,
    base: usize,
    size: usize,
) -> bool {
    if !texture_dirty_on() {
        return true;
    }
    let end = base.saturating_add(size);
    if dirty.overlaps(base, end) {
        return true;
    }
    if skip.active() {
        return !skip.skip_clean(key, base, size);
    }
    false
}

/// Pool / write-watch already prove the title range changed (or is first upload). The content
/// hash exists only to *detect* that; when the dirty oracle is live, prepare skips the read.
fn dirty_proven(
    dirty: &super::memory::DirtyRanges,
    skip: &super::change_proportional::TextureSkip,
    key: usize,
    base: usize,
    size: usize,
    first_upload: bool,
) -> bool {
    first_upload || probe_needed(dirty, skip, key, base, size)
}

/// Stamp used as `last`/`seen` when prepare uploads from a dirty-proven GPU wrap without hashing.
/// Scanner skip-clean (pool/write) stops re-dirty loops against this non-content id.
fn dirty_upload_stamp(key: usize, serial: u64, uploads: u64) -> ContentHash {
    ContentHash(
        0xD1B7_4554_u64.wrapping_mul(0x9E37_79B1_85EB_CA87) ^ (key as u64).rotate_left(17),
        serial.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ uploads.wrapping_mul(0x1656_67B1_19E3_779F),
    )
}

/// Whether prepare can skip the CPU read+hash: dirty oracle or scanner `seen` already proves
/// change, and the GPU wrap path does not need the tiled bytes. Floor (must hash): flag off,
/// DXGI 115, no pool resolve, CPU detile.
fn can_skip_hash_read(format: u32, wrap: bool) -> bool {
    texture_dirty_on() && gpu_detile_on() && format != 115 && wrap
}

/// One mip/slice to copy from a wrapped tiled buffer (`Layout::runs`).
struct GpuLevel {
    mip: usize,
    slice: usize,
    runs: Vec<(usize, usize, usize)>,
    row: usize,
    slice_pitch: usize,
    linear_len: usize,
}

/// `VICTORY_DETILE_RUN_CACHE=0`: re-walk `Layout::runs` every upload. Default on: cache runs by
/// layout fingerprint so dirty-proven GPU plans do not re-walk the swizzle every frame.
fn detile_run_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DETILE_RUN_CACHE").as_deref() != Ok("0"))
}

fn layout_run_fingerprint(layout: &Layout) -> u64 {
    let d = &layout.desc;
    let dim = match d.dimension {
        Dimension::Tex1d => 1u64,
        Dimension::Tex2d => 2,
        Dimension::Tex3d => 3,
    };
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for x in [
        d.width as u64,
        d.height as u64,
        d.depth as u64,
        d.mips as u64,
        d.element_bytes as u64,
        d.samples as u64,
        d.block as u64,
        d.swizzle.0 as u64,
        dim,
        layout.size,
        layout.slices as u64,
        layout.first_tail_mip as u64,
    ] {
        h ^= x;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

fn cached_runs(
    layout: &Layout,
    mip: u32,
    slice: u32,
    linear_len: usize,
    row: usize,
    slice_pitch: usize,
) -> Result<Vec<(usize, usize, usize)>, victory_formats::texture::Error> {
    if !detile_run_cache_on() {
        return layout.runs(mip, slice, linear_len, row, slice_pitch);
    }
    type Key = (u64, u32, u32, usize, usize, usize);
    type Cache = std::collections::HashMap<Key, std::sync::Arc<Vec<(usize, usize, usize)>>>;
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Cache>> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(Cache::new()));
    let key = (layout_run_fingerprint(layout), mip, slice, linear_len, row, slice_pitch);
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return Ok((*hit).clone());
    }
    let runs = layout.runs(mip, slice, linear_len, row, slice_pitch)?;
    let arc = std::sync::Arc::new(runs);
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, arc.clone());
    Ok((*arc).clone())
}

/// Optional tiled bytes: when present, skip never-uploaded all-zero fine mips (same as CPU).
fn detile_gpu_plan(
    layout: &Layout,
    dimension: Dimension,
    tiled_len: usize,
    uploaded_mips: u32,
    skip: usize,
    tiled: Option<&[u8]>,
) -> (Vec<GpuLevel>, u32, Result<(), String>) {
    if !layout.addressable() {
        return (
            Vec::new(),
            0,
            Err(format!(
                "detile mip 0 slice 0: {:?}",
                victory_formats::texture::Error::Unsupported
            )),
        );
    }
    let slices = if dimension == Dimension::Tex3d { 1 } else { layout.slices };
    let n = layout.desc.element_bytes as usize;
    let slice_size = layout.slice_size as usize;
    let mut levels = Vec::new();
    let mut detiled_mips = 0u32;
    for mip in skip as u32..layout.mips.len() as u32 {
        let bit = if mip < 32 { 1u32 << mip } else { 0 };
        if let Some(tiled) = tiled {
            if bit != 0 && uploaded_mips & bit == 0 && mip < layout.first_tail_mip {
                let mip_start = layout.mips[mip as usize].offset as usize;
                let mip_end = if mip > 0 {
                    layout.mips[mip as usize - 1].offset as usize
                } else {
                    slice_size
                };
                let zero_across_slices = mip_start <= mip_end
                    && (0..layout.slices as usize).all(|s| {
                        let base = s * slice_size;
                        tiled
                            .get(base + mip_start..base + mip_end)
                            .is_some_and(is_all_zero)
                    });
                if zero_across_slices {
                    continue;
                }
            }
        }
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        let linear_len = slice_pitch * depth;
        for slice in 0..slices {
            match cached_runs(layout, mip, slice, linear_len, row, slice_pitch) {
                Ok(runs) => {
                    if runs.iter().any(|&(t, _, len)| t.saturating_add(len) > tiled_len) {
                        return (
                            levels,
                            detiled_mips,
                            Err(format!("detile mip {mip} slice {slice}: tiled run past size")),
                        );
                    }
                    levels.push(GpuLevel {
                        mip: mip as usize - skip,
                        slice: slice as usize,
                        runs,
                        row,
                        slice_pitch,
                        linear_len,
                    });
                }
                Err(e) => {
                    return (levels, detiled_mips, Err(format!("detile mip {mip} slice {slice}: {e:?}")));
                }
            }
        }
        detiled_mips |= bit;
    }
    (levels, detiled_mips, Ok(()))
}

/// Detiles the mips of `tiled` needed to bring a host texture up to date. Mips whose bit in
/// `uploaded_mips` (`mip < 32`) is still clear sit at zero in the fresh host texture, so non-tail
/// mips whose tiled bytes are all zero (unmapped fine mips of a streamed texture) skip staging
/// allocation, CPU detile, and `upload_texture`.
/// `skip`: top levels the host texture was made without ([`TextureInfo::dropped_levels`]); title
/// level `m` becomes host level `m - skip` and the skipped ones are not detiled.
fn detile_changed(
    layout: &Layout,
    dimension: Dimension,
    format: u32,
    tiled: &[u8],
    uploaded_mips: u32,
    skip: usize,
) -> (Vec<Level>, u32, Result<(), String>) {
    if !layout.addressable() {
        return (
            Vec::new(),
            0,
            Err(format!(
                "detile mip 0 slice 0: {:?}",
                victory_formats::texture::Error::Unsupported
            )),
        );
    }
    let slices = if dimension == Dimension::Tex3d { 1 } else { layout.slices };
    let n = layout.desc.element_bytes as usize;
    let slice_size = layout.slice_size as usize;
    let mut levels = Vec::new();
    let mut detiled_mips = 0u32;
    for mip in skip as u32..layout.mips.len() as u32 {
        let bit = if mip < 32 { 1u32 << mip } else { 0 };
        if bit != 0 && uploaded_mips & bit == 0 && mip < layout.first_tail_mip {
            let mip_start = layout.mips[mip as usize].offset as usize;
            let mip_end = if mip > 0 {
                layout.mips[mip as usize - 1].offset as usize
            } else {
                slice_size
            };
            let zero_across_slices = mip_start <= mip_end
                && (0..layout.slices as usize).all(|s| {
                    let base = s * slice_size;
                    tiled
                        .get(base + mip_start..base + mip_end)
                        .is_some_and(is_all_zero)
                });
            if zero_across_slices {
                continue;
            }
        }
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        for slice in 0..slices {
            let mut texels = vec![0u8; slice_pitch * depth];
            if let Err(e) = layout.detile(tiled, mip, slice, &mut texels, row, slice_pitch) {
                return (levels, detiled_mips, Err(format!("detile mip {mip} slice {slice}: {e:?}")));
            }
            to_host(format, &mut texels);
            levels.push(Level { mip: mip as usize - skip, slice: slice as usize, texels, row, slice_pitch });
        }
        detiled_mips |= bit;
    }
    (levels, detiled_mips, Ok(()))
}

/// Detiles every mip of every slice of `tiled` (a texture's whole memory): the levels detiled,
/// and the error that stopped it short if one did.
/// `skip` as for [`detile_changed`].
fn detile(layout: &Layout, dimension: Dimension, format: u32, tiled: &[u8], skip: usize) -> (Vec<Level>, Result<(), String>) {
    let (levels, _, result) = detile_changed(layout, dimension, format, tiled, u32::MAX, skip);
    (levels, result)
}

fn upload_levels<B: ResourceBackend>(backend: &B, tex: &B::Texture, levels: &[Level]) {
    for l in levels {
        backend.upload_texture(tex, l.mip, l.slice, &l.texels, l.row, l.slice_pitch);
    }
}

/// Detiles every mip of every slice of `tiled` (the texture's whole memory) into `tex`.
pub fn upload<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &[u8],
) -> Result<(), String> {
    upload_from(backend, tex, info, tiled, 0)
}

/// [`upload`] into a host texture made without the title's top `skip` levels.
pub fn upload_from<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &[u8],
    skip: usize,
) -> Result<(), String> {
    let (levels, result) = detile(&info.layout, info.dimension, info.format, tiled, skip);
    upload_levels(backend, tex, &levels);
    result
}

/// The reverse of [`upload`]: every mip of every slice of `tex`, retiled into `tiled` (the
/// texture's whole memory; bytes between subresources stay as they are).
pub(super) fn download<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &mut [u8],
) -> Result<(), String> {
    let layout = &info.layout;
    let slices = if info.dimension == Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    let n = layout.desc.element_bytes as usize;
    for mip in 0..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        let mut linear = vec![0u8; slice_pitch * depth];
        for slice in 0..slices {
            backend.read_texture(tex, mip as usize, slice as usize, &mut linear, row, slice_pitch);
            from_host(info.format, &mut linear);
            layout
                .tile(tiled, mip, slice, &linear, row, slice_pitch)
                .map_err(|e| format!("tile mip {mip} slice {slice}: {e:?}"))?;
        }
    }
    Ok(())
}

/// The largest texture copied back (the ocean maps are small; a guess until a world run's
/// "copied back" lines show what is written).
const BACK_LIMIT: usize = 4 << 20;

/// Textures compute work wrote, to be copied back into title memory once it completes
/// (`VICTORY_TEXTURE_BACK=1`). Host textures are the GPU's own, so without this the title's CPU
/// reads what was there before (VIctory-macOS issue #46: boats sink).
///
/// shortcut: copied back before a fence value is shown to the title; a title that instead polls a
/// label the GPU writes into memory may read a frame late.
pub(super) struct Back<B: PresentBackend + super::host::DescriptorBackend> {
    /// A fence of ours per title queue, and the last value queued on it.
    fences: HashMap<usize, (Rc<B::Fence>, u64)>,
    /// Submissions not yet copied back: reached when the fence has the value.
    pending: Vec<(Rc<B::Fence>, u64, Vec<usize>)>,
    /// Textures already logged.
    logged: std::collections::HashSet<usize>,
}

impl<B: PresentBackend + super::host::DescriptorBackend> Default for Back<B> {
    fn default() -> Self {
        Back {
            fences: HashMap::new(),
            pending: Vec::new(),
            logged: Default::default(),
        }
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Back<B> {
    #[cfg(target_os = "macos")]
    pub(super) fn has_pending(&self) -> bool { !self.pending.is_empty() }

    /// The signal the next work of title queue `key` carries (`None` with copy-back off): in the
    /// work's own command buffer, so it does not hang on the order command buffers complete in.
    pub(super) fn next(&mut self, host: &NativeHost<B>, key: usize) -> Option<(Rc<B::Fence>, u64)> {
        if !host.collecting_written() {
            return None;
        }
        let (fence, value) = match self.fences.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => match host.backend.create_fence(0) {
                Ok(f) => e.insert((Rc::new(f), 0)),
                Err(error) => {
                    tracing::warn!(%error, "no fence to copy textures back by");
                    return None;
                }
            },
        };
        *value += 1;
        Some((fence.clone(), *value))
    }

    /// That work went to the GPU: if it wrote textures, they are copied back once `signal` is
    /// reached.
    pub(super) fn submitted(&mut self, host: &NativeHost<B>, signal: Option<(Rc<B::Fence>, u64)>) {
        let written = host.take_written();
        if let Some((fence, value)) = signal
            && !written.is_empty()
        {
            self.pending.push((fence, value, written));
        }
    }
}

/// 128-bit change-detection fingerprint (not a cache key; those stay BLAKE3).
/// Four independent multiply-shift lanes / 32-byte stripes (XXH64-shaped, no crate).
/// Consumers trust equality with no byte re-check (`Job::read`, `scan_round`, probes/`last`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct ContentHash(u64, u64);

/// Incremental [`ContentHash`] (chunked `update`s match one whole-buffer hash).
struct ContentHasher {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    n: u64,
    buf: [u8; 32],
    filled: usize,
}

impl ContentHasher {
    // XXH64 primes (public-domain algorithm shape; not the xxhash crate).
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    fn new() -> Self {
        Self {
            a: Self::P1.wrapping_add(Self::P2),
            b: Self::P2,
            c: 0,
            d: Self::P1.wrapping_neg(),
            n: 0,
            buf: [0; 32],
            filled: 0,
        }
    }

    #[inline(always)]
    fn load8(p: &[u8]) -> u64 {
        u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]])
    }

    #[inline(always)]
    fn round0(input: u64) -> u64 {
        input.wrapping_mul(Self::P2).rotate_left(31).wrapping_mul(Self::P1)
    }

    #[inline(always)]
    fn merge(acc: u64, lane: u64) -> u64 {
        (acc ^ Self::round0(lane)).wrapping_mul(Self::P1).wrapping_add(Self::P4)
    }

    #[inline(always)]
    fn avalanche(mut x: u64) -> u64 {
        x ^= x >> 33;
        x = x.wrapping_mul(Self::P2);
        x ^= x >> 29;
        x = x.wrapping_mul(Self::P3);
        x ^= x >> 32;
        x
    }

    #[inline(always)]
    fn consume_stripe(&mut self, s: &[u8; 32]) {
        let w0 = Self::load8(&s[0..8]);
        let w1 = Self::load8(&s[8..16]);
        let w2 = Self::load8(&s[16..24]);
        let w3 = Self::load8(&s[24..32]);
        self.a = self.a.wrapping_add(w0.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
        self.b = self.b.wrapping_add(w1.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
        self.c = self.c.wrapping_add(w2.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
        self.d = self.d.wrapping_add(w3.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
        self.n = self.n.wrapping_add(32);
    }

    fn update(&mut self, mut data: &[u8]) {
        if self.filled > 0 {
            let need = 32 - self.filled;
            let take = need.min(data.len());
            self.buf[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled == 32 {
                let s = self.buf;
                self.filled = 0;
                self.consume_stripe(&s);
            }
        }
        while data.len() >= 32 {
            let w0 = Self::load8(&data[0..8]);
            let w1 = Self::load8(&data[8..16]);
            let w2 = Self::load8(&data[16..24]);
            let w3 = Self::load8(&data[24..32]);
            self.a = self.a.wrapping_add(w0.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
            self.b = self.b.wrapping_add(w1.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
            self.c = self.c.wrapping_add(w2.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
            self.d = self.d.wrapping_add(w3.wrapping_mul(Self::P2)).rotate_left(31).wrapping_mul(Self::P1);
            self.n = self.n.wrapping_add(32);
            data = &data[32..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.filled = data.len();
        }
    }

    fn finalize(self) -> ContentHash {
        let (mut lo, mut hi) = if self.n >= 32 {
            let mut lo = self
                .a
                .rotate_left(1)
                .wrapping_add(self.b.rotate_left(7))
                .wrapping_add(self.c.rotate_left(12))
                .wrapping_add(self.d.rotate_left(18));
            lo = Self::merge(lo, self.a);
            lo = Self::merge(lo, self.b);
            lo = Self::merge(lo, self.c);
            lo = Self::merge(lo, self.d);
            let hi = self.a.wrapping_add(self.b).wrapping_mul(Self::P1)
                ^ self.c.wrapping_add(self.d).wrapping_mul(Self::P4);
            (lo, hi)
        } else {
            (Self::P5, Self::P1)
        };
        let total = self.n.wrapping_add(self.filled as u64);
        lo = lo.wrapping_add(total);
        hi = hi.wrapping_add(total.wrapping_mul(Self::P2));

        let mut rem = &self.buf[..self.filled];
        while rem.len() >= 8 {
            let w = Self::load8(rem);
            lo ^= Self::round0(w);
            lo = lo.rotate_left(27).wrapping_mul(Self::P1).wrapping_add(Self::P4);
            hi = hi.wrapping_add(w.wrapping_mul(Self::P3));
            rem = &rem[8..];
        }
        if rem.len() >= 4 {
            let w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]) as u64;
            lo ^= w.wrapping_mul(Self::P1);
            lo = lo.rotate_left(23).wrapping_mul(Self::P2).wrapping_add(Self::P3);
            hi ^= w.wrapping_mul(Self::P4);
            rem = &rem[4..];
        }
        for &b in rem {
            lo ^= (b as u64).wrapping_mul(Self::P5);
            lo = lo.rotate_left(11).wrapping_mul(Self::P1);
            hi = hi.wrapping_add((b as u64).wrapping_mul(Self::P2));
        }
        ContentHash(Self::avalanche(lo), Self::avalanche(hi))
    }
}

fn content_hash(bytes: &[u8]) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(bytes);
    h.finalize()
}

/// Textures whose memory the scanner thread watches, and those it found changed.
///
/// Hashing every sampled texture's memory on every submission (150 ms at 170 MiB, under the
/// title lock the title's other threads wait on) made a title that streams textures slow to a
/// crawl as they accumulated. A thread of its own hashes them in rounds, off the lock, and a
/// submission only looks at the textures it marked.
/// shortcut: a change is seen one round later (a round is as long as the hashing takes, about
/// 100 ms for 150 MiB), so a texture written just before it is sampled may show its old content
/// for a few frames; a per-page write test would make that exact.
#[derive(Default)]
struct Watch {
    /// Title texture key to (address, bytes, whether it is a render target: its first sight is
    /// its baseline, not a change; which texture of that key: [`Tracked::serial`]).
    entries: HashMap<usize, (usize, usize, bool, u64)>,
    /// The pool table of the title host that realized each watched texture, so pool-backed scans
    /// read in userspace rather than trapping into Mach VM per page.
    pools: HashMap<usize, Arc<PoolTable>>,
    dirty: std::collections::HashSet<usize>,
    /// The hash of each texture's memory as last read whole, by the scanner or by a submission.
    /// What a submission read, the host texture holds: the scanner does not report it again (it
    /// used to report every new texture and every write a probe had caught already, and each
    /// report is the whole texture read once more).
    seen: HashMap<usize, ContentHash>,
    /// Textures whose last whole read met an unmapped or protected range (fine mips not mapped yet).
    partial: std::collections::HashSet<usize>,
    /// Bumped whenever a submission begins or applies a whole read of a watched texture, so an
    /// in-flight scanner round that started earlier discards its older (possibly torn) hash.
    epoch: HashMap<usize, u64>,
}

impl Watch {
    /// Texture `key` is gone. Its hash goes with it: the key (an object's address, a placement)
    /// names another texture later, and a render target compared with the old one's hash had
    /// its memory uploaded over what was drawn into it.
    fn released(&mut self, key: usize) {
        self.entries.remove(&key);
        self.pools.remove(&key);
        self.dirty.remove(&key);
        self.seen.remove(&key);
        self.partial.remove(&key);
        self.epoch.remove(&key);
    }
}

type Watched = std::sync::Mutex<Option<Watch>>;

static WATCH: Watched = std::sync::Mutex::new(None);

fn watch<R>(f: impl FnOnce(&mut Watch) -> R) -> R {
    watch_in(&WATCH, f)
}

fn watch_in<R>(watched: &Watched, f: impl FnOnce(&mut Watch) -> R) -> R {
    f(watched.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// `VICTORY_SCAN_RESIDENT=1|check`: skip hashing textures whose title pages are not yet resident
/// (`mincore`), so the scanner does not fault never-touched pool pages into the footprint. Off by
/// default. `=check`: still full-read (fail closed); counts would-skip as `scan_check_mismatch`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScanResidentMode {
    Off,
    Use,
    Check,
}

fn scan_resident_mode() -> ScanResidentMode {
    #[cfg(test)]
    if let Some(m) = SCAN_RESIDENT_FORCE.with(|f| f.get()) {
        return m;
    }
    static MODE: std::sync::OnceLock<ScanResidentMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SCAN_RESIDENT").as_deref() {
        Ok("1") => ScanResidentMode::Use,
        Ok("check") => ScanResidentMode::Check,
        _ => ScanResidentMode::Off,
    })
}

#[cfg(test)]
thread_local! {
    static SCAN_RESIDENT_FORCE: std::cell::Cell<Option<ScanResidentMode>> =
        const { std::cell::Cell::new(None) };
}

/// Last scanner round: MiB skipped as non-resident, MiB still read, check mismatches.
static SCAN_RESIDENT_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(super) fn scan_resident_stats_mib() -> (u64, u64, u64) {
    (
        SCAN_RESIDENT_STATS[0].load(std::sync::atomic::Ordering::Relaxed),
        SCAN_RESIDENT_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        SCAN_RESIDENT_STATS[2].load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// One round of the scanner: hashes the memory of each texture `watched` lists, without holding
/// it, and marks those that changed since they were last read whole.
/// With `VICTORY_TEXTURE_DIRTY`: pool/write dirty ⇒ mark dirty with no hash; clean ⇒ skip;
/// residual in-place writes (no write oracle) still hash — the named must-hash floor.
fn scan_round(watched: &Watched, buf: &mut [u8]) {
    let list: Vec<(usize, (usize, usize, bool, u64))> = watch_in(watched, |w| {
        let Watch { entries, pools, seen, partial, epoch, .. } = w;
        pools.retain(|k, _| entries.contains_key(k));
        seen.retain(|k, _| entries.contains_key(k));
        partial.retain(|k| entries.contains_key(k));
        epoch.retain(|k, _| entries.contains_key(k));
        entries.iter().map(|(&k, &v)| (k, v)).collect()
    });
    let pool_dirty = texture_dirty_on()
        .then(|| watch_in(watched, |w| w.pools.values().next().map(|p| p.dirty())))
        .flatten();
    let write_skip = texture_dirty_on().then(super::change_proportional::TextureSkip::capture);
    let resident_mode = scan_resident_mode();
    let mut skip_bytes = 0u64;
    let mut read_bytes_n = 0u64;
    let mut check_mismatch = 0u64;
    for &(key, entry) in &list {
        let (at, size, target, _) = entry;
        if let (Some(dirty), Some(skip)) = (&pool_dirty, &write_skip) {
            let end = at.saturating_add(size);
            let pool_hit = dirty.overlaps(at, end);
            let write_hit = skip.active() && !skip.skip_clean(key, at, size);
            if pool_hit || write_hit {
                watch_in(watched, |w| {
                    if w.entries.get(&key) == Some(&entry) {
                        w.dirty.insert(key);
                    }
                });
                #[cfg(target_os = "macos")]
                super::title_tex_release::note_touched(key);
                continue;
            }
            if skip.active() {
                continue; // write oracle: clean ⇒ no read/hash
            }
            // No write oracle + pool-clean: hash residual in-place writes (must-hash floor).
        }
        // What it is compared with; `None` (skipped) if it was released since the list.
        let known = |w: &Watch| {
            (w.entries.get(&key) == Some(&entry))
                .then(|| (w.seen.get(&key).copied(), w.epoch.get(&key).copied().unwrap_or(0)))
        };
        let Some((state @ (before, _), was_partial, pool)) = watch_in(watched, |w| {
            known(w).map(|s| (s, w.partial.contains(&key), w.pools.get(&key).cloned()))
        }) else {
            continue;
        };
        let skip_nonresident = match resident_mode {
            ScanResidentMode::Off => false,
            ScanResidentMode::Use => !victory_platform::mem::pages_resident(at, size),
            ScanResidentMode::Check => {
                let would_skip = !victory_platform::mem::pages_resident(at, size);
                if would_skip {
                    // Fail closed: still read; count that Use would have skipped.
                    skip_bytes += size as u64;
                    check_mismatch += 1;
                }
                false
            }
        };
        if skip_nonresident {
            skip_bytes += size as u64;
            continue;
        }
        let mut h = ContentHasher::new();
        let mut unreadable = false;
        for off in (0..size).step_by(buf.len()) {
            let n = buf.len().min(size - off);
            unreadable |= !read_bytes(pool.as_deref(), at + off, &mut buf[..n], was_partial);
            h.update(&buf[..n]);
            scan_pace(n);
            read_bytes_n += n as u64;
        }
        let h = h.finalize();
        watch_in(watched, |w| {
            // Released, or begun/applied by a submission while it was hashed here: this reading is
            // the older one, and the next round compares with the submission's.
            if known(w) != Some(state) {
                return;
            }
            if unreadable {
                w.partial.insert(key);
            } else {
                w.partial.remove(&key);
            }
            w.seen.insert(key, h);
            if before != Some(h) && !(target && before.is_none()) {
                w.dirty.insert(key);
            }
        });
    }
    SCAN_RESIDENT_STATS[0].store(skip_bytes >> 20, std::sync::atomic::Ordering::Relaxed);
    SCAN_RESIDENT_STATS[1].store(read_bytes_n >> 20, std::sync::atomic::Ordering::Relaxed);
    SCAN_RESIDENT_STATS[2].store(check_mismatch, std::sync::atomic::Ordering::Relaxed);
}

/// `VICTORY_TEXTURE_SCAN_MBPS=<n>`: the scanner reads at most `n` MiB of title memory a second
/// (unset or 0: as fast as it can, as before). The scanner touches every watched texture's
/// memory each round; on a Mac near its memory limit that keeps pulling the title's cold texture
/// pages back out of the compressor. With a limit, a write to a texture that is neither hot nor
/// blank is seen later (a round takes the watched bytes divided by the rate).
fn scan_pace(bytes: usize) {
    static RATE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(rate) = *RATE.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_SCAN_MBPS").ok()?.parse::<u64>().ok().filter(|&n| n > 0)
    }) else {
        return;
    };
    // The time `bytes` are allowed to take at `rate` MiB a second, slept after the read.
    let nanos = (bytes as u64).saturating_mul(1_000_000_000) / (rate << 20);
    std::thread::sleep(std::time::Duration::from_nanos(nanos));
}

/// For the trace: placements of a description whose copy the host still had, and those of them
/// that found other bytes in memory than the copy was filled from ([`Title::placed_again`]).
static PLACED_AGAIN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Copies up to this size are compared with memory whole when their description is placed
/// again, larger ones by their samples ([`Title::placed_again`]).
const PLACED_WHOLE: usize = 64 << 10;
/// For the trace: how long the scanner's last round took (ms), and its rounds so far.
static SCAN_ROUND: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn start_scanner() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory texture scan".into()).spawn(|| {
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let started = std::time::Instant::now();
                scan_round(&WATCH, &mut buf);
                SCAN_ROUND[0].store(started.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
                SCAN_ROUND[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
    });
}

/// A texture the host keeps for a title texture.
pub struct Tracked<B: ResourceBackend> {
    pub texture: Rc<B::Texture>,
    #[cfg(target_os = "macos")]
    over_memory: Option<over_memory::Mapping>,
    pub(super) info: TextureInfo,
    /// Which texture this is: its key (an object's address, a placement) names another one later.
    serial: u64,
    /// The hash of the memory last uploaded; `None` for targets and before the first upload.
    last: Option<ContentHash>,
    /// Uploads of its memory so far.
    pub uploads: u64,
    /// Bitmask of mip levels (`mip < 32`) uploaded with non-zero texels (or `u32::MAX` for targets
    /// and UAV textures that GPU passes may write). Clear bits sit at zero in the fresh host
    /// texture, so all-zero fine mips of streamed textures skip detile and `upload_texture`.
    uploaded_mips: u32,
    /// Submission serial (`Title::sync_serial`) through which its memory is probed at submission
    /// rather than left to the scanner (0: cold), and the hash of its samples when it was last
    /// read whole (a probe that reads others reports a write).
    hot_until: u64,
    probe: Option<ContentHash>,
    /// Whether its last write showed in the sampled probe (a movie's planes, a streamed texture:
    /// written whole): then it is read whole only every `WHOLE_EVERY` probes (backing off across
    /// consecutive unchanged whole checks), and probes skipped since. Set at each upload
    /// (`sync_apply`), and returned to periodic checks once a follow-up whole read finds no write.
    sampled_sees_writes: bool,
    unchanged_whole: u8,
    skipped: u32,
    /// Whether its last whole read met an unmapped or protected range (fine mips not mapped yet).
    partial: bool,
    /// Its last upload was all zeros: it is probed (`Title::blank_keys`) until written, however
    /// long that takes (a movie's planes are made blank about 40 s before the movie decodes into
    /// them; once left to the scanner, their first frames showed green for a second or two).
    blank: bool,
    /// Render-target views already made, kept so the same attachment keeps its identity.
    #[cfg(target_os = "macos")]
    target_views: Vec<(ViewDesc, Rc<B::Texture>)>,
    /// The GPU wrote it (a copy, draw, clear or dispatch): its host texture holds what title
    /// memory does not, and is never filled from that memory again.
    gpu_written: bool,
    /// The submission ([`Budget::serial`]) it was last named or shown at: the texture budget gives
    /// up the least recently used first.
    used: u64,
    /// Leading title mip levels omitted from [`Self::texture`].
    dropped: usize,
    /// Approximate host Metal allocation size in bytes (accounts for dropped/trimmed mips).
    pub(super) host_bytes: u64,
    /// Contiguous physical `(pool_id, pool_offset)` start if the texture lies in one pool chunk.
    pool_origin: Option<(usize, u64)>,
    /// Last `gpu_epoch` at which this texture was named by a submission or `texture_of`.
    pub(super) last_named_epoch: u64,
}

impl<B: ResourceBackend> Tracked<B> {
    /// Whether the texture skips CPU uploads. A direct view already shows title memory.
    /// A GPU-written texture keeps its GPU contents.
    fn kept_from_memory(&self) -> bool {
        self.is_over_memory()
            || (self.gpu_written && (self.uploads > 0 || self.info.render_target()))
    }

    fn is_over_memory(&self) -> bool {
        #[cfg(target_os = "macos")]
        return self.over_memory.is_some();
        #[cfg(not(target_os = "macos"))]
        false
    }
}

/// The other format of an sRGB pair.
#[cfg(target_os = "macos")]
fn srgb_twin(f: Format) -> Option<Format> {
    Some(match f {
        Format::Rgba8Unorm => Format::Rgba8UnormSrgb,
        Format::Rgba8UnormSrgb => Format::Rgba8Unorm,
        Format::Bgra8Unorm => Format::Bgra8UnormSrgb,
        Format::Bgra8UnormSrgb => Format::Bgra8Unorm,
        _ => return None,
    })
}

/// Submissions a texture whose memory changed stays hot without a further change.
pub(super) const HOT: u32 = 600;
/// Submissions a *first* contentful upload (`Tracked::uploads == 0`) stays hot. Full [`HOT`] is
/// for a rewrite (and for blank-then-content: that contentful upload already has `uploads >= 1`).
/// Chosen so a world streaming ~10 first-contentful textures a submission keeps the hot set below
/// [`MIN_SYNC_HOT`] (16 hot probes 0.149 ms offline vs the 2 ms budget floor at 5,000; see
/// `probe_round_cost_is_mostly_sample_reads`): 2 leaves one submission of margin for the next
/// rewrite after a deferred plane's first contentful upload.
pub(super) const HOT_FIRST: u32 = 2;
/// Time one submission spends probing hot textures, and again blank ones. Boot movies and UI
/// glyph caches have a few hot textures and a few hundred blank ones (the movie's planes among
/// them, blank until the title decodes into them), all of which a submission must reach: a count
/// limit left a plane's first frames unseen (solid green). When world streaming realizes thousands
/// of blank textures the time bounds the probing and the cursor resumes where the last submission
/// stopped, while the scanner thread catches the rest off the host lock.
///
/// shortcut: past a few thousand blank textures a write is noticed a few submissions late (unless
/// the scanner catches it first); at least `MIN_SYNC_HOT` of each are probed whatever the time.
const PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(2);
/// Hot textures a submission probes at least, however long the probes take.
const MIN_SYNC_HOT: usize = 32;
/// Pages of a large hot texture's memory a probe reads, spread over it.
const PROBE_PAGES: usize = 8;
/// Bytes sampled per page when probing a large hot texture.
const PROBE_SAMPLE: usize = 256;
/// Hot textures up to this size whose last write its samples missed are read whole at every probe
/// (a glyph cache gets a few glyphs at a time). Those written so that the samples showed it (a
/// streamed texture, written whole after its blank upload) are read whole now and then
/// (`WHOLE_EVERY`): in the world they are thousands, and read whole at every probe they were 2,000
/// textures and 500 MiB a second, most of what a submission read.
///
/// shortcut: an atlas whose first glyphs reach a sampled page gets its next ones up to
/// `WHOLE_EVERY` probes late, once (then its samples have missed a write); per-sample hashes
/// would tell a partial write from a whole one.
const PROBE_WHOLE: usize = 4 << 20;

/// A hot texture whose writes show in its samples (or whose follow-up whole check after a missed
/// write found nothing further) is read whole once in this many probes, doubling after each
/// further unchanged whole check up to `WHOLE_EVERY << WHOLE_BACKOFF_MAX`, to catch a write that
/// misses the samples (a glyph added to an atlas a movie-like rewrite went through). Reading the
/// movie's chroma planes whole at every submission cost 15 ms a submission, halving the movie's
/// frame rate.
pub(super) const WHOLE_EVERY: u32 = 8;
/// Maximum doubling steps (`WHOLE_EVERY << 5` = 256 probes) for repeated unchanged whole checks
/// while the background scanner continues to watch every texture (a guess).
const WHOLE_BACKOFF_MAX: u32 = 5;
/// Bytes of hot textures one submission reads whole to check them, once `MIN_SYNC_HOT` were
/// probed: the reading is off the host's lock but not free (a guess at what a submission can
/// spare: about 5 ms of one thread under Rosetta).
const WHOLE_BUDGET: usize = 8 << 20;
/// Of those, bytes of the ones read whole only now and then (`WHOLE_EVERY`: their samples showed
/// their last write). In the world they are nearly all of the hot textures and the title submits
/// some 30 times a frame; one that is due and not read stays due (a guess, as above: 1 ms).
const WHOLE_SPARE: usize = 1 << 20;

/// Byte offset of a `PROBE_SAMPLE`-aligned window inside mip `mip` of slice 0 (at its center
/// element so letterboxed images and mip-tail micro-tiles land on real texels rather than zero
/// padding).
fn mip_sample_offset(layout: &Layout, size: usize, mip: u32) -> Option<usize> {
    let m = layout.mips.get(mip as usize)?;
    let byte = layout
        .offset(mip, m.width / 2, m.height / 2, 0)
        .unwrap_or_else(|_| m.offset + m.tail.map_or(0, |t| u64::from(t.offset)));
    let off = (byte as usize) & !(PROBE_SAMPLE - 1);
    (off < size).then_some(off)
}

/// Hash of the bytes a probe of `size` bytes at `at` reads ([`probe_read`]).
fn probe_hash(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    layout: Option<&Layout>,
    whole: bool,
    known_partial: bool,
    scratch: &mut Vec<u8>,
) -> ContentHash {
    let mut hasher = ContentHasher::new();
    probe_read(memory, at, size, layout, whole, known_partial, scratch, |b| {
        hasher.update(b);
    });
    hasher.finalize()
}

/// Whether `PROBE_SAMPLE` bytes in the middle (or in the coarsest mips of a mipmapped texture
/// whose fine mips are still unmapped) of the `size` bytes at `at` are not all zero: a blank
/// texture's probe (a few hundred blank textures are probed every submission).
///
/// shortcut: a first write that misses both the middle and the coarse mip samples (a glyph in a
/// blank single-mip atlas) waits for the scanner; textures written whole or streamed coarse-first
/// are seen at once.
fn probe_nonzero(at: usize, size: usize, layout: &Layout, scratch: &mut Vec<u8>) -> bool {
    if size == 0 {
        return false;
    }
    let mut offsets = [0usize; 4];
    let mut count = 0usize;
    let mut push = |off: usize| {
        if off < size && !offsets[..count].contains(&off) && count < offsets.len() {
            offsets[count] = off;
            count += 1;
        }
    };
    push((size / 2) & !4095);
    if layout.mips.len() > 1 {
        let last = layout.mips.len() as u32 - 1;
        if let Some(off) = mip_sample_offset(layout, size, layout.first_tail_mip.min(last)) {
            push(off);
        }
        if let Some(off) = mip_sample_offset(layout, size, last) {
            push(off);
        }
        if layout.first_tail_mip > 0
            && let Some(off) = mip_sample_offset(layout, size, layout.first_tail_mip - 1)
        {
            push(off);
        }
    }
    for &off in &offsets[..count] {
        let n = PROBE_SAMPLE.min(size - off);
        if scratch.len() < n {
            scratch.resize(n, 0);
        }
        if super::safe_read((at + off) as *const u8, &mut scratch[..n])
            && scratch[..n].iter().any(|&b| b != 0)
        {
            return true;
        }
    }
    false
}

/// Hands `seen` the bytes a probe of `size` bytes at `at` reads: all of them if `whole`, else
/// `PROBE_PAGES` samples of `PROBE_SAMPLE` bytes spread across the texture plus one sample per mip
/// level when `layout` has a mip chain, reusing `scratch`.
///
/// shortcut: when sampled, a write that misses every sampled window goes unseen until a periodic
/// whole probe or the scanner's next round; a texture the title rewrites whole (a movie's planes)
/// or streams mip by mip (reverse-mip GFX10 layout, where mip 0 sits at the top of the buffer) is
/// caught at once without forcing immediate unchanged whole re-reads.
#[allow(clippy::too_many_arguments)]
fn probe_read(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    layout: Option<&Layout>,
    whole: bool,
    known_partial: bool,
    scratch: &mut Vec<u8>,
    mut seen: impl FnMut(&[u8]),
) {
    if whole || size <= PROBE_PAGES * PROBE_SAMPLE {
        const CHUNK: usize = 1 << 20;
        let cap = size.min(CHUNK);
        if scratch.len() < cap {
            scratch.resize(cap, 0);
        }
        for off in (0..size).step_by(CHUNK) {
            let n = CHUNK.min(size - off);
            read_bytes(memory, at + off, &mut scratch[..n], known_partial);
            seen(&scratch[..n]);
        }
        return;
    }
    const PAGE: usize = 4096;
    let pages = size.div_ceil(PAGE);
    let mut offsets = [0usize; PROBE_PAGES + 24];
    let mut count = 0usize;
    let mut push = |off: usize| {
        if off < size && !offsets[..count].contains(&off) && count < offsets.len() {
            offsets[count] = off;
            count += 1;
        }
    };
    for k in 0..PROBE_PAGES {
        push(k * pages / PROBE_PAGES * PAGE);
    }
    if let Some(layout) = layout.filter(|l| l.mips.len() > 1) {
        for mip in 0..layout.mips.len() as u32 {
            if let Some(off) = mip_sample_offset(layout, size, mip) {
                push(off);
            }
        }
    }
    if scratch.len() < PROBE_SAMPLE {
        scratch.resize(PROBE_SAMPLE, 0);
    }
    for &off in &offsets[..count] {
        let n = PROBE_SAMPLE.min(size - off);
        if !super::safe_read((at + off) as *const u8, &mut scratch[..n]) {
            scratch[..n].fill(0);
        }
        seen(&scratch[..n]);
    }
}

/// For the trace: hot textures a probe read whole, and their bytes.
static WHOLE_PROBES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// For the trace: placements that took the place of another at their address, and those of them
/// that had been at that address before.
static REPLACED: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Probes `keys` round-robin from `cursor`, each at most once. An expired deadline, or
/// `WHOLE_BUDGET` of whole reads, stops the round after at least `MIN_SYNC_HOT` probes (no deadline:
/// neither does). Those whose memory changed, and the hot ones to be read whole to tell, go to
/// `dirty`. Hot textures (`hot_serial = Some(sync_serial)`) that stay unchanged for `HOT`
/// submissions cool down and leave without spending a probe once expired; blank ones (`None`) stay
/// until they are written.
#[allow(clippy::too_many_arguments)]
fn probe_round<B: ResourceBackend>(
    memory: &PoolTable,
    textures: &mut Textures<B>,
    keys: &mut Vec<usize>,
    cursor: &mut usize,
    until: Option<std::time::Instant>,
    hot_serial: Option<u64>,
    scratch: &mut Vec<u8>,
    dirty: &mut std::collections::HashSet<usize>,
    confirmed: &mut std::collections::HashSet<usize>,
) {
    if keys.is_empty() {
        *cursor = 0;
        return;
    }
    // Partition invariant:
    // - Before wrap (`wrapped == false`, `start <= idx <= keys.len()`):
    //   `keys[0..start]` is unvisited, `keys[start..idx]` was visited and kept, and
    //   `keys[idx..keys.len()]` is unvisited (`swap_remove(idx)` pulls an unvisited tail element).
    // - After wrap (`wrapped == true`, `0 <= idx <= start <= keys.len()`):
    //   `keys[0..idx]` was visited after wrap, `keys[idx..start]` is unvisited, and
    //   `keys[start..keys.len()]` was visited before wrap. Decrementing `start`, swapping `idx`
    //   with `start` (the last unvisited slot), and `swap_remove(start)` (pulling an already-
    //   visited tail element into `start`) keeps both visited slices disjoint from `keys[idx..start]`.
    let remove = |keys: &mut Vec<usize>, idx: usize, start: &mut usize, wrapped: bool| {
        if wrapped {
            *start -= 1;
            keys.swap(idx, *start);
            keys.swap_remove(*start);
        } else {
            keys.swap_remove(idx);
        }
    };
    let mut start = *cursor % keys.len();
    let mut idx = start;
    let mut wrapped = false;
    let mut probed = 0;
    // Bytes of the textures to be read whole, and of those among them read so only now and then.
    let mut whole = 0;
    let mut spare = 0;
    let pool_dirty = texture_dirty_on().then(|| memory.dirty());
    let write_skip = texture_dirty_on().then(super::change_proportional::TextureSkip::capture);
    loop {
        if !wrapped && idx >= keys.len() {
            idx = 0;
            wrapped = true;
        }
        if wrapped && idx >= start {
            break;
        }
        if probed >= MIN_SYNC_HOT && until.is_some_and(|until| std::time::Instant::now() >= until || whole >= WHOLE_BUDGET) {
            break;
        }
        let key = keys[idx];
        let Some(t) = textures.get_mut(&key) else {
            remove(keys, idx, &mut start, wrapped);
            continue;
        };
        if let Some(sync_serial) = hot_serial {
            if t.hot_until == 0 || t.hot_until < sync_serial {
                t.hot_until = 0;
                remove(keys, idx, &mut start, wrapped);
                continue;
            }
        } else if !t.blank {
            remove(keys, idx, &mut start, wrapped);
            continue;
        }
        let at = t.info.memory as usize;
        if let (Some(pool_dirty), Some(skip)) = (&pool_dirty, &write_skip) {
            if !probe_needed(pool_dirty, skip, key, at, t.info.size) {
                idx += 1;
                continue;
            }
        }
        probed += 1;
        let sample = if hot_serial.is_some() {
            ProbeSample::Hot(probe_hash(Some(memory), at, t.info.size, Some(&t.info.layout), false, t.partial, scratch))
        } else { ProbeSample::Blank(probe_nonzero(at, t.info.size, &t.info.layout, scratch)) };
        let leave = apply_probe(t, key, hot_serial, sample, dirty, confirmed, &mut whole, &mut spare);
        if leave {
            remove(keys, idx, &mut start, wrapped);
        } else {
            idx += 1;
        }
    }
    *cursor = idx;
}

#[derive(Clone, Copy)]
enum ProbeSample { Hot(ContentHash), Blank(bool) }

// Shared by the locked reference path and off-lock snapshots: scheduling/backoff is unchanged.
fn apply_probe<B: ResourceBackend>(
    t: &mut Tracked<B>, key: usize, hot_serial: Option<u64>, sample: ProbeSample,
    dirty: &mut std::collections::HashSet<usize>,
    confirmed: &mut std::collections::HashSet<usize>,
    whole: &mut usize, spare: &mut usize,
) -> bool {
    if let Some(sync_serial) = hot_serial {
        let ProbeSample::Hot(sampled) = sample else { return false };
        // Its samples at the last upload (`sync_apply` moves them on).
        let before = t.probe;
        let changed = before != Some(sampled);
        if !changed && t.uploads >= 2 && t.info.size <= PROBE_WHOLE {
            let every = if t.sampled_sees_writes {
                WHOLE_EVERY << u32::from(t.unchanged_whole).min(WHOLE_BACKOFF_MAX)
            } else {
                1
            };
            t.skipped = t.skipped.saturating_add(1);
            if t.skipped >= every && !(t.sampled_sees_writes && *spare >= WHOLE_SPARE) {
                t.skipped = 0;
                if t.sampled_sees_writes {
                    *spare += t.info.size;
                }
                // Read whole with the textures the submission reads anyway, without the host's
                // lock ([`prepare`]), and uploaded if that is not what the host texture holds
                // (a write the samples missed: `sync_apply`). Hashed here, the hot textures
                // of a title that streams were hundreds of MiB a second under the lock.
                // Not confirmed: L2 may skip when the store-hook dirty table is clean.
                dirty.insert(key);
                *whole += t.info.size;
                WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                WHOLE_PROBES[1].fetch_add(t.info.size as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if changed {
            t.skipped = 0;
            dirty.insert(key);
            confirmed.insert(key);
        } else if t.hot_until <= sync_serial {
            t.hot_until = 0;
        }
        t.hot_until == 0
    } else {
        // Keep blank until sync_apply uploads non-zeros; clearing here dropped planes that
        // probed dirty but still hashed empty off blank_keys with no hot entry (green).
        let ProbeSample::Blank(written) = sample else { return false };
        if written {
            dirty.insert(key);
            confirmed.insert(key);
        }
        false
    }
}

/// `VICTORY_PLACED_KEY=1|check`: fast content-hasher keys instead of blake3 (s134 ~16 ms/frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlacedKeyMode {
    Off,
    Fast,
    Check,
}

fn placed_key_mode() -> PlacedKeyMode {
    use std::sync::OnceLock;
    static MODE: OnceLock<PlacedKeyMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PLACED_KEY").ok().as_deref() {
        Some("1") | Some("fast") => PlacedKeyMode::Fast,
        Some("check") => PlacedKeyMode::Check,
        _ => PlacedKeyMode::Off,
    })
}

fn pack_placed_key_input(address: u64, description: &[u32; 14]) -> [u8; 64] {
    let mut input = [0; 64];
    input[..8].copy_from_slice(&address.to_le_bytes());
    for (dest, word) in input[8..].chunks_exact_mut(4).zip(description) {
        dest.copy_from_slice(&word.to_le_bytes());
    }
    // Description words 1 and 13 are padding from the title's view records.
    input[12..16].fill(0);
    input[60..64].fill(0);
    input
}

fn tagged_u64_key(word: u64) -> usize {
    (word | 1 << 63) as usize
}

fn placed_key_blake3(input: &[u8; 64]) -> usize {
    tagged_placed_key(blake3::hash(input))
}

fn placed_key_fast(input: &[u8; 64]) -> usize {
    // Same mixer as texture content hashes: non-crypto, ~ns on 64 bytes (blake3 was the hot leaf).
    tagged_u64_key(content_hash(input).0)
}

fn placed_key_check_injective(blake: usize, fast: usize) {
    use std::sync::{Mutex, OnceLock};
    static MAP: OnceLock<Mutex<(std::collections::HashMap<usize, usize>, std::collections::HashMap<usize, usize>)>> =
        OnceLock::new();
    let mut maps = MAP
        .get_or_init(|| Mutex::new((std::collections::HashMap::new(), std::collections::HashMap::new())))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(&prev) = maps.0.get(&blake) {
        if prev != fast {
            panic!("VICTORY_PLACED_KEY=check: blake3 key rebound to a different fast key");
        }
    } else {
        maps.0.insert(blake, fast);
    }
    if let Some(&prev) = maps.1.get(&fast) {
        if prev != blake {
            panic!(
                "VICTORY_PLACED_KEY=check: fast-key collision (two blake3 identities share one fast key)"
            );
        }
    } else {
        maps.1.insert(fast, blake);
    }
}

/// The key of a texture a view names by address and description (no resource object): a number no
/// object address has (the top bit is set).
pub fn placed_key(address: u64, description: &[u32; 14]) -> usize {
    let input = pack_placed_key_input(address, description);
    match placed_key_mode() {
        PlacedKeyMode::Off => placed_key_blake3(&input),
        PlacedKeyMode::Fast => placed_key_fast(&input),
        PlacedKeyMode::Check => {
            let blake = placed_key_blake3(&input);
            let fast = placed_key_fast(&input);
            placed_key_check_injective(blake, fast);
            blake
        }
    }
}

pub(crate) fn placed_key_once(address: u64, description: &[u32; 14]) -> usize {
    // Same mode / padding as [`placed_key`]; kept as a separate entry for descriptor hot paths.
    placed_key(address, description)
}

fn tagged_placed_key(hash: blake3::Hash) -> usize {
    tagged_u64_key(u64::from_le_bytes(hash.as_bytes()[..8].try_into().expect("8 bytes")))
}

/// Whether `key` is a placed view's ([`placed_key`]) and not a resource object's address.
fn is_placed_key(key: usize) -> bool {
    key >> 63 != 0
}

#[cfg(test)]
#[test]
fn texture_census_cache_hash_matches_the_ordered_stream_hash() {
    for address in [0, 0x12_3456_789a, u64::MAX] {
        let words = std::array::from_fn(|index| (index as u32).wrapping_mul(0x915d_013b));
        assert_eq!(placed_key_once(address, &words), placed_key(address, &words));
    }
}

#[cfg(test)]
#[test]
fn placed_key_fast_is_stable_and_padding_blind() {
    let words = std::array::from_fn(|index| (index as u32).wrapping_mul(0x915d_013b));
    let mut dirty = words;
    dirty[1] = 0xdead_beef;
    dirty[13] = 0x0bad_f00d;
    let input = pack_placed_key_input(0x1000, &words);
    let input_dirty = pack_placed_key_input(0x1000, &dirty);
    assert_eq!(placed_key_fast(&input), placed_key_fast(&input_dirty));
    assert_eq!(placed_key_blake3(&input), placed_key_blake3(&input_dirty));
    assert_ne!(
        placed_key_fast(&input),
        placed_key_fast(&pack_placed_key_input(0x1008, &words))
    );
    assert!(placed_key_fast(&input) >> 63 != 0);
}

#[cfg(test)]
#[test]
fn placed_key_check_accepts_distinct_fixtures() {
    let mut seen_blake = std::collections::HashSet::new();
    let mut seen_fast = std::collections::HashSet::new();
    for i in 0u32..256 {
        let words = std::array::from_fn(|index| index as u32 ^ i.wrapping_mul(0x9e37_79b9));
        let input = pack_placed_key_input(0x10_0000 + u64::from(i) * 0x100, &words);
        let b = placed_key_blake3(&input);
        let f = placed_key_fast(&input);
        placed_key_check_injective(b, f);
        assert!(seen_blake.insert(b), "blake3 collision in fixture");
        assert!(seen_fast.insert(f), "fast collision in fixture");
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// Turns copying GPU-written textures back into title memory on or off.
    pub fn set_texture_back(&mut self, on: bool) {
        self.host.collect_written(on);
    }

    /// Copies back what completed submissions wrote.
    pub(super) fn copy_back(&mut self) {
        let mut done = Vec::new();
        let backend = &self.host.backend;
        self.back.pending.retain(|(fence, value, keys)| {
            let reached = backend.completed(fence) >= *value;
            if reached {
                done.extend(keys.iter().copied());
            }
            !reached
        });
        done.sort_unstable();
        done.dedup();
        for key in done {
            self.write_back(key);
        }
    }

    /// Retiles the host texture of `key` into its title memory.
    fn write_back(&mut self, key: usize) {
        let pools = self.host.memory();
        // Not a texture (a buffer view), or released since: nothing to copy.
        let Some(t) = self.textures.get_mut(&key) else { return };
        let info = &t.info;
        // Render and depth targets are left out: nothing says the title reads one.
        if info.flags & UNORDERED_ACCESS == 0 || info.render_target() {
            return;
        }
        let described = (info.format, info.width, info.height, info.depth_or_layers, info.size);
        if info.size > BACK_LIMIT {
            if self.back.logged.insert(key) {
                tracing::info!(texture = key, ?described, "a GPU-written texture is too large to copy back");
            }
            return;
        }
        let mut tiled = vec![0u8; info.size];
        let _ = read_into(Some(&pools), info.memory as usize, &mut tiled, t.partial);
        // The title wrote the memory since the host texture was filled from it: its bytes stay,
        // and the next submission uploads them.
        if t.last != Some(content_hash(&tiled)) {
            return;
        }
        if let Err(error) = download(&self.host.backend, &t.texture, info, &mut tiled) {
            if self.back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, %error, "a GPU-written texture was not copied back");
            }
            return;
        }
        let hash = content_hash(&tiled);
        if t.last == Some(hash) {
            return;
        }
        let address = info.memory as u64;
        let size = info.size as u64;
        // Retain the pool wrap across the store (check+write under one mapping lock below).
        let Ok((_buffer, _)) = self.host.resolve(address, size) else { return };
        // The title may have unmapped the range and remapped it into another pool since the view
        // was placed: copying back would then write over whatever holds it now, one way a freed
        // block's link ends up with a garbage offset (#339).
        if let Some(&(_, pool)) = self.placed.get(&address).filter(|&&(k, _)| k == key) {
            let mapped = self.host.memory().resolve(address, size).map(|(p, _)| p.id);
            if Some(pool) != mapped {
                if self.back.logged.insert(key) {
                    tracing::warn!(
                        texture = key,
                        ?described,
                        "a GPU-written texture's title memory is not the pool its view was placed in any more: not copied back (#339)"
                    );
                }
                return;
            }
        }
        // With VICTORY_TRACE_FREED=1, a copy-back into a range the title's allocator freed is
        // logged and skipped (#339): writing over a freed block corrupts whatever holds it now.
        if crate::native::freed::overlaps(address, size) {
            crate::native::freed::check(address, size, "texture copy-back");
            if self.back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, "a GPU-written texture's copy-back was skipped: its title memory is in a freed range (#339)");
            }
            return;
        }
        let tiled_len = tiled.len();
        let tiled_ptr = tiled.as_ptr();
        // Store through pool.base under the mapping lock while `_buffer` retains the wrap:
        // same pages the submit-time resolve saw; no guest-VA re-resolve after a remap.
        let wrote = pools.with_linear_mapping(address, size, |pool, at, _mapped_at| {
            let alloc_end = pool.base.saturating_add(pool.len);
            let max = alloc_end.saturating_sub(at as usize);
            let n = victory_platform::mem_strict::clamp_write_len(
                "texture_copy_back",
                at as usize,
                tiled_len,
                max,
            );
            if n == 0 {
                return;
            }
            victory_platform::mem::note_title_write("texture_copy_back", at as usize, n);
            victory_platform::host_writes::note_host_write(
                victory_platform::host_writes::HostWriter::TextureCopyBack,
                at as usize,
                n,
            );
            // SAFETY: `at` is pool.base+offset; n ≤ remaining pool bytes; wrap retained by `_buffer`.
            unsafe { std::ptr::copy_nonoverlapping(tiled_ptr, at.cast_mut(), n) };
        });
        if wrote.is_none() {
            #[cfg(target_os = "macos")]
            if victory_metal::guest_write::active() {
                let id = victory_metal::guest_write::RangeId {
                    site: "texture copy-back",
                    addr: address,
                    len: size,
                    pool: 0,
                    mapped_at: 0,
                    at: std::time::Instant::now(),
                };
                let _ = victory_metal::guest_write::allow_reresolve(&id, false);
            }
            return;
        }
        // What the host texture holds, so the scanner's sighting of this write uploads nothing.
        t.last = Some(hash);
        if self.back.logged.insert(key) {
            tracing::info!(texture = key, ?described, layout = ?info.layout.desc, "a GPU-written texture is copied back into title memory");
        }
    }

    /// A title texture exists. Its host texture is made when a view, a render target or a clear
    /// first names it (most of a title's textures are never used), and filled from title memory
    /// when work next goes to the GPU.
    pub fn texture_created(&mut self, key: usize, info: TextureInfo) {
        // An object made at memory a placed view already names ([`Self::alias_placed_late`]).
        let placed = (!is_placed_key(key) && info.format == 42)
            .then(|| self.placed.get(&(info.memory as u64)).map(|&(k, _)| k))
            .flatten();
        self.pending.insert(key, info);
        if let Some(placed) = placed {
            self.alias_placed_late(placed, key);
        }
    }

    /// Makes the host texture of title texture `key` if it has none yet and registers it for
    /// views. `false` when there is none (not a title texture, or one the host cannot represent).
    pub fn realize(&mut self, key: usize) -> bool {
        if self.host.is_covered(key) {
            return false;
        }
        if self.textures.contains_key(&key) || self.copies_of.contains_key(&key) {
            return true;
        }
        let Some(info) = self.pending.remove(&key) else {
            return false;
        };
        // A texture a GPU copy named at its top level keeps every level ([`Self::full_levels`]).
        // Otherwise omit unmapped leading fine mips as well as any `VICTORY_TEXTURE_DROP_TOP_MIP` levels.
        let dropped = if self.full.contains(&key) {
            0
        } else {
            unmapped_leading_mips(&info, &self.host.memory())
        };
        let Some(desc) = info.host_desc_with(dropped) else {
            // Loud once per format: views of it get no texture and their draws sample nothing.
            static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&info.format) {
                seen.push(info.format);
                tracing::warn!(format = info.format, w = info.width, h = info.height, flags = info.flags, "a title texture format the host does not represent (first of this format)");
            }
            return false;
        };
        if self.host.is_evicted(key) {
            BUDGET_TRACE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let pools = self.host.memory();
        let pool_ranges = pools.pool_ranges(info.memory as u64, info.size as u64);
        let pool_origin = (pool_ranges.len() == 1 && pool_ranges[0].2 >= info.size as u64)
            .then(|| (pool_ranges[0].0, pool_ranges[0].1));
        let owner = self.identical_copy(&info, pool_origin);
        #[cfg(target_os = "macos")]
        let owner = owner.filter(|&owner| self.detach_over_memory(owner));
        if let Some(owner) = owner {
            let tex = self.textures[&owner].texture.clone();
            let owner_dropped = self.textures[&owner].dropped;
            self.host.register_texture(key, &tex);
            self.host.register_depth(key, &tex, &desc);
            if desc.render_target && !desc.format.is_depth() {
                self.host.register_attachable(key);
            }
            // The owner's texture, with the levels it has (all of them once a copy named its top).
            let dropped = owner_dropped.max(self.host.dropped_count(owner));
            self.host.set_dropped_levels(key, dropped, info.layout.mips.len().max(1) - dropped);
            self.copies_of.insert(key, (owner, info));
            SHARED_TRACE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if switch::on(switch::REMIRROR) {
                self.host.remirror_shown(key);
            }
            return true;
        }
        #[cfg(target_os = "macos")]
        let (direct, over_memory) = if dropped == 0 && pool_origin.is_some() && !is_placed_key(key) {
            over_memory::realize(&self.host.backend, &pools, &info, &desc)
                .map_or((None, None), |(texture, mapping)| (Some(texture), Some(mapping)))
        } else {
            (None, None)
        };
        #[cfg(not(target_os = "macos"))]
        let direct: Option<Rc<B::Texture>> = None;
        let is_direct = direct.is_some();
        let tex = match direct.map_or_else(|| self.host.texture(&desc), Ok) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, ?desc, "no host texture");
                return false;
            }
        };
        let host_bytes = if is_direct {
            0
        } else if dropped > 0 {
            host_texture_bytes(&desc)
        } else {
            info.size as u64
        };
        self.at_memory.entry(info.memory as usize).or_default().push(key);
        if let Some(origin) = pool_origin {
            self.at_pool.entry(origin).or_default().push(key);
        }
        self.host.set_dropped_levels(key, dropped, desc.mips);
        self.host.register_texture(key, &tex);
        if desc.format.is_depth() {
            self.host.register_depth(key, &tex, &desc);
        } else if desc.render_target {
            self.host.register_attachable(key);
        }
        self.budget.live += host_bytes;
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Depth-stencil textures are GPU-written depth targets whose CPU tile layout (e.g.
        // 4-byte or 2-byte plane 0) does not match Metal's combined depth-stencil texel layout,
        // so watching or uploading CPU memory cannot produce valid replaceRegion transfers.
        if !desc.format.is_depth() && !is_direct {
            start_scanner();
            if info.render_target() {
                // Render targets are not read at first submission (`unloaded`), so the scanner
                // takes their baseline directly; what the title (CPU, DMA) writes into their
                // memory afterwards is uploaded when it changes.
                let pools = self.host.memory();
                watch(|w| {
                    w.entries.insert(key, (info.memory as usize, info.size, true, serial));
                    w.pools.insert(key, pools);
                });
                // Debugging (VICTORY_MAGENTA=1): render targets start magenta, so a frame that
                // stays so was never drawn into, and a black one was drawn black.
                if env_set!("VICTORY_MAGENTA") {
                    let m = &info.layout.mips[0];
                    let n = info.layout.desc.element_bytes as usize;
                    let row = m.width as usize * n;
                    let pixel = [0xffu8, 0, 0xff, 0xff];
                    let linear: Vec<u8> = (0..row * m.height as usize).map(|i| pixel[i % 4]).collect();
                    self.host.backend.upload_texture(&tex, 0, 0, &linear, row, row * m.height as usize);
                }
            } else {
                // Sampled textures enter `WATCH` once their first submission read populates `seen`
                // (`sync_apply`), avoiding a duplicate whole read by the background scanner.
                self.unloaded.insert(key);
            }
        }
        let uploaded_mips = if info.render_target() || info.flags & UNORDERED_ACCESS != 0 {
            u32::MAX
        } else {
            0
        };
        let (placed_mem, placed_size) = (info.memory as u64, info.size as u64);
        let floor_dropped = info.dropped_levels();
        self.textures.insert(
            key,
            Tracked {
                texture: tex,
                #[cfg(target_os = "macos")]
                over_memory,
                info,
                serial,
                last: None,
                uploads: 0,
                uploaded_mips,
                hot_until: 0,
                probe: None,
                sampled_sees_writes: false,
                unchanged_whole: 0,
                skipped: 0,
                partial: false,
                blank: false,
                #[cfg(target_os = "macos")]
                target_views: Vec::new(),
                gpu_written: false,
                used: self.budget.serial,
                dropped,
                host_bytes,
                pool_origin,
                last_named_epoch: self.gpu_epoch,
            },
        );
        if dropped > floor_dropped {
            self.trimmed.insert(key);
        }
        if key >> 63 != 0 && !self.placed_chunks.contains_key(&key) {
            let ranges = self.host.memory().pool_ranges(placed_mem, placed_size);
            self.track_placed_pools(key, &ranges);
        }
        if self.covered_evicted.remove(&key) && self.has_live_placed_overlap(key) {
            let epoch = self.gpu_epoch;
            self.record_epoch(epoch);
            self.covered.entry(key).or_insert(0);
            self.covered_epoch.entry(key).or_insert(epoch);
        }
        if switch::on(switch::REMIRROR) {
            self.host.remirror_shown(key);
        }
        // A texture the GPU writes, made at memory a placed view already shows.
        self.share_late(key);
        true
    }

    /// A live copy that title texture `info` would duplicate: one over the same memory with the
    /// same layout, dimensions and host format, filled from that memory the same way (B4G4R4A4 is
    /// converted on upload), not a render target or depth (the GPU's, not memory's) and not
    /// GPU-written. Views of either then sample the same texels from one texture.
    /// With `VICTORY_PLACED_SHARE` a GPU-written copy is shared too: it is that memory's
    /// texture on the console, and a view of it made after a GPU copy went into it (a
    /// compressor's result) must show the result, which title memory never gets here.
    /// Also matches a live copy over the same physical pool pages (`pool_origin`) when title VAs differ.
    fn identical_copy(&self, info: &TextureInfo, pool_origin: Option<(usize, u64)>) -> Option<usize> {
        let desc = info.desc()?;
        if info.render_target() || desc.format.is_depth() {
            return None;
        }
        let matches = |k: &usize| {
            let o = &self.textures[k].info;
            (!self.textures[k].gpu_written || switch::on(switch::SHARE))
                && !o.render_target()
                && o.size == info.size
                && o.layout == info.layout
                && o.dimension == info.dimension
                && (o.width, o.height, o.depth_or_layers) == (info.width, info.height, info.depth_or_layers)
                && o.flags & UNORDERED_ACCESS == info.flags & UNORDERED_ACCESS
                && (o.format == 115) == (info.format == 115)
                && o.desc().is_some_and(|d| d.format == desc.format)
        };
        self.at_memory
            .get(&(info.memory as usize))
            .and_then(|keys| keys.iter().copied().find(matches))
            .or_else(|| {
                pool_origin.and_then(|origin| {
                    self.at_pool
                        .get(&origin)
                        .and_then(|keys| keys.iter().copied().find(matches))
                })
            })
    }

    /// The key whose copy title texture `key` uses: its own, or the identical copy it shares.
    fn owner_of(&self, key: usize) -> usize {
        self.copies_of.get(&key).map_or(key, |&(owner, _)| owner)
    }

    /// The format of the host texture of title texture `key`.
    pub fn format_of(&self, key: usize) -> Option<Format> {
        let key = self.owner_of(key);
        self.textures.get(&key).and_then(|t| t.info.desc()).map(|d| d.format)
    }

    /// The realized texture description, also for a shared placed copy.
    #[cfg(target_os = "macos")]
    pub(crate) fn texture_desc(&self, key: usize) -> Option<TextureDesc> {
        let key = self.sharing_object(key).unwrap_or(key);
        self.copies_of.get(&key).map(|(_, i)| i).or_else(|| self.textures.get(&self.owner_of(key)).map(|t| &t.info)).and_then(TextureInfo::host_desc)
    }

    /// The description the host keeps of title texture `key` (a placed one too, which no resource
    /// object describes).
    #[cfg(target_os = "macos")]
    pub(super) fn info_of(&self, key: usize) -> Option<&TextureInfo> {
        self.textures.get(&key).map(|t| &t.info)
    }

    /// The host texture of title texture `key`.
    pub fn texture_of(&mut self, key: usize) -> Option<Rc<B::Texture>> {
        self.realize(key);
        let key = self.owner_of(key);
        #[cfg(target_os = "macos")]
        if self.textures.get(&key).is_some_and(Tracked::is_over_memory) {
            let pools = self.host.memory();
            self.refresh_over_memory(key, &pools);
        }
        let serial = self.budget.serial;
        let epoch = self.gpu_epoch;
        self.textures.get_mut(&key).map(|t| {
            t.used = serial;
            t.last_named_epoch = epoch;
            t.texture.clone()
        })
    }

    #[cfg(target_os = "macos")]
    pub(super) fn prepare_texture_copy_destination(&mut self, key: usize) -> bool {
        self.detach_over_memory(self.owner_of(key))
    }

    /// The GPU writes title texture `key` (made already): a copy, draw or clear recorded into it,
    /// or a prepared dispatch's unordered-access view of it. From now on the host texture is the
    /// GPU's and the CPU-side sync no longer fills it from title memory (which titles change under
    /// their render targets: uploaded, that was block noise over what the GPU drew).
    /// A sampled texture not uploaded yet still takes its first upload, at the submission and so
    /// before the write runs (a copy of a region keeps the rest).
    /// shortcut: what the title writes into its memory afterwards is not seen; when a title is
    /// found to refill a GPU-written texture from the CPU, upload a change again.
    pub fn gpu_written(&mut self, key: usize) {
        let key = self.owner_of(key);
        // A placed view sharing an object's texture ([`Self::alias_placed`]) writes the object's.
        let key = self.sharing_object(key).unwrap_or(key);
        #[cfg(target_os = "macos")]
        self.detach_over_memory(key);
        if let Some((_, due)) = self.alias_copies.get_mut(&key) {
            *due = self.sync_serial.saturating_add(ALIAS_DUE);
        }
        let mut first = false;
        if let Some(t) = self.textures.get_mut(&key) {
            first = !t.gpu_written;
            t.gpu_written = true;
            (t.hot_until, t.blank) = (0, false);
            if t.kept_from_memory() {
                watch(|w| w.released(key));
            }
        }
        if first {
            // A placed view at its memory with a copy of its own shows this texture from now on.
            self.share_late(key);
        }
    }

    /// Resource object `obj` has a host texture the GPU writes (it was made as a target or for
    /// unordered access, or a copy, draw or dispatch was just recorded into it) and the title
    /// has a placed view at its memory that one host texture can show too
    /// ([`TextureInfo::shows_placed_wide`]): the view names the object's texture from now on, and
    /// every entry that shows the view is written again. Its own copy was filled from title
    /// memory, which never receives what the GPU writes. Nothing without `VICTORY_PLACED_SHARE`.
    fn share_late(&mut self, obj: usize) {
        if !switch::on(switch::SHARE) || is_placed_key(obj) {
            return;
        }
        let Some(o) = self.textures.get(&obj) else { return };
        if !(o.gpu_written || o.info.written_kind()) {
            return;
        }
        let address = o.info.memory as u64;
        let Some(&(placed, _)) = self.placed.get(&address) else { return };
        if self.sharing_object(placed) == Some(obj) {
            return;
        }
        // A placed copy the GPU wrote itself (a copy recorded into an object that shares it)
        // holds what this object's texture does not: left alone.
        if self.textures.get(&placed).is_some_and(|t| t.gpu_written) {
            return;
        }
        let info = self
            .textures
            .get(&placed)
            .map(|t| &t.info)
            .or_else(|| self.copies_of.get(&placed).map(|(_, i)| i))
            .or_else(|| self.pending.get(&placed))
            .or_else(|| self.shared.values().flatten().find(|(_, k, _)| *k == placed).map(|(_, _, i)| i));
        let Some(info) = info.cloned() else { return };
        if o.info.shows_placed_wide(&info) {
            self.share_with(address, placed, &info, obj, "placed first");
        } else if o.info.copies_into_placed(&info) && self.textures.contains_key(&placed) {
            self.copy_into_placed(obj, placed);
        }
    }

    /// A live resource object at `address` the GPU writes whose texels placed view `key`
    /// (`info`) holds in a format one host texture cannot show ([`TextureInfo::copies_into_placed`]):
    /// the newest of them.
    fn copy_source_at(&self, address: u64, key: usize, info: &TextureInfo) -> Option<usize> {
        self.at_memory
            .get(&(address as usize))?
            .iter()
            .copied()
            .filter(|&k| k != key && !is_placed_key(k))
            .filter(|k| self.textures.get(k).is_some_and(|t| (t.gpu_written || t.info.written_kind()) && t.info.copies_into_placed(info)))
            .max_by_key(|k| self.textures[k].serial)
    }

    /// Placed view `view` reads what the GPU writes into object `obj` in another format: the
    /// object's texture is copied into the view's after the submissions that write it
    /// ([`Self::alias_copy_list`]), and the view's is no longer filled from title memory after its
    /// first upload (title memory never receives the GPU's result here).
    fn copy_into_placed(&mut self, obj: usize, view: usize) {
        let due = if self.textures.get(&obj).is_some_and(|t| t.gpu_written) { self.sync_serial.saturating_add(ALIAS_DUE) } else { 0 };
        let (views, d) = self.alias_copies.entry(obj).or_default();
        if !views.contains(&view) {
            views.push(view);
        }
        *d = (*d).max(due);
        if let Some(t) = self.textures.get_mut(&view) {
            t.gpu_written = true;
        }
        static PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = PAIRS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 64 || n.is_power_of_two() {
            let o = self.textures.get(&obj).map(|t| (t.info.format, t.info.width, t.info.height));
            let v = self.textures.get(&view).map(|t| (t.info.format, t.info.width, t.info.height));
            tracing::info!(object = format!("{obj:#x}"), placed = format!("{view:#x}"), ?o, ?v, pairs = n, "a placed block-compressed view over plain texels the GPU writes: the object's texture is copied into the view's after each write");
        }
    }

    /// One list of copies, run after a submission's lists: each object of [`Self::alias_copies`]
    /// the GPU wrote within the last [`ALIAS_DUE`] submissions into the placed views that read it
    /// in another format, level by level while their sizes in blocks agree, each level the two
    /// host textures have. `None` with nothing due.
    pub(super) fn alias_copy_list(&mut self) -> Option<NativeList<B>> {
        if self.alias_copies.is_empty() {
            return None;
        }
        let serial = self.sync_serial;
        let due: Vec<(usize, Vec<usize>)> =
            self.alias_copies.iter().filter(|(_, (_, d))| *d >= serial).map(|(&o, (v, _))| (o, v.clone())).collect();
        let mut list = NativeList::default();
        for (obj, views) in due {
            let Some(src) = self.texture_of(obj) else { continue };
            let Some(si) = self.textures.get(&self.owner_of(obj)).map(|t| t.info.clone()) else { continue };
            let sd = self.host.dropped_count(obj);
            for view in views {
                let Some(dst) = self.texture_of(view) else { continue };
                let Some(vi) = self.textures.get(&self.owner_of(view)).map(|t| t.info.clone()) else { continue };
                let (Some(vf), vd) = (format(vi.format), self.host.dropped_count(view)) else { continue };
                let bw = vf.block().0;
                let layers = if si.dimension == Dimension::Tex3d { 1 } else { si.layout.slices.max(1).min(vi.layout.slices.max(1)) as usize };
                for mip in 0..si.layout.mips.len().max(1).min(vi.layout.mips.len().max(1)) {
                    let (s, v) = (si.level_dims(mip), vi.level_dims(mip));
                    if s[0] != v[0].div_ceil(bw) || s[1] != v[1].div_ceil(bw) {
                        break;
                    }
                    let (Some(sm), Some(vm)) = (mip.checked_sub(sd), mip.checked_sub(vd)) else { continue };
                    for slice in 0..layers {
                        list.copy_texture_region(&src, sm, slice, [0; 3], s, &dst, vm, slice, [0; 3]);
                    }
                }
                ALIAS_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        (!list.is_empty()).then_some(list)
    }

    /// Every level of title texture `key` on the host: a GPU copy names one the host texture was
    /// made without (`VICTORY_TEXTURE_DROP_TOP_MIP` leaves the top level off large sampled
    /// textures, and a copy to or from that level was skipped: a compressor's result copied into
    /// level 0 never arrived, and the texture went on showing its lower levels as title memory
    /// had them). A new host texture with all the levels takes its place under every key that
    /// showed the old one, their entries are written again, and it is filled from title memory
    /// at the next submission, before the copy runs. `false` (nothing done, the copy is skipped
    /// as before) for a texture the GPU has written already: its levels are not in title memory.
    #[cfg(target_os = "macos")]
    pub(super) fn full_levels(&mut self, key: usize) -> bool {
        let owner = self.owner_of(key);
        let owner = self.sharing_object(owner).unwrap_or(owner);
        if self.host.dropped_count(owner) == 0 {
            return self.host.dropped_count(key) == 0;
        }
        let Some(t) = self.textures.get(&owner) else { return false };
        if t.kept_from_memory() {
            return false;
        }
        let Some(desc) = t.info.desc() else { return false };
        let tex = match self.host.texture(&desc) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, ?desc, "no host texture with every level for a copy");
                return false;
            }
        };
        let t = self.textures.get_mut(&owner).expect("found above");
        t.texture = tex.clone();
        t.dropped = 0;
        self.trimmed.remove(&owner);
        // Another texture under this key: what is being read for the old one is not uploaded.
        t.serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (t.last, t.probe, t.uploads, t.uploaded_mips) = (None, None, 0, 0);
        (t.hot_until, t.blank, t.partial, t.sampled_sees_writes, t.unchanged_whole, t.skipped) = (0, false, false, false, 0, 0);
        #[cfg(target_os = "macos")]
        t.target_views.clear();
        let size = t.info.size as u64;
        self.hot_keys.retain(|&k| k != owner);
        self.blank_keys.retain(|&k| k != owner);
        watch(|w| w.released(owner));
        self.unloaded.insert(owner);
        let mut keys = vec![owner];
        keys.extend(self.copies_of.iter().filter(|(_, (o, _))| *o == owner).map(|(&k, _)| k));
        keys.extend(self.shared.get(&owner).into_iter().flatten().map(|&(_, k, _)| k));
        for k in keys {
            self.full.insert(k);
            self.host.register_texture(k, &tex);
            self.host.set_dropped_levels(k, 0, desc.mips);
            self.host.remirror_shown(k);
        }
        let n = LEVEL_COPIES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let bytes = LEVEL_COPIES[2].fetch_add(size, std::sync::atomic::Ordering::Relaxed) + size;
        if n <= 32 || n.is_power_of_two() {
            tracing::info!(key = format!("{key:#x}"), format = ?desc.format, w = desc.width, h = desc.height, mips = desc.mips, textures = n, mib = bytes >> 20, "a GPU copy names a level its host texture was made without: made again with every level (VICTORY_COPY_FULL)");
        }
        true
    }

    /// The host texture's level for title level `mip` of `key` in a GPU copy: `None` for a level
    /// the host texture was made without, which the copy then skips (counted, and logged for
    /// the first few). With `VICTORY_COPY_FULL` the texture is given every level instead
    /// ([`Self::full_levels`]).
    #[cfg(target_os = "macos")]
    pub(super) fn copy_level(&mut self, key: usize, mip: usize) -> Option<usize> {
        self.realize(key);
        let dropped = self.host.dropped_count(key);
        if let Some(level) = mip.checked_sub(dropped) {
            return Some(level);
        }
        if switch::on(switch::COPY_FULL) && self.full_levels(key) {
            return Some(mip);
        }
        let n = LEVEL_COPIES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 || n.is_power_of_two() {
            let owner = self.owner_of(key);
            let described = self.textures.get(&owner).map(|t| (t.info.format, t.info.width, t.info.height, t.info.layout.mips.len(), t.gpu_written));
            tracing::warn!(key = format!("{key:#x}"), mip, dropped, ?described, skipped = n + 1, "a GPU copy names a level the host texture was made without (VICTORY_TEXTURE_DROP_TOP_MIP): skipped, the texture keeps what it had (VICTORY_COPY_FULL=0 is set)");
        }
        None
    }

    /// Placed copy `key` goes back to following title memory: the GPU wrote it through a
    /// resource object that is gone now, and what the title's CPU writes there from here on (the
    /// next texture streamed into the block under the same description) must show. What memory
    /// holds now is the baseline: it never received the GPU's result, so it only differs from it
    /// once the title writes.
    fn follow_memory(&mut self, key: usize) {
        let pools = self.host.memory();
        let Some(t) = self.textures.get_mut(&key) else { return };
        if t.info.render_target() || t.info.desc().is_none_or(|d| d.format.is_depth()) {
            return;
        }
        let mut tiled = vec![0u8; t.info.size];
        t.partial = read_into(Some(&pools), t.info.memory as usize, &mut tiled, t.partial);
        let hash = content_hash(&tiled);
        (t.gpu_written, t.last, t.probe) = (false, Some(hash), None);
        // Every level holds texels: a level that reads zero later is uploaded as zeros.
        (t.uploads, t.uploaded_mips) = (t.uploads.max(1), u32::MAX);
        let entry = (t.info.memory as usize, t.info.size, false, t.serial);
        let partial = t.partial;
        start_scanner();
        watch(|w| {
            w.released(key);
            w.entries.insert(key, entry);
            w.pools.insert(key, pools);
            w.seen.insert(key, hash);
            if partial {
                w.partial.insert(key);
            }
        });
    }

    /// How many times title texture `key`'s memory was detiled into its host texture.
    pub fn uploads_of(&self, key: usize) -> u64 {
        self.textures.get(&self.owner_of(key)).map_or(0, |t| t.uploads)
    }

    pub fn texture_released(&mut self, key: usize) {
        let share = switch::on(switch::SHARE);
        let was_sharer = self.copies_of.remove(&key).map(|(owner, _)| owner);
        self.covered.remove(&key);
        self.covered_epoch.remove(&key);
        self.trimmed.remove(&key);
        self.untrack_placed_pools(key);
        self.full.remove(&key);
        if !self.alias_copies.is_empty() {
            self.alias_copies.remove(&key);
            self.alias_copies.retain(|_, (views, _)| {
                views.retain(|&v| v != key);
                !views.is_empty()
            });
        }
        // Placed views that show this texture ([`Self::alias_placed`]): those of the wider rule
        // keep it (the memory and what the GPU wrote there stay; only the object is gone), the
        // R9G9B9E5 ones go with it as before.
        let (mut heirs, gone): (Vec<_>, Vec<_>) =
            self.shared.remove(&key).unwrap_or_default().into_iter().partition(|(_, _, i)| share && i.format != 67);
        // The copy the GPU wrote through this object is a placed view's ([`Self::realize`] shared
        // it): with no object left to write it, it follows title memory again.
        let mut follow = was_sharer.filter(|&o| share && !is_placed_key(key) && is_placed_key(o));
        if let Some(t) = self.textures.remove(&key) {
            self.budget.live -= t.host_bytes;
            let at = t.info.memory as usize;
            if let Some(keys) = self.at_memory.get_mut(&at) {
                keys.retain(|&k| k != key);
                if keys.is_empty() {
                    self.at_memory.remove(&at);
                }
            }
            if let Some(origin) = t.pool_origin
                && let Some(keys) = self.at_pool.get_mut(&origin)
            {
                keys.retain(|&k| k != key);
                if keys.is_empty() {
                    self.at_pool.remove(&origin);
                }
            }
            // The copy stays with those that shared it: the first takes it over (their entries
            // show it, so it is neither made nor uploaded again), the others share its.
            let mut sharing: Vec<usize> = self.copies_of.iter().filter(|(_, (o, _))| *o == key).map(|(&k, _)| k).collect();
            sharing.sort_unstable();
            if let Some((&first, rest)) = sharing.split_first() {
                let (_, info) = self.copies_of.remove(&first).expect("listed");
                for k in rest {
                    self.copies_of.get_mut(k).expect("listed").0 = first;
                }
                if self.unloaded.contains(&key) {
                    self.unloaded.insert(first);
                }
                self.budget.live += t.host_bytes;
                let first_at = info.memory as usize;
                self.at_memory.entry(first_at).or_default().push(first);
                if let Some(origin) = t.pool_origin {
                    self.at_pool.entry(origin).or_default().push(first);
                }
                watch(|w| w.entries.insert(first, (first_at, info.size, false, t.serial)));
                let mut t = t;
                t.info = info;
                if share && t.gpu_written && is_placed_key(first) && !is_placed_key(key) {
                    follow = Some(first);
                }
                if t.dropped > t.info.dropped_levels() {
                    self.trimmed.insert(first);
                }
                self.textures.insert(first, t);
                if !heirs.is_empty() {
                    self.shared.entry(first).or_default().append(&mut heirs);
                }
            } else if !heirs.is_empty() {
                // The first of the views is the texture's from now on, under its own description.
                let (_, placed, info) = heirs.remove(0);
                let mut t = t;
                t.info = info;
                t.serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.budget.live += t.info.size as u64;
                self.at_memory.entry(t.info.memory as usize).or_default().push(placed);
                self.textures.insert(placed, t);
                if !heirs.is_empty() {
                    self.shared.entry(placed).or_default().append(&mut heirs);
                }
                follow = Some(placed);
            }
        }
        for (address, placed, _) in gone.into_iter().chain(heirs) {
            if self.placed.get(&address).is_some_and(|&(k, _)| k == placed) {
                self.placed.remove(&address);
            }
            self.host.release_resource(placed);
        }
        self.pending.remove(&key);
        self.unloaded.remove(&key);
        self.hot_keys.retain(|&k| k != key);
        self.blank_keys.retain(|&k| k != key);
        watch(|w| w.released(key));
        if let Some(placed) = follow
            && !self.copies_of.iter().any(|(&k, (o, _))| *o == placed && !is_placed_key(k))
        {
            self.follow_memory(placed);
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn texture_watched(&self, key: usize) -> bool {
        watch(|w| w.entries.contains_key(&key))
    }

    /// A view placed texture `key` at title `address` (in pool `pool`). The title has no object to
    /// release for it, so the texture another description placed at that address before goes
    /// now (guess: the title is done with it once it places another there), and every texture
    /// placed in a pool goes when the pool is released ([`Self::sync_dirty`]).
    pub fn texture_placed(&mut self, address: u64, key: usize, pool: usize, size: usize) {
        // Only a title placement reaches here, never a table scan or descriptor copy. A
        // placement at the same address can now reclaim memory covered since the last one.
        self.host.placed_again(key);
        // Placed again while another placement covers it and its copy is still resident: the
        // title uses both views. The pair is exempt before either is cleared.
        if let Some(by) = self.covered.remove(&key)
            && self.covered_clear
        {
            self.covered_epoch.remove(&key);
            self.covered_history.exempt(by, key);
            OVERLAP_TRACE[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.covered_clear || self.placed.get(&address).is_none_or(|&(k, _)| k != key) {
            let ranges = self.host.memory().pool_ranges(address, size as u64);
            self.give_up_overlapped(address, key, size as u64, &ranges);
            self.track_placed_pools(key, &ranges);
        }
        self.placed_reach = self.placed_reach.max(size as u64);
        self.placed_again(key);
        if let Some((old, _)) = self.placed.insert(address, (key, pool))
            && old != key
        {
            if env_set!("VICTORY_TRACE_TEXTURE_SYNC") {
                // Whether two descriptions keep taking one address from each other.
                static WERE: std::sync::Mutex<Option<std::collections::HashSet<(u64, usize)>>> = std::sync::Mutex::new(None);
                let mut were = WERE.lock().unwrap_or_else(|e| e.into_inner());
                let were = were.get_or_insert_default();
                were.insert((address, old));
                REPLACED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                REPLACED[1].fetch_add(u64::from(were.contains(&(address, key))), std::sync::atomic::Ordering::Relaxed);
            }
            self.note_replaced(old);
            self.host.forget_resource(old);
            self.covered_evicted.remove(&old);
            self.texture_released(old);
        }
    }

    /// The title places description `key` at its address while the host still has the copy made
    /// for an earlier placement of it. A key is an address and a description, not a texture:
    /// the title's allocator gives a freed block to the next texture of the same size, and a
    /// description placed there again may stand for another texture (a character's next colour
    /// table in the block of the last one). The scanner would find the new bytes a round later
    /// (6-10 s with a world's copies), too late for work that reads the texture once, right
    /// after the placement (the title packs its small colour tables into a target on the GPU
    /// that way). So the copy is compared with memory
    /// now, read again at the next submission if it differs, and probed at every submission for
    /// a while (the title may fill the block only after it made the view).
    /// Only with `VICTORY_PLACED_AGAIN=1`: no run has shown it to change a picture, and it
    /// writes new contents into a host texture work in flight may still use (shortcut: a new
    /// host texture and rewritten entries would be the safe form).
    fn placed_again(&mut self, key: usize) {
        if !self.reread_placed {
            return;
        }
        let owner = self.owner_of(key);
        let Some(t) = self.textures.get_mut(&owner) else { return };
        // Never read from memory yet (the first read comes anyway), or not filled from it.
        if t.last.is_none() || t.kept_from_memory() || t.info.render_target() || t.info.desc().is_none_or(|d| d.format.is_depth()) {
            return;
        }
        PLACED_AGAIN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pools = self.host.memory();
        let at = t.info.memory as usize;
        let changed = if t.info.size <= PLACED_WHOLE {
            let mut tiled = vec![0u8; t.info.size];
            let _ = read_into(Some(&pools), at, &mut tiled, t.partial);
            t.last != Some(content_hash(&tiled))
        } else {
            // Its samples, as at its last whole read ([`probe_read`]).
            t.probe.is_some_and(|p| p != probe_hash(Some(&pools), at, t.info.size, Some(&t.info.layout), false, t.partial, &mut self.probe_buf))
        };
        if t.hot_until == 0 {
            self.hot_keys.push(owner);
        }
        t.hot_until = self.sync_serial.wrapping_add(u64::from(HOT)).max(1);
        if changed {
            PLACED_AGAIN[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.unloaded.insert(owner);
        }
    }

    /// A placed descriptor created by the title (`placement`), or an existing record copied
    /// to another heap slot. Only creation changes which placement owns overlapping memory.
    #[cfg(target_os = "macos")]
    pub(super) fn placed_view(
        &mut self,
        address: u64,
        key: usize,
        pool: usize,
        info: TextureInfo,
        placement: bool,
    ) {
        if placement {
            self.texture_placed(address, key, pool, info.size);
        } else if self.placed.get(&address).is_some_and(|&(k, _)| k != key) {
            return;
        } else if self.host.is_covered(key) {
            // The title copies the record of a copy given up as covered: the view is in use, the
            // guess that its entries were stale was wrong. It is made again below, and the
            // placement that covered it never covers it again.
            self.host.placed_again(key);
            self.covered_history.revived(key);
            OVERLAP_TRACE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if !self.host.knows(key) {
            // A record first encountered after its memory was mapped is tracked for pool
            // release too, but its discovery is not evidence of a new placement.
            self.placed.entry(address).or_insert((key, pool));
            self.placed_reach = self.placed_reach.max(info.size as u64);
            if !self.alias_placed(address, key, &info) {
                self.texture_created(key, info);
                self.realize(key);
            }
        }
    }

    /// The title copied the record of placed view `key` into another heap entry
    /// (`CopyDescriptors`). A copy another placement covers that is still resident stays: the
    /// title uses the view, so both are live and the pair is exempt from now on. `false` (nothing
    /// done) for any other key. (One already given up is made again by [`Self::placed_view`].)
    #[cfg(target_os = "macos")]
    pub(super) fn copied_while_covered(&mut self, key: usize) -> bool {
        if !self.covered_clear {
            return false;
        }
        let Some(by) = self.covered.remove(&key) else { return false };
        self.covered_epoch.remove(&key);
        self.covered_history.exempt(by, key);
        OVERLAP_TRACE[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Indexes `ranges` (`(pool_id, offset, len)`) under `key` in [`Self::placed_pools`].
    fn track_placed_pools(&mut self, key: usize, ranges: &[(usize, u64, u64)]) {
        self.untrack_placed_pools(key);
        if ranges.is_empty() {
            return;
        }
        for &(pid, off, clen) in ranges {
            self.placed_pool_reach = self.placed_pool_reach.max(clen);
            self.placed_pools
                .entry(pid)
                .or_default()
                .entry(off)
                .or_default()
                .push((key, clen));
        }
        self.placed_chunks.insert(key, ranges.to_vec());
    }

    /// Removes `key`'s physical pool entries from [`Self::placed_pools`].
    fn untrack_placed_pools(&mut self, key: usize) {
        let Some(chunks) = self.placed_chunks.remove(&key) else {
            return;
        };
        for (pid, off, _) in chunks {
            let Some(map) = self.placed_pools.get_mut(&pid) else {
                continue;
            };
            if let Some(entries) = map.get_mut(&off) {
                entries.retain(|&(k, _)| k != key);
                if entries.is_empty() {
                    map.remove(&off);
                }
            }
            if map.is_empty() {
                self.placed_pools.remove(&pid);
            }
        }
    }

    /// Placed copies over `[address, address + size)` (by title VA or by physical pool chunks
    /// `ranges` across VA aliases) that start elsewhere, which placed texture `key` now covers,
    /// are marked covered: given up once nothing uses them ([`Self::give_up_covered`]). Guess: the
    /// title is done with a placed view once it places another over its memory (it does so when it
    /// streams something else in). Never marked: copies that hold what title memory does not
    /// (render targets, depth, GPU-written, ever viewed for unordered access).
    fn give_up_overlapped(
        &mut self,
        address: u64,
        key: usize,
        size: u64,
        ranges: &[(usize, u64, u64)],
    ) {
        let end = address.saturating_add(size);
        let same_addr_old = self.placed.get(&address).map(|&(k, _)| k);
        let mut over: Vec<usize> = self
            .placed
            .range(address.saturating_sub(self.placed_reach)..end)
            .filter(|&(&a, &(k, _))| a != address && k != key)
            .map(|(_, &(k, _))| k)
            .filter(|k| {
                self.textures.get(k).is_some_and(|t| {
                    let o = t.info.memory as u64;
                    o < end
                        && o + t.info.size as u64 > address
                        && self.holds_only_memory(*k, t)
                })
            })
            .collect();
        for &(pid, off, clen) in ranges {
            let Some(map) = self.placed_pools.get(&pid) else {
                continue;
            };
            let pend = off.saturating_add(clen);
            for (&p_off, entries) in map.range(off.saturating_sub(self.placed_pool_reach)..pend) {
                if p_off >= pend {
                    break;
                }
                for &(ok, ok_len) in entries {
                    if ok != key
                        && Some(ok) != same_addr_old
                        && p_off.saturating_add(ok_len) > off
                        && self
                            .textures
                            .get(&ok)
                            .is_some_and(|t| self.holds_only_memory(ok, t))
                    {
                        over.push(ok);
                    }
                }
            }
        }
        over.sort_unstable();
        over.dedup();
        if over.is_empty() {
            return;
        }
        let epoch = self.gpu_epoch;
        self.record_epoch(epoch);
        for old in over {
            if !self.covered_clear || self.covered_history.placed_over(key, old) {
                self.covered.insert(old, key);
                self.covered_epoch.entry(old).or_insert(epoch);
            } else {
                self.covered.remove(&old);
                self.covered_epoch.remove(&old);
            }
        }
    }

    fn record_epoch(&mut self, epoch: u64) {
        if epoch > self.retired_epoch
            && self.pending_epochs.back().is_none_or(|(e, _)| *e < epoch)
            && !self.queue_fences.is_empty()
        {
            self.pending_epochs
                .push_back((epoch, self.queue_fences.values().cloned().collect()));
        }
    }

    /// Whether any other live texture covered by [`Self::holds_only_memory`] in `placed` or
    /// `placed_pools` currently overlaps `key`'s range (used when re-realizing a covered copy).
    fn has_live_placed_overlap(&self, key: usize) -> bool {
        let Some(t) = self.textures.get(&key) else {
            return false;
        };
        if !self.holds_only_memory(key, t) {
            return false;
        }
        let address = t.info.memory as u64;
        let end = address.saturating_add(t.info.size as u64);
        if self
            .placed
            .range(address.saturating_sub(self.placed_reach)..end)
            .filter(|&(_, &(k, _))| k != key)
            .any(|(_, &(k, _))| {
                self.textures.get(&k).is_some_and(|o| {
                    let oa = o.info.memory as u64;
                    oa < end
                        && oa.saturating_add(o.info.size as u64) > address
                        && self.holds_only_memory(k, o)
                })
            })
        {
            return true;
        }
        let Some(chunks) = self.placed_chunks.get(&key) else {
            return false;
        };
        for &(pid, off, clen) in chunks {
            let Some(map) = self.placed_pools.get(&pid) else {
                continue;
            };
            let pend = off.saturating_add(clen);
            for (&p_off, entries) in map.range(off.saturating_sub(self.placed_pool_reach)..pend) {
                if p_off >= pend {
                    break;
                }
                if entries.iter().any(|&(ok, ok_len)| {
                    ok != key
                        && p_off.saturating_add(ok_len) > off
                        && self
                            .textures
                            .get(&ok)
                            .is_some_and(|o| self.holds_only_memory(ok, o))
                }) {
                    return true;
                }
            }
        }
        false
    }

    /// Advances [`Self::retired_epoch`] across GPU epochs whose fences have all completed.
    fn retire_gpu_epochs(&mut self) {
        while let Some((_, fences)) = self.pending_epochs.front() {
            if !fences
                .iter()
                .all(|(f, v)| self.host.backend.completed(f) >= *v)
            {
                break;
            }
            let (epoch, _) = self.pending_epochs.pop_front().expect("front exists");
            self.retired_epoch = self.retired_epoch.max(epoch);
        }
    }

    /// At each sync, give up covered copies ([`Self::give_up_overlapped`]) with no submission
    /// naming them and no list holding them. Guess: entries left showing a memory-only copy are
    /// stale; keep their records null until the title places it again. VICTORY_COVERED_CLEAR=0
    /// keeps upstream's wait: one still shown waits until the title writes another record over
    /// that entry. Under a texture budget (`budget.limit > 0`), a covered copy whose heap entries
    /// were not overwritten yet is also given up once all GPU work queued before it was covered
    /// has finished (`evict_texture`), clearing stale heap entries. One named again later is made
    /// again from title memory.
    ///
    /// shortcut: a sync checks at most [`COVERED_CHECKS`] of them, round-robin (a world keeps ~9,000
    /// covered copies in use, and checking them all took ~8 ms of each submission under the host's
    /// lock), so one is given up up to a sweep late (about a second); upgrade to a mark on the
    /// copies whose entries or lists changed if memory is short.
    pub(super) fn give_up_covered(&mut self) {
        self.retire_gpu_epochs();
        let has_budget = self.budget.limit > 0;
        if self.covered_queue.is_empty() {
            self.covered_queue = self.covered.keys().copied().collect();
        }
        let keys = self.covered_queue.split_off(self.covered_queue.len().saturating_sub(COVERED_CHECKS));
        for k in keys {
            // Covered no more since the sweep began, or by another placement now.
            let Some(&by) = self.covered.get(&k) else { continue };
            let Some(t) = self.textures.get(&k) else {
                self.covered.remove(&k);
                self.covered_epoch.remove(&k);
                continue;
            };
            if self.budget.named.contains_key(&k) || !self.holds_only_memory(k, t)
                || Rc::strong_count(&t.texture) > 2
                || self.heap_read_lately(k)
            {
                continue;
            }
            let covered_epoch = self.covered_epoch.get(&k).copied().unwrap_or(0);
            let evict_shown = has_budget && covered_epoch <= self.retired_epoch;
            let clear = self.host.texture_in_use(k);
            if clear && !evict_shown {
                // Under a texture budget, leave shown covered copies until their GPU epoch
                // retires (PR #428); without a budget, covered-clear may null them now.
                if has_budget || !self.covered_clear {
                    continue;
                }
                if !self.covered_history.may_cover(by, k) {
                    self.covered.remove(&k);
                    self.covered_epoch.remove(&k);
                    continue;
                }
            }
            let info = t.info.clone();
            if clear {
                OVERLAP_TRACE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                OVERLAP_TRACE[3].fetch_add(info.size as u64, std::sync::atomic::Ordering::Relaxed);
            }
            OVERLAP_TRACE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            OVERLAP_TRACE[1].fetch_add(info.size as u64, std::sync::atomic::Ordering::Relaxed);
            if self.covered_clear && !evict_shown {
                self.covered_history.record(by, k);
                self.host.cover_texture(k);
            } else {
                self.host.evict_texture(k);
                self.covered_evicted.insert(k);
            }
            self.texture_released(k);
            self.pending.insert(k, info);
        }
    }

    /// A placed R9G9B9E5 texture `key` over a live R32_UINT resource object at the same memory
    /// with the same extent (the title reads as floats what compute wrote as integers): `key`
    /// names the object's host texture, which its views cast, instead of a copy only title memory
    /// fills, which the GPU never writes and which reads zero. The two descriptions need not give
    /// the same bytes: the title describes some of these views with another mip count or tile
    /// mode than the object (their sizes in memory differ), and the texture is the GPU's either
    /// way; a view's levels are cut to those the object has. Of several objects there (one made
    /// anew before the old one is released) the newest is taken. `false` (nothing done) for any
    /// other placed texture.
    ///
    /// With `VICTORY_PLACED_SHARE` the same goes for any placed view over a live texture the GPU
    /// writes (a target, one for unordered access, or one a copy, draw or dispatch was recorded
    /// into: a compressor's block-compressed result) that one host texture can show
    /// ([`TextureInfo::shows_placed_wide`]): the D3D12 path's rule (`resource::alias_source`),
    /// for the pairs Metal can view.
    pub fn alias_placed(&mut self, address: u64, key: usize, info: &TextureInfo) -> bool {
        let wide = switch::on(switch::SHARE);
        if info.format != 67 && !wide {
            return false;
        }
        // Realized objects first, the last made of them; then one no view has named yet.
        let mut obj = None;
        if info.format == 67 {
            obj = self
                .textures
                .iter()
                .filter(|&(&k, t)| !is_placed_key(k) && t.info.shows_placed(info))
                .max_by_key(|(_, t)| t.serial)
                .map(|(&k, _)| k)
                .or_else(|| self.copies_of.iter().find(|&(&k, (_, i))| !is_placed_key(k) && i.shows_placed(info)).map(|(&k, _)| k))
                .or_else(|| self.pending.iter().find(|&(&k, i)| !is_placed_key(k) && i.shows_placed(info)).map(|(&k, _)| k));
        }
        if obj.is_none() && wide {
            // Only realized ones: one made later takes the view then ([`Self::share_late`]).
            obj = self
                .at_memory
                .get(&(address as usize))
                .into_iter()
                .flatten()
                .copied()
                .filter(|&k| k != key && !is_placed_key(k))
                .filter(|k| self.textures.get(k).is_some_and(|t| (t.gpu_written || t.info.written_kind()) && t.info.shows_placed_wide(info)))
                .max_by_key(|k| self.textures[k].serial);
            if obj.is_none()
                && let Some(src) = self.copy_source_at(address, key, info)
            {
                // A texture of its own, which the object's is copied into after each write.
                self.texture_created(key, info.clone());
                self.realize(key);
                self.copy_into_placed(src, key);
                return true;
            }
        }
        let Some(obj) = obj else {
            return false;
        };
        self.share_with(address, key, info, obj, "object first")
    }

    /// Resource object `obj` was made at memory placed view `placed` names. A view met before its
    /// object exists has a copy of its own (title memory's, zeros), and one that shared an older
    /// object there shows that one's texture; neither is written by the GPU again, and the title
    /// does not place the view anew (its record is unchanged), so it is moved here.
    fn alias_placed_late(&mut self, placed: usize, obj: usize) {
        let Some(object) = self.pending.get(&obj) else { return };
        let address = object.memory as u64;
        let info = self
            .textures
            .get(&placed)
            .map(|t| &t.info)
            .or_else(|| self.copies_of.get(&placed).map(|(_, i)| i))
            .or_else(|| self.pending.get(&placed))
            .or_else(|| self.shared.values().flatten().find(|(_, k, _)| *k == placed).map(|(_, _, i)| i));
        let Some(info) = info.filter(|i| object.shows_placed(i)).cloned() else { return };
        self.share_with(address, placed, &info, obj, "placed first");
    }

    /// Placed view `key` (described by `info`) names the host texture of object `obj` from now on.
    fn share_with(&mut self, address: u64, key: usize, info: &TextureInfo, obj: usize, order: &'static str) -> bool {
        let Some(texture) = self.texture_of(obj) else { return false };
        // What the view showed until now goes: a copy of its own, or its share of another object.
        for views in self.shared.values_mut() {
            views.retain(|(_, k, _)| *k != key);
        }
        self.shared.retain(|_, views| !views.is_empty());
        let had_copy = self.textures.contains_key(&key) || self.copies_of.contains_key(&key) || self.pending.contains_key(&key);
        if had_copy {
            self.texture_released(key);
        }
        if self.host.knows(key) {
            // Entries that show the old texture are written again, whatever their records say.
            self.host.forget_resource(key);
        }
        self.host.register_texture(key, &texture);
        // The view's levels are the object's texture's: all of them for one made as GPU-written,
        // without its top for a large sampled one a copy went into.
        let owner = self.owner_of(obj);
        let dropped = self.host.dropped_count(owner);
        let levels = self.textures.get(&owner).map_or(0, |t| t.info.layout.mips.len().max(1));
        self.host.set_dropped_levels(key, dropped, levels.saturating_sub(dropped));
        self.shared.entry(obj).or_default().push((address, key, info.clone()));
        if switch::on(switch::SHARE) || switch::on(switch::REMIRROR) {
            // Entries a shader reaches by an index it computes are in no table: written now.
            self.host.remirror_shown(key);
        }
        static ALIASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = ALIASED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 1000 {
            let object = self.textures.get(&self.owner_of(obj)).map(|t| &t.info);
            // How the two descriptions differ, where they do (the cases an exact match missed).
            let differs = object.filter(|o| o.size != info.size || o.layout != info.layout).map(|o| {
                format!(
                    "object {} bytes, {} levels, swizzle {:#x}; view {} bytes, {} levels, swizzle {:#x}",
                    o.size, o.layout.mips.len(), o.layout.desc.swizzle.0, info.size, info.layout.mips.len(), info.layout.desc.swizzle.0
                )
            });
            if info.format == 67 {
                tracing::info!(placed = format!("{key:#x}"), object = format!("{obj:#x}"), address = format!("{address:#x}"), w = info.width, h = info.height, order, had_copy, ?differs, aliased = n, "a placed R9G9B9E5 view shares an R32_UINT texture");
            } else {
                let object_format = object.map(|o| o.format);
                tracing::info!(placed = format!("{key:#x}"), object = format!("{obj:#x}"), address = format!("{address:#x}"), format = info.format, ?object_format, w = info.width, h = info.height, order, had_copy, ?differs, aliased = n, "a placed view shares the texture the GPU writes at its memory");
            }
        }
        true
    }

    /// The resource object whose host texture placed view `key` names ([`Self::alias_placed`]).
    fn sharing_object(&self, key: usize) -> Option<usize> {
        self.shared.iter().find(|(_, views)| views.iter().any(|(_, k, _)| *k == key)).map(|(&object, _)| object)
    }

    /// Releases the textures placed in pools the title released since the last call.
    fn release_placed(&mut self) {
        let gone = self.host.released_pools();
        if gone.is_empty() {
            return;
        }
        let dead: Vec<u64> = self
            .placed
            .iter()
            .filter(|(_, (_, pool))| gone.contains(pool))
            .map(|(&a, _)| a)
            .collect();
        let mut keys = HashSet::new();
        for a in dead {
            let (key, _) = self.placed.remove(&a).expect("listed above");
            self.host.release_resource(key);
            self.covered_evicted.remove(&key);
            self.texture_released(key);
            keys.insert(key);
        }
        self.covered_history.forget(&keys);
    }

    /// Brings the textures the host samples up to date with title memory: those whose memory
    /// changed since their last upload are detiled again.
    pub fn sync_textures(&mut self) {
        let keys: Vec<usize> = self
            .textures
            .iter()
            .filter(|(_, t)| !t.info.render_target())
            .map(|(&k, _)| k)
            .collect();
        let jobs = self.jobs(keys);
        self.sync(jobs);
    }

    /// What a submission does: the textures not uploaded yet, and those the scanner or hot probe
    /// found changed since. (`glue::submit` takes the same steps, the middle one without the
    /// host's lock.)
    pub fn sync_dirty(&mut self) {
        let jobs = self.sync_jobs();
        self.sync(jobs);
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn sync_dirty_without_probe_deadline(&mut self) {
        let jobs = self.sync_jobs_within(None);
        self.sync(jobs);
    }

    /// Reads `jobs` and uploads what changed.
    pub(super) fn sync(&mut self, jobs: Vec<Job>) {
        for batch in batches(jobs) {
            let prepared = prepare(&batch);
            self.sync_apply(prepared);
        }
    }

    /// The textures a submission must read: those not uploaded yet, and those the scanner or
    /// the probes of hot and blank textures found changed.
    pub(super) fn sync_jobs(&mut self) -> Vec<Job> {
        self.sync_jobs_within(Some(PROBE_BUDGET))
    }

    /// [`Self::sync_jobs`] with `budget` of time for each round of probes (none: every hot and
    /// blank texture is probed).
    pub(super) fn sync_jobs_within(&mut self, budget: Option<std::time::Duration>) -> Vec<Job> {
        let mut dirty = self.begin_sync();
        // Scanner content-hash hits are confirmed writes; whole-verify probes are not.
        let mut confirmed = dirty.clone();
        let pools = self.host.memory();
        // Hot textures (a movie's planes, a glyph cache) are probed synchronously, round-robin within
        // a time budget so world streaming (thousands of blank textures) never stalls submissions;
        // the ones that changed lately first, then the blank ones.
        let started = std::time::Instant::now();
        let until = budget.map(|budget| started + budget);
        probe_round(&pools, &mut self.textures, &mut self.hot_keys, &mut self.hot_cursor, until, Some(self.sync_serial), &mut self.probe_buf, &mut dirty, &mut confirmed);
        // The blank ones get a budget of their own: a busy movie must not starve its next planes.
        let hot = std::time::Instant::now();
        let until = budget.map(|budget| hot + budget);
        probe_round(&pools, &mut self.textures, &mut self.blank_keys, &mut self.blank_cursor, until, None, &mut self.probe_buf, &mut dirty, &mut confirmed);
        sync_phase(lock_traced(), 3, started);
        if env_set!("VICTORY_TRACE_TEXTURE_SYNC") {
            SyncCost { probe: [hot - started, hot.elapsed()], hot: self.hot_keys.len() as u64, ..Default::default() }.log(self.shared.len());
        }
        let unloaded = std::mem::take(&mut self.unloaded);
        self.jobs(self.filter_change_proportional(keys_to_sync(&unloaded, &dirty), &unloaded, &confirmed))
    }

    /// Staging ranges the platform write watch may arm: `(key, start, end)` from watched textures.
    #[cfg(target_os = "macos")]
    pub(crate) fn texture_watch_ranges(&self) -> Vec<(usize, usize, usize)> {
        watch(|w| {
            w.entries
                .iter()
                .map(|(&key, &(at, size, _, _))| (key, at, at.saturating_add(size)))
                .collect()
        })
    }

    /// Drop already-uploaded keys whose armed staging has no dirty page (arm64 change signal).
    /// Confirmed content changes (scanner / probe sample / blank→written) are never skipped.
    fn filter_change_proportional(
        &self,
        keys: Vec<usize>,
        unloaded: &HashSet<usize>,
        confirmed: &HashSet<usize>,
    ) -> Vec<usize> {
        if !super::change_proportional::textures_ok() {
            return keys;
        }
        let skip = super::change_proportional::TextureSkip::capture();
        keys.into_iter()
            .filter(|key| {
                let Some(t) = self.textures.get(key) else {
                    return true;
                };
                super::change_proportional::keep_texture_key(
                    *key,
                    unloaded.contains(key),
                    confirmed.contains(key),
                    &skip,
                    t.info.memory as usize,
                    t.info.size,
                )
            })
            .collect()
    }

    fn begin_sync(&mut self) -> std::collections::HashSet<usize> {
        self.sync_serial = self.sync_serial.wrapping_add(1);
        self.release_placed();
        for key in self.host.take_wanted() {
            self.realize(key);
        }
        let timed = lock_traced();
        let t = std::time::Instant::now();
        self.keep_to_budget();
        let t = sync_phase(timed, 1, t);
        self.give_up_covered();
        self.trim_heap_reads();
        sync_phase(timed, 2, t);
        self.stale_audit();
        let pools = self.host.memory();
        self.upgrade_trimmed_textures(&pools);
        let mut dirty = watch(|w| std::mem::take(&mut w.dirty));
        #[cfg(target_os = "macos")]
        if super::title_tex_release::wanted() {
            dirty.extend(super::title_tex_release::take_write_dirty());
        }
        dirty
    }

    /// Snapshot only CPU metadata. No Rc or Metal object may cross the unlocked interval.
    #[cfg(target_os = "macos")]
    pub(super) fn probe_jobs(&mut self) -> (Vec<Job>, ProbeJobs) {
        let dirty = self.begin_sync();
        let confirmed = dirty.clone();
        let unloaded = std::mem::take(&mut self.unloaded);
        let initial = self.jobs(self.filter_change_proportional(keys_to_sync(&unloaded, &dirty), &unloaded, &confirmed));
        let serial = self.sync_serial;
        self.hot_keys.retain(|key| {
            let Some(t) = self.textures.get_mut(key) else { return false };
            if t.hot_until < serial || t.kept_from_memory() { t.hot_until = 0; }
            t.hot_until != 0
        });
        self.blank_keys.retain(|key| self.textures.get(key).is_some_and(|t| t.blank && !t.kept_from_memory()));
        let pool_dirty = self.host.memory().dirty();
        let write_skip = super::change_proportional::TextureSkip::capture();
        let snapshot = |keys: &[usize], cursor: usize| {
            keys.iter().cycle().skip(if keys.is_empty() { 0 } else { cursor % keys.len() })
                .take(keys.len().min(PROBE_JOBS)).filter_map(|key| {
                    let t = self.textures.get(key)?;
                    let at = t.info.memory as usize;
                    if !probe_needed(&pool_dirty, &write_skip, *key, at, t.info.size) {
                        return None;
                    }
                    Some(ProbeJob {
                        key: *key, serial: t.serial, last: t.last, uploads: t.uploads,
                        at, size: t.info.size, layout: t.info.layout.clone(), partial: t.partial,
                    })
                }).collect()
        };
        let jobs = ProbeJobs {
            memory: self.host.memory(), serial,
            rounds: [snapshot(&self.hot_keys, self.hot_cursor), snapshot(&self.blank_keys, self.blank_cursor)],
        };
        (initial, jobs)
    }

    /// Reject results if release/replacement, an upload/copy-back, or GPU ownership intervened.
    #[cfg(target_os = "macos")]
    pub(super) fn apply_probes(&mut self, results: ProbeResults) -> Vec<Job> {
        let mut dirty = std::collections::HashSet::new();
        let mut confirmed = std::collections::HashSet::new();
        for (round, entries) in results.rounds.into_iter().enumerate() {
            let mut last = None;
            let mut remove = std::collections::HashSet::new();
            let (mut whole, mut spare) = (0, 0);
            for (visited, (job, sample)) in entries.into_iter().enumerate() {
                if visited >= MIN_SYNC_HOT && whole >= WHOLE_BUDGET { break; }
                last = Some(job.key);
                let Some(t) = self.textures.get_mut(&job.key).filter(|t| job.current(t)) else {
                    #[cfg(target_os = "macos")]
                    victory_metal::frame_time::count(victory_metal::frame_time::Metric::ProbeStale, 1);
                    continue;
                };
                if apply_probe(t, job.key, (round == 0).then_some(results.serial), sample, &mut dirty, &mut confirmed, &mut whole, &mut spare) {
                    remove.insert(job.key);
                }
            }
            let (keys, cursor) = if round == 0 { (&mut self.hot_keys, &mut self.hot_cursor) }
                else { (&mut self.blank_keys, &mut self.blank_cursor) };
            let resume = last.and_then(|last| keys.iter().position(|k| *k == last)).map(|i| i + 1);
            if let Some(resume) = resume { *cursor = keys[..resume].iter().filter(|k| !remove.contains(k)).count(); }
            keys.retain(|k| !remove.contains(k));
            if keys.is_empty() { *cursor = 0; } else { *cursor %= keys.len(); }
        }
        let unloaded = HashSet::new();
        self.jobs(self.filter_change_proportional(dirty.into_iter().collect(), &unloaded, &confirmed))
    }

    pub(super) fn jobs(&self, keys: Vec<usize>) -> Vec<Job> {
        let pools = self.host.memory();
        let pool_dirty = texture_dirty_on().then(|| pools.dirty());
        let write_skip = texture_dirty_on().then(super::change_proportional::TextureSkip::capture);
        let seen = watch(|w| {
            keys.iter()
                .filter_map(|k| w.seen.get(k).copied().map(|h| (*k, h)))
                .collect::<HashMap<_, _>>()
        });
        let job = |key| {
            let t = self.textures.get(&key)?;
            // Depth-stencil memory is not laid out as the host's texels are (`realize`).
            if t.info.desc().is_some_and(|d| d.format.is_depth()) || t.kept_from_memory() {
                return None;
            }
            let at = t.info.memory as usize;
            let proven = match (&pool_dirty, &write_skip) {
                (Some(d), Some(s)) => dirty_proven(d, s, key, at, t.info.size, t.last.is_none()),
                _ => t.last.is_none(),
            };
            Some(Job {
                key,
                serial: t.serial,
                pools: pools.clone(),
                memory: at,
                size: t.info.size,
                format: t.info.format,
                dimension: t.info.dimension,
                layout: t.info.layout.clone(),
                last: t.last,
                uploaded_mips: t.uploaded_mips,
                partial: t.partial,
                skip: t.dropped,
                uploads: t.uploads,
                dirty_proven: proven,
                seen_hash: seen.get(&key).copied(),
            })
        };
        let out: Vec<Job> = keys.into_iter().filter_map(job).collect();
        if !out.is_empty() {
            watch(|w| {
                for j in &out {
                    if w.entries.contains_key(&j.key) {
                        *w.epoch.entry(j.key).or_default() += 1;
                    }
                }
            });
        }
        out
    }

    /// Expands any live trimmed textures whose previously unmapped leading fine mips now have pool
    /// mappings, re-mirroring heap entries and queueing them for fresh detile upload.
    fn upgrade_trimmed_textures(&mut self, pools: &PoolTable) {
        let pool_gen = pools.generation();
        if self.trimmed.is_empty() || pool_gen == self.trimmed_pool_gen {
            return;
        }
        self.trimmed_pool_gen = pool_gen;
        let keys: Vec<usize> = self.trimmed.iter().copied().collect();
        for key in keys {
            let Some((new_dropped, floor, new_desc)) = self.textures.get(&key).and_then(|t| {
                let d = unmapped_leading_mips(&t.info, pools);
                (d < t.dropped)
                    .then(|| t.info.host_desc_with(d).map(|desc| (d, t.info.dropped_levels(), desc)))
                    .flatten()
            }) else {
                if !self.textures.contains_key(&key) {
                    self.trimmed.remove(&key);
                }
                continue;
            };
            let Ok(new_tex) = self.host.texture(&new_desc) else {
                continue;
            };
            if let Some(t) = self.textures.get_mut(&key) {
                let new_bytes = if new_dropped > 0 {
                    host_texture_bytes(&new_desc)
                } else {
                    t.info.size as u64
                };
                let old_bytes = t.host_bytes;
                self.budget.live = self.budget.live.saturating_sub(old_bytes) + new_bytes;
                t.host_bytes = new_bytes;
                t.texture = new_tex.clone();
                t.dropped = new_dropped;
                t.uploaded_mips = 0;
                t.last = None;
                t.partial = new_dropped > floor;
                #[cfg(target_os = "macos")]
                t.target_views.clear();
            }
            self.host.upgrade_texture(key, &new_tex, new_dropped, new_desc.mips);
            let sharers: Vec<usize> = self
                .copies_of
                .iter()
                .filter(|(_, (o, _))| *o == key)
                .map(|(&s, _)| s)
                .collect();
            for sharer in sharers {
                self.host.upgrade_texture(sharer, &new_tex, new_dropped, new_desc.mips);
            }
            self.unloaded.insert(key);
            if new_dropped <= floor {
                self.trimmed.remove(&key);
            }
        }
    }

    /// Bookkeeping for what [`prepare`] detiled, returning Metal uploads to run outside TITLE.
    /// Call [`PendingUploads::run`] / [`PendingUploads::run_offlock`] before the next pump that
    /// may sample these textures (see `BLOCK_TITLE_PUMP`).
    pub(super) fn sync_apply_bookkeep(&mut self, prepared: Prepared) -> PendingUploads<B> {
        let Title {
            host,
            textures,
            sync_serial,
            hot_keys,
            blank_keys,
            stats,
            ..
        } = self;
        let started = std::time::Instant::now();
        let mut cost = SyncCost { batches: 1, prepare: prepared.took, ..Default::default() };
        let mut read = Vec::new();
        let mut pending = PendingUploads { items: Vec::new(), gpu: Vec::new() };
        for r in prepared.ready {
            cost.textures += 1;
            cost.bytes += r.bytes as u64;
            cost.read += r.cost[0];
            cost.hash += r.cost[1];
            cost.detile += r.cost[2];
            cost.unreadable += u64::from(r.unreadable);
            // Released while it was read (its key may name another texture by now).
            // Or a copy into it was recorded while it was read: the GPU's from now on.
            let Some(t) = textures.get_mut(&r.key).filter(|t| t.serial == r.serial && !t.kept_from_memory()) else {
                continue;
            };
            let key = r.key;
            t.partial = r.unreadable;
            t.skipped = 0;
            let entry = (t.info.memory as usize, t.info.size, t.info.render_target(), t.serial);
            cost.first += u64::from(t.last.is_none());
            // What a probe of this memory reads: the next one reports a write since, not this
            // content again (a texture's first probe used to, and that was a whole read wasted).
            let sampled = t.probe.replace(r.probe);
            // `last` again: a copy back into title memory may have moved it meanwhile.
            let changed = t.last != Some(r.hash);
            let cpu = r.levels.filter(|_| changed);
            let gpu = r.gpu.filter(|_| changed);
            let applied = match (cpu, gpu) {
                (Some((levels, bits, result)), _) => {
                    if !levels.is_empty() {
                        pending.items.push((Rc::clone(&t.texture), levels));
                    }
                    Some((bits, result))
                }
                // Queue GPU plans for offlock (same build-under / do-after as CPU levels);
                // encode stays out of HoldSync.
                (_, Some((plan, bits, result))) => {
                    if result.is_ok() && !plan.is_empty() {
                        pending.gpu.push((Rc::clone(&t.texture), r.memory, r.bytes, plan));
                    }
                    Some((bits, result))
                }
                _ => None,
            };
            let Some((detiled_mips, detiled)) = applied else {
                // Nothing changed since the last upload: if its previous write missed the samples,
                // this follow-up whole read has checked for an immediate next write, and further
                // checks return to `WHOLE_EVERY` within `WHOLE_SPARE` with backoff.
                if t.sampled_sees_writes {
                    t.unchanged_whole = t.unchanged_whole.saturating_add(1);
                } else {
                    t.sampled_sees_writes = true;
                }
                if !t.kept_from_memory() {
                    read.push((key, entry, r.hash, r.unreadable));
                }
                cost.unchanged += 1;
                continue;
            };
            t.unchanged_whole = 0;
            if let Some(sampled) = sampled {
                // Whoever found this write: one its samples do not show has it read whole at
                // every probe while it is hot, one they show only now and then.
                t.sampled_sees_writes = sampled != r.probe;
            }
            cost.blank += u64::from(r.blank);
            if !t.info.render_target() {
                if r.blank && !t.blank {
                    blank_keys.push(key);
                } else if !r.blank {
                    // First contentful upload too: deferred planes skip blank_keys and used to
                    // stay cold when `uploads > 0` was required (green until the scanner).
                    if t.blank {
                        blank_keys.retain(|&k| k != key);
                    }
                    if t.hot_until == 0 {
                        hot_keys.push(key);
                    }
                    // First contentful only: short window ([`HOT_FIRST`]). A rewrite inside it
                    // (or blank-then-content, where `uploads >= 1` already) takes the full [`HOT`].
                    let window = if t.uploads == 0 { HOT_FIRST } else { HOT };
                    t.hot_until = sync_serial.wrapping_add(u64::from(window));
                }
                t.blank = r.blank;
            }
            // Pass trace: uploads from title memory into textures the GPU writes (targets, UAVs).
            if super::pass_on() && (t.info.render_target() || t.info.flags & UNORDERED_ACCESS != 0) {
                eprintln!("PASSUPLOAD key={key:#x} fmt={} {}x{} at={:#x} rt={} uav={} uploads={} blank={} unreadable={}", t.info.format, t.info.width, t.info.height, t.info.memory as usize, t.info.render_target(), t.info.flags & UNORDERED_ACCESS != 0, t.uploads, r.blank, r.unreadable);
            }
            t.last = Some(r.hash);
            match detiled {
                Ok(()) => {
                    t.uploads += 1;
                    stats.detiles += 1;
                    if !t.info.render_target() && t.info.flags & UNORDERED_ACCESS == 0 {
                        t.uploaded_mips = if r.blank { 0 } else { t.uploaded_mips | detiled_mips };
                    }
                    #[cfg(target_os = "macos")]
                    if super::title_tex_release::wanted() && !r.blank {
                        let is_depth = t.info.desc().is_some_and(|d| d.format.is_depth());
                        let memory_only = !t.info.render_target()
                            && !t.gpu_written
                            && !is_depth
                            && !host.ever_unordered(key);
                        let write_oracle = texture_dirty_on();
                        // Trap/check restore via ensure_present, so CPU detile / scan may read after restore.
                        let host_may_read_tiled = false;
                        let input = super::title_tex_release::ReleaseInput {
                            memory_only,
                            write_oracle_armed: write_oracle,
                            host_may_read_tiled,
                            read_observed: super::title_tex_release::is_poisoned(key),
                            format: t.info.format,
                            addressable: t.info.layout.addressable(),
                            is_depth,
                        };
                        // SAFETY: title texture memory range the upload just read.
                        unsafe {
                            super::title_tex_release::maybe_release_after_upload(
                                key,
                                t.info.memory.cast_mut(),
                                t.info.size,
                                input,
                            );
                        }
                    }
                }
                Err(e) => {
                    // Count + stamp last so this content is not retried every frame; never stall.
                    stats.undetilable += 1;
                    static WARNED: std::sync::OnceLock<std::sync::Mutex<HashSet<usize>>> =
                        std::sync::OnceLock::new();
                    let warned = WARNED.get_or_init(|| std::sync::Mutex::new(HashSet::new()));
                    let first = warned.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
                    if first {
                        tracing::warn!(
                            texture = key,
                            undetilable = stats.undetilable,
                            error = %e,
                            "a title texture was not detiled"
                        );
                    }
                }
            }
            if env_set!("VICTORY_TRACE_TEXTURE_PROBE") && !t.info.render_target() {
                eprintln!(
                    "texture sync key={key:#x} fmt={} {}x{} size={} uploads={} blank={} hot_until={} skipped={}",
                    t.info.format, t.info.width, t.info.height, t.info.size, t.uploads, t.blank, t.hot_until, t.skipped
                );
            }
            if !t.kept_from_memory() {
                read.push((key, entry, r.hash, r.unreadable));
            }
        }
        let pools = host.memory();
        watch(|w| {
            for (key, entry, hash, unreadable) in read {
                let (_, _, target, serial) = entry;
                let watch_entry = if target {
                    w.entries.get(&key).is_some_and(|e| e.3 == serial)
                } else {
                    w.entries.entry(key).or_insert(entry).3 == serial
                };
                if watch_entry {
                    w.pools.entry(key).or_insert_with(|| pools.clone());
                    *w.epoch.entry(key).or_default() += 1;
                    if unreadable {
                        w.partial.insert(key);
                    } else {
                        w.partial.remove(&key);
                    }
                    // Host holds `hash`: clear dirty even on the first insert (else prepare re-hashes).
                    w.seen.insert(key, hash);
                    w.dirty.remove(&key);
                }
            }
        });
        if env_set!("VICTORY_TRACE_TEXTURE_SYNC") {
            cost.upload = started.elapsed();
            cost.log(self.shared.len());
        }
        pending
    }

    /// Bookkeep then upload under the caller's TITLE hold (tests / `sync_dirty`).
    pub(super) fn sync_apply(&mut self, prepared: Prepared) {
        let pending = self.sync_apply_bookkeep(prepared);
        pending.run(&self.host.backend);
        // Tests / locked sync path: CPU-wait GPU detile (title submit folds the wait instead).
        self.host.backend.finish_texture_uploads();
    }
}

/// Detiled levels / GPU run plans claimed under TITLE; [`Self::run`] / [`Self::run_offlock`]
/// write them after the HoldSync bookkeep take (build-under / do-after).
pub(super) struct PendingUploads<B: ResourceBackend> {
    items: Vec<(Rc<B::Texture>, Vec<Level>)>,
    gpu: Vec<(Rc<B::Texture>, usize, usize, Vec<GpuLevel>)>,
}

impl<B: ResourceBackend> PendingUploads<B> {
    pub(super) fn empty() -> Self {
        Self { items: Vec::new(), gpu: Vec::new() }
    }

    pub(super) fn run(&self, backend: &B) {
        self.run_uploads(backend);
    }

    fn run_uploads(&self, backend: &B) {
        for (tex, memory, bytes, plan) in &self.gpu {
            for l in plan {
                backend.upload_texture_runs(
                    tex,
                    l.mip,
                    l.slice,
                    *memory as *const u8,
                    *bytes,
                    &l.runs,
                    l.row,
                    l.slice_pitch,
                    l.linear_len,
                );
            }
        }
        if !self.gpu.is_empty() {
            backend.flush_texture_uploads();
        }
        for (tex, levels) in &self.items {
            upload_levels(backend, tex, levels);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty() && self.gpu.is_empty()
    }
}

/// `VICTORY_UPLOAD_THREAD=1`: encode/flush texture uploads on a worker thread; present waits for
/// commit before clearing `BLOCK_TITLE_PUMP`. GPU sample order stays on `blit_event`.
fn upload_thread_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_UPLOAD_THREAD").as_deref(), Ok("1")))
}

#[cfg(target_os = "macos")]
impl PendingUploads<victory_metal::metal::Metal> {
    /// Uploads without TITLE; caller sets `BLOCK_TITLE_PUMP`. `backend` is the title Metal
    /// (submit `ORDER` held; blit_* only on this path).
    ///
    /// With `VICTORY_UPLOAD_THREAD=1`, blit encode/flush runs on a joined worker so the presenting
    /// thread is not inside `copyFromBuffer` / `checkDependentBlits`. Half-upload safety: caller
    /// keeps `BLOCK_TITLE_PUMP` until this returns (commit done); title CBs GPU-wait `blit_event`
    /// via `take_blit_wait` before sampling.
    pub(super) fn run_offlock(&self, backend: &victory_metal::metal::Metal) {
        let _t = victory_metal::frame_time::Timer::new(victory_metal::frame_time::Metric::SyncUpload);
        if !upload_thread_on() {
            self.run_uploads(backend);
            return;
        }
        // Metal / PendingUploads are !Sync. Pass addresses as usize (Send); worker alone touches
        // blit_* while BLOCK_TITLE_PUMP is held; join before the caller clears the block.
        let pending_addr = self as *const Self as usize;
        let backend_addr = backend as *const _ as usize;
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        let join = std::thread::Builder::new()
            .name("victory-upload".into())
            .spawn(move || {
                // SAFETY: caller joins before dropping self/backend; BLOCK holds title pump.
                unsafe {
                    let pending = &*(pending_addr as *const PendingUploads<victory_metal::metal::Metal>);
                    let metal = &*(backend_addr as *const victory_metal::metal::Metal);
                    pending.run_uploads(metal);
                }
                flag.store(true, std::sync::atomic::Ordering::Release);
            })
            .expect("victory-upload thread");
        join.join().expect("victory-upload join");
        assert!(
            done.load(std::sync::atomic::Ordering::Acquire),
            "upload worker must finish before BLOCK_TITLE_PUMP clears"
        );
    }
}

// Bound the hot/blank working set copied under TITLE, preserving round-robin coverage and
// the existing time budget. Unvisited textures remain watched and retain their place next time.
#[cfg(target_os = "macos")]
const PROBE_JOBS: usize = 1024;
#[cfg(target_os = "macos")]
struct ProbeJob {
    key: usize,
    serial: u64,
    last: Option<ContentHash>,
    uploads: u64,
    at: usize,
    size: usize,
    layout: Layout,
    partial: bool,
}
#[cfg(target_os = "macos")]
impl ProbeJob {
    fn current<B: ResourceBackend>(&self, t: &Tracked<B>) -> bool {
        self.serial == t.serial && self.last == t.last && self.uploads == t.uploads && !t.kept_from_memory()
    }
}
#[cfg(target_os = "macos")]
pub(super) struct ProbeJobs {
    memory: Arc<PoolTable>,
    serial: u64,
    rounds: [Vec<ProbeJob>; 2],
}
#[cfg(target_os = "macos")]
pub(super) struct ProbeResults {
    serial: u64,
    rounds: [Vec<(ProbeJob, ProbeSample)>; 2],
}

#[cfg(target_os = "macos")]
pub(super) fn read_probes(jobs: ProbeJobs) -> ProbeResults {
    let mut rounds = [Vec::new(), Vec::new()];
    let parallel = super::parallel_host::enabled();
    let threads = super::parallel_host::workers();
    for (round, entries) in jobs.rounds.into_iter().enumerate() {
        if entries.is_empty() {
            continue;
        }
        let until = std::time::Instant::now() + PROBE_BUDGET;
        // Bound how many we attempt so the parallel fan-out still respects the time budget.
        let mut budgeted = Vec::with_capacity(entries.len().min(PROBE_JOBS));
        for job in entries {
            if budgeted.len() >= MIN_SYNC_HOT && std::time::Instant::now() >= until {
                break;
            }
            budgeted.push(job);
            if budgeted.len() >= PROBE_JOBS {
                break;
            }
        }
        let memory = &jobs.memory;
        let samples = if parallel && budgeted.len() > 1 {
            let n = budgeted.len();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let done = std::sync::Mutex::new(Vec::with_capacity(n));
            let work = || {
                let mut scratch = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let job = &budgeted[i];
                    let sample = if round == 0 {
                        ProbeSample::Hot(probe_hash(
                            Some(memory),
                            job.at,
                            job.size,
                            Some(&job.layout),
                            false,
                            job.partial,
                            &mut scratch,
                        ))
                    } else {
                        ProbeSample::Blank(probe_nonzero(job.at, job.size, &job.layout, &mut scratch))
                    };
                    done.lock().unwrap_or_else(|e| e.into_inner()).push((i, sample));
                }
            };
            let workers = threads.min(n).max(1);
            std::thread::scope(|s| {
                for _ in 1..workers {
                    let _ = std::thread::Builder::new()
                        .name("victory probe read".into())
                        .spawn_scoped(s, &work);
                }
                work();
            });
            let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
            done.sort_by_key(|&(i, _)| i);
            done.into_iter().map(|(_, s)| s).collect::<Vec<_>>()
        } else {
            let mut scratch = Vec::new();
            budgeted
                .iter()
                .map(|job| {
                    if round == 0 {
                        ProbeSample::Hot(probe_hash(
                            Some(memory),
                            job.at,
                            job.size,
                            Some(&job.layout),
                            false,
                            job.partial,
                            &mut scratch,
                        ))
                    } else {
                        ProbeSample::Blank(probe_nonzero(job.at, job.size, &job.layout, &mut scratch))
                    }
                })
                .collect::<Vec<_>>()
        };
        rounds[round] = budgeted.into_iter().zip(samples).collect();
        victory_metal::frame_time::count(
            victory_metal::frame_time::Metric::ProbeReads,
            rounds[round].len() as u64,
        );
    }
    ProbeResults { serial: jobs.serial, rounds }
}

/// A texture whose memory a submission reads: what the reading needs, taken under the host's lock
/// so that [`prepare`] runs without it.
pub(super) struct Job {
    pub(super) key: usize,
    serial: u64,
    pools: Arc<PoolTable>,
    memory: usize,
    size: usize,
    format: u32,
    dimension: Dimension,
    layout: Layout,
    /// The hash of what the host texture holds: memory that still hashes to it is not detiled.
    last: Option<ContentHash>,
    uploaded_mips: u32,
    /// Whether an earlier whole read met an unmapped or protected range.
    partial: bool,
    /// Top levels the host texture was made without ([`TextureInfo::dropped_levels`]).
    skip: usize,
    uploads: u64,
    /// Pool dirty / write-watch / first upload: content changed without a prepare hash.
    dirty_proven: bool,
    /// Scanner's last whole hash when it marked this key dirty (reuse; skip re-hash).
    seen_hash: Option<ContentHash>,
}

/// What a [`Job`]'s memory held when [`prepare`] read it.
struct Ready {
    key: usize,
    serial: u64,
    bytes: usize,
    hash: ContentHash,
    /// Title address of the tiled bytes ([`Job::memory`]): GPU detile wraps this range.
    memory: usize,
    /// What a sampled probe of that memory hashes to ([`probe_hash`]).
    probe: ContentHash,
    /// Some of it could not be read (and counts as zeros).
    unreadable: bool,
    /// All zeros.
    blank: bool,
    /// Detiled levels, bitmask of mips detiled, and how that went; `None` when the host texture
    /// holds this content already.
    levels: Option<(Vec<Level>, u32, Result<(), String>)>,
    /// [`Layout::runs`] per mip/slice when `VICTORY_GPU_DETILE` (default on) skipped CPU staging.
    gpu: Option<(Vec<GpuLevel>, u32, Result<(), String>)>,
    /// Time reading, hashing and detiling.
    cost: [std::time::Duration; 3],
}

/// What [`prepare`] made of a batch of jobs, and how long it took.
pub(super) struct Prepared {
    ready: Vec<Ready>,
    took: std::time::Duration,
}

/// Texture memory read at a time: its detiled copy is held until it is uploaded.
const SYNC_BATCH: usize = 256 << 20;

/// `jobs` in runs of at most `SYNC_BATCH` bytes of texture memory (a larger texture alone).
pub(super) fn batches(jobs: Vec<Job>) -> Vec<Vec<Job>> {
    let mut out: Vec<Vec<Job>> = Vec::new();
    let mut bytes = 0;
    for job in jobs {
        if out.is_empty() || bytes + job.size > SYNC_BATCH {
            out.push(Vec::new());
            bytes = 0;
        }
        bytes += job.size;
        out.last_mut().expect("pushed above").push(job);
    }
    out
}

impl Job {
    /// Reads its memory into `tiled` (kept from job to job: a fresh buffer each time maps and
    /// faults in new pages) and detiles it unless it is what the host texture holds.
    /// Dirty-proven GPU wraps skip the read+hash: the dirty ranges *are* the change detection.
    fn read(&self, tiled: &mut Vec<u8>) -> Ready {
        let started = std::time::Instant::now();
        let wrap = self
            .pools
            .resolve(self.memory as u64, self.size as u64)
            .map(|(_, ptr)| ptr as usize);
        let skip = can_skip_hash_read(self.format, wrap.is_some()).then(|| {
            self.seen_hash
                .filter(|&h| self.last != Some(h))
                .or_else(|| {
                    self.dirty_proven.then(|| {
                        let mut s = dirty_upload_stamp(self.key, self.serial, self.uploads);
                        if self.last == Some(s) {
                            s.1 = s.1.wrapping_add(1);
                        }
                        s
                    })
                })
        }).flatten();
        if let Some(hash) = skip {
            // s151: restore before GPU wrap reads title pages (was NoCopy past allow_tiled_read).
            #[cfg(target_os = "macos")]
            let wrap_ok = !super::title_tex_release::wanted()
                || super::title_tex_release::allow_tiled_read(self.key);
            #[cfg(not(target_os = "macos"))]
            let wrap_ok = true;
            if wrap_ok {
                let gpu = detile_gpu_plan(
                    &self.layout,
                    self.dimension,
                    self.size,
                    self.uploaded_mips,
                    self.skip,
                    None,
                );
                return Ready {
                    key: self.key,
                    serial: self.serial,
                    bytes: self.size,
                    hash,
                    memory: wrap.unwrap_or(self.memory),
                    probe: hash,
                    unreadable: false,
                    blank: false,
                    levels: None,
                    gpu: Some(gpu),
                    cost: [std::time::Duration::ZERO, std::time::Duration::ZERO, started.elapsed()],
                };
            }
        }
        // Fully non-resident title pages read as zeros; Use fills zeros without fault-in.
        // Partial residency always takes the read path (mincore-all would wrongly zero a mix).
        let cold = prepare_resident_fully_cold(self.memory, self.size);
        let prep_mode = prepare_resident_mode();
        if cold && prep_mode == PrepareResidentMode::Use {
            PREPARE_RESIDENT_STATS[0].fetch_add(self.size as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = prepare_resident_fill_zeros(tiled, self.size);
            let tiled = &mut tiled[..self.size];
            let changed = self.last != Some(hash);
            let blank = changed && self.layout.addressable();
            let (levels, gpu) = if !changed {
                (None, None)
            } else if blank && self.uploaded_mips == 0 {
                (Some((Vec::new(), 0, Ok(()))), None)
            } else {
                (
                    Some(detile_changed(
                        &self.layout,
                        self.dimension,
                        self.format,
                        tiled,
                        self.uploaded_mips,
                        self.skip,
                    )),
                    None,
                )
            };
            return Ready {
                key: self.key,
                serial: self.serial,
                bytes: self.size,
                hash,
                memory: wrap.unwrap_or(self.memory),
                probe: hash,
                unreadable: false,
                blank,
                levels,
                gpu,
                cost: [std::time::Duration::ZERO, std::time::Duration::ZERO, started.elapsed()],
            };
        }
        // Sampled before the whole read: a write between the two is then a change to the next
        // probe, not part of what it compares with.
        let probe = probe_hash(
            Some(&self.pools),
            self.memory,
            self.size,
            Some(&self.layout),
            false,
            self.partial,
            tiled,
        );
        if tiled.len() < self.size {
            tiled.resize(self.size, 0);
        }
        let tiled = &mut tiled[..self.size];
        #[cfg(target_os = "macos")]
        if super::title_tex_release::wanted()
            && !super::title_tex_release::allow_tiled_read(self.key)
        {
            // Fail closed: released pages may be zero; keep Metal, skip this prepare read.
            let hash = self.last.unwrap_or_else(|| dirty_upload_stamp(self.key, self.serial, self.uploads));
            return Ready {
                key: self.key,
                serial: self.serial,
                bytes: self.size,
                hash,
                memory: wrap.unwrap_or(self.memory),
                probe: hash,
                unreadable: false,
                blank: false,
                levels: None,
                gpu: None,
                cost: [std::time::Duration::ZERO, std::time::Duration::ZERO, started.elapsed()],
            };
        }
        let unreadable = read_into(Some(&self.pools), self.memory, tiled, self.partial);
        let read = started.elapsed();
        let hash = content_hash(tiled);
        if cold && prep_mode == PrepareResidentMode::Check {
            PREPARE_RESIDENT_STATS[0].fetch_add(self.size as u64, std::sync::atomic::Ordering::Relaxed);
            PREPARE_RESIDENT_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Fail closed: keep Off's faulted-in bytes; panic if On's zero fill would disagree.
            prepare_resident_check_agrees(tiled);
        }
        let hashed = started.elapsed();
        let changed = self.last != Some(hash);
        let addressable = self.layout.addressable();
        let blank = changed && addressable && is_all_zero(tiled);
        let (levels, gpu) = if !changed {
            (None, None)
        } else if blank && self.uploaded_mips == 0 {
            (Some((Vec::new(), 0, Ok(()))), None)
        } else if gpu_detile_on() && self.format != 115 && wrap.is_some() {
            (
                None,
                Some(detile_gpu_plan(
                    &self.layout,
                    self.dimension,
                    tiled.len(),
                    self.uploaded_mips,
                    self.skip,
                    Some(tiled),
                )),
            )
        } else {
            (
                Some(detile_changed(
                    &self.layout,
                    self.dimension,
                    self.format,
                    tiled,
                    self.uploaded_mips,
                    self.skip,
                )),
                None,
            )
        };
        Ready {
            key: self.key,
            serial: self.serial,
            bytes: self.size,
            hash,
            memory: wrap.unwrap_or(self.memory),
            probe,
            unreadable,
            blank,
            levels,
            gpu,
            cost: [read, hashed - read, started.elapsed() - hashed],
        }
    }
}

/// `VICTORY_PREPARE_RESIDENT=1|check`: prepare skips title reads when the whole range is
/// non-resident (`resident_bytes == 0`), filling zeros instead so cold pool pages stay out of the
/// footprint. Off by default. `=check` still full-reads (fail closed) and panics if that disagrees
/// with a zero fill. Partial residency always reads (same as off).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PrepareResidentMode {
    Off,
    Use,
    Check,
}

fn prepare_resident_mode() -> PrepareResidentMode {
    #[cfg(test)]
    if let Some(m) = PREPARE_RESIDENT_FORCE.with(|f| f.get()) {
        return m;
    }
    static MODE: std::sync::OnceLock<PrepareResidentMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PREPARE_RESIDENT").as_deref() {
        Ok("1") => PrepareResidentMode::Use,
        Ok("check") => PrepareResidentMode::Check,
        _ => PrepareResidentMode::Off,
    })
}

#[cfg(test)]
thread_local! {
    static PREPARE_RESIDENT_FORCE: std::cell::Cell<Option<PrepareResidentMode>> =
        const { std::cell::Cell::new(None) };
}

/// Bytes skipped as fully cold under prepare-resident, and check rounds that exercised On.
static PREPARE_RESIDENT_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(super) fn prepare_resident_stats_mib() -> (u64, u64) {
    (
        PREPARE_RESIDENT_STATS[0].load(std::sync::atomic::Ordering::Relaxed) >> 20,
        PREPARE_RESIDENT_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
    )
}

fn prepare_resident_fully_cold(at: usize, size: usize) -> bool {
    if prepare_resident_mode() == PrepareResidentMode::Off || size == 0 {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        victory_platform::mem::resident_bytes(at, size) == 0
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = at;
        false
    }
}

/// On path for a fully cold range: zero fill without touching title pages.
fn prepare_resident_fill_zeros(tiled: &mut Vec<u8>, size: usize) -> ContentHash {
    if tiled.len() < size {
        tiled.resize(size, 0);
    } else {
        tiled.truncate(size);
        tiled.fill(0);
    }
    content_hash(&tiled[..size])
}

/// Check: Off bytes must match On's zero fill; panic otherwise.
fn prepare_resident_check_agrees(off: &[u8]) {
    if off.iter().any(|&b| b != 0) {
        panic!(
            "VICTORY_PREPARE_RESIDENT=check: On zero-fill disagrees with flag-off read (size {})",
            off.len()
        );
    }
}

/// `VICTORY_SCRATCH_TRIM=1|check`: shrink per-worker prepare scratch to 1 MiB between jobs (default
/// keeps the batch peak — perf/next). `=check` runs the On shrink on a shadow and panics if it
/// fails to reduce capacity, then leaves the live vec untrimmed (fail closed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScratchTrimMode {
    Off,
    Use,
    Check,
}

fn prepare_scratch_trim_mode() -> ScratchTrimMode {
    static MODE: std::sync::OnceLock<ScratchTrimMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SCRATCH_TRIM").as_deref() {
        Ok("1") => ScratchTrimMode::Use,
        Ok("check") => ScratchTrimMode::Check,
        _ => ScratchTrimMode::Off,
    })
}

const PREPARE_SCRATCH_KEEP: usize = 1 << 20;

fn prepare_scratch_apply_trim(tiled: &mut Vec<u8>) {
    if tiled.capacity() > PREPARE_SCRATCH_KEEP {
        tiled.clear();
        tiled.shrink_to(PREPARE_SCRATCH_KEEP);
    }
}

fn prepare_scratch_after_job(tiled: &mut Vec<u8>, mode: ScratchTrimMode) {
    match mode {
        ScratchTrimMode::Off => {}
        ScratchTrimMode::Use => prepare_scratch_apply_trim(tiled),
        ScratchTrimMode::Check => {
            let before = tiled.capacity();
            if before <= PREPARE_SCRATCH_KEEP {
                return;
            }
            let mut shadow = Vec::with_capacity(before);
            shadow.resize(before.min(PREPARE_SCRATCH_KEEP * 2), 0);
            prepare_scratch_apply_trim(&mut shadow);
            // Allocator may leave capacity a little above KEEP; require a real reduction.
            if shadow.capacity() >= before {
                panic!(
                    "VICTORY_SCRATCH_TRIM=check: On shrink did not reduce capacity ({before} -> {})",
                    shadow.capacity()
                );
            }
            // Fail closed: live prepare scratch stays at flag-off capacity.
        }
    }
}

#[cfg(test)]
fn prepare_scratch_cap_after(mode: ScratchTrimMode, capacity: usize) -> usize {
    match mode {
        ScratchTrimMode::Use if capacity > PREPARE_SCRATCH_KEEP => PREPARE_SCRATCH_KEEP,
        _ => capacity, // Off and Check leave live capacity (check only shadows)
    }
}

/// Reads, hashes and detiles the textures of `jobs`, in their order. This is the bulk of a texture
/// sync and needs nothing of the host, so it runs without the host's lock, on a few threads.
pub(super) fn prepare(jobs: &[Job]) -> Prepared {
    let started = std::time::Instant::now();
    // Each worker keeps its own scratch; map_collect would share one `f` without per-thread state.
    let threads = super::parallel_host::prepare_threads(jobs.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(jobs.len()));
    let trim = prepare_scratch_trim_mode();
    let work = || {
        let mut tiled = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { break };
            let ready = job.read(&mut tiled);
            done.lock().unwrap_or_else(|e| e.into_inner()).push((i, ready));
            prepare_scratch_after_job(&mut tiled, trim);
        }
    };
    if threads <= 1 || jobs.len() <= 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 1..threads {
                let _ = std::thread::Builder::new()
                    .name("victory texture read".into())
                    .spawn_scoped(s, &work);
            }
            work();
        });
    }
    let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_by_key(|&(i, _)| i);
    Prepared { ready: done.into_iter().map(|(_, r)| r).collect(), took: started.elapsed() }
}

/// What syncing textures cost: logged with `VICTORY_TRACE_TEXTURE_SYNC=1`, summed over each second.
#[derive(Default)]
struct SyncCost {
    batches: u64,
    textures: u64,
    /// Never uploaded before (a new texture, or a render target's memory written for the first time).
    first: u64,
    /// Read and hashed, and what the host texture holds already.
    unchanged: u64,
    /// All zeros (detiled and uploaded all the same).
    blank: u64,
    /// With memory that could not be read.
    unreadable: u64,
    bytes: u64,
    /// Hot textures at a submission (the last of the second is logged).
    hot: u64,
    /// Under the host's lock: probing hot textures and blank ones, and uploading.
    probe: [std::time::Duration; 2],
    upload: std::time::Duration,
    /// What the reading took the submission, without the host's lock.
    prepare: std::time::Duration,
    /// On the reading threads, summed: reading title memory, hashing it, detiling it.
    read: std::time::Duration,
    hash: std::time::Duration,
    detile: std::time::Duration,
}

impl SyncCost {
    fn log(self, aliases: usize) {
        static SUM: std::sync::Mutex<Option<(std::time::Instant, [u64; 14])>> = std::sync::Mutex::new(None);
        let mut sum = SUM.lock().unwrap_or_else(|e| e.into_inner());
        let (since, s) = sum.get_or_insert_with(|| (std::time::Instant::now(), [0; 14]));
        let us = |d: std::time::Duration| d.as_micros() as u64;
        let add = [
            self.batches, self.textures, self.first, self.unchanged, self.blank, self.unreadable, self.bytes,
            us(self.probe[0]), us(self.probe[1]), us(self.upload), us(self.prepare), us(self.read), us(self.hash), us(self.detile),
        ];
        s.iter_mut().zip(add).for_each(|(s, a)| *s += a);
        static HOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if self.hot > 0 {
            HOT.store(self.hot, std::sync::atomic::Ordering::Relaxed);
        }
        if since.elapsed().as_secs() >= 1 {
            let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                "texture sync in the last {:.1} s: {} batches, {} textures ({} for the first time, {} unchanged, {} blank, {} partly unreadable), {} MiB; under the lock: probes of {} hot textures {} ms ({} read whole, {} MiB), of blank ones {} ms, uploads {} ms; off it: {} ms (on its threads: read {} ms, hash {} ms, detile {} ms); placements replaced {} ({} by one that was there before), {} live aliases",
                since.elapsed().as_secs_f32(), s[0], s[1], s[2], s[3], s[4], s[5], s[6] >> 20,
                take(&HOT), s[7] / 1000, take(&WHOLE_PROBES[0]), take(&WHOLE_PROBES[1]) >> 20, s[8] / 1000, s[9] / 1000,
                s[10] / 1000, s[11] / 1000, s[12] / 1000, s[13] / 1000,
                take(&REPLACED[0]), take(&REPLACED[1]), aliases
            );
            *sum = None;
        }
    }
}

/// Bounded recent directed clearings, separate from the reverse-displacement exemptions.
/// Guess: an explicit title placement covering its displacer means both views are live.
/// Every such pair is exempt for as long as both views' pool lives: the title keeps placing both
/// (10,747 pairs within five minutes of the prologue), and a pair left out is cleared by turns,
/// so one of two live textures always reads null. (A cap of 4,096 exemptions did that: materials
/// lost their colour once it was full.)
#[derive(Default)]
pub(super) struct CoveredHistory {
    released: HashSet<(usize, usize)>,
    order: std::collections::VecDeque<(usize, usize)>,
    allowed: HashSet<(usize, usize)>,
    pub(super) ping_pong: u64,
    /// Pairs exempted before either was cleared ([`Self::exempt`]): the title placed or copied
    /// the covered view while its copy was still resident, or copied its record after.
    pub(super) copied: u64,
}

impl CoveredHistory {
    const LIMIT: usize = 4096;

    fn may_cover(&self, new: usize, old: usize) -> bool {
        let pair = (new.min(old), new.max(old));
        !self.allowed.contains(&pair)
    }

    fn placed_over(&mut self, new: usize, old: usize) -> bool {
        let pair = (new.min(old), new.max(old));
        if !self.may_cover(new, old) {
            return false;
        }
        if self.released.remove(&(old, new)) {
            self.order.retain(|&p| p != (old, new));
            self.ping_pong += 1;
            self.allowed.insert(pair);
            return false;
        }
        true
    }

    /// The title showed that covered copy `old` is in use beside `new`, the placement over its
    /// memory (it placed `old` again, or copied its record): the pair is exempt, as after a
    /// reverse displacement.
    fn exempt(&mut self, new: usize, old: usize) {
        let pair = (new.min(old), new.max(old));
        if self.released.remove(&(new, old)) {
            self.order.retain(|&p| p != (new, old));
        }
        if self.allowed.insert(pair) {
            self.copied += 1;
        }
    }

    /// As [`Self::exempt`], for a copy already given up: every recent placement that cleared it.
    #[cfg(target_os = "macos")]
    fn revived(&mut self, old: usize) {
        let pairs: Vec<(usize, usize)> = self.released.iter().filter(|p| p.1 == old).copied().collect();
        for (new, old) in pairs {
            self.exempt(new, old);
        }
    }

    /// Views released with their pool: their keys name nothing any more, so their exemptions and
    /// history go (the exemptions hold no more pairs than the title has live views).
    fn forget(&mut self, gone: &HashSet<usize>) {
        if gone.is_empty() {
            return;
        }
        let keeps = |p: &(usize, usize)| !gone.contains(&p.0) && !gone.contains(&p.1);
        self.allowed.retain(keeps);
        self.released.retain(keeps);
        self.order.retain(keeps);
    }

    /// Exempt pairs now, for the trace.
    fn exemptions(&self) -> usize {
        self.allowed.len()
    }

    fn record(&mut self, new: usize, old: usize) {
        if self.released.insert((new, old)) {
            self.order.push_back((new, old));
            if self.order.len() > Self::LIMIT {
                self.released.remove(&self.order.pop_front().expect("bounded history"));
            }
        }
    }
}

/// `VICTORY_TRACE_TITLE_LOCK=1`: once a second, how long the macOS host's `TITLE` lock was waited
/// for and held, by the line of `glue.rs` that took it (the 12 that held it longest).
pub(super) fn lock_traced() -> bool {
    env_set!("VICTORY_TRACE_TITLE_LOCK")
}

/// With [`lock_traced`]: microseconds submissions spent in `keep_named`, `keep_to_budget`,
/// `give_up_covered` and the probes (`Title::sync_jobs`).
pub(super) static SYNC_PHASES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With `timed` ([`lock_traced`]), adds the time since `since` to [`SYNC_PHASES`]`[i]`; the time now.
fn sync_phase(timed: bool, i: usize, since: std::time::Instant) -> std::time::Instant {
    if timed {
        SYNC_PHASES[i].fetch_add(since.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    std::time::Instant::now()
}

/// Covered copies a sync checks at most ([`Title::give_up_covered`]).
pub(super) const COVERED_CHECKS: usize = 512;

/// The texture budget: how many bytes of sampled host texture copies the host keeps before it
/// gives up the least recently used of those it may ([`Title::keep_to_budget`]).
#[derive(Default)]
pub struct Budget {
    /// Bytes allowed (0: no budget).
    pub limit: u64,
    /// Bytes of every host texture copy made from a title texture (its size in title memory).
    pub live: u64,
    /// Submissions so far: the clock [`Tracked::used`] is read on.
    serial: u64,
    /// The next submission a check over budget looks for textures to give up (a check that found
    /// too few waits [`RECHECK`] submissions: what entries show changes as the title rewrites them).
    next_check: u64,
    /// When the trace last logged.
    logged: Option<std::time::Instant>,
    /// Resources the tables of submissions being made (and of their held work) name, with how many
    /// of those submissions name each: never given up until the submission is handed to its queue
    /// ([`Title::keep_named`], [`Title::let_named_go`]).
    named: HashMap<usize, u32>,
}

impl Budget {
    /// Whether the trace logs at this submission's check (once a second).
    fn trace_due(&self) -> bool {
        env_set!("VICTORY_TRACE_TEXTURE_SYNC") && self.logged.is_none_or(|t| t.elapsed().as_secs() >= 1)
    }
}

/// Submissions between checks while over budget with too little to give up.
pub(super) const RECHECK: u64 = 64;

/// The budget when Metal's working set leaves the title's memory too little (Series X on 16 GB).
/// Guess: about what a world frame samples; a smaller one would give up and remake textures each
/// frame.
pub const MIN_TEXTURE_BUDGET: u64 = 1536 << 20;

/// Host texture copy limit in bytes. Unset, `auto`, or an invalid override uses physical RAM
/// tiers (16 GB→2 GiB, 24→3, 32→4, 36–48→6, 64+→8). Explicit `0` turns the budget off.
pub fn texture_budget(var: Option<&str>, physical_memory: u64) -> u64 {
    let auto_gib = match physical_memory >> 30 {
        64.. => 8,
        36..=63 => 6,
        32..=35 => 4,
        24..=31 => 3,
        _ => 2,
    };
    var.and_then(|v| v.trim().parse::<u64>().ok())
        .and_then(|mib| mib.checked_mul(1 << 20))
        .unwrap_or(auto_gib << 30)
}

/// The budget to try on this Mac, logged at startup: what Metal's recommended working set leaves
/// after the title's memory, at least [`MIN_TEXTURE_BUDGET`].
pub fn suggested_texture_budget(working_set: u64, title_memory: u64) -> u64 {
    working_set.saturating_sub(title_memory).max(MIN_TEXTURE_BUDGET)
}

/// Which of `candidates` (key, bytes, last use) to give up to free `over` bytes: the least recently
/// used first (the lower key first among equals, so the choice does not depend on map order).
pub(super) fn choose_evictions(mut candidates: Vec<(usize, u64, u64)>, over: u64) -> Vec<usize> {
    candidates.sort_unstable_by_key(|&(key, _, used)| (used, key));
    let mut freed = 0;
    candidates
        .into_iter()
        .take_while(|&(_, bytes, _)| {
            let more = freed < over;
            freed += bytes;
            more
        })
        .map(|(key, ..)| key)
        .collect()
}

/// Bytes of title memory under `ranges` (start, length), each byte once: copies over one memory
/// (aliasing objects, placed descriptions at other starts) are counted once here.
pub(super) fn distinct_bytes(mut ranges: Vec<(usize, usize)>) -> u64 {
    ranges.sort_unstable();
    let (mut total, mut end) = (0u64, 0usize);
    for (start, len) in ranges {
        let stop = start.saturating_add(len);
        if stop > end {
            total += (stop - start.max(end)) as u64;
            end = stop;
        }
    }
    total
}

/// For the trace: textures given up under the budget, their bytes, and evicted ones made again.
static BUDGET_TRACE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// For the trace: covered copies and bytes given up, then the subset that needed entry clearing;
/// copies given up that a title descriptor copy had made again, and covered copies such a copy
/// kept before they were given up.
static OVERLAP_TRACE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// For the trace: title textures that took an identical live copy's texture instead of their own.
static SHARED_TRACE: [std::sync::atomic::AtomicU64; 1] = [const { std::sync::atomic::AtomicU64::new(0) }; 1];

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// Sets the texture budget in bytes (0: none).
    pub fn set_texture_budget(&mut self, bytes: u64) {
        self.budget.limit = bytes;
    }

    /// Whether `t` (title texture `key`) may be given up: a sampled texture filled only from title
    /// memory (not a render target, depth or GPU-written texture, nor one ever viewed for unordered
    /// access), that no heap entry shows and no recorded or submitted work holds (the host's two
    /// references are all there are: `Title::textures` and the host's resources).
    fn evictable(&self, key: usize, t: &Tracked<B>) -> bool {
        !t.is_over_memory()
            && self.holds_only_memory(key, t)
            && Rc::strong_count(&t.texture) <= 2
            && !self.host.texture_in_use(key)
            && !self.heap_read_lately(key)
    }

    /// Whether copy `t` (title texture `key`) holds only what title memory does: a sampled texture
    /// (not a render target or depth), not GPU-written, never viewed for unordered access.
    fn holds_only_memory(&self, key: usize, t: &Tracked<B>) -> bool {
        !t.info.render_target()
            && !t.gpu_written
            && t.info.desc().is_some_and(|d| !d.format.is_depth())
            && !self.host.ever_unordered(key)
    }

    /// `VICTORY_TRACE_MEMORY=<seconds>` (10 if not a number): what the host's GPU memory holds,
    /// by kind, every that many seconds: texture copies (count, host MiB as Metal counts them,
    /// title MiB) by what they are, by format and by size; how many cover the same title memory
    /// (by pool offset: the same range, the same start, any overlap) or hold identical bytes (the
    /// same hash of their last upload); and [`NativeHost::buffer_breakdown`].
    pub(super) fn trace_memory(&mut self) {
        let Some(period) = memory_period() else { return };
        if self.memory_logged.is_some_and(|t| t.elapsed() < period) {
            return;
        }
        self.memory_logged = Some(std::time::Instant::now());
        tracing::info!("memory by kind: textures: {}", self.memory_breakdown());
        tracing::info!("memory by kind: buffers: {}", self.host.buffer_breakdown());
    }

    fn memory_breakdown(&self) -> String {
        let mib = |b: u64| b >> 20;
        let pools = self.host.memory();
        let mut seen: HashSet<*const B::Texture> = HashSet::new();
        // (count, host bytes, title bytes)
        type Sum = (u64, u64, u64);
        let add = |s: &mut Sum, host: u64, title: u64| {
            s.0 += 1;
            s.1 += host;
            s.2 += title;
        };
        let (mut all, mut shared, mut targets, mut written, mut unordered, mut memory_only, mut covered, mut covered_used, mut in_use, mut dropped): (Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum) = Default::default();
        let mut by_format: HashMap<String, Sum> = HashMap::new();
        let mut by_size: [Sum; 6] = Default::default();
        let mut by_range: HashMap<(usize, usize), Sum> = HashMap::new();
        let mut by_start: HashMap<usize, (u64, u64)> = HashMap::new();
        let mut by_hash: HashMap<ContentHash, Sum> = HashMap::new();
        let mut ranges = Vec::new();
        for (&key, t) in &self.textures {
            let ptr = Rc::as_ptr(&t.texture);
            let title = t.info.size as u64;
            if !seen.insert(ptr) {
                add(&mut shared, 0, title);
                continue;
            }
            let host = self.host.backend.texture_bytes(&t.texture);
            add(&mut all, host, title);
            if t.info.render_target() {
                add(&mut targets, host, title);
            } else if t.gpu_written {
                add(&mut written, host, title);
            } else if self.host.ever_unordered(key) {
                add(&mut unordered, host, title);
            } else {
                add(&mut memory_only, host, title);
            }
            if self.host.texture_in_use(key) {
                add(&mut in_use, host, title);
            }
            if self.covered.contains_key(&key) {
                add(&mut covered, host, title);
                if self.host.texture_in_use(key) {
                    add(&mut covered_used, host, title);
                }
            }
            if self.host.dropped_count(key) > 0 {
                add(&mut dropped, host, title);
            }
            let f = format(t.info.format).map_or_else(|| format!("dxgi{}", t.info.format), |f| format!("{f:?}"));
            add(by_format.entry(f).or_default(), host, title);
            let bucket = match host >> 20 {
                0 => 0,
                1..4 => 1,
                4..16 => 2,
                16..64 => 3,
                64..256 => 4,
                _ => 5,
            };
            add(&mut by_size[bucket], host, title);
            let at = pools.resolve(t.info.memory as u64, 1).map_or(t.info.memory as usize, |(_, at)| at as usize);
            ranges.push((at, t.info.size));
            add(by_range.entry((at, t.info.size)).or_default(), host, title);
            let e = by_start.entry(at).or_default();
            e.0 += 1;
            e.1 += host;
            if let Some(h) = t.last {
                add(by_hash.entry(h).or_default(), host, title);
            }
        }
        // Copies beyond the first of a group, and their host bytes (the group's average each).
        let extra = |groups: &mut dyn Iterator<Item = Sum>| -> (u64, u64) {
            groups.filter(|g| g.0 > 1).fold((0, 0), |(n, b), g| (n + g.0 - 1, b + g.1 - g.1 / g.0))
        };
        let same_range = extra(&mut by_range.values().copied());
        let same_start = extra(&mut by_start.values().map(|&(n, b)| (n, b, 0)));
        let same_bytes = extra(&mut by_hash.values().copied());
        let distinct = distinct_bytes(ranges);
        let mut formats: Vec<(String, Sum)> = by_format.into_iter().collect();
        formats.sort_by_key(|(_, s)| std::cmp::Reverse(s.1));
        let formats: Vec<String> = formats.iter().take(8).map(|(f, s)| format!("{f} {} {} MiB", s.0, mib(s.1))).collect();
        let sizes: Vec<String> = ["<1", "1-4", "4-16", "16-64", "64-256", ">=256"]
            .iter()
            .zip(&by_size)
            .map(|(n, s)| format!("{n} MiB: {} {} MiB", s.0, mib(s.1)))
            .collect();
        let f = |n: &str, s: Sum| format!("{n} {} ({} MiB host, {} MiB title)", s.0, mib(s.1), mib(s.2));
        format!(
            "{}; {}; {}, {}, {}, {}; {}; {}, of them in use {}; {}; same title range {} ({} MiB), same start {} ({} MiB), title memory under them {} MiB distinct of {} MiB; identical bytes {} ({} MiB); not made now (given up or never named) {}; formats: {}; sizes: {}",
            f("copies", all),
            f("keys sharing another's copy", shared),
            f("targets and depth", targets),
            f("GPU-written", written),
            f("viewed for unordered access", unordered),
            f("memory only", memory_only),
            f("in use", in_use),
            f("covered", covered),
            covered_used.0,
            f("without their top level", dropped),
            same_range.0, mib(same_range.1),
            same_start.0, mib(same_start.1),
            mib(distinct), mib(all.2),
            same_bytes.0, mib(same_bytes.1),
            self.pending.len(),
            formats.join(", "),
            sizes.join(", "),
        )
    }

    /// For the trace: bytes of title memory under the copies, each byte once, and bytes of copies
    /// outside the title's pools. Copies in a pool are placed by their pool offset, so pages the
    /// title maps at two addresses count once.
    pub(super) fn memory_under_copies(&self) -> (u64, u64) {
        let pools = self.host.memory();
        let (mut ranges, mut outside) = (Vec::new(), 0);
        for t in self.textures.values() {
            match pools.resolve(t.info.memory as u64, 1) {
                Some((_, at)) => ranges.push((at as usize, t.info.size)),
                None => {
                    ranges.push((t.info.memory as usize, t.info.size));
                    outside += t.info.size as u64;
                }
            }
        }
        (distinct_bytes(ranges), outside)
    }

    /// Before the sync of a submission of `lists` (with the work held already): a texture the
    /// records of the tables they bind name is made again if it was given up, and uploaded at
    /// that sync; none is given up then. The host mirrors those records when it encodes the
    /// lists, and an entry naming a texture not made yet shows nothing: the draw would sample
    /// transparent black. The names stay out of the budget's reach until the caller hands them to
    /// [`Self::let_named_go`], once the submission is with its queue, so another submission's sync
    /// in between cannot give them up. Nothing is read under the budget with nothing given up
    /// (`glue::submit` runs one submission at a time, so none goes over budget in between), unless
    /// the trace logs at this submission or covered entries may be cleared, so a named copy stays
    /// protected even before the first eviction with the budget off.
    #[must_use = "the names stay kept until handed to `let_named_go`"]
    /// Whether [`Self::keep_named`] has anything to do: over budget, a texture given up, or the
    /// trace due, or covered entries that may be cleared. Checked before the lists' snapshots.
    pub(super) fn names_wanted(&self) -> bool {
        let over = self.budget.limit > 0 && self.budget.live > self.budget.limit;
        over || self.host.any_evicted() || self.budget.trace_due()
            || (self.covered_clear && !self.covered.is_empty())
    }

    /// Held-queue list snapshots for an offlock [`NativeHost::resources_named`] scan.
    pub(super) fn held_named_lists(&self) -> Vec<Rc<NativeList<B>>> {
        self.held.cloned_segments()
    }

    /// Realize + budget stamp for keys from [`NativeHost::resources_named`] (TITLE).
    pub(super) fn keep_named_keys(&mut self, named: HashSet<usize>) -> HashSet<usize> {
        for &key in &named {
            if self.host.is_evicted(key) {
                self.realize(key);
            }
        }
        let serial = self.budget.serial;
        let epoch = self.gpu_epoch;
        if !named.is_empty() {
            self.record_epoch(epoch);
        }
        for &key in &named {
            *self.budget.named.entry(key).or_default() += 1;
            let owner = self.owner_of(key);
            if let Some(t) = self.textures.get_mut(&owner) {
                t.used = serial;
                t.last_named_epoch = epoch;
            }
        }
        named
    }

    pub(super) fn keep_named<'a>(&mut self, lists: impl Iterator<Item = &'a NativeList<B>>) -> HashSet<usize>
    where
        B: 'a,
    {
        if !self.names_wanted() {
            return HashSet::new();
        }
        // shortcut: a record changed after this read (before held work is encoded) still gets the
        // cleared entry and `take_wanted`; reading again at encoding needs the title's state there.
        let since = std::time::Instant::now();
        let held = self.held_named_lists();
        let mut all: Vec<&NativeList<B>> = lists.collect();
        all.extend(held.iter().map(|l| &**l));
        let named = NativeHost::<B>::resources_named(all.into_iter());
        if lock_traced() {
            SYNC_PHASES[0].fetch_add(since.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.keep_named_keys(named)
    }

    /// The submission that [`Self::keep_named`] returned `named` for is with its queue: what only
    /// it named may be given up again.
    pub(super) fn let_named_go(&mut self, named: HashSet<usize>) {
        for key in named {
            if let Some(n) = self.budget.named.get_mut(&key) {
                *n -= 1;
                if *n == 0 {
                    self.budget.named.remove(&key);
                }
            }
        }
    }

    /// Past the budget, gives up the least recently used textures that may be given up
    /// ([`Self::evictable`]) until under it. One a view names again is made and uploaded again.
    /// Textures an entry shows, or the submission's tables name ([`Self::keep_named`]), are
    /// stamped used now.
    pub(super) fn keep_to_budget(&mut self) {
        self.trace_memory();
        self.budget.serial += 1;
        let serial = self.budget.serial;
        let trace = self.budget.trace_due();
        let over = self.budget.live.saturating_sub(self.budget.limit);
        let check = self.budget.limit > 0 && over > 0 && serial >= self.budget.next_check;
        if !check && !trace {
            return;
        }
        if check {
            self.retire_gpu_epochs();
        }
        let (mut candidates, mut cold_heap, mut shown) = (Vec::new(), Vec::new(), 0);
        let keys: Vec<usize> = self.textures.keys().copied().collect();
        for key in keys {
            let t = &self.textures[&key];
            let named = self.budget.named.contains_key(&key);
            if named {
                shown += t.host_bytes;
                self.textures.get_mut(&key).expect("listed").used = serial;
            } else if self.evictable(key, t) {
                candidates.push((key, t.host_bytes, t.used));
            } else if self.host.texture_in_use(key) {
                shown += t.host_bytes;
                if !t.is_over_memory()
                    && self.holds_only_memory(key, t)
                    && Rc::strong_count(&t.texture) <= 2
                    && self.retired_epoch > 0
                    && t.last_named_epoch < self.retired_epoch
                {
                    cold_heap.push((key, t.host_bytes, t.used));
                }
            }
        }
        let evictable: u64 = candidates.iter().map(|c| c.1).sum();
        if check {
            let mut to_evict = choose_evictions(candidates, over);
            let remaining = self.budget.live.saturating_sub(self.budget.limit);
            let freed_unshown: u64 = to_evict
                .iter()
                .filter_map(|k| self.textures.get(k).map(|t| t.host_bytes))
                .sum();
            if freed_unshown < remaining && !cold_heap.is_empty() {
                to_evict.extend(choose_evictions(cold_heap, remaining - freed_unshown));
            }
            for key in to_evict {
                let t = self.textures.get(&key).expect("a candidate");
                let bytes = t.host_bytes;
                let info = t.info.clone();
                self.host.evict_texture(key);
                self.texture_released(key);
                // Made again when a view names it next ([`Self::realize`]).
                self.pending.insert(key, info);
                BUDGET_TRACE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BUDGET_TRACE[1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            if self.budget.live > self.budget.limit {
                self.budget.next_check = serial + RECHECK;
            }
        }
        if trace {
            self.budget.logged = Some(std::time::Instant::now());
            let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, std::sync::atomic::Ordering::Relaxed);
            let (distinct, outside) = self.memory_under_copies();
            tracing::info!(
                "host texture copies: {} MiB, budget {} MiB; {} MiB shown by heap entries, named by the submission's tables or viewed for unordered access, {} MiB could be given up; given up in the last second {} ({} MiB), made again {}; {} MiB of distinct title memory under the copies, {} MiB of copies outside the title's pools; in the last second {} textures shared an identical copy ({} share one now), {} placed copies another placement covered were given up ({} MiB), {} covered still in use; {} covered copies given up by clearing entries ({} MiB), {} covered ping-pong pairs detected ({} pairs exempt now); in the last second {} given-up copies were made again for a descriptor copy and {} covered ones kept for a placement or copy of their own, {} pairs exempt that way so far",
                self.budget.live >> 20, self.budget.limit >> 20, shown >> 20, evictable >> 20,
                take(&BUDGET_TRACE[0]), take(&BUDGET_TRACE[1]) >> 20, take(&BUDGET_TRACE[2]),
                distinct >> 20, outside >> 20,
                take(&SHARED_TRACE[0]), self.copies_of.len(), take(&OVERLAP_TRACE[0]), take(&OVERLAP_TRACE[1]) >> 20, self.covered.len(),
                take(&OVERLAP_TRACE[2]), take(&OVERLAP_TRACE[3]) >> 20,
                self.covered_history.ping_pong, self.covered_history.exemptions(),
                take(&OVERLAP_TRACE[4]), take(&OVERLAP_TRACE[5]), self.covered_history.copied,
            );
        }
    }
}

/// `VICTORY_TRACE_MEMORY=<seconds>` (10 if not a number): [`Title::trace_memory`].
fn memory_period() -> Option<std::time::Duration> {
    static PERIOD: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *PERIOD.get_or_init(|| {
        let v = std::env::var("VICTORY_TRACE_MEMORY").ok()?;
        Some(std::time::Duration::from_secs(v.trim().parse::<u64>().ok().filter(|&n| n > 0).unwrap_or(10)))
    })
}

/// `VICTORY_TRACE_STALE=<seconds>`: every that many seconds (5 if not a number), whether what
/// heap entries show is what title memory holds.
fn stale_period() -> Option<std::time::Duration> {
    static PERIOD: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *PERIOD.get_or_init(|| {
        let v = std::env::var("VICTORY_TRACE_STALE").ok()?;
        Some(std::time::Duration::from_secs(v.trim().parse::<u64>().ok().filter(|&n| n > 0).unwrap_or(5)))
    })
}

/// A copy forgotten while heap entries showed it ([`Title::texture_placed`]: another description
/// took its address), as `VICTORY_TRACE_STALE` remembers it.
struct Replaced {
    version: u64,
    memory: usize,
    size: usize,
    layout: Layout,
    partial: bool,
    probe: Option<ContentHash>,
    described: (u32, u32, u32),
}

/// What `VICTORY_TRACE_STALE` keeps between its checks.
#[derive(Default)]
pub(super) struct StaleAudit {
    checked: Option<std::time::Instant>,
    replaced: HashMap<usize, Replaced>,
    /// Copies forgotten at their own address so far, and those of them an entry showed.
    forgotten: [u64; 2],
    /// Live copies whose memory read differently from their upload at the last check, with
    /// their upload count then.
    differed: HashMap<usize, u64>,
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// Placed copy `old` is about to be forgotten: another description took its address.
    fn note_replaced(&mut self, old: usize) {
        if stale_period().is_none() {
            return;
        }
        self.stale.forgotten[0] += 1;
        if !self.host.texture_in_use(old) {
            return;
        }
        self.stale.forgotten[1] += 1;
        let Some(t) = self.textures.get(&self.owner_of(old)) else { return };
        let replaced = Replaced {
            version: self.host.version_of(old),
            memory: t.info.memory as usize,
            size: t.info.size,
            layout: t.info.layout.clone(),
            partial: t.partial,
            probe: t.probe,
            described: (t.info.format, t.info.width, t.info.height),
        };
        self.stale.replaced.insert(old, replaced);
    }

    /// The `VICTORY_TRACE_STALE` check: one line of counts and up to 12 examples of each kind.
    fn stale_audit(&mut self) {
        let Some(period) = stale_period() else { return };
        if self.stale.checked.is_some_and(|t| t.elapsed() < period) {
            return;
        }
        let started = std::time::Instant::now();
        let pools = self.host.memory();
        let (shown, stale) = self.host.stale_entries();
        let (mut gone, mut again) = ((0u32, 0u32), (0u32, 0u32));
        for (&(key, _), &n) in &stale {
            let side = if self.host.knows(key) { &mut again } else { &mut gone };
            side.0 += 1;
            side.1 += n;
        }
        let mut scratch = Vec::new();
        // Copies forgotten at their own address that entries still show: has their memory changed?
        self.stale.replaced.retain(|&key, r| stale.contains_key(&(key, r.version)));
        let (mut frozen, mut frozen_entries, mut frozen_changed, mut frozen_bytes) = (0u32, 0u32, 0u32, 0u64);
        let mut examples = Vec::new();
        for (&key, r) in &self.stale.replaced {
            frozen += 1;
            frozen_entries += stale[&(key, r.version)];
            let now = probe_hash(Some(&pools), r.memory, r.size, Some(&r.layout), false, r.partial, &mut scratch);
            if r.probe.is_some_and(|p| p != now) {
                frozen_changed += 1;
                frozen_bytes += r.size as u64;
                if examples.len() < 12 {
                    examples.push(format!("{key:#x}@{:#x} f{} {}x{} {}B entries={} placed-again={}", r.memory, r.described.0, r.described.1, r.described.2, r.size, stale[&(key, r.version)], self.host.knows(key)));
                }
            }
        }
        // Live copies filled from memory that entries show: does memory read as it did at upload?
        let (watched, dirty): (HashSet<usize>, HashSet<usize>) = watch(|w| (w.entries.keys().copied().collect(), w.dirty.clone()));
        let (mut live, mut differ, mut late, mut late_bytes, mut unwatched) = (0u32, 0u32, 0u32, 0u64, 0u32);
        let mut differed = HashMap::new();
        let mut late_examples = Vec::new();
        for (&key, t) in &self.textures {
            if t.info.render_target() || t.kept_from_memory() || t.info.desc().is_none_or(|d| d.format.is_depth()) {
                continue;
            }
            let Some(probe) = t.probe else { continue };
            if !self.host.texture_in_use(key) {
                continue;
            }
            live += 1;
            let is_watched = watched.contains(&key) || self.unloaded.contains(&key);
            unwatched += u32::from(!is_watched);
            let now = probe_hash(Some(&pools), t.info.memory as usize, t.info.size, Some(&t.info.layout), false, t.partial, &mut scratch);
            if now == probe {
                continue;
            }
            differ += 1;
            differed.insert(key, t.uploads);
            // Differed at the last check too with no upload in between: the copy did not follow.
            if self.stale.differed.get(&key) == Some(&t.uploads) {
                late += 1;
                late_bytes += t.info.size as u64;
                if late_examples.len() < 12 {
                    late_examples.push(format!(
                        "{key:#x}@{:#x} f{} {}x{} {}B uploads={} watched={} dirty={} hot={} blank={} partial={} covered={}",
                        t.info.memory as usize, t.info.format, t.info.width, t.info.height, t.info.size, t.uploads,
                        is_watched, dirty.contains(&key), t.hot_until != 0, t.blank, t.partial, self.covered.contains_key(&key)
                    ));
                }
            }
        }
        self.stale.differed = differed;
        self.stale.checked = Some(std::time::Instant::now());
        tracing::info!(
            "stale check: {shown} heap entries show textures; {} of them ({} keys) show a texture forgotten since and {} ({} keys) the earlier texture of a key made again; copies forgotten at their own address so far {} ({} while an entry showed them), {frozen} of those still shown by {frozen_entries} entries, {frozen_changed} over title memory that changed since ({} MiB); {live} live copies shown and filled from memory, {unwatched} not watched, {differ} whose memory differs from their upload now, {late} that differed at the last check too with no upload since ({} MiB); {} placements so far of a description whose copy was live, {} of them over other bytes than the copy's; the scanner's last round took {} ms ({} rounds so far); took {} ms",
            gone.1, gone.0, again.1, again.0, self.stale.forgotten[0], self.stale.forgotten[1],
            frozen_bytes >> 20, late_bytes >> 20, PLACED_AGAIN[0].load(std::sync::atomic::Ordering::Relaxed), PLACED_AGAIN[1].load(std::sync::atomic::Ordering::Relaxed), SCAN_ROUND[0].load(std::sync::atomic::Ordering::Relaxed), SCAN_ROUND[1].load(std::sync::atomic::Ordering::Relaxed), started.elapsed().as_millis()
        );
        if !examples.is_empty() {
            tracing::info!(?examples, "stale check: forgotten copies still shown over changed memory");
        }
        if !late_examples.is_empty() {
            tracing::info!(examples = ?late_examples, "stale check: live copies that did not follow their memory");
        }
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// Whether a heap-indexed draw named texture `key` within the last [`HEAP_READ_KEEP`]
    /// submissions: it is not given up (covered-clear, budget).
    pub(crate) fn heap_read_lately(&self, key: usize) -> bool {
        self.heap_read.get(&key).is_some_and(|&s| s.saturating_add(HEAP_READ_KEEP) >= self.sync_serial)
    }

    /// Forgets heap reads older than [`HEAP_READ_KEEP`] submissions (now and then).
    pub(crate) fn trim_heap_reads(&mut self) {
        if self.sync_serial.is_multiple_of(HEAP_READ_KEEP) {
            let serial = self.sync_serial;
            self.heap_read.retain(|_, s| s.saturating_add(HEAP_READ_KEEP) >= serial);
        }
    }
}

fn keys_to_sync(unloaded: &HashSet<usize>, dirty: &HashSet<usize>) -> Vec<usize> {
    unloaded.iter().chain(dirty.difference(unloaded)).copied().collect()
}

/// The textures of a title host, by title resource key.
pub type Textures<B> = HashMap<usize, Tracked<B>>;

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Swizzle};

    #[test]
    fn gpu_detile_runs_match_cpu_detile() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 40,
            height: 9,
            depth: 1,
            mips: 3,
            element_bytes: 2,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i % 251) as u8).collect();
        let (cpu, cpu_bits, cpu_ok) = detile_changed(&layout, Dimension::Tex2d, 56, &tiled, 0, 0);
        cpu_ok.unwrap();
        let (gpu, gpu_bits, gpu_ok) =
            detile_gpu_plan(&layout, Dimension::Tex2d, tiled.len(), 0, 0, Some(&tiled));
        gpu_ok.unwrap();
        assert_eq!(cpu_bits, gpu_bits);
        assert_eq!(cpu.len(), gpu.len());
        let mut byte_diffs = 0usize;
        for (c, g) in cpu.iter().zip(gpu.iter()) {
            assert_eq!((c.mip, c.slice, c.row, c.slice_pitch), (g.mip, g.slice, g.row, g.slice_pitch));
            let mut from_runs = vec![0u8; g.linear_len];
            for &(t, l, n) in &g.runs {
                from_runs[l..l + n].copy_from_slice(&tiled[t..t + n]);
            }
            if from_runs != c.texels {
                byte_diffs += from_runs.iter().zip(c.texels.iter()).filter(|(a, b)| a != b).count();
            }
        }
        assert_eq!(byte_diffs, 0);
    }

    #[test]
    fn dirty_range_overlap_is_always_noticed() {
        use super::super::memory::DirtyRanges;
        let dirty = DirtyRanges::Ranges(vec![(0x1000, 0x2000), (0x8000, 0x9000)]);
        let skip = super::super::change_proportional::TextureSkip::from_parts(vec![1, 2], vec![], 0x1000);
        assert!(probe_needed(&dirty, &skip, 1, 0x1800, 0x100));
        assert!(probe_needed(&dirty, &skip, 1, 0x1f00, 0x200));
        let skip_clean = super::super::change_proportional::TextureSkip::from_parts(vec![2], vec![], 0x1000);
        assert!(!probe_needed(&dirty, &skip_clean, 2, 0x3000, 0x100));
        assert!(probe_needed(&DirtyRanges::Full, &skip_clean, 2, 0x3000, 0x100));
        let skip_dirty =
            super::super::change_proportional::TextureSkip::from_parts(vec![2], vec![0x3000], 0x1000);
        assert!(probe_needed(&DirtyRanges::Ranges(vec![]), &skip_dirty, 2, 0x3000, 0x100));
    }

    #[test]
    fn dirty_proven_range_is_always_uploaded_without_hash() {
        use super::super::memory::DirtyRanges;
        let dirty = DirtyRanges::Ranges(vec![(0x1000, 0x2000)]);
        let skip = super::super::change_proportional::TextureSkip::from_parts(vec![1], vec![], 0x1000);
        // Overlap ⇒ proven change ⇒ prepare must upload (never skip the key).
        assert!(dirty_proven(&dirty, &skip, 1, 0x1800, 0x100, false));
        assert!(can_skip_hash_read(56, true), "GPU wrap + dirty oracle skips the hash read");
        assert!(!can_skip_hash_read(115, true), "DXGI 115 must still hash (nibble swap floor)");
        assert!(!can_skip_hash_read(56, false), "no pool wrap must still hash");
        // Clean range ⇒ not proven ⇒ do not schedule a hash read for change detection.
        let clean = DirtyRanges::Ranges(vec![]);
        assert!(!dirty_proven(&clean, &skip, 1, 0x3000, 0x100, false));
        assert!(dirty_proven(&clean, &skip, 1, 0x3000, 0x100, true), "first upload always proven");
        let a = dirty_upload_stamp(1, 2, 3);
        let b = dirty_upload_stamp(1, 2, 4);
        assert_ne!(a, b, "each upload stamp differs so changed stays true");
    }

    /// Direct memcpy of PoolTable-mapped title pages matches `safe_read` hashes; stale generation fails closed.
    #[test]
    fn tex_read_direct_matches_safe_read_hash_and_fails_closed_on_generation() {
        use super::super::memory::{PoolInfo, PoolObserver, PoolTable};
        let mut pages = vec![0u8; 0x3000];
        for (i, b) in pages.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131) & 0xff) as u8;
        }
        let at = pages.as_mut_ptr() as usize;
        let pool = PoolInfo {
            id: 7,
            base: at,
            len: pages.len(),
            memory_entry: None,
        };
        let t = PoolTable::default();
        t.pool_created(&pool);
        t.mapped(at, 0x2000, &pool, 0);

        let mut safe = vec![0u8; 0x1800];
        let mut direct = vec![0u8; 0x1800];
        assert_eq!(read_mapped_safe(&t, at + 0x100, &mut safe), Some(true));
        assert_eq!(read_mapped_direct(&t, at + 0x100, &mut direct), Some(true));
        assert_eq!(content_hash(&safe), content_hash(&direct));
        assert_eq!(safe, direct);

        let before = t.generation();
        t.unmapped(at, 0x1000);
        assert_ne!(t.generation(), before);
        assert_eq!(
            direct_accept(&t, before, true),
            None,
            "generation moved ⇒ fail closed to safe_read"
        );
        let mut miss = vec![0u8; 0x1000];
        assert_eq!(
            read_mapped_direct(&t, at, &mut miss),
            None,
            "unmapped range: no pool span ⇒ fail closed"
        );
    }

    #[test]
    fn covered_clear_history_is_bounded_and_keeps_exemptions() {
        let mut h = CoveredHistory::default();
        assert!(h.may_cover(1, 2));
        h.record(1, 2);
        assert!(h.may_cover(2, 1), "a query is not a new title placement");
        assert!(!h.placed_over(2, 1));
        for i in 3..2 * CoveredHistory::LIMIT + 3 {
            assert!(h.may_cover(i, 0));
            h.record(i, 0);
        }
        assert_eq!(h.released.len(), CoveredHistory::LIMIT);
        assert_eq!(h.order.len(), CoveredHistory::LIMIT, "streaming rotates recent history only");
        assert!(!h.may_cover(1, 2) && !h.may_cover(2, 1));
        assert_eq!(h.ping_pong, 1);
        // Every reverse displacement exempts its pair, however many there are: one left out
        // would be cleared by turns, a live texture reading null each time.
        for i in 3..3 * CoveredHistory::LIMIT + 3 {
            h.record(i, 0);
            assert!(!h.placed_over(0, i), "pair {i}");
            assert!(!h.may_cover(i, 0) && !h.may_cover(0, i));
        }
        assert_eq!(h.exemptions(), 3 * CoveredHistory::LIMIT + 1);
        assert!(h.may_cover(usize::MAX, 0), "exemptions do not disable clearing of other pairs");
        assert!(h.placed_over(usize::MAX, 0));
        assert!(!h.may_cover(1, 2) && !h.may_cover(2, 1), "existing exemptions survive");
        // A view placed or copied before it was cleared exempts its pair too, once.
        h.exempt(7, usize::MAX - 1);
        h.exempt(7, usize::MAX - 1);
        assert!(!h.may_cover(usize::MAX - 1, 7));
        assert_eq!(h.copied, 1);
        // Views released with their pool take their pairs along.
        h.forget(&HashSet::from([0]));
        assert_eq!(h.exemptions(), 2);
        assert!(h.may_cover(5, 0) && !h.may_cover(1, 2));

        // A history full of exemptions still lets the real clearing path release a shown copy.
        let mut f = super::super::host::mirror_tests::CoveredCopies::new();
        f.title.covered_history = h;
        let old = f.place(0, 32);
        let heap = f.show(old);
        let weak = Rc::downgrade(&f.title.host.texture_at(old).unwrap());
        f.place(0x800, 16);
        assert!(f.title.covered.contains_key(&old));
        f.title.sync_dirty();
        assert!(weak.upgrade().is_none() && f.title.host.is_covered(old));
        assert!(!heap.shows_texture(old));
        assert_eq!(heap.heap.borrow()[&0], (0, 0));
    }

    #[test]
    fn sync_keys_include_overlaps_once_and_keep_unloaded_first() {
        let unloaded = (0..20_000).collect();
        let dirty = (10_000..30_000).collect();
        let mut keys = keys_to_sync(&unloaded, &dirty);

        let (first, rest) = keys.split_at_mut(unloaded.len());
        first.sort_unstable();
        rest.sort_unstable();
        assert!(first.iter().copied().eq(0..20_000));
        assert!(rest.iter().copied().eq(20_000..30_000));
    }

    fn watched(entries: impl Into<HashMap<usize, (usize, usize, bool, u64)>>) -> Watched {
        Watched::new(Some(Watch { entries: entries.into(), ..Default::default() }))
    }

    fn dirty_this_round(watched: &Watched) -> std::collections::HashSet<usize> {
        scan_round(watched, &mut [0; 2]);
        watch_in(watched, |w| std::mem::take(&mut w.dirty))
    }

    fn seen(watched: &Watched) -> HashMap<usize, ContentHash> {
        watch_in(watched, |w| w.seen.clone())
    }

    #[test]
    fn scratch_trim_prepare_cap_drops_to_one_mib() {
        assert_eq!(prepare_scratch_cap_after(ScratchTrimMode::Off, 32 << 20), 32 << 20);
        assert_eq!(prepare_scratch_cap_after(ScratchTrimMode::Use, 32 << 20), 1 << 20);
        assert_eq!(prepare_scratch_cap_after(ScratchTrimMode::Check, 32 << 20), 32 << 20);
        assert_eq!(prepare_scratch_cap_after(ScratchTrimMode::Use, 100), 100);
    }

    #[test]
    fn scratch_trim_prepare_check_runs_on_shadow_without_trimming_live() {
        let mut live = Vec::with_capacity(4 << 20);
        live.resize(2 << 20, 3);
        let before = live.capacity();
        prepare_scratch_after_job(&mut live, ScratchTrimMode::Check);
        assert_eq!(live.capacity(), before, "check fails closed: live capacity unchanged");
        assert_eq!(live.len(), 2 << 20);
    }

    #[test]
    fn scratch_trim_prepare_use_shrinks_live() {
        let mut live = Vec::with_capacity(4 << 20);
        live.resize(2 << 20, 3);
        prepare_scratch_after_job(&mut live, ScratchTrimMode::Use);
        assert!(live.capacity() <= PREPARE_SCRATCH_KEEP);
        assert!(live.is_empty());
    }

    #[test]
    fn prepare_resident_check_agrees_on_zeros() {
        prepare_resident_check_agrees(&[0, 0, 0, 0]);
    }

    #[test]
    #[should_panic(expected = "VICTORY_PREPARE_RESIDENT=check")]
    fn prepare_resident_check_panics_on_nonzero() {
        prepare_resident_check_agrees(&[0, 1, 0]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn prepare_resident_use_zeros_without_faulting() {
        use victory_platform::mem::{Protect, alloc, release, resident_bytes};
        let page = victory_platform::mem::page_size();
        let len = page * 4;
        // SAFETY: anonymous test mapping.
        let p = unsafe { alloc(None, len, Protect::READ_WRITE) }.expect("alloc");
        PREPARE_RESIDENT_FORCE.with(|f| f.set(Some(PrepareResidentMode::Use)));
        assert!(prepare_resident_fully_cold(p as usize, len));
        let mut tiled = Vec::new();
        let hash = prepare_resident_fill_zeros(&mut tiled, len);
        let after = resident_bytes(p as usize, len);
        PREPARE_RESIDENT_FORCE.with(|f| f.set(None));
        // SAFETY: free test mapping.
        unsafe { release(p, len) }.ok();
        assert_eq!(after, 0, "Use zero-fill must not fault title pages");
        assert_eq!(hash, content_hash(&vec![0u8; len]));
        assert!(tiled.iter().all(|&b| b == 0));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn scan_resident_skips_untouched_pages_without_faulting() {
        use victory_platform::mem::{Protect, alloc, pages_resident, release, resident_bytes};
        let page = victory_platform::mem::page_size();
        let len = page * 8;
        // SAFETY: anonymous test mapping.
        let p = unsafe { alloc(None, len, Protect::READ_WRITE) }.expect("alloc");
        assert!(!pages_resident(p as usize, len), "fresh pages must start non-resident");
        let entry = (p as usize, len, false, 0u64);
        let w = watched([(1, entry)]);
        SCAN_RESIDENT_FORCE.with(|f| f.set(Some(ScanResidentMode::Use)));
        let dirty = dirty_this_round(&w);
        SCAN_RESIDENT_FORCE.with(|f| f.set(None));
        let after = resident_bytes(p as usize, len);
        // SAFETY: free test mapping.
        unsafe { release(p, len) }.ok();
        assert!(dirty.is_empty(), "Use must not establish seen/dirty on non-resident memory");
        assert_eq!(after, 0, "Use must not fault pages in, got {after}");
        assert_eq!(seen(&w).get(&1), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn scan_resident_check_still_reads_fail_closed() {
        use victory_platform::mem::{Protect, alloc, release};
        let page = victory_platform::mem::page_size();
        let len = page * 2;
        // SAFETY: anonymous test mapping.
        let p = unsafe { alloc(None, len, Protect::READ_WRITE) }.expect("alloc");
        let entry = (p as usize, len, false, 0u64);
        let w = watched([(1, entry)]);
        SCAN_RESIDENT_FORCE.with(|f| f.set(Some(ScanResidentMode::Check)));
        let dirty = dirty_this_round(&w);
        let (_, _, mismatch) = scan_resident_stats_mib();
        SCAN_RESIDENT_FORCE.with(|f| f.set(None));
        // SAFETY: free test mapping.
        unsafe { release(p, len) }.ok();
        assert_eq!(dirty, [1].into(), "check fails closed to a full read");
        assert!(mismatch >= 1, "check counts the would-skip");
    }

    #[test]
    fn scanner_forgets_removed_keys_and_reports_them_when_they_reappear() {
        let bytes = [1u8, 2, 3];
        let entry = (bytes.as_ptr() as usize, bytes.len(), false, 0);
        let w = watched([(1, entry), (2, entry)]);

        assert_eq!(dirty_this_round(&w), [1, 2].into());
        assert!(dirty_this_round(&w).is_empty());

        watch_in(&w, |w| w.entries.remove(&1));
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w), HashMap::from([(2, content_hash(&bytes))]));

        watch_in(&w, |w| w.entries.insert(1, entry));
        assert_eq!(dirty_this_round(&w), [1].into());
    }

    #[test]
    fn scanner_uses_the_first_render_target_hash_as_its_baseline() {
        let mut bytes = [3u8];
        let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), true, 0))]);
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w)[&1], content_hash(&bytes));

        bytes[0] = 4;
        assert_eq!(dirty_this_round(&w), [1].into());
        assert_eq!(seen(&w)[&1], content_hash(&bytes));
    }

    /// What a submission read whole is what the scanner compares with: it reports the write after
    /// it, not that content once more.
    #[test]
    fn scanner_compares_with_what_a_submission_read() {
        let mut bytes = [3u8];
        let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), false, 0))]);
        assert_eq!(dirty_this_round(&w), [1].into());
        bytes[0] = 4;
        // A submission read it meanwhile (`sync_apply`).
        watch_in(&w, |w| {
            w.seen.insert(1, content_hash(&bytes));
            w.dirty.remove(&1);
        });
        assert!(dirty_this_round(&w).is_empty());
        bytes[0] = 5;
        assert_eq!(dirty_this_round(&w), [1].into());
    }

    /// First upload must clear `dirty` (insert into empty `seen` used to leave it set).
    #[test]
    fn submission_seen_clears_dirty_on_first_upload() {
        let bytes = [9u8; 16];
        let entry = (bytes.as_ptr() as usize, bytes.len(), false, 0);
        let hash = content_hash(&bytes);
        let w = Watched::new(Some(Watch {
            entries: [(1, entry)].into(),
            pools: Default::default(),
            dirty: [1].into(),
            seen: Default::default(),
            partial: Default::default(),
            epoch: Default::default(),
        }));
        watch_in(&w, |w| {
            *w.epoch.entry(1).or_default() += 1;
            w.seen.insert(1, hash);
            w.dirty.remove(&1);
        });
        let mut buf = [0u8; 64];
        scan_round(&w, &mut buf);
        let dirty = watch_in(&w, |w| std::mem::take(&mut w.dirty));
        assert!(dirty.is_empty(), "scanner must not re-report content a submission already held");
    }

    /// A render target released and made again under the same key (an object's address is used
    /// again) starts over: its first sight is its baseline. Compared with the old texture's hash
    /// it counted as written, and its memory was uploaded over what the GPU had drawn into it.
    #[test]
    fn scanner_starts_over_for_a_render_target_made_again_under_a_released_key() {
        let mut bytes = [3u8];
        let entry = |serial| (bytes.as_ptr() as usize, bytes.len(), true, serial);
        let (old, new) = (entry(0), entry(1));
        let w = watched([(1, old)]);
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w)[&1], content_hash(&bytes));

        // Released and made again between two rounds, its memory holding something else by then.
        watch_in(&w, |w| {
            w.released(1);
            w.entries.insert(1, new);
        });
        bytes[0] = 6;
        assert!(dirty_this_round(&w).is_empty(), "the new texture's first sight is not a change");
        assert_eq!(seen(&w)[&1], content_hash(&bytes));
        bytes[0] = 7;
        assert_eq!(dirty_this_round(&w), [1].into(), "a write into it after that is");
    }

    /// Every mip, array slice and depth slice goes up and comes back where it was: 1D, 2D and 3D,
    /// element sizes 1 to 8, the shapes a world run names (#46).
    #[test]
    fn download_undoes_upload_for_every_mip_and_slice() {
        use victory_formats::texture::{Desc, Swizzle};
        let Ok(metal) = victory_metal::metal::Metal::new() else { return };
        use Dimension::{Tex1d, Tex2d, Tex3d};
        // (dimension, DXGI format, element bytes, width, height, depth or layers, mips)
        let shapes = [
            (Tex1d, 28, 4, 256, 1, 1, 1),
            (Tex2d, 61, 1, 128, 64, 1, 5),
            (Tex2d, 10, 8, 256, 256, 1, 9),
            (Tex2d, 41, 4, 64, 64, 4, 6),
            (Tex3d, 41, 4, 256, 256, 16, 1),
            (Tex3d, 17, 8, 64, 64, 64, 1),
            (Tex3d, 28, 4, 32, 32, 32, 6),
        ];
        let mut ran = 0;
        for (dimension, format, element_bytes, width, height, depth, mips) in shapes {
            for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D_X] {
                let what = format!("{dimension:?} {format} {width}x{height}x{depth} mips {mips} {swizzle:?}");
                let desc = Desc { dimension, width, height, depth, mips, element_bytes, block: 1, samples: 1, swizzle };
                // Not every mode exists for every shape.
                let Ok(layout) = Layout::new(&desc) else { continue };
                let mut want = vec![0u8; layout.size as usize];
                let slices = if dimension == Tex3d { 1 } else { layout.slices };
                let tiled = (0..layout.mips.len() as u32).all(|mip| {
                    let m = &layout.mips[mip as usize];
                    let row = (m.width * element_bytes) as usize;
                    let pitch = row * m.height as usize;
                    (0..slices).all(|slice| {
                        let n = pitch * layout.subresource_depth(mip).max(1) as usize;
                        let linear: Vec<u8> = (0..n).map(|i| (i % 251) as u8 ^ (mip * 37 + slice * 11) as u8).collect();
                        layout.tile(&mut want, mip, slice, &linear, row, pitch).is_ok()
                    })
                });
                if !tiled {
                    continue;
                }
                let info = TextureInfo {
                    dimension,
                    format,
                    width,
                    height,
                    depth_or_layers: depth,
                    flags: UNORDERED_ACCESS,
                    size: want.len(),
                    layout,
                    memory: std::ptr::null(),
                };
                let tex = metal.create_texture(&info.desc().unwrap()).unwrap();
                upload(&metal, &tex, &info, &want).unwrap();
                let mut got = vec![0u8; want.len()];
                download(&metal, &tex, &info, &mut got).unwrap();
                let at = got.iter().zip(&want).position(|(a, b)| a != b);
                assert!(at.is_none(), "{what}: differs first at byte {at:?}");
                eprintln!("round trip: {what}");
                ran += 1;
            }
        }
        // Linear at least, for each shape.
        assert!(ran >= shapes.len(), "{ran}");
    }

    #[test]
    fn from_host_undoes_to_host() {
        let title: Vec<u8> = (0..=255).collect();
        for format in [28, 115] {
            let mut texels = title.clone();
            to_host(format, &mut texels);
            from_host(format, &mut texels);
            assert_eq!(texels, title, "{format}");
        }
    }

    #[test]
    fn an_inaccessible_megabyte_takes_one_failed_read_and_one_region_query() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, next_region, protect};

        let len = 1 << 20;
        let memory = Region::new(len, None).unwrap();
        // SAFETY: the test owns this entire mapping until the reader finishes.
        unsafe { protect(memory.ptr, len, Protect::NO_ACCESS) }.unwrap();
        let mut out = vec![0xff; len];
        let (mut reads, mut queries) = (0, 0);
        read_texture_chunk(
            memory.ptr,
            &mut out,
            false,
            |at, out| {
                reads += 1;
                crate::native::safe_read(at, out)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(out.iter().all(|&b| b == 0));
        assert_eq!((reads, queries), (1, 1));
    }

    #[test]
    fn a_region_that_changes_after_the_query_still_preserves_readable_pages() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, next_region, page_size, protect};

        let page = page_size();
        let memory = Region::new(4 * page, None).unwrap();
        // SAFETY: the test owns all four pages and writes them before changing protection.
        unsafe {
            memory.ptr.write_bytes(0x72, 4 * page);
            protect(memory.ptr, page, Protect::NO_ACCESS).unwrap();
        }
        let mut out = vec![0xff; 4 * page - 2];
        read_texture_chunk(
            memory.ptr.wrapping_add(1),
            &mut out,
            false,
            crate::native::safe_read,
            |at| {
                let region = next_region(at);
                if at == memory.ptr.addr() + page {
                    // SAFETY: the third page is ours. Revoke access just after querying the span.
                    unsafe { protect(memory.ptr.add(2 * page), page, Protect::NO_ACCESS) }.unwrap();
                }
                region
            },
        );
        for (offset, &byte) in out.iter().enumerate() {
            let readable = matches!((offset + 1) / page, 1 | 3);
            assert_eq!(byte, if readable { 0x72 } else { 0 });
        }
    }

    #[test]
    fn a_texture_read_preserves_texels_on_both_sides_of_an_unreadable_page() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, page_size, protect};

        let page = page_size();
        let memory = Region::new(3 * page, None).unwrap();
        // SAFETY: all three pages belong to this test. Protect only the middle one after filling it.
        unsafe {
            memory.ptr.write_bytes(0x31, 2 * page);
            memory.ptr.add(2 * page).write_bytes(0x72, page);
            protect(memory.ptr.add(page), page, Protect::NO_ACCESS).unwrap();
        }
        let start = memory.ptr.wrapping_add(page - 7);
        let mut expected = vec![0; 7 + page + 11];
        expected[..7].fill(0x31);
        expected[7 + page..].fill(0x72);

        let bytes = read_memory(start, expected.len());
        assert_eq!(&bytes[..7], &expected[..7]);
        assert!(bytes[7..7 + page].iter().all(|&b| b == 0));
        assert_eq!(&bytes[7 + page..], &expected[7 + page..]);
        let mut scratch = vec![0xff; expected.len()];
        assert_eq!(
            probe_hash(None, start as usize, expected.len(), None, true, false, &mut scratch),
            content_hash(&expected)
        );
    }

    #[test]
    fn probe_hash_detects_writes_in_sampled_and_whole_modes() {
        let mut mem = vec![0u8; 16 * 4096];
        let mut scratch = Vec::new();
        let h0_sampled = probe_hash(None, mem.as_ptr() as usize, mem.len(), None, false, false, &mut scratch);
        let h0_whole = probe_hash(None, mem.as_ptr() as usize, mem.len(), None, true, false, &mut scratch);
        // Flip a byte in the first sampled window.
        mem[42] = 0xAB;
        let h1_sampled = probe_hash(None, mem.as_ptr() as usize, mem.len(), None, false, false, &mut scratch);
        let h1_whole = probe_hash(None, mem.as_ptr() as usize, mem.len(), None, true, false, &mut scratch);
        assert_ne!(h0_sampled, h1_sampled);
        assert_ne!(h0_whole, h1_whole);
        // Flip a byte outside sampled windows: whole mode catches it.
        mem[42] = 0;
        mem[1000] = 0xCD;
        assert_ne!(
            h0_whole,
            probe_hash(None, mem.as_ptr() as usize, mem.len(), None, true, false, &mut scratch)
        );
    }

    #[test]
    fn mip_aware_probes_catch_tail_and_coarse_mips_in_reverse_mip_layout() {
        use victory_formats::texture::{Desc, PipeConfig, Swizzle};

        // 1024x1024 BC7 (16 B per 4x4 block), 11 mips, 64 KiB XOR-swizzled with non-zero pipe-bank XOR:
        // mips 4..10 sit in the 64 KiB mip tail (past byte 0x400, leaving 0..256 permanently zero),
        // mips 3..1 sit in [64 KiB .. 0.25 * size), and mip 0 occupies the top 75% of the buffer.
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth: 1,
            mips: 11,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S_X,
        };
        let layout = Layout::new(&desc)
            .unwrap()
            .with_pipe_bank_xor(0x1b, PipeConfig::DEFAULT);
        let mut tiled = vec![0u8; layout.size as usize];
        let mut scratch = Vec::new();
        assert!(!probe_nonzero(tiled.as_ptr() as usize, tiled.len(), &layout, &mut scratch));

        // Tile only the smallest 1x1 mip (`mip = 10`) into the 64 KiB tail while mip 0 stays zero:
        // `probe_nonzero` must catch it on the next submission despite `(size / 2) & !4095` and
        // `0..256` both being zero.
        layout.tile(&mut tiled, 10, 0, &[0x5au8; 16], 16, 16).unwrap();
        assert_eq!(&tiled[..256], &[0u8; 256], "tail padding at 0..256 stays zero");
        assert!(
            probe_nonzero(tiled.as_ptr() as usize, tiled.len(), &layout, &mut scratch),
            "blank probe must detect writes into the coarsest tail mip while mip 0 is zero"
        );

        // Now step from smallest mip to mip 0 and confirm every single mip write changes the
        // sampled `probe_hash` (keeping `sampled_sees_writes == true`).
        tiled.fill(0);
        let mut prev = probe_hash(
            None,
            tiled.as_ptr() as usize,
            tiled.len(),
            Some(&layout),
            false,
            true,
            &mut scratch,
        );
        for mip in (0..desc.mips).rev() {
            let m = &layout.mips[mip as usize];
            let row = m.width as usize * 16;
            let linear = vec![0x30u8.wrapping_add(mip as u8 * 13); row * m.height as usize];
            layout.tile(&mut tiled, mip, 0, &linear, row, linear.len()).unwrap();
            let next = probe_hash(
                None,
                tiled.as_ptr() as usize,
                tiled.len(),
                Some(&layout),
                false,
                true,
                &mut scratch,
            );
            assert_ne!(next, prev, "sampled probe missed streaming write of mip {mip}");
            prev = next;
        }
    }

    #[test]
    fn read_texture_chunk_coalesces_adjacent_readable_regions() {
        use victory_platform::mem::{Protect, Region};

        let chunk = 64 << 10;
        let backing = vec![0x4du8; 8 * chunk];
        let base = backing.as_ptr().addr();
        let mut out = vec![0xffu8; 8 * chunk];
        let mut reads = 0usize;
        // Simulate 4 separate 64 KiB `mach_vm_map` regions (all readable) followed by one 256 KiB
        // `NO_ACCESS` reservation tail.
        let whole = read_texture_chunk(
            backing.as_ptr(),
            &mut out,
            true,
            |at, buf| {
                reads += 1;
                let off = at.addr() - base;
                buf.copy_from_slice(&backing[off..off + buf.len()]);
                true
            },
            |cur| {
                let idx = (cur - base) / chunk;
                if idx < 4 {
                    Some(Region {
                        base: base + idx * chunk,
                        len: chunk,
                        protect: Protect::READ_WRITE,
                    })
                } else if idx < 8 {
                    Some(Region {
                        base: base + 4 * chunk,
                        len: 4 * chunk,
                        protect: Protect::NO_ACCESS,
                    })
                } else {
                    None
                }
            },
        );
        assert!(!whole);
        assert_eq!(reads, 1, "4 adjacent readable 64 KiB regions must coalesce into 1 read");
        assert!(out[..4 * chunk].iter().all(|&b| b == 0x4d));
        assert!(out[4 * chunk..].iter().all(|&b| b == 0));
    }

    #[test]
    fn a_known_partial_chunk_skips_the_whole_read_until_every_page_is_readable() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, next_region, page_size, protect};

        let page = page_size();
        let memory = Region::new(4 * page, None).unwrap();
        // SAFETY: the test owns all four pages; pages 0..2 hold coarse-mip data and 2..4 are unmapped/no-access.
        unsafe {
            memory.ptr.write_bytes(0x5a, 2 * page);
            protect(memory.ptr.add(2 * page), 2 * page, Protect::NO_ACCESS).unwrap();
        }

        let mut out = vec![0xff; 4 * page];
        let (mut reads, mut queries) = (0, 0);
        let whole = read_texture_chunk(
            memory.ptr,
            &mut out,
            false,
            |at, buf| {
                reads += 1;
                crate::native::safe_read(at, buf)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(!whole);
        assert_eq!((reads, queries), (2, 2));
        assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
        assert!(out[2 * page..].iter().all(|&b| b == 0));

        // Once marked partial, the doomed whole-span read is skipped and only readable spans are read.
        out.fill(0xff);
        (reads, queries) = (0, 0);
        let whole = read_texture_chunk(
            memory.ptr,
            &mut out,
            true,
            |at, buf| {
                reads += 1;
                crate::native::safe_read(at, buf)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(!whole);
        assert_eq!((reads, queries), (1, 2));
        assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
        assert!(out[2 * page..].iter().all(|&b| b == 0));

        // SAFETY: restore access to pages 2..4 (fine mips mapped) and fill them.
        unsafe {
            protect(memory.ptr.add(2 * page), 2 * page, Protect::READ_WRITE).unwrap();
            memory.ptr.add(2 * page).write_bytes(0xa5, 2 * page);
        }
        out.fill(0xff);
        (reads, queries) = (0, 0);
        let whole = read_texture_chunk(
            memory.ptr,
            &mut out,
            true,
            |at, buf| {
                reads += 1;
                crate::native::safe_read(at, buf)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(whole, "once every page is readable again, the partial flag clears");
        assert_eq!((reads, queries), (1, 1));
        assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
        assert!(out[2 * page..].iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn probe_round_wraparound_removals_visit_each_live_entry_once() {
        use crate::native::vertex_tests::Capture;
        use victory_formats::texture::{Desc, Swizzle};

        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 4,
            height: 4,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mem = [0x42u8; 256];
        let pools = PoolTable::default();
        pools.test_dirty_full(); // schedule every key; dirty-skip is covered elsewhere
        let mut scratch = Vec::new();
        let probe = probe_hash(
            Some(&pools),
            mem.as_ptr() as usize,
            mem.len(),
            Some(&layout),
            false,
            false,
            &mut scratch,
        );
        let sync_serial = 10u64;

        let make_tracked = |hot_until: u64| Tracked::<Capture> {
            texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 4, 4)),
            #[cfg(target_os = "macos")]
            over_memory: None,
            used: 0,
            info: TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 4,
                height: 4,
                depth_or_layers: 1,
                flags: 0,
                layout: layout.clone(),
                memory: mem.as_ptr(),
                size: mem.len(),
            },
            serial: 1,
            last: Some(content_hash(&mem)),
            uploads: 2,
            uploaded_mips: u32::MAX,
            hot_until,
            probe: Some(probe),
            sampled_sees_writes: true,
            unchanged_whole: 1,
            skipped: 0,
            partial: false,
            blank: false,
            target_views: Vec::new(),
            gpu_written: false,
            dropped: 0,
            host_bytes: 0,
            pool_origin: None,
            last_named_epoch: 0,
        };

        // 1. Explicit trace removing entries after wraparound (`cursor = 4` on 6 entries `[0..6]`,
        //    so `[4, 5]` are visited before wrap and `[0, 2]` are removed after wrap while `[1, 3]`
        //    survive).
        let mut textures: Textures<Capture> = [
            (0, make_tracked(5)),  // expired before probe (removed after wrap)
            (1, make_tracked(20)), // survives after wrap
            (2, make_tracked(10)), // probed once, then cools (`hot_until == sync_serial`) after wrap
            (3, make_tracked(20)), // survives after wrap
            (4, make_tracked(20)), // visited and kept before wrap
            (5, make_tracked(20)), // visited and kept before wrap
        ]
        .into_iter()
        .collect();
        let mut keys = vec![0, 1, 2, 3, 4, 5];
        let mut cursor = 4usize;
        let mut dirty = HashSet::new();
        let mut confirmed = HashSet::new();
        probe_round(
            &pools,
            &mut textures,
            &mut keys,
            &mut cursor,
            None,
            Some(sync_serial),
            &mut scratch,
            &mut dirty,
            &mut confirmed,
        );
        assert!(dirty.is_empty());
        assert_eq!(textures[&0].skipped, 0, "expired entry evicted without probing");
        for k in [1, 2, 3, 4, 5] {
            assert_eq!(textures[&k].skipped, 1, "live entry {k} must be visited once, not skipped or visited twice");
        }
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![1, 3, 4, 5]);

        // 2. Exhaustive check across all 6 initial cursor positions and all 3^6 = 729 combinations
        //    of (already expired = 5, cools after probe = 10, stays hot = 20): 4,374 schedules.
        const N: usize = 6;
        for total_states in 0..3usize.pow(N as u32) {
            let mut state = [0u64; N];
            let mut rem = total_states;
            for s in &mut state {
                *s = match rem % 3 {
                    0 => 5,
                    1 => 10,
                    _ => 20,
                };
                rem /= 3;
            }
            for start_cursor in 0..N {
                let mut textures: Textures<Capture> = (0..N)
                    .map(|k| (k, make_tracked(state[k])))
                    .collect();
                let mut keys: Vec<usize> = (0..N).collect();
                let mut cursor = start_cursor;
                let mut dirty = HashSet::new();
                let mut confirmed = HashSet::new();
                probe_round(
                    &pools,
                    &mut textures,
                    &mut keys,
                    &mut cursor,
                    None,
                    Some(sync_serial),
                    &mut scratch,
                    &mut dirty,
                    &mut confirmed,
                );
                let mut want_survivors = Vec::new();
                for k in 0..N {
                    let expected_visits = u32::from(state[k] >= sync_serial);
                    assert_eq!(
                        textures[&k].skipped, expected_visits,
                        "state={state:?} start={start_cursor} key={k}"
                    );
                    if state[k] > sync_serial {
                        want_survivors.push(k);
                    } else {
                        assert_eq!(textures[&k].hot_until, 0);
                    }
                }
                keys.sort_unstable();
                assert_eq!(keys, want_survivors, "state={state:?} start={start_cursor}");
            }
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_hot_texture_serial_cooling_under_probe_budget() {
        use crate::native::vertex_tests::Capture;
        use std::time::{Duration, Instant};
        use victory_formats::texture::{Desc, Swizzle};

        const N: usize = 5_000;
        const SUBMISSIONS: u64 = 800;
        const SIZE: usize = 64 << 10;
        let backing = vec![0x5au8; N * SIZE];
        let pools = PoolTable::default();
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 128,
            height: 128,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mut scratch = Vec::new();
        let mut textures: Textures<Capture> = (0..N)
            .map(|i| {
                let ptr = unsafe { backing.as_ptr().add(i * SIZE) };
                let probe = probe_hash(
                    Some(&pools),
                    ptr as usize,
                    SIZE,
                    Some(&layout),
                    false,
                    false,
                    &mut scratch,
                );
                (
                    i,
                    Tracked {
                        texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 128, 128)),
                        #[cfg(target_os = "macos")]
                        over_memory: None,
                        used: 0,
                        info: TextureInfo {
                            dimension: Dimension::Tex2d,
                            format: 28,
                            width: 128,
                            height: 128,
                            depth_or_layers: 1,
                            flags: 0,
                            layout: layout.clone(),
                            memory: ptr,
                            size: SIZE,
                        },
                        serial: 1,
                        last: None,
                        uploads: 1,
                        uploaded_mips: u32::MAX,
                        hot_until: u64::from(HOT),
                        probe: Some(probe),
                        sampled_sees_writes: true,
                        unchanged_whole: 1,
                        skipped: 0,
                        partial: false,
                        blank: false,
                        target_views: Vec::new(),
                        gpu_written: false,
                        dropped: 0,
                        host_bytes: 0,
                        pool_origin: None,
                        last_named_epoch: 0,
                    },
                )
            })
            .collect();
        let mut keys: Vec<usize> = (0..N).collect();
        let mut cursor = 0usize;
        let mut dirty = HashSet::new();
        let mut confirmed = HashSet::new();
        let mut early_ms = 0.0;
        let mut post_cool_ms = 0.0;
        for s in 1..=SUBMISSIONS {
            let t0 = Instant::now();
            probe_round(
                &pools,
                &mut textures,
                &mut keys,
                &mut cursor,
                Some(t0 + PROBE_BUDGET),
                Some(s),
                &mut scratch,
                &mut dirty,
                &mut confirmed,
            );
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if s <= u64::from(HOT) {
                early_ms += ms;
            } else {
                post_cool_ms += ms;
            }
            let _ = Duration::ZERO;
        }
        eprintln!(
            "BENCH #252 ({N} hot 64 KiB textures, {SUBMISSIONS} submissions, 2 ms budget):\n\
             - submissions 1..={HOT}: avg {:.3} ms/sub (budget-bound at 2.0 ms)\n\
             - submission {}: hot_keys remaining = {} (vs {N} under per-visit decrement until ~{} submissions)\n\
             - submissions {}..={SUBMISSIONS}: avg {:.4} ms/sub",
            early_ms / f64::from(HOT),
            SUBMISSIONS,
            keys.len(),
            N * HOT as usize / 180,
            HOT + 1,
            post_cool_ms / (SUBMISSIONS - u64::from(HOT)) as f64,
        );
        assert_eq!(keys.len(), 0);
    }
}

#[cfg(test)]
mod content_hash_tests {
    use super::{content_hash, ContentHash, ContentHasher};
    use std::hint::black_box;

    /// Pinned values and agreement with BLAKE3 on whether the same bytes changed.
    #[test]
    fn content_hash_agrees_with_blake3_on_whether_bytes_changed() {
        let a = b"texture-bytes-aaaaaaaa";
        let b = b"texture-bytes-aaaaaaab";
        let c = vec![0xABu8; 64 << 10];
        let mut d = c.clone();
        d[1000] ^= 1;
        assert_eq!(content_hash(b""), ContentHash(17241709254077376921, 13315799867417602922));
        assert_eq!(content_hash(a), ContentHash(1829313297970150511, 7115582657769926241));
        assert_eq!(content_hash(b), ContentHash(13754145920423128933, 1372398921131556493));
        assert_eq!(content_hash(&c), ContentHash(17180675428029161223, 15831481837563038684));
        assert_eq!(content_hash(&d), ContentHash(6029801438660463161, 18274841108415415463));
        assert_eq!(content_hash(a) == content_hash(a), blake3::hash(a) == blake3::hash(a));
        assert_eq!(content_hash(a) == content_hash(b), blake3::hash(a) == blake3::hash(b));
        assert_eq!(content_hash(&c) == content_hash(&d), blake3::hash(&c) == blake3::hash(&d));
        assert_eq!(content_hash(&c) == content_hash(&c), blake3::hash(&c) == blake3::hash(&c));
    }

    #[test]
    fn content_hash_chunked_matches_whole() {
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 9, 10];
        let mut h = ContentHasher::new();
        h.update(&bytes[..2]);
        h.update(&bytes[2..5]);
        h.update(&bytes[5..]);
        assert_eq!(h.finalize(), content_hash(&bytes));
        // Stripe-sized chunking and a mid-stripe split must match a whole hash.
        let big: Vec<u8> = (0..100u8).collect();
        let mut h = ContentHasher::new();
        h.update(&big[..20]);
        h.update(&big[20..50]);
        h.update(&big[50..]);
        assert_eq!(h.finalize(), content_hash(&big));
    }

    /// Synthetic load-window hash rates (host change-detection path). Not a game run.
    #[test]
    fn content_hash_rate_on_a_synthetic_buffer() {
        let mib_s = |bytes: usize, n: usize, d: std::time::Duration| {
            ((bytes * n) as f64 / d.as_secs_f64()) / (1024.0 * 1024.0)
        };
        let time_n = |n: usize, mut f: Box<dyn FnMut()>| {
            for _ in 0..2 {
                f();
            }
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                f();
            }
            t0.elapsed()
        };
        for &mib in &[1usize, 4, 16, 64] {
            let buf = vec![0x5Au8; mib << 20];
            let n = ((8 * 16) / mib).max(2);
            let content = time_n(
                n,
                Box::new({
                    let buf = buf.clone();
                    move || {
                        black_box(content_hash(&buf));
                    }
                }),
            );
            let blake = time_n(
                n,
                Box::new({
                    let buf = buf.clone();
                    move || {
                        black_box(blake3::hash(&buf));
                    }
                }),
            );
            eprintln!(
                "hash bench fill {mib:>2} MiB × {n}: content={:.0} MiB/s blake3={:.0} MiB/s",
                mib_s(buf.len(), n, content),
                mib_s(buf.len(), n, blake)
            );
            assert!(content.as_nanos() > 0 && blake.as_nanos() > 0);
        }
        // Incompressible: xorshift-filled buffer (not game bytes).
        let mut buf = vec![0u8; 16 << 20];
        let mut s: u64 = 0x1234_5678_9ABC_DEF0;
        for chunk in buf.chunks_exact_mut(8) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            chunk.copy_from_slice(&s.to_le_bytes());
        }
        let n = 8;
        let content = time_n(
            n,
            Box::new({
                let buf = buf.clone();
                move || {
                    black_box(content_hash(&buf));
                }
            }),
        );
        let blake = time_n(
            n,
            Box::new({
                let buf = buf.clone();
                move || {
                    black_box(blake3::hash(&buf));
                }
            }),
        );
        eprintln!(
            "hash bench rand 16 MiB × {n}: content={:.0} MiB/s blake3={:.0} MiB/s",
            mib_s(buf.len(), n, content),
            mib_s(buf.len(), n, blake)
        );
        assert!(content.as_nanos() > 0 && blake.as_nanos() > 0);
    }
}

#[cfg(test)]
mod drop_top_mip_tests {
    use super::{dropped_levels, host_mip_range};

    #[test]
    fn only_large_sampled_2d_textures_with_a_lower_level_lose_their_top() {
        assert_eq!(dropped_levels(1, false, false, 11, 2048), 1);
        assert_eq!(dropped_levels(1, false, false, 2, 1024), 1);
        assert_eq!(dropped_levels(0, false, false, 11, 2048), 0, "off unless asked for");
        assert_eq!(dropped_levels(1, true, false, 11, 2048), 0, "render targets and UAVs keep it");
        assert_eq!(dropped_levels(1, false, true, 11, 2048), 0, "3D textures keep it");
        assert_eq!(dropped_levels(1, false, false, 1, 4096), 0, "no lower level to fall back on");
        assert_eq!(dropped_levels(1, false, false, 10, 1023), 0, "small textures keep it");
        assert_eq!(dropped_levels(1, false, false, 13, 8192), 1, "setting 1 never drops two");
    }

    #[test]
    fn setting_two_drops_a_second_level_only_from_very_large_textures() {
        assert_eq!(dropped_levels(2, false, false, 13, 4096), 2);
        assert_eq!(dropped_levels(2, false, false, 13, 8192), 2);
        assert_eq!(dropped_levels(2, false, false, 12, 2048), 1, "large, not very large: one");
        assert_eq!(dropped_levels(2, false, false, 2, 4096), 1, "keeps at least one level");
        assert_eq!(dropped_levels(2, false, false, 3, 4096), 2, "two levels below the top: both may go");
        assert_eq!(dropped_levels(2, true, false, 13, 4096), 0, "GPU-written textures keep everything");
    }

    #[test]
    fn views_map_title_levels_onto_the_host_texture() {
        // Nothing dropped: unchanged.
        assert_eq!(host_mip_range(2, 3, 0, 0), (2, 3));
        // Whole chain (11 title levels, 10 on the host).
        assert_eq!(host_mip_range(0, 11, 1, 10), (0, 10));
        // A view of the dropped top level alone sees the host's top.
        assert_eq!(host_mip_range(0, 1, 1, 10), (0, 1));
        // Lower levels keep their content, one index down.
        assert_eq!(host_mip_range(3, 2, 1, 10), (2, 2));
        // A count past the end is clamped to the host's levels.
        assert_eq!(host_mip_range(5, 99, 1, 10), (4, 6));
        // Two dropped (13 title levels, 11 on the host): views of either dropped level see the
        // host's top; lower levels move two down.
        assert_eq!(host_mip_range(0, 13, 2, 11), (0, 11));
        assert_eq!(host_mip_range(1, 1, 2, 11), (0, 1));
        assert_eq!(host_mip_range(4, 3, 2, 11), (2, 3));
    }
}

#[cfg(all(test, target_os = "macos"))]
mod offlock_probe_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use victory_formats::texture::{Desc, Swizzle};

    fn tracked(memory: &[u8], key: usize) -> Tracked<Recording> {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 4, height: 4, depth: 1, mips: 1,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        Tracked {
            texture: Rc::new(key),
            #[cfg(target_os = "macos")]
            over_memory: None,
            info: TextureInfo {
                dimension: Dimension::Tex2d, format: 28, width: 4, height: 4, depth_or_layers: 1,
                flags: 0, layout, memory: memory.as_ptr(), size: memory.len(),
            },
            serial: key as u64 + 1, last: Some(content_hash(memory)), uploads: 2, uploaded_mips: 1,
            hot_until: 100, probe: Some(content_hash(memory)), sampled_sees_writes: false,
            unchanged_whole: 0, skipped: 0, partial: false, blank: false,
            #[cfg(target_os = "macos")]
            target_views: Vec::new(),
            gpu_written: false, used: 0,
            dropped: 0,
            host_bytes: 0,
            pool_origin: None,
            last_named_epoch: 0,
        }
    }

    fn fixture(memory: &[u8], count: usize) -> Title<Recording> {
        let pools = Arc::new(PoolTable::default());
        pools.test_dirty_full(); // schedule every key; dirty-skip is covered elsewhere
        let mut t = Title::new(Recording::default(), pools);
        for key in 0..count { t.textures.insert(key, tracked(memory, key)); }
        t.hot_keys = (0..count).collect();
        t
    }

    #[test]
    fn offlock_probes_match_locked_policy_and_reject_stale_results() {
        fn sendable<T: Send>() {}
        sendable::<ProbeJobs>();
        sendable::<ProbeResults>();
        let memory = [0x42; 256];
        let mut locked = fixture(&memory, 4);
        let mut unlocked = fixture(&memory, 4);
        let (initial, jobs) = unlocked.probe_jobs();
        assert!(initial.is_empty());
        let results = read_probes(jobs);
        let mut actual: Vec<_> = unlocked.apply_probes(results).iter().map(|j| j.key).collect();
        let mut expected: Vec<_> = locked.sync_jobs_within(None).iter().map(|j| j.key).collect();
        actual.sort_unstable(); expected.sort_unstable();
        assert_eq!(actual, expected);
        for key in 0..4 {
            assert_eq!(unlocked.textures[&key].skipped, locked.textures[&key].skipped);
            assert_eq!(unlocked.textures[&key].hot_until, locked.textures[&key].hot_until);
        }
        for change in 0..5 {
            let mut t = fixture(&memory, 1);
            let (_, jobs) = t.probe_jobs();
            let results = read_probes(jobs);
            match change {
                0 => { t.textures.remove(&0); }
                1 => t.textures.get_mut(&0).unwrap().serial += 1,
                2 => t.textures.get_mut(&0).unwrap().last = None,
                3 => t.textures.get_mut(&0).unwrap().uploads += 1,
                _ => t.textures.get_mut(&0).unwrap().gpu_written = true,
            }
            assert!(t.apply_probes(results).is_empty(), "stale result {change}");
        }
    }

    #[test]
    fn offlock_probe_working_set_is_bounded_and_round_robin_does_not_starve() {
        let memory = [0x42; 256];
        let mut t = fixture(&memory, PROBE_JOBS + 7);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            let (_, jobs) = t.probe_jobs();
            assert!(jobs.rounds[0].len() <= PROBE_JOBS);
            let results = read_probes(jobs);
            seen.extend(results.rounds[0].iter().map(|(j, _)| j.key));
            t.apply_probes(results);
            if seen.len() == PROBE_JOBS + 7 { break; }
        }
        assert_eq!(seen.len(), PROBE_JOBS + 7);
    }

    #[test]
    fn blank_probe_and_expiration_keep_the_next_cursor_valid() {
        let memory = [0x42; 256];
        let mut t = fixture(&memory, 4);
        t.hot_cursor = 3;
        t.textures.get_mut(&1).unwrap().hot_until = 0;
        t.textures.get_mut(&2).unwrap().blank = true;
        t.blank_keys.push(2);
        let (_, jobs) = t.probe_jobs();
        assert!(!jobs.rounds[0].iter().any(|j| j.key == 1));
        let result = read_probes(jobs);
        let keys: Vec<_> = t.apply_probes(result).into_iter().map(|j| j.key).collect();
        assert!(keys.contains(&2));
        assert!(!t.textures[&2].blank);
        assert!(t.blank_keys.is_empty());
        assert!(t.hot_cursor < t.hot_keys.len());
        assert_eq!(t.blank_cursor, 0);
    }
}
