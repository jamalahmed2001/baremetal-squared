//! Title textures on the native host: the console's tiled layouts (`baremetal_formats::texture`)
//! detiled from title memory into backend textures.
//!
//! A title texture lives in title memory in the console's swizzled layout; the backend's texture is
//! Apple's own. Each texture the host samples is detiled into a linear staging buffer and uploaded,
//! mip by mip and slice by slice, when the memory's content changed since the last time (a hash of
//! the memory, taken when work is submitted). Render targets and depth targets are the GPU's: they
//! start empty and are not read from memory. With `BAREMETAL_TEXTURE_BACK=1`, the ocean maps
//! compute writes are retiled back into title memory ([`Back`]).
//!
//! shortcut: the detile runs on the CPU (`Layout::detile`, the code the D3D12 host uses too) and
//! a thread hashes the memory of every sampled texture round after round (see `Watch`); a compute detile that reads the
//! pool buffer directly and a per-page change test (what `watch.rs` gives the D3D12 host) are the
//! next step. A change detiles the whole texture.
//!
//! A submission's textures are read, hashed and detiled on a few threads without the host's lock
//! ([`prepare`]). Probe snapshots (`Title::probe_jobs`) and final uploads/metadata updates
//! (`Title::sync_apply`) hold it; probe reads (`read_probes`) also run outside it. The locked
//! reference probe path remains available through `BAREMETAL_SYNC_PROBES_OFFLOCK=0`. Under the lock that work stopped every thread of a title that
//! streams (hundreds of MiB of textures a second), for most of each second.

use super::descriptors::format;
use super::host::NativeHost;
use super::memory::PoolTable;
use super::list::NativeList;
use super::title::Title;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use baremetal_backend::resources::*;
use baremetal_formats::texture::{Dimension, Layout};

/// `D3D12_RESOURCE_FLAGS`.
const RENDER_TARGET: u32 = 1;
const DEPTH_STENCIL: u32 = 2;
const UNORDERED_ACCESS: u32 = 4;

#[cfg(target_os = "macos")]
mod attachments;
#[cfg(target_os = "macos")]
pub(crate) mod bake;
mod in_title;
mod staging;
#[cfg(target_os = "macos")]
mod volume_mips;

#[cfg(target_os = "macos")]
pub(super) mod write_watch;
#[cfg(target_os = "macos")]
pub use write_watch::{note_texture_copy, note_texture_write};
pub(crate) mod helpers;
#[cfg(target_os = "macos")]
mod memory_trace;
#[cfg(target_os = "macos")]
pub(super) mod names;

/// Submissions a texture a heap-indexed draw named stays exempt from being given up (`bake.rs`).
pub(crate) const HEAP_READ_KEEP: u64 = 64;

/// Behaviour of this file switched by a variable (docs/outfit-notes.md). Each is off unless its
/// variable is `1`, except those in `DEFAULT_ON`, which are on unless it is `0`. Read once from
/// the environment; a test turns one on for its own thread ([`force`]).
pub(super) mod switch {
    /// `BAREMETAL_PLACED_SHARE=1`: a placed view over the memory of a texture the GPU writes shows
    /// that texture whenever one host texture can show both ([`super::Title::alias_placed`]).
    /// Off: run T2 (2026-11-27) crashed the title with it.
    pub const SHARE: u32 = 1;
    /// `BAREMETAL_BAKE_SOURCES` (on unless `0`): before a submission's draws that take textures
    /// from the heap at indices in their constants or material buffers, those textures are made,
    /// shown and read (`bake.rs`, #230).
    pub const BAKE_SOURCES: u32 = 4;
    /// `BAREMETAL_REMIRROR` (on unless `0`): a texture made again is shown again by every entry
    /// that showed it ([`super::Title::realize`], #230).
    pub const REMIRROR: u32 = 8;
    /// Switches on unless their variable is `0`.
    const DEFAULT_ON: u32 =
        BAKE_SOURCES | REMIRROR | TABLE_TEXTURE_INDICES | TABLE_TEXTURE_INDICES_FROM_VIEWS
            | LOAD_BEFORE_WRITE | PROBE_ONCE_A_FRAME;
    /// `BAREMETAL_BARRIER_OWNERSHIP=1`: enhanced texture barriers from `UNDEFINED` or with
    /// `DISCARD` mark the texture GPU-owned so `Watch` and `unloaded` do not upload stale title memory.
    pub const BARRIER_OWNERSHIP: u32 = 16;
    /// `BAREMETAL_PROBE_PER_FRAME=1`: the hot and blank texture probes share one budget per
    /// presented frame instead of per submission (`Title::round_probe_budget`).
    pub const PROBE_PER_FRAME: u32 = 32;
    /// `BAREMETAL_TABLE_TEXTURE_INDICES` (on unless `0`): follow exact texture indices loaded from
    /// raw table SRVs using draw constants, so their textures are made before the draw (#230).
    pub const TABLE_TEXTURE_INDICES: u32 = 64;
    /// `BAREMETAL_LOAD_BEFORE_WRITE` (on unless `0`): a texture the GPU may write that was made
    /// after a submission's sync read title memory (a descriptor creation drained off the lock)
    /// takes its first upload before that submission's work, not at the next sync, after the work
    /// wrote it ([`super::Title::load_before_gpu_writes`]).
    pub const LOAD_BEFORE_WRITE: u32 = 128;
    /// `BAREMETAL_WRITTEN_BEFORE_SYNC=1`: the textures dispatches already wrote are the GPU's
    /// before the next submission's sync reads title memory, as `BARRIER_OWNERSHIP` orders it; off,
    /// a change in their memory since then is still uploaded over what the dispatch wrote.
    pub const WRITTEN_BEFORE_SYNC: u32 = 256;
    /// `BAREMETAL_UAV_DECLARED_ONLY=1`: a dispatch marks GPU-written only the table entries its
    /// shader's metadata declares for that table, not at least 16 (unused neighbours then keep
    /// taking the title's uploads).
    pub const UAV_DECLARED_ONLY: u32 = 512;
    /// `BAREMETAL_PROBE_ONCE_A_FRAME` (on; `0` turns it off): the hot, blank and glyph texture probes run in the first
    /// submission of a presented frame only; the frame's later submissions sync just the textures
    /// not loaded yet and those a write mark or the scanner found changed
    /// ([`super::Title::take_probe_round`]). From the Halfwave Metal fork (0xjohnnydev), whose
    /// title textures are looked at once a frame.
    pub const PROBE_ONCE_A_FRAME: u32 = 1024;
    /// `BAREMETAL_TABLE_TEXTURE_INDICES_FROM_VIEWS` (on unless `0`, #230): also follow texture
    /// indices whose raw buffer offset is a dword of another raw table view (a character's
    /// per-figure block offset), so their textures (metalness among them) are made before the draw.
    pub const TABLE_TEXTURE_INDICES_FROM_VIEWS: u32 = 2048;
    /// `BAREMETAL_TARGETS_IN_TITLE=1`: render targets made over their own title memory (`in_title.rs`, #500).
    pub const TARGETS_IN_TITLE: u32 = 4096;
    const NAMES: [(&str, u32); 12] = [
        ("BAREMETAL_PLACED_SHARE", SHARE),
        ("BAREMETAL_BAKE_SOURCES", BAKE_SOURCES),
        ("BAREMETAL_REMIRROR", REMIRROR),
        ("BAREMETAL_BARRIER_OWNERSHIP", BARRIER_OWNERSHIP),
        ("BAREMETAL_PROBE_PER_FRAME", PROBE_PER_FRAME),
        ("BAREMETAL_TABLE_TEXTURE_INDICES", TABLE_TEXTURE_INDICES),
        ("BAREMETAL_TABLE_TEXTURE_INDICES_FROM_VIEWS", TABLE_TEXTURE_INDICES_FROM_VIEWS),
        ("BAREMETAL_LOAD_BEFORE_WRITE", LOAD_BEFORE_WRITE),
        ("BAREMETAL_WRITTEN_BEFORE_SYNC", WRITTEN_BEFORE_SYNC),
        ("BAREMETAL_UAV_DECLARED_ONLY", UAV_DECLARED_ONLY),
        ("BAREMETAL_PROBE_ONCE_A_FRAME", PROBE_ONCE_A_FRAME),
        ("BAREMETAL_TARGETS_IN_TITLE", TARGETS_IN_TITLE),
    ];

    #[cfg(test)]
    thread_local! { static FORCED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }

    pub fn on(bit: u32) -> bool {
        static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let env = *ENV.get_or_init(|| {
            let bits = NAMES
                .iter()
                .filter(|(n, b)| baremetal_core::env_flag(n, DEFAULT_ON & b != 0))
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

    /// Each switch here is on by default exactly when its registry row says so (#230).
    #[test]
    fn defaults_match_the_switch_registry() {
        for (name, bit) in NAMES {
            let row = baremetal_core::switches::find(name)
                .unwrap_or_else(|| panic!("{name} has no row in the switch registry"));
            assert_eq!(DEFAULT_ON & bit != 0, row.default == "on", "{name}: default is not the registry's");
        }
    }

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
/// (`BAREMETAL_TEXTURE_DROP_TOP_MIP`), and textures given all their levels for a copy instead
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
    /// The pool and offset when one pool range covers the entire texture.
    fn pool_origin(&self, pools: &PoolTable) -> Option<(usize, u64)> {
        let ranges = pools.pool_ranges(self.memory as u64, self.size as u64);
        (ranges.len() == 1 && ranges[0].2 >= self.size as u64)
            .then(|| (ranges[0].0, ranges[0].1))
    }

    pub fn render_target(&self) -> bool {
        self.flags & (RENDER_TARGET | DEPTH_STENCIL) != 0
    }

    /// Guess (#229): a single-mip 2D `A8_UNORM` (DXGI 65) texture of `MIN_ALPHA_ATLAS..=PROBE_WHOLE`
    /// bytes (`512x512` up to `2048x2048`) is a UI glyph or coverage atlas written in place a few
    /// glyphs at a time, whereas smaller single-mip `A8_UNORM` textures are static UI icon masks
    /// (26 load at boot totaling < 0.6 MiB).
    fn is_alpha_atlas(&self) -> bool {
        self.dimension == Dimension::Tex2d
            && self.depth_or_layers == 1
            && self.format == 65
            && self.layout.mips.len() <= 1
            && (MIN_ALPHA_ATLAS..=PROBE_WHOLE).contains(&self.size)
            && !self.render_target()
            && self.flags & UNORDERED_ACCESS == 0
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
    /// (`BAREMETAL_PLACED_SHARE`): the same memory and texels (extent, layers, samples), in the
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
    /// of it can take (`BAREMETAL_PLACED_SHARE`): plain texels of a compressed block's size (a GPU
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

    /// [`Self::desc`] without its top `n` levels (clamped to keep at least 1 host mip).
    pub fn host_desc_without(&self, n: usize) -> Option<TextureDesc> {
        let mut desc = self.desc()?;
        let n = n.min(desc.mips.saturating_sub(1));
        desc.width = (desc.width >> n).max(1);
        desc.height = (desc.height >> n).max(1);
        if desc.dim == TexDim::D3 {
            desc.depth_or_layers = (desc.depth_or_layers >> n).max(1);
        }
        desc.mips -= n;
        Some(desc)
    }

}

/// Approximate Metal allocation size in bytes for `desc` across all mip levels and slices.
pub(super) fn host_texture_bytes(desc: &TextureDesc) -> u64 {
    let (block, bytes) = desc.format.block();
    let block_bytes = if matches!(desc.format, Format::D32FloatS8 | Format::X32Stencil8) { 5 } else { bytes as u64 };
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
/// Largest side (texels) from which, with `BAREMETAL_TEXTURE_DROP_TOP_MIP=2`, a second level goes too.
const DROP_SECOND_MIP_MIN_SIDE: u32 = 4096;

/// `BAREMETAL_TEXTURE_DROP_TOP_MIP=<n>` (off by default): large sampled textures are made on the host
/// without their top levels, for hosts whose unified memory cannot hold the title's full set (an
/// iPad's ~9 GiB before it swaps). `1`: the top level of textures whose larger side is at least
/// 1024 texels (about 75% of each one's memory). `2`: also a second level of those at least 4096
/// (about 94% of each of those). Sampling with implicit LOD then uses the next level kept, blurrier
/// up close. Shortcut, not console behaviour: explicit-LOD samples come out that many levels
/// blurrier and integer texel loads address the smaller texture; render targets, UAV and 3D
/// textures are never touched.
pub fn drop_top_mip_levels() -> usize {
    static LEVELS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    #[cfg(test)]
    if DROP_TOP_MIP_FORCED.with(std::cell::Cell::get) {
        return 1;
    }
    *LEVELS.get_or_init(|| match std::env::var("BAREMETAL_TEXTURE_DROP_TOP_MIP").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! { static DROP_TOP_MIP_FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// [`drop_top_mip_levels`] at 1 for this thread until the guard goes.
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
fn unmapped_leading_mips(info: &TextureInfo, pools: &PoolTable) -> usize {
    if info.dimension == Dimension::Tex3d {
        #[cfg(target_os = "macos")]
        return volume_mips::leading_mips(info, pools);
        #[cfg(not(target_os = "macos"))]
        return 0;
    }
    count_unmapped_leading_mips(info, pools)
}

fn count_unmapped_leading_mips(info: &TextureInfo, pools: &PoolTable) -> usize {
    let floor = info.dropped_levels();
    let Some(desc) = info.desc() else {
        return floor;
    };
    if info.render_target()
        || desc.format.is_depth()
        || info.flags & UNORDERED_ACCESS != 0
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
        baremetal_platform::mem::next_region,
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
    mut next_region: impl FnMut(usize) -> Option<baremetal_platform::mem::Region>,
) -> bool {
    use baremetal_platform::mem::{Protect, page_size};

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

/// Reads `[at, at + out.len())` of title memory: coalescing mapped spans through [`PoolTable`]
/// first when a pool backs the range (one fault-checked `safe_read` per contiguous mapped span and
/// zero syscalls over unmapped fine-mip holes), else through [`read_texture_bytes_known`].
fn read_bytes(memory: Option<&PoolTable>, at: usize, out: &mut [u8], known_partial: bool) -> bool {
    if let Some(whole) = memory.and_then(|m| {
        m.read_mapped_with(at, out, |span_at, dst| {
            if super::safe_read(span_at as *const u8, dst) {
                true
            } else {
                let _ = read_texture_bytes_known(span_at as *const u8, dst, true);
                false
            }
        })
    }) {
        return whole;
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
/// could not be read at once (`BAREMETAL_TRACE_TEXTURE_SYNC=1` counts those textures).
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
    rows: Option<std::ops::Range<usize>>,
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
                baremetal_formats::texture::Error::Unsupported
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
            levels.push(Level { rows: None, mip: mip as usize - skip, slice: slice as usize, texels, row, slice_pitch });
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
        if let Some(rows) = &l.rows {
            backend.upload_texture_rows(tex, (l.mip, l.slice), rows.clone(), &l.texels, l.row);
        } else {
            backend.upload_texture(tex, l.mip, l.slice, &l.texels, l.row, l.slice_pitch);
        }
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
fn download<B: ResourceBackend>(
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
            let read = |out: &mut [u8]| {
                backend.read_texture(tex, mip as usize, slice as usize, out, row, slice_pitch)
            };
            if !read_checked(&mut linear, read) {
                return Err(format!("the host refused to read mip {mip} slice {slice}"));
            }
            from_host(info.format, &mut linear);
            layout
                .tile(tiled, mip, slice, &linear, row, slice_pitch)
                .map_err(|e| format!("tile mip {mip} slice {slice}: {e:?}"))?;
        }
    }
    Ok(())
}

/// Runs `read` into `out` and says whether it wrote there. `read_texture` gives no error: a
/// transfer the host texture cannot take (its texel size is not the layout's) is logged and
/// skipped, and `out` keeps what it held, which would then be written into title memory as the
/// GPU's result. So `out` is filled with one byte first, and with another if the read left only
/// that byte (a texture can hold it everywhere).
fn read_checked(out: &mut [u8], mut read: impl FnMut(&mut [u8])) -> bool {
    for fill in [0xA5, 0x5A] {
        out.fill(fill);
        read(out);
        if out.iter().any(|&b| b != fill) {
            return true;
        }
    }
    false
}

/// The largest texture copied back. A world run on an M5 Pro copied back 22 textures, none
/// larger than this (the largest a 256x256x16 3D texture of 4 MiB, #151). A larger one is
/// logged once and left alone.
const BACK_LIMIT: usize = 4 << 20;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum BackMode {
    #[default]
    Off,
    Water,
    All,
}

impl BackMode {
    pub(super) fn from_env() -> Self {
        match std::env::var("BAREMETAL_TEXTURE_BACK").as_deref() {
            Ok("1" | "water") => Self::Water,
            Ok("all") => Self::All,
            _ => Self::Off,
        }
    }

    fn includes(self, info: &TextureInfo) -> bool {
        if info.flags & UNORDERED_ACCESS == 0 || info.render_target() {
            return false;
        }
        match self {
            Self::Off => false,
            Self::All => true,
            Self::Water => {
                // The shapes found by the CPU read watch in the Windows fix (victory-fork #999).
                info.dimension == Dimension::Tex2d
                    && info.depth_or_layers == 1
                    && matches!(
                        (info.width, info.height, info.format),
                        (256, 256, 41 | 16) | (64, 64, 16) | (128, 128, 36)
                    )
            }
        }
    }
}

/// The texture and the specific title mapping named when the work went to the GPU.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BackTarget {
    key: usize,
    serial: u64,
    mapped_at: u64,
}

type PendingBack<F> = (Rc<F>, u64, Vec<BackTarget>, Vec<baremetal_core::frame_overlap::Lease>);

/// Textures compute work wrote, to be copied back into title memory once it completes
/// (`BAREMETAL_TEXTURE_BACK=1`). Host textures are the GPU's own, so without this the title's CPU
/// reads what was there before (VIctory-macOS issue #46: boats sink).
///
/// shortcut: copied back before a fence value is shown to the title; a title that instead polls a
/// label the GPU writes into memory may read a frame late.
pub(super) struct Back<B: PresentBackend + super::host::DescriptorBackend> {
    /// A fence of ours per title queue, and the last value queued on it.
    fences: HashMap<usize, (Rc<B::Fence>, u64)>,
    /// Submissions not yet copied back: reached when the fence has the value.
    pending: Vec<PendingBack<B::Fence>>,
    mode: BackMode,
    /// Textures already logged.
    logged: std::collections::HashSet<usize>,
}

impl<B: PresentBackend + super::host::DescriptorBackend> Default for Back<B> {
    fn default() -> Self {
        Back {
            fences: HashMap::new(),
            pending: Vec::new(),
            mode: BackMode::Off,
            logged: Default::default(),
        }
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Back<B> {
    pub(super) fn set_mode(&mut self, host: &NativeHost<B>, mode: BackMode) {
        self.mode = mode;
        host.collect_written(mode != BackMode::Off);
    }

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

    /// The title released queue `key`: its fence goes (work still pending keeps its own).
    pub(super) fn forget_queue(&mut self, key: usize) {
        self.fences.remove(&key);
    }

    /// That work went to the GPU: if it wrote textures, they are copied back once `signal` is
    /// reached.
    pub(super) fn submitted(
        &mut self, host: &NativeHost<B>, textures: &HashMap<usize, Tracked<B>>,
        signal: Option<(Rc<B::Fence>, u64)>,
        leases: Vec<baremetal_core::frame_overlap::Lease>,
    ) {
        let written = host.take_written();
        let Some((fence, value)) = signal else { return };
        let pools = host.memory();
        let targets: Vec<_> = written.into_iter().filter_map(|key| {
            let t = textures.get(&key)?;
            let info = &t.info;
            if !self.mode.includes(info) {
                return None;
            }
            if info.size > BACK_LIMIT {
                if self.logged.insert(key) {
                    let cpu = crate::native::cpu_kind::of(info.memory as u64);
                    tracing::info!(texture = key, layout = ?info.layout.desc, ?cpu, "a GPU-written texture is too large to copy back");
                }
                return None;
            }
            pools.with_linear_mapping(info.memory as u64, info.size as u64, |_, _, mapped_at| {
                BackTarget { key, serial: t.serial, mapped_at }
            })
        }).collect();
        if !targets.is_empty() {
            self.pending.push((fence, value, targets, leases));
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn barrier_ownership() -> bool {
    switch::on(switch::BARRIER_OWNERSHIP)
}

/// `BAREMETAL_LOAD_BEFORE_WRITE` ([`Title::load_before_gpu_writes`]).
#[cfg(target_os = "macos")]
pub(crate) fn load_before_write() -> bool {
    switch::on(switch::LOAD_BEFORE_WRITE)
}

/// `BAREMETAL_WRITTEN_BEFORE_SYNC` ([`switch::WRITTEN_BEFORE_SYNC`]).
#[cfg(target_os = "macos")]
pub(crate) fn written_before_sync() -> bool {
    switch::on(switch::WRITTEN_BEFORE_SYNC)
}

/// `BAREMETAL_UAV_DECLARED_ONLY` ([`switch::UAV_DECLARED_ONLY`]).
pub(crate) fn uav_declared_only() -> bool {
    switch::on(switch::UAV_DECLARED_ONLY)
}

fn trace_watch() -> bool {
    env_set!("BAREMETAL_TRACE_WATCH")
}

#[derive(Default)]
struct WatchTraceStats {
    f26_853x480_watch_dirty: u64,
    f26_853x480_unloaded: u64,
    total_uploads: u64,
    by_kind: HashMap<(u32, u32, u32, bool, bool, &'static str), u64>,
    last_log: Option<std::time::Instant>,
}

static WATCH_TRACE: std::sync::Mutex<Option<WatchTraceStats>> = std::sync::Mutex::new(None);

fn record_watch_upload(key: usize, info: &TextureInfo, uploads: u64, blank: bool, reason: &'static str) {
    let mut guard = WATCH_TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let stats = guard.get_or_insert_with(WatchTraceStats::default);
    stats.total_uploads += 1;
    let rt = info.render_target();
    let uav = info.flags & UNORDERED_ACCESS != 0;
    *stats.by_kind.entry((info.format, info.width, info.height, rt, uav, reason)).or_insert(0) += 1;
    if info.dimension == Dimension::Tex2d && info.format == 26 && info.width == 853 && info.height == 480 {
        if reason == "watch-dirty" {
            stats.f26_853x480_watch_dirty += 1;
            tracing::info!(
                "watch-trace: f26 853x480 watch-dirty key={key:#x} va={:#x} rt={rt} uav={uav} uploads={uploads} blank={blank} count={}",
                info.memory as usize,
                stats.f26_853x480_watch_dirty
            );
        } else {
            stats.f26_853x480_unloaded += 1;
        }
    }
    if stats.last_log.is_none_or(|t| t.elapsed().as_secs() >= 5) {
        log_watch_summary(stats);
    }
}

fn log_watch_summary(stats: &mut WatchTraceStats) {
    stats.last_log = Some(std::time::Instant::now());
    let mut top: Vec<_> = stats.by_kind.iter().map(|(&k, &v)| (k, v)).collect();
    top.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    let kinds: Vec<String> = top
        .iter()
        .take(16)
        .map(|&((fmt, w, h, rt, uav, reason), count)| format!("f{fmt}:{w}x{h}:rt={rt}:uav={uav}:{reason}={count}"))
        .collect();
    tracing::info!(
        "watch-trace: summary f26_853x480_watch_dirty={} f26_853x480_unloaded={} total_uploads={} top_kinds={kinds:?}",
        stats.f26_853x480_watch_dirty,
        stats.f26_853x480_unloaded,
        stats.total_uploads
    );
}

#[cfg(target_os = "macos")]
pub(crate) fn maybe_log_watch_trace(force: bool) {
    if !trace_watch() {
        return;
    }
    let mut guard = WATCH_TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(stats) = guard.as_mut() else { return };
    if force || stats.last_log.is_none_or(|t| t.elapsed().as_secs() >= 5) {
        log_watch_summary(stats);
    }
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
    #[cfg(target_os = "macos")]
    event_covered: HashSet<usize>,
    /// The hash of each texture's memory as last read whole, by the scanner or by a submission.
    /// What a submission read, the host texture holds: the scanner does not report it again (it
    /// used to report every new texture and every write a probe had caught already, and each
    /// report is the whole texture read once more).
    seen: HashMap<usize, crate::native::content_hash::Hash>,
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
        #[cfg(target_os = "macos")]
        self.event_covered.remove(&key);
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

/// `BAREMETAL_TRACE_XMEM_PROTECT=1`: the textures the scanner watches and their bytes, by the
/// protection the title gave the range each starts in (#23, `cpu_kind`). Render targets apart:
/// the scanner reads them too, though the GPU writes them.
fn trace_watched_protection(watched: &Watched) {
    let (targets, others): (Vec<_>, Vec<_>) =
        watch_in(watched, |w| w.entries.values().map(|&(at, size, target, _)| (target, (at as u64, size as u64))).collect::<Vec<_>>())
            .into_iter()
            .partition(|(target, _)| *target);
    let text = |items: Vec<(bool, (u64, u64))>| {
        let split = crate::native::cpu_kind::split(items.into_iter().map(|(_, i)| i));
        crate::native::cpu_kind::rows(&split.iter().map(|(s, n, b)| (s.map_or("none".to_string(), |s| s.to_string()), *n, *b)).collect::<Vec<_>>())
    };
    tracing::info!(textures = %text(others), targets = %text(targets), "texture scanner memory by protection");
}

/// What one scanner round did, render targets apart from other textures (for the trace, #109):
/// entries hashed, bytes read and entries marked changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RoundCount {
    targets: [u64; 3],
    textures: [u64; 3],
}

impl RoundCount {
    fn add(&mut self, o: RoundCount) {
        for i in 0..3 {
            self.targets[i] += o.targets[i];
            self.textures[i] += o.textures[i];
        }
    }
}

/// `BAREMETAL_SCAN_TARGETS=1`: the scanner reads render targets too, as it did before. Off by
/// default: in a run to the world (#109, #222) it read 21,660 MiB of targets over 265 rounds and
/// found no change in any of them (the GPU writes targets; the host knows those writes), while
/// targets were two thirds of what it read.
fn scan_targets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_SCAN_TARGETS").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// One round of the scanner: hashes the memory of each texture `watched` lists, without holding
/// it, and marks those that changed since they were last read whole. Render targets only with
/// `targets` ([`scan_targets`]).
fn scan_round(watched: &Watched, buf: &mut [u8], targets: bool) -> RoundCount {
    let mut count = RoundCount::default();
    let list: Vec<(usize, (usize, usize, bool, u64))> = watch_in(watched, |w| {
        let Watch { entries, pools, seen, partial, epoch, .. } = w;
        pools.retain(|k, _| entries.contains_key(k));
        seen.retain(|k, _| entries.contains_key(k));
        partial.retain(|k| entries.contains_key(k));
        epoch.retain(|k, _| entries.contains_key(k));
        entries.iter().map(|(&k, &v)| (k, v)).collect()
    });
    #[cfg(target_os = "macos")]
    let audit_round = SCAN_ROUND[1].load(std::sync::atomic::Ordering::Relaxed) % 6;
    for &(key, entry) in &list {
        let (at, size, target, _) = entry;
        if target && !targets {
            continue;
        }
        // What it is compared with; `None` (skipped) if it was released since the list.
        let known = |w: &Watch| {
            #[cfg(target_os = "macos")]
            if w.event_covered.contains(&key)
                && entry.3 % 6 != audit_round
            {
                return None;
            }
            (w.entries.get(&key) == Some(&entry))
                .then(|| (w.seen.get(&key).copied(), w.epoch.get(&key).copied().unwrap_or(0)))
        };
        let Some((state @ (before, _), was_partial, pool)) = watch_in(watched, |w| {
            known(w).map(|s| (s, w.partial.contains(&key), w.pools.get(&key).cloned()))
        }) else {
            continue;
        };
        let mut h = crate::native::content_hash::Hasher::new();
        let mut unreadable = false;
        for off in (0..size).step_by(buf.len()) {
            let n = buf.len().min(size - off);
            unreadable |= !read_bytes(pool.as_deref(), at + off, &mut buf[..n], was_partial);
            h.update(&buf[..n]);
            scan_pace(n);
        }
        let h = h.finalize();
        let kind = if target { &mut count.targets } else { &mut count.textures };
        kind[0] += 1;
        kind[1] += size as u64;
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
                kind[2] += 1;
            }
        });
    }
    count
}

/// The scanner's rate in MiB a second from `BAREMETAL_TEXTURE_SCAN_MBPS`: 300 when unset or
/// empty, none (as fast as it can) for 0 or a value that is not a number.
fn scan_rate(var: Option<&str>) -> Option<u64> {
    match var {
        None | Some("") => Some(300),
        Some(v) => v.trim().parse::<u64>().ok().filter(|&n| n > 0),
    }
}

#[cfg(test)]
#[test]
fn the_scan_rate_defaults_to_300_and_0_means_no_limit() {
    assert_eq!(scan_rate(None), Some(300));
    assert_eq!(scan_rate(Some("")), Some(300));
    assert_eq!(scan_rate(Some("0")), None);
    assert_eq!(scan_rate(Some("120")), Some(120));
    assert_eq!(scan_rate(Some("fast")), None);
}

/// `BAREMETAL_TEXTURE_SCAN_MBPS=<n>`: the scanner reads at most `n` MiB of title memory a second
/// (300 when unset or empty; 0: as fast as it can, as before; tests keep no limit). Measured on an
/// M5 Max (Series S, lit world, 3 alternating runs each): 442 -> 365 ms a settled world frame,
/// `sync_prepare` ~120 -> ~28 ms. The scanner touches every watched texture's
/// memory each round; on a Mac near its memory limit that keeps pulling the title's cold texture
/// pages back out of the compressor. With a limit, a write to a texture that is neither hot nor
/// blank is seen later (a round takes the watched bytes divided by the rate).
fn scan_pace(bytes: usize) {
    static RATE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(rate) = *RATE.get_or_init(|| {
        // Tests keep no limit (they time the scanner); the game gets the default.
        if cfg!(test) { None } else { scan_rate(std::env::var("BAREMETAL_TEXTURE_SCAN_MBPS").ok().as_deref()) }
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
        let _ = std::thread::Builder::new().name("baremetal texture scan".into()).spawn(|| {
            let mut buf = vec![0u8; 1 << 20];
            let mut traced = std::time::Instant::now();
            let (mut counted, mut rounds) = (RoundCount::default(), 0u64);
            loop {
                let started = std::time::Instant::now();
                if crate::native::cpu_kind::trace_on() && traced.elapsed().as_secs() >= 10 {
                    traced = started;
                    trace_watched_protection(&WATCH);
                    let [t, tb, td] = counted.targets;
                    let [x, xb, xd] = counted.textures;
                    tracing::info!(
                        rounds,
                        targets_read = t,
                        targets_mib = tb >> 20,
                        targets_changed = td,
                        textures_read = x,
                        textures_mib = xb >> 20,
                        textures_changed = xd,
                        "texture scanner marks since the last line"
                    );
                    (counted, rounds) = (RoundCount::default(), 0);
                }
                counted.add(scan_round(&WATCH, &mut buf, scan_targets()));
                rounds += 1;
                SCAN_ROUND[0].store(started.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
                SCAN_ROUND[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
    });
}

/// A texture the host keeps for a title texture.
pub struct Tracked<B: ResourceBackend> {
    #[cfg(target_os = "macos")]
    write_watch: write_watch::TextureState,
    pub texture: Rc<B::Texture>,
    info: TextureInfo,
    /// Which texture this is: its key (an object's address, a placement) names another one later.
    serial: u64,
    /// The hash of the memory last uploaded; `None` for targets and before the first upload.
    last: Option<crate::native::content_hash::Hash>,
    /// Uploads of its memory so far.
    pub uploads: u64,
    /// Bitmask of mip levels (`mip < 32`) uploaded with non-zero texels (or `u32::MAX` for targets
    /// and UAV textures that GPU passes may write, and for a sampled texture handed back to the
    /// CPU after the GPU wrote it: [`Title::follow_memory`], [`Title::cpu_wrote_texture`]). Clear
    /// bits sit at zero in the fresh host texture, so all-zero fine mips of streamed textures skip
    /// detile and `upload_texture`.
    uploaded_mips: u32,
    /// Submission serial (`Title::sync_serial`) through which its memory is probed at submission
    /// rather than left to the scanner (0: cold; `u64::MAX`: until its first write,
    /// [`awaits_first_write`]), and the hash of its samples when it was last
    /// read whole (a probe that reads others reports a write).
    hot_until: u64,
    probe: Option<crate::native::content_hash::Hash>,
    /// Whether its last write showed in the sampled probe (a movie's planes, a streamed texture:
    /// written whole): then it is read whole only every `WHOLE_EVERY` probes (backing off across
    /// consecutive unchanged whole checks), and probes skipped since. Set at each upload
    /// (`sync_apply`), and returned to periodic checks once a follow-up whole read finds no write.
    sampled_sees_writes: bool,
    /// Uploads after the first whose write the probe's samples missed: a few new texels in place,
    /// as a glyph cache gets them (#229). From [`GLYPH_CACHE_REWRITES`] on, it never goes cold
    /// ([`Tracked::stay_hot`]).
    partial_rewrites: u8,
    unchanged_whole: u8,
    /// Row pitch of a target made over its title memory (`in_title.rs`): no copy, not watched.
    in_title: Option<usize>,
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
    /// Marked GPU-owned by an enhanced barrier (`UNDEFINED` or `DISCARD`): never uploaded from
    /// title memory (including `unloaded` on `rt=false` with `uploads == 0`) unless CPU writes it.
    barrier_owned: bool,
    /// The submission ([`Budget::serial`]) it was last named or shown at: the texture budget gives
    /// up the least recently used first.
    pub(super) used: u64,
    /// Leading title mip levels omitted from [`Self::texture`].
    pub(super) dropped: usize,
    /// Approximate host Metal allocation size in bytes (accounts for dropped/trimmed mips).
    pub(super) host_bytes: u64,
    /// Contiguous physical `(pool_id, pool_offset)` start if the texture lies in one pool chunk.
    pool_origin: Option<(usize, u64)>,
    /// Last `gpu_epoch` at which this texture was named by a submission or `keep_heap_draw_sources`.
    pub(super) last_named_epoch: u64,
}

impl<B: ResourceBackend> Tracked<B> {
    /// Whether this texture is a glyph cache (#229): a single-mip 2D non-target non-UAV texture of
    /// at most `PROBE_WHOLE` bytes not kept from memory, and either rewritten in place
    /// (`partial_rewrites >= GLYPH_CACHE_REWRITES`) or an uploaded `A8_UNORM` atlas
    /// ([`TextureInfo::is_alpha_atlas`]). Tracked in `Title::glyph_keys` and probed whole at most
    /// once per frame outside `hot_keys`'s round-robin budget so new glyphs reach the host within a
    /// frame without hashing 4 MiB on every submission of a multi-submission world frame.
    fn is_glyph_cache(&self) -> bool {
        self.uploads > 0
            && self.info.dimension == Dimension::Tex2d
            && self.info.depth_or_layers == 1
            && self.info.layout.mips.len() <= 1
            && self.info.size <= PROBE_WHOLE
            && !self.info.render_target()
            && self.info.flags & UNORDERED_ACCESS == 0
            && !self.kept_from_memory()
            && (self.partial_rewrites >= GLYPH_CACHE_REWRITES
                || (!self.blank && self.info.is_alpha_atlas()))
    }

    /// Whether a blank texture is a single-mip `A8_UNORM` atlas waiting for its first glyph (#229:
    /// a first glyph packed near the top misses `probe_nonzero`'s middle sample).
    fn is_blank_glyph_cache(&self) -> bool {
        self.blank && !self.kept_from_memory() && self.info.is_alpha_atlas()
    }

    /// At the end of its hot window: whether it stays hot ([`Self::is_glyph_cache`]), renewed to
    /// `serial + HOT`.
    fn stay_hot(&mut self, serial: u64) -> bool {
        let keep = self.is_glyph_cache();
        if keep {
            self.hot_until = serial.wrapping_add(u64::from(HOT)).max(1);
        }
        keep
    }

    /// Whether the host texture is no longer filled from title memory: the GPU wrote it
    /// ([`Title::gpu_written`]) or an enhanced barrier took ownership (`barrier_owned`).
    /// Otherwise one never uploaded and not a render target takes its first upload.
    fn kept_from_memory(&self) -> bool {
        self.barrier_owned || (self.gpu_written && (self.uploads > 0 || self.info.render_target()))
    }
}

/// Whether a texture (not a render target) whose first upload was not blank is probed until its
/// first write, as a blank one is. A movie's planes can be made over old bytes (memory the title
/// uses again), long before the movie decodes into them; left to the scanner, the host shows those
/// bytes until its round gets there (seconds, with `BAREMETAL_TEXTURE_SCAN_MBPS`).
///
/// Guess: one mip of one or two bytes a texel (so no blocks) that shaders do not write tells
/// planes from what a world streams, which is too much to probe. shortcuts: one that is never
/// written is probed for as long as it lives (docs/native-host-2.md, "Movie planes made over old
/// bytes", has the runs and what it cost); and over 2 KiB a probe reads only samples (whole reads
/// start at the second upload), so a small first write that misses them, as a glyph cache's can,
/// still waits for the scanner.
fn awaits_first_write(info: &TextureInfo) -> bool {
    let desc = &info.layout.desc;
    desc.mips == 1 && desc.element_bytes <= 2 && info.flags & UNORDERED_ACCESS == 0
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
/// Partial rewrites (`Tracked::partial_rewrites`) from which a single-mip 2D texture of at most
/// `PROBE_WHOLE` bytes stays hot for good: a glyph cache. Its next glyphs can come minutes later
/// (a control-hint box four minutes into the world, #229), after `HOT` had sent it to the scanner,
/// whose round takes many seconds in the world.
///
/// Guess: two partial rewrites tell a glyph cache from a streamed texture, which has a mip chain
/// or is written whole after its blank upload (its samples see that write).
pub(super) const GLYPH_CACHE_REWRITES: u8 = 2;
/// Minimum byte size for a single-mip `A8_UNORM` texture to count as an alpha glyph atlas by
/// shape (`512x512` = 256 KiB, a guess): smaller single-mip `A8_UNORM` textures are static UI
/// masks (#229).
const MIN_ALPHA_ATLAS: usize = 256 << 10;
/// Maximum glyph caches and total bytes probed whole ahead of the round-robin cursor in one
/// submission (#229, a guess: up to four 4 MiB atlases or sixteen smaller ones).
const MAX_GLYPH_PROBES: usize = 16;
const GLYPH_PROBE_BUDGET: usize = 16 << 20;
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

/// The mip levels of `info` whose title pages are all unmapped, per the mapped-length query
/// `mapped_len(at, len)`: their count and their bytes (`span × slices`; title-level bytes stand
/// in for the host texture's, same texel count). Slice 0's range stands in for every slice's.
/// Mip-streamed textures are placed whole but their fine levels map as they stream in, while
/// the host texture is made with the whole chain (#458).
fn unmapped_level_bytes(info: &TextureInfo, mapped_len: impl Fn(usize, usize) -> usize) -> (u64, u64) {
    let layout = &info.layout;
    let slices = u64::from(layout.slices.max(1));
    let mut levels = 0u64;
    let mut bytes = 0u64;
    for mip in &layout.mips {
        let span = mip.pitch as u64 * mip.rows as u64 * u64::from(mip.depth_pitch.max(1));
        let at = info.memory as usize + mip.offset as usize;
        let len = span.min(info.size as u64) as usize;
        if len > 0 && mapped_len(at, len) == 0 {
            levels += 1;
            bytes += span * slices;
        }
    }
    (levels, bytes)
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
) -> crate::native::content_hash::Hash {
    let mut hasher = crate::native::content_hash::Hasher::new();
    probe_read(memory, at, size, layout, whole, known_partial, scratch, |b| {
        hasher.update(b);
    });
    hasher.finalize()
}

/// Whether `PROBE_SAMPLE` bytes in the middle (or in the coarsest mips of a mipmapped texture
/// whose fine mips are still unmapped) of the `size` bytes at `at` are not all zero: a blank
/// texture's probe (a few hundred blank textures are probed every submission).
///
/// shortcut: a first write that misses both the middle and the coarse mip samples of a blank
/// texture outside [`TextureInfo::is_alpha_atlas`] (which [`probe_nonzero_whole`] checks once per
/// frame) waits for the scanner; textures written whole or streamed coarse-first are seen at once.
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

/// Whether any byte of the `size` bytes at `at` is non-zero (#229, path 3: a blank glyph atlas's
/// first glyph packed near the top misses `probe_nonzero`'s middle sample).
fn probe_nonzero_whole(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    known_partial: bool,
    scratch: &mut Vec<u8>,
) -> bool {
    const CHUNK: usize = 1 << 20;
    let cap = size.min(CHUNK);
    if scratch.len() < cap {
        scratch.resize(cap, 0);
    }
    for off in (0..size).step_by(CHUNK) {
        let n = CHUNK.min(size - off);
        read_bytes(memory, at + off, &mut scratch[..n], known_partial);
        if !is_all_zero(&scratch[..n]) {
            return true;
        }
    }
    false
}

/// For the trace: hot textures a probe read whole, and their bytes.
static WHOLE_PROBES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// For the trace: placements that took the place of another at their address, and those of them
/// that had been at that address before.
static REPLACED: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Retains live glyph/blank-glyph caches in `glyph_keys` (`O(glyph_keys.len())`, typically 1-2
/// entries) while keeping `glyph_cursor` aligned to the same next unvisited entry.
fn retain_glyph_keys<B: ResourceBackend>(
    textures: &mut Textures<B>,
    glyph_keys: &mut Vec<usize>,
    glyph_cursor: &mut usize,
    sync_serial: u64,
) {
    let clamp = (*glyph_cursor).min(glyph_keys.len());
    let mut kept_before = 0usize;
    let mut i = 0usize;
    glyph_keys.retain(|key| {
        let keep = textures.get_mut(key).is_some_and(|t| {
            if t.kept_from_memory() {
                return false;
            }
            if t.is_blank_glyph_cache() {
                return true;
            }
            if t.hot_until != 0 && t.hot_until < sync_serial && !t.stay_hot(sync_serial) {
                t.hot_until = 0;
            }
            t.hot_until != 0 && t.is_glyph_cache()
        });
        if keep && i < clamp {
            kept_before += 1;
        }
        i += 1;
        keep
    });
    *glyph_cursor = if glyph_keys.is_empty() { 0 } else { kept_before % glyph_keys.len() };
}

/// Removes `removed` keys from `keys` while keeping `cursor` pointing at the same next entry.
fn remove_from_round(keys: &mut Vec<usize>, cursor: &mut usize, removed: &[usize]) {
    if removed.is_empty() || keys.is_empty() {
        return;
    }
    *cursor = keys[..(*cursor).min(keys.len())].iter().filter(|k| !removed.contains(k)).count();
    keys.retain(|k| !removed.contains(k));
    if keys.is_empty() {
        *cursor = 0;
    } else {
        *cursor %= keys.len();
    }
}

/// Probes `glyph_keys` whole round-robin from `glyph_cursor`, bounded by `MAX_GLYPH_PROBES` and
/// `GLYPH_PROBE_BUDGET` (#229). Returns `(hot_elapsed, blank_elapsed, visited_keys)` so the locked
/// reference path accounts for glyph-probe time without deducting it from `hot_keys` or
/// `blank_keys`'s `PROBE_BUDGET`.
#[allow(clippy::too_many_arguments)]
fn probe_glyph_round<B: ResourceBackend>(
    memory: &PoolTable,
    textures: &mut Textures<B>,
    glyph_keys: &mut Vec<usize>,
    glyph_cursor: &mut usize,
    blank_keys: &mut Vec<usize>,
    blank_cursor: &mut usize,
    sync_serial: u64,
    scratch: &mut Vec<u8>,
    dirty: &mut std::collections::HashSet<usize>,
) -> ([std::time::Duration; 2], [usize; MAX_GLYPH_PROBES], usize) {
    retain_glyph_keys(textures, glyph_keys, glyph_cursor, sync_serial);
    let mut visited = [0usize; MAX_GLYPH_PROBES];
    if glyph_keys.is_empty() {
        return ([std::time::Duration::ZERO; 2], visited, 0);
    }
    let len = glyph_keys.len();
    let start = *glyph_cursor % len;
    let mut count = 0usize;
    let mut bytes = 0usize;
    let mut elapsed = [std::time::Duration::ZERO; 2];
    let mut blank_written = Vec::new();
    let (mut whole, mut spare) = (0usize, 0usize);
    let mut next_idx = start;
    for step in 0..len {
        if count >= MAX_GLYPH_PROBES || bytes >= GLYPH_PROBE_BUDGET {
            break;
        }
        let idx = (start + step) % len;
        let key = glyph_keys[idx];
        let Some(t) = textures.get_mut(&key) else { continue };
        if count > 0 && bytes + t.info.size > GLYPH_PROBE_BUDGET {
            break;
        }
        visited[count] = key;
        count += 1;
        bytes += t.info.size;
        next_idx = (idx + 1) % len;
        let at = t.info.memory as usize;
        let t0 = std::time::Instant::now();
        if t.blank {
            let written = probe_nonzero_whole(Some(memory), at, t.info.size, t.partial, scratch);
            elapsed[1] += t0.elapsed();
            if apply_probe(t, key, None, ProbeSample::Blank(written), dirty, &mut whole, &mut spare) {
                blank_written.push(key);
            }
        } else {
            WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE_PROBES[1].fetch_add(t.info.size as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = probe_hash(Some(memory), at, t.info.size, Some(&t.info.layout), true, t.partial, scratch);
            elapsed[0] += t0.elapsed();
            apply_probe(t, key, Some(sync_serial), ProbeSample::Whole(hash), dirty, &mut whole, &mut spare);
        }
    }
    *glyph_cursor = next_idx;
    remove_from_round(blank_keys, blank_cursor, &blank_written);
    (elapsed, visited, count)
}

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
    skip_keys: &[usize],
    scratch: &mut Vec<u8>,
    dirty: &mut std::collections::HashSet<usize>,
) {
    if keys.is_empty() {
        *cursor = 0;
        return;
    }
    // Bytes of the textures to be read whole, and of those among them read so only now and then.
    let mut whole = 0;
    let mut spare = 0;
    let mut probed = 0;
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
        if skip_keys.contains(&key) {
            idx += 1;
            continue;
        }
        let Some(t) = textures.get_mut(&key) else {
            remove(keys, idx, &mut start, wrapped);
            continue;
        };
        if let Some(sync_serial) = hot_serial {
            if t.hot_until == 0 || (t.hot_until < sync_serial && !t.stay_hot(sync_serial)) {
                t.hot_until = 0;
                remove(keys, idx, &mut start, wrapped);
                continue;
            }
        } else if !t.blank {
            remove(keys, idx, &mut start, wrapped);
            continue;
        }
        probed += 1;
        let at = t.info.memory as usize;
        let sample = if hot_serial.is_some() {
            ProbeSample::Hot(probe_hash(Some(memory), at, t.info.size, Some(&t.info.layout), false, t.partial, scratch))
        } else { ProbeSample::Blank(probe_nonzero(at, t.info.size, &t.info.layout, scratch)) };
        let leave = apply_probe(t, key, hot_serial, sample, dirty, &mut whole, &mut spare);
        if leave {
            remove(keys, idx, &mut start, wrapped);
        } else {
            idx += 1;
        }
    }
    *cursor = idx;
}

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
enum ProbeSample {
    Hot(crate::native::content_hash::Hash),
    Whole(crate::native::content_hash::Hash),
    Blank(bool),
}

// Shared by the locked reference path and off-lock snapshots: scheduling/backoff is unchanged.
fn apply_probe<B: ResourceBackend>(
    t: &mut Tracked<B>, key: usize, hot_serial: Option<u64>, sample: ProbeSample,
    dirty: &mut std::collections::HashSet<usize>, whole: &mut usize, spare: &mut usize,
) -> bool {
    if let Some(sync_serial) = hot_serial {
        if let ProbeSample::Whole(hash) = sample {
            if t.last != Some(hash) {
                t.skipped = 0;
                dirty.insert(key);
            } else if t.hot_until <= sync_serial && !t.stay_hot(sync_serial) {
                t.hot_until = 0;
            }
            return t.hot_until == 0;
        }
        let ProbeSample::Hot(sampled) = sample else { return false };
        // Its samples at the last upload (`sync_apply` moves them on).
        let before = t.probe;
        let changed = before != Some(sampled);
        if !changed && !t.is_glyph_cache() && t.uploads >= 2 && t.info.size <= PROBE_WHOLE {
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
                dirty.insert(key);
                *whole += t.info.size;
                WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                WHOLE_PROBES[1].fetch_add(t.info.size as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if changed {
            t.skipped = 0;
            dirty.insert(key);
        } else if t.hot_until <= sync_serial && !t.stay_hot(sync_serial) {
            t.hot_until = 0;
        }
        t.hot_until == 0
    } else {
        let ProbeSample::Blank(written) = sample else { return false };
        if written {
            dirty.insert(key);
            t.blank = false;
        }
        written
    }
}

/// The key of a texture a view names by address and description (no resource object): a number no
/// object address has (the top bit is set).
pub fn placed_key(address: u64, description: &[u32; 14]) -> usize {
    let mut h = blake3::Hasher::new();
    h.update(&address.to_le_bytes());
    for (i, w) in description.iter().enumerate() {
        // Words 1 and 13 are padding (stack bytes in the title's records).
        h.update(&(if i == 1 || i == 13 { 0 } else { *w }).to_le_bytes());
    }
    let b = h.finalize();
    (u64::from_le_bytes(b.as_bytes()[..8].try_into().expect("8 bytes")) | 1 << 63) as usize
}

/// Whether `key` is a placed view's ([`placed_key`]) and not a resource object's address.
fn is_placed_key(key: usize) -> bool {
    key >> 63 != 0
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// Turns the broad texture readback diagnostic on or off.
    pub fn set_texture_back(&mut self, on: bool) {
        self.back.set_mode(&self.host, if on { BackMode::All } else { BackMode::Off });
    }

    /// Copies back what completed submissions wrote.
    pub(super) fn copy_back(&mut self) {
        let mut done = Vec::new();
        let mut leases = Vec::new();
        let backend = &self.host.backend;
        self.back.pending.retain(|(fence, value, keys, frames)| {
            let reached = backend.completed(fence) >= *value;
            if reached {
                done.extend(keys.iter().copied());
                leases.extend_from_slice(frames);
            }
            !reached
        });
        if done.is_empty() {
            return;
        }
        done.sort_unstable();
        done.dedup();
        let start = std::time::Instant::now();
        for target in done {
            self.write_back(target);
        }
        self.stats.copy_back_time += start.elapsed();
        drop(leases);
    }

    /// Retiles a completed GPU write into the title mapping that was named at submission.
    fn write_back(&mut self, target: BackTarget) {
        let key = target.key;
        let pools = self.host.memory();
        let Some(t) = self.textures.get_mut(&key).filter(|t| t.serial == target.serial) else {
            return;
        };
        let info = &t.info;
        let address = info.memory as u64;
        let placed_pool = self.placed.get(&address).filter(|&&(k, _)| k == key).map(|&(_, pool)| pool);
        let current = |pool, mapped_at| {
            mapped_at == target.mapped_at && placed_pool.is_none_or(|id| id == pool)
        };
        let described = (info.format, info.width, info.height, info.depth_or_layers, info.size);
        if pools.with_linear_mapping(address, info.size as u64, |pool, _, version| {
            current(pool.id, version)
        }) != Some(true) {
            return;
        }
        self.stats.copy_back_checks += 1;
        let mut tiled = vec![0u8; info.size];
        // Preserve title writes and refuse a partial snapshot (which would fill holes with zero).
        if read_into(Some(&pools), info.memory as usize, &mut tiled, t.partial)
            || t.last != Some(crate::native::content_hash::hash(&tiled))
        {
            return;
        }
        if let Err(error) = download(&self.host.backend, &t.texture, info, &mut tiled) {
            if self.back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, layout = ?info.layout.desc, %error, "a GPU-written texture was not copied back");
            }
            return;
        }
        let hash = crate::native::content_hash::hash(&tiled);
        if t.last == Some(hash) {
            return;
        }
        // With BAREMETAL_TRACE_FREED=1, a copy-back into a range the title's allocator freed is
        // logged and skipped (#339): writing over a freed block corrupts whatever holds it now.
        if crate::native::freed::overlaps(address, info.size as u64) {
            crate::native::freed::check(address, info.size as u64, "texture copy-back");
            if self.back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, "a GPU-written texture's copy-back was skipped: its title memory is in a freed range (#339)");
            }
            return;
        }
        let written = pools.with_linear_mapping(address, info.size as u64, |pool, at, version| {
            if !current(pool.id, version) {
                return false;
            }
            // SAFETY: the pool table holds the destination mapping stable for this copy.
            unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at.cast_mut(), tiled.len()) };
            true
        });
        if written != Some(true) {
            return;
        }
        // What the host texture holds, so the scanner's sighting of this write uploads nothing.
        t.last = Some(hash);
        self.stats.copied_back += 1;
        self.stats.copied_back_bytes += tiled.len() as u64;
        let cpu = crate::native::cpu_kind::of(address);
        if cpu == Some(crate::native::cpu_kind::Kind::Cached) {
            self.stats.copied_back_cached_bytes += tiled.len() as u64;
        }
        if self.back.logged.insert(key) {
            tracing::info!(texture = key, ?described, layout = ?info.layout.desc, ?cpu, "a GPU-written texture is copied back into title memory");
        }
    }

    /// A title texture exists. Its host texture is made when a view, a render target or a clear
    /// first names it (most of a title's textures are never used), and filled from title memory
    /// when work next goes to the GPU.
    pub fn texture_created(&mut self, key: usize, info: TextureInfo) {
        self.barrier_owned.remove(&key);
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
        let pools = self.host.memory();
        // A texture a GPU copy named at its top level keeps every level ([`Self::full_levels`]).
        let dropped = if self.full.contains(&key)
            || (info.dimension == Dimension::Tex3d && self.barrier_owned.contains(&key))
        {
            0
        } else {
            unmapped_leading_mips(&info, &pools)
        };
        let Some(desc) = info.host_desc_without(dropped) else {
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
        let pool_origin = info.pool_origin(&pools);
        let owned = switch::on(switch::BARRIER_OWNERSHIP) && self.barrier_owned.contains(&key);
        if !owned
            && let Some(owner) = self.identical_copy(&info, pool_origin)
        {
            let tex = self.textures[&owner].texture.clone();
            self.host.register_texture(key, &tex);
            self.host.register_depth(key, &tex, &desc);
            if desc.render_target && !desc.format.is_depth() {
                self.host.register_attachable(key);
            }
            // The owner's texture, with the levels it has (all of them once a copy named its top).
            let dropped = self.host.dropped_count(owner);
            self.host.set_dropped_levels(key, dropped, info.layout.mips.len().max(1) - dropped);
            self.copies_of.insert(key, (owner, info));
            SHARED_TRACE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if switch::on(switch::REMIRROR) {
                self.host.remirror_shown(key);
            }
            return true;
        }
        let over = if switch::on(switch::TARGETS_IN_TITLE) && !owned {
            self.over_title_memory(&info, &desc, dropped)
        } else {
            None
        };
        let in_title = over.as_ref().map(|(_, pitch)| *pitch);
        let tex = match over {
            Some((t, _)) => t,
            None => match self.host.texture(&desc) {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(error = %e, ?desc, "no host texture");
                    return false;
                }
            },
        };
        let host_bytes = match (in_title, self.host.backend.texture_bytes(&tex)) {
            (Some(_), _) => 0,
            (None, 0) => host_texture_bytes(&desc),
            (None, b) => b,
        };
        self.at_memory.entry(info.memory as usize).or_default().push(key);
        if let Some(origin) = pool_origin {
            self.at_pool.entry(origin).or_default().push(key);
        }
        if dropped > info.dropped_levels() {
            self.trimmed.insert(key);
        }
        self.host.register_texture(key, &tex);
        if desc.format.is_depth() {
            self.host.register_depth(key, &tex, &desc);
        } else if desc.render_target {
            self.host.register_attachable(key);
        }
        self.host.set_dropped_levels(key, dropped, desc.mips);
        self.budget.live += host_bytes;
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Depth-stencil textures are GPU-written depth targets whose CPU tile layout (e.g.
        // 4-byte or 2-byte plane 0) does not match Metal's combined depth-stencil texel layout,
        // so watching or uploading CPU memory cannot produce valid replaceRegion transfers.
        if !desc.format.is_depth() && !owned {
            start_scanner();
            if info.render_target() {
                // Render targets are not read at first submission (`unloaded`), so the scanner
                // takes their baseline directly; what the title (CPU, DMA) writes into their
                // memory afterwards is uploaded when it changes.
                // One made over its title memory is that memory: nothing to upload from it.
                if in_title.is_none() {
                    let pools = self.host.memory();
                    watch(|w| {
                        w.entries.insert(key, (info.memory as usize, info.size, true, serial));
                        w.pools.insert(key, pools);
                    });
                }
                // Debugging (BAREMETAL_MAGENTA=1): render targets start magenta, so a frame that
                // stays so was never drawn into, and a black one was drawn black.
                if env_set!("BAREMETAL_MAGENTA") {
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
        let partial = dropped > info.dropped_levels();
        self.textures.insert(
            key,
            Tracked {
                #[cfg(target_os = "macos")]
                write_watch: Default::default(),
                texture: tex,
                info,
                serial,
                last: None,
                uploads: 0,
                uploaded_mips,
                hot_until: 0,
                probe: None,
                sampled_sees_writes: false,
                partial_rewrites: 0,
                unchanged_whole: 0,
                in_title,
                skipped: 0,
                partial,
                blank: false,
                #[cfg(target_os = "macos")]
                target_views: Vec::new(),
                gpu_written: owned,
                barrier_owned: owned,
                used: self.budget.serial,
                dropped,
                host_bytes,
                pool_origin,
                last_named_epoch: 0,
            },
        );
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
    /// With `BAREMETAL_PLACED_SHARE` a GPU-written copy is shared too: it is that memory's
    /// texture on the console, and a view of it made after a GPU copy went into it (a
    /// compressor's result) must show the result, which title memory never gets here.
    fn identical_copy(&self, info: &TextureInfo, pool_origin: Option<(usize, u64)>) -> Option<usize> {
        let desc = info.desc()?;
        if info.render_target() || desc.format.is_depth() {
            return None;
        }
        let matches = |k: &usize| -> bool {
            let Some(texture) = self.textures.get(k) else {
                return false;
            };
            let o = &texture.info;
            (!texture.gpu_written || switch::on(switch::SHARE))
                && !o.render_target()
                && o.size == info.size
                && o.layout == info.layout
                && o.dimension == info.dimension
                && (o.width, o.height, o.depth_or_layers) == (info.width, info.height, info.depth_or_layers)
                && o.flags & UNORDERED_ACCESS == info.flags & UNORDERED_ACCESS
                && (o.format == 115) == (info.format == 115)
                && o.desc().is_some_and(|d| d.format == desc.format)
        };
        if let Some(found) = self
            .at_memory
            .get(&(info.memory as usize))
            .and_then(|keys| keys.iter().copied().find(matches))
        {
            return Some(found);
        }
        pool_origin
            .and_then(|o| self.at_pool.get(&o))
            .and_then(|keys| keys.iter().copied().find(matches))
    }

    /// The key whose copy title texture `key` uses: its own, or the identical copy it shares.
    pub(super) fn owner_of(&self, key: usize) -> usize {
        self.copies_of.get(&key).map_or(key, |&(owner, _)| owner)
    }

    /// The format of the host texture of title texture `key`.
    pub fn format_of(&self, key: usize) -> Option<Format> {
        let key = self.owner_of(key);
        self.textures.get(&key).and_then(|t| t.info.desc()).map(|d| d.format)
    }

    /// The description the host keeps of title texture `key` (a placed one too, which no resource
    /// object describes).
    #[cfg(target_os = "macos")]
    pub(super) fn info_of(&self, key: usize) -> Option<&TextureInfo> {
        self.textures.get(&key).map(|t| &t.info)
    }

    /// The title's description of realized texture `key`, also of a shared placed copy: all its
    /// levels, level 0 at the title's size. The host texture may lack top levels;
    /// `NativeHost::top_level` gives its level 0.
    #[cfg(target_os = "macos")]
    pub(crate) fn title_desc(&self, key: usize) -> Option<TextureDesc> {
        let key = self.sharing_object(key).unwrap_or(key);
        self.copies_of.get(&key).map(|(_, i)| i).or_else(|| self.textures.get(&self.owner_of(key)).map(|t| &t.info)).and_then(TextureInfo::desc)
    }

    /// The host texture of title texture `key`.
    pub fn texture_of(&mut self, key: usize) -> Option<Rc<B::Texture>> {
        self.realize(key);
        let key = self.owner_of(key);
        let serial = self.budget.serial;
        self.textures.get_mut(&key).map(|t| {
            t.used = serial;
            t.texture.clone()
        })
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

    /// Takes the first upload of the textures not uploaded yet that this submission's work may
    /// write (a view for unordered access, or drawn, cleared or copied into: [`Self::gpu_written`]),
    /// now, before the work goes to the GPU. A submission reads title memory off the lock; a
    /// texture made meanwhile (a descriptor creation drained by another thread) was left to the
    /// next sync, which uploaded title memory over what this work wrote: a texture a dispatch
    /// fills once (zeros in title memory) stayed black (`BAREMETAL_LOAD_BEFORE_WRITE`).
    pub fn load_before_gpu_writes(&mut self) {
        if self.unloaded.is_empty() {
            return;
        }
        let keys: Vec<usize> = self
            .unloaded
            .iter()
            .copied()
            .filter(|k| {
                self.textures
                    .get(k)
                    .is_some_and(|t| t.gpu_written || t.info.flags & UNORDERED_ACCESS != 0)
            })
            .collect();
        if keys.is_empty() {
            return;
        }
        for k in &keys {
            self.unloaded.remove(k);
        }
        let jobs = self.jobs(keys);
        self.sync(jobs);
    }

    /// Marks `key` GPU-owned because an enhanced barrier transitioned it from `UNDEFINED` or
    /// with `DISCARD` (`BAREMETAL_BARRIER_OWNERSHIP=1`). Even an `rt=false` texture with
    /// `uploads == 0` stays out of `unloaded` and `Watch` unless the CPU writes it later.
    pub fn gpu_owned_by_barrier(&mut self, key: usize) {
        self.barrier_owned.insert(key);
        self.barrier_mapped.remove(&key);
        let target = self.sharing_object(self.owner_of(key)).unwrap_or_else(|| self.owner_of(key));
        self.barrier_mapped.remove(&target);
        self.unloaded.remove(&key);
        self.unloaded.remove(&target);
        let mut first = false;
        if let Some(t) = self.textures.get_mut(&target) {
            first = !t.gpu_written;
            t.gpu_written = true;
            t.barrier_owned = true;
            (t.hot_until, t.blank) = (0, false);
            watch(|w| w.released(target));
        }
        if first {
            self.share_late(target);
        }
    }

    /// Re-enables title-memory watching after a CPU `Map` (pre-write, `unmapped == false`) or
    /// `Unmap` (post-write, `unmapped == true`) on a barrier-owned texture.
    pub fn cpu_wrote_texture(&mut self, key: usize, unmapped: bool) {
        self.barrier_owned.remove(&key);
        let target = self.sharing_object(self.owner_of(key)).unwrap_or_else(|| self.owner_of(key));
        self.barrier_owned.remove(&target);
        let mapped_barrier = if unmapped {
            self.barrier_mapped.remove(&target)
        } else {
            false
        };
        let Some(t) = self.textures.get_mut(&target) else { return };
        if !t.barrier_owned && !mapped_barrier {
            return;
        }
        t.barrier_owned = false;
        if unmapped {
            t.gpu_written = false;
            (t.last, t.probe) = (None, None);
            // The host texture holds what the GPU wrote, so no level is known to be zero there:
            // a level that reads zero now is uploaded as zeros (#489, as in `follow_memory`).
            t.uploaded_mips = u32::MAX;
            if t.info.desc().is_none_or(|d| d.format.is_depth()) {
                return;
            }
            if !t.info.render_target() {
                self.unloaded.insert(target);
                watch(|w| w.released(target));
            } else {
                let pools = self.host.memory();
                let entry = (t.info.memory as usize, t.info.size, true, t.serial);
                start_scanner();
                watch(|w| {
                    w.released(target);
                    w.entries.insert(target, entry);
                    w.pools.insert(target, pools);
                    w.dirty.insert(target);
                });
            }
            return;
        }
        self.barrier_mapped.insert(target);
        if !t.info.render_target() {
            self.follow_memory(target);
        } else if !t.info.desc().is_none_or(|d| d.format.is_depth()) {
            let pools = self.host.memory();
            let mut tiled = vec![0u8; t.info.size];
            t.partial = read_into(Some(&pools), t.info.memory as usize, &mut tiled, t.partial);
            let hash = crate::native::content_hash::hash(&tiled);
            (t.gpu_written, t.last, t.probe) = (false, Some(hash), None);
            let entry = (t.info.memory as usize, t.info.size, true, t.serial);
            let partial = t.partial;
            start_scanner();
            watch(|w| {
                w.released(target);
                w.entries.insert(target, entry);
                w.pools.insert(target, pools);
                w.seen.insert(target, hash);
                if partial {
                    w.partial.insert(target);
                }
            });
        }
    }

    /// Resource object `obj` has a host texture the GPU writes (it was made as a target or for
    /// unordered access, or a copy, draw or dispatch was just recorded into it) and the title
    /// has a placed view at its memory that one host texture can show too
    /// ([`TextureInfo::shows_placed_wide`]): the view names the object's texture from now on, and
    /// every entry that shows the view is written again. Its own copy was filled from title
    /// memory, which never receives what the GPU writes. Nothing without `BAREMETAL_PLACED_SHARE`.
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
    /// made without (`BAREMETAL_TEXTURE_DROP_TOP_MIP` leaves the top level off large sampled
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
        let new_host_bytes = match self.host.backend.texture_bytes(&tex) {
            0 => host_texture_bytes(&desc),
            b => b,
        };
        let t = self.textures.get_mut(&owner).expect("found above");
        let old_host_bytes = t.host_bytes;
        t.texture = tex.clone();
        t.dropped = 0;
        t.host_bytes = new_host_bytes;
        self.budget.live = self.budget.live.saturating_sub(old_host_bytes) + new_host_bytes;
        self.trimmed.remove(&owner);
        // Another texture under this key: what is being read for the old one is not uploaded.
        t.serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(target_os = "macos")]
        { t.write_watch = Default::default(); }
        (t.last, t.probe, t.uploads, t.uploaded_mips) = (None, None, 0, 0);
        (t.hot_until, t.blank, t.partial, t.sampled_sees_writes, t.unchanged_whole, t.skipped) = (0, false, false, false, 0, 0);
        #[cfg(target_os = "macos")]
        t.target_views.clear();
        let size = t.info.size as u64;
        self.hot_keys.retain(|&k| k != owner);
        self.blank_keys.retain(|&k| k != owner);
        remove_from_round(&mut self.glyph_keys, &mut self.glyph_cursor, &[owner]);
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
            tracing::info!(key = format!("{key:#x}"), format = ?desc.format, w = desc.width, h = desc.height, mips = desc.mips, textures = n, mib = bytes >> 20, "a GPU copy names a level its host texture was made without: made again with every level");
        }
        true
    }

    /// The host texture's level for title level `mip` of `key` in a GPU copy: `None` for a level
    /// the host texture was made without, which the copy then skips (counted, and logged for
    /// the first few). When possible, the host texture is remade with every level
    /// ([`Self::full_levels`]).
    #[cfg(target_os = "macos")]
    pub(super) fn copy_level(&mut self, key: usize, mip: usize) -> Option<usize> {
        self.realize(key);
        let dropped = self.host.dropped_count(key);
        // A copy can write a retained mip. Keep the whole volume before that happens so a later
        // pool remap cannot replace GPU-written contents with a fresh allocation.
        if dropped != 0 && self.title_desc(key).is_some_and(|desc| desc.dim == TexDim::D3) {
            return self.full_levels(key).then_some(mip);
        }
        if let Some(level) = mip.checked_sub(dropped) {
            return Some(level);
        }
        if self.full_levels(key) {
            return Some(mip);
        }
        let n = LEVEL_COPIES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 || n.is_power_of_two() {
            let owner = self.owner_of(key);
            let described = self.textures.get(&owner).map(|t| (t.info.format, t.info.width, t.info.height, t.info.layout.mips.len(), t.gpu_written));
            tracing::warn!(key = format!("{key:#x}"), mip, dropped, ?described, skipped = n + 1, "skipped a GPU copy into a missing mip level: the host texture could not be remade with every level");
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
        let hash = crate::native::content_hash::hash(&tiled);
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
        self.barrier_owned.remove(&key);
        self.barrier_mapped.remove(&key);
        let share = switch::on(switch::SHARE);
        let was_sharer = self.copies_of.remove(&key).map(|(owner, _)| owner);
        self.covered.remove(&key);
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
        self.trimmed.remove(&key);
        if let Some(t) = self.textures.remove(&key) {
            self.budget.live = self.budget.live.saturating_sub(t.host_bytes);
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
                let mut t = t;
                t.info = info;
                let pools = self.host.memory();
                t.pool_origin = t.info.pool_origin(&pools);
                let heir_at = t.info.memory as usize;
                self.budget.live += t.host_bytes;
                self.at_memory.entry(heir_at).or_default().push(first);
                if let Some(origin) = t.pool_origin {
                    self.at_pool.entry(origin).or_default().push(first);
                }
                watch(|w| {
                    w.entries.insert(first, (heir_at, t.info.size, false, t.serial));
                    w.pools.insert(first, pools);
                });
                if t.dropped > t.info.dropped_levels() {
                    self.trimmed.insert(first);
                }
                if share && t.gpu_written && is_placed_key(first) && !is_placed_key(key) {
                    follow = Some(first);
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
                #[cfg(target_os = "macos")]
                { t.write_watch = Default::default(); }
                self.budget.live += t.host_bytes;
                self.at_memory.entry(t.info.memory as usize).or_default().push(placed);
                if let Some(origin) = t.pool_origin {
                    self.at_pool.entry(origin).or_default().push(placed);
                }
                if t.dropped > t.info.dropped_levels() {
                    self.trimmed.insert(placed);
                }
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
        remove_from_round(&mut self.glyph_keys, &mut self.glyph_cursor, &[key]);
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
            self.covered_history.exempt(by, key);
            OVERLAP_TRACE[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.covered_clear || self.placed.get(&address).is_none_or(|&(k, _)| k != key) {
            self.give_up_overlapped(address, key, size as u64);
        }
        self.placed_reach = self.placed_reach.max(size as u64);
        self.placed_again(key);
        if let Some((old, _)) = self.placed.insert(address, (key, pool))
            && old != key
        {
            if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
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
    /// Only with `BAREMETAL_PLACED_AGAIN=1`: no run has shown it to change a picture, and it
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
            t.last != Some(crate::native::content_hash::hash(&tiled))
        } else {
            // Its samples, as at its last whole read ([`probe_read`]).
            t.probe.is_some_and(|p| p != probe_hash(Some(&pools), at, t.info.size, Some(&t.info.layout), false, t.partial, &mut self.probe_buf))
        };
        if t.hot_until == 0 {
            self.hot_keys.push(owner);
        }
        // Not shortened: one that awaits its first write stays hot until it.
        t.hot_until = t.hot_until.max(self.sync_serial.wrapping_add(u64::from(HOT)).max(1));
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
        self.covered_history.exempt(by, key);
        OVERLAP_TRACE[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Placed copies over `[address, address + size)` that start elsewhere, which placed texture
    /// `key` now covers, are marked covered: given up once nothing uses them
    /// ([`Self::give_up_covered`]). Guess: the title is done with a placed view once it places
    /// another over its memory (it does so when it streams something else in). Never marked:
    /// copies that hold what title memory does not (render targets, depth, GPU-written, ever
    /// viewed for unordered access).
    fn give_up_overlapped(&mut self, address: u64, key: usize, size: u64) {
        let end = address.saturating_add(size);
        let over: Vec<usize> = self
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
        for old in over {
            if !self.covered_clear || self.covered_history.placed_over(key, old) {
                self.covered.insert(old, key);
            } else {
                self.covered.remove(&old);
            }
        }
    }

    /// At each sync, give up covered copies ([`Self::give_up_overlapped`]) with no submission
    /// naming them and no list holding them. Guess: entries left showing a memory-only copy are
    /// stale; keep their records null until the title places it again. BAREMETAL_COVERED_CLEAR=0
    /// keeps upstream's wait: one still shown waits until the title writes another record over
    /// that entry. One named again later is made again from title memory.
    ///
    /// shortcut: a sync checks at most [`COVERED_CHECKS`] of them, round-robin (a world keeps ~9,000
    /// covered copies in use, and checking them all took ~8 ms of each submission under the host's
    /// lock), so one is given up up to a sweep late (about a second); upgrade to a mark on the
    /// copies whose entries or lists changed if memory is short.
    pub(super) fn give_up_covered(&mut self) {
        #[cfg(target_os = "macos")]
        if self.budget.frame_names.in_flight {
            return;
        }
        if self.covered_queue.is_empty() {
            self.covered_queue = self.covered.keys().copied().collect();
        }
        let keys = self.covered_queue.split_off(self.covered_queue.len().saturating_sub(COVERED_CHECKS));
        for k in keys {
            // Covered no more since the sweep began, or by another placement now.
            let Some(&by) = self.covered.get(&k) else { continue };
            let Some(t) = self.textures.get(&k) else {
                self.covered.remove(&k);
                continue;
            };
            if self.budget.named.contains_key(&k) || !self.holds_only_memory(k, t)
                || Rc::strong_count(&t.texture) > 2
                || self.heap_read_lately(k)
            {
                continue;
            }
            let clear = self.host.texture_in_use(k);
            if clear && !self.covered_clear {
                continue;
            }
            if self.covered_clear && !self.covered_history.may_cover(by, k) {
                self.covered.remove(&k);
                continue;
            }
            let info = t.info.clone();
            if clear {
                OVERLAP_TRACE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                OVERLAP_TRACE[3].fetch_add(info.size as u64, std::sync::atomic::Ordering::Relaxed);
            }
            OVERLAP_TRACE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            OVERLAP_TRACE[1].fetch_add(info.size as u64, std::sync::atomic::Ordering::Relaxed);
            if self.covered_clear {
                self.covered_history.record(by, k);
                self.host.cover_texture(k);
            } else {
                self.host.evict_texture(k);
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
    /// With `BAREMETAL_PLACED_SHARE` the same goes for any placed view over a live texture the GPU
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
            self.texture_released(key);
            keys.insert(key);
        }
        self.covered_history.forget(&keys);
    }

    /// `BAREMETAL_TRACE_UNMAPPED_LEVELS=1`: every 64 submissions, the bytes of texture levels whose
    /// title pages are all unmapped, total and per format (largest first, up to six) — what
    /// making host textures level by level would save (#458). Off, the cost is one read of the
    /// switch per submission.
    fn trace_unmapped_levels(&self) {
        if !env_set!("BAREMETAL_TRACE_UNMAPPED_LEVELS") || !self.sync_serial.is_multiple_of(64) {
            return;
        }
        let pools = self.host.memory();
        let mut total = 0u64;
        let mut levels = 0u64;
        let mut textures = 0u64;
        let mut per_format: std::collections::BTreeMap<u32, u64> = Default::default();
        for t in self.textures.values() {
            if t.info.render_target() || t.gpu_written {
                continue;
            }
            let (l, b) = unmapped_level_bytes(&t.info, |at, len| pools.mapped_len(at, len));
            if l > 0 {
                levels += l;
                total += b;
                textures += 1;
                *per_format.entry(t.info.format).or_insert(0) += b;
            }
        }
        let mut top: Vec<(u32, u64)> = per_format.into_iter().collect();
        top.sort_by_key(|a| std::cmp::Reverse(a.1));
        let fmts: Vec<String> = top
            .iter()
            .take(6)
            .map(|(f, b)| format!("f{f}={:.1}MB", *b as f64 / (1 << 20) as f64))
            .collect();
        tracing::info!(
            "unmapped levels: {:.1}MB in {levels} levels of {textures} textures ({})",
            total as f64 / (1 << 20) as f64,
            fmts.join(" ")
        );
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

    /// Per-round probe time left in `frame` (`BAREMETAL_PROBE_PER_FRAME=1`: two rounds share
    /// `2 * budget` across all submissions of a presented frame; subsequent submissions probe only
    /// the `MIN_SYNC_HOT` minimum).
    fn round_probe_budget(&mut self, frame: u64, budget: std::time::Duration) -> std::time::Duration {
        if !switch::on(switch::PROBE_PER_FRAME) {
            return budget;
        }
        if self.probe_frame.0 != frame {
            self.probe_frame = (frame, std::time::Duration::ZERO);
        }
        budget.saturating_sub(self.probe_frame.1 / 2)
    }

    /// Whether this submission takes a round of texture probes, and if so books it for `frame`.
    /// Always yes unless `BAREMETAL_PROBE_ONCE_A_FRAME=1`; with it, yes for the first submission
    /// of each presented frame and for every submission before the first frame wait ends (frame
    /// 0: loading screens), no for the frame's later submissions, which sync only
    /// [`Self::dirty_jobs`]. Asked only where a round would start, so a submission that cannot
    /// start one (the probe worker still busy) leaves the frame's round to the next submission.
    ///
    /// shortcut: a texture the title rewrites in place is noticed up to a frame late, as with
    /// `BAREMETAL_PROBE_PER_FRAME`; a blank texture streamed in is found by fewer rounds a frame
    /// (one instead of one per submission), so it can show later; the background scanner still
    /// runs.
    #[cfg(target_os = "macos")]
    pub(super) fn take_probe_round(&mut self, frame: u64) -> bool {
        let once = super::ab::Switch::ProbeOnce.enabled(switch::on(switch::PROBE_ONCE_A_FRAME));
        if !once || frame == 0 {
            return true;
        }
        if self.probe_round_frame == frame {
            return false;
        }
        self.probe_round_frame = frame;
        true
    }

    fn record_probe_time(&mut self, frame: u64, spent: std::time::Duration) {
        if self.probe_frame.0 != frame {
            self.probe_frame = (frame, spent);
        } else {
            self.probe_frame.1 += spent;
        }
    }

    fn due_for_glyph_probe(&self, frame: u64) -> bool {
        !self.glyph_keys.is_empty() && (frame == 0 || self.glyph_probe_frame != frame)
    }

    /// [`Self::sync_jobs`] with `budget` of time for each round of probes (none: every hot and
    /// blank texture is probed).
    pub(super) fn sync_jobs_within(&mut self, budget: Option<std::time::Duration>) -> Vec<Job> {
        self.sync_jobs_within_for_frame(budget, crate::frame::current())
    }

    pub(super) fn sync_jobs_within_for_frame(
        &mut self,
        budget: Option<std::time::Duration>,
        frame: u64,
    ) -> Vec<Job> {
        let mut dirty = self.begin_sync();
        let pools = self.host.memory();
        let phase_started = std::time::Instant::now();
        let (glyph_elapsed, glyph_visited, glyph_count) =
            if budget.is_none() || self.due_for_glyph_probe(frame) {
                let out = probe_glyph_round(
                    &pools,
                    &mut self.textures,
                    &mut self.glyph_keys,
                    &mut self.glyph_cursor,
                    &mut self.blank_keys,
                    &mut self.blank_cursor,
                    self.sync_serial,
                    &mut self.probe_buf,
                    &mut dirty,
                );
                if frame != 0 && out.2 > 0 {
                    self.glyph_probe_frame = frame;
                }
                out
            } else {
                ([std::time::Duration::ZERO; 2], [0; MAX_GLYPH_PROBES], 0)
            };
        // Hot textures (a movie's planes, a glyph cache) are probed synchronously, round-robin within
        // a time budget so world streaming (thousands of blank textures) never stalls submissions;
        // the ones that changed lately first, then the blank ones.
        let started = std::time::Instant::now();
        // BAREMETAL_PROBE_PER_FRAME=1: the probes' time is a budget per presented frame (two of
        // `PROBE_BUDGET`, one per round) instead of per submission: a world frame makes ~17
        // submissions, and the probes under the host lock cost about 55 ms of it. A submission
        // after the frame's budget is spent probes only the `MIN_SYNC_HOT` minimum.
        // shortcut: a texture write is noticed up to a frame late (the scanner may catch it first).
        let budget = budget.map(|b| self.round_probe_budget(frame, b));
        let until = budget.map(|budget| started + budget);
        probe_round(&pools, &mut self.textures, &mut self.hot_keys, &mut self.hot_cursor, until, Some(self.sync_serial), &glyph_visited[..glyph_count], &mut self.probe_buf, &mut dirty);
        // The blank ones get a budget of their own: a busy movie must not starve its next planes.
        let hot = std::time::Instant::now();
        let until = budget.map(|budget| hot + budget);
        probe_round(&pools, &mut self.textures, &mut self.blank_keys, &mut self.blank_cursor, until, None, &glyph_visited[..glyph_count], &mut self.probe_buf, &mut dirty);
        sync_phase(lock_traced(), 3, phase_started);
        let probe_spent = [(hot - started) + glyph_elapsed[0], hot.elapsed() + glyph_elapsed[1]];
        self.record_probe_time(frame, probe_spent[0] + probe_spent[1]);
        if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
            SyncCost { probe: probe_spent, hot: self.hot_keys.len() as u64, ..Default::default() }.log(self.shared.len());
        }
        let unloaded = std::mem::take(&mut self.unloaded);
        self.jobs(keys_to_sync(&unloaded, &dirty))
    }

    /// Invalidates pool-alias shares when `PoolTable::generation` changes (either VA was remapped
    /// or unmapped), and updates owner `pool_origin` entries in `at_pool`.
    ///
    /// Only textures over title ranges whose mappings changed since the last look are checked
    /// again (the pool table's change log, [`PoolTable::changed_since`]), as
    /// `NativeHost::follow_title_pages` does; all of them when the log does not reach back that
    /// far. A texture's pool origin is a function of the mappings over its own range, so the
    /// others' cannot have moved. The world remaps some range at nearly every submission, and
    /// asking every live texture's pool ranges each time took about 11 ms a world frame under the
    /// title lock.
    pub(super) fn refresh_pool_aliases(&mut self) {
        let pools = self.host.memory();
        let pool_gen = pools.generation();
        if pool_gen == self.pool_alias_gen {
            return;
        }
        let since = std::mem::replace(&mut self.pool_alias_gen, pool_gen);
        let changed = pools.changed_since(since);
        let touched = |info: &TextureInfo| match &changed {
            None => true,
            Some(c) => {
                let (a, b) = (info.memory as usize, (info.memory as usize).saturating_add(info.size));
                // The first change ending after `a`; it touches when it starts before `b`.
                let i = c.partition_point(|&(_, end)| end <= a);
                c.get(i).is_some_and(|&(start, _)| start < b)
            }
        };
        if changed.as_ref().is_some_and(|c| c.is_empty()) {
            return;
        }
        let owner_keys: Vec<usize> = self
            .textures
            .iter()
            .filter_map(|(&k, t)| (t.pool_origin.is_some() && touched(&t.info)).then_some(k))
            .collect();
        let mut remade: Vec<usize> = Vec::new();
        for &key in &owner_keys {
            let (old_origin, new_origin) = {
                let t = &self.textures[&key];
                (t.pool_origin, t.info.pool_origin(&pools))
            };
            if old_origin != new_origin {
                if let Some(old) = old_origin
                    && let Some(keys) = self.at_pool.get_mut(&old)
                {
                    keys.retain(|&k| k != key);
                    if keys.is_empty() {
                        self.at_pool.remove(&old);
                    }
                }
                if let Some(new) = new_origin {
                    self.at_pool.entry(new).or_default().push(key);
                }
                self.textures.get_mut(&key).expect("listed").pool_origin = new_origin;
                if self.textures[&key].in_title.is_some() {
                    remade.push(key);
                }
            }
        }
        // A target over its title memory shows the pages it was made over: made again over the new ones.
        for key in remade {
            let info = self.textures[&key].info.clone();
            self.host.evict_texture(key);
            self.texture_released(key);
            self.pending.insert(key, info);
            self.realize(key);
        }
        // A share is checked again when its own range or its owner's changed.
        let owners_touched: HashSet<usize> = owner_keys.into_iter().collect();
        let stale: Vec<(usize, TextureInfo)> = self
            .copies_of
            .iter()
            .filter_map(|(&key, (owner, info))| {
                let owner_t = self.textures.get(owner)?;
                if info.memory == owner_t.info.memory {
                    return None;
                }
                // A promoted owner may already have lost its pool origin before this refresh.
                let owner_moved = owners_touched.contains(owner)
                    || (owner_t.pool_origin.is_none() && touched(&owner_t.info));
                if !owner_moved && !touched(info) {
                    return None;
                }
                let still_aliased = owner_t.pool_origin.is_some()
                    && info.pool_origin(&pools) == owner_t.pool_origin;
                (!still_aliased).then(|| (key, info.clone()))
            })
            .collect();
        for (key, info) in stale {
            self.copies_of.remove(&key);
            self.host.evict_texture(key);
            self.pending.insert(key, info);
            self.realize(key);
        }
    }

    /// Recreates up to `TRIMMED_CHECKS` trimmed textures per sync whose leading fine mips have
    /// since been mapped in `pools`.
    pub(super) fn upgrade_trimmed_textures(&mut self) {
        const TRIMMED_CHECKS: usize = 64;
        if self.trimmed.is_empty() {
            self.trimmed_queue.clear();
            return;
        }
        let pools = self.host.memory();
        let pool_gen = pools.generation();
        if self.trimmed_queue.is_empty() {
            if pool_gen == self.trimmed_pool_gen {
                return;
            }
            self.trimmed_pool_gen = pool_gen;
            self.trimmed_queue = self.trimmed.iter().copied().collect();
        }
        let keys = self
            .trimmed_queue
            .split_off(self.trimmed_queue.len().saturating_sub(TRIMMED_CHECKS));
        for key in keys {
            let Some((new_dropped, floor, new_desc)) = self.textures.get(&key).and_then(|t| {
                if t.info.dimension == Dimension::Tex3d && t.gpu_written {
                    return None;
                }
                let d = if self.full.contains(&key) { 0 } else { unmapped_leading_mips(&t.info, &pools) };
                (d < t.dropped)
                    .then(|| t.info.host_desc_without(d).map(|desc| (d, t.info.dropped_levels(), desc)))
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
            let new_host_bytes = match self.host.backend.texture_bytes(&new_tex) {
                0 => host_texture_bytes(&new_desc),
                b => b,
            };
            if let Some(t) = self.textures.get_mut(&key) {
                let old_host_bytes = t.host_bytes;
                t.texture = new_tex.clone();
                t.dropped = new_dropped;
                t.host_bytes = new_host_bytes;
                self.budget.live = self.budget.live.saturating_sub(old_host_bytes) + new_host_bytes;
                t.serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                #[cfg(target_os = "macos")]
                { t.write_watch = Default::default(); }
                (t.last, t.probe, t.uploads, t.uploaded_mips) = (None, None, 0, 0);
                (t.hot_until, t.blank, t.sampled_sees_writes, t.unchanged_whole, t.skipped) = (0, false, false, 0, 0);
                t.partial = new_dropped > floor;
                #[cfg(target_os = "macos")]
                t.target_views.clear();
            }
            self.hot_keys.retain(|&k| k != key);
            self.blank_keys.retain(|&k| k != key);
            watch(|w| w.released(key));
            self.unloaded.insert(key);
            let mut keys = vec![key];
            keys.extend(self.copies_of.iter().filter(|(_, (o, _))| *o == key).map(|(&s, _)| s));
            keys.extend(self.shared.get(&key).into_iter().flatten().map(|&(_, s, _)| s));
            for k in keys {
                self.host.register_texture(k, &new_tex);
                self.host.set_dropped_levels(k, new_dropped, new_desc.mips);
                self.host.remirror_shown(k);
            }
            if new_dropped <= floor {
                self.trimmed.remove(&key);
            }
        }
    }

    fn begin_sync(&mut self) -> std::collections::HashSet<usize> {
        self.sync_serial = self.sync_serial.wrapping_add(1);
        self.trace_unmapped_levels();
        self.refresh_pool_aliases();
        self.upgrade_trimmed_textures();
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
        let dirty = watch(|w| std::mem::take(&mut w.dirty));
        #[cfg(target_os = "macos")]
        let dirty = {
            let mut dirty = dirty;
            self.collect_texture_writes(&mut dirty);
            dirty
        };
        dirty
    }

    /// What a submission syncs without probing (`BAREMETAL_PROBES_ASYNC` while the probe worker
    /// is busy): the textures the scanner or a write mark found changed, and those not loaded yet.
    #[cfg(target_os = "macos")]
    pub(super) fn dirty_jobs(&mut self) -> Vec<Job> {
        let dirty = self.begin_sync();
        let unloaded = std::mem::take(&mut self.unloaded);
        self.jobs(keys_to_sync(&unloaded, &dirty))
    }

    /// Snapshot only CPU metadata. No Rc or Metal object may cross the unlocked interval.
    /// `glue::submit`'s `ORDER` mutex (and `ProbeWorker`'s single-round `idle` gate under
    /// `BAREMETAL_PROBES_ASYNC=1`) ensures a round's `apply_probes` books its time before the
    /// next `probe_jobs` runs, so two off-lock rounds never overlap.
    #[cfg(target_os = "macos")]
    pub(super) fn probe_jobs(&mut self) -> (Vec<Job>, ProbeJobs) {
        self.probe_jobs_for_frame(crate::frame::current())
    }

    #[cfg(target_os = "macos")]
    pub(super) fn probe_jobs_for_frame(&mut self, frame: u64) -> (Vec<Job>, ProbeJobs) {
        let dirty = self.begin_sync();
        let unloaded = std::mem::take(&mut self.unloaded);
        let initial = self.jobs(keys_to_sync(&unloaded, &dirty));
        let serial = self.sync_serial;
        self.hot_keys.retain(|key| {
            let Some(t) = self.textures.get_mut(key) else { return false };
            if t.kept_from_memory() || t.hot_until == 0 || (t.hot_until < serial && !t.stay_hot(serial)) { t.hot_until = 0; }
            t.hot_until != 0
        });
        self.blank_keys.retain(|key| self.textures.get(key).is_some_and(|t| t.blank && !t.kept_from_memory()));
        retain_glyph_keys(&mut self.textures, &mut self.glyph_keys, &mut self.glyph_cursor, serial);
        let mut glyphs = Vec::new();
        let mut glyph_visited = [0usize; MAX_GLYPH_PROBES];
        let mut glyph_count = 0usize;
        if self.due_for_glyph_probe(frame) {
            let len = self.glyph_keys.len();
            let start = self.glyph_cursor % len;
            let mut bytes = 0usize;
            for step in 0..len {
                if glyph_count >= MAX_GLYPH_PROBES || bytes >= GLYPH_PROBE_BUDGET {
                    break;
                }
                let key = self.glyph_keys[(start + step) % len];
                let Some(t) = self.textures.get(&key) else { continue };
                if glyph_count > 0 && bytes + t.info.size > GLYPH_PROBE_BUDGET {
                    break;
                }
                glyph_visited[glyph_count] = key;
                glyph_count += 1;
                bytes += t.info.size;
                glyphs.push(ProbeJob {
                    key, serial: t.serial, last: t.last, uploads: t.uploads,
                    at: t.info.memory as usize, size: t.info.size, layout: t.info.layout.clone(),
                    partial: t.partial, blank: t.blank,
                });
            }
            if frame != 0 && !glyphs.is_empty() {
                self.glyph_probe_frame = frame;
            }
        }
        let budget = self.round_probe_budget(frame, PROBE_BUDGET);
        let cap = if budget.is_zero() { MIN_SYNC_HOT } else { PROBE_JOBS };
        let snapshot = |keys: &[usize], cursor: usize| {
            keys.iter()
                .cycle()
                .skip(if keys.is_empty() { 0 } else { cursor % keys.len() })
                .take(keys.len())
                .filter(|key| !glyph_visited[..glyph_count].contains(key))
                .take(cap)
                .filter_map(|key| {
                    let t = self.textures.get(key)?;
                    Some(ProbeJob {
                        key: *key, serial: t.serial, last: t.last, uploads: t.uploads,
                        at: t.info.memory as usize, size: t.info.size, layout: t.info.layout.clone(),
                        partial: t.partial, blank: t.blank,
                    })
                })
                .collect()
        };
        let jobs = ProbeJobs {
            memory: self.host.memory(), serial, frame, budget, glyphs,
            rounds: [
                snapshot(&self.hot_keys, self.hot_cursor),
                snapshot(&self.blank_keys, self.blank_cursor),
            ],
        };
        (initial, jobs)
    }

    /// Reject results if release/replacement, an upload/copy-back, or GPU ownership intervened.
    #[cfg(target_os = "macos")]
    pub(super) fn apply_probes(&mut self, results: ProbeResults) -> Vec<Job> {
        self.record_probe_time(results.frame, results.elapsed[0] + results.elapsed[1]);
        let mut dirty = std::collections::HashSet::new();
        if !results.glyphs.is_empty() {
            let mut last_glyph = None;
            let mut blank_written = Vec::new();
            let (mut whole, mut spare) = (0usize, 0usize);
            for (job, sample) in results.glyphs {
                last_glyph = Some(job.key);
                let Some(t) = self.textures.get_mut(&job.key).filter(|t| job.current(t) && job.blank == t.blank) else {
                    #[cfg(target_os = "macos")]
                    baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeStale, 1);
                    continue;
                };
                if job.blank {
                    if apply_probe(t, job.key, None, sample, &mut dirty, &mut whole, &mut spare) {
                        blank_written.push(job.key);
                    }
                } else {
                    apply_probe(t, job.key, Some(results.serial), sample, &mut dirty, &mut whole, &mut spare);
                }
            }
            if !self.glyph_keys.is_empty()
                && let Some(pos) = last_glyph.and_then(|last| self.glyph_keys.iter().position(|&k| k == last))
            {
                self.glyph_cursor = (pos + 1) % self.glyph_keys.len();
            }
            remove_from_round(&mut self.blank_keys, &mut self.blank_cursor, &blank_written);
        }
        for (round, entries) in results.rounds.into_iter().enumerate() {
            let mut last = None;
            let mut remove = std::collections::HashSet::new();
            let (mut whole, mut spare) = (0, 0);
            for (visited, (job, sample)) in entries.into_iter().enumerate() {
                if visited >= MIN_SYNC_HOT && whole >= WHOLE_BUDGET { break; }
                last = Some(job.key);
                let Some(t) = self.textures.get_mut(&job.key).filter(|t| job.current(t)) else {
                    #[cfg(target_os = "macos")]
                    baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeStale, 1);
                    continue;
                };
                if apply_probe(t, job.key, (round == 0).then_some(results.serial), sample, &mut dirty, &mut whole, &mut spare) {
                    remove.insert(job.key);
                }
            }
            let (keys, cursor) = if round == 0 { (&mut self.hot_keys, &mut self.hot_cursor) }
                else { (&mut self.blank_keys, &mut self.blank_cursor) };
            let resume = last.and_then(|last| keys.iter().position(|k| *k == last)).map(|i| i + 1);
            if let Some(resume) = resume {
                *cursor = keys[..resume].iter().filter(|k| !remove.contains(k)).count();
            } else if !remove.is_empty() {
                *cursor = keys[..(*cursor).min(keys.len())].iter().filter(|k| !remove.contains(k)).count();
            }
            keys.retain(|k| !remove.contains(k));
            if keys.is_empty() { *cursor = 0; } else { *cursor %= keys.len(); }
        }
        if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
            SyncCost { probe_offlock: results.elapsed, hot: self.hot_keys.len() as u64, ..Default::default() }
                .log(self.shared.len());
        }
        self.jobs(dirty.into_iter().collect())
    }

    pub(super) fn jobs(&self, keys: Vec<usize>) -> Vec<Job> {
        let pools = self.host.memory();
        let job = |key| {
            let t = self.textures.get(&key)?;
            // Depth-stencil memory is not laid out as the host's texels are (`realize`).
            if t.info.desc().is_some_and(|d| d.format.is_depth()) || t.kept_from_memory() {
                return None;
            }
            Some(Job {
                key,
                #[cfg(target_os = "macos")]
                snapshot: write_watch::Snapshot::new(t),
                #[cfg(target_os = "macos")]
                rows: B::UPLOAD_TEXTURE_ROWS && t.info.dimension == Dimension::Tex2d
                    && t.info.layout.desc.samples == 1 && t.info.width == t.info.layout.desc.width
                    && t.info.height == t.info.layout.desc.height,
                serial: t.serial,
                pools: pools.clone(),
                memory: t.info.memory as usize,
                size: t.info.size,
                format: t.info.format,
                dimension: t.info.dimension,
                layout: t.info.layout.clone(),
                last: t.last,
                uploaded_mips: t.uploaded_mips,
                partial: t.partial,
                skip: self.host.dropped_count(key),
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

    /// Bookkeeping for what [`prepare`] detiled: stamps `last`/hot/blank under TITLE and returns
    /// Metal uploads to run after the HoldSync take (`BAREMETAL_SYNC_APPLY_FAST`).
    pub(super) fn sync_apply_bookkeep(&mut self, prepared: Prepared) -> PendingUploads<B> {
        let Title {
            host,
            textures,
            barrier_mapped,
            sync_serial,
            hot_keys,
            blank_keys,
            glyph_keys,
            stats,
            #[cfg(target_os = "macos")]
            write_audit,
            ..
        } = self;
        let started = std::time::Instant::now();
        let mut cost = SyncCost { batches: 1, prepare: prepared.took, ..Default::default() };
        let mut read = Vec::new();
        let mut pending = PendingUploads { items: Vec::new() };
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
            #[cfg(target_os = "macos")]
            if r.row_base.is_some() && t.last != r.row_base && t.last != Some(r.hash) {
                watch(|w| { w.dirty.insert(key); });
                continue;
            }
            t.partial = r.unreadable;
            t.skipped = 0;
            let entry = (t.info.memory as usize, t.info.size, t.info.render_target(), t.serial);
            cost.first += u64::from(t.last.is_none());
            // What a probe of this memory reads: the next one reports a write since, not this
            // content again (a texture's first probe used to, and that was a whole read wasted).
            let sampled = t.probe.replace(r.probe);
            // `last` again: a copy back into title memory may have moved it meanwhile.
            let Some((levels, detiled_mips, detiled)) = r.levels.filter(|_| t.last != Some(r.hash)) else {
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
                #[cfg(target_os = "macos")]
                t.write_watch.clear_applied_hints();
                cost.unchanged += 1;
                continue;
            };
            #[cfg(target_os = "macos")]
            let covered = r.comparison.filter(|_| detiled.is_ok()).is_some_and(|comparison| {
                write_audit.compared(t.uploads > 0, comparison.covered);
                let covered = write_watch::TextureState::apply(t, comparison, r.hash, r.blank);
                watch(|w| {
                    if covered { w.event_covered.insert(key); } else { w.event_covered.remove(&key); }
                });
                covered
            });
            #[cfg(not(target_os = "macos"))]
            let covered = false;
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
                } else if covered {
                    t.hot_until = 0;
                } else if !r.blank && t.uploads > 0 {
                    // Written again after its first upload: hot for the next `HOT` submissions.
                    if sampled.is_some() && !t.sampled_sees_writes {
                        t.partial_rewrites = t.partial_rewrites.saturating_add(1);
                    }
                    if t.hot_until == 0 {
                        hot_keys.push(key);
                    }
                    t.hot_until = sync_serial.wrapping_add(u64::from(HOT));
                } else if !r.blank && awaits_first_write(&t.info) {
                    // Its first upload: hot until it is written, which starts the window above.
                    if t.hot_until == 0 {
                        hot_keys.push(key);
                    }
                    t.hot_until = u64::MAX;
                }
                t.blank = r.blank;
            }
            // Pass trace: uploads from title memory into textures the GPU writes (targets, UAVs).
            if super::pass_on() && (t.info.render_target() || t.info.flags & UNORDERED_ACCESS != 0) {
                eprintln!("PASSUPLOAD key={key:#x} fmt={} {}x{} at={:#x} rt={} uav={} uploads={} blank={} unreadable={}", t.info.format, t.info.width, t.info.height, t.info.memory as usize, t.info.render_target(), t.info.flags & UNORDERED_ACCESS != 0, t.uploads, r.blank, r.unreadable);
            }
            if trace_watch() {
                let reason = if !t.info.render_target() && t.uploads == 0 {
                    "unloaded"
                } else {
                    "watch-dirty"
                };
                record_watch_upload(key, &t.info, t.uploads, r.blank, reason);
            }
            if !levels.is_empty() {
                pending.items.push((Rc::clone(&t.texture), levels));
            }
            barrier_mapped.remove(&key);
            t.last = Some(r.hash);
            match detiled {
                Ok(()) => {
                    t.uploads += 1;
                    stats.detiles += 1;
                    if !t.info.render_target() && t.info.flags & UNORDERED_ACCESS == 0 {
                        t.uploaded_mips = if r.blank { 0 } else { t.uploaded_mips | detiled_mips };
                    }
                }
                Err(e) => {
                    stats.undetilable += 1;
                    tracing::warn!(texture = key, error = %e, "a title texture was not detiled");
                }
            }
            if (t.is_glyph_cache() || t.is_blank_glyph_cache()) && !glyph_keys.contains(&key) {
                glyph_keys.push(key);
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
                    // What the scanner reported while this was read is this same content.
                    if w.seen.insert(key, hash) == Some(hash) {
                        w.dirty.remove(&key);
                    }
                }
            }
        });
        if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
            cost.upload = started.elapsed();
            cost.log(self.shared.len());
        }
        pending
    }

    /// Bookkeep then upload under the caller's TITLE hold (tests / locked fallback).
    pub(super) fn sync_apply(&mut self, prepared: Prepared) {
        let pending = self.sync_apply_bookkeep(prepared);
        pending.run(&self.host.backend);
    }
}

/// Detiled levels claimed under TITLE; [`PendingUploads::run`] / [`PendingUploads::run_offlock`]
/// write them after the HoldSync bookkeep take.
pub(super) struct PendingUploads<B: ResourceBackend> {
    items: Vec<(Rc<B::Texture>, Vec<Level>)>,
}

impl<B: ResourceBackend> PendingUploads<B> {
    pub(super) fn empty() -> Self {
        Self { items: Vec::new() }
    }

    pub(super) fn append(&mut self, other: Self) {
        self.items.extend(other.items);
    }

    pub(super) fn run(&self, backend: &B) {
        for (tex, levels) in &self.items {
            upload_levels(backend, tex, levels);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// `BAREMETAL_SYNC_APPLY_FAST=1`: encode texture uploads on a joined worker so HoldSync only stamps.
pub(super) fn sync_apply_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::SYNC_APPLY_FAST.on())
}

#[cfg(target_os = "macos")]
impl PendingUploads<baremetal_metal::metal::Metal> {
    /// Uploads without TITLE; caller sets [`super::BLOCK_TITLE_PUMP`] until this returns.
    pub(super) fn run_offlock(&self, backend: &baremetal_metal::metal::Metal) {
        let _t = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncUpload);
        if self.is_empty() {
            return;
        }
        // Metal / PendingUploads are !Sync. Pass addresses as usize; worker alone touches uploads
        // while BLOCK_TITLE_PUMP is held; join before the caller clears the block.
        let pending_addr = self as *const Self as usize;
        let backend_addr = backend as *const _ as usize;
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        let join = std::thread::Builder::new()
            .name("baremetal-upload".into())
            .spawn(move || {
                // SAFETY: caller joins before dropping self/backend; BLOCK holds title pump.
                unsafe {
                    let pending = &*(pending_addr as *const PendingUploads<baremetal_metal::metal::Metal>);
                    let metal = &*(backend_addr as *const baremetal_metal::metal::Metal);
                    pending.run(metal);
                }
                flag.store(true, std::sync::atomic::Ordering::Release);
            })
            .expect("baremetal-upload thread");
        join.join().expect("baremetal-upload join");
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
    last: Option<crate::native::content_hash::Hash>,
    uploads: u64,
    at: usize,
    size: usize,
    layout: Layout,
    partial: bool,
    blank: bool,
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
    frame: u64,
    budget: std::time::Duration,
    glyphs: Vec<ProbeJob>,
    rounds: [Vec<ProbeJob>; 2],
}
#[cfg(target_os = "macos")]
pub(super) struct ProbeResults {
    serial: u64,
    frame: u64,
    elapsed: [std::time::Duration; 2],
    glyphs: Vec<(ProbeJob, ProbeSample)>,
    rounds: [Vec<(ProbeJob, ProbeSample)>; 2],
}

#[cfg(all(test, target_os = "macos"))]
impl ProbeJobs {
    pub(super) fn empty(memory: Arc<PoolTable>, serial: u64) -> ProbeJobs {
        ProbeJobs {
            memory,
            serial,
            frame: 0,
            budget: PROBE_BUDGET,
            glyphs: Vec::new(),
            rounds: [Vec::new(), Vec::new()],
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
impl ProbeResults {
    pub(super) fn serial_for_tests(&self) -> u64 {
        self.serial
    }
}

#[cfg(target_os = "macos")]
pub(super) fn read_probes(jobs: ProbeJobs) -> ProbeResults {
    read_probes_with(jobs, helpers::on())
}

/// Hot and blank rounds at least this long are spread over the kept helpers
/// (`BAREMETAL_TEXTURE_HELPERS`); shorter ones are not worth waking them.
#[cfg(target_os = "macos")]
const SPREAD_PROBES: usize = 64;

/// One probe of a hot (`round` 0) or blank (`round` 1) texture.
#[cfg(target_os = "macos")]
fn probe_one(memory: &PoolTable, round: usize, job: &ProbeJob, scratch: &mut Vec<u8>) -> ProbeSample {
    if round == 0 {
        ProbeSample::Hot(probe_hash(Some(memory), job.at, job.size, Some(&job.layout), false, job.partial, scratch))
    } else {
        ProbeSample::Blank(probe_nonzero(job.at, job.size, &job.layout, scratch))
    }
}

/// [`read_probes`], its rounds spread over the kept helpers or not.
#[cfg(target_os = "macos")]
fn read_probes_with(jobs: ProbeJobs, spread: bool) -> ProbeResults {
    let mut scratch = Vec::new();
    let mut glyphs = Vec::with_capacity(jobs.glyphs.len());
    let mut elapsed = [std::time::Duration::ZERO; 2];
    for job in jobs.glyphs {
        let t0 = std::time::Instant::now();
        let sample = if job.blank {
            let written = probe_nonzero_whole(Some(&jobs.memory), job.at, job.size, job.partial, &mut scratch);
            elapsed[1] += t0.elapsed();
            ProbeSample::Blank(written)
        } else {
            WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE_PROBES[1].fetch_add(job.size as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = probe_hash(Some(&jobs.memory), job.at, job.size, Some(&job.layout), true, job.partial, &mut scratch);
            elapsed[0] += t0.elapsed();
            ProbeSample::Whole(hash)
        };
        glyphs.push((job, sample));
    }
    #[cfg(target_os = "macos")]
    if !glyphs.is_empty() {
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeReads, glyphs.len() as u64);
    }
    let mut rounds = [Vec::new(), Vec::new()];
    for (round, entries) in jobs.rounds.into_iter().enumerate() {
        let started = std::time::Instant::now();
        if spread
            && entries.len() >= SPREAD_PROBES
            && let Some(samples) = helpers::spread_round(&jobs.memory, round, &entries, jobs.budget)
        {
            rounds[round] = entries.into_iter().zip(samples).collect();
            elapsed[round] += started.elapsed();
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeReads, rounds[round].len() as u64);
            continue;
        }
        let until = started + jobs.budget;
        for job in entries {
            if rounds[round].len() >= MIN_SYNC_HOT && std::time::Instant::now() >= until { break; }
            let sample = probe_one(&jobs.memory, round, &job, &mut scratch);
            rounds[round].push((job, sample));
        }
        elapsed[round] += started.elapsed();
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeReads, rounds[round].len() as u64);
    }
    ProbeResults { serial: jobs.serial, frame: jobs.frame, elapsed, glyphs, rounds }
}

/// A texture whose memory a submission reads: what the reading needs, taken under the host's lock
/// so that [`prepare`] runs without it.
pub(super) struct Job {
    #[cfg(target_os = "macos")]
    snapshot: Option<write_watch::Snapshot>,
    #[cfg(target_os = "macos")]
    rows: bool,
    pub(super) key: usize,
    serial: u64,
    pools: Arc<PoolTable>,
    memory: usize,
    size: usize,
    format: u32,
    dimension: Dimension,
    layout: Layout,
    /// The hash of what the host texture holds: memory that still hashes to it is not detiled.
    last: Option<crate::native::content_hash::Hash>,
    uploaded_mips: u32,
    /// Whether an earlier whole read met an unmapped or protected range.
    partial: bool,
    /// Top levels the host texture was made without ([`TextureInfo::dropped_levels`]).
    skip: usize,
}

/// What a [`Job`]'s memory held when [`prepare`] read it.
struct Ready {
    #[cfg(target_os = "macos")]
    comparison: Option<write_watch::Comparison>,
    #[cfg(target_os = "macos")]
    row_base: Option<crate::native::content_hash::Hash>,
    key: usize,
    serial: u64,
    bytes: usize,
    hash: crate::native::content_hash::Hash,
    /// What a sampled probe of that memory hashes to ([`probe_hash`]).
    probe: crate::native::content_hash::Hash,
    /// Some of it could not be read (and counts as zeros).
    unreadable: bool,
    /// All zeros.
    blank: bool,
    /// Detiled levels, bitmask of mips detiled, and how that went; `None` when the host texture
    /// holds this content already.
    levels: Option<(Vec<Level>, u32, Result<(), String>)>,
    /// Time reading, hashing and detiling.
    cost: [std::time::Duration; 3],
}

/// What [`prepare`] made of a batch of jobs, and how long it took.
pub(super) struct Prepared {
    ready: Vec<Ready>,
    took: std::time::Duration,
}

#[cfg(all(test, target_os = "macos"))]
impl Prepared {
    pub(super) fn row_uploads_for_tests(&self, key: usize) -> Vec<std::ops::Range<usize>> {
        self.ready.iter().filter(|r| r.key == key).filter_map(|r| r.levels.as_ref())
            .flat_map(|(levels, _, _)| levels.iter().filter_map(|l| l.rows.clone()))
            .collect()
    }
}

/// Threads a submission's textures are read on (the submitting thread is one of them).
const SYNC_THREADS: usize = 6;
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

/// Reads, hashes and detiles the textures of `jobs`, in their order. This is the bulk of a texture
/// sync and needs nothing of the host, so it runs without the host's lock, on a few threads.
pub(super) fn prepare(jobs: &[Job]) -> Prepared {
    prepare_with(jobs, helpers::on())
}

/// [`prepare`] on the kept helpers (`pooled`, `BAREMETAL_TEXTURE_HELPERS`) or on threads made for
/// this batch.
fn prepare_with(jobs: &[Job], pooled: bool) -> Prepared {
    let started = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(jobs.len()));
    let work = || {
        let mut tiled = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { break };
            let ready = job.read(&mut tiled);
            done.lock().unwrap_or_else(|e| e.into_inner()).push((i, ready));
        }
    };
    let helpers = SYNC_THREADS.min(jobs.len()).saturating_sub(1);
    let ran = if pooled && jobs.len() > 1 && helpers::run(&work) {
        true
    } else {
        #[cfg(target_os = "macos")]
        {
            super::persistent_pool::enabled()
                && jobs.len() > 1
                && super::persistent_pool::run(&work)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    };
    if !ran {
        std::thread::scope(|s| {
            for _ in 0..helpers {
                let _ = std::thread::Builder::new()
                    .name("baremetal texture read".into())
                    .spawn_scoped(s, work);
            }
            work();
        });
    }
    let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_by_key(|&(i, _)| i);
    Prepared { ready: done.into_iter().map(|(_, r)| r).collect(), took: started.elapsed() }
}

/// What syncing textures cost: logged with `BAREMETAL_TRACE_TEXTURE_SYNC=1`, summed over each second.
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
    /// Without the host's lock: probing hot textures and blank ones (`read_probes`).
    probe_offlock: [std::time::Duration; 2],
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
        static SUM: std::sync::Mutex<Option<(std::time::Instant, [u64; 16])>> = std::sync::Mutex::new(None);
        let mut sum = SUM.lock().unwrap_or_else(|e| e.into_inner());
        let (since, s) = sum.get_or_insert_with(|| (std::time::Instant::now(), [0; 16]));
        let us = |d: std::time::Duration| d.as_micros() as u64;
        let add = [
            self.batches, self.textures, self.first, self.unchanged, self.blank, self.unreadable, self.bytes,
            us(self.probe[0]), us(self.probe[1]), us(self.upload), us(self.prepare), us(self.read), us(self.hash), us(self.detile),
            us(self.probe_offlock[0]), us(self.probe_offlock[1]),
        ];
        s.iter_mut().zip(add).for_each(|(s, a)| *s += a);
        static HOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if self.hot > 0 {
            HOT.store(self.hot, std::sync::atomic::Ordering::Relaxed);
        }
        if since.elapsed().as_secs() >= 1 {
            let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                "texture sync in the last {:.1} s: {} batches, {} textures ({} for the first time, {} unchanged, {} blank, {} partly unreadable), {} MiB; under the lock: probes of {} hot textures {} ms ({} read whole, {} MiB), of blank ones {} ms, uploads {} ms; off it: probes of hot {} ms and blank {} ms, reads {} ms (on its threads: read {} ms, hash {} ms, detile {} ms); placements replaced {} ({} by one that was there before), {} live aliases",
                since.elapsed().as_secs_f32(), s[0], s[1], s[2], s[3], s[4], s[5], s[6] >> 20,
                take(&HOT), s[7] / 1000, take(&WHOLE_PROBES[0]), take(&WHOLE_PROBES[1]) >> 20, s[8] / 1000, s[9] / 1000,
                s[14] / 1000, s[15] / 1000, s[10] / 1000, s[11] / 1000, s[12] / 1000, s[13] / 1000,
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

/// `BAREMETAL_TRACE_TITLE_LOCK=1`: once a second, how long the macOS host's `TITLE` lock was waited
/// for and held, by the line of `glue.rs` that took it (the 12 that held it longest).
/// `BAREMETAL_NAMES_SKIP_PROTECTED` (on unless `0`): see [`Title::covered_needs_names`].
fn names_skip_protected() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_NAMES_SKIP_PROTECTED").map_or(true, |v| v != "0"))
}

pub(super) fn lock_traced() -> bool {
    env_set!("BAREMETAL_TRACE_TITLE_LOCK")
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
    pub(super) serial: u64,
    /// The next submission a check over budget looks for textures to give up (a check that found
    /// too few waits [`RECHECK`] submissions: what entries show changes as the title rewrites them).
    next_check: u64,
    /// When the trace last logged.
    logged: Option<std::time::Instant>,
    /// Resources the tables of submissions being made (and of their held work) name, with how many
    /// of those submissions name each: never given up until the submission is handed to its queue
    /// ([`Title::keep_named`], [`Title::let_named_go`]).
    named: HashMap<usize, u32>,
    #[cfg(target_os = "macos")]
    frame_names: names::FrameNames,
}

impl Budget {
    /// Whether the trace logs at this submission's check (once a second).
    fn trace_due(&self) -> bool {
        env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") && self.logged.is_none_or(|t| t.elapsed().as_secs() >= 1)
    }
}

/// Submissions between checks while over budget with too little to give up.
pub(super) const RECHECK: u64 = 64;

/// The budget when Metal's working set leaves the title's memory too little (Series X on 16 GB).
/// Guess: about what a world frame samples; a smaller one would give up and remake textures each
/// frame.
pub const MIN_TEXTURE_BUDGET: u64 = 1536 << 20;

/// Bytes of host texture copies to allow. Auto caps the suggested budget at 3 GiB.
pub fn texture_budget(var: Option<&str>, suggested: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    match var.map(str::trim) {
        Some("auto") => suggested.min(3072 * MIB),
        Some(value) => value.parse::<u64>().ok().and_then(|mib| mib.checked_mul(MIB)).unwrap_or(0),
        None => 0,
    }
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
        self.holds_only_memory(key, t) && Rc::strong_count(&t.texture) <= 2 && !self.host.texture_in_use(key) && !self.heap_read_lately(key)
    }

    /// Whether copy `t` (title texture `key`) holds only what title memory does: a sampled texture
    /// (not a render target or depth), not GPU-written, never viewed for unordered access.
    fn holds_only_memory(&self, key: usize, t: &Tracked<B>) -> bool {
        !t.info.render_target()
            && !t.gpu_written
            && t.info.desc().is_some_and(|d| !d.format.is_depth())
            && !self.host.ever_unordered(key)
    }

    /// `BAREMETAL_TRACE_MEMORY=<seconds>` (10 if not a number): what the host's GPU memory holds,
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
        #[cfg(target_os = "macos")]
        memory_trace::report(self);
        #[cfg(target_os = "macos")]
        baremetal_metal::memory_trace::report();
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
        let mut by_hash: HashMap<crate::native::content_hash::Hash, Sum> = HashMap::new();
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
    /// in between cannot give them up. Trace sampling and covered-copy eviction also need the
    /// names even when the budget is off.
    #[must_use = "the names stay kept until handed to `let_named_go`"]
    /// Whether [`Self::keep_named`] has anything to do: over budget, a texture given up, or the
    /// trace due, or covered entries that may be cleared. Checked before the lists' snapshots.
    pub(super) fn names_wanted(&self) -> bool {
        // Sync can realize textures and cross the limit after this snapshot.
        let budget_due = self.budget.limit > 0
            && self.budget.serial.saturating_add(1) >= self.budget.next_check;
        budget_due || self.host.any_evicted() || self.budget.trace_due()
            || (self.covered_clear && self.covered_needs_names())
    }

    /// Whether a covered copy might be given up this sync, so the lists' names must be known
    /// first. One heap-read lately is skipped by [`Self::give_up_covered`] whatever the lists
    /// name, so it needs none. With `BAREMETAL_BAKE_SOURCES` the bake revives covered copies and
    /// stamps them heap-read, and counting those sent every submission down the names path
    /// (materialized segments and `keep_named`). `BAREMETAL_NAMES_SKIP_PROTECTED=0` restores the
    /// old test (any covered copy).
    pub(super) fn covered_needs_names(&self) -> bool {
        if !names_skip_protected() {
            return !self.covered.is_empty();
        }
        self.covered.keys().any(|&k| !self.heap_read_lately(k))
    }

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

    pub(super) fn keep_named<'a>(&mut self, lists: impl Iterator<Item = &'a NativeList<B>>) -> HashSet<usize>
    where
        B: 'a,
    {
        if !self.names_wanted() {
            return HashSet::new();
        }
        let named = self.scan_names(lists);
        self.realize_names(&named);
        self.pin_names(&named);
        named
    }

    fn scan_names<'a>(&self, lists: impl Iterator<Item = &'a NativeList<B>>) -> HashSet<usize>
    where
        B: 'a,
    {
        // shortcut: a record changed after this read (before held work is encoded) still gets the
        // cleared entry and `take_wanted`; reading again at encoding needs the title's state there.
        let since = std::time::Instant::now();
        let held: Vec<Rc<NativeList<B>>> = self.held.segments().cloned().collect();
        let mut all: Vec<&NativeList<B>> = lists.collect();
        all.extend(held.iter().map(|l| &**l));
        let named = self.host.resources_named(all.into_iter());
        if lock_traced() {
            SYNC_PHASES[0].fetch_add(since.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        named
    }

    fn realize_names(&mut self, named: &HashSet<usize>) {
        for &key in named {
            if self.host.is_evicted(key) {
                self.realize(key);
            }
        }
    }

    fn pin_names(&mut self, named: &HashSet<usize>) {
        let serial = self.budget.serial;
        for &key in named {
            *self.budget.named.entry(key).or_default() += 1;
            let owner = self.owner_of(key);
            if let Some(t) = self.textures.get_mut(&owner) {
                t.used = serial;
            }
        }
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
        if !self.pending_epochs.is_empty() {
            self.retire_gpu_epochs();
        }
        #[cfg(target_os = "macos")]
        if self.budget.frame_names.in_flight {
            return;
        }
        let serial = self.budget.serial;
        let trace = self.budget.trace_due();
        let over = self.budget.live.saturating_sub(self.budget.limit);
        let check = self.budget.limit > 0 && over > 0 && serial >= self.budget.next_check;
        if !check && !trace {
            return;
        }
        // guess: under BAREMETAL_COLD_HEAP_EVICT=1, evict memory-only textures still in a heap
        // after 128 idle submissions once their last executing GPU epoch has retired. Off by
        // default because compute dispatches or missed bindless reads can sample an unchanged
        // heap entry after it is cleared.
        const COLD_HEAP_IDLE: u64 = 128;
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
                if self.cold_heap_evict {
                    if self.holds_only_memory(key, t)
                        && Rc::strong_count(&t.texture) <= 2
                        && !self.heap_read_lately(key)
                        && self.retired_epoch > 0
                        && t.last_named_epoch < self.retired_epoch
                        && serial.saturating_sub(t.used) >= COLD_HEAP_IDLE
                    {
                        cold_heap.push((key, t.host_bytes, t.used));
                    }
                } else {
                    self.textures.get_mut(&key).expect("listed").used = serial;
                }
            }
        }
        let evictable: u64 = candidates.iter().map(|c| c.1).sum();
        if check {
            // shortcut: evict down to a 90% low-water mark so subsequent frames do not thrash
            // right at the budget boundary.
            let low_water = self.budget.limit - self.budget.limit.div_ceil(10);
            let target_free = self.budget.live.saturating_sub(low_water).max(over);
            let mut to_evict = choose_evictions(candidates, target_free);
            let freed_unshown: u64 = to_evict
                .iter()
                .filter_map(|k| self.textures.get(k).map(|t| t.host_bytes))
                .sum();
            if freed_unshown < target_free && !cold_heap.is_empty() {
                to_evict.extend(choose_evictions(cold_heap, target_free - freed_unshown));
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
            self.budget.next_check = serial + RECHECK;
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

/// `BAREMETAL_TRACE_MEMORY=<seconds>` (10 if not a number): [`Title::trace_memory`].
fn memory_period() -> Option<std::time::Duration> {
    static PERIOD: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *PERIOD.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_MEMORY").ok()?;
        Some(std::time::Duration::from_secs(v.trim().parse::<u64>().ok().filter(|&n| n > 0).unwrap_or(10)))
    })
}

/// `BAREMETAL_TRACE_STALE=<seconds>`: every that many seconds (5 if not a number), whether what
/// heap entries show is what title memory holds.
fn stale_period() -> Option<std::time::Duration> {
    static PERIOD: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *PERIOD.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_STALE").ok()?;
        Some(std::time::Duration::from_secs(v.trim().parse::<u64>().ok().filter(|&n| n > 0).unwrap_or(5)))
    })
}

/// A copy forgotten while heap entries showed it ([`Title::texture_placed`]: another description
/// took its address), as `BAREMETAL_TRACE_STALE` remembers it.
struct Replaced {
    version: u64,
    memory: usize,
    size: usize,
    layout: Layout,
    partial: bool,
    probe: Option<crate::native::content_hash::Hash>,
    described: (u32, u32, u32),
}

/// What `BAREMETAL_TRACE_STALE` keeps between its checks.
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

    /// The `BAREMETAL_TRACE_STALE` check: one line of counts and up to 12 examples of each kind.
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
    fn unmapped_level_bytes_counts_only_wholly_unmapped_levels() {
        use baremetal_formats::texture::{Desc, Swizzle};

        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 4,
            height: 4,
            depth: 1,
            mips: 3,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mem = [0u8; 256];
        let info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: mem.as_ptr(),
            size: mem.len(),
        };
        let span = |m: usize| {
            layout.mips[m].pitch as u64
                * layout.mips[m].rows as u64
                * u64::from(layout.mips[m].depth_pitch.max(1))
        };
        // Only level 0's range is mapped; levels 1 and 2 are wholly unmapped.
        let mapped_len = |at: usize, len: usize| {
            let at0 = mem.as_ptr() as usize + layout.mips[0].offset as usize;
            usize::from(at >= at0 && at + len <= at0 + span(0) as usize) * len
        };
        let (levels, bytes) = unmapped_level_bytes(&info, mapped_len);
        assert_eq!(levels, 2);
        assert_eq!(bytes, span(1) + span(2));
        // Everything mapped: nothing counts.
        assert_eq!(unmapped_level_bytes(&info, |_, len| len), (0, 0));
        // Nothing mapped: every level counts.
        assert_eq!(unmapped_level_bytes(&info, |_, _| 0), (3, span(0) + span(1) + span(2)));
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
        let _ = scan_round(watched, &mut [0; 2], true);
        watch_in(watched, |w| std::mem::take(&mut w.dirty))
    }

    fn seen(watched: &Watched) -> HashMap<usize, crate::native::content_hash::Hash> {
        watch_in(watched, |w| w.seen.clone())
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
        assert_eq!(seen(&w), HashMap::from([(2, crate::native::content_hash::hash(&bytes))]));

        watch_in(&w, |w| w.entries.insert(1, entry));
        assert_eq!(dirty_this_round(&w), [1].into());
    }

    /// The trace's counts: a target's first reading is its baseline, a texture's first is a change.
    #[test]
    fn a_scanner_round_counts_targets_apart_from_textures() {
        let mut target = [3u8; 4];
        let texture = [5u8; 2];
        let w = watched([
            (1, (target.as_ptr() as usize, target.len(), true, 0)),
            (2, (texture.as_ptr() as usize, texture.len(), false, 0)),
        ]);
        assert_eq!(scan_round(&w, &mut [0; 2], true), RoundCount { targets: [1, 4, 0], textures: [1, 2, 1] });
        target[0] = 4;
        assert_eq!(scan_round(&w, &mut [0; 2], true), RoundCount { targets: [1, 4, 1], textures: [1, 2, 0] });
        // By default (`BAREMETAL_SCAN_TARGETS` off) targets are not read at all.
        target[0] = 5;
        assert_eq!(scan_round(&w, &mut [0; 2], false), RoundCount { targets: [0, 0, 0], textures: [1, 2, 0] });
    }

    #[test]
    fn scanner_uses_the_first_render_target_hash_as_its_baseline() {
        let mut bytes = [3u8];
        let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), true, 0))]);
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));

        bytes[0] = 4;
        assert_eq!(dirty_this_round(&w), [1].into());
        assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));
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
        watch_in(&w, |w| w.seen.insert(1, crate::native::content_hash::hash(&bytes)));
        assert!(dirty_this_round(&w).is_empty());
        bytes[0] = 5;
        assert_eq!(dirty_this_round(&w), [1].into());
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
        assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));

        // Released and made again between two rounds, its memory holding something else by then.
        watch_in(&w, |w| {
            w.released(1);
            w.entries.insert(1, new);
        });
        bytes[0] = 6;
        assert!(dirty_this_round(&w).is_empty(), "the new texture's first sight is not a change");
        assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));
        bytes[0] = 7;
        assert_eq!(dirty_this_round(&w), [1].into(), "a write into it after that is");
    }

    #[test]
    fn water_readback_selects_the_four_windows_texture_kinds() {
        use baremetal_formats::texture::{Desc, Swizzle};

        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 1,
            height: 1,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        }).unwrap();
        let mut info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 0,
            width: 0,
            height: 0,
            depth_or_layers: 1,
            flags: UNORDERED_ACCESS,
            layout,
            memory: std::ptr::null(),
            size: 4,
        };
        for (width, height, format) in [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)] {
            (info.width, info.height, info.format) = (width, height, format);
            assert!(BackMode::Water.includes(&info));
            assert!(!BackMode::Off.includes(&info));
        }
        info.flags |= RENDER_TARGET;
        assert!(!BackMode::Water.includes(&info));
        info.flags = UNORDERED_ACCESS;
        info.depth_or_layers = 2;
        assert!(!BackMode::Water.includes(&info));
        info.depth_or_layers = 1;
        info.format = 28;
        assert!(!BackMode::Water.includes(&info));
        assert!(BackMode::All.includes(&info));
    }

    /// Every mip, array slice and depth slice goes up and comes back where it was: 1D, 2D and 3D,
    /// element sizes 1 to 8, the shapes a world run names (#46).
    #[test]
    fn download_undoes_upload_for_every_mip_and_slice() {
        use baremetal_formats::texture::{Desc, Swizzle};
        let Some(metal) = baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new()) else {
            return;
        };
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

    /// A read the host refused leaves the buffer as it was: that is not taken for texels, which
    /// can be any bytes.
    #[test]
    fn a_refused_read_is_not_taken_for_texels() {
        let mut out = vec![0u8; 64];
        assert!(!read_checked(&mut out, |_| {}), "refused");
        for fill in [0, 0xA5, 0x5A] {
            assert!(read_checked(&mut out, |o| o.fill(fill)), "texels that are all {fill:#x}");
            assert!(out.iter().all(|&b| b == fill), "{fill:#x}");
        }
        assert!(read_checked(&mut out, |o| o[63] = 1), "one byte written");
    }

    #[test]
    fn an_inaccessible_megabyte_takes_one_failed_read_and_one_region_query() {
        use baremetal_metal::mem::Region;
        use baremetal_platform::mem::{Protect, next_region, protect};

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
        use baremetal_metal::mem::Region;
        use baremetal_platform::mem::{Protect, next_region, page_size, protect};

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
        use baremetal_metal::mem::Region;
        use baremetal_platform::mem::{Protect, page_size, protect};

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
            crate::native::content_hash::hash(&expected)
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
        use baremetal_formats::texture::{Desc, PipeConfig, Swizzle};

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
        use baremetal_platform::mem::{Protect, Region};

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
        use baremetal_metal::mem::Region;
        use baremetal_platform::mem::{Protect, next_region, page_size, protect};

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
        use baremetal_formats::texture::{Desc, Swizzle};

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
            #[cfg(target_os = "macos")]
            write_watch: Default::default(),
            texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 4, 4)),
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
            last: Some(crate::native::content_hash::hash(&mem)),
            uploads: 2,
            uploaded_mips: u32::MAX,
            hot_until,
            probe: Some(probe),
            sampled_sees_writes: true,
            partial_rewrites: 0,
            unchanged_whole: 1,
            in_title: None,
            skipped: 0,
            partial: false,
            blank: false,
            target_views: Vec::new(),
            gpu_written: false,
            barrier_owned: false,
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
        probe_round(
            &pools,
            &mut textures,
            &mut keys,
            &mut cursor,
            None,
            Some(sync_serial),
            &[],
            &mut scratch,
            &mut dirty,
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
                probe_round(
                    &pools,
                    &mut textures,
                    &mut keys,
                    &mut cursor,
                    None,
                    Some(sync_serial),
                    &[],
                    &mut scratch,
                    &mut dirty,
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
        use baremetal_formats::texture::{Desc, Swizzle};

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
                        #[cfg(target_os = "macos")]
                        write_watch: Default::default(),
                        texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 128, 128)),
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
                        partial_rewrites: 0,
                        unchanged_whole: 1,
                        in_title: None,
                        skipped: 0,
                        partial: false,
                        blank: false,
                        target_views: Vec::new(),
                        gpu_written: false,
                        barrier_owned: false,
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
                &[],
                &mut scratch,
                &mut dirty,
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
    use baremetal_formats::texture::{Desc, Swizzle};

    fn tracked(memory: &[u8], key: usize) -> Tracked<Recording> {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 4, height: 4, depth: 1, mips: 1,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        Tracked {
            #[cfg(target_os = "macos")]
            write_watch: Default::default(),
            texture: Rc::new(key), info: TextureInfo {
                dimension: Dimension::Tex2d, format: 28, width: 4, height: 4, depth_or_layers: 1,
                flags: 0, layout, memory: memory.as_ptr(), size: memory.len(),
            },
            serial: key as u64 + 1, last: Some(crate::native::content_hash::hash(memory)), uploads: 2, uploaded_mips: 1,
            hot_until: 100, probe: Some(crate::native::content_hash::hash(memory)), sampled_sees_writes: false,
            partial_rewrites: 0, unchanged_whole: 0, in_title: None, skipped: 0, partial: false, blank: false,
            #[cfg(target_os = "macos")]
            target_views: Vec::new(),
            gpu_written: false, barrier_owned: false, used: 0,
            dropped: 0, host_bytes: 0, pool_origin: None, last_named_epoch: 0,
        }
    }

    pub(super) fn fixture(memory: &[u8], count: usize) -> Title<Recording> {
        // shortcut: resets the process-wide watch, so these tests must not run in parallel
        // (`.cargo/config.toml` runs tests serially, #92); give them their own `Watched` to lift it.
        watch(|w| *w = Watch::default());
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        for key in 0..count { t.textures.insert(key, tracked(memory, key)); }
        t.hot_keys = (0..count).collect();
        t
    }

    /// #229: at the end of its hot window a glyph cache stays hot and its unchanged whole probe
    /// schedules no upload job, whereas a changed whole probe marks it dirty at once and a texture
    /// written whole cools and is left to the scanner.
    #[test]
    fn a_glyph_cache_stays_hot_after_its_window() {
        let memory = [0x42; 256];
        let (mut dirty, mut whole, mut spare) = (std::collections::HashSet::new(), 0, 0);
        let mut glyphs = tracked(&memory, 1);
        glyphs.partial_rewrites = GLYPH_CACHE_REWRITES;
        let end = glyphs.hot_until;
        let unchanged = ProbeSample::Whole(glyphs.last.unwrap());
        assert!(!apply_probe(&mut glyphs, 1, Some(end), unchanged, &mut dirty, &mut whole, &mut spare));
        assert_eq!(glyphs.hot_until, end + u64::from(HOT));
        assert!(dirty.is_empty(), "unchanged whole probe schedules no upload job");

        let changed = ProbeSample::Whole(crate::native::content_hash::hash(&[0x99; 256]));
        assert!(!apply_probe(&mut glyphs, 1, Some(end), changed, &mut dirty, &mut whole, &mut spare));
        assert!(dirty.contains(&1), "changed whole probe marks the glyph cache dirty at once");

        let mut streamed = tracked(&memory, 2);
        streamed.partial_rewrites = GLYPH_CACHE_REWRITES - 1;
        let unchanged = ProbeSample::Hot(streamed.probe.unwrap());
        assert!(apply_probe(&mut streamed, 2, Some(end), unchanged, &mut dirty, &mut whole, &mut spare));
        assert_eq!(streamed.hot_until, 0);

        // A mip-streamed texture (`mips > 1`) whose streamed mips happened to miss the sampled
        // windows twice must still cool rather than stay hot forever as a glyph cache.
        let mut mipmapped = tracked(&memory, 3);
        mipmapped.info.layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 4, height: 4, depth: 1, mips: 2,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        mipmapped.partial_rewrites = GLYPH_CACHE_REWRITES;
        let unchanged = ProbeSample::Hot(mipmapped.probe.unwrap());
        assert!(apply_probe(&mut mipmapped, 3, Some(end), unchanged, &mut dirty, &mut whole, &mut spare));
        assert_eq!(mipmapped.hot_until, 0);
    }

    /// With `BAREMETAL_PLACED_AGAIN=1`, a texture placed again before its first write is still
    /// probed until that write; a cold one gets the usual window.
    #[test]
    fn a_texture_placed_again_before_its_first_write_is_probed_until_it() {
        let memory = [0x42; 256];
        let mut t = fixture(&memory, 2);
        t.reread_placed = true;
        t.sync_serial = 7;
        (t.textures.get_mut(&0).unwrap().hot_until, t.textures.get_mut(&0).unwrap().uploads) = (u64::MAX, 1);
        t.textures.get_mut(&1).unwrap().hot_until = 0;
        t.hot_keys = vec![0];
        t.placed_again(0);
        t.placed_again(1);
        assert_eq!(t.textures[&0].hot_until, u64::MAX, "until its first write");
        assert_eq!(t.textures[&1].hot_until, 7 + u64::from(HOT));
        assert_eq!(t.hot_keys, [0, 1], "each is in the list once");
    }

    /// #229: `glyph_keys` probes whole at most once per non-zero frame, rotates `glyph_cursor`
    /// across `GLYPH_PROBE_BUDGET`, and does not steal `PROBE_BUDGET` from `hot_keys`/`blank_keys`.
    #[test]
    fn glyph_probes_run_once_per_frame_rotate_cursor_and_leave_round_budgets_intact() {
        let atlas_mem = vec![0x42u8; PROBE_WHOLE];
        let hot_mem = [0x11u8; 256];
        let mut t = fixture(&hot_mem, MIN_SYNC_HOT * 2);
        // Five 4 MiB alpha atlases (20 MiB > `GLYPH_PROBE_BUDGET` = 16 MiB): four fit per frame,
        // so `glyph_cursor` must rotate so all five are visited across two frames.
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 2048, height: 2048, depth: 1, mips: 1,
            element_bytes: 1, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        let hash = crate::native::content_hash::hash(&atlas_mem);
        let atlas_keys: Vec<usize> = (1000..1005).collect();
        for &key in &atlas_keys {
            let mut tr = tracked(&hot_mem, key);
            tr.info = TextureInfo {
                dimension: Dimension::Tex2d, format: 65, width: 2048, height: 2048, depth_or_layers: 1,
                flags: 0, layout: layout.clone(), memory: atlas_mem.as_ptr(), size: PROBE_WHOLE,
            };
            tr.last = Some(hash);
            tr.probe = Some(hash);
            t.textures.insert(key, tr);
            t.hot_keys.push(key);
            t.glyph_keys.push(key);
        }

        // Frame 20, submission 1: probes 4 atlases (`16 MiB`) and leaves `rounds[0]` with its own
        // `PROBE_BUDGET`.
        let (_, f20_sub1) = t.probe_jobs_for_frame(20);
        let first_visited: Vec<usize> = f20_sub1.glyphs.iter().map(|j| j.key).collect();
        assert_eq!(first_visited, vec![1000, 1001, 1002, 1003]);
        assert_eq!(f20_sub1.budget, PROBE_BUDGET);
        t.apply_probes(read_probes(f20_sub1));
        assert_eq!(t.glyph_cursor, 4);

        // Frame 20, submission 2: skipped for `glyphs` (already probed in frame 20).
        let (_, f20_sub2) = t.probe_jobs_for_frame(20);
        assert!(f20_sub2.glyphs.is_empty(), "glyph caches are probed whole at most once per frame");
        t.apply_probes(read_probes(f20_sub2));
        assert_eq!(t.glyph_cursor, 4, "an empty glyph round keeps `glyph_cursor` where it left off");

        // Frame 21, submission 1: resumes from `glyph_cursor == 4`, visiting `1004` first.
        let (_, f21_sub1) = t.probe_jobs_for_frame(21);
        let second_visited: Vec<usize> = f21_sub1.glyphs.iter().map(|j| j.key).collect();
        assert_eq!(second_visited, vec![1004, 1000, 1001, 1002]);
        t.apply_probes(read_probes(f21_sub1));
        assert_eq!(t.glyph_cursor, 3);
    }

    /// #148: `probe_jobs` takes the process-wide `WATCH.dirty` set, which an earlier test's
    /// scanner marks (or its own writes) can leave holding keys the next fixture reuses.
    #[test]
    fn a_dirty_mark_left_by_an_earlier_test_does_not_reach_the_next_fixture() {
        watch(|w| w.dirty.extend([0, 3]));
        let memory = [0x42; 256];
        let (initial, _) = fixture(&memory, 4).probe_jobs();
        assert!(initial.is_empty());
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

    /// One submission's texture sync as `glue::submit` makes it on the default off-lock path: a
    /// round of probes if [`Title::take_probe_round`] gives one, else only the known-dirty sync.
    /// The keys of the textures it would upload.
    fn submission_sync(t: &mut Title<Recording>, frame: u64) -> Vec<usize> {
        if !t.take_probe_round(frame) {
            return t.dirty_jobs().into_iter().map(|j| j.key).collect();
        }
        let (initial, snapshot) = t.probe_jobs_for_frame(frame);
        let mut keys: Vec<usize> = initial.into_iter().map(|j| j.key).collect();
        keys.extend(t.apply_probes(read_probes(snapshot)).into_iter().map(|j| j.key));
        keys
    }

    /// `BAREMETAL_PROBE_ONCE_A_FRAME=1` (from the Halfwave Metal fork): a frame's first submission
    /// probes, its later submissions do not, the next frame's first submission finds the write
    /// they left; before the first frame wait (frame 0) and with the switch off, every submission
    /// probes.
    #[test]
    fn probes_once_a_frame_take_one_round_per_frame() {
        let mut memory = vec![0x42u8; 256];
        let mut t = fixture(&memory, 1);
        let rewrite = |memory: &mut Vec<u8>, byte: u8| {
            // SAFETY: the tracked texture holds a raw pointer to `memory`; nothing reads it meanwhile.
            unsafe { std::ptr::write_bytes(memory.as_mut_ptr(), byte, memory.len()) };
        };

        // Off (the default): each submission of a frame takes a round and sees the write.
        {
            let _off = switch::force_off(switch::PROBE_ONCE_A_FRAME);
            assert!(t.take_probe_round(3));
            assert!(t.take_probe_round(3), "off: every submission takes a round");
            rewrite(&mut memory, 0x10);
            assert!(submission_sync(&mut t, 3).contains(&0), "off: found in the same frame");
        }

        let _on = switch::force(switch::PROBE_ONCE_A_FRAME);
        // Frame 0 (before the first frame wait ends: loading): every submission probes.
        assert!(t.take_probe_round(0));
        assert!(t.take_probe_round(0));

        // Frame 5: the first submission probes and finds a write.
        rewrite(&mut memory, 0x20);
        assert!(submission_sync(&mut t, 5).contains(&0), "first submission of the frame probes");
        // A later submission of frame 5 takes no round: a write since stays unseen.
        rewrite(&mut memory, 0x30);
        assert!(!t.take_probe_round(5), "one round a frame");
        assert!(!submission_sync(&mut t, 5).contains(&0), "later submissions of the frame do not probe");
        // Frame 6's first submission finds it.
        assert!(submission_sync(&mut t, 6).contains(&0), "the next frame's first submission finds it");
        assert!(!t.take_probe_round(6));
    }

    #[test]
    fn offlock_probe_per_frame_shares_one_budget_per_frame_and_caps_exhausted_rounds() {
        let hot_mem = [0x42; 256];
        let blank_mem = [0u8; 256];
        let count = MIN_SYNC_HOT * 4;
        let mut t = fixture(&hot_mem, count);
        for blank_id in 0..count {
            let key = count + blank_id;
            let mut tr = tracked(&blank_mem, key);
            tr.hot_until = 0;
            tr.blank = true;
            t.textures.insert(key, tr);
            t.blank_keys.push(key);
        }

        // Default (`BAREMETAL_PROBE_PER_FRAME` off): prior frame time does not throttle snapshots.
        let off = switch::force_off(switch::PROBE_PER_FRAME);
        t.probe_frame = (10, PROBE_BUDGET * 2);
        let (_, unthrottled) = t.probe_jobs_for_frame(10);
        assert_eq!(unthrottled.budget, PROBE_BUDGET);
        assert_eq!(unthrottled.rounds[0].len(), count);
        assert_eq!(unthrottled.rounds[1].len(), count);

        // Zero budget on `ProbeJobs` stops `read_probes` at `MIN_SYNC_HOT` even if more jobs exist.
        let zero_budget = ProbeJobs { budget: std::time::Duration::ZERO, ..unthrottled };
        let capped_read = read_probes(zero_budget);
        assert_eq!(capped_read.rounds[0].len(), MIN_SYNC_HOT);
        assert_eq!(capped_read.rounds[1].len(), MIN_SYNC_HOT);
        t.apply_probes(capped_read);
        drop(off);

        // `BAREMETAL_PROBE_PER_FRAME=1`: first submission of frame 11 gets full `PROBE_BUDGET`,
        // subsequent submissions after the frame's 2 * `PROBE_BUDGET` is spent snapshot and probe
        // only `MIN_SYNC_HOT` while advancing the round-robin cursor, and frame 12 restores the
        // full budget.
        let _guard = switch::force(switch::PROBE_PER_FRAME);
        let (_, first) = t.probe_jobs_for_frame(11);
        assert_eq!(first.frame, 11);
        assert_eq!(first.budget, PROBE_BUDGET);
        assert_eq!(first.rounds[0].len(), count);
        assert_eq!(first.rounds[1].len(), count);
        let mut first_res = read_probes(first);
        first_res.elapsed = [PROBE_BUDGET, PROBE_BUDGET];
        t.apply_probes(first_res);
        assert_eq!(t.probe_frame, (11, PROBE_BUDGET * 2));

        let cursor_before = (t.hot_cursor, t.blank_cursor);
        let (_, second) = t.probe_jobs_for_frame(11);
        assert!(second.budget.is_zero());
        assert_eq!(second.rounds[0].len(), MIN_SYNC_HOT);
        assert_eq!(second.rounds[1].len(), MIN_SYNC_HOT);
        let second_res = read_probes(second);
        assert_eq!(second_res.rounds[0].len(), MIN_SYNC_HOT);
        assert_eq!(second_res.rounds[1].len(), MIN_SYNC_HOT);
        t.apply_probes(second_res);
        assert_eq!(t.hot_cursor, (cursor_before.0 + MIN_SYNC_HOT) % count);
        assert_eq!(t.blank_cursor, (cursor_before.1 + MIN_SYNC_HOT) % count);

        let (_, next_frame) = t.probe_jobs_for_frame(12);
        assert_eq!(next_frame.frame, 12);
        assert_eq!(next_frame.budget, PROBE_BUDGET);
        assert_eq!(next_frame.rounds[0].len(), count);
        assert_eq!(next_frame.rounds[1].len(), count);
        assert_eq!(next_frame.rounds[0][0].key, t.hot_keys[t.hot_cursor]);
        assert_eq!(next_frame.rounds[1][0].key, t.blank_keys[t.blank_cursor]);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod barrier_ownership_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use baremetal_formats::texture::{Desc, Swizzle};

    #[test]
    fn barrier_ownership_stops_unloaded_and_watch_uploads_until_cpu_write() {
        let _guard = switch::force(switch::BARRIER_OWNERSHIP);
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
        let size = layout.size as usize;
        let mut mem_rt = vec![0x11u8; size];
        let mut mem_uav = vec![0x22u8; size];
        let mut mem_late = vec![0x33u8; size];
        let make_info = |ptr: *const u8, flags: u32| TextureInfo {
            dimension: Dimension::Tex2d,
            format: 26,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            flags,
            layout: layout.clone(),
            memory: ptr,
            size,
        };

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.texture_created(1, make_info(mem_rt.as_ptr(), RENDER_TARGET | UNORDERED_ACCESS));
        t.texture_created(2, make_info(mem_uav.as_ptr(), UNORDERED_ACCESS));
        t.texture_created(3, make_info(mem_late.as_ptr(), UNORDERED_ACCESS));

        assert!(t.realize(1));
        assert!(t.realize(2));
        t.gpu_owned_by_barrier(1);
        t.gpu_owned_by_barrier(2);
        t.gpu_owned_by_barrier(3);
        assert!(t.realize(3));

        mem_rt.fill(0xaa);
        mem_uav.fill(0xbb);
        mem_late.fill(0xcc);
        t.sync_dirty_without_probe_deadline();

        for key in [1, 2, 3] {
            assert_eq!(t.uploads_of(key), 0, "texture {key} should not upload once barrier-owned");
            assert!(t.jobs(vec![key]).is_empty(), "texture {key} should have no sync jobs");
        }

        // A CPU write restores watching and uploads subsequent changes.
        t.cpu_wrote_texture(2, false);
        let before = t.uploads_of(2);
        mem_uav.fill(0xdd);
        let jobs = t.jobs(vec![2]);
        assert_eq!(jobs.len(), 1);
        t.sync(jobs);
        assert_eq!(t.uploads_of(2), before + 1);

        // Post-write `Unmap` (`unmapped = true`) uploads without a prior pre-write `Map`.
        mem_late.fill(0xee);
        t.cpu_wrote_texture(3, true);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(3), 1, "Unmap-only CPU write must upload");

        // A barrier-owned texture sharing memory/shape with an existing non-RT texture skips
        // `identical_copy` so it is not aliased to the memory-watched owner.
        t.texture_created(4, make_info(mem_rt.as_ptr(), UNORDERED_ACCESS));
        assert!(t.realize(4));
        mem_rt.fill(0xf1);
        t.texture_created(5, make_info(mem_rt.as_ptr(), UNORDERED_ACCESS));
        t.gpu_owned_by_barrier(5);
        assert!(t.realize(5));
        mem_rt.fill(0xf2);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(
            t.uploads_of(5),
            0,
            "pre-realize barrier-owned texture must not share identical_copy"
        );
    }

    /// #489: after an `Unmap` of a barrier-owned sampled texture its host texture still holds
    /// what the GPU wrote, so the levels the CPU wrote as zeros must be uploaded as zeros, not
    /// skipped as "still zero in a fresh host texture".
    #[test]
    fn unmap_of_a_gpu_written_texture_uploads_its_zero_levels() {
        let _guard = switch::force(switch::BARRIER_OWNERSHIP);
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 8,
            height: 8,
            depth: 1,
            mips: 2,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        // Key 1: the CPU writes zeros over all of it. Key 2: texels in level 0, zeros in level 1.
        let blank = vec![0u8; size];
        let mut half = vec![0u8; size];
        half[layout.mips[0].offset as usize..layout.slice_size as usize].fill(0x5a);
        let info = |memory: *const u8| TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 8,
            height: 8,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory,
            size,
        };
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.texture_created(1, info(blank.as_ptr()));
        t.texture_created(2, info(half.as_ptr()));
        for key in [1, 2] {
            assert!(t.realize(key));
            // An enhanced barrier from `UNDEFINED`: the GPU writes every level from here on.
            t.gpu_owned_by_barrier(key);
        }
        t.sync_dirty_without_probe_deadline();
        assert!(t.host.backend.take_texture_uploads().is_empty(), "GPU-owned: nothing uploaded");

        // A post-write `Unmap` with no pre-write `Map` seen.
        t.cpu_wrote_texture(1, true);
        t.cpu_wrote_texture(2, true);
        t.sync_dirty_without_probe_deadline();
        let uploads = t.host.backend.take_texture_uploads();
        for (key, zero) in [(1, [true, true]), (2, [false, true])] {
            let host = *t.textures[&key].texture;
            let mut levels: Vec<_> =
                uploads.iter().filter(|u| u.0 == host).map(|u| (u.1, u.3)).collect();
            levels.sort_unstable();
            assert_eq!(
                levels,
                [(0, zero[0]), (1, zero[1])],
                "texture {key}: every level replaces what the GPU wrote"
            );
        }
    }

    #[test]
    fn unmapped_leading_mips_trims_and_upgrades_when_mapped() {
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
        use baremetal_formats::texture::{Desc, Swizzle};

        let pools = Arc::new(PoolTable::default());
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 4,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let size = layout.size as usize;
        let pool_mem = vec![0u8; size + 0x20000];
        let pool = PoolInfo {
            id: 1,
            base: pool_mem.as_ptr() as usize,
            len: pool_mem.len(),
            memory_entry: None,
        };
        pools.pool_created(&pool);

        let va = 0x4_0000_0000usize;
        let mip1_off = layout.mips[1].offset as usize;
        // Map only the coarse tail [0 .. mip1_off); leading mips 0 and 1 are unmapped.
        pools.mapped(va, mip1_off, &pool, 0);

        let info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 512,
            height: 512,
            depth_or_layers: 1,
            flags: 0,
            layout,
            memory: va as *const u8,
            size,
        };
        assert_eq!(unmapped_leading_mips(&info, &pools), 2);

        let mut t = Title::new(Recording::default(), pools.clone());
        t.texture_created(1, info.clone());
        assert!(t.realize(1));
        assert_eq!(t.textures[&1].dropped, 2);
        assert!(t.trimmed.contains(&1));
        assert_eq!(t.host.dropped_count(1), 2);

        // Map mips 0..2 as well; upgrade_trimmed_textures should recreate with 0 dropped mips.
        pools.mapped(va + mip1_off, size - mip1_off, &pool, mip1_off);
        t.upgrade_trimmed_textures();
        assert_eq!(t.textures[&1].dropped, 0);
        assert!(!t.trimmed.contains(&1));
        assert_eq!(t.host.dropped_count(1), 0);
    }

    #[test]
    fn linear_volume_leading_mip_requires_no_mapped_slice() {
        use crate::native::memory::{PoolInfo, PoolObserver};
        use baremetal_formats::texture::{Desc, Swizzle};

        let pools = PoolTable::default();
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            width: 256,
            height: 256,
            depth: 4,
            mips: 2,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let va = 0x4_0000_0000usize;
        let fine_offset = layout.mips[0].offset as usize;
        let slice_size = layout.slice_size as usize;
        let backing = vec![0u8; layout.size as usize];
        let pool = PoolInfo {
            id: 1,
            base: backing.as_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        pools.pool_created(&pool);
        for z in 0..2 {
            let coarse_offset = z * slice_size;
            pools.mapped(va + coarse_offset, fine_offset, &pool, coarse_offset);
        }
        let info = TextureInfo {
            dimension: Dimension::Tex3d,
            format: 28,
            width: 256,
            height: 256,
            depth_or_layers: 4,
            flags: 0,
            layout,
            memory: va as *const u8,
            size: backing.len(),
        };
        let dropped = volume_mips::candidate(&info, &pools);
        assert_eq!(dropped, 1);
        let desc = info.host_desc_without(dropped).unwrap();
        assert_eq!(
            (desc.width, desc.height, desc.depth_or_layers, desc.mips),
            (128, 128, 2, 1)
        );
        let enabled = baremetal_core::switches::TEXTURE_VOLUME_MIPS.var().as_deref() == Ok("1");
        let mut title = Title::new(Recording::default(), Arc::new(pools));
        title.texture_created(1, info.clone());
        assert!(title.realize(1));
        assert_eq!(title.host.dropped_count(1), usize::from(enabled));

        let pools = title.host.memory();
        let last_slice_fine = 3 * slice_size + fine_offset;
        pools.mapped(va + last_slice_fine, slice_size - fine_offset, &pool, last_slice_fine);
        assert_eq!(volume_mips::candidate(&info, &pools), 0);
        title.upgrade_trimmed_textures();
        assert_eq!(title.host.dropped_count(1), 0);

        pools.unmapped(va + last_slice_fine, slice_size - fine_offset);
        title.texture_released(1);
        title.texture_created(1, info);
        assert!(title.realize(1));
        assert_eq!(title.host.dropped_count(1), usize::from(enabled));
        assert_eq!(title.copy_level(1, 1), Some(1));
        assert_eq!(title.host.dropped_count(1), 0);
    }

    fn aliased_texture_pair() -> (Title<Recording>, TextureInfo, TextureInfo, Vec<u8>) {
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
        use baremetal_formats::texture::{Desc, Swizzle};

        let pools = Arc::new(PoolTable::default());
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let pool_mem = vec![0u8; size];
        let pool = PoolInfo {
            id: 7,
            base: pool_mem.as_ptr() as usize,
            len: pool_mem.len(),
            memory_entry: None,
        };
        pools.pool_created(&pool);
        let va1 = 0x5_0000_0000usize;
        let va2 = 0x6_0000_0000usize;
        pools.mapped(va1, size, &pool, 0);
        pools.mapped(va2, size, &pool, 0);

        let make = |va: usize| TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: va as *const u8,
            size,
        };
        (Title::new(Recording::default(), pools), make(va1), make(va2), pool_mem)
    }

    #[test]
    fn inherited_copy_can_be_found_and_original_address_reused() {
        let (mut t, owner, heir, _pool_memory) = aliased_texture_pair();
        let owner_at = owner.memory as usize;
        let heir_at = heir.memory as usize;
        t.texture_created(1, owner.clone());
        t.texture_created(2, heir.clone());
        assert!(t.realize(1));
        assert!(t.realize(2));
        assert_eq!(t.owner_of(2), 1);

        t.texture_released(1);
        let found_heir = t.identical_copy(&heir, None);
        let watched_at = watch(|w| w.entries.get(&2).map(|entry| entry.0));
        let heir_pool_keys = t.at_pool.get(&(7, 0)).cloned();

        t.texture_released(2);
        t.texture_created(3, owner);
        assert!(t.realize(3));
        assert_eq!(t.at_memory.get(&owner_at).map(Vec::as_slice), Some(&[3][..]));
        assert!(!t.at_memory.contains_key(&heir_at));
        assert_eq!(t.at_pool.get(&(7, 0)).map(Vec::as_slice), Some(&[3][..]));
        assert_eq!(found_heir, Some(2));
        assert_eq!(watched_at, Some(heir_at));
        assert_eq!(heir_pool_keys, Some(vec![2]));
        t.texture_released(3);
    }

    #[test]
    fn unmapped_heir_loses_pool_origin_and_splits_remaining_alias() {
        use crate::native::memory::PoolObserver;

        let (mut t, owner, heir, _pool_memory) = aliased_texture_pair();
        t.texture_created(1, owner.clone());
        t.texture_created(2, heir.clone());
        t.texture_created(3, owner);
        assert!(t.realize(1));
        assert!(t.realize(2));
        assert!(t.realize(3));
        assert_eq!(t.owner_of(2), 1);
        assert_eq!(t.owner_of(3), 1);
        t.refresh_pool_aliases();

        t.host.memory().unmapped(heir.memory as usize, heir.size);
        t.texture_released(1);
        let promoted_origin = t.textures[&2].pool_origin;
        t.refresh_pool_aliases();
        assert_eq!(t.owner_of(3), 3, "the old pool alias has its own copy");
        assert_eq!(promoted_origin, None, "the heir is unmapped at promotion");
        t.texture_released(2);
        t.texture_released(3);
    }

    #[test]
    fn keep_to_budget_evicts_cold_heap_textures_after_retired_epoch() {
        use baremetal_formats::texture::{Desc, Swizzle};

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mem = vec![0u8; layout.size as usize];
        t.texture_created(
            1,
            TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: mem.as_ptr(),
                size: mem.len(),
            },
        );
        assert!(t.realize(1));
        let heap = t
            .host
            .heap(baremetal_backend::resources::HeapKind::Resource, 0x1000, 4)
            .unwrap();
        heap.shows(0, Some(1));
        assert!(t.host.texture_in_use(1));
        t.set_texture_budget(1);
        t.retired_epoch = 5;
        t.textures.get_mut(&1).unwrap().last_named_epoch = 4;

        // By default (`cold_heap_evict == false`), a shown-but-never-named heap texture survives
        // `keep_to_budget` and refreshes `used` so compute dispatches / missed bindless reads stay safe.
        t.budget.serial = 200;
        t.budget.next_check = 0;
        t.keep_to_budget();
        assert!(t.textures.contains_key(&1), "shown texture survives when cold_heap_evict is off");
        assert_eq!(t.textures[&1].used, 201);

        // Under `cold_heap_evict = true`, not yet idle for 128 submissions: stays.
        t.cold_heap_evict = true;
        t.budget.serial = 210;
        t.budget.next_check = 0;
        t.keep_to_budget();
        assert!(t.textures.contains_key(&1), "recently used heap texture stays");

        // Advance past COLD_HEAP_IDLE (128).
        t.budget.serial = 400;
        t.budget.next_check = 0;
        t.keep_to_budget();
        assert!(!t.textures.contains_key(&1), "cold heap texture after retired epoch is evicted");
        assert!(t.host.is_evicted(1));
    }

    #[test]
    fn names_wanted_fires_on_the_same_submission_as_keep_to_budget_recheck() {
        use baremetal_formats::texture::{Desc, Swizzle};

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mem = vec![0u8; layout.size as usize];
        t.texture_created(
            1,
            TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: mem.as_ptr(),
                size: mem.len(),
            },
        );
        assert!(t.realize(1));
        t.set_texture_budget(1);
        t.budget.serial = 63;
        t.budget.next_check = 64;
        // `names_wanted` runs before `keep_to_budget` increments `serial` to 64.
        assert!(t.names_wanted(), "names_wanted must fire on the submission that checks budget");
        t.set_texture_budget(t.budget.live + 1);
        assert!(t.names_wanted(), "sync can realize another copy and cross the budget");
        t.budget.next_check += 1;
        assert!(!t.names_wanted(), "skip the scan when eviction is not due");
    }

    #[test]
    fn pending_epochs_retires_under_budget_without_unbounded_growth() {
        use baremetal_backend::backend::ComputeBackend as _;

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let fence = Rc::new(t.host.backend.create_fence(0).unwrap());
        t.host.backend.signal(&fence, 5);
        t.pending_epochs.push_back((1, vec![(fence.clone(), 3)]));
        t.pending_epochs.push_back((2, vec![(fence, 5)]));
        // Budget is 0 (under budget), so `check` is false, yet `keep_to_budget` still retires.
        t.keep_to_budget();
        assert!(t.pending_epochs.is_empty());
        assert_eq!(t.retired_epoch, 2);
    }

    #[test]
    fn held_piece_stamps_last_named_epoch_at_execution_not_submission() {
        use crate::native::list::NativeList;
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
        use crate::native::title::Wait;
        use baremetal_formats::texture::{Desc, Swizzle};

        let pools = Arc::new(PoolTable::default());
        let mut gate_page = vec![0u8; 0x10000];
        let pool = PoolInfo {
            id: 1,
            base: gate_page.as_ptr() as usize,
            len: gate_page.len(),
            memory_entry: None,
        };
        pools.pool_created(&pool);
        let gate_va = 0x7_0000_0000usize;
        pools.mapped(gate_va, gate_page.len(), &pool, 0);

        let mut t = Title::new(Recording::default(), pools);
        t.cold_heap_evict = true;
        t.set_texture_budget(1);
        assert!(t.ensure_queue(0x100).is_ok());

        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mem = vec![0u8; layout.size as usize];
        t.texture_created(
            1,
            TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: mem.as_ptr(),
                size: mem.len(),
            },
        );
        assert!(t.realize(1));

        // Put a held segment on queue 0x100 waiting on a mapped memory value, and advance
        // `gpu_epoch` while it is still held.
        let wait = Wait {
            address: gate_va as u64,
            bytes: 4,
            comparison: 3, // EQUAL
            reference: 1,
            mask: u64::MAX,
        };
        t.submit_synced(0x100, vec![(NativeList::default(), vec![wait])]);
        t.gpu_epoch = 10;
        assert_eq!(t.textures[&1].last_named_epoch, 0, "not stamped while still held");

        // Satisfy the wait and pump: execution advances `gpu_epoch` to 11 and records pending_epochs.
        gate_page[..4].copy_from_slice(&1u32.to_le_bytes());
        t.pump();
        assert_eq!(t.gpu_epoch, 11);
        assert_eq!(t.pending_epochs.back().map(|(e, _)| *e), Some(11));
    }

    #[test]
    fn pool_alias_share_splits_when_remapped_to_different_pages() {
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
        use baremetal_formats::texture::{Desc, Swizzle};

        let pools = Arc::new(PoolTable::default());
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let pool_mem1 = vec![0u8; size];
        let pool_mem2 = vec![1u8; size];
        let pool1 = PoolInfo { id: 7, base: pool_mem1.as_ptr() as usize, len: size, memory_entry: None };
        let pool2 = PoolInfo { id: 8, base: pool_mem2.as_ptr() as usize, len: size, memory_entry: None };
        pools.pool_created(&pool1);
        pools.pool_created(&pool2);
        let va1 = 0x5_0000_0000usize;
        let va2 = 0x6_0000_0000usize;
        pools.mapped(va1, size, &pool1, 0);
        pools.mapped(va2, size, &pool1, 0);

        let mut t = Title::new(Recording::default(), pools.clone());
        let make = |va: usize| TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: va as *const u8,
            size,
        };
        t.texture_created(1, make(va1));
        t.texture_created(2, make(va2));
        assert!(t.realize(1));
        assert!(t.realize(2));
        assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));

        // Remap va2 to pool2: `refresh_pool_aliases` must split key 2 onto its own host texture.
        pools.mapped(va2, size, &pool2, 0);
        t.refresh_pool_aliases();
        assert!(!t.copies_of.contains_key(&2), "remapped alias must no longer share owner 1");
        assert!(t.textures.contains_key(&2), "remapped alias gets its own host texture");
    }

    /// `refresh_pool_aliases` checks again only the textures over ranges whose mappings changed
    /// since its last look: a remap elsewhere asks no texture's pool ranges, and a share whose
    /// owner was remapped, not the share itself, is still split.
    #[test]
    fn pool_alias_refresh_checks_only_textures_over_changed_ranges() {
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable, POOL_RANGES_ASKED};
        use baremetal_formats::texture::{Desc, Swizzle};

        let pools = Arc::new(PoolTable::default());
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let pool_mem1 = vec![0u8; 8 * size];
        let pool_mem2 = vec![1u8; size];
        let pool1 = PoolInfo { id: 7, base: pool_mem1.as_ptr() as usize, len: 8 * size, memory_entry: None };
        let pool2 = PoolInfo { id: 8, base: pool_mem2.as_ptr() as usize, len: size, memory_entry: None };
        pools.pool_created(&pool1);
        pools.pool_created(&pool2);
        // Owners 1 and 3..=6 over their own pages of pool 1; 2 aliases 1's pages at another address.
        let va = |i: usize| 0x5_0000_0000usize + i * 0x1000_0000;
        pools.mapped(va(1), size, &pool1, 0);
        pools.mapped(va(2), size, &pool1, 0);
        for i in 3..=6 {
            pools.mapped(va(i), size, &pool1, i * size);
        }
        let mut t = Title::new(Recording::default(), pools.clone());
        let make = |va: usize| TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: va as *const u8,
            size,
        };
        for i in 1..=6 {
            t.texture_created(i, make(va(i)));
            assert!(t.realize(i));
        }
        assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));
        t.refresh_pool_aliases();

        // A mapping no texture is over: nothing to check.
        pools.mapped(va(9), size, &pool2, 0);
        let asked = POOL_RANGES_ASKED.with(std::cell::Cell::get);
        t.refresh_pool_aliases();
        assert_eq!(POOL_RANGES_ASKED.with(std::cell::Cell::get) - asked, 0, "no texture is over the change");
        assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1), "the share stays");

        // The owner's pages move to pool 2: its share is checked again and split.
        pools.mapped(va(1), size, &pool2, 0);
        let asked = POOL_RANGES_ASKED.with(std::cell::Cell::get);
        t.refresh_pool_aliases();
        // The owner, its share, and the share made again on its own pages (`realize`).
        assert_eq!(POOL_RANGES_ASKED.with(std::cell::Cell::get) - asked, 3, "the owner and its share only");
        assert!(!t.copies_of.contains_key(&2), "the share of a remapped owner goes");
        assert!(t.textures.contains_key(&2), "and gets its own host texture");
        assert_eq!(t.textures[&1].pool_origin, Some((8, 0)), "the owner's origin follows its pages");
    }
}
