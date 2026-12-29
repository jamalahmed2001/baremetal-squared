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
use baremetal_core::fast_hash::{HashMap as FastMap, HashSet as FastSet};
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
mod staging;
mod subresource;

#[cfg(target_os = "macos")]
pub(super) mod write_watch;
#[cfg(target_os = "macos")]
pub use write_watch::{note_texture_copy, note_texture_write};
pub(crate) mod helpers;

/// Earliest incomplete stage when a draw would sample a mip without host content yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleContentStage {
    /// Host texels for this mip were never uploaded (or were cleared after an alias remap).
    Upload,
    /// Pool/heap-alias generation moved under a still-live binding.
    Alias,
    /// Producer write is not yet visible to the consumer encode (fence reorder).
    Dependency,
}

/// `BAREMETAL_SAMPLE_READY` (on unless `0`): before a draw samples a heap entry, force a pending
/// mirror or attach the shown texture's upload so the sample does not read empty/magenta bytes.
pub(super) mod sample_ready {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static FORCED_MIRROR: AtomicU64 = AtomicU64::new(0);
    static UPLOAD_ATTACHED: AtomicU64 = AtomicU64::new(0);
    static LOGGED: AtomicBool = AtomicBool::new(false);
    static FIRST: std::sync::Mutex<Option<(usize, u64, &'static str)>> =
        std::sync::Mutex::new(None);

    static MIP_FORCED_MIRROR: AtomicU64 = AtomicU64::new(0);
    static MIP_UPLOAD_ATTACHED: AtomicU64 = AtomicU64::new(0);
    static MIP_DEPENDENCY: AtomicU64 = AtomicU64::new(0);
    static MIP_NON_BASE: AtomicU64 = AtomicU64::new(0);
    static MIP_LOGGED: AtomicBool = AtomicBool::new(false);
    /// First not-ready mip sample: (texture key, mip, draw stage, verdict).
    static MIP_FIRST: std::sync::Mutex<Option<(usize, u32, &'static str, &'static str)>> =
        std::sync::Mutex::new(None);

    #[cfg(test)]
    thread_local! {
        static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// Whether the readiness check runs (default on).
    pub fn on() -> bool {
        #[cfg(test)]
        if let Some(v) = FORCED.with(|f| f.get()) {
            return v;
        }
        static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| baremetal_core::env_flag("BAREMETAL_SAMPLE_READY", true))
    }

    #[cfg(test)]
    pub fn force(on: bool) -> ForceGuard {
        ForceGuard(FORCED.with(|f| f.replace(Some(on))))
    }

    #[cfg(test)]
    pub struct ForceGuard(Option<bool>);

    #[cfg(test)]
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }

    pub fn forced_mirror() -> u64 {
        FORCED_MIRROR.load(Ordering::Relaxed)
    }

    pub fn upload_attached() -> u64 {
        UPLOAD_ATTACHED.load(Ordering::Relaxed)
    }

    pub fn mip_forced_mirror() -> u64 {
        MIP_FORCED_MIRROR.load(Ordering::Relaxed)
    }

    pub fn mip_upload_attached() -> u64 {
        MIP_UPLOAD_ATTACHED.load(Ordering::Relaxed)
    }

    pub fn mip_non_base() -> u64 {
        MIP_NON_BASE.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn reset_counts() {
        FORCED_MIRROR.store(0, Ordering::Relaxed);
        UPLOAD_ATTACHED.store(0, Ordering::Relaxed);
        LOGGED.store(false, Ordering::Relaxed);
        *FIRST.lock().unwrap_or_else(|e| e.into_inner()) = None;
        MIP_FORCED_MIRROR.store(0, Ordering::Relaxed);
        MIP_UPLOAD_ATTACHED.store(0, Ordering::Relaxed);
        MIP_DEPENDENCY.store(0, Ordering::Relaxed);
        MIP_NON_BASE.store(0, Ordering::Relaxed);
        MIP_LOGGED.store(false, Ordering::Relaxed);
        *MIP_FIRST.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Record a forced remirror for a not-ready sample.
    pub fn note_forced_mirror(index: usize, generation: u64, stage: &'static str) {
        FORCED_MIRROR.fetch_add(1, Ordering::Relaxed);
        note_first(index, generation, stage);
    }

    /// Record an upload attached for a shown-but-unmirrored sample.
    pub fn note_upload_attached(index: usize, generation: u64, stage: &'static str) {
        UPLOAD_ATTACHED.fetch_add(1, Ordering::Relaxed);
        note_first(index, generation, stage);
    }

    /// Record a not-ready [`super::sample_mip_content`] verdict acted on before draw.
    pub fn note_mip(
        texture: usize,
        mip: u32,
        stage: &'static str,
        verdict: &'static str,
    ) {
        match verdict {
            "alias" => {
                MIP_FORCED_MIRROR.fetch_add(1, Ordering::Relaxed);
            }
            "upload" => {
                MIP_UPLOAD_ATTACHED.fetch_add(1, Ordering::Relaxed);
            }
            "dependency" => {
                MIP_DEPENDENCY.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        if mip != 0 {
            MIP_NON_BASE.fetch_add(1, Ordering::Relaxed);
        }
        {
            let mut g = MIP_FIRST.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                *g = Some((texture, mip, stage, verdict));
            }
        }
        if MIP_LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        let first = MIP_FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone();
        tracing::info!(
            forced_mirror = MIP_FORCED_MIRROR.load(Ordering::Relaxed),
            upload_attached = MIP_UPLOAD_ATTACHED.load(Ordering::Relaxed),
            dependency = MIP_DEPENDENCY.load(Ordering::Relaxed),
            non_base = MIP_NON_BASE.load(Ordering::Relaxed),
            first = ?first,
            "sample-mip-content: not-ready mips forced before draw"
        );
    }

    fn note_first(index: usize, generation: u64, stage: &'static str) {
        {
            let mut g = FIRST.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                *g = Some((index, generation, stage));
            }
        }
        if LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        let first = FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone();
        tracing::info!(
            forced_mirror = FORCED_MIRROR.load(Ordering::Relaxed),
            upload_attached = UPLOAD_ATTACHED.load(Ordering::Relaxed),
            first = ?first,
            "sample-entry-ready: not-ready samples forced before draw"
        );
    }
}

/// Per-draw readiness of one sampled mip at a given alias generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleMipContent {
    pub ready: bool,
    /// Earliest incomplete stage when `!ready`; `None` when ready.
    pub incomplete: Option<SampleContentStage>,
}

/// Producer visibility for [`sample_mip_content`]: CPU uploads skip this stage; GPU producers
/// require an after-write fence strictly older than the consumer encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleDependency {
    CpuUploaded,
    GpuProducer {
        fence_seq: Option<u64>,
        consumer_encode_seq: u64,
    },
}

/// Whether a draw may sample `mip` given host upload bits and alias generation. Fail closed;
/// order is upload → alias → dependency (earliest divergence only).
#[inline]
pub fn sample_mip_content(
    uploaded_mips: u32,
    mip: u32,
    content_alias_gen: u64,
    live_alias_gen: u64,
    dependency: SampleDependency,
) -> SampleMipContent {
    let mip_uploaded =
        uploaded_mips == u32::MAX || (mip < 32 && uploaded_mips & (1u32 << mip) != 0);
    if !mip_uploaded {
        return SampleMipContent {
            ready: false,
            incomplete: Some(SampleContentStage::Upload),
        };
    }
    if content_alias_gen != live_alias_gen {
        return SampleMipContent {
            ready: false,
            incomplete: Some(SampleContentStage::Alias),
        };
    }
    if let SampleDependency::GpuProducer {
        fence_seq,
        consumer_encode_seq,
    } = dependency
    {
        // Same contract as RTT aliasing: consumer encode only after producer fence.
        if !fence_seq.is_some_and(|p| p < consumer_encode_seq) {
            return SampleMipContent {
                ready: false,
                incomplete: Some(SampleContentStage::Dependency),
            };
        }
    }
    SampleMipContent {
        ready: true,
        incomplete: None,
    }
}

/// `BAREMETAL_TEXTURE_TRIMMED_LOD` (on unless `0`): remap a view/sampler MinLOD into host mip
/// space after leading title levels were dropped or trimmed. `0` keeps today's unadjusted clamp.
pub(super) mod trimmed_lod {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static ADJUSTED: AtomicU64 = AtomicU64::new(0);
    static UNCOMPUTABLE: AtomicU64 = AtomicU64::new(0);
    static LOGGED: AtomicBool = AtomicBool::new(false);
    static FIRST: std::sync::Mutex<Option<(u32, usize, f32, f32)>> =
        std::sync::Mutex::new(None);

    #[cfg(test)]
    thread_local! {
        static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    pub fn on() -> bool {
        #[cfg(test)]
        if let Some(v) = FORCED.with(|f| f.get()) {
            return v;
        }
        baremetal_core::switch_on!(baremetal_core::switches::TEXTURE_TRIMMED_LOD)
    }

    #[cfg(test)]
    pub fn force(on: bool) -> ForceGuard {
        ForceGuard(FORCED.with(|f| f.replace(Some(on))))
    }

    #[cfg(test)]
    pub struct ForceGuard(Option<bool>);

    #[cfg(test)]
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }

    pub fn adjusted() -> u64 {
        ADJUSTED.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn uncomputable() -> u64 {
        UNCOMPUTABLE.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn reset_counts() {
        ADJUSTED.store(0, Ordering::Relaxed);
        UNCOMPUTABLE.store(0, Ordering::Relaxed);
        LOGGED.store(false, Ordering::Relaxed);
        *FIRST.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn note_adjusted(first: u32, dropped: usize, before: f32, after: f32) {
        ADJUSTED.fetch_add(1, Ordering::Relaxed);
        {
            let mut g = FIRST.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                *g = Some((first, dropped, before, after));
            }
        }
        if LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        let first = FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone();
        tracing::info!(
            adjusted = ADJUSTED.load(Ordering::Relaxed),
            uncomputable = UNCOMPUTABLE.load(Ordering::Relaxed),
            first = ?first,
            "trimmed-lod: honest MinLOD adjustments after drop/trim"
        );
    }

    pub fn note_uncomputable() {
        UNCOMPUTABLE.fetch_add(1, Ordering::Relaxed);
        if LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        tracing::info!(
            adjusted = ADJUSTED.load(Ordering::Relaxed),
            uncomputable = UNCOMPUTABLE.load(Ordering::Relaxed),
            "trimmed-lod: honest MinLOD uncomputable; kept today's clamp"
        );
    }
}

/// `BAREMETAL_SAMPLE_MIP_LOD` (on unless `0`): readiness checks the draw's sampled title mip
/// (from sampler / view MinLOD and host drop/trim). `0` keeps today's mip-0-only check.
pub(super) mod sample_mip_lod {
    #[cfg(test)]
    thread_local! {
        static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    pub fn on() -> bool {
        #[cfg(test)]
        if let Some(v) = FORCED.with(|f| f.get()) {
            return v;
        }
        static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| baremetal_core::env_flag("BAREMETAL_SAMPLE_MIP_LOD", true))
    }

    #[cfg(test)]
    pub fn force(on: bool) -> ForceGuard {
        ForceGuard(FORCED.with(|f| f.replace(Some(on))))
    }

    #[cfg(test)]
    pub struct ForceGuard(Option<bool>);

    #[cfg(test)]
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
}

/// Remap a view's ResourceMinLODClamp (already relative to `first`) into host mip space when the
/// host texture omitted `dropped` leading title mips. Kill switch off or a non-finite clamp keeps
/// today's value (fail closed).
pub fn honest_host_min_lod(min_lod: f32, first: u32, dropped: usize) -> f32 {
    if !trimmed_lod::on() {
        return min_lod;
    }
    if !min_lod.is_finite() || min_lod < 0.0 {
        trimmed_lod::note_uncomputable();
        return min_lod;
    }
    // Shift past levels the host never made so the clamp still names the same title mip.
    let shift = dropped.saturating_sub(first as usize);
    let adjusted = (min_lod - shift as f32).max(0.0);
    if adjusted != min_lod {
        trimmed_lod::note_adjusted(first, dropped, min_lod, adjusted);
    }
    adjusted
}

/// Remap a sampler's MinLOD (title mip units) when the bound host texture omitted `dropped`
/// leading levels. `None` = keep today's clamp (switch off or not computable).
pub fn honest_sampler_min_lod(min_lod: f32, dropped: usize) -> Option<f32> {
    if !trimmed_lod::on() || dropped == 0 {
        return None;
    }
    if !min_lod.is_finite() || min_lod < 0.0 {
        trimmed_lod::note_uncomputable();
        return None;
    }
    let adjusted = (min_lod - dropped as f32).max(0.0);
    if adjusted != min_lod {
        trimmed_lod::note_adjusted(0, dropped, min_lod, adjusted);
    }
    Some(adjusted)
}

/// Finest title mip a draw can sample: SRV first mip + view/sampler MinLOD floors, raised to the
/// first level the host actually kept after drop/trim.
pub fn sampled_title_mip(
    view_first: u32,
    view_min_lod: f32,
    sampler_min_lod: f32,
    host_dropped: usize,
) -> u32 {
    let floor = |lod: f32| {
        if lod.is_finite() && lod > 0.0 {
            lod.floor() as u32
        } else {
            0
        }
    };
    let from_state = view_first
        .saturating_add(floor(view_min_lod))
        .max(floor(sampler_min_lod));
    from_state.max(host_dropped as u32)
}

#[cfg(target_os = "macos")]
mod memory_trace;
#[cfg(target_os = "macos")]
pub(super) mod names;

/// Submissions a texture a heap-indexed draw named stays exempt from being given up (`bake.rs`).
pub(crate) const HEAP_READ_KEEP: u64 = 512;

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
    const NAMES: [(&str, u32); 11] = [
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
    /// Each switch here is on by default exactly when its registry row says so (#230).
    #[test]
    fn defaults_match_the_switch_registry() {
        for (name, bit) in NAMES {
            let row = baremetal_core::switches::find(name)
                .unwrap_or_else(|| panic!("{name} has no row in the switch registry"));
            assert_eq!(DEFAULT_ON & bit != 0, row.default == "on", "{name}: default is not the registry's");
        }
    }
}

/// Whether a placed view of host format `placed_fmt` can view a live Metal texture of host format
/// `host_fmt` via `newTextureViewWithPixelFormat` without copying or aborting.
fn placed_view_format_compatible(host_fmt: Format, placed_fmt: Format) -> bool {
    if host_fmt.is_depth() {
        return match host_fmt {
            Format::D32Float => matches!(placed_fmt, Format::R32Float | Format::D32Float),
            Format::D32FloatS8 => {
                matches!(placed_fmt, Format::R32Float | Format::D32FloatS8 | Format::X32Stencil8)
            }
            Format::D16Unorm => matches!(placed_fmt, Format::R16Unorm | Format::D16Unorm),
            _ => false,
        };
    }
    if placed_fmt.is_depth() || placed_fmt == Format::X32Stencil8 {
        return false;
    }
    if host_fmt == placed_fmt || srgb_pair(host_fmt) == Some(placed_fmt) {
        return true;
    }
    if matches!(
        (host_fmt, placed_fmt),
        (Format::Bc6h, Format::Bc6hSigned) | (Format::Bc6hSigned, Format::Bc6h)
    ) {
        return true;
    }
    if matches!(host_fmt, Format::Abgr4Unorm | Format::Bgr5a1Unorm | Format::A8Unorm)
        || matches!(placed_fmt, Format::Abgr4Unorm | Format::Bgr5a1Unorm | Format::A8Unorm)
    {
        return false;
    }
    host_fmt.block().0 == 1 && host_fmt.block() == placed_fmt.block()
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
        Format::Bc2 => Format::Bc2Srgb,
        Format::Bc2Srgb => Format::Bc2,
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

/// Placed views that now name a GPU-written object's host texture ([`Title::share_with`]).
pub(super) static PLACED_ALIASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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

    /// Guess (#229): a single-mip 2D `R8_UNORM` (DXGI 61) or `A8_UNORM` (DXGI 65) texture of
    /// `MIN_ALPHA_ATLAS..=PROBE_WHOLE` bytes (`512x512` up to `2048x2048`) is a UI glyph or
    /// coverage atlas written in place a few glyphs at a time, whereas smaller single-mip alpha
    /// textures are static UI icon masks (26 load at boot totaling < 0.6 MiB).
    fn is_alpha_atlas(&self) -> bool {
        self.dimension == Dimension::Tex2d
            && self.depth_or_layers == 1
            && matches!(self.format, 61 | 65)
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
    /// (`BAREMETAL_PLACED_SHARE`): the same memory and texels (extent, layers, samples), in a
    /// Metal-view-compatible format (including same-width non-packed uncompressed casts, sRGB/BC6H
    /// twins, and depth/stencil SRV views). Levels and tile mode may differ, as for
    /// [`Self::shows_placed`]: [`Title::share_with`] cuts the view's levels to the object's. The
    /// D3D12 path's `resource::alias_source` rule for the pairs Metal can view directly.
    fn shows_placed_wide(&self, placed: &TextureInfo) -> bool {
        let formats = match (self.desc().map(|d| d.format), placed.desc().map(|d| d.format)) {
            (Some(a), Some(b)) => placed_view_format_compatible(a, b),
            _ => false,
        };
        formats
            && self.memory == placed.memory
            && self.dimension == placed.dimension
            && (self.width, self.height, self.depth_or_layers) == (placed.width, placed.height, placed.depth_or_layers)
            && self.layout.desc.samples == placed.layout.desc.samples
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
        // A typeless 32-bit texture for unordered access is one the title may run atomics on,
        // through an R32_UINT view: Metal makes only an R32_UINT texture atomic, and its
        // R32_FLOAT views are casts. Not a render target's: its attachments take the texture's
        // own format.
        if !depth && self.format == R32_TYPELESS && self.flags & UNORDERED_ACCESS != 0 && !self.render_target() {
            format = Format::R32Uint;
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

/// `DXGI_FORMAT_R32_TYPELESS`.
const R32_TYPELESS: u32 = 39;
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
    let fallback = |span_at: usize, dst: &mut [u8]| {
        if super::safe_read(span_at as *const u8, dst) {
            true
        } else {
            let _ = read_texture_bytes_known(span_at as *const u8, dst, true);
            false
        }
    };
    #[cfg(target_os = "macos")]
    if super::plain_reads() {
        if let Some(whole) = memory.and_then(|m| m.read_mapped_plain(at, out, fallback)) {
            return whole;
        }
    } else if let Some(whole) = memory.and_then(|m| m.read_mapped_with(at, out, fallback)) {
        return whole;
    }
    #[cfg(not(target_os = "macos"))]
    if let Some(whole) = memory.and_then(|m| m.read_mapped_with(at, out, fallback)) {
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

#[inline]
fn rotate_u16_nibbles(texels: &mut [u8], left: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            uint16x8_t, vld1q_u8, vorrq_u16, vreinterpretq_u16_u8, vreinterpretq_u8_u16,
            vshlq_n_u16, vshrq_n_u16, vst1q_u8,
        };
        let (chunks, tail) = texels.as_chunks_mut::<16>();
        for chunk in chunks {
            let p = chunk.as_mut_ptr();
            // SAFETY: `chunk` is 16 writable bytes; `vld1q_u8`/`vst1q_u8` require 1-byte alignment.
            unsafe {
                let v: uint16x8_t = vreinterpretq_u16_u8(vld1q_u8(p));
                let rotated = if left {
                    vorrq_u16(vshlq_n_u16::<4>(v), vshrq_n_u16::<12>(v))
                } else {
                    vorrq_u16(vshrq_n_u16::<4>(v), vshlq_n_u16::<12>(v))
                };
                vst1q_u8(p, vreinterpretq_u8_u16(rotated));
            }
        }
        for t in tail.as_chunks_mut::<2>().0 {
            let w = u16::from_le_bytes(*t);
            *t = if left { w.rotate_left(4) } else { w.rotate_right(4) }.to_le_bytes();
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for t in texels.as_chunks_mut::<2>().0 {
        let w = u16::from_le_bytes(*t);
        *t = if left { w.rotate_left(4) } else { w.rotate_right(4) }.to_le_bytes();
    }
}

/// Host texels as title memory holds them: the reverse of [`to_host`].
fn from_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        rotate_u16_nibbles(texels, false);
    }
}

/// Title texels as the host format holds them: DXGI `B4G4R4A4_UNORM` (115) has blue in the low
/// nibble and alpha in the top one, Metal's `ABGR4Unorm` alpha low and red top. The host's own
/// writes and reads agree with each other, so only bytes from title memory are converted.
pub fn to_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        rotate_u16_nibbles(texels, true);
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
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_u8, vmaxvq_u32, vorrq_u8, vreinterpretq_u32_u8};
        let (chunks, tail) = bytes.as_chunks::<64>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` has 64 readable bytes; `vld1q_u8` requires 1-byte alignment.
            let any = unsafe {
                let a = vorrq_u8(vld1q_u8(p), vld1q_u8(p.add(16)));
                let b = vorrq_u8(vld1q_u8(p.add(32)), vld1q_u8(p.add(48)));
                vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(a, b)))
            };
            if any != 0 {
                return false;
            }
        }
        tail.iter().all(|&b| b == 0)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (chunks, tail) = bytes.as_chunks::<64>();
        chunks.iter().all(|&c| c == [0u8; 64]) && tail.iter().all(|&b| b == 0)
    }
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
    detile_changed_hint(layout, dimension, format, tiled, uploaded_mips, skip, false)
}

fn detile_changed_hint(
    layout: &Layout,
    dimension: Dimension,
    format: u32,
    tiled: &[u8],
    uploaded_mips: u32,
    skip: usize,
    known_nonzero_whole: bool,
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
    let single_slice_mip = known_nonzero_whole && layout.mips.len() == 1 && layout.slices == 1;
    for mip in skip as u32..layout.mips.len() as u32 {
        let bit = if mip < 32 { 1u32 << mip } else { 0 };
        if bit != 0 && uploaded_mips & bit == 0 && mip < layout.first_tail_mip && !single_slice_mip {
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

/// Minimum tiled texture byte size for GPU compute detiling; smaller textures stay on CPU NEON.
const GPU_DETILE_MIN_BYTES: usize = 16 * 1024;

/// Evaluates the GF(2) addressing equation of `plan` for one element `(x, y)` of `mip`.
pub(super) fn eval_detile_offset(
    plan: &baremetal_backend::resources::DetilePlan,
    mip: &baremetal_backend::resources::DetileMip,
    x: u32,
    y: u32,
) -> u64 {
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
    let block_idx = (u64::from(sy >> bh_log2) * u64::from(mip.pitch_blocks)) + u64::from(sx >> bw_log2);
    mip.src_offset + (block_idx << plan.block_log2) + u64::from(in_block)
}

/// Builds a [`baremetal_backend::resources::DetilePlan`] for a thin-2D tiled texture from
/// `layout`, verifying the reconstructed GF(2) address equations against `layout.offset`.
///
/// Returns `Some((plan, detiled_mips_mask))` when every selected subresource is verified exact,
/// or `None` to fall back to the CPU NEON detile path.
pub(super) fn build_detile_plan(
    layout: &Layout,
    dimension: Dimension,
    format: u32,
    tiled_len: usize,
    uploaded_mips: u32,
    skip: usize,
    known_nonzero_whole: bool,
    mut is_range_zero: impl FnMut(usize, usize) -> bool,
) -> Option<(baremetal_backend::resources::DetilePlan, u32)> {
    use baremetal_backend::resources::{DetileMip, DetilePlan};
    use baremetal_formats::texture::Swizzle;

    if dimension != Dimension::Tex2d
        || layout.thick
        || layout.desc.samples != 1
        || layout.desc.swizzle == Swizzle::LINEAR
        || !layout.addressable()
        || !matches!(layout.desc.element_bytes, 1 | 2 | 4 | 8 | 16)
        || layout.mips.is_empty()
        || skip >= layout.mips.len()
        || (tiled_len as u64) < layout.size
    {
        return None;
    }

    let [bw, bh, bd] = layout.block;
    if bd != 1 || !bw.is_power_of_two() || !bh.is_power_of_two() {
        return None;
    }
    let block_log2 = layout.alignment.trailing_zeros();
    if !layout.alignment.is_power_of_two() || !(8..=20).contains(&block_log2) {
        return None;
    }
    let block_mask = (1u64 << block_log2) - 1;

    // Probe GF(2) coordinate basis vectors from mip 0. When mip 0 itself lies in the mip tail,
    // require zero carry between its tail offset and its coordinate range so `offset(0, 1<<b, 0)`
    // XOR `offset(0, 0, 0)` still recovers the exact basis vector `x_bits[b]` / `y_bits[b]`.
    let m0 = &layout.mips[0];
    if m0.width == 0 || m0.height == 0 {
        return None;
    }
    if let Some(t) = m0.tail {
        let m0_x_mask = m0.width.next_power_of_two() - 1;
        let m0_y_mask = m0.height.next_power_of_two() - 1;
        if (t.x & m0_x_mask) != 0 || (t.y & m0_y_mask) != 0 {
            return None;
        }
    }
    let m0_origin = layout.offset(0, 0, 0, 0).ok()?;
    let base_xor0 = ((m0_origin.checked_sub(m0.offset)?) & block_mask) as u32;

    let mut x_bits = [0u32; 12];
    let mut y_bits = [0u32; 12];
    let mut probed_x_mask = 0u32;
    let mut probed_y_mask = 0u32;
    for b in 0..12u32 {
        let step = 1u32 << b;
        if step < m0.width {
            let off = layout.offset(0, step, 0, 0).ok()?;
            let in_block = ((off.checked_sub(m0.offset)?) & block_mask) as u32;
            x_bits[b as usize] = in_block ^ base_xor0;
            probed_x_mask |= step;
        }
        if step < m0.height {
            let off = layout.offset(0, 0, step, 0).ok()?;
            let in_block = ((off.checked_sub(m0.offset)?) & block_mask) as u32;
            y_bits[b as usize] = in_block ^ base_xor0;
            probed_y_mask |= step;
        }
    }

    let mut plan = DetilePlan {
        tiled_size: tiled_len,
        element_bytes: layout.desc.element_bytes,
        block_w: bw,
        block_h: bh,
        block_log2,
        rotate_b4g4r4a4: format == 115,
        x_bits,
        y_bits,
        mips: Vec::new(),
    };
    if plan.rotate_b4g4r4a4 && plan.element_bytes != 2 {
        return None;
    }

    let used_bits = |max_coord: u32| -> u32 {
        if max_coord == 0 {
            0
        } else {
            (u32::MAX >> max_coord.leading_zeros()) & 0xfff
        }
    };

    let slice_size = usize::try_from(layout.slice_size).ok()?;
    let single_slice_mip = known_nonzero_whole && layout.mips.len() == 1 && layout.slices == 1;
    let mut detiled_mips = 0u32;

    for mip in skip as u32..layout.mips.len() as u32 {
        let bit = if mip < 32 { 1u32 << mip } else { 0 };
        if bit != 0 && uploaded_mips & bit == 0 && mip < layout.first_tail_mip && !single_slice_mip {
            let mip_start = layout.mips[mip as usize].offset as usize;
            let mip_end = if mip > 0 {
                layout.mips[mip as usize - 1].offset as usize
            } else {
                slice_size
            };
            let zero_across_slices = mip_start <= mip_end
                && (0..layout.slices as usize).all(|s| {
                    let base = s * slice_size;
                    base.checked_add(mip_end).is_some_and(|end| end <= tiled_len && is_range_zero(base + mip_start, end))
                });
            if zero_across_slices {
                continue;
            }
        }

        let m = &layout.mips[mip as usize];
        if m.width == 0 || m.height == 0 {
            return None;
        }
        let tex_w = (layout.desc.width >> mip).max(1);
        let tex_h = (layout.desc.height >> mip).max(1);
        let pitch_blocks = if m.tail.is_some() { 0 } else { m.pitch / bw };
        let (raw_tx, raw_ty) = m.tail.map_or((0, 0), |t| (t.x, t.y));

        // Fold tail offsets into `base_xor` whenever adding `0..m.width` / `0..m.height`
        // cannot carry into the tail bits, so skinny textures whose tail sits beyond mip 0's
        // width or height still detile cleanly.
        let x_range_mask = m.width.next_power_of_two() - 1;
        let y_range_mask = m.height.next_power_of_two() - 1;
        let fold_tail = m.tail.is_some()
            && (raw_tx & x_range_mask) == 0
            && (raw_ty & y_range_mask) == 0;
        let (tail_x, tail_y) = if fold_tail { (0, 0) } else { (raw_tx, raw_ty) };

        let max_sx = tail_x.checked_add(m.width - 1)?;
        let max_sy = tail_y.checked_add(m.height - 1)?;
        if (used_bits(max_sx) & !probed_x_mask) != 0 || (used_bits(max_sy) & !probed_y_mask) != 0 {
            return None;
        }

        for slice in 0..layout.slices {
            let src_offset = u64::from(slice).checked_mul(layout.slice_size)?.checked_add(m.offset)?;
            let base_xor = if fold_tail {
                let origin = layout.offset(mip, 0, 0, slice).ok()?;
                ((origin.checked_sub(src_offset)?) & block_mask) as u32
            } else {
                let m0_slice_origin = layout.offset(0, 0, 0, slice).ok()?;
                let m0_slice_base = u64::from(slice).checked_mul(layout.slice_size)?.checked_add(m0.offset)?;
                ((m0_slice_origin.checked_sub(m0_slice_base)?) & block_mask) as u32
            };

            let dm = DetileMip {
                src_offset,
                host_mip: mip as usize - skip,
                host_slice: slice as usize,
                elem_w: m.width,
                elem_h: m.height,
                tex_w,
                tex_h,
                pitch_blocks,
                tail_x,
                tail_y,
                base_xor,
            };

            // Verify GF(2) affine basis + corners against `Layout::offset`.
            if eval_detile_offset(&plan, &dm, 0, 0) != layout.offset(mip, 0, 0, slice).ok()? {
                return None;
            }
            for b in 0..12u32 {
                let step = 1u32 << b;
                if step < m.width
                    && eval_detile_offset(&plan, &dm, step, 0) != layout.offset(mip, step, 0, slice).ok()?
                {
                    return None;
                }
                if step < m.height
                    && eval_detile_offset(&plan, &dm, 0, step) != layout.offset(mip, 0, step, slice).ok()?
                {
                    return None;
                }
            }
            let (lx, ly) = (m.width - 1, m.height - 1);
            for &(cx, cy) in &[(lx, 0), (0, ly), (lx, ly), (m.width / 2, m.height / 2)] {
                if eval_detile_offset(&plan, &dm, cx, cy) != layout.offset(mip, cx, cy, slice).ok()? {
                    return None;
                }
            }

            plan.mips.push(dm);
        }
        detiled_mips |= bit;
    }

    if plan.mips.is_empty() {
        return None;
    }
    Some((plan, detiled_mips))
}

/// Detiles every mip of every slice of `tiled` (a texture's whole memory): the levels detiled,
/// and the error that stopped it short if one did.
/// `skip` as for [`detile_changed`].
fn detile(layout: &Layout, dimension: Dimension, format: u32, tiled: &[u8], skip: usize) -> (Vec<Level>, Result<(), String>) {
    let (levels, _, result) = detile_changed(layout, dimension, format, tiled, u32::MAX, skip);
    (levels, result)
}

#[cfg(target_os = "macos")]
fn upload_levels_target(target: &baremetal_metal::gfx::UploadTarget, levels: &[Level]) {
    for l in levels {
        if let Some(rows) = &l.rows {
            target.upload_texture_rows((l.mip, l.slice), rows.clone(), &l.texels, l.row);
        } else {
            target.upload_texture(l.mip, l.slice, &l.texels, l.row, l.slice_pitch);
        }
    }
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

fn download_with(
    info: &TextureInfo,
    tiled: &mut [u8],
    linear_scratch: &mut Vec<u8>,
    mut read_subresource: impl FnMut(usize, usize, &mut [u8], usize, usize) -> bool,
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
        let need = slice_pitch * depth;
        if linear_scratch.len() < need {
            linear_scratch.resize(need, 0);
        }
        let linear = &mut linear_scratch[..need];
        for slice in 0..slices {
            if !read_subresource(mip as usize, slice as usize, linear, row, slice_pitch) {
                return Err(format!("the host refused to read mip {mip} slice {slice}"));
            }
            from_host(info.format, linear);
            layout
                .tile(tiled, mip, slice, linear, row, slice_pitch)
                .map_err(|e| format!("tile mip {mip} slice {slice}: {e:?}"))?;
        }
    }
    Ok(())
}

/// The reverse of [`upload`]: every mip of every slice of `tex`, retiled into `tiled` (the
/// texture's whole memory; bytes between subresources stay as they are).
#[cfg(test)]
fn download<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &mut [u8],
) -> Result<(), String> {
    let mut linear = Vec::new();
    download_with(info, tiled, &mut linear, |mip, slice, out, row, slice_pitch| {
        read_checked(out, |buf| {
            backend.read_texture(tex, mip, slice, buf, row, slice_pitch)
        })
    })
}

/// Like [`download`], reusing `linear_scratch` and calling
/// [`ResourceBackend::read_texture_completed`] (skipping `async_encode::drain()` and sentinel
/// pre-fills on Metal) after a completed GPU fence has already proven the writing submission
/// finished.
fn download_completed<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &mut [u8],
    linear_scratch: &mut Vec<u8>,
) -> Result<(), String> {
    download_with(info, tiled, linear_scratch, |mip, slice, out, row, slice_pitch| {
        backend.read_texture_completed(tex, mip, slice, out, row, slice_pitch)
    })
}

/// Runs `read` into `out` and says whether it wrote there. `read_texture` gives no error: a
/// transfer the host texture cannot take (its texel size is not the layout's) is logged and
/// skipped, and `out` keeps what it held, which would then be written into title memory as the
/// GPU's result. So `out` is filled with one byte first, and with another if the read left only
/// that byte (a texture can hold it everywhere).
#[cfg(test)]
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
        match baremetal_core::switches::TEXTURE_BACK.value().as_str() {
            "1" | "water" => Self::Water,
            "all" => Self::All,
            _ => Self::Off,
        }
    }

    fn includes(self, info: &TextureInfo) -> bool {
        if info.flags & UNORDERED_ACCESS == 0 || (info.render_target() && self != Self::Water) {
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

    fn accepts_layout(info: &TextureInfo, require_water_alignment: bool) -> bool {
        let desc = &info.layout.desc;
        // The aligned-height restriction is ported from readmet3xt-lab/foxhound (GPL-3.0), commit 467a5b5.
        // TextureInfo already carries the console-specific XOR equations.
        !require_water_alignment
            || info.dimension != Dimension::Tex2d
            || (info.width, info.height, info.depth_or_layers, info.format) != (256, 256, 1, 41)
            || desc.swizzle != baremetal_formats::texture::Swizzle::SW_64KB_R_X
            || (desc.mips, desc.samples) != (1, 1)
            || (info.memory as usize).is_multiple_of(65536)
    }
}

/// The texture and the specific title mapping named when the work went to the GPU.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BackTarget {
    key: usize,
    serial: u64,
    mapped_at: u64,
}

/// Textures compute work wrote, to be copied back into title memory once it completes
/// (`BAREMETAL_TEXTURE_BACK=1`). Host textures are the GPU's own, so without this the title's CPU
/// reads what was there before (VIctory-macOS issue #46: boats sink).
///
/// shortcut: copied back before a fence value is shown to the title; a title that instead polls a
/// label the GPU writes into memory may read a frame late.
pub(super) struct Back<B: PresentBackend + super::host::DescriptorBackend> {
    /// A fence of ours per title queue, and the last value queued on it.
    fences: FastMap<usize, (Rc<B::Fence>, u64)>,
    /// Submissions not yet copied back: reached when the fence has the value.
    pending: Vec<(Rc<B::Fence>, u64, Vec<BackTarget>)>,
    mode: BackMode,
    /// Textures already logged.
    logged: FastSet<usize>,
    /// Reusable scratch buffers for [`Title::copy_back`] / [`Title::write_back`] to avoid
    /// per-frame heap allocations under the global `TITLE` lock.
    done_scratch: Vec<BackTarget>,
    tiled_scratch: Vec<u8>,
    linear_scratch: Vec<u8>,
}

impl<B: PresentBackend + super::host::DescriptorBackend> Default for Back<B> {
    fn default() -> Self {
        Back {
            fences: Default::default(),
            pending: Vec::new(),
            mode: BackMode::Off,
            logged: Default::default(),
            done_scratch: Vec::new(),
            tiled_scratch: Vec::new(),
            linear_scratch: Vec::new(),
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
        &mut self, host: &NativeHost<B>, textures: &Textures<B>,
        signal: Option<(Rc<B::Fence>, u64)>,
    ) {
        let written = host.take_written();
        let Some((fence, value)) = signal else { return };
        let pools = host.memory();
        let require_water_alignment = baremetal_core::switch_on!(baremetal_core::switches::TEXTURE_BACK_WATER_ALIGNED);
        let targets: Vec<_> = written.into_iter().filter_map(|key| {
            let t = textures.get(&key)?;
            let info = &t.info;
            if !self.mode.includes(info) || !BackMode::accepts_layout(info, require_water_alignment) {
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
            self.pending.push((fence, value, targets));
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
    entries: FastMap<usize, (usize, usize, bool, u64)>,
    /// The pool table of the title host that realized each watched texture, so pool-backed scans
    /// read in userspace rather than trapping into Mach VM per page.
    pools: FastMap<usize, Arc<PoolTable>>,
    dirty: FastSet<usize>,
    #[cfg(target_os = "macos")]
    event_covered: FastSet<usize>,
    /// The hash of each texture's memory as last read whole, by the scanner or by a submission.
    /// What a submission read, the host texture holds: the scanner does not report it again (it
    /// used to report every new texture and every write a probe had caught already, and each
    /// report is the whole texture read once more).
    seen: FastMap<usize, crate::native::content_hash::Hash>,
    /// Textures whose last whole read met an unmapped or protected range (fine mips not mapped yet).
    partial: FastSet<usize>,
    /// Bumped whenever a submission begins or applies a whole read of a watched texture, so an
    /// in-flight scanner round that started earlier discards its older (possibly torn) hash.
    epoch: FastMap<usize, u64>,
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
    if SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
        return count;
    }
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
        if SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
            break;
        }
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
            if SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
                return count;
            }
            let n = buf.len().min(size - off);
            unreadable |= !read_bytes(pool.as_deref(), at + off, &mut buf[..n], was_partial);
            h.update(&buf[..n]);
            if SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
                return count;
            }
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
    // TRACE_TEXTURE_SYNC: entries compared vs bytes hashed (default off: no counter, no charge).
    texture_sync_trace_scan(
        env_set!("BAREMETAL_TRACE_TEXTURE_SYNC"),
        count.targets[0] + count.textures[0],
        count.targets[1] + count.textures[1],
        |entries, bytes| {
            SCAN_SPLIT[0].fetch_add(entries, std::sync::atomic::Ordering::Relaxed);
            SCAN_SPLIT[1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::charge_texture_scan(entries, bytes);
        },
    );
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

#[cfg(test)]
#[test]
fn sleep_interruptible_wakes_promptly_on_stop_signal() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::{Duration, Instant};

    // Already stopped: returns immediately without sleeping.
    let already = AtomicBool::new(true);
    let t0 = Instant::now();
    sleep_interruptible(Duration::from_millis(500), &already);
    assert!(t0.elapsed() < Duration::from_millis(10));

    // Stopped mid-sleep: wakes within the 5 ms chunk (well under stop_scanner's 50 ms deadline).
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let bg = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(8));
        stop_bg.store(true, Ordering::Release);
    });
    let t1 = Instant::now();
    sleep_interruptible(Duration::from_millis(500), &stop);
    let elapsed = t1.elapsed();
    bg.join().unwrap();
    assert!(
        elapsed < Duration::from_millis(45),
        "sleep_interruptible must exit promptly on stop (took {elapsed:?})"
    );

    // Positive control: without stop, sleeps the requested duration.
    let never = AtomicBool::new(false);
    let t2 = Instant::now();
    sleep_interruptible(Duration::from_millis(12), &never);
    assert!(
        t2.elapsed() >= Duration::from_millis(10),
        "sleep_interruptible must sleep full duration when stop stays false"
    );
}

/// `BAREMETAL_TEXTURE_SCAN_MBPS=<n>`: the scanner reads at most `n` MiB of title memory a second
/// (300 when unset or empty; 0: as fast as it can, as before; tests keep no limit). Measured on an
/// M5 Max (Series S, lit world, 3 alternating runs each): 442 -> 365 ms a settled world frame,
/// `sync_prepare` ~120 -> ~28 ms. The scanner touches every watched texture's
/// memory each round; on a Mac near its memory limit that keeps pulling the title's cold texture
/// pages back out of the compressor. With a limit, a write to a texture that is neither hot nor
/// blank is seen later (a round takes the watched bytes divided by the rate).
fn sleep_interruptible(total: std::time::Duration, stop: &std::sync::atomic::AtomicBool) {
    const CHUNK: std::time::Duration = std::time::Duration::from_millis(5);
    let mut rem = total;
    while !rem.is_zero() && !stop.load(std::sync::atomic::Ordering::Acquire) {
        let step = rem.min(CHUNK);
        std::thread::sleep(step);
        rem = rem.saturating_sub(step);
    }
}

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
    sleep_interruptible(std::time::Duration::from_nanos(nanos), &SCANNER_STOP);
}

/// For the trace: placements of a description whose copy the host still had, and those of them
/// that found other bytes in memory than the copy was filled from ([`Title::placed_again`]).
static PLACED_AGAIN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Copies up to this size are compared with memory whole when their description is placed
/// again, larger ones by their samples ([`Title::placed_again`]).
const PLACED_WHOLE: usize = 64 << 10;
/// For the trace: how long the scanner's last round took (ms), and its rounds so far.
static SCAN_ROUND: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// `BAREMETAL_TRACE_TEXTURE_SYNC=1`: scanner entries compared and bytes hashed since the last sync line.
static SCAN_SPLIT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Set by [`stop_scanner`] before process exit so the scanner thread exits cleanly instead of
/// reading `PoolTable::maps` while `std::process::exit()` tears down statics.
static SCANNER_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SCANNER_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the background texture scanner thread to exit before process teardown, waiting briefly
/// for an in-flight round to leave `scan_round`.
pub fn stop_scanner() {
    SCANNER_STOP.store(true, std::sync::atomic::Ordering::Release);
    if !SCANNER_RUNNING.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while SCANNER_RUNNING.load(std::sync::atomic::Ordering::Acquire)
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Whether [`stop_scanner`] has been called.
pub fn scanner_stopped() -> bool {
    SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire)
}

fn start_scanner() {
    if SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if SCANNER_RUNNING.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new().name("baremetal texture scan".into()).spawn(|| {
        struct RunningGuard;
        impl Drop for RunningGuard {
            fn drop(&mut self) {
                SCANNER_RUNNING.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _guard = RunningGuard;
        let mut buf = vec![0u8; 1 << 20];
        let mut traced = std::time::Instant::now();
        let (mut counted, mut rounds) = (RoundCount::default(), 0u64);
        while !SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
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
            if SCANNER_STOP.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            rounds += 1;
            SCAN_ROUND[0].store(started.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
            SCAN_ROUND[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
    if spawned.is_err() {
        SCANNER_RUNNING.store(false, std::sync::atomic::Ordering::Release);
    }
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
    /// Part hashes of what the host texture holds (#14, `subresource.rs`).
    parts: subresource::Record,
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
/// Maximum byte size for a single-mip 2D non-RT non-UAV `RGBA8`/`BGRA8` UI bitmap (e.g.
/// Scaleform tooltip) to get a bounded `HOT` probe window and whole-hash check after upload 1.
const UI_BITMAP_PROBE_MAX: usize = 2 * 1024 * 1024;

fn is_ui_rgba_bitmap(info: &TextureInfo) -> bool {
    let desc = &info.layout.desc;
    info.dimension == Dimension::Tex2d
        && info.depth_or_layers == 1
        && desc.mips == 1
        && desc.element_bytes == 4
        && desc.block == 1
        && info.size <= UI_BITMAP_PROBE_MAX
        && !info.render_target()
        && info.flags & UNORDERED_ACCESS == 0
        && matches!(
            format(info.format),
            Some(Format::Rgba8Unorm | Format::Rgba8UnormSrgb | Format::Bgra8Unorm | Format::Bgra8UnormSrgb)
        )
}

fn awaits_first_write(info: &TextureInfo) -> bool {
    let desc = &info.layout.desc;
    (desc.mips == 1 && desc.element_bytes <= 2 && info.flags & UNORDERED_ACCESS == 0)
        || is_ui_rgba_bitmap(info)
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
/// `BAREMETAL_PROBE_BUDGET_US`: override `PROBE_BUDGET` in microseconds (default 400 us).
/// Raising this (e.g. 2000 us) drains newly streamed blank character/world textures ~5x faster
/// under `BAREMETAL_PROBE_ONCE_A_FRAME=1` without paying per-submission probe overhead.
fn probe_budget() -> std::time::Duration {
    static BUDGET: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("BAREMETAL_PROBE_BUDGET_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&us| us > 0)
            .map(|us| std::time::Duration::from_micros(us.clamp(100, 20_000)))
            .unwrap_or(PROBE_BUDGET)
    })
}

/// Skip re-hash when write-watch says clean since last verified probe (`On`/`Check`; else probe).
#[cfg(target_os = "macos")]
mod probe_watch {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    #[derive(Default)]
    struct State {
        /// Last verified-clean probe (`key → serial`).
        clean: FastMap<usize, u64>,
        /// Write-watch page baseline present (`key → serial`), from `TextureState::apply`.
        baseline: FastMap<usize, u64>,
    }

    fn state() -> &'static Mutex<State> {
        static STATE: OnceLock<Mutex<State>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(State::default()))
    }

    static UNIQUE_CHANGED: AtomicU64 = AtomicU64::new(0);
    static COALESCED_DUPS: AtomicU64 = AtomicU64::new(0);
    static WRITE_WATCH_SKIPPED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn stats() -> (u64, u64, u64) {
        (
            UNIQUE_CHANGED.load(Ordering::Relaxed),
            COALESCED_DUPS.load(Ordering::Relaxed),
            WRITE_WATCH_SKIPPED.load(Ordering::Relaxed),
        )
    }

    pub(super) fn take_stats() -> (u64, u64, u64) {
        (
            UNIQUE_CHANGED.swap(0, Ordering::Relaxed),
            COALESCED_DUPS.swap(0, Ordering::Relaxed),
            WRITE_WATCH_SKIPPED.swap(0, Ordering::Relaxed),
        )
    }

    pub(super) fn note_unique_changed() {
        UNIQUE_CHANGED.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_coalesced_dup() {
        COALESCED_DUPS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_write_watch_skipped() {
        WRITE_WATCH_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_baseline(key: usize, serial: u64) {
        state()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .baseline
            .insert(key, serial);
    }

    pub(super) fn mark_clean(key: usize, serial: u64) {
        state()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clean
            .insert(key, serial);
    }

    pub(super) fn clear(key: usize) {
        let mut g = state().lock().unwrap_or_else(|e| e.into_inner());
        g.clean.remove(&key);
        g.baseline.remove(&key);
    }

    pub(super) fn clear_keys(keys: impl IntoIterator<Item = usize>) {
        let mut g = state().lock().unwrap_or_else(|e| e.into_inner());
        for key in keys {
            g.clean.remove(&key);
            // Keep baseline: a write invalidates cleanliness, not the watch itself.
        }
    }

    pub(super) fn is_clean(key: usize, serial: u64) -> bool {
        let g = state().lock().unwrap_or_else(|e| e.into_inner());
        g.clean.get(&key).copied() == Some(serial)
            && g.baseline.get(&key).copied() == Some(serial)
    }

    pub(super) fn is_movie_plane<B: ResourceBackend>(t: &Tracked<B>) -> bool {
        const MIN_MOVIE_PLANE_BYTES: usize = 256 << 10;
        t.partial_rewrites < GLYPH_CACHE_REWRITES
            && t.info.format != 65
            && !t.info.render_target()
            && !t.kept_from_memory()
            && t.info.layout.desc.mips == 1
            && t.info.layout.desc.element_bytes <= 2
            && t.info.flags & UNORDERED_ACCESS == 0
            && t.info.size >= MIN_MOVIE_PLANE_BYTES
    }

    fn watch_armed<B: ResourceBackend>(t: &Tracked<B>, key: usize) -> bool {
        write_watch::mode() == write_watch::Mode::On
            && state()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .baseline
                .get(&key)
                .copied()
                == Some(t.serial)
    }

    fn is_exception<B: ResourceBackend>(t: &Tracked<B>) -> bool {
        t.blank
            || t.uploads == 0
            || t.partial
            || t.is_glyph_cache()
            || t.is_blank_glyph_cache()
            || is_movie_plane(t)
            || (awaits_first_write(&t.info) && t.hot_until == u64::MAX)
            || (t.uploads == 1 && t.hot_until != u64::MAX && is_ui_rgba_bitmap(&t.info))
            || write_watch::TextureState::wants_cpu_path(t)
    }

    pub(super) struct SnapshotGuard<'a> {
        guard: Option<std::sync::MutexGuard<'a, State>>,
    }

    /// Lock `probe_watch` state at most once per snapshot round (zero locks when `Mode != On`).
    pub(super) fn snapshot_guard() -> SnapshotGuard<'static> {
        let guard = if write_watch::mode() == write_watch::Mode::On {
            Some(state().lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        SnapshotGuard { guard }
    }

    impl SnapshotGuard<'_> {
        #[inline]
        pub(super) fn can_skip<B: ResourceBackend>(&self, t: &Tracked<B>, key: usize) -> bool {
            let Some(g) = self.guard.as_ref() else {
                return false;
            };
            if is_exception(t) {
                return false;
            }
            g.baseline.get(&key).copied() == Some(t.serial)
                && g.clean.get(&key).copied() == Some(t.serial)
        }
    }

    pub(super) fn can_skip<B: ResourceBackend>(t: &Tracked<B>, key: usize) -> bool {
        if write_watch::mode() != write_watch::Mode::On || is_exception(t) {
            return false;
        }
        let g = state().lock().unwrap_or_else(|e| e.into_inner());
        g.baseline.get(&key).copied() == Some(t.serial)
            && g.clean.get(&key).copied() == Some(t.serial)
    }

    pub(super) fn note_probe_result<B: ResourceBackend>(
        t: &Tracked<B>,
        key: usize,
        changed: bool,
    ) {
        if changed {
            let mut g = state().lock().unwrap_or_else(|e| e.into_inner());
            g.clean.remove(&key);
            note_unique_changed();
            return;
        }
        if watch_armed(t, key) && !is_exception(t) {
            mark_clean(key, t.serial);
        }
    }
}

/// Time one submission spends probing hot textures, and again blank ones. Native arm64 probes
/// `MIN_SYNC_HOT` (32) hot and blank textures plus all glyph caches well within 400 us, while
/// the background scanner thread continues to watch the rest off the host lock.
const PROBE_BUDGET: std::time::Duration = std::time::Duration::from_micros(400);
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
    probe_hash_checked(memory, at, size, layout, whole, known_partial, scratch).0
}

/// [`probe_hash`] paired with `all_unreadable`: `true` ONLY when `[at, at + size)` had zero
/// overlapping `PoolTable` pages and every `safe_read` sample returned `false`.
fn probe_hash_checked(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    layout: Option<&Layout>,
    whole: bool,
    known_partial: bool,
    scratch: &mut Vec<u8>,
) -> (crate::native::content_hash::Hash, bool) {
    let mut hasher = crate::native::content_hash::Hasher::new();
    let all_unreadable = probe_read_checked(
        memory,
        at,
        size,
        layout,
        whole,
        known_partial,
        scratch,
        |b| {
            hasher.update(b);
        },
    );
    (hasher.finalize(), all_unreadable)
}

/// Volatile 8-byte (then 1-byte) copy out of a live pool mapping held under `PoolTable`'s lock.
///
/// # Safety
/// `src..src + out.len()` must be mapped and readable for the whole call.
unsafe fn copy_volatile(src: *const u8, out: &mut [u8]) {
    let (words, tail) = out.as_chunks_mut::<8>();
    if (src as usize) & 7 == 0 {
        let p = src.cast::<u64>();
        for (i, dst) in words.iter_mut().enumerate() {
            // SAFETY: caller guarantees `src..src + out.len()` is mapped, readable, and 8-byte aligned.
            *dst = unsafe { p.add(i).read_volatile().to_ne_bytes() };
        }
    } else {
        for (i, dst) in words.iter_mut().enumerate() {
            // SAFETY: caller guarantees `src..src + out.len()` is mapped and readable; `[u8; 8]` has alignment 1.
            *dst = unsafe { src.add(i * 8).cast::<[u8; 8]>().read_volatile() };
        }
    }
    let base = words.len() * 8;
    for (j, b) in tail.iter_mut().enumerate() {
        // SAFETY: caller guarantees `src..src + out.len()` is mapped and readable.
        *b = unsafe { src.add(base + j).read_volatile() };
    }
}

#[cfg(test)]
fn read_plain_samples(
    mem: &PoolTable,
    at: usize,
    size: usize,
    offsets: &[usize],
    sample_len: usize,
    scratch: &mut [u8],
    mut seen: impl FnMut(&[u8]) -> std::ops::ControlFlow<()>,
) -> bool {
    mem.with_linear_mapping(at as u64, size as u64, |_, src, _| {
        for &off in offsets {
            let n = sample_len.min(size.saturating_sub(off));
            if n == 0 {
                continue;
            }
            // SAFETY: `with_linear_mapping` guarantees `[src, src + size)` is valid and `off + n <= size`.
            unsafe { copy_volatile(src.add(off), &mut scratch[..n]) };
            if seen(&scratch[..n]).is_break() {
                break;
            }
        }
    })
    .is_some()
}

/// Whether `PROBE_SAMPLE` bytes in the middle (or in the coarsest mips of a mipmapped texture
/// whose fine mips are still unmapped) of the `size` bytes at `at` are not all zero: a blank
/// texture's probe (a few hundred blank textures are probed every submission).
///
/// shortcut: a first write that misses both the middle and the coarse mip samples of a blank
/// texture outside [`TextureInfo::is_alpha_atlas`] (which [`probe_nonzero_whole`] checks once per
/// frame) waits for the scanner; textures written whole or streamed coarse-first are seen at once.
fn probe_nonzero(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    layout: &Layout,
    scratch: &mut Vec<u8>,
) -> bool {
    probe_nonzero_checked(memory, at, size, layout, scratch).0
}

/// [`probe_nonzero`] paired with `all_unreadable` (`true` ONLY when `[at, at + size)` had zero
/// overlapping `PoolTable` pages and every `safe_read` sample returned `false`).
fn probe_nonzero_checked(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    layout: &Layout,
    scratch: &mut Vec<u8>,
) -> (bool, bool) {
    if size == 0 {
        return (false, false);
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
    if scratch.len() < PROBE_SAMPLE {
        scratch.resize(PROBE_SAMPLE, 0);
    }
    #[cfg(target_os = "macos")]
    let plain = super::plain_reads();
    #[cfg(target_os = "macos")]
    if plain
        && let Some(mem) = memory
    {
        let mut found = false;
        if mem.read_probe_samples(at, size, &offsets[..count], PROBE_SAMPLE, scratch, |bytes, _| {
            if bytes.is_some_and(|b| !is_all_zero(b)) {
                found = true;
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        }) {
            return (found, false);
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = memory;
    let mut any_readable = false;
    for &off in &offsets[..count] {
        let n = PROBE_SAMPLE.min(size - off);
        #[cfg(target_os = "macos")]
        let read = (plain && memory.is_some_and(|mem| mem.read_plain(at + off, &mut scratch[..n])))
            || super::safe_read((at + off) as *const u8, &mut scratch[..n]);
        #[cfg(not(target_os = "macos"))]
        let read = super::safe_read((at + off) as *const u8, &mut scratch[..n]);
        if read {
            any_readable = true;
            if !is_all_zero(&scratch[..n]) {
                return (true, false);
            }
        }
    }
    (false, !any_readable && count > 0)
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
fn probe_read_checked(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    layout: Option<&Layout>,
    whole: bool,
    known_partial: bool,
    scratch: &mut Vec<u8>,
    mut seen: impl FnMut(&[u8]),
) -> bool {
    if whole || size <= PROBE_PAGES * PROBE_SAMPLE {
        #[cfg(target_os = "macos")]
        if super::plain_reads() && memory.is_some_and(|mem| visit_plain_l1(mem, at, size, scratch, |b| { seen(b); std::ops::ControlFlow::Continue(()) })) {
            return false;
        }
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
        return false;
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
    #[cfg(target_os = "macos")]
    let plain = super::plain_reads();
    #[cfg(target_os = "macos")]
    if plain
        && let Some(mem) = memory
        && mem.read_probe_samples(at, size, &offsets[..count], PROBE_SAMPLE, scratch, |bytes, n| {
            match bytes {
                Some(b) => seen(b),
                None => {
                    static ZEROS: [u8; PROBE_SAMPLE] = [0u8; PROBE_SAMPLE];
                    seen(&ZEROS[..n]);
                }
            }
            std::ops::ControlFlow::Continue(())
        })
    {
        return false;
    }
    let mut any_readable = false;
    for &off in &offsets[..count] {
        let n = PROBE_SAMPLE.min(size - off);
        #[cfg(target_os = "macos")]
        let read = (plain && memory.is_some_and(|mem| mem.read_plain(at + off, &mut scratch[..n])))
            || super::safe_read((at + off) as *const u8, &mut scratch[..n]);
        #[cfg(not(target_os = "macos"))]
        let read = super::safe_read((at + off) as *const u8, &mut scratch[..n]);
        if read {
            any_readable = true;
        } else {
            scratch[..n].fill(0);
        }
        seen(&scratch[..n]);
    }
    !any_readable && count > 0
}

/// Whether any byte of the `size` bytes at `at` is non-zero (#229, path 3: a blank glyph atlas's
/// first glyph packed near the top misses `probe_nonzero`'s middle sample).
#[cfg(target_os = "macos")]
fn visit_plain_l1(mem: &PoolTable, at: usize, size: usize, scratch: &mut Vec<u8>, on_chunk: impl FnMut(&[u8]) -> std::ops::ControlFlow<()>) -> bool {
    let cap = size.min(super::memory::PLAIN_READ_MAX);
    if scratch.len() < cap { scratch.resize(cap, 0); }
    mem.visit_mapped_plain(at, size, &mut scratch[..cap], on_chunk).is_some()
}

fn probe_nonzero_whole(
    memory: Option<&PoolTable>,
    at: usize,
    size: usize,
    known_partial: bool,
    scratch: &mut Vec<u8>,
) -> bool {
    #[cfg(target_os = "macos")]
    if super::plain_reads() && let Some(mem) = memory {
        let mut found = false;
        if visit_plain_l1(mem, at, size, scratch, |b| {
            if !is_all_zero(b) { found = true; std::ops::ControlFlow::Break(()) } else { std::ops::ControlFlow::Continue(()) }
        }) { return found; }
    }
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
    dirty: &mut FastSet<usize>,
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
            if apply_probe(t, key, None, ProbeSample::Blank(written), false, dirty, &mut whole, &mut spare) {
                blank_written.push(key);
            }
        } else {
            WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE_PROBES[1].fetch_add(t.info.size as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = probe_hash(Some(memory), at, t.info.size, Some(&t.info.layout), true, t.partial, scratch);
            elapsed[0] += t0.elapsed();
            apply_probe(t, key, Some(sync_serial), ProbeSample::Whole(hash), false, dirty, &mut whole, &mut spare);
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
    dirty: &mut FastSet<usize>,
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
    let mut seen = FastSet::default();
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
        if !seen.insert(key) {
            #[cfg(target_os = "macos")]
            probe_watch::note_coalesced_dup();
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
        #[cfg(target_os = "macos")]
        if probe_watch::can_skip(t, key) {
            probe_watch::note_write_watch_skipped();
            if let Some(sync_serial) = hot_serial {
                if t.hot_until <= sync_serial && !t.stay_hot(sync_serial) {
                    t.hot_until = 0;
                    remove(keys, idx, &mut start, wrapped);
                } else {
                    idx += 1;
                }
            } else {
                idx += 1;
            }
            continue;
        }
        probed += 1;
        let at = t.info.memory as usize;
        let sample = if hot_serial.is_some() {
            ProbeSample::Hot(probe_hash(Some(memory), at, t.info.size, Some(&t.info.layout), false, t.partial, scratch))
        } else { ProbeSample::Blank(probe_nonzero(Some(memory), at, t.info.size, &t.info.layout, scratch)) };
        let leave = apply_probe(t, key, hot_serial, sample, false, dirty, &mut whole, &mut spare);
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
    #[cfg(target_os = "macos")]
    HotUnmapped(crate::native::content_hash::Hash),
    Whole(crate::native::content_hash::Hash),
    Blank(bool),
    #[cfg(target_os = "macos")]
    BlankUnmapped,
}

// Shared by the locked reference path and off-lock snapshots: scheduling/backoff is unchanged.
#[allow(clippy::too_many_arguments)]
fn apply_probe<B: ResourceBackend>(
    t: &mut Tracked<B>, key: usize, hot_serial: Option<u64>, sample: ProbeSample,
    write_hinted: bool, dirty: &mut FastSet<usize>, whole: &mut usize, spare: &mut usize,
) -> bool {
    if let Some(sync_serial) = hot_serial {
        if let ProbeSample::Whole(hash) = sample {
            let changed = t.last != Some(hash);
            if changed {
                t.skipped = 0;
                dirty.insert(key);
            } else if t.hot_until <= sync_serial && !t.stay_hot(sync_serial) {
                t.hot_until = 0;
            }
            #[cfg(target_os = "macos")]
            probe_watch::note_probe_result(t, key, changed);
            return t.hot_until == 0;
        }
        let ProbeSample::Hot(sampled) = sample else { return false };
        // Its samples at the last upload (`sync_apply` moves them on).
        let before = t.probe;
        let changed = before != Some(sampled);
        // Under `Mode::Hot`, a confirmed `note_texture_write` hit (`write_hinted`) that missed the
        // 8 sampled pages must still trigger a whole-texture read even on `uploads == 1` or >4 MiB
        // streamed terrain/shoreline textures, otherwise the texture stays placeholder/magenta
        // until the slow background scanner sweeps around.
        let ui_first_write =
            t.uploads == 1 && t.hot_until != u64::MAX && is_ui_rgba_bitmap(&t.info);
        if !changed
            && !t.is_glyph_cache()
            && ((write_hinted && t.uploads >= 1)
                || ui_first_write
                || (t.uploads >= 2 && t.info.size <= PROBE_WHOLE))
        {
            let every = if write_hinted {
                1
            } else if t.sampled_sees_writes {
                WHOLE_EVERY << u32::from(t.unchanged_whole).min(WHOLE_BACKOFF_MAX)
            } else {
                1
            };
            t.skipped = t.skipped.saturating_add(1);
            if t.skipped >= every
                && (write_hinted || !(t.sampled_sees_writes && *spare >= WHOLE_SPARE))
            {
                t.skipped = 0;
                if !write_hinted && t.sampled_sees_writes {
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
        #[cfg(target_os = "macos")]
        probe_watch::note_probe_result(t, key, changed);
        t.hot_until == 0
    } else {
        let ProbeSample::Blank(written) = sample else { return false };
        if written {
            dirty.insert(key);
            t.blank = false;
        }
        #[cfg(target_os = "macos")]
        probe_watch::note_probe_result(t, key, written);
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
        let mut done = std::mem::take(&mut self.back.done_scratch);
        done.clear();
        let backend = &self.host.backend;
        self.back.pending.retain(|(fence, value, keys)| {
            let reached = backend.completed(fence) >= *value;
            if reached {
                done.extend(keys.iter().copied());
            }
            !reached
        });
        if done.is_empty() {
            self.back.done_scratch = done;
            return;
        }
        done.sort_unstable();
        done.dedup();
        let start = std::time::Instant::now();
        for &target in &done {
            self.write_back(target);
        }
        self.stats.copy_back_time += start.elapsed();
        done.clear();
        self.back.done_scratch = done;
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
        let back = &mut self.back;
        if back.tiled_scratch.len() < info.size {
            back.tiled_scratch.resize(info.size, 0);
        }
        let tiled = &mut back.tiled_scratch[..info.size];
        // Preserve title writes and refuse a partial snapshot (which would fill holes with zero).
        if read_into(Some(&pools), info.memory as usize, tiled, t.partial) {
            return;
        }
        // A map never filled from title memory (a render target the GPU writes whole) has no title
        // write to keep, so the GPU's result goes back as the console's GPU would leave it (#22).
        if t.last.is_some() && t.last != Some(crate::native::content_hash::hash(tiled)) {
            return;
        }
        // #14: what title memory holds now, so that only the parts the GPU changed are written.
        let before = subresource::keep_before(info, tiled);
        if let Err(error) = download_completed(
            &self.host.backend,
            &t.texture,
            info,
            tiled,
            &mut back.linear_scratch,
        ) {
            if back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, layout = ?info.layout.desc, %error, "a GPU-written texture was not copied back");
            }
            return;
        }
        let hash = crate::native::content_hash::hash(tiled);
        if t.last == Some(hash) {
            return;
        }
        // What keeps copy-back out of released title memory is the pool mapping: it writes only
        // through `with_linear_mapping` and rechecks the mapping version (#5). XMemAllocDefault's
        // host-heap blocks are never in a pool. With BAREMETAL_TRACE_FREED=1 a copy-back into a
        // range that allocator freed is also logged and skipped (#339).
        if crate::native::freed::overlaps(address, info.size as u64) {
            crate::native::freed::check(address, info.size as u64, "texture copy-back");
            if back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, "a GPU-written texture's copy-back was skipped: its title memory is in a freed range (#339)");
            }
            return;
        }
        let mut bytes = 0;
        let written = pools.with_linear_mapping(address, info.size as u64, |pool, at, version| {
            if !current(pool.id, version) {
                return false;
            }
            // SAFETY: the pool table holds the destination mapping stable for this copy.
            bytes = unsafe { subresource::write_back(before.as_ref(), tiled, at.cast_mut()) };
            true
        });
        if written != Some(true) {
            return;
        }
        // What the host texture holds, so the scanner's sighting of this write uploads nothing.
        t.last = Some(hash);
        self.stats.copied_back += 1;
        self.stats.copied_back_bytes += bytes as u64;
        let cpu = crate::native::cpu_kind::of(address);
        if cpu == Some(crate::native::cpu_kind::Kind::Cached) {
            self.stats.copied_back_cached_bytes += bytes as u64;
        }
        if back.logged.insert(key) {
            tracing::info!(texture = key, ?described, layout = ?info.layout.desc, ?cpu, "a GPU-written texture is copied back into title memory");
        }
    }

    /// A title texture exists. Its host texture is made when a view, a render target or a clear
    /// first names it (most of a title's textures are never used), and filled from title memory
    /// when work next goes to the GPU.
    pub fn texture_created(&mut self, key: usize, info: TextureInfo) {
        self.barrier_owned.remove(&key);
        // An object made at memory a placed view already names ([`Self::alias_placed_late`]).
        let placed = (!is_placed_key(key)
            && (info.format == 42
                || (switch::on(switch::SHARE) && (info.written_kind() || info.render_target()))))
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
            // Re-register in `self.host` if a prior release/alias dropped the host mapping while
            // `Title` still owns the texture, otherwise `mirror_index` stays `mir=none` forever.
            if self.host.texture_at(key).is_none() {
                let live = self.textures.get(&key).map(|t| (t.texture.clone(), &t.info, t.dropped)).or_else(|| {
                    let (owner, info) = self.copies_of.get(&key)?;
                    let t = self.textures.get(owner)?;
                    Some((t.texture.clone(), info, self.host.dropped_count(*owner)))
                });
                if let Some((tex, info, dropped)) = live {
                    self.host.register_texture(key, &tex);
                    if let Some(desc) = info.host_desc_without(dropped) {
                        if desc.format.is_depth() {
                            self.host.register_depth(key, &tex, &desc);
                        } else if desc.render_target {
                            self.host.register_attachable(key);
                        }
                        self.host.set_dropped_levels(key, dropped, desc.mips);
                    }
                    if switch::on(switch::REMIRROR) {
                        self.host.remirror_shown(key);
                    }
                }
            }
            return true;
        }
        let Some(info) = self.pending.remove(&key) else {
            return false;
        };
        let pools = self.host.memory();
        // A texture a GPU copy named at its top level keeps every level ([`Self::full_levels`]).
        let dropped = if self.full.contains(&key) { 0 } else { unmapped_leading_mips(&info, &pools) };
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
            let (sharer_at, sharer_size) = (info.memory as usize, info.size);
            self.copies_of.insert(key, (owner, info));
            let owner_range = self.textures.get(&owner).map(|t| (t.info.memory as usize, t.info.size));
            self.budget.alias_index.insert_sharer(key, owner, sharer_at, sharer_size, owner_range);
            SHARED_TRACE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if switch::on(switch::REMIRROR) {
                self.host.remirror_shown(key);
            }
            return true;
        }
        let tex = match self.host.texture(&desc) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, ?desc, "no host texture");
                return false;
            }
        };
        let host_bytes = match self.host.backend.texture_bytes(&tex) {
            0 => host_texture_bytes(&desc),
            b => b,
        };
        let (tex_at, tex_size) = (info.memory as usize, info.size);
        let lru_eligible = !info.render_target() && !desc.format.is_depth();
        self.at_memory.entry(tex_at).or_default().push(key);
        if let Some(origin) = pool_origin {
            self.at_pool.entry(origin).or_default().push(key);
            self.budget.alias_index.insert_owner(key, tex_at, tex_size);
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
                let pools = self.host.memory();
                watch(|w| {
                    w.entries.insert(key, (info.memory as usize, info.size, true, serial));
                    w.pools.insert(key, pools);
                });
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
        if uploaded_mips == 0 {
            self.host.note_sample_content_unready(key);
        } else {
            self.host.clear_sample_content_unready(key);
        }
        let partial = dropped > info.dropped_levels();
        #[cfg(target_os = "macos")]
        let watch_meta = (!info.written_kind()).then_some((
            info.memory as usize,
            info.size,
            pool_origin,
        ));
        self.textures.insert(
            key,
            Tracked {
                #[cfg(target_os = "macos")]
                write_watch: Default::default(),
                texture: tex,
                info,
                serial,
                last: None,
                parts: Default::default(),
                uploads: 0,
                uploaded_mips,
                hot_until: 0,
                probe: None,
                sampled_sees_writes: false,
                partial_rewrites: 0,
                unchanged_whole: 0,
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
        #[cfg(target_os = "macos")]
        if let Some((base, size, origin)) = watch_meta {
            self.write_audit
                .note_texture(key, base, size, origin, self.textures.len());
        }
        if lru_eligible {
            self.budget.lru.insert(key, self.budget.serial);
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
                // A typeless owner's texture (made R32_UINT, see `TextureInfo::desc`) serves
                // R32_FLOAT views too.
                && o.desc().is_some_and(|d| {
                    d.format == desc.format
                        || o.format == R32_TYPELESS && desc.format == Format::R32Float
                })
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
        let tex = self.textures.get_mut(&key).map(|t| {
            t.used = serial;
            t.texture.clone()
        });
        if tex.is_some() {
            self.budget.touch_lru(key, serial);
        }
        tex
    }

    /// Per-draw readiness of `key`'s `mip` at `live_alias_gen` under `dependency`.
    pub fn sample_mip_content_of(
        &self,
        key: usize,
        mip: u32,
        content_alias_gen: u64,
        live_alias_gen: u64,
        dependency: SampleDependency,
    ) -> SampleMipContent {
        let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
        let Some(t) = self.textures.get(&owner) else {
            return SampleMipContent {
                ready: false,
                incomplete: Some(SampleContentStage::Upload),
            };
        };
        sample_mip_content(
            t.uploaded_mips,
            mip,
            content_alias_gen,
            live_alias_gen,
            dependency,
        )
    }

    /// Act on [`super::list::NativeHeap::sample_entry_ready`] for a sampling bind: force a pending
    /// mirror or queue the shown texture for the upload round the commit already waits. Then consult
    /// [`Self::sample_mip_content_of`] so alias-gen / per-mip upload gaps fail closed too.
    #[cfg(target_os = "macos")]
    pub(crate) fn ensure_sample_entry_ready(
        &mut self,
        heap: &super::list::NativeHeap<B>,
        index: usize,
        stage: &'static str,
    ) {
        if !sample_ready::on() {
            return;
        }
        let live = self.host.memory.generation();
        if matches!(
            heap.sample_entry_ready(index, live),
            Err(SampleContentStage::Upload)
        ) && let Some(key) = heap.shows_at(index)
        {
            let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
            // sync_dirty waits on upload_rounds; queue so this submission attaches the round.
            self.unloaded.insert(owner);
        }
        self.host
            .ensure_sample_entry_ready(heap, index, live, stage);
        if let Some(key) = heap.shows_at(index) {
            self.ensure_sample_mip_content(heap, index, key, live, stage);
        }
    }

    /// Heap + sampled-mip readiness for a shown entry (uploaded_mips and alias gen included).
    #[cfg(target_os = "macos")]
    pub(crate) fn sample_entry_content_ready_at(
        &self,
        heap: &super::list::NativeHeap<B>,
        index: usize,
        live: u64,
        view_first: u32,
        view_min_lod: f32,
        sampler_min_lod: f32,
    ) -> Result<(), SampleContentStage> {
        let Some(key) = heap.shows_at(index) else {
            return heap.sample_entry_ready(index, live);
        };
        let mip = self.sampled_mip_for_key(key, view_first, view_min_lod, sampler_min_lod);
        let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
        let uploaded = self.textures.get(&owner).map(|t| t.uploaded_mips).unwrap_or(0);
        heap.sample_entry_content_ready(index, live, uploaded, self.pool_alias_gen, mip)
    }

    /// Title mip a shown sampling bind will actually hit: sampler/view MinLOD floor, raised to the
    /// first host-kept level after drop/trim. Kill switch off keeps today's mip 0.
    #[cfg(target_os = "macos")]
    fn sampled_mip_for_key(
        &self,
        key: usize,
        view_first: u32,
        view_min_lod: f32,
        sampler_min_lod: f32,
    ) -> u32 {
        if !sample_mip_lod::on() {
            return 0;
        }
        let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
        let dropped = self.textures.get(&owner).map(|t| t.dropped).unwrap_or(0);
        sampled_title_mip(view_first, view_min_lod, sampler_min_lod, dropped)
    }

    /// Act on [`sample_mip_content_of`] for a shown sampling bind: same Alias/Upload/Dependency
    /// actions as the heap path. Checks the sampled title mip (not a hardcoded 0).
    #[cfg(target_os = "macos")]
    fn ensure_sample_mip_content(
        &mut self,
        heap: &super::list::NativeHeap<B>,
        index: usize,
        key: usize,
        live: u64,
        stage: &'static str,
    ) {
        // Sampler/view floors unknown at heap walk: use 0; drop/trim still raises via host_dropped.
        let mip = self.sampled_mip_for_key(key, 0, 0.0, 0.0);
        let content = self.sample_mip_content_of(
            key,
            mip,
            self.pool_alias_gen,
            live,
            SampleDependency::CpuUploaded,
        );
        let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
        let Some(incomplete) = content.incomplete else {
            self.host.clear_sample_content_unready(owner);
            return;
        };
        match incomplete {
            SampleContentStage::Alias => {
                self.host.mirror_index(heap, index);
                sample_ready::note_mip(key, mip, stage, "alias");
            }
            SampleContentStage::Upload => {
                self.unloaded.insert(owner);
                self.host.note_sample_content_unready(owner);
                self.host.queue_sample_upload(key);
                self.host.mirror_index(heap, index);
                sample_ready::note_mip(key, mip, stage, "upload");
            }
            SampleContentStage::Dependency => {
                sample_ready::note_mip(key, mip, stage, "dependency");
            }
        }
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
        let keys = self.try_gpu_detile_keys(keys);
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
            #[cfg(target_os = "macos")]
            let watch_meta = (!t.info.written_kind()).then_some((
                t.info.memory as usize,
                t.info.size,
                t.pool_origin,
            ));
            let is_depth = t.info.desc().is_none_or(|d| d.format.is_depth());
            let is_rt = t.info.render_target();
            let entry = (t.info.memory as usize, t.info.size, true, t.serial);
            #[cfg(target_os = "macos")]
            if let Some((base, size, origin)) = watch_meta {
                self.write_audit
                    .note_texture(target, base, size, origin, self.textures.len());
            }
            if is_depth {
                return;
            }
            if !is_rt {
                self.unloaded.insert(target);
                watch(|w| w.released(target));
            } else {
                let pools = self.host.memory();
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
        if !(o.gpu_written || o.info.written_kind() || o.info.render_target()) {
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
            .filter(|&k| k != key)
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
        {
            t.write_watch = Default::default();
            probe_watch::clear(owner);
        }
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
        self.copy_level_after_texture(key, mip).0
    }

    /// Like [`Self::copy_level`] when `key` was just resolved via [`Self::texture_of`], returning
    /// `(host_level, remade)` so callers reuse the `Rc<B::Texture>` unless `full_levels` replaced
    /// the host texture.
    #[cfg(target_os = "macos")]
    pub(super) fn copy_level_after_texture(&mut self, key: usize, mip: usize) -> (Option<usize>, bool) {
        let dropped = self.host.dropped_count(key);
        if let Some(level) = mip.checked_sub(dropped) {
            return (Some(level), false);
        }
        if self.full_levels(key) {
            return (Some(mip), true);
        }
        let n = LEVEL_COPIES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 || n.is_power_of_two() {
            let owner = self.owner_of(key);
            let described = self.textures.get(&owner).map(|t| (t.info.format, t.info.width, t.info.height, t.info.layout.mips.len(), t.gpu_written));
            tracing::warn!(key = format!("{key:#x}"), mip, dropped, ?described, skipped = n + 1, "skipped a GPU copy into a missing mip level: the host texture could not be remade with every level");
        }
        (None, false)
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
        self.budget.forget_layout(key);
        self.budget.lru.remove(key);
        #[cfg(target_os = "macos")]
        self.budget.unmapped_probe_keys.remove(&key);
        let was_sharer = self.copies_of.remove(&key).map(|(owner, _)| owner);
        if let Some(owner) = was_sharer {
            self.budget.alias_index.remove_sharer(key, owner);
            if !self.budget.alias_index.has_sharers(owner)
                && self.textures.get(&owner).is_some_and(|t| t.pool_origin.is_none())
            {
                self.budget.alias_index.remove_owner(owner);
            }
        }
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
        for &(_, k, _) in &heirs {
            self.shared_by_view.remove(&k);
        }
        for &(_, k, _) in &gone {
            self.shared_by_view.remove(&k);
        }
        // The copy the GPU wrote through this object is a placed view's ([`Self::realize`] shared
        // it): with no object left to write it, it follows title memory again.
        let mut follow = was_sharer.filter(|&o| share && !is_placed_key(key) && is_placed_key(o));
        self.trimmed.remove(&key);
        #[cfg(target_os = "macos")]
        probe_watch::clear(key);
        if let Some(t) = self.textures.remove(&key) {
            self.budget.live = self.budget.live.saturating_sub(t.host_bytes);
            self.budget.alias_index.remove_owner(key);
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
                self.budget.forget_layout(first);
                self.budget.alias_index.remove_sharer(first, key);
                self.budget.alias_index.rebind_owner(key, first);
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
                let heir_size = t.info.size;
                let heir_used = t.used;
                let heir_lru = !t.info.render_target() && t.info.desc().is_some_and(|d| !d.format.is_depth());
                self.budget.live += t.host_bytes;
                self.at_memory.entry(heir_at).or_default().push(first);
                if let Some(origin) = t.pool_origin {
                    self.at_pool.entry(origin).or_default().push(first);
                }
                if t.pool_origin.is_some() || self.budget.alias_index.has_sharers(first) {
                    self.budget.alias_index.insert_owner(first, heir_at, heir_size);
                }
                if heir_lru {
                    self.budget.lru.insert(first, heir_used);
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
                #[cfg(target_os = "macos")]
                let heir_origin = t.pool_origin;
                self.textures.insert(first, t);
                #[cfg(target_os = "macos")]
                self.write_audit
                    .note_texture(first, heir_at, heir_size, heir_origin, self.textures.len());
                if !heirs.is_empty() {
                    for &(_, k, _) in &heirs {
                        self.shared_by_view.insert(k, first);
                    }
                    self.shared.entry(first).or_default().append(&mut heirs);
                }
            } else if !heirs.is_empty() {
                // The first of the views is the texture's from now on, under its own description.
                let (_, placed, info) = heirs.remove(0);
                self.budget.forget_layout(placed);
                let mut t = t;
                t.info = info;
                t.serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                #[cfg(target_os = "macos")]
                { t.write_watch = Default::default(); }
                let placed_at = t.info.memory as usize;
                let placed_size = t.info.size;
                let placed_used = t.used;
                let placed_lru = !t.info.render_target() && t.info.desc().is_some_and(|d| !d.format.is_depth());
                self.budget.live += t.host_bytes;
                self.at_memory.entry(placed_at).or_default().push(placed);
                if let Some(origin) = t.pool_origin {
                    self.at_pool.entry(origin).or_default().push(placed);
                    self.budget.alias_index.insert_owner(placed, placed_at, placed_size);
                }
                if placed_lru {
                    self.budget.lru.insert(placed, placed_used);
                }
                if t.dropped > t.info.dropped_levels() {
                    self.trimmed.insert(placed);
                }
                #[cfg(target_os = "macos")]
                let placed_origin = t.pool_origin;
                self.textures.insert(placed, t);
                #[cfg(target_os = "macos")]
                self.write_audit.note_texture(
                    placed,
                    placed_at,
                    placed_size,
                    placed_origin,
                    self.textures.len(),
                );
                if !heirs.is_empty() {
                    for &(_, k, _) in &heirs {
                        self.shared_by_view.insert(k, placed);
                    }
                    self.shared.entry(placed).or_default().append(&mut heirs);
                }
                follow = Some(placed);
            }
        }
        for (address, placed, _) in gone.into_iter().chain(heirs) {
            self.shared_by_view.remove(&placed);
            if self.textures.contains_key(&placed) || self.copies_of.contains_key(&placed) {
                continue;
            }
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
        if self.host.is_evicted(key) {
            self.host.note_evicted_placed_again();
        }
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
            if self.is_named(k) || !self.holds_only_memory(k, t)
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
            // Allow sharing with live GPU-written placed textures as well as resource objects so
            // a placed SRV over a placed UAV/RT at the same address aliases instead of staying `mir=none`.
            obj = self
                .at_memory
                .get(&(address as usize))
                .into_iter()
                .flatten()
                .copied()
                .filter(|&k| k != key)
                .filter(|k| {
                    self.textures.get(k).is_some_and(|t| {
                        (t.gpu_written || t.info.written_kind() || t.info.render_target())
                            && t.info.shows_placed_wide(info)
                    })
                })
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
        let Some(info) = info
            .filter(|i| object.shows_placed(i) || (switch::on(switch::SHARE) && object.shows_placed_wide(i)))
            .cloned()
        else {
            return;
        };
        self.share_with(address, placed, &info, obj, "placed first");
    }

    /// Placed view `key` (described by `info`) names the host texture of object `obj` from now on.
    fn share_with(&mut self, address: u64, key: usize, info: &TextureInfo, obj: usize, order: &'static str) -> bool {
        let Some(texture) = self.texture_of(obj) else { return false };
        // What the view showed until now goes: a copy of its own, or its share of another object.
        if self.shared_by_view.remove(&key).is_some() {
            for views in self.shared.values_mut() {
                views.retain(|(_, k, _)| *k != key);
            }
            self.shared.retain(|_, views| !views.is_empty());
        }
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
        if let Some(obj_desc) = self.textures.get(&owner).and_then(|t| t.info.host_desc_without(dropped))
            && obj_desc.format.is_depth()
        {
            self.host.register_depth(key, &texture, &obj_desc);
        }
        let levels = self.textures.get(&owner).map_or(0, |t| t.info.layout.mips.len().max(1));
        self.host.set_dropped_levels(key, dropped, levels.saturating_sub(dropped));
        self.shared.entry(obj).or_default().push((address, key, info.clone()));
        self.shared_by_view.insert(key, obj);
        if switch::on(switch::SHARE) || switch::on(switch::REMIRROR) {
            // Entries a shader reaches by an index it computes are in no table: written now.
            self.host.remirror_shown(key);
        }
        let n = PLACED_ALIASED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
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
        self.shared_by_view.get(&key).copied()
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
        let mut keys = FastSet::default();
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
        let keys = self.try_gpu_detile_keys(keys);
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
        // Uploads still running on the helpers may write these textures too: theirs first, from
        // any thread (only the submit thread frees the helpers).
        #[cfg(target_os = "macos")]
        if !jobs.is_empty() {
            join_uploads();
            baremetal_metal::gfx::upload_rounds::wait(baremetal_metal::gfx::upload_rounds::started());
        }
        for batch in batches(jobs) {
            let prepared = prepare(&batch);
            self.sync_apply(prepared);
        }
    }

    /// The textures a submission must read: those not uploaded yet, and those the scanner or
    /// the probes of hot and blank textures found changed.
    pub(super) fn sync_jobs(&mut self) -> Vec<Job> {
        self.sync_jobs_within(Some(probe_budget()))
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

    /// Whether any hot non-glyph single-mip 1-2 byte-per-texel texture (a movie's Y/UV plane) is
    /// actively being rewritten on the CPU. While a movie is playing, `BAREMETAL_PROBE_ONCE_A_FRAME`
    /// must still probe per submission so planes rewritten in place between submissions are not read
    /// mid-decode or a frame late (which tears a frame into horizontal bands from different frames).
    ///
    /// Requires repeated rewrites (`uploads >= 4`) within the last 64 submissions so one-shot
    /// streamed 1-mip R8/R16 world textures (which stay in `hot_keys` for `HOT = 600` submits after
    /// their initial write) do not keep `PROBE_ONCE_A_FRAME` disabled across open-world gameplay.
    #[cfg(target_os = "macos")]
    pub(crate) fn has_active_movie_plane(&self) -> bool {
        const MIN_MOVIE_PLANE_BYTES: usize = 256 << 10;
        const MOVIE_RECENT_SUBMITS: u64 = 16;
        let recent_floor = self
            .sync_serial
            .saturating_add(u64::from(HOT).saturating_sub(MOVIE_RECENT_SUBMITS));
        self.hot_keys.iter().any(|k| {
            self.textures.get(k).is_some_and(|t| {
                // `u64::MAX` means awaiting first rewrite (`uploads == 1`), not an actively decoded movie plane.
                t.hot_until != u64::MAX
                    && t.hot_until > recent_floor
                    && t.uploads >= 4
                    && t.partial_rewrites < GLYPH_CACHE_REWRITES
                    && t.info.format != 65
                    && !t.info.render_target()
                    && !t.kept_from_memory()
                    && t.info.layout.desc.mips == 1
                    && t.info.layout.desc.element_bytes <= 2
                    && t.info.flags & UNORDERED_ACCESS == 0
                    && t.info.size >= MIN_MOVIE_PLANE_BYTES
            })
        })
    }

    /// Whether this submission takes a round of texture probes, and if so books it for `frame`.
    /// Always yes unless `BAREMETAL_PROBE_ONCE_A_FRAME=1`; with it, yes for the first submission
    /// of each presented frame, for every submission before the first frame wait ends (frame 0:
    /// loading screens), and while an active movie plane is being decoded on the CPU; no for the
    /// frame's later submissions, which sync only [`Self::dirty_jobs`]. Asked only where a round
    /// would start, so a submission that cannot start one (the probe worker still busy) leaves the
    /// frame's round to the next submission.
    ///
    /// shortcut: a texture the title rewrites in place is noticed up to a frame late, as with
    /// `BAREMETAL_PROBE_PER_FRAME`; a blank texture streamed in is found by fewer rounds a frame
    /// (one instead of one per submission), so it can show later; the background scanner still
    /// runs.
    #[cfg(target_os = "macos")]
    pub(super) fn take_probe_round(&mut self, frame: u64) -> bool {
        let once = super::ab::Switch::ProbeOnce.enabled(switch::on(switch::PROBE_ONCE_A_FRAME));
        if !once || frame == 0 || self.has_active_movie_plane() {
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
        let probe_spent = [hot - started, hot.elapsed()];
        self.record_probe_time(frame, probe_spent[0] + probe_spent[1]);
        if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
            SyncCost { probe: [probe_spent[0] + glyph_elapsed[0], probe_spent[1] + glyph_elapsed[1]], hot: self.hot_keys.len() as u64, ..Default::default() }.log(self.shared.len());
        }
        let unloaded = std::mem::take(&mut self.unloaded);
        let keys = self.try_gpu_detile_keys(keys_to_sync(&unloaded, &dirty));
        self.jobs(keys)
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
        if self.at_pool.is_empty() && self.copies_of.is_empty() {
            return;
        }
        let pools = self.host.memory();
        let pool_gen = pools.generation();
        if pool_gen == self.pool_alias_gen {
            return;
        }
        let since = std::mem::replace(&mut self.pool_alias_gen, pool_gen);
        let changed = pools.changed_since(since);
        if changed.as_ref().is_some_and(|c| c.is_empty()) {
            return;
        }
        let bounds = changed.as_ref().map(|c| (c[0].0, c[c.len() - 1].1));
        let touched = |info: &TextureInfo| match (&changed, bounds) {
            (None, _) => true,
            (Some(c), Some((c_min, c_max))) => {
                let (a, b) = (info.memory as usize, (info.memory as usize).saturating_add(info.size));
                if b <= c_min || a >= c_max {
                    return false;
                }
                // The first change ending after `a`; it touches when it starts before `b`.
                let i = c.partition_point(|&(_, end)| end <= a);
                c.get(i).is_some_and(|&(start, _)| start < b)
            }
            (Some(_), None) => false,
        };
        let (owner_keys, owners_touched): (Vec<usize>, FastSet<usize>) = match &changed {
            Some(ranges) => {
                let mut cand = std::mem::take(&mut self.budget.alias_index.cand_owners);
                let mut seen = std::mem::take(&mut self.budget.alias_index.cand_seen);
                self.budget.alias_index.owners.query_ranges(ranges, &mut cand, &mut seen);
                let mut with_origin = Vec::new();
                let mut touched_set = FastSet::default();
                for &k in &cand {
                    if let Some(t) = self.textures.get(&k)
                        && touched(&t.info)
                    {
                        touched_set.insert(k);
                        if t.pool_origin.is_some() {
                            with_origin.push(k);
                        }
                    }
                }
                cand.clear();
                seen.clear();
                self.budget.alias_index.cand_owners = cand;
                self.budget.alias_index.cand_seen = seen;
                (with_origin, touched_set)
            }
            None => {
                let mut with_origin = Vec::new();
                let mut touched_set = FastSet::default();
                for (&k, t) in &self.textures {
                    if t.pool_origin.is_some() {
                        with_origin.push(k);
                        touched_set.insert(k);
                    } else if self.budget.alias_index.has_sharers(k) {
                        touched_set.insert(k);
                    }
                }
                (with_origin, touched_set)
            }
        };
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
                } else if !self.budget.alias_index.has_sharers(key) {
                    self.budget.alias_index.remove_owner(key);
                }
                let (invalidate, size) = {
                    let tex = self.textures.get_mut(&key).expect("listed");
                    tex.pool_origin = new_origin;
                    let size = tex.info.size;
                    // Had pool pages, now different/none: host mips belong to the old pages.
                    let invalidate = old_origin.is_some()
                        && !tex.kept_from_memory()
                        && !tex.info.render_target();
                    if invalidate {
                        (tex.last, tex.probe, tex.uploads, tex.uploaded_mips) = (None, None, 0, 0);
                        (tex.hot_until, tex.blank, tex.sampled_sees_writes, tex.unchanged_whole, tex.skipped) =
                            (0, false, false, 0, 0);
                    }
                    (invalidate, size)
                };
                if invalidate {
                    self.hot_keys.retain(|&k| k != key);
                    self.blank_keys.retain(|&k| k != key);
                    watch(|w| w.released(key));
                    self.unloaded.insert(key);
                    // Remirror heap-Ok path consults this; sample_entry_ready alone would slip.
                    self.host.note_sample_content_unready(key);
                }
                #[cfg(target_os = "macos")]
                self.write_audit.note_pool_origin(key, new_origin, size);
                #[cfg(not(target_os = "macos"))]
                let _ = size;
            }
        }
        // A share is checked again when its own range or its owner's changed.
        let stale: Vec<(usize, usize, TextureInfo)> = match &changed {
            Some(ranges) => {
                if self.copies_of.is_empty() {
                    Vec::new()
                } else {
                    let mut cand = std::mem::take(&mut self.budget.alias_index.cand_sharers);
                    let mut seen = std::mem::take(&mut self.budget.alias_index.cand_seen);
                    self.budget.alias_index.sharers.query_ranges(ranges, &mut cand, &mut seen);
                    for &owner in &owners_touched {
                        for &sharer in self.budget.alias_index.sharers_of(owner) {
                            if seen.insert(sharer) {
                                cand.push(sharer);
                            }
                        }
                    }
                    let mut out = Vec::new();
                    for &key in &cand {
                        let Some(&(owner, ref info)) = self.copies_of.get(&key) else { continue };
                        let Some(owner_t) = self.textures.get(&owner) else { continue };
                        if info.memory == owner_t.info.memory {
                            continue;
                        }
                        let owner_moved = owners_touched.contains(&owner)
                            || (owner_t.pool_origin.is_none() && touched(&owner_t.info));
                        if !owner_moved && !touched(info) {
                            continue;
                        }
                        let still_aliased = owner_t.pool_origin.is_some()
                            && info.pool_origin(&pools) == owner_t.pool_origin;
                        if !still_aliased {
                            out.push((key, owner, info.clone()));
                        }
                    }
                    cand.clear();
                    seen.clear();
                    self.budget.alias_index.cand_sharers = cand;
                    self.budget.alias_index.cand_seen = seen;
                    out
                }
            }
            None => self
                .copies_of
                .iter()
                .filter_map(|(&key, (owner, info))| {
                    let owner_t = self.textures.get(owner)?;
                    if info.memory == owner_t.info.memory {
                        return None;
                    }
                    let still_aliased = owner_t.pool_origin.is_some()
                        && info.pool_origin(&pools) == owner_t.pool_origin;
                    (!still_aliased).then(|| (key, *owner, info.clone()))
                })
                .collect(),
        };
        for (key, owner, info) in stale {
            self.copies_of.remove(&key);
            self.budget.alias_index.remove_sharer(key, owner);
            if !self.budget.alias_index.has_sharers(owner)
                && self.textures.get(&owner).is_some_and(|t| t.pool_origin.is_none())
            {
                self.budget.alias_index.remove_owner(owner);
            }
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
            let prev = self.trimmed_pool_gen;
            self.trimmed_pool_gen = pool_gen;
            let changed = (prev > 0 && prev < pool_gen)
                .then(|| pools.changed_since(prev))
                .flatten();
            match changed {
                Some(ranges) => {
                    for &key in &self.trimmed {
                        if self.full.contains(&key) {
                            self.trimmed_queue.push(key);
                        } else if let Some(t) = self.textures.get(&key) {
                            let lo = t.info.memory as usize;
                            let hi = lo.saturating_add(t.info.size);
                            let idx = ranges.partition_point(|&(_, end)| end <= lo);
                            if ranges.get(idx).is_some_and(|&(start, _)| start < hi) {
                                self.trimmed_queue.push(key);
                            }
                        }
                    }
                }
                None => {
                    self.trimmed_queue = self.trimmed.iter().copied().collect();
                }
            }
        }
        let keys = self
            .trimmed_queue
            .split_off(self.trimmed_queue.len().saturating_sub(TRIMMED_CHECKS));
        for key in keys {
            let Some((new_dropped, floor, new_desc)) = self.textures.get(&key).and_then(|t| {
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

    fn begin_sync(&mut self) -> FastSet<usize> {
        #[cfg(target_os = "macos")]
        let _begin = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncBegin);
        self.sync_serial = self.sync_serial.wrapping_add(1);
        self.trace_unmapped_levels();
        {
            #[cfg(target_os = "macos")]
            let _t = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncPoolAliases);
            self.refresh_pool_aliases();
        }
        self.upgrade_trimmed_textures();
        self.release_placed();
        for key in self.host.take_wanted() {
            self.realize(key);
        }
        let timed = lock_traced();
        let t = std::time::Instant::now();
        #[cfg(target_os = "macos")]
        let _budget = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncBudget);
        self.keep_to_budget();
        let t = sync_phase(timed, 1, t);
        self.give_up_covered();
        self.trim_heap_reads();
        sync_phase(timed, 2, t);
        #[cfg(target_os = "macos")]
        drop(_budget);
        self.stale_audit();
        let dirty = watch(|w| std::mem::take(&mut w.dirty));
        #[cfg(target_os = "macos")]
        let dirty = {
            let mut dirty = dirty;
            self.collect_texture_writes(&mut dirty);
            // A write-watch hit (or scanner dirty mark) invalidates the clean-probe skip.
            probe_watch::clear_keys(dirty.iter().copied());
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
        #[cfg(target_os = "macos")]
        let _snapshot = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncSnapshot);
        let serial = self.sync_serial;
        let pools = self.host.memory();
        let pool_gen = pools.generation();
        self.budget.sync_unmapped_probes(&pools, pool_gen, frame);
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
                    at: t.info.memory as usize, size: t.info.size, layout: self.budget.layout_for(key, &t.info.layout),
                    partial: t.partial, blank: t.blank,
                    priority: true, write_hinted: false,
                });
            }
            if frame != 0 && !glyphs.is_empty() {
                self.glyph_probe_frame = frame;
            }
        }
        let budget = self.round_probe_budget(frame, probe_budget());
        let cap = if budget.is_zero() { MIN_SYNC_HOT } else { PROBE_JOBS };
        let urgent_keys = self.write_audit.drain_urgent(cap.min(64));
        let mut cool_hot = FastSet::default();
        let watch_guard = probe_watch::snapshot_guard();
        let mut fresh_cursor = self.fresh_cursor;
        let mut snapshot = |keys: &[usize], cursor: usize, hot: bool| -> Vec<ProbeJob> {
            if keys.is_empty() && !(hot && !urgent_keys.is_empty()) {
                return Vec::new();
            }
            let mut out = Vec::new();
            let mut seen = FastSet::default();
            // 1. Highest priority: textures that actually received a `note_texture_write` hit
            // under `Mode::Hot` (DirectStorage / file I/O / memcpy over recycled pool memory).
            if hot && !urgent_keys.is_empty() {
                for &key in &urgent_keys {
                    if out.len() >= cap {
                        break;
                    }
                    if glyph_visited[..glyph_count].contains(&key) {
                        continue;
                    }
                    let Some(t) = self.textures.get(&key) else {
                        continue;
                    };
                    if t.kept_from_memory() || !seen.insert(key) {
                        continue;
                    }
                    out.push(ProbeJob {
                        key,
                        serial: t.serial,
                        last: t.last,
                        uploads: t.uploads,
                        at: t.info.memory as usize,
                        size: t.info.size,
                        layout: self.budget.layout_for(key, &t.info.layout),
                        partial: t.partial,
                        blank: t.blank,
                        priority: true,
                        write_hinted: true,
                    });
                }
            }
            // 2. Rotate through newly-streamed textures (`uploads <= 1`) at the tail of `hot_keys`
            // (bounded to 32 per round via `fresh_cursor`) so placeholder-filled terrain/shoreline
            // textures upload promptly without letting unchanged `uploads == 1` entries permanently
            // monopolize a tight `hot` probe budget or starve `hot_cursor` round-robin.
            if hot && !keys.is_empty() {
                let tail_start = keys.len().saturating_sub(256);
                let tail = &keys[tail_start..];
                let tail_len = tail.len();
                let fresh_limit = out.len().saturating_add(cap.min(32)).min(cap);
                let start_off = fresh_cursor % tail_len;
                let mut scanned = 0usize;
                for step in 0..tail_len {
                    if out.len() >= fresh_limit {
                        break;
                    }
                    scanned = step + 1;
                    // Walk newest-first starting from `start_off` within the tail window.
                    let rev_idx = (start_off + step) % tail_len;
                    let key = tail[tail_len - 1 - rev_idx];
                    if glyph_visited[..glyph_count].contains(&key) {
                        continue;
                    }
                    let Some(t) = self.textures.get(&key) else {
                        continue;
                    };
                    if t.uploads > 1 || watch_guard.can_skip(t, key) || !seen.insert(key) {
                        continue;
                    }
                    out.push(ProbeJob {
                        key,
                        serial: t.serial,
                        last: t.last,
                        uploads: t.uploads,
                        at: t.info.memory as usize,
                        size: t.info.size,
                        layout: self.budget.layout_for(key, &t.info.layout),
                        partial: t.partial,
                        blank: t.blank,
                        priority: true,
                        write_hinted: false,
                    });
                }
                fresh_cursor = (start_off + scanned) % tail_len;
            }
            if keys.is_empty() {
                return out;
            }
            let start = cursor % keys.len();
            for step in 0..keys.len() {
                if out.len() >= cap {
                    break;
                }
                let key = keys[(start + step) % keys.len()];
                if glyph_visited[..glyph_count].contains(&key) {
                    continue;
                }
                if !seen.insert(key) {
                    probe_watch::note_coalesced_dup();
                    continue;
                }
                let Some(t) = self.textures.get(&key) else {
                    continue;
                };
                if self.budget.is_unmapped_probe(key, pool_gen, frame) {
                    continue;
                }
                if watch_guard.can_skip(t, key) {
                    probe_watch::note_write_watch_skipped();
                    if hot && t.hot_until <= serial {
                        cool_hot.insert(key);
                    }
                    continue;
                }
                out.push(ProbeJob {
                    key,
                    serial: t.serial,
                    last: t.last,
                    uploads: t.uploads,
                    at: t.info.memory as usize,
                    size: t.info.size,
                    layout: self.budget.layout_for(key, &t.info.layout),
                    partial: t.partial,
                    blank: t.blank,
                    priority: false,
                    write_hinted: false,
                });
            }
            out
        };
        let hot_round = snapshot(&self.hot_keys, self.hot_cursor, true);
        let blank_round = snapshot(&self.blank_keys, self.blank_cursor, false);
        self.fresh_cursor = fresh_cursor;
        if !cool_hot.is_empty() {
            let mut drop = FastSet::default();
            for &key in &cool_hot {
                let Some(t) = self.textures.get_mut(&key) else {
                    drop.insert(key);
                    continue;
                };
                if !t.stay_hot(serial) {
                    t.hot_until = 0;
                    drop.insert(key);
                }
            }
            if !drop.is_empty() {
                self.hot_keys.retain(|k| !drop.contains(k));
                if self.hot_keys.is_empty() {
                    self.hot_cursor = 0;
                } else {
                    self.hot_cursor %= self.hot_keys.len();
                }
            }
        }
        let jobs = ProbeJobs {
            memory: self.host.memory(),
            serial,
            frame,
            budget,
            glyphs,
            rounds: [hot_round, blank_round],
        };
        (initial, jobs)
    }

    /// Blank-only drip for submissions skipped by `PROBE_ONCE_A_FRAME` (`PROBE_BLANK_EVERY_SUBMIT`).
    /// Shares `PROBE_BUDGET_US` via `round_probe_budget` so it cannot dump `PROBE_JOBS` every submit.
    #[cfg(target_os = "macos")]
    pub(super) fn blank_probe_jobs(&mut self) -> (Vec<Job>, Option<ProbeJobs>) {
        static BLANK_EVERY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *BLANK_EVERY
            .get_or_init(|| std::env::var("BAREMETAL_PROBE_BLANK_EVERY_SUBMIT").as_deref() != Ok("0"));
        let dirty = self.begin_sync();
        let unloaded = std::mem::take(&mut self.unloaded);
        let initial = self.jobs(keys_to_sync(&unloaded, &dirty));
        let has_urgent = self.write_audit.has_urgent();
        if (!on || self.blank_keys.is_empty()) && !has_urgent {
            return (initial, None);
        }
        let frame = crate::frame::current();
        let serial = self.sync_serial;
        let pools = self.host.memory();
        let pool_gen = pools.generation();
        self.budget.sync_unmapped_probes(&pools, pool_gen, frame);
        let budget = self.round_probe_budget(frame, probe_budget());
        let cap = blank_every_submit_cap(budget);
        // Also drain confirmed `Mode::Hot` write-watch hits during non-primary submits so streaming
        // bursts (shoreline/terrain) upload within the same frame under `PROBE_ONCE_A_FRAME=1`.
        let urgent: Vec<ProbeJob> = if has_urgent {
            self.write_audit
                .drain_urgent(MIN_SYNC_HOT)
                .into_iter()
                .filter_map(|key| {
                    let t = self.textures.get(&key)?;
                    if t.kept_from_memory() {
                        return None;
                    }
                    Some(ProbeJob {
                        key,
                        serial: t.serial,
                        last: t.last,
                        uploads: t.uploads,
                        at: t.info.memory as usize,
                        size: t.info.size,
                        layout: self.budget.layout_for(key, &t.info.layout),
                        partial: t.partial,
                        blank: t.blank,
                        priority: true,
                        write_hinted: true,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let blank: Vec<ProbeJob> = if on && !self.blank_keys.is_empty() {
            let len = self.blank_keys.len();
            self.blank_keys
                .iter()
                .cycle()
                .skip(self.blank_cursor % len)
                .take(len)
                .filter_map(|key| {
                    let t = self.textures.get(key)?;
                    if !t.blank
                        || t.kept_from_memory()
                        || self.budget.is_unmapped_probe(*key, pool_gen, frame)
                    {
                        return None;
                    }
                    Some(ProbeJob {
                        key: *key,
                        serial: t.serial,
                        last: t.last,
                        uploads: t.uploads,
                        at: t.info.memory as usize,
                        size: t.info.size,
                        layout: self.budget.layout_for(*key, &t.info.layout),
                        partial: t.partial,
                        blank: t.blank,
                        priority: false,
                        write_hinted: false,
                    })
                })
                .take(cap)
                .collect()
        } else {
            Vec::new()
        };
        if urgent.is_empty() && blank.is_empty() {
            return (initial, None);
        }
        let jobs = ProbeJobs {
            memory: self.host.memory(),
            serial,
            frame,
            budget,
            glyphs: Vec::new(),
            rounds: [urgent, blank],
        };
        (initial, Some(jobs))
    }

    /// Reject results if release/replacement, an upload/copy-back, or GPU ownership intervened.
    #[cfg(target_os = "macos")]
    pub(super) fn apply_probes(&mut self, results: ProbeResults) -> Vec<Job> {
        self.record_probe_time(results.frame, results.elapsed[0] + results.elapsed[1]);
        if !results.unvisited_urgent.is_empty() {
            self.write_audit.requeue_urgent(&results.unvisited_urgent);
        }
        let mut dirty = FastSet::default();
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
                    if apply_probe(t, job.key, None, sample, false, &mut dirty, &mut whole, &mut spare) {
                        blank_written.push(job.key);
                    }
                } else {
                    apply_probe(t, job.key, Some(results.serial), sample, false, &mut dirty, &mut whole, &mut spare);
                }
            }
            if !self.glyph_keys.is_empty()
                && let Some(pos) = last_glyph.and_then(|last| self.glyph_keys.iter().position(|&k| k == last))
            {
                self.glyph_cursor = (pos + 1) % self.glyph_keys.len();
            }
            remove_from_round(&mut self.blank_keys, &mut self.blank_cursor, &blank_written);
        }
        let pools = self.host.memory();
        let cur_pool_gen = pools.generation();
        self.budget.sync_unmapped_probes(&pools, cur_pool_gen, results.frame);
        let mut since_probe: Option<Option<Vec<(usize, usize)>>> = None;
        for (round, entries) in results.rounds.into_iter().enumerate() {
            let mut last_rr = None;
            let mut remove = FastSet::default();
            let mut deferred_urgent = Vec::new();
            let (mut whole, mut spare) = (0, 0);
            let mut iter = entries.into_iter().enumerate();
            while let Some((visited, (job, sample))) = iter.next() {
                if visited >= MIN_SYNC_HOT && whole >= WHOLE_BUDGET {
                    if job.write_hinted {
                        deferred_urgent.push(job.key);
                    }
                    for (_, (rest, _)) in iter {
                        if rest.write_hinted {
                            deferred_urgent.push(rest.key);
                        }
                    }
                    break;
                }
                if !job.priority {
                    last_rr = Some(job.key);
                }
                let Some(t) = self.textures.get_mut(&job.key).filter(|t| job.current(t)) else {
                    #[cfg(target_os = "macos")]
                    baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeStale, 1);
                    continue;
                };
                let (sample, unmapped_sample) = match sample {
                    ProbeSample::BlankUnmapped => (ProbeSample::Blank(false), true),
                    ProbeSample::HotUnmapped(h) => (ProbeSample::Hot(h), true),
                    other => (other, false),
                };
                if apply_probe(
                    t,
                    job.key,
                    (round == 0).then_some(results.serial),
                    sample,
                    job.write_hinted,
                    &mut dirty,
                    &mut whole,
                    &mut spare,
                ) {
                    remove.insert(job.key);
                } else if unmapped_sample && !dirty.contains(&job.key) {
                    let still_unmapped = if cur_pool_gen == results.mem_gen {
                        true
                    } else if results.mem_gen < cur_pool_gen {
                        since_probe
                            .get_or_insert_with(|| pools.changed_since(results.mem_gen))
                            .as_deref()
                            .is_some_and(|changed| !range_overlaps_changed(job.at, job.size, changed))
                    } else {
                        false
                    };
                    if still_unmapped && results.frame != 0 {
                        self.budget.note_unmapped_probe(
                            job.key,
                            job.at,
                            job.size,
                            results.frame,
                            &pools,
                            cur_pool_gen,
                        );
                    }
                }
            }
            if !deferred_urgent.is_empty() {
                self.write_audit.requeue_urgent(&deferred_urgent);
            }
            let (keys, cursor) = if round == 0 { (&mut self.hot_keys, &mut self.hot_cursor) }
                else { (&mut self.blank_keys, &mut self.blank_cursor) };
            // Advance the round-robin cursor only from round-robin entries so prepended urgent or
            // tail-fresh priority jobs never snap `hot_cursor` away from its round-robin position.
            let resume = last_rr.and_then(|last| keys.iter().position(|k| *k == last)).map(|i| i + 1);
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

    /// Attempts GPU compute detiling directly from the zero-copy shared pool buffer for eligible
    /// persistent thin-2D textures (`>= 16 KiB`, non-partial, non-depth, non-linear). Any texture
    /// that is ineligible, tiny, partially unmapped, or declined by the backend is returned in the
    /// residual key list for the CPU NEON `prepare` + `replaceRegion` path.
    fn try_gpu_detile_keys(&mut self, keys: Vec<usize>) -> Vec<usize> {
        if !B::DETILE_FROM_POOL || keys.is_empty() {
            return keys;
        }
        const CHUNK: usize = 64 * 1024;
        let pools = self.host.memory();
        let mut remaining = Vec::new();
        let mut read = Vec::new();
        let mut first_baked = Vec::new();
        if self.probe_buf.len() < CHUNK {
            self.probe_buf.resize(CHUNK, 0);
        }

        for key in keys {
            let Some((mem_addr, size, format, dimension, last, uploaded_mips, skip, has_sub_base, record_watch_baseline)) = ({
                let Some(t) = self.textures.get(&key) else {
                    continue;
                };
                if t.kept_from_memory() || t.info.desc().is_some_and(|d| d.format.is_depth()) {
                    continue;
                }
                #[cfg(target_os = "macos")]
                let wants_watch_cpu = write_watch::TextureState::wants_cpu_path(t);
                #[cfg(not(target_os = "macos"))]
                let wants_watch_cpu = false;
                #[cfg(target_os = "macos")]
                let record_watch_baseline = write_watch::TextureState::wants_baseline(t);
                #[cfg(not(target_os = "macos"))]
                let record_watch_baseline = false;
                let skip = self.host.dropped_count(key);
                let sub_base = subresource::base(t, skip);
                let eligible = !t.partial
                    && !wants_watch_cpu
                    && !matches!(sub_base, Some(Some(_)))
                    && t.pool_origin.is_some()
                    && t.info.size >= GPU_DETILE_MIN_BYTES
                    && t.info.dimension == Dimension::Tex2d
                    && t.info.layout.desc.samples == 1
                    && !t.info.layout.thick
                    && t.info.layout.desc.swizzle != baremetal_formats::texture::Swizzle::LINEAR
                    && t.info.layout.addressable()
                    && t.info.width == t.info.layout.desc.width
                    && t.info.height == t.info.layout.desc.height;
                if !eligible {
                    remaining.push(key);
                    continue;
                }
                Some((
                    t.info.memory as u64,
                    t.info.size,
                    t.info.format,
                    t.info.dimension,
                    t.last,
                    t.uploaded_mips,
                    skip,
                    sub_base.is_some(),
                    record_watch_baseline,
                ))
            }) else {
                continue;
            };

            let layout = self.budget.layout_for(key, &self.textures[&key].info.layout);
            let scratch = &mut self.probe_buf;
            let scanned = pools.with_linear_mapping(mem_addr, size as u64, |pool, base, _| {
                if pool.base == 0 {
                    return None;
                }
                // Compute sampled probe hash using the exact same offsets as `probe_hash`.
                let probe = {
                    let mut hasher = crate::native::content_hash::Hasher::new();
                    if size <= PROBE_PAGES * PROBE_SAMPLE {
                        for off in (0..size).step_by(CHUNK) {
                            let n = CHUNK.min(size - off);
                            // SAFETY: `with_linear_mapping` holds `base..base + size` mapped.
                            unsafe { copy_volatile(base.add(off), &mut scratch[..n]) };
                            hasher.update(&scratch[..n]);
                        }
                    } else {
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
                        if layout.mips.len() > 1 {
                            for mip in 0..layout.mips.len() as u32 {
                                if let Some(off) = mip_sample_offset(&layout, size, mip) {
                                    push(off);
                                }
                            }
                        }
                        for &off in &offsets[..count] {
                            let n = PROBE_SAMPLE.min(size - off);
                            // SAFETY: `off + n <= size` within live linear mapping.
                            unsafe { copy_volatile(base.add(off), &mut scratch[..n]) };
                            hasher.update(&scratch[..n]);
                        }
                    }
                    hasher.finalize()
                };

                // Stream whole-texture hash + blank check (+ optional write-watch page baseline)
                // through L1-sized scratch (zero extra reads).
                let mut whole_hasher = crate::native::content_hash::Hasher::new();
                #[cfg(target_os = "macos")]
                let mut watch_pages = record_watch_baseline
                    .then(|| Vec::with_capacity(size.div_ceil(write_watch::HASH_CHUNK)));
                #[cfg(not(target_os = "macos"))]
                let _ = record_watch_baseline;
                let mut blank = true;
                for off in (0..size).step_by(CHUNK) {
                    let n = CHUNK.min(size - off);
                    // SAFETY: `off + n <= size` within live linear mapping.
                    unsafe { copy_volatile(base.add(off), &mut scratch[..n]) };
                    whole_hasher.update(&scratch[..n]);
                    #[cfg(target_os = "macos")]
                    if let Some(pages) = watch_pages.as_mut() {
                        pages.extend(
                            scratch[..n]
                                .chunks(write_watch::HASH_CHUNK)
                                .map(crate::native::content_hash::hash),
                        );
                    }
                    if blank && !is_all_zero(&scratch[..n]) {
                        blank = false;
                    }
                }
                let hash = whole_hasher.finalize();
                let changed = last != Some(hash);
                if !changed {
                    return Some((probe, hash, false, None, None, None));
                }

                let fresh_parts = if has_sub_base {
                    subresource::Parts::of(&layout, dimension, size).map(|parts| {
                        let mut whole = vec![0u8; size];
                        // SAFETY: `base..base + size` is held mapped by `with_linear_mapping`.
                        unsafe { copy_volatile(base, &mut whole) };
                        (skip, parts.hash(&whole))
                    })
                } else {
                    None
                };

                #[cfg(not(target_os = "macos"))]
                let watch_pages: Option<Vec<crate::native::content_hash::Hash>> = None;

                if blank && uploaded_mips == 0 {
                    return Some((probe, hash, true, fresh_parts, watch_pages, Some((None, 0u32))));
                }

                let plan = build_detile_plan(
                    &layout,
                    dimension,
                    format,
                    size,
                    uploaded_mips,
                    skip,
                    !blank,
                    |start, end| {
                        let mut pos = start;
                        while pos < end {
                            let n = CHUNK.min(end - pos);
                            // SAFETY: `pos + n <= size` within live linear mapping.
                            unsafe { copy_volatile(base.add(pos), &mut scratch[..n]) };
                            if !is_all_zero(&scratch[..n]) {
                                return false;
                            }
                            pos += n;
                        }
                        true
                    },
                )?;
                Some((probe, hash, blank, fresh_parts, watch_pages, Some((Some(plan.0), plan.1))))
            })
            .flatten();

            let Some((probe, hash, blank, fresh_parts, watch_pages, upload_work)) = scanned else {
                remaining.push(key);
                continue;
            };

            let Some((maybe_plan, detiled_mips)) = upload_work else {
                // Content unchanged since last upload.
                if let Some(t) = self.textures.get_mut(&key) {
                    t.skipped = 0;
                    t.probe.replace(probe);
                    if t.sampled_sees_writes {
                        t.unchanged_whole = t.unchanged_whole.saturating_add(1);
                    } else {
                        t.sampled_sees_writes = true;
                    }
                    let entry = (t.info.memory as usize, t.info.size, t.info.render_target(), t.serial);
                    if !t.kept_from_memory() {
                        read.push((key, entry, hash));
                    }
                    #[cfg(target_os = "macos")]
                    t.write_watch.clear_applied_hints();
                }
                continue;
            };

            if let Some(plan) = maybe_plan {
                // Re-check single-pool residency right before `host.resolve` so we never fall
                // through into `NativeHost::span` (transient buffer copy) for a remapped/partial
                // texture, and skip `resolve` altogether for unchanged or blank textures.
                if pools.resolve(mem_addr, size as u64).is_none() {
                    remaining.push(key);
                    continue;
                }
                let Ok((pool_buf, title_ptr)) = self.host.resolve(mem_addr, size as u64) else {
                    remaining.push(key);
                    continue;
                };
                let Some(tex) = self.textures.get(&key).map(|t| t.texture.clone()) else {
                    continue;
                };
                if !self.host.backend.detile_from_pool(&pool_buf, title_ptr, &tex, &plan) {
                    remaining.push(key);
                    continue;
                }
            } else {
                crate::native::dropped_work::ZERO_TEXTURE_READS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }

            let Some(t) = self.textures.get_mut(&key) else {
                continue;
            };
            #[cfg(target_os = "macos")]
            if let Some(pages) = watch_pages {
                self.write_audit.compared(t.uploads > 0, false);
                let covered = write_watch::TextureState::apply(
                    t,
                    write_watch::Comparison::baseline_only(pages),
                    hash,
                    blank,
                );
                probe_watch::note_baseline(key, t.serial);
                watch(|w| {
                    if covered {
                        w.event_covered.insert(key);
                    } else {
                        w.event_covered.remove(&key);
                    }
                });
            }
            #[cfg(not(target_os = "macos"))]
            let _ = watch_pages;
            t.partial = false;
            t.skipped = 0;
            let entry = (t.info.memory as usize, t.info.size, t.info.render_target(), t.serial);
            let sampled = t.probe.replace(probe);
            t.unchanged_whole = 0;
            if let Some(sampled) = sampled {
                t.sampled_sees_writes = sampled != probe;
            }
            if !t.info.render_target() {
                if blank && !t.blank {
                    self.blank_keys.push(key);
                } else if !blank && t.uploads > 0 {
                    if sampled.is_some() && !t.sampled_sees_writes {
                        t.partial_rewrites = t.partial_rewrites.saturating_add(1);
                    }
                    if t.hot_until == 0 {
                        self.hot_keys.push(key);
                    }
                    t.hot_until = self.sync_serial.wrapping_add(u64::from(HOT));
                } else if !blank && awaits_first_write(&t.info) {
                    if t.hot_until == 0 {
                        self.hot_keys.push(key);
                    }
                    t.hot_until = if is_ui_rgba_bitmap(&t.info) {
                        self.sync_serial.wrapping_add(u64::from(HOT)).max(1)
                    } else {
                        u64::MAX
                    };
                }
                t.blank = blank;
            }
            self.barrier_mapped.remove(&key);
            t.parts = subresource::Record::after(fresh_parts, hash, true);
            t.last = Some(hash);
            let first_upload = t.uploads == 0;
            t.uploads += 1;
            self.stats.detiles += 1;
            if !t.info.render_target() && t.info.flags & UNORDERED_ACCESS == 0 {
                t.uploaded_mips = if blank { 0 } else { t.uploaded_mips | detiled_mips };
                if t.uploaded_mips != 0 {
                    self.host.clear_sample_content_unready(key);
                } else {
                    self.host.note_sample_content_unready(key);
                }
            }
            if first_upload {
                first_baked.push(key);
            }
            if (t.is_glyph_cache() || t.is_blank_glyph_cache()) && !self.glyph_keys.contains(&key) {
                self.glyph_keys.push(key);
            }
            if !t.kept_from_memory() {
                read.push((key, entry, hash));
            }
        }

        if !read.is_empty() {
            watch(|w| {
                for (key, entry, hash) in read {
                    let (_, _, target, serial) = entry;
                    let watch_entry = if target {
                        w.entries.get(&key).is_some_and(|e| e.3 == serial)
                    } else {
                        w.entries.entry(key).or_insert(entry).3 == serial
                    };
                    if watch_entry {
                        w.pools.entry(key).or_insert_with(|| pools.clone());
                        *w.epoch.entry(key).or_default() += 1;
                        w.partial.remove(&key);
                        if w.seen.insert(key, hash) == Some(hash) {
                            w.dirty.remove(&key);
                        }
                    }
                }
            });
        }
        #[cfg(target_os = "macos")]
        if bake::bake_hide_unbaked() && switch::on(switch::REMIRROR) {
            for key in first_baked {
                self.host.remirror_shown(key);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = first_baked;
        remaining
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
                layout: self.budget.layout_for(key, &t.info.layout),
                last: t.last,
                parts: subresource::base(t, self.host.dropped_count(key)),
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

    /// Uploads what [`prepare`] detiled, into the textures that are still the ones it read.
    pub(super) fn sync_apply(&mut self, prepared: Prepared) {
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
        let mut first_baked = Vec::new();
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
                probe_watch::note_baseline(key, t.serial);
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
                    // Its first upload: hot until it is written, which starts the window above
                    // (bounded to `HOT` submissions for single-mip RGBA8/BGRA8 UI bitmaps).
                    if t.hot_until == 0 {
                        hot_keys.push(key);
                    }
                    t.hot_until = if is_ui_rgba_bitmap(&t.info) {
                        sync_serial.wrapping_add(u64::from(HOT)).max(1)
                    } else {
                        u64::MAX
                    };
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
            upload_levels(&host.backend, &t.texture, &levels);
            barrier_mapped.remove(&key);
            t.parts = subresource::Record::after(r.parts, r.hash, detiled.is_ok());
            t.last = Some(r.hash);
            let first_upload = t.uploads == 0;
            match detiled {
                Ok(()) => {
                    t.uploads += 1;
                    stats.detiles += 1;
                    if !t.info.render_target() && t.info.flags & UNORDERED_ACCESS == 0 {
                        t.uploaded_mips = if r.blank { 0 } else { t.uploaded_mips | detiled_mips };
                        if t.uploaded_mips != 0 {
                            host.clear_sample_content_unready(key);
                        } else {
                            host.note_sample_content_unready(key);
                        }
                    }
                    if first_upload {
                        first_baked.push(key);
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
        // Under bake-hide, restore slots moved to `gone` once texels are on the host.
        #[cfg(target_os = "macos")]
        if bake::bake_hide_unbaked() && switch::on(switch::REMIRROR) {
            for key in first_baked {
                host.remirror_shown(key);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = first_baked;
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
    }
}

#[cfg(target_os = "macos")]
type ReadWatchEntry = (usize, (usize, usize, bool, u64), crate::native::content_hash::Hash, bool);

#[cfg(target_os = "macos")]
struct AppliedMetaArgs {
    key: usize,
    hash: crate::native::content_hash::Hash,
    r_probe: crate::native::content_hash::Hash,
    unreadable: bool,
    blank: bool,
    detiled_mips: u32,
    detiled: Result<(), String>,
    parts: subresource::Fresh,
    comparison: Option<write_watch::Comparison>,
}

#[cfg(target_os = "macos")]
struct PendingUpload {
    target: baremetal_metal::gfx::UploadTarget,
    levels: Vec<Level>,
    key: usize,
    serial: u64,
    hash: crate::native::content_hash::Hash,
    r_probe: crate::native::content_hash::Hash,
    unreadable: bool,
    blank: bool,
    detiled_mips: u32,
    detiled: Result<(), String>,
    parts: subresource::Fresh,
    comparison: Option<write_watch::Comparison>,
}

#[cfg(target_os = "macos")]
pub(super) struct PendingSyncApply {
    uploads: Vec<PendingUpload>,
    read: Vec<ReadWatchEntry>,
    cost: SyncCost,
    started: std::time::Instant,
}

#[cfg(target_os = "macos")]
impl PendingSyncApply {
    pub(super) fn has_uploads(&self) -> bool {
        !self.uploads.is_empty()
    }
}

#[cfg(target_os = "macos")]
fn flush_read_watch(pools: &Arc<PoolTable>, read: Vec<ReadWatchEntry>) {
    if read.is_empty() {
        return;
    }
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
                if w.seen.insert(key, hash) == Some(hash) {
                    w.dirty.remove(&key);
                }
            }
        }
    });
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn apply_uploaded_metadata(
    t: &mut Tracked<baremetal_metal::metal::Metal>,
    barrier_mapped: &mut FastSet<usize>,
    sync_serial: u64,
    hot_keys: &mut Vec<usize>,
    blank_keys: &mut Vec<usize>,
    glyph_keys: &mut Vec<usize>,
    stats: &mut super::title::Stats,
    write_audit: &mut write_watch::Audit,
    cost: &mut SyncCost,
    read: &mut Vec<ReadWatchEntry>,
    args: AppliedMetaArgs,
) {
    let key = args.key;
    t.partial = args.unreadable;
    t.skipped = 0;
    let entry = (t.info.memory as usize, t.info.size, t.info.render_target(), t.serial);
    cost.first += u64::from(t.last.is_none());
    let sampled = t.probe.replace(args.r_probe);
    let covered = args.comparison.filter(|_| args.detiled.is_ok()).is_some_and(|comparison| {
        write_audit.compared(t.uploads > 0, comparison.covered);
        let covered = write_watch::TextureState::apply(t, comparison, args.hash, args.blank);
        probe_watch::note_baseline(key, t.serial);
        watch(|w| {
            if covered { w.event_covered.insert(key); } else { w.event_covered.remove(&key); }
        });
        covered
    });
    t.unchanged_whole = 0;
    if let Some(sampled) = sampled {
        t.sampled_sees_writes = sampled != args.r_probe;
    }
    cost.blank += u64::from(args.blank);
    if !t.info.render_target() {
        if args.blank && !t.blank {
            blank_keys.push(key);
        } else if covered {
            t.hot_until = 0;
        } else if !args.blank && t.uploads > 0 {
            if sampled.is_some() && !t.sampled_sees_writes {
                t.partial_rewrites = t.partial_rewrites.saturating_add(1);
            }
            if t.hot_until == 0 {
                hot_keys.push(key);
            }
            t.hot_until = sync_serial.wrapping_add(u64::from(HOT));
        } else if !args.blank && awaits_first_write(&t.info) {
            if t.hot_until == 0 {
                hot_keys.push(key);
            }
            t.hot_until = if is_ui_rgba_bitmap(&t.info) {
                sync_serial.wrapping_add(u64::from(HOT)).max(1)
            } else {
                u64::MAX
            };
        }
        t.blank = args.blank;
    }
    if super::pass_on() && (t.info.render_target() || t.info.flags & UNORDERED_ACCESS != 0) {
        eprintln!(
            "PASSUPLOAD key={key:#x} fmt={} {}x{} at={:#x} rt={} uav={} uploads={} blank={} unreadable={}",
            t.info.format, t.info.width, t.info.height, t.info.memory as usize,
            t.info.render_target(), t.info.flags & UNORDERED_ACCESS != 0,
            t.uploads, args.blank, args.unreadable
        );
    }
    if trace_watch() {
        let reason = if !t.info.render_target() && t.uploads == 0 {
            "unloaded"
        } else {
            "watch-dirty"
        };
        record_watch_upload(key, &t.info, t.uploads, args.blank, reason);
    }
    barrier_mapped.remove(&key);
    t.parts = subresource::Record::after(args.parts, args.hash, args.detiled.is_ok());
    t.last = Some(args.hash);
    match args.detiled {
        Ok(()) => {
            t.uploads += 1;
            stats.detiles += 1;
            if !t.info.render_target() && t.info.flags & UNORDERED_ACCESS == 0 {
                t.uploaded_mips = if args.blank { 0 } else { t.uploaded_mips | args.detiled_mips };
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
        read.push((key, entry, args.hash, args.unreadable));
    }
}

#[cfg(target_os = "macos")]
impl Title<baremetal_metal::metal::Metal> {
    pub(super) fn begin_sync_apply(&mut self, prepared: Prepared) -> PendingSyncApply {
        let Title {
            host,
            textures,
            barrier_mapped,
            sync_serial,
            hot_keys,
            blank_keys,
            glyph_keys,
            stats,
            write_audit,
            shared,
            upload_in_flight,
            ..
        } = self;
        let started = std::time::Instant::now();
        let mut cost = SyncCost { batches: 1, prepare: prepared.took, ..Default::default() };
        let mut read = Vec::new();
        let mut uploads = Vec::new();
        let mut seen_targets = HashSet::new();
        for r in prepared.ready {
            cost.textures += 1;
            cost.bytes += r.bytes as u64;
            cost.read += r.cost[0];
            cost.hash += r.cost[1];
            cost.detile += r.cost[2];
            cost.unreadable += u64::from(r.unreadable);
            let Some(t) = textures.get_mut(&r.key).filter(|t| t.serial == r.serial && !t.kept_from_memory()) else {
                continue;
            };
            let key = r.key;
            if r.row_base.is_some() && t.last != r.row_base && t.last != Some(r.hash) {
                watch(|w| { w.dirty.insert(key); });
                continue;
            }
            let Some((levels, detiled_mips, detiled)) = r.levels.filter(|_| t.last != Some(r.hash)) else {
                t.partial = r.unreadable;
                t.skipped = 0;
                let entry = (t.info.memory as usize, t.info.size, t.info.render_target(), t.serial);
                cost.first += u64::from(t.last.is_none());
                t.probe.replace(r.probe);
                if t.sampled_sees_writes {
                    t.unchanged_whole = t.unchanged_whole.saturating_add(1);
                } else {
                    t.sampled_sees_writes = true;
                }
                if !t.kept_from_memory() {
                    read.push((key, entry, r.hash, r.unreadable));
                }
                t.write_watch.clear_applied_hints();
                cost.unchanged += 1;
                continue;
            };
            let target = baremetal_metal::gfx::upload_target(&t.texture);
            if seen_targets.insert(target.ptr_id()) {
                uploads.push(PendingUpload {
                    target,
                    levels,
                    key,
                    serial: r.serial,
                    hash: r.hash,
                    r_probe: r.probe,
                    unreadable: r.unreadable,
                    blank: r.blank,
                    detiled_mips,
                    detiled,
                    parts: r.parts,
                    comparison: r.comparison,
                });
            } else {
                upload_levels(&host.backend, &t.texture, &levels);
                apply_uploaded_metadata(
                    t,
                    barrier_mapped,
                    *sync_serial,
                    hot_keys,
                    blank_keys,
                    glyph_keys,
                    stats,
                    write_audit,
                    &mut cost,
                    &mut read,
                    AppliedMetaArgs {
                        key,
                        hash: r.hash,
                        r_probe: r.probe,
                        unreadable: r.unreadable,
                        blank: r.blank,
                        detiled_mips,
                        detiled,
                        parts: r.parts,
                        comparison: r.comparison,
                    },
                );
            }
        }
        if uploads.is_empty() {
            let pools = host.memory();
            flush_read_watch(&pools, std::mem::take(&mut read));
            if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
                cost.upload = started.elapsed();
                std::mem::take(&mut cost).log(shared.len());
            }
        } else {
            *upload_in_flight = true;
        }
        PendingSyncApply { uploads, read, cost, started }
    }

    pub(super) fn finish_sync_apply(&mut self, mut pending: PendingSyncApply) {
        self.upload_in_flight = false;
        let Title {
            host,
            textures,
            barrier_mapped,
            sync_serial,
            hot_keys,
            blank_keys,
            glyph_keys,
            stats,
            write_audit,
            shared,
            ..
        } = self;
        let mut first_baked = Vec::new();
        for u in pending.uploads {
            let Some(t) = textures.get_mut(&u.key).filter(|t| t.serial == u.serial && !t.kept_from_memory()) else {
                continue;
            };
            let first_upload = t.uploads == 0;
            apply_uploaded_metadata(
                t,
                barrier_mapped,
                *sync_serial,
                hot_keys,
                blank_keys,
                glyph_keys,
                stats,
                write_audit,
                &mut pending.cost,
                &mut pending.read,
                AppliedMetaArgs {
                    key: u.key,
                    hash: u.hash,
                    r_probe: u.r_probe,
                    unreadable: u.unreadable,
                    blank: u.blank,
                    detiled_mips: u.detiled_mips,
                    detiled: u.detiled,
                    parts: u.parts,
                    comparison: u.comparison,
                },
            );
            if first_upload && t.uploads > 0 {
                first_baked.push(u.key);
            }
        }
        // Under bake-hide, restore slots moved to `gone` once texels are on the host.
        if bake::bake_hide_unbaked() && switch::on(switch::REMIRROR) {
            for key in first_baked {
                host.remirror_shown(key);
            }
        }
        let pools = host.memory();
        flush_read_watch(&pools, pending.read);
        if env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
            pending.cost.upload = pending.started.elapsed();
            pending.cost.log(shared.len());
        }
    }
}

/// `BAREMETAL_UPLOADS_ASYNC=1`: a sync's uploads run on the texture helpers alone while the
/// submit thread goes on (remirror, recording); the commits of this submission wait for them
/// (`baremetal_metal::gfx::upload_rounds`).
#[cfg(target_os = "macos")]
fn uploads_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::env_on("BAREMETAL_UPLOADS_ASYNC"))
}

#[cfg(target_os = "macos")]
thread_local! {
    static UPLOAD_ROUND: std::cell::RefCell<Option<helpers::Detached>> = const { std::cell::RefCell::new(None) };
}

/// Waits for the uploads [`start_sync_uploads`] left running, and frees the helpers.
#[cfg(target_os = "macos")]
pub(super) fn join_uploads() {
    let round = UPLOAD_ROUND.with(|r| r.borrow_mut().take());
    if round.is_some() {
        use baremetal_metal::frame_time::{Metric, Timer};
        let _t = Timer::new(Metric::UploadRoundWait);
        drop(round);
    }
}

/// [`execute_sync_uploads`] on the helpers alone, returning at once (`BAREMETAL_UPLOADS_ASYNC`):
/// the texels move into the work, the rest of `pending` stays for `finish_sync_apply`. False,
/// with nothing taken, when off or too small to be worth it; the caller uploads as before.
#[cfg(target_os = "macos")]
pub(super) fn start_sync_uploads(pending: &mut PendingSyncApply) -> bool {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    join_uploads();
    let bytes: usize = pending.uploads.iter().flat_map(|u| &u.levels).map(|l| l.texels.len()).sum();
    if !uploads_async() || pending.uploads.is_empty() || bytes < 64 * 1024 {
        return false;
    }
    let jobs: Vec<_> = pending.uploads.iter_mut().map(|u| (u.target.clone(), std::mem::take(&mut u.levels))).collect();
    let round = baremetal_metal::gfx::upload_rounds::start();
    let next = AtomicUsize::new(0);
    // Helpers that have not finished; the last one ends the round, so a commit waiting for it
    // never needs this thread (which may itself be waiting for the encoder thread).
    let left = std::sync::Arc::new(AtomicUsize::new(usize::MAX));
    let left_in = left.clone();
    let work = move || {
        struct Leave<'a>(&'a AtomicUsize, u64);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                if self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                    baremetal_metal::gfx::upload_rounds::done(self.1);
                }
            }
        }
        let _leave = Leave(&left_in, round);
        loop {
            let i = next.fetch_add(1, Relaxed);
            let Some((target, levels)) = jobs.get(i) else { break };
            upload_levels_target(target, levels);
        }
    };
    match helpers::run_detached(Box::new(work)) {
        Ok((detached, helpers)) => {
            // `left` started at MAX so no helper could end the round before the count was known;
            // now it is `helpers` less those done. All done already: the round ends here.
            if left.fetch_sub(usize::MAX - helpers, std::sync::atomic::Ordering::AcqRel) == usize::MAX - helpers {
                baremetal_metal::gfx::upload_rounds::done(round);
            }
            UPLOAD_ROUND.with(|r| *r.borrow_mut() = Some(detached));
        }
        Err(work) => {
            // Busy helpers: here, at once; the round ends with it.
            left.store(1, std::sync::atomic::Ordering::Release);
            work();
        }
    }
    true
}

#[cfg(target_os = "macos")]
pub(super) fn execute_sync_uploads(pending: &PendingSyncApply) {
    let uploads = &pending.uploads;
    let bytes: usize = uploads.iter().flat_map(|u| &u.levels).map(|l| l.texels.len()).sum();
    // Waking the helpers costs more than a few small copies.
    if uploads.len() < 2 || bytes < 256 * 1024 {
        for u in uploads {
            upload_levels_target(&u.target, &u.levels);
        }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(u) = uploads.get(i) else { break };
            upload_levels_target(&u.target, &u.levels);
        }
    };
    if !helpers::run_always(&work) {
        for u in uploads {
            upload_levels_target(&u.target, &u.levels);
        }
    }
}

// Bound the hot/blank working set copied under TITLE, preserving round-robin coverage and
// the existing time budget. Unvisited textures remain watched and retain their place next time.
#[cfg(target_os = "macos")]
const PROBE_JOBS: usize = 1024;

/// Cap for `PROBE_BLANK_EVERY_SUBMIT`: always a `MIN_SYNC_HOT` drip (never `PROBE_JOBS`).
#[cfg(target_os = "macos")]
fn blank_every_submit_cap(budget: std::time::Duration) -> usize {
    let _ = budget;
    MIN_SYNC_HOT
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn blank_every_submit_cap_is_a_min_sync_hot_drip() {
    assert_eq!(blank_every_submit_cap(std::time::Duration::ZERO), MIN_SYNC_HOT);
    assert_eq!(blank_every_submit_cap(PROBE_BUDGET), MIN_SYNC_HOT);
    assert!(blank_every_submit_cap(PROBE_BUDGET) < PROBE_JOBS);
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn blank_probe_jobs_caps_snapshot_and_uses_probe_budget() {
    let blank_mem = [0u8; 256];
    let count = MIN_SYNC_HOT * 4;
    let mut t = offlock_probe_tests::fixture(&blank_mem, count);
    for key in 0..count {
        let tr = t.textures.get_mut(&key).unwrap();
        tr.hot_until = 0;
        tr.blank = true;
    }
    t.hot_keys.clear();
    t.blank_keys = (0..count).collect();
    let (_jobs, snap) = t.blank_probe_jobs();
    let snap = snap.expect("PROBE_BLANK_EVERY_SUBMIT defaults on");
    assert_eq!(snap.rounds[0].len(), 0, "blank-only snapshot keeps hot empty");
    assert_eq!(
        snap.rounds[1].len(),
        MIN_SYNC_HOT,
        "must not dump PROBE_JOBS blank reads every submit"
    );
    assert_eq!(snap.budget, probe_budget(), "must honor PROBE_BUDGET_US");
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn probe_nonzero_and_probe_hash_use_scatter_pool_and_fail_closed_for_non_pool() {
    use super::memory::{PoolInfo, PoolObserver as _};
    use baremetal_formats::texture::{Desc, Swizzle};

    const SIZE: usize = 0x1_0000; // 64 KiB (> PROBE_PAGES * PROBE_SAMPLE = 2048)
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

    // Partially-mapped multi-pool GPU texture at an unmapped fake title VA (cannot succeed via safe_read):
    // [0x0000..0x8000) unmapped sparse hole, [0x8000..0xC000) pool 1 (0x3C), [0xC000..0x10000) pool 2 (0x5E).
    let p1_mem = vec![0x3Cu8; 0x4000];
    let p2_mem = vec![0x5Eu8; 0x4000];
    let table = PoolTable::default();
    let p1 = PoolInfo { id: 1, base: p1_mem.as_ptr() as usize, len: p1_mem.len(), memory_entry: None };
    let p2 = PoolInfo { id: 2, base: p2_mem.as_ptr() as usize, len: p2_mem.len(), memory_entry: None };
    table.pool_created(&p1);
    table.pool_created(&p2);
    let va = 0x7100_0000usize;
    table.mapped(va + 0x8000, 0x4000, &p1, 0);
    table.mapped(va + 0xC000, 0x4000, &p2, 0);

    let mut scratch = Vec::new();
    assert!(
        probe_nonzero(Some(&table), va, SIZE, &layout, &mut scratch),
        "partially-mapped multi-pool GPU texture must probe nonzero via userspace PoolTable"
    );

    // Reference buffer with identical bytes (zeros for unmapped hole, 0x3C for pool 1, 0x5E for pool 2).
    let mut expected_buf = vec![0u8; SIZE];
    expected_buf[0x8000..0xC000].fill(0x3C);
    expected_buf[0xC000..SIZE].fill(0x5E);
    let got_hash = probe_hash(Some(&table), va, SIZE, Some(&layout), false, true, &mut scratch);
    let expected_hash = probe_hash(
        None,
        expected_buf.as_ptr() as usize,
        SIZE,
        Some(&layout),
        false,
        false,
        &mut scratch,
    );
    assert_eq!(
        got_hash, expected_hash,
        "partial multi-pool probe_hash must match reference bit-for-bit without safe_read"
    );

    // Non-pool readable host buffer: MUST fail closed to safe_read and read exact bytes.
    let mut host_buf = vec![0u8; SIZE];
    host_buf[0x8000..0x8100].fill(0x77);
    assert!(
        probe_nonzero(Some(&table), host_buf.as_ptr() as usize, SIZE, &layout, &mut scratch),
        "non-pool readable host memory must fail closed to safe_read"
    );
    let host_via_table = probe_hash(
        Some(&table),
        host_buf.as_ptr() as usize,
        SIZE,
        Some(&layout),
        false,
        false,
        &mut scratch,
    );
    let host_direct = probe_hash(
        None,
        host_buf.as_ptr() as usize,
        SIZE,
        Some(&layout),
        false,
        false,
        &mut scratch,
    );
    assert_eq!(host_via_table, host_direct);
    let _ = (p1_mem, p2_mem, expected_buf, host_buf);
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn unmapped_probe_skips_repeat_syscalls_until_pool_gen_advances_and_keeps_non_pool_probed() {
    use super::memory::{PoolInfo, PoolObserver as _};

    const SIZE: usize = 0x1_0000;
    if crate::frame::current() == 0 {
        let mut token = 0u64;
        let _ = crate::frame::wait(
            std::ptr::null_mut(),
            0,
            0,
            std::ptr::null(),
            2, // TOKEN_ON_TIMEOUT
            &mut token,
        );
    }
    let f0 = crate::frame::current();
    assert_ne!(f0, 0);

    let host_buf = vec![0u8; SIZE];
    let mut t = offlock_probe_tests::fixture(&host_buf, 2);
    let va = 0x7200_0000usize;
    for key in 0..2 {
        let tr = t.textures.get_mut(&key).unwrap();
        tr.hot_until = 0;
        tr.blank = true;
    }
    t.textures.get_mut(&0).unwrap().info.memory = va as *const u8;
    t.hot_keys.clear();
    t.blank_keys = vec![0, 1];

    // Round 1: both key 0 (100% unmapped VA) and key 1 (readable non-pool zeros) are probed.
    let (_, snap1) = t.probe_jobs_for_frame(f0);
    let keys1: Vec<usize> = snap1.rounds[1].iter().map(|j| j.key).collect();
    assert_eq!(keys1, vec![0, 1]);
    let res1 = read_probes(snap1);
    assert_eq!(res1.rounds[1][0].1, ProbeSample::BlankUnmapped);
    assert_eq!(res1.rounds[1][1].1, ProbeSample::Blank(false));
    assert!(t.apply_probes(res1).is_empty());

    // Round 2 (unchanged pool_gen): key 0 is skipped (0 syscalls), key 1 is STILL probed!
    let (_, snap2) = t.probe_jobs_for_frame(f0 + 1);
    let keys2: Vec<usize> = snap2.rounds[1].iter().map(|j| j.key).collect();
    assert_eq!(keys2, vec![1], "100%-unmapped key 0 skipped; readable non-pool key 1 kept");
    let (_, blank2) = t.blank_probe_jobs();
    let blank_keys2: Vec<usize> = blank2
        .expect("blank drip active")
        .rounds[1]
        .iter()
        .map(|j| j.key)
        .collect();
    assert_eq!(blank_keys2, vec![1]);

    // Mapping an UNRELATED pool VA advances `PoolTable::generation()` WITHOUT evicting key 0!
    let unrelated_mem = vec![0x99u8; 0x8000];
    let unrelated_pool = PoolInfo {
        id: 6,
        base: unrelated_mem.as_ptr() as usize,
        len: unrelated_mem.len(),
        memory_entry: None,
    };
    let mem = t.host.memory();
    let gen_before = mem.generation();
    mem.pool_created(&unrelated_pool);
    mem.mapped(0x8000_0000, 0x8000, &unrelated_pool, 0);
    assert_ne!(mem.generation(), gen_before, "unrelated map must advance PoolTable::generation()");

    let (_, snap_unrelated) = t.probe_jobs_for_frame(f0 + 2);
    let keys_unrelated: Vec<usize> = snap_unrelated.rounds[1].iter().map(|j| j.key).collect();
    assert_eq!(
        keys_unrelated,
        vec![1],
        "unrelated PoolTable::generation() bump must NOT evict unmapped key 0"
    );
    let (_, blank_unrelated) = t.blank_probe_jobs();
    let blank_keys_unrelated: Vec<usize> = blank_unrelated
        .expect("blank drip active")
        .rounds[1]
        .iter()
        .map(|j| j.key)
        .collect();
    assert_eq!(blank_keys_unrelated, vec![1]);

    // Fail-safe 60-frame TTL: even with NO PoolTable change (e.g. plain VirtualAlloc reserve->commit),
    // key 0 automatically wakes for re-probing after `UNMAPPED_PROBE_TTL_FRAMES` frames.
    let f_ttl = f0 + UNMAPPED_PROBE_TTL_FRAMES;
    let (_, snap_ttl) = t.probe_jobs_for_frame(f_ttl);
    let keys_ttl: Vec<usize> = snap_ttl.rounds[1].iter().map(|j| j.key).collect();
    assert!(
        keys_ttl.contains(&0) && keys_ttl.contains(&1),
        "60-frame TTL must expire unmapped key 0 even without PoolTable::generation() change"
    );
    let res_ttl = read_probes(snap_ttl);
    assert!(t.apply_probes(res_ttl).is_empty());

    // Mapping pages overlapping key 0's `[va, va + SIZE)` evicts key 0 immediately and sees 0x42.
    let pool_mem = vec![0x42u8; 0x8000];
    let pool = PoolInfo {
        id: 7,
        base: pool_mem.as_ptr() as usize,
        len: pool_mem.len(),
        memory_entry: None,
    };
    mem.pool_created(&pool);
    mem.mapped(va + 0x8000, 0x8000, &pool, 0);

    let (_, snap3) = t.probe_jobs_for_frame(f_ttl + 1);
    let keys3: Vec<usize> = snap3.rounds[1].iter().map(|j| j.key).collect();
    assert!(keys3.contains(&0) && keys3.contains(&1), "overlapping pool map must wake unmapped key 0");
    let res3 = read_probes(snap3);
    let dirty3 = t.apply_probes(res3);
    assert!(
        dirty3.iter().any(|j| j.key == 0),
        "newly mapped non-zero key 0 must immediately queue for upload"
    );
    let _ = (host_buf, unrelated_mem, pool_mem);
}
#[cfg(target_os = "macos")]
struct ProbeJob {
    key: usize,
    serial: u64,
    last: Option<crate::native::content_hash::Hash>,
    uploads: u64,
    at: usize,
    size: usize,
    layout: Arc<Layout>,
    partial: bool,
    blank: bool,
    /// Prepended urgent/tail-fresh priority job: must not overwrite `hot_cursor` round-robin.
    priority: bool,
    /// Confirmed `Mode::Hot` `note_texture_write` hit: forces whole-read even on `uploads == 1`
    /// if the 8-page sample hash missed the write, and re-queues if the time budget cuts off early.
    write_hinted: bool,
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
    mem_gen: u64,
    elapsed: [std::time::Duration; 2],
    glyphs: Vec<(ProbeJob, ProbeSample)>,
    rounds: [Vec<(ProbeJob, ProbeSample)>; 2],
    unvisited_urgent: Vec<usize>,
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
const SPREAD_PROBES: usize = 8;

/// Minimum round length to spawn a scoped synchronous parallel fallback if the kept helpers are busy.
#[cfg(target_os = "macos")]
const PARALLEL_PROBES_MIN: usize = 16;

/// One probe of a hot (`round` 0) or blank (`round` 1) texture.
#[cfg(target_os = "macos")]
fn probe_one(memory: &PoolTable, round: usize, job: &ProbeJob, scratch: &mut Vec<u8>) -> ProbeSample {
    if round == 0 {
        let (hash, unmapped) = probe_hash_checked(
            Some(memory),
            job.at,
            job.size,
            Some(&job.layout),
            false,
            job.partial,
            scratch,
        );
        if unmapped {
            ProbeSample::HotUnmapped(hash)
        } else {
            ProbeSample::Hot(hash)
        }
    } else {
        let (nonzero, unmapped) =
            probe_nonzero_checked(Some(memory), job.at, job.size, &job.layout, scratch);
        if !nonzero && unmapped {
            ProbeSample::BlankUnmapped
        } else {
            ProbeSample::Blank(nonzero)
        }
    }
}

/// One whole-texture glyph probe.
#[cfg(target_os = "macos")]
fn probe_glyph_one(memory: &PoolTable, job: &ProbeJob, scratch: &mut Vec<u8>) -> ProbeSample {
    if job.blank {
        ProbeSample::Blank(probe_nonzero_whole(Some(memory), job.at, job.size, job.partial, scratch))
    } else {
        WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        WHOLE_PROBES[1].fetch_add(job.size as u64, std::sync::atomic::Ordering::Relaxed);
        ProbeSample::Whole(probe_hash(Some(memory), job.at, job.size, Some(&job.layout), true, job.partial, scratch))
    }
}

/// [`read_probes`], its rounds spread over the kept helpers or not.
#[cfg(target_os = "macos")]
fn read_probes_with(jobs: ProbeJobs, spread: bool) -> ProbeResults {
    // Capture generation BEFORE probing so any concurrent pool map invalidates `BlankUnmapped`/`HotUnmapped`.
    let mem_gen = jobs.memory.generation();
    let mut scratch = Vec::new();
    let mut elapsed = [std::time::Duration::ZERO; 2];
    let glyphs: Vec<(ProbeJob, ProbeSample)> = if spread && jobs.glyphs.len() >= 2 {
        let (samples, _g_elapsed) = helpers::spread_glyphs(&jobs.memory, &jobs.glyphs)
            .unwrap_or_else(|| helpers::spread_glyphs_scoped(&jobs.memory, &jobs.glyphs));
        jobs.glyphs.into_iter().zip(samples).collect()
    } else {
        jobs.glyphs
            .into_iter()
            .map(|job| {
                let sample = probe_glyph_one(&jobs.memory, &job, &mut scratch);
                (job, sample)
            })
            .collect()
    };
    #[cfg(target_os = "macos")]
    if !glyphs.is_empty() {
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeReads, glyphs.len() as u64);
    }
    let mut rounds = [Vec::new(), Vec::new()];
    let mut unvisited_urgent = Vec::new();
    for (round, entries) in jobs.rounds.into_iter().enumerate() {
        let started = std::time::Instant::now();
        // Once-per-frame full `blank_keys` round (`entries.len() > MIN_SYNC_HOT`, non-zero budget)
        // keeps a 2000 us floor so un-uploaded all-zero shorelines/terrain upload promptly under
        // tight `hot` budgets; zero-budget throttled rounds and `MIN_SYNC_HOT` drips respect `jobs.budget`.
        let round_budget = if round == 1 && entries.len() > MIN_SYNC_HOT && !jobs.budget.is_zero() {
            jobs.budget.max(std::time::Duration::from_micros(2000))
        } else {
            jobs.budget
        };
        if spread
            && entries.len() >= SPREAD_PROBES
            && let Some(samples) = helpers::spread_round(&jobs.memory, round, &entries, round_budget)
                .or_else(|| {
                    (entries.len() >= PARALLEL_PROBES_MIN).then(|| {
                        helpers::spread_round_scoped(&jobs.memory, round, &entries, round_budget)
                    })
                })
        {
            let probed = samples.len();
            if round == 0 && probed < entries.len() {
                unvisited_urgent.extend(
                    entries[probed..]
                        .iter()
                        .filter(|j| j.write_hinted)
                        .map(|j| j.key),
                );
            }
            rounds[round] = entries.into_iter().zip(samples).collect();
            elapsed[round] += started.elapsed();
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeReads, rounds[round].len() as u64);
            continue;
        }
        let until = started + round_budget;
        let mut iter = entries.into_iter();
        while let Some(job) = iter.next() {
            if rounds[round].len() >= MIN_SYNC_HOT && std::time::Instant::now() >= until {
                if round == 0 {
                    if job.write_hinted {
                        unvisited_urgent.push(job.key);
                    }
                    unvisited_urgent.extend(iter.filter(|j| j.write_hinted).map(|j| j.key));
                }
                break;
            }
            let sample = probe_one(&jobs.memory, round, &job, &mut scratch);
            rounds[round].push((job, sample));
        }
        elapsed[round] += started.elapsed();
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ProbeReads, rounds[round].len() as u64);
    }
    ProbeResults { serial: jobs.serial, frame: jobs.frame, mem_gen, elapsed, glyphs, rounds, unvisited_urgent }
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
    layout: Arc<Layout>,
    /// The hash of what the host texture holds: memory that still hashes to it is not detiled.
    last: Option<crate::native::content_hash::Hash>,
    /// What the read's part hashes are compared with ([`subresource::base`]).
    parts: Option<Option<Arc<[crate::native::content_hash::Hash]>>>,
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
    /// Part hashes of a changed read, when the job had [`Job::parts`].
    parts: subresource::Fresh,
    /// Time reading, hashing and detiling.
    cost: [std::time::Duration; 3],
}

/// What [`prepare`] made of a batch of jobs, and how long it took.
pub(super) struct Prepared {
    ready: Vec<Ready>,
    took: std::time::Duration,
}

#[cfg(all(test, target_os = "macos"))]
impl Job {
    pub(super) fn enable_subresource_parts_for_test(
        &mut self,
        prior: Option<Arc<[crate::native::content_hash::Hash]>>,
    ) {
        self.parts = Some(prior);
    }
}

#[cfg(all(test, target_os = "macos"))]
impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    pub(super) fn recorded_parts_for_test(
        &self,
        key: usize,
    ) -> Option<(crate::native::content_hash::Hash, usize, Arc<[crate::native::content_hash::Hash]>)> {
        self.textures.get(&key)?.parts.snapshot()
    }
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
pub(super) const SYNC_THREADS: usize = 6;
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
    const MAX_HELPER_TILED_CAP: usize = 64 << 20;
    thread_local! {
        static TILED_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let started = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::OnceLock<Ready>> =
        (0..jobs.len()).map(|_| std::sync::OnceLock::new()).collect();
    let work = || {
        TILED_BUF.with(|buf| {
            let mut tiled = buf.borrow_mut();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(job) = jobs.get(i) else { break };
                let ready = job.read(&mut tiled);
                let _ = slots[i].set(ready);
            }
            if tiled.capacity() > MAX_HELPER_TILED_CAP {
                *tiled = Vec::new();
            }
        });
    };
    if !(pooled && jobs.len() > 1 && helpers::run(&work)) {
        std::thread::scope(|s| {
            for _ in 1..SYNC_THREADS.min(jobs.len()) {
                // Without the thread, the others (this one at least) read its share.
                let _ = std::thread::Builder::new().name("baremetal texture read".into()).spawn_scoped(s, work);
            }
            work();
        });
    }
    let ready = slots
        .into_iter()
        .map(|slot| slot.into_inner().expect("job result written once"))
        .collect();
    Prepared { ready, took: started.elapsed() }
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

/// Probe/hash/detile/upload totals in microseconds for the TRACE_TEXTURE_SYNC split line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TextureSyncSplitTotals {
    probe_us: u64,
    hash_us: u64,
    detile_us: u64,
    upload_us: u64,
}

/// One log line: split totals, per-frame medians, scanner entries vs bytes.
fn format_texture_sync_split_line(
    totals: &TextureSyncSplitTotals,
    medians: &TextureSyncSplitTotals,
    scan_entries: u64,
    scan_bytes: u64,
) -> String {
    let ms = |us: u64| us as f64 / 1000.0;
    format!(
        "split probe={:.1}ms hash={:.1}ms detile={:.1}ms upload={:.1}ms; median_probe={:.1} median_hash={:.1} median_detile={:.1} median_upload={:.1}; scan_entries={} scan_bytes={}",
        ms(totals.probe_us),
        ms(totals.hash_us),
        ms(totals.detile_us),
        ms(totals.upload_us),
        ms(medians.probe_us),
        ms(medians.hash_us),
        ms(medians.detile_us),
        ms(medians.upload_us),
        scan_entries,
        scan_bytes,
    )
}

fn texture_sync_trace_median(samples: &mut [u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

/// Default-off gate: hash/detile charge only when TRACE_TEXTURE_SYNC is on.
fn texture_sync_trace_charge(on: bool, hash_ns: u64, detile_ns: u64, charge: impl FnOnce(u64, u64)) {
    if on {
        charge(hash_ns, detile_ns);
    }
}

/// Default-off gate: scanner entries/bytes only when TRACE_TEXTURE_SYNC is on.
fn texture_sync_trace_scan(on: bool, entries: u64, bytes: u64, charge: impl FnOnce(u64, u64)) {
    if on && (entries != 0 || bytes != 0) {
        charge(entries, bytes);
    }
}

impl SyncCost {
    fn log(self, aliases: usize) {
        static SUM: std::sync::Mutex<Option<(std::time::Instant, [u64; 16], Vec<[u64; 4]>)>> =
            std::sync::Mutex::new(None);
        let mut sum = SUM.lock().unwrap_or_else(|e| e.into_inner());
        let (since, s, samples) =
            sum.get_or_insert_with(|| (std::time::Instant::now(), [0; 16], Vec::new()));
        let us = |d: std::time::Duration| d.as_micros() as u64;
        let probe_us = us(self.probe[0]) + us(self.probe[1]) + us(self.probe_offlock[0]) + us(self.probe_offlock[1]);
        let hash_us = us(self.hash);
        let detile_us = us(self.detile);
        let upload_us = us(self.upload);
        // Frame-line sub-timers: same TOTAL plumbing as Timer; gated by TRACE_TEXTURE_SYNC at the call site.
        texture_sync_trace_charge(true, self.hash.as_nanos() as u64, self.detile.as_nanos() as u64, |h, d| {
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::charge_texture_sync_split(h, d);
            #[cfg(not(target_os = "macos"))]
            let _ = (h, d);
        });
        if probe_us != 0 || hash_us != 0 || detile_us != 0 || upload_us != 0 {
            samples.push([probe_us, hash_us, detile_us, upload_us]);
        }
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
            #[cfg(target_os = "macos")]
            let (unique_changed, coalesced_dups, write_watch_skipped) = probe_watch::take_stats();
            #[cfg(not(target_os = "macos"))]
            let (unique_changed, coalesced_dups, write_watch_skipped) = (0u64, 0u64, 0u64);
            let totals = TextureSyncSplitTotals {
                probe_us: s[7] + s[8] + s[14] + s[15],
                hash_us: s[12],
                detile_us: s[13],
                upload_us: s[9],
            };
            let mut probe_s: Vec<u64> = samples.iter().map(|v| v[0]).collect();
            let mut hash_s: Vec<u64> = samples.iter().map(|v| v[1]).collect();
            let mut detile_s: Vec<u64> = samples.iter().map(|v| v[2]).collect();
            let mut upload_s: Vec<u64> = samples.iter().map(|v| v[3]).collect();
            let medians = TextureSyncSplitTotals {
                probe_us: texture_sync_trace_median(&mut probe_s),
                hash_us: texture_sync_trace_median(&mut hash_s),
                detile_us: texture_sync_trace_median(&mut detile_s),
                upload_us: texture_sync_trace_median(&mut upload_s),
            };
            let scan_entries = take(&SCAN_SPLIT[0]);
            let scan_bytes = take(&SCAN_SPLIT[1]);
            let split = format_texture_sync_split_line(&totals, &medians, scan_entries, scan_bytes);
            tracing::info!(
                unique_changed,
                coalesced_dups,
                write_watch_skipped,
                "texture sync in the last {:.1} s: {} batches, {} textures ({} for the first time, {} unchanged, {} blank, {} partly unreadable), {} MiB; under the lock: probes of {} hot textures {} ms ({} read whole, {} MiB), of blank ones {} ms, uploads {} ms; off it: probes of hot {} ms and blank {} ms, reads {} ms (on its threads: read {} ms, hash {} ms, detile {} ms); placements replaced {} ({} by one that was there before), {} live aliases; {}",
                since.elapsed().as_secs_f32(), s[0], s[1], s[2], s[3], s[4], s[5], s[6] >> 20,
                take(&HOT), s[7] / 1000, take(&WHOLE_PROBES[0]), take(&WHOLE_PROBES[1]) >> 20, s[8] / 1000, s[9] / 1000,
                s[14] / 1000, s[15] / 1000, s[10] / 1000, s[11] / 1000, s[12] / 1000, s[13] / 1000,
                take(&REPLACED[0]), take(&REPLACED[1]), aliases, split
            );
            *sum = None;
        }
    }
}

#[cfg(test)]
mod texture_sync_trace_tests {
    use super::{
        format_texture_sync_split_line, texture_sync_trace_charge, texture_sync_trace_median,
        texture_sync_trace_scan, TextureSyncSplitTotals,
    };

    #[test]
    fn texture_sync_trace_format_includes_probe_hash_detile_upload_medians_and_scan() {
        let line = format_texture_sync_split_line(
            &TextureSyncSplitTotals {
                probe_us: 12_000,
                hash_us: 34_000,
                detile_us: 56_000,
                upload_us: 7_000,
            },
            &TextureSyncSplitTotals {
                probe_us: 100,
                hash_us: 200,
                detile_us: 300,
                upload_us: 50,
            },
            99,
            1_000_000,
        );
        // Sample: split probe=12.0ms hash=34.0ms detile=56.0ms upload=7.0ms; median_probe=0.1 ...
        assert!(line.contains("probe=12.0ms"), "{line}");
        assert!(line.contains("hash=34.0ms"), "{line}");
        assert!(line.contains("detile=56.0ms"), "{line}");
        assert!(line.contains("upload=7.0ms"), "{line}");
        assert!(line.contains("median_probe=0.1"), "{line}");
        assert!(line.contains("median_hash=0.2"), "{line}");
        assert!(line.contains("median_detile=0.3"), "{line}");
        assert!(line.contains("median_upload=0.1") || line.contains("median_upload=0.0"), "{line}");
        assert!(line.contains("scan_entries=99"), "{line}");
        assert!(line.contains("scan_bytes=1000000"), "{line}");
    }

    #[test]
    fn texture_sync_trace_median_picks_middle_sample() {
        assert_eq!(texture_sync_trace_median(&mut [3, 1, 2]), 2);
        assert_eq!(texture_sync_trace_median(&mut []), 0);
        assert_eq!(texture_sync_trace_median(&mut [5]), 5);
        assert_eq!(texture_sync_trace_median(&mut [4, 1, 3, 2]), 3);
    }

    #[test]
    fn texture_sync_trace_charge_gate_skips_when_off() {
        let mut calls = 0u32;
        texture_sync_trace_charge(false, 10, 20, |_, _| calls += 1);
        assert_eq!(calls, 0, "default-off must not charge hash/detile");
        texture_sync_trace_charge(true, 10, 20, |h, d| {
            assert_eq!((h, d), (10, 20));
            calls += 1;
        });
        assert_eq!(calls, 1, "switch on must charge the prepare split");
    }

    #[test]
    fn texture_sync_trace_scan_gate_skips_when_off() {
        let mut calls = 0u32;
        texture_sync_trace_scan(false, 1, 2, |_, _| calls += 1);
        assert_eq!(calls, 0, "default-off must not count scanner bytes/entries");
        texture_sync_trace_scan(true, 0, 0, |_, _| calls += 1);
        assert_eq!(calls, 0, "zero scan must stay a no-op even when on");
        texture_sync_trace_scan(true, 3, 4, |e, b| {
            assert_eq!((e, b), (3, 4));
            calls += 1;
        });
        assert_eq!(calls, 1);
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
    released: FastSet<(usize, usize)>,
    order: std::collections::VecDeque<(usize, usize)>,
    allowed: FastSet<(usize, usize)>,
    pub(super) ping_pong: u64,
    /// Pairs exempted before either was cleared ([`Self::exempt`]): the title placed or copied
    /// the covered view while its copy was still resident, or copied its record after.
    pub(super) copied: u64,
}

impl CoveredHistory {
    const LIMIT: usize = 16384;

    fn remove_order(&mut self, pair: (usize, usize)) {
        if let Some(pos) = self.order.iter().rposition(|&p| p == pair) {
            self.order.remove(pos);
        }
    }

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
            self.remove_order((old, new));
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
            self.remove_order((new, old));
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
    fn forget(&mut self, gone: &FastSet<usize>) {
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

/// Address-bucket granularity for [`AliasIndex`]: 4 MiB buckets (`1 << 22`).
const ALIAS_BUCKET_SHIFT: u32 = 22;
/// Textures spanning more than this many buckets are kept in a side list so a giant resource does
/// not fan out across hundreds of buckets.
const ALIAS_LARGE_BUCKETS: usize = 32;
/// If a `changed_since` query spans more than this many buckets in total, scan the tracked ranges
/// directly instead of probing thousands of empty buckets.
const ALIAS_MAX_QUERY_BUCKETS: usize = 2048;

/// Spatial index mapping `[addr, addr + size)` virtual-address spans into fixed-size address
/// buckets so [`Title::refresh_pool_aliases`] visits only textures overlapping `changed_since`.
#[derive(Default)]
pub(super) struct BucketMap {
    buckets: FastMap<usize, Vec<usize>>,
    ranges: FastMap<usize, (usize, usize)>,
    large: Vec<usize>,
}

impl BucketMap {
    fn span_buckets(addr: usize, size: usize) -> (usize, usize) {
        let first = addr >> ALIAS_BUCKET_SHIFT;
        let last = if size == 0 {
            first
        } else {
            addr.saturating_add(size - 1) >> ALIAS_BUCKET_SHIFT
        };
        (first, last)
    }

    pub(super) fn insert(&mut self, key: usize, addr: usize, size: usize) {
        if self.ranges.get(&key) == Some(&(addr, size)) {
            return;
        }
        self.remove(key);
        self.ranges.insert(key, (addr, size));
        let (first, last) = Self::span_buckets(addr, size);
        if last.saturating_sub(first) >= ALIAS_LARGE_BUCKETS {
            self.large.push(key);
        } else {
            for b in first..=last {
                self.buckets.entry(b).or_default().push(key);
            }
        }
    }

    pub(super) fn remove(&mut self, key: usize) {
        let Some((addr, size)) = self.ranges.remove(&key) else {
            return;
        };
        let (first, last) = Self::span_buckets(addr, size);
        if last.saturating_sub(first) >= ALIAS_LARGE_BUCKETS {
            if let Some(pos) = self.large.iter().position(|&k| k == key) {
                self.large.swap_remove(pos);
            }
        } else {
            for b in first..=last {
                if let Some(v) = self.buckets.get_mut(&b) {
                    if let Some(pos) = v.iter().position(|&k| k == key) {
                        v.swap_remove(pos);
                    }
                    if v.is_empty() {
                        self.buckets.remove(&b);
                    }
                }
            }
        }
    }

    /// Collects all unique keys whose bucket overlaps any `(lo, hi)` half-open span in `ranges`.
    pub(super) fn query_ranges(
        &self,
        ranges: &[(usize, usize)],
        out: &mut Vec<usize>,
        seen: &mut FastSet<usize>,
    ) {
        out.clear();
        seen.clear();
        if self.ranges.is_empty() || ranges.is_empty() {
            return;
        }
        let mut total_buckets = 0usize;
        for &(lo, hi) in ranges {
            if hi <= lo {
                continue;
            }
            let first = lo >> ALIAS_BUCKET_SHIFT;
            let last = (hi - 1) >> ALIAS_BUCKET_SHIFT;
            total_buckets = total_buckets.saturating_add(last - first + 1);
            if total_buckets > ALIAS_MAX_QUERY_BUCKETS {
                break;
            }
        }
        if total_buckets > ALIAS_MAX_QUERY_BUCKETS {
            for (&key, &(addr, size)) in &self.ranges {
                let end = addr.saturating_add(size);
                let i = ranges.partition_point(|&(_, hi)| hi <= addr);
                if ranges.get(i).is_some_and(|&(lo, _)| lo < end) && seen.insert(key) {
                    out.push(key);
                }
            }
            return;
        }
        for &(lo, hi) in ranges {
            if hi <= lo {
                continue;
            }
            let first = lo >> ALIAS_BUCKET_SHIFT;
            let last = (hi - 1) >> ALIAS_BUCKET_SHIFT;
            for b in first..=last {
                if let Some(keys) = self.buckets.get(&b) {
                    for &k in keys {
                        if seen.insert(k) {
                            out.push(k);
                        }
                    }
                }
            }
        }
        for &k in &self.large {
            if seen.insert(k) {
                out.push(k);
            }
        }
    }
}

/// Spatial index for `pool_origin`-tracked owners and `copies_of` sharers used by
/// [`Title::refresh_pool_aliases`].
#[derive(Default)]
pub(super) struct AliasIndex {
    pub(super) owners: BucketMap,
    pub(super) sharers: BucketMap,
    shares_by_owner: FastMap<usize, Vec<usize>>,
    cand_owners: Vec<usize>,
    cand_sharers: Vec<usize>,
    cand_seen: FastSet<usize>,
}

impl AliasIndex {
    pub(super) fn insert_owner(&mut self, key: usize, addr: usize, size: usize) {
        self.owners.insert(key, addr, size);
    }

    pub(super) fn remove_owner(&mut self, key: usize) {
        self.owners.remove(key);
    }

    pub(super) fn insert_sharer(
        &mut self,
        key: usize,
        owner: usize,
        addr: usize,
        size: usize,
        owner_range: Option<(usize, usize)>,
    ) {
        self.sharers.insert(key, addr, size);
        let list = self.shares_by_owner.entry(owner).or_default();
        if !list.contains(&key) {
            list.push(key);
        }
        if let Some((oa, os)) = owner_range {
            self.owners.insert(owner, oa, os);
        }
    }

    pub(super) fn remove_sharer(&mut self, key: usize, owner: usize) {
        self.sharers.remove(key);
        if let Some(list) = self.shares_by_owner.get_mut(&owner) {
            if let Some(pos) = list.iter().position(|&k| k == key) {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                self.shares_by_owner.remove(&owner);
            }
        }
    }

    pub(super) fn rebind_owner(&mut self, old_owner: usize, new_owner: usize) {
        if let Some(mut list) = self.shares_by_owner.remove(&old_owner)
            && !list.is_empty()
        {
            self.shares_by_owner.entry(new_owner).or_default().append(&mut list);
        }
    }

    pub(super) fn has_sharers(&self, owner: usize) -> bool {
        self.shares_by_owner.contains_key(&owner)
    }

    pub(super) fn sharers_of(&self, owner: usize) -> &[usize] {
        self.shares_by_owner.get(&owner).map_or(&[], Vec::as_slice)
    }
}

/// Slab-backed intrusive doubly-linked LRU list giving O(1) insert, touch, remove, and O(k)
/// oldest-first eviction traversal for [`Title::keep_to_budget`].
struct LruNode {
    key: usize,
    used: u64,
    prev: u32,
    next: u32,
}

pub(super) struct LruList {
    nodes: Vec<LruNode>,
    free: Vec<u32>,
    index: FastMap<usize, u32>,
    head: u32,
    tail: u32,
}

impl Default for LruList {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            index: FastMap::default(),
            head: Self::NONE,
            tail: Self::NONE,
        }
    }
}

impl LruList {
    const NONE: u32 = u32::MAX;

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn peek(&self, idx: u32) -> (usize, u64, u32) {
        let n = &self.nodes[idx as usize];
        (n.key, n.used, n.next)
    }

    fn unlink(&mut self, idx: u32) {
        let (prev, next) = {
            let n = &mut self.nodes[idx as usize];
            let p = n.prev;
            let nx = n.next;
            n.prev = Self::NONE;
            n.next = Self::NONE;
            (p, nx)
        };
        if prev != Self::NONE {
            self.nodes[prev as usize].next = next;
        } else if self.head == idx {
            self.head = next;
        }
        if next != Self::NONE {
            self.nodes[next as usize].prev = prev;
        } else if self.tail == idx {
            self.tail = prev;
        }
    }

    fn push_tail(&mut self, idx: u32) {
        let old_tail = self.tail;
        let n = &mut self.nodes[idx as usize];
        n.prev = old_tail;
        n.next = Self::NONE;
        if old_tail != Self::NONE {
            self.nodes[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    pub(super) fn insert(&mut self, key: usize, used: u64) {
        if let Some(&idx) = self.index.get(&key) {
            self.move_to_tail_idx(idx, used);
            return;
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot as usize] = LruNode { key, used, prev: Self::NONE, next: Self::NONE };
            slot
        } else {
            let slot = self.nodes.len() as u32;
            self.nodes.push(LruNode { key, used, prev: Self::NONE, next: Self::NONE });
            slot
        };
        self.index.insert(key, idx);
        self.push_tail(idx);
    }

    #[inline]
    fn move_to_tail_idx(&mut self, idx: u32, used: u64) {
        self.nodes[idx as usize].used = used;
        if self.tail != idx {
            self.unlink(idx);
            self.push_tail(idx);
        }
    }

    #[inline]
    pub(super) fn touch(&mut self, key: usize, used: u64) {
        if let Some(&idx) = self.index.get(&key) {
            self.move_to_tail_idx(idx, used);
        }
    }

    pub(super) fn remove(&mut self, key: usize) {
        let Some(idx) = self.index.remove(&key) else {
            return;
        };
        self.unlink(idx);
        self.free.push(idx);
    }
}

/// The texture budget: how many bytes of sampled host texture copies the host keeps before it
/// gives up the least recently used of those it may ([`Title::keep_to_budget`]).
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
    /// Frame number on which [`Title::keep_to_budget`] last ran an eviction check (`u64::MAX`: never).
    pub(super) last_budget_frame: u64,
    /// `crate::frame::current()` when this `Budget` was created: once `frame > frame_base`,
    /// live frames are advancing and eviction checks are gated to at most once per frame.
    pub(super) frame_base: u64,
    /// When the trace last logged.
    logged: Option<std::time::Instant>,
    /// Resources the tables of submissions being made (and of their held work) name, with how many
    /// of those submissions name each: never given up until the submission is handed to its queue
    /// ([`Title::keep_named`], [`Title::let_named_go`]).
    named: FastMap<usize, u32>,
    /// Keys [`super::textures::bake`] ensured for the current submission: not given up under
    /// [`Title::keep_to_budget`] until the next bake clears and re-pins.
    pub(super) submission_pins: FastSet<usize>,
    #[cfg(target_os = "macos")]
    frame_names: names::FrameNames,
    /// Shared `Arc<Layout>` handles per live texture key so probe/sync jobs clone an `Arc`
    /// instead of cloning `Layout`'s `Vec<Mip>` on every submission.
    layouts: std::cell::RefCell<FastMap<usize, Arc<Layout>>>,
    /// Spatial bucket index for O(k) [`Title::refresh_pool_aliases`].
    pub(super) alias_index: AliasIndex,
    /// O(1) LRU order for evictable sampled textures in [`Title::keep_to_budget`].
    pub(super) lru: LruList,
    /// Reusable scratch of covered keys hit in `ensure_sources_fast_on` that need `heap_read` stamps.
    #[cfg(target_os = "macos")]
    pub(super) ensure_touch_scratch: Vec<usize>,
    /// `PoolTable::generation()` through which [`Self::unmapped_probe_keys`] was delta-synced.
    #[cfg(target_os = "macos")]
    unmapped_probe_epoch: u64,
    /// Texture keys (`key -> (at, size, added_frame)`) observed 100% unreadable (0 pool pages and
    /// 0 readable `safe_read` samples); skipped from probe snapshots until an overlapping range
    /// changes in `PoolTable::changed_since` OR [`UNMAPPED_PROBE_TTL_FRAMES`] frames elapse
    /// (fail-safe for plain non-`XMemVirtualAlloc` `VirtualAlloc` reserve->commit).
    #[cfg(target_os = "macos")]
    unmapped_probe_keys: FastMap<usize, (usize, usize, u64)>,
}

/// Maximum frames a 100%-unreadable texture stays suppressed without an overlapping `PoolTable`
/// mapping change (fail-safe against plain `VirtualAlloc` reserve->commit outside `PoolTable`).
#[cfg(target_os = "macos")]
const UNMAPPED_PROBE_TTL_FRAMES: u64 = 60;

/// Whether `[at, at + size)` overlaps any sorted coalesced `[s, e)` range in `changed`.
/// Fail-closed (`true`) on empty or overflowing spans.
#[cfg(target_os = "macos")]
fn range_overlaps_changed(at: usize, size: usize, changed: &[(usize, usize)]) -> bool {
    if size == 0 {
        return true;
    }
    let Some(end) = at.checked_add(size) else {
        return true;
    };
    if changed.is_empty() {
        return false;
    }
    let i = changed.partition_point(|&(_, e)| e <= at);
    changed.get(i).is_some_and(|&(s, _)| s < end)
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            limit: 0,
            live: 0,
            serial: 0,
            next_check: 0,
            last_budget_frame: u64::MAX,
            frame_base: crate::frame::current(),
            logged: None,
            named: FastMap::default(),
            submission_pins: FastSet::default(),
            #[cfg(target_os = "macos")]
            frame_names: names::FrameNames::default(),
            layouts: std::cell::RefCell::new(FastMap::default()),
            alias_index: AliasIndex::default(),
            lru: LruList::default(),
            #[cfg(target_os = "macos")]
            ensure_touch_scratch: Vec::new(),
            #[cfg(target_os = "macos")]
            unmapped_probe_epoch: u64::MAX,
            #[cfg(target_os = "macos")]
            unmapped_probe_keys: FastMap::default(),
        }
    }
}

impl Budget {
    #[cfg(target_os = "macos")]
    fn sync_unmapped_probes(&mut self, pools: &PoolTable, pool_gen: u64, frame: u64) {
        if self.unmapped_probe_epoch == pool_gen {
            return;
        }
        if self.unmapped_probe_keys.is_empty() {
            self.unmapped_probe_epoch = pool_gen;
            return;
        }
        if self.unmapped_probe_epoch < pool_gen
            && let Some(changed) = pools.changed_since(self.unmapped_probe_epoch)
        {
            self.unmapped_probe_keys.retain(|_, &mut (at, size, added)| {
                frame != 0
                    && frame >= added
                    && frame.saturating_sub(added) < UNMAPPED_PROBE_TTL_FRAMES
                    && !range_overlaps_changed(at, size, &changed)
            });
        } else {
            self.unmapped_probe_keys.clear();
        }
        self.unmapped_probe_epoch = pool_gen;
    }

    #[cfg(target_os = "macos")]
    fn note_unmapped_probe(
        &mut self,
        key: usize,
        at: usize,
        size: usize,
        frame: u64,
        pools: &PoolTable,
        pool_gen: u64,
    ) {
        if frame == 0 {
            return;
        }
        self.sync_unmapped_probes(pools, pool_gen, frame);
        self.unmapped_probe_keys.insert(key, (at, size, frame));
    }

    #[cfg(target_os = "macos")]
    fn is_unmapped_probe(&self, key: usize, pool_gen: u64, frame: u64) -> bool {
        self.unmapped_probe_epoch == pool_gen
            && frame != 0
            && self
                .unmapped_probe_keys
                .get(&key)
                .is_some_and(|&(_, _, added)| {
                    frame >= added && frame.saturating_sub(added) < UNMAPPED_PROBE_TTL_FRAMES
                })
    }
    /// Whether the trace logs at this submission's check (once a second).
    fn trace_due(&self) -> bool {
        env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") && self.logged.is_none_or(|t| t.elapsed().as_secs() >= 1)
    }

    pub(super) fn layout_for(&self, key: usize, layout: &Layout) -> Arc<Layout> {
        let mut cache = self.layouts.borrow_mut();
        Arc::clone(cache.entry(key).or_insert_with(|| Arc::new(layout.clone())))
    }

    pub(super) fn forget_layout(&self, key: usize) {
        self.layouts.borrow_mut().remove(&key);
    }

    #[inline]
    pub(super) fn touch_lru(&mut self, key: usize, used: u64) {
        self.lru.touch(key, used);
    }

    /// Whether a budget eviction check is due at `(frame, serial)`.
    /// Once frames are advancing (`frame > frame_base`), eviction runs at most once per frame;
    /// before the first `Present` (or when `next_check == 0`), it falls back to `RECHECK`.
    #[inline]
    pub(super) fn check_due(&self, frame: u64, serial: u64) -> bool {
        if self.limit == 0 || self.live <= self.limit {
            return false;
        }
        if self.next_check == 0 {
            return true;
        }
        if frame > self.frame_base {
            frame != self.last_budget_frame
        } else {
            serial >= self.next_check
        }
    }
}

/// Submissions between checks while over budget with too little to give up.
pub(super) const RECHECK: u64 = 64;

/// The budget when Metal's working set leaves the title's memory too little (Series X on 16 GB).
/// Guess: about what a world frame samples; a smaller one would give up and remake textures each
/// frame.
pub const MIN_TEXTURE_BUDGET: u64 = 1536 << 20;

/// Measured sampled-texture working-set ceiling on a 36 GB Mac (recommended_working_set 28_753 MiB
/// minus ~13_667 MiB non-budget overhead). A configured budget in \[8192 MiB, this) thrash-evicts.
pub const MEASURED_WORKING_SET_TEXTURE_BUDGET: u64 = 15_086 << 20;

/// Bytes of host texture copies to allow: `BAREMETAL_METAL_TEXTURE_BUDGET_MB` MiB. Off (0) unless
/// that is set to a number, until there are runs on more machines.
pub fn texture_budget(var: Option<&str>) -> u64 {
    var.and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |mb| mb << 20)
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
    /// Sets the texture budget in bytes (0: none). A configured budget at or above 8192 MiB but
    /// below [`MEASURED_WORKING_SET_TEXTURE_BUDGET`] is raised to that ceiling so keep_to_budget
    /// does not thrash-evict the measured sampled working set.
    pub fn set_texture_budget(&mut self, bytes: u64) {
        const LAUNCHER_FLOOR: u64 = 8192 << 20;
        self.budget.limit = if bytes >= LAUNCHER_FLOOR && bytes < MEASURED_WORKING_SET_TEXTURE_BUDGET
        {
            MEASURED_WORKING_SET_TEXTURE_BUDGET
        } else {
            bytes
        };
        self.host.set_budget_limit(self.budget.limit);
    }

    /// Whether `t` (title texture `key`) may be given up: a sampled texture filled only from title
    /// memory (not a render target, depth or GPU-written texture, nor one ever viewed for unordered
    /// access), that no heap entry shows and no recorded or submitted work holds (the host's two
    /// references are all there are: `Title::textures` and the host's resources), and that this
    /// submission has not queued for upload or pinned for a heap-indexed draw.
    fn evictable(&self, key: usize, t: &Tracked<B>) -> bool {
        self.holds_only_memory(key, t)
            && Rc::strong_count(&t.texture) <= 2
            && !self.host.texture_in_use(key)
            && !self.heap_read_lately(key)
            && !(is_placed_key(key) && self.unloaded.contains(&key))
            && !self.is_named(key)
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
    /// in between cannot give them up. Nothing is read under the budget with nothing given up
    /// (`glue::submit` runs one submission at a time, so none goes over budget in between), unless
    /// the trace logs at this submission or covered entries may be cleared, so a named copy stays
    /// protected even before the first eviction with the budget off.
    #[must_use = "the names stay kept until handed to `let_named_go`"]
    /// Whether [`Self::keep_named`] has anything to do: over budget, a texture given up, or the
    /// trace due, or covered entries that may be cleared. Checked before the lists' snapshots.
    pub(super) fn names_wanted(&self) -> bool {
        let over = self
            .budget
            .check_due(crate::frame::current(), self.budget.serial.saturating_add(1));
        over || self.host.any_evicted() || self.budget.trace_due()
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

    pub(super) fn keep_named<'a>(&mut self, lists: impl Iterator<Item = &'a NativeList<B>>) -> FastSet<usize>
    where
        B: 'a,
    {
        // shortcut: a record changed after this read (before held work is encoded) still gets the
        // cleared entry and `take_wanted`; reading again at encoding needs the title's state there.
        let since = std::time::Instant::now();
        let held: Vec<Rc<NativeList<B>>> = self.held.segments().cloned().collect();
        let mut all: Vec<&NativeList<B>> = lists.collect();
        all.extend(held.iter().map(|l| &**l));
        // Refresh before readiness so cleared uploaded_mips fail closed into this round
        // (sync_dirty's refresh alone left remirror heap-Ok after keep_named already passed).
        #[cfg(target_os = "macos")]
        {
            self.refresh_pool_aliases();
            self.ensure_sample_ready_lists(&all);
        }
        if !self.names_wanted() {
            return FastSet::default();
        }
        let named = self.host.resources_named(all.into_iter());
        if lock_traced() {
            SYNC_PHASES[0].fetch_add(since.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.realize_names(&named);
        self.pin_names(&named);
        named
    }

    /// Consult heap + mip sample-ready for pending / shown slots in bound tables and, for
    /// heap-indexed draws, the bound resource heap outside those spans.
    #[cfg(target_os = "macos")]
    fn ensure_sample_ready_lists(&mut self, lists: &[&NativeList<B>]) {
        if !sample_ready::on() {
            return;
        }
        for list in lists {
            for cmd in &list.cmds {
                let (root, binding, res_heap, stage) = match cmd {
                    super::list::Cmd::Draw {
                        root,
                        binding,
                        heaps,
                        ..
                    } => (root.as_slice(), binding.as_deref(), heaps.0.as_ref(), "draw"),
                    super::list::Cmd::Dispatch {
                        root,
                        pso,
                        heaps,
                        ..
                    } => (
                        root.as_slice(),
                        pso.binding.as_ref(),
                        heaps.0.as_ref(),
                        "dispatch",
                    ),
                    _ => continue,
                };
                for (slot, r) in root.iter().enumerate() {
                    let Some(super::list::Root::Table(heap, at)) = r else {
                        continue;
                    };
                    if heap.kind != baremetal_backend::resources::HeapKind::Resource {
                        continue;
                    }
                    let end = NativeHost::<B>::table_span(heap, slot, *at, binding).end;
                    self.ensure_sample_ready_indices(heap, *at, end, stage);
                }
                // remirror_tables never visits bindless indices outside Root::Table spans.
                let heap_indexed = binding.is_some_and(|b| b.bake_meta().is_heap_draw);
                if heap_indexed
                    && let Some(heap) = res_heap
                    && heap.kind == baremetal_backend::resources::HeapKind::Resource
                {
                    self.ensure_sample_ready_indices(heap, 0, heap.count, "bindless");
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn ensure_sample_ready_indices(
        &mut self,
        heap: &super::list::NativeHeap<B>,
        at: usize,
        end: usize,
        stage: &'static str,
    ) {
        let mut indices = Vec::new();
        heap.pending_mirror
            .borrow()
            .for_each_in(at..end, |i, _| indices.push(i));
        // Mirrored shown entries too: heap Ok can still lack mip content for the live pool gen.
        for (i, _) in heap.shown_entries() {
            if i >= at && i < end {
                indices.push(i);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        for index in indices {
            self.ensure_sample_entry_ready(heap, index, stage);
        }
    }

    fn realize_names(&mut self, named: &FastSet<usize>) {
        self.host.clear_evicted_placed_again();
        for &key in named {
            if self.host.is_evicted(key) {
                self.realize(key);
            }
        }
    }

    fn pin_names(&mut self, named: &FastSet<usize>) {
        let serial = self.budget.serial;
        for &key in named {
            *self.budget.named.entry(key).or_default() += 1;
            let owner = self.owner_of(key);
            if let Some(t) = self.textures.get_mut(&owner) {
                t.used = serial;
                self.budget.lru.touch(owner, serial);
            }
        }
    }

    /// Whether `key` is pinned by the current submission (either explicitly in `budget.named`,
    /// via the active per-frame cached set while `frame_names.in_flight` is set, or by bake's
    /// heap-draw ensure pins).
    #[inline]
    pub(super) fn is_named(&self, key: usize) -> bool {
        self.budget.named.contains_key(&key)
            || self.budget.submission_pins.contains(&key)
            || (self.budget.frame_names.in_flight && self.budget.frame_names.keys.contains(&key))
    }

    /// Pins `key` (and its sharing owner) so [`Self::keep_to_budget`] cannot give it up under the
    /// submission that just ensured it for a heap-indexed draw.
    pub(crate) fn pin_submission_texture(&mut self, key: usize) {
        let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
        self.budget.submission_pins.insert(key);
        self.budget.submission_pins.insert(owner);
    }

    /// Clears bake ensure-pins from a prior submission before the next ensure pass re-pins.
    pub(crate) fn clear_submission_pins(&mut self) {
        self.budget.submission_pins.clear();
    }

    /// The submission that [`Self::keep_named`] returned `named` for is with its queue: what only
    /// it named may be given up again.
    pub(super) fn let_named_go(&mut self, named: FastSet<usize>) {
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
        self.keep_to_budget_for_frame(crate::frame::current());
    }

    pub(super) fn keep_to_budget_for_frame(&mut self, frame: u64) {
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
        let check = self.budget.check_due(frame, serial);
        if !check && !trace {
            return;
        }
        // guess: under BAREMETAL_COLD_HEAP_EVICT=1, evict memory-only textures still in a heap
        // after 128 idle submissions once their last executing GPU epoch has retired. Off by
        // default because compute dispatches or missed bindless reads can sample an unchanged
        // heap entry after it is cleared.
        const COLD_HEAP_IDLE: u64 = 128;
        if check && !trace {
            // Fast O(k) LRU walk: stop as soon as we have enough bytes to reach the 90% low-water mark.
            let low_water = self.budget.limit * 9 / 10;
            let target_free = self.budget.live.saturating_sub(low_water).max(over);
            let mut to_evict = Vec::new();
            let mut cold_heap = Vec::new();
            let mut freed_unshown = 0u64;
            let mut cur = self.budget.lru.head;
            let steps = self.budget.lru.len();
            for _ in 0..steps {
                if cur == LruList::NONE {
                    break;
                }
                let (key, node_used, next) = self.budget.lru.peek(cur);
                let Some(t) = self.textures.get(&key) else {
                    self.budget.lru.remove(key);
                    cur = next;
                    continue;
                };
                if t.used > node_used {
                    // Sync a direct `t.used` update made outside `Budget::touch_lru` (e.g. `title.rs`).
                    let used = t.used;
                    self.budget.lru.move_to_tail_idx(cur, used);
                    cur = next;
                    continue;
                }
                if self.is_named(key) {
                    self.textures.get_mut(&key).expect("listed").used = serial;
                    self.budget.lru.move_to_tail_idx(cur, serial);
                } else if self.evictable(key, t) {
                    to_evict.push(key);
                    freed_unshown += t.host_bytes;
                    if freed_unshown >= target_free {
                        break;
                    }
                } else if self.host.texture_in_use(key) {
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
                        self.budget.lru.move_to_tail_idx(cur, serial);
                    }
                }
                cur = next;
            }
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
            self.budget.last_budget_frame = frame;
            self.budget.next_check = serial + RECHECK;
            return;
        }
        let (mut candidates, mut cold_heap, mut shown) = (Vec::new(), Vec::new(), 0);
        let keys: Vec<usize> = self.textures.keys().copied().collect();
        for key in keys {
            let t = &self.textures[&key];
            let named = self.is_named(key);
            if named {
                shown += t.host_bytes;
                self.textures.get_mut(&key).expect("listed").used = serial;
                self.budget.lru.touch(key, serial);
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
                    self.budget.lru.touch(key, serial);
                }
            }
        }
        let evictable: u64 = candidates.iter().map(|c| c.1).sum();
        if check {
            // shortcut: evict down to a 90% low-water mark so subsequent frames do not thrash
            // right at the budget boundary.
            let low_water = self.budget.limit * 9 / 10;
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
            self.budget.last_budget_frame = frame;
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
    layout: Arc<Layout>,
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
        let owner = self.owner_of(old);
        let Some(t) = self.textures.get(&owner) else { return };
        let replaced = Replaced {
            version: self.host.version_of(old),
            memory: t.info.memory as usize,
            size: t.info.size,
            layout: self.budget.layout_for(owner, &t.info.layout),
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
        let (watched, dirty): (FastSet<usize>, FastSet<usize>) = watch(|w| (w.entries.keys().copied().collect(), w.dirty.clone()));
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

#[cfg(test)]
mod sample_mip_content_tests {
    use super::{
        SampleContentStage, SampleDependency, SampleMipContent, TextureInfo, honest_host_min_lod,
        honest_sampler_min_lod, sample_mip_content, sampled_title_mip,
    };
    use crate::native::host::mirror_tests::Recording;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use crate::native::title::Title;
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
    use std::sync::Arc;

    #[test]
    fn sample_before_mip_content_reports_upload_stage() {
        let miss = sample_mip_content(0, 0, 1, 1, SampleDependency::CpuUploaded);
        assert_eq!(
            miss,
            SampleMipContent {
                ready: false,
                incomplete: Some(SampleContentStage::Upload),
            }
        );
        let ready = sample_mip_content(1, 0, 1, 1, SampleDependency::CpuUploaded);
        assert_eq!(
            ready,
            SampleMipContent {
                ready: true,
                incomplete: None,
            },
            "uploaded mip must not be reported"
        );
        let alias = sample_mip_content(1, 0, 1, 2, SampleDependency::CpuUploaded);
        assert_eq!(alias.incomplete, Some(SampleContentStage::Alias));
    }

    #[test]
    fn sample_dependency_holds_under_producer_consumer_reorder() {
        let uploaded = 1u32;
        let alias_gen = 3u64;
        let before = sample_mip_content(
            uploaded,
            0,
            alias_gen,
            alias_gen,
            SampleDependency::GpuProducer {
                fence_seq: Some(5),
                consumer_encode_seq: 4,
            },
        );
        assert_eq!(before.incomplete, Some(SampleContentStage::Dependency));
        let same = sample_mip_content(
            uploaded,
            0,
            alias_gen,
            alias_gen,
            SampleDependency::GpuProducer {
                fence_seq: Some(5),
                consumer_encode_seq: 5,
            },
        );
        assert_eq!(same.incomplete, Some(SampleContentStage::Dependency));
        let after = sample_mip_content(
            uploaded,
            0,
            alias_gen,
            alias_gen,
            SampleDependency::GpuProducer {
                fence_seq: Some(5),
                consumer_encode_seq: 6,
            },
        );
        assert!(after.ready, "consumer after producer fence may sample");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sample_entry_ready_queues_unloaded_on_upload_stage() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(7));
        assert!(heap.mirrored.borrow().get(&0).is_none());
        t.ensure_sample_entry_ready(&heap, 0, "pixel");
        assert!(
            t.unloaded.contains(&7),
            "Upload stage must queue the shown texture for the commit upload round"
        );
        assert!(sample_ready::upload_attached() >= 1);
        let _ = slots;
    }

    // Bindless indices outside Root::Table spans: table-only readiness left pending → magenta.
    #[cfg(target_os = "macos")]
    #[test]
    fn sample_entry_ready_forces_bindless_pending_outside_table_span() {
        use crate::native::list::{Binding, Cmd, ComputePso, NativeList, Root};
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use std::rc::Rc;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let slots = vec![0u32; 32 * 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 32)
            .unwrap();
        let live = t.host.memory.generation();
        // Outside the bound table span (slot 0 covers only entry 0).
        let bindless = 20;
        heap.pending_mirror
            .borrow_mut()
            .insert(bindless, ([0u8; 12], live, 0));
        assert!(
            heap.sample_entry_ready(bindless, live).is_err(),
            "pending at live gen must be not-ready before keep_named"
        );
        let binding = Binding {
            heap: true,
            table_entries: vec![(0, 1)],
            name: "bindless_sample_ready".into(),
            ..Binding::default()
        };
        let mut list = NativeList::default();
        list.cmds.push(Cmd::Dispatch {
            pso: Rc::new(ComputePso {
                pso: (),
                threads: [64, 1, 1],
                binding: Some(binding),
            }),
            root: vec![Some(Root::Table(heap.clone(), 0))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [64, 1, 1],
            indirect: None,
            count: None,
            records: (0, 1),
        });
        let before = sample_ready::forced_mirror();
        let _named = t.keep_named(std::iter::once(&list));
        assert!(
            sample_ready::forced_mirror() > before,
            "heap-indexed dispatch must force pending mirrors outside the Root::Table span"
        );
        assert!(
            heap.pending_mirror.borrow().get(&bindless).is_none(),
            "bindless pending mirror must be cleared before sync/encode"
        );
        let _ = slots;
    }

    /// present_1600: after pool-alias invalidate clears uploaded_mips, remirror must see unready.
    #[cfg(target_os = "macos")]
    #[test]
    fn magenta_slab_alias_invalidate_marks_unready_for_remirror_gate() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use crate::native::host::MirrorStamp;
        use crate::native::memory::PoolInfo;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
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
        let pool_mem = vec![0xAAu8; size];
        let pool = PoolInfo {
            id: 41,
            base: pool_mem.as_ptr() as usize,
            len: size,
            memory_entry: None,
        };
        pools.pool_created(&pool);
        let va = 0x7_2000_0000usize;
        pools.mapped(va, size, &pool, 0);

        let mut t = Title::new(Recording::default(), pools.clone());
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
                memory: va as *const u8,
                size,
            },
        );
        assert!(t.realize(1));
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            tr.uploaded_mips = 1;
            tr.blank = false;
        }
        t.host.clear_sample_content_unready(1);
        t.unloaded.remove(&1);
        t.pool_alias_gen = pools.generation();

        let pool_mem2 = vec![0xBBu8; size];
        let pool2 = PoolInfo {
            id: 42,
            base: pool_mem2.as_ptr() as usize,
            len: size,
            memory_entry: None,
        };
        pools.pool_created(&pool2);
        pools.mapped(va, size, &pool2, 0);
        t.refresh_pool_aliases();
        assert!(
            t.host.sample_content_unready(1),
            "alias invalidate must mark content unready for remirror"
        );
        assert_eq!(t.textures[&1].uploaded_mips, 0);

        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        let live = t.host.memory.generation();
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], live, 0, false, false, false, Some((1, 1))),
        );
        assert!(heap.sample_entry_ready(0, live).is_ok());
        let before = sample_ready::mip_upload_attached();
        t.host
            .ensure_sample_entry_ready(&heap, 0, live, "table");
        assert!(
            sample_ready::mip_upload_attached() > before,
            "remirror gate must force Upload after alias cleared mips under a heap-Ok bind"
        );
        assert!(
            t.host.take_sample_uploads().contains(&1),
            "unready key must join the pre-commit upload round"
        );
        let _ = (slots, pool_mem, pool_mem2);
    }

    // Shown+mirrored with clear uploaded_mips: heap sample_entry_ready is Ok; mip model must Upload.
    #[cfg(target_os = "macos")]
    #[test]
    fn sample_mip_content_attaches_upload_when_shown_mirrored_lacks_mips() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use crate::native::host::MirrorStamp;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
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
        let size = layout.size as usize;
        let mem = vec![0u8; size];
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
                size,
            },
        );
        assert!(t.realize(1));
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 0;
            tr.uploaded_mips = 0;
            tr.blank = false;
        }
        t.unloaded.remove(&1);
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        let live = t.host.memory.generation();
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], live, 0, false, false, false, Some((1, 1))),
        );
        assert!(
            heap.sample_entry_ready(0, live).is_ok(),
            "mirrored shown entry is heap-ready; mip model must still gate"
        );
        let before = sample_ready::mip_upload_attached();
        t.ensure_sample_entry_ready(&heap, 0, "draw");
        assert!(
            sample_ready::mip_upload_attached() > before,
            "sample_mip_content_of Upload must attach the upload round"
        );
        assert!(
            t.unloaded.contains(&1),
            "Upload stage must queue the shown texture for sync_dirty"
        );
        assert!(
            t.host.take_sample_uploads().contains(&1),
            "shown key must be queued for the pre-commit upload round"
        );
        let _ = (slots, mem);
    }

    // Live pool gen advanced under a still-uploaded binding before refresh_pool_aliases.
    #[cfg(target_os = "macos")]
    #[test]
    fn sample_mip_content_forces_alias_when_live_pool_gen_advances() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use crate::native::host::MirrorStamp;
        use crate::native::memory::PoolInfo;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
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
        let pool_mem = vec![0xAAu8; size];
        let pool = PoolInfo {
            id: 31,
            base: pool_mem.as_ptr() as usize,
            len: size,
            memory_entry: None,
        };
        pools.pool_created(&pool);
        let va = 0x7_1000_0000usize;
        pools.mapped(va, size, &pool, 0);

        let mut t = Title::new(Recording::default(), pools.clone());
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
                memory: va as *const u8,
                size,
            },
        );
        assert!(t.realize(1));
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            tr.uploaded_mips = 1;
            tr.blank = false;
        }
        t.unloaded.remove(&1);
        t.pool_alias_gen = pools.generation();
        // Remap bumps live gen while content still claims the prior alias gen.
        let pool_mem2 = vec![0xBBu8; size];
        let pool2 = PoolInfo {
            id: 32,
            base: pool_mem2.as_ptr() as usize,
            len: size,
            memory_entry: None,
        };
        pools.pool_created(&pool2);
        pools.mapped(va, size, &pool2, 0);
        let live = pools.generation();
        assert_ne!(t.pool_alias_gen, live, "content gen must lag live for Alias");

        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], t.pool_alias_gen, 0, false, false, false, Some((1, 1))),
        );
        assert!(heap.sample_entry_ready(0, live).is_ok());
        let before = sample_ready::mip_forced_mirror();
        t.ensure_sample_entry_ready(&heap, 0, "draw");
        assert!(
            sample_ready::mip_forced_mirror() > before,
            "sample_mip_content_of Alias must force a remirror before draw"
        );
        let _ = (slots, pool_mem, pool_mem2);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sample_mip_content_switch_off_is_noop() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use crate::native::host::MirrorStamp;

        sample_ready::reset_counts();
        let _off = sample_ready::force(false);
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 8,
            height: 8,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let mem = vec![0u8; size];
        t.texture_created(
            1,
            TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 8,
                height: 8,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: mem.as_ptr(),
                size,
            },
        );
        assert!(t.realize(1));
        t.textures.get_mut(&1).unwrap().uploaded_mips = 0;
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], 0, 0, false, false, false, Some((1, 1))),
        );
        t.ensure_sample_entry_ready(&heap, 0, "draw");
        assert_eq!(sample_ready::mip_upload_attached(), 0);
        assert_eq!(sample_ready::mip_forced_mirror(), 0);
        assert!(t.host.take_sample_uploads().is_empty());
        let _ = (slots, mem);
    }

    #[test]
    fn alias_origin_remap_queues_reupload_before_sample() {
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
        let pool_mem1 = vec![0xAAu8; size];
        let pool_mem2 = vec![0xBBu8; size];
        let pool1 = PoolInfo {
            id: 21,
            base: pool_mem1.as_ptr() as usize,
            len: size,
            memory_entry: None,
        };
        let pool2 = PoolInfo {
            id: 22,
            base: pool_mem2.as_ptr() as usize,
            len: size,
            memory_entry: None,
        };
        pools.pool_created(&pool1);
        pools.pool_created(&pool2);
        let va = 0x7_0000_0000usize;
        pools.mapped(va, size, &pool1, 0);

        let mut t = Title::new(Recording::default(), pools.clone());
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
                memory: va as *const u8,
                size,
            },
        );
        assert!(t.realize(1));
        // Simulate a completed first upload so the texture is live-bound.
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            tr.uploaded_mips = 1;
            tr.blank = false;
        }
        t.unloaded.remove(&1);
        let alias_gen = t.pool_alias_gen;
        let ok = t.sample_mip_content_of(1, 0, alias_gen, alias_gen, SampleDependency::CpuUploaded);
        assert!(ok.ready, "uploaded mip at matching gen must be ready");

        // Remap the owner's VA onto different pool pages (heap reuse under a live binding).
        pools.mapped(va, size, &pool2, 0);
        t.refresh_pool_aliases();
        assert!(
            t.unloaded.contains(&1),
            "alias remap must queue re-upload before the next sample"
        );
        assert_eq!(t.textures[&1].uploads, 0);
        assert_eq!(t.textures[&1].uploaded_mips, 0);
        // Simulated consumer encode before the re-upload completes: report Upload.
        let early = t.sample_mip_content_of(1, 0, alias_gen, t.pool_alias_gen, SampleDependency::CpuUploaded);
        assert_eq!(
            early.incomplete,
            Some(SampleContentStage::Upload),
            "sample before re-upload must report Upload"
        );
        // Producer upload then consumer: ready again.
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            tr.uploaded_mips = 1;
        }
        t.unloaded.remove(&1);
        let live = t.pool_alias_gen;
        let late = t.sample_mip_content_of(1, 0, live, live, SampleDependency::CpuUploaded);
        assert!(late.ready, "after re-upload, sample must not be reported");
        let _ = (pool_mem1, pool_mem2);
    }

    #[test]
    fn mip_lod_honest_min_lod_shifts_clamp_after_trim() {
        use super::trimmed_lod;
        trimmed_lod::reset_counts();
        let _on = trimmed_lod::force(true);
        assert_eq!(honest_host_min_lod(3.0, 0, 2), 1.0);
        assert!(trimmed_lod::adjusted() >= 1);
        assert_eq!(honest_host_min_lod(0.0, 0, 2), 0.0, "zero clamp stays zero in host space");
        let _off = trimmed_lod::force(false);
        assert_eq!(
            honest_host_min_lod(3.0, 0, 2),
            3.0,
            "kill switch keeps today's unadjusted clamp"
        );
    }

    #[test]
    fn mip_lod_honest_min_lod_fail_closed_on_non_finite() {
        use super::trimmed_lod;
        trimmed_lod::reset_counts();
        let _on = trimmed_lod::force(true);
        assert!(
            honest_host_min_lod(f32::NAN, 0, 1).is_nan(),
            "non-finite clamp must keep today's value"
        );
        assert!(trimmed_lod::uncomputable() >= 1);
    }

    #[test]
    fn mip_lod_sampled_title_mip_raises_to_host_dropped_and_sampler_floor() {
        assert_eq!(sampled_title_mip(0, 0.0, 0.0, 0), 0);
        assert_eq!(sampled_title_mip(0, 0.0, 0.0, 2), 2);
        assert_eq!(sampled_title_mip(1, 1.5, 0.0, 0), 2);
        assert_eq!(sampled_title_mip(0, 0.0, 3.25, 1), 3);
    }

    #[test]
    fn mip_lod_honest_sampler_min_lod_remaps_or_keeps_today() {
        use super::trimmed_lod;
        trimmed_lod::reset_counts();
        let _on = trimmed_lod::force(true);
        assert_eq!(honest_sampler_min_lod(3.0, 2), Some(1.0));
        assert_eq!(honest_sampler_min_lod(0.5, 0), None, "no drop: keep today");
        let _off = trimmed_lod::force(false);
        assert_eq!(honest_sampler_min_lod(3.0, 2), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mip_lod_readiness_uses_dropped_mip_not_missing_base() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use super::sample_mip_lod;
        use crate::native::host::MirrorStamp;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let _mip_on = sample_mip_lod::force(true);
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 4,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let mem = vec![0u8; size];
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
                size,
            },
        );
        assert!(t.realize(1));
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            // Host omitted title mip 0; only title mip 1 is uploaded.
            tr.dropped = 1;
            tr.uploaded_mips = 1 << 1;
            tr.blank = false;
        }
        t.unloaded.remove(&1);
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        let live = t.host.memory.generation();
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], live, 0, false, false, false, Some((1, 1))),
        );
        let before = sample_ready::mip_upload_attached();
        t.ensure_sample_entry_ready(&heap, 0, "draw");
        assert_eq!(
            sample_ready::mip_upload_attached(),
            before,
            "sampled mip is the kept level; must not treat clear mip-0 bit as Upload"
        );
        assert!(!t.unloaded.contains(&1));
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mip_lod_readiness_miss_on_sampler_floor_mip() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use super::sample_mip_lod;
        use crate::native::host::MirrorStamp;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let _mip_on = sample_mip_lod::force(true);
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 32,
            height: 32,
            depth: 1,
            mips: 4,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let mem = vec![0u8; size];
        t.texture_created(
            1,
            TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 32,
                height: 32,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: mem.as_ptr(),
                size,
            },
        );
        assert!(t.realize(1));
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            tr.dropped = 0;
            tr.uploaded_mips = 1; // only mip 0
            tr.blank = false;
        }
        t.unloaded.remove(&1);
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        let live = t.host.memory.generation();
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], live, 0, false, false, false, Some((1, 1))),
        );
        assert_eq!(
            t.sample_entry_content_ready_at(&heap, 0, live, 0, 0.0, 2.0),
            Err(SampleContentStage::Upload),
            "sampler MinLOD 2 must check mip 2, not mip 0"
        );
        let before = sample_ready::mip_upload_attached();
        // ensure path uses dropped floor only (sampler unknown); force via content_ready action:
        let mip = sampled_title_mip(0, 0.0, 2.0, 0);
        assert_eq!(mip, 2);
        let content = t.sample_mip_content_of(1, mip, t.pool_alias_gen, live, SampleDependency::CpuUploaded);
        assert_eq!(content.incomplete, Some(SampleContentStage::Upload));
        assert_eq!(sample_ready::mip_upload_attached(), before);
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mip_lod_readiness_kill_switch_keeps_mip_zero_check() {
        use baremetal_backend::resources::HeapKind;
        use super::sample_ready;
        use super::sample_mip_lod;
        use crate::native::host::MirrorStamp;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let _mip_off = sample_mip_lod::force(false);
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 4,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize;
        let mem = vec![0u8; size];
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
                size,
            },
        );
        assert!(t.realize(1));
        {
            let tr = t.textures.get_mut(&1).unwrap();
            tr.uploads = 1;
            tr.dropped = 1;
            tr.uploaded_mips = 1 << 1;
            tr.blank = false;
        }
        t.unloaded.remove(&1);
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(1));
        let live = t.host.memory.generation();
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], live, 0, false, false, false, Some((1, 1))),
        );
        let before = sample_ready::mip_upload_attached();
        let non_base_before = sample_ready::mip_non_base();
        t.ensure_sample_entry_ready(&heap, 0, "draw");
        assert!(
            sample_ready::mip_upload_attached() > before,
            "SAMPLE_MIP_LOD=0 must keep today's mip-0 Upload when bit 0 is clear"
        );
        assert_eq!(
            sample_ready::mip_non_base(),
            non_base_before,
            "mip-0 miss must not count as non-base"
        );
        let _ = (slots, mem);
    }
}

#[cfg(test)]
mod place_budget_tests {
    use super::{MEASURED_WORKING_SET_TEXTURE_BUDGET, Title};
    use crate::native::host::mirror_tests::{CoveredCopies, Recording};
    use crate::native::list::NativeList;
    use crate::native::memory::PoolTable;
    use super::TextureInfo;
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
    use std::sync::Arc;

    #[test]
    fn set_texture_budget_raises_launcher_place_floor_to_measured_working_set() {
        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        t.set_texture_budget(8192 << 20);
        assert_eq!(t.budget.limit, MEASURED_WORKING_SET_TEXTURE_BUDGET);
        t.set_texture_budget(1);
        assert_eq!(t.budget.limit, 1, "tiny test budgets stay tiny");
        t.set_texture_budget(0);
        assert_eq!(t.budget.limit, 0, "0 stays off");
    }

    /// #1008: covered give-up under `budget.limit == 0` must not sticky-pin `any_evicted()`.
    #[test]
    fn covered_give_up_with_budget_off_does_not_sticky_any_evicted() {
        let mut f = CoveredCopies::new();
        f.title.covered_clear = false;
        assert_eq!(f.title.budget.limit, 0);
        let old = f.place(0, 32);
        let _new = f.place(0x800, 16);
        assert!(f.title.covered.contains_key(&old));
        f.title.give_up_covered();
        assert!(f.title.host.is_evicted(old), "key stays evicted for remake-on-name");
        assert!(
            !f.title.host.any_evicted(),
            "covered give-up with budget off must not make any_evicted sticky"
        );
        assert!(!f.title.names_wanted());

        // Same set under a real budget must still force the conservative path.
        f.title.set_texture_budget(1);
        assert!(
            f.title.host.any_evicted(),
            "a real budget eviction must force any_evicted"
        );
        f.title.set_texture_budget(0);
        assert!(!f.title.host.any_evicted());

        let address = f
            .title
            .placed
            .iter()
            .find(|&(_, &(k, _))| k == old)
            .map(|(&a, _)| a)
            .expect("placed address for old");
        f.title.texture_placed(address, old, 1, 32 * 32 * 4);
        assert!(
            f.title.host.any_evicted(),
            "re-placing an evicted key sets evicted_placed_again"
        );
        let _ = f.title.keep_named(std::iter::empty::<&NativeList<Recording>>());
        assert!(
            !f.title.host.any_evicted(),
            "realize_names clears evicted_placed_again"
        );
    }

    #[test]
    fn budget_eviction_does_make_any_evicted() {
        let host = crate::native::host::NativeHost::new(Recording::default());
        let key = 0x1008usize;
        host.set_budget_limit(1);
        host.evict_texture(key);
        assert!(host.is_evicted(key));
        assert!(host.any_evicted(), "budget.limit > 0 gates any_evicted on");
        host.set_budget_limit(0);
        assert!(!host.any_evicted(), "budget off without re-placement clears the gate");
        host.note_evicted_placed_again();
        assert!(host.any_evicted(), "evicted_placed_again restores the gate");
        host.clear_evicted_placed_again();
        assert!(!host.any_evicted());
    }

    #[test]
    fn unloaded_placed_texture_is_not_evicted_under_budget() {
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
        let address = mem.as_ptr() as u64;
        let key = super::placed_key(address, &[0; 14]);
        t.texture_created(
            key,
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
        assert!(t.realize(key));
        assert!(t.unloaded.contains(&key), "realize queues first upload");
        t.set_texture_budget(1);
        t.budget.next_check = 0;
        t.keep_to_budget();
        assert!(
            t.textures.contains_key(&key) && t.host.knows(key),
            "unloaded placed texture must not be given up before its submission uploads it"
        );
        let _ = mem;
    }
}

fn keys_to_sync(unloaded: &FastSet<usize>, dirty: &FastSet<usize>) -> Vec<usize> {
    unloaded.iter().chain(dirty.difference(unloaded)).copied().collect()
}

/// The textures of a title host, by title resource key.
pub type Textures<B> = FastMap<usize, Tracked<B>>;

/// A placed SRV described with more levels than its GPU-written RT at the same memory must share
/// that RT's host texture (`BAREMETAL_PLACED_SHARE`); keeping its own title-memory copy leaves the
/// consumer sampling zeros (black). Matches the phone produce-then-sample order: placed first,
/// then the RT object.
#[cfg(all(test, target_os = "macos"))]
#[test]
fn a_placed_view_with_more_levels_shares_its_gpu_written_rt() {
    use crate::native::host::mirror_tests::Recording;
    use baremetal_formats::texture::{Desc, Swizzle};
    use std::sync::atomic::Ordering;

    let _share = switch::force(switch::SHARE);
    let make = |mips: u32, format: u32, flags: u32, memory: *const u8| {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        TextureInfo {
            dimension: Dimension::Tex2d,
            format,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags,
            size: layout.size as usize,
            layout,
            memory,
        }
    };
    let memory = vec![0u8; 64 * 64 * 4 * 2];
    let ptr = memory.as_ptr();
    // DXGI 28 = RGBA8, 29 = RGBA8 sRGB: Metal-view-compatible, not the R9G9B9E5 narrow path.
    let object = make(1, 28, RENDER_TARGET, ptr);
    let view = make(3, 29, 0, ptr);
    assert!(
        object.layout.mips.len() < view.layout.mips.len(),
        "fixture: view describes more levels than the RT"
    );
    assert!(
        object.shows_placed_wide(&view),
        "wide share must allow a view with more levels (share_with cuts them)"
    );

    let mut title = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    let address = ptr as u64;
    let placed = placed_key(address, &[0; 14]);
    let obj = 0x2000_3040usize;
    assert!(is_placed_key(placed) && !is_placed_key(obj));

    title.placed.insert(address, (placed, 0));
    title.texture_created(placed, view);
    assert!(title.realize(placed), "placed view gets its own copy first");
    assert!(title.textures.contains_key(&placed), "title-memory copy (zeros) before the RT");
    let before = PLACED_ALIASED.load(Ordering::Relaxed);
    let own = title.host.texture_at(placed).expect("placed host texture");

    title.texture_created(obj, object);
    assert!(
        title.sharing_object(placed) == Some(obj),
        "RT created after the view moves the view onto the RT"
    );
    // share_with runs from alias_placed_late, and again from realize's share_late before the
    // first share records the view (nested): the counter must move.
    assert!(PLACED_ALIASED.load(Ordering::Relaxed) > before);
    assert!(!title.textures.contains_key(&placed), "zeroed copy is gone");
    let shown = title.host.texture_at(placed).expect("placed still shown");
    let producer = title.texture_of(obj).expect("RT host texture");
    assert!(std::rc::Rc::ptr_eq(&shown, &producer), "consumer samples the GPU-written RT");
    assert!(!std::rc::Rc::ptr_eq(&own, &shown), "not left on the title-memory copy");
    let _ = memory;
}

#[cfg(all(test, target_os = "macos"))]
#[path = "textures_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "textures_drop_top_mip_tests.rs"]
mod drop_top_mip_tests;

#[cfg(all(test, target_os = "macos"))]
#[path = "textures_offlock_probe_tests.rs"]
mod offlock_probe_tests;

#[cfg(all(test, target_os = "macos"))]
#[path = "textures_barrier_ownership_tests.rs"]
mod barrier_ownership_tests;
