//! Synthetic compute boundaries from the buffer-hazard tracker (#681).

use super::compute_barriers::{ComputeBarriers, DependencyMode, exact_hazard_mode};
use crate::backend::{BarrierBefore, ComputeBackend, Dispatch, HeapRange};
use crate::frame_time::{self, Metric};
use crate::gfx::{Heap, Res};
use crate::metal::Metal;
use baremetal_core::fast_hash::HashMap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::Message;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLResource, MTLTexture};
use std::ptr::NonNull;
#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    /// Test-only override for `BAREMETAL_COMPUTE_WAVE_NARROW` (OnceLock is process-latched).
    static FORCE_WAVE_NARROW: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_IMAGE_ONLY_NARROW` (OnceLock is process-latched).
    static FORCE_IMAGE_ONLY_NARROW: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES` (OnceLock is process-latched).
    static FORCE_TRUST_NO_TEX_WRITES: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_DEFER_SYNTH_TEX` (OnceLock is process-latched).
    static TEST_DEFER_SYNTH_TEX: Cell<Option<u8>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_SAME_PIPE_WAVE` (OnceLock is process-latched).
    static TEST_SAME_PIPE_WAVE: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_PER_TEX_TRACK` (OnceLock is process-latched).
    static FORCE_PER_TEX_TRACK: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_TEX_RESOURCE_BARRIERS` (OnceLock is process-latched).
    static FORCE_TEX_RESOURCE_BARRIERS: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for allowlisted `BAREMETAL_FAST_IR=nobounds_compute` + `BAREMETAL_BOUNDS_SHADERS`.
    static FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_DEP_BARRIERS` (OnceLock is process-latched).
    static FORCE_DEPENDENCY_MODE: Cell<Option<DependencyMode>> = const { Cell::new(None) };
    /// Test-only override for `BAREMETAL_COMPUTE_WAVE_DAG` (OnceLock is process-latched).
    static FORCE_COMPUTE_WAVE_DAG: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_compute_wave_dag_for_test(on: Option<bool>) {
    FORCE_COMPUTE_WAVE_DAG.with(|c| c.set(on));
}

/// `BAREMETAL_COMPUTE_WAVE_DAG=1` (default OFF): epoch-bounded topological wave levelization
/// inside safe compute epochs so interleaved independent producer->consumer chains share waves.
#[inline]
pub(super) fn compute_wave_dag_enabled() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_COMPUTE_WAVE_DAG.with(|c| c.get()) {
            return v;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_WAVE_DAG").as_deref() == Ok("1"))
}

/// `BAREMETAL_TRACE_COMPUTE_WAVE_DAG=1` (default OFF): log periodic Wave DAG scheduling stats.
#[inline]
fn trace_compute_wave_dag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_TRACE_COMPUTE_WAVE_DAG").as_deref() == Ok("1"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeapUnkReason {
    Incomp,
    Bounds,
    PoolPairs,
    SlotOob,
    EffWords,
    BufResolve,
    TexId,
    TypedResolve,
    Indirect,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct BufResolveDiag {
    br_meta_hi: u64,
    br_past_end: u64,
    br_no_pool: u64,
}

struct WaveDagCounters {
    passes: std::sync::atomic::AtomicU64,
    epochs_scheduled: std::sync::atomic::AtomicU64,
    ep_too_small: std::sync::atomic::AtomicU64,
    ep_no_saving: std::sync::atomic::AtomicU64,
    hard_fences: std::sync::atomic::AtomicU64,
    hf_pass1_unk: std::sync::atomic::AtomicU64,
    hf_hard_unk: std::sync::atomic::AtomicU64,
    hf_whole_buf: std::sync::atomic::AtomicU64,
    hf_heap_unk: std::sync::atomic::AtomicU64,
    hf_all_writes: std::sync::atomic::AtomicU64,
    hf_ub_tex_w: std::sync::atomic::AtomicU64,
    hf_nonshader_unres: std::sync::atomic::AtomicU64,
    hf_ind_unres: std::sync::atomic::AtomicU64,
    hf_ind_written: std::sync::atomic::AtomicU64,
    hu_incomp: std::sync::atomic::AtomicU64,
    hu_bounds: std::sync::atomic::AtomicU64,
    hu_pool_pairs: std::sync::atomic::AtomicU64,
    hu_slot_oob: std::sync::atomic::AtomicU64,
    hu_eff_words: std::sync::atomic::AtomicU64,
    hu_buf_resolve: std::sync::atomic::AtomicU64,
    hu_tex_id: std::sync::atomic::AtomicU64,
    hu_typed_resolve: std::sync::atomic::AtomicU64,
    hu_indirect: std::sync::atomic::AtomicU64,
    br_meta_hi: std::sync::atomic::AtomicU64,
    br_past_end: std::sync::atomic::AtomicU64,
    br_no_pool: std::sync::atomic::AtomicU64,
    dag_prewave_preserved: std::sync::atomic::AtomicU64,
    dag_tb_bypass: std::sync::atomic::AtomicU64,
    barriers_before: std::sync::atomic::AtomicU64,
    barriers_after: std::sync::atomic::AtomicU64,
    barriers_saved: std::sync::atomic::AtomicU64,
}

static WAVE_DAG_STATS: WaveDagCounters = WaveDagCounters {
    passes: std::sync::atomic::AtomicU64::new(0),
    epochs_scheduled: std::sync::atomic::AtomicU64::new(0),
    ep_too_small: std::sync::atomic::AtomicU64::new(0),
    ep_no_saving: std::sync::atomic::AtomicU64::new(0),
    hard_fences: std::sync::atomic::AtomicU64::new(0),
    hf_pass1_unk: std::sync::atomic::AtomicU64::new(0),
    hf_hard_unk: std::sync::atomic::AtomicU64::new(0),
    hf_whole_buf: std::sync::atomic::AtomicU64::new(0),
    hf_heap_unk: std::sync::atomic::AtomicU64::new(0),
    hf_all_writes: std::sync::atomic::AtomicU64::new(0),
    hf_ub_tex_w: std::sync::atomic::AtomicU64::new(0),
    hf_nonshader_unres: std::sync::atomic::AtomicU64::new(0),
    hf_ind_unres: std::sync::atomic::AtomicU64::new(0),
    hf_ind_written: std::sync::atomic::AtomicU64::new(0),
    hu_incomp: std::sync::atomic::AtomicU64::new(0),
    hu_bounds: std::sync::atomic::AtomicU64::new(0),
    hu_pool_pairs: std::sync::atomic::AtomicU64::new(0),
    hu_slot_oob: std::sync::atomic::AtomicU64::new(0),
    hu_eff_words: std::sync::atomic::AtomicU64::new(0),
    hu_buf_resolve: std::sync::atomic::AtomicU64::new(0),
    hu_tex_id: std::sync::atomic::AtomicU64::new(0),
    hu_typed_resolve: std::sync::atomic::AtomicU64::new(0),
    hu_indirect: std::sync::atomic::AtomicU64::new(0),
    br_meta_hi: std::sync::atomic::AtomicU64::new(0),
    br_past_end: std::sync::atomic::AtomicU64::new(0),
    br_no_pool: std::sync::atomic::AtomicU64::new(0),
    dag_prewave_preserved: std::sync::atomic::AtomicU64::new(0),
    dag_tb_bypass: std::sync::atomic::AtomicU64::new(0),
    barriers_before: std::sync::atomic::AtomicU64::new(0),
    barriers_after: std::sync::atomic::AtomicU64::new(0),
    barriers_saved: std::sync::atomic::AtomicU64::new(0),
};

#[derive(Default)]
struct WaveDagPassStats {
    epochs_scheduled: u64,
    ep_too_small: u64,
    ep_no_saving: u64,
    hard_fences: u64,
    hf_pass1_unk: u64,
    hf_hard_unk: u64,
    hf_whole_buf: u64,
    hf_heap_unk: u64,
    hf_all_writes: u64,
    hf_ub_tex_w: u64,
    hf_nonshader_unres: u64,
    hf_ind_unres: u64,
    hf_ind_written: u64,
    hu_incomp: u64,
    hu_bounds: u64,
    hu_pool_pairs: u64,
    hu_slot_oob: u64,
    hu_eff_words: u64,
    hu_buf_resolve: u64,
    hu_tex_id: u64,
    hu_typed_resolve: u64,
    hu_indirect: u64,
    br_meta_hi: u64,
    br_past_end: u64,
    br_no_pool: u64,
    dag_prewave_preserved: u64,
    dag_tb_bypass: u64,
    barriers_before: u64,
    barriers_after: u64,
    barriers_saved: u64,
}

fn record_wave_dag_stats(s: &WaveDagPassStats) {
    use std::sync::atomic::Ordering::Relaxed;
    WAVE_DAG_STATS.epochs_scheduled.fetch_add(s.epochs_scheduled, Relaxed);
    WAVE_DAG_STATS.ep_too_small.fetch_add(s.ep_too_small, Relaxed);
    WAVE_DAG_STATS.ep_no_saving.fetch_add(s.ep_no_saving, Relaxed);
    WAVE_DAG_STATS.hard_fences.fetch_add(s.hard_fences, Relaxed);
    WAVE_DAG_STATS.hf_pass1_unk.fetch_add(s.hf_pass1_unk, Relaxed);
    WAVE_DAG_STATS.hf_hard_unk.fetch_add(s.hf_hard_unk, Relaxed);
    WAVE_DAG_STATS.hf_whole_buf.fetch_add(s.hf_whole_buf, Relaxed);
    WAVE_DAG_STATS.hf_heap_unk.fetch_add(s.hf_heap_unk, Relaxed);
    WAVE_DAG_STATS.hf_all_writes.fetch_add(s.hf_all_writes, Relaxed);
    WAVE_DAG_STATS.hf_ub_tex_w.fetch_add(s.hf_ub_tex_w, Relaxed);
    WAVE_DAG_STATS.hf_nonshader_unres.fetch_add(s.hf_nonshader_unres, Relaxed);
    WAVE_DAG_STATS.hf_ind_unres.fetch_add(s.hf_ind_unres, Relaxed);
    WAVE_DAG_STATS.hf_ind_written.fetch_add(s.hf_ind_written, Relaxed);
    WAVE_DAG_STATS.hu_incomp.fetch_add(s.hu_incomp, Relaxed);
    WAVE_DAG_STATS.hu_bounds.fetch_add(s.hu_bounds, Relaxed);
    WAVE_DAG_STATS.hu_pool_pairs.fetch_add(s.hu_pool_pairs, Relaxed);
    WAVE_DAG_STATS.hu_slot_oob.fetch_add(s.hu_slot_oob, Relaxed);
    WAVE_DAG_STATS.hu_eff_words.fetch_add(s.hu_eff_words, Relaxed);
    WAVE_DAG_STATS.hu_buf_resolve.fetch_add(s.hu_buf_resolve, Relaxed);
    WAVE_DAG_STATS.hu_tex_id.fetch_add(s.hu_tex_id, Relaxed);
    WAVE_DAG_STATS.hu_typed_resolve.fetch_add(s.hu_typed_resolve, Relaxed);
    WAVE_DAG_STATS.hu_indirect.fetch_add(s.hu_indirect, Relaxed);
    WAVE_DAG_STATS.br_meta_hi.fetch_add(s.br_meta_hi, Relaxed);
    WAVE_DAG_STATS.br_past_end.fetch_add(s.br_past_end, Relaxed);
    WAVE_DAG_STATS.br_no_pool.fetch_add(s.br_no_pool, Relaxed);
    WAVE_DAG_STATS.dag_prewave_preserved.fetch_add(s.dag_prewave_preserved, Relaxed);
    WAVE_DAG_STATS.dag_tb_bypass.fetch_add(s.dag_tb_bypass, Relaxed);
    WAVE_DAG_STATS.barriers_before.fetch_add(s.barriers_before, Relaxed);
    WAVE_DAG_STATS.barriers_after.fetch_add(s.barriers_after, Relaxed);
    WAVE_DAG_STATS.barriers_saved.fetch_add(s.barriers_saved, Relaxed);
    let n = WAVE_DAG_STATS.passes.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(1000) {
        tracing::info!(
            passes = n,
            epochs_scheduled = WAVE_DAG_STATS.epochs_scheduled.load(Relaxed),
            ep_too_small = WAVE_DAG_STATS.ep_too_small.load(Relaxed),
            ep_no_saving = WAVE_DAG_STATS.ep_no_saving.load(Relaxed),
            hard_fences = WAVE_DAG_STATS.hard_fences.load(Relaxed),
            hf_pass1_unk = WAVE_DAG_STATS.hf_pass1_unk.load(Relaxed),
            hf_hard_unk = WAVE_DAG_STATS.hf_hard_unk.load(Relaxed),
            hf_whole_buf = WAVE_DAG_STATS.hf_whole_buf.load(Relaxed),
            hf_heap_unk = WAVE_DAG_STATS.hf_heap_unk.load(Relaxed),
            hf_all_writes = WAVE_DAG_STATS.hf_all_writes.load(Relaxed),
            hf_ub_tex_w = WAVE_DAG_STATS.hf_ub_tex_w.load(Relaxed),
            hf_nonshader_unres = WAVE_DAG_STATS.hf_nonshader_unres.load(Relaxed),
            hf_ind_unres = WAVE_DAG_STATS.hf_ind_unres.load(Relaxed),
            hf_ind_written = WAVE_DAG_STATS.hf_ind_written.load(Relaxed),
            hu_incomp = WAVE_DAG_STATS.hu_incomp.load(Relaxed),
            hu_bounds = WAVE_DAG_STATS.hu_bounds.load(Relaxed),
            hu_pool_pairs = WAVE_DAG_STATS.hu_pool_pairs.load(Relaxed),
            hu_slot_oob = WAVE_DAG_STATS.hu_slot_oob.load(Relaxed),
            hu_eff_words = WAVE_DAG_STATS.hu_eff_words.load(Relaxed),
            hu_buf_resolve = WAVE_DAG_STATS.hu_buf_resolve.load(Relaxed),
            hu_tex_id = WAVE_DAG_STATS.hu_tex_id.load(Relaxed),
            hu_typed_resolve = WAVE_DAG_STATS.hu_typed_resolve.load(Relaxed),
            hu_indirect = WAVE_DAG_STATS.hu_indirect.load(Relaxed),
            br_meta_hi = WAVE_DAG_STATS.br_meta_hi.load(Relaxed),
            br_past_end = WAVE_DAG_STATS.br_past_end.load(Relaxed),
            br_no_pool = WAVE_DAG_STATS.br_no_pool.load(Relaxed),
            dag_prewave_preserved = WAVE_DAG_STATS.dag_prewave_preserved.load(Relaxed),
            dag_tb_bypass = WAVE_DAG_STATS.dag_tb_bypass.load(Relaxed),
            barriers_before = WAVE_DAG_STATS.barriers_before.load(Relaxed),
            barriers_after = WAVE_DAG_STATS.barriers_after.load(Relaxed),
            barriers_saved = WAVE_DAG_STATS.barriers_saved.load(Relaxed),
            "compute wave dag"
        );
    }
}

#[inline]
fn title_dependency_mode() -> DependencyMode {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_DEPENDENCY_MODE.with(|c| c.get()) {
            return v;
        }
    }
    super::compute_barriers::dependency_mode()
}

/// True only when `BAREMETAL_FAST_IR=nobounds_compute` is paired with a `BAREMETAL_BOUNDS_SHADERS`
/// setting that protects the built-in sentinel shaders (`default`/`1`/`on`/`all`). Under this mode,
/// every sentinel OOB compute shader keeps `BOUNDS_CHECK` (`d.pipeline.2 == true`), while remaining
/// compute shaders have bounds checks stripped specifically because their accesses are bounded.
fn parse_allowlisted_nobounds_compute(fast_ir: Option<&str>, bounds_shaders: Option<&str>) -> bool {
    if !matches!(fast_ir.map(str::trim), Some("nobounds_compute" | "1")) {
        return false;
    }
    let val = bounds_shaders.map(str::trim).unwrap_or_default();
    match val.to_ascii_lowercase().as_str() {
        "1" | "on" | "default" | "all" => true,
        "" | "0" | "off" | "none" => false,
        other => other
            .split([',', ';', ' '])
            .map(str::trim)
            .any(|tok| tok == "default"),
    }
}

#[inline]
fn allowlisted_nobounds_compute_active() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE.with(|c| c.get()) {
            return v;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_allowlisted_nobounds_compute(
            std::env::var("BAREMETAL_FAST_IR").ok().as_deref(),
            std::env::var("BAREMETAL_BOUNDS_SHADERS").ok().as_deref(),
        )
    })
}

/// True when `BAREMETAL_FAST_IR` is actively stripping MSC bounds checks without an allowlist
/// protecting the known OOB sentinel shaders.
#[inline]
fn fast_ir_stripping_unprotected() -> bool {
    static STRIPPING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stripping = *STRIPPING.get_or_init(|| {
        matches!(
            std::env::var("BAREMETAL_FAST_IR").ok().as_deref().map(str::trim),
            Some("nobounds_compute" | "1")
        )
    });
    stripping && !allowlisted_nobounds_compute_active()
}

#[inline]
fn wave_narrow_active() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_WAVE_NARROW.with(|c| c.get()) {
            return v;
        }
    }
    super::compute_barriers::wave_narrow_enabled()
}

/// `BAREMETAL_COMPUTE_IMAGE_ONLY_NARROW=1` (default off): image-only Wave B may narrow under `!owed_tex_write`.
#[inline]
fn image_only_narrow_enabled() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_IMAGE_ONLY_NARROW.with(|c| c.get()) {
            return v;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_IMAGE_ONLY_NARROW").as_deref() == Ok("1"))
}

/// `BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES=1` (default off): trust `writes_textures == false`
/// (fail-closed DXIL scan) and skip `range_writes_tex` / root-view texture poisoning.
#[inline]
fn trust_no_tex_writes_enabled() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_TRUST_NO_TEX_WRITES.with(|c| c.get()) {
            return v;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES").as_deref() == Ok("1"))
}

/// `BAREMETAL_COMPUTE_DEFER_SYNTH_TEX`:
/// - `0` / unset (default): off.
/// - `1`: synthetic barriers (`is_synthetic[start]`) may defer `owed_tex_write` and narrow to
///   `Buffers` / `memoryBarrierWithResources` when `!wave_tex || synthetic_raw_waw_safe_despite_wave_tex(...)`.
///   `owed_tex_write` / `owed_tex_from_shader` / `since_full_start` remain intact so the next
///   real `Title` barrier still flushes `Buffers|Textures`.
/// - `2`: same as `1`, and when `wave_tex` is true also allows narrowing a synthetic barrier if
///   every dispatch in `next_wave` has `!d.heap_access.reads_typed_buffers && !d.heap_access.all_writes`
///   (pure image/raw-buffer Wave B that cannot alias raw buffer writes via typed-buffer SRVs).
fn parse_defer_synth_tex(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

fn defer_synth_tex_mode() -> u8 {
    #[cfg(test)]
    if let Some(v) = TEST_DEFER_SYNTH_TEX.with(|c| c.get()) {
        return v;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        parse_defer_synth_tex(std::env::var("BAREMETAL_COMPUTE_DEFER_SYNTH_TEX").ok().as_deref())
    })
}

#[inline]
fn per_tex_track_active() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_PER_TEX_TRACK.with(|c| c.get()) {
            return v;
        }
    }
    super::compute_barriers::per_tex_track_enabled()
}

#[inline]
pub(super) fn tex_resource_barriers_enabled() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.get()) {
            return v;
        }
    }
    // PER_TEX_TRACK also enables exact tex+buf resource barriers on non-narrowed slots (v384 Full cut).
    per_tex_track_active() || super::compute_barriers::tex_resource_barriers_enabled()
}

/// `BAREMETAL_COMPUTE_SAME_PIPE_WAVE` (opt-in `"1"`, default OFF): elide synthetic barriers when
/// every conflicting prior in the current wave shares `d_pipe`.
#[inline]
fn same_pipe_wave_enabled() -> bool {
    #[cfg(test)]
    {
        if let Some(v) = TEST_SAME_PIPE_WAVE.with(|c| c.get()) {
            return v;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_SAME_PIPE_WAVE").as_deref() == Ok("1"))
}

/// `BAREMETAL_COMPUTE_SYNTH_WAW_MIN_SKIP_BYTES=N` (default 0 = off): keep all title barriers,
/// unknown fail-closed barriers, synthetic RAW/WAR hazards of any size, and synthetic WAW
/// overlaps on small buffers (`<= N` bytes, e.g. `65536` protects histograms/exposure/counters),
/// while eliding pure synthetic WAW-only overlaps where BOTH write intervals exceed `N` bytes
/// and the title issued no D3D12 UAV barrier.
#[inline]
fn synth_waw_min_skip_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("BAREMETAL_COMPUTE_SYNTH_WAW_MIN_SKIP_BYTES")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

/// `BAREMETAL_TRACE_SYNTH_PAIRS=1` (default off): count/log synthetic barrier pair classifications.
#[inline]
fn trace_synth_pairs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_TRACE_SYNTH_PAIRS").as_deref() == Ok("1"))
}

struct SynthPairCounters {
    total: std::sync::atomic::AtomicU64,
    unknown_barriers: std::sync::atomic::AtomicU64,
    same_pipe_last_saved: std::sync::atomic::AtomicU64,
    cross_pipe_barriers: std::sync::atomic::AtomicU64,
}

static SYNTH_PAIRS: SynthPairCounters = SynthPairCounters {
    total: std::sync::atomic::AtomicU64::new(0),
    unknown_barriers: std::sync::atomic::AtomicU64::new(0),
    same_pipe_last_saved: std::sync::atomic::AtomicU64::new(0),
    cross_pipe_barriers: std::sync::atomic::AtomicU64::new(0),
};

static SYNTH_SAME_PIPE_WAVE_SAVED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn record_synth_pair_and_maybe_log(kind: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    match kind {
        0 => {
            SYNTH_PAIRS.unknown_barriers.fetch_add(1, Relaxed);
        }
        1 => {
            SYNTH_PAIRS.same_pipe_last_saved.fetch_add(1, Relaxed);
        }
        2 => {
            SYNTH_SAME_PIPE_WAVE_SAVED.fetch_add(1, Relaxed);
        }
        _ => {
            SYNTH_PAIRS.cross_pipe_barriers.fetch_add(1, Relaxed);
        }
    }
    let n = SYNTH_PAIRS.total.fetch_add(1, Relaxed) + 1;
    if n % 5000 == 0 {
        tracing::info!(
            unknown = SYNTH_PAIRS.unknown_barriers.load(Relaxed),
            same_pipe_last_saved = SYNTH_PAIRS.same_pipe_last_saved.load(Relaxed),
            same_pipe_wave_saved = SYNTH_SAME_PIPE_WAVE_SAVED.load(Relaxed),
            cross_pipe_conflict = SYNTH_PAIRS.cross_pipe_barriers.load(Relaxed),
            total = n,
            "compute synth pairs"
        );
    }
}

#[inline]
fn trace_compute_barrier_why() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_TRACE_COMPUTE_BARRIER_WHY").as_deref() == Ok("1"))
}

struct BarrierWhyCounters {
    total: std::sync::atomic::AtomicU64,
    /// `owed_tex_write` from a dispatch with `writes_textures || all_writes`.
    owed_tex_shader: std::sync::atomic::AtomicU64,
    /// `owed_tex_write` only from `range_writes_tex` / root views (no shader tex writes).
    owed_tex_range: std::sync::atomic::AtomicU64,
    wave_tex_reads_typed: std::sync::atomic::AtomicU64,
    wave_tex_writes_tex: std::sync::atomic::AtomicU64,
    wave_tex_root_unsafe: std::sync::atomic::AtomicU64,
    wave_tex_prev_unbounded: std::sync::atomic::AtomicU64,
    wave_tex_typed_conflict: std::sync::atomic::AtomicU64,
    narrowed_no_wave_tex: std::sync::atomic::AtomicU64,
    narrowed_raw_waw: std::sync::atomic::AtomicU64,
    pt_narrowed: std::sync::atomic::AtomicU64,
    pt_owed_unknown: std::sync::atomic::AtomicU64,
    pt_owed_empty: std::sync::atomic::AtomicU64,
    pt_owed_flag: std::sync::atomic::AtomicU64,
    pt_owed_slot_unk: std::sync::atomic::AtomicU64,
    pt_next_flag: std::sync::atomic::AtomicU64,
    pt_next_slot_unk: std::sync::atomic::AtomicU64,
    pt_next_conflict: std::sync::atomic::AtomicU64,
    trb_ok_res: std::sync::atomic::AtomicU64,
    trb_ok_split: std::sync::atomic::AtomicU64,
    trb_fail_prior_buf: std::sync::atomic::AtomicU64,
    trb_fail_prior_tex: std::sync::atomic::AtomicU64,
    trb_fail_prior_typed: std::sync::atomic::AtomicU64,
    trb_nf_raw_typed: std::sync::atomic::AtomicU64,
    trb_nf_untracked: std::sync::atomic::AtomicU64,
    trb_nf_ub_tex_w: std::sync::atomic::AtomicU64,
    trb_nf_ub_tex_deny: std::sync::atomic::AtomicU64,
    trb_nf_incomp: std::sync::atomic::AtomicU64,
    trb_fail_next_buf: std::sync::atomic::AtomicU64,
    trb_fail_next_tex: std::sync::atomic::AtomicU64,
    trb_fail_next_typed: std::sync::atomic::AtomicU64,
    trb_fail_next_srv: std::sync::atomic::AtomicU64,
    trb_fail_overflow_views: std::sync::atomic::AtomicU64,
}

static BARRIER_WHY: BarrierWhyCounters = BarrierWhyCounters {
    total: std::sync::atomic::AtomicU64::new(0),
    owed_tex_shader: std::sync::atomic::AtomicU64::new(0),
    owed_tex_range: std::sync::atomic::AtomicU64::new(0),
    wave_tex_reads_typed: std::sync::atomic::AtomicU64::new(0),
    wave_tex_writes_tex: std::sync::atomic::AtomicU64::new(0),
    wave_tex_root_unsafe: std::sync::atomic::AtomicU64::new(0),
    wave_tex_prev_unbounded: std::sync::atomic::AtomicU64::new(0),
    wave_tex_typed_conflict: std::sync::atomic::AtomicU64::new(0),
    narrowed_no_wave_tex: std::sync::atomic::AtomicU64::new(0),
    narrowed_raw_waw: std::sync::atomic::AtomicU64::new(0),
    pt_narrowed: std::sync::atomic::AtomicU64::new(0),
    pt_owed_unknown: std::sync::atomic::AtomicU64::new(0),
    pt_owed_empty: std::sync::atomic::AtomicU64::new(0),
    pt_owed_flag: std::sync::atomic::AtomicU64::new(0),
    pt_owed_slot_unk: std::sync::atomic::AtomicU64::new(0),
    pt_next_flag: std::sync::atomic::AtomicU64::new(0),
    pt_next_slot_unk: std::sync::atomic::AtomicU64::new(0),
    pt_next_conflict: std::sync::atomic::AtomicU64::new(0),
    trb_ok_res: std::sync::atomic::AtomicU64::new(0),
    trb_ok_split: std::sync::atomic::AtomicU64::new(0),
    trb_fail_prior_buf: std::sync::atomic::AtomicU64::new(0),
    trb_fail_prior_tex: std::sync::atomic::AtomicU64::new(0),
    trb_fail_prior_typed: std::sync::atomic::AtomicU64::new(0),
    trb_nf_raw_typed: std::sync::atomic::AtomicU64::new(0),
    trb_nf_untracked: std::sync::atomic::AtomicU64::new(0),
    trb_nf_ub_tex_w: std::sync::atomic::AtomicU64::new(0),
    trb_nf_ub_tex_deny: std::sync::atomic::AtomicU64::new(0),
    trb_nf_incomp: std::sync::atomic::AtomicU64::new(0),
    trb_fail_next_buf: std::sync::atomic::AtomicU64::new(0),
    trb_fail_next_tex: std::sync::atomic::AtomicU64::new(0),
    trb_fail_next_typed: std::sync::atomic::AtomicU64::new(0),
    trb_fail_next_srv: std::sync::atomic::AtomicU64::new(0),
    trb_fail_overflow_views: std::sync::atomic::AtomicU64::new(0),
};

fn record_barrier_why_blocked(
    owed_tex_write: bool,
    owed_tex_from_shader: bool,
    prev_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    has_buf_2d_tex: bool,
) {
    use std::sync::atomic::Ordering::Relaxed;
    if owed_tex_write {
        if owed_tex_from_shader {
            BARRIER_WHY.owed_tex_shader.fetch_add(1, Relaxed);
        } else {
            BARRIER_WHY.owed_tex_range.fetch_add(1, Relaxed);
        }
        return;
    }
    if next_wave
        .iter()
        .any(|(d, _)| d.heap_access.reads_typed_buffers)
    {
        BARRIER_WHY.wave_tex_reads_typed.fetch_add(1, Relaxed);
        return;
    }
    if next_wave
        .iter()
        .any(|(d, _)| d.heap_access.writes_textures || d.heap_access.unbounded_texture_writes())
    {
        BARRIER_WHY.wave_tex_writes_tex.fetch_add(1, Relaxed);
        return;
    }
    let image_only_all = next_wave
        .iter()
        .all(|&(d, _)| dispatch_is_image_only_narrow(d));
    if image_only_all
        && next_wave
            .iter()
            .any(|&(d, _)| !image_only_root_views_safe(d, has_buf_2d_tex))
    {
        BARRIER_WHY.wave_tex_root_unsafe.fetch_add(1, Relaxed);
        return;
    }
    let mut prev_writes = IntervalSet::default();
    for &(d, _) in prev_wave {
        if !collect_write_intervals(d, &mut prev_writes) {
            BARRIER_WHY.wave_tex_prev_unbounded.fetch_add(1, Relaxed);
            return;
        }
    }
    let mut typed_reads = IntervalSet::default();
    for &(d, _) in next_wave {
        if !collect_typed_read_intervals(d, &mut typed_reads, has_buf_2d_tex) {
            if image_only_all {
                BARRIER_WHY.wave_tex_root_unsafe.fetch_add(1, Relaxed);
            } else {
                BARRIER_WHY.wave_tex_typed_conflict.fetch_add(1, Relaxed);
            }
            return;
        }
    }
    prev_writes.normalize();
    typed_reads.normalize();
    if prev_writes.conflicts_with(&typed_reads) {
        BARRIER_WHY.wave_tex_typed_conflict.fetch_add(1, Relaxed);
    }
}

fn record_barrier_why_and_maybe_log(
    narrow: bool,
    narrowed_via_raw_waw: bool,
    owed_tex_write: bool,
    owed_tex_from_shader: bool,
    prev_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    has_buf_2d_tex: bool,
) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = BARRIER_WHY.total.fetch_add(1, Relaxed) + 1;
    if narrow {
        if narrowed_via_raw_waw {
            BARRIER_WHY.narrowed_raw_waw.fetch_add(1, Relaxed);
        } else {
            BARRIER_WHY.narrowed_no_wave_tex.fetch_add(1, Relaxed);
        }
    } else {
        record_barrier_why_blocked(
            owed_tex_write,
            owed_tex_from_shader,
            prev_wave,
            next_wave,
            has_buf_2d_tex,
        );
    }
    if n % 5000 == 0 {
        tracing::info!(
            owed_tex_shader = BARRIER_WHY.owed_tex_shader.load(Relaxed),
            owed_tex_range = BARRIER_WHY.owed_tex_range.load(Relaxed),
            wave_tex_reads_typed = BARRIER_WHY.wave_tex_reads_typed.load(Relaxed),
            wave_tex_writes_tex = BARRIER_WHY.wave_tex_writes_tex.load(Relaxed),
            wave_tex_root_unsafe = BARRIER_WHY.wave_tex_root_unsafe.load(Relaxed),
            wave_tex_prev_unbounded = BARRIER_WHY.wave_tex_prev_unbounded.load(Relaxed),
            wave_tex_typed_conflict = BARRIER_WHY.wave_tex_typed_conflict.load(Relaxed),
            narrowed_no_wave_tex = BARRIER_WHY.narrowed_no_wave_tex.load(Relaxed),
            narrowed_raw_waw = BARRIER_WHY.narrowed_raw_waw.load(Relaxed),
            pt_narrowed = BARRIER_WHY.pt_narrowed.load(Relaxed),
            pt_owed_unknown = BARRIER_WHY.pt_owed_unknown.load(Relaxed),
            pt_owed_empty = BARRIER_WHY.pt_owed_empty.load(Relaxed),
            pt_owed_flag = BARRIER_WHY.pt_owed_flag.load(Relaxed),
            pt_owed_slot_unk = BARRIER_WHY.pt_owed_slot_unk.load(Relaxed),
            pt_next_flag = BARRIER_WHY.pt_next_flag.load(Relaxed),
            pt_next_slot_unk = BARRIER_WHY.pt_next_slot_unk.load(Relaxed),
            pt_next_conflict = BARRIER_WHY.pt_next_conflict.load(Relaxed),
            trb_ok_res = BARRIER_WHY.trb_ok_res.load(Relaxed),
            trb_ok_split = BARRIER_WHY.trb_ok_split.load(Relaxed),
            trb_fail_prior_buf = BARRIER_WHY.trb_fail_prior_buf.load(Relaxed),
            trb_fail_prior_tex = BARRIER_WHY.trb_fail_prior_tex.load(Relaxed),
            trb_fail_prior_typed = BARRIER_WHY.trb_fail_prior_typed.load(Relaxed),
            trb_nf_raw_typed = BARRIER_WHY.trb_nf_raw_typed.load(Relaxed),
            trb_nf_untracked = BARRIER_WHY.trb_nf_untracked.load(Relaxed),
            trb_nf_ub_tex_w = BARRIER_WHY.trb_nf_ub_tex_w.load(Relaxed),
            trb_nf_ub_tex_deny = BARRIER_WHY.trb_nf_ub_tex_deny.load(Relaxed),
            trb_nf_incomp = BARRIER_WHY.trb_nf_incomp.load(Relaxed),
            trb_fail_next_buf = BARRIER_WHY.trb_fail_next_buf.load(Relaxed),
            trb_fail_next_tex = BARRIER_WHY.trb_fail_next_tex.load(Relaxed),
            trb_fail_next_typed = BARRIER_WHY.trb_fail_next_typed.load(Relaxed),
            trb_fail_next_srv = BARRIER_WHY.trb_fail_next_srv.load(Relaxed),
            trb_fail_overflow_views = BARRIER_WHY.trb_fail_overflow_views.load(Relaxed),
            total = n,
            "compute barrier why"
        );
    }
}

#[inline]
fn dispatch_is_image_only_narrow(d: &Dispatch<'_, Metal>) -> bool {
    !d.heap_access.reads_typed_buffers
        && !d.heap_access.unbounded_texture_writes()
        && !d.heap_access.writes_textures
}

/// Fail closed on typed-buffer / buffer-backed-texture views in roots, bounded ranges, and (once
/// any buffer-backed 2D texture exists on this device) bindless texture tables (`unbounded_textures`) (#211).
fn image_only_root_views_safe(d: &Dispatch<'_, Metal>, has_buf_2d_tex: bool) -> bool {
    if has_buf_2d_tex && d.heap_access.unbounded_textures {
        // Bindless texture tables may sample buffer-backed 2D textures aliasing prior raw-buffer
        // writes via AGX Texture L1 (#211); fail closed instead of dropping `MTLBarrierScope::Textures`.
        return false;
    }
    let has_pool_pairs = d.heap_access.ranges.iter().any(|r| r.pool_pairs);
    let roots = d.root_heap_views.as_deref();
    if roots.is_none() && (has_pool_pairs || !d.heap_access.ranges_complete) {
        // Under `EXACT_HAZARDS=0`, `root_heap_views` is `None`: fail closed whenever
        // `pool_pairs` or incomplete ranges prevent proving views are image-only.
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    let mut lookup = None;
    let mut check_slot = |index: usize| -> bool {
        if index >= heap.count {
            return false;
        }
        if heap.guest.is_active_slot(index) {
            return true;
        }
        let Some([gpu, texture, _]) = heap.effective_argument_words(index) else {
            return false;
        };
        let texture = if texture != 0 {
            texture
        } else {
            heap.argument_words(index)[1]
        };
        if texture == 0 {
            return true;
        }
        // Typed buffer (`gpu != 0`): safe when shader has `!reads_typed_buffers` (unused slot in
        // a mixed SRV table); fail closed when the shader may read typed buffers.
        if gpu != 0 {
            return !d.heap_access.reads_typed_buffers;
        }
        if !has_buf_2d_tex {
            return true;
        }
        lookup
            .get_or_insert_with(|| HeapTexLookup::borrow(heap))
            .is_non_buffer_texture(index)
    };
    if let Some(roots) = roots {
        for &(index, _) in roots {
            if !check_slot(index) {
                return false;
            }
        }
    }
    // Also inspect bounded non-`pool_pairs` read ranges for BOTH typed-buffer descriptors
    // (`gpu != 0 && texture != 0`) AND buffer-backed 2D textures (`gpu == 0 && texture != 0`
    // with `!is_non_buffer_texture`), both of which alias raw buffer writes via AGX Texture L1 (#211).
    for range in d.heap_access.ranges {
        if range.pool_pairs || range.writes {
            continue;
        }
        if range.end > heap.count {
            return false;
        }
        for index in range.start..range.end {
            if !check_slot(index) {
                return false;
            }
        }
    }
    true
}

const RAW: u16 = 1 << 0;
const WAW: u16 = 1 << 1;
const WAR: u16 = 1 << 2;
const IDENTICAL: u16 = 1 << 3;
const PARTIAL: u16 = 1 << 4;
const WHOLE_BUFFER: u16 = 1 << 5;
const HEAP_UNKNOWN: u16 = 1 << 6;
const ALL_WRITES: u16 = 1 << 7;
const RAW_BINDLESS: u16 = 1 << 8;
const SAME_PIPELINE: u16 = 1 << 9;
const COVERED_SYNTHETIC: u16 = 1 << 10;
const COVERED_TITLE: u16 = 1 << 11;
const EXACT: u16 = 1 << 12;
const CONSERVATIVE: u16 = 1 << 13;
const WHOLE_BUFFER_READ: u16 = 1 << 14;
const HARD_UNKNOWN: u16 = WHOLE_BUFFER | HEAP_UNKNOWN | ALL_WRITES;

/// Read-only buffer unknowns (`RAW_BINDLESS` for bindless buffer SRVs and `WHOLE_BUFFER_READ`
/// for read-only root `View::Srv` buffers) only conflict when the *other* wave actually writes
/// buffers (RAW or WAR); pure read-only waves and standalone texture-only writers never conflict
/// with them.
#[inline]
fn effective_read_only_buf_unknown(
    prior_unknown: u16,
    prior_writes: bool,
    next_unknown: u16,
    next_writes: bool,
) -> u16 {
    let prior_any_write = prior_writes || (prior_unknown & (WHOLE_BUFFER | ALL_WRITES)) != 0;
    let next_any_write = next_writes || (next_unknown & (WHOLE_BUFFER | ALL_WRITES)) != 0;
    let mut out = 0;
    if ((prior_unknown & RAW_BINDLESS) != 0 && next_any_write)
        || ((next_unknown & RAW_BINDLESS) != 0 && prior_any_write)
    {
        out |= RAW_BINDLESS;
    }
    if ((prior_unknown & WHOLE_BUFFER_READ) != 0 && next_any_write)
        || ((next_unknown & WHOLE_BUFFER_READ) != 0 && prior_any_write)
    {
        out |= WHOLE_BUFFER_READ;
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Access {
    start: u64,
    end: u64,
    writes: bool,
    pool_pairs: bool,
}

impl Access {
    fn conflicts(self, next: Self) -> bool {
        (self.writes || next.writes) && self.start < next.end && next.start < self.end
    }

    fn classify(self, next: Self) -> u16 {
        if !self.conflicts(next) {
            return 0;
        }
        let hazard = match (self.writes, next.writes) {
            (true, true) => WAW,
            (true, false) => RAW,
            _ => WAR,
        };
        let shape = if self.start == next.start && self.end == next.end {
            IDENTICAL
        } else {
            PARTIAL
        };
        let broad = if self.pool_pairs || next.pool_pairs {
            WHOLE_BUFFER | CONSERVATIVE
        } else {
            0
        };
        hazard | shape | broad
    }
}

/// Sorted, coalesced half-open interval set `[start, end)` (`start < end`) splitting write
/// intervals from all (read + write) intervals for O((W + N) log W) hazard conflict queries.
#[derive(Clone, Default)]
struct IntervalSet {
    writes: Vec<(u64, u64)>,
    /// Populated only when `track_waw_max > 0`: read intervals and small (`<= track_waw_max`) write intervals.
    reads: Vec<(u64, u64)>,
    small_writes: Vec<(u64, u64)>,
    all: Vec<(u64, u64)>,
    track_waw_max: u64,
    /// True while unsorted items have been pushed since the last [`Self::normalize`].
    dirty: bool,
}

#[inline]
fn coalesce_sorted(intervals: &mut Vec<(u64, u64)>) {
    if intervals.len() <= 1 {
        return;
    }
    intervals.sort_unstable_by_key(|&(start, _)| start);
    let mut out = 0usize;
    for i in 1..intervals.len() {
        let (s, e) = intervals[i];
        if s <= intervals[out].1 {
            if e > intervals[out].1 {
                intervals[out].1 = e;
            }
        } else {
            out += 1;
            intervals[out] = (s, e);
        }
    }
    intervals.truncate(out + 1);
}

#[inline]
fn overlaps_sorted(intervals: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end || intervals.is_empty() {
        return false;
    }
    let idx = intervals.partition_point(|&(_, iv_end)| iv_end <= start);
    idx < intervals.len() && intervals[idx].0 < end
}

#[inline]
fn any_overlap_sorted(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small
        .iter()
        .any(|&(s, e)| overlaps_sorted(large, s, e))
}

/// True when any overlapping pair `(a_i, b_j)` has either interval length `<= max_small_bytes`.
fn any_small_overlap_sorted(a: &[(u64, u64)], b: &[(u64, u64)], max_small_bytes: u64) -> bool {
    if a.is_empty() || b.is_empty() || max_small_bytes == 0 {
        return false;
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (as_, ae) = a[i];
        let (bs, be) = b[j];
        if ae <= bs {
            i += 1;
        } else if be <= as_ {
            j += 1;
        } else {
            if ae.saturating_sub(as_) <= max_small_bytes
                || be.saturating_sub(bs) <= max_small_bytes
            {
                return true;
            }
            if ae <= be {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    false
}

#[inline]
fn is_subset_sorted(superset: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    if sub.is_empty() {
        return true;
    }
    if superset.is_empty() {
        return false;
    }
    for &(s, e) in sub {
        let idx = superset.partition_point(|&(_, iv_end)| iv_end <= s);
        if idx >= superset.len() || superset[idx].0 > s || superset[idx].1 < e {
            return false;
        }
    }
    true
}

fn merge_sorted_coalesced(
    dst: &mut Vec<(u64, u64)>,
    a: &[(u64, u64)],
    b: &[(u64, u64)],
) {
    dst.clear();
    dst.reserve(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    let mut push = |iv: (u64, u64)| {
        if let Some(last) = dst.last_mut()
            && iv.0 <= last.1
        {
            if iv.1 > last.1 {
                last.1 = iv.1;
            }
            return;
        }
        dst.push(iv);
    };
    while i < a.len() && j < b.len() {
        if a[i].0 <= b[j].0 {
            push(a[i]);
            i += 1;
        } else {
            push(b[j]);
            j += 1;
        }
    }
    while i < a.len() {
        push(a[i]);
        i += 1;
    }
    while j < b.len() {
        push(b[j]);
        j += 1;
    }
}

impl IntervalSet {
    #[inline]
    fn clear(&mut self) {
        self.writes.clear();
        self.reads.clear();
        self.small_writes.clear();
        self.all.clear();
        self.dirty = false;
    }

    #[inline]
    fn set_track_waw_max(&mut self, max_bytes: u64) {
        self.track_waw_max = max_bytes;
    }

    #[inline]
    fn push(&mut self, start: u64, end: u64, writes: bool) {
        if start >= end {
            return;
        }
        self.all.push((start, end));
        if writes {
            self.writes.push((start, end));
            if self.track_waw_max > 0 && end.saturating_sub(start) <= self.track_waw_max {
                self.small_writes.push((start, end));
            }
        } else if self.track_waw_max > 0 {
            self.reads.push((start, end));
        }
        self.dirty = true;
    }

    #[inline]
    fn push_slice(&mut self, intervals: &[(u64, u64)], writes: bool, _pool_pairs: bool) {
        if intervals.is_empty() {
            return;
        }
        self.all.extend_from_slice(intervals);
        if writes {
            self.writes.extend_from_slice(intervals);
            if self.track_waw_max > 0 {
                let lim = self.track_waw_max;
                for &(s, e) in intervals {
                    if e.saturating_sub(s) <= lim {
                        self.small_writes.push((s, e));
                    }
                }
            }
        } else if self.track_waw_max > 0 {
            self.reads.extend_from_slice(intervals);
        }
        self.dirty = true;
    }

    #[inline]
    fn normalize(&mut self) {
        if !self.dirty {
            return;
        }
        coalesce_sorted(&mut self.all);
        coalesce_sorted(&mut self.writes);
        if self.track_waw_max > 0 {
            coalesce_sorted(&mut self.reads);
            coalesce_sorted(&mut self.small_writes);
        }
        self.dirty = false;
    }

    fn conflicts_with(&self, next: &Self) -> bool {
        debug_assert!(!self.dirty && !next.dirty);
        if self.all.is_empty() || next.all.is_empty() {
            return false;
        }
        any_overlap_sorted(&self.writes, &next.all)
            || any_overlap_sorted(&self.all, &next.writes)
    }

    /// True for any RAW or WAR overlap, OR any WAW overlap where either overlapping write interval
    /// is at most `small_waw_max` bytes (keeps small RMW/histogram/counter WAW barriers while
    /// letting large tile/pool buffers with no D3D12 UAV barrier overlap concurrently).
    fn conflicts_raw_war_or_small_waw(&self, next: &Self, small_waw_max: u64) -> bool {
        debug_assert!(!self.dirty && !next.dirty);
        if self.all.is_empty() || next.all.is_empty() {
            return false;
        }
        if any_overlap_sorted(&self.writes, &next.reads)
            || any_overlap_sorted(&self.reads, &next.writes)
        {
            return true;
        }
        if self.track_waw_max == small_waw_max && next.track_waw_max == small_waw_max {
            return any_overlap_sorted(&self.small_writes, &next.writes)
                || any_overlap_sorted(&self.writes, &next.small_writes);
        }
        any_small_overlap_sorted(&self.writes, &next.writes, small_waw_max)
    }

    fn extend_from_set(&mut self, other: &Self, scratch: &mut Vec<(u64, u64)>) {
        debug_assert!(!self.dirty && !other.dirty);
        if other.all.is_empty() {
            return;
        }
        if !is_subset_sorted(&self.all, &other.all) {
            merge_sorted_coalesced(scratch, &self.all, &other.all);
            std::mem::swap(&mut self.all, scratch);
        }
        if !other.writes.is_empty() && !is_subset_sorted(&self.writes, &other.writes) {
            merge_sorted_coalesced(scratch, &self.writes, &other.writes);
            std::mem::swap(&mut self.writes, scratch);
        }
        if self.track_waw_max > 0 {
            if !other.reads.is_empty() && !is_subset_sorted(&self.reads, &other.reads) {
                merge_sorted_coalesced(scratch, &self.reads, &other.reads);
                std::mem::swap(&mut self.reads, scratch);
            }
            if !other.small_writes.is_empty()
                && !is_subset_sorted(&self.small_writes, &other.small_writes)
            {
                merge_sorted_coalesced(scratch, &self.small_writes, &other.small_writes);
                std::mem::swap(&mut self.small_writes, scratch);
            }
        }
    }
}

type RangeMemoKey = (usize, usize, usize, bool, bool);

#[derive(Clone, Copy)]
struct RangeMemoEntry {
    resolved: bool,
    needs_tex: bool,
    /// Write range touches `texture != 0` (typed buffer / texture UAV) or failed to resolve.
    writes_tex: bool,
    iv_start: usize,
    iv_len: usize,
    raw_start: usize,
    raw_len: usize,
}

#[derive(Default)]
struct RangeMemo {
    /// `(heap_ptr, start, end, writes, pool_pairs) -> decoded range metadata and slices`.
    entries: HashMap<RangeMemoKey, RangeMemoEntry>,
    intervals: Vec<(u64, u64)>,
    raw: Vec<Access>,
    scratch: Vec<(u64, u64)>,
    #[cfg(test)]
    hits: usize,
    #[cfg(test)]
    misses: usize,
}

impl RangeMemo {
    #[inline]
    fn clear_reuse(&mut self) {
        self.entries.clear();
        self.intervals.clear();
        self.raw.clear();
        self.scratch.clear();
        #[cfg(test)]
        {
            self.hits = 0;
            self.misses = 0;
        }
    }
}

/// Immutable GPU byte span of a live `MTLTextureTypeTextureBuffer` view,
/// keyed by `Dense`'s globally unique, never-reused `view_token: u64`.
#[derive(Clone, Copy)]
struct CachedTypedViewSpan {
    view_start: u64,
    view_end: u64,
}

const VIEW_SPAN_CACHE_CAP: usize = 131_072;
const SMALL_TYPED_VIEW_MAX_BYTES: u64 = 1024 * 1024;
const TYPED_VIEW_BUCKET_SHIFT: u32 = 20; // 1 MiB buckets (small views touch <= 2 buckets)
const BUCKET_DIRECT_SCAN_MAX_SPAN: u64 = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
struct IndexedViewMeta {
    alloc_id: u32,
    view_start: u64,
    view_end: u64,
    is_large: bool,
}

#[derive(Default)]
struct CachedHeapSpanIndex {
    heap_ptr: usize,
    views_version: u64,
    fail_closed: bool,
    by_view_id: Vec<Option<IndexedViewMeta>>,
    small_buckets: HashMap<u64, Vec<u32>>,
    large: Vec<u32>,
}

impl CachedHeapSpanIndex {
    fn clear_all(&mut self) {
        self.fail_closed = false;
        self.by_view_id.clear();
        self.small_buckets.clear();
        self.large.clear();
    }

    #[inline]
    fn insert_view(&mut self, alloc_id: u32, view_id: u32, view_start: u64, view_end: u64) {
        let vid = view_id as usize;
        if vid >= self.by_view_id.len() {
            self.by_view_id.resize(vid + 1, None);
        }
        if self.by_view_id[vid].is_some() {
            self.remove_view(view_id);
        }
        let is_large = view_end.saturating_sub(view_start) > SMALL_TYPED_VIEW_MAX_BYTES;
        self.by_view_id[vid] = Some(IndexedViewMeta {
            alloc_id,
            view_start,
            view_end,
            is_large,
        });
        if is_large {
            self.large.push(view_id);
        } else {
            let b0 = view_start >> TYPED_VIEW_BUCKET_SHIFT;
            let b1 = (view_end - 1) >> TYPED_VIEW_BUCKET_SHIFT;
            self.small_buckets.entry(b0).or_default().push(view_id);
            if b1 != b0 {
                self.small_buckets.entry(b1).or_default().push(view_id);
            }
        }
    }

    #[inline]
    fn remove_view(&mut self, view_id: u32) {
        let vid = view_id as usize;
        let Some(meta) = self.by_view_id.get_mut(vid).and_then(Option::take) else {
            return;
        };
        if meta.is_large {
            if let Some(pos) = self.large.iter().position(|&id| id == view_id) {
                self.large.swap_remove(pos);
            }
        } else {
            let b0 = meta.view_start >> TYPED_VIEW_BUCKET_SHIFT;
            let b1 = (meta.view_end - 1) >> TYPED_VIEW_BUCKET_SHIFT;
            for b in [b0, b1] {
                if let Some(vec) = self.small_buckets.get_mut(&b) {
                    if let Some(pos) = vec.iter().position(|&id| id == view_id) {
                        vec.swap_remove(pos);
                    }
                    if vec.is_empty() {
                        self.small_buckets.remove(&b);
                    }
                }
                if b1 == b0 {
                    break;
                }
            }
        }
    }
}

/// Persistent per-`Metal` cache mapping `Dense` `view_token: u64` -> verified
/// `MTLTextureTypeTextureBuffer` GPU byte span (`None` = non-typed or unresolvable, fail closed),
/// plus an `O(1)`-updated `1 MiB`-bucket interval index updated incrementally via `Dense::view_deltas_since`.
#[derive(Default)]
struct ViewSpanCache {
    entries: HashMap<u64, Option<CachedTypedViewSpan>>,
    heap_index: CachedHeapSpanIndex,
}

impl ViewSpanCache {
    #[inline]
    fn classify_cached(
        entries: &mut HashMap<u64, Option<CachedTypedViewSpan>>,
        token: u64,
        view: &super::TextureObject,
    ) -> Option<CachedTypedViewSpan> {
        if let Some(&cached) = entries.get(&token) {
            return cached;
        }
        if entries.len() >= VIEW_SPAN_CACHE_CAP {
            entries.clear();
        }
        let s = classify_typed_view_span(view);
        entries.insert(token, s);
        s
    }

    fn ensure_heap_index(
        &mut self,
        heap: &Heap,
        dense: &crate::dense::Dense<super::DenseAlloc, super::TextureObject>,
    ) {
        let heap_ptr = std::ptr::from_ref(heap) as usize;
        let ver = dense.views_version();
        if self.heap_index.heap_ptr == heap_ptr && self.heap_index.views_version == ver {
            return;
        }
        // Fast path: incremental O(deltas) update when same heap and delta window is intact.
        if self.heap_index.heap_ptr == heap_ptr
            && !self.heap_index.fail_closed
            && let Some(deltas) = dense.view_deltas_since(self.heap_index.views_version)
        {
            for &delta in deltas {
                match delta {
                    crate::dense::ViewDelta::Attach {
                        alloc_id,
                        view_id,
                        token,
                    } => {
                        let Some((alloc, view)) = dense.alloc_and_view(alloc_id, view_id) else {
                            continue;
                        };
                        if alloc.is_texture {
                            continue;
                        }
                        let Some(span) = Self::classify_cached(&mut self.entries, token, view)
                        else {
                            self.heap_index.clear_all();
                            self.heap_index.fail_closed = true;
                            self.heap_index.views_version = ver;
                            return;
                        };
                        self.heap_index.insert_view(
                            alloc_id,
                            view_id,
                            span.view_start,
                            span.view_end,
                        );
                    }
                    crate::dense::ViewDelta::Detach { view_id } => {
                        self.heap_index.remove_view(view_id);
                    }
                    crate::dense::ViewDelta::Overflow => {
                        self.heap_index.clear_all();
                        self.heap_index.fail_closed = true;
                        self.heap_index.views_version = ver;
                        return;
                    }
                }
            }
            self.heap_index.views_version = ver;
            return;
        }

        // Cold path (first pass on heap or >2048 deltas): one-time full index build.
        self.heap_index.heap_ptr = heap_ptr;
        self.heap_index.views_version = ver;
        self.heap_index.clear_all();

        let entries_map = &mut self.entries;
        let heap_idx = &mut self.heap_index;
        let mut fail_closed = false;
        dense.for_each_alloc_id_with_views(|alloc_id, alloc, overflow, views| {
            if alloc.is_texture {
                return true;
            }
            if overflow {
                fail_closed = true;
                return false;
            }
            views.for_each_with_id(|view_id, token, view| {
                let Some(span) = Self::classify_cached(entries_map, token, view) else {
                    fail_closed = true;
                    return false;
                };
                heap_idx.insert_view(alloc_id, view_id, span.view_start, span.view_end);
                true
            })
        });
        if fail_closed {
            self.heap_index.clear_all();
            self.heap_index.fail_closed = true;
        }
    }
}

fn classify_typed_view_span(view: &super::TextureObject) -> Option<CachedTypedViewSpan> {
    if view.textureType() != objc2_metal::MTLTextureType::TypeTextureBuffer {
        return None;
    }
    let buf = view.buffer()?;
    let buf_start = buf.gpuAddress();
    let buf_len = buf.length() as u64;
    let off = view.bufferOffset() as u64;
    let len = view.bufferBytesPerRow() as u64;
    if buf_start == 0 || buf_len == 0 || len == 0 {
        return None;
    }
    let buf_end = buf_start.saturating_add(buf_len);
    let view_start = buf_start.saturating_add(off);
    let view_end = view_start.saturating_add(len);
    (buf_end > buf_start
        && view_end > view_start
        && view_start >= buf_start
        && view_end <= buf_end)
        .then_some(CachedTypedViewSpan {
            view_start,
            view_end,
        })
}

/// Visit every live `MTLTextureTypeTextureBuffer` view in `heap` whose GPU byte range overlaps
/// sorted, non-overlapping `written` intervals in `O(1)` per 1 MiB bucket (+ `|large|`).
///
/// Maintained incrementally via `Dense::view_deltas_since` (zero per-submit rebuilds/sorts).
/// Fails closed (`false`) on non-dense heaps with live typed views, multi-owner overflow,
/// non-`TypeTextureBuffer` buffer views, or if `visit` returns `false`.
fn for_each_heap_overlapping_typed_views(
    heap: &Heap,
    written: &[(u64, u64)],
    view_spans: &mut ViewSpanCache,
    mut visit: impl FnMut(&Res, &super::TextureObject) -> bool,
) -> bool {
    if written.is_empty() {
        return true;
    }
    let Some(dense_cell) = &heap.dense else {
        return heap.typed_views.get() == 0;
    };
    let dense = dense_cell.borrow();
    view_spans.ensure_heap_index(heap, &dense);
    let idx = &view_spans.heap_index;
    if idx.fail_closed {
        return false;
    }
    for &view_id in &idx.large {
        let Some(meta) = idx.by_view_id.get(view_id as usize).and_then(|m| *m) else {
            return false;
        };
        if overlaps_sorted(written, meta.view_start, meta.view_end) {
            let Some((alloc, view)) = dense.alloc_and_view(meta.alloc_id, view_id) else {
                return false;
            };
            if !visit(&alloc.res, view) {
                return false;
            }
        }
    }
    if idx.small_buckets.is_empty() {
        return true;
    }
    for (wi, &(w_start, w_end)) in written.iter().enumerate() {
        if w_start >= w_end {
            continue;
        }
        let b0 = w_start >> TYPED_VIEW_BUCKET_SHIFT;
        let b1 = (w_end - 1) >> TYPED_VIEW_BUCKET_SHIFT;
        if w_end - w_start <= BUCKET_DIRECT_SCAN_MAX_SPAN {
            for b in b0..=b1 {
                let Some(bucket) = idx.small_buckets.get(&b) else {
                    continue;
                };
                for &view_id in bucket {
                    let Some(meta) = idx.by_view_id.get(view_id as usize).and_then(|m| *m) else {
                        return false;
                    };
                    // Visit each 2-bucket view at most once per `written` interval and once across `written`.
                    if (b == b0 || (meta.view_start >> TYPED_VIEW_BUCKET_SHIFT) == b)
                        && meta.view_start < w_end
                        && meta.view_end > w_start
                        && (wi == 0
                            || meta.view_start >= written[wi - 1].1
                            || !overlaps_sorted(&written[..wi], meta.view_start, meta.view_end))
                    {
                        let Some((alloc, view)) = dense.alloc_and_view(meta.alloc_id, view_id)
                        else {
                            return false;
                        };
                        if !visit(&alloc.res, view) {
                            return false;
                        }
                    }
                }
            }
        } else {
            for (&b, bucket) in &idx.small_buckets {
                if b < b0 || b > b1 {
                    continue;
                }
                for &view_id in bucket {
                    let Some(meta) = idx.by_view_id.get(view_id as usize).and_then(|m| *m) else {
                        return false;
                    };
                    if (b == b0 || (meta.view_start >> TYPED_VIEW_BUCKET_SHIFT) == b)
                        && meta.view_start < w_end
                        && meta.view_end > w_start
                        && (wi == 0
                            || meta.view_start >= written[wi - 1].1
                            || !overlaps_sorted(&written[..wi], meta.view_start, meta.view_end))
                    {
                        let Some((alloc, view)) = dense.alloc_and_view(meta.alloc_id, view_id)
                        else {
                            return false;
                        };
                        if !visit(&alloc.res, view) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Non-shader texture/typed write classification when DXIL reports `!writes_textures`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum NonShaderTexWrite {
    #[default]
    None,
    /// Bounded, complete write slots resolving to known `KnownRoot` / `TypedBuffer` only.
    Resolved,
    /// Unresolved guest write, incomplete range, `HeapPlaced`, or `UnknownFailClosed` (fail closed).
    Unresolved,
}

/// Reusable per-pass scratch for `BAREMETAL_COMPUTE_WAVE_DAG=1` (untouched when flag is OFF).
#[derive(Default)]
struct WaveDagScratch {
    recorded: Vec<BarrierBefore>,
    pass1_unknown: Vec<bool>,
    waves: Vec<Wave>,
    indirect_spans: Vec<[(u64, u64); 2]>,
    indirect_span_len: Vec<u8>,
    hard_fence: Vec<bool>,
    pre_wave: Vec<u32>,
    last_blocking_barrier: Vec<usize>,
    tb_targets: Vec<(u64, u64)>,
    tb_entries: Vec<(usize, usize, usize)>,
    levels: Vec<u32>,
    order: Vec<usize>,
    tmp_bool: Vec<bool>,
    tmp_non_shader_tex_write: Vec<NonShaderTexWrite>,
    tmp_recorded: Vec<BarrierBefore>,
    pass_writes: IntervalSet,
}

impl WaveDagScratch {
    #[inline]
    fn clear_reuse(&mut self) {
        self.recorded.clear();
        self.pass1_unknown.clear();
        self.indirect_spans.clear();
        self.indirect_span_len.clear();
        self.hard_fence.clear();
        self.pre_wave.clear();
        self.last_blocking_barrier.clear();
        self.tb_targets.clear();
        self.tb_entries.clear();
        self.levels.clear();
        self.order.clear();
        self.tmp_bool.clear();
        self.tmp_non_shader_tex_write.clear();
        self.tmp_recorded.clear();
        self.pass_writes.clear();
    }
}

/// Reusable per-pass scratch owned by `Metal` so `plan_pass` avoids allocating fresh `HashMap`
/// and interval `Vec`s across every compute pass in a frame.
#[derive(Default)]
pub(crate) struct PlanScratch {
    is_synthetic: Vec<bool>,
    dispatch_needs_tex: Vec<bool>,
    dispatch_writes_tex: Vec<bool>,
    dispatch_non_shader_tex_write: Vec<NonShaderTexWrite>,
    dispatch_writes_buf: Vec<bool>,
    wave: IntervalSet,
    next: IntervalSet,
    wave_by_pipe: Vec<(usize, IntervalSet)>,
    merge_scratch: Vec<(u64, u64)>,
    wave_raw: Vec<Access>,
    next_raw: Vec<Access>,
    memo: RangeMemo,
    synthetic: Vec<(usize, u16)>,
    /// Persistent across passes (not cleared by `clear_reuse`): immutable `view_token -> GPU span`.
    view_spans: ViewSpanCache,
    /// Incremental `[window_start..cursor]` accumulator reused across Pass 2 (`since_full_start`)
    /// and Pass 3 (`unflushed_raw_buf_start`) so barrier narrowing stays O(W).
    prior_acc: SinceFullAcc,
    /// Lazy O(W) suffix + incremental prefix texture-read cache for Pass 3 (`resolve_tex_resource_barrier_plan_with_cache`).
    tex_read_cache: TexReadCache,
    /// Reusable scratch for opt-in `BAREMETAL_COMPUTE_WAVE_DAG=1`.
    wave_dag: WaveDagScratch,
}

impl PlanScratch {
    #[inline]
    fn clear_reuse(&mut self) {
        self.is_synthetic.clear();
        self.dispatch_needs_tex.clear();
        self.dispatch_writes_tex.clear();
        self.dispatch_non_shader_tex_write.clear();
        self.dispatch_writes_buf.clear();
        self.wave.clear();
        self.next.clear();
        for (_, set) in &mut self.wave_by_pipe {
            set.clear();
        }
        self.merge_scratch.clear();
        self.wave_raw.clear();
        self.next_raw.clear();
        self.memo.clear_reuse();
        self.synthetic.clear();
        self.prior_acc.reset(0);
        self.tex_read_cache.reset();
        self.wave_dag.clear_reuse();
    }
}

/// Cap for per-barrier `memoryBarrierWithResources` lists (`srt54558 #252`).
const RESOURCE_BARRIER_MAX: usize = 64;

#[inline]
fn dispatch_unbounded_buffers(d: &Dispatch<'_, Metal>) -> bool {
    d.heap_access.unbounded_buffers
}

#[inline]
fn dispatch_va_aliases(d: &Dispatch<'_, Metal>, _heap: &Heap) -> bool {
    d.heap_access.va_aliases
}

/// Borrowed per-heap texture classification guard hoisted outside inner slot loops so
/// dense heaps answer `is_non_buffer_texture` with a plain cached bool read (zero RefCell
/// re-borrows and zero Objective-C `respondsToSelector` calls per slot).
enum HeapTexLookup<'a> {
    Dense(std::cell::Ref<'a, crate::dense::Dense<super::DenseAlloc, super::TextureObject>>),
    Refs(std::cell::Ref<'a, super::FastMap<usize, std::rc::Rc<super::HeapRef>>>),
}

impl<'a> HeapTexLookup<'a> {
    #[inline]
    fn borrow(heap: &'a Heap) -> Self {
        if let Some(dense_cell) = &heap.dense {
            Self::Dense(dense_cell.borrow())
        } else {
            Self::Refs(heap.refs.borrow())
        }
    }

    #[inline]
    fn is_non_buffer_texture(&self, index: usize) -> bool {
        match self {
            Self::Dense(dense) => dense.get(index).is_some_and(|(_, alloc, _)| alloc.is_texture),
            Self::Refs(refs) => {
                use objc2_foundation::NSObjectProtocol;
                refs.get(&index)
                    .is_some_and(|r| r.0.respondsToSelector(objc2::sel!(textureType)))
            }
        }
    }
}

#[inline]
fn slot_needs_tex_barrier_with<'a>(
    heap: &'a Heap,
    lookup: &mut Option<HeapTexLookup<'a>>,
    index: usize,
    gpu: u64,
    writes: bool,
) -> bool {
    // Typed buffer views (`gpu != 0, texture != 0`), writable textures (`writes`), and
    // buffer-backed textures (`create_texture_over_memory`) all touch Metal's texture cache
    // across buffer/texture aliases and require `MTLBarrierScope::Textures`.
    if gpu != 0 || writes {
        return true;
    }
    !lookup
        .get_or_insert_with(|| HeapTexLookup::borrow(heap))
        .is_non_buffer_texture(index)
}

/// No typed-buffer L1 dependency (`srt54558 #211`); `writes_textures` handled separately.
#[inline]
fn heap_access_is_image_only(access: &crate::backend::HeapAccess<'_>) -> bool {
    !access.reads_typed_buffers && !access.unbounded_texture_writes()
}

#[inline]
fn dispatch_is_image_only(d: &Dispatch<'_, Metal>) -> bool {
    heap_access_is_image_only(&d.heap_access)
}

/// Static (no-heap) part of [`dispatch_needs_tex_barrier`]: returns `Some(ans)` when decided by
/// `HeapAccess` flags alone, or `None` when `root_heap_views` must be inspected.
fn heap_access_needs_tex_barrier_static(
    access: &crate::backend::HeapAccess<'_>,
    range_needs_tex: bool,
) -> Option<bool> {
    if access.unbounded_texture_writes() || access.writes_textures || range_needs_tex {
        return Some(true);
    }
    // DXIL `buffer_only` / no tex bindless / no typed: raw_bindless buffers are not a tex hazard.
    if super::compute_barriers::shader_proven_no_texture_hazard(access) {
        return Some(false);
    }
    if access.buffer_only {
        return Some(false);
    }
    // Pure buffer bindless (`unbounded_buffers`, `!unbounded_textures`, `!unbounded_typed_buffers`)
    // must not invent a texture scope — fall through to root inspection instead.
    let may_touch_tex_cache = access.reads_typed_buffers
        || access.unbounded_textures
        || access.unbounded_texture_writes();
    let unbounded_tex_or_typed = access.unbounded_textures
        || access.unbounded_texture_writes()
        || (access.reads_typed_buffers && access.unbounded_typed_buffers);
    if (may_touch_tex_cache && !access.ranges_complete)
        || (unbounded_tex_or_typed && access.all_stages != 0)
    {
        return Some(true);
    }
    None
}

fn dispatch_needs_tex_barrier(d: &Dispatch<'_, Metal>, range_needs_tex: bool) -> bool {
    if let Some(ans) = heap_access_needs_tex_barrier_static(&d.heap_access, range_needs_tex) {
        return ans;
    }
    let image_only = dispatch_is_image_only(d);
    if d.root_heap_views.is_none() && d.heap_access.ranges.iter().any(|r| r.pool_pairs) {
        return true;
    }
    if let (Some(heap), Some(roots)) = (d.heaps.resource, d.root_heap_views.as_deref()) {
        let mut lookup = None;
        for &(index, writes) in roots {
            if index >= heap.count {
                return true;
            }
            let Some([gpu, texture, _]) = heap.effective_argument_words(index) else {
                if !image_only {
                    return true;
                }
                continue;
            };
            if texture != 0 && slot_needs_tex_barrier_with(heap, &mut lookup, index, gpu, writes) {
                return true;
            }
        }
    }
    false
}

/// Static (no-heap) part of [`dispatch_has_tex_writes`]: returns `Some(ans)` when decided by
/// `HeapAccess` flags alone; `None` defers to heap root-view inspection.
///
/// Fails closed when `range_writes_tex` is true unless `access.buffer_only` or
/// `BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES=1` is explicitly enabled (proven required in v755b
/// where skipping `range_writes_tex` caused rainbow wall/poster corruption in `present_1750.png`).
fn heap_access_has_tex_writes_static(
    access: &crate::backend::HeapAccess<'_>,
    range_writes_tex: bool,
) -> Option<bool> {
    if access.writes_textures || access.unbounded_texture_writes() {
        return Some(true);
    }
    if access.buffer_only || trust_no_tex_writes_enabled() {
        return Some(false);
    }
    if range_writes_tex {
        return Some(true);
    }
    None
}

/// Owed `Textures` invalidation. `buffer_only` ignores unresolved raw `range_writes_tex` (no tex/typed ops).
/// With `BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES=1`, also trust fail-closed `writes_textures == false`
/// (no texture/typed-buffer UAVs in DXIL) and skip range/root poisoning.
fn dispatch_has_tex_writes(d: &Dispatch<'_, Metal>, range_writes_tex: bool) -> bool {
    if let Some(ans) = heap_access_has_tex_writes_static(&d.heap_access, range_writes_tex) {
        return ans;
    }
    let Some(roots) = d.root_heap_views.as_deref() else {
        return d.heap_access.ranges.iter().any(|r| r.pool_pairs);
    };
    let Some(heap) = d.heaps.resource else {
        return false;
    };
    for &(index, writes) in roots {
        if !writes {
            continue;
        }
        if index >= heap.count {
            return true;
        }
        let Some([_, texture, _]) = heap.effective_argument_words(index) else {
            return true;
        };
        // Guest-resolved raw slots report texture=0; fall back to the raw heap word.
        let texture = if texture != 0 {
            texture
        } else if d.heap_access.guest_descriptors {
            heap.argument_words(index)[1]
        } else {
            texture
        };
        if texture != 0 {
            return true;
        }
    }
    false
}

/// Classify a non-shader texture/typed write (`range_writes_tex` or written root view).
fn classify_non_shader_tex_write(
    d: &Dispatch<'_, Metal>,
    range_writes_tex: bool,
    unresolved_write: bool,
) -> NonShaderTexWrite {
    let a = d.heap_access;
    if a.writes_textures || a.unbounded_texture_writes() || a.buffer_only || trust_no_tex_writes_enabled() {
        return NonShaderTexWrite::None;
    }
    let mut triggered = range_writes_tex;
    if let (Some(heap), Some(roots)) = (d.heaps.resource, d.root_heap_views.as_deref()) {
        for &(index, writes) in roots {
            if !writes {
                continue;
            }
            let Some([_, texture, _]) = (index < heap.count)
                .then(|| heap.effective_argument_words(index))
                .flatten()
            else {
                return NonShaderTexWrite::Unresolved;
            };
            let texture = if texture != 0 {
                texture
            } else if a.guest_descriptors {
                heap.argument_words(index)[1]
            } else {
                0
            };
            triggered |= texture != 0;
        }
    }
    if !triggered {
        return NonShaderTexWrite::None;
    }
    if unresolved_write || !a.ranges_complete {
        return NonShaderTexWrite::Unresolved;
    }
    let Some(heap) = d.heaps.resource else {
        return NonShaderTexWrite::Unresolved;
    };
    let ok = for_each_access_slot(d, true, false, |index| {
        matches!(
            root_texture_identity(heap, index),
            SlotTexId::NotATexture | SlotTexId::KnownRoot(_) | SlotTexId::TypedBuffer
        )
    });
    if ok { NonShaderTexWrite::Resolved } else { NonShaderTexWrite::Unresolved }
}

impl RangeMemo {
    /// Returns `(resolved, needs_tex, writes_tex, unresolved_write)`.
    fn decode_dispatch(
        &mut self,
        d: &Dispatch<'_, Metal>,
        use_title_va: bool,
        collect_raw: bool,
        out: &mut IntervalSet,
        raw_out: &mut Vec<Access>,
    ) -> (bool, bool, bool, bool) {
        let Some(heap) = d.heaps.resource else {
            return (true, false, false, false);
        };
        let va_aliases = dispatch_va_aliases(d, heap);
        let heap_id = std::ptr::from_ref(heap) as usize;
        let has_exact_roots = d.root_heap_views.is_some();
        let mut needs_tex = false;
        let mut writes_tex = false;
        for &range in d.heap_access.ranges {
            let clamped_end = range.end.min(heap.count);
            if range.start >= clamped_end {
                continue;
            }
            let key = (heap_id, range.start, clamped_end, range.writes, range.pool_pairs);
            // When `d.root_heap_views` is present, legacy whole-pool `pool_pairs` ranges are
            // narrowed back to their exact root slots (inspected directly by `dispatch_needs_tex_barrier`,
            // `dispatch_has_tex_writes`, and `classify_non_shader_tex_write`), so unrelated texture
            // slots elsewhere in the pool must not poison `needs_tex` / `writes_tex`.
            let pool_pair_covered_by_roots = range.pool_pairs && has_exact_roots;
            if let Some(&entry) = self.entries.get(&key) {
                #[cfg(test)]
                {
                    self.hits += 1;
                }
                if !entry.resolved {
                    // Unresolved writes fail closed; do not invent needs_tex for raw/image reads.
                    let unw = range.writes && !pool_pair_covered_by_roots;
                    return (
                        false,
                        unw || needs_tex,
                        unw || writes_tex,
                        unw,
                    );
                }
                if !pool_pair_covered_by_roots {
                    needs_tex |= entry.needs_tex;
                    writes_tex |= entry.writes_tex;
                }
                out.push_slice(
                    &self.intervals[entry.iv_start..entry.iv_start + entry.iv_len],
                    range.writes,
                    range.pool_pairs,
                );
                if collect_raw {
                    raw_out.extend_from_slice(
                        &self.raw[entry.raw_start..entry.raw_start + entry.raw_len],
                    );
                }
                continue;
            }
            #[cfg(test)]
            {
                self.misses += 1;
            }
            self.scratch.clear();
            let raw_start = self.raw.len();
            let (resolved, range_tex, range_writes_tex) = Self::decode_range_uncached(
                heap,
                HeapRange { end: clamped_end, ..range },
                use_title_va,
                va_aliases,
                collect_raw,
                &mut self.scratch,
                &mut self.raw,
            );
            let iv_start = self.intervals.len();
            if resolved {
                coalesce_sorted(&mut self.scratch);
                self.intervals.extend_from_slice(&self.scratch);
            }
            let iv_len = self.intervals.len() - iv_start;
            let raw_len = self.raw.len() - raw_start;
            self.entries.insert(
                key,
                RangeMemoEntry {
                    resolved,
                    needs_tex: range_tex,
                    writes_tex: range_writes_tex,
                    iv_start,
                    iv_len,
                    raw_start,
                    raw_len,
                },
            );
            if !resolved {
                let unw = range.writes && !pool_pair_covered_by_roots;
                return (
                    false,
                    unw || needs_tex || (!pool_pair_covered_by_roots && range_tex),
                    unw || writes_tex || (!pool_pair_covered_by_roots && range_writes_tex),
                    unw,
                );
            }
            if !pool_pair_covered_by_roots {
                needs_tex |= range_tex;
                writes_tex |= range_writes_tex;
            }
            out.push_slice(
                &self.intervals[iv_start..iv_start + iv_len],
                range.writes,
                range.pool_pairs,
            );
            if collect_raw {
                raw_out.extend_from_slice(&self.raw[raw_start..raw_start + raw_len]);
            }
        }
        (true, needs_tex, writes_tex, false)
    }

    /// Returns `(resolved, needs_tex, writes_tex)`.
    fn decode_range_uncached(
        heap: &Heap,
        range: HeapRange,
        use_title_va: bool,
        va_aliases: bool,
        collect_raw: bool,
        iv_out: &mut Vec<(u64, u64)>,
        raw_out: &mut Vec<Access>,
    ) -> (bool, bool, bool) {
        let mut record = |start: u64, end: u64, writes: bool, pool_pairs: bool| {
            if start < end {
                iv_out.push((start, end));
                if collect_raw {
                    raw_out.push(Access {
                        start,
                        end,
                        writes,
                        pool_pairs,
                    });
                }
            }
        };
        if use_title_va
            && let Some(resolved) =
                heap.guest
                    .try_for_each_title_va_range(heap.count, range, va_aliases, &mut record)
        {
            // Title-VA fast path is raw V# only — no typed/texture writes.
            return (resolved, false, false);
        }
        let mut needs_tex = false;
        let mut writes_tex = false;
        let mut lookup = None;
        if heap.guest.has_active() {
            let resolved = heap.guest.for_each_effective_range_one(
                heap.buf(),
                heap.count,
                range,
                record,
                |index, start| {
                    if slot_needs_tex_barrier_with(heap, &mut lookup, index, start, range.writes) {
                        needs_tex = true;
                    }
                    if range.writes && index < heap.count && heap.argument_words(index)[1] != 0 {
                        writes_tex = true;
                    }
                },
            );
            if !resolved && range.writes {
                writes_tex = true;
            }
            return (resolved, needs_tex, writes_tex);
        }
        let entries = heap.buf().contents().as_ptr().cast::<[u64; 3]>();
        for index in range.start..range.end.min(heap.count) {
            // SAFETY: the slot is in the live coherent shared heap and the title excludes writes during submission.
            let [start, texture, metadata] = unsafe { entries.add(index).read() };
            if texture != 0 && slot_needs_tex_barrier_with(heap, &mut lookup, index, start, range.writes) {
                needs_tex = true;
            }
            if range.writes && texture != 0 {
                writes_tex = true;
            }
            let size = u64::from(metadata as u32);
            if start != 0 && size != 0 {
                record(
                    start,
                    start.saturating_add(size),
                    range.writes,
                    range.pool_pairs,
                );
            }
        }
        (true, needs_tex, writes_tex)
    }
}

#[derive(Default)]
struct Wave {
    intervals: IntervalSet,
    spans: Vec<Access>,
    unknown: u16,
    /// Proven root MTLTexture ptrs written in this wave (for plan_waves texture RAW/WAW/WAR).
    tex_writes: Vec<usize>,
    /// Proven root MTLTexture ptrs read in this wave.
    tex_reads: Vec<usize>,
    /// Unbounded texture descriptor-heap reads in this wave (conflicts with other wave's tex writes).
    unbounded_tex_reads: bool,
    /// Unbounded texture descriptor-heap writes in this wave (conflicts with other wave's tex accesses).
    unbounded_tex_writes: bool,
}

impl Wave {
    #[inline]
    fn clear(&mut self) {
        self.intervals.clear();
        self.spans.clear();
        self.unknown = 0;
        self.tex_writes.clear();
        self.tex_reads.clear();
        self.unbounded_tex_reads = false;
        self.unbounded_tex_writes = false;
    }

    #[inline]
    fn push_span(&mut self, access: Access, keep_raw: bool) {
        self.intervals.push(access.start, access.end, access.writes);
        if keep_raw {
            self.spans.push(access);
        }
    }

    #[inline]
    fn finish(&mut self) {
        self.intervals.normalize();
    }

    fn merge_tex_from(&mut self, other: &Self) {
        for &p in &other.tex_writes {
            push_unique_usize(&mut self.tex_writes, p);
        }
        for &p in &other.tex_reads {
            push_unique_usize(&mut self.tex_reads, p);
        }
        self.unbounded_tex_reads |= other.unbounded_tex_reads;
        self.unbounded_tex_writes |= other.unbounded_tex_writes;
    }

    #[cfg(test)]
    fn add(
        &mut self,
        metal: &Metal,
        d: &Dispatch<'_, Metal>,
        unbounded_buffers: bool,
        keep_raw: bool,
        resolve: &impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
    ) {
        self.add_with_aliasing(metal, d, unbounded_buffers, keep_raw, true, resolve);
    }

    fn add_with_aliasing(
        &mut self,
        metal: &Metal,
        d: &Dispatch<'_, Metal>,
        unbounded_buffers: bool,
        keep_raw: bool,
        allow_heap_placed: bool,
        resolve: &impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
    ) {
        let _ = self.add_with_aliasing_diag(
            metal,
            d,
            unbounded_buffers,
            keep_raw,
            allow_heap_placed,
            resolve,
            None,
        );
    }

    #[cfg(test)]
    fn add_with_aliasing_reason(
        &mut self,
        metal: &Metal,
        d: &Dispatch<'_, Metal>,
        unbounded_buffers: bool,
        keep_raw: bool,
        allow_heap_placed: bool,
        resolve: &impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
    ) -> Option<HeapUnkReason> {
        self.add_with_aliasing_diag(
            metal,
            d,
            unbounded_buffers,
            keep_raw,
            allow_heap_placed,
            resolve,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_with_aliasing_diag(
        &mut self,
        metal: &Metal,
        d: &Dispatch<'_, Metal>,
        unbounded_buffers: bool,
        keep_raw: bool,
        allow_heap_placed: bool,
        resolve: &impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
        diag: Option<&mut BufResolveDiag>,
    ) -> Option<HeapUnkReason> {
        let access = d.heap_access;
        // Resolve canonical-pool root `View::Srv` / `View::Uav` buffers in `d.resources` via
        // `resolve`; fail closed to `WHOLE_BUFFER` / `WHOLE_BUFFER_READ` when empty or non-pool.
        if access.untracked_writes || access.untracked_resources {
            let writes = access.untracked_writes;
            let resolved_all = !d.resources.is_empty()
                && d.resources.iter().all(|buf| {
                    let cached = buf.gpu.load(std::sync::atomic::Ordering::Relaxed);
                    let gpu = if cached != 0 { cached } else { buf.buf.gpuAddress() };
                    let len = buf.buf.length() as u64;
                    if gpu == 0 || len == 0 {
                        return false;
                    }
                    if let Some(span) = resolve(gpu, len) {
                        self.push_span(
                            Access { start: span.start, end: span.end, writes, pool_pairs: false },
                            keep_raw,
                        );
                        true
                    } else {
                        metal.compute_pool_ranges.for_each_resolved(gpu, len, |span| {
                            self.push_span(
                                Access { start: span.start, end: span.end, writes, pool_pairs: false },
                                keep_raw,
                            );
                        })
                    }
                });
            if !resolved_all {
                self.unknown |= if writes { WHOLE_BUFFER } else { WHOLE_BUFFER_READ };
            }
        }
        if access.unbounded_buffer_writes() {
            self.unknown |= ALL_WRITES;
        }
        if access.unbounded_texture_writes() {
            self.unbounded_tex_writes = true;
        }
        if access.unbounded_textures {
            self.unbounded_tex_reads = true;
        }
        // Texture-only bindless (`all_stages != 0` + `unbounded_buffers == false`) cannot alias
        // pool buffer writes — do not set RAW_BINDLESS.
        if unbounded_buffers {
            self.unknown |= RAW_BINDLESS;
        }
        match self.add_bound_views(metal, d, keep_raw, allow_heap_placed, resolve, diag) {
            Ok(()) => None,
            Err(reason) => {
                self.unknown |= HEAP_UNKNOWN;
                Some(reason)
            }
        }
    }

    fn add_bound_views(
        &mut self,
        metal: &Metal,
        d: &Dispatch<'_, Metal>,
        keep_raw: bool,
        allow_heap_placed: bool,
        resolve: &impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
        mut diag: Option<&mut BufResolveDiag>,
    ) -> Result<(), HeapUnkReason> {
        let access = d.heap_access;
        if !access.ranges_complete || access.ranges.iter().any(|r| r.start > r.end) {
            return Err(HeapUnkReason::Incomp);
        }
        // `list.rs::needs_bounds_check()` intentionally clears `d.pipeline.2` on shaders with zero
        // buffer UAVs (read-only and texture-only UAV compute shaders, which Metal's texture unit
        // bounds-checks in hardware, while every buffer-UAV writer and OOB sentinel shader keeps
        // `d.pipeline.2 == true`). Only fail closed when buffer writes may occur or unprotected
        // `BAREMETAL_FAST_IR` stripped bounds checks.
        let bounds_ok = d.pipeline.2
            || allowlisted_nobounds_compute_active()
            || (!fast_ir_stripping_unprotected() && !dispatch_has_buf_writes(d, false));
        if !bounds_ok {
            return Err(HeapUnkReason::Bounds);
        }
        // Only require `root_heap_views` when a legacy whole-pool `pool_pairs` range must be
        // narrowed back to its exact `RootPair` slots; read-only `pool_pairs` with `None` roots
        // degrades soundly to `WHOLE_BUFFER_READ` instead of poisoning `HEAP_UNKNOWN`.
        let has_pool_pairs = access.ranges.iter().any(|r| r.pool_pairs);
        let has_writable_pool_pairs = access.ranges.iter().any(|r| r.pool_pairs && r.writes);
        let roots = if has_pool_pairs {
            match d.root_heap_views.as_deref() {
                Some(r) => r,
                None if has_writable_pool_pairs => return Err(HeapUnkReason::PoolPairs),
                None => {
                    self.unknown |= WHOLE_BUFFER_READ;
                    &[]
                }
            }
        } else {
            d.root_heap_views.as_deref().unwrap_or(&[])
        };
        let slots = access
            .ranges
            .iter()
            .filter(|r| !r.pool_pairs)
            .flat_map(|r| (r.start..r.end).map(|index| (index, r.writes)));
        for (index, writes) in slots.chain(roots.iter().copied()) {
            let Some(heap) = d.heaps.resource.filter(|h| index < h.count) else {
                if !writes {
                    self.unknown |= WHOLE_BUFFER_READ;
                    continue;
                }
                return Err(HeapUnkReason::SlotOob);
            };
            let Some([gpu, texture, metadata]) = heap.effective_argument_words(index) else {
                if !writes {
                    self.unknown |= WHOLE_BUFFER_READ;
                    continue;
                }
                return Err(HeapUnkReason::EffWords);
            };
            if texture == 0 {
                if metadata > u64::from(u32::MAX) {
                    if !writes {
                        self.unknown |= WHOLE_BUFFER_READ;
                        continue;
                    }
                    if let Some(diag) = diag.as_deref_mut() {
                        diag.br_meta_hi += 1;
                    }
                    return Err(HeapUnkReason::BufResolve);
                }
                // Null GPU / empty size: match decode skip — do not poison HEAP_UNKNOWN.
                if gpu == 0 || metadata == 0 {
                    continue;
                }
                // Linear physical-page pools and stitched `wrap_title_span` buffers may carry
                // unbounded (`0xFFFF_FFFF`) or page-rounded view sizes past the `MTLBuffer` end;
                // clamping `[gpu, (gpu+len).min(end))` into tracked linear or fully-covered stitched
                // pieces is sound because Metal bounds the `MTLBuffer` at `end`, while unmapped
                // stitched holes and untracked alias/host buffers stay fail-closed (`None`).
                // Read-only misses degrade soundly to `WHOLE_BUFFER_READ`; writable misses stay
                // fail-closed `HEAP_UNKNOWN`.
                if let Some(span) = resolve(gpu, metadata) {
                    self.push_span(
                        Access { start: span.start, end: span.end, writes, pool_pairs: false },
                        keep_raw,
                    );
                } else if let Some(clamped) =
                    metal.compute_pool_ranges.for_each_resolved_with_clamp(gpu, metadata, |span| {
                        self.push_span(
                            Access { start: span.start, end: span.end, writes, pool_pairs: false },
                            keep_raw,
                        );
                    })
                {
                    if clamped
                        && writes
                        && let Some(diag) = diag.as_deref_mut()
                    {
                        diag.br_past_end += 1;
                    }
                } else {
                    if !writes {
                        self.unknown |= WHOLE_BUFFER_READ;
                        continue;
                    }
                    if let Some(diag) = diag.as_deref_mut() {
                        diag.br_no_pool += 1;
                    }
                    return Err(HeapUnkReason::BufResolve);
                }
            } else if gpu == 0 {
                // DXIL-proven buffer-only shaders (`shader_proven_no_texture_hazard`) contain zero
                // texture/typed ops, so unused texture slots in a shared descriptor table cannot
                // conflict or poison `HEAP_UNKNOWN`.
                if super::compute_barriers::shader_proven_no_texture_hazard(&access) {
                    continue;
                }
                // Texture descriptor `[0, tex_gpu_id, min_lod_bits]`:
                // Proven non-buffer MTLTextures (SRV or UAV) cannot alias compute pool buffers —
                // track root ptrs for plan_waves texture RAW/WAW/WAR instead of HEAP_UNKNOWN.
                // Buffer-backed / heap-placed (under aliasing) / unknown stay fail-closed (`HEAP_UNKNOWN`).
                match root_texture_identity(heap, index) {
                    SlotTexId::KnownRoot(ptr) => {
                        if writes {
                            push_unique_usize(&mut self.tex_writes, ptr);
                        } else {
                            push_unique_usize(&mut self.tex_reads, ptr);
                        }
                    }
                    SlotTexId::HeapPlaced(ptr) if allow_heap_placed => {
                        if writes {
                            push_unique_usize(&mut self.tex_writes, ptr);
                        } else {
                            push_unique_usize(&mut self.tex_reads, ptr);
                        }
                    }
                    SlotTexId::NotATexture => {}
                    SlotTexId::HeapPlaced(_)
                    | SlotTexId::TypedBuffer
                    | SlotTexId::UnknownFailClosed => {
                        return Err(HeapUnkReason::TexId);
                    }
                }
            } else {
                // Unused typed-buffer SRV in a shared read table when shader cannot read typed buffers.
                if !writes && !access.reads_typed_buffers {
                    continue;
                }
                // Typed buffer view `[gpu, tex_id, size | (skip << 32)]`: `write_typed_buffer`
                // clamps `MTLTextureTypeTextureBuffer` width to `buffer.len` while storing the
                // original `size`, so clamping inside tracked linear or stitched buffers via
                // `for_each_resolved_with_clamp` is exact; untracked read-only misses degrade
                // soundly to `WHOLE_BUFFER_READ`, writable misses stay fail-closed `HEAP_UNKNOWN`.
                let byte_len = u64::from(metadata as u32);
                if byte_len != 0 {
                    if let Some(span) = resolve(gpu, byte_len) {
                        self.push_span(
                            Access { start: span.start, end: span.end, writes, pool_pairs: false },
                            keep_raw,
                        );
                    } else if let Some(clamped) = metal
                        .compute_pool_ranges
                        .for_each_resolved_with_clamp(gpu, byte_len, |span| {
                            self.push_span(
                                Access { start: span.start, end: span.end, writes, pool_pairs: false },
                                keep_raw,
                            );
                        })
                    {
                        if clamped
                            && writes
                            && let Some(diag) = diag.as_deref_mut()
                        {
                            diag.br_past_end += 1;
                        }
                    } else {
                        if !writes {
                            self.unknown |= WHOLE_BUFFER_READ;
                            continue;
                        }
                        if let Some(diag) = diag.as_deref_mut() {
                            diag.br_no_pool += 1;
                        }
                        return Err(HeapUnkReason::TypedResolve);
                    }
                }
            }
        }
        // Joining waves can move the next wave's gate reads before earlier dispatches.
        for (buffer, at, len) in d
            .indirect
            .map(|(b, at)| (b, at, 12))
            .into_iter()
            .chain(d.count.map(|(b, at, _)| (b, at, 4)))
        {
            let gpu = metal.gpu_address(buffer, at);
            if let Some(span) = resolve(gpu, len) {
                self.push_span(
                    Access { start: span.start, end: span.end, writes: false, pool_pairs: false },
                    keep_raw,
                );
            } else if !metal.compute_pool_ranges.for_each_resolved(gpu, len, |span| {
                self.push_span(
                    Access { start: span.start, end: span.end, writes: false, pool_pairs: false },
                    keep_raw,
                );
            }) {
                return Err(HeapUnkReason::Indirect);
            }
        }
        // Root CBVs are strictly read-only: non-pool / upload / unmapped buffers degrade soundly
        // to `WHOLE_BUFFER_READ` (conflicting with every buffer writer) instead of `HEAP_UNKNOWN`.
        for &(gpu, max_len) in access.root_cbv_reads {
            if !metal
                .compute_pool_ranges
                .for_each_resolved_clamped(gpu, max_len, |span| {
                    self.push_span(
                        Access {
                            start: span.start,
                            end: span.end,
                            writes: false,
                            pool_pairs: false,
                        },
                        keep_raw,
                    );
                })
            {
                self.unknown |= WHOLE_BUFFER_READ;
            }
        }
        Ok(())
    }

    fn has_texture_conflict(&self, next: &Self) -> bool {
        // Same-root texture RAW / WAW / WAR and unbounded texture hazards must keep the barrier.
        if self.unbounded_tex_writes
            && (!next.tex_writes.is_empty()
                || !next.tex_reads.is_empty()
                || next.unbounded_tex_writes
                || next.unbounded_tex_reads)
        {
            return true;
        }
        if next.unbounded_tex_writes
            && (!self.tex_writes.is_empty()
                || !self.tex_reads.is_empty()
                || self.unbounded_tex_writes
                || self.unbounded_tex_reads)
        {
            return true;
        }
        if self.unbounded_tex_reads && !next.tex_writes.is_empty() {
            return true;
        }
        if next.unbounded_tex_reads && !self.tex_writes.is_empty() {
            return true;
        }
        for &w in &self.tex_writes {
            if next.tex_writes.contains(&w) || next.tex_reads.contains(&w) {
                return true;
            }
        }
        for &r in &self.tex_reads {
            if next.tex_writes.contains(&r) {
                return true;
            }
        }
        false
    }

    fn can_join(&self, next: &Self) -> bool {
        if ((self.unknown | next.unknown) & HARD_UNKNOWN) != 0 {
            return false;
        }
        if effective_read_only_buf_unknown(
            self.unknown,
            !self.intervals.writes.is_empty(),
            next.unknown,
            !next.intervals.writes.is_empty(),
        ) != 0
        {
            return false;
        }
        if self.intervals.conflicts_with(&next.intervals) {
            return false;
        }
        !self.has_texture_conflict(next)
    }
}

/// Per-dispatch barrier scope decided by [`plan_with_mode_scratch`].
///
/// Parallel to `PlannedPass::active`:
/// - `None`: no barrier (either no boundary or elided pure read-only boundary).
/// - `Buffers`: `MTLBarrierScope::Buffers` only.
/// - `Textures`: `MTLBarrierScope::Textures` only (no owed or incoming buffer writes).
/// - `BuffersScopePlusTexResources`: `MTLBarrierScope::Buffers` + `memoryBarrierWithResources(&tex_res)`
///   when buffers are bindless/`> RESOURCE_BARRIER_MAX` while owed textures/views are bounded.
/// - `Full`: `MTLBarrierScope::Buffers | MTLBarrierScope::Textures`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PlannedScope {
    #[default]
    None,
    Buffers,
    Textures,
    BuffersScopePlusTexResources,
    Full,
}

pub(super) struct PlannedPass<'d, 'r> {
    pub(super) active: Vec<(&'d Dispatch<'r, Metal>, BarrierBefore)>,
    /// Parallel to `active`: `true` when `active[i].1` is a synthetic buffer-only hazard barrier
    /// whose adjacent waves need no texture/typed-buffer cache flush, so `Mode::Narrow` can emit
    /// `MTLBarrierScope::Buffers` even when the pass also binds read-only textures.
    pub(super) buffer_only_synthetic: Vec<bool>,
    /// Parallel to `active`: exact barrier scope decided by `plan_with_mode_scratch`.
    pub(super) planned_scope: Vec<PlannedScope>,
    /// Parallel to `active`: exact `MTLBuffer` list for synthetic buffer-only barriers when
    /// `BAREMETAL_COMPUTE_RESOURCE_BARRIERS` resolves ≤32 known buffers (`srt54558 #252`).
    pub(super) resource_barriers: Vec<Option<Vec<Res>>>,
    /// `true` when unified title-barrier dependency elision (`BAREMETAL_COMPUTE_DEP_BARRIERS`)
    /// already ran inside `plan_with_mode_scratch` so callers skip legacy `compute_dependencies::plan`.
    pub(super) title_dep_planned: bool,
}

impl<'d, 'r> PlannedPass<'d, 'r> {
    /// Rebuild from owned async-encode storage (`async_encode` preserves resource_barriers).
    #[allow(dead_code)]
    pub(super) fn from_owned(
        active: Vec<(&'d Dispatch<'r, Metal>, BarrierBefore)>,
        buffer_only_synthetic: Vec<bool>,
        planned_scope: Vec<PlannedScope>,
        resource_barriers: Vec<Option<Vec<Res>>>,
    ) -> Self {
        let n = active.len();
        debug_assert_eq!(buffer_only_synthetic.len(), n);
        debug_assert_eq!(planned_scope.len(), n);
        debug_assert_eq!(resource_barriers.len(), n);
        Self {
            active,
            buffer_only_synthetic,
            planned_scope,
            resource_barriers,
            title_dep_planned: true,
        }
    }
}

pub(super) fn plan_pass<'d, 'r>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    buffer_barriers: bool,
    enabled: bool,
) -> PlannedPass<'d, 'r> {
    let mut scratch = metal.hazard_scratch.borrow_mut();
    plan_with_mode_scratch(
        metal,
        dispatches,
        buffer_barriers,
        enabled,
        exact_hazard_mode(),
        dispatch_unbounded_buffers,
        |gpu, len| metal.compute_pool_ranges.resolve(gpu, len),
        &mut scratch,
    )
}

#[cfg(test)]
fn plan<'d, 'r>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    buffer_barriers: bool,
    enabled: bool,
) -> Vec<(&'d Dispatch<'r, Metal>, BarrierBefore)> {
    plan_pass(metal, dispatches, buffer_barriers, enabled).active
}

#[cfg(test)]
fn plan_with_memo<'d, 'r>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    buffer_barriers: bool,
    enabled: bool,
) -> (Vec<(&'d Dispatch<'r, Metal>, BarrierBefore)>, RangeMemo) {
    let mut scratch = PlanScratch::default();
    let planned = plan_with_mode_scratch(
        metal,
        dispatches,
        buffer_barriers,
        enabled,
        exact_hazard_mode(),
        dispatch_unbounded_buffers,
        |gpu, len| metal.compute_pool_ranges.resolve(gpu, len),
        &mut scratch,
    );
    (planned.active, scratch.memo)
}

#[cfg(test)]
fn plan_with_mode<'d, 'r>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    buffer_barriers: bool,
    enabled: bool,
    mode: DependencyMode,
    unbounded_buffers: impl FnMut(&Dispatch<'r, Metal>) -> bool,
    resolve: impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
) -> (PlannedPass<'d, 'r>, RangeMemo) {
    let mut scratch = PlanScratch::default();
    let planned = plan_with_mode_scratch(
        metal,
        dispatches,
        buffer_barriers,
        enabled,
        mode,
        unbounded_buffers,
        resolve,
        &mut scratch,
    );
    (planned, scratch.memo)
}

#[allow(clippy::too_many_arguments)]
fn plan_with_mode_scratch<'d, 'r>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    buffer_barriers: bool,
    enabled: bool,
    mode: DependencyMode,
    mut unbounded_buffers: impl FnMut(&Dispatch<'r, Metal>) -> bool,
    resolve: impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
    scratch: &mut PlanScratch,
) -> PlannedPass<'d, 'r> {
    scratch.clear_reuse();
    let PlanScratch {
        is_synthetic,
        dispatch_needs_tex,
        dispatch_writes_tex,
        dispatch_non_shader_tex_write,
        dispatch_writes_buf,
        wave,
        next,
        wave_by_pipe,
        merge_scratch,
        wave_raw,
        next_raw,
        memo,
        synthetic,
        view_spans,
        prior_acc,
        tex_read_cache,
        wave_dag,
    } = scratch;
    let trace = enabled && buffer_barriers && frame_time::enabled();
    let wave_dag_on = enabled && buffer_barriers && compute_wave_dag_enabled();
    let pass_has_aliasing = dispatches
        .iter()
        .any(|d| d.barrier_before == BarrierBefore::Aliasing);
    let allow_heap_placed = !pass_has_aliasing;
    let mut active: Vec<(&Dispatch<'_, Metal>, BarrierBefore)> =
        Vec::with_capacity(dispatches.len());
    is_synthetic.reserve(dispatches.len());
    dispatch_needs_tex.reserve(dispatches.len());
    dispatch_writes_tex.reserve(dispatches.len());
    dispatch_non_shader_tex_write.reserve(dispatches.len());
    dispatch_writes_buf.reserve(dispatches.len());
    if wave_dag_on {
        wave_dag.recorded.reserve(dispatches.len());
        wave_dag.pass1_unknown.reserve(dispatches.len());
    }
    let mut carry = BarrierBefore::None;
    let mut carry_from_skipped = false;
    let mut skipped_carry_ptrs: Vec<usize> = Vec::new();
    let mut previous_unknown = false;
    // Use the zero-lookup raw-V# title-VA fast path only pass-wide when every active dispatch
    // accesses non-aliased raw guest slots, so title-VA and GPU-VA intervals are never mixed.
    let use_title_va = buffer_barriers
        && !dispatches.is_empty()
        && dispatches.iter().all(|d| {
            if d.indirect.is_none() && d.groups.contains(&0) {
                return true;
            }
            match d.heaps.resource {
                Some(heap) => {
                    let va_aliases = dispatch_va_aliases(d, heap);
                    !va_aliases
                        && heap.guest.can_decode_title_va_ranges(
                            heap.count,
                            d.heap_access.ranges,
                            va_aliases,
                        )
                }
                None => true,
            }
        });
    static SAME_PIPE_FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static DEPGRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static FUSION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fusion = *FUSION.get_or_init(|| baremetal_core::switches::COMPUTE_FUSION.on());
    let same_pipe_free = *SAME_PIPE_FREE
        .get_or_init(|| baremetal_core::switches::COMPUTE_HAZARD_SAME_PIPE_FREE.on())
        || fusion;
    // Title-only DepGraph under Untracked+buffer-barriers over-concurrentizes (s301) and
    // recreates #329 white-picture risk; suppress it so Fusion/SamePipeFree stay measurable alone.
    let depgraph = *DEPGRAPH.get_or_init(|| baremetal_core::switches::COMPUTE_DEPGRAPH.on())
        && !(baremetal_core::switch_on!(baremetal_core::switches::HAZARD_UNTRACKED) && buffer_barriers);
    let same_pipe_wave = same_pipe_free && same_pipe_wave_enabled();
    let waw_min_skip = synth_waw_min_skip_bytes();
    wave.set_track_waw_max(waw_min_skip);
    next.set_track_waw_max(waw_min_skip);
    let trace_pairs = trace_synth_pairs_enabled();
    let mut wave_single_pipe: Option<usize> = None;
    let mut wave_by_pipe_len: usize = 0;
    for d in dispatches {
        carry = carry.max(d.barrier_before);
        if d.indirect.is_none() && d.groups.contains(&0) {
            if d.barrier_before.is_set() {
                carry_from_skipped = true;
            }
            continue;
        }
        let recorded = std::mem::take(&mut carry);
        if std::mem::take(&mut carry_from_skipped) {
            skipped_carry_ptrs.push(std::ptr::from_ref(d) as usize);
        }
        let mut unknown = false;
        let mut barrier = recorded.is_set() || previous_unknown;
        let mut range_needs_tex = false;
        let mut range_writes_tex = false;
        let mut range_unresolved_write = false;
        let mut synthetic_conflict = false;
        if buffer_barriers {
            next.clear();
            if trace {
                next_raw.clear();
            }
            let (resolved, range_tex, range_wtex, unresolved_w) =
                memo.decode_dispatch(d, use_title_va, trace, next, next_raw);
            range_needs_tex = range_tex;
            range_writes_tex = range_wtex;
            range_unresolved_write = unresolved_w;
            next.normalize();
            unknown = !resolved;
            if unknown {
                barrier = true;
                if trace_pairs {
                    record_synth_pair_and_maybe_log(0);
                }
            }
            let d_pipe = &*d.pipeline.0 as *const _ as usize;
            // Bisection aid for #329: skip only hazard barriers between back-to-back dispatches of one pipeline.
            // `BAREMETAL_COMPUTE_FUSION` keeps consecutive same-pipeline runs barrier-free the same way.
            let same_pipe = same_pipe_free
                && active
                    .last()
                    .is_some_and(|(p, _)| std::ptr::eq(&*p.pipeline.0, &*d.pipeline.0));
            // `BAREMETAL_COMPUTE_DEPGRAPH`: title barriers only (skip inferred buffer-range hazards).
            // Cross-pipeline overlapping UAV writes (`p1 != p2`, e.g., histogram clear -> atomic-add
            // with no title barrier) are real WAW/RMW hazards and must keep a synthetic barrier;
            // same-pipeline parallel writers (`same_pipe == true`) remain barrier-free above.
            // `same_pipe_wave`: elide when every conflicting prior in the wave shares `d_pipe`.
            let has_conflict = if waw_min_skip > 0 {
                wave.conflicts_raw_war_or_small_waw(next, waw_min_skip)
            } else {
                wave.conflicts_with(next)
            };
            if !barrier && !depgraph && has_conflict {
                if same_pipe {
                    if trace_pairs {
                        record_synth_pair_and_maybe_log(1);
                    }
                } else {
                    let cross_conflict = if !same_pipe_wave {
                        true
                    } else if wave_by_pipe_len == 0 {
                        // Single-pipeline wave: conflict came strictly from `wave_single_pipe`.
                        wave_single_pipe != Some(d_pipe)
                    } else {
                        wave_by_pipe[..wave_by_pipe_len].iter().any(|(p, set)| {
                            *p != d_pipe
                                && if waw_min_skip > 0 {
                                    set.conflicts_raw_war_or_small_waw(next, waw_min_skip)
                                } else {
                                    set.conflicts_with(next)
                                }
                        })
                    };
                    if !cross_conflict {
                        if trace_pairs {
                            record_synth_pair_and_maybe_log(2);
                        }
                    } else {
                        barrier = true;
                        synthetic_conflict = true;
                        if trace_pairs {
                            record_synth_pair_and_maybe_log(3);
                        }
                        if trace || mode != DependencyMode::Off {
                            let mut flags = 0;
                            if trace {
                                for a in wave_raw.iter() {
                                    for b in next_raw.iter() {
                                        flags |= a.classify(*b);
                                    }
                                }
                                if active
                                    .last()
                                    .is_some_and(|(p, _)| std::ptr::eq(&*p.pipeline.0, &*d.pipeline.0))
                                {
                                    flags |= SAME_PIPELINE;
                                }
                            }
                            synthetic.push((active.len(), flags));
                        }
                    }
                }
            }
            if barrier {
                wave.clear();
                if same_pipe_wave {
                    for (_, set) in &mut wave_by_pipe[..wave_by_pipe_len] {
                        set.clear();
                    }
                    wave_by_pipe_len = 0;
                    wave_single_pipe = None;
                }
                if trace {
                    wave_raw.clear();
                }
            }
            if same_pipe_wave {
                let promote_from = if wave_by_pipe_len == 0 {
                    match wave_single_pipe {
                        None => { wave_single_pipe = Some(d_pipe); None }
                        Some(p0) if p0 == d_pipe => None,
                        Some(p0) => Some(p0),
                    }
                } else {
                    None
                };
                if promote_from.is_some() || wave_by_pipe_len > 0 {
                    let mut push_pipe = |pipe: usize, src: &IntervalSet| {
                        if let Some((_, set)) = wave_by_pipe[..wave_by_pipe_len].iter_mut().find(|(p, _)| *p == pipe) {
                            set.extend_from_set(src, merge_scratch);
                        } else {
                            if wave_by_pipe_len == wave_by_pipe.len() {
                                wave_by_pipe.push((pipe, IntervalSet::default()));
                            }
                            let (p, set) = &mut wave_by_pipe[wave_by_pipe_len];
                            *p = pipe;
                            set.clear();
                            set.set_track_waw_max(waw_min_skip);
                            set.extend_from_set(src, merge_scratch);
                            wave_by_pipe_len += 1;
                        }
                    };
                    if let Some(p0) = promote_from {
                        push_pipe(p0, wave);
                    }
                    push_pipe(d_pipe, next);
                }
            }
            wave.extend_from_set(next, merge_scratch);
            if trace {
                wave_raw.extend_from_slice(next_raw);
            }
        }
        previous_unknown = unknown;
        let before = ComputeBarriers::boundary(recorded, barrier && !active.is_empty(), enabled);
        is_synthetic.push(synthetic_conflict && before.is_set() && !recorded.is_set());
        // Image-only unknown still barriers via `unknown`, but must not block Buffers-only (#211).
        let needs_tex = !buffer_barriers
            || dispatch_needs_tex_barrier(d, range_needs_tex)
            || (unknown && !dispatch_is_image_only(d));
        dispatch_needs_tex.push(needs_tex);
        dispatch_writes_tex.push(if buffer_barriers {
            dispatch_has_tex_writes(d, range_writes_tex)
        } else {
            d.heap_access.writes_textures || d.heap_access.unbounded_texture_writes()
        });
        dispatch_non_shader_tex_write.push(if buffer_barriers {
            classify_non_shader_tex_write(d, range_writes_tex, range_unresolved_write)
        } else {
            NonShaderTexWrite::None
        });
        dispatch_writes_buf.push(if buffer_barriers {
            dispatch_has_buf_writes(d, unknown)
        } else {
            true
        });
        if wave_dag_on {
            wave_dag.recorded.push(recorded);
            wave_dag.pass1_unknown.push(unknown);
        }
        active.push((d, before));
    }
    // Pass 1 already tracks exact per-buffer intervals whenever no dispatch carries a whole-pool
    // `pool_pairs` range; in that case `Wave::add` can only add constraints (indirect/count/CBVs/
    // unknown flags) and can never join waves that already conflicted in Pass 1.
    let need_plan_waves = !synthetic.is_empty()
        && (trace
            || (mode != DependencyMode::Off
                && active
                    .iter()
                    .any(|(d, _)| d.heap_access.ranges.iter().any(|r| r.pool_pairs))));
    let dropped = if need_plan_waves {
        plan_waves(mode, &mut active, synthetic, trace, |wave, d| {
            let ub = unbounded_buffers(d);
            wave.add_with_aliasing(metal, d, ub, trace, allow_heap_placed, &resolve);
        })
    } else {
        0
    };
    if dropped != 0 {
        frame_time::count(Metric::ComputeHazardBarriersDropped, dropped);
    }
    // Unified title-barrier elision (`BAREMETAL_COMPUTE_DEP_BARRIERS`): run BEFORE the scope-
    // narrowing loop using `compute_hazards::Wave` so `planned_scope`, `owed_tex_write`, and
    // `resource_barriers` reflect the final merged waves across buffers and textures.
    let dep_mode = if enabled {
        title_dependency_mode()
    } else {
        DependencyMode::Off
    };
    type TargetCheck<'a> = &'a mut dyn FnMut(Option<&[(u64, u64)]>);
    let mut translated_targets: Vec<(u64, u64)> = Vec::new();
    let mut with_targets = |d: &'d Dispatch<'r, Metal>, check: TargetCheck<'_>| {
        let ptr = std::ptr::from_ref(d) as usize;
        if d.heap_access.va_aliases || skipped_carry_ptrs.contains(&ptr) {
            check(None);
        } else {
            baremetal_backend::backend::with_title_barrier_targets(ptr, |targets| {
                // Translate Metal GPU VA targets into `resolve`'s backing space; fail closed on miss.
                let Some(raw) = targets else {
                    check(None);
                    return;
                };
                translated_targets.clear();
                let ok = raw.iter().all(|&(lo, hi)| {
                    let Some(n) = hi.checked_sub(lo).filter(|&n| n > 0) else {
                        return false;
                    };
                    if let Some(span) = resolve(lo, n) {
                        translated_targets.push((span.start, span.end));
                        true
                    } else {
                        metal.compute_pool_ranges.for_each_resolved(lo, n, |span| {
                            translated_targets.push((span.start, span.end));
                        })
                    }
                });
                check(ok.then_some(translated_targets.as_slice()));
            });
        }
    };
    let skippable = if dep_mode != DependencyMode::Off && active.iter().any(|(_, b)| b.is_title()) {
        plan_title_waves(
            dep_mode,
            &mut active,
            |wave, d| {
                let ub = unbounded_buffers(d);
                wave.add_with_aliasing(metal, d, ub, false, allow_heap_placed, &resolve);
            },
            &mut with_targets,
        )
    } else {
        0
    };
    if skippable != 0 {
        frame_time::count(Metric::ComputeBarriersSkippable, skippable);
    }
    let has_buf_2d_tex = metal.has_buffer_backed_2d_textures();
    // Opt-in epoch-bounded Compute Wave DAG scheduler (`BAREMETAL_COMPUTE_WAVE_DAG=1`):
    // levelizes independent dispatches within safe epochs BEFORE Pass 2 scope narrowing and
    // Pass 3 resource barriers so all AGX Texture L1 / ResourceAlias invariants stay exact.
    if wave_dag_on && active.len() > 1 {
        let dag_saved = plan_wave_dag(
            metal,
            &mut active,
            is_synthetic,
            dispatch_needs_tex,
            dispatch_writes_tex,
            dispatch_non_shader_tex_write,
            dispatch_writes_buf,
            allow_heap_placed,
            has_buf_2d_tex,
            &mut unbounded_buffers,
            &resolve,
            &mut with_targets,
            wave_dag,
        );
        if dag_saved != 0 {
            frame_time::count(Metric::ComputeBarriersSkippable, dag_saved);
        }
    }
    // Debt-aware Textures: flush only when `owed_tex_write` (or #211 typed aliases of prior buffer
    // writes). Buffer-only → image/`unbounded_textures` SRV narrows to Buffers by default;
    // `WAVE_NARROW`/`PER_TEX_TRACK`/`IMAGE_ONLY_NARROW` stay opt-in. `HeapAccess::default()` fail-closed.
    let wave_narrow = wave_narrow_active();
    let per_tex_track = per_tex_track_active();
    let why_trace = trace_compute_barrier_why();
    let mut buffer_only_synthetic = vec![false; active.len()];
    let mut planned_scope = active
        .iter()
        .map(|(_, b)| if b.is_set() { PlannedScope::Full } else { PlannedScope::None })
        .collect::<Vec<_>>();
    if buffer_barriers && !active.is_empty() {
        let mut owed_buf_write = false;
        // Raw buffer writes since the last AGX Texture L1 flush (`Textures`/`Full` barrier):
        // a narrowed `Buffers`-only barrier clears `owed_buf_write` but does NOT invalidate
        // AGX Texture L1 for later typed-buffer SRVs (#211).
        let mut owed_buf_for_typed = false;
        let mut owed_tex_write = false;
        // True when any wave since last full barrier had `writes_textures || all_writes`
        // (independent of range/root poisoning that also sets `owed_tex_write`).
        let mut owed_tex_from_shader = false;
        let mut owed_tex_roots: Vec<usize> = Vec::new();
        let mut owed_tex_unknown = false;
        let mut owed_typed_write = false;
        // True once a real Title/Required barrier is narrowed while `owed_tex_write` is active:
        // a later synthetic barrier must not defer that cross-title texture debt via `defer_synth`.
        let mut owed_tex_crossed_title = false;
        let mut since_full_start = 0usize;
        prior_acc.reset(0);
        let mut start = 0usize;
        let defer_synth = defer_synth_tex_mode();
        while start < active.len() {
            let mut end = start + 1;
            while end < active.len() && !active[end].1.is_set() {
                end += 1;
            }
            let wave_tex = dispatch_needs_tex[start..end].iter().any(|&t| t);
            let wave_writes_tex = dispatch_writes_tex[start..end].iter().any(|&t| t);
            let wave_writes_buf = dispatch_writes_buf[start..end].iter().any(|&b| b);
            let wave_shader_tex = active[start..end].iter().any(|(d, _)| {
                d.heap_access.writes_textures || d.heap_access.unbounded_texture_writes()
            });
            // Texture-cache use: fail closed unless DXIL proves buffer-only (raw_bindless ≠ tex).
            let wave_reads_any_tex = active[start..end].iter().any(|(d, _)| {
                !super::compute_barriers::shader_proven_no_texture_hazard(&d.heap_access)
            });
            // #211: typed SRV reads after buffer writers; `unbounded_textures` alone is not Textures debt.
            let wave_reads_typed = active[start..end]
                .iter()
                .any(|(d, _)| d.heap_access.reads_typed_buffers);
            let is_aliasing = active[start].1 == BarrierBefore::Aliasing;
            // Pure read-only waves on both sides (zero owed writes and zero incoming writes)
            // have no RAW, WAW, or WAR hazard — elide the redundant barrier completely.
            // Also elide when only standalone texture writes are owed (`!owed_buf_write`) and
            // `next` is a DXIL-proven buffer-only reader (`!wave_reads_any_tex && !wave_writes_buf
            // && !wave_writes_tex`), preserving `owed_tex_write` / `owed_tex_roots` for later waves.
            // Never elide when `owed_buf_for_typed && wave_reads_typed`: a prior narrowed `Buffers`
            // barrier flushed Buffer L1→L2 but left AGX Texture L1 stale for typed-buffer SRVs (#211).
            if start > 0
                && !is_aliasing
                && !owed_buf_write
                && !(owed_buf_for_typed && wave_reads_typed)
                && !wave_writes_buf
                && !wave_writes_tex
                && (!owed_tex_write || !wave_reads_any_tex)
            {
                if !is_synthetic[start] && owed_tex_write {
                    owed_tex_crossed_title = true;
                }
                active[start].1 = BarrierBefore::None;
                planned_scope[start] = PlannedScope::None;
                start = end;
                continue;
            }
            // Title eligible like TitleBuffers: outdoor title≈525 was widening to Full despite
            // buffer-only / image-SRV debt (`WAVE_NARROW` defaults off). Never drop Textures when
            // `owed_tex_write` (reverted 3cf6fdcce shadow-tile regression on frames 1750/5000).
            // `BarrierBefore::Required` (intra-pass list boundary or unknown/previous_unknown
            // barrier) is also eligible when `!wave_writes_tex` (never narrows Texture-WAR
            // without explicit `WAVE_NARROW`, while allowing buffer-only / disjoint waves to
            // narrow to `Buffers` and preserve `owed_tex_write` / `owed_tex_roots`).
            let is_required_no_tex_write =
                active[start].1 == BarrierBefore::Required && !wave_writes_tex;
            let eligible_kind = !is_aliasing
                && (is_synthetic[start]
                    || active[start].1 == BarrierBefore::TitleBuffers
                    || active[start].1 == BarrierBefore::Title
                    || is_required_no_tex_write
                    || (wave_narrow && active[start].1.is_set()));
            let mut narrow = false;
            let mut narrowed_via_raw_waw = false;
            if start > 0 && eligible_kind {
                // !owed_tex_write + !typed flag: drop Textures for image/`unbounded_textures`; #211 via intervals if wave_tex.
                if !owed_tex_write
                    && !wave_reads_typed
                    && (is_synthetic[start]
                        || wave_narrow
                        || active[start].1.is_title()
                        || is_required_no_tex_write)
                    && (!wave_tex
                        || prior_acc.synthetic_raw_waw_safe_despite_wave_tex(
                            &active,
                            start,
                            &active[start..end],
                            has_buf_2d_tex,
                            view_spans,
                        ))
                {
                    narrow = true;
                    narrowed_via_raw_waw = wave_tex;
                } else if !wave_tex && (!owed_tex_write || (!wave_writes_tex && !wave_reads_any_tex)) {
                    narrow = true;
                } else if !owed_tex_write
                    && wave_tex
                    && wave_reads_typed
                    && (is_synthetic[start]
                        || wave_narrow
                        || active[start].1.is_title()
                        || is_required_no_tex_write)
                    && ((!owed_buf_for_typed
                        && !wave_writes_tex
                        && prior_acc.prior_has_no_typed_or_buf_tex_reads(
                            &active,
                            start,
                            has_buf_2d_tex,
                        ))
                        || prior_acc.synthetic_raw_waw_safe_despite_wave_tex(
                            &active,
                            start,
                            &active[start..end],
                            has_buf_2d_tex,
                            view_spans,
                        ))
                {
                    narrow = true;
                    narrowed_via_raw_waw = true;
                } else if defer_synth != 0
                    && is_synthetic[start]
                    && owed_tex_write
                    && !owed_tex_crossed_title
                    && !wave_writes_tex
                    && !(per_tex_track
                        && !owed_tex_unknown
                        && !per_tex_next_wave_disjoint(
                            &owed_tex_roots,
                            owed_typed_write,
                            &active[start..end],
                            allow_heap_placed,
                            false,
                            has_buf_2d_tex,
                        ))
                {
                    if !wave_tex
                        || prior_acc.synthetic_raw_waw_safe_despite_wave_tex(
                            &active,
                            start,
                            &active[start..end],
                            has_buf_2d_tex,
                            view_spans,
                        )
                        || (defer_synth >= 2
                            && active[start..end].iter().all(|(d, _)| {
                                !d.heap_access.reads_typed_buffers
                                    && !d.heap_access.unbounded_texture_writes()
                                    && !d.heap_access.unbounded_textures
                            }))
                    {
                        narrow = true;
                        narrowed_via_raw_waw = wave_tex;
                    }
                }
                let next_unresolved_tex_write = dispatch_non_shader_tex_write[start..end]
                    .iter()
                    .any(|&wt| wt == NonShaderTexWrite::Unresolved);
                if !narrow && per_tex_track && owed_tex_write {
                    if owed_tex_unknown || next_unresolved_tex_write {
                        if why_trace {
                            BARRIER_WHY.pt_owed_unknown.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else {
                        let typed_reads_disjoint = !owed_typed_write
                            && !wave_writes_tex
                            && wave_reads_typed
                            && prior_acc.synthetic_raw_waw_safe_despite_wave_tex(
                                &active,
                                start,
                                &active[start..end],
                                has_buf_2d_tex,
                                view_spans,
                            );
                        if per_tex_next_wave_disjoint_inner(
                            &owed_tex_roots,
                            owed_typed_write,
                            &active[start..end],
                            Some(&dispatch_non_shader_tex_write[start..end]),
                            allow_heap_placed,
                            why_trace,
                            has_buf_2d_tex,
                            typed_reads_disjoint,
                        ) {
                            // Disjoint root MTLTextures: Buffers-only; keep owed_tex_roots until a full barrier.
                            narrow = true;
                            if why_trace {
                                BARRIER_WHY.pt_narrowed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            if why_trace && start > 0 && eligible_kind {
                record_barrier_why_and_maybe_log(
                    narrow,
                    narrowed_via_raw_waw,
                    owed_tex_write,
                    owed_tex_from_shader,
                    &active[since_full_start..start],
                    &active[start..end],
                    has_buf_2d_tex,
                );
            }
            if narrow {
                buffer_only_synthetic[start] = true;
                planned_scope[start] = PlannedScope::Buffers;
                owed_buf_write = false;
                if !is_synthetic[start] && owed_tex_write {
                    owed_tex_crossed_title = true;
                }
            } else if start > 0 {
                if !is_aliasing
                    && !owed_buf_write
                    && !wave_writes_buf
                    && (owed_tex_write || wave_writes_tex || (owed_buf_for_typed && wave_reads_typed))
                {
                    // No owed or incoming buffer writes: Textures-only suffices (zero buffer RAW/WAW/WAR;
                    // still invalidates AGX Texture L1 for `owed_buf_for_typed && wave_reads_typed`).
                    planned_scope[start] = PlannedScope::Textures;
                } else {
                    planned_scope[start] = PlannedScope::Full;
                    owed_buf_write = false;
                }
                // Textures or Full barrier clears any owed texture/typed write debt and Texture L1
                // debt from earlier raw-buffer writes.
                owed_buf_for_typed = false;
                owed_tex_write = false;
                owed_tex_from_shader = false;
                owed_tex_crossed_title = false;
                owed_tex_roots.clear();
                owed_tex_unknown = false;
                owed_typed_write = false;
                since_full_start = start;
                prior_acc.reset(start);
            }
            owed_buf_write |= wave_writes_buf;
            owed_buf_for_typed |= wave_writes_buf;
            owed_tex_write |= wave_writes_tex;
            owed_tex_from_shader |= wave_shader_tex;
            if per_tex_track {
                // Track resolved non-shader texture writes (known standalone MTLTextures /
                // TypeTextureBuffers in bounded write ranges) alongside DXIL `writes_textures`,
                // while failing closed (`owed_tex_unknown = true`) on any unresolved guest/unknown
                // write slot (v760n).
                accumulate_owed_tex_roots(
                    &active[start..end],
                    Some(&dispatch_non_shader_tex_write[start..end]),
                    &mut owed_tex_roots,
                    &mut owed_tex_unknown,
                    &mut owed_typed_write,
                    allow_heap_placed,
                    why_trace,
                );
            }
            start = end;
        }
    }
    let resource_barriers = resolve_resource_barriers_with_cache(
        &active,
        &mut buffer_only_synthetic,
        &mut planned_scope,
        buffer_barriers,
        why_trace,
        has_buf_2d_tex,
        Some(dispatch_non_shader_tex_write.as_slice()),
        view_spans,
        prior_acc,
        tex_read_cache,
    );
    PlannedPass {
        active,
        buffer_only_synthetic,
        planned_scope,
        resource_barriers,
        title_dep_planned: enabled,
    }
}

/// Whether `d` may write buffer memory (raw buffer UAV, typed buffer UAV, buffer-backed texture
/// UAV, untracked/unbounded buffer UAV, or unresolved/incomplete write range). Fail-closed `true`.
fn dispatch_has_buf_writes(d: &Dispatch<'_, Metal>, unknown: bool) -> bool {
    let access = d.heap_access;
    if access.unbounded_buffer_writes()
        || access.untracked_writes
        || !access.ranges_complete
        || unknown
    {
        return true;
    }
    let has_range_write = access.ranges.iter().any(|r| r.writes);
    let has_root_write = d
        .root_heap_views
        .as_deref()
        .is_some_and(|roots| roots.iter().any(|&(_, w)| w));
    if !has_range_write && !has_root_write {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    let mut writes_buf = false;
    let ok = for_each_access_slot(d, true, false, |index| {
        if index >= heap.count {
            writes_buf = true;
            return false;
        }
        let Some([gpu, texture, _]) = heap.effective_argument_words(index) else {
            writes_buf = true;
            return false;
        };
        if texture == 0 || gpu != 0 {
            writes_buf = true;
            return false;
        }
        if matches!(
            root_texture_identity(heap, index),
            SlotTexId::KnownRoot(_) | SlotTexId::HeapPlaced(_)
        ) {
            true
        } else {
            writes_buf = true;
            false
        }
    });
    !ok || writes_buf
}

fn resource_barriers_enabled() -> bool {
    super::compute_barriers::resource_barriers_enabled()
}

/// Per-slot texture identity for `BAREMETAL_COMPUTE_PER_TEX_TRACK` (root MTLTexture ptr, never view gpu id).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotTexId {
    NotATexture,
    /// Typed buffer descriptor (`texture != 0 && gpu != 0`): aliases buffers/typed-reads (#211), never standalone MTLTextures.
    TypedBuffer,
    KnownRoot(usize),
    /// Non-buffer `MTLHeap`-placed texture root ptr: disjoint across distinct placed roots when
    /// no aliasing barrier occurred in the pass, while still excluded from `memoryBarrierWithResources`.
    HeapPlaced(usize),
    UnknownFailClosed,
}

/// True when `res` is an `MTLHeap`-placed resource or a buffer-backed `MTLTexture`
/// (`TypeTextureBuffer` / linear 2D texture over `MTLBuffer`) that can alias another `MTLResource`
/// in physical GPU memory and therefore requires `MTL4VisibilityOptionsResourceAlias` on Metal 4.
fn resource_needs_alias(res: &Res) -> bool {
    use objc2_foundation::NSObjectProtocol;
    if MTLResource::heap(&**res).is_some() {
        return true;
    }
    if res.respondsToSelector(objc2::sel!(textureType)) {
        // SAFETY: responds to `textureType`, so `res` is an `MTLTexture`.
        let tex: Retained<ProtocolObject<dyn MTLTexture>> =
            unsafe { Retained::cast_unchecked(res.clone()) };
        if let Some(buf) = tex.buffer()
            && MTLResource::heap(&*buf).is_some()
        {
            return true;
        }
        let mut root = tex;
        while let Some(p) = root.parentTexture() {
            root = p;
        }
        if MTLResource::heap(&*root).is_some()
            || root.buffer().is_some_and(|b| MTLResource::heap(&*b).is_some())
        {
            return true;
        }
    }
    false
}

/// True when a Metal 4 intra-encoder compute barrier needs `MTL4VisibilityOptionsResourceAlias`
/// (aliased `MTLHeap` allocation, buffer-backed / `TypeTextureBuffer` view, `va_aliases`, or
/// unresolved non-`Buffers` scope). Returns `false` strictly when every resolved resource is a
/// standalone non-heap-placed, non-buffer-backed `MTLTexture` or `MTLBuffer` (where Metal 4
/// `MTL4VisibilityOptionsDevice` flushes both Buffer L1 and Texture L1 without ResourceAlias).
pub(super) fn mtl4_barrier_needs_resource_alias(
    scope: PlannedScope,
    resources: Option<&[Res]>,
    va_aliases: bool,
) -> bool {
    if va_aliases {
        return true;
    }
    match (scope, resources) {
        (PlannedScope::None, _) => false,
        (PlannedScope::Buffers, None) => false,
        (_, None) => true,
        (_, Some(list)) => list.iter().any(resource_needs_alias),
    }
}

fn classify_texture_res(res: &Res) -> SlotTexId {
    match classify_texture_res_retained(res) {
        (id, _) => id,
    }
}

fn classify_texture_res_retained(res: &Res) -> (SlotTexId, Option<Res>) {
    use objc2_foundation::NSObjectProtocol;
    if !res.respondsToSelector(objc2::sel!(textureType)) {
        return (SlotTexId::UnknownFailClosed, None);
    }
    // SAFETY: answers `textureType`, so it is an MTLTexture.
    let tex: Retained<ProtocolObject<dyn MTLTexture>> =
        unsafe { Retained::cast_unchecked(res.clone()) };
    if tex.buffer().is_some() {
        return (SlotTexId::UnknownFailClosed, None);
    }
    // DenseAlloc.res / heap.refs.0 already store the root for child views; still walk.
    let mut root = tex;
    while let Some(p) = root.parentTexture() {
        root = p;
    }
    let root_res: Res = ProtocolObject::from_ref(&*root).retain();
    let ptr = Retained::as_ptr(&root) as usize;
    if MTLResource::heap(&*root_res).is_some() {
        return (SlotTexId::HeapPlaced(ptr), None);
    }
    (SlotTexId::KnownRoot(ptr), Some(root_res))
}

/// Root `MTLTexture` identity for a descriptor-heap slot. Never keys on view `gpuResourceID`.
fn root_texture_identity(heap: &Heap, index: usize) -> SlotTexId {
    root_texture_identity_retained(heap, index).0
}

fn root_texture_identity_retained(heap: &Heap, index: usize) -> (SlotTexId, Option<Res>) {
    let (id, res, _) = root_texture_identity_retained_alive(heap, index);
    (id, res)
}

fn root_texture_identity_retained_alive(
    heap: &Heap,
    index: usize,
) -> (SlotTexId, Option<Res>, Option<crate::metal::Alive>) {
    if index >= heap.count {
        return (SlotTexId::UnknownFailClosed, None, None);
    }
    // Active guest slots in `HeapState` are strictly raw/constant V# buffer descriptors
    // (`texture == 0` in `guest.rs`), never textures or typed buffers.
    if heap.guest.is_active_slot(index) {
        return (SlotTexId::NotATexture, None, None);
    }
    let Some([gpu, texture, _]) = heap.effective_argument_words(index) else {
        return (SlotTexId::UnknownFailClosed, None, None);
    };
    if texture == 0 {
        return (SlotTexId::NotATexture, None, None);
    }
    // Typed buffers alias raw buffers / typed reads via texture L1 (#211).
    if gpu != 0 {
        return (SlotTexId::TypedBuffer, None, None);
    }
    if let Some(dense) = &heap.dense {
        let dense = dense.borrow();
        let Some((id, alloc, _)) = dense.get(index) else {
            return (SlotTexId::UnknownFailClosed, None, None);
        };
        if !alloc.is_texture {
            return (SlotTexId::UnknownFailClosed, None, None);
        }
        // Heap-placed textures: track root identity for disjointness when no aliasing barrier
        // occurred in the pass, while keeping `Option<Res> == None` for `memoryBarrierWithResources`.
        if MTLResource::heap(&*alloc.res).is_some() {
            return (SlotTexId::HeapPlaced(id), None, None);
        }
        // gfx.rs stores root parent in DenseAlloc.res; id is that root MTLTexture ptr.
        return (
            SlotTexId::KnownRoot(id),
            Some(alloc.res.clone()),
            Some(alloc.alive.clone()),
        );
    }
    let refs = heap.refs.borrow();
    let Some(r) = refs.get(&index) else {
        return (SlotTexId::UnknownFailClosed, None, None);
    };
    let (id, res) = classify_texture_res_retained(&r.0);
    let alive = matches!(id, SlotTexId::KnownRoot(_)).then(|| r.2.clone());
    (id, res, alive)
}

/// Bound child-view MTLTexture for a heap slot, when Dense/refs stores a view alongside the root.
fn bound_child_texture_view(heap: &Heap, index: usize) -> Option<Res> {
    if let Some(dense) = &heap.dense {
        let dense = dense.borrow();
        let (_, _, view) = dense.get(index)?;
        let view = view?;
        if view.parentTexture().is_some() {
            return Some(ProtocolObject::from_ref(&**view).retain());
        }
        return None;
    }
    let refs = heap.refs.borrow();
    let r = refs.get(&index)?;
    let view = r.1.as_ref()?;
    if view.parentTexture().is_some() {
        Some(ProtocolObject::from_ref(&**view).retain())
    } else {
        None
    }
}

fn push_unique_usize(out: &mut Vec<usize>, ptr: usize) {
    if !out.contains(&ptr) {
        out.push(ptr);
    }
}

/// Record owed texture roots after a wave that wrote textures (fail closed on unprovable slots).
fn accumulate_owed_tex_roots(
    wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    non_shader_tex_writes: Option<&[NonShaderTexWrite]>,
    owed_tex_roots: &mut Vec<usize>,
    owed_tex_unknown: &mut bool,
    owed_typed_write: &mut bool,
    allow_heap_placed: bool,
    why_trace: bool,
) {
    use std::sync::atomic::Ordering::Relaxed;
    for (idx, &(d, _)) in wave.iter().enumerate() {
        let non_shader = non_shader_tex_writes
            .and_then(|s| s.get(idx).copied())
            .unwrap_or(NonShaderTexWrite::None);
        if non_shader == NonShaderTexWrite::Unresolved {
            *owed_tex_unknown = true;
            if why_trace {
                BARRIER_WHY.pt_owed_slot_unk.fetch_add(1, Relaxed);
            }
            continue;
        }
        let resolved_non_shader = non_shader == NonShaderTexWrite::Resolved;
        if !(d.heap_access.writes_textures
            || d.heap_access.unbounded_texture_writes()
            || resolved_non_shader)
        {
            continue;
        }
        // `untracked_resources` is strictly buffer-only (root `View::Srv`/`View::Uav` +
        // `lock_words` in `host.rs`), so it never introduces unknown texture writes.
        // Note: `all_stages != 0` only means unbounded *reads* (`host.rs:855-866` still pushes
        // every bounded write range whenever `!all_writes && ranges_complete`).
        if d.heap_access.unbounded_texture_writes() || !d.heap_access.ranges_complete {
            *owed_tex_unknown = true;
            if why_trace {
                BARRIER_WHY.pt_owed_flag.fetch_add(1, Relaxed);
            }
            continue;
        }
        let Some(heap) = d.heaps.resource else {
            continue;
        };
        let mode = if resolved_non_shader {
            PoolPairMode::RootsOrFail
        } else {
            PoolPairMode::Skip
        };
        let ok = for_each_access_slot_inner(d, true, false, mode, |index| {
            match root_texture_identity(heap, index) {
                SlotTexId::NotATexture => true,
                SlotTexId::TypedBuffer => {
                    *owed_typed_write = true;
                    true
                }
                SlotTexId::KnownRoot(ptr) => {
                    push_unique_usize(owed_tex_roots, ptr);
                    true
                }
                SlotTexId::HeapPlaced(ptr) if allow_heap_placed => {
                    push_unique_usize(owed_tex_roots, ptr);
                    true
                }
                SlotTexId::HeapPlaced(_) | SlotTexId::UnknownFailClosed => {
                    *owed_tex_unknown = true;
                    if why_trace {
                        BARRIER_WHY.pt_owed_slot_unk.fetch_add(1, Relaxed);
                    }
                    true
                }
            }
        });
        if !ok {
            *owed_tex_unknown = true;
            if why_trace {
                BARRIER_WHY.pt_owed_slot_unk.fetch_add(1, Relaxed);
            }
        }
    }
}

/// Next wave is 100% disjoint from owed root textures (fail closed on typed/unknown/alias).
fn per_tex_next_wave_disjoint(
    owed_tex_roots: &[usize],
    owed_typed_write: bool,
    next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    allow_heap_placed: bool,
    why_trace: bool,
    has_buf_2d_tex: bool,
) -> bool {
    per_tex_next_wave_disjoint_inner(
        owed_tex_roots,
        owed_typed_write,
        next_wave,
        None,
        allow_heap_placed,
        why_trace,
        has_buf_2d_tex,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn per_tex_next_wave_disjoint_inner(
    owed_tex_roots: &[usize],
    owed_typed_write: bool,
    next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    next_non_shader_tex_writes: Option<&[NonShaderTexWrite]>,
    allow_heap_placed: bool,
    why_trace: bool,
    has_buf_2d_tex: bool,
    allow_safe_typed_reads: bool,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if owed_tex_roots.is_empty() {
        if !owed_typed_write {
            // Writer waves had complete bounded write ranges with zero textures and zero typed buffers.
            return next_wave.iter().all(|&(d, _)| {
                (!d.heap_access.reads_typed_buffers || allow_safe_typed_reads)
                    && !d.heap_access.unbounded_texture_writes()
            });
        }
        // Only typed buffers were written (zero standalone MTLTextures): under `image_only_narrow`,
        // an image-only Wave B (`!reads_typed_buffers` + safe root views) never reads typed/buffer-backed
        // textures, even with bindless image SRV tables (`all_stages != 0`).
        if image_only_narrow_enabled()
            && next_wave.iter().all(|&(d, _)| {
                dispatch_is_image_only_narrow(d) && image_only_root_views_safe(d, has_buf_2d_tex)
            })
        {
            return true;
        }
    }
    for (idx, &(d, _)) in next_wave.iter().enumerate() {
        let non_shader = next_non_shader_tex_writes
            .and_then(|s| s.get(idx).copied())
            .unwrap_or(NonShaderTexWrite::None);
        if non_shader == NonShaderTexWrite::Unresolved {
            if why_trace {
                BARRIER_WHY.pt_next_slot_unk.fetch_add(1, Relaxed);
            }
            return false;
        }
        let resolved_non_shader = non_shader == NonShaderTexWrite::Resolved;
        let bindless_tex = d.heap_access.unbounded_textures;
        if (d.heap_access.reads_typed_buffers && !allow_safe_typed_reads)
            || d.heap_access.unbounded_texture_writes()
            || !d.heap_access.ranges_complete
            || bindless_tex
        {
            if why_trace {
                BARRIER_WHY.pt_next_flag.fetch_add(1, Relaxed);
            }
            return false;
        }
        let Some(heap) = d.heaps.resource else {
            continue;
        };
        let mut conflict = false;
        let mut slot_unk = false;
        // Read slots: either `!reads_typed_buffers` or caller already proved `typed_reads_disjoint`
        // against all prior buffer writes (`!owed_typed_write`), so `TypedBuffer` read slots cannot
        // conflict with standalone `owed_tex_roots`.
        let read_ok = for_each_tex_slot(d, false, true, |index| {
            match root_texture_identity(heap, index) {
                SlotTexId::NotATexture | SlotTexId::TypedBuffer => true,
                SlotTexId::KnownRoot(ptr) if owed_tex_roots.contains(&ptr) => {
                    conflict = true;
                    false
                }
                SlotTexId::KnownRoot(_) => true,
                SlotTexId::HeapPlaced(ptr) if allow_heap_placed => {
                    if owed_tex_roots.contains(&ptr) {
                        conflict = true;
                        false
                    } else {
                        true
                    }
                }
                SlotTexId::HeapPlaced(_) | SlotTexId::UnknownFailClosed => {
                    slot_unk = true;
                    false
                }
            }
        });
        let write_ok = if !read_ok
            || slot_unk
            || conflict
            || !(d.heap_access.writes_textures || resolved_non_shader)
        {
            true
        } else {
            let mode = if resolved_non_shader {
                PoolPairMode::RootsOrFail
            } else {
                PoolPairMode::Skip
            };
            for_each_access_slot_inner(d, true, false, mode, |index| {
                match root_texture_identity(heap, index) {
                    SlotTexId::NotATexture => true,
                    SlotTexId::TypedBuffer => {
                        // Fail closed if next wave may write a typed buffer UAV.
                        slot_unk = true;
                        false
                    }
                    SlotTexId::KnownRoot(ptr) if owed_tex_roots.contains(&ptr) => {
                        conflict = true;
                        false
                    }
                    SlotTexId::KnownRoot(_) => true,
                    SlotTexId::HeapPlaced(ptr) if allow_heap_placed => {
                        if owed_tex_roots.contains(&ptr) {
                            conflict = true;
                            false
                        } else {
                            true
                        }
                    }
                    SlotTexId::HeapPlaced(_) | SlotTexId::UnknownFailClosed => {
                        slot_unk = true;
                        false
                    }
                }
            })
        };
        if !read_ok || !write_ok || slot_unk {
            if why_trace {
                BARRIER_WHY.pt_next_slot_unk.fetch_add(1, Relaxed);
            }
            return false;
        }
        if conflict {
            if why_trace {
                BARRIER_WHY.pt_next_conflict.fetch_add(1, Relaxed);
            }
            return false;
        }
    }
    true
}

/// Raw `MTLBuffer` for a heap slot, or `Skip` for typed/texture views (not resource-barrier targets).
enum HeapSlotBuf {
    Raw(Res),
    Skip,
}

fn heap_slot_buffer(heap: &Heap, index: usize) -> Option<HeapSlotBuf> {
    if index >= heap.count {
        return None;
    }
    // Guest-descriptor slots are translated on the GPU without updating CPU `dense`/`refs`
    // or `argument_words` before encode; fail closed instead of barriering a stale resource.
    if heap.guest.is_active_slot(index) {
        return None;
    }
    let [gpu, texture, _] = heap.effective_argument_words(index)?;
    let texture = if texture != 0 {
        texture
    } else {
        heap.argument_words(index)[1]
    };
    // Texture/typed slot or null/unbound descriptor `[0, 0, 0]` (`clear_entry` removes `dense`
    // entry, and no live `MTLBuffer` ever has `gpuAddress() == 0`): not a buffer target.
    if texture != 0 || gpu == 0 {
        return Some(HeapSlotBuf::Skip);
    }
    if let Some(dense) = &heap.dense {
        let dense = dense.borrow();
        let (_, alloc, view) = dense.get(index)?;
        if alloc.is_texture || view.is_some() {
            return Some(HeapSlotBuf::Skip);
        }
        return Some(HeapSlotBuf::Raw(alloc.res.clone()));
    }
    let refs = heap.refs.borrow();
    let r = refs.get(&index)?;
    if r.1.is_some() {
        return Some(HeapSlotBuf::Skip);
    }
    Some(HeapSlotBuf::Raw(r.0.clone()))
}

fn push_unique_res(out: &mut Vec<Res>, res: Res) -> bool {
    let ptr = Retained::as_ptr(&res) as *const _ as usize;
    if out
        .iter()
        .any(|r| Retained::as_ptr(r) as *const _ as usize == ptr)
    {
        return true;
    }
    if out.len() >= RESOURCE_BARRIER_MAX {
        return false;
    }
    out.push(res);
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolPairMode {
    /// Narrow via `root_heap_views`; fail closed (`false`) if `root_heap_views` is `None`.
    RootsOrFail,
    /// Texture-only walker: skip `pool_pairs` ranges (`host.rs` `write_pairs` writes raw buffers only).
    Skip,
    /// Resource-barrier buffer collector: narrow via `root_heap_views` when present, else expand
    /// `range.start..range.end.min(heap.count)` (deduplicated & capped by `RESOURCE_BARRIER_MAX`).
    RootsOrExpand,
}

fn for_each_access_slot(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    reads_only: bool,
    visit: impl FnMut(usize) -> bool,
) -> bool {
    for_each_access_slot_inner(d, writes_only, reads_only, PoolPairMode::RootsOrFail, visit)
}

fn for_each_tex_slot(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    reads_only: bool,
    visit: impl FnMut(usize) -> bool,
) -> bool {
    for_each_access_slot_inner(d, writes_only, reads_only, PoolPairMode::Skip, visit)
}

fn for_each_buf_slot(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    reads_only: bool,
    visit: impl FnMut(usize) -> bool,
) -> bool {
    for_each_access_slot_inner(
        d,
        writes_only,
        reads_only,
        PoolPairMode::RootsOrExpand,
        visit,
    )
}

fn for_each_access_slot_inner(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    reads_only: bool,
    pool_pairs: PoolPairMode,
    mut visit: impl FnMut(usize) -> bool,
) -> bool {
    let access = d.heap_access;
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    for range in access.ranges {
        if writes_only && !range.writes {
            continue;
        }
        if reads_only && range.writes {
            continue;
        }
        if range.pool_pairs {
            match pool_pairs {
                PoolPairMode::Skip => continue,
                PoolPairMode::RootsOrFail => {
                    let Some(roots) = d.root_heap_views.as_deref() else {
                        return false;
                    };
                    for &(index, writes) in roots {
                        if writes_only && !writes {
                            continue;
                        }
                        if reads_only && writes {
                            continue;
                        }
                        if index < range.start || index >= range.end {
                            continue;
                        }
                        if !visit(index) {
                            return false;
                        }
                    }
                }
                PoolPairMode::RootsOrExpand => {
                    if let Some(roots) = d.root_heap_views.as_deref() {
                        for &(index, writes) in roots {
                            if writes_only && !writes {
                                continue;
                            }
                            if reads_only && writes {
                                continue;
                            }
                            if index < range.start || index >= range.end {
                                continue;
                            }
                            if !visit(index) {
                                return false;
                            }
                        }
                    } else {
                        for index in range.start..range.end.min(heap.count) {
                            if !visit(index) {
                                return false;
                            }
                        }
                    }
                }
            }
        } else {
            for index in range.start..range.end.min(heap.count) {
                if !visit(index) {
                    return false;
                }
            }
        }
    }
    if let Some(roots) = d.root_heap_views.as_deref() {
        for &(index, writes) in roots {
            if writes_only && !writes {
                continue;
            }
            if reads_only && writes {
                continue;
            }
            if access.ranges.iter().any(|r| {
                let role_ok = if writes_only {
                    r.writes
                } else if reads_only {
                    !r.writes
                } else {
                    true
                };
                let visited_in_range = !r.pool_pairs || pool_pairs != PoolPairMode::Skip;
                role_ok && index >= r.start && index < r.end && visited_in_range
            }) {
                continue;
            }
            if !visit(index) {
                return false;
            }
        }
    }
    true
}

/// GPU-VA write intervals for a dispatch. `false` = unresolved (fail closed).
/// Shares the exact fail-closed collector (`guest_descriptors` via `effective_argument_words`,
/// `all_writes`, `size == 0`, out-of-bounds ranges, buffer-backed 2D texture UAVs), without
/// failing on global guest `va_aliases` (`baremetal_gpu::native::memory::PoolTable::has_va_aliases`
/// via `host.rs`): Metal heap words already hold `pool.buf.gpuAddress() + pool_offset`
/// (`buffer_batch.rs`), so two guest VAs mapped to one physical pool page resolve to the
/// identical Metal GPU address.
#[inline]
fn collect_write_intervals(d: &Dispatch<'_, Metal>, out: &mut IntervalSet) -> bool {
    collect_write_intervals_inner(d, out, false)
}

/// Cap on pass-start hoisted indirect gate records (8192 × 40 B = 320 KiB, well inside TLAB).
pub(super) const GATE_HOIST_MAX_RECORDS: usize = 8192;

/// Strict fail-closed GPU-VA write interval collector for hoisting indirect `gates_pso` reads.
/// Read-only bindless SRVs (`unbounded_buffers` without `all_writes`) cannot write any buffer;
/// returns `false` (`prior_unknown`) on `all_writes`, `unbounded_buffer_writes`, `va_aliases`,
/// `!ranges_complete`, whole-buffer (`pool_pairs` without exact roots or `size == 0`),
/// out-of-bounds write ranges, or any unresolved descriptor slot.
fn collect_write_intervals_exact(d: &Dispatch<'_, Metal>, out: &mut IntervalSet) -> bool {
    collect_write_intervals_inner(d, out, true)
}

fn collect_write_intervals_inner(
    d: &Dispatch<'_, Metal>,
    out: &mut IntervalSet,
    strict_hoist: bool,
) -> bool {
    let access = d.heap_access;
    if access.all_writes
        || access.unbounded_buffer_writes()
        || (strict_hoist && access.va_aliases)
        || !access.ranges_complete
    {
        return false;
    }
    if access.untracked_writes {
        if d.resources.is_empty() {
            return false;
        }
        let mut pushed_any = false;
        for buf in &d.resources {
            let cached_gpu = buf.gpu.load(std::sync::atomic::Ordering::Relaxed);
            let start = if cached_gpu != 0 {
                cached_gpu
            } else {
                buf.buf.gpuAddress()
            };
            let len = buf.buf.length() as u64;
            if start != 0 && len != 0 {
                out.push(start, start.saturating_add(len), true);
                pushed_any = true;
            }
        }
        if !pushed_any {
            return false;
        }
    }
    let has_range_write = access.ranges.iter().any(|r| r.writes);
    let has_root_write = d
        .root_heap_views
        .as_deref()
        .is_some_and(|v| v.iter().any(|&(_, w)| w));
    // For pass-start indirect gate hoisting (`strict_hoist`), fail closed on any `guest_descriptors`
    // write; for intra-pass hazard narrowing, `heap.effective_argument_words(index)` below resolves
    // CPU-known guest slots and returns `None` (fail closed) on any unresolved guest slot.
    if strict_hoist && access.guest_descriptors && (has_range_write || has_root_write) {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return !(has_range_write || has_root_write);
    };
    if access.ranges.iter().any(|r| r.writes && r.end > heap.count) {
        return false;
    }
    let mut lookup = None;
    for_each_access_slot(d, true, false, |index| {
        if index >= heap.count {
            return false;
        }
        let Some([gpu, texture, metadata]) = heap.effective_argument_words(index) else {
            return false;
        };
        let texture = if gpu == 0 && texture == 0 && access.guest_descriptors {
            heap.argument_words(index)[1]
        } else {
            texture
        };
        let size = u64::from(metadata as u32);
        if gpu != 0 {
            if size == 0 {
                return false;
            }
            out.push(gpu, gpu.saturating_add(size), true);
        } else if texture != 0
            && !lookup
                .get_or_insert_with(|| HeapTexLookup::borrow(heap))
                .is_non_buffer_texture(index)
        {
            return false;
        }
        true
    })
}

/// Identifies indirect compute dispatches in `active` whose 12-byte indirect args range and
/// optional 4-byte count range have provably zero overlap with any earlier dispatch's writes in
/// this pass, so they can be batched into ONE pass-start `gates_pso` dispatch + ONE barrier.
///
/// Writes `hoisted_slot[i] = slot_index` (`0..returned_count`) for each hoisted dispatch and
/// `u32::MAX` for non-hoisted / direct dispatches. Stops hoisting immediately once `prior_unknown`
/// becomes true (fail-closed) or upon a mid-pass `BarrierBefore::Aliasing`.
pub(super) fn hoist_independent_compute_gates(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    hoisted_slot: &mut Vec<u32>,
) -> usize {
    hoisted_slot.clear();
    hoisted_slot.resize(active.len(), u32::MAX);

    let mut prior_writes = IntervalSet::default();
    let mut prior_unknown = false;
    let mut hoisted_count = 0usize;

    let mut ws = 0usize;
    while ws < active.len() && !prior_unknown && !(ws > 0 && active[ws].1 == BarrierBefore::Aliasing) {
        let mut we = ws + 1;
        while we < active.len() && !active[we].1.is_set() {
            we += 1;
        }
        prior_writes.normalize();
        for (i, &(d, _)) in active[ws..we].iter().enumerate() {
            if let Some((arg_buf, arg_at)) = d.indirect
                && hoisted_count < GATE_HOIST_MAX_RECORDS
            {
                let arg_s = arg_buf.gpu_address_at(arg_at);
                let arg_ok = arg_s != 0 && !overlaps_sorted(&prior_writes.writes, arg_s, arg_s.saturating_add(12));
                let cnt_ok = d.count.is_none_or(|(cnt_buf, cnt_at, _)| {
                    let cnt_s = cnt_buf.gpu_address_at(cnt_at);
                    cnt_s != 0 && !overlaps_sorted(&prior_writes.writes, cnt_s, cnt_s.saturating_add(4))
                });
                if arg_ok && cnt_ok {
                    hoisted_slot[ws + i] = hoisted_count as u32;
                    hoisted_count += 1;
                }
            }
        }
        prior_unknown = active[ws..we].iter().any(|&(d, _)| !collect_write_intervals_exact(d, &mut prior_writes));
        ws = we;
    }

    hoisted_count
}

/// GPU-VA buffer write spans `[gpu_start, gpu_end)` for a compute dispatch (used by HW-RT BLAS
/// unchanged-reuse tracking). Returns `false` when writes are unbounded, incomplete, aliased,
/// or unresolvable (caller must fail closed).
pub(super) fn collect_dispatch_write_spans(
    d: &Dispatch<'_, Metal>,
    out: &mut Vec<(u64, u64)>,
) -> bool {
    let access = d.heap_access;
    if !access.ranges_complete {
        return false;
    }
    let has_range_write = access.ranges.iter().any(|r| r.writes);
    let has_root_write = d
        .root_heap_views
        .as_deref()
        .is_some_and(|v| v.iter().any(|&(_, w)| w));
    if !access.all_writes && !access.untracked_writes && !has_range_write && !has_root_write {
        return true;
    }
    if access.va_aliases
        || access.unbounded_buffer_writes()
        || (access.guest_descriptors && (has_range_write || has_root_write))
    {
        return false;
    }
    if access.untracked_writes {
        if d.resources.is_empty() {
            return false;
        }
        for buf in &d.resources {
            let start = buf.buf.gpuAddress();
            let len = buf.buf.length() as u64;
            if start != 0 && len != 0 {
                out.push((start, start.saturating_add(len)));
            }
        }
    }
    let Some(heap) = d.heaps.resource else {
        return !(has_range_write || has_root_write);
    };
    for_each_access_slot(d, true, false, |index| {
        if index >= heap.count {
            return false;
        }
        let Some([gpu, _, metadata]) = heap.effective_argument_words(index) else {
            return false;
        };
        let size = u64::from(metadata as u32);
        if gpu != 0 {
            if size == 0 {
                return false;
            }
            out.push((gpu, gpu.saturating_add(size)));
        }
        true
    })
}

/// GPU-VA buffer write spans `[gpu_start, gpu_end)` for a render draw (O(1) fast path when the
/// draw writes no buffer UAVs). Returns `false` to fail closed.
pub(super) fn collect_draw_write_spans(
    d: &baremetal_backend::resources::Draw<'_, Metal>,
    out: &mut Vec<(u64, u64)>,
) -> bool {
    let access = d.heap_access;
    if !access.ranges_complete {
        return false;
    }
    let has_range_write = access.ranges.iter().any(|r| r.writes);
    if !access.all_writes && !access.untracked_writes && !has_range_write {
        return true;
    }
    if access.va_aliases || access.unbounded_buffer_writes() {
        return false;
    }
    if access.untracked_writes {
        if d.resources.is_empty() {
            return false;
        }
        for buf in &d.resources {
            let start = buf.buf.gpuAddress();
            let len = buf.buf.length() as u64;
            if start != 0 && len != 0 {
                out.push((start, start.saturating_add(len)));
            }
        }
    }
    let Some(heap) = d.heaps.resource else {
        return !has_range_write;
    };
    for range in access.ranges {
        if !range.writes {
            continue;
        }
        if range.end > heap.count {
            return false;
        }
        for index in range.start..range.end {
            let Some([gpu, _, metadata]) = heap.effective_argument_words(index) else {
                return false;
            };
            let size = u64::from(metadata as u32);
            if gpu != 0 {
                if size == 0 {
                    return false;
                }
                out.push((gpu, gpu.saturating_add(size)));
            }
        }
    }
    true
}

/// Collect Wave B typed-buffer read intervals (`texture != 0 && gpu != 0`). Returns `false` when any
/// tex-cache slot cannot be proven non-aliasing (buffer-backed `gpu == 0` textures, incomplete ranges).
fn collect_typed_read_intervals(
    d: &Dispatch<'_, Metal>,
    out: &mut IntervalSet,
    has_buf_2d_tex: bool,
) -> bool {
    let access = d.heap_access;
    // Opt-in image-only: empty typed_reads; skip unbounded/`!ranges_complete` fail-closed.
    if image_only_narrow_enabled() && dispatch_is_image_only_narrow(d) {
        return image_only_root_views_safe(d, has_buf_2d_tex);
    }
    // `unbounded_buffers` alone cannot invent #211 aliases without unbounded typed reads; still
    // scan ranges below for bounded typed/buffer-backed views. Fail closed when unbounded typed
    // or when bindless textures may sample buffer-backed 2D textures created on this device.
    let unbounded_typed = access.reads_typed_buffers && access.unbounded_typed_buffers;
    if access.unbounded_texture_writes()
        || !access.ranges_complete
        || unbounded_typed
        || (has_buf_2d_tex && access.unbounded_textures)
    {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    let mut lookup = None;
    // Visit both read and write slots (`reads_only = false`) because `dedup_stage_elems` folds
    // read+write slots into `writes = true`.
    for_each_access_slot(d, false, false, |index| {
        if index >= heap.count {
            return false;
        }
        if heap.guest.is_active_slot(index) {
            return true;
        }
        let Some([gpu, texture, metadata]) = heap.effective_argument_words(index) else {
            return false;
        };
        let texture = if texture != 0 {
            texture
        } else {
            heap.argument_words(index)[1]
        };
        if texture == 0 {
            return true;
        }
        if gpu != 0 {
            if access.reads_typed_buffers {
                let size = u64::from(metadata as u32);
                if size == 0 {
                    return false;
                }
                out.push(gpu, gpu.saturating_add(size), false);
            }
            return true;
        }
        if !has_buf_2d_tex {
            return true;
        }
        // gpu == 0: static MTLTexture SRVs are fine; buffer-backed / unknown fail closed (#211).
        lookup
            .get_or_insert_with(|| HeapTexLookup::borrow(heap))
            .is_non_buffer_texture(index)
    })
}

/// True when `d` writes no typed-buffer UAVs or buffer-backed textures (can never alias raw buffer
/// writes via AGX Texture L1 on its write ranges).
fn dispatch_writes_no_buffer_backed_textures(d: &Dispatch<'_, Metal>) -> bool {
    dispatch_writes_no_buffer_backed_textures_ext(d, false)
}

fn dispatch_writes_no_buffer_backed_textures_ext(
    d: &Dispatch<'_, Metal>,
    force_tex_write: bool,
) -> bool {
    let access = d.heap_access;
    if !(access.writes_textures || access.unbounded_texture_writes() || force_tex_write) {
        return true;
    }
    if access.unbounded_texture_writes() || !access.ranges_complete {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    for_each_tex_slot(d, true, false, |index| {
        matches!(
            root_texture_identity(heap, index),
            SlotTexId::NotATexture | SlotTexId::KnownRoot(_) | SlotTexId::HeapPlaced(_)
        )
    })
}

/// True when `d` cannot have read a typed-buffer SRV or buffer-backed texture.
#[inline]
fn dispatch_no_typed_or_buf_tex_reads(d: &Dispatch<'_, Metal>, has_buf_2d_tex: bool) -> bool {
    super::compute_barriers::shader_proven_no_texture_hazard(&d.heap_access)
        || (!d.heap_access.reads_typed_buffers
            && (!has_buf_2d_tex || !d.heap_access.unbounded_textures)
            && d.heap_access.ranges_complete
            && image_only_root_views_safe(d, has_buf_2d_tex))
}

/// Incremental `O(1)`-amortized-per-dispatch accumulator over `active[window_start..cursor]`
/// reused across Pass 2 (`since_full_start`) and Pass 3 (`unflushed_raw_buf_start`).
///
/// Each property maintains its own lazy cursor and only advances when queried, keeping
/// barrier narrowing strictly `O(W)` even when `since_full_start` spans 100-350 dispatches
/// while producing 100% bit-exact results vs. scanning `active[window_start..cursor]`.
#[derive(Default)]
struct SinceFullAcc {
    window_start: usize,
    // 1. `prior_has_no_typed_or_buf_tex_reads`
    no_typed_reads_end: usize,
    no_typed_or_buf_tex_reads: bool,
    // 2. `prev_wave.iter().any(|&(d, _)| dispatch_has_buf_writes(d, false))`
    has_buf_writes_end: usize,
    has_buf_writes: bool,
    // 3. `collect_write_intervals` + incremental per-heap typed-view overlap cache
    writes_end: usize,
    writes_ok: bool,
    writes: IntervalSet,
    /// Non-subset write intervals appended as `writes` grows.
    write_deltas: Vec<(u64, u64)>,
    /// `(heap_ptr, checked_write_deltas_len, no_overlap_so_far)` for
    /// `for_each_heap_overlapping_typed_views(heap, &writes.writes, ..., |_, _| false)`.
    heap_overlap_cache: Vec<(usize, usize, bool)>,
    // 4. `prev_typed_reads` + distinct unbounded-typed resource heaps (WAR sub-check)
    typed_reads_end: usize,
    typed_reads_ok: bool,
    typed_reads: IntervalSet,
    /// Distinct `(heap_ptr, active_index)` of prior dispatches with
    /// `reads_typed_buffers && unbounded_typed_buffers && heaps.resource.is_some()`.
    unbounded_typed_heaps: Vec<(usize, usize)>,
    // Reusable scratch (zero fresh per-barrier allocations after warmup)
    tmp_intervals: IntervalSet,
    next_writes: IntervalSet,
    next_typed_reads: IntervalSet,
    merge_scratch: Vec<(u64, u64)>,
}

impl SinceFullAcc {
    #[inline]
    fn reset(&mut self, start: usize) {
        self.window_start = start;
        self.no_typed_reads_end = start;
        self.no_typed_or_buf_tex_reads = true;
        self.has_buf_writes_end = start;
        self.has_buf_writes = false;
        self.writes_end = start;
        self.writes_ok = true;
        self.writes.clear();
        self.write_deltas.clear();
        self.heap_overlap_cache.clear();
        self.typed_reads_end = start;
        self.typed_reads_ok = true;
        self.typed_reads.clear();
        self.unbounded_typed_heaps.clear();
        self.tmp_intervals.clear();
        self.next_writes.clear();
        self.next_typed_reads.clear();
        self.merge_scratch.clear();
    }

    #[inline]
    fn prior_has_no_typed_or_buf_tex_reads(
        &mut self,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        end: usize,
        has_buf_2d_tex: bool,
    ) -> bool {
        debug_assert!(end >= self.window_start && end >= self.no_typed_reads_end);
        if !self.no_typed_or_buf_tex_reads {
            self.no_typed_reads_end = end;
            return false;
        }
        if self.no_typed_reads_end < end {
            for &(d, _) in &active[self.no_typed_reads_end..end] {
                if !dispatch_no_typed_or_buf_tex_reads(d, has_buf_2d_tex) {
                    self.no_typed_or_buf_tex_reads = false;
                    break;
                }
            }
            self.no_typed_reads_end = end;
        }
        self.no_typed_or_buf_tex_reads
    }

    #[inline]
    fn prior_has_buf_writes(
        &mut self,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        end: usize,
    ) -> bool {
        debug_assert!(end >= self.window_start && end >= self.has_buf_writes_end);
        if self.has_buf_writes {
            self.has_buf_writes_end = end;
            return true;
        }
        if self.has_buf_writes_end < end {
            for &(d, _) in &active[self.has_buf_writes_end..end] {
                if dispatch_has_buf_writes(d, false) {
                    self.has_buf_writes = true;
                    break;
                }
            }
            self.has_buf_writes_end = end;
        }
        self.has_buf_writes
    }

    fn ensure_writes(
        &mut self,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        end: usize,
    ) -> bool {
        debug_assert!(end >= self.window_start && end >= self.writes_end);
        if !self.writes_ok {
            self.writes_end = end;
            return false;
        }
        if self.writes_end < end {
            self.tmp_intervals.clear();
            for &(d, _) in &active[self.writes_end..end] {
                if !collect_write_intervals(d, &mut self.tmp_intervals) {
                    self.writes_ok = false;
                    self.writes_end = end;
                    return false;
                }
            }
            self.tmp_intervals.normalize();
            if !self.tmp_intervals.writes.is_empty() {
                let mut any_new = false;
                for &(s, e) in &self.tmp_intervals.writes {
                    if !is_subset_sorted(&self.writes.writes, &[(s, e)]) {
                        self.write_deltas.push((s, e));
                        any_new = true;
                    }
                }
                if any_new {
                    self.writes
                        .extend_from_set(&self.tmp_intervals, &mut self.merge_scratch);
                }
            }
            self.writes_end = end;
        }
        true
    }

    fn writes_no_overlapping_typed_views_on_heap(
        &mut self,
        heap: &Heap,
        view_spans: &mut ViewSpanCache,
    ) -> bool {
        if self.writes.writes.is_empty() {
            return true;
        }
        let heap_ptr = std::ptr::from_ref(heap) as usize;
        let total_deltas = self.write_deltas.len();
        if let Some(entry) = self
            .heap_overlap_cache
            .iter_mut()
            .find(|(p, _, _)| *p == heap_ptr)
        {
            if !entry.2 {
                return false;
            }
            if entry.1 == total_deltas {
                return true;
            }
            let ok = if entry.1 == 0 {
                for_each_heap_overlapping_typed_views(
                    heap,
                    &self.writes.writes,
                    view_spans,
                    |_, _| false,
                )
            } else {
                self.merge_scratch.clear();
                self.merge_scratch
                    .extend_from_slice(&self.write_deltas[entry.1..total_deltas]);
                coalesce_sorted(&mut self.merge_scratch);
                for_each_heap_overlapping_typed_views(
                    heap,
                    &self.merge_scratch,
                    view_spans,
                    |_, _| false,
                )
            };
            entry.1 = total_deltas;
            entry.2 = ok;
            ok
        } else {
            let ok = for_each_heap_overlapping_typed_views(
                heap,
                &self.writes.writes,
                view_spans,
                |_, _| false,
            );
            self.heap_overlap_cache.push((heap_ptr, total_deltas, ok));
            ok
        }
    }

    fn ensure_typed_reads(
        &mut self,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        end: usize,
        has_buf_2d_tex: bool,
    ) -> bool {
        debug_assert!(end >= self.window_start && end >= self.typed_reads_end);
        if !self.typed_reads_ok {
            self.typed_reads_end = end;
            return false;
        }
        if self.typed_reads_end < end {
            self.tmp_intervals.clear();
            for (offset, &(d, _)) in active[self.typed_reads_end..end].iter().enumerate() {
                if d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers {
                    if let Some(heap) = d.heaps.resource {
                        let heap_ptr = std::ptr::from_ref(heap) as usize;
                        if !self
                            .unbounded_typed_heaps
                            .iter()
                            .any(|&(p, _)| p == heap_ptr)
                        {
                            self.unbounded_typed_heaps
                                .push((heap_ptr, self.typed_reads_end + offset));
                        }
                    }
                } else if !collect_typed_read_intervals(d, &mut self.tmp_intervals, has_buf_2d_tex)
                {
                    self.typed_reads_ok = false;
                    self.typed_reads_end = end;
                    return false;
                }
            }
            self.tmp_intervals.normalize();
            self.typed_reads
                .extend_from_set(&self.tmp_intervals, &mut self.merge_scratch);
            self.typed_reads_end = end;
        }
        true
    }

    fn synthetic_raw_waw_safe_despite_wave_tex(
        &mut self,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        prior_end: usize,
        next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
        has_buf_2d_tex: bool,
        view_spans: &mut ViewSpanCache,
    ) -> bool {
        // Opt-in image-only Wave B → empty typed_reads; skip prev `unbounded_buffers` fail-closed.
        if image_only_narrow_enabled()
            && next_wave.iter().all(|&(d, _)| {
                dispatch_is_image_only_narrow(d) && image_only_root_views_safe(d, has_buf_2d_tex)
            })
        {
            return true;
        }
        let has_unbounded_typed = next_wave.iter().any(|&(d, _)| {
            d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers
        });
        if has_unbounded_typed {
            if has_buf_2d_tex {
                return false;
            }
            if !next_wave
                .iter()
                .all(|&(d, _)| dispatch_writes_no_buffer_backed_textures(d))
            {
                return false;
            }
            // Buffer WAR through AGX Texture L1 (#211): if `next_wave` writes buffers and prior
            // waves may have read typed buffers, verify `next_wave`'s buffer writes are disjoint
            // from every prior typed-buffer SRV read before dropping `MTLBarrierScope::Textures`.
            if next_wave
                .iter()
                .any(|&(d, _)| dispatch_has_buf_writes(d, false))
                && !self.prior_has_no_typed_or_buf_tex_reads(active, prior_end, has_buf_2d_tex)
            {
                self.next_writes.clear();
                for &(d, _) in next_wave {
                    if !collect_write_intervals(d, &mut self.next_writes) {
                        return false;
                    }
                }
                self.next_writes.normalize();
                if !self.ensure_typed_reads(active, prior_end, has_buf_2d_tex) {
                    return false;
                }
                for &(_, idx) in &self.unbounded_typed_heaps {
                    if let Some(heap) = active[idx].0.heaps.resource
                        && !for_each_heap_overlapping_typed_views(
                            heap,
                            &self.next_writes.writes,
                            view_spans,
                            |_, _| false,
                        )
                    {
                        return false;
                    }
                }
                if self.next_writes.conflicts_with(&self.typed_reads) {
                    return false;
                }
            }
            if !self.ensure_writes(active, prior_end) {
                return false;
            }
            self.next_typed_reads.clear();
            for &(d, _) in next_wave {
                if d.heap_access.unbounded_texture_writes() {
                    return false;
                }
                if d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers {
                    if let Some(heap) = d.heaps.resource
                        && !self.writes_no_overlapping_typed_views_on_heap(heap, view_spans)
                    {
                        return false;
                    }
                } else if !collect_typed_read_intervals(
                    d,
                    &mut self.next_typed_reads,
                    has_buf_2d_tex,
                ) {
                    return false;
                }
            }
            self.next_typed_reads.normalize();
            return !self.writes.conflicts_with(&self.next_typed_reads);
        }
        self.next_typed_reads.clear();
        for &(d, _) in next_wave {
            if !collect_typed_read_intervals(d, &mut self.next_typed_reads, has_buf_2d_tex) {
                return false;
            }
        }
        self.next_typed_reads.normalize();
        let next_writes_no_buf_tex = next_wave
            .iter()
            .all(|&(d, _)| dispatch_writes_no_buffer_backed_textures(d));
        if !next_writes_no_buf_tex
            && (!self.prior_has_no_typed_or_buf_tex_reads(active, prior_end, has_buf_2d_tex)
                || self.prior_has_buf_writes(active, prior_end))
        {
            return false;
        }
        if self.next_typed_reads.all.is_empty() && next_writes_no_buf_tex {
            return true;
        }
        if !self.ensure_writes(active, prior_end) {
            return false;
        }
        !self.writes.conflicts_with(&self.next_typed_reads)
    }
}

/// Reference slice-scanning version kept under `#[cfg(test)]` as bit-exact oracle for `SinceFullAcc`.
#[cfg(test)]
fn prior_has_no_typed_or_buf_tex_reads(
    prev_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    has_buf_2d_tex: bool,
) -> bool {
    prev_wave
        .iter()
        .all(|&(d, _)| dispatch_no_typed_or_buf_tex_reads(d, has_buf_2d_tex))
}

/// Synthetic raw-buffer hazard may drop Textures when Wave B's typed SRVs do not alias Wave A's writes.
#[cfg(test)]
fn synthetic_raw_waw_safe_despite_wave_tex(
    prev_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    has_buf_2d_tex: bool,
) -> bool {
    let mut cache = ViewSpanCache::default();
    synthetic_raw_waw_safe_despite_wave_tex_with_cache(prev_wave, next_wave, has_buf_2d_tex, &mut cache)
}

#[cfg(test)]
fn synthetic_raw_waw_safe_despite_wave_tex_with_cache(
    prev_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    next_wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    has_buf_2d_tex: bool,
    view_spans: &mut ViewSpanCache,
) -> bool {
    // Opt-in image-only Wave B → empty typed_reads; skip prev `unbounded_buffers` fail-closed.
    if image_only_narrow_enabled()
        && next_wave.iter().all(|&(d, _)| {
            dispatch_is_image_only_narrow(d) && image_only_root_views_safe(d, has_buf_2d_tex)
        })
    {
        return true;
    }
    let has_unbounded_typed = next_wave.iter().any(|&(d, _)| {
        d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers
    });
    if has_unbounded_typed {
        if has_buf_2d_tex {
            return false;
        }
        if !next_wave
            .iter()
            .all(|&(d, _)| dispatch_writes_no_buffer_backed_textures(d))
        {
            return false;
        }
        // Buffer WAR through AGX Texture L1 (#211): if `next_wave` writes buffers and `prev_wave`
        // may have read typed buffers, verify `next_wave`'s buffer writes are disjoint from every
        // prior typed-buffer SRV read before dropping `MTLBarrierScope::Textures`.
        if next_wave
            .iter()
            .any(|&(d, _)| dispatch_has_buf_writes(d, false))
            && !prior_has_no_typed_or_buf_tex_reads(prev_wave, has_buf_2d_tex)
        {
            let mut next_writes = IntervalSet::default();
            for &(d, _) in next_wave {
                if !collect_write_intervals(d, &mut next_writes) {
                    return false;
                }
            }
            next_writes.normalize();
            let mut prev_typed_reads = IntervalSet::default();
            for &(d, _) in prev_wave {
                if d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers {
                    if let Some(heap) = d.heaps.resource
                        && !for_each_heap_overlapping_typed_views(
                            heap,
                            &next_writes.writes,
                            view_spans,
                            |_, _| false,
                        )
                    {
                        return false;
                    }
                } else if !collect_typed_read_intervals(d, &mut prev_typed_reads, has_buf_2d_tex) {
                    return false;
                }
            }
            prev_typed_reads.normalize();
            if next_writes.conflicts_with(&prev_typed_reads) {
                return false;
            }
        }
        let mut prev_writes = IntervalSet::default();
        for &(d, _) in prev_wave {
            if !collect_write_intervals(d, &mut prev_writes) {
                return false;
            }
        }
        prev_writes.normalize();
        let mut typed_reads = IntervalSet::default();
        for &(d, _) in next_wave {
            if d.heap_access.unbounded_texture_writes() {
                return false;
            }
            if d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers {
                if let Some(heap) = d.heaps.resource
                    && !for_each_heap_overlapping_typed_views(
                        heap,
                        &prev_writes.writes,
                        view_spans,
                        |_, _| false,
                    )
                {
                    return false;
                }
            } else if !collect_typed_read_intervals(d, &mut typed_reads, has_buf_2d_tex) {
                return false;
            }
        }
        typed_reads.normalize();
        return !prev_writes.conflicts_with(&typed_reads);
    }
    let mut typed_reads = IntervalSet::default();
    for &(d, _) in next_wave {
        if !collect_typed_read_intervals(d, &mut typed_reads, has_buf_2d_tex) {
            return false;
        }
    }
    typed_reads.normalize();
    let next_writes_no_buf_tex = next_wave
        .iter()
        .all(|&(d, _)| dispatch_writes_no_buffer_backed_textures(d));
    if !next_writes_no_buf_tex
        && (!prior_has_no_typed_or_buf_tex_reads(prev_wave, has_buf_2d_tex)
            || prev_wave
                .iter()
                .any(|&(d, _)| dispatch_has_buf_writes(d, false)))
    {
        // Wave B writes a typed-buffer UAV or buffer-backed texture after prior typed reads
        // (Texture WAR) or prior buffer writes (raw->typed Texture-L1 WAW): defer to Pass 3
        // so AGX drains the exact overlapping typed views without a Full flush.
        return false;
    }
    // When Wave B has zero typed-buffer reads (already verified bounded + complete by
    // `collect_typed_read_intervals`) and writes no typed/buffer-backed textures, it cannot
    // alias any prior raw-buffer write through Texture L1 regardless of prior `unbounded_buffer_writes`.
    if typed_reads.all.is_empty() && next_writes_no_buf_tex {
        return true;
    }
    let mut prev_writes = IntervalSet::default();
    for &(d, _) in prev_wave {
        if !collect_write_intervals(d, &mut prev_writes) {
            return false;
        }
    }
    prev_writes.normalize();
    !prev_writes.conflicts_with(&typed_reads)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CollectBufs {
    Ok,
    /// Only failed due to unbounded buffers (`unbounded_buffers` / `unbounded_buffer_writes`) or
    /// `> RESOURCE_BARRIER_MAX` buffer count: safe to cover via `MTLBarrierScope::Buffers` in a
    /// split `BuffersScopePlusTexResources` barrier.
    OverflowOrUnbounded,
    /// Unprovable/corrupt buffer access (empty `untracked_resources`, incomplete ranges, or active
    /// guest-descriptor slot): must fail closed to `PlannedScope::Full`.
    FailClosed,
}

fn collect_dispatch_buffers(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    out: &mut Vec<Res>,
) -> bool {
    collect_dispatch_buffers_status(d, writes_only, out) == CollectBufs::Ok
}

fn collect_dispatch_buffers_status(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    out: &mut Vec<Res>,
) -> CollectBufs {
    let access = d.heap_access;
    // Every `host.rs` site that sets `untracked_resources = true` (root `View::Srv`/`View::Uav`
    // and `lock_words`) pushes the backing `MTLBuffer` into `d.resources`, which we insert below.
    // Fail closed only if `untracked_resources` is set with an empty `d.resources`.
    if access.untracked_resources && d.resources.is_empty() {
        return CollectBufs::FailClosed;
    }
    // Incomplete buffer ranges, unbounded buffer access, or non-dense/guest raw buffer slots can
    // all be covered soundly by `MTLBarrierScope::Buffers` in a split barrier (every texture and
    // typed-buffer collector checks `!access.ranges_complete` independently).
    if !access.ranges_complete
        || access.unbounded_buffer_writes()
        || (!writes_only && access.unbounded_buffers)
    {
        return CollectBufs::OverflowOrUnbounded;
    }
    for b in &d.resources {
        let resource: Res = ProtocolObject::from_ref(&*b.buf).retain();
        if !push_unique_res(out, resource) {
            return CollectBufs::OverflowOrUnbounded;
        }
    }
    if !writes_only {
        for b in d
            .indirect
            .map(|(b, _)| b)
            .into_iter()
            .chain(d.count.map(|(b, _, _)| b))
        {
            let resource: Res = ProtocolObject::from_ref(&*b.buf).retain();
            if !push_unique_res(out, resource) {
                return CollectBufs::OverflowOrUnbounded;
            }
        }
    }
    let Some(heap) = d.heaps.resource else {
        return CollectBufs::Ok;
    };
    let mut status = CollectBufs::Ok;
    let ok = for_each_buf_slot(d, writes_only, false, |index| {
        match heap_slot_buffer(heap, index) {
            None => {
                // Active guest V# slots (`texture == 0` in `guest.rs`) and in-bounds raw buffer
                // slots (`texture == 0`, e.g. pool-set/untracked buffers missing a `dense` entry)
                // cannot be listed individually (`collect_dispatch_buffers` still returns `false`),
                // while `resolve_tex_resource_barrier_plan` safely syncs them via
                // `MTLBarrierScope::Buffers` (`BuffersScopePlusTexResources`).
                if index < heap.count
                    && (heap.guest.is_active_slot(index)
                        || heap
                            .effective_argument_words(index)
                            .is_some_and(|[_, texture, _]| texture == 0))
                {
                    status = CollectBufs::OverflowOrUnbounded;
                } else {
                    status = CollectBufs::FailClosed;
                }
                false
            }
            Some(HeapSlotBuf::Skip) => true,
            Some(HeapSlotBuf::Raw(res)) => {
                if !push_unique_res(out, res) {
                    status = CollectBufs::OverflowOrUnbounded;
                    return false;
                }
                true
            }
        }
    });
    if !ok && status == CollectBufs::Ok {
        CollectBufs::FailClosed
    } else {
        status
    }
}

/// Typed-buffer descriptor resolution (`gpu != 0 && texture != 0`) for `memoryBarrierWithResources`.
enum HeapSlotTyped {
    NotTyped,
    Typed {
        buf: Res,
        view: Res,
        start: u64,
        end: u64,
    },
}

fn heap_slot_typed_view(heap: &Heap, index: usize) -> Option<HeapSlotTyped> {
    if index >= heap.count {
        return None;
    }
    // Active guest slots in `HeapState` are strictly raw/constant V# buffer descriptors
    // (`texture == 0` in `guest.rs`), never typed-buffer views.
    if heap.guest.is_active_slot(index) {
        return Some(HeapSlotTyped::NotTyped);
    }
    let [gpu, texture, metadata] = heap.effective_argument_words(index)?;
    let texture = if texture != 0 {
        texture
    } else {
        heap.argument_words(index)[1]
    };
    if texture == 0 || gpu == 0 {
        return Some(HeapSlotTyped::NotTyped);
    }
    let size = u64::from(metadata as u32);
    let end = gpu.saturating_add(size);
    let (buf, view) = if let Some(dense) = &heap.dense {
        let dense = dense.borrow();
        let (_, alloc, view) = dense.get(index)?;
        if alloc.is_texture {
            return None;
        }
        let view = view?;
        if view.textureType() != objc2_metal::MTLTextureType::TypeTextureBuffer {
            return None;
        }
        (alloc.res.clone(), ProtocolObject::from_ref(&**view).retain())
    } else {
        let refs = heap.refs.borrow();
        let r = refs.get(&index)?;
        let view = r.1.as_ref()?;
        if view.textureType() != objc2_metal::MTLTextureType::TypeTextureBuffer {
            return None;
        }
        (r.0.clone(), ProtocolObject::from_ref(&**view).retain())
    };
    Some(HeapSlotTyped::Typed {
        buf,
        view,
        start: gpu,
        end,
    })
}

/// Collect both the backing `MTLBuffer` and the exact `MTLTextureTypeTextureBuffer` view for every
/// typed-buffer slot accessed by `d` (`rmacbox c93319a7c` / `#211`), optionally filtering to views
/// overlapping `overlap_writes`. When `reads_typed_buffers && unbounded_typed_buffers` with exact
/// `overlap_writes` and `!has_buf_2d_tex`, inspects `Dense::for_each_alloc_with_views` +
/// `ViewSpanCache` in O(pools with typed views) time and lists every overlapping `(buf, view)`
/// pair. Fails closed on missing/non-`TypeTextureBuffer` views, buffer-backed non-typed 2D
/// textures, inexact `overlap_writes` on unbounded typed reads, or `> RESOURCE_BARRIER_MAX`.
fn collect_dispatch_typed_views(
    d: &Dispatch<'_, Metal>,
    writes_only: bool,
    reads_only: bool,
    overlap_writes: Option<&[(u64, u64)]>,
    has_buf_2d_tex: bool,
    view_spans: &mut ViewSpanCache,
    out: &mut Vec<Res>,
) -> bool {
    let access = d.heap_access;
    if writes_only && access.unbounded_texture_writes() {
        return false;
    }
    if !writes_only && access.reads_typed_buffers && access.unbounded_typed_buffers {
        if has_buf_2d_tex {
            return false;
        }
        let Some(heap) = d.heaps.resource else {
            return true;
        };
        let Some(written) = overlap_writes else {
            return false;
        };
        return for_each_heap_overlapping_typed_views(
            heap,
            written,
            view_spans,
            |buf_res, view| {
                let view_res: Res = ProtocolObject::from_ref(&**view).retain();
                push_unique_res(out, buf_res.clone()) && push_unique_res(out, view_res)
            },
        );
    }
    if !access.ranges_complete {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    let mut lookup = None;
    for_each_tex_slot(d, writes_only, reads_only, |index| {
        match heap_slot_typed_view(heap, index) {
            None => false,
            Some(HeapSlotTyped::NotTyped) => {
                if !writes_only && has_buf_2d_tex && !heap.guest.is_active_slot(index) {
                    let Some([gpu, texture, _]) = heap.effective_argument_words(index) else {
                        return false;
                    };
                    let texture = if texture != 0 {
                        texture
                    } else {
                        heap.argument_words(index)[1]
                    };
                    if texture != 0
                        && gpu == 0
                        && !lookup
                            .get_or_insert_with(|| HeapTexLookup::borrow(heap))
                            .is_non_buffer_texture(index)
                    {
                        return false;
                    }
                }
                true
            }
            Some(HeapSlotTyped::Typed {
                buf,
                view,
                start,
                end,
            }) => {
                if let Some(written) = overlap_writes
                    && !overlaps_sorted(written, start, end)
                {
                    return true;
                }
                push_unique_res(out, buf) && push_unique_res(out, view)
            }
        }
    })
}

fn collect_dispatch_root_tex_writes_checked(
    d: &Dispatch<'_, Metal>,
    force_tex_write: bool,
    out: &mut Vec<Res>,
    mut owed_alives: Option<&mut (Vec<(usize, crate::metal::Alive)>, bool)>,
) -> bool {
    let access = d.heap_access;
    if !(access.writes_textures || access.unbounded_texture_writes() || force_tex_write) {
        return true;
    }
    if access.unbounded_texture_writes() || !access.ranges_complete {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    for_each_tex_slot(d, true, false, |index| {
        match root_texture_identity_retained_alive(heap, index) {
            // TypedBuffer write slots are collected with backing buffer + TypeTextureBuffer view
            // by `collect_dispatch_typed_views`.
            (SlotTexId::NotATexture, _, _) | (SlotTexId::TypedBuffer, _, _) => true,
            (SlotTexId::HeapPlaced(_), _, _) | (SlotTexId::UnknownFailClosed, _, _) => false,
            (SlotTexId::KnownRoot(ptr), Some(res), alive) => {
                // Root first; also list the bound child view so AGX flushes view caches
                // (memoryBarrierWithResources on root alone was insufficient — black face / hot16).
                if !push_unique_res(out, res) {
                    return false;
                }
                if let Some(view) = bound_child_texture_view(heap, index)
                    && !push_unique_res(out, view)
                {
                    return false;
                }
                if let Some((tracked, any_missing_alive)) = owed_alives.as_deref_mut() {
                    match alive {
                        Some(a) => {
                            if !tracked.iter().any(|(p, _)| *p == ptr) {
                                tracked.push((ptr, a));
                            }
                        }
                        None => {
                            *any_missing_alive = true;
                        }
                    }
                }
                true
            }
            (SlotTexId::KnownRoot(_), None, _) => false,
        }
    })
}

/// Collect bound child SRV texture views in `d` whose root is in `owed_tex_roots`, so AGX
/// invalidates the consumer view's texture L1 cache alongside the writer's root/UAV view.
fn collect_dispatch_srv_child_tex_views(
    d: &Dispatch<'_, Metal>,
    owed_tex_roots: &[usize],
    out: &mut Vec<Res>,
) -> bool {
    let access = d.heap_access;
    if access.unbounded_textures || !access.ranges_complete {
        return false;
    }
    let Some(heap) = d.heaps.resource else {
        return true;
    };
    // Visit both read and write slots (`reads_only = false`) because `dedup_stage_elems` folds
    // read+write slots into `writes = true`.
    for_each_tex_slot(d, false, false, |index| {
        match root_texture_identity_retained(heap, index) {
            (SlotTexId::NotATexture, _) | (SlotTexId::TypedBuffer, _) => true,
            (SlotTexId::HeapPlaced(_), _) | (SlotTexId::UnknownFailClosed, _) => false,
            (SlotTexId::KnownRoot(ptr), Some(res)) => {
                if !owed_tex_roots.contains(&ptr) {
                    return true;
                }
                if !push_unique_res(out, res) {
                    return false;
                }
                if let Some(view) = bound_child_texture_view(heap, index)
                    && !push_unique_res(out, view)
                {
                    return false;
                }
                true
            }
            (SlotTexId::KnownRoot(_), None) => false,
        }
    })
}

/// Visit every root `MTLTexture` ptr (`KnownRoot` / `HeapPlaced`) that `d` may read.
/// Returns `false` conservatively on unbounded, incomplete, or unprovable texture reads.
fn for_each_dispatch_tex_read_root(d: &Dispatch<'_, Metal>, mut visit: impl FnMut(usize)) -> bool {
    let a = d.heap_access;
    if super::compute_barriers::shader_proven_no_texture_hazard(&a) {
        return true;
    }
    if a.unbounded_textures || !a.ranges_complete {
        return false;
    }
    let Some(heap) = d.heaps.resource else { return true };
    let mut unknown = false;
    let ok = for_each_tex_slot(d, false, false, |index| match root_texture_identity(heap, index) {
        SlotTexId::NotATexture | SlotTexId::TypedBuffer => true,
        SlotTexId::KnownRoot(ptr) | SlotTexId::HeapPlaced(ptr) => {
            visit(ptr);
            true
        }
        SlotTexId::UnknownFailClosed => {
            unknown = true;
            false
        }
    });
    ok && !unknown
}

/// Lazy O(W)-total suffix + incremental prefix cache answering `collect_prior_tex_reads`
/// queries across all waves of a pass without O(W²) rescans.
#[derive(Default)]
struct TexReadCache {
    suffix_built: bool,
    suffix_len: usize,
    suffix_unbounded_end: Option<usize>,
    suffix_last_read: HashMap<usize, usize>,
    prefix_lo: usize,
    prefix_hi: usize,
    prefix_unbounded: bool,
    prefix_roots: HashMap<usize, ()>,
    #[cfg(test)]
    suffix_dispatches_scanned: usize,
    #[cfg(test)]
    prefix_dispatches_scanned: usize,
}

impl TexReadCache {
    #[inline]
    fn reset(&mut self) {
        self.suffix_built = false;
        self.suffix_len = 0;
        self.suffix_unbounded_end = None;
        self.suffix_last_read.clear();
        self.prefix_lo = 0;
        self.prefix_hi = 0;
        self.prefix_unbounded = false;
        self.prefix_roots.clear();
        #[cfg(test)]
        {
            self.suffix_dispatches_scanned = 0;
            self.prefix_dispatches_scanned = 0;
        }
    }

    fn ensure_suffix(&mut self, active: &[(&Dispatch<'_, Metal>, BarrierBefore)]) {
        if self.suffix_built && self.suffix_len == active.len() {
            return;
        }
        self.suffix_built = true;
        self.suffix_len = active.len();
        self.suffix_unbounded_end = None;
        self.suffix_last_read.clear();
        for i in (0..active.len()).rev() {
            #[cfg(test)]
            {
                self.suffix_dispatches_scanned += 1;
            }
            if !for_each_dispatch_tex_read_root(active[i].0, |ptr| {
                self.suffix_last_read.entry(ptr).or_insert(i);
            }) {
                self.suffix_unbounded_end = Some(i);
                break;
            }
        }
    }

    #[inline]
    fn suffix_is_bounded(&self, end: usize) -> bool { self.suffix_unbounded_end.is_none_or(|u| u < end) }
    #[inline]
    fn suffix_contains_bounded(&self, end: usize, ptr: usize) -> bool {
        self.suffix_last_read.get(&ptr).is_some_and(|&i| i >= end)
    }

    fn ensure_prefix(&mut self, active: &[(&Dispatch<'_, Metal>, BarrierBefore)], lo: usize, hi: usize) {
        if self.prefix_lo != lo || hi < self.prefix_hi {
            (self.prefix_lo, self.prefix_hi, self.prefix_unbounded) = (lo, lo, false);
            self.prefix_roots.clear();
        }
        if !self.prefix_unbounded && self.prefix_hi < hi {
            for &(d, _) in &active[self.prefix_hi..hi] {
                #[cfg(test)] { self.prefix_dispatches_scanned += 1; }
                if !for_each_dispatch_tex_read_root(d, |ptr| { self.prefix_roots.insert(ptr, ()); }) {
                    self.prefix_unbounded = true;
                    break;
                }
            }
        }
        self.prefix_hi = hi;
    }

    #[inline]
    fn prefix_is_bounded(&self) -> bool { !self.prefix_unbounded }
    #[inline]
    fn prefix_may_read_tex(&self) -> bool { self.prefix_unbounded || !self.prefix_roots.is_empty() }
    #[inline]
    fn prefix_contains(&self, ptr: usize) -> bool { self.prefix_roots.contains_key(&ptr) }
}

/// Reference slice-scanning oracle kept under `#[cfg(test)]` to verify `TexReadCache` bit-exactness.
#[cfg(test)]
fn collect_prior_tex_reads(prior: &[(&Dispatch<'_, Metal>, BarrierBefore)]) -> Option<Vec<usize>> {
    let mut roots = Vec::new();
    for &(d, _) in prior {
        if !for_each_dispatch_tex_read_root(d, |ptr| push_unique_usize(&mut roots, ptr)) {
            return None;
        }
    }
    Some(roots)
}

enum TexResourcePlan {
    /// Emit `memoryBarrierWithResources(&resources)` directly.
    Resources(Vec<Res>),
    /// Emit `MTLBarrierScope::Buffers` + `memoryBarrierWithResources(&resources)`
    /// (`PlannedScope::BuffersScopePlusTexResources`).
    SplitBuffersPlusTex(Vec<Res>),
    /// Zero texture resources need flushing: narrow to `PlannedScope::Buffers`
    /// (`buffer_only_synthetic = true`), preserving `unflushed_raw_buf_start`.
    BuffersOnly,
    /// `tex_only_scope` hit `raw_to_typed` with `l1_raw_buf_start.is_none()`; caller should
    /// retry with `tex_only_scope = false` so buffers are synced without forcing a Full flush.
    RetryWithBufScope,
}

/// When `tex_only_scope` (`PlannedScope::Textures`), list only owed MTLTexture UAVs (+ views).
/// Returns [`TexResourcePlan`]: `SplitBuffersPlusTex` holds the exact texture/typed-view list
/// while buffers are covered by `MTLBarrierScope::Buffers` (`BuffersScopePlusTexResources`), and
/// `BuffersOnly` narrows to `PlannedScope::Buffers` when zero texture/typed resources need
/// flushing so bindless/`>32` buffers never force a full AGX Texture L1 flush.
///
/// `last_buf_barrier_start` and `last_tex_barrier_start` separate buffer and texture debt windows
/// so an earlier `Textures`-only barrier never causes already-flushed texture writes to be
/// re-scanned when collecting buffer debt (and vice versa).
///
/// `l1_raw_buf_start` tracks the earliest wave since the last full `MTLBarrierScope::Textures`
/// barrier that may have written raw buffers, so narrowing an intermediate wave to per-resource
/// texture views never loses Texture-L1 flush debt for a later typed-buffer SRV wave (#211).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn resolve_tex_resource_barrier_plan(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    last_buf_barrier_start: usize,
    last_tex_barrier_start: usize,
    l1_raw_buf_start: Option<usize>,
    last_full_tex_scope_start: usize,
    ws: usize,
    end: usize,
    tex_only_scope: bool,
    why_trace: bool,
    has_buf_2d_tex: bool,
) -> Option<TexResourcePlan> {
    let mut cache = ViewSpanCache::default();
    let mut acc = SinceFullAcc::default();
    let mut tex_reads = TexReadCache::default();
    if let Some(s) = l1_raw_buf_start {
        acc.reset(s);
    }
    resolve_tex_resource_barrier_plan_with_cache(
        active,
        last_buf_barrier_start,
        last_tex_barrier_start,
        l1_raw_buf_start,
        last_full_tex_scope_start,
        ws,
        end,
        tex_only_scope,
        why_trace,
        has_buf_2d_tex,
        None,
        &mut cache,
        &mut acc,
        &mut tex_reads,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_tex_resource_barrier_plan_with_cache(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    last_buf_barrier_start: usize,
    last_tex_barrier_start: usize,
    l1_raw_buf_start: Option<usize>,
    last_full_tex_scope_start: usize,
    ws: usize,
    end: usize,
    tex_only_scope: bool,
    why_trace: bool,
    has_buf_2d_tex: bool,
    dispatch_non_shader_tex_write: Option<&[NonShaderTexWrite]>,
    view_spans: &mut ViewSpanCache,
    prior_acc: &mut SinceFullAcc,
    tex_read_cache: &mut TexReadCache,
) -> Option<TexResourcePlan> {
    use std::sync::atomic::Ordering::Relaxed;
    let buf_prior = &active[last_buf_barrier_start..ws];
    let tex_prior = &active[last_tex_barrier_start..ws];
    let raw_buf_prior_start = l1_raw_buf_start
        .map_or(last_buf_barrier_start, |s| s.min(last_buf_barrier_start));
    let raw_buf_prior = &active[raw_buf_prior_start..ws];
    let full_tex_prior = &active[last_full_tex_scope_start.min(last_tex_barrier_start)..ws];
    let next = &active[ws..end];
    let dwt_prior = dispatch_non_shader_tex_write.map(|dwt| &dwt[last_tex_barrier_start..ws]);
    let dwt_next = dispatch_non_shader_tex_write.map(|dwt| &dwt[ws..end]);
    if let (Some(dp), Some(dn)) = (dwt_prior, dwt_next) {
        let unresolved_prior = dp.iter().any(|&wt| wt == NonShaderTexWrite::Unresolved);
        let unresolved_next = dn.iter().any(|&wt| wt == NonShaderTexWrite::Unresolved);
        if unresolved_prior || unresolved_next {
            if why_trace {
                BARRIER_WHY.trb_fail_prior_tex.fetch_add(1, Relaxed);
            }
            return None;
        }
    }
    let mut owed_tex_roots: Vec<usize> = Vec::new();
    let mut owed_tex_unknown = false;
    let mut owed_typed_write = false;
    accumulate_owed_tex_roots(
        tex_prior,
        dwt_prior,
        &mut owed_tex_roots,
        &mut owed_tex_unknown,
        &mut owed_typed_write,
        false,
        false,
    );
    if owed_tex_unknown {
        if why_trace {
            BARRIER_WHY.trb_fail_prior_tex.fetch_add(1, Relaxed);
        }
        return None;
    }
    let next_reads_typed = next
        .iter()
        .any(|&(d, _)| d.heap_access.reads_typed_buffers);
    let next_writes_tex = next.iter().enumerate().any(|(i, &(d, _))| {
        d.heap_access.writes_textures
            || d.heap_access.unbounded_texture_writes()
            || dwt_next.is_some_and(|dn| dn[i] == NonShaderTexWrite::Resolved)
    });
    let raw_to_typed = owed_tex_roots.is_empty() && !owed_typed_write && next_reads_typed;
    // Textures-only scope never covers raw→typed (#211 buffer→texture L1) without a prior buffer
    // barrier; when `l1_raw_buf_start.is_some()` an earlier barrier already flushed Buffer L1→L2
    // so listing `next`'s overlapping typed views in `tex_res` soundly completes the Texture-L1 flush.
    // Otherwise ask caller to retry with `tex_only_scope = false` (`BuffersScopePlusTexResources`).
    if tex_only_scope && raw_to_typed && l1_raw_buf_start.is_none() {
        return Some(TexResourcePlan::RetryWithBufScope);
    }
    if owed_tex_roots.is_empty() && !owed_typed_write && !raw_to_typed && !next_writes_tex {
        if !tex_only_scope
            && (!has_buf_2d_tex
                || next.iter().all(|&(d, _)| {
                    !d.heap_access.unbounded_textures
                        && d.heap_access.ranges_complete
                        && image_only_root_views_safe(d, true)
                }))
        {
            return Some(TexResourcePlan::BuffersOnly);
        }
        if why_trace {
            BARRIER_WHY.trb_fail_prior_tex.fetch_add(1, Relaxed);
        }
        return None;
    }
    // Match overlapping `next` typed-buffer read views against all raw-buffer write intervals
    // since the last full `MTLBarrierScope::Textures` flush (`raw_buf_prior`); if any dispatch
    // fails closed in `collect_write_intervals`, include all bounded `next` typed-buffer read
    // views conservatively.
    let use_l1_acc = l1_raw_buf_start == Some(raw_buf_prior_start);
    let mut prior_writes_exact = next_reads_typed && (!tex_only_scope || l1_raw_buf_start.is_some());
    if prior_writes_exact {
        if use_l1_acc {
            debug_assert_eq!(prior_acc.window_start, raw_buf_prior_start);
            prior_writes_exact = prior_acc.ensure_writes(active, ws);
        } else {
            prior_acc.next_typed_reads.clear();
            for &(d, _) in raw_buf_prior {
                if !collect_write_intervals(d, &mut prior_acc.next_typed_reads) {
                    prior_writes_exact = false;
                    break;
                }
            }
            if prior_writes_exact {
                prior_acc.next_typed_reads.normalize();
            }
        }
    }
    let mut buf_res = Vec::with_capacity(4);
    let mut tex_res = Vec::with_capacity(4);
    let mut needs_buf_scope = false;
    let mut owed_alives_state = (Vec::<(usize, crate::metal::Alive)>::new(), false);
    for &(d, _) in buf_prior {
        if tex_only_scope && d.heap_access.unbounded_buffer_writes() {
            if why_trace {
                BARRIER_WHY.trb_fail_prior_buf.fetch_add(1, Relaxed);
            }
            return None;
        }
        if !tex_only_scope {
            match collect_dispatch_buffers_status(d, true, &mut buf_res) {
                CollectBufs::Ok => {}
                CollectBufs::OverflowOrUnbounded => {
                    needs_buf_scope = true;
                }
                CollectBufs::FailClosed => {
                    if why_trace {
                        BARRIER_WHY.trb_fail_prior_buf.fetch_add(1, Relaxed);
                    }
                    return None;
                }
            }
        }
    }
    for (i, &(d, _)) in tex_prior.iter().enumerate() {
        let force_tex_w = dwt_prior.is_some_and(|dp| dp[i] == NonShaderTexWrite::Resolved);
        if !collect_dispatch_root_tex_writes_checked(
            d,
            force_tex_w,
            &mut tex_res,
            Some(&mut owed_alives_state),
        ) {
            if why_trace {
                BARRIER_WHY.trb_fail_prior_tex.fetch_add(1, Relaxed);
            }
            return None;
        }
        if owed_typed_write
            && (d.heap_access.writes_textures
                || d.heap_access.unbounded_texture_writes()
                || force_tex_w)
            && !collect_dispatch_typed_views(
                d,
                true,
                false,
                None,
                has_buf_2d_tex,
                view_spans,
                &mut tex_res,
            )
        {
            if why_trace {
                BARRIER_WHY.trb_fail_prior_typed.fetch_add(1, Relaxed);
            }
            return None;
        }
    }
    let (tracked_alives, any_missing_alive) = owed_alives_state;
    // Proven zero raw-buffer and zero typed-buffer writes since the last full Texture-L1 flush:
    // `next` typed-buffer SRV reads (even bindless) cannot alias any prior write.
    let prior_writes_empty = if use_l1_acc {
        prior_acc.writes.writes.is_empty()
    } else {
        prior_acc.next_typed_reads.writes.is_empty()
    };
    let no_prior_buf_writes = ((tex_only_scope && l1_raw_buf_start.is_none())
        || (prior_writes_exact && prior_writes_empty))
        && !owed_typed_write;
    let has_later_waves = end < active.len();
    let prior_may_write_raw_buf = !no_prior_buf_writes
        && if use_l1_acc {
            prior_acc.prior_has_buf_writes(active, ws)
        } else {
            raw_buf_prior
                .iter()
                .any(|&(d, _)| dispatch_has_buf_writes(d, false))
        };
    // Fail closed when THIS `next` wave has `unbounded_textures` after an unflushed prior
    // raw-buffer write (`#211`): `all_owed_views_tracked` only covers child views of
    // `owed_tex_roots` and can never cover bindless buffer-backed 2D textures
    // (`create_texture_over_memory`), leaving AGX Texture L1 stale regardless of `owed_tex_roots`
    // or `raw_to_typed`; also fail closed on unbounded typed-buffer reads whenever prior writes
    // are not exact or `has_buf_2d_tex` is true (exact prior writes with `!has_buf_2d_tex` resolve
    // overlapping live `TypeTextureBuffer` views via `Dense::for_each_alloc_with_views` below).
    if prior_may_write_raw_buf
        && next.iter().any(|&(d, _)| {
            d.heap_access.unbounded_textures
                && (has_buf_2d_tex
                    || (!raw_to_typed
                        && d.heap_access.reads_typed_buffers
                        && d.heap_access.unbounded_typed_buffers
                        && !prior_writes_exact))
        })
    {
        if why_trace {
            BARRIER_WHY.trb_nf_raw_typed.fetch_add(1, Relaxed);
        }
        return None;
    }
    // Texture-WAR (`next_writes_tex`): when `next` may write a typed-buffer UAV or buffer-backed
    // texture and a prior wave since the last full Texture-L1 flush read typed buffers, list each
    // prior wave's overlapping `TypeTextureBuffer` views into `tex_res`; fail closed if unprovable
    // or overflowed.
    let next_writes_only_standalone_images = next.iter().enumerate().all(|(i, &(d, _))| {
        let force_tex_w = dwt_next.is_some_and(|dn| dn[i] == NonShaderTexWrite::Resolved);
        dispatch_writes_no_buffer_backed_textures_ext(d, force_tex_w)
    });
    if next_writes_tex && !next_writes_only_standalone_images {
        let any_prior_reads_typed = full_tex_prior
            .iter()
            .any(|&(d, _)| d.heap_access.reads_typed_buffers);
        prior_acc.next_writes.clear();
        let mut next_writes_exact = any_prior_reads_typed;
        if next_writes_exact {
            for &(d, _) in next {
                if !collect_write_intervals(d, &mut prior_acc.next_writes) {
                    next_writes_exact = false;
                    break;
                }
            }
            if next_writes_exact {
                prior_acc.next_writes.normalize();
            }
        }
        let next_overlap = next_writes_exact.then_some(prior_acc.next_writes.writes.as_slice());
        for &(d, _) in full_tex_prior {
            if d.heap_access.reads_typed_buffers
                && !collect_dispatch_typed_views(
                    d,
                    false,
                    false,
                    next_overlap,
                    has_buf_2d_tex,
                    view_spans,
                    &mut tex_res,
                )
            {
                if why_trace {
                    BARRIER_WHY.trb_fail_prior_typed.fetch_add(1, Relaxed);
                }
                return None;
            }
        }
    }
    let next_needs_all_owed_views = next.iter().any(|&(d, _)| {
        d.heap_access.unbounded_textures
            || (!d.heap_access.ranges_complete && !d.heap_access.buffer_only)
    });
    // When later waves exist (`end < active.len()`), query the lazy O(W) suffix index so
    // buffer-only / disjoint later waves do not force dumping all 64+ child views of
    // unrelated owed mip-chain/cubemap roots (`trb_fail_overflow_views`).
    let check_later = has_later_waves && !owed_tex_roots.is_empty() && !next_needs_all_owed_views;
    let later_bounded = if check_later {
        tex_read_cache.ensure_suffix(active);
        tex_read_cache.suffix_is_bounded(end)
    } else {
        false
    };
    let need_any_later_views = has_later_waves
        && !owed_tex_roots.is_empty()
        && (!later_bounded
            || owed_tex_roots
                .iter()
                .any(|&ptr| tex_read_cache.suffix_contains_bounded(end, ptr)));
    let need_all_owed_views = next_needs_all_owed_views || need_any_later_views;
    // Under `unbounded_textures`, incomplete non-writing read ranges, or whenever later waves
    // (`end < active.len()`) may touch an owed root after `last_tex_barrier_start` advances to `ws`,
    // include every tracked child `MTLTexture` view of the needed owed roots
    // (`Alive::for_each_tracked_child_view`) in `tex_res`; fail closed on `Overflow` or `> 64`.
    // Prior typed-buffer UAVs (`owed_typed_write`) are already listed in `tex_res`, and
    // `raw_to_typed` has zero owed standalone textures to track.
    let mut all_owed_views_tracked = false;
    let mut later_views_ok = !need_any_later_views;
    let mut views_overflowed = false;
    if need_all_owed_views
        && (!owed_tex_roots.is_empty() || owed_typed_write || raw_to_typed || next_writes_tex)
        && !any_missing_alive
        && owed_tex_roots
            .iter()
            .all(|ptr| tracked_alives.iter().any(|(p, _)| p == ptr))
    {
        let mut views_ok = true;
        let mut skipped_any_root = false;
        for (ptr, alive) in &tracked_alives {
            if !next_needs_all_owed_views
                && later_bounded
                && !tex_read_cache.suffix_contains_bounded(end, *ptr)
            {
                skipped_any_root = true;
                continue;
            }
            if !alive.for_each_tracked_child_view(|v| push_unique_res(&mut tex_res, v)) {
                views_ok = false;
                views_overflowed = true;
                break;
            }
        }
        later_views_ok = views_ok;
        all_owed_views_tracked = views_ok && !skipped_any_root;
    }
    if need_any_later_views && !later_views_ok {
        if why_trace {
            BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
        }
        return None;
    }
    let full_tex_lo = last_full_tex_scope_start.min(last_tex_barrier_start);
    let (prior_tex_bounded, prior_may_read_tex) = if next_writes_tex {
        tex_read_cache.ensure_prefix(active, full_tex_lo, ws);
        (
            tex_read_cache.prefix_is_bounded(),
            tex_read_cache.prefix_may_read_tex(),
        )
    } else {
        (true, false)
    };
    let mut next_written_alives_state = (Vec::<(usize, crate::metal::Alive)>::new(), false);
    let overlap_filter = prior_writes_exact.then_some(if use_l1_acc {
        prior_acc.writes.writes.as_slice()
    } else {
        prior_acc.next_typed_reads.writes.as_slice()
    });
    // RAW + WAR: collect next-wave read & write buffers (incl. indirect/count/root CBVs),
    // next-wave root/UAV textures, bound child SRV views of owed roots, and overlapping typed views.
    for (i, &(d, _)) in next.iter().enumerate() {
        let a = d.heap_access;
        let force_tex_w = dwt_next.is_some_and(|dn| dn[i] == NonShaderTexWrite::Resolved);
        let bindless_typed_hazard = a.reads_typed_buffers
            && a.unbounded_typed_buffers
            && !no_prior_buf_writes
            && (!prior_writes_exact || has_buf_2d_tex);
        // Bounded typed-buffer SRVs (`reads_typed_buffers && !unbounded_typed_buffers`) and
        // bindless typed SRVs under `prior_writes_exact && !has_buf_2d_tex` are collected below
        // by `collect_dispatch_typed_views`; when `no_prior_buf_writes`, bindless typed SRVs
        // also cannot alias any prior buffer write.
        let allow_unbounded_tex = all_owed_views_tracked && !bindless_typed_hazard;
        // Incomplete `next` ranges on a non-tex-writing, non-typed-reading dispatch are sound
        // under `BuffersScopePlusTexResources` (or `Textures` when zero buffer writes are owed):
        // `tex_res` already contains every owed root + tracked child view (or `buffer_only`).
        let allow_incomplete_next = !a.writes_textures
            && !a.unbounded_texture_writes()
            && !force_tex_w
            && !a.reads_typed_buffers
            && (a.buffer_only || all_owed_views_tracked);
        if a.untracked_resources && d.resources.is_empty() {
            if why_trace {
                BARRIER_WHY.trb_nf_untracked.fetch_add(1, Relaxed);
            }
            return None;
        }
        if tex_only_scope && a.unbounded_buffer_writes() {
            if why_trace {
                BARRIER_WHY.trb_fail_next_buf.fetch_add(1, Relaxed);
            }
            return None;
        }
        if a.unbounded_texture_writes() {
            if why_trace {
                BARRIER_WHY.trb_nf_ub_tex_w.fetch_add(1, Relaxed);
            }
            return None;
        }
        if a.unbounded_textures && !allow_unbounded_tex {
            if why_trace {
                if views_overflowed {
                    BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
                } else {
                    BARRIER_WHY.trb_nf_ub_tex_deny.fetch_add(1, Relaxed);
                }
            }
            return None;
        }
        if !a.ranges_complete && !allow_incomplete_next {
            if why_trace {
                if views_overflowed {
                    BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
                } else {
                    BARRIER_WHY.trb_nf_incomp.fetch_add(1, Relaxed);
                }
            }
            return None;
        }
        if !a.ranges_complete {
            needs_buf_scope = true;
        }
        if !tex_only_scope && !needs_buf_scope {
            match collect_dispatch_buffers_status(d, false, &mut buf_res) {
                CollectBufs::Ok => {}
                CollectBufs::OverflowOrUnbounded => {
                    needs_buf_scope = true;
                }
                CollectBufs::FailClosed => {
                    if why_trace {
                        BARRIER_WHY.trb_fail_next_buf.fetch_add(1, Relaxed);
                    }
                    return None;
                }
            }
        }
        if !collect_dispatch_root_tex_writes_checked(
            d,
            force_tex_w,
            &mut tex_res,
            prior_may_read_tex.then_some(&mut next_written_alives_state),
        ) {
            if why_trace {
                BARRIER_WHY.trb_fail_next_tex.fetch_add(1, Relaxed);
            }
            return None;
        }
        if !owed_tex_roots.is_empty()
            && !all_owed_views_tracked
            && !a.unbounded_textures
            && a.ranges_complete
            && !collect_dispatch_srv_child_tex_views(d, &owed_tex_roots, &mut tex_res)
        {
            if why_trace {
                BARRIER_WHY.trb_fail_next_srv.fetch_add(1, Relaxed);
            }
            return None;
        }
        if (a.writes_textures || a.unbounded_texture_writes() || force_tex_w)
            && !collect_dispatch_typed_views(
                d,
                true,
                false,
                None,
                has_buf_2d_tex,
                view_spans,
                &mut tex_res,
            )
        {
            if why_trace {
                BARRIER_WHY.trb_fail_next_typed.fetch_add(1, Relaxed);
            }
            return None;
        }
        if a.reads_typed_buffers
            && !no_prior_buf_writes
            && !collect_dispatch_typed_views(
                d,
                false,
                false,
                overlap_filter,
                has_buf_2d_tex,
                view_spans,
                &mut tex_res,
            )
        {
            if why_trace {
                BARRIER_WHY.trb_fail_next_typed.fetch_add(1, Relaxed);
            }
            return None;
        }
    }
    // Texture WAR: if `prior` may have read textures via child views and `next` writes a root
    // texture, drain prior child-view reads before `next` overwrites the backing texture.
    // When every dispatch in `full_tex_prior` is proven bounded (`prior_tex_reads.is_some()`),
    // collect only the exact child views bound in `full_tex_prior` for `next`'s written roots
    // (avoiding false `ChildViews::Overflow` on mip-chain/cubemap textures); fall back to
    // `Alive::for_each_tracked_child_view` when `full_tex_prior` has unbounded texture reads.
    if prior_may_read_tex {
        let (next_alives, next_missing_alive) = next_written_alives_state;
        if next_missing_alive {
            if why_trace {
                BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
            }
            return None;
        }
        for (ptr, alive) in &next_alives {
            if prior_tex_bounded && !tex_read_cache.prefix_contains(*ptr) {
                continue;
            }
            let saved_len = tex_res.len();
            if alive.for_each_tracked_child_view(|v| push_unique_res(&mut tex_res, v)) {
                continue;
            }
            tex_res.truncate(saved_len);
            // When `Alive` child-view tracking overflowed (>64 views on a mip-chain/cubemap)
            // yet every dispatch in `full_tex_prior` is proven bounded (`prior_tex_bounded`),
            // collect only the exact child views of `ptr` actually bound by `full_tex_prior`.
            if prior_tex_bounded {
                let target = [*ptr];
                let mut bounded_ok = true;
                for &(pd, _) in full_tex_prior {
                    if super::compute_barriers::shader_proven_no_texture_hazard(&pd.heap_access) {
                        continue;
                    }
                    if !collect_dispatch_srv_child_tex_views(pd, &target, &mut tex_res) {
                        bounded_ok = false;
                        break;
                    }
                }
                if bounded_ok {
                    continue;
                }
            }
            if why_trace {
                BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
            }
            return None;
        }
    }
    if tex_res.len() > RESOURCE_BARRIER_MAX {
        if why_trace {
            BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
        }
        return None;
    }
    if tex_only_scope {
        if tex_res.is_empty() {
            if why_trace {
                BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
            }
            return None;
        }
        if why_trace {
            BARRIER_WHY.trb_ok_res.fetch_add(1, Relaxed);
        }
        return Some(TexResourcePlan::Resources(tex_res));
    }
    if !needs_buf_scope {
        let mut combined = buf_res;
        let mut fits = true;
        for r in &tex_res {
            if !push_unique_res(&mut combined, r.clone()) {
                fits = false;
                break;
            }
        }
        if fits && !combined.is_empty() && combined.len() <= RESOURCE_BARRIER_MAX {
            if why_trace {
                BARRIER_WHY.trb_ok_res.fetch_add(1, Relaxed);
            }
            return Some(TexResourcePlan::Resources(combined));
        }
    }
    // Buffers overflowed or wave has unbounded buffers: emit `MTLBarrierScope::Buffers` +
    // exact `memoryBarrierWithResources(&tex_res)` so Texture L1 is never flushed wholesale.
    if tex_res.is_empty() {
        let buf_2d_safe = !has_buf_2d_tex
            || no_prior_buf_writes
            || next.iter().all(|&(d, _)| {
                !d.heap_access.unbounded_textures
                    && d.heap_access.ranges_complete
                    && (d.heap_access.reads_typed_buffers || image_only_root_views_safe(d, true))
            });
        if buf_2d_safe {
            return Some(TexResourcePlan::BuffersOnly);
        }
        if why_trace {
            BARRIER_WHY.trb_fail_overflow_views.fetch_add(1, Relaxed);
        }
        return None;
    }
    if why_trace {
        BARRIER_WHY.trb_ok_split.fetch_add(1, Relaxed);
    }
    Some(TexResourcePlan::SplitBuffersPlusTex(tex_res))
}

#[cfg(test)]
fn resolve_tex_resource_barrier(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    last_scope_barrier_start: usize,
    ws: usize,
    end: usize,
    tex_only_scope: bool,
) -> Option<Vec<Res>> {
    match resolve_tex_resource_barrier_plan(
        active,
        last_scope_barrier_start,
        last_scope_barrier_start,
        None,
        last_scope_barrier_start,
        ws,
        end,
        tex_only_scope,
        false,
        false,
    ) {
        Some(TexResourcePlan::Resources(res) | TexResourcePlan::SplitBuffersPlusTex(res)) => {
            Some(res)
        }
        _ => None,
    }
}

/// Advance separate buffer/texture resource-barrier debt windows so a buffer-only barrier
/// never clears pending texture writes and a textures-only barrier never clears pending buffer writes.
#[inline]
fn advance_resource_barrier_starts(
    ws: usize,
    clears_buffers: bool,
    clears_textures: bool,
    last_buf_barrier_start: &mut usize,
    last_tex_barrier_start: &mut usize,
) {
    if clears_buffers {
        *last_buf_barrier_start = ws;
    }
    if clears_textures {
        *last_tex_barrier_start = ws;
    }
}

#[cfg(test)]
fn resolve_resource_barriers(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    buffer_only_synthetic: &mut [bool],
    planned_scope: &mut [PlannedScope],
    allow_buffers_only: bool,
    why_trace: bool,
    has_buf_2d_tex: bool,
) -> Vec<Option<Vec<Res>>> {
    let mut cache = ViewSpanCache::default();
    let mut acc = SinceFullAcc::default();
    let mut tex_reads = TexReadCache::default();
    resolve_resource_barriers_with_cache(
        active,
        buffer_only_synthetic,
        planned_scope,
        allow_buffers_only,
        why_trace,
        has_buf_2d_tex,
        None,
        &mut cache,
        &mut acc,
        &mut tex_reads,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_resource_barriers_with_cache(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    buffer_only_synthetic: &mut [bool],
    planned_scope: &mut [PlannedScope],
    allow_buffers_only: bool,
    why_trace: bool,
    has_buf_2d_tex: bool,
    dispatch_non_shader_tex_write: Option<&[NonShaderTexWrite]>,
    view_spans: &mut ViewSpanCache,
    prior_acc: &mut SinceFullAcc,
    tex_read_cache: &mut TexReadCache,
) -> Vec<Option<Vec<Res>>> {
    let mut out = vec![None; active.len()];
    let buf_res = resource_barriers_enabled();
    let tex_res = tex_resource_barriers_enabled();
    if (!buf_res && !tex_res) || active.is_empty() {
        return out;
    }
    let mut wave_starts = Vec::with_capacity(active.len());
    let mut start = 0usize;
    while start < active.len() {
        wave_starts.push(start);
        let mut end = start + 1;
        while end < active.len() && !active[end].1.is_set() {
            end += 1;
        }
        start = end;
    }
    // Track buffer and texture write debt windows separately: a buffer-only barrier never
    // synchronizes textures, and a textures-only barrier never synchronizes buffers.
    // Also track `last_full_tex_scope_start` and `unflushed_raw_buf_start` across per-resource
    // barriers so a narrowed intermediate barrier never drops Texture-L1 flush debt for later
    // typed-buffer SRV readers (`#211`).
    let mut last_buf_barrier_start = 0usize;
    let mut last_tex_barrier_start = 0usize;
    let mut last_full_tex_scope_start = 0usize;
    let mut unflushed_raw_buf_start: Option<usize> = None;
    // True only after Pass 3 narrows a Pass-2 `Full`/`Textures` barrier to per-resource while
    // `unflushed_raw_buf_start.is_some()` (meaning Pass 2 cleared `owed_buf_for_typed`, so a
    // subsequent `buffer_only_synthetic` wave must re-verify Texture-L1 safety against `l1_start`).
    let mut narrowed_full_since_l1 = false;
    for (wi, &ws) in wave_starts.iter().enumerate() {
        if wi == 0 {
            continue;
        }
        let prev_ws = wave_starts[wi - 1];
        if unflushed_raw_buf_start.is_none()
            && active[prev_ws..ws]
                .iter()
                .any(|&(d, _)| dispatch_has_buf_writes(d, false))
        {
            unflushed_raw_buf_start = Some(prev_ws);
            prior_acc.reset(prev_ws);
        }
        let end = wave_starts.get(wi + 1).copied().unwrap_or(active.len());
        if !buffer_only_synthetic[ws] {
            let tex_only_scope = planned_scope.get(ws) == Some(&PlannedScope::Textures);
            if tex_res && active[ws].1 != BarrierBefore::Aliasing {
                let mut effective_tex_only = tex_only_scope;
                let mut plan = resolve_tex_resource_barrier_plan_with_cache(
                    active,
                    last_buf_barrier_start,
                    last_tex_barrier_start,
                    unflushed_raw_buf_start,
                    last_full_tex_scope_start,
                    ws,
                    end,
                    tex_only_scope,
                    why_trace,
                    has_buf_2d_tex,
                    dispatch_non_shader_tex_write,
                    view_spans,
                    prior_acc,
                    tex_read_cache,
                );
                if matches!(plan, Some(TexResourcePlan::RetryWithBufScope)) {
                    effective_tex_only = false;
                    plan = resolve_tex_resource_barrier_plan_with_cache(
                        active,
                        last_buf_barrier_start,
                        last_tex_barrier_start,
                        unflushed_raw_buf_start,
                        last_full_tex_scope_start,
                        ws,
                        end,
                        false,
                        why_trace,
                        has_buf_2d_tex,
                        dispatch_non_shader_tex_write,
                        view_spans,
                        prior_acc,
                        tex_read_cache,
                    );
                }
                match plan {
                    Some(TexResourcePlan::Resources(resources)) => {
                        out[ws] = Some(resources);
                        if effective_tex_only != tex_only_scope
                            && let Some(slot) = planned_scope.get_mut(ws)
                        {
                            *slot = PlannedScope::Full;
                        }
                        if unflushed_raw_buf_start.is_some() {
                            narrowed_full_since_l1 = true;
                        }
                        advance_resource_barrier_starts(
                            ws,
                            !effective_tex_only,
                            true,
                            &mut last_buf_barrier_start,
                            &mut last_tex_barrier_start,
                        );
                        continue;
                    }
                    Some(TexResourcePlan::SplitBuffersPlusTex(resources)) => {
                        out[ws] = Some(resources);
                        if let Some(slot) = planned_scope.get_mut(ws) {
                            *slot = PlannedScope::BuffersScopePlusTexResources;
                        }
                        if unflushed_raw_buf_start.is_some() {
                            narrowed_full_since_l1 = true;
                        }
                        advance_resource_barrier_starts(
                            ws,
                            true,
                            true,
                            &mut last_buf_barrier_start,
                            &mut last_tex_barrier_start,
                        );
                        continue;
                    }
                    Some(TexResourcePlan::BuffersOnly) if allow_buffers_only => {
                        if let Some(slot) = planned_scope.get_mut(ws) {
                            *slot = PlannedScope::Buffers;
                        }
                        buffer_only_synthetic[ws] = true;
                        if unflushed_raw_buf_start.is_some() {
                            narrowed_full_since_l1 = true;
                        }
                        advance_resource_barrier_starts(
                            ws,
                            true,
                            false,
                            &mut last_buf_barrier_start,
                            &mut last_tex_barrier_start,
                        );
                        continue;
                    }
                    Some(TexResourcePlan::BuffersOnly | TexResourcePlan::RetryWithBufScope)
                    | None => {}
                }
            }
            // Full `MTLBarrierScope::Textures` (or `Buffers | Textures`) flushes all prior L1 debt.
            unflushed_raw_buf_start = None;
            narrowed_full_since_l1 = false;
            last_full_tex_scope_start = ws;
            advance_resource_barrier_starts(
                ws,
                !tex_only_scope,
                true,
                &mut last_buf_barrier_start,
                &mut last_tex_barrier_start,
            );
            continue;
        }
        // Only when Pass 3 narrowed an earlier Pass-2 `Full`/`Textures` barrier to per-resource
        // (so Pass 2 had cleared `owed_buf_for_typed` prematurely) do we re-verify that this
        // `Buffers`-only wave cannot alias `unflushed_raw_buf_start` via AGX Texture L1 (#211).
        if narrowed_full_since_l1
            && let Some(l1_start) = unflushed_raw_buf_start
        {
            debug_assert_eq!(prior_acc.window_start, l1_start);
            let next_may_alias_l1 = active[ws..end].iter().any(|&(d, _)| {
                d.heap_access.reads_typed_buffers
                    || !d.heap_access.ranges_complete
                    || (has_buf_2d_tex && d.heap_access.unbounded_textures && !image_only_narrow_enabled())
                    || !image_only_root_views_safe(d, has_buf_2d_tex)
            });
            if next_may_alias_l1
                && !prior_acc.synthetic_raw_waw_safe_despite_wave_tex(
                    active,
                    ws,
                    &active[ws..end],
                    has_buf_2d_tex,
                    view_spans,
                )
            {
                buffer_only_synthetic[ws] = false;
                if tex_res && active[ws].1 != BarrierBefore::Aliasing {
                    match resolve_tex_resource_barrier_plan_with_cache(
                        active,
                        last_buf_barrier_start,
                        last_tex_barrier_start,
                        Some(l1_start),
                        last_full_tex_scope_start,
                        ws,
                        end,
                        false,
                        why_trace,
                        has_buf_2d_tex,
                        dispatch_non_shader_tex_write,
                        view_spans,
                        prior_acc,
                        tex_read_cache,
                    ) {
                        Some(TexResourcePlan::Resources(resources)) => {
                            out[ws] = Some(resources);
                            if let Some(slot) = planned_scope.get_mut(ws) {
                                *slot = PlannedScope::Full;
                            }
                            advance_resource_barrier_starts(
                                ws,
                                true,
                                true,
                                &mut last_buf_barrier_start,
                                &mut last_tex_barrier_start,
                            );
                            continue;
                        }
                        Some(TexResourcePlan::SplitBuffersPlusTex(resources)) => {
                            out[ws] = Some(resources);
                            if let Some(slot) = planned_scope.get_mut(ws) {
                                *slot = PlannedScope::BuffersScopePlusTexResources;
                            }
                            advance_resource_barrier_starts(
                                ws,
                                true,
                                true,
                                &mut last_buf_barrier_start,
                                &mut last_tex_barrier_start,
                            );
                            continue;
                        }
                        Some(TexResourcePlan::BuffersOnly) if allow_buffers_only => {
                            buffer_only_synthetic[ws] = true;
                            if let Some(slot) = planned_scope.get_mut(ws) {
                                *slot = PlannedScope::Buffers;
                            }
                            advance_resource_barrier_starts(
                                ws,
                                true,
                                false,
                                &mut last_buf_barrier_start,
                                &mut last_tex_barrier_start,
                            );
                            continue;
                        }
                        Some(TexResourcePlan::BuffersOnly | TexResourcePlan::RetryWithBufScope)
                        | None => {}
                    }
                }
                if let Some(slot) = planned_scope.get_mut(ws) {
                    *slot = PlannedScope::Full;
                }
                out[ws] = None;
                unflushed_raw_buf_start = None;
                narrowed_full_since_l1 = false;
                last_full_tex_scope_start = ws;
                advance_resource_barrier_starts(
                    ws,
                    true,
                    true,
                    &mut last_buf_barrier_start,
                    &mut last_tex_barrier_start,
                );
                continue;
            }
        }
        if !buf_res {
            advance_resource_barrier_starts(
                ws,
                true,
                false,
                &mut last_buf_barrier_start,
                &mut last_tex_barrier_start,
            );
            continue;
        }
        // buffer_only_synthetic already encodes #211 soundness (including non-aliasing typed SRVs).
        let mut bufs = Vec::with_capacity(4);
        let mut ok = true;
        for &(d, _) in &active[last_buf_barrier_start..ws] {
            if !collect_dispatch_buffers(d, true, &mut bufs) {
                ok = false;
                break;
            }
        }
        if ok {
            for &(d, _) in &active[ws..end] {
                if !collect_dispatch_buffers(d, false, &mut bufs) {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !bufs.is_empty() && bufs.len() <= RESOURCE_BARRIER_MAX {
            out[ws] = Some(bufs);
        }
        // Buffer-only resource or scope barrier clears buffer debt only; texture debt remains open.
        advance_resource_barrier_starts(
            ws,
            true,
            false,
            &mut last_buf_barrier_start,
            &mut last_tex_barrier_start,
        );
    }
    out
}

/// Encode a pre-resolved resource barrier, optionally preceded by `MTLBarrierScope::Buffers`
/// (`PlannedScope::BuffersScopePlusTexResources`) so bindless/wide buffer sets stay 100% synced
/// while only the exact owed textures/views invalidate AGX Texture L1.
pub(super) fn encode_planned_resource_barrier(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    resources: &[Res],
    split_buf_scope: bool,
) -> bool {
    if resources.is_empty() || resources.len() > RESOURCE_BARRIER_MAX {
        return false;
    }
    if split_buf_scope {
        encoder.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
    }
    encode_resource_barrier(encoder, resources)
}

/// Encode a pre-resolved resource barrier, or return `false` to fall back to a scope barrier.
pub(super) fn encode_resource_barrier(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    resources: &[Res],
) -> bool {
    if resources.is_empty() || resources.len() > RESOURCE_BARRIER_MAX {
        return false;
    }
    let mut ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> =
        Vec::with_capacity(resources.len());
    for r in resources {
        ptrs.push(NonNull::from(ProtocolObject::from_ref(&**r)));
    }
    // SAFETY: `ptrs` holds live non-null MTLResource pointers retained by `resources`.
    unsafe {
        encoder.memoryBarrierWithResources_count(
            NonNull::new(ptrs.as_mut_ptr()).unwrap_unchecked(),
            ptrs.len(),
        );
    }
    true
}

#[derive(Default)]
struct History {
    covered_title: IntervalSet,
    covered_synthetic: IntervalSet,
    cover_kinds: u16,
    prior: Wave,
    merge_scratch: Vec<(u64, u64)>,
}

impl History {
    fn classify(&self, next: &IntervalSet, unknown: u16, legacy: u16) -> u16 {
        let non_rb = (unknown | self.prior.unknown) & !(RAW_BINDLESS | WHOLE_BUFFER_READ);
        let rb = effective_read_only_buf_unknown(
            self.prior.unknown,
            !self.prior.intervals.writes.is_empty(),
            unknown,
            !next.writes.is_empty(),
        );
        let mut flags = legacy | non_rb | rb;
        if self.prior.intervals.conflicts_with(next) {
            flags |= EXACT;
        }
        if flags
            & (EXACT | WHOLE_BUFFER | WHOLE_BUFFER_READ | HEAP_UNKNOWN | ALL_WRITES | RAW_BINDLESS)
            != EXACT
        {
            flags |= CONSERVATIVE;
        }
        if self.cover_kinds & COVERED_TITLE != 0 && self.covered_title.conflicts_with(next) {
            flags |= COVERED_TITLE;
        }
        if self.cover_kinds & COVERED_SYNTHETIC != 0 && self.covered_synthetic.conflicts_with(next)
        {
            flags |= COVERED_SYNTHETIC;
        }
        flags
    }

    fn advance(&mut self, next: &Wave, before: BarrierBefore, synthetic: bool) {
        let cover = match before {
            BarrierBefore::TitleBuffers | BarrierBefore::Title => COVERED_TITLE,
            _ if synthetic => COVERED_SYNTHETIC,
            _ => 0,
        };
        if cover == COVERED_TITLE {
            self.cover_kinds |= COVERED_TITLE;
            self.covered_title
                .extend_from_set(&self.prior.intervals, &mut self.merge_scratch);
        } else if cover == COVERED_SYNTHETIC {
            self.cover_kinds |= COVERED_SYNTHETIC;
            self.covered_synthetic
                .extend_from_set(&self.prior.intervals, &mut self.merge_scratch);
        }
        self.prior.intervals = next.intervals.clone();
        self.prior.unknown = next.unknown;
    }
}

/// Returns `true` when every `(lo, hi)` byte interval in `targets` is non-empty (`lo < hi`) and
/// disjoint from both `unflushed_writes` and `next_writes` (sorted, coalesced interval slices).
#[inline]
fn targeted_buffers_disjoint(
    targets: &[(u64, u64)],
    unflushed_writes: &[(u64, u64)],
    next_writes: &[(u64, u64)],
) -> bool {
    !targets.is_empty()
        && targets.iter().all(|&(lo, hi)| {
            lo < hi
                && !overlaps_sorted(unflushed_writes, lo, hi)
                && !overlaps_sorted(next_writes, lo, hi)
        })
}

/// Elide `Title` / `TitleBuffers` barriers when adjacent waves have zero buffer or texture
/// RAW/WAW/WAR conflicts, or when a targeted `TitleBuffers` (`BUFFER_GROUP`) barrier's exact VA
/// ranges are disjoint from all unflushed buffer writes and the next wave's buffer writes (even
/// under read-only `RAW_BINDLESS`, while failing closed on `HARD_UNKNOWN` or direct interval
/// conflicts). Never elides `Aliasing` or `Required` list/synthetic boundaries.
fn plan_title_waves<T: Copy>(
    mode: DependencyMode,
    active: &mut [(T, BarrierBefore)],
    mut add: impl FnMut(&mut Wave, T),
    mut with_targets: impl FnMut(T, &mut dyn FnMut(Option<&[(u64, u64)]>)),
) -> u64 {
    if mode == DependencyMode::Off || !active.iter().any(|&(_, before)| before.is_title()) {
        return 0;
    }
    let mut prior = Wave::default();
    let mut next = Wave::default();
    let mut merge_scratch: Vec<(u64, u64)> = Vec::new();
    let mut prior_elided_wildcard = false;
    let mut prior_elided_targets: Vec<(u64, u64)> = Vec::new();
    let mut start = 0;
    let mut skippable = 0;
    while start < active.len() {
        let mut end = start + 1;
        while end < active.len() && !active[end].1.is_set() {
            end += 1;
        }
        for &(d, _) in &active[start..end] {
            add(&mut next, d);
        }
        next.finish();
        let boundary = active[start].1;
        let can_elide = if start > 0 && boundary.is_title() {
            if prior.can_join(&next) {
                true
            } else if boundary == BarrierBefore::TitleBuffers
                && !prior_elided_wildcard
                && ((prior.unknown | next.unknown) & HARD_UNKNOWN) == 0
                && !prior.intervals.conflicts_with(&next.intervals)
                && !prior.has_texture_conflict(&next)
                && (prior_elided_targets.is_empty()
                    || targeted_buffers_disjoint(
                        &prior_elided_targets,
                        &prior.intervals.writes,
                        &next.intervals.writes,
                    ))
            {
                let mut disjoint = false;
                with_targets(active[start].0, &mut |targets| {
                    if let Some(targets) = targets {
                        disjoint = targeted_buffers_disjoint(
                            targets,
                            &prior.intervals.writes,
                            &next.intervals.writes,
                        );
                    }
                });
                disjoint
            } else {
                false
            }
        } else {
            false
        };
        if can_elide {
            skippable += 1;
            if mode == DependencyMode::Elide {
                active[start].1 = BarrierBefore::None;
            }
            // Only record deferred bindless protection when `prior` (before merging `next`)
            // actually has buffer writes (future bindless RAW) or read-only buffer unknowns
            // (future bindless WAR); exact read-only waves are already checked directly via
            // `prior.intervals.conflicts_with(&next.intervals)` and `prior.has_texture_conflict`.
            let prior_has_ro_buf_unk = (prior.unknown & (RAW_BINDLESS | WHOLE_BUFFER_READ)) != 0;
            let prior_had_deferrable_buf =
                prior_has_ro_buf_unk || !prior.intervals.writes.is_empty();
            if prior_had_deferrable_buf {
                if boundary == BarrierBefore::TitleBuffers {
                    let mut recorded_targets = false;
                    with_targets(active[start].0, &mut |targets| {
                        if let Some(t) = targets
                            && !t.is_empty()
                        {
                            for &(lo, hi) in t {
                                if prior_has_ro_buf_unk
                                    || overlaps_sorted(&prior.intervals.writes, lo, hi)
                                {
                                    prior_elided_targets.push((lo, hi));
                                }
                            }
                            recorded_targets = true;
                        }
                    });
                    if !recorded_targets {
                        prior_elided_wildcard = true;
                    }
                } else {
                    prior_elided_wildcard = true;
                }
            }
            prior
                .intervals
                .extend_from_set(&next.intervals, &mut merge_scratch);
            prior.unknown |= next.unknown;
            prior.merge_tex_from(&next);
        } else {
            prior_elided_wildcard = false;
            prior_elided_targets.clear();
            std::mem::swap(&mut prior, &mut next);
        }
        next.clear();
        start = end;
    }
    skippable
}

/// Cap on safe epoch length so worst-case O(E^2) DAG levelization stays bounded.
const WAVE_DAG_MAX_EPOCH: usize = 512;

#[inline]
fn permute_slice<T: Copy>(slice: &mut [T], order: &[usize], tmp: &mut Vec<T>) {
    tmp.clear();
    tmp.reserve(order.len());
    for &idx in order {
        tmp.push(slice[idx]);
    }
    slice.copy_from_slice(tmp);
}

/// Count intra-epoch barriers in `active[ep_start..ep_end]` that survive Pass 2's read-only
/// barrier elision, so `plan_wave_dag` never trades a Pass-2-elidable barrier for a real boundary
/// barrier (`total_barriers(dag=true) <= total_barriers(dag=false)` strictly).
fn count_effective_epoch_barriers(
    active: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    dispatch_writes_buf: &[bool],
    dispatch_writes_tex: &[bool],
    ep_start: usize,
    ep_end: usize,
) -> usize {
    let mut effective = 0usize;
    let mut owed_buf = false;
    let mut owed_tex = false;
    let mut ws = ep_start;
    while ws < ep_end {
        let mut we = ws + 1;
        while we < ep_end && !active[we].1.is_set() {
            we += 1;
        }
        let w_buf = dispatch_writes_buf[ws..we].iter().any(|&b| b);
        let w_tex = dispatch_writes_tex[ws..we].iter().any(|&t| t);
        let w_reads_tex = active[ws..we].iter().any(|(d, _)| {
            !super::compute_barriers::shader_proven_no_texture_hazard(&d.heap_access)
        });
        if ws > ep_start {
            let ro_elidable = active[ws].1 != BarrierBefore::Aliasing
                && !owed_buf
                && !w_buf
                && !w_tex
                && (!owed_tex || !w_reads_tex);
            if !ro_elidable {
                effective += 1;
            }
            if owed_buf || w_buf {
                owed_buf = false;
            }
            if owed_tex && (w_reads_tex || w_tex) {
                owed_tex = false;
            }
        }
        owed_buf |= w_buf;
        owed_tex |= w_tex;
        ws = we;
    }
    effective
}

/// Returns `true` when a `RAW_BINDLESS` / `WHOLE_BUFFER_READ`-only conflict between `u < v`
/// (`pre_wave[u] < pre_wave[v]`) can be bypassed because every intervening barrier in `(u + 1)..=v`
/// (both surviving `active` and originally `recorded`) is a targeted `TitleBuffers` barrier whose
/// resolved VA targets are strictly disjoint from both `u`'s and `v`'s buffer writes.
#[inline]
fn can_bypass_title_buffers(dag: &WaveDagScratch, ep_start: usize, u: usize, v: usize) -> bool {
    if dag.last_blocking_barrier[v] > u {
        return false;
    }
    let wu = &dag.waves[ep_start + u];
    let wv = &dag.waves[ep_start + v];
    if ((wu.unknown | wv.unknown) & HARD_UNKNOWN) != 0
        || wu.intervals.conflicts_with(&wv.intervals)
        || wu.has_texture_conflict(wv)
    {
        return false;
    }
    let start_idx = dag.tb_entries.partition_point(|&(k, _, _)| k <= u);
    let mut saw_tb = false;
    for &(k, s, e) in &dag.tb_entries[start_idx..] {
        if k > v {
            break;
        }
        saw_tb = true;
        if !targeted_buffers_disjoint(
            &dag.tb_targets[s..e],
            &wu.intervals.writes,
            &wv.intervals.writes,
        ) {
            return false;
        }
    }
    saw_tb
}

/// Epoch-bounded topological wave levelizer (`BAREMETAL_COMPUTE_WAVE_DAG=1`).
///
/// Partitions `active` into safe epochs bounded by hard serial fences (`BarrierBefore::Aliasing`,
/// explicit `BarrierBefore::Required` list boundaries, `HARD_UNKNOWN` / Pass-1 unresolved slots,
/// `unbounded_texture_writes()`, `NonShaderTexWrite::Unresolved`, unresolved `indirect`/`count`
/// argument buffers, and `WAVE_DAG_MAX_EPOCH`). Within each safe epoch, builds the exact hazard
/// DAG using `Wave::can_join` (which includes exact resolved 12B `indirect` and 4B `count` read
/// spans, buffer/typed RAW/WAR/WAW, texture RAW/WAR/WAW, and `RAW_BINDLESS`/`WHOLE_BUFFER_READ`
/// vs buffer writer), preserves pre-DAG barrier-free waves (`pre_wave[u] == pre_wave[v]`), bypasses
/// cross-wave `RAW_BINDLESS` edges proven disjoint by targeted `TitleBuffers` barriers,
/// stable-sorts by `(level[i], original_index)`, and applies the schedule only when effective total
/// barriers strictly decrease (never injecting barriers on untouched fences).
#[allow(clippy::too_many_arguments)]
fn plan_wave_dag<'d, 'r>(
    metal: &Metal,
    active: &mut [(&'d Dispatch<'r, Metal>, BarrierBefore)],
    is_synthetic: &mut [bool],
    dispatch_needs_tex: &mut [bool],
    dispatch_writes_tex: &mut [bool],
    dispatch_non_shader_tex_write: &mut [NonShaderTexWrite],
    dispatch_writes_buf: &mut [bool],
    allow_heap_placed: bool,
    has_buf_2d_tex: bool,
    unbounded_buffers: &mut impl FnMut(&Dispatch<'r, Metal>) -> bool,
    resolve: &impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
    with_targets: &mut impl FnMut(&'d Dispatch<'r, Metal>, &mut dyn FnMut(Option<&[(u64, u64)]>)),
    dag: &mut WaveDagScratch,
) -> u64 {
    let n = active.len();
    if n <= 1 {
        return 0;
    }
    debug_assert_eq!(dag.recorded.len(), n);
    debug_assert_eq!(dag.pass1_unknown.len(), n);
    let trace_dag = trace_compute_wave_dag_enabled();
    if dag.waves.len() < n {
        dag.waves.resize_with(n, Wave::default);
    }
    if trace_dag {
        dag.indirect_spans.resize(n, [(0, 0); 2]);
        dag.indirect_span_len.resize(n, 0);
        dag.pass_writes.clear();
    }
    dag.hard_fence.resize(n, false);
    let mut stats = WaveDagPassStats::default();
    let mut br_diag = BufResolveDiag::default();

    for (i, &(d, _)) in active.iter().enumerate() {
        let w = &mut dag.waves[i];
        w.clear();
        let ub = unbounded_buffers(d)
            || (d.heap_access.reads_typed_buffers && d.heap_access.unbounded_typed_buffers)
            || (has_buf_2d_tex && d.heap_access.unbounded_textures);
        // Safe epochs never cross any `BarrierBefore::Aliasing` boundary, so distinct
        // `MTLHeap`-placed textures within a single epoch cannot legally alias each other
        // (same-root conflicts still produce DAG edges, and Pass 2/3 still preserve
        // `MTLBarrierScope::Textures` + `Device | ResourceAlias`).
        let heap_unk_reason = w.add_with_aliasing_diag(
            metal,
            d,
            ub,
            false,
            true,
            resolve,
            trace_dag.then_some(&mut br_diag),
        );
        let _ = allow_heap_placed;
        w.finish();
        if trace_dag && !w.intervals.writes.is_empty() {
            dag.pass_writes
                .push_slice(&w.intervals.writes, true, false);
        }
        let mut ind_unresolved = false;
        if d.indirect.is_some() || d.count.is_some() {
            let mut ind_len = 0u8;
            for (buf, at, len) in d
                .indirect
                .map(|(b, a)| (b, a, 12u64))
                .into_iter()
                .chain(d.count.map(|(b, a, _)| (b, a, 4u64)))
            {
                let gpu = metal.gpu_address(buf, at);
                if let Some(span) = resolve(gpu, len) {
                    if trace_dag && (ind_len as usize) < 2 {
                        dag.indirect_spans[i][ind_len as usize] = (span.start, span.end);
                        ind_len += 1;
                    }
                } else if !metal.compute_pool_ranges.for_each_resolved(gpu, len, |span| {
                    if trace_dag && (ind_len as usize) < 2 {
                        dag.indirect_spans[i][ind_len as usize] = (span.start, span.end);
                        ind_len += 1;
                    }
                }) {
                    ind_unresolved = true;
                }
            }
            if trace_dag {
                dag.indirect_span_len[i] = ind_len;
            }
        } else if trace_dag {
            dag.indirect_span_len[i] = 0;
        }
        let p1_unk = dag.pass1_unknown[i];
        let hard_unk = (w.unknown & HARD_UNKNOWN) != 0;
        let ub_tex_w = w.unbounded_tex_writes;
        let ns_unres = dispatch_non_shader_tex_write[i] == NonShaderTexWrite::Unresolved;
        let is_fence = p1_unk || hard_unk || ub_tex_w || ns_unres || ind_unresolved;
        dag.hard_fence[i] = is_fence;
        if trace_dag && is_fence {
            if p1_unk {
                stats.hf_pass1_unk += 1;
            }
            if hard_unk {
                stats.hf_hard_unk += 1;
                if (w.unknown & WHOLE_BUFFER) != 0 {
                    stats.hf_whole_buf += 1;
                }
                if (w.unknown & HEAP_UNKNOWN) != 0 {
                    stats.hf_heap_unk += 1;
                    match heap_unk_reason {
                        Some(HeapUnkReason::Incomp) => stats.hu_incomp += 1,
                        Some(HeapUnkReason::Bounds) => stats.hu_bounds += 1,
                        Some(HeapUnkReason::PoolPairs) => stats.hu_pool_pairs += 1,
                        Some(HeapUnkReason::SlotOob) => stats.hu_slot_oob += 1,
                        Some(HeapUnkReason::EffWords) => stats.hu_eff_words += 1,
                        Some(HeapUnkReason::BufResolve) => stats.hu_buf_resolve += 1,
                        Some(HeapUnkReason::TexId) => stats.hu_tex_id += 1,
                        Some(HeapUnkReason::TypedResolve) => stats.hu_typed_resolve += 1,
                        Some(HeapUnkReason::Indirect) => stats.hu_indirect += 1,
                        None => {}
                    }
                }
                if (w.unknown & ALL_WRITES) != 0 {
                    stats.hf_all_writes += 1;
                }
            }
            if ub_tex_w {
                stats.hf_ub_tex_w += 1;
            }
            if ns_unres {
                stats.hf_nonshader_unres += 1;
            }
            if ind_unresolved {
                stats.hf_ind_unres += 1;
            }
        }
    }
    if trace_dag {
        stats.br_meta_hi = br_diag.br_meta_hi;
        stats.br_past_end = br_diag.br_past_end;
        stats.br_no_pool = br_diag.br_no_pool;
    }
    if trace_dag && !dag.pass_writes.writes.is_empty() {
        dag.pass_writes.normalize();
        for i in 0..n {
            let ind_len = dag.indirect_span_len[i] as usize;
            if ind_len > 0
                && dag.indirect_spans[i][..ind_len]
                    .iter()
                    .any(|&(s, e)| overlaps_sorted(&dag.pass_writes.writes, s, e))
            {
                stats.hf_ind_written += 1;
            }
        }
    }

    let mut tmp_active: Vec<(&'d Dispatch<'r, Metal>, BarrierBefore)> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        if dag.hard_fence[pos] {
            stats.hard_fences += 1;
            pos += 1;
            continue;
        }
        let ep_start = pos;
        let mut ep_end = pos + 1;
        let limit = (ep_start + WAVE_DAG_MAX_EPOCH).min(n);
        while ep_end < limit
            && !dag.hard_fence[ep_end]
            && !matches!(
                dag.recorded[ep_end],
                BarrierBefore::Aliasing | BarrierBefore::Required
            )
        {
            ep_end += 1;
        }
        let len = ep_end - ep_start;
        pos = ep_end;
        if len < 2 {
            stats.ep_too_small += 1;
            continue;
        }
        let before_barriers = count_effective_epoch_barriers(
            active,
            dispatch_writes_buf,
            dispatch_writes_tex,
            ep_start,
            ep_end,
        );
        if before_barriers == 0 {
            stats.ep_no_saving += 1;
            continue;
        }
        // Precompute pre-DAG concurrent wave IDs and intervening `TitleBuffers` target ranges
        // once per epoch so `plan_wave_dag` preserves every Pass-1 / `plan_title_waves` elision
        // and bypasses cross-wave `RAW_BINDLESS` edges proven disjoint by targeted `TitleBuffers`.
        dag.pre_wave.clear();
        dag.last_blocking_barrier.clear();
        dag.tb_targets.clear();
        dag.tb_entries.clear();
        dag.pre_wave.push(0);
        dag.last_blocking_barrier.push(0);
        let mut wave_id = 0u32;
        let mut last_blocking = 0usize;
        for k in 1..len {
            let cur = active[ep_start + k].1;
            let rec = dag.recorded[ep_start + k];
            if cur.is_set() {
                wave_id += 1;
            }
            dag.pre_wave.push(wave_id);
            if cur.is_set() || rec.is_set() {
                if rec == BarrierBefore::TitleBuffers
                    && (cur == BarrierBefore::TitleBuffers || cur == BarrierBefore::None)
                {
                    let mut recorded_tb = false;
                    with_targets(active[ep_start + k].0, &mut |targets| {
                        if let Some(t) = targets
                            && !t.is_empty()
                        {
                            let s = dag.tb_targets.len();
                            dag.tb_targets.extend_from_slice(t);
                            dag.tb_entries.push((k, s, dag.tb_targets.len()));
                            recorded_tb = true;
                        }
                    });
                    if !recorded_tb {
                        last_blocking = k;
                    }
                } else {
                    last_blocking = k;
                }
            }
            dag.last_blocking_barrier.push(last_blocking);
        }

        dag.levels.clear();
        dag.levels.resize(len, 0);
        let mut max_level = 0u32;
        for v in 1..len {
            let mut lvl = 0u32;
            let wv = &dag.waves[ep_start + v];
            // Reverse scan hits recent high-level producers first so `cand <= lvl` and
            // `lvl > max_level` prune the vast majority of pairs on wide epochs.
            for u in (0..v).rev() {
                let cand = dag.levels[u] + 1;
                if cand <= lvl {
                    continue;
                }
                if dag.pre_wave[u] == dag.pre_wave[v] {
                    if trace_dag && !dag.waves[ep_start + u].can_join(wv) {
                        stats.dag_prewave_preserved += 1;
                    }
                    continue;
                }
                if !dag.waves[ep_start + u].can_join(wv) {
                    if can_bypass_title_buffers(dag, ep_start, u, v) {
                        if trace_dag {
                            stats.dag_tb_bypass += 1;
                        }
                        continue;
                    }
                    lvl = cand;
                    if lvl > max_level {
                        break;
                    }
                }
            }
            dag.levels[v] = lvl;
            if lvl > max_level {
                max_level = lvl;
            }
        }
        let after_barriers = max_level as usize;
        let need_start_barrier = ep_start > 0 && !active[ep_start].1.is_set();
        let need_end_barrier = ep_end < n && !active[ep_end].1.is_set();
        let extra_boundary = usize::from(need_start_barrier) + usize::from(need_end_barrier);
        if after_barriers + extra_boundary >= before_barriers {
            stats.ep_no_saving += 1;
            continue;
        }
        dag.order.clear();
        dag.order.extend(0..len);
        dag.order.sort_by_key(|&i| (dag.levels[i], i));
        debug_assert_eq!(dag.order[0], 0);

        tmp_active.clear();
        tmp_active.reserve(len);
        for &idx in &dag.order {
            tmp_active.push(active[ep_start + idx]);
        }
        active[ep_start..ep_end].copy_from_slice(&tmp_active);
        permute_slice(&mut is_synthetic[ep_start..ep_end], &dag.order, &mut dag.tmp_bool);
        permute_slice(&mut dispatch_needs_tex[ep_start..ep_end], &dag.order, &mut dag.tmp_bool);
        permute_slice(&mut dispatch_writes_tex[ep_start..ep_end], &dag.order, &mut dag.tmp_bool);
        permute_slice(
            &mut dispatch_non_shader_tex_write[ep_start..ep_end],
            &dag.order,
            &mut dag.tmp_non_shader_tex_write,
        );
        permute_slice(&mut dispatch_writes_buf[ep_start..ep_end], &dag.order, &mut dag.tmp_bool);
        permute_slice(&mut dag.recorded[ep_start..ep_end], &dag.order, &mut dag.tmp_recorded);

        if ep_start == 0 {
            active[0].1 = BarrierBefore::None;
            is_synthetic[0] = false;
        } else if need_start_barrier {
            active[ep_start].1 = if dag.recorded[ep_start].is_set() {
                dag.recorded[ep_start]
            } else {
                BarrierBefore::Required
            };
            is_synthetic[ep_start] = false;
        }
        let mut g_start = 0usize;
        while g_start < len {
            let g_level = dag.levels[dag.order[g_start]];
            let mut g_end = g_start + 1;
            while g_end < len && dag.levels[dag.order[g_end]] == g_level {
                g_end += 1;
            }
            if g_start > 0 {
                let max_rec = dag.recorded[ep_start + g_start..ep_start + g_end]
                    .iter()
                    .copied()
                    .fold(BarrierBefore::None, BarrierBefore::max);
                if max_rec.is_set() {
                    active[ep_start + g_start].1 = max_rec;
                    is_synthetic[ep_start + g_start] = false;
                } else {
                    active[ep_start + g_start].1 = BarrierBefore::Required;
                    is_synthetic[ep_start + g_start] = true;
                }
            }
            for m in (g_start + 1)..g_end {
                active[ep_start + m].1 = BarrierBefore::None;
                is_synthetic[ep_start + m] = false;
            }
            g_start = g_end;
        }
        if need_end_barrier {
            active[ep_end].1 = if dag.recorded[ep_end].is_set() {
                dag.recorded[ep_end]
            } else {
                BarrierBefore::Required
            };
            is_synthetic[ep_end] = false;
        }

        let net_saved = before_barriers - after_barriers - extra_boundary;
        stats.barriers_saved += net_saved as u64;
        stats.epochs_scheduled += 1;
        stats.barriers_before += before_barriers as u64;
        stats.barriers_after += (after_barriers + extra_boundary) as u64;
    }
    if trace_dag {
        record_wave_dag_stats(&stats);
    }
    stats.barriers_saved
}

fn plan_waves<T: Copy>(
    mode: DependencyMode,
    active: &mut [(T, BarrierBefore)],
    synthetic: &[(usize, u16)],
    trace: bool,
    mut add: impl FnMut(&mut Wave, T),
) -> u64 {
    if synthetic.is_empty() {
        return 0;
    }
    let mut prior = Wave::default();
    let mut next = Wave::default();
    let mut history = History::default();
    let mut merge_scratch: Vec<(u64, u64)> = Vec::new();
    let mut candidates = synthetic.iter().peekable();
    let mut start = 0;
    let mut dropped = 0;
    while start < active.len() {
        let mut end = start + 1;
        while end < active.len() && !active[end].1.is_set() {
            end += 1;
        }
        let candidate = candidates.next_if(|&&(at, _)| at == start);
        add(&mut next, active[start].0);
        if trace && let Some(&(_, legacy)) = candidate {
            next.finish();
            record(history.classify(&next.intervals, next.unknown, legacy));
        }
        for &(d, _) in &active[start + 1..end] {
            add(&mut next, d);
        }
        next.finish();
        if trace {
            history.advance(&next, active[start].1, candidate.is_some());
        }
        if mode != DependencyMode::Off && candidate.is_some() && prior.can_join(&next) {
            dropped += 1;
            if mode == DependencyMode::Elide {
                active[start].1 = BarrierBefore::None;
            }
            prior
                .intervals
                .extend_from_set(&next.intervals, &mut merge_scratch);
            prior.unknown |= next.unknown;
            prior.merge_tex_from(&next);
        } else {
            std::mem::swap(&mut prior, &mut next);
        }
        next.clear();
        start = end;
    }
    dropped
}

fn record(flags: u16) {
    for (flag, metric) in [
        (RAW, Metric::ComputeHazardRaw),
        (WAW, Metric::ComputeHazardWaw),
        (WAR, Metric::ComputeHazardWar),
        (IDENTICAL, Metric::ComputeHazardIdentical),
        (PARTIAL, Metric::ComputeHazardPartial),
        (WHOLE_BUFFER | WHOLE_BUFFER_READ, Metric::ComputeHazardWholeBuffer),
        (HEAP_UNKNOWN, Metric::ComputeHazardHeapUnknown),
        (ALL_WRITES, Metric::ComputeHazardAllWrites),
        (RAW_BINDLESS, Metric::ComputeHazardRawBindless),
        (SAME_PIPELINE, Metric::ComputeHazardSamePipeline),
        (COVERED_SYNTHETIC, Metric::ComputeHazardCoveredSynthetic),
        (COVERED_TITLE, Metric::ComputeHazardCoveredTitle),
        (EXACT, Metric::ComputeHazardExact),
        (CONSERVATIVE, Metric::ComputeHazardConservative),
    ] {
        if flags & flag != 0 {
            frame_time::count(metric, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BarrierBefore::{None, Required, Title};

    fn span(start: u64, end: u64, writes: bool) -> Access {
        Access {
            start,
            end,
            writes,
            pool_pairs: false,
        }
    }

    fn check(
        mode: DependencyMode,
        boundaries: &[BarrierBefore],
        synthetic: &[usize],
        accesses: &[(Access, u16)],
    ) -> (u64, Vec<BarrierBefore>) {
        let mut active: Vec<_> = boundaries.iter().copied().enumerate().collect();
        let synthetic: Vec<_> = synthetic.iter().map(|&index| (index, 0)).collect();
        let dropped = plan_waves(mode, &mut active, &synthetic, false, |wave, index| {
            let (access, unknown) = accesses[index];
            wave.push_span(access, false);
            wave.unknown |= unknown;
        });
        (
            dropped,
            active.into_iter().map(|(_, before)| before).collect(),
        )
    }

    #[test]
    fn guest_heap_dispatch_without_guest_slots_joins_wave() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        heap.guest.pairs.set(Some((8, 16)));
        let library = metal.dev.newLibraryWithSource_options_error(
            &NSString::from_str("kernel void no_work() {}"), Option::None,
        ).unwrap();
        let function = library.newFunctionWithName(&NSString::from_str("no_work")).unwrap();
        let pipeline = crate::metal::Pipeline(
            metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(), Option::None, true, false, Option::None,
        );
        let pipeline2 = crate::metal::Pipeline(
            metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(), Option::None, true, false, Option::None,
        );
        let ranges = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let dispatch = || Dispatch {
            pipeline: &pipeline,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                reads_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: Some(Vec::new()),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mut dispatches = [dispatch(), dispatch()];
        dispatches[1].pipeline = &pipeline2;
        let mut wave = Wave::default();
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);
        wave.add(&metal, &dispatches[0], false, false, &resolve);
        wave.finish();
        assert!(wave.can_join(&wave));
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, None);
        // A resolved guest slot with disjoint ranges still joins without a barrier.
        let pool_a = metal.host_buffer(65536).unwrap();
        let pool_b = metal.host_buffer(65536).unwrap();
        let ranges_0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let ranges_1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        heap.guest.set_resolved(0, metal.gpu_address(&pool_a.0, pool_a.1), 64);
        heap.guest.set_resolved(1, metal.gpu_address(&pool_b.0, pool_b.1), 64);
        dispatches[0].heap_access.ranges = &ranges_0;
        dispatches[1].heap_access.ranges = &ranges_1;
        dispatches[1].heap_access.guest_descriptors = true;
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, None);

        // An overlapping resolved guest slot triggers an exact hazard barrier.
        heap.guest.set_resolved(1, metal.gpu_address(&pool_a.0, pool_a.1) + 32, 64);
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, Required);

        // An unresolved guest slot falls back to a conservative barrier, and CPU write clears it.
        heap.guest.set_resolved(1, metal.gpu_address(&pool_b.0, pool_b.1), 64);
        heap.guest.set_resolved(0, crate::gfx::guest::UNKNOWN_SLOT.0, crate::gfx::guest::UNKNOWN_SLOT.1);
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, Required);
        metal.write_buffer(&heap, 0, &pool_a.0, pool_a.1, 64);
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, None);
    }

    #[test]
    fn compute_hazards_keep_329_style_raw_overlap_and_other_write_conflicts() {
        let write = span(100, 160, true);
        let read = span(120, 160, false);
        let baseline = [None, Required];
        for pair in [[write, read], [read, write], [write, write]] {
            assert_eq!(
                check(
                    DependencyMode::Elide,
                    &baseline,
                    &[1],
                    &pair.map(|a| (a, 0))
                ),
                (0, baseline.to_vec())
            );
        }
        assert_eq!(write.classify(read), RAW | PARTIAL);
        assert_eq!(read.classify(write), WAR | PARTIAL);
        assert_eq!(write.classify(write), WAW | IDENTICAL);
        assert_eq!(read.classify(read), 0);
    }

    #[test]
    fn compute_hazards_off_verify_and_elide_use_the_same_baseline() {
        let baseline = [None, Required, Required, Title, Required];
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), 0),
            (span(132, 136, false), 0),
            (span(110, 114, false), 0),
            (span(110, 114, false), 0),
        ];
        assert_eq!(
            check(DependencyMode::Off, &baseline, &[1, 2, 4], &ranges),
            (0, baseline.to_vec())
        );
        assert_eq!(
            check(DependencyMode::Verify, &baseline, &[1, 2, 4], &ranges),
            (2, baseline.to_vec())
        );
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2, 4], &ranges),
            (2, vec![None, None, Required, Title, None])
        );
    }

    #[test]
    fn compute_hazards_check_later_dispatches_and_previously_joined_waves() {
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), 0),
            (span(140, 160, true), 0),
            // An indirect record read by the next wave's batched gate.
            (span(100, 112, false), 0),
        ];
        assert_eq!(
            check(
                DependencyMode::Elide,
                &[None, Required, Required, None],
                &[1, 2],
                &ranges
            ),
            (1, vec![None, None, Required, None])
        );
    }

    #[test]
    fn compute_hazards_keep_unknown_and_required_boundaries() {
        let baseline = [None, Required, Required, Required];
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), RAW_BINDLESS),
            (span(140, 160, true), 0),
            (span(160, 180, true), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (0, baseline.to_vec())
        );
    }

    #[test]
    fn compute_hazards_distinguish_pending_and_covered_accesses() {
        let wave = |a: Access| {
            let mut w = Wave::default();
            w.push_span(a, false);
            w.finish();
            w
        };
        let set_of = |a: Access| {
            let mut s = IntervalSet::default();
            s.push(a.start, a.end, a.writes);
            s.normalize();
            s
        };
        let mut history = History::default();
        let write = span(100, 120, true);
        let read = span(110, 120, false);
        history.advance(&wave(write), None, false);
        assert_eq!(history.classify(&set_of(read), 0, RAW), RAW | EXACT);
        history.advance(&wave(span(120, 140, true)), Title, false);
        assert_eq!(
            history.classify(&set_of(read), 0, RAW),
            RAW | COVERED_TITLE | CONSERVATIVE
        );
        history.advance(&wave(write), Required, true);
        assert_eq!(
            history.classify(&set_of(span(120, 140, false)), 0, RAW),
            RAW | COVERED_SYNTHETIC | CONSERVATIVE
        );
    }

    /// Reference O(W * N) quadratic conflict check for differential testing.
    fn conflicts_reference(prior: &[Access], next: &[Access]) -> bool {
        next.iter().any(|n| prior.iter().any(|p| p.conflicts(*n)))
    }

    #[test]
    fn interval_set_matches_quadratic_reference_across_overlapping_adjacent_and_aliased_spans() {
        let mut seed = 0x517cc1b727220a95u64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Explicit boundary cases: adjacent, 1-byte, identical, nested, aliased, read/read.
        let edge_cases: &[(&[Access], &[Access], bool)] = &[
            // Adjacent intervals [10, 20) + [20, 30) coalesced to [10, 30) must NOT conflict with [30, 40) or [0, 10).
            (&[span(10, 20, true), span(20, 30, true)], &[span(30, 40, false), span(0, 10, true)], false),
            // Overlapping across the coalesced seam [19, 21) DOES conflict.
            (&[span(10, 20, true), span(20, 30, true)], &[span(19, 21, false)], true),
            // Coalesced read [10, 20) + [20, 30) conflicts with write [25, 26) (WAR) but not read [15, 25).
            (&[span(10, 20, false), span(20, 30, false)], &[span(15, 25, false)], false),
            (&[span(10, 20, false), span(20, 30, false)], &[span(25, 26, true)], true),
            // Aliased identical intervals (two descriptors pointing at the same address).
            (&[span(1000, 1064, false), span(1000, 1064, true)], &[span(1032, 1033, false)], true),
            // Single-byte touching boundaries.
            (&[span(50, 51, true)], &[span(49, 50, true), span(51, 52, true)], false),
            (&[span(50, 51, true)], &[span(50, 51, false)], true),
        ];
        for (idx, &(prior, next, expected)) in edge_cases.iter().enumerate() {
            assert_eq!(conflicts_reference(prior, next), expected, "edge case {idx} reference");
            let mut ps = IntervalSet::default();
            for &a in prior {
                ps.push(a.start, a.end, a.writes);
            }
            ps.normalize();
            let mut ns = IntervalSet::default();
            for &a in next {
                ns.push(a.start, a.end, a.writes);
            }
            ns.normalize();
            assert_eq!(ps.conflicts_with(&ns), expected, "edge case {idx} interval set");
        }

        // Randomized multi-step wave simulation comparing O((W+N) log W) against O(W*N) reference.
        let mut scratch = Vec::new();
        let mut conflicts_seen = 0usize;
        let mut disjoint_seen = 0usize;
        for _trial in 0..400 {
            let mut wave_ref: Vec<Access> = Vec::new();
            let mut wave_set = IntervalSet::default();
            // Restrict address pool so overlapping, adjacent, and aliased spans occur frequently.
            let base = (rng() % 8) * 1024;
            for _step in 0..16 {
                let count = (rng() % 12) as usize;
                let mut next_ref = Vec::with_capacity(count);
                let mut next_set = IntervalSet::default();
                for _ in 0..count {
                    let off = (rng() % 64) * 4;
                    let len = ((rng() % 8) + 1) * 4;
                    let writes = (rng() & 3) == 0;
                    let a = span(base + off, base + off + len, writes);
                    next_ref.push(a);
                    next_set.push(a.start, a.end, a.writes);
                }
                next_set.normalize();
                let ref_conflict = conflicts_reference(&wave_ref, &next_ref);
                let fast_conflict = wave_set.conflicts_with(&next_set);
                assert_eq!(fast_conflict, ref_conflict, "O((W+N) log W) diverged from O(W*N)");
                if fast_conflict {
                    conflicts_seen += 1;
                    wave_ref.clear();
                    wave_set.clear();
                } else {
                    disjoint_seen += 1;
                }
                wave_ref.extend_from_slice(&next_ref);
                wave_set.extend_from_set(&next_set, &mut scratch);
            }
        }
        assert!(conflicts_seen > 200 && disjoint_seen > 200);
    }

    #[test]
    fn fast_title_va_decoder_and_range_memo_match_gpu_resolution() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{
            CONSTANT_DWORD3, GuestCompactEntry, buffer_dword3, buffer_words,
        };
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        // Direct V# unit checks: CBV (unit=16), raw (unit=1), structured (unit=stride), invalid bounds.
        let addr_a = 0x10_0000_0000u64;
        let addr_b = 0x10_0001_0000u64;
        let v_raw = buffer_words(addr_a + 64, 0, 128, buffer_dword3(true));
        let v_struct = buffer_words(addr_b + 32, 24, 4, buffer_dword3(false));
        let v_cbv = buffer_words(addr_a + 256, 16, 3, CONSTANT_DWORD3);
        assert_eq!(crate::gfx::guest::decode_vsharp_title_va(v_raw), Some((addr_a + 64, addr_a + 192)));
        assert_eq!(crate::gfx::guest::decode_vsharp_title_va(v_struct), Some((addr_b + 32, addr_b + 128)));
        assert_eq!(crate::gfx::guest::decode_vsharp_title_va(v_cbv), Some((addr_a + 256, addr_a + 304)));
        assert_eq!(crate::gfx::guest::decode_vsharp_title_va([0; 4]), Option::None);
        assert_eq!(
            crate::gfx::guest::decode_vsharp_title_va(buffer_words(addr_a, 0, 0, buffer_dword3(true))),
            Option::None
        );
        // > 40-bit overflow returns None.
        assert_eq!(
            crate::gfx::guest::decode_vsharp_title_va(buffer_words((1u64 << 40) - 8, 0, 16, buffer_dword3(true))),
            Option::None
        );

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        const PAGE: usize = 1 << 16;
        const FIRST: u32 = 8;
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (dummy_table, _) = metal.host_buffer(4096 * 4).unwrap();
        // Stage raw V# descriptors (zeroed page table proves title-VA fast path touches no page table!).
        let entries = [
            GuestCompactEntry { index: 0, v: buffer_words(addr_a, 0, 64, buffer_dword3(true)) },
            GuestCompactEntry { index: 1, v: buffer_words(addr_a + 64, 0, 64, buffer_dword3(true)) },
            GuestCompactEntry { index: 2, v: buffer_words(addr_a + 32, 0, 64, buffer_dword3(true)) },
        ];
        heap.guest
            .stage_entries_compact(&entries, 2, &dummy_table.buf, FIRST, FIRST + 8);
        heap.guest.set_va_aliases(false);

        let library = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str("kernel void no_work() {}"), Option::None)
            .unwrap();
        let function = library.newFunctionWithName(&NSString::from_str("no_work")).unwrap();
        let pipeline = crate::metal::Pipeline(
            metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(),
            Option::None,
            true,
            false,
            Option::None,
        );
        let pipeline2 = crate::metal::Pipeline(
            metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(),
            Option::None,
            true,
            false,
            Option::None,
        );
        let r0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let r2 = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let mk = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: true,
                buffer_only: true,
                writes_textures: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                reads_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: Some(Vec::new()),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        // Dispatch 0 writes [0,64), Dispatch 1 reads adjacent [64,128) (no hazard!),
        // Dispatch 2 reads [64,128) again (memo hit!), Dispatch 3 reads overlapping [32,96) (RAW hazard!).
        let mut dispatches = [
            mk(&pipeline, &r0),
            mk(&pipeline2, &r1),
            mk(&pipeline, &r1),
            mk(&pipeline2, &r2),
        ];
        let (planned, memo) = plan_with_memo(&metal, &dispatches, true, true);
        assert_eq!(planned[1].1, None, "adjacent [0,64) and [64,128) do not conflict in title-VA fast path");
        assert_eq!(planned[2].1, None, "repeated read [64,128) does not conflict");
        assert_eq!(planned[3].1, Required, "overlapping [0,64) and [32,96) triggers RAW barrier");
        assert!(memo.hits >= 1, "repeated (heap, range) hit the pass memo");
        assert_eq!(memo.misses, 3, "only the 3 distinct (heap, range) spans were decoded");
        let planned_barriers: Vec<_> = planned.iter().map(|(_, b)| *b).collect();

        // Verify the same barrier decisions when resolved through a real page table (aliased / GPU-VA path).
        let pool_a = crate::mem::Region::new(PAGE, Option::None).unwrap();
        let a = metal.wrap_title_memory(pool_a.ptr, PAGE).unwrap();
        let pair_a = FIRST + 2;
        metal.write_buffer(&heap, pair_a as usize, &a, a.base, PAGE as u32);
        let mut table_words = vec![0u32; 4096 + 2 * 8192];
        for entry in table_words[4096..].chunks_exact_mut(2) {
            entry[0] = FIRST;
        }
        table_words[(addr_a >> 28) as usize] = 1;
        let at = 4096 + 2 * ((1usize << 12) | ((addr_a >> 16) as usize & 0xfff));
        table_words[at..at + 2].copy_from_slice(&[pair_a, addr_a as u32]);
        let (real_table, table_ptr) = metal.host_buffer(table_words.len() * 4).unwrap();
        // SAFETY: table buffer holds all `table_words`.
        unsafe {
            table_ptr
                .cast::<u32>()
                .copy_from_nonoverlapping(table_words.as_ptr(), table_words.len());
        }
        heap.guest
            .stage_entries_compact(&entries, 2, &real_table.buf, FIRST, FIRST + 8);
        heap.guest.set_va_aliases(true);
        for d in &mut dispatches {
            d.heap_access.va_aliases = true;
        }
        let (planned_gpu, memo_gpu) = plan_with_memo(&metal, &dispatches, true, true);
        assert_eq!(
            planned_barriers,
            planned_gpu.iter().map(|(_, b)| *b).collect::<Vec<_>>(),
            "title-VA fast path matches GPU-VA page-table resolution"
        );
        assert!(memo_gpu.hits >= 1);
    }

    #[test]
    fn unresolved_non_empty_guest_vsharp_sets_heap_unknown_and_keeps_raw_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let addr_a = 0x1000_0000u64;
        // Slot 0 & 1: non-empty raw V# whose page-table lookup fails (zeroed table);
        // Slot 2: genuinely null/zero-size V#.
        let entries = [
            GuestCompactEntry { index: 0, v: buffer_words(addr_a, 0, 64, buffer_dword3(true)) },
            GuestCompactEntry { index: 1, v: buffer_words(addr_a + 32, 0, 64, buffer_dword3(true)) },
            GuestCompactEntry { index: 2, v: [0; 4] },
        ];
        heap.guest
            .stage_entries_compact(&entries, 2, &empty_table.buf, 8, 16);

        // Non-empty unresolvable V# must resolve as `Some(None)` (unknown), never `Some(Some((0, 0)))`.
        assert_eq!(heap.guest.lookup_or_resolve(heap.buf(), 0), Some(Option::None));
        // Repeated lookup hits the cached `flag = 1` entry and still returns `Some(None)`.
        assert_eq!(heap.guest.lookup_or_resolve(heap.buf(), 0), Some(Option::None));
        // Genuinely empty V# still resolves to `Some(Some((0, 0)))`.
        assert_eq!(heap.guest.lookup_or_resolve(heap.buf(), 2), Some(Some((0, 0))));

        let r0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let mk = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: true,
                buffer_only: true,
                writes_textures: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: true,
                reads_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let dispatches = [mk(&p1, &r0), mk(&p2, &r1)];
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);
        let mut wave = Wave::default();
        wave.add(&metal, &dispatches[0], false, false, &resolve);
        assert_ne!(
            wave.unknown & HEAP_UNKNOWN,
            0,
            "unresolved non-empty guest V# must mark HEAP_UNKNOWN"
        );
        let (planned, _) = plan_with_mode(
            &metal,
            &dispatches,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            resolve,
        );
        assert_eq!(
            planned.active[1].1, Required,
            "COMPUTE_EXACT_HAZARDS=1 must never elide a barrier over an unresolved guest V#"
        );
    }

    fn make_test_pipelines(metal: &Metal) -> (crate::metal::Pipeline, crate::metal::Pipeline) {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str("kernel void no_work() {}"),
                Option::None,
            )
            .unwrap();
        let function = library
            .newFunctionWithName(&NSString::from_str("no_work"))
            .unwrap();
        let p1 = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            Option::None,
            true,
            false,
            Option::None,
        );
        let p2 = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            Option::None,
            true,
            false,
            Option::None,
        );
        (p1, p2)
    }

    fn pool_resolver(
        buffers: &[&crate::gfx::Buffer],
    ) -> impl Fn(u64, u64) -> Option<std::ops::Range<u64>> + use<> {
        let entries: Vec<(u64, u64, u64)> = buffers
            .iter()
            .map(|b| {
                let gpu = b.buf.gpuAddress();
                (gpu, gpu + b.len as u64, b.base as u64)
            })
            .collect();
        move |gpu: u64, len: u64| {
            if len == 0 {
                return Option::None;
            }
            for &(base, end, backing) in &entries {
                if gpu >= base && gpu.checked_add(len)? <= end {
                    let start = backing.checked_add(gpu - base)?;
                    return Some(start..start.checked_add(len)?);
                }
            }
            Option::None
        }
    }

    #[test]
    fn unbounded_textures_only_allows_elision_while_unbounded_buffers_forces_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // Slots 4 and 5 hold disjoint slices of the same pool; legacy pool_pairs range [4..6)
        // causes a false synthetic WAW conflict unless exact hazard tracking elides it.
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        let resolve = pool_resolver(&[&pool]);

        let pool_pair_write = [HeapRange {
            start: 4,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }];
        let mk = |pipe, root_slot, all_stages| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &pool_pair_write,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                ..HeapAccess::default()
            },
            root_heap_views: Some(vec![(root_slot, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        // Dispatch 1 has unbounded bindless stage (`all_stages = 1`) with disjoint exact buffer slot 5.
        let disjoint = [mk(&p1, 4, 0), mk(&p2, 5, 1)];
        // Texture-only unbounded reads (`unbounded_buffers = false`): safe to elide synthetic barrier.
        let (planned_tex_only, _) = plan_with_mode(
            &metal,
            &disjoint,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned_tex_only.active[1].1, None,
            "unbounded texture-only bindless reads must not block buffer hazard elision"
        );
        // Unbounded buffer reads (`unbounded_buffers = true`): MUST keep barrier (`RAW_BINDLESS`).
        let (planned_buf_bindless, _) = plan_with_mode(
            &metal,
            &disjoint,
            true,
            true,
            DependencyMode::Elide,
            |d| d.heap_access.all_stages != 0,
            &resolve,
        );
        assert_eq!(
            planned_buf_bindless.active[1].1, Required,
            "unbounded buffer bindless reads must conservatively keep the barrier"
        );
        // True overlapping buffer hazard MUST keep barrier even when `unbounded_buffers = false`.
        let overlapping = [mk(&p1, 4, 0), mk(&p2, 4, 1)];
        let (planned_overlap, _) = plan_with_mode(
            &metal,
            &overlapping,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned_overlap.active[1].1, Required,
            "overlapping exact buffers must never be elided"
        );
    }

    #[test]
    fn read_only_textures_with_exact_buffer_slots_do_not_bail_to_heap_unknown() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off_b = unsafe { base.add(256) };
        let off_tex = unsafe { base.add(4096) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);

        // Slot 0: normal non-buffer-backed MTLTexture.
        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);

        // Slot 1: buffer-backed texture (`create_texture_over_memory`) aliasing `pool`.
        let buf_tex = metal
            .create_texture_over_memory(&pool, off_tex, &TextureDesc::d2(Format::Rgba8Unorm, 16, 16), 256)
            .unwrap();
        metal.write_texture(&heap, 1, &buf_tex, 0.0);

        // Slot 2: typed buffer view (`TypeTextureBuffer`) over `pool` at offset 256 (64 bytes).
        assert!(metal.write_typed_buffer(&heap, 2, &pool, off_b, 64, Format::R32Float, false));

        let resolve = pool_resolver(&[&pool]);

        // Both dispatches bind read-only MTLTexture SRV (slot 0) + legacy pool_pairs [4..6),
        // narrowed to disjoint exact buffer slots 4 and 5, with `buffer_only = false`.
        let ro_tex_and_pair = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: true,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let mk = |pipe, ranges, roots| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                ..HeapAccess::default()
            },
            root_heap_views: roots,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let dispatches = [
            mk(&p1, &ro_tex_and_pair, Some(vec![(4, true)])),
            mk(&p2, &ro_tex_and_pair, Some(vec![(5, true)])),
        ];
        let mut wave = Wave::default();
        wave.add(&metal, &dispatches[0], false, false, &resolve);
        assert_eq!(
            wave.unknown, 0,
            "read-only non-buffer MTLTexture must not bail to HEAP_UNKNOWN"
        );
        let (planned, _) = plan_with_mode(
            &metal,
            &dispatches,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned.active[1].1, None,
            "disjoint buffers alongside read-only MTLTexture SRV must elide synthetic barrier"
        );

        // Writable KnownRoot texture UAV: no HEAP_UNKNOWN (cannot alias pool buffers), but
        // same-root texture RAW vs a later SRV must keep the synthetic barrier via tex tracking.
        let rw_tex_and_pair = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: true,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let rw_dispatches = [
            mk(&p1, &rw_tex_and_pair, Some(vec![(4, true)])),
            mk(&p2, &ro_tex_and_pair, Some(vec![(5, true)])),
        ];
        let mut rw_wave = Wave::default();
        rw_wave.add(&metal, &rw_dispatches[0], false, false, &resolve);
        assert_eq!(
            rw_wave.unknown & HEAP_UNKNOWN,
            0,
            "writable KnownRoot texture UAV must not poison HEAP_UNKNOWN"
        );
        assert!(
            !rw_wave.tex_writes.is_empty(),
            "writable KnownRoot texture must be tracked for plan_waves can_join"
        );
        let (planned_rw, _) = plan_with_mode(
            &metal,
            &rw_dispatches,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned_rw.active[1].1,
            Required,
            "same-root texture RAW must keep barrier despite disjoint buffers"
        );

        // Buffer-backed texture (`create_texture_over_memory`, slot 1) MUST conservatively set HEAP_UNKNOWN.
        let buf_tex_and_pair = [
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: true,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let buf_tex_dispatches = [
            mk(&p1, &ro_tex_and_pair, Some(vec![(4, true)])),
            mk(&p2, &buf_tex_and_pair, Some(vec![(5, true)])),
        ];
        let mut bt_wave = Wave::default();
        bt_wave.add(&metal, &buf_tex_dispatches[1], false, false, &resolve);
        assert_ne!(
            bt_wave.unknown & HEAP_UNKNOWN,
            0,
            "buffer-backed texture must conservatively set HEAP_UNKNOWN"
        );
        let (planned_bt, _) = plan_with_mode(
            &metal,
            &buf_tex_dispatches,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_bt.active[1].1, Required);

        // Typed buffer view (slot 2 = [off_b, 64)) tracks exact byte range without HEAP_UNKNOWN.
        let typed_range = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: false,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let typed_disjoint = [
            mk(&p1, &ro_tex_and_pair, Some(vec![(4, true)])),
            mk(&p2, &typed_range, Some(vec![(5, false)])),
        ];
        let mut typed_wave = Wave::default();
        typed_wave.add(&metal, &typed_disjoint[1], false, false, &resolve);
        assert_eq!(typed_wave.unknown, 0, "typed buffer view tracks exact byte range");
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_disjoint,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_typed.active[1].1, None);
    }

    #[test]
    fn exact_non_pool_pair_ranges_elide_without_root_heap_views() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 0, &pool, base, 64);
        metal.write_buffer(&heap, 1, &pool, off_b, 64);
        let resolve = pool_resolver(&[&pool]);

        // Exact non-pool-pair ranges (`pool_pairs = false`) with `root_heap_views: None`:
        // Wave 2's resolved 1-slot `RootPair` ranges have `pool_pairs = false` and must not
        // require `root_heap_views: Some(...)` to avoid `HEAP_UNKNOWN`.
        let exact_0 = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let exact_1 = [HeapRange {
            start: 1,
            end: 2,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                reads_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let d0 = mk(&p1, &exact_0);
        let d1 = mk(&p2, &exact_1);
        let mut w0 = Wave::default();
        let mut w1 = Wave::default();
        w0.add(&metal, &d0, false, false, &resolve);
        w1.add(&metal, &d1, false, false, &resolve);
        w0.finish();
        w1.finish();
        assert_eq!(w0.unknown, 0);
        assert_eq!(w1.unknown, 0);
        assert!(w0.can_join(&w1));

        // By contrast, a legacy `pool_pairs = true` range with `root_heap_views = None`
        // (unbounded `StageHeapElem::Pairs`) must stay conservative (`HEAP_UNKNOWN`).
        let legacy_pair = [HeapRange {
            start: 0,
            end: 2,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }];
        let d_pair = mk(&p2, &legacy_pair);
        let mut w_pair = Wave::default();
        w_pair.add(&metal, &d_pair, false, false, &resolve);
        assert_ne!(w_pair.unknown & HEAP_UNKNOWN, 0);
    }

    #[test]
    fn buffer_only_synthetic_hazards_select_buffers_only_barrier_scope() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::gfx::compute_barriers::Mode;
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
        use objc2_metal::MTLBarrierScope;

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off_b = unsafe { base.add(256) };
        let off_tex = unsafe { base.add(4096) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);

        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let buf_tex = metal
            .create_texture_over_memory(&pool, off_tex, &TextureDesc::d2(Format::Rgba8Unorm, 16, 16), 256)
            .unwrap();
        metal.write_texture(&heap, 1, &buf_tex, 0.0);
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool]);

        // Two dispatches with `buffer_only = false` (each reads non-buffer MTLTexture at slot 0)
        // and overlapping raw buffer slot 4: whole-pass `buffer_only` is false, yet the synthetic
        // RAW barrier needs only `MTLBarrierScope::Buffers` under `Mode::Narrow`.
        let ro_tex_buf_write = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let ro_tex_buf_read = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let mk = |pipe, ranges, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false, // image SRV only; no typed-buffer ops
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };
        let raw_hazard = [
            mk(&p1, &ro_tex_buf_write, None),
            mk(&p2, &ro_tex_buf_read, None),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &raw_hazard,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned.active[1].1, Required);
        assert!(
            planned.buffer_only_synthetic[1],
            "raw-buffer synthetic hazard with read-only MTLTexture SRVs must be buffer-only"
        );
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        assert_eq!(
            Metal::compute_barrier_scope(Mode::Narrow, true, false, true, planned.buffer_only_synthetic[1]),
            Some((MTLBarrierScope::Buffers, false))
        );
        assert_eq!(
            Metal::compute_barrier_scope(Mode::Off, true, false, true, planned.buffer_only_synthetic[1]),
            Some((full, false))
        );
        assert_eq!(
            Metal::compute_barrier_scope(Mode::Verify, true, false, true, planned.buffer_only_synthetic[1]),
            Some((full, true))
        );

        // Title with raw-buffer hazard + read-only image SRVs (no tex UAV / typed): Buffers-only.
        let title_barrier = [
            mk(&p1, &ro_tex_buf_write, None),
            mk(&p2, &ro_tex_buf_read, Title),
        ];
        let (planned_title, _) = plan_with_mode(
            &metal,
            &title_barrier,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_title.active[1].1, Title);
        assert!(
            planned_title.buffer_only_synthetic[1],
            "Title with no tex UAV / typed hazard must narrow to Buffers"
        );
        assert_eq!(planned_title.planned_scope[1], PlannedScope::Buffers);
        assert_eq!(
            Metal::compute_barrier_scope(Mode::Narrow, true, false, true, planned_title.buffer_only_synthetic[1]),
            Some((MTLBarrierScope::Buffers, false))
        );

        // Typed buffer view (slot 2) touches texture cache → full scope (`buffer_only_synthetic == false`).
        let typed_read = [HeapRange {
            start: 2,
            end: 3,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mut typed_hazard = [
            mk(&p1, &ro_tex_buf_write, None),
            mk(&p2, &typed_read, None),
        ];
        typed_hazard[1].heap_access.reads_typed_buffers = true;
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_hazard,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_typed.active[1].1, Required);
        assert!(!planned_typed.buffer_only_synthetic[1]);

        // Writable texture UAV (slot 0, writes = true, writes_textures = true) → full scope.
        let tex_uav_and_buf = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let mut tex_uav_writer = mk(&p1, &tex_uav_and_buf, None);
        tex_uav_writer.heap_access.writes_textures = true;
        let tex_uav_hazard = [
            tex_uav_writer,
            mk(&p2, &ro_tex_buf_read, None),
        ];
        let (planned_uav, _) = plan_with_mode(
            &metal,
            &tex_uav_hazard,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_uav.active[1].1, Required);
        assert!(!planned_uav.buffer_only_synthetic[1]);

        // Buffer-backed texture (`create_texture_over_memory`, slot 1, gpu==0 in heap words) → full
        // scope: intervals are not recoverable, so synthetic narrowing fails closed (#211).
        let buf_tex_and_buf = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let buf_tex_hazard = [
            mk(&p1, &ro_tex_buf_write, None),
            mk(&p2, &buf_tex_and_buf, None),
        ];
        let (planned_btex, _) = plan_with_mode(
            &metal,
            &buf_tex_hazard,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_btex.active[1].1, Required);
        assert!(!planned_btex.buffer_only_synthetic[1]);

        // Wave merge propagation: Wave 0 reads typed buffer view (slot 2) + writes disjoint pool_pair;
        // Wave 1 writes disjoint buffer (slot 5) and joins Wave 0 via `plan_waves` elision;
        // Wave 2 reads buffer 5 (synthetic barrier at idx 2) — because Wave 0's `needs_tex` merged
        // into Wave 0+1, barrier 2 conservatively keeps full scope (`buffer_only_synthetic[2] == false`).
        let typed_pair_0 = [
            HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: false, fragment: false, pool_pairs: true },
        ];
        let raw_pair_1 = [HeapRange {
            start: 4,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }];
        let raw_read_5 = [HeapRange {
            start: 5,
            end: 6,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mut d0 = mk(&p1, &typed_pair_0, None);
        d0.heap_access.writes_textures = true;
        d0.root_heap_views = Some(vec![(4, true)]);
        let mut d1 = mk(&p2, &raw_pair_1, None);
        d1.root_heap_views = Some(vec![(5, true)]);
        let d2 = mk(&p1, &raw_read_5, None);
        let merged = [d0, d1, d2];
        let (planned_merged, _) = plan_with_mode(
            &metal,
            &merged,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_merged.active[1].1, None, "Wave 0 and Wave 1 joined");
        assert_eq!(planned_merged.active[2].1, Required, "Wave 2 conflicts with Wave 1 on slot 5");
        assert!(
            !planned_merged.buffer_only_synthetic[2],
            "merged Wave 0's typed-buffer texture-cache requirement must propagate across elided barrier 1"
        );
    }

    #[test]
    fn read_only_host_resources_and_disjoint_root_cbv_allow_exact_hazard_elision() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let region = crate::mem::Region::new(0x1_0000, Option::None).unwrap();
        let pool = metal.wrap_title_memory(region.ptr, 0x1_0000).unwrap();
        let (host_table, _) = metal.host_buffer(4096).unwrap();
        // Slot 0: [0..256), Slot 1: [256..512), Slot 2: [512..768) in pool.
        metal.write_buffer(&heap, 0, &pool, pool.base, 256);
        metal.write_buffer(&heap, 1, &pool, unsafe { pool.base.add(256) }, 256);
        metal.write_buffer(&heap, 2, &pool, unsafe { pool.base.add(512) }, 256);

        let r0_w = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r1_w = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let r_pair_0 = [HeapRange { start: 0, end: 2, writes: true, fragment: false, pool_pairs: true }];
        let r_pair_1 = [HeapRange { start: 0, end: 2, writes: true, fragment: false, pool_pairs: true }];

        // 1. Read-only host table in `d.resources` with `untracked_resources: false` + disjoint
        //    root CBV at [512..768) MUST NOT set `WHOLE_BUFFER` and allows exact elision.
        let cbv_disjoint = [(metal.gpu_address(&pool, unsafe { pool.base.add(512) }), 256u64)];
        let d0 = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: vec![&host_table],
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_pair_0,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(0, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let d1 = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: vec![&host_table, &pool],
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_pair_1,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &cbv_disjoint,
            },
            root_heap_views: Some(vec![(1, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let dispatches = [d0, d1];
        let (planned, _) = plan_with_mode(
            &metal,
            &dispatches,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            |gpu, len| metal.compute_pool_ranges.resolve(gpu, len),
        );
        assert_eq!(
            planned.active[1].1, None,
            "read-only host tables and disjoint root CBV must not poison exact hazard elision"
        );

        // 2. Overlapping root CBV reading [0..256) written by d0 MUST keep the RAW barrier.
        let cbv_overlap = [(metal.gpu_address(&pool, pool.base), 256u64)];
        let d0_w = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: vec![&host_table],
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_pair_0,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(0, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let d1_overlap = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: vec![&host_table, &pool],
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_pair_1,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &cbv_overlap,
            },
            root_heap_views: Some(vec![(1, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let overlap_dispatches = [d0_w, d1_overlap];
        let (planned_overlap, _) = plan_with_mode(
            &metal,
            &overlap_dispatches,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            |gpu, len| metal.compute_pool_ranges.resolve(gpu, len),
        );
        assert_eq!(
            planned_overlap.active[1].1, Required,
            "root CBV reading bytes written by prior wave must keep synthetic RAW barrier"
        );

        // 3. `untracked_resources: true` conservatively sets WHOLE_BUFFER and keeps the barrier.
        let d0_u = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: vec![&pool],
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_pair_0,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: true,
                untracked_writes: true,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(0, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let d1_u = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_pair_1,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(1, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let _ = (&r0_w, &r1_w);
        let untracked_dispatches = [d0_u, d1_u];
        let (planned_untracked, _) = plan_with_mode(
            &metal,
            &untracked_dispatches,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            |gpu, len| metal.compute_pool_ranges.resolve(gpu, len),
        );
        assert_eq!(
            planned_untracked.active[1].1, Required,
            "untracked_resources: true must conservatively keep the synthetic barrier"
        );
    }

    #[test]
    fn pure_waw_skips_synthetic_barrier_while_raw_war_and_title_buffers_narrow() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 128);
        let resolve = pool_resolver(&[&pool]);

        let r_write = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_read = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let r_pair_write = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: true }];

        let mk = |pipe, ranges, all_stages, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(0, ranges[0].writes)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        // Same-pipeline WAW (`p1 -> p1`) with no title barrier skips synthetic stall, while
        // cross-pipeline UAV WAW (`p1 -> p2`, e.g. clear -> atomic-add) keeps a synthetic barrier.
        let same_waw = [mk(&p1, &r_write, 0, None), mk(&p1, &r_write, 0, None)];
        let (planned_same, _) = plan_with_mode(&metal, &same_waw, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(planned_same.active[1].1, None, "same-pipeline WAW skips synthetic barrier");

        let cross_waw = [mk(&p1, &r_write, 0, None), mk(&p2, &r_write, 0, None)];
        let (planned_cross, _) = plan_with_mode(&metal, &cross_waw, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(planned_cross.active[1].1, Required, "cross-pipeline UAV WAW keeps synthetic barrier");
        assert!(
            planned_cross.buffer_only_synthetic[1],
            "buffer-only cross-pipe WAW must narrow to MTLBarrierScope::Buffers (not Full)"
        );

        // RAW (write -> read) and WAR (read -> write) keep synthetic barrier.
        let raw = [mk(&p1, &r_write, 0, None), mk(&p2, &r_read, 0, None)];
        let (planned_raw, _) = plan_with_mode(&metal, &raw, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(planned_raw.active[1].1, Required, "RAW keeps synthetic barrier");

        let war = [mk(&p1, &r_read, 0, None), mk(&p2, &r_write, 0, None)];
        let (planned_war, _) = plan_with_mode(&metal, &war, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(planned_war.active[1].1, Required, "WAR keeps synthetic barrier");

        // Whole-pool `pool_pairs: true` write -> write stays conservative.
        let pp_waw = [mk(&p1, &r_pair_write, 0, None), mk(&p2, &r_pair_write, 0, None)];
        let (planned_pp, _) = plan_with_mode(&metal, &pp_waw, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(planned_pp.active[1].1, Required, "pool_pairs WAW stays conservative");

        // TitleBuffers barrier narrows to Buffers-only even when bindless stage reads textures (`unbounded_buffers == false`).
        let tb = [mk(&p1, &r_write, 1, None), mk(&p2, &r_read, 1, BarrierBefore::TitleBuffers)];
        let (planned_tb, _) = plan_with_mode(&metal, &tb, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(planned_tb.active[1].1, BarrierBefore::TitleBuffers);
        assert!(planned_tb.buffer_only_synthetic[1], "TitleBuffers narrows to MTLBarrierScope::Buffers when no texture writes/typed buffers");
    }

    #[test]
    fn same_pipe_wave_elides_interleaved_same_pipe_and_keeps_cross_pipe() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b2 = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b2, 64);
        let resolve = pool_resolver(&[&pool]);

        let r_b1 = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let r_b2 = [HeapRange {
            start: 5,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // [A(writes B1), B(writes B2 disjoint), A(writes B1)]: A2 conflicts only with A1.
        let interleaved = [mk(&p1, &r_b1), mk(&p2, &r_b2), mk(&p1, &r_b1)];

        TEST_SAME_PIPE_WAVE.with(|c| c.set(Some(false)));
        let (planned_off, _) = plan_with_mode(
            &metal,
            &interleaved,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        TEST_SAME_PIPE_WAVE.with(|c| c.set(Option::None));
        assert!(
            planned_off.active[2].1.is_set(),
            "same_pipe_wave=0 must keep synthetic barrier before interleaved A2"
        );

        TEST_SAME_PIPE_WAVE.with(|c| c.set(Some(true)));
        let (planned_on, _) = plan_with_mode(
            &metal,
            &interleaved,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        TEST_SAME_PIPE_WAVE.with(|c| c.set(Option::None));
        assert!(
            !planned_on.active[2].1.is_set(),
            "same_pipe_wave=1 must elide synthetic barrier when only same-pipe priors conflict"
        );

        // [A(writes B1), B(writes B1)]: cross-pipeline conflict stays fail-closed.
        let cross = [mk(&p1, &r_b1), mk(&p2, &r_b1)];
        TEST_SAME_PIPE_WAVE.with(|c| c.set(Some(true)));
        let (planned_cross, _) = plan_with_mode(
            &metal,
            &cross,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        TEST_SAME_PIPE_WAVE.with(|c| c.set(Option::None));
        assert!(
            planned_cross.active[1].1.is_set(),
            "same_pipe_wave must keep cross-pipeline synthetic barrier"
        );
    }

    #[test]
    fn range_writes_tex_false_for_typed_srv_read_plus_raw_buffer_write() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // Slot 4 raw and slot 2 typed share the same pool bytes so RAW/WAW still fire.
        metal.write_buffer(&heap, 4, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool]);

        // Wave 0: read typed SRV (slot 2) + write raw buffer (slot 4). Must NOT set owed tex write.
        let typed_read_raw_write = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let raw_read = [HeapRange {
            start: 4,
            end: 5,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_read = [HeapRange {
            start: 2,
            end: 3,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, buffer_only| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: false,
                reads_typed_buffers: !buffer_only,
                ..HeapAccess::default()
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // Subsequent raw-buffer wave can narrow to Buffers (#211 keeps Textures only when next needs tex).
        let raw_follow = [
            mk(&p1, &typed_read_raw_write, false),
            mk(&p2, &raw_read, true),
        ];
        let (planned_raw, _) = plan_with_mode(
            &metal,
            &raw_follow,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_raw.active[1].1, Required);
        assert!(
            planned_raw.buffer_only_synthetic[1],
            "raw-buffer follow-up after typed-SRV-read+raw-write must narrow (no owed tex write)"
        );

        // Subsequent typed-SRV reader still gets full Buffers|Textures (`srt54558 #211`).
        let typed_follow = [
            mk(&p1, &typed_read_raw_write, false),
            mk(&p2, &typed_read, false),
        ];
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_follow,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_typed.active[1].1, Required);
        assert!(
            !planned_typed.buffer_only_synthetic[1],
            "typed-SRV reader must keep Textures invalidation even after raw-only writes"
        );
    }

    #[test]
    fn synthetic_raw_waw_narrows_with_unrelated_typed_srv_but_not_aliasing_or_title() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        // B1: raw UAV pool. B2: disjoint typed-SRV pool (no alias with B1).
        let (pool_b1, base_b1) = metal.host_buffer(4096).unwrap();
        let (pool_b2, base_b2) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool_b2, base_b2, 64, Format::R32Float, false));
        // Aliasing typed view over the same bytes as raw slot 4 (exact #211 case).
        assert!(metal.write_typed_buffer(&heap, 3, &pool_b1, base_b1, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool_b1, &pool_b2]);

        let raw_write_b1 = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_b2_and_raw_b1 = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let typed_alias_b1 = [HeapRange {
            start: 3,
            end: 4,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        // (a) Synthetic WAW on raw B1 + unrelated typed SRV on B2 → buffer-only + resource list [B1].
        let unrelated = [
            mk(&p1, &raw_write_b1, None),
            mk(&p2, &typed_b2_and_raw_b1, None),
        ];
        let (planned_a, _) = plan_with_mode(
            &metal,
            &unrelated,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_a.active[1].1, Required);
        assert!(
            planned_a.buffer_only_synthetic[1],
            "synthetic raw WAW with non-aliasing typed SRV must narrow"
        );
        let bufs = planned_a.resource_barriers[1]
            .as_ref()
            .expect("resource barrier must resolve conflicting MTLBuffer");
        assert_eq!(bufs.len(), 1);
        assert_eq!(
            Retained::as_ptr(&bufs[0]) as *const _ as usize,
            Retained::as_ptr(&pool_b1.buf) as *const _ as usize,
            "resource barrier list must be exactly raw B1"
        );

        // (b) Wave B reads typed view aliasing B1 → full Buffers|Textures (#211).
        let aliasing = [
            mk(&p1, &raw_write_b1, None),
            mk(&p2, &typed_alias_b1, None),
        ];
        let (planned_b, _) = plan_with_mode(
            &metal,
            &aliasing,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_b.active[1].1, Required);
        assert!(
            !planned_b.buffer_only_synthetic[1],
            "raw-write → typed-read alias must keep Textures (#211)"
        );
        assert!(planned_b.resource_barriers[1].is_none());

        // (c) Title and TitleBuffers both narrow when typed SRVs are proven non-aliasing.
        let title = [
            mk(&p1, &raw_write_b1, None),
            mk(&p2, &typed_b2_and_raw_b1, Title),
        ];
        let (planned_title, _) = plan_with_mode(
            &metal,
            &title,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_title.active[1].1, Title);
        assert!(
            planned_title.buffer_only_synthetic[1],
            "Title with non-aliasing typed SRV must narrow like TitleBuffers"
        );
        assert_eq!(planned_title.planned_scope[1], PlannedScope::Buffers);

        let title_buffers = [
            mk(&p1, &raw_write_b1, None),
            mk(&p2, &typed_b2_and_raw_b1, BarrierBefore::TitleBuffers),
        ];
        let (planned_tb, _) = plan_with_mode(
            &metal,
            &title_buffers,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_tb.active[1].1, BarrierBefore::TitleBuffers);
        assert!(
            planned_tb.buffer_only_synthetic[1],
            "TitleBuffers with non-aliasing typed SRV narrows via since_full_start interval check"
        );
        assert!(
            planned_tb.resource_barriers[1].is_some(),
            "narrowed TitleBuffers must emit memoryBarrierWithResources when enabled"
        );
    }

    #[test]
    fn synthetic_resource_barrier_resolves_mtlbuffer_list_and_fails_closed() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_metal::{
            MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLDispatchType,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 128);
        let resolve = pool_resolver(&[&pool]);
        let r_write = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r_write,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                untracked_resources: false,
                untracked_writes: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let dispatches = [mk(&p1), mk(&p2)];
        let (planned, _) = plan_with_mode(
            &metal,
            &dispatches,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned.active[1].1, Required);
        assert!(planned.buffer_only_synthetic[1]);
        let bufs = planned.resource_barriers[1]
            .as_ref()
            .expect("pure raw-buffer synthetic must resolve MTLBuffer list");
        assert_eq!(bufs.len(), 1);

        // Encode memoryBarrierWithResources on a real concurrent compute encoder (no validation error).
        let queue = metal.dev.newCommandQueue().expect("queue");
        let cb = queue.commandBuffer().expect("cb");
        let e = cb
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("encoder");
        assert!(encode_resource_barrier(&e, bufs));
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        // Fail closed: untracked_resources → no resource list.
        let mut d0 = mk(&p1);
        d0.heap_access.untracked_resources = true;
        let untracked = [d0, mk(&p2)];
        let (planned_u, _) = plan_with_mode(
            &metal,
            &untracked,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(planned_u.buffer_only_synthetic[1]);
        assert!(
            planned_u.resource_barriers[1].is_none(),
            "untracked_resources must fall back to memoryBarrierWithScope"
        );

        // 20 unique buffers (<= RESOURCE_BARRIER_MAX) must resolve to a resource barrier list;
        // >RESOURCE_BARRIER_MAX unique buffers must fall back to memoryBarrierWithScope.
        let over_cap = RESOURCE_BARRIER_MAX + 2;
        let heap_wide = metal.create_heap(HeapKind::Resource, over_cap + 8).unwrap();
        let pools: Vec<_> = (0..over_cap)
            .map(|_| metal.host_buffer(256).unwrap())
            .collect();
        for (i, (buf, base)) in pools.iter().enumerate() {
            metal.write_buffer(&heap_wide, i, buf, *base, 64);
        }
        let r_20 = [HeapRange {
            start: 0,
            end: 20,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let r_over = [HeapRange {
            start: 0,
            end: over_cap,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk_wide = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap_wide),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                untracked_resources: false,
                unbounded_buffers: false,
                reads_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let pool_refs: Vec<_> = pools.iter().map(|(b, _)| b).collect();
        let resolve_wide = pool_resolver(&pool_refs);
        let wide_ok = [mk_wide(&p1, &r_20), mk_wide(&p2, &r_20)];
        let (planned_20, _) = plan_with_mode(
            &metal,
            &wide_ok,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve_wide,
        );
        assert!(planned_20.buffer_only_synthetic[1]);
        assert_eq!(
            planned_20.resource_barriers[1].as_ref().map(Vec::len),
            Some(20),
            "20 unique buffers (<= RESOURCE_BARRIER_MAX) must resolve to memoryBarrierWithResources"
        );
        let wide_over = [mk_wide(&p1, &r_over), mk_wide(&p2, &r_over)];
        let (planned_wide, _) = plan_with_mode(
            &metal,
            &wide_over,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve_wide,
        );
        assert!(planned_wide.buffer_only_synthetic[1]);
        assert!(
            planned_wide.resource_barriers[1].is_none(),
            ">RESOURCE_BARRIER_MAX unique buffers must fall back to memoryBarrierWithScope"
        );
    }

    #[test]
    fn wave_narrow_uses_reads_typed_buffers_not_buffer_only() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::gfx::compute_barriers::{dispatch_reads_textures_or_typed, wave_narrow_scope};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_metal::MTLBarrierScope;

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        let r_write = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let r_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, buffer_only, reads_typed| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;

        // Image-only next (`buffer_only: false, reads_typed_buffers: false`) → Buffers.
        let image_only = mk(&p2, &r_read, false, false);
        assert!(!dispatch_reads_textures_or_typed(&image_only));
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Title, false, dispatch_reads_textures_or_typed(&image_only)),
            MTLBarrierScope::Buffers
        );

        // Typed-buffer next → full.
        let typed = mk(&p2, &r_read, false, true);
        assert!(dispatch_reads_textures_or_typed(&typed));
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Title, false, dispatch_reads_textures_or_typed(&typed)),
            full
        );

        // Texture-writing previous wave → full regardless of next.
        let _prev = mk(&p1, &r_write, true, false);
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Title, true, dispatch_reads_textures_or_typed(&image_only)),
            full
        );
        assert_eq!(
            wave_narrow_scope(BarrierBefore::Title, true, dispatch_reads_textures_or_typed(&typed)),
            full
        );
    }

    #[test]
    fn image_only_incomplete_ranges_do_not_block_buffer_only_synthetic() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let write_ranges = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let read_ranges = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, complete, reads_typed| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // Image-only + !ranges_complete must still narrow (no owed tex write).
        let image_incomplete = [
            mk(&p1, &write_ranges, true, false),
            mk(&p2, &read_ranges, false, false),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &image_incomplete,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned.active[1].1, Required);
        assert!(
            planned.buffer_only_synthetic[1],
            "image-only !ranges_complete must not block buffer_only_synthetic"
        );
        // `collect_dispatch_buffers` still requires ranges_complete; scope narrows to Buffers.
        assert!(planned.resource_barriers[1].is_none());

        // Typed + !ranges_complete must stay full (#211).
        let typed_incomplete = [
            mk(&p1, &write_ranges, true, false),
            mk(&p2, &read_ranges, false, true),
        ];
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_incomplete,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_typed.active[1].1, Required);
        assert!(
            !planned_typed.buffer_only_synthetic[1],
            "typed !ranges_complete must keep Textures"
        );

        assert!(
            !dispatch_needs_tex_barrier(&image_incomplete[1], false),
            "image-only incomplete must not need tex barrier without range_needs_tex"
        );
        assert!(
            dispatch_needs_tex_barrier(&typed_incomplete[1], false),
            "typed incomplete must need tex barrier"
        );
    }

    #[test]
    fn null_gpu_slots_and_image_only_unknown_do_not_poison_heap_unknown_or_owed_tex() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        // Slot 3: null GPU with leftover size metadata (decode skips; Wave::add must too).
        // SAFETY: coherent shared heap slot within count.
        unsafe {
            heap.contents_ptr().add(3).write([0u64, 0, 64]);
        }
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let ranges_with_null = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 3,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let d0 = mk(&p1, &ranges_with_null);
        let mut wave = Wave::default();
        wave.add(&metal, &d0, false, false, &resolve);
        assert_eq!(
            wave.unknown & HEAP_UNKNOWN,
            0,
            "null gpu + leftover size must not set HEAP_UNKNOWN"
        );

        // Overlapping raw write/read with image SRV → buffer_only_synthetic + resource list.
        let write = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let read = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let raw_pair = [mk(&p1, &write), mk(&p2, &read)];
        let (planned, _) = plan_with_mode(
            &metal,
            &raw_pair,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(planned.buffer_only_synthetic[1]);
        assert!(planned.resource_barriers[1].is_some());

        // Unresolved guest read must keep a hazard barrier but must not invent owed tex writes
        // that block a later image-only synthetic narrowing.
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let addr = 0x1000_0000u64;
        let entries = [GuestCompactEntry {
            index: 6,
            v: buffer_words(addr, 0, 64, buffer_dword3(true)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 2, &empty_table.buf, 8, 16);
        assert_eq!(
            heap.guest.lookup_or_resolve(heap.buf(), 6),
            Some(Option::None)
        );
        let unresolved_read = [HeapRange {
            start: 6,
            end: 7,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let later_write = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let later_read = [HeapRange {
            start: 4,
            end: 5,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk_guest = |pipe, ranges, guest| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: guest,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: true,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let chain = [
            mk_guest(&p1, &unresolved_read, true),
            mk_guest(&p2, &later_write, false),
            mk_guest(&p1, &later_read, false),
        ];
        let (planned_u, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned_u.active[1].1,
            Required,
            "previous_unknown must still force a barrier"
        );
        assert!(
            planned_u.buffer_only_synthetic[2],
            "image-only unknown must not invent owed_tex_write that blocks later narrowing"
        );
    }

    #[test]
    fn owed_tex_write_defers_across_buffer_only_waves_until_tex_read() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex_uav_buf4 = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let buf4_write = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let buf4_read_tex_srv = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, buffer_only, writes_textures| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // tex_write → buf_only → buf_only → tex_read: middle barriers narrow; final stays full.
        let chain = [
            mk(&p1, &tex_uav_buf4, false, true),
            mk(&p2, &buf4_write, true, false),
            mk(&p1, &buf4_write, true, false),
            mk(&p2, &buf4_read_tex_srv, false, false),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned.active[1].1, Required);
        assert_eq!(planned.active[2].1, Required);
        assert_eq!(planned.active[3].1, Required);
        assert!(
            planned.buffer_only_synthetic[1],
            "buf_only after tex_write must narrow while deferring owed_tex_write"
        );
        assert!(
            planned.buffer_only_synthetic[2],
            "second buf_only must keep narrowing; owed_tex_write still deferred"
        );
        assert!(
            !planned.buffer_only_synthetic[3],
            "tex_read must flush full Buffers|Textures for deferred owed_tex_write"
        );

        // tex_write → tex_write: texture WAW must stay full scope.
        let tex_waw = [
            mk(&p1, &tex_uav_buf4, false, true),
            mk(&p2, &tex_uav_buf4, false, true),
        ];
        let (planned_waw, _) = plan_with_mode(
            &metal,
            &tex_waw,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_waw.active[1].1, Required);
        assert!(
            !planned_waw.buffer_only_synthetic[1],
            "tex_write → tex_write must flush full for texture WAW"
        );
    }

    #[test]
    fn dispatch_needs_tex_barrier_image_only_vs_typed_and_writes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, _) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        metal.write_texture(&heap, 1, &tex, 0.0);
        let ranges = [HeapRange {
            start: 1,
            end: 2,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |writes_tex, reads_typed, complete, all_writes| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes,
                heap_write_mask: if all_writes {
                    baremetal_backend::backend::HEAP_WRITE_BOTH
                } else {
                    0
                },
                ranges: &ranges,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        assert!(!dispatch_needs_tex_barrier(
            &mk(false, false, false, false),
            false
        ));
        assert!(dispatch_needs_tex_barrier(
            &mk(false, true, false, false),
            false
        ));
        assert!(dispatch_needs_tex_barrier(
            &mk(true, false, true, false),
            false
        ));
        assert!(dispatch_needs_tex_barrier(
            &mk(false, false, true, true),
            false
        ));
        assert!(dispatch_needs_tex_barrier(
            &mk(false, false, true, false),
            true
        ));
        assert!(!dispatch_has_tex_writes(
            &mk(false, false, true, false),
            false
        ));
        // Typed-buffer reads alone must not invent owed tex writes (DXIL proved none).
        assert!(!dispatch_has_tex_writes(
            &mk(false, true, true, false),
            false
        ));
    }

    #[test]
    fn raw_bindless_typed_reads_do_not_poison_owed_tex_write_on_buffer_only_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let resolve = pool_resolver(&[&pool]);

        // Unresolved guest read → decode `unknown` on wave 0 (same path as RAW_BINDLESS incomplete knowledge).
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let addr = 0x1000_0000u64;
        let entries = [GuestCompactEntry {
            index: 6,
            v: buffer_words(addr, 0, 64, buffer_dword3(true)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 2, &empty_table.buf, 8, 16);
        assert_eq!(
            heap.guest.lookup_or_resolve(heap.buf(), 6),
            Some(Option::None)
        );

        let unresolved_typed_read = [HeapRange {
            start: 6,
            end: 7,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let buf_write = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, guest, reads_typed, unbounded, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: guest,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: reads_typed && unbounded,
                unbounded_buffers: unbounded,
                unbounded_textures: false,
                va_aliases: true,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        let probe = mk(&p1, &unresolved_typed_read, true, true, true, None);
        assert!(!dispatch_has_tex_writes(&probe, false));

        // TitleBuffers after unknown typed/RAW_BINDLESS reads: must stay Buffers-only (no owed_tex_write).
        let chain = [
            mk(&p1, &unresolved_typed_read, true, true, true, None),
            mk(
                &p2,
                &buf_write,
                false,
                false,
                false,
                BarrierBefore::TitleBuffers,
            ),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned.active[1].1, BarrierBefore::TitleBuffers);
        assert!(
            planned.buffer_only_synthetic[1],
            "writes_textures=false + reads_typed_buffers + RAW_BINDLESS must not poison owed_tex_write on a following buffer-only barrier"
        );
    }

    #[test]
    fn cached_dense_is_texture_matches_selector_across_buffers_textures_views_and_aliases() {
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend as _, TextureDesc, ViewDesc,
        };
        let metal = Metal::new().unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let mut backing = vec![0u8; 65536];
        let buf = metal.wrap_title_memory(backing.as_mut_ptr(), backing.len()).unwrap();
        let tex = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16)).unwrap();
        let child = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let aliased = metal
            .create_texture_over_memory(
                &buf,
                backing.as_ptr(),
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();

        metal.write_buffer(&heap, 0, &buf, backing.as_ptr(), 256);
        metal.write_texture(&heap, 1, &tex, 0.0);
        metal.write_texture(&heap, 2, &child, 0.0);
        metal.write_texture(&heap, 3, &aliased, 0.0);
        // Also verify `write_descriptor` replay caches the same flag.
        let cap_tex = heap.capture_descriptor(1);
        let cap_aliased = heap.capture_descriptor(3);
        metal.write_descriptor(&heap, 4, &cap_tex);
        metal.write_descriptor(&heap, 5, &cap_aliased);

        let lookup = HeapTexLookup::borrow(&heap);
        assert!(!lookup.is_non_buffer_texture(0), "buffer must not be non-buffer texture");
        assert!(lookup.is_non_buffer_texture(1), "standalone texture must be non-buffer texture");
        assert!(lookup.is_non_buffer_texture(2), "child texture view must be non-buffer texture");
        assert!(!lookup.is_non_buffer_texture(3), "buffer-backed texture must stay conservative");
        assert!(lookup.is_non_buffer_texture(4), "replayed standalone texture descriptor must match");
        assert!(!lookup.is_non_buffer_texture(5), "replayed buffer-backed texture descriptor must match");
        assert!(!lookup.is_non_buffer_texture(6), "empty slot must return false");
    }

    #[test]
    fn title_wave_narrow_non_aliasing_tex_narrows_and_emits_resource_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_b1, base_b1) = metal.host_buffer(4096).unwrap();
        let (pool_b2, base_b2) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool_b2, base_b2, 64, Format::R32Float, false));
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool_b1, &pool_b2]);

        let raw_write_b1 = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_and_typed_b2_and_raw_b1 = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));
        let dispatches = [
            mk(&p1, &raw_write_b1, None),
            mk(&p2, &tex_and_typed_b2_and_raw_b1, Title),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &dispatches,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));

        assert_eq!(planned.active[1].1, Title);
        assert!(
            planned.buffer_only_synthetic[1],
            "Title under wave_narrow with static tex + non-aliasing typed SRV must narrow"
        );
        let bufs = planned.resource_barriers[1]
            .as_ref()
            .expect("narrowed Title must emit memoryBarrierWithResources when enabled");
        assert_eq!(bufs.len(), 1);
        assert_eq!(
            Retained::as_ptr(&bufs[0]) as *const _ as usize,
            Retained::as_ptr(&pool_b1.buf) as *const _ as usize,
            "resource barrier list must be exactly raw B1"
        );
    }

    #[test]
    fn title_wave_narrow_alias_two_waves_earlier_stays_full() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_b1, base_b1) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        // Typed SRV aliases raw B1 bytes — Wave 0 write must keep Textures on a later Title.
        assert!(metal.write_typed_buffer(&heap, 3, &pool_b1, base_b1, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool_b1]);

        let raw_write_b1 = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_alias_b1 = [HeapRange {
            start: 3,
            end: 4,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, buffer_only, reads_typed, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        // Wave 0 writes B1; Wave 1 WAW on B1 buffer-only (narrows, does not advance
        // since_full_start); Wave 2 Title reads typed SRV aliasing B1 → must stay full.
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));
        let chain = [
            mk(&p1, &raw_write_b1, true, false, None),
            mk(&p2, &raw_write_b1, true, false, None),
            mk(&p1, &typed_alias_b1, false, true, Title),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));

        assert_eq!(planned.active[1].1, Required);
        assert!(
            planned.buffer_only_synthetic[1],
            "middle buffer-only WAW must narrow without advancing since_full_start"
        );
        assert_eq!(planned.active[2].1, Title);
        assert!(
            !planned.buffer_only_synthetic[2],
            "Title must stay full when a raw write two waves earlier aliases typed SRV"
        );
        assert!(planned.resource_barriers[2].is_none());
    }

    #[test]
    fn image_only_narrow_unbounded_next_narrows_when_enabled() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_b1, base_b1) = metal.host_buffer(65536).unwrap();
        let (pool_b2, base_b2) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        // Standalone non-buffer texture in slot 1 (positive control) and buffer-backed 2D texture
        // in slot 2 (negative control: can alias raw buffer writes via AGX Texture L1, #211).
        let standalone_tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 1, &standalone_tex, 0.0);
        let buf_tex = metal
            .create_texture_over_memory(
                &pool_b2,
                base_b2,
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        metal.write_texture(&heap, 2, &buf_tex, 0.0);
        let resolve = pool_resolver(&[&pool_b1, &pool_b2]);

        let raw_write = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let image_unbounded = [
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let buf_tex_range = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, unbounded, reads_typed, writes_tex, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: reads_typed && unbounded,
                unbounded_buffers: unbounded,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        let chain_standalone = [
            mk(&p1, &raw_write, false, false, false, None),
            mk(&p2, &image_unbounded, true, false, false, None),
        ];
        let chain_buf_tex = [
            mk(&p1, &raw_write, false, false, false, None),
            mk(&p2, &buf_tex_range, true, false, false, None),
        ];

        // Default OFF: buffer-backed wave_tex fails closed (#211) even under !owed_tex_write.
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(false)));
        let (planned_off, _) = plan_with_mode(
            &metal,
            &chain_buf_tex,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));
        assert_eq!(planned_off.active[1].1, Required);
        assert!(
            !planned_off.buffer_only_synthetic[1],
            "buffer-backed wave_tex must stay full without IMAGE_ONLY_NARROW"
        );

        // Opt-in ON: standalone image + unbounded_buffers narrows, while buffer-backed 2D texture
        // in bounded read range OR unbounded_textures MUST fail closed (v709c diner 16x16 regression).
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));
        let (planned_on, _) = plan_with_mode(
            &metal,
            &chain_standalone,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        let (planned_buf_tex_on, _) = plan_with_mode(
            &metal,
            &chain_buf_tex,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        let mut ub_tex_d = mk(&p2, &image_unbounded, true, false, false, None);
        ub_tex_d.heap_access.all_stages = 1;
        ub_tex_d.heap_access.unbounded_textures = true;
        let chain_ub_tex = [mk(&p1, &raw_write, false, false, false, None), ub_tex_d];
        let (planned_ub_tex_on, _) = plan_with_mode(
            &metal,
            &chain_ub_tex,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));
        assert_eq!(planned_on.active[1].1, Required);
        assert!(
            planned_on.buffer_only_synthetic[1],
            "IMAGE_ONLY_NARROW=1 must narrow standalone image-only next with unbounded_buffers"
        );
        assert!(
            !planned_buf_tex_on.buffer_only_synthetic[1],
            "IMAGE_ONLY_NARROW=1 must fail closed on buffer-backed 2D texture in bounded read range"
        );
        assert!(
            !planned_ub_tex_on.buffer_only_synthetic[1],
            "IMAGE_ONLY_NARROW=1 must fail closed on unbounded_textures (can sample buffer-backed 2D tex)"
        );
    }

    #[test]
    fn image_only_narrow_fails_closed_when_owed_tex_write() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let buf_tex = metal
            .create_texture_over_memory(
                &pool,
                // SAFETY: `base` backs `pool` for 65536 bytes.
                unsafe { base.add(4096) },
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        metal.write_texture(&heap, 1, &buf_tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex_write = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let image_unbounded = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_tex, unbounded| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: unbounded,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));
        let chain = [
            mk(&p1, &tex_write, true, false),
            mk(&p2, &image_unbounded, false, true),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));

        assert_eq!(planned.active[1].1, Required);
        assert!(
            !planned.buffer_only_synthetic[1],
            "owed_tex_write must keep full Textures even with IMAGE_ONLY_NARROW"
        );
    }

    #[test]
    fn image_only_narrow_fails_closed_when_reads_typed_buffers() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_b1, base_b1) = metal.host_buffer(4096).unwrap();
        let (pool_b2, base_b2) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool_b2, base_b2, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool_b1, &pool_b2]);

        let raw_write = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_unbounded = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, reads_typed, unbounded| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: reads_typed && unbounded,
                unbounded_buffers: unbounded,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // Disjoint typed view on `pool_b2` (zero overlap with `pool_b1` write): Pass 2 proves
        // zero live TypeTextureBuffer overlap in `heap` and narrows cleanly to `Buffers`.
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));
        let chain_disjoint = [
            mk(&p1, &raw_write, false, false),
            mk(&p2, &typed_unbounded, true, true),
        ];
        let (planned_disjoint, _) = plan_with_mode(
            &metal,
            &chain_disjoint,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_disjoint.active[1].1, Required);
        assert!(
            planned_disjoint.buffer_only_synthetic[1],
            "disjoint live typed view (pool_b2 vs pool_b1 write) must narrow cleanly to Buffers"
        );

        // Negative control: once an aliasing typed view over `pool_b1` is live in `heap`,
        // `reads_typed_buffers` MUST keep full Textures even with IMAGE_ONLY_NARROW!
        assert!(metal.write_typed_buffer(&heap, 3, &pool_b1, base_b1, 64, Format::R32Float, false));
        let chain_alias = [
            mk(&p1, &raw_write, false, false),
            mk(&p2, &typed_unbounded, true, true),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain_alias,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));

        assert_eq!(planned.active[1].1, Required);
        assert!(
            !planned.buffer_only_synthetic[1],
            "aliasing reads_typed_buffers must keep full Textures even with IMAGE_ONLY_NARROW"
        );
    }

    #[test]
    fn buffer_only_unresolved_write_does_not_poison_owed_tex_write() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);

        // Unresolved guest write (same path that sets decode `range_writes_tex` on fail-closed writes).
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let addr = 0x1000_0000u64;
        let entries = [GuestCompactEntry {
            index: 5,
            v: buffer_words(addr, 0, 64, buffer_dword3(true)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 2, &empty_table.buf, 8, 16);
        assert_eq!(
            heap.guest.lookup_or_resolve(heap.buf(), 5),
            Some(Option::None)
        );

        let unresolved_write = [HeapRange {
            start: 5,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let image_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_uav = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, buffer_only, writes_textures, guest, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: guest,
                buffer_only,
                writes_textures,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: true,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        // Direct: buffer_only must ignore poisoned range_writes_tex; writes_textures still owes tex.
        let buf_only_probe = mk(&p1, &unresolved_write, true, false, true, None);
        assert!(
            !dispatch_has_tex_writes(&buf_only_probe, true),
            "buffer_only + unresolved write must not invent owed tex debt via range_writes_tex"
        );
        let tex_probe = mk(&p1, &tex_uav, false, true, false, None);
        assert!(
            dispatch_has_tex_writes(&tex_probe, false),
            "writes_textures must still set owed tex write"
        );

        // Integration: buffer_only unresolved write must not block IMAGE_ONLY_NARROW on a later image read.
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));
        let no_poison = [
            mk(&p1, &unresolved_write, true, false, true, None),
            mk(
                &p2,
                &image_read,
                false,
                false,
                false,
                BarrierBefore::TitleBuffers,
            ),
        ];
        let (planned_ok, _) = plan_with_mode(
            &metal,
            &no_poison,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_ok.active[1].1, BarrierBefore::TitleBuffers);
        assert!(
            planned_ok.buffer_only_synthetic[1],
            "buffer_only unresolved write must not poison owed_tex_write for a later image-only wave"
        );

        // Real texture write still keeps full Textures for the following image read.
        let real_owed = [
            mk(&p1, &tex_uav, false, true, false, None),
            mk(
                &p2,
                &image_read,
                false,
                false,
                false,
                BarrierBefore::TitleBuffers,
            ),
        ];
        let (planned_owed, _) = plan_with_mode(
            &metal,
            &real_owed,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));
        assert_eq!(planned_owed.active[1].1, BarrierBefore::TitleBuffers);
        assert!(
            !planned_owed.buffer_only_synthetic[1],
            "writes_textures must still set owed_tex_write so the next image read stays full"
        );
    }

    #[test]
    fn trust_no_tex_writes_ignores_range_writes_tex_for_owed_tex() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);

        // Unresolved guest write → decode sets range_writes_tex; buffer_only=false + static tex read
        // would poison owed_tex_write without TRUST_NO_TEX_WRITES.
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let addr = 0x1000_0000u64;
        let entries = [GuestCompactEntry {
            index: 5,
            v: buffer_words(addr, 0, 64, buffer_dword3(true)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 2, &empty_table.buf, 8, 16);
        assert_eq!(
            heap.guest.lookup_or_resolve(heap.buf(), 5),
            Some(Option::None)
        );

        let unresolved_write = [HeapRange {
            start: 5,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let image_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_uav = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_read = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_textures, reads_typed, guest, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: guest,
                buffer_only: false,
                writes_textures,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: reads_typed && reads_typed,
                unbounded_buffers: reads_typed,
                unbounded_textures: false,
                va_aliases: guest,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(true)));
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));

        // Direct: trust switch ignores range_writes_tex when writes_textures is false.
        let range_poison_probe = mk(&p1, &unresolved_write, false, false, true, None);
        assert!(
            !dispatch_has_tex_writes(&range_poison_probe, true),
            "TRUST_NO_TEX_WRITES must ignore range_writes_tex when writes_textures=false"
        );
        let real_tex_probe = mk(&p1, &tex_uav, true, false, false, None);
        assert!(
            dispatch_has_tex_writes(&real_tex_probe, false),
            "writes_textures=true must still set owed tex write under TRUST_NO_TEX_WRITES"
        );

        // Integration: range_writes_tex poison must not block IMAGE_ONLY_NARROW when trust is on.
        let no_poison = [
            mk(&p1, &unresolved_write, false, false, true, None),
            mk(
                &p2,
                &image_read,
                false,
                false,
                false,
                BarrierBefore::TitleBuffers,
            ),
        ];
        let (planned_ok, _) = plan_with_mode(
            &metal,
            &no_poison,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_ok.active[1].1, BarrierBefore::TitleBuffers);
        assert!(
            planned_ok.buffer_only_synthetic[1],
            "TRUST_NO_TEX_WRITES + IMAGE_ONLY_NARROW must narrow after range_writes_tex-only wave"
        );

        // Real texture write still keeps full Textures for the following image read.
        let real_owed = [
            mk(&p1, &tex_uav, true, false, false, None),
            mk(
                &p2,
                &image_read,
                false,
                false,
                false,
                BarrierBefore::TitleBuffers,
            ),
        ];
        let (planned_owed, _) = plan_with_mode(
            &metal,
            &real_owed,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_owed.active[1].1, BarrierBefore::TitleBuffers);
        assert!(
            !planned_owed.buffer_only_synthetic[1],
            "writes_textures must still set owed_tex_write under both switches"
        );

        // Disjoint typed view (`pool_b2` vs `pool_b1` write) narrows cleanly; aliasing typed view
        // on `pool_b1` keeps full Textures (wave_tex_reads_typed path).
        let (pool_b1, base_b1) = metal.host_buffer(4096).unwrap();
        let (pool_b2, base_b2) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool_b2, base_b2, 64, Format::R32Float, false));
        let resolve_typed = pool_resolver(&[&pool_b1, &pool_b2]);
        let raw_write = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_chain_disjoint = [
            mk(&p1, &raw_write, false, false, false, None),
            mk(&p2, &typed_read, false, true, false, None),
        ];
        let (planned_disjoint, _) = plan_with_mode(
            &metal,
            &typed_chain_disjoint,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve_typed,
        );
        assert!(
            planned_disjoint.buffer_only_synthetic[1],
            "disjoint live typed view must narrow to Buffers"
        );

        assert!(metal.write_typed_buffer(&heap, 3, &pool_b1, base_b1, 64, Format::R32Float, false));
        let typed_chain = [
            mk(&p1, &raw_write, false, false, false, None),
            mk(&p2, &typed_read, false, true, false, None),
        ];
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve_typed,
        );
        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Option::None));
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));
        assert_eq!(planned_typed.active[1].1, Required);
        assert!(
            !planned_typed.buffer_only_synthetic[1],
            "aliasing reads_typed_buffers must keep full Textures even with both switches ON"
        );
    }

    #[test]
    fn defer_synth_tex_narrows_synthetic_while_preserving_owed_tex_for_title() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool]);

        let tex_write_b1 = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let b1_waw_static_tex = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let b1_waw_typed_alias = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let tex_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, writes_textures, reads_typed, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        let chain = [
            mk(&p1, &tex_write_b1, true, false, None),
            mk(&p2, &b1_waw_static_tex, false, false, None),
            mk(&p1, &tex_read, false, false, Title),
        ];

        // Default off: owed_tex_write blocks synthetic narrowing.
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Some(0)));
        let (planned_off, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Option::None));
        assert_eq!(planned_off.active[1].1, Required);
        assert!(
            !planned_off.buffer_only_synthetic[1],
            "defer_synth_tex=0 must keep synthetic full when owed_tex_write"
        );

        // Mode 1: synthetic narrows; Title still flushes full (owed_tex_write preserved).
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Some(1)));
        let (planned_on, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Option::None));
        assert_eq!(planned_on.active[1].1, Required);
        assert!(
            planned_on.buffer_only_synthetic[1],
            "defer_synth_tex=1 must narrow synthetic raw WAW despite owed_tex_write"
        );
        assert_eq!(planned_on.active[2].1, Title);
        assert!(
            !planned_on.buffer_only_synthetic[2],
            "Title must stay full because owed_tex_write was deferred, not cleared"
        );

        // Fail-closed: typed SRV aliasing B1 keeps synthetic full under mode 1.
        let typed_chain = [
            mk(&p1, &tex_write_b1, true, false, None),
            mk(&p2, &b1_waw_typed_alias, false, true, None),
            mk(&p1, &tex_read, false, false, Title),
        ];
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Some(1)));
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Option::None));
        assert_eq!(planned_typed.active[1].1, Required);
        assert!(
            !planned_typed.buffer_only_synthetic[1],
            "typed SRV aliasing B1 must fail-closed under defer_synth_tex=1"
        );
    }

    #[test]
    fn root_texture_identity_keys_by_root_not_view_gpu_id() {
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend as _, TextureDesc, ViewDesc,
        };
        use objc2_metal::{
            MTLHeapDescriptor, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor,
            MTLTextureType, MTLTextureUsage,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Float, false));

        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.mips = 4;
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        let view_mip0 = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let view_full = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 4),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 2, &view_mip0, 0.0);
        metal.write_texture(&heap, 3, &view_full, 0.0);
        metal.write_texture(&heap, 4, &tex, 0.0);

        let other = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        metal.write_texture(&heap, 5, &other, 0.0);

        let buf_tex = metal
            .create_texture_over_memory(
                &pool,
                // SAFETY: `base` backs `pool` for 65536 bytes.
                unsafe { base.add(4096) },
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        metal.write_texture(&heap, 6, &buf_tex, 0.0);

        assert_eq!(root_texture_identity(&heap, 0), SlotTexId::NotATexture);
        assert_eq!(root_texture_identity(&heap, 1), SlotTexId::TypedBuffer);
        let SlotTexId::KnownRoot(root_a) = root_texture_identity(&heap, 2) else {
            panic!("mip0 view must resolve to KnownRoot");
        };
        let SlotTexId::KnownRoot(root_b) = root_texture_identity(&heap, 3) else {
            panic!("full-mip view must resolve to KnownRoot");
        };
        let SlotTexId::KnownRoot(root_c) = root_texture_identity(&heap, 4) else {
            panic!("standalone parent must resolve to KnownRoot");
        };
        assert_eq!(root_a, root_b, "child views of the same MTLTexture must share root ptr");
        assert_eq!(root_a, root_c, "parent slot must match child-view roots");
        let words_a = heap.effective_argument_words(2).unwrap();
        let words_b = heap.effective_argument_words(3).unwrap();
        assert_ne!(
            words_a[1], words_b[1],
            "view gpuResourceIDs differ (v358 false-disjoint trap)"
        );
        let SlotTexId::KnownRoot(root_other) = root_texture_identity(&heap, 5) else {
            panic!("disjoint texture must be KnownRoot");
        };
        assert_ne!(root_a, root_other);
        assert_eq!(root_texture_identity(&heap, 6), SlotTexId::UnknownFailClosed);

        // Heap-placed MTLTexture (aliases via MTLHeap) must fail closed.
        use objc2_metal::{MTLDevice as _, MTLHeap as _};
        let hd = MTLHeapDescriptor::new();
        hd.setSize(1 << 20);
        hd.setStorageMode(MTLStorageMode::Private);
        let Some(mtl_heap) = metal.dev.newHeapWithDescriptor(&hd) else {
            return;
        };
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: plain size properties of a fresh descriptor.
        unsafe {
            td.setWidth(16);
            td.setHeight(16);
            td.setMipmapLevelCount(1);
        }
        td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        td.setStorageMode(MTLStorageMode::Private);
        let Some(placed) = mtl_heap.newTextureWithDescriptor(&td) else {
            return;
        };
        let placed_ptr = Retained::as_ptr(&placed) as usize;
        let placed_res: Res = ProtocolObject::from_retained(placed);
        assert_eq!(
            classify_texture_res(&placed_res),
            SlotTexId::HeapPlaced(placed_ptr)
        );
        // Retained resource stays None so heap-placed textures never enter memoryBarrierWithResources.
        let (placed_id, placed_ret) = classify_texture_res_retained(&placed_res);
        assert_eq!(placed_id, SlotTexId::HeapPlaced(placed_ptr));
        assert!(placed_ret.is_none());
    }

    #[test]
    fn per_tex_track_same_root_child_views_must_not_narrow() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.mips = 4;
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        let view_uav = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let view_srv = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 4),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 0, &view_uav, 0.0);
        metal.write_texture(&heap, 1, &view_srv, 0.0);
        assert_ne!(
            heap.effective_argument_words(0).unwrap()[1],
            heap.effective_argument_words(1).unwrap()[1],
            "distinct view gpuResourceIDs (v358 trap)"
        );
        let resolve = pool_resolver(&[&pool]);

        let uav_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let srv_buf = [
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_textures| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let chain = [
            mk(&p1, &uav_buf, true),
            mk(&p2, &srv_buf, false),
        ];
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
        assert_eq!(planned.active[1].1, Required);
        assert!(
            !planned.buffer_only_synthetic[1],
            "same-root child UAV then child SRV must NOT narrow (v358 aliasing)"
        );
    }

    #[test]
    fn per_tex_track_disjoint_roots_narrow_and_preserve_owed_debt() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let mut t1_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        t1_desc.unordered_access = true;
        let tex1 = metal.create_texture(&t1_desc).unwrap();
        let tex2 = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex1_uav_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let tex2_srv_buf = [
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let tex1_srv_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_textures, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        let chain = [
            mk(&p1, &tex1_uav_buf, true, None),
            mk(&p2, &tex2_srv_buf, false, None),
            mk(&p1, &tex1_srv_buf, false, Title),
        ];
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
        assert_eq!(planned.active[1].1, Required);
        assert_eq!(planned.active[2].1, Title);
        assert!(
            planned.buffer_only_synthetic[1],
            "disjoint root Tex2 read must narrow to Buffers"
        );
        assert!(
            !planned.buffer_only_synthetic[2],
            "preserved owed Tex1 debt must force full Buffers|Textures"
        );
    }

    #[test]
    fn per_tex_track_fail_closed_buffer_backed_typed_all_writes_incomplete() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Float, false));

        let mut t1_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        t1_desc.unordered_access = true;
        let tex1 = metal.create_texture(&t1_desc).unwrap();
        let tex2 = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);
        let buf_tex = metal
            .create_texture_over_memory(
                &pool,
                // SAFETY: `base` backs `pool` for 65536 bytes.
                unsafe { base.add(4096) },
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        metal.write_texture(&heap, 3, &buf_tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex1_uav_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let buf_tex_uav_buf = [
            HeapRange {
                start: 3,
                end: 4,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let tex2_srv_buf = [
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let typed_read_buf = [
            HeapRange {
                start: 2,
                end: 3,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_textures, reads_typed, all_writes, complete| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes,
                heap_write_mask: if all_writes {
                    baremetal_backend::backend::HEAP_WRITE_BOTH
                } else {
                    0
                },
                ranges,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));

        // Buffer-backed UAV write → unknown debt → disjoint Tex2 read stays full.
        let d_btex = [
            mk(&p1, &buf_tex_uav_buf, true, false, false, true),
            mk(&p2, &tex2_srv_buf, false, false, false, true),
        ];
        let (planned_btex, _) = plan_with_mode(
            &metal,
            &d_btex,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(
            !planned_btex.buffer_only_synthetic[1],
            "buffer-backed texture write must fail-closed"
        );

        // Typed buffer read in next wave → fail closed.
        let d_typed = [
            mk(&p1, &tex1_uav_buf, true, false, false, true),
            mk(&p2, &typed_read_buf, false, true, false, true),
        ];
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &d_typed,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(
            !planned_typed.buffer_only_synthetic[1],
            "typed buffer read must fail-closed"
        );

        // all_writes on next wave → fail closed.
        let d_all = [
            mk(&p1, &tex1_uav_buf, true, false, false, true),
            mk(&p2, &tex2_srv_buf, false, false, true, true),
        ];
        let (planned_all, _) = plan_with_mode(
            &metal,
            &d_all,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(
            !planned_all.buffer_only_synthetic[1],
            "all_writes next wave must fail-closed"
        );

        // !ranges_complete on next wave → fail closed.
        let d_inc = [
            mk(&p1, &tex1_uav_buf, true, false, false, true),
            mk(&p2, &tex2_srv_buf, false, false, false, false),
        ];
        let (planned_inc, _) = plan_with_mode(
            &metal,
            &d_inc,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(
            !planned_inc.buffer_only_synthetic[1],
            "!ranges_complete next wave must fail-closed"
        );

        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
    }

    #[test]
    fn per_tex_title_buffer_only_all_stages_narrows_and_keeps_debt() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut t1 = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        t1.unordered_access = true;
        let tex1 = metal.create_texture(&t1).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex_uav_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let buf_only = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, buffer_only, writes_tex, all_stages, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        // Tex write → Title buffer_only (all_stages set) → Title tex read of owed root.
        let chain = [
            mk(&p1, &tex_uav_buf, false, true, 0, None),
            mk(&p2, &buf_only, true, false, 0xff, Title),
            mk(&p1, &tex_read, false, false, 0, Title),
        ];
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
        assert_eq!(planned.active[1].1, Title);
        assert!(
            planned.buffer_only_synthetic[1],
            "Title buffer_only+all_stages must narrow under PER_TEX (buffer bindless only)"
        );
        assert_eq!(planned.active[2].1, Title);
        assert!(
            !planned.buffer_only_synthetic[2],
            "preserved owed Tex1 debt must force full scope on the later tex read"
        );
    }

    #[test]
    fn per_tex_track_implies_tex_resource_barrier_on_bindless_title() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut t1 = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        t1.mips = 2;
        t1.unordered_access = true;
        let tex1 = metal.create_texture(&t1).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex_uav_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let bounded_srv_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let bindless_buf = [
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_tex, all_stages, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: all_stages != 0,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        // 1. Bounded SRV Title conflicting with owed root Tex1: PER_TEX_TRACK implies exact
        //    root+buffer resource barriers on the non-narrowed slot.
        let bounded_chain = [
            mk(&p1, &tex_uav_buf, true, 0, None),
            mk(&p2, &bounded_srv_buf, false, 0, Title),
        ];
        // 2. Bindless `unbounded_textures` Title: while Tex1's child views are tracked
        //    (<= MAX_TRACKED_CHILD_VIEWS), bindless SRVs list Tex1 + every tracked child view;
        //    once child-view tracking overflows, `resolve_tex_resource_barrier` fails closed (`None`).
        let bindless_chain = [
            mk(&p1, &tex_uav_buf, true, 0, None),
            mk(&p2, &bindless_buf, false, 0xff, Title),
        ];
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None)); // rely on PER_TEX imply
        let (planned, _) = plan_with_mode(
            &metal,
            &bounded_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        let (planned_bindless_childless, _) = plan_with_mode(
            &metal,
            &bindless_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        let child = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let child_ptr = Retained::as_ptr(&child.tex) as *const _ as usize;
        let (planned_bindless_with_child, _) = plan_with_mode(
            &metal,
            &bindless_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        tex1.alive.mark_child_views_overflow();
        let (planned_bindless_overflow, _) = plan_with_mode(
            &metal,
            &bindless_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
        assert_eq!(planned.active[1].1, Title);
        assert!(
            !planned.buffer_only_synthetic[1],
            "conflicting SRV Title must stay non-narrowed"
        );
        let res = planned.resource_barriers[1]
            .as_ref()
            .expect("PER_TEX_TRACK must imply tex resource barriers for bounded conflicting Title");
        let root_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        assert!(
            res.iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root_ptr),
            "resource list must contain owed root Tex1"
        );
        assert!(
            !planned_bindless_childless.buffer_only_synthetic[1],
            "bindless Title must stay non-narrowed (may sample owed roots)"
        );
        let bindless_res = planned_bindless_childless.resource_barriers[1]
            .as_ref()
            .expect("unbounded_textures with childless owed root must resolve root resource barrier");
        assert!(
            bindless_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root_ptr),
            "bindless resource list must contain childless owed root Tex1"
        );
        let with_child_res = planned_bindless_with_child.resource_barriers[1]
            .as_ref()
            .expect("unbounded_textures with tracked child view must list root + child view");
        assert!(
            with_child_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root_ptr)
                && with_child_res
                    .iter()
                    .any(|r| Retained::as_ptr(r) as *const _ as usize == child_ptr),
            "bindless resource list must contain both root Tex1 and its tracked child view"
        );
        assert!(
            planned_bindless_overflow.resource_barriers[1].is_none(),
            "unbounded_textures next wave must fail closed once child-view tracking overflows"
        );
    }

    #[test]
    fn tex_resource_barriers_raw_with_bindless_srv_emits_root_texture() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
        use objc2_metal::{
            MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLDispatchType,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex_uav_buf = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let bindless_srv = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_tex, all_stages| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(false)));
        let off = [
            mk(&p1, &tex_uav_buf, true, 0),
            mk(&p2, &bindless_srv, false, 0xff),
        ];
        let (planned_off, _) = plan_with_mode(
            &metal,
            &off,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        assert!(!planned_off.buffer_only_synthetic[1]);
        assert!(
            planned_off.resource_barriers[1].is_none(),
            "default OFF must keep full scope (no resource list)"
        );

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let on = [
            mk(&p1, &tex_uav_buf, true, 0),
            mk(&p2, &bindless_srv, false, 0xff),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &on,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        assert_eq!(planned.active[1].1, Required);
        assert!(
            !planned.buffer_only_synthetic[1],
            "bindless SRV reader still needs a non-narrowed barrier slot"
        );
        let res = planned.resource_barriers[1]
            .as_ref()
            .expect("TEX_RESOURCE_BARRIERS must emit exact root MTLTexture + buffer list");
        let root_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        assert!(
            res.iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root_ptr),
            "resource list must contain root Tex1"
        );
        assert!(
            res.iter().any(|r| {
                Retained::as_ptr(r) as *const _ as usize
                    == Retained::as_ptr(&pool.buf) as *const _ as usize
            }),
            "resource list must contain written MTLBuffer"
        );

        let queue = metal.dev.newCommandQueue().expect("queue");
        let cb = queue.commandBuffer().expect("cb");
        let e = cb
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("encoder");
        assert!(encode_resource_barrier(&e, res));
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
    }

    #[test]
    fn tex_resource_barriers_war_and_child_view_use_root() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.mips = 4;
        tex_desc.unordered_access = true;
        let tex1 = metal.create_texture(&tex_desc).unwrap();
        let view_srv = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 4),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let view_uav = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let mut tex2_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        tex2_desc.unordered_access = true;
        let tex2 = metal.create_texture(&tex2_desc).unwrap();
        metal.write_texture(&heap, 0, &view_srv, 0.0);
        metal.write_texture(&heap, 1, &view_uav, 0.0);
        metal.write_texture(&heap, 2, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool]);
        let root1 = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        assert_eq!(root_texture_identity(&heap, 1), SlotTexId::KnownRoot(root1));
        let root2 = match root_texture_identity(&heap, 2) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };

        // Wave 0: write Tex2 (owed) + read Tex1 SRV. Wave 1: write Tex1 UAV child (WAR on Tex1).
        let w0 = [
            HeapRange {
                start: 2,
                end: 3,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let w1_uav = [
            HeapRange {
                start: 1,
                end: 2,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let srv_only = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_tex| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let war = [mk(&p1, &w0, true), mk(&p2, &w1_uav, true)];
        let (planned_war, _) = plan_with_mode(
            &metal,
            &war,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert_eq!(planned_war.active[1].1, Required);
        assert!(!planned_war.buffer_only_synthetic[1]);
        let war_res = planned_war.resource_barriers[1]
            .as_ref()
            .expect("WAR next-wave write must list root Tex1");
        assert!(
            war_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root1),
            "WAR resource list must contain root Tex1"
        );
        assert!(
            war_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root2),
            "prior owed Tex2 write must also be listed"
        );

        // Child-view write then different child-view read of same root Tex1.
        let child_raw = [mk(&p1, &w1_uav, true), mk(&p2, &srv_only, false)];
        let (planned_child, _) = plan_with_mode(
            &metal,
            &child_raw,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        let child_res = planned_child.resource_barriers[1]
            .as_ref()
            .expect("child UAV → child SRV must list root Tex1 and both child views");
        let view_srv_res = bound_child_texture_view(&heap, 0).expect("child SRV view in heap");
        let view_srv_ptr = Retained::as_ptr(&view_srv_res) as *const _ as usize;
        assert!(
            child_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root1),
            "child-view RAW must barrier the root MTLTexture"
        );
        assert!(
            child_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == view_srv_ptr),
            "child-view RAW must also barrier the consumer's bound SRV child view"
        );
    }

    #[test]
    fn tex_resource_barriers_fail_closed_cases() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 32).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Float, true));

        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let buf_tex = metal
            .create_texture_over_memory(
                &pool,
                // SAFETY: `base` backs `pool` for 65536 bytes.
                unsafe { base.add(4096) },
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        metal.write_texture(&heap, 3, &buf_tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex_uav = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let tex_srv = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let typed_uav = [
            HeapRange {
                start: 2,
                end: 3,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let btex_uav = [
            HeapRange {
                start: 3,
                end: 4,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_tex, all_writes, complete, untracked| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes,
                heap_write_mask: if all_writes {
                    baremetal_backend::backend::HEAP_WRITE_BOTH
                } else {
                    0
                },
                ranges,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: untracked,
                untracked_writes: untracked,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let cases: [(&str, [Dispatch<'_, Metal>; 2]); 4] = [
            (
                "untracked_resources",
                [
                    mk(&p1, &tex_uav, true, false, true, true),
                    mk(&p2, &tex_srv, false, false, true, false),
                ],
            ),
            (
                "all_writes",
                [
                    mk(&p1, &tex_uav, true, true, true, false),
                    mk(&p2, &tex_srv, false, false, true, false),
                ],
            ),
            (
                "!ranges_complete",
                [
                    mk(&p1, &tex_uav, true, false, false, false),
                    mk(&p2, &tex_srv, false, false, true, false),
                ],
            ),
            (
                "buffer-backed texture",
                [
                    mk(&p1, &btex_uav, true, false, true, false),
                    mk(&p2, &tex_srv, false, false, true, false),
                ],
            ),
        ];
        for (name, chain) in cases {
            let (planned, _) = plan_with_mode(
                &metal,
                &chain,
                true,
                true,
                DependencyMode::Off,
                |_| false,
                &resolve,
            );
            assert!(
                planned.resource_barriers[1].is_none(),
                "{name} must fail closed to full scope"
            );
        }
        // TypedBuffer write now resolves to both backing MTLBuffer and TypeTextureBuffer view.
        let typed_chain = [
            mk(&p1, &typed_uav, true, false, true, false),
            mk(&p2, &tex_srv, false, false, true, false),
        ];
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &typed_chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        let typed_res = planned_typed.resource_barriers[1]
            .as_ref()
            .expect("TypedBuffer write must resolve backing buffer + TypeTextureBuffer view");
        assert!(
            typed_res.len() >= 2,
            "TypedBuffer resource barrier must include both backing MTLBuffer and texture-buffer view"
        );

        // >16 unique resources → fail closed (10 buffers + 10 root textures).
        let heap_wide = metal.create_heap(HeapKind::Resource, 32).unwrap();
        let pools: Vec<_> = (0..10).map(|_| metal.host_buffer(256).unwrap()).collect();
        for (i, (buf, b)) in pools.iter().enumerate() {
            metal.write_buffer(&heap_wide, i, buf, *b, 64);
        }
        let mut many_tex = Vec::new();
        for i in 0..10 {
            let mut td = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            td.unordered_access = true;
            let t = metal.create_texture(&td).unwrap();
            metal.write_texture(&heap_wide, 10 + i, &t, 0.0);
            many_tex.push(t);
        }
        let r_wide = [HeapRange {
            start: 0,
            end: 20,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let r_read = [HeapRange {
            start: 10,
            end: 11,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk_wide = |pipe, ranges, writes_tex| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap_wide),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let pool_refs: Vec<_> = pools.iter().map(|(b, _)| b).collect();
        let resolve_wide = pool_resolver(&pool_refs);
        let wide = [
            mk_wide(&p1, &r_wide, true),
            mk_wide(&p2, &r_read, false),
        ];
        let (planned_wide, _) = plan_with_mode(
            &metal,
            &wide,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve_wide,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        assert!(
            planned_wide.resource_barriers[1].is_none(),
            ">16 resources must fail closed to full scope"
        );
        let _ = many_tex;
    }

    #[test]
    fn buffer_write_then_bindless_texture_only_reader_elides_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        // Legacy pool_pairs [4..6) creates a false Pass 1 conflict; plan_waves elides via exact roots.
        let buf_pair_write = [HeapRange {
            start: 4,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }];
        let tex_ro_and_pair = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: false,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let mk = |pipe, ranges, roots, all_stages, unbounded_buffers| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers,
                unbounded_textures: all_stages != 0 && !unbounded_buffers,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(roots),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        // Buffer UAV write (slot 4) then texture-only bindless reader with disjoint slot 5.
        let chain = [
            mk(&p1, &buf_pair_write, vec![(4, true)], 0, false),
            mk(
                &p2,
                &tex_ro_and_pair,
                vec![(5, false), (0, false)],
                0xff,
                false,
            ),
        ];
        let mut next_wave = Wave::default();
        next_wave.add(&metal, &chain[1], false, false, &resolve);
        assert_eq!(
            next_wave.unknown & RAW_BINDLESS,
            0,
            "unbounded_buffers=false must not set RAW_BINDLESS"
        );
        assert_eq!(next_wave.unknown & HEAP_UNKNOWN, 0);
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Elide,
            |d| d.heap_access.unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            planned.active[1].1,
            None,
            "texture-only bindless cannot alias pure buffer UAV writes"
        );

        // unbounded_buffers=true on the reader keeps the barrier (RAW_BINDLESS blocks can_join).
        let bindless_buf = [
            mk(&p1, &buf_pair_write, vec![(4, true)], 0, false),
            mk(
                &p2,
                &tex_ro_and_pair,
                vec![(5, false), (0, false)],
                0xff,
                true,
            ),
        ];
        let (planned_buf, _) = plan_with_mode(
            &metal,
            &bindless_buf,
            true,
            true,
            DependencyMode::Elide,
            |d| d.heap_access.unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            planned_buf.active[1].1,
            Required,
            "unbounded buffer bindless must keep the synthetic barrier"
        );
        assert!(
            planned_buf.buffer_only_synthetic[1],
            "RAW_BINDLESS without typed reads and with no owed tex write must narrow to Buffers"
        );

        // Unbounded + typed reads with ZERO live typed views in `heap`: proves zero Texture-L1
        // overlap and narrows to `Buffers`; once an aliasing typed view over `pool` exists in
        // `heap`, keeps barrier and fails closed to full Buffers|Textures (#211).
        let mk_typed = |pipe, ranges, roots, all_stages, unbounded_buffers| {
            let mut d = mk(pipe, ranges, roots, all_stages, unbounded_buffers);
            d.heap_access.reads_typed_buffers = true;
            d.heap_access.unbounded_typed_buffers = unbounded_buffers;
            d
        };
        let bindless_typed_empty = [
            mk(&p1, &buf_pair_write, vec![(4, true)], 0, false),
            mk_typed(
                &p2,
                &tex_ro_and_pair,
                vec![(5, false), (0, false)],
                0xff,
                true,
            ),
        ];
        let (planned_empty, _) = plan_with_mode(
            &metal,
            &bindless_typed_empty,
            true,
            true,
            DependencyMode::Elide,
            |d| d.heap_access.unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_empty.active[1].1, Required);
        assert!(
            planned_empty.buffer_only_synthetic[1],
            "zero live typed views in heap proves zero #211 Texture-L1 alias"
        );

        assert!(metal.write_typed_buffer(&heap, 6, &pool, base, 64, Format::R32Float, false));
        let bindless_typed = [
            mk(&p1, &buf_pair_write, vec![(4, true)], 0, false),
            mk_typed(
                &p2,
                &tex_ro_and_pair,
                vec![(5, false), (0, false)],
                0xff,
                true,
            ),
        ];
        let (planned_typed, _) = plan_with_mode(
            &metal,
            &bindless_typed,
            true,
            true,
            DependencyMode::Elide,
            |d| d.heap_access.unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_typed.active[1].1, Required);
        assert!(
            !planned_typed.buffer_only_synthetic[1],
            "unbounded + typed reads with live aliasing typed view must fail closed to full Buffers|Textures"
        );
    }

    #[test]
    fn disjoint_root_texture_waw_elides_while_same_root_keeps_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        let mut t1 = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        t1.unordered_access = true;
        let mut t2 = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        t2.unordered_access = true;
        let tex1 = metal.create_texture(&t1).unwrap();
        let tex2 = metal.create_texture(&t2).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let pair_and_tex0 = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: true,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let pair_and_tex1 = [
            HeapRange {
                start: 1,
                end: 2,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 6,
                writes: true,
                fragment: false,
                pool_pairs: true,
            },
        ];
        let mk = |pipe, ranges, tex_slot, buf_slot| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(buf_slot, true), (tex_slot, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let disjoint = [
            mk(&p1, &pair_and_tex0, 0, 4),
            mk(&p2, &pair_and_tex1, 1, 5),
        ];
        let mut w0 = Wave::default();
        w0.add(&metal, &disjoint[0], false, false, &resolve);
        assert_eq!(
            w0.unknown & HEAP_UNKNOWN,
            0,
            "KnownRoot texture writes must not set HEAP_UNKNOWN"
        );
        let (planned_dj, _) = plan_with_mode(
            &metal,
            &disjoint,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned_dj.active[1].1,
            None,
            "disjoint root texture WAW + disjoint buffers must elide"
        );

        let same_root = [
            mk(&p1, &pair_and_tex0, 0, 4),
            mk(&p2, &pair_and_tex0, 0, 5),
        ];
        let (planned_same, _) = plan_with_mode(
            &metal,
            &same_root,
            true,
            true,
            DependencyMode::Elide,
            |_| false,
            &resolve,
        );
        assert_eq!(
            planned_same.active[1].1,
            Required,
            "same-root texture WAW must keep barrier"
        );
    }

    #[test]
    fn tex_resource_barriers_list_root_and_bound_child_view() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let mut tex_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        tex_desc.mips = 4;
        tex_desc.unordered_access = true;
        let tex = metal.create_texture(&tex_desc).unwrap();
        let view_uav = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 0, &view_uav, 0.0);
        let resolve = pool_resolver(&[&pool]);
        let root_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        let view_res = bound_child_texture_view(&heap, 0).expect("child view stored in heap");
        let view_ptr = Retained::as_ptr(&view_res) as *const _ as usize;
        assert_ne!(root_ptr, view_ptr, "child view must differ from root ptr");

        let uav = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let srv = [
            HeapRange {
                start: 0,
                end: 1,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let mk = |pipe, ranges, writes_tex| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let chain = [mk(&p1, &uav, true), mk(&p2, &srv, false)];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        let res = planned.resource_barriers[1]
            .as_ref()
            .expect("child-view write must emit resource barrier");
        let ptrs: Vec<usize> = res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(
            ptrs.contains(&root_ptr),
            "resource list must contain root MTLTexture"
        );
        assert!(
            ptrs.contains(&view_ptr),
            "resource list must also contain bound child view (AGX view-cache sync)"
        );
    }

    /// Mirrors `plan_inner` switch selection for COMPUTE_DEPGRAPH / COMPUTE_FUSION (default off).
    fn select_hazard_opts(
        buffer_barriers: bool,
        same_pipe_free: bool,
        depgraph: bool,
        fusion: bool,
        untracked: bool,
    ) -> (bool, bool) {
        let same_pipe_free = same_pipe_free || fusion;
        let depgraph = depgraph && !(untracked && buffer_barriers);
        (depgraph, same_pipe_free)
    }

    #[test]
    fn compute_depgraph_and_fusion_selection_matches_s298_s301() {
        assert_eq!(
            select_hazard_opts(true, false, true, true, false),
            (true, true),
            "depgraph wins; fusion also raises same_pipe_free"
        );
        assert_eq!(
            select_hazard_opts(true, true, false, true, false),
            (false, true),
            "fusion alone keeps same-pipe free"
        );
        assert_eq!(
            select_hazard_opts(true, false, false, false, false),
            (false, false),
            "flag-off inferred path"
        );
        assert_eq!(
            select_hazard_opts(true, false, true, false, true),
            (false, false),
            "untracked + buffer barriers: title-only depgraph suppressed (s301)"
        );
        assert_eq!(
            select_hazard_opts(true, false, true, true, true),
            (false, true),
            "fusion alone still applies when depgraph is suppressed"
        );
        assert_eq!(
            select_hazard_opts(false, false, true, false, true),
            (true, false),
            "explicit buffer-barriers off still selects depgraph"
        );
    }

    #[test]
    fn compute_depgraph_fusion_switches_default_off() {
        assert!(!baremetal_core::switches::COMPUTE_DEPGRAPH.on_for(Option::None));
        assert!(!baremetal_core::switches::COMPUTE_FUSION.on_for(Option::None));
        assert!(baremetal_core::switches::COMPUTE_DEPGRAPH.on_for(Some(std::ffi::OsStr::new("1"))));
        assert!(baremetal_core::switches::COMPUTE_FUSION.on_for(Some(std::ffi::OsStr::new("1"))));
    }

    #[test]
    fn bindless_heap_write_mask_splits_buffer_and_texture_hazards() {
        use baremetal_backend::backend::{
            HEAP_WRITE_BOTH, HEAP_WRITE_BUFFERS, HEAP_WRITE_TEXTURES, HeapAccess, STAGE_FIRST,
        };
        let base = HeapAccess {
            all_stages: STAGE_FIRST,
            all_writes: true,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: true,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        };

        // 1. Buffer-only bindless UAV writer (no texture UAVs): must NOT trigger texture barriers or owed tex writes.
        let buf_only_bindless = HeapAccess {
            heap_write_mask: HEAP_WRITE_BUFFERS,
            buffer_only: true,
            ..base
        };
        assert!(buf_only_bindless.unbounded_buffer_writes());
        assert!(!buf_only_bindless.unbounded_texture_writes());
        assert!(heap_access_is_image_only(&buf_only_bindless));
        assert_eq!(heap_access_needs_tex_barrier_static(&buf_only_bindless, false), Some(false));
        assert_eq!(heap_access_has_tex_writes_static(&buf_only_bindless, false), Some(false));

        // 2. Image-SRV + bindless buffer-only UAV writer: fails closed on `range_writes_tex`
        //    and defers to heap root inspection (`None`) unless `TRUST_NO_TEX_WRITES=1`.
        let img_srv_buf_uav = HeapAccess {
            heap_write_mask: HEAP_WRITE_BUFFERS,
            buffer_only: false,
            ..base
        };
        assert!(img_srv_buf_uav.unbounded_buffer_writes());
        assert!(!img_srv_buf_uav.unbounded_texture_writes());
        assert!(heap_access_is_image_only(&img_srv_buf_uav));
        assert_eq!(heap_access_needs_tex_barrier_static(&img_srv_buf_uav, false), Option::None);
        assert_eq!(heap_access_has_tex_writes_static(&img_srv_buf_uav, false), Option::None);
        assert_eq!(heap_access_has_tex_writes_static(&img_srv_buf_uav, true), Some(true));

        // 3. Texture-only bindless UAV writer: triggers texture barrier/writes, NOT buffer unbounded writes.
        let tex_only_bindless = HeapAccess {
            heap_write_mask: HEAP_WRITE_TEXTURES,
            writes_textures: true,
            unbounded_buffers: false,
            unbounded_textures: true,
            ..base
        };
        assert!(!tex_only_bindless.unbounded_buffer_writes());
        assert!(tex_only_bindless.unbounded_texture_writes());
        assert!(!heap_access_is_image_only(&tex_only_bindless));
        assert_eq!(heap_access_needs_tex_barrier_static(&tex_only_bindless, false), Some(true));
        assert_eq!(heap_access_has_tex_writes_static(&tex_only_bindless, false), Some(true));

        // 4. Conservative default (`HEAP_WRITE_BOTH`) fails closed on both domains.
        let conservative = HeapAccess::default();
        assert_eq!(conservative.heap_write_mask, HEAP_WRITE_BOTH);
        assert!(conservative.unbounded_buffer_writes());
        assert!(conservative.unbounded_texture_writes());
        assert_eq!(heap_access_needs_tex_barrier_static(&conservative, false), Some(true));
        assert_eq!(heap_access_has_tex_writes_static(&conservative, false), Some(true));
        assert!(conservative.unbounded_textures, "default must fail closed");
    }

    #[test]
    fn prior_bindless_buffer_reads_do_not_block_raw_waw_tex_narrow() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_b1, base_b1) = metal.host_buffer(4096).unwrap();
        let (pool_b2, base_b2) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_b1, base_b1, 64);
        metal.write_buffer(&heap, 5, &pool_b2, base_b2, 64);
        assert!(metal.write_typed_buffer(&heap, 3, &pool_b2, base_b2, 64, Format::R32Float, false));
        assert!(metal.write_typed_buffer(&heap, 2, &pool_b1, base_b1, 64, Format::R32Float, false));
        let resolve = pool_resolver(&[&pool_b1, &pool_b2]);

        let raw_write_b1 = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_b2_and_raw_b1 = [
            HeapRange {
                start: 3,
                end: 4,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 4,
                end: 5,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let typed_alias_b1 = [HeapRange {
            start: 2,
            end: 3,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];

        let mk = |pipe, ranges, unbounded, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: if unbounded { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: unbounded,
                unbounded_buffers: unbounded,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        // Writer: bindless buffer reads + exact UAV write B1; reader typed B2 must narrow.
        let non_alias = [
            mk(&p1, &raw_write_b1, true, None),
            mk(&p2, &typed_b2_and_raw_b1, false, None),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &non_alias,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned.active[1].1, Required);
        assert!(
            planned.buffer_only_synthetic[1],
            "exact writes + read-only unbounded_buffers must not poison raw_waw tex narrowing"
        );

        // Aliasing typed on B1 stays full (#211).
        let alias = [
            mk(&p1, &raw_write_b1, true, None),
            mk(&p2, &typed_alias_b1, false, None),
        ];
        let (planned_alias, _) = plan_with_mode(
            &metal,
            &alias,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_alias.active[1].1, Required);
        assert!(
            !planned_alias.buffer_only_synthetic[1],
            "aliasing typed read must keep full Buffers|Textures"
        );
    }

    #[test]
    fn per_tex_next_wave_disjoint_uses_unbounded_textures_not_buffer_only() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let write_tex1_and_buf = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let read_tex2_and_buf = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, writes_tex, all_stages, unbounded_buf, unbounded_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: unbounded_buf,
                unbounded_textures: unbounded_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));
        // Next wave has unbounded_buffers=true + bounded disjoint Tex2 SRV (unbounded_textures=false,
        // buffer_only=false): must narrow to Buffers!
        let buf_bindless_only = [
            mk(&p1, &write_tex1_and_buf, true, 0, false, false, None),
            mk(&p2, &read_tex2_and_buf, false, 0xff, true, false, Title),
        ];
        let (planned_narrow, _) = plan_with_mode(
            &metal,
            &buf_bindless_only,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // Next wave has unbounded_textures=true: must fail closed (not narrow).
        let tex_bindless = [
            mk(&p1, &write_tex1_and_buf, true, 0, false, false, None),
            mk(&p2, &read_tex2_and_buf, false, 0xff, false, true, Title),
        ];
        let (planned_full, _) = plan_with_mode(
            &metal,
            &tex_bindless,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));

        assert!(
            planned_narrow.buffer_only_synthetic[1],
            "unbounded_buffers + bounded disjoint image SRV (unbounded_textures=false) must narrow"
        );
        assert!(
            !planned_full.buffer_only_synthetic[1],
            "unbounded_textures=true must fail closed and stay full"
        );
    }

    #[test]
    fn wave_add_splits_unbounded_buffer_and_texture_writes() {
        use crate::backend::{
            HEAP_WRITE_BUFFERS, HEAP_WRITE_TEXTURES, HeapAccess, HeapRange, Heaps, RootArgs,
        };
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let buf4 = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        let buf5 = [HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false }];
        let tex0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, all_writes, mask, unbounded_tex| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if all_writes || unbounded_tex { 0xff } else { 0 },
                all_writes,
                heap_write_mask: mask,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: (mask & HEAP_WRITE_TEXTURES) != 0,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: (mask & HEAP_WRITE_BUFFERS) != 0,
                unbounded_textures: unbounded_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // Texture-only bindless writes do NOT set ALL_WRITES on the buffer wave, can join a pure
        // disjoint buffer wave, and still block joining a texture-reading wave.
        let mut w_tex_uav = Wave::default();
        w_tex_uav.add(&metal, &mk(&p1, &buf4, true, HEAP_WRITE_TEXTURES, true), false, false, &resolve);
        w_tex_uav.finish();
        assert_eq!(w_tex_uav.unknown & ALL_WRITES, 0);

        let mut w_buf_only = Wave::default();
        w_buf_only.add(&metal, &mk(&p2, &buf5, false, 0, false), false, false, &resolve);
        w_buf_only.finish();
        assert!(w_tex_uav.can_join(&w_buf_only), "texture-only bindless UAV can join disjoint buffer-only wave");

        let mut w_tex_reader = Wave::default();
        w_tex_reader.add(&metal, &mk(&p2, &tex0, false, 0, false), false, false, &resolve);
        w_tex_reader.finish();
        assert!(!w_tex_uav.can_join(&w_tex_reader), "texture-only bindless UAV must conflict with texture reader");

        // Buffer bindless writes MUST set ALL_WRITES and block joining.
        let mut w_buf_uav = Wave::default();
        w_buf_uav.add(&metal, &mk(&p1, &buf4, true, HEAP_WRITE_BUFFERS, false), true, false, &resolve);
        w_buf_uav.finish();
        assert_ne!(w_buf_uav.unknown & ALL_WRITES, 0);
        assert!(!w_buf_uav.can_join(&w_buf_only));
    }

    #[test]
    fn allowlisted_nobounds_compute_clears_false_heap_unknown_while_preserving_oob_safety() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        // Env parser: only `nobounds_compute` paired with built-in allowlist protection enables bypass.
        assert!(!parse_allowlisted_nobounds_compute(Option::None, Some("default")));
        assert!(parse_allowlisted_nobounds_compute(Some("1"), Some("default")));
        assert!(!parse_allowlisted_nobounds_compute(Some("nobounds_compute"), Option::None));
        assert!(!parse_allowlisted_nobounds_compute(Some("nobounds_compute"), Some("0")));
        assert!(!parse_allowlisted_nobounds_compute(Some("nobounds_compute"), Some("off")));
        assert!(!parse_allowlisted_nobounds_compute(
            Some("nobounds_compute"),
            Some("deadbeef01234567"),
        ));
        for allow in ["default", "1", "on", "all", "default,0xdeadbeef01234567"] {
            assert!(
                parse_allowlisted_nobounds_compute(Some("nobounds_compute"), Some(allow)),
                "allow={allow}"
            );
        }

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (mut p_nobounds, _) = make_test_pipelines(&metal);
        p_nobounds.2 = false;
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let resolve = pool_resolver(&[&pool]);
        let r = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        let mk = |complete| Dispatch {
            pipeline: &p_nobounds,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // Default (nobounds not allowlisted): `!d.pipeline.2` MUST fail closed with HEAP_UNKNOWN.
        FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE.with(|c| c.set(Some(false)));
        let mut w_off = Wave::default();
        w_off.add(&metal, &mk(true), false, false, &resolve);
        assert_ne!(w_off.unknown & HEAP_UNKNOWN, 0);

        // Allowlisted nobounds_compute: `!d.pipeline.2` does not poison HEAP_UNKNOWN...
        FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE.with(|c| c.set(Some(true)));
        let mut w_on = Wave::default();
        w_on.add(&metal, &mk(true), false, false, &resolve);
        assert_eq!(w_on.unknown & HEAP_UNKNOWN, 0);
        // ...while incomplete ranges still fail closed!
        let mut w_inc = Wave::default();
        w_inc.add(&metal, &mk(false), false, false, &resolve);
        FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE.with(|c| c.set(Option::None));
        assert_ne!(w_inc.unknown & HEAP_UNKNOWN, 0);
    }

    #[test]
    fn resource_barrier_debt_windows_stay_separate_between_buffers_and_textures() {
        let (mut last_buf, mut last_tex) = (0usize, 0usize);
        // Buffer-only barrier at wave 3 clears buffer debt only; texture debt stays at 0.
        advance_resource_barrier_starts(3, true, false, &mut last_buf, &mut last_tex);
        assert_eq!((last_buf, last_tex), (3, 0));
        // Textures-only barrier at wave 5 clears texture debt only; buffer debt stays at 3.
        advance_resource_barrier_starts(5, false, true, &mut last_buf, &mut last_tex);
        assert_eq!((last_buf, last_tex), (3, 5));
        // Full scope barrier at wave 8 clears both domains.
        advance_resource_barrier_starts(8, true, true, &mut last_buf, &mut last_tex);
        assert_eq!((last_buf, last_tex), (8, 8));
    }

    #[test]
    fn raw_bindless_only_blocks_when_other_wave_writes_buffers() {
        let mk_wave = |s: Access, unk: u16| {
            let mut w = Wave::default();
            w.push_span(s, false);
            w.unknown = unk;
            w.finish();
            w
        };
        let ro_a = mk_wave(span(100, 120, false), 0);
        let ro_rb_a = mk_wave(span(100, 120, false), RAW_BINDLESS);
        let ro_rb_b = mk_wave(span(200, 220, false), RAW_BINDLESS);
        let wr_b = mk_wave(span(200, 220, true), 0);

        // Read-only bindless + read-only non-bindless (or read-only bindless) MUST join (pure RAR).
        assert!(ro_rb_a.can_join(&ro_a));
        assert!(ro_a.can_join(&ro_rb_a));
        assert!(ro_rb_a.can_join(&ro_rb_b));

        // Read-only bindless vs buffer writer MUST block both RAW and WAR.
        assert!(!wr_b.can_join(&ro_rb_a), "RAW with bindless buffer reader must block");
        assert!(!ro_rb_a.can_join(&wr_b), "WAR with bindless buffer reader must block");

        // History::classify must not report RAW_BINDLESS when neither wave writes buffers.
        let mut history = History::default();
        history.advance(&ro_rb_a, None, false);
        assert_eq!(history.classify(&ro_a.intervals, ro_a.unknown, 0) & RAW_BINDLESS, 0);
        assert_ne!(history.classify(&wr_b.intervals, wr_b.unknown, 0) & RAW_BINDLESS, 0);

        // Multi-wave join in plan_waves: Wave 0 (RO) joins Wave 1 (RO + RAW_BINDLESS), and the
        // merged Wave 0+1 MUST still block Wave 2 (buffer write) for WAR!
        let baseline = [None, Required, Required];
        let ranges = [
            (span(100, 120, false), 0),
            (span(140, 160, false), RAW_BINDLESS),
            (span(200, 220, true), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (1, vec![None, None, Required])
        );
    }

    #[test]
    fn pool_resolve_miss_fails_closed_for_stitched_and_untracked_buffers() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        let miss_resolve = |_: u64, _: u64| Option::None;
        let known_resolve = pool_resolver(&[&pool]);

        let pp = [HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true }];
        let mk = |pipe, root_slot, va_aliases| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &pp,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(vec![(root_slot, true)]),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // PoolRanges miss (stitched/transient alias buffer): MUST fail closed (`HEAP_UNKNOWN`) and
        // keep the barrier rather than mixing raw Metal GPU VAs with CPU backing addresses.
        for va_aliases in [false, true] {
            let disjoint = [mk(&p1, 4, va_aliases), mk(&p2, 5, va_aliases)];
            let mut w = Wave::default();
            w.add(&metal, &disjoint[0], false, false, &miss_resolve);
            assert_ne!(
                w.unknown & HEAP_UNKNOWN,
                0,
                "stitched/untracked PoolRanges miss must set HEAP_UNKNOWN"
            );
            let (planned_miss, _) = plan_with_mode(
                &metal,
                &disjoint,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                &miss_resolve,
            );
            assert_eq!(
                planned_miss.active[1].1, Required,
                "PoolRanges miss must never elide synthetic barriers"
            );

            // Positive control: when PoolRanges resolves both pool slices into CPU backing space,
            // disjoint slices still elide cleanly while overlapping slices keep Required.
            let (planned_dj, _) = plan_with_mode(
                &metal,
                &disjoint,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                &known_resolve,
            );
            assert_eq!(planned_dj.active[1].1, None);

            let overlap = [mk(&p1, 4, va_aliases), mk(&p2, 4, va_aliases)];
            let (planned_ov, _) = plan_with_mode(
                &metal,
                &overlap,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                &known_resolve,
            );
            assert_eq!(planned_ov.active[1].1, Required);
        }
    }

    #[test]
    fn heap_placed_textures_track_disjointness_and_fail_closed_on_aliasing() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_metal::{
            MTLDevice as _, MTLHeap as _, MTLHeapDescriptor, MTLPixelFormat, MTLStorageMode,
            MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let hd = MTLHeapDescriptor::new();
        hd.setSize(1 << 20);
        hd.setStorageMode(MTLStorageMode::Private);
        let Some(mtl_heap) = metal.dev.newHeapWithDescriptor(&hd) else {
            return;
        };
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: plain size properties of a fresh descriptor.
        unsafe {
            td.setWidth(16);
            td.setHeight(16);
            td.setMipmapLevelCount(1);
        }
        td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        td.setStorageMode(MTLStorageMode::Private);
        let Some(placed_a) = mtl_heap.newTextureWithDescriptor(&td) else {
            return;
        };
        let Some(placed_b) = mtl_heap.newTextureWithDescriptor(&td) else {
            return;
        };

        // Bind both heap-placed textures directly into descriptor slots 0 and 1.
        let bind_placed = |index: usize, tex: &Retained<ProtocolObject<dyn MTLTexture>>| {
            let gpu_id = (index as u64) + 1;
            // SAFETY: index is within live coherent heap.
            unsafe {
                heap.contents_ptr().add(index).write([0, gpu_id, 0]);
            }
            let res: Res = ProtocolObject::from_ref(&**tex).retain();
            let id = Retained::as_ptr(tex) as usize;
            if let Some(dense_cell) = &heap.dense {
                let mut dense = dense_cell.borrow_mut();
                dense.set_entry(
                    index,
                    Some(id),
                    move || crate::gfx::DenseAlloc {
                        res,
                        alive: crate::metal::Alive::new(),
                        is_texture: true,
                    },
                    Option::None,
                    false,
                );
            } else {
                heap.refs.borrow_mut().insert(
                    index,
                    std::rc::Rc::new((res, Option::None, crate::metal::Alive::new())),
                );
            }
        };
        bind_placed(0, &placed_a);
        bind_placed(1, &placed_b);

        assert!(matches!(root_texture_identity(&heap, 0), SlotTexId::HeapPlaced(_)));
        assert!(matches!(root_texture_identity(&heap, 1), SlotTexId::HeapPlaced(_)));

        let write_a_and_buf = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let read_b_and_buf = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let read_a_and_buf = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        let resolve = pool_resolver(&[&pool]);

        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));

        // 1. Non-aliased pass: disjoint heap-placed textures narrow to Buffers.
        let disjoint = [
            mk(&p1, &write_a_and_buf, true, None),
            mk(&p2, &read_b_and_buf, false, Title),
        ];
        let (planned_dj, _) = plan_with_mode(
            &metal,
            &disjoint,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // 2. Same heap-placed texture RAW stays Full and does NOT enter memoryBarrierWithResources.
        let same = [
            mk(&p1, &write_a_and_buf, true, None),
            mk(&p2, &read_a_and_buf, false, Title),
        ];
        let (planned_same, _) = plan_with_mode(
            &metal,
            &same,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // 3. Aliasing barrier anywhere in the pass MUST fail closed on HeapPlaced disjointness!
        let aliased_pass = [
            mk(&p1, &write_a_and_buf, true, BarrierBefore::Aliasing),
            mk(&p2, &read_b_and_buf, false, Title),
        ];
        let (planned_alias, _) = plan_with_mode(
            &metal,
            &aliased_pass,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));

        assert!(
            planned_dj.buffer_only_synthetic[1],
            "disjoint heap-placed textures in non-aliased pass must narrow under PER_TEX_TRACK"
        );
        assert!(
            !planned_same.buffer_only_synthetic[1],
            "same heap-placed texture RAW must stay Full"
        );
        assert!(
            planned_same.resource_barriers[1].is_none(),
            "heap-placed texture must not use per-resource memoryBarrierWithResources"
        );
        assert!(
            !planned_alias.buffer_only_synthetic[1],
            "Aliasing barrier in pass must fail closed on heap-placed texture disjointness"
        );
    }

    #[test]
    fn owed_buf_write_elides_read_only_barriers_and_emits_textures_only_scope() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let buf_read = [HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false }];
        let buf_write = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        let tex_read = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let tex_write = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Pure read-only waves on both sides: redundant Title barrier is elided to None!
        let ro_chain = [
            mk(&p1, &buf_read, false, None),
            mk(&p2, &tex_read, false, Title),
        ];
        let (planned_ro, _) = plan_with_mode(
            &metal,
            &ro_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_ro.active[1].1, None);
        assert_eq!(planned_ro.planned_scope[1], PlannedScope::None);

        // 2. Read-only wave followed by buffer writer (WAR): MUST NOT elide barrier!
        let war_chain = [
            mk(&p1, &buf_read, false, None),
            mk(&p2, &buf_write, false, Title),
        ];
        let (planned_war, _) = plan_with_mode(
            &metal,
            &war_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_war.active[1].1, Title);
        assert_ne!(planned_war.planned_scope[1], PlannedScope::None);

        // 3. Texture-only writer (!owed_buf_write && owed_tex_write) -> texture-only reader
        //    (!wave_writes_buf): emits PlannedScope::Textures (NOT Full)!
        let tex_only_chain = [
            mk(&p1, &tex_write, true, None),
            mk(&p2, &tex_read, false, Title),
        ];
        let (planned_tex, _) = plan_with_mode(
            &metal,
            &tex_only_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_tex.active[1].1, Title);
        assert_eq!(planned_tex.planned_scope[1], PlannedScope::Textures);

        // Textures-only scope + TEX_RESOURCE: list the owed root MTLTexture (not every write buffer).
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let (planned_tex_res, _) = plan_with_mode(
            &metal,
            &tex_only_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        let tex_res = planned_tex_res.resource_barriers[1]
            .as_ref()
            .expect("Textures-only Title must emit memoryBarrierWithResources for owed UAV");
        let root_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        assert!(
            tex_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root_ptr),
            "resource list must contain the owed root texture"
        );
        assert!(
            tex_res.len() <= 4,
            "Textures-only resource barrier must stay tiny (got {})",
            tex_res.len()
        );

        // 4. Texture-only writer -> buffer writer (potential buffer WAR): keeps PlannedScope::Full!
        let tex_then_buf_write = [
            mk(&p1, &tex_write, true, None),
            mk(&p2, &buf_write, false, Title),
        ];
        let (planned_tbw, _) = plan_with_mode(
            &metal,
            &tex_then_buf_write,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_tbw.active[1].1, Title);
        assert_eq!(planned_tbw.planned_scope[1], PlannedScope::Full);

        // 5. Aliasing barrier between read-only waves is NEVER elided!
        let alias_ro = [
            mk(&p1, &tex_read, false, None),
            mk(&p2, &tex_read, false, BarrierBefore::Aliasing),
        ];
        let (planned_al, _) = plan_with_mode(
            &metal,
            &alias_ro,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_al.active[1].1, BarrierBefore::Aliasing);
        assert_eq!(planned_al.planned_scope[1], PlannedScope::Full);
    }

    #[test]
    fn interval_set_small_waw_kept_large_waw_elided_raw_war_always_kept() {
        const THRESH: u64 = 65_536;
        let mk = |start: u64, end: u64, w: bool| {
            let mut s = IntervalSet::default();
            s.set_track_waw_max(THRESH);
            s.push(start, end, w);
            s.normalize();
            s
        };
        // Small histogram buffer (1 KiB): WAW MUST be kept!
        let small_w1 = mk(0x1000, 0x1400, true);
        let small_w2 = mk(0x1000, 0x1400, true);
        assert!(small_w1.conflicts_raw_war_or_small_waw(&small_w2, THRESH));

        // Large world/tile pool (1 MiB): pure WAW is elided, RAW/WAR still kept!
        let big_w1 = mk(0x100_0000, 0x110_0000, true);
        let big_w2 = mk(0x100_0000, 0x110_0000, true);
        let big_r2 = mk(0x104_0000, 0x108_0000, false);
        assert!(big_w1.conflicts_with(&big_w2));
        assert!(!big_w1.conflicts_raw_war_or_small_waw(&big_w2, THRESH));
        assert!(big_w1.conflicts_raw_war_or_small_waw(&big_r2, THRESH));
        assert!(big_r2.conflicts_raw_war_or_small_waw(&big_w1, THRESH));
        // Small write overlapping a large pool write MUST still keep WAW!
        let tiny_inside_big = mk(0x102_0000, 0x102_0100, true);
        assert!(big_w1.conflicts_raw_war_or_small_waw(&tiny_inside_big, THRESH));
    }

    #[test]
    fn per_tex_track_unpoisoned_by_mixed_wave_untracked_and_pool_pairs() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let (root_buf, _) = metal.host_buffer(256).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let off_b = unsafe { base.add(256) };
        let off_c = unsafe { base.add(512) };
        metal.write_buffer(&heap, 4, &pool, base, 64);
        metal.write_buffer(&heap, 5, &pool, off_b, 64);
        metal.write_buffer(&heap, 6, &pool, off_c, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let tex1_uav_and_pp = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true },
        ];
        let buf_only_write = [
            HeapRange { start: 6, end: 7, writes: true, fragment: false, pool_pairs: false },
        ];
        let tex2_srv_and_pp = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true },
        ];
        let tex1_srv_and_pp = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true },
        ];

        let mk = |pipe, ranges, writes_tex, complete, untracked, resources, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources,
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: untracked,
                untracked_writes: untracked,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // Mixed Wave 0: [D0 tex1 writer with untracked root buf + pool_pairs,
        // D1 buffer-only (!writes_textures) with !ranges_complete].
        // Wave 1 (after Title): disjoint tex2 reader + untracked root buf + pool_pairs.
        let disjoint_chain = [
            mk(&p1, &tex1_uav_and_pp, true, true, true, vec![&root_buf], None),
            mk(&p2, &buf_only_write, false, false, false, Vec::new(), None),
            mk(&p1, &tex2_srv_and_pp, false, true, true, vec![&root_buf], Title),
        ];
        // Same Wave 0 followed by Wave 1 reading tex1 (real same-root RAW hazard -> must stay Full).
        let conflict_chain = [
            mk(&p1, &tex1_uav_and_pp, true, true, true, vec![&root_buf], None),
            mk(&p2, &buf_only_write, false, false, false, Vec::new(), None),
            mk(&p1, &tex1_srv_and_pp, false, true, true, vec![&root_buf], Title),
        ];

        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));
        let (planned_dj, _) = plan_with_mode(
            &metal,
            &disjoint_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let (planned_cf, _) = plan_with_mode(
            &metal,
            &conflict_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_WAVE_NARROW.with(|c| c.set(Option::None));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));

        assert_eq!(planned_dj.active[1].1, None, "D0 and D1 must share Wave 0");
        assert!(
            planned_dj.buffer_only_synthetic[2],
            "mixed-wave buffer-only dispatch, untracked root buf, and pool_pairs must not poison per_tex_track"
        );
        assert_eq!(planned_dj.planned_scope[2], PlannedScope::Buffers);
        assert_eq!(planned_cf.active[1].1, None, "D0 and D1 must share Wave 0");
        assert!(
            !planned_cf.buffer_only_synthetic[2],
            "real same-root texture RAW must still fail closed to Full"
        );
        assert_eq!(planned_cf.planned_scope[2], PlannedScope::BuffersScopePlusTexResources);
        assert!(planned_cf.resource_barriers[2].is_some());
    }

    #[test]
    fn tex_resource_barrier_allows_listed_untracked_and_bounded_next_pool_pairs() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool_a, base_a) = metal.host_buffer(4096).unwrap();
        let (pool_b, base_b) = metal.host_buffer(4096).unwrap();
        let (root_buf, _) = metal.host_buffer(256).unwrap();
        metal.write_buffer(&heap, 4, &pool_a, base_a, 64);
        metal.write_buffer(&heap, 5, &pool_b, base_b, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.mips = 2;
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        let resolve = pool_resolver(&[&pool_a, &pool_b]);

        let tex1_uav = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let buf_only_write = [
            HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_bounded_pp = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true },
        ];
        let mk = |pipe, ranges, writes_tex, unbounded_tex, untracked, resources, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources,
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unbounded_tex { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: unbounded_tex,
                va_aliases: false,
                untracked_resources: untracked,
                untracked_writes: untracked,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        let chain = [
            mk(&p1, &tex1_uav, true, false, true, vec![&root_buf], None),
            mk(&p2, &buf_only_write, false, false, false, Vec::new(), None),
            mk(&p1, &next_bounded_pp, false, false, true, vec![&root_buf], Title),
        ];
        // Negative control 1: untracked_resources with empty d.resources must fail closed.
        let empty_untracked = [
            mk(&p1, &tex1_uav, true, false, true, Vec::new(), None),
            mk(&p2, &next_bounded_pp, false, false, false, Vec::new(), Title),
        ];
        // Negative control 1b: unbounded_textures on next must fail closed (cannot enumerate child SRV views).
        let unbounded_tex_next = [
            mk(&p1, &tex1_uav, true, false, true, vec![&root_buf], None),
            mk(&p2, &next_bounded_pp, false, true, false, Vec::new(), Title),
        ];

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let (planned_empty, _) = plan_with_mode(
            &metal,
            &empty_untracked,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // Once `tex1` child-view tracking overflows, `unbounded_textures` on next must fail closed.
        let _tex1_child = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        tex1.alive.mark_child_views_overflow();
        let (planned_unb_tex, _) = plan_with_mode(
            &metal,
            &unbounded_tex_next,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // >RESOURCE_BARRIER_MAX unique buffers in next pool_pairs with bounded texture splits
        // into `BuffersScopePlusTexResources` (MTLBarrierScope::Buffers + exact texture list).
        let wide_bufs = RESOURCE_BARRIER_MAX + 2;
        let heap_wide = metal.create_heap(HeapKind::Resource, wide_bufs + 8).unwrap();
        metal.write_texture(&heap_wide, 0, &tex1, 0.0);
        let wide_pools: Vec<_> = (0..wide_bufs).map(|_| metal.host_buffer(256).unwrap()).collect();
        for (i, (buf, b)) in wide_pools.iter().enumerate() {
            metal.write_buffer(&heap_wide, 1 + i, buf, *b, 64);
        }
        let wide_tex_uav = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let wide_next_pp = [
            HeapRange { start: 1, end: 1 + wide_bufs, writes: true, fragment: false, pool_pairs: true },
        ];
        let mk_wide = |pipe, ranges, writes_tex, all_stages, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap_wide), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        let wide_chain = [
            mk_wide(&p1, &wide_tex_uav, true, 0, None),
            mk_wide(&p2, &wide_next_pp, false, 0, Title),
        ];
        let (planned_wide, _) = plan_with_mode(
            &metal,
            &wide_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &|_, _| Option::None,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        assert_eq!(planned.active[1].1, None, "D0 and D1 must share Wave 0");
        let res = planned.resource_barriers[2]
            .as_ref()
            .expect("listed untracked root buffer + bounded next pool_pairs must resolve");
        let root_tex_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        let has_ptr = |ptr: usize| {
            res.iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == ptr)
        };
        assert!(has_ptr(root_tex_ptr), "must include root Tex1");
        assert!(
            has_ptr(Retained::as_ptr(&root_buf.buf) as *const _ as usize),
            "must include untracked root buffer from d.resources"
        );
        assert!(
            has_ptr(Retained::as_ptr(&pool_a.buf) as *const _ as usize)
                && has_ptr(Retained::as_ptr(&pool_b.buf) as *const _ as usize),
            "must include expanded pool_pairs buffers"
        );
        assert!(
            planned_empty.resource_barriers[1].is_none(),
            "untracked_resources with empty d.resources must fail closed"
        );
        assert!(
            planned_unb_tex.resource_barriers[1].is_none(),
            "unbounded_textures on next wave must fail closed"
        );
        assert_eq!(
            planned_wide.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "pool_pairs expanding beyond RESOURCE_BARRIER_MAX (32) with bounded textures must split to BuffersScopePlusTexResources"
        );
        let wide_res = planned_wide.resource_barriers[1]
            .as_ref()
            .expect("split barrier must carry exact owed texture resource list");
        assert_eq!(wide_res.len(), 1, "split barrier must list only the owed texture, not overflowed buffers");
        assert_eq!(
            Retained::as_ptr(&wide_res[0]) as *const _ as usize,
            root_tex_ptr,
            "split barrier resource must be root Tex1"
        );
    }

    #[test]
    fn tex_resource_barrier_supports_typed_buffer_writes_and_raw_to_typed_reads() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLDispatchType};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool_a, base_a) = metal.host_buffer(4096).unwrap();
        let (pool_b, base_b) = metal.host_buffer(4096).unwrap();
        // Slot 0: raw buffer on pool_a [0..64)
        metal.write_buffer(&heap, 0, &pool_a, base_a, 64);
        // Slot 1: typed buffer UAV (bv1) on pool_a [0..64)
        assert!(metal.write_typed_buffer(&heap, 1, &pool_a, base_a, 64, Format::R32Float, true));
        // Slot 2: distinct typed buffer SRV (bv2, R32Uint) overlapping pool_a [0..64)
        assert!(metal.write_typed_buffer(&heap, 2, &pool_a, base_a, 64, Format::R32Uint, false));
        // Slot 3: disjoint typed buffer SRV (bv3) on pool_b [0..64)
        assert!(metal.write_typed_buffer(&heap, 3, &pool_b, base_b, 64, Format::R32Float, false));
        // Slot 6: corrupted typed-buffer descriptor (gpu != 0 && texture != 0) with NO view in heap.
        metal.write_buffer(&heap, 6, &pool_a, base_a, 64);
        let gpu_a = metal.gpu_address(&pool_a, base_a);
        // SAFETY: slot 6 is inside `heap` (count = 8).
        unsafe {
            heap.contents_ptr().add(6).write([gpu_a, 0xdead_beef, 64]);
        }

        let resolve = pool_resolver(&[&pool_a, &pool_b]);
        let view_ptr = |slot: usize| -> usize {
            match heap_slot_typed_view(&heap, slot) {
                Some(HeapSlotTyped::Typed { view, .. }) => {
                    Retained::as_ptr(&view) as *const _ as usize
                }
                _ => panic!("expected typed buffer view at slot {slot}"),
            }
        };
        let bv1_ptr = view_ptr(1);
        let bv2_ptr = view_ptr(2);
        let bv3_ptr = view_ptr(3);
        let pool_a_ptr = Retained::as_ptr(&pool_a.buf) as *const _ as usize;
        assert_ne!(bv1_ptr, bv2_ptr, "bv1 and bv2 must be distinct MTLTextureTypeTextureBuffer views");

        let raw_write_a = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let typed_write_a = [
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let typed_read_both = [
            HeapRange { start: 2, end: 4, writes: false, fragment: false, pool_pairs: false },
        ];
        let missing_view_write = [
            HeapRange { start: 6, end: 7, writes: true, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, writes_tex, reads_typed, unbounded_buf, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unbounded_buf { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: (reads_typed) && (unbounded_buf),
                unbounded_buffers: unbounded_buf,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        // Case A: typed UAV write (bv1) -> overlapping typed SRV read (bv2) + disjoint (bv3).
        let typed_to_typed = [
            mk(&p1, &typed_write_a, true, false, false, None),
            mk(&p2, &typed_read_both, false, true, false, Title),
        ];
        let (planned_tt, _) = plan_with_mode(
            &metal,
            &typed_to_typed,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // Case B: raw buffer write (pool_a) -> overlapping typed SRV read (bv2) + disjoint (bv3).
        let raw_to_typed = [
            mk(&p1, &raw_write_a, false, false, false, None),
            mk(&p2, &typed_read_both, false, true, false, Title),
        ];
        let (planned_rt, _) = plan_with_mode(
            &metal,
            &raw_to_typed,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // Case C: exact prior typed write -> unbounded typed-buffer read resolves overlapping
        // live views `(pool_a, bv1, bv2)` (skipping disjoint `bv3`) via `Dense::for_each_alloc_with_views`;
        // fail-closed negative control when prior has `unbounded_buffer_writes`.
        let unbounded_typed_read = [
            mk(&p1, &typed_write_a, true, false, false, None),
            mk(&p2, &typed_read_both, false, true, true, Title),
        ];
        let (planned_unb, _) = plan_with_mode(
            &metal,
            &unbounded_typed_read,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let mut prior_ub_write = mk(&p1, &typed_write_a, true, false, false, None);
        prior_ub_write.heap_access.all_writes = true;
        prior_ub_write.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let unbounded_prior_and_read = [
            prior_ub_write,
            mk(&p2, &typed_read_both, false, true, true, Title),
        ];
        let (planned_unb_fail, _) = plan_with_mode(
            &metal,
            &unbounded_prior_and_read,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // Case D: fail-closed when a typed-buffer slot has a missing view in heap.
        let missing_view = [
            mk(&p1, &missing_view_write, true, false, false, None),
            mk(&p2, &typed_read_both, false, true, false, Title),
        ];
        let (planned_missing, _) = plan_with_mode(
            &metal,
            &missing_view,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // Case E: fail-closed when >RESOURCE_BARRIER_MAX total resources (each typed view = 2 res).
        let wide_typed_views = RESOURCE_BARRIER_MAX / 2 + 1;
        let heap_wide = metal.create_heap(HeapKind::Resource, wide_typed_views + 8).unwrap();
        let wide_pools: Vec<_> = (0..wide_typed_views).map(|_| metal.host_buffer(256).unwrap()).collect();
        for (i, (buf, b)) in wide_pools.iter().enumerate() {
            assert!(metal.write_typed_buffer(&heap_wide, i, buf, *b, 64, Format::R32Float, true));
        }
        let r_wide_write = [
            HeapRange { start: 0, end: wide_typed_views, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_wide_read = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
        ];
        let mk_wide = |pipe, ranges, writes_tex, reads_typed, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap_wide), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        let wide_typed = [
            mk_wide(&p1, &r_wide_write, true, false, None),
            mk_wide(&p2, &r_wide_read, false, true, Title),
        ];
        let (planned_wide, _) = plan_with_mode(
            &metal,
            &wide_typed,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &|_, _| Option::None,
        );

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        let res_tt = planned_tt.resource_barriers[1]
            .as_ref()
            .expect("typed->typed must resolve backing buffer + both overlapping views");
        let has_in = |list: &[Res], ptr: usize| {
            list.iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == ptr)
        };
        assert!(has_in(res_tt, pool_a_ptr), "typed->typed must include backing MTLBuffer");
        assert!(has_in(res_tt, bv1_ptr), "typed->typed must include written view bv1");
        assert!(has_in(res_tt, bv2_ptr), "typed->typed must include overlapping read view bv2");
        assert!(!has_in(res_tt, bv3_ptr), "typed->typed must skip non-overlapping view bv3");

        let res_rt = planned_rt.resource_barriers[1]
            .as_ref()
            .expect("raw->typed must resolve written MTLBuffer + overlapping read view");
        assert!(has_in(res_rt, pool_a_ptr), "raw->typed must include written MTLBuffer");
        assert!(has_in(res_rt, bv2_ptr), "raw->typed must include overlapping read view bv2");
        assert!(!has_in(res_rt, bv3_ptr), "raw->typed must skip non-overlapping view bv3");

        // Verify both resolved lists encode cleanly on a concurrent compute encoder.
        let queue = metal.dev.newCommandQueue().expect("queue");
        let cb = queue.commandBuffer().expect("cb");
        let e = cb
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("encoder");
        assert!(encode_resource_barrier(&e, res_tt));
        assert!(encode_resource_barrier(&e, res_rt));
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let res_unb = planned_unb.resource_barriers[1]
            .as_ref()
            .expect("exact prior write + unbounded typed-buffer read must resolve overlapping live views");
        assert!(has_in(res_unb, pool_a_ptr) && has_in(res_unb, bv1_ptr) && has_in(res_unb, bv2_ptr));
        assert!(!has_in(res_unb, bv3_ptr), "unbounded typed read must skip non-overlapping view bv3");
        assert!(
            planned_unb_fail.resource_barriers[1].is_none(),
            "unbounded prior buffer write + unbounded typed-buffer read must fail closed to scope barrier"
        );
        assert!(
            planned_missing.resource_barriers[1].is_none(),
            "typed-buffer slot with missing view must fail closed to scope barrier"
        );
        assert!(
            planned_wide.resource_barriers[1].is_none(),
            ">RESOURCE_BARRIER_MAX (32) typed-buffer resources must fail closed"
        );
    }

    #[test]
    fn unified_title_dep_elides_disjoint_title_and_preserves_real_hazards() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool_a, base_a) = metal.host_buffer(4096).unwrap();
        let (pool_b, base_b) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool_a, base_a, 64);
        metal.write_buffer(&heap, 5, &pool_b, base_b, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool_a, &pool_b]);

        let w_t1_ba = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let w_t2_bb = [
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_t1 = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
        ];
        let r_ba = [
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let w_ba = [
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let w_t1 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));

        // 1. Disjoint Title (tex1+bufA -> tex2+bufB) elides AND propagates merged owed_tex_write
        //    so Wave 2 reading tex1 keeps its Title barrier with Full scope.
        let merged_chain = [
            mk(&p1, &w_t1_ba, true, None),
            mk(&p2, &w_t2_bb, true, Title),
            mk(&p1, &r_t1, false, Title),
        ];
        let (planned_merged, _) = plan_with_mode(
            &metal,
            &merged_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(planned_merged.title_dep_planned);
        assert_eq!(planned_merged.active[1].1, None, "disjoint Title must elide");
        assert_eq!(planned_merged.planned_scope[1], PlannedScope::None);
        assert_eq!(planned_merged.active[2].1, Title, "merged tex1 RAW must keep Title");
        assert_eq!(planned_merged.planned_scope[2], PlannedScope::Full);

        // 2. Disjoint TitleBuffers also elides; Aliasing and Required NEVER elide.
        let tb_chain = [
            mk(&p1, &w_t1_ba, true, None),
            mk(&p2, &w_t2_bb, true, BarrierBefore::TitleBuffers),
        ];
        let (planned_tb, _) = plan_with_mode(
            &metal,
            &tb_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_tb.active[1].1, None, "disjoint TitleBuffers must elide");
        assert_eq!(planned_tb.planned_scope[1], PlannedScope::None);

        for must_keep in [BarrierBefore::Aliasing, Required] {
            let chain = [
                mk(&p1, &w_t1_ba, true, None),
                mk(&p2, &w_t2_bb, true, must_keep),
            ];
            let (planned_keep, _) = plan_with_mode(
                &metal,
                &chain,
                true,
                true,
                DependencyMode::Off,
                dispatch_unbounded_buffers,
                &resolve,
            );
            assert_eq!(
                planned_keep.active[1].1, must_keep,
                "{must_keep:?} must never be elided by title dependency planning"
            );
        }

        // 3. Real buffer and texture RAW / WAW / WAR Title barriers must all be preserved.
        let hazard_cases: [(&str, [Dispatch<'_, Metal>; 2]); 6] = [
            ("buf RAW", [mk(&p1, &w_ba, false, None), mk(&p2, &r_ba, false, Title)]),
            ("buf WAW", [mk(&p1, &w_ba, false, None), mk(&p2, &w_ba, false, Title)]),
            ("buf WAR", [mk(&p1, &r_ba, false, None), mk(&p2, &w_ba, false, Title)]),
            ("tex RAW", [mk(&p1, &w_t1, true, None), mk(&p2, &r_t1, false, Title)]),
            ("tex WAW", [mk(&p1, &w_t1, true, None), mk(&p2, &w_t1, true, Title)]),
            ("tex WAR", [mk(&p1, &r_t1, false, None), mk(&p2, &w_t1, true, Title)]),
        ];
        for (name, chain) in hazard_cases {
            let (planned_h, _) = plan_with_mode(
                &metal,
                &chain,
                true,
                true,
                DependencyMode::Off,
                dispatch_unbounded_buffers,
                &resolve,
            );
            assert_eq!(
                planned_h.active[1].1, Title,
                "{name} Title barrier must be preserved"
            );
        }

        // 4. Verify mode counts skippable barriers without mutating `active`.
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Verify)));
        let (planned_verify, _) = plan_with_mode(
            &metal,
            &merged_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
        assert_eq!(
            planned_verify.active[1].1, Title,
            "Verify mode must not clear Title barriers"
        );
    }

    #[test]
    fn no_owed_tex_write_narrows_unbounded_textures_reader_but_tex_uav_raw_stays_full() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let buf_w = [HeapRange {
            start: 4,
            end: 5,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_uav = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_srv_unbounded = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];

        let mk = |pipe, ranges, buffer_only, writes_tex, unbound_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: if unbound_tex { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: unbound_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // Positive: buffer-only writer → bindless image SRV reader → Buffers (!owed_tex_write).
        let buf_then_tex_srv = [
            mk(&p1, &buf_w, true, false, false, None),
            mk(&p2, &tex_srv_unbounded, false, false, true, Title),
        ];
        let (p_buf, _) = plan_with_mode(
            &metal,
            &buf_then_tex_srv,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_buf.active[1].1, Title);
        assert!(
            p_buf.buffer_only_synthetic[1],
            "buffer-only writer → unbounded_textures reader must narrow without PER_TEX_TRACK"
        );
        assert_eq!(p_buf.planned_scope[1], PlannedScope::Buffers);

        // Negative: texture UAV → same unbound image SRV via Title → Textures (1750/5000 shadow tiles).
        let tex_uav_then_srv = [
            mk(&p1, &tex_uav, false, true, false, None),
            mk(&p2, &tex_srv_unbounded, false, false, true, Title),
        ];
        let (p_tex, _) = plan_with_mode(
            &metal,
            &tex_uav_then_srv,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_tex.active[1].1, Title);
        assert!(
            !p_tex.buffer_only_synthetic[1],
            "owed texture UAV on Title must keep Textures (no 3cf6fdcce regression)"
        );
        assert_ne!(p_tex.planned_scope[1], PlannedScope::Buffers);

        // Negative: unknown/aliasing bindless write (HeapAccess::default) fails closed to Full.
        let fail_closed = [
            mk(&p1, &buf_w, true, false, false, None),
            Dispatch {
                heap_access: HeapAccess {
                    all_stages: 0xff,
                    all_writes: true,
                    heap_write_mask: baremetal_backend::backend::HEAP_WRITE_BOTH,
                    ranges: &tex_srv_unbounded,
                    ranges_complete: true,
                    guest_descriptors: false,
                    buffer_only: false,
                    writes_textures: true,
                    reads_typed_buffers: true,
                    unbounded_typed_buffers: true,
                    unbounded_buffers: true,
                    unbounded_textures: true,
                    va_aliases: false,
                    untracked_resources: false,
                    untracked_writes: false,
                    root_cbv_reads: &[],
                },
                ..mk(&p2, &tex_srv_unbounded, false, true, true, Title)
            },
        ];
        let (p_fc, _) = plan_with_mode(
            &metal,
            &fail_closed,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_fc.active[1].1, Title);
        assert!(
            !p_fc.buffer_only_synthetic[1],
            "fail-closed typed+tex+bindless next must not narrow under !owed_tex_write alone"
        );
        assert_eq!(p_fc.planned_scope[1], PlannedScope::Full);
    }

    #[test]
    fn tex_resource_barrier_collects_next_srv_child_views_and_reader_buffers_and_fails_closed_on_unbounded_tex() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool_w, base_w) = metal.host_buffer(4096).unwrap();
        let (pool_r, base_r) = metal.host_buffer(4096).unwrap();
        let (ind_buf, ind_ptr) = metal.host_buffer(256).unwrap();
        let (cnt_buf, cnt_ptr) = metal.host_buffer(256).unwrap();
        metal.write_buffer(&heap, 4, &pool_w, base_w, 64);
        metal.write_buffer(&heap, 5, &pool_r, base_r, 64);

        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.mips = 4;
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        let view_uav = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let view_srv = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 4),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 0, &view_uav, 0.0);
        metal.write_texture(&heap, 1, &view_srv, 0.0);

        let root_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        let uav_ptr = Retained::as_ptr(&bound_child_texture_view(&heap, 0).expect("uav child"))
            as *const _ as usize;
        let srv_ptr = Retained::as_ptr(&bound_child_texture_view(&heap, 1).expect("srv child"))
            as *const _ as usize;
        assert_ne!(uav_ptr, srv_ptr, "UAV and SRV child views must be distinct MTLTextures");

        let prior_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_ranges = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 5, end: 6, writes: false, fragment: false, pool_pairs: false },
        ];
        let mk_prior = || Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &prior_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_next = |unbounded_textures| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unbounded_textures { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges: &next_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Some((&ind_buf, ind_ptr)),
            count: Some((&cnt_buf, cnt_ptr, 1)),
            barrier_before: Title,
        };
        let resolve = pool_resolver(&[&pool_w, &pool_r, &ind_buf, &cnt_buf]);

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let bounded = [mk_prior(), mk_next(false)];
        let (planned_ok, _) = plan_with_mode(
            &metal,
            &bounded,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let unbounded = [mk_prior(), mk_next(true)];
        let (planned_unb_tracked, _) = plan_with_mode(
            &metal,
            &unbounded,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        tex.alive.mark_child_views_overflow();
        let (planned_unb, _) = plan_with_mode(
            &metal,
            &unbounded,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        let unb_res = planned_unb_tracked.resource_barriers[1]
            .as_ref()
            .expect("unbounded_textures with tracked child views must list root + all child views");
        let unb_ptrs: Vec<usize> = unb_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(
            unb_ptrs.contains(&root_ptr) && unb_ptrs.contains(&uav_ptr) && unb_ptrs.contains(&srv_ptr),
            "unbounded_textures tracked barrier must include root, UAV child view, and SRV child view"
        );

        let res = planned_ok.resource_barriers[1]
            .as_ref()
            .expect("bounded next wave must resolve exact tex+buf resource barrier");
        let ptrs: Vec<usize> = res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(ptrs.contains(&root_ptr), "must include root MTLTexture");
        assert!(ptrs.contains(&uav_ptr), "must include prior bound UAV child view");
        assert!(ptrs.contains(&srv_ptr), "must include next bound SRV child view");
        assert!(
            ptrs.contains(&(Retained::as_ptr(&pool_w.buf) as *const _ as usize)),
            "must include prior written buffer"
        );
        assert!(
            ptrs.contains(&(Retained::as_ptr(&pool_r.buf) as *const _ as usize)),
            "must include next read-only buffer (writes_only = false)"
        );
        assert!(
            ptrs.contains(&(Retained::as_ptr(&ind_buf.buf) as *const _ as usize)),
            "must include next indirect buffer"
        );
        assert!(
            ptrs.contains(&(Retained::as_ptr(&cnt_buf.buf) as *const _ as usize)),
            "must include next count buffer"
        );
        assert!(
            planned_unb.resource_barriers[1].is_none(),
            "next wave with unbounded_textures must fail closed to scope barrier"
        );
    }

    #[test]
    fn heap_slot_buffer_fails_closed_on_active_guest_descriptor_slot() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool_stale, base_stale) = metal.host_buffer(4096).unwrap();
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.unordered_access = true;
        let tex_stale = metal.create_texture(&td).unwrap();

        // Slot 2 previously held a CPU buffer; slot 3 previously held a CPU texture.
        metal.write_buffer(&heap, 2, &pool_stale, base_stale, 64);
        metal.write_texture(&heap, 3, &tex_stale, 0.0);
        assert!(
            matches!(heap_slot_buffer(&heap, 2), Some(HeapSlotBuf::Raw(_))),
            "non-guest buffer slot resolves to Raw"
        );
        assert!(
            matches!(heap_slot_buffer(&heap, 3), Some(HeapSlotBuf::Skip)),
            "non-guest texture slot resolves to Skip"
        );

        // Overwrite slots 2 & 3 with active guest descriptors (GPU-translated; CPU dense/refs stale).
        let addr_a = 0x10_0000_0000u64;
        let entries = [
            GuestCompactEntry { index: 2, v: buffer_words(addr_a, 0, 64, buffer_dword3(true)) },
            GuestCompactEntry { index: 3, v: buffer_words(addr_a + 64, 0, 64, buffer_dword3(true)) },
        ];
        heap.guest
            .stage_entries_compact(&entries, 3, &empty_table.buf, 6, 8);
        assert!(
            heap_slot_buffer(&heap, 2).is_none(),
            "active guest slot over stale CPU buffer must fail closed (None)"
        );
        assert!(
            heap_slot_buffer(&heap, 3).is_none(),
            "active guest slot over stale CPU texture must fail closed (None), not Skip"
        );

        // End-to-end: `resolve_resource_barriers` must fail closed (`None`) instead of barriering
        // `pool_stale` for a buffer-only synthetic barrier on slot 2.
        let r2_w = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];
        let r2_r = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let mk = |pipe, ranges| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: true,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let chain = [mk(&p1, &r2_w), mk(&p2, &r2_r)];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &|_, _| Option::None,
        );
        assert_eq!(planned.active[1].1, Required);
        assert!(
            planned.resource_barriers[1].is_none(),
            "resource barrier over active guest slot must fail closed to scope barrier"
        );
    }

    #[test]
    fn collect_write_intervals_fails_closed_on_untracked_root_uav_writes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let (disjoint_pool, _) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 4096 bytes.
        let typed_ptr = unsafe { base.add(256) };
        // Slot 0: raw buffer in heap; Slot 1: typed SRV reading a disjoint offset of `pool`
        // (simulating a root UAV writing `pool` vs a disjoint pool via `d.resources`).
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(
            &heap,
            1,
            &pool,
            typed_ptr,
            64,
            Format::R32Float,
            false,
        ));
        let resolve = pool_resolver(&[&pool, &disjoint_pool]);

        let r0_w = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r1_r = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];

        let mk_writer = |untracked_resources, untracked_writes, resources| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources,
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r0_w,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources,
                untracked_writes,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let d_empty = mk_writer(true, true, Vec::new());
        let d_aliasing = mk_writer(true, true, vec![&pool]);
        let d_disjoint = mk_writer(true, true, vec![&disjoint_pool]);
        let d_root_srv = mk_writer(true, false, vec![&pool]);
        let d_tracked = mk_writer(false, false, Vec::new());
        let mut d_ro_srv = mk_writer(true, false, vec![&pool]);
        d_ro_srv.heap_access.ranges = &[];
        assert!(
            !dispatch_has_buf_writes(&d_ro_srv, false),
            "read-only root View::Srv (untracked_resources && !untracked_writes) must not report buffer writes"
        );
        assert!(
            dispatch_has_buf_writes(&d_aliasing, false),
            "writable root View::Uav (untracked_writes) must report buffer writes"
        );
        let mk_typed_read = || Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &r1_r,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let d_typed_read = mk_typed_read();

        let mut iv_empty = IntervalSet::default();
        assert!(
            !collect_write_intervals(&d_empty, &mut iv_empty),
            "negative control: untracked_writes with empty d.resources must fail closed"
        );
        let mut iv_aliasing = IntervalSet::default();
        assert!(
            collect_write_intervals(&d_aliasing, &mut iv_aliasing),
            "root View::Uav with aliasing pool extracts backing pool span"
        );
        let mut iv_disjoint = IntervalSet::default();
        assert!(
            collect_write_intervals(&d_disjoint, &mut iv_disjoint),
            "positive control: root View::Uav with disjoint pool extracts exact backing pool span"
        );
        let mut iv_srv = IntervalSet::default();
        assert!(
            collect_write_intervals(&d_root_srv, &mut iv_srv),
            "positive control: read-only root View::Srv (untracked_resources && !untracked_writes) keeps exact write intervals"
        );
        let mut iv_tracked = IntervalSet::default();
        assert!(
            collect_write_intervals(&d_tracked, &mut iv_tracked),
            "positive control: tracked disjoint raw write succeeds in collect_write_intervals"
        );

        let prev_empty = [(&d_empty, None)];
        let prev_aliasing = [(&d_aliasing, None)];
        let prev_disjoint = [(&d_disjoint, None)];
        let prev_root_srv = [(&d_root_srv, None)];
        let prev_tracked = [(&d_tracked, None)];
        let next_wave = [(&d_typed_read, Title)];
        assert!(
            !synthetic_raw_waw_safe_despite_wave_tex(&prev_empty, &next_wave, false),
            "empty-resources untracked root UAV write must fail closed against next typed-buffer SRV"
        );
        assert!(
            !synthetic_raw_waw_safe_despite_wave_tex(&prev_aliasing, &next_wave, false),
            "aliasing root UAV pool span must overlap next typed-buffer SRV and keep hazard"
        );
        assert!(
            synthetic_raw_waw_safe_despite_wave_tex(&prev_disjoint, &next_wave, false),
            "positive control: disjoint root UAV pool span has zero overlap with next typed-buffer SRV"
        );
        assert!(
            synthetic_raw_waw_safe_despite_wave_tex(&prev_root_srv, &next_wave, false),
            "positive control: prior read-only root View::Srv must not poison disjoint typed-buffer SRV"
        );
        assert!(
            synthetic_raw_waw_safe_despite_wave_tex(&prev_tracked, &next_wave, false),
            "positive control: disjoint tracked raw write stays safe"
        );

        let chain_root_srv = [d_root_srv, d_typed_read];
        let (planned_srv, _) = plan_with_mode(
            &metal,
            &chain_root_srv,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_srv.active[1].1, Title);
        assert!(
            planned_srv.buffer_only_synthetic[1],
            "read-only root View::Srv + disjoint raw write -> typed SRV must narrow to Buffers"
        );
        assert_eq!(planned_srv.planned_scope[1], PlannedScope::Buffers);

        let chain_disjoint = [d_disjoint, mk_typed_read()];
        let (planned_disjoint, _) = plan_with_mode(
            &metal,
            &chain_disjoint,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_disjoint.active[1].1, Title);
        assert!(
            planned_disjoint.buffer_only_synthetic[1],
            "disjoint root UAV pool -> typed SRV must narrow to Buffers"
        );
        assert_eq!(planned_disjoint.planned_scope[1], PlannedScope::Buffers);

        let chain_empty = [d_empty, mk_typed_read()];
        let (planned_empty, _) = plan_with_mode(
            &metal,
            &chain_empty,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_empty.active[1].1, Title);
        assert!(
            !planned_empty.buffer_only_synthetic[1],
            "empty-resources untracked root UAV -> typed SRV must fail closed to Full"
        );
        assert_eq!(planned_empty.planned_scope[1], PlannedScope::Full);

        let chain_aliasing = [d_aliasing, mk_typed_read()];
        let (planned_aliasing, _) = plan_with_mode(
            &metal,
            &chain_aliasing,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(planned_aliasing.active[1].1, Title);
        assert!(
            !planned_aliasing.buffer_only_synthetic[1],
            "aliasing root UAV pool -> typed SRV must keep full Buffers|Textures"
        );
        assert_eq!(planned_aliasing.planned_scope[1], PlannedScope::Full);
    }

    #[test]
    fn missing_root_heap_views_with_pool_pairs_fails_closed() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, _) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let pp_range = [HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true }];
        let exact_range = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];

        let mk = |ranges, ranges_complete, root_heap_views| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        // Under EXACT_HAZARDS=0 (`root_heap_views == None`), `pool_pairs: true` must fail closed
        // across all three helpers (unless `TRUST_NO_TEX_WRITES=1` overrides `dispatch_has_tex_writes`).
        let d_pp_none = mk(&pp_range, true, Option::None);
        assert!(
            !image_only_root_views_safe(&d_pp_none, false),
            "pool_pairs + root_heap_views=None must fail closed in image_only_root_views_safe"
        );
        assert!(
            dispatch_needs_tex_barrier(&d_pp_none, false),
            "pool_pairs + root_heap_views=None must fail closed in dispatch_needs_tex_barrier"
        );
        assert!(
            dispatch_has_tex_writes(&d_pp_none, false),
            "pool_pairs + root_heap_views=None must fail closed in dispatch_has_tex_writes"
        );
        let mut d_pp_tex = mk(&pp_range, true, Option::None);
        d_pp_tex.heap_access.writes_textures = true;
        assert!(
            dispatch_has_tex_writes(&d_pp_tex, false),
            "writes_textures=true must keep dispatch_has_tex_writes=true"
        );

        // Incomplete ranges with `root_heap_views == None` also fail closed in image_only_root_views_safe.
        let d_incomplete_none = mk(&exact_range, false, Option::None);
        assert!(
            !image_only_root_views_safe(&d_incomplete_none, false),
            "!ranges_complete + root_heap_views=None must fail closed in image_only_root_views_safe"
        );

        // Positive controls: exact non-pool-pairs range (or proven raw root_heap_views) stays open.
        let d_exact_none = mk(&exact_range, true, Option::None);
        assert!(image_only_root_views_safe(&d_exact_none, false));
        assert!(!dispatch_needs_tex_barrier(&d_exact_none, false));
        assert!(!dispatch_has_tex_writes(&d_exact_none, false));

        let d_pp_some_raw = mk(&pp_range, true, Some(vec![(4, true)]));
        assert!(image_only_root_views_safe(&d_pp_some_raw, false));
        assert!(!dispatch_needs_tex_barrier(&d_pp_some_raw, false));
        assert!(!dispatch_has_tex_writes(&d_pp_some_raw, false));
    }

    #[test]
    fn tex_resource_barrier_allows_unbounded_textures_when_owed_root_has_no_child_views() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);

        let prior_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_ranges = [
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let prior = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &prior_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let next = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &next_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };

        let active = [(&prior, None), (&next, Title)];
        let res = resolve_tex_resource_barrier(&active, 0, 1, 2, false)
            .expect("childless owed root under unbounded_textures must resolve Some(res)");
        let root_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        assert!(
            res.iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == root_ptr),
            "resource barrier list must contain the owed root MTLTexture"
        );
    }

    #[test]
    fn tex_resource_barrier_fails_closed_on_unbounded_textures_after_child_view_created() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.mips = 2;
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);

        let prior_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_ranges = [
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let prior = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &prior_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let next = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &next_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };

        let active = [(&prior, None), (&next, Title)];
        // Positive control before creating any child view.
        assert!(
            resolve_tex_resource_barrier(&active, 0, 1, 2, false).is_some(),
            "root without child views must resolve before child view creation"
        );
        // Create a real child MTLTexture view (`parentTexture().is_some()`): tracked in `Alive`,
        // so `resolve_tex_resource_barrier` includes BOTH root and child view, then fails closed
        // once child-view tracking overflows.
        let child_view = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        assert!(
            metal.is_texture_view_of(&child_view, &tex),
            "mip-slice view must be a real child MTLTexture of root"
        );
        let child_ptr = Retained::as_ptr(&child_view.tex) as *const _ as usize;
        let with_child = resolve_tex_resource_barrier(&active, 0, 1, 2, false)
            .expect("tracked child view must resolve and include the child view");
        assert!(
            with_child
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == child_ptr),
            "resolved resource list under unbounded_textures must include the tracked child view"
        );
        tex.alive.mark_child_views_overflow();
        assert!(
            resolve_tex_resource_barrier(&active, 0, 1, 2, false).is_none(),
            "unbounded_textures must fail closed (None) once child-view tracking overflows"
        );
    }

    #[test]
    fn tex_resource_barrier_splits_buffers_scope_plus_tex_resources_on_unbounded_or_wide_buffers() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let wide_bufs = RESOURCE_BARRIER_MAX + 2;
        let heap = metal.create_heap(HeapKind::Resource, wide_bufs + 8).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let pools: Vec<_> = (0..wide_bufs).map(|_| metal.host_buffer(256).unwrap()).collect();
        for (i, (buf, b)) in pools.iter().enumerate() {
            metal.write_buffer(&heap, 1 + i, buf, *b, 64);
        }
        let root_tex_ptr = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        let pool0_ptr = Retained::as_ptr(&pools[0].0.buf) as *const _ as usize;

        let prior_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_bounded_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];
        let next_wide_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 1 + wide_bufs, writes: false, fragment: false, pool_pairs: false },
        ];

        let mk_prior = || Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &prior_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_next = |ranges, unbounded_buffers| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unbounded_buffers { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };

        let pool_refs: Vec<_> = pools.iter().map(|(b, _)| b).collect();
        let resolve = pool_resolver(&pool_refs);

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let unb_chain = [mk_prior(), mk_next(&next_bounded_ranges, true)];
        let (planned_unb, _) = plan_with_mode(
            &metal,
            &unb_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let wide_chain = [mk_prior(), mk_next(&next_wide_ranges, false)];
        let (planned_wide, _) = plan_with_mode(
            &metal,
            &wide_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let bounded_chain = [mk_prior(), mk_next(&next_bounded_ranges, false)];
        let (planned_bounded, _) = plan_with_mode(
            &metal,
            &bounded_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        // 1. Bindless buffer read (`unbounded_buffers`) splits into Buffers scope + exact tex list.
        assert_eq!(
            planned_unb.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources
        );
        let unb_res = planned_unb.resource_barriers[1]
            .as_ref()
            .expect("unbounded_buffers with bounded texture must produce split tex list");
        assert_eq!(unb_res.len(), 1);
        assert_eq!(Retained::as_ptr(&unb_res[0]) as *const _ as usize, root_tex_ptr);

        // 2. >RESOURCE_BARRIER_MAX (34) buffers splits into Buffers scope + exact tex list.
        assert_eq!(
            planned_wide.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources
        );
        let wide_res = planned_wide.resource_barriers[1]
            .as_ref()
            .expect(">32 buffers with bounded texture must produce split tex list");
        assert_eq!(wide_res.len(), 1);
        assert_eq!(Retained::as_ptr(&wide_res[0]) as *const _ as usize, root_tex_ptr);

        // 3. Positive control: bounded <=32 buffers stays a single combined resource barrier list.
        assert_eq!(planned_bounded.planned_scope[1], PlannedScope::Full);
        let combined = planned_bounded.resource_barriers[1]
            .as_ref()
            .expect("bounded buffers + texture must resolve to a combined resource list");
        assert!(combined.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == root_tex_ptr));
        assert!(combined.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == pool0_ptr));
    }

    #[test]
    fn tex_resource_barrier_split_fails_closed_on_invalid_textures_typed_or_child_views() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::backend::HEAP_WRITE_TEXTURES;
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let over_tex = RESOURCE_BARRIER_MAX + 1;
        let buf_slot = over_tex + 1;
        let typed_slot = over_tex + 2;
        let heap = metal.create_heap(HeapKind::Resource, over_tex + 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, buf_slot, &pool, base, 64);
        assert!(metal.write_typed_buffer(
            &heap,
            typed_slot,
            &pool,
            base,
            64,
            Format::R32Float,
            false,
        ));
        let mut many_tex = Vec::with_capacity(over_tex);
        for i in 0..over_tex {
            let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
            td.mips = 2;
            td.unordered_access = true;
            let t = metal.create_texture(&td).unwrap();
            metal.write_texture(&heap, i, &t, 0.0);
            many_tex.push(t);
        }

        let single_tex_w = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let overflow_tex_w = [
            HeapRange { start: 0, end: over_tex, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_typed_r = [
            HeapRange { start: typed_slot, end: typed_slot + 1, writes: false, fragment: false, pool_pairs: false },
        ];
        let next_tex_r = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
        ];
        let resolve = pool_resolver(&[&pool]);

        let mk_prior = |ranges| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_next = |ranges, reads_typed, unbounded_tex, unbounded_tex_w| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: unbounded_tex_w,
                heap_write_mask: if unbounded_tex_w { HEAP_WRITE_TEXTURES } else { 0 },
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: unbounded_tex_w,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: reads_typed,
                unbounded_buffers: true,
                unbounded_textures: unbounded_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        // 1. >RESOURCE_BARRIER_MAX (33) textures must fail closed to Full.
        let overflow_chain = [mk_prior(&overflow_tex_w), mk_next(&next_tex_r, false, false, false)];
        let (p_over, _) = plan_with_mode(
            &metal,
            &overflow_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 2. Prior raw buffer + tex write -> next `reads_typed_buffers` + `unbounded_buffers` must fail closed to Full.
        let single_tex_and_buf_w = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: buf_slot, end: buf_slot + 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let typed_chain = [mk_prior(&single_tex_and_buf_w), mk_next(&next_typed_r, true, false, false)];
        let (p_typed, _) = plan_with_mode(
            &metal,
            &typed_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 3. `unbounded_texture_writes()` on next wave must fail closed to Full.
        let unb_tw_chain = [mk_prior(&single_tex_w), mk_next(&next_tex_r, false, false, true)];
        let (p_utw, _) = plan_with_mode(
            &metal,
            &unb_tw_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 4. `unbounded_textures` with overflowed child-view tracking on owed root must fail closed to Full.
        let _child = metal
            .create_texture_view(
                &many_tex[0],
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        many_tex[0].alive.mark_child_views_overflow();
        let child_chain = [mk_prior(&single_tex_w), mk_next(&next_tex_r, false, true, false)];
        let (p_child, _) = plan_with_mode(
            &metal,
            &child_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        assert!(
            matches!(p_over.planned_scope[1], PlannedScope::Full | PlannedScope::Textures),
            "over-cap textures must fail closed to scope flush, got {:?}",
            p_over.planned_scope[1]
        );
        assert!(p_over.resource_barriers[1].is_none());
        assert_eq!(
            p_typed.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "exact prior write + unbounded typed reader resolves via Dense live views, got {:?}",
            p_typed.planned_scope[1]
        );
        assert!(p_typed.resource_barriers[1].is_some());
        // Negative control: unbounded prior buffer writes + unbounded typed reader MUST fail closed to Full.
        let mut prior_ub_buf = mk_prior(&single_tex_w);
        prior_ub_buf.heap_access.all_writes = true;
        prior_ub_buf.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let typed_fail_chain = [prior_ub_buf, mk_next(&next_tex_r, true, true, false)];
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let (p_typed_fail, _) = plan_with_mode(
            &metal,
            &typed_fail_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        assert!(
            matches!(p_typed_fail.planned_scope[1], PlannedScope::Full | PlannedScope::Textures),
            "unbounded prior buffer writes + unbounded typed reader must fail closed to scope flush, got {:?}",
            p_typed_fail.planned_scope[1]
        );
        assert!(p_typed_fail.resource_barriers[1].is_none());
        assert!(
            matches!(p_utw.planned_scope[1], PlannedScope::Full | PlannedScope::Textures),
            "unbounded_texture_writes must fail closed to scope flush, got {:?}",
            p_utw.planned_scope[1]
        );
        assert!(p_utw.resource_barriers[1].is_none());
        assert!(
            matches!(p_child.planned_scope[1], PlannedScope::Full | PlannedScope::Textures),
            "unbounded_textures with overflowed child views must fail closed to scope flush, got {:?}",
            p_child.planned_scope[1]
        );
        assert!(p_child.resource_barriers[1].is_none());
    }

    #[test]
    fn tex_resource_barrier_unbounded_textures_includes_all_tracked_child_views_and_fails_closed_on_overflow() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TexDim, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.dim = TexDim::D2Array;
        td.depth_or_layers = crate::metal::MAX_TRACKED_CHILD_VIEWS + 2;
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);

        let v0 = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let v1 = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (1, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let root_ptr = Retained::as_ptr(&tex.tex) as *const _ as usize;
        let v0_ptr = Retained::as_ptr(&v0.tex) as *const _ as usize;
        let v1_ptr = Retained::as_ptr(&v1.tex) as *const _ as usize;

        let prior_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_ranges = [
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let prior = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &prior_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let next = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &next_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: true,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let resolve = pool_resolver(&[&pool]);
        let chain = [prior, next];

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let (planned_tracked, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // Exceed MAX_TRACKED_CHILD_VIEWS (16) with real distinct slice views -> Overflow -> fail closed.
        let mut extra_views = Vec::new();
        for slice in 2..=crate::metal::MAX_TRACKED_CHILD_VIEWS {
            extra_views.push(
                metal
                    .create_texture_view(
                        &tex,
                        &ViewDesc {
                            format: Format::Rgba8Unorm,
                            dim: Option::None,
                            mips: (0, 1),
                            slices: (slice, 1),
                            swizzle: ViewDesc::IDENTITY,
                        },
                    )
                    .unwrap(),
            );
        }
        let (planned_overflow, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        assert_eq!(
            planned_tracked.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "unbounded_textures + unbounded_buffers with tracked child views must split to BuffersScopePlusTexResources"
        );
        let res = planned_tracked.resource_barriers[1]
            .as_ref()
            .expect("tracked child views must resolve tex resource list");
        let ptrs: Vec<usize> = res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(ptrs.contains(&root_ptr), "must include root MTLTexture");
        assert!(ptrs.contains(&v0_ptr), "must include tracked child view 0");
        assert!(ptrs.contains(&v1_ptr), "must include tracked child view 1");
        assert_eq!(
            planned_overflow.planned_scope[1],
            PlannedScope::Full,
            ">MAX_TRACKED_CHILD_VIEWS child views must fail closed to Full"
        );
        assert!(planned_overflow.resource_barriers[1].is_none());
        let _ = extra_views;
    }

    #[test]
    fn per_tex_next_wave_disjoint_and_defer_synth_skip_unused_typed_slot_when_not_reading_typed() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::backend::HEAP_WRITE_BUFFERS;
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 4, &pool, base, 64);
        // Slot 2 holds a TypedBuffer SRV in a shared descriptor table range (slots 1..3).
        assert!(metal.write_typed_buffer(
            &heap,
            2,
            &pool,
            base,
            64,
            Format::R32Float,
            false,
        ));
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &tex2, 0.0);

        let w_tex1 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        // Shared read range covers disjoint `tex2` (slot 1) + unused `TypedBuffer` (slot 2).
        let r_mixed = [
            HeapRange { start: 1, end: 3, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let w_typed = [
            HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false },
        ];

        let prior_unb_buf = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: true,
                heap_write_mask: HEAP_WRITE_BUFFERS,
                ranges: &w_tex1,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: true,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_next = |ranges, writes_tex, reads_typed| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let next_no_typed = mk_next(&r_mixed, false, false);
        let next_reads_typed = mk_next(&r_mixed, false, true);
        let next_writes_typed = mk_next(&w_typed, true, false);

        let root1 = match root_texture_identity(&heap, 0) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        // 1. Unused TypedBuffer in read table must not poison per_tex_next_wave_disjoint when !reads_typed_buffers.
        assert!(
            per_tex_next_wave_disjoint(&[root1], false, &[(&next_no_typed, Title)], true, false, false),
            "unused TypedBuffer in read range must not cause pt_next_slot_unk when !reads_typed_buffers"
        );
        // Negative controls: real typed read or typed write must still fail closed.
        assert!(
            !per_tex_next_wave_disjoint(&[root1], false, &[(&next_reads_typed, Title)], true, false, false),
            "reads_typed_buffers: true must still fail closed"
        );
        assert!(
            !per_tex_next_wave_disjoint(&[root1], false, &[(&next_writes_typed, Title)], true, false, false),
            "writes_textures on TypedBuffer write slot must still fail closed"
        );

        // 2. synthetic_raw_waw_safe_despite_wave_tex skips prior unbounded_buffer_writes fail-closed
        //    when next_wave has zero typed reads and zero typed/buffer-backed texture writes.
        assert!(
            synthetic_raw_waw_safe_despite_wave_tex(
                &[(&prior_unb_buf, None)],
                &[(&next_no_typed, Title)],
                false,
            ),
            "next wave with zero typed reads / typed writes cannot alias prior unbounded buffer writes"
        );
        assert!(
            !synthetic_raw_waw_safe_despite_wave_tex(
                &[(&prior_unb_buf, None)],
                &[(&next_reads_typed, Title)],
                false,
            ),
            "negative control: reads_typed_buffers against prior unbounded buffer writes must fail closed"
        );
    }

    #[test]
    fn tex_resource_barrier_skips_null_slots_and_splits_guest_buffer_slots() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();

        metal.write_texture(&heap, 0, &tex, 0.0);
        metal.write_buffer(&heap, 4, &pool, base, 64);
        // Slot 5: explicit null/empty descriptor `[0, 0, 0]` (removed from `dense`).
        metal.clear_entry(&heap, 5);
        // Slot 6: corrupt non-zero GPU VA with no `dense` entry -> must still fail closed (`None`).
        // SAFETY: slot 6 is within heap bounds (`count = 8`).
        unsafe {
            heap.contents_ptr().add(6).write([0x1000_0000u64, 0, 64]);
        }
        assert!(
            matches!(heap_slot_buffer(&heap, 5), Some(HeapSlotBuf::Skip)),
            "null/empty descriptor [0, 0, 0] must resolve to Skip, not FailClosed"
        );
        assert!(
            heap_slot_buffer(&heap, 6).is_none(),
            "negative control: non-zero gpu VA without dense entry must fail closed (None)"
        );
        assert!(
            heap_slot_buffer(&heap, 8).is_none(),
            "negative control: out-of-bounds slot must fail closed (None)"
        );

        let root_ptr = Retained::as_ptr(&tex.tex) as *const _ as usize;
        let pool_ptr = Retained::as_ptr(&pool.buf) as *const _ as usize;
        let resolve = pool_resolver(&[&pool]);

        // 1. Prior & next ranges containing null slot 5 alongside real tex + buffer must resolve!
        let prior_null_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_null_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 6, writes: false, fragment: false, pool_pairs: false },
        ];
        let next_corrupt_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 6, end: 7, writes: false, fragment: false, pool_pairs: false },
        ];
        let mk = |pipe, ranges, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let null_chain = [
            mk(&p1, &prior_null_ranges, true, None),
            mk(&p2, &next_null_ranges, false, Title),
        ];
        let (planned_null, _) = plan_with_mode(
            &metal,
            &null_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let corrupt_chain = [
            mk(&p1, &prior_null_ranges, true, None),
            mk(&p2, &next_corrupt_ranges, false, Title),
        ];
        let (planned_corrupt, _) = plan_with_mode(
            &metal,
            &corrupt_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 2. Active guest buffer slot 3 must upgrade to `BuffersScopePlusTexResources` (NOT Full
        //    and NOT resource-only!), while `heap_slot_buffer` still returns `None`.
        let entries = [GuestCompactEntry {
            index: 3,
            v: buffer_words(0x10_0000_0000u64, 0, 64, buffer_dword3(false)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 3, &empty_table.buf, 6, 8);
        assert!(
            heap_slot_buffer(&heap, 3).is_none(),
            "heap_slot_buffer must still return None on active guest slot"
        );
        let next_guest_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false },
        ];
        let next_guest = mk(&p2, &next_guest_ranges, false, Title);
        let mut scratch = Vec::new();
        assert!(
            collect_dispatch_buffers_status(&next_guest, false, &mut scratch)
                == CollectBufs::OverflowOrUnbounded,
            "active guest buffer slot must classify as OverflowOrUnbounded, not FailClosed"
        );
        let guest_chain = [mk(&p1, &prior_null_ranges, true, None), next_guest];
        let (planned_guest, _) = plan_with_mode(
            &metal,
            &guest_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        let null_res = planned_null.resource_barriers[1]
            .as_ref()
            .expect("null descriptor slot in range must not fail closed");
        let null_ptrs: Vec<usize> = null_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(null_ptrs.contains(&root_ptr) && null_ptrs.contains(&pool_ptr));
        // In-bounds raw buffer slot (`texture == 0`, missing `dense`) upgrades to `BuffersScopePlusTexResources`
        // so `MTLBarrierScope::Buffers` syncs the buffer while `tex_res` syncs `tex` cleanly.
        assert_eq!(
            planned_corrupt.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "in-bounds raw buffer slot missing dense entry must upgrade to BuffersScopePlusTexResources"
        );
        let corrupt_res = planned_corrupt.resource_barriers[1]
            .as_ref()
            .expect("split barrier must carry exact owed texture list");
        assert_eq!(corrupt_res.len(), 1);
        assert_eq!(Retained::as_ptr(&corrupt_res[0]) as *const _ as usize, root_ptr);

        assert_eq!(
            planned_guest.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "active guest buffer slot with bounded texture must split to BuffersScopePlusTexResources"
        );
        let guest_res = planned_guest.resource_barriers[1]
            .as_ref()
            .expect("guest split barrier must carry exact owed texture list");
        assert_eq!(guest_res.len(), 1);
        assert_eq!(Retained::as_ptr(&guest_res[0]) as *const _ as usize, root_ptr);
    }

    #[test]
    fn tex_resource_barrier_unbounded_textures_allows_owed_typed_write_and_bounded_typed_reads() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();

        metal.write_texture(&heap, 0, &tex, 0.0);
        // Slot 1: typed buffer UAV on pool [0..64)
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Float, true));
        // Slot 2: overlapping typed buffer SRV on pool [0..64)
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Uint, false));
        // Slot 4: raw buffer on pool [0..64)
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let root_ptr = Retained::as_ptr(&tex.tex) as *const _ as usize;
        let pool_ptr = Retained::as_ptr(&pool.buf) as *const _ as usize;
        let resolve = pool_resolver(&[&pool]);

        let prior_typed_only = [
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let prior_tex_and_buf = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let next_buf_only = [
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let next_typed_srv = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
        ];

        let mk_prior = |ranges| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_next = |ranges, reads_typed, unbounded_buf| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: reads_typed && unbounded_buf,
                unbounded_buffers: unbounded_buf,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        // 1. Fix #3: prior typed-only UAV write (`owed_typed_write && owed_tex_roots.is_empty()`) +
        //    next `unbounded_textures && unbounded_buffers && !reads_typed_buffers` -> split barrier!
        let typed_uav_chain = [
            mk_prior(&prior_typed_only),
            mk_next(&next_buf_only, false, true),
        ];
        let (planned_typed_uav, _) = plan_with_mode(
            &metal,
            &typed_uav_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // 2. Fix #4: prior tex+buf write + next `unbounded_textures && !unbounded_buffers && reads_typed_buffers`
        //    (bounded typed-buffer SRV) -> resolves with root tex + pool + typed SRV view!
        let bounded_typed_chain = [
            mk_prior(&prior_tex_and_buf),
            mk_next(&next_typed_srv, true, false),
        ];
        let (planned_bounded_typed, _) = plan_with_mode(
            &metal,
            &bounded_typed_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        // 3. Negative control: `unbounded_textures && unbounded_buffers && reads_typed_buffers`
        //    (bindless typed reads) must still fail closed to Full!
        let bindless_typed_chain = [
            mk_prior(&prior_tex_and_buf),
            mk_next(&next_typed_srv, true, true),
        ];
        let (planned_bindless_typed, _) = plan_with_mode(
            &metal,
            &bindless_typed_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        assert_eq!(
            planned_typed_uav.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "owed_typed_write with unbounded_textures + unbounded_buffers must split to BuffersScopePlusTexResources"
        );
        let typed_uav_res = planned_typed_uav.resource_barriers[1]
            .as_ref()
            .expect("owed_typed_write split barrier must list backing buffer + TypeTextureBuffer view");
        assert!(
            typed_uav_res.len() >= 2
                && typed_uav_res
                    .iter()
                    .any(|r| Retained::as_ptr(r) as *const _ as usize == pool_ptr),
            "owed_typed_write resource list must include backing MTLBuffer + texture-buffer view"
        );

        let bounded_res = planned_bounded_typed.resource_barriers[1]
            .as_ref()
            .expect("bounded reads_typed_buffers + unbounded_textures must resolve resource barrier");
        let bounded_ptrs: Vec<usize> = bounded_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(
            bounded_ptrs.contains(&root_ptr)
                && bounded_ptrs.contains(&pool_ptr)
                && bounded_res.len() >= 3,
            "bounded typed SRV + unbounded_textures must include root tex, pool, and typed SRV view"
        );

        // Exact prior write + bindless typed reader now resolves to exact SplitBuffersPlusTex
        // listing root tex + backing pool + overlapping live TypeTextureBuffer view!
        assert_eq!(
            planned_bindless_typed.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "exact prior write + bindless typed SRV must resolve via BuffersScopePlusTexResources"
        );
        let bindless_res = planned_bindless_typed.resource_barriers[1]
            .as_ref()
            .expect("bindless typed SRV with exact prior write must list overlapping resources");
        let bindless_ptrs: Vec<usize> = bindless_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(
            bindless_ptrs.contains(&root_ptr)
                && bindless_ptrs.contains(&pool_ptr)
                && bindless_res.len() >= 3,
            "bindless typed split barrier must include root tex, pool, and overlapping typed view"
        );

        // Negative control: unbounded prior buffer write + bindless typed reader MUST fail closed to Full.
        let mut prior_ub = mk_prior(&prior_tex_and_buf);
        prior_ub.heap_access.all_writes = true;
        prior_ub.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let ub_fail_chain = [prior_ub, mk_next(&next_typed_srv, true, true)];
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));
        let (planned_ub_fail, _) = plan_with_mode(
            &metal,
            &ub_fail_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
        assert_eq!(
            planned_ub_fail.planned_scope[1],
            PlannedScope::Full,
            "negative control: unbounded prior buffer write + bindless typed reader must fail closed to Full"
        );
        assert!(planned_ub_fail.resource_barriers[1].is_none());
    }

    #[test]
    fn tex_resource_barrier_wave_j_incomplete_non_tex_and_no_prior_buf_writes_split() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{
            Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.mips = 2;
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        let child = metal
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Uint, false));
        metal.write_buffer(&heap, 4, &pool, base, 64);

        let root_ptr = Retained::as_ptr(&tex.tex) as *const _ as usize;
        let child_ptr = Retained::as_ptr(&child.tex) as *const _ as usize;
        let pool_ptr = Retained::as_ptr(&pool.buf) as *const _ as usize;
        let resolve = pool_resolver(&[&pool]);

        let w_tex = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let w_buf = [
            HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_buf = [
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let r_typed = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, complete, writes_tex, reads_typed, unb_buf, unb_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unb_buf || unb_tex { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: complete,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: (reads_typed) && (unb_buf),
                unbounded_buffers: unb_buf,
                unbounded_textures: unb_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        // 1. Prior buffer-only dispatch with `!ranges_complete` + prior tex writer -> splits cleanly
        //    to `BuffersScopePlusTexResources` (no `trb_fail_prior_buf`).
        let mut prior_incomp_buf = mk(&p1, &w_buf, false, false, false, false, false, None);
        prior_incomp_buf.heap_access.buffer_only = true;
        let prior_incomp_buf_chain = [
            mk(&p1, &w_tex, true, true, false, false, false, None),
            prior_incomp_buf,
            mk(&p2, &r_buf, true, false, false, false, true, Title),
        ];
        let (p_prior_incomp, _) = plan_with_mode(
            &metal,
            &prior_incomp_buf_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 2. Next non-tex-writing, non-typed-reading dispatch with `!ranges_complete` splits cleanly
        //    and includes both owed root and tracked child view; negative control with
        //    `writes_textures: true` + `!ranges_complete` still fails closed to Full.
        let next_incomp_ok_chain = [
            mk(&p1, &w_tex, true, true, false, false, false, None),
            mk(&p2, &r_buf, false, false, false, false, false, Title),
        ];
        let (p_next_incomp_ok, _) = plan_with_mode(
            &metal,
            &next_incomp_ok_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let next_incomp_fail_chain = [
            mk(&p1, &w_tex, true, true, false, false, false, None),
            mk(&p2, &w_tex, false, true, false, false, false, Title),
        ];
        let (p_next_incomp_fail, _) = plan_with_mode(
            &metal,
            &next_incomp_fail_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 3. Prior standalone-tex-only writer (`no_prior_buf_writes == true`) + next bindless
        //    `reads_typed_buffers && unbounded_buffers && unbounded_textures` splits cleanly!
        let no_buf_typed_chain = [
            mk(&p1, &w_tex, true, true, false, false, false, None),
            mk(&p2, &r_typed, true, false, true, true, true, Title),
        ];
        let (p_no_buf_typed, _) = plan_with_mode(
            &metal,
            &no_buf_typed_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        // 4. `raw_to_typed` (prior raw buffer write only, zero owed tex) + next `unbounded_textures`
        //    with bounded `reads_typed_buffers && !unbounded_buffers` resolves pool + typed SRV view!
        let raw_to_typed_unb_tex_chain = [
            mk(&p1, &w_buf, true, false, false, false, false, None),
            mk(&p2, &r_typed, true, false, true, false, true, Title),
        ];
        let (p_raw_typed, _) = plan_with_mode(
            &metal,
            &raw_to_typed_unb_tex_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );

        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));

        assert_eq!(
            p_prior_incomp.planned_scope[2],
            PlannedScope::BuffersScopePlusTexResources,
            "prior buffer-only !ranges_complete must upgrade to BuffersScopePlusTexResources"
        );
        let pi_res = p_prior_incomp.resource_barriers[2]
            .as_ref()
            .expect("prior !ranges_complete split must carry owed root + child view");
        let pi_ptrs: Vec<usize> = pi_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(pi_ptrs.contains(&root_ptr) && pi_ptrs.contains(&child_ptr));

        assert_eq!(
            p_next_incomp_ok.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "next non-tex-writing !ranges_complete must upgrade to BuffersScopePlusTexResources"
        );
        let ni_res = p_next_incomp_ok.resource_barriers[1]
            .as_ref()
            .expect("next !ranges_complete split must carry owed root + child view");
        let ni_ptrs: Vec<usize> = ni_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(ni_ptrs.contains(&root_ptr) && ni_ptrs.contains(&child_ptr));

        assert_eq!(
            p_next_incomp_fail.planned_scope[1],
            PlannedScope::Full,
            "negative control: next writes_textures + !ranges_complete must fail closed to Full"
        );
        assert!(p_next_incomp_fail.resource_barriers[1].is_none());

        assert_eq!(
            p_no_buf_typed.planned_scope[1],
            PlannedScope::Textures,
            "no_prior_buf_writes with zero owed buffer writes narrows to Textures resource barrier"
        );
        let nb_res = p_no_buf_typed.resource_barriers[1]
            .as_ref()
            .expect("no_prior_buf_writes split must carry owed root + child view");
        let nb_ptrs: Vec<usize> = nb_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(nb_ptrs.contains(&root_ptr) && nb_ptrs.contains(&child_ptr));

        let rt_res = p_raw_typed.resource_barriers[1]
            .as_ref()
            .expect("raw_to_typed with unbounded_textures + bounded typed SRV must resolve");
        assert!(
            rt_res.len() >= 2
                && rt_res
                    .iter()
                    .any(|r| Retained::as_ptr(r) as *const _ as usize == pool_ptr),
            "raw_to_typed barrier must include backing pool + TypeTextureBuffer SRV view"
        );
    }

    #[test]
    fn whole_buffer_read_vs_write_can_join_matrix() {
        let mut ro_root_a = Wave::default();
        ro_root_a.unknown = WHOLE_BUFFER_READ;
        ro_root_a.push_span(span(0, 64, false), false);
        ro_root_a.finish();

        let mut ro_root_b = Wave::default();
        ro_root_b.unknown = WHOLE_BUFFER_READ;
        ro_root_b.push_span(span(64, 128, false), false);
        ro_root_b.finish();

        let mut ro_bindless = Wave::default();
        ro_bindless.unknown = RAW_BINDLESS;
        ro_bindless.finish();

        let mut tex_only_writer = Wave::default();
        tex_only_writer.tex_writes.push(0x1000);
        tex_only_writer.finish();

        let mut buf_writer = Wave::default();
        buf_writer.push_span(span(256, 320, true), false);
        buf_writer.finish();

        let mut rw_root = Wave::default();
        rw_root.unknown = WHOLE_BUFFER;
        rw_root.finish();

        let mut all_buf_writes = Wave::default();
        all_buf_writes.unknown = ALL_WRITES;
        all_buf_writes.finish();

        assert!(ro_root_a.can_join(&ro_root_b), "two read-only root SRV waves must join");
        assert!(ro_root_a.can_join(&ro_bindless), "read-only root SRV + read-only RAW_BINDLESS must join");
        assert!(ro_root_a.can_join(&tex_only_writer), "read-only root SRV + standalone tex UAV writer must join");
        assert!(tex_only_writer.can_join(&ro_root_a), "standalone tex UAV writer + read-only root SRV must join");

        // Negative controls: any buffer writer or writable untracked root must fail closed.
        assert!(!buf_writer.can_join(&ro_root_a), "raw buffer writer -> read-only root SRV must keep barrier (RAW)");
        assert!(!ro_root_a.can_join(&buf_writer), "read-only root SRV -> raw buffer writer must keep barrier (WAR)");
        assert!(!rw_root.can_join(&ro_root_a), "WHOLE_BUFFER (untracked_writes) must stay in HARD_UNKNOWN");
        assert!(!ro_root_a.can_join(&rw_root), "read-only root SRV -> WHOLE_BUFFER must stay fail-closed");
        assert!(!all_buf_writes.can_join(&ro_root_a), "ALL_WRITES -> read-only root SRV must keep barrier");
        assert!(!ro_root_a.can_join(&all_buf_writes), "read-only root SRV -> ALL_WRITES must keep barrier");
    }

    #[test]
    fn untracked_root_srv_elides_title_barriers_across_reads_and_tex_only_writes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let (root_buf, _) = metal.host_buffer(256).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        metal.write_buffer(&heap, 1, &pool, base.wrapping_add(256), 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 2, &tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let r_buf0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_buf1 = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let w_tex = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];

        struct ResetDepMode;
        impl Drop for ResetDepMode {
            fn drop(&mut self) {
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetDepMode;
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));

        let make_dispatch = |pipe, ranges, with_root: bool, untracked_resources: bool, untracked_writes: bool, writes_textures: bool, barrier| {
            Dispatch {
                pipeline: pipe,
                root: RootArgs::default(),
                resources: if with_root { vec![&root_buf] } else { Vec::new() },
                heaps: Heaps { resource: Some(&heap), sampler: Option::None },
                heap_access: HeapAccess {
                    all_stages: 0,
                    all_writes: false,
                    heap_write_mask: 0,
                    ranges,
                    ranges_complete: true,
                    guest_descriptors: false,
                    buffer_only: !writes_textures,
                    writes_textures,
                    reads_typed_buffers: false,
                    unbounded_typed_buffers: false,
                    unbounded_buffers: false,
                    unbounded_textures: false,
                    va_aliases: false,
                    untracked_resources,
                    untracked_writes,
                    root_cbv_reads: &[],
                },
                root_heap_views: Option::None,
                groups: [1; 3],
                threads_per_group: [1; 3],
                indirect: Option::None,
                count: Option::None,
                barrier_before: barrier,
            }
        };

        // 1. Two read-only root `View::Srv` waves (`untracked_resources: true, untracked_writes: false`)
        //    must join and elide the Title barrier.
        let ro_chain = [
            make_dispatch(&p1, &r_buf0, true, true, false, false, None),
            make_dispatch(&p2, &r_buf0, true, true, false, false, Title),
        ];
        let (p_ro, _) = plan_with_mode(
            &metal,
            &ro_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ro.active[1].1, None,
            "read-only root View::Srv waves must join and elide Title barrier"
        );

        // 2. Read-only root `View::Srv` wave + standalone texture-only UAV writer must join and
        //    elide the Title barrier.
        let tex_chain = [
            make_dispatch(&p1, &w_tex, false, false, false, true, None),
            make_dispatch(&p2, &r_buf0, true, true, false, false, Title),
        ];
        let (p_tex, _) = plan_with_mode(
            &metal,
            &tex_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_tex.active[1].1, None,
            "standalone texture-only UAV writer + read-only root View::Srv must join and elide Title barrier"
        );

        // 3. Negative control (RAW): raw-buffer UAV writer -> Title -> read-only root `View::Srv`
        //    must KEEP the Title barrier.
        let raw_chain = [
            make_dispatch(&p1, &w_buf1, false, false, false, false, None),
            make_dispatch(&p2, &r_buf0, true, true, false, false, Title),
        ];
        let (p_raw, _) = plan_with_mode(
            &metal,
            &raw_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_raw.active[1].1, Title,
            "negative control: raw-buffer UAV writer -> read-only root View::Srv must keep Title barrier"
        );

        // 4. Negative control (WAR): read-only root `View::Srv` -> Title -> raw-buffer UAV writer
        //    must KEEP the Title barrier.
        let war_chain = [
            make_dispatch(&p1, &r_buf0, true, true, false, false, None),
            make_dispatch(&p2, &w_buf1, false, false, false, false, Title),
        ];
        let (p_war, _) = plan_with_mode(
            &metal,
            &war_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_war.active[1].1, Title,
            "negative control: read-only root View::Srv -> raw-buffer UAV writer must keep Title barrier"
        );

        // 5. Negative control (`untracked_writes: true`): writable root `View::Uav` -> Title ->
        //    read-only wave must KEEP the Title barrier (fail-closed `HARD_UNKNOWN`).
        let rw_chain = [
            make_dispatch(&p1, &r_buf0, true, true, true, false, None),
            make_dispatch(&p2, &r_buf0, true, true, false, false, Title),
        ];
        let (p_rw, _) = plan_with_mode(
            &metal,
            &rw_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_rw.active[1].1, Title,
            "negative control: untracked_writes: true must stay in HARD_UNKNOWN and keep Title barrier"
        );
    }

    #[test]
    fn raw_buf_write_then_narrowed_buffers_then_readonly_typed_srv_keeps_texture_l1_flush() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));
        let resolve = pool_resolver(&[&pool]);

        let w_buf0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_buf0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let r_typed0 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, buffer_only, reads_typed, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // Wave 0 writes raw buffer B -> Wave 1 narrows barrier 1 to `Buffers` (flushes Buffer L1->L2
        // only, NOT Texture L1!) -> Wave 2 is read-only typed-buffer SRV reading B (#211).
        // Barrier 2 MUST NOT be elided to `None`; it must flush AGX Texture L1!
        let typed_chain = [
            mk(&p1, &w_buf0, true, false, None),
            mk(&p2, &r_buf0, true, false, Title),
            mk(&p1, &r_typed0, false, true, Title),
        ];
        let (p_typed, _) = plan_with_mode(
            &metal,
            &typed_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_typed.planned_scope[1], PlannedScope::Buffers);
        assert_eq!(p_typed.active[2].1, Title, "typed-SRV wave after narrowed Buffers must keep barrier");
        assert!(
            matches!(p_typed.planned_scope[2], PlannedScope::Textures | PlannedScope::Full),
            "typed-SRV wave after narrowed Buffers must flush AGX Texture L1, got {:?}",
            p_typed.planned_scope[2]
        );

        // Positive control: when Wave 2 is pure raw-buffer read (`reads_typed == false`), barrier 2
        // is still elided cleanly to `PlannedScope::None`.
        let raw_chain = [
            mk(&p1, &w_buf0, true, false, None),
            mk(&p2, &r_buf0, true, false, Title),
            mk(&p1, &r_buf0, true, false, Title),
        ];
        let (p_raw, _) = plan_with_mode(
            &metal,
            &raw_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_raw.planned_scope[1], PlannedScope::Buffers);
        assert_eq!(p_raw.active[2].1, None);
        assert_eq!(p_raw.planned_scope[2], PlannedScope::None);
    }

    #[test]
    fn tex_resource_barrier_three_wave_invalidates_child_views_for_later_wave_and_war() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        let v1_child = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let v2_srv = metal
            .create_texture_view(
                &tex2,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &v1_child, 0.0);
        metal.write_texture(&heap, 2, &tex2, 0.0);
        metal.write_texture(&heap, 3, &v2_srv, 0.0);
        let v1_ptr = Retained::as_ptr(&v1_child.tex) as *const _ as usize;
        let v2_ptr = Retained::as_ptr(&v2_srv.tex) as *const _ as usize;
        let resolve = |_: u64, _: u64| Option::None;

        let w_t1 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_t1_and_w_t2 = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_v1_child = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let w_t1_and_r_v2 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false },
        ];
        let w_t2_root = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        // 1. 3-wave bounded RAW: Wave 0 writes tex1 root -> Wave 1 reads tex1 root and writes tex2
        //    (bounded, so Wave 2 keeps its barrier and `end == 2 < 3`) -> Wave 2 reads v1_child.
        //    Because Wave 1 advances `last_tex_barrier_start`, Wave 1's resource barrier MUST
        //    include `v1_child` so Wave 2 never sees stale AGX Texture L1!
        let three_wave = [
            mk(&p1, &w_t1, true, None),
            mk(&p2, &r_t1_and_w_t2, true, Title),
            mk(&p1, &r_v1_child, false, Title),
        ];
        let (p3, _) = plan_with_mode(
            &metal,
            &three_wave,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let res1 = p3.resource_barriers[1]
            .as_ref()
            .expect("3-wave bounded barrier with tracked child view must resolve");
        assert!(
            res1.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == v1_ptr),
            "Wave 1 barrier must invalidate Wave 2's tracked child view v1_child before advancing debt"
        );

        // 2. WAR child view: Wave 0 writes tex1 and reads v2_srv -> Wave 1 writes tex2 root.
        //    Wave 1's barrier MUST include `v2_srv` to drain prior child-view reads before write.
        let war_chain = [
            mk(&p1, &w_t1_and_r_v2, true, None),
            mk(&p2, &w_t2_root, true, Title),
        ];
        let (p_war, _) = plan_with_mode(
            &metal,
            &war_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let war_res = p_war.resource_barriers[1]
            .as_ref()
            .expect("WAR tex resource barrier must resolve");
        assert!(
            war_res.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == v2_ptr),
            "WAR resource barrier must include prior-read child view v2_srv before next writes tex2"
        );

        // 3. Overflow on tex1 in 3-wave chain must fail closed (None -> full Textures scope).
        tex1.alive.mark_child_views_overflow();
        let (p3_over, _) = plan_with_mode(
            &metal,
            &three_wave,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            p3_over.resource_barriers[1].is_none(),
            "3-wave chain with overflowed child views on owed root must fail closed to scope barrier"
        );
    }

    #[test]
    fn image_only_root_views_safe_rejects_typed_buffer_in_bounded_read_ranges() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, _) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        assert!(metal.write_typed_buffer(&heap, 0, &pool, base, 64, Format::R32Uint, false));
        let tex = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8)).unwrap();
        metal.write_texture(&heap, 1, &tex, 0.0);

        let typed_range = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let tex_range = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let mk = |ranges, reads_typed_buffers| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(Vec::new()),
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        assert!(
            !image_only_root_views_safe(&mk(&typed_range, true), false),
            "typed-buffer slot inside bounded read range must fail closed when reads_typed_buffers is true"
        );
        assert!(
            image_only_root_views_safe(&mk(&typed_range, false), false),
            "unused typed-buffer slot in mixed SRV table is safe when !reads_typed_buffers"
        );
        assert!(
            image_only_root_views_safe(&mk(&tex_range, true), false),
            "positive control: standalone MTLTexture in bounded read range stays image-only safe"
        );
    }

    #[test]
    fn raw_bindless_with_bounded_typed_buffers_narrows_and_splits_while_unbounded_typed_stays_full() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        // Slot 0: raw buffer [0..64), Slot 1: typed buffer aliasing [0..64), Slot 2: typed buffer disjoint [256..320)
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));
        assert!(metal.write_typed_buffer(&heap, 2, &pool, unsafe { base.add(256) }, 64, Format::R32Uint, false));
        let resolve = pool_resolver(&[&pool]);

        let w_b0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_t_alias = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let r_t_disjoint = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, unbounded_buffers, reads_typed: bool, unbounded_typed, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unbounded_buffers { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: !reads_typed,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: unbounded_typed,
                unbounded_buffers,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Raw bindless (`unbounded_buffers: true`) + bounded disjoint typed SRV (`unbounded_typed: false`):
        //    proves zero Texture-L1 alias -> narrows to PlannedScope::Buffers!
        let disjoint_chain = [
            mk(&p1, &w_b0, false, false, false, None),
            mk(&p2, &r_t_disjoint, true, true, false, Title),
        ];
        let (p_disjoint, _) = plan_with_mode(
            &metal,
            &disjoint_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_disjoint.planned_scope[1],
            PlannedScope::Buffers,
            "raw bindless with bounded disjoint typed SRV must narrow to Buffers"
        );

        // 2. Raw bindless + bounded ALIASING typed SRV: must NOT narrow to Buffers, and under
        //    tex_resource_barriers emits exact BuffersScopePlusTexResources (not Full)!
        let alias_chain = [
            mk(&p1, &w_b0, false, false, false, None),
            mk(&p2, &r_t_alias, true, true, false, Title),
        ];
        let (p_alias, _) = plan_with_mode(
            &metal,
            &alias_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_alias.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "raw bindless with bounded aliasing typed SRV must emit BuffersScopePlusTexResources"
        );
        assert!(
            p_alias.resource_barriers[1].as_ref().is_some_and(|r| r.len() >= 2),
            "aliasing typed SRV split barrier must list both backing buffer and TypeTextureBuffer view"
        );

        // 3. Exact prior raw write + `unbounded_typed_buffers == true`: `heap` contains aliasing
        //    typed view slot 2 (`pool_a` 0..64), so Pass 3 resolves it cleanly to
        //    `BuffersScopePlusTexResources` listing `(pool_a, view)` (zero Full barrier!).
        let unbounded_typed_chain = [
            mk(&p1, &w_b0, false, false, false, None),
            mk(&p2, &r_t_disjoint, true, true, true, Title),
        ];
        let (p_ub, _) = plan_with_mode(
            &metal,
            &unbounded_typed_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ub.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "exact prior write + unbounded_typed_buffers must resolve overlapping live views via split barrier"
        );
        assert!(
            p_ub.resource_barriers[1].as_ref().is_some_and(|r| r.len() >= 2),
            "unbounded_typed_buffers split barrier must list aliasing backing buffer + TypeTextureBuffer view"
        );

        // 4. Negative control: when prior has `unbounded_buffer_writes`, `unbounded_typed_buffers`
        //    cannot prove write intervals and MUST fail closed to PlannedScope::Full!
        let mut w0_ub = mk(&p1, &w_b0, false, false, false, None);
        w0_ub.heap_access.all_writes = true;
        w0_ub.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let ub_fail_chain = [w0_ub, mk(&p2, &r_t_disjoint, true, true, true, Title)];
        let (p_ub_fail, _) = plan_with_mode(
            &metal,
            &ub_fail_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ub_fail.planned_scope[1],
            PlannedScope::Full,
            "negative control: unbounded prior buffer write + unbounded_typed_buffers must stay fail-closed Full"
        );
        assert!(p_ub_fail.resource_barriers[1].is_none());
    }

    #[test]
    fn readonly_prior_to_unbounded_typed_buf_writer_war_narrows_to_buffers_and_preserves_l1_on_writes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));
        let resolve = pool_resolver(&[&pool]);

        let r_b0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_b0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_t0 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, buffer_only, reads_typed, unbounded_typed, unbounded_bufs, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if unbounded_bufs { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: unbounded_typed,
                unbounded_buffers: unbounded_bufs,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Wave 0 RO raw buffer -> Wave 1 raw-buffer writer + unbounded typed SRV reader -> Wave 2 RO typed SRV.
        //    Barrier 1 has zero prior buffer/tex writes and zero prior typed reads -> narrows to Buffers!
        //    Barrier 2 has owed_buf_for_typed == true from Wave 1 -> MUST flush AGX Texture L1!
        let war_then_raw = [
            mk(&p1, &r_b0, true, false, false, false, None),
            mk(&p2, &w_b0, false, true, true, true, Title),
            mk(&p1, &r_t0, false, true, false, false, Title),
        ];
        let (p_war, _) = plan_with_mode(
            &metal,
            &war_then_raw,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_war.planned_scope[1],
            PlannedScope::Buffers,
            "RO raw-buf prior -> unbounded-typed buf writer WAR must narrow to Buffers"
        );
        assert!(
            matches!(p_war.planned_scope[2], PlannedScope::Textures | PlannedScope::Full),
            "ce14c6493 control: later typed SRV after Wave 1 buffer write must still flush Texture L1, got {:?}",
            p_war.planned_scope[2]
        );

        // 2. Negative control A: when Wave 0 wrote a raw buffer (`owed_buf_for_typed`), Barrier 1 MUST stay Full!
        let raw_chain = [
            mk(&p1, &w_b0, true, false, false, false, None),
            mk(&p2, &w_b0, false, true, true, true, Title),
        ];
        let (p_raw, _) = plan_with_mode(
            &metal,
            &raw_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_raw.planned_scope[1],
            PlannedScope::Full,
            "negative control: prior buffer write -> unbounded typed SRV must stay Full"
        );

        // 3. Negative control B: when Wave 0 read typed buffers, Buffer WAR MUST stay Full!
        let typed_war_chain = [
            mk(&p1, &r_t0, false, true, false, false, None),
            mk(&p2, &w_b0, false, true, true, true, Title),
        ];
        let (p_twar, _) = plan_with_mode(
            &metal,
            &typed_war_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_twar.planned_scope[1],
            PlannedScope::Full,
            "negative control: prior typed SRV read -> buffer writer WAR must stay Full"
        );
    }

    #[test]
    fn tex_resource_barrier_handles_next_writes_tex_war_and_filters_unrelated_prior_child_views() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        let v1_child = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        metal.write_texture(&heap, 0, &tex1, 0.0);
        metal.write_texture(&heap, 1, &v1_child, 0.0);
        metal.write_texture(&heap, 2, &tex2, 0.0);
        let v1_ptr = Retained::as_ptr(&v1_child.tex) as *const _ as usize;
        let resolve = |_: u64, _: u64| Option::None;

        let r_t1 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_t1 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let w_t2 = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, writes_tex, ub_bufs, ub_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if ub_bufs || ub_tex { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: ub_bufs,
                unbounded_textures: ub_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Texture-WAR-only (`BarrierBefore::Required`, zero prior texture writes, next writes tex1):
        //    with zero buffer writes -> PlannedScope::Textures + exact resource barrier listing tex1 + v1_child!
        let war_same = [
            mk(&p1, &r_t1, false, true, false, None),
            mk(&p2, &w_t1, true, true, false, Required),
        ];
        let (p_same, _) = plan_with_mode(
            &metal,
            &war_same,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_same.planned_scope[1],
            PlannedScope::Textures,
            "next_writes_tex WAR barrier with no buffer writes stays Textures scope + resource barrier"
        );
        let res_same = p_same.resource_barriers[1]
            .as_ref()
            .expect("next_writes_tex WAR barrier must resolve to resource barrier");
        assert!(
            res_same.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == v1_ptr),
            "WAR barrier on tex1 must flush tracked child view v1_child"
        );

        // 2. Targeted WAR child-view filtering: overflow tex2's child views.
        //    Wave 0 reads ONLY tex1 (bounded) -> Wave 1 writes tex2: prior provably never read tex2,
        //    so tex2's overflowed child views do NOT fail closed the barrier!
        tex2.alive.mark_child_views_overflow();
        let war_disjoint = [
            mk(&p1, &r_t1, false, true, false, None),
            mk(&p2, &w_t2, true, true, false, Required),
        ];
        let (p_dj, _) = plan_with_mode(
            &metal,
            &war_disjoint,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_dj.planned_scope[1],
            PlannedScope::Textures,
            "bounded prior reading only tex1 resolves to Textures resource barrier on unrelated tex2 write"
        );
        assert!(
            p_dj.resource_barriers[1].is_some(),
            "bounded prior reading only tex1 must not overflow WAR child views on unrelated tex2 write"
        );

        // 3. Negative control: when Wave 0 has `unbounded_textures: true`, it MAY have read tex2 via
        //    an overflowed child view -> MUST fail closed (`resource_barriers[1].is_none()`)!
        let war_ub = [
            mk(&p1, &r_t1, false, true, true, None),
            mk(&p2, &w_t2, true, true, false, Required),
        ];
        let (p_ub, _) = plan_with_mode(
            &metal,
            &war_ub,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            p_ub.resource_barriers[1].is_none(),
            "negative control: unbounded_textures prior + overflowed child views on next-written tex2 must fail closed"
        );
    }

    #[test]
    fn tex_resource_barrier_fails_closed_on_prior_raw_buf_write_with_later_typed_reader_or_unbounded_tex() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));
        metal.write_texture(&heap, 2, &tex1, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let w_b0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_t0 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let w_tex1 = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, buf_only, writes_tex, reads_typed, ub_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if ub_tex { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: buf_only,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: ub_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1a. Wave 0 writes raw buffer B -> Wave 1 writes standalone tex1 -> Wave 2 reads bounded typed B.
        //     Barrier 1 narrows cleanly to per-resource `[B, tex1]` while preserving `unflushed_raw_buf_start`,
        //     and Barrier 2 flushes BOTH `tex1` AND `B`'s typed-buffer view in `resource_barriers[2]`
        //     (zero full barriers, 100% AGX Texture-L1 coherence).
        let three_wave = [
            mk(&p1, &w_b0, true, false, false, false, None),
            mk(&p2, &w_tex1, false, true, false, false, Required),
            mk(&p1, &r_t0, false, false, true, false, Required),
        ];
        let (p3, _) = plan_with_mode(
            &metal,
            &three_wave,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            p3.resource_barriers[1].is_some(),
            "Barrier 1 (raw buf -> standalone tex1) should narrow to per-resource while deferring L1 raw-buf debt"
        );
        let b2_res = p3.resource_barriers[2]
            .as_ref()
            .expect("Barrier 2 must list tex1 + typed-buffer view for Wave 0's raw write");
        let pool_ptr = Retained::as_ptr(&pool.buf) as *const _ as usize;
        let tex1_ptr = Retained::as_ptr(&tex1.tex) as *const _ as usize;
        assert!(
            b2_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == tex1_ptr),
            "Barrier 2 must flush tex1"
        );
        assert!(
            b2_res
                .iter()
                .any(|r| Retained::as_ptr(r) as *const _ as usize == pool_ptr),
            "Barrier 2 must flush Wave 0's backing buffer for Wave 2's typed SRV"
        );
        assert!(
            b2_res.len() >= 3,
            "Barrier 2 must include tex1 + backing buffer + TypeTextureBuffer view, got {}",
            b2_res.len()
        );

        // 1b. Wave 0 writes raw buffer B -> Wave 1 writes standalone tex1 -> Wave 2 has unbounded_typed_buffers.
        //     Barrier 1 still narrows to per-resource `[B, tex1]`, and Barrier 2 MUST fail closed to Full
        //     (`resource_barriers[2].is_none()`) so Wave 0's raw write flushes AGX Texture L1 before Wave 2.
        let mut w2_ub_typed = mk(&p1, &[], false, false, true, false, Required);
        w2_ub_typed.heap_access.unbounded_typed_buffers = true;
        let three_wave_ub = [
            mk(&p1, &w_b0, true, false, false, false, None),
            mk(&p2, &w_tex1, false, true, false, false, Required),
            w2_ub_typed,
        ];
        let (p3_ub, _) = plan_with_mode(
            &metal,
            &three_wave_ub,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            p3_ub.resource_barriers[1].is_some(),
            "Barrier 1 should stay narrowed even when a later wave has unbounded_typed_buffers"
        );
        // Wave 0's raw write is exact (`w_b0`), so Barrier 2 lists tex1 + pool + overlapping live
        // TypeTextureBuffer view via per-resource narrowing (preserving Wave 0 L1 debt across Wave 1!).
        let ub_b2 = p3_ub.resource_barriers[2]
            .as_ref()
            .expect("Barrier 2 with exact Wave 0 raw write must list tex1 + overlapping typed view");
        assert!(
            ub_b2.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == tex1_ptr)
                && ub_b2.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == pool_ptr)
                && ub_b2.len() >= 3,
            "Barrier 2 must flush tex1, pool, and overlapping TypeTextureBuffer view"
        );

        // Negative control: when Wave 0 has `unbounded_buffer_writes`, Barrier 2 MUST fail closed!
        let mut w0_ub_raw = mk(&p1, &w_b0, true, false, false, false, None);
        w0_ub_raw.heap_access.all_writes = true;
        w0_ub_raw.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let three_wave_ub_fail = [
            w0_ub_raw,
            mk(&p2, &w_tex1, false, true, false, false, Required),
            {
                let mut w2 = mk(&p1, &r_t0, false, false, true, false, Required);
                w2.heap_access.unbounded_typed_buffers = true;
                w2
            },
        ];
        let (p3_ub_fail, _) = plan_with_mode(
            &metal,
            &three_wave_ub_fail,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            matches!(p3_ub_fail.planned_scope[2], PlannedScope::Textures | PlannedScope::Full),
            "Barrier 2 must emit Textures/Full scope flush for unbounded Wave 0 + unbounded_typed Wave 2, got {:?}",
            p3_ub_fail.planned_scope[2]
        );
        assert!(
            p3_ub_fail.resource_barriers[2].is_none(),
            "Barrier 2 must fail closed (no per-resource narrowing) for unbounded prior write + unbounded_typed_buffers"
        );

        // 1c. Pass-3 promotion guard (`narrowed_full_since_l1`):
        //     Wave 0 writes raw buffer B + tex1 -> Wave 1 reads tex1 (Barrier 1 narrows to per-resource
        //     `[B, tex1]`, while Pass 2 had cleared `owed_buf_for_typed`!) -> Wave 2 reads unbounded
        //     typed buffers + writes buf0 (Pass 2 thought Barrier 2 could be `Buffers`-only!).
        //     Pass 3 MUST promote Barrier 2 to `Full` (`resource_barriers[2].is_none()`,
        //     `!buffer_only_synthetic[2]`) so Wave 0's raw buffer write still flushes Texture L1.
        let w_b0_tex1 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_tex1 = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let mut w2_promo = mk(&p1, &w_b0, false, false, true, false, Title);
        w2_promo.heap_access.unbounded_typed_buffers = true;
        let promo_chain = [
            mk(&p1, &w_b0_tex1, false, true, false, false, None),
            mk(&p2, &r_tex1, false, false, false, false, Title),
            w2_promo,
        ];
        let (p_promo, _) = plan_with_mode(
            &metal,
            &promo_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            p_promo.resource_barriers[1].is_some(),
            "Barrier 1 should narrow to per-resource `[B, tex1]`"
        );
        assert!(
            !p_promo.buffer_only_synthetic[2],
            "Pass 3 must clear buffer_only_synthetic[2] when promoting for unflushed raw-buf Texture-L1 debt"
        );
        // With exact Wave 0 raw write, Pass 3 promotes Barrier 2 to a per-resource barrier listing
        // `(pool, overlapping TypeTextureBuffer view)` so Wave 0's raw write flushes Texture L1!
        let promo_res = p_promo.resource_barriers[2]
            .as_ref()
            .expect("Pass 3 must promote Barrier 2 to flush overlapping typed view for Wave 0's raw write");
        assert!(
            promo_res.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == pool_ptr)
                && promo_res.len() >= 2,
            "promoted Barrier 2 must list backing pool + overlapping TypeTextureBuffer view"
        );

        // Negative control for 1c: when Wave 0 has `unbounded_buffer_writes`, Pass 3 MUST promote
        // Barrier 2 all the way to Full (`resource_barriers[2].is_none()`).
        let mut w0_promo_ub = mk(&p1, &w_b0_tex1, false, true, false, false, None);
        w0_promo_ub.heap_access.all_writes = true;
        w0_promo_ub.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let mut w2_promo_ub = mk(&p1, &w_b0, false, false, true, false, Title);
        w2_promo_ub.heap_access.unbounded_typed_buffers = true;
        let promo_ub_chain = [
            w0_promo_ub,
            mk(&p2, &r_tex1, false, false, false, false, Title),
            w2_promo_ub,
        ];
        let (p_promo_ub, _) = plan_with_mode(
            &metal,
            &promo_ub_chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(!p_promo_ub.buffer_only_synthetic[2]);
        assert_eq!(p_promo_ub.planned_scope[2], PlannedScope::Full);
        assert!(
            p_promo_ub.resource_barriers[2].is_none(),
            "Pass 3 must promote Barrier 2 to Full when unbounded prior write precedes unbounded typed reader"
        );

        // 2a. Regression (v709c diner 16x16 / lighting dropout): Wave 0 writes raw buffer B ->
        //     Wave 1 writes tex1 with unbounded_textures=true (even when !reads_typed_buffers).
        //     While no buffer-backed 2D textures exist on `metal`, narrows cleanly to per-resource;
        //     once `create_texture_over_memory` creates one, MUST fail closed to Full so AGX Texture L1
        //     flushes any bindless buffer-backed 2D texture.
        let raw_to_ub_tex_img = [
            mk(&p1, &w_b0, true, false, false, false, None),
            mk(&p2, &w_tex1, false, true, false, true, Required),
        ];
        assert!(!metal.has_buffer_backed_2d_textures());
        let (pub_img_no_buf2d, _) = plan_with_mode(
            &metal,
            &raw_to_ub_tex_img,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            pub_img_no_buf2d.resource_barriers[1].is_some(),
            "without any buffer-backed 2D texture on the device, raw buf write + next unbounded_textures narrows"
        );
        let (buf2d_pool, buf2d_base) = metal.host_buffer(65536).unwrap();
        let _buf_tex = metal
            .create_texture_over_memory(
                &buf2d_pool,
                buf2d_base,
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        assert!(metal.has_buffer_backed_2d_textures());
        let (pub_img, _) = plan_with_mode(
            &metal,
            &raw_to_ub_tex_img,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(pub_img.planned_scope[1], PlannedScope::Full);
        assert!(
            pub_img.resource_barriers[1].is_none(),
            "prior raw buffer write + next unbounded_textures must fail closed once create_texture_over_memory was called (buffer-backed 2D tex L1)"
        );

        // 2b. Positive control: Wave 0 writes raw buffer B -> Wave 1 writes bounded standalone tex1
        //     with unbounded_textures=false: cannot read bindless buffer-backed 2D textures, so narrows cleanly.
        let raw_to_bounded_tex = [
            mk(&p1, &w_b0, true, false, false, false, None),
            mk(&p2, &w_tex1, false, true, false, false, Required),
        ];
        let (pub_bounded, _) = plan_with_mode(
            &metal,
            &raw_to_bounded_tex,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            pub_bounded.resource_barriers[1].is_some(),
            "prior raw buffer write + bounded standalone tex1 write (!unbounded_textures) must narrow"
        );

        // 2c. Negative control: Wave 0 writes raw buffer B -> Wave 1 has unbounded_textures=true AND
        //     unbounded reads_typed_buffers=true (`unbounded_typed_buffers=true`): must fail closed to Full.
        let mut w1_ub_typed = mk(&p2, &w_tex1, false, true, true, true, Required);
        w1_ub_typed.heap_access.unbounded_typed_buffers = true;
        let raw_to_ub_tex_typed = [
            mk(&p1, &w_b0, true, false, false, false, None),
            w1_ub_typed,
        ];
        let (pub_t, _) = plan_with_mode(
            &metal,
            &raw_to_ub_tex_typed,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(pub_t.planned_scope[1], PlannedScope::Full);
        assert!(
            pub_t.resource_barriers[1].is_none(),
            "prior raw buffer write + next unbounded typed-buffer reader must fail closed"
        );

        // 3a. Wave 0 reads typed buffer B -> Wave 1 writes standalone image tex1 (cannot alias buffer B):
        //     narrows cleanly to `[tex1]`.
        let typed_war_image = [
            mk(&p1, &r_t0, false, false, true, false, None),
            mk(&p2, &w_tex1, false, true, false, false, Required),
        ];
        let (ptw_img, _) = plan_with_mode(
            &metal,
            &typed_war_image,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            ptw_img.resource_barriers[1].is_some(),
            "prior typed-buffer reader -> standalone image tex1 write cannot alias and should narrow"
        );

        // 3b. Wave 0 reads bounded typed buffer B -> Wave 1 writes typed-buffer UAV B (WAR on aliasing
        //     buffer): lists Wave 0's SRV view + Wave 1's UAV view + backing buffer in `tex_res`.
        assert!(metal.write_typed_buffer(&heap, 3, &pool, base, 64, Format::R32Uint, true));
        let w_typed_uav = [HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false }];
        let typed_war_uav = [
            mk(&p1, &r_t0, false, false, true, false, None),
            mk(&p2, &w_typed_uav, false, true, false, false, Required),
        ];
        let (ptw_uav, _) = plan_with_mode(
            &metal,
            &typed_war_uav,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        let war_res = ptw_uav.resource_barriers[1]
            .as_ref()
            .expect("bounded prior typed-buffer SRV -> typed-buffer UAV write WAR must list both views");
        assert!(
            war_res.len() >= 3,
            "bounded typed-buffer WAR must list prior SRV view + next UAV view + backing buffer, got {}",
            war_res.len()
        );

        // 3c. Negative control: Wave 0 has unbounded typed-buffer reads -> Wave 1 writes typed-buffer UAV B:
        //     MUST fail closed (`resource_barriers[1].is_none()`).
        let mut w0_ub_typed = mk(&p1, &r_t0, false, false, true, false, None);
        w0_ub_typed.heap_access.unbounded_typed_buffers = true;
        let typed_war_ub = [
            w0_ub_typed,
            mk(&p2, &w_typed_uav, false, true, false, false, Required),
        ];
        let (ptw_ub, _) = plan_with_mode(
            &metal,
            &typed_war_ub,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            ptw_ub.resource_barriers[1].is_none(),
            "unbounded prior typed-buffer reader -> typed-buffer UAV write WAR must fail closed"
        );
    }

    #[test]
    fn defer_synth_tex_does_not_skip_texture_flush_after_narrowed_title_barrier() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_DEFER_SYNTH_TEX.with(|c| c.set(Option::None));
                FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
                FORCE_WAVE_NARROW.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Some(2)));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_WAVE_NARROW.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        metal.write_texture(&heap, 1, &tex1, 0.0);
        metal.write_texture(&heap, 2, &tex2, 0.0);
        let resolve = pool_resolver(&[&pool]);

        // Wave 0 writes tex1 + buf0.
        let r0 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        // Wave 1 follows a Title barrier and reads disjoint tex2 + writes buf0 (per_tex_track narrows Title -> Buffers).
        let r1 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
        ];
        // Wave 2 has NO title barrier (synthetic conflict on buf0) and reads tex1!
        let r2 = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        let chain = [
            mk(&p1, &r0, true, None),
            mk(&p2, &r1, false, Title),
            mk(&p1, &r2, false, None),
        ];
        let (planned, _) = plan_with_mode(
            &metal,
            &chain,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            planned.planned_scope[1],
            PlannedScope::Buffers,
            "Wave 1 reads disjoint tex2 so per_tex_track narrows the Title barrier to Buffers"
        );
        assert!(
            !planned.buffer_only_synthetic[2],
            "Wave 2 reads tex1 after a narrowed Title barrier: DEFER_SYNTH_TEX must NOT drop the tex1 flush"
        );
        assert_ne!(
            planned.planned_scope[2],
            PlannedScope::Buffers,
            "Wave 2 must flush tex1 (per-resource or Full), never Buffers-only"
        );

        // Also fail closed when Wave 1 itself writes textures (`wave_writes_tex`) on a synthetic
        // buffer boundary (prevents Texture WAW/WAR race under DEFER_SYNTH_TEX=1).
        let r_wtex1_b0 = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let synth_waw_tex = [
            mk(&p1, &r0, true, None),
            mk(&p2, &r_wtex1_b0, true, None),
        ];
        let (planned_waw, _) = plan_with_mode(
            &metal,
            &synth_waw_tex,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert!(
            !planned_waw.buffer_only_synthetic[1],
            "DEFER_SYNTH_TEX must never narrow when next_wave writes textures (Texture WAW/WAR)"
        );
    }

    #[test]
    fn write_span_collectors_fail_closed_on_incomplete_ranges_and_missing_heap() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Draw, DrawCall, DrawState, Topology};
        use objc2_metal::{MTLDevice, MTLLibrary};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, _) = make_test_pipelines(&metal);
        let w_slot = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];

        let incomplete_dispatch = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &[],
                ranges_complete: false,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mut spans = Vec::new();
        assert!(
            !collect_dispatch_write_spans(&incomplete_dispatch, &mut spans),
            "incomplete dispatch ranges with empty write list must fail closed"
        );

        let missing_heap_dispatch = Dispatch {
            heap_access: HeapAccess {
                ranges: &w_slot,
                ranges_complete: true,
                ..incomplete_dispatch.heap_access
            },
            ..incomplete_dispatch
        };
        assert!(
            !collect_dispatch_write_spans(&missing_heap_dispatch, &mut spans),
            "dispatch with write range and missing resource heap must fail closed"
        );

        let rp = crate::gfx::RenderPipeline::test_msl(
            metal
                .dev
                .newLibraryWithSource_options_error(
                    &objc2_foundation::NSString::from_str(
                        "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(uint id [[vertex_id]]) { return float4(0,0,0,1); }\nfragment float4 f() { return float4(1); }",
                    ),
                    Option::None,
                )
                .ok()
                .and_then(|lib| {
                    let pd = objc2_metal::MTLRenderPipelineDescriptor::new();
                    pd.setVertexFunction(lib.newFunctionWithName(&objc2_foundation::NSString::from_str("v")).as_deref());
                    pd.setFragmentFunction(lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f")).as_deref());
                    unsafe {
                        pd.colorAttachments()
                            .objectAtIndexedSubscript(0)
                            .setPixelFormat(objc2_metal::MTLPixelFormat::RGBA8Unorm);
                    }
                    metal.dev.newRenderPipelineStateWithDescriptor_error(&pd).ok()
                })
                .expect("test render pso"),
        );
        let incomplete_draw = Draw {
            pipeline: &rp,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: Option::None,
            object_root: Option::None,
            vertex_buffers: Vec::new(),
            index_buffer: Option::None,
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: incomplete_dispatch.heap_access,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: Option::None,
            count: Option::None,
        };
        assert!(
            !collect_draw_write_spans(&incomplete_draw, &mut spans),
            "incomplete draw ranges with empty write list must fail closed"
        );
        let missing_heap_draw = Draw {
            heap_access: HeapAccess {
                ranges: &w_slot,
                ranges_complete: true,
                ..incomplete_dispatch.heap_access
            },
            ..incomplete_draw
        };
        assert!(
            !collect_draw_write_spans(&missing_heap_draw, &mut spans),
            "draw with write range and missing resource heap must fail closed"
        );
    }

    #[test]
    fn unbounded_textures_narrow_gates_on_buffer_backed_2d_texture_existence() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetImgOnly;
        impl Drop for ResetImgOnly {
            fn drop(&mut self) {
                FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetImgOnly;

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        let standalone_tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 1, &standalone_tex, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let raw_write = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let raw_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];

        let mk_writer = || Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &raw_write,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_bindless_img_srv = |unbounded_buf: bool| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &raw_read,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: unbounded_buf,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };

        // Before any `create_texture_over_memory`: no buffer-backed 2D textures exist on `metal`.
        assert!(!metal.has_buffer_backed_2d_textures());
        let bindless_srv = mk_bindless_img_srv(false);
        assert!(
            image_only_root_views_safe(&bindless_srv, false),
            "image_only_root_views_safe must allow unbounded_textures when has_buf_2d_tex == false"
        );
        assert!(
            !image_only_root_views_safe(&bindless_srv, true),
            "image_only_root_views_safe must fail closed on unbounded_textures when has_buf_2d_tex == true"
        );

        let chain_default = [mk_writer(), mk_bindless_img_srv(false)];
        let chain_img_only = [mk_writer(), mk_bindless_img_srv(true)];

        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(false)));
        let (before_default, _) = plan_with_mode(
            &metal,
            &chain_default,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));
        let (before_img, _) = plan_with_mode(
            &metal,
            &chain_img_only,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));

        assert_eq!(
            before_default.planned_scope[1],
            PlannedScope::Buffers,
            "without buffer-backed 2D textures, raw-buf-write -> bindless image-only SRV must narrow to Buffers"
        );
        assert!(before_default.buffer_only_synthetic[1]);
        assert_eq!(
            before_img.planned_scope[1],
            PlannedScope::Buffers,
            "without buffer-backed 2D textures, IMAGE_ONLY_NARROW=1 raw-buf-write -> bindless image-only SRV must narrow to Buffers"
        );
        assert!(before_img.buffer_only_synthetic[1]);

        // After `create_texture_over_memory`, the exact same chains must fail closed to Full!
        let _buf_tex = metal
            .create_texture_over_memory(
                &pool,
                // SAFETY: `base` backs `pool` for 65536 bytes; 4096 + 16*256 = 8192 <= 65536.
                unsafe { base.add(4096) },
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        assert!(metal.has_buffer_backed_2d_textures());

        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(false)));
        let (after_default, _) = plan_with_mode(
            &metal,
            &chain_default,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Some(true)));
        let (after_img, _) = plan_with_mode(
            &metal,
            &chain_img_only,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        FORCE_IMAGE_ONLY_NARROW.with(|c| c.set(Option::None));

        assert_eq!(
            after_default.planned_scope[1],
            PlannedScope::Full,
            "after create_texture_over_memory, raw-buf-write -> bindless image-only SRV must fail closed to Full"
        );
        assert!(!after_default.buffer_only_synthetic[1]);
        assert_eq!(
            after_img.planned_scope[1],
            PlannedScope::Full,
            "after create_texture_over_memory, IMAGE_ONLY_NARROW=1 raw-buf-write -> bindless image-only SRV must fail closed to Full"
        );
        assert!(!after_img.buffer_only_synthetic[1]);
    }

    #[test]
    fn trb_nf_raw_typed_allows_unbounded_raw_buffers_with_bounded_typed_srv_and_fails_closed_on_unbounded_typed() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 2, &tex, 0.0);

        let w0_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false },
        ];
        let w1_ranges = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];
        let mk_w0 = || Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w0_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mk_w1 = |unbounded_typed_buffers: bool| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w1_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers,
                unbounded_buffers: true,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let resolve = |_: u64, _: u64| Option::None;

        // Positive case: unbounded_buffers (raw/structured, Buffer L1) + unbounded_textures +
        // bounded reads_typed_buffers (`!unbounded_typed_buffers`) narrows to SplitBuffersPlusTex!
        let chain_ok = [mk_w0(), mk_w1(false)];
        let (p_ok, _) = plan_with_mode(
            &metal,
            &chain_ok,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ok.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "unbounded_buffers + bounded typed SRV must split instead of failing closed in trb_nf_raw_typed"
        );
        assert!(p_ok.resource_barriers[1].is_some());

        // Exact prior write + `unbounded_typed_buffers == true`: resolves overlapping live typed
        // view on `pool` + `tex` via `BuffersScopePlusTexResources` (no Full Texture-L1 flush!).
        let chain_ub = [mk_w0(), mk_w1(true)];
        let (p_ub, _) = plan_with_mode(
            &metal,
            &chain_ub,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ub.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "exact prior write + unbounded_typed_buffers must split via overlapping live views"
        );
        assert!(p_ub.resource_barriers[1].as_ref().is_some_and(|r| r.len() >= 3));

        // Negative control: unbounded prior buffer write + `unbounded_typed_buffers == true` MUST
        // fail closed to Full!
        let mut w0_ub = mk_w0();
        w0_ub.heap_access.all_writes = true;
        w0_ub.heap_access.heap_write_mask = crate::backend::HEAP_WRITE_BUFFERS;
        let chain_fail = [w0_ub, mk_w1(true)];
        let (p_fail, _) = plan_with_mode(
            &metal,
            &chain_fail,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_fail.planned_scope[1],
            PlannedScope::Full,
            "unbounded prior buffer write + unbounded_typed_buffers == true must fail closed to Full"
        );
        assert!(p_fail.resource_barriers[1].is_none());
    }

    #[test]
    fn tex_resource_plan_returns_buffers_only_when_tex_res_empty_and_preserves_l1_and_aliasing() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        // Disjoint typed buffer at offset 256..320 (does NOT overlap raw buffer 0..64).
        assert!(metal.write_typed_buffer(
            &heap,
            1,
            &pool,
            // SAFETY: base backs 4096 bytes; offset 256 + 64 <= 4096.
            unsafe { base.add(256) },
            64,
            Format::R32Uint,
            false,
        ));
        // Aliasing typed buffer at offset 0..64 (overlaps raw buffer 0..64).
        assert!(metal.write_typed_buffer(&heap, 2, &pool, base, 64, Format::R32Uint, false));

        let w0_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let w1_disjoint_typed = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];
        let w2_alias_typed = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
        ];
        let mk_w0 = || Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w0_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let resolve = |_: u64, _: u64| Option::None;

        // 1. Site 2 (tex_res.is_empty() after disjoint typed SRV + unbounded_buffers):
        //    Pass 3 returns `BuffersOnly` -> PlannedScope::Buffers, buffer_only_synthetic == true.
        //    AND preserves `unflushed_raw_buf_start` so a later aliasing typed reader at Wave 2
        //    still flushes Texture L1!
        let w1_disjoint = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w1_disjoint_typed,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: true,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let mk_w2_alias = || Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w2_alias_typed,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let w0_s2 = mk_w0();
        let w2_s2 = mk_w2_alias();
        let active_site2 = [(&w0_s2, None), (&w1_disjoint, Title), (&w2_s2, Title)];
        let plan_s2 = resolve_tex_resource_barrier_plan(
            &active_site2,
            0,
            0,
            Some(0),
            0,
            1,
            2,
            false,
            false,
            false,
        );
        assert!(
            matches!(plan_s2, Some(TexResourcePlan::BuffersOnly)),
            "disjoint typed SRV with unbounded_buffers and empty tex_res must return BuffersOnly"
        );

        // 2. Site 1 (owed_tex_roots.is_empty && !owed_typed_write && !raw_to_typed && !next_writes_tex):
        //    Pass 3 starts from `PlannedScope::Full` (`buffer_only_synthetic = false`) when Wave 1
        //    has `!ranges_complete`, `!reads_typed_buffers`, `!writes_textures`.
        //    With `!has_buf_2d_tex`, Site 1 returns `BuffersOnly` -> narrows to `PlannedScope::Buffers`
        //    + `buffer_only_synthetic[1] == true` while preserving `unflushed_raw_buf_start` for Wave 2!
        let mk_w1_incomp = |barrier, unbounded_textures: bool| Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &[],
                ranges_complete: false,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: true,
                unbounded_textures,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        let w0_s1 = mk_w0();
        let w1_s1 = mk_w1_incomp(Title, false);
        let w2_s1 = mk_w2_alias();
        let active_s1 = [(&w0_s1, None), (&w1_s1, Title), (&w2_s1, Title)];
        assert!(
            matches!(
                resolve_tex_resource_barrier_plan(&active_s1, 0, 0, Some(0), 0, 1, 2, false, false, false),
                Some(TexResourcePlan::BuffersOnly)
            ),
            "Site 1 with zero texture debt and !has_buf_2d_tex must return BuffersOnly"
        );
        assert!(
            resolve_tex_resource_barrier_plan(&active_s1, 0, 0, Some(0), 0, 1, 2, false, false, true)
                .is_none(),
            "Site 1 with has_buf_2d_tex == true and !ranges_complete must fail closed (None)"
        );
        let mut buf_synth_s1 = vec![false, false, true];
        let mut scopes_s1 = vec![PlannedScope::None, PlannedScope::Full, PlannedScope::Buffers];
        let rb_s1 = resolve_resource_barriers(
            &active_s1,
            &mut buf_synth_s1,
            &mut scopes_s1,
            true,
            false,
            false,
        );
        assert_eq!(
            scopes_s1[1],
            PlannedScope::Buffers,
            "resolve_resource_barriers must narrow Site 1 BuffersOnly to PlannedScope::Buffers"
        );
        assert!(buf_synth_s1[1]);
        assert!(rb_s1[1].is_none());
        // Because BuffersOnly preserved `unflushed_raw_buf_start` and set `narrowed_full_since_l1`,
        // Wave 2's aliasing typed SRV (originally marked `buffer_only_synthetic[2] = true`) MUST be
        // promoted out of plain `Buffers` to flush Texture L1!
        assert!(
            !buf_synth_s1[2] && (scopes_s1[2] != PlannedScope::Buffers || rb_s1[2].is_some()),
            "BuffersOnly at Wave 1 must preserve unflushed_raw_buf_start and re-verify Wave 2 aliasing typed SRV"
        );

        // 3. Negative control: BarrierBefore::Aliasing MUST ALWAYS stay PlannedScope::Full.
        let chain_alias = [mk_w0(), mk_w1_incomp(BarrierBefore::Aliasing, false)];
        let (p_alias, _) = plan_with_mode(
            &metal,
            &chain_alias,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_alias.planned_scope[1],
            PlannedScope::Full,
            "Aliasing barrier must never be narrowed by BuffersOnly"
        );
        assert!(p_alias.resource_barriers[1].is_none());

        // 4. Negative control: once a buffer-backed 2D texture exists (`has_buf_2d_tex == true`),
        //    Wave 1 with `unbounded_textures == true` must fail closed to Full instead of BuffersOnly.
        let (buf2d_pool, buf2d_base) = metal.host_buffer(65536).unwrap();
        let _buf_tex = metal
            .create_texture_over_memory(
                &buf2d_pool,
                buf2d_base,
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        let chain_buf2d = [mk_w0(), mk_w1_incomp(Title, true)];
        let (p_buf2d, _) = plan_with_mode(
            &metal,
            &chain_buf2d,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_buf2d.planned_scope[1],
            PlannedScope::Full,
            "with has_buf_2d_tex == true, unbounded_textures wave must fail closed to Full"
        );
    }

    #[test]
    fn image_only_root_views_safe_allows_guest_slots_and_unused_typed_and_checks_buf2d_flag() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, _) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        let (empty_table, _) = metal.host_buffer(256).unwrap();
        // Slot 0: active guest V# descriptor (raw buffer, texture == 0).
        let entries = [GuestCompactEntry {
            index: 0,
            v: buffer_words(0x10_0000_0000u64, 0, 64, buffer_dword3(false)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 0, &empty_table.buf, 6, 8);
        // Slot 1: typed buffer.
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));
        // Slot 2: buffer-backed 2D texture.
        let buf_tex = metal
            .create_texture_over_memory(
                &pool,
                // SAFETY: base backs 65536 bytes; 4096 + 16*256 <= 65536.
                unsafe { base.add(4096) },
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        metal.write_texture(&heap, 2, &buf_tex, 0.0);

        let r_guest = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let r_typed = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let r_buf2d = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let mk = |ranges, reads_typed_buffers| Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Some(Vec::new()),
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };

        assert!(
            image_only_root_views_safe(&mk(&r_guest, false), true),
            "active guest V# slot is a raw buffer and must pass image_only_root_views_safe"
        );
        assert!(
            image_only_root_views_safe(&mk(&r_typed, false), true),
            "unused typed-buffer slot in mixed SRV table is safe when !reads_typed_buffers"
        );
        assert!(
            !image_only_root_views_safe(&mk(&r_typed, true), false),
            "typed-buffer slot must fail closed when reads_typed_buffers is true"
        );
        assert!(
            !image_only_root_views_safe(&mk(&r_buf2d, false), true),
            "buffer-backed 2D texture must fail closed when has_buf_2d_tex == true"
        );
        assert!(
            image_only_root_views_safe(&mk(&r_buf2d, false), false),
            "non-typed texture slot passes without HeapTexLookup when has_buf_2d_tex == false"
        );
    }

    #[test]
    fn separate_buf_and_tex_debt_starts_avoid_rescanning_already_flushed_texture_writes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex_ok = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 1, &tex_ok, 0.0);

        let w0_ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
        ];
        let w1_ranges = [
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let w2_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];
        // Wave 0 wrote buffer 0 AND an unbounded texture UAV (`unbounded_texture_writes`).
        let w0 = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: true,
                heap_write_mask: crate::backend::HEAP_WRITE_TEXTURES,
                ranges: &w0_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: true,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        // Wave 1 sits after a `Textures`-only barrier (`last_tex_barrier_start = 1`,
        // `last_buf_barrier_start = 0`) and writes bounded root `tex_ok`.
        let w1 = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w1_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        // Wave 2 reads both buffer 0 (from Wave 0) and `tex_ok` (from Wave 1).
        let w2 = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w2_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let active = [(&w0, None), (&w1, Title), (&w2, Title)];

        // With separate debt starts (`last_buf = 0`, `last_tex = 1`), Wave 0's already-flushed
        // unbounded texture write is NOT rescanned, while Wave 0's buffer write IS still collected!
        let plan_sep = resolve_tex_resource_barrier_plan(
            &active,
            0,
            1,
            Option::None,
            1,
            2,
            3,
            false,
            false,
            false,
        );
        let res = match plan_sep {
            Some(TexResourcePlan::Resources(r)) => r,
            _ => panic!("separate buf/tex debt starts must resolve Wave 2 to Resources"),
        };
        let pool_ptr = Retained::as_ptr(&pool.buf) as *const _ as usize;
        let tex_ptr = match root_texture_identity(&heap, 1) {
            SlotTexId::KnownRoot(p) => p,
            other => panic!("expected KnownRoot, got {other:?}"),
        };
        let ptrs: Vec<usize> = res.iter().map(|r| Retained::as_ptr(r) as *const _ as usize).collect();
        assert!(ptrs.contains(&pool_ptr), "must still include Wave 0 owed buffer from last_buf_barrier_start=0");
        assert!(ptrs.contains(&tex_ptr), "must include Wave 1 owed tex_ok from last_tex_barrier_start=1");

        // Negative control: if `last_tex_barrier_start` were collapsed to `0`, Wave 0's unbounded
        // texture write would poison `owed_tex_unknown` and fail closed (`None`).
        assert!(
            resolve_tex_resource_barrier_plan(&active, 0, 0, Option::None, 0, 2, 3, false, false, false)
                .is_none(),
            "negative control: scanning Wave 0 in tex_prior must fail closed on unbounded_texture_writes"
        );
    }

    #[test]
    fn tex_only_scope_raw_to_typed_retries_with_buf_scope_instead_of_full() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct ResetTrb;
        impl Drop for ResetTrb {
            fn drop(&mut self) {
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = ResetTrb;
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        assert!(metal.write_typed_buffer(&heap, 1, &pool, base, 64, Format::R32Uint, false));

        let w0_ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
        ];
        let w1_ranges = [
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];
        let w0 = Dispatch {
            pipeline: &p1,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w0_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let w1 = Dispatch {
            pipeline: &p2,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0xff,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &w1_ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: true,
                unbounded_typed_buffers: false,
                unbounded_buffers: true,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: Title,
        };
        let active = [(&w0, None), (&w1, Title)];
        assert!(
            matches!(
                resolve_tex_resource_barrier_plan(&active, 0, 0, Option::None, 0, 1, 2, true, false, false),
                Some(TexResourcePlan::RetryWithBufScope)
            ),
            "tex_only_scope + raw_to_typed + l1_raw_buf_start=None must ask caller to retry with buf scope"
        );
        let mut buf_synth = vec![false; 2];
        let mut scopes = vec![PlannedScope::None, PlannedScope::Textures];
        let res = resolve_resource_barriers(&active, &mut buf_synth, &mut scopes, true, false, false);
        assert_eq!(
            scopes[1],
            PlannedScope::Buffers,
            "resolve_resource_barriers must retry with tex_only_scope=false and narrow instead of staying full Textures scope"
        );
        assert!(buf_synth[1]);
        assert!(res[1].is_none());
    }

    #[test]
    fn clean_flags_sound_narrowing_eliminates_false_full_on_synth_waw_unbounded_typed_and_war() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Option::None));
                TEST_DEFER_SYNTH_TEX.with(|c| c.set(Option::None));
                TEST_SAME_PIPE_WAVE.with(|c| c.set(Option::None));
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        // Explicitly force ALL unsafe flags OFF (`0`) to mirror clean-flags `v745a` runs!
        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(false)));
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Some(0)));
        TEST_SAME_PIPE_WAVE.with(|c| c.set(Some(false)));
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_a, base_a) = metal.host_buffer(131_072).unwrap();
        let (pool_b, base_b) = metal.host_buffer(131_072).unwrap();
        let pool_a_ptr = Retained::as_ptr(&pool_a.buf) as *const _ as usize;
        // Slot 0: large (>64 KiB) raw buffer UAV on pool_a [0..81920) (would trigger synthetic WAW).
        metal.write_buffer(&heap, 0, &pool_a, base_a, 81_920);
        // Slot 1: disjoint live TypeTextureBuffer on pool_b [0..4096).
        assert!(metal.write_typed_buffer(&heap, 1, &pool_b, base_b, 4096, Format::R32Uint, false));
        // Slot 2: disjoint sub-range live TypeTextureBuffer on pool_a [98304..102400).
        // SAFETY: base_a backs 131_072 bytes; 98_304 + 4096 <= 131_072.
        let off_a_disjoint = unsafe { base_a.add(98_304) };
        assert!(metal.write_typed_buffer(&heap, 2, &pool_a, off_a_disjoint, 4096, Format::R32Uint, false));
        // Verify `classify_typed_view_span` recovers exact GPU address range on real Apple Silicon Metal.
        {
            let dense = heap.dense.as_ref().expect("dense heap").borrow();
            let (_, _, view_a2) = dense.get(2).expect("slot 2");
            let span = classify_typed_view_span(view_a2.expect("typed view")).expect("valid span");
            let want_start = metal.gpu_address(&pool_a, off_a_disjoint);
            assert!(span.view_start <= want_start);
            assert!(span.view_end >= want_start + 4096);
            assert!(span.view_start >= metal.gpu_address(&pool_a, base_a) + 81_920);
        }

        let resolve = pool_resolver(&[&pool_a, &pool_b]);
        let w_raw_a = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let mk = |pipe, ranges, writes_tex, reads_typed, ub_typed, ub_bufs, ub_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: if ub_bufs || ub_tex { 0xff } else { 0 },
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: ub_typed,
                unbounded_buffers: ub_bufs,
                unbounded_textures: ub_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Cross-pipeline large-buffer synthetic WAW (`BarrierBefore::None`) where Wave 1 has
        //    `reads_typed_buffers && unbounded_typed_buffers && unbounded_textures`:
        //    Zero live typed views overlap pool_a[0..81920), so Pass 2 proves zero Texture-L1
        //    alias and narrows directly to `PlannedScope::Buffers` (keeps real WAW barrier, 0 Full!).
        let synth_waw_disjoint = [
            mk(&p1, &w_raw_a, false, false, false, true, true, None),
            mk(&p2, &w_raw_a, false, true, true, true, true, None),
        ];
        let (p_disjoint, _) = plan_with_mode(
            &metal,
            &synth_waw_disjoint,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_disjoint.active[1].1, Required, "synthetic WAW barrier must be kept");
        assert_eq!(
            p_disjoint.planned_scope[1],
            PlannedScope::Buffers,
            "disjoint live typed views must narrow synthetic WAW to Buffers (0 Full)"
        );

        // 2. Add an aliasing live TypeTextureBuffer on pool_a[4096..8192) (slot 3):
        //    Pass 2 refuses `Buffers`, Pass 3 emits exact `BuffersScopePlusTexResources` listing
        //    ONLY `(pool_a, slot3_view)` (skipping disjoint slot 1 and slot 2!) -> STILL 0 Full!
        // SAFETY: base_a backs 131_072 bytes; 4096 + 4096 <= 131_072.
        let off_a_alias = unsafe { base_a.add(4096) };
        assert!(metal.write_typed_buffer(&heap, 3, &pool_a, off_a_alias, 4096, Format::R32Uint, false));
        let slot3_view_ptr = {
            let dense = heap.dense.as_ref().unwrap().borrow();
            let (_, _, v) = dense.get(3).unwrap();
            Retained::as_ptr(v.unwrap()) as *const _ as usize
        };
        let slot2_view_ptr = {
            let dense = heap.dense.as_ref().unwrap().borrow();
            let (_, _, v) = dense.get(2).unwrap();
            Retained::as_ptr(v.unwrap()) as *const _ as usize
        };
        let synth_waw_alias = [
            mk(&p1, &w_raw_a, false, false, false, true, true, None),
            mk(&p2, &w_raw_a, false, true, true, true, true, None),
        ];
        let (p_alias, _) = plan_with_mode(
            &metal,
            &synth_waw_alias,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_alias.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "aliasing live typed view must emit exact BuffersScopePlusTexResources (0 Full)"
        );
        let alias_res = p_alias.resource_barriers[1]
            .as_ref()
            .expect("aliasing split barrier must list exact resources");
        let alias_ptrs: Vec<usize> = alias_res
            .iter()
            .map(|r| Retained::as_ptr(r) as *const _ as usize)
            .collect();
        assert!(alias_ptrs.contains(&pool_a_ptr), "must list backing pool_a");
        assert!(alias_ptrs.contains(&slot3_view_ptr), "must list overlapping slot 3 typed view");
        assert!(!alias_ptrs.contains(&slot2_view_ptr), "must skip non-overlapping slot 2 typed view");

        // 3. Texture-WAR (`trb_fail_prior_typed`): Wave 0 has `reads_typed_buffers && unbounded_typed_buffers`,
        //    Wave 1 writes typed-buffer UAV slot 4 on pool_a[4096..8192). Pass 3 resolves overlapping
        //    prior typed views cleanly to `BuffersScopePlusTexResources` (0 Full!).
        assert!(metal.write_typed_buffer(&heap, 4, &pool_a, off_a_alias, 4096, Format::R32Uint, true));
        let w_typed_a = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        let tex_war = [
            mk(&p1, &[], false, true, true, true, false, None),
            mk(&p2, &w_typed_a, true, false, false, true, false, Title),
        ];
        let (p_war, _) = plan_with_mode(
            &metal,
            &tex_war,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_war.planned_scope[1],
            PlannedScope::BuffersScopePlusTexResources,
            "Texture-WAR with prior unbounded typed reader + exact typed UAV write must split cleanly"
        );
        assert!(
            p_war.resource_barriers[1]
                .as_ref()
                .is_some_and(|r| r.iter().any(|x| Retained::as_ptr(x) as *const _ as usize == slot3_view_ptr)),
            "Texture-WAR split barrier must drain overlapping prior typed view slot 3"
        );

        // 4. Negative control: once `create_texture_over_memory` creates a buffer-backed 2D texture
        //    (`has_buf_2d_tex == true`), unbounded typed reads MUST fail closed to `PlannedScope::Full`!
        let _buf2d = metal
            .create_texture_over_memory(
                &pool_b,
                base_b,
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        let (p_buf2d, _) = plan_with_mode(
            &metal,
            &synth_waw_alias,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_buf2d.planned_scope[1],
            PlannedScope::Full,
            "negative control: has_buf_2d_tex == true must fail closed to PlannedScope::Full"
        );
        assert!(p_buf2d.resource_barriers[1].is_none());
    }

    #[test]
    fn incremental_since_full_acc_matches_reference_bit_exact_and_scales_linearly_over_300_dispatches() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::metal::Pipeline;
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Option::None));
                TEST_DEFER_SYNTH_TEX.with(|c| c.set(Option::None));
                TEST_SAME_PIPE_WAVE.with(|c| c.set(Option::None));
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(false)));
        TEST_DEFER_SYNTH_TEX.with(|c| c.set(Some(0)));
        TEST_SAME_PIPE_WAVE.with(|c| c.set(Some(false)));
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 64).unwrap();
        let (pool_a, base_a) = metal.host_buffer(262_144).unwrap();
        let (pool_b, base_b) = metal.host_buffer(131_072).unwrap();

        // Slots 0..16: 16 distinct 4 KiB raw buffer UAVs on pool_a [0..64 KiB).
        for slot in 0..16usize {
            // SAFETY: base_a backs 262_144 bytes; slot * 4096 + 4096 <= 65_536.
            let off = unsafe { base_a.add(slot * 4096) };
            metal.write_buffer(&heap, slot, &pool_a, off, 4096);
        }
        // Slots 16..24: 8 disjoint live TypeTextureBuffer SRVs on pool_b [0..32 KiB).
        for i in 0..8usize {
            // SAFETY: base_b backs 131_072 bytes; i * 4096 + 4096 <= 32_768.
            let off = unsafe { base_b.add(i * 4096) };
            assert!(metal.write_typed_buffer(
                &heap,
                16 + i,
                &pool_b,
                off,
                4096,
                Format::R32Uint,
                false,
            ));
        }
        // Slots 24..28: 4 disjoint live TypeTextureBuffer SRVs on pool_a [131_072..147_456).
        for i in 0..4usize {
            // SAFETY: base_a backs 262_144 bytes; 131_072 + i * 4096 + 4096 <= 147_456.
            let off = unsafe { base_a.add(131_072 + i * 4096) };
            assert!(metal.write_typed_buffer(
                &heap,
                24 + i,
                &pool_a,
                off,
                4096,
                Format::R32Uint,
                false,
            ));
        }
        // Slot 28: aliasing live TypeTextureBuffer SRV on pool_a [12 * 4096 .. 13 * 4096),
        // overlapping raw buffer slot 12.
        // SAFETY: base_a backs 262_144 bytes; 12 * 4096 + 4096 <= 53_248.
        let alias_off = unsafe { base_a.add(12 * 4096) };
        assert!(metal.write_typed_buffer(
            &heap,
            28,
            &pool_a,
            alias_off,
            4096,
            Format::R32Uint,
            false,
        ));
        // Slot 29: typed-buffer UAV on pool_a [12 * 4096 .. 13 * 4096) for Texture-WAR coverage.
        assert!(metal.write_typed_buffer(
            &heap,
            29,
            &pool_a,
            alias_off,
            4096,
            Format::R32Uint,
            true,
        ));
        // Slots 30..32: standalone 2D MTLTextures (UAV/SRV).
        let tex0 = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        let tex1 = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 30, &tex0, 0.0);
        metal.write_texture(&heap, 31, &tex1, 0.0);

        let resolve = pool_resolver(&[&pool_a, &pool_b]);
        let raw_w_ranges: Vec<[HeapRange; 1]> = (0..16)
            .map(|s| {
                [HeapRange {
                    start: s,
                    end: s + 1,
                    writes: true,
                    fragment: false,
                    pool_pairs: false,
                }]
            })
            .collect();
        let typed_r_disjoint: Vec<[HeapRange; 1]> = (16..28)
            .map(|s| {
                [HeapRange {
                    start: s,
                    end: s + 1,
                    writes: false,
                    fragment: false,
                    pool_pairs: false,
                }]
            })
            .collect();
        let typed_r_alias = [HeapRange {
            start: 28,
            end: 29,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let typed_w_uav = [HeapRange {
            start: 29,
            end: 30,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_w_uav = [HeapRange {
            start: 30,
            end: 31,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let tex_r_srv = [HeapRange {
            start: 31,
            end: 32,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];

        #[allow(clippy::too_many_arguments)]
        fn make_dispatch<'a>(
            heap: &'a Heap,
            pipe: &'a Pipeline,
            ranges: &'a [HeapRange],
            ranges_complete: bool,
            writes_tex: bool,
            reads_typed: bool,
            ub_typed: bool,
            ub_bufs: bool,
            ub_tex: bool,
            barrier: BarrierBefore,
        ) -> Dispatch<'a, Metal> {
            Dispatch {
                pipeline: pipe,
                root: RootArgs::default(),
                resources: Vec::new(),
                heaps: Heaps {
                    resource: Some(heap),
                    sampler: Option::None,
                },
                heap_access: HeapAccess {
                    all_stages: if ub_bufs || ub_tex { 0xff } else { 0 },
                    all_writes: false,
                    heap_write_mask: 0,
                    ranges,
                    ranges_complete,
                    guest_descriptors: false,
                    buffer_only: false,
                    writes_textures: writes_tex,
                    reads_typed_buffers: reads_typed,
                    unbounded_typed_buffers: ub_typed,
                    unbounded_buffers: ub_bufs,
                    unbounded_textures: ub_tex,
                    va_aliases: false,
                    untracked_resources: false,
                    untracked_writes: false,
                    root_cbv_reads: &[],
                },
                root_heap_views: Option::None,
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                indirect: Option::None,
                count: Option::None,
                barrier_before: barrier,
            }
        }

        // Part 1: 300-dispatch mixed pass covering raw writes, bounded disjoint typed reads,
        // unbounded typed reads, aliasing typed reads, typed UAV writes (WAR), standalone
        // texture UAV/SRV, read-only elision, incomplete ranges (fail-closed), and Full resets.
        let mut mixed: Vec<Dispatch<'_, Metal>> = Vec::with_capacity(300);
        for i in 0..300usize {
            let pipe = if i % 2 == 0 { &p1 } else { &p2 };
            let barrier = if i == 0 {
                None
            } else if i == 150 {
                BarrierBefore::Aliasing
            } else if i % 7 == 0 {
                None
            } else {
                Title
            };
            let d = match i % 10 {
                // Disjoint raw buffer UAV write on slots 0..12 (never aliases slot 28).
                0 | 3 => make_dispatch(
                    &heap,
                    pipe,
                    &raw_w_ranges[i % 12],
                    true,
                    false,
                    false,
                    false,
                    true,
                    false,
                    barrier,
                ),
                // Bounded disjoint typed-buffer SRV reader.
                1 | 6 => make_dispatch(
                    &heap,
                    pipe,
                    &typed_r_disjoint[i % typed_r_disjoint.len()],
                    true,
                    false,
                    true,
                    false,
                    false,
                    false,
                    barrier,
                ),
                // Unbounded typed-buffer SRV reader (exercises incremental heap overlap cache).
                2 => make_dispatch(
                    &heap,
                    pipe,
                    &raw_w_ranges[i % 12],
                    true,
                    false,
                    true,
                    true,
                    true,
                    true,
                    barrier,
                ),
                // Pure read-only standalone image SRV (exercises read-only elision + lazy cursor).
                4 => make_dispatch(
                    &heap,
                    pipe,
                    &tex_r_srv,
                    true,
                    false,
                    false,
                    false,
                    false,
                    false,
                    barrier,
                ),
                // Standalone 2D texture UAV write.
                5 => make_dispatch(
                    &heap,
                    pipe,
                    &tex_w_uav,
                    true,
                    true,
                    false,
                    false,
                    false,
                    false,
                    barrier,
                ),
                // Raw write on slot 12 (aliases slot 28!) + later aliasing typed SRV read.
                7 => {
                    if i % 20 == 7 {
                        make_dispatch(
                            &heap,
                            pipe,
                            &raw_w_ranges[12],
                            true,
                            false,
                            false,
                            false,
                            true,
                            false,
                            barrier,
                        )
                    } else {
                        make_dispatch(
                            &heap,
                            pipe,
                            &typed_r_alias,
                            true,
                            false,
                            true,
                            false,
                            false,
                            false,
                            barrier,
                        )
                    }
                }
                // Typed-buffer UAV write (Texture-WAR / !next_writes_no_buf_tex).
                8 => make_dispatch(
                    &heap,
                    pipe,
                    &typed_w_uav,
                    true,
                    true,
                    false,
                    false,
                    true,
                    false,
                    barrier,
                ),
                // Occasional incomplete-range dispatch (fail-closed writes_ok / typed_reads_ok).
                _ => make_dispatch(
                    &heap,
                    pipe,
                    &raw_w_ranges[i % 12],
                    i % 30 != 29,
                    false,
                    false,
                    false,
                    true,
                    false,
                    barrier,
                ),
            };
            mixed.push(d);
        }

        let mut scratch = PlanScratch::default();
        let planned = plan_with_mode_scratch(
            &metal,
            &mixed,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
            &mut scratch,
        );
        assert_eq!(planned.active.len(), 300);

        // Verify bit-exact equivalence of SinceFullAcc against the quadratic slice reference
        // at EVERY wave boundary across BOTH `has_buf_2d_tex = false` and `has_buf_2d_tex = true`.
        for has_buf_2d_tex in [false, true] {
            let mut acc = SinceFullAcc::default();
            let mut cache_acc = ViewSpanCache::default();
            let mut cache_ref = ViewSpanCache::default();
            let mut win_start = 0usize;
            acc.reset(0);
            let mut saw_true = 0usize;
            let mut saw_false = 0usize;
            let mut start = 0usize;
            while start < planned.active.len() {
                let mut end = start + 1;
                while end < planned.active.len() && !planned.active[end].1.is_set() {
                    end += 1;
                }
                if start > 0 {
                    let prev_slice = &planned.active[win_start..start];
                    let next_slice = &planned.active[start..end];

                    let got_no_typed =
                        acc.prior_has_no_typed_or_buf_tex_reads(&planned.active, start, has_buf_2d_tex);
                    let want_no_typed =
                        prior_has_no_typed_or_buf_tex_reads(prev_slice, has_buf_2d_tex);
                    assert_eq!(
                        got_no_typed, want_no_typed,
                        "prior_has_no_typed_or_buf_tex_reads mismatch at wave {start} (win_start={win_start}, has_buf_2d_tex={has_buf_2d_tex})"
                    );

                    let got_has_buf = acc.prior_has_buf_writes(&planned.active, start);
                    let want_has_buf = prev_slice
                        .iter()
                        .any(|&(d, _)| dispatch_has_buf_writes(d, false));
                    assert_eq!(
                        got_has_buf, want_has_buf,
                        "prior_has_buf_writes mismatch at wave {start} (win_start={win_start})"
                    );

                    let got_safe = acc.synthetic_raw_waw_safe_despite_wave_tex(
                        &planned.active,
                        start,
                        next_slice,
                        has_buf_2d_tex,
                        &mut cache_acc,
                    );
                    let want_safe = synthetic_raw_waw_safe_despite_wave_tex_with_cache(
                        prev_slice,
                        next_slice,
                        has_buf_2d_tex,
                        &mut cache_ref,
                    );
                    assert_eq!(
                        got_safe, want_safe,
                        "synthetic_raw_waw_safe_despite_wave_tex mismatch at wave {start} (win_start={win_start}, has_buf_2d_tex={has_buf_2d_tex})"
                    );
                    if got_safe {
                        saw_true += 1;
                    } else {
                        saw_false += 1;
                    }

                    // Also check raw write-interval equivalence.
                    let mut ref_writes = IntervalSet::default();
                    let mut ref_ok = true;
                    for &(d, _) in prev_slice {
                        if !collect_write_intervals(d, &mut ref_writes) {
                            ref_ok = false;
                            break;
                        }
                    }
                    if ref_ok {
                        ref_writes.normalize();
                    }
                    let acc_ok = acc.ensure_writes(&planned.active, start);
                    assert_eq!(acc_ok, ref_ok, "writes_ok mismatch at wave {start}");
                    if acc_ok {
                        assert_eq!(
                            acc.writes.writes, ref_writes.writes,
                            "coalesced writes mismatch at wave {start}"
                        );
                    }

                    if matches!(
                        planned.planned_scope[start],
                        PlannedScope::Full | PlannedScope::Textures
                    ) && planned.resource_barriers[start].is_none()
                    {
                        win_start = start;
                        acc.reset(start);
                    }
                }
                start = end;
            }
            assert!(
                saw_true > 0 && saw_false > 0,
                "equivalence test must exercise both true ({saw_true}) and false ({saw_false}) decisions (has_buf_2d_tex={has_buf_2d_tex})"
            );
        }

        // Confirm diverse PlannedScope outcomes were exercised in the 300-dispatch pass.
        assert!(
            planned.planned_scope.contains(&PlannedScope::Buffers),
            "expected narrowed Buffers barriers"
        );
        assert!(
            planned
                .planned_scope
                .contains(&PlannedScope::BuffersScopePlusTexResources),
            "expected split BuffersScopePlusTexResources barriers"
        );
        assert!(
            planned.planned_scope.contains(&PlannedScope::Full),
            "expected Full barriers on Aliasing/fail-closed dispatches"
        );

        // Part 2: Linear O(W) scaling benchmark on a worst-case 300-dispatch pass where
        // `since_full_start` NEVER resets (all 300 dispatches narrow to Buffers via
        // `synthetic_raw_waw_safe_despite_wave_tex` with unbounded typed SRV readers).
        let long_narrow: Vec<Dispatch<'_, Metal>> = (0..300usize)
            .map(|i| {
                let pipe = if i % 2 == 0 { &p1 } else { &p2 };
                // Disjoint raw buffer write on slots 0..12 + unbounded typed-buffer SRV reader
                // (note slot 28 aliases slot 12, so slots 0..12 have zero overlap with slot 28!).
                make_dispatch(
                    &heap,
                    pipe,
                    &raw_w_ranges[i % 12],
                    true,
                    false,
                    true,
                    true,
                    true,
                    true,
                    if i == 0 { None } else { Title },
                )
            })
            .collect();

        // Warm up PlanScratch (ViewSpanCache + Vec capacities, matching steady-state frames).
        let warm = plan_with_mode_scratch(
            &metal,
            &long_narrow,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
            &mut scratch,
        );
        assert!(
            warm.planned_scope[1..]
                .iter()
                .all(|&s| s == PlannedScope::Buffers),
            "all 299 barriers in worst-case pass must narrow to Buffers (since_full_start stays 0)"
        );

        let t0 = std::time::Instant::now();
        let measured = plan_with_mode_scratch(
            &metal,
            &long_narrow,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
            &mut scratch,
        );
        let elapsed = t0.elapsed();
        assert_eq!(measured.active.len(), 300);
        assert!(
            elapsed < std::time::Duration::from_millis(2),
            "300-dispatch worst-case narrowed pass took {:?} (must be < 2 ms in debug/test for O(W) scaling)",
            elapsed
        );

        // Part 3: Pass 3 `narrowed_full_since_l1` soundness + O(W) scaling across 300 dispatches:
        // Wave 0 writes raw slot 12 (aliases slot 28); Wave 1 writes standalone texture UAV (narrowed
        // by Pass 3 to per-resource, leaving `unflushed_raw_buf_start = Some(0)` + `narrowed_full_since_l1`);
        // Waves 2..299 are disjoint raw+typed waves narrowed to Buffers in Pass 2 and re-verified in Pass 3;
        // Wave 299 reads aliasing typed SRV slot 28 and MUST be promoted out of plain Buffers!
        let mut long_l1: Vec<Dispatch<'_, Metal>> = Vec::with_capacity(300);
        long_l1.push(make_dispatch(
            &heap,
            &p1,
            &raw_w_ranges[12],
            true,
            false,
            false,
            false,
            true,
            false,
            None,
        ));
        long_l1.push(make_dispatch(
            &heap,
            &p2,
            &tex_w_uav,
            true,
            true,
            false,
            false,
            false,
            false,
            Title,
        ));
        for i in 2..299usize {
            let pipe = if i % 2 == 0 { &p1 } else { &p2 };
            let ranges: &[HeapRange] = if i % 2 == 0 {
                &raw_w_ranges[i % 12]
            } else {
                &typed_r_disjoint[i % typed_r_disjoint.len()]
            };
            long_l1.push(make_dispatch(
                &heap,
                pipe,
                ranges,
                true,
                false,
                i % 2 == 1,
                false,
                i % 2 == 0,
                false,
                Title,
            ));
        }
        long_l1.push(make_dispatch(
            &heap,
            &p2,
            &typed_r_alias,
            true,
            false,
            true,
            false,
            false,
            false,
            Title,
        ));
        let warm_l1 = plan_with_mode_scratch(
            &metal,
            &long_l1,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
            &mut scratch,
        );
        assert!(
            warm_l1.resource_barriers[1].is_some() && warm_l1.resource_barriers[2].is_some(),
            "waves 1 and 2 must narrow to per-resource barriers so unflushed_raw_buf_start stays Some(0)"
        );
        assert!(
            warm_l1.planned_scope[3..299]
                .iter()
                .all(|&s| s == PlannedScope::Buffers),
            "intermediate disjoint waves 3..299 must remain narrowed to Buffers"
        );
        assert!(
            warm_l1.planned_scope[299] != PlannedScope::Buffers || warm_l1.resource_barriers[299].is_some(),
            "wave 299 aliasing typed SRV must still flush Texture L1 for wave 0 raw write across 296 narrowed waves"
        );
        let t1 = std::time::Instant::now();
        let measured_l1 = plan_with_mode_scratch(
            &metal,
            &long_l1,
            true,
            true,
            DependencyMode::Off,
            dispatch_unbounded_buffers,
            &resolve,
            &mut scratch,
        );
        let elapsed_l1 = t1.elapsed();
        assert_eq!(measured_l1.active.len(), 300);
        assert!(
            elapsed_l1 < std::time::Duration::from_millis(2),
            "300-dispatch Pass 3 l1_start re-verification pass took {:?} (must be < 2 ms in debug/test)",
            elapsed_l1
        );
    }

    #[test]
    fn heap_access_has_tex_writes_static_fails_closed_on_range_writes_tex_unless_trusted() {
        use crate::backend::{HEAP_WRITE_TEXTURES, HeapAccess};

        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;

        let access = HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        };

        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(false)));
        assert_eq!(
            heap_access_has_tex_writes_static(&access, true),
            Some(true),
            "range_writes_tex=true must fail closed when BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES=0"
        );
        assert_eq!(
            heap_access_has_tex_writes_static(&access, false),
            Option::None,
            "range_writes_tex=false with buffer_only=false must defer to root-view check"
        );

        let mut with_unbounded_tex_uav = access;
        with_unbounded_tex_uav.all_writes = true;
        with_unbounded_tex_uav.unbounded_textures = true;
        with_unbounded_tex_uav.heap_write_mask = HEAP_WRITE_TEXTURES;
        assert_eq!(
            heap_access_has_tex_writes_static(&with_unbounded_tex_uav, false),
            Some(true),
            "unbounded_texture_writes must always fail closed to Some(true)"
        );

        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(true)));
        assert_eq!(
            heap_access_has_tex_writes_static(&access, true),
            Some(false),
            "explicit BAREMETAL_COMPUTE_TRUST_NO_TEX_WRITES=1 may override range_writes_tex"
        );
    }

    #[test]
    fn hoist_independent_compute_gates_hoists_three_waves_and_fails_closed_on_overlap_or_unknown() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();

        // Separate buffers for writes, indirect args, and counts.
        let (w_buf, w_base) = metal.host_buffer(4096).unwrap();
        let (arg_buf, arg_base) = metal.host_buffer(4096).unwrap();
        let (cnt_buf, cnt_base) = metal.host_buffer(4096).unwrap();

        // Slot 0: writes w_buf[0..256) (disjoint from arg_buf & cnt_buf).
        metal.write_buffer(&heap, 0, &w_buf, w_base, 256);
        // Slot 1: writes arg_buf[0..64) (overlaps indirect args at arg_base + 16).
        metal.write_buffer(&heap, 1, &arg_buf, arg_base, 64);
        // Slot 2: writes cnt_buf[0..64) (overlaps indirect count at cnt_base + 4).
        metal.write_buffer(&heap, 2, &cnt_buf, cnt_base, 64);

        let w_disjoint = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let w_arg_hit = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let w_cnt_hit = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];
        let w_pool_pair = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: true }];

        #[allow(clippy::too_many_arguments)]
        fn mk<'a>(
            heap: &'a super::Heap,
            pipe: &'a crate::metal::Pipeline,
            ranges: &'a [HeapRange],
            indirect: Option<(&'a crate::metal::Buffer, *const u8)>,
            count: Option<(&'a crate::metal::Buffer, *const u8, u32)>,
            unbounded_buffers: bool,
            all_writes: bool,
            barrier: BarrierBefore,
        ) -> Dispatch<'a, Metal> {
            Dispatch {
                pipeline: pipe,
                root: RootArgs::default(),
                resources: Vec::new(),
                heaps: Heaps { resource: Some(heap), sampler: Option::None },
                heap_access: HeapAccess {
                    all_stages: if unbounded_buffers || all_writes { 0xff } else { 0 },
                    all_writes,
                    heap_write_mask: if all_writes { crate::backend::HEAP_WRITE_BUFFERS } else { 0 },
                    ranges,
                    ranges_complete: true,
                    guest_descriptors: false,
                    buffer_only: true,
                    writes_textures: false,
                    reads_typed_buffers: false,
                    unbounded_typed_buffers: false,
                    unbounded_buffers,
                    unbounded_textures: false,
                    va_aliases: false,
                    untracked_resources: false,
                    untracked_writes: false,
                    root_cbv_reads: &[],
                },
                root_heap_views: Option::None,
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                indirect,
                count,
                barrier_before: barrier,
            }
        }

        let mut slots = Vec::new();
        // SAFETY: offsets stay strictly within the 4096-byte shared buffers.
        let arg0 = arg_base.cast_const();
        let arg16 = unsafe { arg_base.add(16).cast_const() };
        let arg128 = unsafe { arg_base.add(128).cast_const() };
        let cnt0 = cnt_base.cast_const();
        let cnt4 = unsafe { cnt_base.add(4).cast_const() };

        // (a) 3 waves of independent indirect dispatches (each writing disjoint w_buf[0..256)):
        //     ALL 3 MUST hoist into ONE single pass-start batch (`slots == [0, 1, 2]`).
        let d0 = mk(&heap, &p1, &w_disjoint, Some((&arg_buf, arg0)), Option::None, false, false, None);
        let d1 = mk(&heap, &p2, &w_disjoint, Some((&arg_buf, arg16)), Some((&cnt_buf, cnt0, 0)), false, false, Title);
        let d2 = mk(&heap, &p1, &w_disjoint, Some((&arg_buf, arg128)), Some((&cnt_buf, cnt4, 1)), false, false, Title);
        let active_3 = [(&d0, None), (&d1, Title), (&d2, Title)];
        let hoisted = hoist_independent_compute_gates(&active_3, &mut slots);
        assert_eq!(hoisted, 3, "3 independent waves must all hoist into 1 pass-start gate batch");
        assert_eq!(slots, vec![0, 1, 2]);

        // (b1) Exact overlap on indirect args buffer: Wave 0 writes arg_buf[0..64),
        //      Wave 1 reads arg_buf[16..28) -> Wave 1 MUST NOT hoist, Wave 2 reading arg_buf[128..140) CAN hoist!
        let d_wa0 = mk(&heap, &p1, &w_arg_hit, Option::None, Option::None, false, false, None);
        let d_wa1 = mk(&heap, &p2, &w_disjoint, Some((&arg_buf, arg16)), Option::None, false, false, Title);
        let d_wa2 = mk(&heap, &p1, &w_disjoint, Some((&arg_buf, arg128)), Option::None, false, false, Title);
        let active_arg = [(&d_wa0, None), (&d_wa1, Title), (&d_wa2, Title)];
        let h_arg = hoist_independent_compute_gates(&active_arg, &mut slots);
        assert_eq!(h_arg, 1);
        assert_eq!(slots, vec![u32::MAX, u32::MAX, 0], "overlapping arg buffer must not hoist");

        // (b2) Exact overlap on count buffer: Wave 0 writes cnt_buf[0..64),
        //      Wave 1 has disjoint args (arg128) but count at cnt_buf[4..8) -> MUST NOT hoist!
        let d_wc0 = mk(&heap, &p1, &w_cnt_hit, Option::None, Option::None, false, false, None);
        let d_wc1 = mk(&heap, &p2, &w_disjoint, Some((&arg_buf, arg128)), Some((&cnt_buf, cnt4, 0)), false, false, Title);
        let active_cnt = [(&d_wc0, None), (&d_wc1, Title)];
        let h_cnt = hoist_independent_compute_gates(&active_cnt, &mut slots);
        assert_eq!(h_cnt, 0, "overlapping count buffer must never hoist");
        assert_eq!(slots, vec![u32::MAX, u32::MAX]);

        // (b3) Read-only bindless SRVs (`unbounded_buffers = true`, `all_writes = false`,
        //      `!unbounded_buffer_writes()`) cannot write any buffer -> MUST NOT block hoisting!
        let d_ub0 = mk(&heap, &p1, &w_disjoint, Option::None, Option::None, true, false, None);
        let d_ub1 = mk(&heap, &p2, &w_disjoint, Some((&arg_buf, arg128)), Option::None, false, false, Title);
        let active_ub = [(&d_ub0, None), (&d_ub1, Title)];
        assert_eq!(
            hoist_independent_compute_gates(&active_ub, &mut slots),
            1,
            "read-only unbounded_buffers must NOT poison prior_unknown or block hoisting"
        );
        assert_eq!(slots, vec![u32::MAX, 0]);

        // (b4) Fail-closed on `all_writes = true` / `unbounded_buffer_writes()` and `whole_buffer`
        //      (`pool_pairs` + `root_heap_views=None`).
        let d_aw0 = mk(&heap, &p1, &w_disjoint, Option::None, Option::None, false, true, None);
        let active_aw = [(&d_aw0, None), (&d_ub1, Title)];
        assert_eq!(
            hoist_independent_compute_gates(&active_aw, &mut slots),
            0,
            "all_writes / unbounded_buffer_writes must set prior_unknown and stop all subsequent hoisting"
        );
        let d_pp0 = mk(&heap, &p1, &w_pool_pair, Option::None, Option::None, false, false, None);
        let active_pp = [(&d_pp0, None), (&d_ub1, Title)];
        assert_eq!(
            hoist_independent_compute_gates(&active_pp, &mut slots),
            0,
            "whole-buffer pool_pairs without exact roots must fail closed"
        );
    }

    #[test]
    fn hoist_independent_compute_gates_allows_readonly_unbounded_buffers_and_blocks_writable_bindless() {
        use crate::backend::{
            BarrierBefore, HEAP_WRITE_BUFFERS, HEAP_WRITE_TEXTURES, HeapAccess, HeapRange, Heaps,
            RootArgs,
        };
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (w_buf, w_base) = metal.host_buffer(4096).unwrap();
        let (arg_buf, arg_base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &w_buf, w_base, 256);

        let w_disjoint = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let arg0 = arg_base.cast_const();
        // SAFETY: offset 64 stays strictly within the 4096-byte shared buffer.
        let arg64 = unsafe { arg_base.add(64).cast_const() };

        fn mk<'a>(
            heap: &'a super::Heap,
            pipe: &'a crate::metal::Pipeline,
            access: HeapAccess<'a>,
            indirect: Option<(&'a crate::metal::Buffer, *const u8)>,
            barrier: BarrierBefore,
        ) -> Dispatch<'a, Metal> {
            Dispatch {
                pipeline: pipe,
                root: RootArgs::default(),
                resources: Vec::new(),
                heaps: Heaps {
                    resource: Some(heap),
                    sampler: Option::None,
                },
                heap_access: access,
                root_heap_views: Option::None,
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                indirect,
                count: Option::None,
                barrier_before: barrier,
            }
        }

        let readonly_bindless = HeapAccess {
            all_stages: 0xff,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &w_disjoint,
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: true,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        };
        assert!(!readonly_bindless.unbounded_buffer_writes());

        let clean_access = HeapAccess {
            all_stages: 0,
            unbounded_buffers: false,
            ..readonly_bindless
        };

        let mut slots = Vec::new();
        let d_ro = mk(&heap, &p1, readonly_bindless, Option::None, BarrierBefore::None);
        let d_ind0 = mk(&heap, &p2, clean_access, Some((&arg_buf, arg0)), BarrierBefore::Title);
        let d_ind1 = mk(&heap, &p1, clean_access, Some((&arg_buf, arg64)), BarrierBefore::Title);
        let active_ro = [
            (&d_ro, BarrierBefore::None),
            (&d_ind0, BarrierBefore::Title),
            (&d_ind1, BarrierBefore::Title),
        ];
        assert_eq!(
            hoist_independent_compute_gates(&active_ro, &mut slots),
            2,
            "read-only bindless dispatch must allow hoisting subsequent independent indirect dispatches"
        );
        assert_eq!(slots, vec![u32::MAX, 0, 1]);

        // Writable bindless buffer UAV (`unbounded_buffer_writes() == true`) MUST still fail closed.
        let writable_buf_bindless = HeapAccess {
            all_writes: true,
            heap_write_mask: HEAP_WRITE_BUFFERS,
            ..readonly_bindless
        };
        assert!(writable_buf_bindless.unbounded_buffer_writes());
        let d_wb = mk(&heap, &p1, writable_buf_bindless, Option::None, BarrierBefore::None);
        let active_wb = [(&d_wb, BarrierBefore::None), (&d_ind0, BarrierBefore::Title)];
        assert_eq!(
            hoist_independent_compute_gates(&active_wb, &mut slots),
            0,
            "unbounded_buffer_writes() must fail closed and block hoisting"
        );
        assert_eq!(slots, vec![u32::MAX, u32::MAX]);

        // Any `all_writes == true` (even texture-masked, e.g. buffer-backed texture UAV) MUST fail closed.
        let writable_any_bindless = HeapAccess {
            all_writes: true,
            heap_write_mask: HEAP_WRITE_TEXTURES,
            ..readonly_bindless
        };
        assert!(!writable_any_bindless.unbounded_buffer_writes());
        let d_wa = mk(&heap, &p1, writable_any_bindless, Option::None, BarrierBefore::None);
        let active_wa = [(&d_wa, BarrierBefore::None), (&d_ind0, BarrierBefore::Title)];
        assert_eq!(
            hoist_independent_compute_gates(&active_wa, &mut slots),
            0,
            "all_writes == true must still fail closed and block hoisting"
        );
        assert_eq!(slots, vec![u32::MAX, u32::MAX]);

        // GPU-translated descriptors (`guest_descriptors == true`) with any write range MUST fail
        // closed because CPU-side heap words may read [0, 0, 0] before the GPU translate kernel runs.
        let guest_desc_write = HeapAccess {
            guest_descriptors: true,
            ..clean_access
        };
        let d_gd = mk(&heap, &p1, guest_desc_write, Option::None, BarrierBefore::None);
        let active_gd = [(&d_gd, BarrierBefore::None), (&d_ind0, BarrierBefore::Title)];
        assert_eq!(
            hoist_independent_compute_gates(&active_gd, &mut slots),
            0,
            "guest_descriptors == true with writes must fail closed and block hoisting"
        );
        assert_eq!(slots, vec![u32::MAX, u32::MAX]);
    }

    #[test]
    fn hoist_independent_compute_gates_stops_at_midpass_aliasing_and_buffer_backed_texture_uav() {
        use crate::backend::{BarrierBefore, HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();

        let (arg_buf, arg_base) = metal.host_buffer(4096).unwrap();
        let mut backing = vec![0u8; 65536];
        let backing_buf = metal
            .wrap_title_memory(backing.as_mut_ptr(), backing.len())
            .unwrap();
        let standalone_tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        let aliased_tex = metal
            .create_texture_over_memory(
                &backing_buf,
                backing.as_ptr(),
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();

        // Slot 0: standalone non-buffer texture UAV (`gpu == 0, texture != 0, is_non_buffer_texture == true`).
        metal.write_texture(&heap, 0, &standalone_tex, 0.0);
        // Slot 1: buffer-backed 2D texture UAV (`gpu == 0, texture != 0, is_non_buffer_texture == false`).
        metal.write_texture(&heap, 1, &aliased_tex, 0.0);

        let w_standalone = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let w_aliased = [HeapRange {
            start: 1,
            end: 2,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];

        fn mk<'a>(
            heap: &'a super::Heap,
            pipe: &'a crate::metal::Pipeline,
            ranges: &'a [HeapRange],
            indirect: Option<(&'a crate::metal::Buffer, *const u8)>,
            barrier: BarrierBefore,
        ) -> Dispatch<'a, Metal> {
            Dispatch {
                pipeline: pipe,
                root: RootArgs::default(),
                resources: Vec::new(),
                heaps: Heaps {
                    resource: Some(heap),
                    sampler: Option::None,
                },
                heap_access: HeapAccess {
                    all_stages: 0,
                    all_writes: false,
                    heap_write_mask: 0,
                    ranges,
                    ranges_complete: true,
                    guest_descriptors: false,
                    buffer_only: false,
                    writes_textures: true,
                    reads_typed_buffers: false,
                    unbounded_typed_buffers: false,
                    unbounded_buffers: false,
                    unbounded_textures: false,
                    va_aliases: false,
                    untracked_resources: false,
                    untracked_writes: false,
                    root_cbv_reads: &[],
                },
                root_heap_views: Option::None,
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                indirect,
                count: Option::None,
                barrier_before: barrier,
            }
        }

        let arg0 = arg_base.cast_const();
        // SAFETY: offset 64 stays strictly within the 4096-byte shared buffer.
        let arg64 = unsafe { arg_base.add(64).cast_const() };
        // SAFETY: offset 128 stays strictly within the 4096-byte shared buffer.
        let arg128 = unsafe { arg_base.add(128).cast_const() };

        // (a) Mid-pass `BarrierBefore::Aliasing` at `i > 0` MUST stop hoisting at & after it,
        //     while `i == 0` (before aliasing, or even with `BarrierBefore::Aliasing` at i == 0) still hoists.
        let d0 = mk(&heap, &p1, &[], Some((&arg_buf, arg0)), BarrierBefore::Aliasing);
        let d1 = mk(&heap, &p2, &[], Some((&arg_buf, arg64)), BarrierBefore::Aliasing);
        let d2 = mk(&heap, &p1, &[], Some((&arg_buf, arg128)), BarrierBefore::Title);
        let mut slots = Vec::new();
        let active_alias = [
            (&d0, BarrierBefore::Aliasing),
            (&d1, BarrierBefore::Aliasing),
            (&d2, BarrierBefore::Title),
        ];
        assert_eq!(
            hoist_independent_compute_gates(&active_alias, &mut slots),
            1,
            "mid-pass BarrierBefore::Aliasing must prevent hoisting dispatches at or after it"
        );
        assert_eq!(slots, vec![0, u32::MAX, u32::MAX]);

        // (b) Buffer-backed 2D texture UAV write MUST fail closed in `collect_write_intervals_exact`
        //     and stop hoisting subsequent indirect dispatches.
        let d_write_aliased = mk(&heap, &p1, &w_aliased, Option::None, BarrierBefore::None);
        let d_ind = mk(&heap, &p2, &[], Some((&arg_buf, arg64)), BarrierBefore::Title);
        let mut intervals = IntervalSet::default();
        assert!(
            !collect_write_intervals_exact(&d_write_aliased, &mut intervals),
            "buffer-backed 2D texture UAV write must fail closed (return false)"
        );
        let active_tex_alias = [
            (&d_write_aliased, BarrierBefore::None),
            (&d_ind, BarrierBefore::Title),
        ];
        assert_eq!(
            hoist_independent_compute_gates(&active_tex_alias, &mut slots),
            0,
            "buffer-backed 2D texture UAV write must stop hoisting subsequent indirect dispatches"
        );
        assert_eq!(slots, vec![u32::MAX, u32::MAX]);

        // Positive control: standalone non-buffer texture UAV write does not alias buffer args,
        // so `collect_write_intervals_exact` succeeds and the following indirect dispatch hoists.
        let d_write_standalone = mk(&heap, &p1, &w_standalone, Option::None, BarrierBefore::None);
        let mut intervals_ok = IntervalSet::default();
        assert!(
            collect_write_intervals_exact(&d_write_standalone, &mut intervals_ok),
            "standalone non-buffer texture UAV write must not poison buffer write intervals"
        );
        let active_tex_ok = [
            (&d_write_standalone, BarrierBefore::None),
            (&d_ind, BarrierBefore::Title),
        ];
        assert_eq!(
            hoist_independent_compute_gates(&active_tex_ok, &mut slots),
            1,
            "standalone non-buffer texture UAV write must still allow hoisting subsequent indirect dispatch"
        );
        assert_eq!(slots, vec![u32::MAX, 0]);
    }

    #[test]
    fn plan_title_waves_targeted_title_buffers_elides_under_raw_bindless_and_fails_closed() {
        use BarrierBefore::{None as NoBar, Required, Title, TitleBuffers};

        let run = |waves: &[(BarrierBefore, &[(u64, u64, bool)], u16, Option<&[(u64, u64)]>)]| {
            let mut active: Vec<(usize, BarrierBefore)> = waves
                .iter()
                .enumerate()
                .map(|(i, &(b, _, _, _))| (i, b))
                .collect();
            let skipped = plan_title_waves(
                DependencyMode::Elide,
                &mut active,
                |w, idx| {
                    for &(s, e, writes) in waves[idx].1 {
                        w.push_span(span(s, e, writes), false);
                    }
                    w.unknown |= waves[idx].2;
                },
                |idx, check| check(waves[idx].3),
            );
            let out: Vec<BarrierBefore> = active.into_iter().map(|(_, b)| b).collect();
            (skipped, out)
        };

        let target_t: &[(u64, u64)] = &[(0x8000, 0x9000)];

        // 1. Disjoint targeted TitleBuffers MUST elide even when BOTH waves set RAW_BINDLESS
        //    (prior.can_join(&next) is false due to RAW_BINDLESS + buffer writes, but target T is
        //    disjoint from both prior unflushed writes and next writes).
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 1, "disjoint targeted TitleBuffers must elide under RAW_BINDLESS");
        assert_eq!(out, vec![NoBar, NoBar]);

        // 2a. Fail closed when prior unflushed buffer writes overlap target T.
        let (sk, out) = run(&[
            (NoBar, &[(0x8000, 0x8100, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 0, "prior unflushed write overlapping T must keep TitleBuffers");
        assert_eq!(out, vec![NoBar, TitleBuffers]);

        // 2a-chain. Unflushed writes from Wave 0 survive an elided Wave 1 barrier and block Wave 2
        //           when Wave 2 targets Wave 0's written range T!
        let target_u: &[(u64, u64)] = &[(0xA000, 0xB000)];
        let (sk, out) = run(&[
            (NoBar, &[(0x8000, 0x8100, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Some(target_u)),
            (TitleBuffers, &[(0x5000, 0x6000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 1, "Wave 1 elides on disjoint U, Wave 2 must fail closed on Wave 0's unflushed T");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // Positive control for reset: a KEPT barrier at Wave 1 flushes Wave 0's write to T, so
        // Wave 2's targeted TitleBuffers on T elides when Wave 1 only wrote disjoint 0x3000..0x4000.
        let (sk, out) = run(&[
            (NoBar, &[(0x8000, 0x8100, true)], RAW_BINDLESS, Option::None),
            (Required, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x5000, 0x6000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 1, "kept barrier at Wave 1 flushes T so Wave 2 targeting T can elide");
        assert_eq!(out, vec![NoBar, Required, NoBar]);

        // 2b. Fail closed when next wave's buffer writes overlap target T (WAR / WAW).
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x8800, 0x9000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 0, "next wave write overlapping T must keep TitleBuffers");
        assert_eq!(out, vec![NoBar, TitleBuffers]);

        // 2c. Fail closed when HARD_UNKNOWN (ALL_WRITES / WHOLE_BUFFER / HEAP_UNKNOWN) is set on either wave.
        for hard in [ALL_WRITES, WHOLE_BUFFER, HEAP_UNKNOWN] {
            let (sk_p, out_p) = run(&[
                (NoBar, &[(0x1000, 0x2000, true)], hard, Option::None),
                (TitleBuffers, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Some(target_t)),
            ]);
            assert_eq!(sk_p, 0, "prior hard unknown {hard:#x} must fail closed");
            assert_eq!(out_p, vec![NoBar, TitleBuffers]);

            let (sk_n, out_n) = run(&[
                (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
                (TitleBuffers, &[(0x3000, 0x4000, true)], hard, Some(target_t)),
            ]);
            assert_eq!(sk_n, 0, "next hard unknown {hard:#x} must fail closed");
            assert_eq!(out_n, vec![NoBar, TitleBuffers]);
        }

        // 2d. Fail closed when targets is None, empty, or degenerate; and never elide Title (full) via targets.
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Option::None),
        ]);
        assert_eq!(sk, 0, "targets=None must fail closed");
        assert_eq!(out, vec![NoBar, TitleBuffers]);

        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Some(&[])),
        ]);
        assert_eq!(sk, 0, "empty targets slice must fail closed");
        assert_eq!(out, vec![NoBar, TitleBuffers]);

        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
            (Title, &[(0x3000, 0x4000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 0, "full Title barrier must not use TitleBuffers targeted bypass");
        assert_eq!(out, vec![NoBar, Title]);

        // 2e. Fail closed when prior and next have a direct buffer conflict outside target T.
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x1000, 0x2000, false)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 0, "direct interval RAW conflict outside T must fail closed");
        assert_eq!(out, vec![NoBar, TitleBuffers]);
    }

    #[test]
    fn plan_title_waves_title_buffers_bypass_keeps_barrier_on_texture_conflict() {
        use BarrierBefore::{None as NoBar, Title, TitleBuffers};

        struct WaveSpec<'a> {
            barrier: BarrierBefore,
            bufs: &'a [(u64, u64, bool)],
            unknown: u16,
            tex_writes: &'a [usize],
            tex_reads: &'a [usize],
            targets: Option<&'a [(u64, u64)]>,
        }

        let run = |waves: &[WaveSpec<'_>]| {
            let mut active: Vec<(usize, BarrierBefore)> = waves
                .iter()
                .enumerate()
                .map(|(i, w)| (i, w.barrier))
                .collect();
            let skipped = plan_title_waves(
                DependencyMode::Elide,
                &mut active,
                |w, idx| {
                    for &(s, e, writes) in waves[idx].bufs {
                        w.push_span(span(s, e, writes), false);
                    }
                    w.unknown |= waves[idx].unknown;
                    w.tex_writes.extend_from_slice(waves[idx].tex_writes);
                    w.tex_reads.extend_from_slice(waves[idx].tex_reads);
                },
                |idx, check| check(waves[idx].targets),
            );
            let out: Vec<BarrierBefore> = active.into_iter().map(|(_, b)| b).collect();
            (skipped, out)
        };

        const T_TEX: usize = 0xCAFE_0001;
        let b_other: &[(u64, u64)] = &[(0x8000, 0x9000)];
        let b_other_2: &[(u64, u64)] = &[(0xA000, 0xB000)];

        // 1. W0(writes T_tex) -> [Title] -> W1(writes B1, elided) -> [TitleBuffers(B_other)] -> W2(reads T_tex):
        //    W1's Title barrier elides, carrying W0's unflushed T_tex write into `prior`; W2 MUST keep its barrier!
        let (sk, out) = run(&[
            WaveSpec {
                barrier: NoBar,
                bufs: &[],
                unknown: 0,
                tex_writes: &[T_TEX],
                tex_reads: &[],
                targets: Option::None,
            },
            WaveSpec {
                barrier: Title,
                bufs: &[(0x1000, 0x2000, true)],
                unknown: 0,
                tex_writes: &[],
                tex_reads: &[],
                targets: Option::None,
            },
            WaveSpec {
                barrier: TitleBuffers,
                bufs: &[],
                unknown: 0,
                tex_writes: &[],
                tex_reads: &[T_TEX],
                targets: Some(b_other),
            },
        ]);
        assert_eq!(sk, 1, "W1 elides, W2 must keep barrier for unflushed T_tex RAW");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // 2. Direct TitleBuffers bypass with no prior elided wildcard: W0(writes T_tex) ->
        //    [TitleBuffers(B_other1)] -> W1(writes B1, elided) -> [TitleBuffers(B_other2)] -> W2(reads T_tex)
        //    MUST keep W2's barrier solely via `!prior.has_texture_conflict(&next)`.
        let (sk, out) = run(&[
            WaveSpec {
                barrier: NoBar,
                bufs: &[],
                unknown: 0,
                tex_writes: &[T_TEX],
                tex_reads: &[],
                targets: Option::None,
            },
            WaveSpec {
                barrier: TitleBuffers,
                bufs: &[(0x1000, 0x2000, true)],
                unknown: 0,
                tex_writes: &[],
                tex_reads: &[],
                targets: Some(b_other),
            },
            WaveSpec {
                barrier: TitleBuffers,
                bufs: &[],
                unknown: 0,
                tex_writes: &[],
                tex_reads: &[T_TEX],
                targets: Some(b_other_2),
            },
        ]);
        assert_eq!(sk, 1, "TitleBuffers bypass must never elide across a texture RAW conflict");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // 3. Direct 2-wave texture RAW under TitleBuffers(B_other) must keep barrier.
        let (sk, out) = run(&[
            WaveSpec {
                barrier: NoBar,
                bufs: &[],
                unknown: RAW_BINDLESS,
                tex_writes: &[T_TEX],
                tex_reads: &[],
                targets: Option::None,
            },
            WaveSpec {
                barrier: TitleBuffers,
                bufs: &[],
                unknown: RAW_BINDLESS,
                tex_writes: &[],
                tex_reads: &[T_TEX],
                targets: Some(b_other),
            },
        ]);
        assert_eq!(sk, 0, "2-wave texture RAW must fail closed on TitleBuffers bypass");
        assert_eq!(out, vec![NoBar, TitleBuffers]);
    }

    #[test]
    fn plan_title_waves_deferred_elided_barriers_block_raw_and_war_bypass() {
        use BarrierBefore::{None as NoBar, Required, Title, TitleBuffers};

        let run = |waves: &[(BarrierBefore, &[(u64, u64, bool)], u16, Option<&[(u64, u64)]>)]| {
            let mut active: Vec<(usize, BarrierBefore)> = waves
                .iter()
                .enumerate()
                .map(|(i, &(b, _, _, _))| (i, b))
                .collect();
            let skipped = plan_title_waves(
                DependencyMode::Elide,
                &mut active,
                |w, idx| {
                    for &(s, e, writes) in waves[idx].1 {
                        w.push_span(span(s, e, writes), false);
                    }
                    w.unknown |= waves[idx].2;
                },
                |idx, check| check(waves[idx].3),
            );
            let out: Vec<BarrierBefore> = active.into_iter().map(|(_, b)| b).collect();
            (skipped, out)
        };

        let target_x: &[(u64, u64)] = &[(0x1000, 0x2000)];
        let target_z: &[(u64, u64)] = &[(0x9000, 0xA000)];

        // 1. Deferred RAW: W0(writes X) -> [TitleBuffers(X)] -> W1(writes Y, elided) ->
        //    [TitleBuffers(Z)] -> W2(RAW_BINDLESS). W1 elides via can_join, deferring target X;
        //    W2 MUST keep its barrier because prior_elided_targets(X) overlaps prior writes(X)!
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], 0, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], 0, Some(target_x)),
            (TitleBuffers, &[], RAW_BINDLESS, Some(target_z)),
        ]);
        assert_eq!(sk, 1, "W1 elides, W2 must keep barrier for deferred target X RAW");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // 2. Deferred WAR: W0(RAW_BINDLESS) -> [TitleBuffers(X)] -> W1(reads, elided) ->
        //    [TitleBuffers(Z)] -> W2(writes X). W1 elides via can_join, deferring target X;
        //    W2 MUST keep its barrier because prior_elided_targets(X) overlaps next writes(X)!
        let (sk, out) = run(&[
            (NoBar, &[], RAW_BINDLESS, Option::None),
            (TitleBuffers, &[(0x5000, 0x6000, false)], 0, Some(target_x)),
            (TitleBuffers, &[(0x1000, 0x2000, true)], 0, Some(target_z)),
        ]);
        assert_eq!(sk, 1, "W1 elides, W2 must keep barrier for deferred target X WAR");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // 3. Deferred wildcard: W0(writes X) -> [Title] -> W1(writes Y, elided) ->
        //    [TitleBuffers(Z)] -> W2(RAW_BINDLESS). W1 elided a wildcard barrier, so W2 cannot
        //    use the TitleBuffers bypass and MUST keep its barrier!
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], 0, Option::None),
            (Title, &[(0x3000, 0x4000, true)], 0, Option::None),
            (TitleBuffers, &[], RAW_BINDLESS, Some(target_z)),
        ]);
        assert_eq!(sk, 1, "W1 elides wildcard Title, W2 must keep TitleBuffers");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // 4. Positive control: a KEPT barrier resets deferred elided state so a later disjoint
        //    TitleBuffers(Z) can still elide under RAW_BINDLESS.
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], 0, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], 0, Some(target_x)),
            (Required, &[(0x5000, 0x6000, true)], 0, Option::None),
            (TitleBuffers, &[], RAW_BINDLESS, Some(target_z)),
        ]);
        assert_eq!(sk, 2, "kept Required barrier resets deferred target X so W3 elides on Z");
        assert_eq!(out, vec![NoBar, NoBar, Required, NoBar]);
    }

    #[test]
    fn mtl4_barrier_needs_resource_alias_distinguishes_standalone_from_heap_and_buffer_backed() {
        use objc2_metal::{
            MTLDevice, MTLHeap, MTLHeapDescriptor, MTLPixelFormat, MTLResourceOptions,
            MTLStorageMode, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
        };

        let Some(dev) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let to_res_tex = |t: &Retained<ProtocolObject<dyn MTLTexture>>| -> Res {
            ProtocolObject::from_ref(&**t).retain()
        };
        let to_res_buf = |b: &Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>| -> Res {
            ProtocolObject::from_ref(&**b).retain()
        };

        // 1. Standalone MTLTexture & child view -> NO ResourceAlias needed.
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        unsafe {
            td.setWidth(16);
            td.setHeight(16);
        }
        td.setStorageMode(MTLStorageMode::Private);
        td.setUsage(
            MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::PixelFormatView,
        );
        let standalone_tex = dev.newTextureWithDescriptor(&td).expect("standalone tex");
        let same_fmt_view = standalone_tex
            .newTextureViewWithPixelFormat(MTLPixelFormat::RGBA8Unorm)
            .expect("same-format child view");
        let reinterp_view = standalone_tex
            .newTextureViewWithPixelFormat(MTLPixelFormat::RGBA8Unorm_sRGB)
            .expect("reinterpreted child view");
        assert!(
            !mtl4_barrier_needs_resource_alias(
                PlannedScope::Textures,
                Some(&[to_res_tex(&standalone_tex), to_res_tex(&same_fmt_view)]),
                false,
            ),
            "standalone MTLTexture and same-format child view must use Device-only without ResourceAlias"
        );
        assert!(
            !mtl4_barrier_needs_resource_alias(
                PlannedScope::Textures,
                Some(&[to_res_tex(&standalone_tex), to_res_tex(&reinterp_view)]),
                false,
            ),
            "standalone MTLTexture format view shares one allocation (Device-only suffices without MTLHeap ResourceAlias)"
        );

        // 2. Standalone buffer-backed TypeTextureBuffer uses Device-only; MTLHeap-backed TypeTextureBuffer requires ResourceAlias!
        let buf = dev
            .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
            .expect("standalone buf");
        let tbd = MTLTextureDescriptor::new();
        tbd.setTextureType(MTLTextureType::TypeTextureBuffer);
        tbd.setPixelFormat(MTLPixelFormat::RGBA32Float);
        unsafe {
            tbd.setWidth(256);
        }
        tbd.setStorageMode(MTLStorageMode::Shared);
        tbd.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let tbuf = buf
            .newTextureWithDescriptor_offset_bytesPerRow(&tbd, 0, 4096)
            .expect("TypeTextureBuffer");
        assert!(
            !mtl4_barrier_needs_resource_alias(
                PlannedScope::Textures,
                Some(&[to_res_tex(&standalone_tex), to_res_tex(&tbuf)]),
                false,
            ),
            "standalone MTLBuffer TypeTextureBuffer uses Device-only without MTLHeap ResourceAlias"
        );

        // 3. Standalone MTLBuffer -> NO ResourceAlias; MTLHeap-placed buffer/texture -> MUST require ResourceAlias!
        assert!(
            !mtl4_barrier_needs_resource_alias(
                PlannedScope::Buffers,
                Some(&[to_res_buf(&buf)]),
                false,
            ),
            "standalone MTLBuffer must not require ResourceAlias"
        );
        let hd = MTLHeapDescriptor::new();
        hd.setSize(1 << 20);
        hd.setStorageMode(MTLStorageMode::Private);
        let heap = dev.newHeapWithDescriptor(&hd).expect("heap");
        let heap_tex = heap.newTextureWithDescriptor(&td).expect("heap tex");
        let heap_buf = heap
            .newBufferWithLength_options(4096, MTLResourceOptions::StorageModePrivate)
            .expect("heap buf");
        assert!(
            mtl4_barrier_needs_resource_alias(
                PlannedScope::Textures,
                Some(&[to_res_tex(&heap_tex)]),
                false,
            ),
            "MTLHeap-placed texture must require ResourceAlias"
        );
        assert!(
            mtl4_barrier_needs_resource_alias(
                PlannedScope::Buffers,
                Some(&[to_res_buf(&heap_buf)]),
                false,
            ),
            "MTLHeap-placed buffer must require ResourceAlias"
        );

        // 4. va_aliases or unresolved Full/Textures scopes -> fail closed to ResourceAlias.
        assert!(mtl4_barrier_needs_resource_alias(PlannedScope::Buffers, Option::None, true));
        assert!(mtl4_barrier_needs_resource_alias(PlannedScope::Full, Option::None, false));
        assert!(mtl4_barrier_needs_resource_alias(PlannedScope::Textures, Option::None, false));
        assert!(!mtl4_barrier_needs_resource_alias(PlannedScope::Buffers, Option::None, false));
        assert!(!mtl4_barrier_needs_resource_alias(PlannedScope::None, Option::None, false));
    }

    #[test]
    fn per_tex_track_and_tex_res_keep_full_barrier_on_range_writes_tex() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::guest_descriptor::{GuestCompactEntry, buffer_dword3, buffer_words};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        metal.write_texture(&heap, 0, &tex, 0.0);
        let (empty_table, _) = metal.host_buffer(4096 * 4).unwrap();
        let entries = [GuestCompactEntry {
            index: 5,
            v: buffer_words(0x1000_0000, 0, 64, buffer_dword3(true)),
        }];
        heap.guest
            .stage_entries_compact(&entries, 2, &empty_table.buf, 8, 16);

        let unresolved_write = [HeapRange {
            start: 5,
            end: 6,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let image_read = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe, ranges, barrier_before| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before,
        };

        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Option::None));
                FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(false)));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let dispatches = [
            mk(&p1, &unresolved_write, BarrierBefore::None),
            mk(&p2, &image_read, BarrierBefore::Title),
        ];
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);
        let (planned, _) = plan_with_mode(
            &metal,
            &dispatches,
            true,
            true,
            DependencyMode::Off,
            |_| false,
            &resolve,
        );
        assert!(
            !planned.buffer_only_synthetic[1],
            "range_writes_tex with PER_TEX_TRACK+TEX_RESOURCE_BARRIERS must not narrow to Buffers"
        );
        assert_eq!(
            planned.planned_scope[1],
            PlannedScope::Full,
            "range_writes_tex must keep PlannedScope::Full"
        );
        assert!(
            planned.resource_barriers[1].is_none(),
            "unresolved range_writes_tex must keep resource_barriers=None so Metal 4 emits ResourceAlias"
        );
    }

    #[test]
    fn collect_write_intervals_fails_closed_on_guest_descriptors_and_va_aliases() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (p, _) = make_test_pipelines(&metal);
        let w_range = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let base_access = HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &w_range,
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        };
        let mk = |access| Dispatch {
            pipeline: &p,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: access,
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: BarrierBefore::None,
        };
        // (a) guest_descriptors write fails closed in strict gate-hoist collector and dispatch write spans.
        let d_guest = mk(HeapAccess {
            guest_descriptors: true,
            ..base_access
        });
        let mut iv = IntervalSet::default();
        assert!(
            !collect_write_intervals_exact(&d_guest, &mut iv),
            "guest_descriptors with write range must fail closed in collect_write_intervals_exact"
        );
        let mut spans = Vec::new();
        assert!(
            !collect_dispatch_write_spans(&d_guest, &mut spans),
            "guest_descriptors with write range must fail closed in collect_dispatch_write_spans"
        );
        // (b) va_aliases fails closed in collect_write_intervals_exact (gate hoisting), while
        // collect_write_intervals compares resolved Metal GPU addresses directly.
        let d_va = mk(HeapAccess {
            va_aliases: true,
            ..base_access
        });
        assert!(
            !collect_write_intervals_exact(&d_va, &mut iv),
            "va_aliases must fail closed in collect_write_intervals_exact"
        );
        // (c) gpu != 0 with size == 0 (whole-buffer write) must fail closed.
        let d_zero_size = mk(base_access);
        unsafe {
            heap.contents_ptr().write([0x1_0000_0000, 0, 0]);
        }
        assert!(
            !collect_write_intervals(&d_zero_size, &mut iv),
            "gpu != 0 with size == 0 must fail closed in collect_write_intervals"
        );
    }

    #[test]
    fn resolved_non_shader_tex_write_pool_pairs_required_and_bounded_overflow_narrow_soundly() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, ViewDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Option::None));
                FORCE_PER_TEX_TRACK.with(|c| c.set(Option::None));
                FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        FORCE_TRUST_NO_TEX_WRITES.with(|c| c.set(Some(false)));
        FORCE_PER_TEX_TRACK.with(|c| c.set(Some(true)));
        FORCE_TEX_RESOURCE_BARRIERS.with(|c| c.set(Some(true)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let (pool, base) = metal.host_buffer(8192).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        let v1_child = metal
            .create_texture_view(
                &tex1,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Option::None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let v1_ptr = Retained::as_ptr(&v1_child.tex) as *const _ as usize;
        let t1_ptr = Retained::as_ptr(&tex1.tex) as *const _ as usize;

        // Slots: 0 = raw buf [0..64), 1 = tex1 root, 2 = tex2 root, 3 = v1_child,
        //        4 = disjoint typed buf [1024..2048), 5 = overlapping typed buf [0..64).
        metal.write_buffer(&heap, 0, &pool, base, 64);
        metal.write_texture(&heap, 1, &tex1, 0.0);
        metal.write_texture(&heap, 2, &tex2, 0.0);
        metal.write_texture(&heap, 3, &v1_child, 0.0);
        assert!(metal.write_typed_buffer(
            &heap,
            4,
            &pool,
            // SAFETY: `base` owns 8192 bytes; 1024 + 1024 <= 8192.
            unsafe { base.add(1024) },
            1024,
            Format::R32Uint,
            false,
        ));
        assert!(metal.write_typed_buffer(&heap, 5, &pool, base, 64, Format::R32Uint, false));
        let resolve = pool_resolver(&[&pool]);

        let mk = |pipe, ranges, roots, buffer_only, writes_tex, reads_typed, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: writes_tex,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: roots,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. pool_pairs whole-pool write range containing unrelated tex1 (slot 1), narrowed via
        //    root_heap_views=[(0, true)] (raw buffer only): must NOT poison owed_tex_write or Full!
        let pp_w = [HeapRange { start: 0, end: 2, writes: true, fragment: false, pool_pairs: true }];
        let r_b0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let pp_chain = [
            mk(&p1, &pp_w, Some(vec![(0, true)]), false, false, false, BarrierBefore::None),
            mk(&p2, &r_b0, Some(vec![(0, false)]), false, false, false, BarrierBefore::Title),
        ];
        let (p_pp, _) = plan_with_mode(&metal, &pp_chain, true, true, DependencyMode::Off, |_| false, &resolve);
        assert_eq!(p_pp.planned_scope[1], PlannedScope::Buffers);
        assert!(
            !mtl4_barrier_needs_resource_alias(p_pp.planned_scope[1], p_pp.resource_barriers[1].as_deref(), false),
            "pool_pairs write with raw-only root_heap_views must stay Device-only Buffers"
        );

        // 2. Resolved non-shader texture write (`writes_textures=false`, bounded write range [0..2)
        //    touching known standalone tex1): disjoint tex2 reader narrows to Buffers while keeping
        //    tex1 owed, and tex1 consumer resolves to exact resource barrier (Device-only, NOT Full)!
        let w_b0_t1 = [HeapRange { start: 0, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let r_t2 = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let r_t1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let resolved_chain = [
            mk(&p1, &w_b0_t1, Option::None, false, false, false, BarrierBefore::None),
            mk(&p2, &r_t2, Option::None, false, false, false, BarrierBefore::Title),
            mk(&p1, &r_t1, Option::None, false, false, false, BarrierBefore::Title),
        ];
        let (p_res, _) = plan_with_mode(&metal, &resolved_chain, true, true, DependencyMode::Off, |_| false, &resolve);
        assert_eq!(p_res.planned_scope[1], PlannedScope::Buffers);
        let res2 = p_res.resource_barriers[2]
            .as_ref()
            .expect("resolved non-shader tex write must produce exact resource barrier on consumer");
        assert!(res2.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == t1_ptr));
        assert!(
            !mtl4_barrier_needs_resource_alias(p_res.planned_scope[2], Some(res2), false),
            "resolved standalone non-shader tex write must use Metal 4 Device-only"
        );

        // 3. BarrierBefore::Required between non-tex-writing waves narrows to Buffers and defers
        //    owed texture writes across a buffer-only Required wave.
        let w_t1 = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let w_b0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let req_chain = [
            mk(&p1, &w_t1, Option::None, false, true, false, BarrierBefore::None),
            mk(&p2, &w_b0, Option::None, true, false, false, BarrierBefore::Required),
            mk(&p1, &r_b0, Option::None, true, false, false, BarrierBefore::Required),
        ];
        let (p_req, _) = plan_with_mode(&metal, &req_chain, true, true, DependencyMode::Off, |_| false, &resolve);
        assert_eq!(p_req.planned_scope[1], PlannedScope::Buffers);
        assert_eq!(p_req.planned_scope[2], PlannedScope::Buffers);

        // 4. Safe-typed PER_TEX_TRACK: Wave 0 writes standalone tex1 + raw buf [0..64).
        //    Wave 1 reading disjoint tex2 + disjoint typed buf [1024..2048) narrows to Buffers;
        //    negative control reading overlapping typed buf [0..64) MUST NOT narrow to Buffers.
        let r_t2_disjoint_tb = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false },
        ];
        let r_t2_overlap_tb = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 5, end: 6, writes: false, fragment: false, pool_pairs: false },
        ];
        let safe_typed_chain = [
            mk(&p1, &w_b0_t1, Option::None, false, true, false, BarrierBefore::None),
            mk(&p2, &r_t2_disjoint_tb, Option::None, false, false, true, BarrierBefore::Title),
        ];
        let (p_st, _) = plan_with_mode(&metal, &safe_typed_chain, true, true, DependencyMode::Off, |_| false, &resolve);
        assert_eq!(p_st.planned_scope[1], PlannedScope::Buffers);

        let unsafe_typed_chain = [
            mk(&p1, &w_b0_t1, Option::None, false, true, false, BarrierBefore::None),
            mk(&p2, &r_t2_overlap_tb, Option::None, false, false, true, BarrierBefore::Title),
        ];
        let (p_ut, _) = plan_with_mode(&metal, &unsafe_typed_chain, true, true, DependencyMode::Off, |_| false, &resolve);
        assert_ne!(
            p_ut.planned_scope[1],
            PlannedScope::Buffers,
            "overlapping typed-buffer SRV must not narrow to Buffers"
        );

        // 5. Overflowed child views on tex1 (`ChildViews::Overflow`):
        //    (a) 3-wave chain where Wave 2 is buffer-only (does not touch tex1) resolves cleanly
        //        with tex1 + v1_child instead of failing closed on tex1's overflowed Alive views.
        //    (b) Bounded Texture-WAR where Wave 0 reads v1_child and Wave 1 writes tex1 resolves
        //        cleanly with tex1 + v1_child instead of failing closed.
        tex1.alive.mark_child_views_overflow();
        let r_v1 = [HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false }];
        let three_wave_bo = [
            mk(&p1, &w_t1, Option::None, false, true, false, BarrierBefore::None),
            mk(&p2, &r_v1, Option::None, false, false, false, BarrierBefore::Title),
            mk(&p1, &w_b0, Option::None, true, false, false, BarrierBefore::Title),
        ];
        let (p_3bo, _) = plan_with_mode(&metal, &three_wave_bo, true, true, DependencyMode::Off, |_| false, &resolve);
        let res_3bo = p_3bo.resource_barriers[1]
            .as_ref()
            .expect("3-wave chain with buffer-only later wave must not fail closed on overflowed tex1");
        assert!(res_3bo.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == v1_ptr));

        let war_bounded_overflow = [
            mk(&p1, &r_v1, Option::None, false, false, false, BarrierBefore::None),
            mk(&p2, &w_t1, Option::None, false, true, false, BarrierBefore::Required),
        ];
        let (p_wbo, _) = plan_with_mode(&metal, &war_bounded_overflow, true, true, DependencyMode::Off, |_| false, &resolve);
        let res_wbo = p_wbo.resource_barriers[1]
            .as_ref()
            .expect("bounded WAR on overflowed tex1 must resolve exact prior child view v1_child");
        assert!(res_wbo.iter().any(|r| Retained::as_ptr(r) as *const _ as usize == v1_ptr));
    }

    #[test]
    fn tex_read_cache_matches_reference_bit_exact_and_scans_linearly_over_300_dispatches() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex0 = metal.create_texture(&td).unwrap();
        let tex1 = metal.create_texture(&td).unwrap();
        let tex2 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex0, 0.0);
        metal.write_texture(&heap, 1, &tex1, 0.0);
        metal.write_texture(&heap, 2, &tex2, 0.0);
        let ptrs = [
            Retained::as_ptr(&tex0.tex) as usize,
            Retained::as_ptr(&tex1.tex) as usize,
            Retained::as_ptr(&tex2.tex) as usize,
            0xdead_beefusize,
        ];

        let r0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let r1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let r2 = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let r_empty: [HeapRange; 0] = [];

        let mk = |pipe, ranges, buffer_only: bool, unbounded_tex: bool| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: u8::from(unbounded_tex),
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: unbounded_tex,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: BarrierBefore::Title,
        };

        // 300 dispatches: bounded tex0/tex1/tex2 reads, buffer-only dispatches, and ONE mid-pass
        // unbounded texture reader at index 120.
        let mut dispatches = Vec::with_capacity(300);
        for i in 0..300usize {
            let pipe = if i % 2 == 0 { &p1 } else { &p2 };
            let d = if i == 120 {
                mk(pipe, &r_empty, false, true)
            } else if i % 5 == 0 {
                mk(pipe, &r0, false, false)
            } else if i % 7 == 0 {
                mk(pipe, &r1, false, false)
            } else if i % 11 == 0 {
                mk(pipe, &r2, false, false)
            } else {
                mk(pipe, &r_empty, true, false)
            };
            dispatches.push(d);
        }
        let active: Vec<(&Dispatch<'_, Metal>, BarrierBefore)> = dispatches
            .iter()
            .enumerate()
            .map(|(i, d)| (d, if i == 0 { BarrierBefore::None } else { BarrierBefore::Title }))
            .collect();

        let mut cache = TexReadCache::default();
        // 1. Suffix queries across all 299 wave ends must match `collect_prior_tex_reads(&active[end..])`
        //    bit-exact AND scan each dispatch at most once (`<= 300`, not ~45,000!).
        for end in 1..active.len() {
            cache.ensure_suffix(&active);
            let oracle = collect_prior_tex_reads(&active[end..]);
            assert_eq!(cache.suffix_is_bounded(end), oracle.is_some(), "suffix bounded mismatch at end={end}");
            if let Some(ref roots) = oracle {
                for &ptr in &ptrs {
                    assert_eq!(
                        cache.suffix_contains_bounded(end, ptr),
                        roots.contains(&ptr),
                        "suffix ptr mismatch at end={end}"
                    );
                }
            }
        }
        assert!(
            cache.suffix_dispatches_scanned <= active.len(),
            "suffix cache must stay O(W): scanned {} for {} dispatches",
            cache.suffix_dispatches_scanned,
            active.len()
        );
        // Stops early at the last unbounded dispatch (index 120): 300 - 120 = 180 dispatches!
        assert_eq!(cache.suffix_dispatches_scanned, 180);

        // 2. Prefix queries across advancing `ws` (with a Full-barrier reset at 150) must match
        //    `collect_prior_tex_reads(&active[lo..ws])` bit-exact in O(W) total scans.
        for ws in 1..active.len() {
            let lo = if ws < 150 { 0 } else { 150 };
            cache.ensure_prefix(&active, lo, ws);
            let oracle = collect_prior_tex_reads(&active[lo..ws]);
            assert_eq!(cache.prefix_is_bounded(), oracle.is_some(), "prefix bounded mismatch at lo={lo} ws={ws}");
            assert_eq!(
                cache.prefix_may_read_tex(),
                oracle.as_ref().is_none_or(|r| !r.is_empty()),
                "prefix may_read_tex mismatch at lo={lo} ws={ws}"
            );
            if let Some(ref roots) = oracle {
                for &ptr in &ptrs {
                    assert_eq!(
                        cache.prefix_contains(ptr),
                        roots.contains(&ptr),
                        "prefix ptr mismatch at lo={lo} ws={ws}"
                    );
                }
            }
        }
        assert!(
            cache.prefix_dispatches_scanned <= active.len(),
            "prefix cache must stay O(W): scanned {} for {} dispatches",
            cache.prefix_dispatches_scanned,
            active.len()
        );
    }

    #[test]
    fn opt_gpu400_sound_barrier_elisions_and_fail_closed_controls() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool_a, base_a) = metal.host_buffer(8192).unwrap();
        let (pool_b, base_b) = metal.host_buffer(8192).unwrap();
        let (arg_buf, arg_base) = metal.host_buffer(4096).unwrap();
        metal.write_buffer(&heap, 0, &pool_a, base_a, 256);
        metal.write_buffer(&heap, 1, &pool_b, base_b, 256);
        // Slot 2: typed-buffer view on pool_a[1024..1280) (for unused typed-SRV check).
        // SAFETY: base_a backs 8192 bytes.
        let off_a_typed = unsafe { base_a.add(1024) };
        assert!(metal.write_typed_buffer(&heap, 2, &pool_a, off_a_typed, 256, Format::R32Uint, false));
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 3, &tex, 0.0);

        let resolve = pool_resolver(&[&pool_a, &pool_b]);
        let w_a = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_a = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_b = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let r_b = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let r_a_and_unused_typed = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
        ];
        let w_tex = [HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false }];
        let r_tex = [HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false }];

        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
                TEST_SAME_PIPE_WAVE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;

        let mk_base = |pipe, ranges, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Canonical-pool root View::Uav / View::Srv resolution in `Wave::add_with_aliasing`:
        //    disjoint pools elide Title barrier; same pool fails closed and keeps Title barrier.
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));
        let mut root_uav_a = mk_base(&p1, &[], BarrierBefore::None);
        root_uav_a.resources = vec![&pool_a];
        root_uav_a.heap_access.untracked_resources = true;
        root_uav_a.heap_access.untracked_writes = true;
        let mut root_srv_b = mk_base(&p2, &[], BarrierBefore::Title);
        root_srv_b.resources = vec![&pool_b];
        root_srv_b.heap_access.untracked_resources = true;
        let disjoint_roots = [root_uav_a, root_srv_b];
        let (p_dr, _) = plan_with_mode(&metal, &disjoint_roots, true, true, DependencyMode::Elide, dispatch_unbounded_buffers, &resolve);
        assert_eq!(p_dr.active[1].1, BarrierBefore::None, "disjoint canonical pool root UAV/SRV must elide Title barrier");

        let mut root_uav_a2 = mk_base(&p1, &[], BarrierBefore::None);
        root_uav_a2.resources = vec![&pool_a];
        root_uav_a2.heap_access.untracked_resources = true;
        root_uav_a2.heap_access.untracked_writes = true;
        let mut root_srv_a = mk_base(&p2, &[], BarrierBefore::Title);
        root_srv_a.resources = vec![&pool_a];
        root_srv_a.heap_access.untracked_resources = true;
        let same_pool_roots = [root_uav_a2, root_srv_a];
        let (p_sr, _) = plan_with_mode(&metal, &same_pool_roots, true, true, DependencyMode::Elide, dispatch_unbounded_buffers, &resolve);
        assert_eq!(p_sr.active[1].1, BarrierBefore::Title, "same-pool root UAV->SRV must keep Title barrier");

        // 2. TitleBuffers GPU-VA -> CPU backing translation in `plan_with_mode_scratch`:
        //    overlapping GPU-VA target (different numeric address from CPU backing ptr!) MUST fail closed!
        let gpu_a = metal.gpu_address(&pool_a, base_a);
        let gpu_b = metal.gpu_address(&pool_b, base_b);
        assert_ne!(gpu_a, base_a as u64, "test requires distinct Metal GPU VA vs CPU backing ptr");
        let mut w_a_rb = mk_base(&p1, &w_a, BarrierBefore::None);
        w_a_rb.heap_access.all_stages = 1;
        w_a_rb.heap_access.unbounded_buffers = true;
        let mut w_b_tb_hit = mk_base(&p2, &w_b, BarrierBefore::TitleBuffers);
        w_b_tb_hit.heap_access.all_stages = 1;
        w_b_tb_hit.heap_access.unbounded_buffers = true;
        let overlap_tb_chain = [w_a_rb, w_b_tb_hit];
        let mut hit_targets = baremetal_backend::backend::TitleBarrierTargets::default();
        hit_targets.push(
            std::ptr::from_ref(&overlap_tb_chain[1]) as usize,
            &[(gpu_a, gpu_a + 256)],
        );
        let p_tb_hit = {
            let _guard = baremetal_backend::backend::TitleBarrierTargetsGuard::enter(hit_targets);
            plan_with_mode(&metal, &overlap_tb_chain, true, true, DependencyMode::Elide, dispatch_unbounded_buffers, &resolve).0
        };
        assert_eq!(
            p_tb_hit.active[1].1,
            BarrierBefore::TitleBuffers,
            "overlapping GPU-VA TitleBuffers target must translate to backing space and fail closed"
        );

        // Positive control: disjoint GPU-VA target on pool_b[512..768) under RAW_BINDLESS elides!
        let mut disj_targets = baremetal_backend::backend::TitleBarrierTargets::default();
        disj_targets.push(
            std::ptr::from_ref(&overlap_tb_chain[1]) as usize,
            &[(gpu_b + 512, gpu_b + 768)],
        );
        let p_tb_disj = {
            let _guard = baremetal_backend::backend::TitleBarrierTargetsGuard::enter(disj_targets);
            plan_with_mode(&metal, &overlap_tb_chain, true, true, DependencyMode::Elide, dispatch_unbounded_buffers, &resolve).0
        };
        assert_eq!(
            p_tb_disj.active[1].1,
            BarrierBefore::None,
            "disjoint GPU-VA TitleBuffers target translated to backing space must elide under RAW_BINDLESS"
        );

        // 3. Unused typed-buffer SRV in shared table when `!reads_typed_buffers` does not block elision.
        let unused_typed_chain = [
            mk_base(&p1, &w_b, BarrierBefore::None),
            mk_base(&p2, &r_a_and_unused_typed, BarrierBefore::Title),
        ];
        let (p_ut, _) = plan_with_mode(&metal, &unused_typed_chain, true, true, DependencyMode::Elide, dispatch_unbounded_buffers, &resolve);
        assert_eq!(p_ut.active[1].1, BarrierBefore::None, "unused typed-SRV slot must not block disjoint Title elision");

        // 4. Pass 2: texture-only writer -> buffer-only reader elides redundant barrier while
        //    PRESERVING owed texture debt for Wave 2 (even with DEP_BARRIERS=Off!).
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Off)));
        let mut tex_w = mk_base(&p1, &w_tex, BarrierBefore::None);
        tex_w.heap_access.buffer_only = false;
        tex_w.heap_access.writes_textures = true;
        let buf_ro = mk_base(&p2, &r_a, BarrierBefore::Title);
        let mut tex_r = mk_base(&p1, &r_tex, BarrierBefore::Title);
        tex_r.heap_access.buffer_only = false;
        let tex_buf_tex = [tex_w, buf_ro, tex_r];
        let (p_tbt, _) = plan_with_mode(&metal, &tex_buf_tex, true, true, DependencyMode::Off, dispatch_unbounded_buffers, &resolve);
        assert_eq!(p_tbt.active[1].1, BarrierBefore::None, "texture-only writer -> buffer-only reader must elide barrier");
        assert_eq!(p_tbt.planned_scope[1], PlannedScope::None);
        assert_eq!(p_tbt.active[2].1, BarrierBefore::Title, "subsequent texture reader must keep barrier for owed tex write");
        assert_eq!(p_tbt.planned_scope[2], PlannedScope::Textures);

        // 5. Wave-granularity `hoist_independent_compute_gates`: Wave 0 with `va_aliases=true`
        //    hoists BOTH indirect dispatches in Wave 0 (no double-gating), while Wave 1 fails closed.
        let mut ind0 = mk_base(&p1, &w_a, BarrierBefore::None);
        ind0.heap_access.va_aliases = true;
        ind0.indirect = Some((&arg_buf, arg_base.cast_const()));
        let mut ind1 = mk_base(&p2, &r_b, BarrierBefore::None);
        ind1.heap_access.va_aliases = true;
        // SAFETY: arg_base backs 4096 bytes.
        ind1.indirect = Some((&arg_buf, unsafe { arg_base.add(16).cast_const() }));
        let mut ind2 = mk_base(&p1, &r_a, BarrierBefore::Title);
        // SAFETY: arg_base backs 4096 bytes.
        ind2.indirect = Some((&arg_buf, unsafe { arg_base.add(32).cast_const() }));
        let mut slots = Vec::new();
        let active_ind = [(&ind0, BarrierBefore::None), (&ind1, BarrierBefore::None), (&ind2, BarrierBefore::Title)];
        assert_eq!(hoist_independent_compute_gates(&active_ind, &mut slots), 2);
        assert_eq!(slots, vec![0, 1, u32::MAX], "all Wave-0 indirect dispatches hoist; Wave 1 after va_aliases fails closed");
    }

    #[test]
    fn compute_wave_dag_collapses_interleaved_pairs_and_flag_off_is_exact_noop() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off = |n: usize| unsafe { base.add(n * 256) };
        for slot in 0..8 {
            metal.write_buffer(&heap, slot, &pool, off(slot), 64);
        }
        let resolve = pool_resolver(&[&pool]);

        let w_a = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_a_w_b = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_b = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let w_c = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];
        let r_c_w_d = [
            HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false },
        ];
        let r_d = [HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        let ptrs_of = |planned: &PlannedPass<'_, '_>| -> Vec<usize> {
            planned
                .active
                .iter()
                .map(|(d, _)| std::ptr::from_ref(*d) as usize)
                .collect()
        };
        let bars_of = |planned: &PlannedPass<'_, '_>| -> Vec<BarrierBefore> {
            planned.active.iter().map(|(_, b)| *b).collect()
        };

        // 1a. Interleaved pairs with Title barriers:
        //     D0(w:A) -> [Title] D1(r:A,w:B) -> [Title] D2(w:C) -> [Title] D3(r:C,w:D)
        let title_pairs = [
            mk(&p1, &w_a, BarrierBefore::None),
            mk(&p2, &r_a_w_b, BarrierBefore::Title),
            mk(&p1, &w_c, BarrierBefore::Title),
            mk(&p2, &r_c_w_d, BarrierBefore::Title),
        ];
        let orig_ptrs: Vec<usize> = title_pairs
            .iter()
            .map(|d| std::ptr::from_ref(d) as usize)
            .collect();

        // Default (unset) and explicit flag-off (`Some(false)`) must be bit-for-bit identical.
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Off)));
        set_compute_wave_dag_for_test(Option::None);
        let (p_default, _) = plan_with_mode(
            &metal,
            &title_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        set_compute_wave_dag_for_test(Some(false));
        let (p_off, _) = plan_with_mode(
            &metal,
            &title_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(ptrs_of(&p_default), orig_ptrs);
        assert_eq!(ptrs_of(&p_off), orig_ptrs);
        assert_eq!(
            bars_of(&p_default),
            vec![BarrierBefore::None, BarrierBefore::Title, BarrierBefore::Title, BarrierBefore::Title]
        );
        assert_eq!(bars_of(&p_off), bars_of(&p_default));
        assert_eq!(p_off.planned_scope, p_default.planned_scope);
        assert_eq!(p_off.buffer_only_synthetic, p_default.buffer_only_synthetic);

        // Flag ON: collapses 3 barriers (4 waves) -> 1 barrier (2 waves): [D0, D2] then [D1, D3].
        set_compute_wave_dag_for_test(Some(true));
        let (p_dag, _) = plan_with_mode(
            &metal,
            &title_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            ptrs_of(&p_dag),
            vec![orig_ptrs[0], orig_ptrs[2], orig_ptrs[1], orig_ptrs[3]],
            "DAG must place D0,D2 in level 0 and D1,D3 in level 1 preserving original order per level"
        );
        assert_eq!(
            bars_of(&p_dag),
            vec![BarrierBefore::None, BarrierBefore::None, BarrierBefore::Title, BarrierBefore::None],
            "interleaved independent pairs must collapse from 3 barriers to 1 barrier"
        );
        assert_eq!(p_dag.planned_scope[2], PlannedScope::Buffers);

        // 1b. Same interleaved pairs with synthetic barriers (`BarrierBefore::None`):
        //     Linear Pass 1 emits 2 barriers (3 waves); DAG collapses to 1 barrier (2 waves).
        let synth_pairs = [
            mk(&p1, &w_a, BarrierBefore::None),
            mk(&p2, &r_a_w_b, BarrierBefore::None),
            mk(&p1, &w_c, BarrierBefore::None),
            mk(&p2, &r_c_w_d, BarrierBefore::None),
        ];
        let synth_orig: Vec<usize> = synth_pairs
            .iter()
            .map(|d| std::ptr::from_ref(d) as usize)
            .collect();
        set_compute_wave_dag_for_test(Some(false));
        let (p_synth_off, _) = plan_with_mode(
            &metal,
            &synth_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            bars_of(&p_synth_off),
            vec![BarrierBefore::None, BarrierBefore::Required, BarrierBefore::None, BarrierBefore::Required]
        );
        set_compute_wave_dag_for_test(Some(true));
        let (p_synth_dag, _) = plan_with_mode(
            &metal,
            &synth_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            ptrs_of(&p_synth_dag),
            vec![synth_orig[0], synth_orig[2], synth_orig[1], synth_orig[3]]
        );
        assert_eq!(
            bars_of(&p_synth_dag),
            vec![BarrierBefore::None, BarrierBefore::None, BarrierBefore::Required, BarrierBefore::None]
        );
        assert!(p_synth_dag.buffer_only_synthetic[2]);

        // 1c. Two 3-stage chains A0->A1->A2, C0->C1->C2 collapse from 5 barriers to 2 barriers (3 waves).
        let chains = [
            mk(&p1, &w_a, BarrierBefore::None),
            mk(&p2, &r_a_w_b, BarrierBefore::Title),
            mk(&p1, &r_b, BarrierBefore::Title),
            mk(&p2, &w_c, BarrierBefore::Title),
            mk(&p1, &r_c_w_d, BarrierBefore::Title),
            mk(&p2, &r_d, BarrierBefore::Title),
        ];
        let chain_orig: Vec<usize> = chains.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_chains, _) = plan_with_mode(
            &metal,
            &chains,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            ptrs_of(&p_chains),
            vec![
                chain_orig[0],
                chain_orig[3],
                chain_orig[1],
                chain_orig[4],
                chain_orig[2],
                chain_orig[5],
            ]
        );
        assert_eq!(
            bars_of(&p_chains),
            vec![
                BarrierBefore::None,
                BarrierBefore::None,
                BarrierBefore::Title,
                BarrierBefore::None,
                BarrierBefore::Title,
                BarrierBefore::None,
            ]
        );
    }

    #[test]
    fn compute_wave_dag_preserves_all_real_hazards_and_epoch_fences() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        set_compute_wave_dag_for_test(Some(true));
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off = |n: usize| unsafe { base.add(n * 256) };
        for slot in 4..12 {
            metal.write_buffer(&heap, slot, &pool, off(slot), 64);
        }
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex0 = metal.create_texture(&td).unwrap();
        let tex1 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex0, 0.0);
        metal.write_texture(&heap, 1, &tex1, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let w_a = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        let r_a = [HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false }];
        let w_b = [HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false }];
        let r_b = [HeapRange { start: 5, end: 6, writes: false, fragment: false, pool_pairs: false }];
        let w_c = [HeapRange { start: 6, end: 7, writes: true, fragment: false, pool_pairs: false }];
        let r_c = [HeapRange { start: 6, end: 7, writes: false, fragment: false, pool_pairs: false }];
        let w_arg = [HeapRange { start: 8, end: 9, writes: true, fragment: false, pool_pairs: false }];
        let w_t0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_t0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_t1 = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let r_t1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges, buf_only, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: buf_only,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        let assert_ordered_with_barrier = |planned: &PlannedPass<'_, '_>, first: usize, second: usize, label: &str| {
            let pos_first = planned
                .active
                .iter()
                .position(|(d, _)| std::ptr::from_ref(*d) as usize == first)
                .expect(label);
            let pos_second = planned
                .active
                .iter()
                .position(|(d, _)| std::ptr::from_ref(*d) as usize == second)
                .expect(label);
            assert!(pos_first < pos_second, "{label}: first must remain strictly before second");
            assert!(
                planned.active[pos_first + 1..=pos_second]
                    .iter()
                    .any(|(_, b)| b.is_set()),
                "{label}: must keep at least one barrier between first and second"
            );
        };

        // 1. Buffer RAW, WAR, WAW + Texture RAW, WAW, WAR never strip or reorder.
        let pairs: [(&str, [Dispatch<'_, Metal>; 2]); 6] = [
            ("buf RAW", [mk(&p1, &w_a, true, false, BarrierBefore::None), mk(&p2, &r_a, true, false, BarrierBefore::Title)]),
            ("buf WAR", [mk(&p1, &r_a, true, false, BarrierBefore::None), mk(&p2, &w_a, true, false, BarrierBefore::Title)]),
            ("buf WAW", [mk(&p1, &w_a, true, false, BarrierBefore::None), mk(&p2, &w_a, true, false, BarrierBefore::Title)]),
            ("tex RAW", [mk(&p1, &w_t0, false, true, BarrierBefore::None), mk(&p2, &r_t0, false, false, BarrierBefore::Title)]),
            ("tex WAW", [mk(&p1, &w_t0, false, true, BarrierBefore::None), mk(&p2, &w_t0, false, true, BarrierBefore::Title)]),
            ("tex WAR", [mk(&p1, &r_t0, false, false, BarrierBefore::None), mk(&p2, &w_t0, false, true, BarrierBefore::Title)]),
        ];
        for (name, chain) in pairs {
            let p0 = std::ptr::from_ref(&chain[0]) as usize;
            let p1_ptr = std::ptr::from_ref(&chain[1]) as usize;
            let (planned, _) = plan_with_mode(
                &metal,
                &chain,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                &resolve,
            );
            assert_ordered_with_barrier(&planned, p0, p1_ptr, name);
        }

        // 2. Interleaved disjoint texture pairs collapse to 2 waves while preserving Textures scope!
        let tex_pairs = [
            mk(&p1, &w_t0, false, true, BarrierBefore::None),
            mk(&p2, &r_t0, false, false, BarrierBefore::Title),
            mk(&p1, &w_t1, false, true, BarrierBefore::Title),
            mk(&p2, &r_t1, false, false, BarrierBefore::Title),
        ];
        let tp_orig: Vec<usize> = tex_pairs.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_tp, _) = plan_with_mode(
            &metal,
            &tex_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_tp.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            vec![tp_orig[0], tp_orig[2], tp_orig[1], tp_orig[3]]
        );
        assert_eq!(p_tp.active[1].1, BarrierBefore::None);
        assert_eq!(p_tp.active[2].1, BarrierBefore::Title);
        assert_eq!(p_tp.active[3].1, BarrierBefore::None);
        assert!(
            matches!(p_tp.planned_scope[2], PlannedScope::Textures | PlannedScope::Full),
            "texture RAW level transition must preserve Textures barrier scope"
        );

        // 3. `raw_bindless` vs writer (both RAW and WAR directions) NEVER reorder or strip!
        let mut rb_reader = mk(&p2, &r_b, true, false, BarrierBefore::Title);
        rb_reader.heap_access.all_stages = 1;
        rb_reader.heap_access.unbounded_buffers = true;
        let rb_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            rb_reader,
            mk(&p1, &w_c, true, false, BarrierBefore::Title),
        ];
        let rb_ptrs: Vec<usize> = rb_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_rb, _) = plan_with_mode(
            &metal,
            &rb_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_ordered_with_barrier(&p_rb, rb_ptrs[0], rb_ptrs[1], "writer -> raw_bindless RAW");
        assert_ordered_with_barrier(&p_rb, rb_ptrs[1], rb_ptrs[2], "raw_bindless -> writer WAR");

        // 4. Resolved pass-written `indirect` and `count` buffers enforce exact RAW & WAR edges
        //    via `Wave::can_join` (never reordered or stripped), allow interleaved cull->indirect
        //    pairs to levelize, and unresolved non-pool indirect buffers stay pinned as hard fences!
        let mut ind_d = mk(&p2, &r_b, true, false, BarrierBefore::Title);
        ind_d.indirect = Some((&pool, off(8).cast_const()));
        let w_e = [HeapRange { start: 9, end: 10, writes: true, fragment: false, pool_pairs: false }];
        let r_e = [HeapRange { start: 9, end: 10, writes: false, fragment: false, pool_pairs: false }];
        let ind_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::Title),
            mk(&p1, &w_arg, true, false, BarrierBefore::Title),
            ind_d,
            mk(&p1, &w_arg, true, false, BarrierBefore::Title), // WAR on indirect arg buffer!
            mk(&p1, &w_c, true, false, BarrierBefore::Title),
            mk(&p2, &r_c, true, false, BarrierBefore::Title),
            mk(&p1, &w_e, true, false, BarrierBefore::Title),
            mk(&p2, &r_e, true, false, BarrierBefore::Title),
        ];
        let ind_ptrs: Vec<usize> = ind_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_ind, _) = plan_with_mode(
            &metal,
            &ind_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_ordered_with_barrier(&p_ind, ind_ptrs[2], ind_ptrs[3], "indirect arg writer -> indirect dispatch RAW");
        assert_ordered_with_barrier(&p_ind, ind_ptrs[3], ind_ptrs[4], "indirect dispatch -> indirect arg overwrite WAR");
        assert_ordered_with_barrier(&p_ind, ind_ptrs[0], ind_ptrs[1], "buf A RAW preserved alongside indirect");
        assert_ordered_with_barrier(&p_ind, ind_ptrs[5], ind_ptrs[6], "buf C RAW preserved alongside indirect");
        assert_ordered_with_barrier(&p_ind, ind_ptrs[7], ind_ptrs[8], "buf E RAW preserved alongside indirect");
        // Critical path is 3 levels (w_arg -> ind_d -> w_arg = 2 barriers), down from 4+ linear barriers!
        assert_eq!(
            p_ind.active.iter().filter(|(_, b)| b.is_set()).count(),
            2,
            "interleaved chains + cull->indirect->overwrite collapse to critical path depth 2"
        );

        // 4b. Pass-written `count` buffer enforces exact RAW & WAR edges via `Wave::can_join`.
        let mut cnt_d = mk(&p2, &r_b, true, false, BarrierBefore::Title);
        cnt_d.count = Some((&pool, off(8).cast_const(), 1));
        let cnt_chain = [
            mk(&p1, &w_arg, true, false, BarrierBefore::None),
            cnt_d,
            mk(&p1, &w_arg, true, false, BarrierBefore::Title),
        ];
        let cnt_ptrs: Vec<usize> = cnt_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_cnt, _) = plan_with_mode(
            &metal,
            &cnt_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_ordered_with_barrier(&p_cnt, cnt_ptrs[0], cnt_ptrs[1], "count arg writer -> count dispatch RAW");
        assert_ordered_with_barrier(&p_cnt, cnt_ptrs[1], cnt_ptrs[2], "count dispatch -> count arg overwrite WAR");

        // 4c. Unresolved (non-pool) indirect buffer fails closed as a hard fence without injecting barriers.
        let (non_pool_arg, non_pool_base) = metal.host_buffer(256).unwrap();
        let mut ind_unres = mk(&p2, &r_b, true, false, BarrierBefore::Title);
        ind_unres.indirect = Some((&non_pool_arg, non_pool_base.cast_const()));
        let unres_ind_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::Title),
            ind_unres,
            mk(&p1, &w_c, true, false, BarrierBefore::Title),
            mk(&p2, &r_c, true, false, BarrierBefore::Title),
        ];
        let ui_ptrs: Vec<usize> = unres_ind_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_ui, _) = plan_with_mode(
            &metal,
            &unres_ind_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ui.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            ui_ptrs,
            "unresolved non-pool indirect buffer must stay pinned as a hard epoch fence"
        );

        // 5. `BarrierBefore::Aliasing` splits epochs: nothing crosses Aliasing, and Aliasing stays Full!
        let alias_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::Title),
            mk(&p1, &w_b, true, false, BarrierBefore::Aliasing),
            mk(&p2, &r_b, true, false, BarrierBefore::Title),
            mk(&p1, &w_c, true, false, BarrierBefore::Title),
            mk(&p2, &r_c, true, false, BarrierBefore::Title),
        ];
        let al_ptrs: Vec<usize> = alias_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_al, _) = plan_with_mode(
            &metal,
            &alias_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(std::ptr::from_ref(p_al.active[0].0) as usize, al_ptrs[0]);
        assert_eq!(std::ptr::from_ref(p_al.active[1].0) as usize, al_ptrs[1]);
        assert_eq!(std::ptr::from_ref(p_al.active[2].0) as usize, al_ptrs[2]);
        assert_eq!(p_al.active[2].1, BarrierBefore::Aliasing);
        assert_eq!(p_al.planned_scope[2], PlannedScope::Full);
        // Post-Aliasing epoch [2..6) still collapses {D2, D4} -> {D3, D5}!
        assert_eq!(
            p_al.active[2..].iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            vec![al_ptrs[2], al_ptrs[4], al_ptrs[3], al_ptrs[5]]
        );
        assert_eq!(p_al.active[3].1, BarrierBefore::None);
        assert_eq!(p_al.active[4].1, BarrierBefore::Title);
        assert_eq!(p_al.active[5].1, BarrierBefore::None);

        // 5b. Explicit `BarrierBefore::Required` (command-list boundary) also splits epochs.
        let req_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::Title),
            mk(&p1, &w_c, true, false, BarrierBefore::Required),
            mk(&p2, &r_c, true, false, BarrierBefore::Title),
        ];
        let req_ptrs: Vec<usize> = req_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_req, _) = plan_with_mode(
            &metal,
            &req_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_req.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            req_ptrs,
            "explicit BarrierBefore::Required list boundary must split epochs"
        );
        assert_eq!(p_req.active[2].1, BarrierBefore::Required);

        // 6. `HARD_UNKNOWN` (`all_writes` / `unbounded_texture_writes`) splits epochs and stays pinned!
        let mut unk_d = mk(&p1, &w_b, false, true, BarrierBefore::Title);
        unk_d.heap_access.all_writes = true;
        unk_d.heap_access.heap_write_mask = baremetal_backend::backend::HEAP_WRITE_BOTH;
        let unk_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::Title),
            unk_d,
            mk(&p1, &w_c, true, false, BarrierBefore::Title),
            mk(&p2, &r_c, true, false, BarrierBefore::Title),
        ];
        let unk_ptrs: Vec<usize> = unk_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_unk, _) = plan_with_mode(
            &metal,
            &unk_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_unk.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            unk_ptrs,
            "HARD_UNKNOWN dispatch must pin its epoch boundary with zero cross-fence reordering"
        );
        assert!(p_unk.active[2].1.is_set());
        assert!(p_unk.active[3].1.is_set());

        // 6b. Standalone `unbounded_texture_writes()` (heap_write_mask = TEXTURES only) also pins its epoch.
        let mut ub_tex_w = mk(&p1, &w_t0, false, true, BarrierBefore::Title);
        ub_tex_w.heap_access.all_writes = true;
        ub_tex_w.heap_access.heap_write_mask = baremetal_backend::backend::HEAP_WRITE_TEXTURES;
        let ub_tex_chain = [
            mk(&p1, &w_a, true, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::Title),
            ub_tex_w,
            mk(&p1, &w_c, true, false, BarrierBefore::Title),
            mk(&p2, &r_c, true, false, BarrierBefore::Title),
        ];
        let ubt_ptrs: Vec<usize> = ub_tex_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (p_ubt, _) = plan_with_mode(
            &metal,
            &ub_tex_chain,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_ubt.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            ubt_ptrs,
            "unbounded_texture_writes() must pin its epoch boundary"
        );

        // 7. Real `MTLHeap`-placed texture writes inside a DAG-scheduled epoch preserve
        //    `MTLBarrierScope::Textures` (`PlannedScope::Textures`/`Full`) and `Device | ResourceAlias`!
        {
            use objc2_metal::{
                MTLDevice, MTLHeap, MTLHeapDescriptor, MTLPixelFormat, MTLStorageMode,
                MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
            };
            let hd = MTLHeapDescriptor::new();
            hd.setSize(1 << 20);
            hd.setStorageMode(MTLStorageMode::Private);
            if let Some(mtl_heap) = metal.dev.newHeapWithDescriptor(&hd) {
                let td_mtl = MTLTextureDescriptor::new();
                td_mtl.setTextureType(MTLTextureType::Type2D);
                td_mtl.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
                // SAFETY: plain size properties of a fresh descriptor.
                unsafe {
                    td_mtl.setWidth(16);
                    td_mtl.setHeight(16);
                    td_mtl.setMipmapLevelCount(1);
                }
                td_mtl.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
                td_mtl.setStorageMode(MTLStorageMode::Private);
                if let (Some(hp0), Some(hp1)) = (
                    mtl_heap.newTextureWithDescriptor(&td_mtl),
                    mtl_heap.newTextureWithDescriptor(&td_mtl),
                ) {
                    let bind_placed = |index: usize, tex: &Retained<ProtocolObject<dyn MTLTexture>>| {
                        let gpu_id = (index as u64) + 100;
                        // SAFETY: index is within live coherent heap.
                        unsafe {
                            heap.contents_ptr().add(index).write([0, gpu_id, 0]);
                        }
                        let res: Res = ProtocolObject::from_ref(&**tex).retain();
                        let id = Retained::as_ptr(tex) as usize;
                        if let Some(dense_cell) = &heap.dense {
                            let mut dense = dense_cell.borrow_mut();
                            dense.set_entry(
                                index,
                                Some(id),
                                move || crate::gfx::DenseAlloc {
                                    res,
                                    alive: crate::metal::Alive::new(),
                                    is_texture: true,
                                },
                                Option::None,
                                false,
                            );
                        } else {
                            heap.refs.borrow_mut().insert(
                                index,
                                std::rc::Rc::new((res, Option::None, crate::metal::Alive::new())),
                            );
                        }
                    };
                    bind_placed(2, &hp0);
                    bind_placed(3, &hp1);
                    assert!(matches!(root_texture_identity(&heap, 2), SlotTexId::HeapPlaced(_)));
                    assert!(matches!(root_texture_identity(&heap, 3), SlotTexId::HeapPlaced(_)));
                    let w_hp0 = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];
                    let r_hp0 = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
                    let w_hp1 = [HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false }];
                    let r_hp1 = [HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false }];
                    let hp_chain = [
                        mk(&p1, &w_hp0, false, true, BarrierBefore::None),
                        mk(&p2, &r_hp0, false, false, BarrierBefore::Title),
                        mk(&p1, &w_hp1, false, true, BarrierBefore::Title),
                        mk(&p2, &r_hp1, false, false, BarrierBefore::Title),
                    ];
                    let hp_ptrs: Vec<usize> = hp_chain.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
                    let (p_hp, _) = plan_with_mode(
                        &metal,
                        &hp_chain,
                        true,
                        true,
                        DependencyMode::Elide,
                        dispatch_unbounded_buffers,
                        &resolve,
                    );
                    assert_eq!(
                        p_hp.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
                        vec![hp_ptrs[0], hp_ptrs[2], hp_ptrs[1], hp_ptrs[3]]
                    );
                    assert_eq!(p_hp.active[2].1, BarrierBefore::Title);
                    assert!(
                        matches!(p_hp.planned_scope[2], PlannedScope::Textures | PlannedScope::Full),
                        "MTLHeap texture RAW must preserve Textures barrier scope"
                    );
                    assert!(
                        mtl4_barrier_needs_resource_alias(
                            p_hp.planned_scope[2],
                            p_hp.resource_barriers[2].as_deref(),
                            false,
                        ),
                        "MTLHeap texture barrier must preserve MTL4 Device | ResourceAlias"
                    );
                }
            }
        }
    }

    #[test]
    fn plan_title_waves_exact_readonly_prior_does_not_poison_deferred_bypass() {
        use BarrierBefore::{None as NoBar, Title, TitleBuffers};

        type WaveRow<'a> = (BarrierBefore, &'a [(u64, u64, bool)], u16, Option<&'a [(u64, u64)]>);
        let run = |waves: &[WaveRow<'_>]| {
            let mut active: Vec<(usize, BarrierBefore)> = waves
                .iter()
                .enumerate()
                .map(|(i, &(b, _, _, _))| (i, b))
                .collect();
            let skipped = plan_title_waves(
                DependencyMode::Elide,
                &mut active,
                |w, idx| {
                    for &(s, e, writes) in waves[idx].1 {
                        w.push_span(span(s, e, writes), false);
                    }
                    w.unknown |= waves[idx].2;
                },
                |idx, check| check(waves[idx].3),
            );
            let out: Vec<BarrierBefore> = active.into_iter().map(|(_, b)| b).collect();
            (skipped, out)
        };

        let target_t: &[(u64, u64)] = &[(0x8000, 0x9000)];
        let target_u: &[(u64, u64)] = &[(0xA000, 0xB000)];

        // 1. W0 is an exact read-only wave (no writes, no RAW_BINDLESS); W1 elides a Title barrier
        //    and writes B; W2 has TitleBuffers(T) disjoint from B and W2.writes under RAW_BINDLESS.
        //    W0 had zero deferrable bindless hazards, so W2's disjoint TitleBuffers(T) cleanly elides.
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, false)], 0, Option::None),
            (Title, &[(0x3000, 0x4000, true)], 0, Option::None),
            (TitleBuffers, &[(0x5000, 0x6000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 2, "exact read-only W0 + elided Title must not block W2's disjoint TitleBuffers");
        assert_eq!(out, vec![NoBar, NoBar, NoBar]);

        // 2. Negative control: if W2 writes W0's exact read range [0x1000..0x2000), direct WAR
        //    conflict via `prior.intervals.conflicts_with(&next.intervals)` STILL keeps the barrier!
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, false)], 0, Option::None),
            (Title, &[(0x3000, 0x4000, true)], 0, Option::None),
            (TitleBuffers, &[(0x1000, 0x2000, true)], RAW_BINDLESS, Some(target_t)),
        ]);
        assert_eq!(sk, 1, "direct WAR against W0's exact read must keep W2's TitleBuffers");
        assert_eq!(out, vec![NoBar, NoBar, TitleBuffers]);

        // 3. W0 writes A (no RAW_BINDLESS), W1 elides TitleBuffers(T) (disjoint from A), W2 writes
        //    T under RAW_BINDLESS with TitleBuffers(U) (disjoint from A, B, T). Because T did not
        //    overlap W0's writes and W0 had no RAW_BINDLESS, T is not falsely deferred.
        let (sk, out) = run(&[
            (NoBar, &[(0x1000, 0x2000, true)], 0, Option::None),
            (TitleBuffers, &[(0x3000, 0x4000, true)], 0, Some(target_t)),
            (TitleBuffers, &[(0x8000, 0x9000, true)], RAW_BINDLESS, Some(target_u)),
        ]);
        assert_eq!(sk, 2, "disjoint target T from non-bindless W0 must not falsely block W2");
        assert_eq!(out, vec![NoBar, NoBar, NoBar]);
    }

    #[test]
    fn compute_wave_dag_is_strictly_monotonic_across_mixed_passes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off = |n: usize| unsafe { base.add(n * 256) };
        for slot in 2..10 {
            metal.write_buffer(&heap, slot, &pool, off(slot), 64);
        }
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex0 = metal.create_texture(&td).unwrap();
        let tex1 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex0, 0.0);
        metal.write_texture(&heap, 1, &tex1, 0.0);
        let resolve = pool_resolver(&[&pool]);

        let r_table: [[HeapRange; 1]; 12] = [
            [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }],
            [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }],
            [HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false }],
            [HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false }],
            [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }],
            [HeapRange { start: 4, end: 5, writes: false, fragment: false, pool_pairs: false }],
            [HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false }],
            [HeapRange { start: 5, end: 6, writes: false, fragment: false, pool_pairs: false }],
            [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }],
            [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }],
            [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }],
            [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }],
        ];

        let count_barriers = |p: &PlannedPass<'_, '_>| -> usize {
            p.active
                .iter()
                .zip(p.planned_scope.iter())
                .skip(1)
                .filter(|((_, b), scope)| b.is_set() && **scope != PlannedScope::None)
                .count()
        };

        let mk = |pipe, ranges, buf_only, writes_tex, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: buf_only,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // Regression 1: pass-written indirect dispatch with `active[i].1 == None` (barrier was
        // already on an earlier dispatch) must NEVER receive spurious injected barriers!
        let mut ind_after_prior_bar = mk(&p2, &r_table[3], true, false, BarrierBefore::None);
        ind_after_prior_bar.indirect = Some((&pool, off(2).cast_const()));
        let reg1 = [
            mk(&p1, &r_table[0], true, false, BarrierBefore::None),  // writes slot 2 (arg)
            mk(&p2, &r_table[5], true, false, BarrierBefore::Title), // already has barrier!
            ind_after_prior_bar,                                     // indirect reads slot 2, BarrierBefore::None
            mk(&p1, &r_table[7], true, false, BarrierBefore::None),  // reads slot 5, BarrierBefore::None
            mk(&p1, &r_table[0], true, false, BarrierBefore::Title), // overwrites slot 2 (WAR)
        ];
        // Regression 2: pure read-only prefix before a HARD_UNKNOWN fence with BarrierBefore::None
        // (Pass 2 elides all RO->RO barriers -> 0 baseline barriers; DAG must NOT inject a fence barrier!).
        let mut unk_no_bar = mk(&p2, &r_table[0], true, false, BarrierBefore::None);
        unk_no_bar.heap_access.all_writes = true;
        unk_no_bar.heap_access.heap_write_mask = baremetal_backend::backend::HEAP_WRITE_BUFFERS;
        let reg2 = [
            mk(&p1, &r_table[1], true, false, BarrierBefore::None),
            mk(&p2, &r_table[3], true, false, BarrierBefore::Title),
            mk(&p1, &r_table[5], true, false, BarrierBefore::Title),
            unk_no_bar,
        ];

        for dep in [DependencyMode::Off, DependencyMode::Elide] {
            FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(dep)));
            for (name, pass) in [("indirect-no-spurious", reg1.as_slice()), ("ro-prefix-before-unk", reg2.as_slice())] {
                set_compute_wave_dag_for_test(Some(false));
                let (off_plan, _) = plan_with_mode(
                    &metal,
                    pass,
                    true,
                    true,
                    DependencyMode::Elide,
                    dispatch_unbounded_buffers,
                    &resolve,
                );
                set_compute_wave_dag_for_test(Some(true));
                let (on_plan, _) = plan_with_mode(
                    &metal,
                    pass,
                    true,
                    true,
                    DependencyMode::Elide,
                    dispatch_unbounded_buffers,
                    &resolve,
                );
                let b_off = count_barriers(&off_plan);
                let b_on = count_barriers(&on_plan);
                assert!(
                    b_on <= b_off,
                    "{name} (dep={}): DAG must never emit more barriers ({b_on} > {b_off})",
                    dep as u8
                );
            }
        }

        // 200-trial randomized mixed-pass monotonicity check (buffers, textures, indirect,
        // Title, TitleBuffers, Aliasing, Required, RAW_BINDLESS, HARD_UNKNOWN).
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut total_off = 0usize;
        let mut total_on = 0usize;
        for trial in 0..200 {
            let dep = if trial % 2 == 0 {
                DependencyMode::Off
            } else {
                DependencyMode::Elide
            };
            FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(dep)));
            let mut dispatches = Vec::with_capacity(12);
            for i in 0..12 {
                let r_idx = (rng() as usize) % r_table.len();
                let is_tex = r_idx >= 8;
                let writes_tex = r_idx == 8 || r_idx == 10;
                let barrier = if i == 0 {
                    BarrierBefore::None
                } else {
                    match rng() % 8 {
                        0..=2 => BarrierBefore::None,
                        3..=4 => BarrierBefore::Title,
                        5 => BarrierBefore::TitleBuffers,
                        6 => BarrierBefore::Required,
                        _ => BarrierBefore::Aliasing,
                    }
                };
                let pipe = if (rng() & 1) == 0 { &p1 } else { &p2 };
                let mut d = mk(pipe, &r_table[r_idx], !is_tex, writes_tex, barrier);
                match rng() % 10 {
                    0 => {
                        // Indirect reading pool slot 2 or 3
                        let slot = 2 + ((rng() as usize) % 2);
                        d.indirect = Some((&pool, off(slot).cast_const()));
                    }
                    1 => {
                        d.heap_access.all_stages = 1;
                        d.heap_access.unbounded_buffers = true;
                    }
                    2 => {
                        d.heap_access.all_writes = true;
                        d.heap_access.heap_write_mask = baremetal_backend::backend::HEAP_WRITE_BUFFERS;
                    }
                    _ => {}
                }
                dispatches.push(d);
            }
            set_compute_wave_dag_for_test(Some(false));
            let (off_plan, _) = plan_with_mode(
                &metal,
                &dispatches,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                &resolve,
            );
            set_compute_wave_dag_for_test(Some(true));
            let (on_plan, _) = plan_with_mode(
                &metal,
                &dispatches,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                &resolve,
            );
            let b_off = count_barriers(&off_plan);
            let b_on = count_barriers(&on_plan);
            assert!(
                b_on <= b_off,
                "trial {trial}: DAG emitted more barriers than baseline ({b_on} > {b_off})"
            );
            total_off += b_off;
            total_on += b_on;
        }
        assert!(
            total_on < total_off,
            "randomized suite must exercise real DAG barrier reductions ({total_on} vs {total_off})"
        );
    }

    #[test]
    fn heap_unknown_readonly_and_nobounds_tex_shaders_collapse_without_dropping_write_hazards() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
                FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        FORCE_ALLOWLISTED_NOBOUNDS_COMPUTE.with(|c| c.set(Some(false)));

        let (mut p_nobounds_1, mut p_nobounds_2) = make_test_pipelines(&metal);
        // Simulate `list.rs::needs_bounds_check() == false` on texture-only / read-only shaders!
        p_nobounds_1.2 = false;
        p_nobounds_2.2 = false;
        let (p_checked_1, p_checked_2) = make_test_pipelines(&metal);

        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        let (non_pool_cbv, non_pool_base) = metal.host_buffer(4096).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off = |n: usize| unsafe { base.add(n * 256) };
        metal.write_buffer(&heap, 4, &pool, off(0), 64);
        metal.write_buffer(&heap, 5, &pool, off(1), 64);
        // Slot 6: non-pool / upload / stitched buffer (misses `resolve`).
        metal.write_buffer(&heap, 6, &non_pool_cbv, non_pool_base, 256);

        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        td.unordered_access = true;
        let tex0 = metal.create_texture(&td).unwrap();
        let tex1 = metal.create_texture(&td).unwrap();
        metal.write_texture(&heap, 0, &tex0, 0.0);
        metal.write_texture(&heap, 1, &tex1, 0.0);
        // Only `pool` is in `resolve`; `non_pool_cbv` intentionally misses `resolve`!
        let resolve = pool_resolver(&[&pool]);
        let non_pool_gpu = metal.gpu_address(&non_pool_cbv, non_pool_base);
        let non_pool_cbv_reads = [(non_pool_gpu, 65536u64)];

        let w_t0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_t0 = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_t1 = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let r_t1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let w_t0_and_ro_np = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 6, end: 7, writes: false, fragment: false, pool_pairs: false },
        ];
        let w_t1_and_ro_np = [
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 6, end: 7, writes: false, fragment: false, pool_pairs: false },
        ];
        let w_buf_pool = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        let w_buf_np = [HeapRange { start: 6, end: 7, writes: true, fragment: false, pool_pairs: false }];
        let ro_pool_pairs = [HeapRange { start: 4, end: 6, writes: false, fragment: false, pool_pairs: true }];
        let rw_pool_pairs = [HeapRange { start: 4, end: 6, writes: true, fragment: false, pool_pairs: true }];

        let mk = |pipe, ranges, buf_only, writes_tex, cbvs: &'static [(u64, u64)], barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: buf_only,
                writes_textures: writes_tex,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: cbvs,
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        // 1. Texture-only UAV shader with `d.pipeline.2 == false` (`needs_bounds_check() == false`)
        //    MUST NOT poison `HEAP_UNKNOWN` — interleaved pairs collapse from 3 barriers to 1!
        let tex_nobounds_pairs = [
            mk(&p_nobounds_1, &w_t0, false, true, &[], BarrierBefore::None),
            mk(&p_nobounds_2, &r_t0, false, false, &[], BarrierBefore::Title),
            mk(&p_nobounds_1, &w_t1, false, true, &[], BarrierBefore::Title),
            mk(&p_nobounds_2, &r_t1, false, false, &[], BarrierBefore::Title),
        ];
        let mut w_nb = Wave::default();
        assert_eq!(
            w_nb.add_with_aliasing_reason(&metal, &tex_nobounds_pairs[0], false, false, true, &resolve),
            Option::None
        );
        assert_eq!(w_nb.unknown & HEAP_UNKNOWN, 0, "texture-only UAV shader with !pipeline.2 must not set HEAP_UNKNOWN");

        // `plan_title_waves` also elides disjoint Title between two !pipeline.2 texture-only writers.
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));
        set_compute_wave_dag_for_test(Some(false));
        let disjoint_nb_tex = [
            mk(&p_nobounds_1, &w_t0, false, true, &[], BarrierBefore::None),
            mk(&p_nobounds_2, &w_t1, false, true, &[], BarrierBefore::Title),
        ];
        let (p_title_nb, _) = plan_with_mode(
            &metal,
            &disjoint_nb_tex,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_title_nb.active[1].1,
            BarrierBefore::None,
            "plan_title_waves must elide disjoint Title on !pipeline.2 texture-only UAV shaders"
        );

        // `plan_wave_dag` collapses interleaved !pipeline.2 texture pairs to 2 waves / 1 barrier!
        let nb_orig: Vec<usize> = tex_nobounds_pairs
            .iter()
            .map(|d| std::ptr::from_ref(d) as usize)
            .collect();
        set_compute_wave_dag_for_test(Some(true));
        let (p_dag_nb, _) = plan_with_mode(
            &metal,
            &tex_nobounds_pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_dag_nb.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            vec![nb_orig[0], nb_orig[2], nb_orig[1], nb_orig[3]]
        );
        assert_eq!(
            p_dag_nb.active.iter().map(|(_, b)| *b).collect::<Vec<_>>(),
            vec![BarrierBefore::None, BarrierBefore::None, BarrierBefore::Title, BarrierBefore::None]
        );

        // 2. Non-pool read-only root CBV AND non-pool read-only heap SRV degrade to
        //    `WHOLE_BUFFER_READ` (NOT `HEAP_UNKNOWN`): disjoint texture-only writers join, while
        //    a buffer writer STILL keeps its RAW and WAR barriers!
        let mut d_cbv_t0 = mk(&p_nobounds_1, &w_t0_and_ro_np, false, true, &[], BarrierBefore::None);
        d_cbv_t0.heap_access.root_cbv_reads = &non_pool_cbv_reads;
        let mut d_cbv_t1 = mk(&p_nobounds_2, &w_t1_and_ro_np, false, true, &[], BarrierBefore::Title);
        d_cbv_t1.heap_access.root_cbv_reads = &non_pool_cbv_reads;
        let mut w_cbv = Wave::default();
        assert_eq!(
            w_cbv.add_with_aliasing_reason(&metal, &d_cbv_t0, false, false, true, &resolve),
            Option::None
        );
        assert_eq!(w_cbv.unknown & HEAP_UNKNOWN, 0, "non-pool RO CBV/SRV must not poison HEAP_UNKNOWN");
        assert_ne!(w_cbv.unknown & WHOLE_BUFFER_READ, 0, "non-pool RO CBV/SRV must record WHOLE_BUFFER_READ");
        let tex_with_np_cbv = [d_cbv_t0, d_cbv_t1];
        let (p_np_tex, _) = plan_with_mode(
            &metal,
            &tex_with_np_cbv,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(
            p_np_tex.active[1].1,
            BarrierBefore::None,
            "pure texture writers sharing non-pool RO CBV/SRV must join without HEAP_UNKNOWN"
        );

        // Negative control: buffer writer -> non-pool RO CBV reader (RAW) and reverse (WAR) MUST keep barriers!
        let mut d_ro_cbv = mk(&p_checked_2, &r_t0, false, false, &[], BarrierBefore::Title);
        d_ro_cbv.heap_access.root_cbv_reads = &non_pool_cbv_reads;
        let buf_vs_np_cbv = [
            mk(&p_checked_1, &w_buf_pool, true, false, &[], BarrierBefore::None),
            d_ro_cbv,
            mk(&p_checked_1, &w_buf_pool, true, false, &[], BarrierBefore::Title),
        ];
        let (p_bnp, _) = plan_with_mode(
            &metal,
            &buf_vs_np_cbv,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        assert_eq!(p_bnp.active[1].1, BarrierBefore::Title, "buffer writer -> non-pool RO CBV RAW must keep barrier");
        assert_eq!(p_bnp.active[2].1, BarrierBefore::Title, "non-pool RO CBV -> buffer writer WAR must keep barrier");

        // 3. Read-only `pool_pairs` with `root_heap_views == None` degrades to `WHOLE_BUFFER_READ`,
        //    while writable `pool_pairs`, writable non-pool buffer, and unchecked `!pipeline.2`
        //    buffer UAV write ALL still fail closed to `HEAP_UNKNOWN`!
        let d_ro_pp = mk(&p_checked_1, &ro_pool_pairs, true, false, &[], BarrierBefore::None);
        let d_rw_pp = mk(&p_checked_1, &rw_pool_pairs, true, false, &[], BarrierBefore::None);
        let d_rw_np = mk(&p_checked_1, &w_buf_np, true, false, &[], BarrierBefore::None);
        let d_nb_buf_w = mk(&p_nobounds_1, &w_buf_pool, true, false, &[], BarrierBefore::None);

        let mut w = Wave::default();
        assert_eq!(w.add_with_aliasing_reason(&metal, &d_ro_pp, false, false, true, &resolve), Option::None);
        assert_eq!(w.unknown & HEAP_UNKNOWN, 0);
        assert_ne!(w.unknown & WHOLE_BUFFER_READ, 0);

        w.clear();
        assert_eq!(
            w.add_with_aliasing_reason(&metal, &d_rw_pp, false, false, true, &resolve),
            Some(HeapUnkReason::PoolPairs)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);

        w.clear();
        assert_eq!(
            w.add_with_aliasing_reason(&metal, &d_rw_np, false, false, true, &resolve),
            Some(HeapUnkReason::BufResolve)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);

        w.clear();
        assert_eq!(
            w.add_with_aliasing_reason(&metal, &d_nb_buf_w, false, false, true, &resolve),
            Some(HeapUnkReason::Bounds)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);
    }

    #[test]
    fn compute_wave_dag_clamped_pool_resolve_and_diag_subreasons() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        set_compute_wave_dag_for_test(Some(true));
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();

        // Two disjoint tracked linear pools (`wrap_title_memory` -> registered in `compute_pool_ranges`).
        let reg_a = crate::mem::Region::new(0x1_0000, Option::None).unwrap();
        let reg_b = crate::mem::Region::new(0x1_0000, Option::None).unwrap();
        let pool_a = metal.wrap_title_memory(reg_a.ptr, 0x1_0000).unwrap();
        let pool_b = metal.wrap_title_memory(reg_b.ptr, 0x1_0000).unwrap();
        // Untracked buffer (e.g. stitched / alias / host buffer, NOT in `compute_pool_ranges`).
        let (untracked, untracked_base) = metal.host_buffer(4096).unwrap();

        // SAFETY: `0xF000 < 0x1_0000` is inside `pool_a`.
        let near_end_a = unsafe { pool_a.base.add(0xF000) };
        // SAFETY: `0xF000 < 0x1_0000` is inside `pool_b`.
        let near_end_b = unsafe { pool_b.base.add(0xF000) };

        // Slot 0: raw UAV in `pool_a` with unbounded `u32::MAX` size (past pool end -> clamped).
        metal.write_buffer(&heap, 0, &pool_a, near_end_a, u32::MAX);
        // Slot 1: raw UAV in `pool_b` with page-oversized `0x2000` size (past pool end -> clamped).
        metal.write_buffer(&heap, 1, &pool_b, near_end_b, 0x2000);
        // Slot 2: typed buffer UAV in `pool_a` with oversized `0x2000` size (past pool end -> clamped).
        assert!(metal.write_typed_buffer(&heap, 2, &pool_a, near_end_a, 0x2000, Format::R32Uint, true));
        // Slot 3: raw UAV in untracked buffer -> must fail closed (`br_no_pool`).
        metal.write_buffer(&heap, 3, &untracked, untracked_base, 64);
        // Slot 4: typed buffer UAV in untracked buffer -> must fail closed (`br_no_pool`).
        assert!(metal.write_typed_buffer(&heap, 4, &untracked, untracked_base, 64, Format::R32Uint, true));
        // Slot 5: raw slot with high metadata bits (`> u32::MAX`) -> must fail closed (`br_meta_hi`).
        metal.write_buffer(&heap, 5, &pool_a, pool_a.base, 64);
        // SAFETY: slot 5 is live coherent shared heap memory owned by this test.
        unsafe {
            let p = heap.contents_ptr().add(5);
            let mut words = p.read();
            words[2] = u64::from(u32::MAX) + 1;
            p.write(words);
        }

        let mk = |pipe, ranges: &'static [HeapRange], reads_typed: bool, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: !reads_typed,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        const W_RAW_A: [HeapRange; 1] = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        const R_RAW_A: [HeapRange; 1] = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        const W_RAW_B: [HeapRange; 1] = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        const R_RAW_B: [HeapRange; 1] = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        const W_TYPED_A: [HeapRange; 1] = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];
        const W_UNTRACKED_RAW: [HeapRange; 1] = [HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false }];
        const W_UNTRACKED_TYPED: [HeapRange; 1] = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        const W_META_HI: [HeapRange; 1] = [HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false }];

        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);

        // 1. Oversized raw UAV in tracked linear pool resolves via `resolve_clamped` and counts `br_past_end`.
        let mut w = Wave::default();
        let mut diag = BufResolveDiag::default();
        let d_raw_a = mk(&p1, &W_RAW_A, false, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_raw_a, false, false, true, &resolve, Some(&mut diag)),
            Option::None
        );
        assert_eq!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 1, br_no_pool: 0 });
        w.finish();
        assert_eq!(
            w.intervals.writes,
            vec![(near_end_a as u64, (pool_a.base as u64) + 0x1_0000)]
        );

        // 2. Oversized typed buffer UAV in tracked linear pool resolves via `resolve_clamped` and counts `br_past_end`.
        w.clear();
        diag = BufResolveDiag::default();
        let d_typed_a = mk(&p1, &W_TYPED_A, true, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_typed_a, false, false, true, &resolve, Some(&mut diag)),
            Option::None
        );
        assert_eq!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 1, br_no_pool: 0 });

        // 3. Interleaved pairs across two disjoint linear pools with clamped UAVs collapse 3 -> 1 barrier!
        let pairs = [
            mk(&p1, &W_RAW_A, false, BarrierBefore::None),
            mk(&p2, &R_RAW_A, false, BarrierBefore::Title),
            mk(&p1, &W_RAW_B, false, BarrierBefore::Title),
            mk(&p2, &R_RAW_B, false, BarrierBefore::Title),
        ];
        let orig: Vec<usize> = pairs.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (planned, _) = plan_with_mode(
            &metal,
            &pairs,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            resolve,
        );
        assert_eq!(
            planned.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            vec![orig[0], orig[2], orig[1], orig[3]],
            "clamped linear-pool UAVs must unblock Wave DAG levelization"
        );
        assert_eq!(
            planned.active.iter().map(|(_, b)| *b).collect::<Vec<_>>(),
            vec![BarrierBefore::None, BarrierBefore::None, BarrierBefore::Title, BarrierBefore::None]
        );

        // 4. Negative controls: `br_no_pool` (untracked raw & typed) and `br_meta_hi` stay fail-closed!
        w.clear();
        diag = BufResolveDiag::default();
        let d_untracked_raw = mk(&p1, &W_UNTRACKED_RAW, false, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_untracked_raw, false, false, true, &resolve, Some(&mut diag)),
            Some(HeapUnkReason::BufResolve)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 0, br_no_pool: 1 });

        w.clear();
        diag = BufResolveDiag::default();
        let d_untracked_typed = mk(&p1, &W_UNTRACKED_TYPED, true, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_untracked_typed, false, false, true, &resolve, Some(&mut diag)),
            Some(HeapUnkReason::TypedResolve)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 0, br_no_pool: 1 });

        w.clear();
        diag = BufResolveDiag::default();
        let d_meta_hi = mk(&p1, &W_META_HI, false, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_meta_hi, false, false, true, &resolve, Some(&mut diag)),
            Some(HeapUnkReason::BufResolve)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 1, br_past_end: 0, br_no_pool: 0 });
    }

    #[test]
    fn compute_wave_dag_preserves_prewave_and_bypasses_disjoint_title_buffers() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::backend::{TitleBarrierTargets, TitleBarrierTargetsGuard};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        set_compute_wave_dag_for_test(Some(true));
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let (pool, base) = metal.host_buffer(65536).unwrap();
        // SAFETY: `base` backs `pool` for 65536 bytes.
        let off = |n: usize| unsafe { base.add(n * 256) };
        let gpu_range = |n: usize| {
            let lo = metal.gpu_address(&pool, off(n));
            (lo, lo + 64)
        };
        for slot in 0..6 {
            metal.write_buffer(&heap, slot, &pool, off(slot), 64);
        }
        let resolve = pool_resolver(&[&pool]);

        // Slots: 0 = A, 1 = B, 2 = C (unrelated target / disjoint RO buffer), 3 = D.
        let w_a = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let r_a = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let w_b = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        let r_b = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        let r_c = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        let r_a_w_d = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false },
        ];

        let mk = |pipe, ranges, raw_bindless, va_aliases, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: u8::from(raw_bindless),
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: raw_bindless,
                unbounded_textures: false,
                va_aliases,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };

        let assert_ordered_with_barrier = |planned: &PlannedPass<'_, '_>, first: usize, second: usize, label: &str| {
            let p_first = planned.active.iter().position(|(d, _)| std::ptr::from_ref(*d) as usize == first).expect(label);
            let p_second = planned.active.iter().position(|(d, _)| std::ptr::from_ref(*d) as usize == second).expect(label);
            assert!(p_first < p_second, "{label}: first must precede second");
            assert!(
                planned.active[p_first + 1..=p_second].iter().any(|(_, b)| b.is_set()),
                "{label}: must keep a barrier between first and second"
            );
        };

        // 1. Pre-wave preservation (`pre_wave[u] == pre_wave[v]`):
        //    Wave 0 has [0: writes A, 1: RAW_BINDLESS] (already barrier-free in pre-DAG wave 0),
        //    followed by [2: reads A] (Title), [3: writes B] (TitleBuffers([C])), [4: reads B] (Title).
        //    Without `pre_wave` preservation, `0 -> 1` would invent a false barrier inside wave 0!
        //    With `pre_wave` preservation, `0` and `1` stay at level 0 and `3` merges with them ->
        //    barriers collapse from 2 (after plan_title_waves) down to 1!
        let prewave_pass = [
            mk(&p1, &w_a, false, false, BarrierBefore::None),
            mk(&p2, &r_c, true, false, BarrierBefore::None),
            mk(&p2, &r_a, false, false, BarrierBefore::TitleBuffers),
            mk(&p1, &w_b, false, false, BarrierBefore::TitleBuffers),
            mk(&p2, &r_b, false, false, BarrierBefore::TitleBuffers),
        ];
        let pw_ptrs: Vec<usize> = prewave_pass.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let mut pw_targets = TitleBarrierTargets::default();
        pw_targets.push(pw_ptrs[2], &[gpu_range(0)]); // [A]
        pw_targets.push(pw_ptrs[3], &[gpu_range(2)]); // [C] (disjoint from A & B!)
        pw_targets.push(pw_ptrs[4], &[gpu_range(1)]); // [B]
        let _pw_guard = TitleBarrierTargetsGuard::enter(pw_targets);
        let (p_pw, _) = plan_with_mode(
            &metal,
            &prewave_pass,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        drop(_pw_guard);
        let pw_barriers = p_pw.active.iter().skip(1).filter(|(_, b)| b.is_set()).count();
        assert_eq!(pw_barriers, 1, "pre_wave preservation + TitleBuffers bypass must collapse epoch to 1 barrier");
        assert_ordered_with_barrier(&p_pw, pw_ptrs[0], pw_ptrs[2], "A RAW preserved");
        assert_ordered_with_barrier(&p_pw, pw_ptrs[3], pw_ptrs[4], "B RAW preserved");

        // 2. Cross-wave `TitleBuffers` targeted bypass (positive control):
        //    0 (writes A) -> 1 (reads A, writes D, TitleBuffers([A])) -> 2 (writes B, TitleBuffers([C]))
        //    -> 3 (reads B, RAW_BINDLESS, TitleBuffers([B])).
        //    Between 1 (writes D) and 3 (RAW_BINDLESS), only TitleBuffers([C]) and TitleBuffers([B])
        //    appear, both disjoint from D -> bypass 1 -> 3! Collapse 3 barriers -> 1 barrier:
        //    Level 0 = [0, 2], Level 1 = [1, 3].
        //    Note: `0 -> 3` STILL keeps an edge because TitleBuffers([A]) overlaps `0.writes = [A]`.
        let tb_pos = [
            mk(&p1, &w_a, false, false, BarrierBefore::None),
            mk(&p2, &r_a_w_d, false, false, BarrierBefore::TitleBuffers),
            mk(&p1, &w_b, false, false, BarrierBefore::TitleBuffers),
            mk(&p2, &r_b, true, false, BarrierBefore::TitleBuffers),
        ];
        let pos_ptrs: Vec<usize> = tb_pos.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let mut pos_targets = TitleBarrierTargets::default();
        pos_targets.push(pos_ptrs[1], &[gpu_range(0)]); // [A]
        pos_targets.push(pos_ptrs[2], &[gpu_range(2)]); // [C]
        pos_targets.push(pos_ptrs[3], &[gpu_range(1)]); // [B]
        let _pos_guard = TitleBarrierTargetsGuard::enter(pos_targets);
        let (p_pos, _) = plan_with_mode(
            &metal,
            &tb_pos,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        drop(_pos_guard);
        assert_eq!(
            p_pos.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            vec![pos_ptrs[0], pos_ptrs[2], pos_ptrs[1], pos_ptrs[3]],
            "disjoint cross-wave TitleBuffers must bypass false 1 -> 3 RAW_BINDLESS edge"
        );
        assert_eq!(
            p_pos.active.iter().skip(1).filter(|(_, b)| b.is_set()).count(),
            1
        );
        assert_ordered_with_barrier(&p_pos, pos_ptrs[0], pos_ptrs[1], "0 -> 1 RAW on A");
        assert_ordered_with_barrier(&p_pos, pos_ptrs[0], pos_ptrs[3], "0 -> 3 TitleBuffers([A]) RAW");
        assert_ordered_with_barrier(&p_pos, pos_ptrs[2], pos_ptrs[3], "2 -> 3 RAW on B");

        // 3. Negative control A (intervening TitleBuffers overlaps `1.writes = [D]`):
        //    Change `2`'s target from `[C]` to `[D]` -> MUST keep `1 -> 3` ordered with a barrier!
        let mut neg_d_targets = TitleBarrierTargets::default();
        neg_d_targets.push(pos_ptrs[1], &[gpu_range(0)]); // [A]
        neg_d_targets.push(pos_ptrs[2], &[gpu_range(3)]); // [D] overlaps 1.writes!
        neg_d_targets.push(pos_ptrs[3], &[gpu_range(1)]); // [B]
        let _neg_d_guard = TitleBarrierTargetsGuard::enter(neg_d_targets);
        let (p_neg_d, _) = plan_with_mode(
            &metal,
            &tb_pos,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        drop(_neg_d_guard);
        assert_ordered_with_barrier(&p_neg_d, pos_ptrs[1], pos_ptrs[3], "TitleBuffers([D]) must preserve 1 -> 3 RAW");

        // 4. Negative control B (untargeted `Title` barrier at `2`): MUST fail closed and keep `1 -> 3`!
        let tb_wild = [
            mk(&p1, &w_a, false, false, BarrierBefore::None),
            mk(&p2, &r_a_w_d, false, false, BarrierBefore::TitleBuffers),
            mk(&p1, &w_b, false, false, BarrierBefore::Title),
            mk(&p2, &r_b, true, false, BarrierBefore::TitleBuffers),
        ];
        let wild_ptrs: Vec<usize> = tb_wild.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let mut wild_targets = TitleBarrierTargets::default();
        wild_targets.push(wild_ptrs[1], &[gpu_range(0)]);
        wild_targets.push(wild_ptrs[3], &[gpu_range(1)]);
        let _wild_guard = TitleBarrierTargetsGuard::enter(wild_targets);
        let (p_wild, _) = plan_with_mode(
            &metal,
            &tb_wild,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        drop(_wild_guard);
        assert_ordered_with_barrier(&p_wild, wild_ptrs[1], wild_ptrs[3], "untargeted Title barrier must preserve 1 -> 3");

        // 5. Negative control C (`TitleBuffers` with missing/unregistered target or `va_aliases`):
        //    MUST fail closed and keep `1 -> 3`!
        let mut miss_targets = TitleBarrierTargets::default();
        miss_targets.push(pos_ptrs[1], &[gpu_range(0)]);
        // Omit `pos_ptrs[2]` -> unresolved TitleBuffers target!
        miss_targets.push(pos_ptrs[3], &[gpu_range(1)]);
        let _miss_guard = TitleBarrierTargetsGuard::enter(miss_targets);
        let (p_miss, _) = plan_with_mode(
            &metal,
            &tb_pos,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        drop(_miss_guard);
        assert_ordered_with_barrier(&p_miss, pos_ptrs[1], pos_ptrs[3], "unresolved TitleBuffers must fail closed");

        // 6. Negative control D (WAR: `RAW_BINDLESS` -> `writes B` with `TitleBuffers([B])`):
        //    Target `[B]` overlaps `next.writes = [B]`, so WAR barrier MUST stay!
        let tb_war = [
            mk(&p1, &w_a, false, false, BarrierBefore::None),
            mk(&p2, &r_a, true, false, BarrierBefore::TitleBuffers),
            mk(&p1, &w_b, false, false, BarrierBefore::TitleBuffers),
        ];
        let war_ptrs: Vec<usize> = tb_war.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let mut war_targets = TitleBarrierTargets::default();
        war_targets.push(war_ptrs[1], &[gpu_range(0)]);
        war_targets.push(war_ptrs[2], &[gpu_range(1)]); // [B] overlaps 2.writes!
        let _war_guard = TitleBarrierTargetsGuard::enter(war_targets);
        let (p_war, _) = plan_with_mode(
            &metal,
            &tb_war,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            &resolve,
        );
        drop(_war_guard);
        assert_ordered_with_barrier(&p_war, war_ptrs[1], war_ptrs[2], "TitleBuffers([B]) must preserve RAW_BINDLESS -> B WAR");
    }

    #[test]
    fn compute_wave_dag_tracks_stitched_title_spans_cross_representation_and_holes() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{Format, HeapKind, ResourceBackend};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_compute_wave_dag_for_test(Option::None);
                FORCE_DEPENDENCY_MODE.with(|c| c.set(Option::None));
            }
        }
        let _reset = Reset;
        set_compute_wave_dag_for_test(Some(true));
        FORCE_DEPENDENCY_MODE.with(|c| c.set(Some(DependencyMode::Elide)));

        let (p1, p2) = make_test_pipelines(&metal);
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();

        // Three physical 64 KiB pool regions (`pool_a`, `pool_b`, `pool_c`).
        const PAGE_64K: usize = 0x1_0000;
        let reg_a = crate::mem::Region::new(PAGE_64K, Option::None).unwrap();
        let reg_b = crate::mem::Region::new(PAGE_64K, Option::None).unwrap();
        let reg_c = crate::mem::Region::new(PAGE_64K, Option::None).unwrap();
        let pool_a = metal.wrap_title_memory(reg_a.ptr, PAGE_64K).unwrap();
        let pool_b = metal.wrap_title_memory(reg_b.ptr, PAGE_64K).unwrap();
        let pool_c = metal.wrap_title_memory(reg_c.ptr, PAGE_64K).unwrap();

        // Stitched buffer over `(pool_a[0..64K], pool_b[0..64K])` (2 pieces, 128 KiB total).
        let (stitched, stitched_base) = metal
            .wrap_title_span(
                PAGE_64K * 2,
                &[(0, reg_a.ptr, PAGE_64K), (PAGE_64K, reg_b.ptr, PAGE_64K)],
            )
            .unwrap();
        // Stitched buffer with an unmapped 64 KiB hole in `[64K..128K)`.
        let (holed, holed_base) = metal
            .wrap_title_span(
                PAGE_64K * 3,
                &[(0, reg_a.ptr, PAGE_64K), (PAGE_64K * 2, reg_b.ptr, PAGE_64K)],
            )
            .unwrap();

        // 1. Direct `PoolRanges` verification: full stitched span resolves to BOTH canonical backing spans.
        let stitched_gpu = metal.gpu_address(&stitched, stitched_base);
        let mut resolved = Vec::new();
        assert!(metal.compute_pool_ranges.for_each_resolved_clamped(
            stitched_gpu,
            (PAGE_64K * 2) as u64,
            |r| resolved.push(r),
        ));
        let span_a = (reg_a.ptr as u64)..((reg_a.ptr as u64) + PAGE_64K as u64);
        let span_b = (reg_b.ptr as u64)..((reg_b.ptr as u64) + PAGE_64K as u64);
        assert_eq!(resolved, vec![span_a.clone(), span_b.clone()]);
        // Single-piece slice still hits fast `resolve`; multi-piece returns `None` from `resolve`.
        assert_eq!(
            metal.compute_pool_ranges.resolve(stitched_gpu, PAGE_64K as u64),
            Some(span_a.clone())
        );
        assert_eq!(
            metal.compute_pool_ranges.resolve(stitched_gpu, (PAGE_64K * 2) as u64),
            Option::None
        );

        // Bind slots:
        // 0: stitched raw (full 128 KiB across pool_a + pool_b)
        // 1: pool_a linear raw (64 KiB)
        // 2: pool_b linear raw (64 KiB)
        // 3: pool_c linear raw (64 KiB, disjoint from stitched)
        // 4: stitched typed UAV (oversized `u32::MAX` across pool_a + pool_b)
        // 5: holed stitched raw (full 192 KiB across the unmapped [64K..128K) hole)
        // 6: holed stitched raw (first 64 KiB strictly inside mapped piece 0)
        metal.write_buffer(&heap, 0, &stitched, stitched_base, (PAGE_64K * 2) as u32);
        metal.write_buffer(&heap, 1, &pool_a, pool_a.base, PAGE_64K as u32);
        metal.write_buffer(&heap, 2, &pool_b, pool_b.base, PAGE_64K as u32);
        metal.write_buffer(&heap, 3, &pool_c, pool_c.base, PAGE_64K as u32);
        assert!(metal.write_typed_buffer(
            &heap,
            4,
            &stitched,
            stitched_base,
            u32::MAX,
            Format::R32Uint,
            true,
        ));
        metal.write_buffer(&heap, 5, &holed, holed_base, (PAGE_64K * 3) as u32);
        metal.write_buffer(&heap, 6, &holed, holed_base, PAGE_64K as u32);

        const W_STITCH: [HeapRange; 1] = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        const R_A: [HeapRange; 1] = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        const W_A: [HeapRange; 1] = [HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false }];
        const R_B: [HeapRange; 1] = [HeapRange { start: 2, end: 3, writes: false, fragment: false, pool_pairs: false }];
        const W_B: [HeapRange; 1] = [HeapRange { start: 2, end: 3, writes: true, fragment: false, pool_pairs: false }];
        const W_C: [HeapRange; 1] = [HeapRange { start: 3, end: 4, writes: true, fragment: false, pool_pairs: false }];
        const R_C: [HeapRange; 1] = [HeapRange { start: 3, end: 4, writes: false, fragment: false, pool_pairs: false }];
        const W_STITCH_TYPED: [HeapRange; 1] = [HeapRange { start: 4, end: 5, writes: true, fragment: false, pool_pairs: false }];
        const W_HOLED_ALL: [HeapRange; 1] = [HeapRange { start: 5, end: 6, writes: true, fragment: false, pool_pairs: false }];
        const W_HOLED_P0: [HeapRange; 1] = [HeapRange { start: 6, end: 7, writes: true, fragment: false, pool_pairs: false }];

        let mk = |pipe, ranges: &'static [HeapRange], reads_typed: bool, barrier| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: !reads_typed,
                writes_textures: false,
                reads_typed_buffers: reads_typed,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: barrier,
        };
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);

        // Exact multi-piece stitched raw UAV resolves cleanly with zero `br_past_end` and zero `br_no_pool`.
        let mut w = Wave::default();
        let mut diag = BufResolveDiag::default();
        let d_w_stitch = mk(&p1, &W_STITCH, false, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_w_stitch, false, false, true, &resolve, Some(&mut diag)),
            Option::None
        );
        assert_eq!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 0, br_no_pool: 0 });
        w.finish();

        // Oversized typed UAV on stitched buffer resolves via clamped path and counts `br_past_end: 1`.
        let mut w_typed = Wave::default();
        diag = BufResolveDiag::default();
        let d_w_stitch_typed = mk(&p1, &W_STITCH_TYPED, true, BarrierBefore::None);
        assert_eq!(
            w_typed.add_with_aliasing_diag(&metal, &d_w_stitch_typed, false, false, true, &resolve, Some(&mut diag)),
            Option::None
        );
        assert_eq!(w_typed.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 1, br_no_pool: 0 });

        // 2. Cross-representation hazard detection: writing stitched `(pool_a, pool_b)` MUST
        //    conflict (keep barrier) with linear reads/writes on BOTH `pool_a` AND `pool_b`!
        for (label, second_range) in [
            ("RAW pool_a", &R_A as &[HeapRange]),
            ("WAW pool_a", &W_A as &[HeapRange]),
            ("RAW pool_b", &R_B as &[HeapRange]),
            ("WAW pool_b", &W_B as &[HeapRange]),
        ] {
            let pair = [
                mk(&p1, &W_STITCH, false, BarrierBefore::None),
                mk(&p2, second_range, false, BarrierBefore::Title),
            ];
            let (planned, _) = plan_with_mode(
                &metal,
                &pair,
                true,
                true,
                DependencyMode::Elide,
                dispatch_unbounded_buffers,
                resolve,
            );
            assert!(
                planned.active[1].1.is_set(),
                "{label}: stitched write must conflict with linear pool access"
            );
        }

        // 3. Disjoint wave collapse in `plan_wave_dag`:
        //    `[W_stitched(A,B), R_pool_b (Title), W_pool_c (Title), R_pool_c (Title)]`
        //    -> Level 0: `[W_stitched, W_pool_c]`, Level 1: `[R_pool_b, R_pool_c]` (3 -> 1 barrier!).
        let interleaved = [
            mk(&p1, &W_STITCH, false, BarrierBefore::None),
            mk(&p2, &R_B, false, BarrierBefore::Title),
            mk(&p1, &W_C, false, BarrierBefore::Title),
            mk(&p2, &R_C, false, BarrierBefore::Title),
        ];
        let orig: Vec<usize> = interleaved.iter().map(|d| std::ptr::from_ref(d) as usize).collect();
        let (planned, _) = plan_with_mode(
            &metal,
            &interleaved,
            true,
            true,
            DependencyMode::Elide,
            dispatch_unbounded_buffers,
            resolve,
        );
        assert_eq!(
            planned.active.iter().map(|(d, _)| std::ptr::from_ref(*d) as usize).collect::<Vec<_>>(),
            vec![orig[0], orig[2], orig[1], orig[3]],
            "stitched UAV over (pool_a, pool_b) must levelize alongside disjoint pool_c"
        );
        assert_eq!(
            planned.active.iter().map(|(_, b)| *b).collect::<Vec<_>>(),
            vec![BarrierBefore::None, BarrierBefore::None, BarrierBefore::Title, BarrierBefore::None]
        );

        // 4. Stitched buffer with an unmapped hole MUST fail closed (`HEAP_UNKNOWN`, `br_no_pool: 1`)
        //    when accessed across the hole, while strictly mapped piece 0 resolves cleanly.
        w.clear();
        diag = BufResolveDiag::default();
        let d_holed_all = mk(&p1, &W_HOLED_ALL, false, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_holed_all, false, false, true, &resolve, Some(&mut diag)),
            Some(HeapUnkReason::BufResolve)
        );
        assert_ne!(w.unknown & HEAP_UNKNOWN, 0);
        assert_eq!(diag, BufResolveDiag { br_meta_hi: 0, br_past_end: 0, br_no_pool: 1 });

        w.clear();
        diag = BufResolveDiag::default();
        let d_holed_p0 = mk(&p1, &W_HOLED_P0, false, BarrierBefore::None);
        assert_eq!(
            w.add_with_aliasing_diag(&metal, &d_holed_p0, false, false, true, &resolve, Some(&mut diag)),
            Option::None
        );
        assert_eq!(w.unknown & HEAP_UNKNOWN, 0);

        // 5. Dropping the stitched `Buffer` removes its entry from `PoolRanges`.
        drop(stitched);
        resolved.clear();
        assert!(!metal.compute_pool_ranges.for_each_resolved_clamped(
            stitched_gpu,
            (PAGE_64K * 2) as u64,
            |r| resolved.push(r),
        ));
        assert!(resolved.is_empty());
        assert_eq!(
            metal.compute_pool_ranges.resolve(stitched_gpu, PAGE_64K as u64),
            Option::None
        );
    }
}
