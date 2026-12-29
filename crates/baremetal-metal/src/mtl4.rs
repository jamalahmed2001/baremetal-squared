//! Opt-in Metal 4 (`MTL4`) unified compute+blit submission (`BAREMETAL_METAL4=1`, default off).
//!
//! When unset/`0`, the Metal 3 path is untouched. Creation fail-closes to Metal 3 after one warning.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use baremetal_core::fast_hash::{HashMap as FastMap, HashSet as FastSet};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::*;

use crate::metal::{Metal, Queue};

/// Matches `bind_root_compute_into` buffer slots in `gfx.rs`.
pub(crate) const HEAP_SLOT: [usize; 2] = [0, 1];
pub(crate) const ARGUMENT_BUFFER: usize = 2;

const ALLOCATOR_RING: usize = 64;
/// Per-allocator-slot TLAB partition. Each slot exclusively owns this many bytes of `tlab`
/// (demand-paged shared memory; 2 MiB avoids mid-frame TLAB splits on draw-heavy coalesced CBs).
const SLOT_TLAB_BYTES: usize = 2 * 1024 * 1024;
/// Minimum size of an on-demand per-slot overflow buffer when a huge pass exceeds `SLOT_TLAB_BYTES`.
const OVERFLOW_TLAB_MIN_BYTES: usize = 4 * 1024 * 1024;
/// `ALLOCATOR_RING` × `SLOT_TLAB_BYTES` — one partition per allocator slot (no wrap-around).
const TLAB_BYTES: usize = ALLOCATOR_RING * SLOT_TLAB_BYTES;
const TLAB_ALIGN: usize = 16;

/// `BMVI_ALLOC_HEAL_MS`: milliseconds of zero completion progress with the allocator ring
/// exhausted before the oldest in-flight submission's owed events are paid from the CPU
/// (0 disables). macOS kills a queue workload that waits longer than the system allows
/// (`MTL4CommandQueueErrorTimeout`, observed at ~508 ms), so this must stay far below it.
/// 12 ms by default.
fn alloc_heal_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("BMVI_ALLOC_HEAL_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12)
    })
}
/// Default pass cap before flushing an open batched Metal 4 command buffer (matches Metal 3 coalesce).
pub(crate) const OPEN_BATCH_MAX_PASSES: usize = 160;
/// Minimum remaining primary TLAB headroom required to keep appending into an open batched CB.
/// Any single pass exceeding remaining headroom still succeeds via `tlab_alloc_or_overflow`.
pub(crate) const OPEN_BATCH_MIN_TLAB_BYTES: usize = 64 * 1024;
/// Default idle delay (µs) before the watchdog auto-flushes an open batched CB when CPU is idle.
/// Tuned to 800 µs (v768a proved 3.5 ms unconditionally added ~9 ms of GPU watchdog bubble on `wd_idle`).
const DEFAULT_BATCH_WAIT_US: u64 = 800;
/// Idle delay (µs) while the CPU is actively submitting mid-frame (no `owed_fills`), letting
/// 1–3 ms CPU prep gaps coalesce into the same Metal 4 CB instead of triggering `wd_idle`.
const OPEN_BATCH_ACTIVE_WAIT_US: u64 = 3_500;
/// Monotonic recency window (µs) used by `is_cpu_submitting_recently` to classify mid-frame
/// CPU prep gaps as active submitting while keeping paused/idle frames on the 800 µs fast flush.
const OPEN_BATCH_ACTIVITY_WINDOW_US: u64 = 3_500;
/// Max wall-clock age before the background watchdog auto-flushes an open batched CB.
const OPEN_BATCH_MAX_AGE_US: u64 = 10_000;
/// Tight bounded idle/age caps (µs) when an open batched CB carries `owed_fills` (`WriteValue`),
/// avoiding multi-ms GPU idle bubbles while coalescing back-to-back submits (`WaitForMemory`/
/// `ValueWait`/`wait`/`present`/`bvh` already call `flush_mtl4_open_batches_now()` at 0 µs).
const OPEN_BATCH_OWED_FILL_WAIT_US: u64 = 500;
const OPEN_BATCH_OWED_FILL_MAX_AGE_US: u64 = 2_500;
/// Tight bounded caps (µs) for `owed_fills` batches when CPU is actively submitting mid-frame.
const OPEN_BATCH_ACTIVE_OWED_FILL_WAIT_US: u64 = 2_500;
const OPEN_BATCH_ACTIVE_OWED_FILL_MAX_AGE_US: u64 = 6_000;
/// Idle threshold (µs) before a CPU `completed(&fence)` poller auto-flushes an open batched CB
/// carrying a pending signal for that fence.
pub(crate) const OPEN_BATCH_POLL_STALE_US: u64 = 500;
/// Prune dead (`Alive == false`) allocations from sticky `extra_set` when entries reach this
/// safety cap even if `evicted_gen` did not bump.
const EXTRA_SET_PRUNE_THRESHOLD: usize = 1024;
/// Static 48-byte buffer holding `[0u16, 1u16, 2u16]` at 16-byte offsets for `UNIFORMS` index-type binding.
const INDEX_TYPE_CONST_STRIDE: usize = 16;
const INDEX_TYPE_CONST_BYTES: usize = 3 * INDEX_TYPE_CONST_STRIDE;

/// `MTLStageDispatch | MTLStageBlit` — stages an MTL4 compute encoder can encode.
const STAGE_DISPATCH_BLIT: MTLStages = MTLStages(MTLStages::Dispatch.0 | MTLStages::Blit.0);
#[allow(dead_code)]
pub(crate) const STAGE_VERTEX: u64 = MTLStages::Vertex.0 as u64;
pub(crate) const STAGE_FRAGMENT: u64 = MTLStages::Fragment.0 as u64;
#[allow(dead_code)]
pub(crate) const STAGE_TILE: u64 = MTLStages::Tile.0 as u64;
#[allow(dead_code)]
pub(crate) const STAGE_OBJECT: u64 = MTLStages::Object.0 as u64;
#[allow(dead_code)]
pub(crate) const STAGE_MESH: u64 = MTLStages::Mesh.0 as u64;
pub(crate) const STAGE_DISPATCH: u64 = MTLStages::Dispatch.0 as u64;
pub(crate) const STAGE_BLIT: u64 = MTLStages::Blit.0 as u64;
#[allow(dead_code)]
pub(crate) const STAGE_RENDER_PRODUCERS: u64 = STAGE_VERTEX | STAGE_OBJECT | STAGE_MESH;
// Exclude `STAGE_TILE`: title uses no Metal tile shaders, and `STAGE_TILE` + `ResourceAlias`
// across 150+ render passes/frame caused a 5x outdoor GPU regression (v764c vs v764f).
pub(crate) const STAGE_RENDER_ALL: u64 = STAGE_RENDER_PRODUCERS | STAGE_FRAGMENT;
pub(crate) const STAGE_ALL_UNIFIED: u64 = STAGE_DISPATCH | STAGE_BLIT;
pub(crate) const STAGE_ALL_UNIFIED_RENDER: u64 = STAGE_ALL_UNIFIED | STAGE_RENDER_ALL;
/// `MTLStageMachineLearning` (`1 << 30`, macOS 26 SDK `MTLCommandEncoder.h`).
pub(crate) const STAGE_MACHINE_LEARNING: u64 = 1u64 << 30;
pub(crate) const STAGE_ALL_WITH_ML: u64 = STAGE_ALL_UNIFIED_RENDER | STAGE_MACHINE_LEARNING;

type FeedbackTrampoline = unsafe extern "C" fn(*mut c_void, bool, f64, f64);

static MTL4_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static MTL4_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// Queue barriers whose producer included `STAGE_DISPATCH` and emitted `ResourceAlias`.
static DISPATCH_ALIAS_QUEUE_BARRIERS: AtomicU64 = AtomicU64::new(0);

/// How many compute-producer queue barriers used `Device | ResourceAlias` (test / diagnostics).
#[cfg(test)]
pub(crate) fn dispatch_alias_queue_barriers_for_test() -> u64 {
    DISPATCH_ALIAS_QUEUE_BARRIERS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn clear_dispatch_alias_queue_barriers_for_test() {
    DISPATCH_ALIAS_QUEUE_BARRIERS.store(0, Ordering::Relaxed);
}
static MTL4_FALLBACK_REASONS: std::sync::Mutex<
    Option<std::collections::BTreeMap<&'static str, u64>>,
> = std::sync::Mutex::new(None);
static MTL4_FIRST_LOG: AtomicBool = AtomicBool::new(false);
static MTL4_UNAVAILABLE_LOG: AtomicBool = AtomicBool::new(false);

/// Why an `OpenBatch` was committed (lock-free diagnostic counters, zero hot-path overhead).
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlushReason {
    Wait = 0, PassCap, Tlab, CrossQueue, WatchdogIdle, WatchdogAge, CompletedPoll,
    FlushNow, FlushBlit, Present, ZeroPass, SignalEvent, CpuWait, M3Fallback, Other,
}
impl FlushReason {
    const COUNT: usize = 15;
    const NAMES: [&'static str; Self::COUNT] = [
        "wait", "pass_cap", "tlab", "xq", "wd_idle", "wd_age", "poll",
        "flush_now", "blit", "present", "zpass", "sig_ev", "cpu_wait", "m3", "other",
    ];
}

static MTL4_FLUSH_REASONS: [AtomicU64; FlushReason::COUNT] = [const { AtomicU64::new(0) }; FlushReason::COUNT];
static MTL4_BATCH_PASSES_SUM: AtomicU64 = AtomicU64::new(0);
static MTL4_BATCH_SUBMITS_SUM: AtomicU64 = AtomicU64::new(0);
static MTL4_FLUSH_LAST_LOG_BUCKET: AtomicU64 = AtomicU64::new(0);

/// Records one committed `OpenBatch` flush reason and logs a one-line breakdown every 256 frames
/// (every 64 frames when `BAREMETAL_TRACE_GPU_FAILS=1`).
pub(crate) fn note_mtl4_flush(reason: FlushReason, passes: usize, submits: usize, trace_fails: bool) {
    MTL4_FLUSH_REASONS[reason as usize].fetch_add(1, Ordering::Relaxed);
    MTL4_BATCH_PASSES_SUM.fetch_add(passes as u64, Ordering::Relaxed);
    MTL4_BATCH_SUBMITS_SUM.fetch_add(submits as u64, Ordering::Relaxed);
    let epoch = crate::metal::frame_epoch();
    let bucket = epoch / if trace_fails { 64 } else { 256 };
    let prev = MTL4_FLUSH_LAST_LOG_BUCKET.load(Ordering::Relaxed);
    if bucket == 0 || bucket <= prev
        || MTL4_FLUSH_LAST_LOG_BUCKET.compare_exchange(prev, bucket, Ordering::Relaxed, Ordering::Relaxed).is_err()
    {
        return;
    }
    let counts: [u64; FlushReason::COUNT] = std::array::from_fn(|i| MTL4_FLUSH_REASONS[i].load(Ordering::Relaxed));
    let total: u64 = counts.iter().sum();
    let denom = total.max(1) as f64;
    let reasons: Vec<String> = FlushReason::NAMES.iter().zip(counts)
        .filter(|&(_, n)| n > 0).map(|(k, n)| format!("{k}={n}")).collect();
    tracing::info!(
        frame = epoch, commits = total,
        avg_submits = format_args!("{:.2}", MTL4_BATCH_SUBMITS_SUM.load(Ordering::Relaxed) as f64 / denom),
        avg_passes = format_args!("{:.1}", MTL4_BATCH_PASSES_SUM.load(Ordering::Relaxed) as f64 / denom),
        reasons = %reasons.join(" "), "metal4: open-batch flush summary"
    );
}

#[cfg(test)]
pub(crate) fn flush_reason_count(reason: FlushReason) -> u64 {
    MTL4_FLUSH_REASONS[reason as usize].load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static FORCE_MTL4: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_RENDER: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_BATCH: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_BATCH_KEEP_FILLS: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_BLIT_COALESCE: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_HOIST_RENDER_GATES: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_RENDER_DISJOINT_DEFER: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_INLINE_COLOR_CLEARS: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_ALIAS_VISIBILITY: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_MTL4_ROOT_SLOT_PATCH: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test override for `BAREMETAL_METAL_CONCURRENT_RUN` (OnceLock is process-latched).
    static FORCE_METAL_CONCURRENT_RUN: Cell<Option<usize>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_mtl4_for_test(on: Option<bool>) {
    FORCE_MTL4.with(|c| c.set(on));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_mtl4_render_for_test(on: Option<bool>) {
    FORCE_MTL4_RENDER.with(|c| c.set(on));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_mtl4_batch_for_test(on: Option<bool>) {
    FORCE_MTL4_BATCH.with(|c| c.set(on));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_mtl4_batch_keep_fills_for_test(on: Option<bool>) {
    FORCE_MTL4_BATCH_KEEP_FILLS.with(|c| c.set(on));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_mtl4_hoist_render_gates_for_test(on: Option<bool>) {
    FORCE_MTL4_HOIST_RENDER_GATES.with(|c| c.set(on));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_mtl4_render_disjoint_defer_for_test(on: Option<bool>) {
    FORCE_MTL4_RENDER_DISJOINT_DEFER.with(|c| c.set(on));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_mtl4_inline_color_clears_for_test(on: Option<bool>) {
    FORCE_MTL4_INLINE_COLOR_CLEARS.with(|c| c.set(on));
}

#[cfg(test)]
pub(crate) fn set_mtl4_alias_visibility_for_test(on: Option<bool>) {
    FORCE_MTL4_ALIAS_VISIBILITY.with(|c| c.set(on));
}

#[cfg(test)]
pub(crate) fn set_mtl4_root_slot_patch_for_test(on: Option<bool>) {
    FORCE_MTL4_ROOT_SLOT_PATCH.with(|c| c.set(on));
}

#[cfg(test)]
pub(crate) fn set_metal_concurrent_run_for_test(min: Option<usize>) {
    FORCE_METAL_CONCURRENT_RUN.with(|c| c.set(min));
}

/// `BAREMETAL_MTL4_ROOT_SLOT_PATCH`: when heaps + table identity are unchanged and only root
/// bytes differ, patch the live TLAB backing the ARGUMENT_BUFFER slot instead of a full TLAB
/// rewrite. Default ON; `"0"` is an exact no-op of today's full-rebuild miss path.
pub(crate) fn mtl4_root_slot_patch_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_ROOT_SLOT_PATCH.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| match std::env::var("BAREMETAL_MTL4_ROOT_SLOT_PATCH").ok().as_deref()
    {
        Some("0") => Some(false),
        Some("1") => Some(true),
        _ => None,
    });
    ov.unwrap_or(true)
}

/// Lifetime + per-frame counters for root argument-table slot-patch vs full TLAB rebuild.
static ROOT_SLOT_PATCH_TOTAL: AtomicU64 = AtomicU64::new(0);
static ROOT_FULL_REBUILD_TOTAL: AtomicU64 = AtomicU64::new(0);
static ROOT_SLOT_PATCH_FRAME: AtomicU64 = AtomicU64::new(0);
static ROOT_FULL_REBUILD_FRAME: AtomicU64 = AtomicU64::new(0);
static ROOT_BIND_STATS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static ROOT_BIND_STATS_LOGGED: AtomicBool = AtomicBool::new(false);

#[inline]
fn roll_root_bind_frame_counters() {
    let epoch = crate::metal::frame_epoch();
    let prev = ROOT_BIND_STATS_FRAME.load(Ordering::Relaxed);
    if prev != epoch {
        ROOT_BIND_STATS_FRAME.store(epoch, Ordering::Relaxed);
        ROOT_SLOT_PATCH_FRAME.store(0, Ordering::Relaxed);
        ROOT_FULL_REBUILD_FRAME.store(0, Ordering::Relaxed);
    }
}

#[inline]
fn note_root_slot_patch() {
    roll_root_bind_frame_counters();
    ROOT_SLOT_PATCH_TOTAL.fetch_add(1, Ordering::Relaxed);
    ROOT_SLOT_PATCH_FRAME.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn note_root_full_rebuild() {
    roll_root_bind_frame_counters();
    ROOT_FULL_REBUILD_TOTAL.fetch_add(1, Ordering::Relaxed);
    ROOT_FULL_REBUILD_FRAME.fetch_add(1, Ordering::Relaxed);
}

/// One log line per run with lifetime slot-patch vs full-rebuild counts (prep/execute watch).
pub(crate) fn log_root_bind_slot_stats_once() {
    if ROOT_BIND_STATS_LOGGED
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let slot_patch = ROOT_SLOT_PATCH_TOTAL.load(Ordering::Relaxed);
    let full_rebuild = ROOT_FULL_REBUILD_TOTAL.load(Ordering::Relaxed);
    let frame_patch = ROOT_SLOT_PATCH_FRAME.load(Ordering::Relaxed);
    let frame_rebuild = ROOT_FULL_REBUILD_FRAME.load(Ordering::Relaxed);
    tracing::info!(
        slot_patch,
        full_rebuild,
        frame_slot_patch = frame_patch,
        frame_full_rebuild = frame_rebuild,
        "metal4: root argument-table slot-patch vs full-rebuild"
    );
    // Same once-per-run site: flight-machinery serial cut counters (unaccounted_union / cb_stall).
    crate::gfx::log_serial_cut_stats_once();
}

/// Lifetime `(slot_patch, full_rebuild)` counters (tests / host frame rollup).
pub(crate) fn root_bind_slot_stats() -> (u64, u64) {
    (
        ROOT_SLOT_PATCH_TOTAL.load(Ordering::Relaxed),
        ROOT_FULL_REBUILD_TOTAL.load(Ordering::Relaxed),
    )
}

/// This-frame `(slot_patch, full_rebuild)` counters (reset on `frame_epoch` change).
pub(crate) fn root_bind_slot_stats_frame() -> (u64, u64) {
    roll_root_bind_frame_counters();
    (
        ROOT_SLOT_PATCH_FRAME.load(Ordering::Relaxed),
        ROOT_FULL_REBUILD_FRAME.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) fn clear_root_bind_slot_stats_for_test() {
    ROOT_SLOT_PATCH_TOTAL.store(0, Ordering::Relaxed);
    ROOT_FULL_REBUILD_TOTAL.store(0, Ordering::Relaxed);
    ROOT_SLOT_PATCH_FRAME.store(0, Ordering::Relaxed);
    ROOT_FULL_REBUILD_FRAME.store(0, Ordering::Relaxed);
    ROOT_BIND_STATS_FRAME.store(u64::MAX, Ordering::Relaxed);
    ROOT_BIND_STATS_LOGGED.store(false, Ordering::Relaxed);
}

/// `BAREMETAL_METAL_CONCURRENT_RUN` (default 128; `0` off): WinMac long-run concurrent overlap.
pub(crate) fn metal_concurrent_run_min() -> usize {
    #[cfg(test)]
    {
        if let Some(v) = FORCE_METAL_CONCURRENT_RUN.with(|c| c.get()) {
            return v;
        }
    }
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| match std::env::var("BAREMETAL_METAL_CONCURRENT_RUN") {
        Ok(s) => s.parse().unwrap_or(128),
        Err(_) => 128,
    })
}

#[inline]
pub(crate) fn metal_concurrent_run_applies(active_len: usize) -> bool {
    let min = metal_concurrent_run_min();
    min > 0 && active_len >= min
}

/// Times a long concurrent-run kept today's barrier because independence was unproven
/// (per-pixel SPECKLE fail-closed: UAV write not proven ordered before a sample).
static CONCURRENT_RUN_UNPROVEN_KEPT: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn concurrent_run_unproven_kept_for_test() -> u64 {
    CONCURRENT_RUN_UNPROVEN_KEPT.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn clear_concurrent_run_unproven_kept_for_test() {
    CONCURRENT_RUN_UNPROVEN_KEPT.store(0, Ordering::Relaxed);
}

/// Fail closed: barrier unless concurrent-run applies and independence is proven.
/// Unproven texture independence must keep today's barrier (ordered sample); proven drops it.
#[inline]
pub(crate) fn metal_concurrent_run_needs_barrier(
    active_len: usize,
    proven_independent: bool,
) -> bool {
    let applies = metal_concurrent_run_applies(active_len);
    let need = !(applies && proven_independent);
    if need && applies && !proven_independent {
        CONCURRENT_RUN_UNPROVEN_KEPT.fetch_add(1, Ordering::Relaxed);
    }
    need
}

#[link(name = "baremetal_mtl4_shim", kind = "static")]
unsafe extern "C" {
    fn bm_mtl4_available(device: *mut c_void) -> bool;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_new_command_queue(device: *mut c_void) -> *mut c_void;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_new_command_allocator(device: *mut c_void) -> *mut c_void;
    #[allow(dead_code)]
    fn bm_mtl4_new_command_buffer(device: *mut c_void) -> *mut c_void;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_new_argument_table(
        device: *mut c_void,
        max_buffers: u64,
        max_textures: u64,
    ) -> *mut c_void;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_release(obj: *mut c_void);
    fn bm_mtl4_allocator_reset(allocator: *mut c_void);
    fn bm_mtl4_queue_add_residency_set(mtl4_queue: *mut c_void, residency_set: *mut c_void);
    #[allow(dead_code)]
    fn bm_mtl4_queue_remove_residency_set(mtl4_queue: *mut c_void, residency_set: *mut c_void);
    fn bm_mtl4_queue_wait_event(mtl4_queue: *mut c_void, event: *mut c_void, value: u64);
    fn bm_mtl4_queue_signal_event(mtl4_queue: *mut c_void, event: *mut c_void, value: u64);
    fn bm_mtl4_queue_wait_drawable(mtl4_queue: *mut c_void, drawable: *mut c_void);
    fn bm_mtl4_queue_signal_drawable(mtl4_queue: *mut c_void, drawable: *mut c_void);
    fn bm_mtl4_drawable_present(drawable: *mut c_void);
    fn bm_mtl4_drawable_present_at_time(drawable: *mut c_void, at: f64);
    fn bm_mtl4_cb_begin(command_buffer: *mut c_void, allocator: *mut c_void);
    fn bm_mtl4_cb_end(command_buffer: *mut c_void);
    fn bm_mtl4_cb_use_residency_set(command_buffer: *mut c_void, residency_set: *mut c_void);
    fn bm_mtl4_cb_compute_encoder(command_buffer: *mut c_void) -> *mut c_void;
    fn bm_mtl4_cb_render_encoder(command_buffer: *mut c_void, rpd: *mut c_void) -> *mut c_void;
    fn bm_mtl4_commit(mtl4_queue: *mut c_void, command_buffer: *mut c_void);
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_commit_batch_with_feedback(
        mtl4_queue: *mut c_void,
        command_buffers: *const *mut c_void,
        count: u64,
        shared_event: *mut c_void,
        value: u64,
        on_complete: Option<FeedbackTrampoline>,
        ctx: *mut c_void,
    );
    fn bm_mtl4_commit_with_feedback(
        mtl4_queue: *mut c_void,
        command_buffer: *mut c_void,
        shared_event: *mut c_void,
        value: u64,
        on_complete: Option<FeedbackTrampoline>,
        ctx: *mut c_void,
    );
    fn bm_mtl4_commit_with_completion(
        mtl4_queue: *mut c_void,
        command_buffer: *mut c_void,
        shared_event: *mut c_void,
        value: u64,
    );
    fn bm_mtl4_enc_end(encoder: *mut c_void);
    fn bm_mtl4_enc_set_pipeline(encoder: *mut c_void, pso: *mut c_void);
    fn bm_mtl4_enc_set_argument_table(encoder: *mut c_void, table: *mut c_void);
    fn bm_mtl4_enc_dispatch_threadgroups(
        encoder: *mut c_void,
        gx: u64,
        gy: u64,
        gz: u64,
        tx: u64,
        ty: u64,
        tz: u64,
    );
    fn bm_mtl4_enc_dispatch_threads(
        encoder: *mut c_void,
        gx: u64,
        gy: u64,
        gz: u64,
        tx: u64,
        ty: u64,
        tz: u64,
    );
    fn bm_mtl4_enc_dispatch_threadgroups_indirect(
        encoder: *mut c_void,
        indirect_gpu_address: u64,
        tx: u64,
        ty: u64,
        tz: u64,
    );
    fn bm_mtl4_enc_barrier(encoder: *mut c_void, after: u64, before: u64, visibility: u64);
    fn bm_mtl4_enc_queue_barrier(
        encoder: *mut c_void,
        after_queue_stages: u64,
        before_stages: u64,
        visibility: u64,
    );
    fn bm_mtl4_enc_producer_barrier(
        encoder: *mut c_void,
        after_stages: u64,
        before_queue_stages: u64,
        visibility: u64,
    );
    fn bm_mtl4_fx_temporal_supported(device: *mut c_void) -> bool;
    fn bm_mtl4_new_compiler(device: *mut c_void) -> *mut c_void;
    fn bm_mtl4_new_temporal_scaler(
        device: *mut c_void,
        compiler: *mut c_void,
        desc: *mut c_void,
    ) -> *mut c_void;
    fn bm_mtl4_temporal_scaler_encode(scaler: *mut c_void, command_buffer: *mut c_void);
    fn bm_mtl4_enc_fill_buffer(
        encoder: *mut c_void,
        buffer: *mut c_void,
        offset: u64,
        length: u64,
        value: u8,
    );
    fn bm_mtl4_enc_copy_buffer(
        encoder: *mut c_void,
        src: *mut c_void,
        src_off: u64,
        dst: *mut c_void,
        dst_off: u64,
        size: u64,
    );
    fn bm_mtl4_arg_set_address(table: *mut c_void, gpu_address: u64, index: u64);
    fn bm_mtl4_arg_set_texture(table: *mut c_void, texture: *mut c_void, index: u64);
    #[allow(dead_code)]
    fn bm_mtl_buffer_gpu_address(buffer: *mut c_void) -> u64;
    fn bm_mtl4_renc_set_pipeline(renc: *mut c_void, pso: *mut c_void);
    fn bm_mtl4_renc_set_argument_table(renc: *mut c_void, table: *mut c_void, stages: u64);
    fn bm_mtl4_renc_set_viewport(
        renc: *mut c_void,
        ox: f64,
        oy: f64,
        w: f64,
        h: f64,
        znear: f64,
        zfar: f64,
    );
    fn bm_mtl4_renc_set_scissor(renc: *mut c_void, x: u64, y: u64, w: u64, h: u64);
    fn bm_mtl4_renc_set_cull_mode(renc: *mut c_void, mode: u64);
    fn bm_mtl4_renc_set_front_facing(renc: *mut c_void, winding: u64);
    fn bm_mtl4_renc_set_triangle_fill_mode(renc: *mut c_void, fill_mode: u64);
    fn bm_mtl4_renc_set_depth_clip_mode(renc: *mut c_void, clip_mode: u64);
    fn bm_mtl4_renc_set_depth_bias(renc: *mut c_void, bias: f32, slope: f32, clamp: f32);
    fn bm_mtl4_renc_set_depth_stencil_state(renc: *mut c_void, dss: *mut c_void);
    fn bm_mtl4_renc_set_stencil_ref(renc: *mut c_void, ref_val: u32);
    fn bm_mtl4_renc_set_blend_color(renc: *mut c_void, r: f32, g: f32, b: f32, a: f32);
    fn bm_mtl4_renc_draw_primitives(
        renc: *mut c_void,
        prim: u64,
        vertex_start: u64,
        vertex_count: u64,
        instance_count: u64,
        base_instance: u64,
    );
    fn bm_mtl4_renc_draw_indexed(
        renc: *mut c_void,
        prim: u64,
        index_count: u64,
        index_type: u64,
        index_buffer_gpu_addr: u64,
        index_buffer_len: u64,
        instance_count: u64,
        base_vertex: i64,
        base_instance: u64,
    );
    fn bm_mtl4_renc_draw_primitives_indirect(
        renc: *mut c_void,
        prim: u64,
        indirect_gpu_addr: u64,
    );
    fn bm_mtl4_renc_draw_indexed_indirect(
        renc: *mut c_void,
        prim: u64,
        index_type: u64,
        index_buffer_gpu_addr: u64,
        index_buffer_len: u64,
        indirect_gpu_addr: u64,
    );
    fn bm_mtl4_renc_draw_mesh(
        renc: *mut c_void,
        gx: u64,
        gy: u64,
        gz: u64,
        ox: u64,
        oy: u64,
        oz: u64,
        mx: u64,
        my: u64,
        mz: u64,
    );
    fn bm_mtl4_renc_draw_mesh_indirect(
        renc: *mut c_void,
        indirect_gpu_addr: u64,
        ox: u64,
        oy: u64,
        oz: u64,
        mx: u64,
        my: u64,
        mz: u64,
    );
}

/// `BAREMETAL_METAL4=1` opt-in (default off).
pub(crate) fn mtl4_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4.with(|c| c.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_METAL4").as_deref() == Ok("1"))
}

/// `BAREMETAL_METAL4_RENDER=1` opt-in (default off; unified render passes inside `MTL4CommandBuffer`).
pub(crate) fn mtl4_render_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_RENDER.with(|c| c.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_METAL4_RENDER").as_deref() == Ok("1"))
}

/// `BAREMETAL_METAL4_BATCH`: open-CB batching across consecutive same-queue Metal 4 submits.
/// Default ON when `BAREMETAL_METAL4_RENDER=1`; `"0"` disables, `"1"` opts in explicitly.
pub(crate) fn mtl4_batch_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_BATCH.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| match std::env::var("BAREMETAL_METAL4_BATCH").ok().as_deref() {
        Some("0") => Some(false),
        Some("1") => Some(true),
        _ => None,
    });
    ov.unwrap_or_else(mtl4_render_enabled)
}

/// `BAREMETAL_MTL4_BLIT_COALESCE`: merge consecutive hazard-free `Pass::Blit` into one encode
/// (WinMac `MTL4_BLIT_COALESCE 2`). Default ON; `"0"` restores per-pass blit sync points.
pub(crate) fn mtl4_blit_coalesce_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_BLIT_COALESCE.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| match std::env::var("BAREMETAL_MTL4_BLIT_COALESCE").ok().as_deref()
    {
        Some("0") => Some(false),
        Some("1") | Some("2") => Some(true),
        _ => None,
    });
    ov.unwrap_or(true)
}

#[cfg(test)]
pub(crate) fn set_mtl4_blit_coalesce_for_test(on: Option<bool>) {
    FORCE_MTL4_BLIT_COALESCE.with(|c| c.set(on));
}

/// `BAREMETAL_METAL4_BATCH_KEEP_FILLS`: keep `BlitOp::Fill` (`WriteValue` breadcrumbs) coalesced
/// inside `OpenBatch` instead of force-flushing on every fill.
/// Default ON when batching is active; `"0"` disables, `"1"` opts in explicitly.
pub(crate) fn mtl4_batch_keep_fills_flag() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_BATCH_KEEP_FILLS.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("BAREMETAL_METAL4_BATCH_KEEP_FILLS")
            .ok()
            .as_deref()
        {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        }
    });
    ov.unwrap_or(true)
}

/// `BAREMETAL_MTL4_HOIST_COMPUTE_GATES`: hoist independent indirect compute `gates_pso` dispatches
/// into ONE pass-start dispatch + ONE barrier. Default ON on Metal 4; `"0"` disables.
pub(crate) fn mtl4_hoist_compute_gates_enabled() -> bool {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("BAREMETAL_MTL4_HOIST_COMPUTE_GATES")
            .ok()
            .as_deref()
        {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        }
    });
    ov.unwrap_or(true)
}

/// `BAREMETAL_MTL4_INTRA_ALIASING=1`: force `Device | ResourceAlias` even on proven standalone textures.
pub(crate) fn mtl4_intra_aliasing_enabled() -> bool {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("BAREMETAL_MTL4_INTRA_ALIASING")
            .ok()
            .as_deref()
        {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        }
    });
    ov.unwrap_or(false)
}

/// Cached queue/intra visibility masks resolved once from `BAREMETAL_MTL4_ALIAS_VISIBILITY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AliasVisMasks {
    queue: u64,
    intra: u64,
}

const DEVICE_ONLY_VIS: u64 = MTL4VisibilityOptions::Device.0 as u64;
const DEVICE_ALIAS_VIS: u64 =
    (MTL4VisibilityOptions::Device.0 | MTL4VisibilityOptions::ResourceAlias.0) as u64;

fn alias_vis_masks_for(on: bool) -> AliasVisMasks {
    let vis = if on { DEVICE_ALIAS_VIS } else { DEVICE_ONLY_VIS };
    AliasVisMasks {
        queue: vis,
        intra: vis,
    }
}

#[cfg(test)]
static ALIAS_VIS_MASKS_INITS: AtomicUsize = AtomicUsize::new(0);

/// `BAREMETAL_MTL4_ALIAS_VISIBILITY=1`: queue + intra-buffer barriers also use ResourceAlias
/// (WinMac ON). Default OFF (Device-only); family-9 GPU hangs reported with it on.
fn alias_vis_masks() -> AliasVisMasks {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_ALIAS_VISIBILITY.with(|c| c.get()) {
        return alias_vis_masks_for(on);
    }
    static MASKS: OnceLock<AliasVisMasks> = OnceLock::new();
    *MASKS.get_or_init(|| {
        #[cfg(test)]
        ALIAS_VIS_MASKS_INITS.fetch_add(1, Ordering::Relaxed);
        alias_vis_masks_for(std::env::var("BAREMETAL_MTL4_ALIAS_VISIBILITY").as_deref() == Ok("1"))
    })
}


/// `BAREMETAL_MTL4_HOIST_RENDER_GATES`: hoist indirect render-pass `gates_pso` dispatches across
/// consecutive UAV-free `Pass::Render` runs into ONE compute encoder + ONE barrier.
/// Default ON on Metal 4; `"0"` disables, `"1"` opts in explicitly.
pub(crate) fn mtl4_hoist_render_gates_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_HOIST_RENDER_GATES.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("BAREMETAL_MTL4_HOIST_RENDER_GATES")
            .ok()
            .as_deref()
        {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        }
    });
    ov.unwrap_or(true)
}

/// `BAREMETAL_MTL4_RENDER_DISJOINT_DEFER`: defer inter-pass queue barriers between consecutive
/// UAV-free `Pass::Render` passes whose color/depth root `MTLTexture` attachments are disjoint.
/// Default OFF (`"0"`) until full 5,000f certified; `"1"` opts in explicitly.
pub(crate) fn mtl4_render_disjoint_defer_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_RENDER_DISJOINT_DEFER.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("BAREMETAL_MTL4_RENDER_DISJOINT_DEFER")
            .ok()
            .as_deref()
        {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        }
    });
    ov.unwrap_or(false)
}

/// `BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1`: opt-in inline Metal 4 compute clears for 0-draw
/// `can_write == true` color-only render passes (default OFF; flag-off is a complete no-op).
pub(crate) fn mtl4_inline_color_clears_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4_INLINE_COLOR_CLEARS.with(|c| c.get()) {
        return on;
    }
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("BAREMETAL_MTL4_INLINE_COLOR_CLEARS")
            .ok()
            .as_deref()
        {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        }
    });
    ov.unwrap_or(false)
}

/// Diagnostic breakdown of 0-draw render passes when `BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1`.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineClearOutcome {
    Inlined = 0,
    DepthOrStencil = 1,
    NoShaderWrite = 2,
    UnsupportedFmtOrType = 3,
}

static MTL4_INLINE_CLEAR_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static MTL4_INLINE_CLEAR_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Record one 0-draw render pass outcome and log a breakdown once every 4,096 passes.
pub(crate) fn note_mtl4_inline_clear_outcome(outcome: InlineClearOutcome) {
    MTL4_INLINE_CLEAR_COUNTS[outcome as usize].fetch_add(1, Ordering::Relaxed);
    let total = MTL4_INLINE_CLEAR_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    if total & 4095 == 0 {
        tracing::info!(
            total,
            inlined = MTL4_INLINE_CLEAR_COUNTS[InlineClearOutcome::Inlined as usize]
                .load(Ordering::Relaxed),
            depth_or_stencil =
                MTL4_INLINE_CLEAR_COUNTS[InlineClearOutcome::DepthOrStencil as usize]
                    .load(Ordering::Relaxed),
            no_shader_write = MTL4_INLINE_CLEAR_COUNTS[InlineClearOutcome::NoShaderWrite as usize]
                .load(Ordering::Relaxed),
            unsupported_fmt_or_type = MTL4_INLINE_CLEAR_COUNTS
                [InlineClearOutcome::UnsupportedFmtOrType as usize]
                .load(Ordering::Relaxed),
            "metal4: inline color clear 0-draw summary"
        );
    }
}

#[cfg(test)]
pub(crate) fn inline_clear_counts_for_test() -> [u64; 4] {
    std::array::from_fn(|i| MTL4_INLINE_CLEAR_COUNTS[i].load(Ordering::Relaxed))
}

#[cfg(test)]
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineClearBarrierKind {
    Pre = 0,
    Intra = 1,
    Post = 2,
    PipelineSet = 3,
    RectInlined = 4,
}

#[cfg(test)]
static MTL4_INLINE_CLEAR_BARRIERS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[cfg(test)]
pub(crate) fn note_inline_clear_barrier_for_test(kind: InlineClearBarrierKind) {
    MTL4_INLINE_CLEAR_BARRIERS[kind as usize].fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn inline_clear_barriers_for_test() -> [u64; 5] {
    std::array::from_fn(|i| MTL4_INLINE_CLEAR_BARRIERS[i].load(Ordering::Relaxed))
}

/// Value domain for inline Metal 4 compute color clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineClearValueKind {
    Float,
    Uint,
    Sint,
}

/// Kernel variant selector for inline Metal 4 compute color clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineClearKernel {
    D2Float,
    D2Uint,
    D2Sint,
    D2ArrayFloat,
    D2ArrayUint,
    D2ArraySint,
    D3Float,
    D3Uint,
    D3Sint,
}

impl InlineClearKernel {
    #[inline]
    pub(crate) fn select(ty: MTLTextureType, kind: InlineClearValueKind) -> Option<Self> {
        match (ty, kind) {
            (MTLTextureType::Type2D, InlineClearValueKind::Float) => Some(Self::D2Float),
            (MTLTextureType::Type2D, InlineClearValueKind::Uint) => Some(Self::D2Uint),
            (MTLTextureType::Type2D, InlineClearValueKind::Sint) => Some(Self::D2Sint),
            (MTLTextureType::Type2DArray, InlineClearValueKind::Float) => Some(Self::D2ArrayFloat),
            (MTLTextureType::Type2DArray, InlineClearValueKind::Uint) => Some(Self::D2ArrayUint),
            (MTLTextureType::Type2DArray, InlineClearValueKind::Sint) => Some(Self::D2ArraySint),
            (MTLTextureType::Type3D, InlineClearValueKind::Float) => Some(Self::D3Float),
            (MTLTextureType::Type3D, InlineClearValueKind::Uint) => Some(Self::D3Uint),
            (MTLTextureType::Type3D, InlineClearValueKind::Sint) => Some(Self::D3Sint),
            _ => None,
        }
    }
}

/// Classify a color `MTLPixelFormat` into its inline compute clear value domain.
/// Includes `RGBA8Unorm_sRGB` / `BGRA8Unorm_sRGB`; returns `None` for depth/stencil,
/// compressed, or unsupported formats.
pub(crate) fn inline_clear_value_kind(format: MTLPixelFormat) -> Option<InlineClearValueKind> {
    match format {
        MTLPixelFormat::R8Unorm
        | MTLPixelFormat::RG8Unorm
        | MTLPixelFormat::RGBA8Unorm
        | MTLPixelFormat::RGBA8Unorm_sRGB
        | MTLPixelFormat::BGRA8Unorm
        | MTLPixelFormat::BGRA8Unorm_sRGB
        | MTLPixelFormat::R16Float
        | MTLPixelFormat::RG16Float
        | MTLPixelFormat::RGBA16Float
        | MTLPixelFormat::R16Unorm
        | MTLPixelFormat::RG16Unorm
        | MTLPixelFormat::RGBA16Unorm
        | MTLPixelFormat::R32Float
        | MTLPixelFormat::RG32Float
        | MTLPixelFormat::RGBA32Float
        | MTLPixelFormat::RG11B10Float
        | MTLPixelFormat::RGB10A2Unorm
        | MTLPixelFormat::R8Snorm
        | MTLPixelFormat::RG8Snorm
        | MTLPixelFormat::RGBA8Snorm
        | MTLPixelFormat::R16Snorm
        | MTLPixelFormat::RG16Snorm
        | MTLPixelFormat::RGBA16Snorm => Some(InlineClearValueKind::Float),

        MTLPixelFormat::R8Uint
        | MTLPixelFormat::RG8Uint
        | MTLPixelFormat::RGBA8Uint
        | MTLPixelFormat::R16Uint
        | MTLPixelFormat::RG16Uint
        | MTLPixelFormat::RGBA16Uint
        | MTLPixelFormat::R32Uint
        | MTLPixelFormat::RG32Uint
        | MTLPixelFormat::RGBA32Uint
        | MTLPixelFormat::RGB10A2Uint => Some(InlineClearValueKind::Uint),

        MTLPixelFormat::R8Sint
        | MTLPixelFormat::RG8Sint
        | MTLPixelFormat::RGBA8Sint
        | MTLPixelFormat::R16Sint
        | MTLPixelFormat::RG16Sint
        | MTLPixelFormat::RGBA16Sint
        | MTLPixelFormat::R32Sint
        | MTLPixelFormat::RG32Sint
        | MTLPixelFormat::RGBA32Sint => Some(InlineClearValueKind::Sint),

        _ => None,
    }
}

/// 48-byte TLAB argument payload matching MSL `Args_clear_*` (`texture*` = 8-byte `MTLResourceID`).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct InlineClearArgs {
    pub(crate) tex_gpu_id: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) val: [u32; 4],
    pub(crate) layers: u32,
    pub(crate) origin_x: u32,
    pub(crate) origin_y: u32,
    pub(crate) _pad: u32,
}

const _: () = assert!(std::mem::size_of::<InlineClearArgs>() == 48);
const _: () = assert!(std::mem::align_of::<InlineClearArgs>() == 16);

impl InlineClearArgs {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_clear_color(
        tex_gpu_id: u64,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        layers: u32,
        kind: InlineClearValueKind,
        c: MTLClearColor,
    ) -> Self {
        let val = match kind {
            InlineClearValueKind::Float => [
                (c.red as f32).to_bits(),
                (c.green as f32).to_bits(),
                (c.blue as f32).to_bits(),
                (c.alpha as f32).to_bits(),
            ],
            InlineClearValueKind::Uint => [
                c.red as u32,
                c.green as u32,
                c.blue as u32,
                c.alpha as u32,
            ],
            InlineClearValueKind::Sint => [
                (c.red as i32) as u32,
                (c.green as i32) as u32,
                (c.blue as i32) as u32,
                (c.alpha as i32) as u32,
            ],
        };
        Self {
            tex_gpu_id,
            width,
            height,
            val,
            layers,
            origin_x,
            origin_y,
            _pad: 0,
        }
    }
}

const INLINE_CLEAR_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define DEF_CLEAR_2D(NAME, T, VEC) \
struct Args_##NAME { \
    texture2d<T, access::write> tex; \
    uint width; \
    uint height; \
    VEC val; \
    uint layers; \
    uint origin_x; \
    uint origin_y; \
    uint _pad; \
}; \
static_assert(sizeof(Args_##NAME) == 48, #NAME " args size"); \
kernel void NAME(constant Args_##NAME &args [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) { \
    if (gid.x >= args.width || gid.y >= args.height) return; \
    args.tex.write(args.val, uint2(args.origin_x + gid.x, args.origin_y + gid.y)); \
}

#define DEF_CLEAR_2D_ARRAY(NAME, T, VEC) \
struct Args_##NAME { \
    texture2d_array<T, access::write> tex; \
    uint width; \
    uint height; \
    VEC val; \
    uint layers; \
    uint origin_x; \
    uint origin_y; \
    uint _pad; \
}; \
static_assert(sizeof(Args_##NAME) == 48, #NAME " args size"); \
kernel void NAME(constant Args_##NAME &args [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) { \
    if (gid.x >= args.width || gid.y >= args.height || gid.z >= args.layers) return; \
    args.tex.write(args.val, uint2(args.origin_x + gid.x, args.origin_y + gid.y), gid.z); \
}

#define DEF_CLEAR_3D(NAME, T, VEC) \
struct Args_##NAME { \
    texture3d<T, access::write> tex; \
    uint width; \
    uint height; \
    VEC val; \
    uint layers; \
    uint origin_x; \
    uint origin_y; \
    uint _pad; \
}; \
static_assert(sizeof(Args_##NAME) == 48, #NAME " args size"); \
kernel void NAME(constant Args_##NAME &args [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) { \
    if (gid.x >= args.width || gid.y >= args.height || gid.z >= args.layers) return; \
    args.tex.write(args.val, uint3(args.origin_x + gid.x, args.origin_y + gid.y, gid.z)); \
}

DEF_CLEAR_2D(clear_2d_f4, float, float4)
DEF_CLEAR_2D(clear_2d_u4, uint, uint4)
DEF_CLEAR_2D(clear_2d_i4, int, int4)
DEF_CLEAR_2D_ARRAY(clear_2d_array_f4, float, float4)
DEF_CLEAR_2D_ARRAY(clear_2d_array_u4, uint, uint4)
DEF_CLEAR_2D_ARRAY(clear_2d_array_i4, int, int4)
DEF_CLEAR_3D(clear_3d_f4, float, float4)
DEF_CLEAR_3D(clear_3d_u4, uint, uint4)
DEF_CLEAR_3D(clear_3d_i4, int, int4)
"#;

/// Lazily compiled inline Metal 4 compute color clear pipelines (shared per `MTLDevice`).
pub(crate) struct InlineClearPsos {
    d2_f4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d2_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d2_i4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d2_array_f4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d2_array_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d2_array_i4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d3_f4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d3_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    d3_i4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

// SAFETY: `MTLComputePipelineState` is immutable and thread-safe once created.
unsafe impl Send for InlineClearPsos {}
unsafe impl Sync for InlineClearPsos {}

impl InlineClearPsos {
    pub(crate) fn compile(dev: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(INLINE_CLEAR_MSL),
                Some(&opts),
            )
            .map_err(|e| e.localizedDescription().to_string())?;
        let make = |name: &str| -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
            let f = lib
                .newFunctionWithName(&objc2_foundation::NSString::from_str(name))
                .ok_or_else(|| format!("missing inline clear function {name}"))?;
            dev.newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| e.localizedDescription().to_string())
        };
        Ok(Self {
            d2_f4: make("clear_2d_f4")?,
            d2_u4: make("clear_2d_u4")?,
            d2_i4: make("clear_2d_i4")?,
            d2_array_f4: make("clear_2d_array_f4")?,
            d2_array_u4: make("clear_2d_array_u4")?,
            d2_array_i4: make("clear_2d_array_i4")?,
            d3_f4: make("clear_3d_f4")?,
            d3_u4: make("clear_3d_u4")?,
            d3_i4: make("clear_3d_i4")?,
        })
    }

    #[inline]
    pub(crate) fn get(&self, kernel: InlineClearKernel) -> &Retained<ProtocolObject<dyn MTLComputePipelineState>> {
        match kernel {
            InlineClearKernel::D2Float => &self.d2_f4,
            InlineClearKernel::D2Uint => &self.d2_u4,
            InlineClearKernel::D2Sint => &self.d2_i4,
            InlineClearKernel::D2ArrayFloat => &self.d2_array_f4,
            InlineClearKernel::D2ArrayUint => &self.d2_array_u4,
            InlineClearKernel::D2ArraySint => &self.d2_array_i4,
            InlineClearKernel::D3Float => &self.d3_f4,
            InlineClearKernel::D3Uint => &self.d3_u4,
            InlineClearKernel::D3Sint => &self.d3_i4,
        }
    }
}

#[allow(dead_code)]
pub(crate) fn submissions() -> u64 {
    MTL4_SUBMISSIONS.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub(crate) fn fallbacks() -> u64 {
    MTL4_FALLBACKS.load(Ordering::Relaxed)
}

/// Records a fallback from `try_submit_passes_mtl4` to Metal 3 and logs the exact reason on
/// first occurrence (and powers of two >= 64) when `BAREMETAL_METAL4_RENDER=1`.
pub(crate) fn note_mtl4_fallback(reason: &'static str) {
    let total = MTL4_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
    if !mtl4_render_enabled() {
        return;
    }
    let mut guard = MTL4_FALLBACK_REASONS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(std::collections::BTreeMap::new);
    let count = map.entry(reason).or_insert(0);
    *count += 1;
    let c = *count;
    if c == 1 || (c >= 64 && c.is_power_of_two()) {
        tracing::warn!(
            reason,
            reason_count = c,
            total_fallbacks = total,
            "metal4: fell back to Metal 3 while BAREMETAL_METAL4_RENDER=1"
        );
    }
}

/// Increments the global Metal 4 committed CB counter and logs the first commit.
pub(crate) fn note_mtl4_commit_count() {
    let n = MTL4_SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1
        && MTL4_FIRST_LOG
            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!("metal4: first unified compute+blit submission committed");
    }
}

fn as_void<T: ?Sized>(obj: &T) -> *mut c_void {
    obj as *const T as *mut c_void
}

/// Runtime availability via the ObjC shim (`@available` + `respondsToSelector:`).
pub(crate) fn shim_available(dev: &ProtocolObject<dyn MTLDevice>) -> bool {
    // SAFETY: `dev` is a live MTLDevice; the shim only messages it.
    unsafe { bm_mtl4_available(as_void(dev)) }
}

/// Runtime availability of native Metal 4 `MTL4FXTemporalScaler` on `dev`.
pub(crate) fn fx_temporal_supported(dev: &ProtocolObject<dyn MTLDevice>) -> bool {
    // SAFETY: `dev` is a live MTLDevice; shim guards with `@available` + `respondsToSelector:`.
    unsafe { bm_mtl4_fx_temporal_supported(as_void(dev)) }
}

/// Thread-safe handle to a shared `id<MTL4Compiler>` (`MTL4Compiler` is `NS_SWIFT_SENDABLE`).
pub struct Mtl4Compiler(Retained<AnyObject>);

// SAFETY: Apple's `MTL4Compiler.h` marks `@protocol MTL4Compiler NS_SWIFT_SENDABLE`.
unsafe impl Send for Mtl4Compiler {}
unsafe impl Sync for Mtl4Compiler {}

impl Mtl4Compiler {
    /// Creates one `MTL4Compiler` for `dev` (`None` on older OS or creation failure).
    pub fn try_create(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        // SAFETY: shim returns a +1 retained `id<MTL4Compiler>` or NULL.
        let raw = unsafe { bm_mtl4_new_compiler(as_void(dev)) };
        // SAFETY: non-null pointer came from `__bridge_retained` (+1 retain count).
        let obj = unsafe { Retained::from_raw(raw.cast::<AnyObject>()) }?;
        Some(Self(obj))
    }

    #[inline]
    pub(crate) fn as_raw(&self) -> *mut c_void {
        Retained::as_ptr(&self.0) as *mut c_void
    }
}

/// Creates a retained raw `id<MTL4FXTemporalScaler>` via `[desc newTemporalScalerWithDevice:dev compiler:compiler]`.
pub(crate) fn new_temporal_scaler_raw(
    dev: &ProtocolObject<dyn MTLDevice>,
    compiler: &Mtl4Compiler,
    desc: &objc2_metal_fx::MTLFXTemporalScalerDescriptor,
) -> *mut c_void {
    // SAFETY: live device, compiler, and descriptor; returns +1 retained pointer or NULL.
    unsafe { bm_mtl4_new_temporal_scaler(as_void(dev), compiler.as_raw(), as_void(desc)) }
}

/// Encodes `scaler` (`id<MTL4FXTemporalScaler>`) into an open `MTL4CommandBuffer` with no open encoders.
pub(crate) fn encode_temporal_scaler_on_cb(scaler_raw: *mut c_void, cb_raw: *mut c_void) {
    // SAFETY: caller verified live scaler and open `MTL4CommandBuffer` with no active encoder.
    unsafe { bm_mtl4_temporal_scaler_encode(scaler_raw, cb_raw) }
}

fn log_unavailable_once(why: &str) {
    if MTL4_UNAVAILABLE_LOG
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        tracing::warn!(why, "metal4: unavailable, falling back to Metal 3");
    }
}

/// Device-level Metal 4 state (fail-closed flag + shared sticky `extra_set` + shared `MTL4Compiler`
/// + shared native Metal 4 MetalFX temporal upscaler).
#[derive(Default)]
pub(crate) struct Mtl4State {
    /// After a failed create, stop retrying for this process/device handle.
    pub(crate) dead: Cell<bool>,
    /// Single device-wide sticky residency set shared by every `Mtl4Queue` on this `Metal` device
    /// (prevents N-queue duplication of pool buffers / RTs / textures and prunes dead entries).
    shared_extra: std::cell::RefCell<Option<Arc<Mutex<Mtl4ExtraResidency>>>>,
    /// Cached device-wide `MTL4Compiler` (`Some(None)` after failed creation).
    compiler: std::cell::RefCell<Option<Option<Arc<Mtl4Compiler>>>>,
    /// Cached device-wide native `MTL4FXTemporalScaler` state (shared with async encode worker).
    upscale: std::cell::RefCell<Option<Arc<Mutex<crate::gfx::metalfx_upscale::Mtl4Upscale>>>>,
}

impl Mtl4State {
    pub(crate) fn shared_extra(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
    ) -> Option<Arc<Mutex<Mtl4ExtraResidency>>> {
        let mut slot = self.shared_extra.borrow_mut();
        if let Some(existing) = slot.as_ref() {
            return Some(Arc::clone(existing));
        }
        let created = Arc::new(Mutex::new(Mtl4ExtraResidency::try_create(dev)?));
        *slot = Some(Arc::clone(&created));
        Some(created)
    }

    pub(crate) fn compiler(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
    ) -> Option<Arc<Mtl4Compiler>> {
        let mut slot = self.compiler.borrow_mut();
        if let Some(cached) = slot.as_ref() {
            return cached.as_ref().map(Arc::clone);
        }
        let created = Mtl4Compiler::try_create(dev).map(Arc::new);
        *slot = Some(created.as_ref().map(Arc::clone));
        created
    }

    pub(crate) fn upscale(&self) -> Arc<Mutex<crate::gfx::metalfx_upscale::Mtl4Upscale>> {
        let mut slot = self.upscale.borrow_mut();
        if let Some(existing) = slot.as_ref() {
            return Arc::clone(existing);
        }
        let created = Arc::new(Mutex::new(crate::gfx::metalfx_upscale::Mtl4Upscale::default()));
        *slot = Some(Arc::clone(&created));
        created
    }
}

/// Device-wide sticky Metal 4 residency set for non-pool/non-heap allocations (RTs, textures,
/// non-resident pool buffers on 32-36 GB Macs, guest buffers), shared across all `Mtl4Queue`s.
///
/// Strict leaf lock: NEVER acquire any `Mtl4QueueInner` or `MTL4_OPEN_QUEUES` lock while holding
/// `Mtl4ExtraResidency`.
///
/// Eviction pruning is 2-step and non-retaining-safe:
/// 1. When a tracked entry's `Alive` `Arc<AtomicBool>` flips to `false` (the owning `Buffer` or
///    root `Texture` was dropped, bumping `EVICTED_GEN`, so no future submission can reference it),
///    stage it in `retiring` with `work_mark()`. It stays resident in `extra_set` and retained
///    until every in-flight CB below `mark` completes.
/// 2. Once `work_done(mark)` is true, remove ready pointers from `extra_set`, commit `extra_set`,
///    erase from `extra_ids`, and drop the `Retained<AnyObject>` handles so Metal frees the memory.
pub(crate) struct Mtl4ExtraResidency {
    extra_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    extra_ids: FastSet<usize>,
    extra_entries: Vec<ExtraAlloc>,
    retiring: Vec<(
        u64,
        std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>,
        Retained<AnyObject>,
    )>,
    seen_evicted_gen: u64,
    /// Shared lazy compute clear PSOs for `BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1`.
    inline_clear_psos: Arc<OnceLock<Result<InlineClearPsos, String>>>,
    #[cfg_attr(not(test), allow(dead_code))]
    extra_commits: u64,
    #[cfg(test)]
    prune_scans: u64,
}

// SAFETY: Metal residency sets and allocations are safe across threads under external `Mutex`.
unsafe impl Send for Mtl4ExtraResidency {}

impl Drop for Mtl4ExtraResidency {
    fn drop(&mut self) {
        if !self.extra_ids.is_empty() {
            self.extra_set.removeAllAllocations();
            self.extra_set.commit();
            self.extra_ids.clear();
        }
        self.retiring.clear();
        self.extra_entries.clear();
    }
}

impl Mtl4ExtraResidency {
    pub(crate) fn try_create(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        let extra_set = Mtl4QueueInner::new_residency_set(dev, "extra residency set failed")?;
        extra_set.commit();
        Some(Self {
            extra_set,
            extra_ids: FastSet::default(),
            extra_entries: Vec::new(),
            retiring: Vec::new(),
            seen_evicted_gen: crate::metal::evicted_gen(),
            inline_clear_psos: Arc::new(OnceLock::new()),
            extra_commits: 0,
            #[cfg(test)]
            prune_scans: 0,
        })
    }

    #[inline]
    pub(crate) fn residency_set(&self) -> &ProtocolObject<dyn MTLResidencySet> {
        &*self.extra_set
    }

    #[inline]
    pub(crate) fn extra_ids(&self) -> &FastSet<usize> {
        &self.extra_ids
    }

    pub(crate) fn ensure_allocations(&mut self, allocs: &[ExtraAlloc]) {
        if allocs.is_empty() {
            return;
        }
        if allocs
            .iter()
            .all(|(ptr, _, _)| self.extra_ids.contains(&(ptr.as_ptr() as *const () as usize)))
        {
            return;
        }
        let Some(gate) = crate::gfx::RESIDENCY.changes() else {
            return;
        };
        self.ensure_allocations_with_gate(allocs, &gate);
    }

    pub(crate) fn ensure_allocations_with_gate(
        &mut self,
        allocs: &[ExtraAlloc],
        _gate: &std::sync::RwLockReadGuard<'_, bool>,
    ) {
        if allocs.is_empty() {
            return;
        }
        let mut to_add: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>> = Vec::new();
        for (ptr, obj, alive) in allocs {
            let key = ptr.as_ptr() as *const () as usize;
            if self.extra_ids.insert(key) {
                to_add.push(*ptr);
                self.extra_entries.push((*ptr, obj.clone(), alive.clone()));
            }
        }
        if !to_add.is_empty() {
            if let Some(ptr) = std::ptr::NonNull::new(to_add.as_mut_ptr()) {
                // SAFETY: `to_add` holds valid non-null `MTLAllocation` pointers retained in `self.extra_entries`.
                unsafe {
                    self.extra_set.addAllocations_count(ptr, to_add.len());
                }
            }
            self.extra_set.commit();
            self.extra_commits = self.extra_commits.saturating_add(1);
        }
    }

    /// Stage dead (`alive == false`) allocations at `work_mark()` and remove any staged entries
    /// whose `work_done(retire_mark)` has landed. Returns how many allocations were removed.
    pub(crate) fn prune_dead(&mut self, force_scan: bool) -> usize {
        let cur_gen = crate::metal::evicted_gen();
        let should_scan = force_scan
            || cur_gen != self.seen_evicted_gen
            || self.extra_entries.len() >= EXTRA_SET_PRUNE_THRESHOLD;
        if should_scan && !self.extra_entries.is_empty() {
            self.seen_evicted_gen = cur_gen;
            #[cfg(test)]
            {
                self.prune_scans = self.prune_scans.saturating_add(1);
            }
            let retire_mark = crate::gfx::work_mark();
            let mut i = 0;
            while i < self.extra_entries.len() {
                let is_dead = self.extra_entries[i]
                    .2
                    .as_ref()
                    .is_some_and(|flag| !flag.load(Ordering::Acquire));
                if is_dead {
                    let (ptr, obj, _) = self.extra_entries.swap_remove(i);
                    self.retiring.push((retire_mark, ptr, obj));
                } else {
                    i += 1;
                }
            }
        } else if cur_gen != self.seen_evicted_gen {
            self.seen_evicted_gen = cur_gen;
        }
        if self.retiring.is_empty() {
            return 0;
        }
        let Some(_changes) = crate::gfx::RESIDENCY.changes() else {
            return 0;
        };
        let mut to_remove: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>> = Vec::new();
        let mut to_drop: Vec<Retained<AnyObject>> = Vec::new();
        let mut i = 0;
        while i < self.retiring.len() {
            if crate::gfx::work_done(self.retiring[i].0) {
                let (_, ptr, obj) = self.retiring.swap_remove(i);
                to_remove.push(ptr);
                to_drop.push(obj);
            } else {
                i += 1;
            }
        }
        let removed = to_remove.len();
        if removed > 0 {
            if let Some(ptr) = std::ptr::NonNull::new(to_remove.as_mut_ptr()) {
                // SAFETY: every pointer in `to_remove` is still alive in `to_drop` until after `commit()`.
                unsafe {
                    self.extra_set.removeAllocations_count(ptr, removed);
                }
            }
            self.extra_set.commit();
            for ptr in &to_remove {
                self.extra_ids.remove(&(ptr.as_ptr() as *const () as usize));
            }
            drop(to_drop);
        }
        removed
    }

    #[cfg(test)]
    pub(crate) fn extra_set_commits(&self) -> u64 {
        self.extra_commits
    }

    #[cfg(test)]
    pub(crate) fn allocated_size(&self) -> u64 {
        self.extra_set.allocatedSize()
    }

    #[cfg(test)]
    pub(crate) fn live_len(&self) -> usize {
        self.extra_entries.len()
    }

    #[cfg(test)]
    pub(crate) fn prune_scans(&self) -> u64 {
        self.prune_scans
    }
}

/// RAII guard unregistering an open batched CB serial if aborted or dropped before commit.
pub(crate) struct OpenSerialGuard(pub(crate) u64);

impl Drop for OpenSerialGuard {
    fn drop(&mut self) {
        crate::gfx::unregister_mtl4_open_serial(self.0);
    }
}

/// `(MTLAllocation pointer, retained AnyObject, optional Alive flag)` tuple for shared `extra_set`.
pub(crate) type ExtraAlloc = (
    std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>,
    Retained<AnyObject>,
    Option<Arc<AtomicBool>>,
);

/// `BAREMETAL_METAL4_BATCH_WAIT_US`: explicit idle delay override (µs) before the watchdog
/// auto-flushes an open batched CB (default: 800 µs idle / 3500 µs mid-frame active; clamped
/// 100..=20000 µs). Guarantees CPU `wait`/`completed`/`blocker` and shared-memory `BlitOp::Copy`
/// pollers never stall while coalescing across 1–3 ms CPU prep gaps.
fn mtl4_batch_wait_override_us() -> Option<u64> {
    static US: OnceLock<Option<u64>> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("BAREMETAL_METAL4_BATCH_WAIT_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.clamp(100, 20_000))
    })
}

pub(crate) fn mtl4_batch_wait_us() -> u64 {
    mtl4_batch_wait_override_us().unwrap_or(DEFAULT_BATCH_WAIT_US)
}

/// Idle threshold (µs) for `SyncDevice::completed(&fence)` stale-poll flushes: respects an
/// explicit `BAREMETAL_METAL4_BATCH_WAIT_US` override and defaults to `OPEN_BATCH_POLL_STALE_US`.
pub(crate) fn mtl4_batch_poll_stale_us() -> u64 {
    mtl4_batch_wait_override_us().unwrap_or(OPEN_BATCH_POLL_STALE_US)
}

/// `BAREMETAL_METAL4_BATCH_MAX_PASSES`: pass cap per coalesced Metal 4 CB (default 160; 4..=512).
pub(crate) fn mtl4_batch_max_passes() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("BAREMETAL_METAL4_BATCH_MAX_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map_or(OPEN_BATCH_MAX_PASSES, |n| n.clamp(4, 512))
    })
}

/// Inline root-arg cache capacity before spilling to a heap `Vec<u8>`.
const STAGE_ARG_INLINE: usize = 256;

/// Per-encoder stage argument-table cache to avoid redundant heap/root writes and TLAB copies.
/// Stores root args `<= 256` bytes inline with zero heap allocation and zero 256-byte zero-init.
pub(crate) struct StageArgCache {
    heaps_bound: bool,
    last_res_heap: u64,
    last_smp_heap: u64,
    root_bound: bool,
    last_root_len: u16,
    last_root_inline: std::mem::MaybeUninit<[u8; STAGE_ARG_INLINE]>,
    last_root_overflow: Option<Vec<u8>>,
    /// Argument-table pointer last written; identity change fail-closes to a full rewrite.
    last_table: usize,
    /// GPU address currently in `ARGUMENT_BUFFER` (0 when empty root).
    last_root_gpu: u64,
    /// CPU pointer for `last_root_gpu` TLAB/overflow bytes; null when empty or unknown.
    last_root_cpu: *mut u8,
}

impl Default for StageArgCache {
    #[inline]
    fn default() -> Self {
        Self {
            heaps_bound: false,
            last_res_heap: 0,
            last_smp_heap: 0,
            root_bound: false,
            last_root_len: 0,
            last_root_inline: std::mem::MaybeUninit::uninit(),
            last_root_overflow: None,
            last_table: 0,
            last_root_gpu: 0,
            last_root_cpu: std::ptr::null_mut(),
        }
    }
}

impl StageArgCache {
    #[cfg(test)]
    pub(crate) fn last_root_gpu_for_test(&self) -> u64 {
        self.last_root_gpu
    }

    #[inline]
    pub(crate) fn last_root(&self) -> &[u8] {
        if let Some(ref v) = self.last_root_overflow {
            v.as_slice()
        } else {
            let len = self.last_root_len as usize;
            // SAFETY: `set_last_root` always initializes `0..last_root_len` (<= STAGE_ARG_INLINE)
            // whenever `last_root_overflow` is `None`.
            unsafe {
                std::slice::from_raw_parts(self.last_root_inline.as_ptr().cast::<u8>(), len)
            }
        }
    }

    #[inline]
    pub(crate) fn set_last_root(&mut self, root: &[u8]) {
        if root.len() <= STAGE_ARG_INLINE {
            if !root.is_empty() {
                // SAFETY: `root.len() <= STAGE_ARG_INLINE`; `last_root_inline` holds `STAGE_ARG_INLINE` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        root.as_ptr(),
                        self.last_root_inline.as_mut_ptr().cast::<u8>(),
                        root.len(),
                    );
                }
            }
            self.last_root_len = root.len() as u16;
            self.last_root_overflow = None;
        } else {
            self.last_root_len = 0;
            match self.last_root_overflow.as_mut() {
                Some(v) => {
                    v.clear();
                    v.extend_from_slice(root);
                }
                None => self.last_root_overflow = Some(root.to_vec()),
            }
        }
    }
}

/// State accumulated while an `MTL4CommandBuffer` stays open across consecutive
/// same-queue Metal 4 submissions (`BAREMETAL_METAL4_BATCH`).
pub(crate) struct OpenBatch {
    pub(crate) mark: u64,
    pub(crate) serial: u64,
    pub(crate) end_serial: u64,
    pub(crate) serial_guard: Option<OpenSerialGuard>,
    pub(crate) queue_id: usize,
    pub(crate) open_compute_enc: Option<*mut c_void>,
    pub(crate) enc_last_stage: u64,
    pub(crate) enc_all_stages: u64,
    pub(crate) pending_queue_stages: u64,
    pub(crate) pending_queue_render_only: bool,
    pub(crate) pending_aliasing: bool,
    /// Root `MTLTexture` pointers (`attachment_key(t).0`) written by consecutive UAV-free
    /// `Pass::Render` encoders since the last emitted queue barrier on this CB.
    pub(crate) unbarriered_render_roots: Vec<usize>,
    pub(crate) cb_last_stages: u64,
    pub(crate) cb_ended_render_only: bool,
    pub(crate) same_mtl4_prev: bool,
    pub(crate) prior_order_seq: u64,
    pub(crate) order_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// Order sequence reserved on `queue.3` once this batch has encoded work (`0` until reserved).
    pub(crate) reserved_order_seq: u64,
    pub(crate) m3_epoch: u64,
    pub(crate) waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    pub(crate) waited_events: FastMap<usize, u64>,
    pub(crate) signal_pairs: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    pub(crate) title_signals_count: usize,
    pub(crate) signaled_events: FastMap<usize, u64>,
    pub(crate) first_error: Option<String>,
    pub(crate) extra_allocs: Vec<ExtraAlloc>,
    pub(crate) seen_extra: FastSet<usize>,
    pub(crate) transient_ptrs: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>>,
    pub(crate) seen_transient: FastSet<usize>,
    pub(crate) seen_residency_sets: FastSet<usize>,
    pub(crate) seen_retained: FastSet<usize>,
    #[allow(clippy::type_complexity)]
    pub(crate) owed_fills: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, usize, u8)>,
    pub(crate) guest_pending: Vec<crate::gfx::guest::Pending>,
    pub(crate) passes_encoded: usize,
    pub(crate) submits_coalesced: usize,
    pub(crate) trace_fails: bool,
    pub(crate) opened_at: std::time::Instant,
    pub(crate) last_append_at: std::time::Instant,
}

impl OpenBatch {
    /// Construct a fresh `OpenBatch` for `begin_cb()` with pre-populated `waits` and queue stage carry-over.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        mtl4: &mut Mtl4QueueInner, mark: u64, serial: u64, end_serial: u64, queue_id: usize,
        same_mtl4_prev: bool, prior_order_seq: u64, order_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        reserved_order_seq: u64, m3_epoch: u64,
        waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
        submits_coalesced: usize, trace_fails: bool,
    ) -> Self {
        let (prev_q_stages, prev_q_render_only) = mtl4.last_queue_stages();
        // Match 0-fault `v21`/`89d83199e`: only wait on prior stages when `same_mtl4_prev`.
        let pending_queue_stages = if same_mtl4_prev {
            if prev_q_stages != 0 { prev_q_stages } else { STAGE_ALL_UNIFIED_RENDER }
        } else { 0 };
        let pending_aliasing = mtl4.take_last_pending_aliasing();
        let mut waited_events = FastMap::default();
        for (ev, raw) in &waits {
            let key = Retained::as_ptr(ev) as *const () as usize;
            waited_events.entry(key).and_modify(|w: &mut u64| *w = (*w).max(*raw)).or_insert(*raw);
        }
        let now = std::time::Instant::now();
        Self {
            mark, serial, end_serial, serial_guard: Some(OpenSerialGuard(serial)), queue_id,
            open_compute_enc: None, enc_last_stage: 0, enc_all_stages: 0, pending_queue_stages,
            pending_queue_render_only: same_mtl4_prev && prev_q_render_only, pending_aliasing,
            unbarriered_render_roots: Vec::new(), cb_last_stages: 0, cb_ended_render_only: prev_q_render_only,
            same_mtl4_prev, prior_order_seq, order_event, reserved_order_seq, m3_epoch, waits,
            waited_events, signal_pairs: Vec::new(), title_signals_count: 0,
            signaled_events: FastMap::default(), first_error: None, extra_allocs: Vec::new(),
            seen_extra: Default::default(), transient_ptrs: Vec::new(), seen_transient: Default::default(),
            seen_residency_sets: Default::default(), seen_retained: Default::default(),
            owed_fills: Vec::new(), guest_pending: Vec::new(), passes_encoded: 0,
            submits_coalesced, trace_fails, opened_at: now, last_append_at: now,
        }
    }

    pub(crate) fn wait_satisfied(&self, ev: &ProtocolObject<dyn MTLSharedEvent>, raw: u64) -> bool {
        if raw == 0 || ev.signaledValue() >= raw {
            return true;
        }
        let key = (ev as *const ProtocolObject<dyn MTLSharedEvent>).cast::<()>() as usize;
        self.waited_events.get(&key).is_some_and(|&w| w >= raw)
            || self.signaled_events.get(&key).is_some_and(|&s| s >= raw)
    }

    /// True when this batch only holds queued waits (no passes, signals, fills, or guest jobs yet).
    #[inline]
    pub(crate) fn is_wait_only(&self) -> bool {
        self.passes_encoded == 0 && self.signal_pairs.is_empty()
            && self.owed_fills.is_empty() && self.guest_pending.is_empty()
    }

    /// Merge an unsatisfied wait into `self.waits` + `self.waited_events` (deduplicated by max raw).
    pub(crate) fn record_wait(&mut self, ev: Retained<ProtocolObject<dyn MTLSharedEvent>>, raw: u64) {
        if raw == 0 || ev.signaledValue() >= raw { return; }
        let key = Retained::as_ptr(&ev) as *const () as usize;
        self.waited_events.entry(key).and_modify(|w| *w = (*w).max(raw)).or_insert(raw);
        if let Some((_, cur)) = self.waits.iter_mut().find(|(e, _)| Retained::as_ptr(e) as *const () as usize == key) {
            *cur = (*cur).max(raw);
        } else {
            self.waits.push((ev, raw));
        }
    }

    pub(crate) fn record_signal_pair(
        &mut self,
        ev: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        raw: u64,
    ) {
        let key = Retained::as_ptr(&ev) as *const () as usize;
        self.signaled_events
            .entry(key)
            .and_modify(|s| *s = (*s).max(raw))
            .or_insert(raw);
        if let Some((_, existing)) = self
            .signal_pairs
            .iter_mut()
            .find(|(e, _)| Retained::as_ptr(e) as *const () as usize == key)
        {
            *existing = (*existing).max(raw);
        } else {
            self.signal_pairs.push((ev, raw));
        }
    }

    pub(crate) fn add_extra_alloc(
        &mut self,
        ptr: std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>,
        obj: Retained<AnyObject>,
        alive: Option<Arc<AtomicBool>>,
    ) {
        let key = ptr.as_ptr() as *const () as usize;
        if self.seen_extra.insert(key) {
            self.extra_allocs.push((ptr, obj, alive));
        }
    }

    pub(crate) fn add_transient_ptr(
        &mut self,
        ptr: std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>,
    ) {
        let key = ptr.as_ptr() as *const () as usize;
        if self.seen_transient.insert(key) {
            self.transient_ptrs.push(ptr);
        }
    }

    pub(crate) fn add_transient_ptrs(
        &mut self,
        ptrs: &[std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>],
    ) {
        for &ptr in ptrs {
            self.add_transient_ptr(ptr);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn needs_residency_set(&mut self, set: &ProtocolObject<dyn MTLResidencySet>) -> bool {
        let key = (set as *const ProtocolObject<dyn MTLResidencySet>).cast::<()>() as usize;
        self.seen_residency_sets.insert(key)
    }
}

/// One pooled allocator slot: reset only after `completion_event` reaches `busy_until`.
/// Each slot owns its own `MTL4CommandBuffer` so recording on slot N+1 never mutates
/// a command buffer instance whose commit on slot N is still in flight.
struct AllocSlot {
    alloc: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    #[allow(dead_code)]
    cb: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    cb_raw: *mut c_void,
    /// 0 = free; else completion value that must land before reuse.
    /// Set only when the CB is actually committed (not while merely recording).
    busy_until: u64,
    /// Bytes allocated inside this slot's `SLOT_TLAB_BYTES` partition (reset on acquire).
    slot_tlab_off: usize,
    /// On-demand overflow shared buffer: `(buf, offset, gpu_base, cpu_base, buf_len)`.
    #[allow(clippy::type_complexity)]
    overflow_buf: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, u64, *mut u8, usize)>,
    /// Allocation pointers of every overflow buffer created for this slot (merged into `transient_set`).
    overflow_ptrs: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>>,
    /// Lazily allocated per-slot transient residency set for one-off scratch / overflow TLAB buffers.
    transient_set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// True when `transient_set` has committed allocations that should be cleared on empty reuse.
    transient_populated: bool,
    /// Non-retaining Metal 4 residency sets + command buffers require keeping every transient
    /// allocation, view, residency set, and pipeline alive until GPU completion lands and
    /// `transient_set` is cleared.
    retained: Vec<Retained<AnyObject>>,
}

/// Global registry of Metal 4 queues currently holding an open batched CB (`(queue_id, serial, weak)`).
/// Strict leaf lock: NEVER lock any `Mtl4QueueInner` while holding `MTL4_OPEN_QUEUES`.
static MTL4_OPEN_QUEUES: Mutex<Vec<(usize, u64, Weak<Mutex<Mtl4QueueInner>>)>> =
    Mutex::new(Vec::new());
/// Lock-free count of entries in `MTL4_OPEN_QUEUES` for 0-lock fast-path checks in `completed()`.
static MTL4_OPEN_BATCH_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Monotonic µs timestamp (+1 so 0 means "no activity yet") of the latest Metal 4 submit activity.
static MTL4_LAST_SUBMIT_ACTIVITY_US: AtomicU64 = AtomicU64::new(0);
/// Count of threads currently inside `submit_passes` or `execute_mtl4_submission`.
static MTL4_ACTIVE_SUBMITTERS: AtomicU32 = AtomicU32::new(0);

#[inline]
fn monotonic_activity_us() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_micros().min((u64::MAX - 1) as u128) as u64
}

/// Records lock-free monotonic submit activity so the OpenBatch watchdog knows `TITLE` /
/// `async_encode` is mid-frame and should coalesce across 1–3 ms CPU prep gaps.
#[inline]
pub(crate) fn note_mtl4_submit_activity() {
    let stamp = monotonic_activity_us().saturating_add(1);
    MTL4_LAST_SUBMIT_ACTIVITY_US.fetch_max(stamp, Ordering::Release);
}

/// RAII guard tracking an active `submit_passes` / `execute_mtl4_submission` call.
pub(crate) struct Mtl4SubmitActivityGuard;

impl Mtl4SubmitActivityGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        MTL4_ACTIVE_SUBMITTERS.fetch_add(1, Ordering::AcqRel);
        note_mtl4_submit_activity();
        Self
    }
}

impl Drop for Mtl4SubmitActivityGuard {
    #[inline]
    fn drop(&mut self) {
        note_mtl4_submit_activity();
        MTL4_ACTIVE_SUBMITTERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// True when any submitter guard is currently active OR monotonic submit activity occurred within
/// `window_us` µs.
#[inline]
pub(crate) fn is_cpu_submitting_recently(window_us: u64) -> bool {
    if MTL4_ACTIVE_SUBMITTERS.load(Ordering::Acquire) > 0 {
        return true;
    }
    let last = MTL4_LAST_SUBMIT_ACTIVITY_US.load(Ordering::Acquire);
    if last == 0 {
        return false;
    }
    let now = monotonic_activity_us().saturating_add(1);
    now.saturating_sub(last) <= window_us
}

/// Returns how long until `is_cpu_submitting_recently(window_us)` becomes `false` if no new
/// activity arrives (`None` while a submitter guard is held or when no activity was recorded).
#[inline]
fn remaining_activity_window(window_us: u64) -> Option<std::time::Duration> {
    if MTL4_ACTIVE_SUBMITTERS.load(Ordering::Acquire) > 0 {
        return None;
    }
    let last = MTL4_LAST_SUBMIT_ACTIVITY_US.load(Ordering::Acquire);
    if last == 0 {
        return None;
    }
    let now = monotonic_activity_us().saturating_add(1);
    let elapsed = now.saturating_sub(last);
    if elapsed > window_us {
        Some(std::time::Duration::ZERO)
    } else {
        Some(std::time::Duration::from_micros(
            window_us.saturating_sub(elapsed).saturating_add(1),
        ))
    }
}

#[cfg(test)]
fn clear_submit_activity_for_test() {
    MTL4_LAST_SUBMIT_ACTIVITY_US.store(0, Ordering::Release);
}

#[inline]
pub fn has_any_open_batch() -> bool {
    MTL4_OPEN_BATCH_COUNT.load(Ordering::Acquire) > 0
}

#[inline]
fn effective_batch_deadlines(
    has_owed_fills: bool,
    base_wait_us: u64,
    base_max_age_us: u64,
) -> (std::time::Duration, std::time::Duration) {
    let (wait_us, max_age_us) = if has_owed_fills {
        (
            base_wait_us.min(OPEN_BATCH_OWED_FILL_WAIT_US),
            base_max_age_us.min(OPEN_BATCH_OWED_FILL_MAX_AGE_US),
        )
    } else {
        (base_wait_us, base_max_age_us)
    };
    (
        std::time::Duration::from_micros(wait_us),
        std::time::Duration::from_micros(max_age_us),
    )
}

#[inline]
fn effective_batch_deadlines_with_activity(
    has_owed_fills: bool,
    cpu_active: bool,
    base_wait_us: u64,
    base_max_age_us: u64,
) -> (std::time::Duration, std::time::Duration) {
    if !cpu_active {
        return effective_batch_deadlines(has_owed_fills, base_wait_us, base_max_age_us);
    }
    if base_wait_us == 0 {
        return (std::time::Duration::ZERO, std::time::Duration::ZERO);
    }
    let (wait_us, max_age_us) = if has_owed_fills {
        let max_age = base_max_age_us.min(OPEN_BATCH_ACTIVE_OWED_FILL_MAX_AGE_US);
        let wait = base_wait_us
            .max(OPEN_BATCH_ACTIVE_OWED_FILL_WAIT_US)
            .min(max_age);
        (wait, max_age)
    } else {
        let wait = base_wait_us
            .max(OPEN_BATCH_ACTIVE_WAIT_US)
            .min(base_max_age_us);
        (wait, base_max_age_us)
    };
    (
        std::time::Duration::from_micros(wait_us),
        std::time::Duration::from_micros(max_age_us),
    )
}

fn watchdog_sync() -> &'static (Mutex<bool>, Condvar) {
    static SYNC: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();
    SYNC.get_or_init(|| (Mutex::new(false), Condvar::new()))
}

pub(crate) fn register_open_batch_queue(
    queue_id: usize,
    serial: u64,
    inner: &Arc<Mutex<Mtl4QueueInner>>,
) {
    let mut g = MTL4_OPEN_QUEUES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    g.retain(|(qid, _, w)| *qid != queue_id && w.strong_count() > 0);
    g.push((queue_id, serial, Arc::downgrade(inner)));
    MTL4_OPEN_BATCH_COUNT.store(g.len(), Ordering::Release);
    drop(g);
    wake_batch_watchdog();
}

pub(crate) fn unregister_open_batch_queue(queue_id: usize, serial: u64) {
    let mut g = MTL4_OPEN_QUEUES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    g.retain(|(qid, s, w)| !(*qid == queue_id && *s == serial) && w.strong_count() > 0);
    MTL4_OPEN_BATCH_COUNT.store(g.len(), Ordering::Release);
}

pub(crate) fn unregister_all_for_queue(queue_id: usize) {
    let mut g = MTL4_OPEN_QUEUES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    g.retain(|(qid, _, w)| *qid != queue_id && w.strong_count() > 0);
    MTL4_OPEN_BATCH_COUNT.store(g.len(), Ordering::Release);
}

pub(crate) fn snapshot_other_open_batch_queues(
    except_queue_id: usize,
) -> Vec<(usize, u64, Arc<Mutex<Mtl4QueueInner>>)> {
    let mut g = MTL4_OPEN_QUEUES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    g.retain(|(qid, s, w)| {
        let Some(arc) = w.upgrade() else {
            return false;
        };
        if *qid != except_queue_id {
            out.push((*qid, *s, arc));
        }
        true
    });
    MTL4_OPEN_BATCH_COUNT.store(g.len(), Ordering::Release);
    out
}

fn snapshot_all_open_batch_queues() -> Vec<(usize, u64, Arc<Mutex<Mtl4QueueInner>>)> {
    let mut g = MTL4_OPEN_QUEUES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    g.retain(|(qid, s, w)| {
        let Some(arc) = w.upgrade() else {
            return false;
        };
        out.push((*qid, *s, arc));
        true
    });
    MTL4_OPEN_BATCH_COUNT.store(g.len(), Ordering::Release);
    out
}

/// Flushes any open batched Metal 4 CB whose pending signals cover `event_ptr` (or any pending
/// signal when `any_event` is true) once idle for at least `stale_us` µs (or past `OPEN_BATCH_MAX_AGE_US`).
/// Called on the fast path of `SyncDevice::completed(&fence)` so CPU fence polling never wedges
/// while one-shot mid-frame `GetCompletedValue()` queries keep coalescing intact.
pub(crate) fn flush_mtl4_open_batches_for_event_if_stale(
    event_ptr: usize,
    any_event: bool,
    stale_us: u64,
) -> usize {
    if !has_any_open_batch() {
        return 0;
    }
    let queues = snapshot_all_open_batch_queues();
    if queues.is_empty() {
        return 0;
    }
    let cpu_active = mtl4_batch_wait_override_us().is_none()
        && is_cpu_submitting_recently(OPEN_BATCH_ACTIVITY_WINDOW_US);
    let base_max_age_us = OPEN_BATCH_MAX_AGE_US.max(stale_us);
    let mut flushed = 0usize;
    for (qid, reg_serial, q) in queues {
        objc2::rc::autoreleasepool(|_| {
            let mut inner = q.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref batch) = inner.open_batch else {
                drop(inner);
                unregister_open_batch_queue(qid, reg_serial);
                return;
            };
            let matches_event = if any_event {
                batch.signal_pairs.iter().any(|(ev, raw)| {
                    *raw > 0
                        && ev.signaledValue() < *raw
                        && !inner.committed_signal_satisfied(ev, *raw)
                })
            } else {
                batch.signal_pairs.iter().any(|(ev, raw)| {
                    Retained::as_ptr(ev) as *const () as usize == event_ptr
                        && *raw > 0
                        && ev.signaledValue() < *raw
                        && !inner.committed_signal_satisfied(ev, *raw)
                })
            };
            if !matches_event {
                return;
            }
            let batch_serial = batch.serial;
            let (stale_dur, max_age) = effective_batch_deadlines_with_activity(
                !batch.owed_fills.is_empty(),
                cpu_active,
                stale_us,
                base_max_age_us,
            );
            if batch.last_append_at.elapsed() >= stale_dur || batch.opened_at.elapsed() >= max_age {
                if crate::gfx::flush_mtl4_batch_commit_with_reason(
                    &mut inner,
                    FlushReason::CompletedPoll,
                )
                .unwrap_or(false)
                {
                    flushed += 1;
                }
                drop(inner);
                unregister_open_batch_queue(qid, batch_serial);
            }
        });
    }
    flushed
}

/// Flushes every open batched Metal 4 CB that has been idle for at least `stale_us` µs (or past
/// `OPEN_BATCH_MAX_AGE_US`), regardless of event. Batches carrying `owed_fills` (`WriteValue`)
/// cap their idle/max-age thresholds to `OPEN_BATCH_OWED_FILL_WAIT_US` / `OPEN_BATCH_OWED_FILL_MAX_AGE_US`.
pub(crate) fn flush_all_mtl4_open_batches_if_stale(stale_us: u64) -> usize {
    if !has_any_open_batch() {
        return 0;
    }
    let queues = snapshot_all_open_batch_queues();
    if queues.is_empty() {
        return 0;
    }
    let mut flushed = 0usize;
    for (qid, reg_serial, q) in queues {
        objc2::rc::autoreleasepool(|_| {
            let mut inner = q.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref batch) = inner.open_batch else {
                drop(inner);
                unregister_open_batch_queue(qid, reg_serial);
                return;
            };
            let batch_serial = batch.serial;
            let (stale_dur, max_age) = effective_batch_deadlines(
                !batch.owed_fills.is_empty(),
                stale_us,
                OPEN_BATCH_MAX_AGE_US,
            );
            if batch.last_append_at.elapsed() >= stale_dur || batch.opened_at.elapsed() >= max_age {
                if crate::gfx::flush_mtl4_batch_commit_with_reason(
                    &mut inner,
                    FlushReason::FlushNow,
                )
                .unwrap_or(false)
                {
                    flushed += 1;
                }
                drop(inner);
                unregister_open_batch_queue(qid, batch_serial);
            }
        });
    }
    flushed
}

/// Immediately commits every open batched Metal 4 command buffer across all queues (0 µs delay).
/// Used by CPU `WaitForMemory` / shutdown paths so buffered `BlitOp::Fill` writes become visible.
pub fn flush_mtl4_open_batches_now() -> usize {
    flush_all_mtl4_open_batches_if_stale(0)
}

fn wake_batch_watchdog() {
    static THREAD: OnceLock<()> = OnceLock::new();
    THREAD.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("mtl4-batch-flush".into())
            .spawn(|| {
                loop {
                    {
                        let (lock, cv) = watchdog_sync();
                        let mut armed = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while !*armed {
                            armed = cv.wait(armed).unwrap_or_else(|e| e.into_inner());
                        }
                        *armed = false;
                    }
                    loop {
                        let queues = snapshot_all_open_batch_queues();
                        if queues.is_empty() {
                            break;
                        }
                        let base_wait_us = mtl4_batch_wait_us();
                        let base_max_age_us = OPEN_BATCH_MAX_AGE_US.max(base_wait_us);
                        let fallback_wait = std::time::Duration::from_micros(base_wait_us);
                        let cpu_active = mtl4_batch_wait_override_us().is_none()
                            && is_cpu_submitting_recently(OPEN_BATCH_ACTIVITY_WINDOW_US);
                        let activity_rem = if cpu_active {
                            remaining_activity_window(OPEN_BATCH_ACTIVITY_WINDOW_US)
                        } else {
                            None
                        };
                        let mut next_sleep: Option<std::time::Duration> = None;
                        let mut any_open = false;
                        for (qid, reg_serial, q) in queues {
                            objc2::rc::autoreleasepool(|_| {
                                let mut inner = q.lock().unwrap_or_else(|e| e.into_inner());
                                let Some(ref batch) = inner.open_batch else {
                                    drop(inner);
                                    unregister_open_batch_queue(qid, reg_serial);
                                    return;
                                };
                                let batch_serial = batch.serial;
                                let (wait_dur, max_age) = effective_batch_deadlines_with_activity(
                                    !batch.owed_fills.is_empty(),
                                    cpu_active,
                                    base_wait_us,
                                    base_max_age_us,
                                );
                                let idle = batch.last_append_at.elapsed();
                                let age = batch.opened_at.elapsed();
                                if idle >= wait_dur || age >= max_age {
                                    let reason = if age >= max_age && idle < wait_dur {
                                        FlushReason::WatchdogAge
                                    } else {
                                        FlushReason::WatchdogIdle
                                    };
                                    let _ = crate::gfx::flush_mtl4_batch_commit_with_reason(
                                        &mut inner,
                                        reason,
                                    );
                                    drop(inner);
                                    unregister_open_batch_queue(qid, batch_serial);
                                } else {
                                    any_open = true;
                                    let mut rem = wait_dur
                                        .saturating_sub(idle)
                                        .min(max_age.saturating_sub(age));
                                    if let Some(act_rem) = activity_rem {
                                        rem = rem.min(act_rem);
                                    }
                                    next_sleep = Some(match next_sleep {
                                        Some(cur) => cur.min(rem),
                                        None => rem,
                                    });
                                }
                            });
                        }
                        if !any_open {
                            break;
                        }
                        let sleep_for = next_sleep
                            .unwrap_or(fallback_wait)
                            .max(std::time::Duration::from_micros(100));
                        let (lock, cv) = watchdog_sync();
                        let mut armed = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if !*armed {
                            let (g, _) = cv
                                .wait_timeout(armed, sleep_for)
                                .unwrap_or_else(|e| e.into_inner());
                            armed = g;
                        }
                        *armed = false;
                    }
                }
            });
    });
    let (lock, cv) = watchdog_sync();
    let mut armed = lock.lock().unwrap_or_else(|e| e.into_inner());
    *armed = true;
    cv.notify_one();
}

/// Per-queue Metal 4 inner state (protected by `Mutex` so cross-queue waits and the
/// background idle watchdog can flush an open batched CB safely without data races).
pub(crate) struct Mtl4QueueInner {
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    /// Retained MTL4CommandQueue (raw alias `queue_raw` for the ObjC shim).
    #[allow(dead_code)]
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    queue_raw: *mut c_void,
    #[allow(dead_code)]
    args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    args_raw: *mut c_void,
    #[allow(dead_code)]
    vs_ms_args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    vs_ms_args_raw: *mut c_void,
    #[allow(dead_code)]
    os_args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    os_args_raw: *mut c_void,
    #[allow(dead_code)]
    fs_args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    fs_args_raw: *mut c_void,
    #[allow(dead_code)]
    mesh_dilate_args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    mesh_dilate_args_raw: *mut c_void,
    #[allow(dead_code)]
    present_fs_args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    present_fs_args_raw: *mut c_void,
    allocators: Vec<AllocSlot>,
    alloc_cursor: usize,
    /// Active allocator ring index while encoding (`begin_cb` .. `end_cb`/`abort_cb`); drives TLAB partition.
    active_slot: Option<usize>,
    /// Slot reserved by `begin_cb` until `commit` / `abort_cb` (survives `end_cb`).
    pending_slot: Option<usize>,
    /// Completion mark for the open recording; applied as `busy_until` only at `commit`.
    pending_completion: Option<u64>,
    /// Encoder from the open begin (for orphan abort when the submitter skips `abort_cb`).
    pending_enc: *mut c_void,
    /// Currently open batched CB state (`BAREMETAL_METAL4_BATCH`).
    pub(crate) open_batch: Option<OpenBatch>,
    tlab: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Cached `tlab.gpuAddress()` & `tlab.contents()` (read once in `try_create`).
    tlab_gpu_base: u64,
    tlab_cpu_base: *mut u8,
    /// 48-byte static buffer holding `[0u16, 1u16, 2u16]` at 16-byte offsets for `UNIFORMS`.
    index_type_consts: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Cached `index_type_consts.gpuAddress()` (read once in `try_create`).
    index_type_gpu_base: u64,
    /// Dedicated residency set containing `tlab` + `index_type_consts`, attached to the MTL4 queue.
    #[allow(dead_code)]
    tlab_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    /// Device-wide shared sticky residency set for non-pool/non-heap allocations (RTs, textures,
    /// non-resident pool buffers, guest bufs). Attached ONCE to `self.queue`; committed ONLY when
    /// a brand-new allocation pointer is seen, and pruned safely via 2-step `work_mark`/`work_done`.
    extra: Arc<Mutex<Mtl4ExtraResidency>>,
    /// Long-lived heap/RT residency sets attached ONCE to `self.queue` (never per-CB!).
    queue_residency_sets: Vec<usize>,
    #[allow(dead_code)]
    retained_queue_sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    pub(crate) completion_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    completion_value: u64,
    /// Last `queue.2` order sequence signaled by this `MTL4CommandQueue` so consecutive Metal 4
    /// submissions can order via `barrierAfterQueueStages` instead of a shared-event stall.
    last_order_seq: u64,
    /// `Queue::m3_submit_epoch()` observed at the last Metal 4 commit; any intervening Metal 3
    /// submit (including 0-pass/elided submits) bumps the epoch and invalidates `same_mtl4_prev`.
    last_m3_epoch: u64,
    /// Trailing `MTLStages` mask produced by the most recent Metal 4 commit on this queue.
    last_queue_stages: u64,
    /// True when the most recent Metal 4 commit ended with a non-UAV render pass (eligible for
    /// Fragment -> Fragment TBDR overlap on a consecutive render pass).
    last_ended_render_only: bool,
    /// True when the most recent Metal 4 commit ended with an unconsumed aliasing barrier
    /// (e.g. an empty `BarrierBefore::Aliasing` compute pass or 0-draw render pass right before flush).
    last_pending_aliasing: bool,
    /// CB commits made asynchronously by watchdog / cross-queue flush, drained into `Metal::committed`.
    unaccounted_commits: u64,
    /// Events already waited on or signaled by earlier committed CBs on THIS `MTL4CommandQueue`
    /// (pruned as soon as `ev.signaledValue() >= raw`; retained while in-flight to avoid ABA).
    committed_events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    /// Events strictly SIGNALED by earlier committed CBs on THIS `MTL4CommandQueue` (never waits;
    /// pruned once `ev.signaledValue() >= raw`). Used so cross-queue waits for already-committed
    /// values `<= r` never needlessly flush a newer `OpenBatch` carrying `s > r` on the same fence.
    committed_signals: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    /// True once this queue has ever encoded a graphics pass (`Pass::Render`, `ClearColorRects`,
    /// or `Upscale`), distinguishing the primary Direct/Graphics queue from secondary Copy/Compute
    /// queues so graphics-queue blits coalesce inside `OpenBatch` with intra-CB aliasing barriers.
    has_seen_render: bool,
    /// Consecutive `failed && gpu_s <= 0.5 ms` CB completions; >= 2 triggers fresh `MTL4CommandQueue`
    /// recreation in `begin_cb` so a poisoned AGX queue never wedges gameplay.
    consecutive_zero_fails: Arc<std::sync::atomic::AtomicU32>,
    /// Reusable scratch containers for `Mtl4TransientCollector` (always empty of retained handles
    /// between submits: `retained` is moved into `retain_drain_for_active_slot`).
    pub(crate) collector_scratch: crate::gfx::Mtl4TransientCollector,
    /// Single pooled `MTL4RenderPassDescriptor` populated right before `open_render_encoder`,
    /// avoiding ~200 ObjC `+new`/dealloc cycles/frame across render and `ClearColorRects` passes.
    pooled_rpd: Retained<MTL4RenderPassDescriptor>,
    pooled_rpd_color_count: usize,
    pooled_rpd_has_depth: bool,
    pooled_rpd_has_stencil: bool,
    pooled_rpd_layers: usize,
    pooled_rpd_default_samples: usize,
    /// Device-shared lazy inline compute clear PSOs (`BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1`).
    inline_clear_psos: Arc<OnceLock<Result<InlineClearPsos, String>>>,
}

// SAFETY: Metal objects are usable across threads when externally synchronized via `Mutex`.
unsafe impl Send for Mtl4QueueInner {}

/// Per-queue Metal 4 handle stored on `Queue.5`.
pub(crate) struct Mtl4Queue {
    inner: Arc<Mutex<Mtl4QueueInner>>,
    /// TITLE-only cache of the last `pool_set` pointer attached to `inner` (avoids locking on steady-state submits).
    attached_pool_set: Cell<usize>,
    /// TITLE-only last `queue.3` order sequence queued/committed to this Metal 4 queue.
    queued_order_seq: Cell<u64>,
    /// TITLE-only `Queue::m3_submit_epoch()` observed at `queued_order_seq`.
    queued_m3_epoch: Cell<u64>,
}

// SAFETY: `Arc<Mutex<Mtl4QueueInner>>` is `Send` because `Mtl4QueueInner: Send`; `Cell` fields are `Send`.
unsafe impl Send for Mtl4Queue {}

impl Drop for Mtl4Queue {
    fn drop(&mut self) {
        crate::gfx::async_encode::drain();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref batch) = inner.open_batch {
            let qid = batch.queue_id;
            let has_signals = !batch.signal_pairs.is_empty();
            if has_signals {
                let _ = crate::gfx::flush_mtl4_batch_commit_with_reason(
                    &mut inner,
                    FlushReason::Other,
                );
            } else if let Some(mut batch) = inner.open_batch.take() {
                if let Some(cenc) = batch.open_compute_enc.take() {
                    inner.close_encoder(cenc);
                }
                inner.abort_cb(batch.mark);
                drop(batch);
            }
            drop(inner);
            unregister_all_for_queue(qid);
        }
    }
}

impl Drop for Mtl4QueueInner {
    fn drop(&mut self) {
        if let Some(mut batch) = self.open_batch.take() {
            if let Some(cenc) = batch.open_compute_enc.take() {
                self.close_encoder(cenc);
            }
            self.abort_cb(batch.mark);
            drop(batch);
        }
        // Clear non-retaining per-slot transient_set BEFORE dropping `slot.retained`.
        // Shared `self.extra` cleans up its own `extra_set` when the last `Arc` drops.
        for slot in &mut self.allocators {
            if slot.transient_populated {
                if let Some(ref set) = slot.transient_set {
                    set.removeAllAllocations();
                    set.commit();
                }
                slot.transient_populated = false;
            }
            slot.overflow_ptrs.clear();
            slot.overflow_buf = None;
            slot.retained.clear();
        }
        // Retained handles own the objects; raw copies are non-owning aliases for the shim.
        let _ = self.queue_raw;
        let _ = self.args_raw;
        let _ = self.vs_ms_args_raw;
        let _ = self.os_args_raw;
        let _ = self.fs_args_raw;
        let _ = self.mesh_dilate_args_raw;
        let _ = self.present_fs_args_raw;
    }
}

impl Mtl4Queue {
    #[allow(dead_code)]
    pub(crate) fn try_create(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        let extra = Arc::new(Mutex::new(Mtl4ExtraResidency::try_create(dev)?));
        Self::try_create_shared(dev, extra)
    }

    pub(crate) fn try_create_shared(
        dev: &ProtocolObject<dyn MTLDevice>,
        extra: Arc<Mutex<Mtl4ExtraResidency>>,
    ) -> Option<Self> {
        Some(Self {
            inner: Arc::new(Mutex::new(Mtl4QueueInner::try_create_with_extra(
                dev, extra,
            )?)),
            attached_pool_set: Cell::new(0),
            queued_order_seq: Cell::new(0),
            queued_m3_epoch: Cell::new(0),
        })
    }

    #[inline]
    pub(crate) fn lock(&self) -> MutexGuard<'_, Mtl4QueueInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    pub(crate) fn clone_inner_arc(&self) -> Arc<Mutex<Mtl4QueueInner>> {
        Arc::clone(&self.inner)
    }

    #[inline]
    pub(crate) fn attached_pool_set(&self) -> usize {
        self.attached_pool_set.get()
    }

    #[inline]
    pub(crate) fn set_attached_pool_set(&self, ptr: usize) {
        self.attached_pool_set.set(ptr);
    }

    #[inline]
    pub(crate) fn queued_order_seq(&self) -> u64 {
        self.queued_order_seq.get()
    }

    #[inline]
    pub(crate) fn queued_m3_epoch(&self) -> u64 {
        self.queued_m3_epoch.get()
    }

    #[inline]
    pub(crate) fn set_queued_order(&self, seq: u64, m3_epoch: u64) {
        self.queued_order_seq.set(seq);
        self.queued_m3_epoch.set(m3_epoch);
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn arc(&self) -> &Arc<Mutex<Mtl4QueueInner>> {
        &self.inner
    }

    #[inline]
    pub(crate) fn last_order_seq(&self) -> u64 {
        self.lock().last_order_seq()
    }

    #[inline]
    pub(crate) fn last_m3_epoch(&self) -> u64 {
        self.lock().last_m3_epoch()
    }

    #[inline]
    pub(crate) fn signal_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
        self.lock().signal_event(event, value);
    }

    #[inline]
    pub(crate) fn ensure_queue_residency_set(
        &mut self,
        set: &Retained<ProtocolObject<dyn MTLResidencySet>>,
    ) {
        self.lock().ensure_queue_residency_set(set);
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn remove_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        self.lock().remove_residency_set(set);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_open_batch(&self) -> bool {
        self.lock().has_open_batch()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn extra_set_commits(&self) -> u64 {
        self.lock().extra_set_commits()
    }
}

impl Mtl4QueueInner {
    fn new_residency_set(
        dev: &ProtocolObject<dyn MTLDevice>,
        why: &str,
    ) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        match dev.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()) {
            Ok(s) => Some(crate::gfx::track_residency_set(s)),
            Err(e) => {
                log_unavailable_once(&format!("{why}: {e}"));
                None
            }
        }
    }

    fn new_arg_table_with_textures(
        dev: &ProtocolObject<dyn MTLDevice>,
        max_buffers: usize,
        max_textures: usize,
        why: &str,
    ) -> Option<(Retained<ProtocolObject<dyn MTL4ArgumentTable>>, *mut c_void)> {
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(max_buffers);
        desc.setMaxTextureBindCount(max_textures);
        desc.setInitializeBindings(true);
        match dev.newArgumentTableWithDescriptor_error(&desc) {
            Ok(t) => {
                let raw = Retained::as_ptr(&t) as *mut c_void;
                Some((t, raw))
            }
            Err(e) => {
                log_unavailable_once(&format!("{why}: {e}"));
                None
            }
        }
    }

    fn new_arg_table(
        dev: &ProtocolObject<dyn MTLDevice>,
        max_buffers: usize,
        why: &str,
    ) -> Option<(Retained<ProtocolObject<dyn MTL4ArgumentTable>>, *mut c_void)> {
        Self::new_arg_table_with_textures(dev, max_buffers, 0, why)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn try_create(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        let extra = Arc::new(Mutex::new(Mtl4ExtraResidency::try_create(dev)?));
        Self::try_create_with_extra(dev, extra)
    }

    pub(crate) fn try_create_with_extra(
        dev: &ProtocolObject<dyn MTLDevice>,
        extra: Arc<Mutex<Mtl4ExtraResidency>>,
    ) -> Option<Self> {
        if !shim_available(dev) {
            log_unavailable_once("macOS 26 / newMTL4CommandQueue missing");
            return None;
        }
        let queue = dev.newMTL4CommandQueue().or_else(|| {
            log_unavailable_once("newMTL4CommandQueue returned nil");
            None
        })?;
        let (args, args_raw) = Self::new_arg_table(dev, 31, "newArgumentTable (compute) failed")?;
        let (vs_ms_args, vs_ms_args_raw) =
            Self::new_arg_table(dev, 31, "newArgumentTable (vs/ms) failed")?;
        let (os_args, os_args_raw) =
            Self::new_arg_table(dev, 31, "newArgumentTable (object) failed")?;
        let (fs_args, fs_args_raw) =
            Self::new_arg_table(dev, 31, "newArgumentTable (fragment) failed")?;
        let (mesh_dilate_args, mesh_dilate_args_raw) =
            Self::new_arg_table(dev, 1, "newArgumentTable (mesh dilate) failed")?;
        let (present_fs_args, present_fs_args_raw) = Self::new_arg_table_with_textures(
            dev,
            4,
            4,
            "newArgumentTable (present fragment) failed",
        )?;
        let mut allocators = Vec::with_capacity(ALLOCATOR_RING);
        for _ in 0..ALLOCATOR_RING {
            let Some(a) = dev.newCommandAllocator() else {
                log_unavailable_once("newCommandAllocator returned nil");
                return None;
            };
            let Some(cb) = dev.newCommandBuffer() else {
                log_unavailable_once("newCommandBuffer returned nil");
                return None;
            };
            let cb_raw = Retained::as_ptr(&cb) as *mut c_void;
            allocators.push(AllocSlot {
                alloc: a,
                cb,
                cb_raw,
                busy_until: 0,
                slot_tlab_off: 0,
                overflow_buf: None,
                overflow_ptrs: Vec::new(),
                transient_set: None,
                transient_populated: false,
                retained: Vec::new(),
            });
        }
        let tlab = dev
            .newBufferWithLength_options(TLAB_BYTES, MTLResourceOptions::StorageModeShared)
            .or_else(|| {
                log_unavailable_once("TLAB buffer allocation failed");
                None
            })?;
        let index_type_consts = dev
            .newBufferWithLength_options(
                INDEX_TYPE_CONST_BYTES,
                MTLResourceOptions::StorageModeShared,
            )
            .or_else(|| {
                log_unavailable_once("index_type_consts buffer allocation failed");
                None
            })?;
        // SAFETY: freshly allocated 48-byte shared buffer; populate `[0u16, 1u16, 2u16]` at 16B offsets.
        unsafe {
            let base = index_type_consts.contents().as_ptr().cast::<u8>();
            std::ptr::write_bytes(base, 0, INDEX_TYPE_CONST_BYTES);
            for (i, val) in [0u16, 1u16, 2u16].into_iter().enumerate() {
                std::ptr::copy_nonoverlapping(
                    val.to_le_bytes().as_ptr(),
                    base.add(i * INDEX_TYPE_CONST_STRIDE),
                    2,
                );
            }
        }
        let tlab_set = Self::new_residency_set(dev, "TLAB residency set failed")?;
        tlab_set.addAllocation(ProtocolObject::from_ref(&*tlab));
        tlab_set.addAllocation(ProtocolObject::from_ref(&*index_type_consts));
        tlab_set.commit();
        let completion_event = crate::gfx::track_event(dev.newSharedEvent().or_else(|| {
            log_unavailable_once("completion shared event failed");
            None
        })?);
        let queue_raw = Retained::as_ptr(&queue) as *mut c_void;
        let tlab_gpu_base = tlab.gpuAddress();
        let tlab_cpu_base = tlab.contents().as_ptr().cast::<u8>();
        let index_type_gpu_base = index_type_consts.gpuAddress();
        // TLAB + index_type_consts + device-wide sticky extra_set are attached ONCE to the MTL4 queue.
        let inline_clear_psos = {
            let ex = extra.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                bm_mtl4_queue_add_residency_set(queue_raw, as_void(&*tlab_set));
                bm_mtl4_queue_add_residency_set(queue_raw, as_void(ex.residency_set()));
            }
            Arc::clone(&ex.inline_clear_psos)
        };
        Some(Self {
            dev: dev.retain(),
            queue,
            queue_raw,
            args,
            args_raw,
            vs_ms_args,
            vs_ms_args_raw,
            os_args,
            os_args_raw,
            fs_args,
            fs_args_raw,
            mesh_dilate_args,
            mesh_dilate_args_raw,
            present_fs_args,
            present_fs_args_raw,
            allocators,
            alloc_cursor: 0,
            active_slot: None,
            pending_slot: None,
            pending_completion: None,
            pending_enc: std::ptr::null_mut(),
            open_batch: None,
            tlab,
            tlab_gpu_base,
            tlab_cpu_base,
            index_type_consts,
            index_type_gpu_base,
            tlab_set,
            extra,
            queue_residency_sets: Vec::new(),
            retained_queue_sets: Vec::new(),
            completion_event,
            completion_value: 0,
            last_order_seq: 0,
            last_m3_epoch: 0,
            last_queue_stages: STAGE_ALL_UNIFIED_RENDER,
            last_ended_render_only: false,
            last_pending_aliasing: false,
            unaccounted_commits: 0,
            committed_events: Vec::new(),
            committed_signals: Vec::new(),
            has_seen_render: false,
            consecutive_zero_fails: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            collector_scratch: crate::gfx::Mtl4TransientCollector::new(),
            pooled_rpd: MTL4RenderPassDescriptor::new(),
            pooled_rpd_color_count: 0,
            pooled_rpd_has_depth: false,
            pooled_rpd_has_stencil: false,
            pooled_rpd_layers: 0,
            pooled_rpd_default_samples: 0,
            inline_clear_psos,
        })
    }

    /// Device-shared lazy inline compute color clear pipeline cache (no hot-path lock).
    #[inline]
    pub(crate) fn inline_clear_psos_cell(&self) -> Arc<OnceLock<Result<InlineClearPsos, String>>> {
        Arc::clone(&self.inline_clear_psos)
    }

    /// Run `f` against the device-wide sticky `extra_ids` set under its leaf lock.
    #[inline]
    pub(crate) fn with_extra_ids<R>(&self, f: impl FnOnce(&FastSet<usize>) -> R) -> R {
        let ex = self.extra.lock().unwrap_or_else(|e| e.into_inner());
        f(ex.extra_ids())
    }

    #[inline]
    pub(crate) fn note_unaccounted_commit(&mut self) {
        self.unaccounted_commits = self.unaccounted_commits.saturating_add(1);
    }

    #[inline]
    pub(crate) fn take_unaccounted_commits(&mut self) -> u64 {
        std::mem::take(&mut self.unaccounted_commits)
    }

    #[inline]
    pub(crate) fn args_raw(&self) -> *mut c_void {
        self.args_raw
    }

    #[inline]
    pub(crate) fn vs_ms_args_raw(&self) -> *mut c_void {
        self.vs_ms_args_raw
    }

    #[inline]
    pub(crate) fn os_args_raw(&self) -> *mut c_void {
        self.os_args_raw
    }

    #[inline]
    pub(crate) fn fs_args_raw(&self) -> *mut c_void {
        self.fs_args_raw
    }

    #[inline]
    pub(crate) fn mesh_dilate_args_raw(&self) -> *mut c_void {
        self.mesh_dilate_args_raw
    }

    #[inline]
    pub(crate) fn present_fs_args_raw(&self) -> *mut c_void {
        self.present_fs_args_raw
    }

    #[inline]
    pub(crate) fn has_open_batch(&self) -> bool {
        self.open_batch.is_some()
    }

    #[inline]
    pub(crate) fn note_seen_render(&mut self) {
        self.has_seen_render = true;
    }

    #[inline]
    pub(crate) fn has_seen_render(&self) -> bool {
        self.has_seen_render
    }

    /// Record an `MTLSharedEvent` value strictly SIGNALED by a committed CB on THIS queue.
    pub(crate) fn record_committed_signal(&mut self, ev: &ProtocolObject<dyn MTLSharedEvent>, raw: u64) {
        if raw == 0 || ev.signaledValue() >= raw {
            return;
        }
        let key = (ev as *const ProtocolObject<dyn MTLSharedEvent>).cast::<()>() as usize;
        let mut found = false;
        self.committed_signals.retain_mut(|(e, r)| {
            if e.signaledValue() >= *r {
                return false;
            }
            if Retained::as_ptr(e) as *const () as usize == key {
                *r = (*r).max(raw);
                found = true;
            }
            true
        });
        if !found {
            self.committed_signals.push((ev.retain(), raw));
        }
    }

    /// True if `(ev, raw)` has landed OR was already SIGNALED by an earlier committed CB on THIS queue.
    pub(crate) fn committed_signal_satisfied(&self, ev: &ProtocolObject<dyn MTLSharedEvent>, raw: u64) -> bool {
        if raw == 0 || ev.signaledValue() >= raw {
            return true;
        }
        let key = (ev as *const ProtocolObject<dyn MTLSharedEvent>).cast::<()>() as usize;
        self.committed_signals
            .iter()
            .any(|(e, r)| Retained::as_ptr(e) as *const () as usize == key && *r >= raw)
    }

    /// True when `self.open_batch` owes at least one unsatisfied, not-yet-committed signal in `waits`.
    /// Skips flushing when an earlier committed CB on this queue already signaled `>= raw` for `ev`,
    /// or when `open_batch`'s pending signal on `ev` is `< raw`.
    pub(crate) fn open_batch_owes_any_wait(
        &self,
        waits: &[(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)],
    ) -> bool {
        let Some(ref batch) = self.open_batch else {
            return false;
        };
        let order_key = Retained::as_ptr(&batch.order_event) as *const () as usize;
        waits.iter().any(|(ev, raw)| {
            if *raw == 0 || ev.signaledValue() >= *raw {
                return false;
            }
            if self.committed_signal_satisfied(ev, *raw) {
                return false;
            }
            let key = Retained::as_ptr(ev) as *const () as usize;
            if key == order_key {
                batch.reserved_order_seq == 0 || batch.reserved_order_seq >= *raw
            } else {
                batch.signaled_events.get(&key).is_some_and(|&s| s >= *raw)
            }
        })
    }

    /// Record an `MTLSharedEvent` value already waited on or signaled by a committed CB on THIS queue.
    pub(crate) fn record_committed_event(&mut self, ev: &Retained<ProtocolObject<dyn MTLSharedEvent>>, raw: u64) {
        if raw == 0 || ev.signaledValue() >= raw { return; }
        let key = Retained::as_ptr(ev) as *const () as usize;
        let mut found = false;
        self.committed_events.retain_mut(|(e, r)| {
            if e.signaledValue() >= *r { return false; }
            if Retained::as_ptr(e) as *const () as usize == key { *r = (*r).max(raw); found = true; }
            true
        });
        if !found { self.committed_events.push((ev.clone(), raw)); }
    }

    /// True if `(ev, raw)` has landed OR was already waited/signaled by an earlier committed CB on THIS queue.
    pub(crate) fn committed_event_satisfied(&self, ev: &ProtocolObject<dyn MTLSharedEvent>, raw: u64) -> bool {
        if raw == 0 || ev.signaledValue() >= raw { return true; }
        let key = (ev as *const ProtocolObject<dyn MTLSharedEvent>).cast::<()>() as usize;
        self.committed_events.iter().any(|(e, r)| Retained::as_ptr(e) as *const () as usize == key && *r >= raw)
    }

    /// True if `(ev, raw)` is already satisfied on THIS queue (landed, committed earlier, or in OpenBatch).
    pub(crate) fn wait_satisfied_on_queue(&self, ev: &ProtocolObject<dyn MTLSharedEvent>, raw: u64) -> bool {
        self.committed_event_satisfied(ev, raw)
            || self.open_batch.as_ref().is_some_and(|b| b.wait_satisfied(ev, raw))
    }

    #[inline]
    pub(crate) fn slot_remaining_tlab(&self) -> usize {
        match self.active_slot {
            Some(idx) => SLOT_TLAB_BYTES.saturating_sub(self.allocators[idx].slot_tlab_off),
            None => 0,
        }
    }

    /// GPU address of the static 2-byte index-type constant word (`0` = arrays, `1` = u16, `2` = u32).
    #[inline]
    pub(crate) fn index_type_gpu_address(&self, index_type: u16) -> u64 {
        let idx = (index_type as u64).min(2);
        self.index_type_gpu_base + idx * INDEX_TYPE_CONST_STRIDE as u64
    }

    #[inline]
    pub(crate) fn last_order_seq(&self) -> u64 {
        self.last_order_seq
    }

    #[inline]
    pub(crate) fn set_last_order_seq(&mut self, seq: u64) {
        self.last_order_seq = seq;
    }

    #[inline]
    pub(crate) fn last_m3_epoch(&self) -> u64 {
        self.last_m3_epoch
    }

    #[inline]
    pub(crate) fn set_last_m3_epoch(&mut self, epoch: u64) {
        self.last_m3_epoch = epoch;
    }

    #[inline]
    pub(crate) fn last_queue_stages(&self) -> (u64, bool) {
        (self.last_queue_stages, self.last_ended_render_only)
    }

    #[inline]
    pub(crate) fn set_last_queue_stages(&mut self, stages: u64, render_only: bool) {
        self.last_queue_stages = stages;
        self.last_ended_render_only = render_only;
    }

    #[inline]
    pub(crate) fn set_last_pending_aliasing(&mut self, pending: bool) {
        self.last_pending_aliasing = pending;
    }

    #[inline]
    pub(crate) fn take_last_pending_aliasing(&mut self) -> bool {
        std::mem::replace(&mut self.last_pending_aliasing, false)
    }

    /// Retain an Objective-C object on the active/pending allocator slot until GPU completion
    /// lands and `slot.transient_set` has been cleared.
    pub(crate) fn retain_for_active_slot(&mut self, obj: Retained<AnyObject>) {
        if let Some(idx) = self.active_slot.or(self.pending_slot) {
            self.allocators[idx].retained.push(obj);
        }
    }

    /// Retain a batch of Objective-C objects on the active/pending allocator slot until GPU completion.
    pub(crate) fn retain_batch_for_active_slot(&mut self, objs: Vec<Retained<AnyObject>>) {
        if let Some(idx) = self.active_slot.or(self.pending_slot) {
            let slot = &mut self.allocators[idx];
            if slot.retained.is_empty() {
                slot.retained = objs;
            } else {
                slot.retained.extend(objs);
            }
        }
    }

    /// Move all retained Objective-C objects out of `objs` onto the active/pending allocator slot
    /// until GPU completion, preserving `objs`'s heap buffer for scratch reuse without ever
    /// dropping or shortening any retained handle's lifetime.
    pub(crate) fn retain_drain_for_active_slot(&mut self, objs: &mut Vec<Retained<AnyObject>>) {
        if objs.is_empty() {
            return;
        }
        if let Some(idx) = self.active_slot.or(self.pending_slot) {
            let slot = &mut self.allocators[idx];
            if slot.retained.is_empty() && slot.retained.capacity() < objs.len() {
                std::mem::swap(&mut slot.retained, objs);
            } else {
                slot.retained.append(objs);
            }
        } else {
            objs.clear();
        }
    }

    pub(crate) fn add_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        // SAFETY: both pointers are live Metal objects; selector verified in MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_add_residency_set(self.queue_raw, as_void(set));
        }
    }

    /// Attach a long-lived residency set (`heap_set`, `rt_set`) ONCE to `self.queue` instead of
    /// per-CB `useResidencySet:` (which forces AGX to page 10+ GiB on every command buffer).
    pub(crate) fn ensure_queue_residency_set(
        &mut self,
        set: &Retained<ProtocolObject<dyn MTLResidencySet>>,
    ) {
        let key = Retained::as_ptr(set) as *const u8 as usize;
        if !self.queue_residency_sets.contains(&key) {
            self.add_residency_set(set);
            self.queue_residency_sets.push(key);
            self.retained_queue_sets.push(set.clone());
        }
    }

    /// Ensure non-pool/non-heap allocations sit in the shared device-wide sticky `extra_set`.
    /// Only commits when at least one allocation pointer is unseen (0 commits in steady state).
    pub(crate) fn ensure_extra_allocations(&mut self, allocs: &[ExtraAlloc]) {
        if allocs.is_empty() {
            return;
        }
        let mut ex = self.extra.lock().unwrap_or_else(|e| e.into_inner());
        ex.ensure_allocations(allocs);
    }

    /// Same as [`Self::ensure_extra_allocations`], reusing an already-held `RESIDENCY.changes()`
    /// read guard to avoid a reentrant `RwLock::read` deadlock against `RESIDENCY.stop()`.
    pub(crate) fn ensure_extra_allocations_with_gate(
        &mut self,
        allocs: &[ExtraAlloc],
        gate: &std::sync::RwLockReadGuard<'_, bool>,
    ) {
        if allocs.is_empty() {
            return;
        }
        let mut ex = self.extra.lock().unwrap_or_else(|e| e.into_inner());
        ex.ensure_allocations_with_gate(allocs, gate);
    }

    #[cfg(test)]
    pub(crate) fn extra_set_commits(&self) -> u64 {
        self.extra
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extra_set_commits()
    }

    #[cfg(test)]
    pub(crate) fn extra_set_allocated_size(&self) -> u64 {
        self.extra
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated_size()
    }

    #[cfg(test)]
    pub(crate) fn extra_set_live_len(&self) -> usize {
        self.extra
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .live_len()
    }

    #[cfg(test)]
    pub(crate) fn prune_extra_residency(&self, force_scan: bool) -> usize {
        self.extra
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prune_dead(force_scan)
    }

    #[cfg(test)]
    pub(crate) fn extra_prune_scans(&self) -> u64 {
        self.extra
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prune_scans()
    }

    #[cfg(test)]
    pub(crate) fn allocated_transient_sets(&self) -> usize {
        self.allocators
            .iter()
            .filter(|s| s.transient_set.is_some())
            .count()
    }

    #[allow(dead_code)]
    pub(crate) fn remove_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        // SAFETY: both pointers are live Metal objects; selector verified in MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_remove_residency_set(self.queue_raw, as_void(set));
        }
    }

    fn reclaim_allocators(&mut self) {
        let landed = self.completion_event.signaledValue();
        for slot in &mut self.allocators {
            if slot.busy_until != 0 && landed >= slot.busy_until {
                // Clear non-retaining transient_set FIRST, then drop retained objects, then reset allocator.
                if slot.transient_populated {
                    if let Some(ref set) = slot.transient_set {
                        set.removeAllAllocations();
                        set.commit();
                    }
                    slot.transient_populated = false;
                }
                slot.overflow_ptrs.clear();
                slot.overflow_buf = None;
                slot.retained.clear();
                // SAFETY: allocator is idle (completion value landed).
                unsafe {
                    bm_mtl4_allocator_reset(Retained::as_ptr(&slot.alloc) as *mut c_void);
                }
                slot.busy_until = 0;
            }
        }
        // Safe 2-step eviction pruning on the shared `extra_set` (runs without requiring all slots idle).
        self.extra
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prune_dead(false);
        self.committed_events
            .retain(|(ev, raw)| ev.signaledValue() < *raw);
        self.committed_signals
            .retain(|(ev, raw)| ev.signaledValue() < *raw);
    }

    /// Drop an uncommitted recording left by an early-return path that skipped `abort_cb`/`abort_encode`.
    fn abort_orphan_recording(&mut self) {
        let _ = self.open_batch.take();
        let Some(idx) = self.pending_slot.take() else {
            self.pending_completion = None;
            self.active_slot = None;
            self.pending_enc = std::ptr::null_mut();
            return;
        };
        let _mark = self.pending_completion.take();
        let enc = std::mem::replace(&mut self.pending_enc, std::ptr::null_mut());
        let cb_still_open = self.active_slot.take().is_some();
        let cb_raw = self.allocators[idx].cb_raw;
        if !enc.is_null() {
            // SAFETY: encoder retained from open_*_encoder; end without commit.
            unsafe {
                bm_mtl4_enc_end(enc);
                bm_mtl4_release(enc);
            }
        }
        if cb_still_open {
            // SAFETY: CB still open (end_cb not yet called).
            unsafe {
                bm_mtl4_cb_end(cb_raw);
            }
        }
        let slot = &mut self.allocators[idx];
        debug_assert_eq!(slot.busy_until, 0);
        if slot.transient_populated {
            if let Some(ref set) = slot.transient_set {
                set.removeAllAllocations();
                set.commit();
            }
            slot.transient_populated = false;
        }
        slot.overflow_ptrs.clear();
        slot.overflow_buf = None;
        slot.retained.clear();
        unsafe {
            bm_mtl4_allocator_reset(Retained::as_ptr(&slot.alloc) as *mut c_void);
        }
        slot.slot_tlab_off = 0;
    }

    /// Returns the ring index of a free allocator (reset only after prior GPU use landed).
    fn acquire_allocator_index(&mut self) -> Option<usize> {
        self.reclaim_allocators();
        for _ in 0..self.allocators.len() {
            let i = self.alloc_cursor % self.allocators.len();
            self.alloc_cursor = i + 1;
            if self.allocators[i].busy_until == 0 {
                return Some(i);
            }
        }
        let target = self
            .allocators
            .iter()
            .filter(|s| s.busy_until != 0)
            .map(|s| s.busy_until)
            .min()?;
        // Bounded wait: commit-feedback CPU-signals completion even on GPU Timeout; a hard
        // spin here previously hung the title thread when a mark never landed.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        // macOS kills a queue workload that waits longer than the system allows
        // (`MTL4CommandQueueErrorTimeout`, observed at ~508 ms). The ring only refills when an
        // in-flight command buffer completes, so a GPU wedge freezes every completion mark and
        // this spin would otherwise ride into that kill and lose the command buffers. When
        // progress stops, pay the oldest in-flight submission on the CPU - the same payment the
        // failure path already makes - so the ring refills and the wedge breaks in milliseconds.
        let heal_ms = alloc_heal_ms();
        let mut last_landed = self.completion_event.signaledValue();
        let mut last_progress = std::time::Instant::now();
        while self.completion_event.signaledValue() < target {
            if std::time::Instant::now() >= deadline {
                // Fail closed so the caller falls back to Metal 3 instead of wedging forever.
                return None;
            }
            let landed_now = self.completion_event.signaledValue();
            if landed_now != last_landed {
                last_landed = landed_now;
                last_progress = std::time::Instant::now();
            } else if heal_ms > 0
                && last_progress.elapsed() >= std::time::Duration::from_millis(heal_ms)
                && let Some((serial, age, mark)) = crate::gfx::heal_oldest_stalled_flight(
                    std::time::Duration::from_millis(heal_ms.saturating_mul(4).max(32)),
                )
            {
                // Free the ring slot the healed submission holds: on the GPU its mark will not
                // land while the queue is wedged, and only the shim raises `completion_event`,
                // and only when a command buffer completes.
                if mark > 0 {
                    crate::gfx::raise_at_least(&*self.completion_event, mark);
                }
                tracing::warn!(
                    serial,
                    age_ms = age.as_millis() as u64,
                    mark,
                    stalled_ms = last_progress.elapsed().as_millis() as u64,
                    "metal4: allocator ring wedged; paid the oldest in-flight submission on the CPU"
                );
                last_landed = self.completion_event.signaledValue();
                last_progress = std::time::Instant::now();
            }
            std::thread::yield_now();
        }
        self.reclaim_allocators();
        self.allocators.iter().position(|s| s.busy_until == 0)
    }

    pub(crate) fn tlab_alloc(&mut self, len: usize) -> Option<(u64, *mut u8)> {
        let idx = self.active_slot?;
        let need = len.next_multiple_of(TLAB_ALIGN).max(TLAB_ALIGN);
        if need > SLOT_TLAB_BYTES {
            return None;
        }
        let slot = &mut self.allocators[idx];
        if slot.slot_tlab_off.saturating_add(need) > SLOT_TLAB_BYTES {
            // Slot partition exhausted — caller falls back to Metal 3 (no wrap-around).
            return None;
        }
        let off = idx * SLOT_TLAB_BYTES + slot.slot_tlab_off;
        slot.slot_tlab_off += need;
        let base = self.tlab_gpu_base + off as u64;
        // SAFETY: `off + need <= TLAB_BYTES` verified above; `self.tlab` stays alive for `self`.
        let ptr = unsafe { self.tlab_cpu_base.add(off) };
        Some((base, ptr))
    }

    /// Copy `bytes` into the active slot's TLAB partition and return its GPU address.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tlab_copy(&mut self, bytes: &[u8]) -> Option<u64> {
        let (gpu, ptr) = self.tlab_alloc(bytes.len())?;
        if !bytes.is_empty() {
            // SAFETY: TLAB slice is exclusively ours until GPU completion of this submit.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            }
        }
        Some(gpu)
    }

    /// Allocate `len` bytes from the active slot's TLAB partition, falling back to an on-demand
    /// per-slot overflow shared buffer (retained in `slot.retained` and merged into
    /// `slot.transient_set` at commit) so huge passes never overflow TLAB.
    pub(crate) fn tlab_alloc_or_overflow(&mut self, len: usize) -> Option<(u64, *mut u8)> {
        if let Some(got) = self.tlab_alloc(len) {
            return Some(got);
        }
        let idx = self.active_slot?;
        let need = len.next_multiple_of(TLAB_ALIGN).max(TLAB_ALIGN);
        let slot = &mut self.allocators[idx];
        let fits_existing = slot
            .overflow_buf
            .as_ref()
            .is_some_and(|(_, off, _, _, buf_len)| off.saturating_add(need) <= *buf_len);
        if !fits_existing {
            let alloc_len = need.max(OVERFLOW_TLAB_MIN_BYTES);
            let buf = self
                .dev
                .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)?;
            let gpu_base = buf.gpuAddress();
            let cpu_base = buf.contents().as_ptr().cast::<u8>();
            let buf_len = buf.length();
            let alloc_ptr = std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf));
            slot.overflow_ptrs.push(alloc_ptr);
            // SAFETY: `MTLBuffer` protocol object is an `AnyObject`.
            slot.retained
                .push(unsafe { Retained::cast_unchecked(buf.clone()) });
            slot.overflow_buf = Some((buf, 0, gpu_base, cpu_base, buf_len));
        }
        let (_, off, gpu_base, cpu_base, _) = slot.overflow_buf.as_mut()?;
        let cur = *off;
        *off += need;
        let gpu = *gpu_base + cur as u64;
        // SAFETY: `cur + need <= buf_len` verified above; buffer retained in `slot.retained`.
        let ptr = unsafe { cpu_base.add(cur) };
        Some((gpu, ptr))
    }

    /// Copy `bytes` into the active slot's TLAB or on-demand overflow buffer.
    pub(crate) fn tlab_copy_or_overflow(&mut self, bytes: &[u8]) -> Option<u64> {
        let (gpu, ptr) = self.tlab_alloc_or_overflow(bytes.len())?;
        if !bytes.is_empty() {
            // SAFETY: TLAB/overflow slice is exclusively ours until GPU completion of this submit.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            }
        }
        Some(gpu)
    }

    /// Reset + populate the active slot's lazily-allocated transient residency set and attach it
    /// to the CB. Returns immediately with zero Metal calls when neither `allocations` nor
    /// `overflow_ptrs` is populated (steady state).
    pub(crate) fn prepare_transient_residency(
        &mut self,
        allocations: &[std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>],
    ) -> bool {
        let Some(idx) = self.active_slot else {
            return allocations.is_empty();
        };
        let overflow_len = self.allocators[idx].overflow_ptrs.len();
        if allocations.is_empty() && overflow_len == 0 {
            if self.allocators[idx].transient_populated {
                if let Some(ref set) = self.allocators[idx].transient_set {
                    set.removeAllAllocations();
                    set.commit();
                }
                self.allocators[idx].transient_populated = false;
            }
            return true;
        }
        let set = match self.allocators[idx].transient_set.as_ref() {
            Some(s) => s.clone(),
            None => {
                let Some(created) =
                    Self::new_residency_set(&self.dev, "transient residency set failed")
                else {
                    return false;
                };
                self.allocators[idx].transient_set = Some(created.clone());
                created
            }
        };
        set.removeAllAllocations();
        let mut ptrs: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>> =
            Vec::with_capacity(allocations.len() + overflow_len);
        ptrs.extend_from_slice(allocations);
        ptrs.extend_from_slice(&self.allocators[idx].overflow_ptrs);
        if let Some(ptr) = std::ptr::NonNull::new(ptrs.as_mut_ptr()) {
            // SAFETY: ptrs hold live MTLAllocation pointers retained by the submission/slot.
            unsafe {
                set.addAllocations_count(ptr, ptrs.len());
            }
        } else {
            return false;
        }
        set.commit();
        self.allocators[idx].transient_populated = true;
        self.use_residency_set_on_cb(&set);
        true
    }

    #[cfg(test)]
    fn tlab_slot_base(&self, idx: usize) -> u64 {
        self.tlab.gpuAddress() + (idx * SLOT_TLAB_BYTES) as u64
    }

    #[cfg(test)]
    fn tlab_set_allocated_size(&self) -> u64 {
        self.tlab_set.allocatedSize()
    }

    pub(crate) fn wait_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
        // SAFETY: live queue + event; selector from MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_wait_event(self.queue_raw, as_void(ev), value);
        }
    }

    pub(crate) fn signal_event(&mut self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
        // SAFETY: live queue + event; selector from MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_signal_event(self.queue_raw, as_void(ev), value);
        }
        self.record_committed_signal(event, value);
    }

    /// Signal the internal allocator-reclaim event after queue/title signals have been emitted.
    pub(crate) fn signal_completion(&self, mark: u64) {
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.completion_event);
        // SAFETY: live queue + completion_event; selector from MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_signal_event(self.queue_raw, as_void(ev), mark);
        }
    }

    pub(crate) fn wait_drawable(&self, drawable: &ProtocolObject<dyn MTLDrawable>) {
        // SAFETY: live MTL4CommandQueue + MTLDrawable; selector verified in MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_wait_drawable(self.queue_raw, as_void(drawable));
        }
    }

    pub(crate) fn signal_drawable(&self, drawable: &ProtocolObject<dyn MTLDrawable>) {
        // SAFETY: live MTL4CommandQueue + MTLDrawable; selector verified in MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_signal_drawable(self.queue_raw, as_void(drawable));
        }
    }

    /// Begin a multi-encoder `MTL4CommandBuffer` recording session; returns `completion_mark`.
    pub(crate) fn begin_cb(&mut self) -> Option<u64> {
        // Never silently drop a live `OpenBatch` carrying encoded work/fills/signals; commit it first.
        if let Some((qid, serial)) = self.open_batch.as_ref().map(|b| (b.queue_id, b.serial)) {
            let _ = crate::gfx::flush_mtl4_batch_commit_with_reason(self, FlushReason::Other);
            unregister_open_batch_queue(qid, serial);
        }
        // Early-return paths in the submitter may skip `abort_cb`; reclaim before reuse.
        if self.pending_slot.is_some() || self.active_slot.is_some() {
            self.abort_orphan_recording();
        }
        self.recover_poisoned_queue_if_needed();
        let idx = self.acquire_allocator_index()?;
        // Slot is idle (`completion_event >= busy_until`); exclusive TLAB partition is free.
        self.allocators[idx].slot_tlab_off = 0;
        self.allocators[idx].overflow_ptrs.clear();
        self.allocators[idx].overflow_buf = None;
        self.active_slot = Some(idx);
        self.pending_slot = Some(idx);
        let alloc_ptr = Retained::as_ptr(&self.allocators[idx].alloc) as *mut c_void;
        let cb_raw = self.allocators[idx].cb_raw;
        // SAFETY: allocator & slot CB are idle (GPU finished or never committed); reset before begin per MTL4.
        unsafe {
            bm_mtl4_allocator_reset(alloc_ptr);
            bm_mtl4_cb_begin(cb_raw, alloc_ptr);
        }
        self.completion_value = self.completion_value.saturating_add(1);
        let mark = self.completion_value;
        // Defer busy_until until `commit` so an uncommitted/error path cannot exhaust the ring.
        self.pending_completion = Some(mark);
        self.pending_enc = std::ptr::null_mut();
        Some(mark)
    }

    /// Open a `MTL4ComputeCommandEncoder` on the active command buffer.
    pub(crate) fn open_compute_encoder(&mut self) -> Option<*mut c_void> {
        let idx = self.active_slot?;
        debug_assert!(self.pending_enc.is_null());
        let cb_raw = self.allocators[idx].cb_raw;
        let enc = unsafe { bm_mtl4_cb_compute_encoder(cb_raw) };
        if enc.is_null() {
            return None;
        }
        self.pending_enc = enc;
        Some(enc)
    }

    /// Open a `MTL4RenderCommandEncoder` on the active command buffer.
    pub(crate) fn open_render_encoder(&mut self, rpd: &MTL4RenderPassDescriptor) -> Option<*mut c_void> {
        let idx = self.active_slot?;
        debug_assert!(self.pending_enc.is_null());
        let cb_raw = self.allocators[idx].cb_raw;
        let enc = unsafe { bm_mtl4_cb_render_encoder(cb_raw, as_void(rpd)) };
        if enc.is_null() {
            return None;
        }
        self.pending_enc = enc;
        Some(enc)
    }

    /// Populate the pooled `MTL4RenderPassDescriptor` from plain-Rust `PreparedRender` state,
    /// cleanly resetting any previously-bound color/depth/stencil/layer/sample slots.
    pub(crate) fn populate_pooled_rpd(&mut self, prep: &crate::gfx::PreparedRender) {
        let rpd = &self.pooled_rpd;
        rpd.setRenderTargetWidth(prep.rt_size.0);
        rpd.setRenderTargetHeight(prep.rt_size.1);
        let want_layers = if prep.layers > 1 { prep.layers } else { 0 };
        if want_layers != self.pooled_rpd_layers {
            rpd.setRenderTargetArrayLength(want_layers);
            self.pooled_rpd_layers = want_layers;
        }
        let want_samples = if prep.targetless {
            prep.default_raster_sample_count
        } else {
            0
        };
        if want_samples != self.pooled_rpd_default_samples {
            // SAFETY: `want_samples` is 0 (default) or device-validated by `targetless_pass_sample_count`.
            unsafe {
                rpd.setDefaultRasterSampleCount(want_samples);
            }
            self.pooled_rpd_default_samples = want_samples;
        }
        let color_attachments = rpd.colorAttachments();
        let new_colors = prep.color_count as usize;
        for i in 0..new_colors {
            // SAFETY: color attachment index below 8.
            let a = unsafe { color_attachments.objectAtIndexedSubscript(i) };
            if let Some(ref c) = prep.colors[i] {
                a.setTexture(Some(&c.texture.0));
                a.setStoreAction(c.store_action);
                a.setLoadAction(c.load_action);
                if c.load_action == MTLLoadAction::Clear {
                    a.setClearColor(c.clear_color);
                }
            } else if i < self.pooled_rpd_color_count {
                a.setTexture(None);
                a.setLoadAction(MTLLoadAction::DontCare);
                a.setStoreAction(MTLStoreAction::DontCare);
            }
        }
        for i in new_colors..self.pooled_rpd_color_count {
            // SAFETY: color attachment index below 8.
            let a = unsafe { color_attachments.objectAtIndexedSubscript(i) };
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
        }
        self.pooled_rpd_color_count = new_colors;

        if let Some(ref dp) = prep.depth {
            let a = rpd.depthAttachment();
            a.setTexture(Some(&dp.texture.0));
            a.setStoreAction(dp.store_action);
            a.setLoadAction(dp.load_action);
            if dp.load_action == MTLLoadAction::Clear {
                a.setClearDepth(dp.clear_depth);
            }
            self.pooled_rpd_has_depth = true;
        } else if self.pooled_rpd_has_depth {
            let a = rpd.depthAttachment();
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            self.pooled_rpd_has_depth = false;
        }

        if let Some(ref st) = prep.stencil {
            let a = rpd.stencilAttachment();
            a.setTexture(Some(&st.texture.0));
            a.setStoreAction(st.store_action);
            a.setLoadAction(st.load_action);
            if st.load_action == MTLLoadAction::Clear {
                a.setClearStencil(st.clear_stencil);
            }
            self.pooled_rpd_has_stencil = true;
        } else if self.pooled_rpd_has_stencil {
            let a = rpd.stencilAttachment();
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            self.pooled_rpd_has_stencil = false;
        }
    }

    /// Populate the pooled `MTL4RenderPassDescriptor` and immediately open a render encoder.
    pub(crate) fn open_pooled_render_encoder(
        &mut self,
        prep: &crate::gfx::PreparedRender,
    ) -> Option<*mut c_void> {
        self.populate_pooled_rpd(prep);
        let idx = self.active_slot?;
        debug_assert!(self.pending_enc.is_null());
        let cb_raw = self.allocators[idx].cb_raw;
        // SAFETY: `cb_raw` is the active recording CB and `self.pooled_rpd` is a live `MTL4RenderPassDescriptor`.
        let enc = unsafe { bm_mtl4_cb_render_encoder(cb_raw, as_void(&*self.pooled_rpd)) };
        if enc.is_null() {
            return None;
        }
        self.pending_enc = enc;
        Some(enc)
    }

    /// Populate the pooled `MTL4RenderPassDescriptor` for a 1-attachment `ClearColorRects` pass
    /// and open a render encoder.
    pub(crate) fn open_pooled_clear_rect_encoder(
        &mut self,
        scratch: &ProtocolObject<dyn MTLTexture>,
        size: (usize, usize),
        clear_color: MTLClearColor,
    ) -> Option<*mut c_void> {
        let rpd = &self.pooled_rpd;
        rpd.setRenderTargetWidth(size.0);
        rpd.setRenderTargetHeight(size.1);
        if self.pooled_rpd_layers != 0 {
            rpd.setRenderTargetArrayLength(0);
            self.pooled_rpd_layers = 0;
        }
        if self.pooled_rpd_default_samples != 0 {
            // SAFETY: 0 resets to default raster sample count.
            unsafe {
                rpd.setDefaultRasterSampleCount(0);
            }
            self.pooled_rpd_default_samples = 0;
        }
        let color_attachments = rpd.colorAttachments();
        // SAFETY: color attachment 0 always exists.
        let ca = unsafe { color_attachments.objectAtIndexedSubscript(0) };
        ca.setTexture(Some(scratch));
        ca.setLoadAction(MTLLoadAction::Clear);
        ca.setClearColor(clear_color);
        ca.setStoreAction(MTLStoreAction::Store);
        for i in 1..self.pooled_rpd_color_count {
            // SAFETY: color attachment index below 8.
            let a = unsafe { color_attachments.objectAtIndexedSubscript(i) };
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
        }
        self.pooled_rpd_color_count = 1;
        if self.pooled_rpd_has_depth {
            let a = rpd.depthAttachment();
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            self.pooled_rpd_has_depth = false;
        }
        if self.pooled_rpd_has_stencil {
            let a = rpd.stencilAttachment();
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            self.pooled_rpd_has_stencil = false;
        }
        let idx = self.active_slot?;
        debug_assert!(self.pending_enc.is_null());
        let cb_raw = self.allocators[idx].cb_raw;
        // SAFETY: `cb_raw` is the active recording CB and `self.pooled_rpd` is a live `MTL4RenderPassDescriptor`.
        let enc = unsafe { bm_mtl4_cb_render_encoder(cb_raw, as_void(&*self.pooled_rpd)) };
        if enc.is_null() {
            return None;
        }
        self.pending_enc = enc;
        Some(enc)
    }

    /// Detach all texture references from `pooled_rpd` at CB end so textures are never retained
    /// past command buffer completion.
    pub(crate) fn reset_pooled_rpd(&mut self) {
        let rpd = &self.pooled_rpd;
        if self.pooled_rpd_color_count > 0 {
            let color_attachments = rpd.colorAttachments();
            for i in 0..self.pooled_rpd_color_count {
                // SAFETY: color attachment index below 8.
                let a = unsafe { color_attachments.objectAtIndexedSubscript(i) };
                a.setTexture(None);
                a.setLoadAction(MTLLoadAction::DontCare);
                a.setStoreAction(MTLStoreAction::DontCare);
            }
            self.pooled_rpd_color_count = 0;
        }
        if self.pooled_rpd_has_depth {
            let a = rpd.depthAttachment();
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            self.pooled_rpd_has_depth = false;
        }
        if self.pooled_rpd_has_stencil {
            let a = rpd.stencilAttachment();
            a.setTexture(None);
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            self.pooled_rpd_has_stencil = false;
        }
        if self.pooled_rpd_layers != 0 {
            rpd.setRenderTargetArrayLength(0);
            self.pooled_rpd_layers = 0;
        }
        if self.pooled_rpd_default_samples != 0 {
            // SAFETY: 0 resets to default raster sample count.
            unsafe {
                rpd.setDefaultRasterSampleCount(0);
            }
            self.pooled_rpd_default_samples = 0;
        }
    }

    #[cfg(test)]
    pub(crate) fn pooled_rpd(&self) -> &MTL4RenderPassDescriptor {
        &self.pooled_rpd
    }

    /// Raw `id<MTL4CommandBuffer>` for the active recording slot (requires no open encoder).
    pub(crate) fn active_cb_raw(&self) -> Option<*mut c_void> {
        let idx = self.active_slot?;
        debug_assert!(
            self.pending_enc.is_null(),
            "active_cb_raw requires all encoders closed first"
        );
        Some(self.allocators[idx].cb_raw)
    }

    /// Close an open compute or render encoder without ending the command buffer.
    pub(crate) fn close_encoder(&mut self, enc: *mut c_void) {
        if !self.pending_enc.is_null() && self.pending_enc == enc {
            self.pending_enc = std::ptr::null_mut();
        }
        if !enc.is_null() {
            // SAFETY: encoder retained from `open_compute_encoder` / `open_render_encoder`.
            unsafe {
                bm_mtl4_enc_end(enc);
                bm_mtl4_release(enc);
            }
        }
    }

    /// End any still-open encoder and close the command buffer (ready for `commit` / `abort_cb`).
    pub(crate) fn end_cb(&mut self) {
        let enc = std::mem::replace(&mut self.pending_enc, std::ptr::null_mut());
        if !enc.is_null() {
            // SAFETY: open encoder from `open_*_encoder`.
            unsafe {
                bm_mtl4_enc_end(enc);
                bm_mtl4_release(enc);
            }
        }
        if let Some(idx) = self.active_slot.take() {
            let cb_raw = self.allocators[idx].cb_raw;
            // SAFETY: active CB opened by `begin_cb`.
            unsafe {
                bm_mtl4_cb_end(cb_raw);
            }
        }
        self.reset_pooled_rpd();
        // pending_slot / pending_completion survive until commit or abort_cb.
    }

    /// Drop an in-flight CB without committing (Metal 3 fallback). Frees the allocator slot.
    pub(crate) fn abort_cb(&mut self, completion_mark: u64) {
        self.end_cb();
        let slot_idx = self.pending_slot.take();
        let pending = self.pending_completion.take();
        debug_assert_eq!(pending, Some(completion_mark));
        let Some(idx) = slot_idx else {
            return;
        };
        let slot = &mut self.allocators[idx];
        // Clear non-retaining transient_set FIRST, then drop retained objects, then reset allocator.
        if slot.transient_populated {
            if let Some(ref set) = slot.transient_set {
                set.removeAllAllocations();
                set.commit();
            }
            slot.transient_populated = false;
        }
        slot.overflow_ptrs.clear();
        slot.overflow_buf = None;
        slot.retained.clear();
        // SAFETY: CB ended without commit; GPU never read this allocator.
        unsafe {
            bm_mtl4_allocator_reset(Retained::as_ptr(&slot.alloc) as *mut c_void);
        }
        slot.busy_until = 0;
        slot.slot_tlab_off = 0;
        let _ = completion_mark;
    }

    /// Begin a single-compute-encoder recording session; returns `(completion_value, encoder_raw, args_raw)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn begin_unified(&mut self) -> Option<(u64, *mut c_void, *mut c_void)> {
        let mark = self.begin_cb()?;
        let Some(enc) = self.open_compute_encoder() else {
            self.abort_cb(mark);
            return None;
        };
        Some((mark, enc, self.args_raw))
    }

    pub(crate) fn use_residency_set_on_cb(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        let Some(idx) = self.pending_slot else {
            return;
        };
        let cb_raw = self.allocators[idx].cb_raw;
        // SAFETY: live CB + set; selector from MTL4CommandBuffer.h.
        unsafe {
            bm_mtl4_cb_use_residency_set(cb_raw, as_void(set));
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn end_encode(&mut self, enc: *mut c_void) {
        self.close_encoder(enc);
        self.end_cb();
    }

    /// Drop an in-flight encode without committing (Metal 3 fallback). Frees the allocator slot.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn abort_encode(&mut self, enc: *mut c_void, completion_mark: u64) {
        self.close_encoder(enc);
        self.abort_cb(completion_mark);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn commit(&mut self) {
        let mark = self.pending_completion.take();
        let slot_idx = self.pending_slot.take();
        let Some(idx) = slot_idx else {
            return;
        };
        let cb_raw = self.allocators[idx].cb_raw;
        if let Some(m) = mark {
            self.allocators[idx].busy_until = m;
            // SAFETY: CB ended; feedback CPU-signals completion even on GPU Timeout so the
            // allocator ring cannot wedge when queue-level signalEvent is skipped.
            unsafe {
                bm_mtl4_commit_with_completion(
                    self.queue_raw,
                    cb_raw,
                    as_void(&*self.completion_event),
                    m,
                );
            }
        } else {
            // SAFETY: CB ended; selector from MTL4CommandQueue.h.
            unsafe {
                bm_mtl4_commit(self.queue_raw, cb_raw);
            }
        }
    }

    /// If AGX poisoned this `MTL4CommandQueue` after a timeout/fault (causing consecutive CBs to
    /// immediately fail with ~0 ms GPU time), swap in a fresh `MTL4CommandQueue` and re-attach all
    /// residency sets so subsequent frames recover instead of wedging forever.
    pub(crate) fn recover_poisoned_queue_if_needed(&mut self) -> bool {
        let streak = self.consecutive_zero_fails.load(Ordering::Acquire);
        if streak < 2 {
            return false;
        }
        let Some(new_q) = self.dev.newMTL4CommandQueue() else {
            return false;
        };
        let new_raw = Retained::as_ptr(&new_q) as *mut c_void;
        {
            let ex = self.extra.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `new_q` is a newly created valid `MTL4CommandQueue`; all sets are retained.
            unsafe {
                bm_mtl4_queue_add_residency_set(new_raw, as_void(&*self.tlab_set));
                bm_mtl4_queue_add_residency_set(new_raw, as_void(ex.residency_set()));
                for s in &self.retained_queue_sets {
                    bm_mtl4_queue_add_residency_set(new_raw, as_void(&**s));
                }
            }
        }
        tracing::warn!(
            streak,
            sets = self.retained_queue_sets.len(),
            "metal4: recreated poisoned MTL4CommandQueue after consecutive 0ms failures"
        );
        self.queue = new_q;
        self.queue_raw = new_raw;
        self.consecutive_zero_fails.store(0, Ordering::Release);
        self.last_queue_stages = STAGE_ALL_UNIFIED_RENDER;
        self.last_ended_render_only = false;
        self.last_pending_aliasing = true;
        self.committed_events.clear();
        self.committed_signals.clear();
        true
    }

    /// Commit an already-ended recording with a Rust completion callback receiving
    /// `(failed, gpu_start, gpu_end)` from `MTL4CommitFeedback`.
    pub(crate) fn commit_with_feedback<F>(&mut self, on_complete: F)
    where
        F: FnOnce(bool, f64, f64) + Send + 'static,
    {
        let zero_fails = Arc::clone(&self.consecutive_zero_fails);
        let wrapped = move |failed: bool, gpu_start: f64, gpu_end: f64| {
            if failed && (gpu_end - gpu_start).max(0.0) <= 0.0005 {
                zero_fails.fetch_add(1, Ordering::AcqRel);
            } else if !failed {
                zero_fails.store(0, Ordering::Release);
            }
            on_complete(failed, gpu_start, gpu_end);
        };
        fn invoke_commit_feedback<W: FnOnce(bool, f64, f64) + Send + 'static>(
            queue_raw: *mut c_void,
            cb_raw: *mut c_void,
            event_raw: *mut c_void,
            mark: u64,
            wrapped: W,
        ) {
            unsafe extern "C" fn trampoline<W: FnOnce(bool, f64, f64) + Send + 'static>(
                ctx: *mut c_void,
                failed: bool,
                gpu_start: f64,
                gpu_end: f64,
            ) {
                if !ctx.is_null() {
                    // SAFETY: ctx came from Box::into_raw below and Metal invokes feedback once.
                    let cb = unsafe { Box::from_raw(ctx.cast::<W>()) };
                    cb(failed, gpu_start, gpu_end);
                }
            }
            let ctx = Box::into_raw(Box::new(wrapped)).cast::<c_void>();
            // SAFETY: CB ended; trampoline frees `ctx` on completion (success or GPU error).
            unsafe {
                bm_mtl4_commit_with_feedback(
                    queue_raw,
                    cb_raw,
                    event_raw,
                    mark,
                    Some(trampoline::<W>),
                    ctx,
                );
            }
        }
        let mark = self.pending_completion.take();
        let slot_idx = self.pending_slot.take();
        let Some(idx) = slot_idx else {
            wrapped(true, 0.0, 0.0);
            return;
        };
        let cb_raw = self.allocators[idx].cb_raw;
        let m = mark.unwrap_or(0);
        if m != 0 {
            self.allocators[idx].busy_until = m;
        }
        invoke_commit_feedback(
            self.queue_raw,
            cb_raw,
            as_void(&*self.completion_event),
            m,
            wrapped,
        );
    }

    /// Commit a batch of already-ended `MTL4CommandBuffer`s in a single `[q commit:bufs count:N options:opts]`
    /// call with one shared feedback callback and completion mark.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn commit_batch_raw_with_feedback<F>(
        &mut self,
        cbs: &[*mut c_void],
        completion_mark: u64,
        on_complete: F,
    ) where
        F: FnOnce(bool, f64, f64) + Send + 'static,
    {
        unsafe extern "C" fn trampoline<F: FnOnce(bool, f64, f64) + Send + 'static>(
            ctx: *mut c_void,
            failed: bool,
            gpu_start: f64,
            gpu_end: f64,
        ) {
            if !ctx.is_null() {
                // SAFETY: ctx came from Box::into_raw below and Metal invokes feedback once.
                let cb = unsafe { Box::from_raw(ctx.cast::<F>()) };
                cb(failed, gpu_start, gpu_end);
            }
        }
        if cbs.is_empty() {
            on_complete(false, 0.0, 0.0);
            return;
        }
        let ctx = Box::into_raw(Box::new(on_complete)).cast::<c_void>();
        // SAFETY: every CB in `cbs` is ended; trampoline frees `ctx` on completion (success or error).
        unsafe {
            bm_mtl4_commit_batch_with_feedback(
                self.queue_raw,
                cbs.as_ptr(),
                cbs.len() as u64,
                as_void(&*self.completion_event),
                completion_mark,
                Some(trampoline::<F>),
                ctx,
            );
        }
    }

    /// End encode, commit (feedback CPU-signals on finish/error), then GPU-signal the mark.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn end_and_commit(&mut self, enc: *mut c_void, completion_mark: u64) {
        debug_assert_eq!(self.pending_completion, Some(completion_mark));
        self.end_encode(enc);
        self.commit();
        self.signal_completion(completion_mark);
    }

    /// Bind root (TLAB) + pre-cached heap GPU addresses into slots 0/1/2 (zero ObjC `gpuAddress()`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn bind_root_addrs(
        &mut self,
        table: *mut c_void,
        root: &[u8],
        resource_heap_gpu: u64,
        sampler_heap_gpu: u64,
    ) -> bool {
        if root.is_empty() {
            Mtl4Queue::arg_set_address(table, 0, ARGUMENT_BUFFER);
        } else {
            let Some(gpu) = self.tlab_copy_or_overflow(root) else {
                return false;
            };
            Mtl4Queue::arg_set_address(table, gpu, ARGUMENT_BUFFER);
        }
        Mtl4Queue::arg_set_address(table, resource_heap_gpu, HEAP_SLOT[0]);
        Mtl4Queue::arg_set_address(table, sampler_heap_gpu, HEAP_SLOT[1]);
        true
    }

    /// Per-encoder cached variant of `bind_root_addrs`: skips unchanged heap slots and skips
    /// TLAB copy + slot-2 update when `root` matches the previous draw/dispatch's exact bytes
    /// within the same encoder & CB. With `BAREMETAL_MTL4_ROOT_SLOT_PATCH` (default ON), a root
    /// byte change under stable heaps + table identity patches the live TLAB instead of allocating.
    /// Fail-closed full rewrite on heap GPU / table identity / length / empty changes.
    /// Returns `None` on TLAB failure, or `Some(dirty)`.
    pub(crate) fn bind_root_cached(
        &mut self,
        table: *mut c_void,
        cache: &mut StageArgCache,
        root: &[u8],
        resource_heap_gpu: u64,
        sampler_heap_gpu: u64,
    ) -> Option<bool> {
        // Exact no-op of the pre-slot-patch miss path when the switch is off.
        if !mtl4_root_slot_patch_enabled() {
            let mut dirty = false;
            if !cache.root_bound || cache.last_root() != root {
                if root.is_empty() {
                    Mtl4Queue::arg_set_address(table, 0, ARGUMENT_BUFFER);
                    cache.last_root_gpu = 0;
                    cache.last_root_cpu = std::ptr::null_mut();
                } else {
                    let (gpu, ptr) = self.tlab_alloc_or_overflow(root.len())?;
                    // SAFETY: TLAB/overflow slice is exclusively ours until GPU completion of this submit.
                    unsafe {
                        std::ptr::copy_nonoverlapping(root.as_ptr(), ptr, root.len());
                    }
                    Mtl4Queue::arg_set_address(table, gpu, ARGUMENT_BUFFER);
                    cache.last_root_gpu = gpu;
                    cache.last_root_cpu = ptr;
                }
                cache.set_last_root(root);
                cache.root_bound = true;
                dirty = true;
            }
            if !cache.heaps_bound || cache.last_res_heap != resource_heap_gpu {
                Mtl4Queue::arg_set_address(table, resource_heap_gpu, HEAP_SLOT[0]);
                cache.last_res_heap = resource_heap_gpu;
                dirty = true;
            }
            if !cache.heaps_bound || cache.last_smp_heap != sampler_heap_gpu {
                Mtl4Queue::arg_set_address(table, sampler_heap_gpu, HEAP_SLOT[1]);
                cache.last_smp_heap = sampler_heap_gpu;
                dirty = true;
            }
            cache.heaps_bound = true;
            cache.last_table = table as usize;
            Some(dirty)
        } else {
            self.bind_root_cached_slot_patch(
                table,
                cache,
                root,
                resource_heap_gpu,
                sampler_heap_gpu,
            )
        }
    }

    /// Slot-patch path: patch live ARGUMENT_BUFFER TLAB when only root bytes differ.
    fn bind_root_cached_slot_patch(
        &mut self,
        table: *mut c_void,
        cache: &mut StageArgCache,
        root: &[u8],
        resource_heap_gpu: u64,
        sampler_heap_gpu: u64,
    ) -> Option<bool> {
        let table_id = table as usize;
        let mut dirty = false;
        let table_changed = cache.root_bound && cache.last_table != table_id;
        let heaps_changed = !cache.heaps_bound
            || cache.last_res_heap != resource_heap_gpu
            || cache.last_smp_heap != sampler_heap_gpu;
        let root_same = cache.root_bound && !table_changed && cache.last_root() == root;
        // Miss was `!root_bound || last_root() != root` → always TLAB rebuild; remove that when
        // heaps + table + length are stable and only texel-index / root-CB bytes differ.
        let can_patch = cache.root_bound
            && !table_changed
            && !heaps_changed
            && !root.is_empty()
            && !cache.last_root_cpu.is_null()
            && cache.last_root().len() == root.len()
            && !root_same;

        if can_patch {
            // SAFETY: `last_root_cpu` is the active-slot TLAB/overflow ptr from this encode; len matches.
            unsafe {
                std::ptr::copy_nonoverlapping(root.as_ptr(), cache.last_root_cpu, root.len());
            }
            cache.set_last_root(root);
            note_root_slot_patch();
            dirty = true;
        } else if !root_same {
            if root.is_empty() {
                Mtl4Queue::arg_set_address(table, 0, ARGUMENT_BUFFER);
                cache.last_root_gpu = 0;
                cache.last_root_cpu = std::ptr::null_mut();
            } else {
                let (gpu, ptr) = self.tlab_alloc_or_overflow(root.len())?;
                // SAFETY: TLAB/overflow slice is exclusively ours until GPU completion of this submit.
                unsafe {
                    std::ptr::copy_nonoverlapping(root.as_ptr(), ptr, root.len());
                }
                Mtl4Queue::arg_set_address(table, gpu, ARGUMENT_BUFFER);
                cache.last_root_gpu = gpu;
                cache.last_root_cpu = ptr;
            }
            cache.set_last_root(root);
            cache.root_bound = true;
            note_root_full_rebuild();
            dirty = true;
        }

        // Table identity change: rewrite heap slots even when GPU addresses match (fail closed).
        if table_changed || !cache.heaps_bound || cache.last_res_heap != resource_heap_gpu {
            Mtl4Queue::arg_set_address(table, resource_heap_gpu, HEAP_SLOT[0]);
            cache.last_res_heap = resource_heap_gpu;
            dirty = true;
        }
        if table_changed || !cache.heaps_bound || cache.last_smp_heap != sampler_heap_gpu {
            Mtl4Queue::arg_set_address(table, sampler_heap_gpu, HEAP_SLOT[1]);
            cache.last_smp_heap = sampler_heap_gpu;
            dirty = true;
        }
        cache.heaps_bound = true;
        cache.root_bound = true;
        cache.last_table = table_id;
        Some(dirty)
    }

    /// Bind root (TLAB) + heaps into slots 0/1/2; always rewrite so dispatches cannot inherit stale binds.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn bind_root(
        &mut self,
        table: *mut c_void,
        root: &[u8],
        resource_heap: Option<&ProtocolObject<dyn MTLBuffer>>,
        sampler_heap: Option<&ProtocolObject<dyn MTLBuffer>>,
    ) -> bool {
        self.bind_root_addrs(
            table,
            root,
            resource_heap.map(|h| h.gpuAddress()).unwrap_or(0),
            sampler_heap.map(|h| h.gpuAddress()).unwrap_or(0),
        )
    }
}

impl Mtl4Queue {
    pub(crate) fn drawable_present(drawable: &ProtocolObject<dyn MTLDrawable>) {
        // SAFETY: live MTLDrawable; selector verified in MTLDrawable.h.
        unsafe {
            bm_mtl4_drawable_present(as_void(drawable));
        }
    }

    pub(crate) fn drawable_present_at_time(drawable: &ProtocolObject<dyn MTLDrawable>, at: f64) {
        // SAFETY: live MTLDrawable; selector verified in MTLDrawable.h.
        unsafe {
            bm_mtl4_drawable_present_at_time(as_void(drawable), at);
        }
    }

    pub(crate) fn set_pipeline(enc: *mut c_void, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        unsafe {
            bm_mtl4_enc_set_pipeline(enc, as_void(pso));
        }
    }

    pub(crate) fn set_argument_table(enc: *mut c_void, table: *mut c_void) {
        unsafe {
            bm_mtl4_enc_set_argument_table(enc, table);
        }
    }

    pub(crate) fn arg_set_address(table: *mut c_void, gpu_address: u64, index: usize) {
        unsafe {
            bm_mtl4_arg_set_address(table, gpu_address, index as u64);
        }
    }

    pub(crate) fn arg_set_texture(
        table: *mut c_void,
        texture: &ProtocolObject<dyn MTLTexture>,
        index: usize,
    ) {
        unsafe {
            bm_mtl4_arg_set_texture(table, as_void(texture), index as u64);
        }
    }

    pub(crate) fn dispatch_direct(
        enc: *mut c_void,
        groups: [usize; 3],
        threads: [usize; 3],
    ) {
        unsafe {
            bm_mtl4_enc_dispatch_threadgroups(
                enc,
                groups[0] as u64,
                groups[1] as u64,
                groups[2] as u64,
                threads[0] as u64,
                threads[1] as u64,
                threads[2] as u64,
            );
        }
    }

    pub(crate) fn dispatch_threads(
        enc: *mut c_void,
        grid: [usize; 3],
        threads: [usize; 3],
    ) {
        unsafe {
            bm_mtl4_enc_dispatch_threads(
                enc,
                grid[0] as u64,
                grid[1] as u64,
                grid[2] as u64,
                threads[0] as u64,
                threads[1] as u64,
                threads[2] as u64,
            );
        }
    }

    pub(crate) fn dispatch_indirect(enc: *mut c_void, gpu_address: u64, threads: [usize; 3]) {
        unsafe {
            bm_mtl4_enc_dispatch_threadgroups_indirect(
                enc,
                gpu_address,
                threads[0] as u64,
                threads[1] as u64,
                threads[2] as u64,
            );
        }
    }

    /// Queue barrier visibility (`Device`-only by default; `BAREMETAL_MTL4_ALIAS_VISIBILITY=1`
    /// adds `ResourceAlias`). Real heap/VA aliasing uses `ALIASING_BARRIER_VIS`.
    #[inline]
    pub(crate) fn queue_barrier_vis() -> u64 {
        alias_vis_masks().queue
    }

    /// `Device | ResourceAlias` when `after` includes DISPATCH (heap/BCn Texture L1); else `queue_barrier_vis()`.
    #[inline]
    pub(crate) fn queue_barrier_vis_for_after(after_queue_stages: u64) -> u64 {
        if after_queue_stages & STAGE_DISPATCH != 0 {
            Self::ALIASING_BARRIER_VIS
        } else {
            Self::queue_barrier_vis()
        }
    }

    /// Aliasing visibility mask (`Device | ResourceAlias`) for aliased heap VA transitions,
    /// Texture-L1 flushes, overlapping CPU-visible blits, and cross-encoder/CB barriers.
    pub(crate) const ALIASING_BARRIER_VIS: u64 = DEVICE_ALIAS_VIS;

    /// Intra-encoder non-aliasing buffer barrier visibility (same switch as `queue_barrier_vis`).
    #[inline]
    pub(crate) fn intra_buffer_barrier_vis() -> u64 {
        alias_vis_masks().intra
    }

    /// Consumer barrier against prior encoders/CBs on the same `MTL4CommandQueue`.
    pub(crate) fn barrier_after_queue(
        enc: *mut c_void,
        after_queue_stages: u64,
        before_stages: u64,
    ) {
        let vis = Self::queue_barrier_vis_for_after(after_queue_stages);
        if vis & (MTL4VisibilityOptions::ResourceAlias.0 as u64) != 0
            && after_queue_stages & STAGE_DISPATCH != 0
        {
            DISPATCH_ALIAS_QUEUE_BARRIERS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe {
            bm_mtl4_enc_queue_barrier(enc, after_queue_stages, before_stages, vis);
        }
    }

    /// Consumer barrier against prior encoders/CBs with `Device | ResourceAlias` visibility.
    pub(crate) fn barrier_after_queue_aliasing(
        enc: *mut c_void,
        after_queue_stages: u64,
        before_stages: u64,
    ) {
        unsafe {
            bm_mtl4_enc_queue_barrier(
                enc,
                after_queue_stages,
                before_stages,
                Self::ALIASING_BARRIER_VIS,
            );
        }
    }

    /// Producer barrier ordering all work up to `after_stages` before subsequent encoders'
    /// `before_queue_stages` (non-aliasing standalone textures; respects alias-visibility switch).
    pub(crate) fn barrier_producer(
        enc: *mut c_void,
        after_stages: u64,
        before_queue_stages: u64,
    ) {
        unsafe {
            bm_mtl4_enc_producer_barrier(
                enc,
                after_stages,
                before_queue_stages,
                Self::intra_buffer_barrier_vis(),
            );
        }
    }

    /// Producer barrier ordering all work up to `after_stages` before subsequent encoders'
    /// `before_queue_stages` with `Device | ResourceAlias` visibility (e.g. before `MTL4FXTemporalScaler`).
    pub(crate) fn barrier_producer_aliasing(
        enc: *mut c_void,
        after_stages: u64,
        before_queue_stages: u64,
    ) {
        unsafe {
            bm_mtl4_enc_producer_barrier(
                enc,
                after_stages,
                before_queue_stages,
                Self::ALIASING_BARRIER_VIS,
            );
        }
    }

    /// Device-only when proven standalone; `Device | ResourceAlias` when heap-aliased/unproven.
    #[inline]
    pub(crate) fn compute_barrier_visibility(needs_resource_alias: bool) -> u64 {
        if needs_resource_alias {
            Self::ALIASING_BARRIER_VIS
        } else {
            Self::intra_buffer_barrier_vis()
        }
    }

    /// Stage-accurate intra-encoder barrier (`barrierAfterEncoderStages`, non-aliasing
    /// `PlannedScope::Buffers` / gate output; respects alias-visibility switch).
    pub(crate) fn barrier_stages(enc: *mut c_void, after_stages: u64, before_stages: u64) {
        unsafe {
            bm_mtl4_enc_barrier(
                enc,
                after_stages,
                before_stages,
                Self::compute_barrier_visibility(false),
            );
        }
    }

    /// Execution-only intra-encoder barrier (`barrierAfterEncoderStages` + None visibility).
    #[allow(dead_code)]
    pub(crate) fn barrier_stages_exec(enc: *mut c_void, after_stages: u64, before_stages: u64) {
        unsafe {
            bm_mtl4_enc_barrier(
                enc,
                after_stages,
                before_stages,
                MTL4VisibilityOptions::None.0 as u64,
            );
        }
    }

    /// Stage-accurate intra-encoder aliasing barrier (`Device | ResourceAlias` visibility).
    pub(crate) fn barrier_stages_aliasing(enc: *mut c_void, after_stages: u64, before_stages: u64) {
        unsafe {
            bm_mtl4_enc_barrier(
                enc,
                after_stages,
                before_stages,
                Self::compute_barrier_visibility(true),
            );
        }
    }

    /// Intra-encoder barrier across Dispatch|Blit (`barrierAfterEncoderStages` + Device visibility).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn barrier_full(enc: *mut c_void, textures: bool) {
        let _ = textures; // call-site docs only; Device covers buffer/texture UAV flushes
        Self::barrier_stages(
            enc,
            STAGE_DISPATCH_BLIT.0 as u64,
            STAGE_DISPATCH_BLIT.0 as u64,
        );
    }

    pub(crate) fn fill_buffer(
        enc: *mut c_void,
        buf: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        length: usize,
        value: u8,
    ) {
        unsafe {
            bm_mtl4_enc_fill_buffer(enc, as_void(buf), offset as u64, length as u64, value);
        }
    }

    pub(crate) fn copy_buffer(
        enc: *mut c_void,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        size: usize,
    ) {
        unsafe {
            bm_mtl4_enc_copy_buffer(
                enc,
                as_void(src),
                src_off as u64,
                as_void(dst),
                dst_off as u64,
                size as u64,
            );
        }
    }

    // --- MTL4RenderCommandEncoder wrappers ---

    pub(crate) fn renc_set_pipeline(
        renc: *mut c_void,
        pso: &ProtocolObject<dyn MTLRenderPipelineState>,
    ) {
        unsafe {
            bm_mtl4_renc_set_pipeline(renc, as_void(pso));
        }
    }

    pub(crate) fn renc_set_argument_table(
        renc: *mut c_void,
        table: *mut c_void,
        stages: MTLRenderStages,
    ) {
        unsafe {
            bm_mtl4_renc_set_argument_table(renc, table, stages.0 as u64);
        }
    }

    pub(crate) fn renc_set_viewport(renc: *mut c_void, vp: MTLViewport) {
        unsafe {
            bm_mtl4_renc_set_viewport(
                renc, vp.originX, vp.originY, vp.width, vp.height, vp.znear, vp.zfar,
            );
        }
    }

    pub(crate) fn renc_set_scissor(renc: *mut c_void, rc: MTLScissorRect) {
        unsafe {
            bm_mtl4_renc_set_scissor(
                renc,
                rc.x as u64,
                rc.y as u64,
                rc.width as u64,
                rc.height as u64,
            );
        }
    }

    pub(crate) fn renc_set_cull_mode(renc: *mut c_void, mode: MTLCullMode) {
        unsafe {
            bm_mtl4_renc_set_cull_mode(renc, mode.0 as u64);
        }
    }

    pub(crate) fn renc_set_front_facing(renc: *mut c_void, winding: MTLWinding) {
        unsafe {
            bm_mtl4_renc_set_front_facing(renc, winding.0 as u64);
        }
    }

    pub(crate) fn renc_set_triangle_fill_mode(renc: *mut c_void, fill: MTLTriangleFillMode) {
        unsafe {
            bm_mtl4_renc_set_triangle_fill_mode(renc, fill.0 as u64);
        }
    }

    pub(crate) fn renc_set_depth_clip_mode(renc: *mut c_void, clip: MTLDepthClipMode) {
        unsafe {
            bm_mtl4_renc_set_depth_clip_mode(renc, clip.0 as u64);
        }
    }

    pub(crate) fn renc_set_depth_bias(renc: *mut c_void, bias: f32, slope: f32, clamp: f32) {
        unsafe {
            bm_mtl4_renc_set_depth_bias(renc, bias, slope, clamp);
        }
    }

    pub(crate) fn renc_set_depth_stencil_state(
        renc: *mut c_void,
        dss: Option<&ProtocolObject<dyn MTLDepthStencilState>>,
    ) {
        let ptr = dss.map(as_void).unwrap_or(std::ptr::null_mut());
        unsafe {
            bm_mtl4_renc_set_depth_stencil_state(renc, ptr);
        }
    }

    pub(crate) fn renc_set_stencil_ref(renc: *mut c_void, ref_val: u32) {
        unsafe {
            bm_mtl4_renc_set_stencil_ref(renc, ref_val);
        }
    }

    pub(crate) fn renc_set_blend_color(renc: *mut c_void, [r, g, b, a]: [f32; 4]) {
        unsafe {
            bm_mtl4_renc_set_blend_color(renc, r, g, b, a);
        }
    }

    pub(crate) fn renc_draw_primitives(
        renc: *mut c_void,
        prim: MTLPrimitiveType,
        vertex_start: usize,
        vertex_count: usize,
        instance_count: usize,
        base_instance: usize,
    ) {
        unsafe {
            bm_mtl4_renc_draw_primitives(
                renc,
                prim.0 as u64,
                vertex_start as u64,
                vertex_count as u64,
                instance_count as u64,
                base_instance as u64,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn renc_draw_indexed(
        renc: *mut c_void,
        prim: MTLPrimitiveType,
        index_count: usize,
        index_type: MTLIndexType,
        index_buffer_gpu_addr: u64,
        index_buffer_len: usize,
        instance_count: usize,
        base_vertex: isize,
        base_instance: usize,
    ) {
        unsafe {
            bm_mtl4_renc_draw_indexed(
                renc,
                prim.0 as u64,
                index_count as u64,
                index_type.0 as u64,
                index_buffer_gpu_addr,
                index_buffer_len as u64,
                instance_count as u64,
                base_vertex as i64,
                base_instance as u64,
            );
        }
    }

    pub(crate) fn renc_draw_primitives_indirect(
        renc: *mut c_void,
        prim: MTLPrimitiveType,
        indirect_gpu_addr: u64,
    ) {
        unsafe {
            bm_mtl4_renc_draw_primitives_indirect(renc, prim.0 as u64, indirect_gpu_addr);
        }
    }

    pub(crate) fn renc_draw_indexed_indirect(
        renc: *mut c_void,
        prim: MTLPrimitiveType,
        index_type: MTLIndexType,
        index_buffer_gpu_addr: u64,
        index_buffer_len: usize,
        indirect_gpu_addr: u64,
    ) {
        unsafe {
            bm_mtl4_renc_draw_indexed_indirect(
                renc,
                prim.0 as u64,
                index_type.0 as u64,
                index_buffer_gpu_addr,
                index_buffer_len as u64,
                indirect_gpu_addr,
            );
        }
    }

    pub(crate) fn renc_draw_mesh(
        renc: *mut c_void,
        groups: MTLSize,
        object_threads: MTLSize,
        mesh_threads: MTLSize,
    ) {
        unsafe {
            bm_mtl4_renc_draw_mesh(
                renc,
                groups.width as u64,
                groups.height as u64,
                groups.depth as u64,
                object_threads.width as u64,
                object_threads.height as u64,
                object_threads.depth as u64,
                mesh_threads.width as u64,
                mesh_threads.height as u64,
                mesh_threads.depth as u64,
            );
        }
    }

    pub(crate) fn renc_draw_mesh_indirect(
        renc: *mut c_void,
        indirect_gpu_addr: u64,
        object_threads: MTLSize,
        mesh_threads: MTLSize,
    ) {
        unsafe {
            bm_mtl4_renc_draw_mesh_indirect(
                renc,
                indirect_gpu_addr,
                object_threads.width as u64,
                object_threads.height as u64,
                object_threads.depth as u64,
                mesh_threads.width as u64,
                mesh_threads.height as u64,
                mesh_threads.depth as u64,
            );
        }
    }
}

impl Queue {
    /// Lazily create the per-queue Metal 4 path when `BAREMETAL_METAL4=1`.
    pub(crate) fn ensure_mtl4(&self, metal: &Metal) -> Option<std::cell::RefMut<'_, Option<Mtl4Queue>>> {
        if !mtl4_enabled() || metal.mtl4.dead.get() {
            return None;
        }
        let mut slot = self.5.borrow_mut();
        if slot.is_none() {
            let Some(extra) = metal.mtl4.shared_extra(&metal.dev) else {
                metal.mtl4.dead.set(true);
                return None;
            };
            match Mtl4Queue::try_create_shared(&metal.dev, extra) {
                Some(q) => {
                    *slot = Some(q);
                }
                None => {
                    metal.mtl4.dead.set(true);
                    return None;
                }
            }
        }
        // Pool set may already sit on another queue from an earlier make_resident; ensure it is
        // attached ONCE to this MTL4 queue so `pool_set_ids` dedup stays sound across all queues.
        if let Some(q) = slot.as_mut()
            && let Some(set) = metal.pool_set.borrow().as_ref()
        {
            let ptr = Retained::as_ptr(set) as *const u8 as usize;
            if q.attached_pool_set() != ptr {
                q.ensure_queue_residency_set(set);
                q.set_attached_pool_set(ptr);
            }
        }
        Some(slot)
    }
}

impl Metal {
    #[allow(dead_code)]
    pub(crate) fn note_mtl4_submission(&self) {
        note_mtl4_commit_count();
        self.committed.set(self.committed.get() + 1);
    }

    pub(crate) fn note_mtl4_committed_cbs(&self, count: u64) {
        if count > 0 {
            self.committed.set(self.committed.get().saturating_add(count));
        }
    }
}

/// Mirror a residency set onto the queue's MTL4 command queue when present.
pub(crate) fn mirror_add_residency(
    queue: &Queue,
    set: &Retained<ProtocolObject<dyn MTLResidencySet>>,
) {
    if let Some(mtl4) = queue.5.borrow_mut().as_mut() {
        mtl4.ensure_queue_residency_set(set);
    }
}

#[allow(dead_code)]
pub(crate) fn mirror_remove_residency(queue: &Queue, set: &ProtocolObject<dyn MTLResidencySet>) {
    if let Some(mtl4) = queue.5.borrow().as_ref() {
        mtl4.remove_residency_set(set);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2::rc::Retained;
    use objc2_foundation::{NSRange, NSString};

    fn device() -> Retained<ProtocolObject<dyn MTLDevice>> {
        MTLCreateSystemDefaultDevice().expect("Metal device")
    }

    fn skip_if_unavailable(dev: &ProtocolObject<dyn MTLDevice>) -> bool {
        if !shim_available(dev) {
            eprintln!("skip: Metal 4 unavailable on this device/OS");
            return true;
        }
        false
    }

    #[test]
    fn serial_cut_root_bind_once_log_wires_flights_drain_stats() {
        // log_root_bind_slot_stats_once also emits the serial_cut flights min-publish line.
        crate::gfx::clear_serial_cut_stats_for_test();
        clear_root_bind_slot_stats_for_test();
        log_root_bind_slot_stats_once();
        // Second call must stay a no-op (one log line per run).
        log_root_bind_slot_stats_once();
        let (p, f, l) = crate::gfx::serial_cut_stats();
        assert_eq!((p, f, l), (0, 0, 0));
        // Policy under cut: mid-submit non-empty front publishes (revert drops this branch).
        assert!(crate::gfx::serial_cut_should_publish_min(true, false, 1, false));
        assert!(!crate::gfx::serial_cut_should_publish_min(false, false, 1, false));
    }

    #[test]
    fn mtl4_available_creates_queue_allocator_and_arg_table() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        assert!(shim_available(&dev));
        let q = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        assert_eq!(q.completion_event.signaledValue(), 0);
        assert_eq!(q.allocators.len(), ALLOCATOR_RING);
        assert!(q.tlab.length() >= TLAB_BYTES);
        assert!(
            q.tlab_set_allocated_size() >= TLAB_BYTES as u64,
            "TLAB must sit in a dedicated residency set attached to the queue"
        );
        // Round-trip via shim factories too.
        let raw_q = unsafe { bm_mtl4_new_command_queue(as_void(&*dev)) };
        assert!(!raw_q.is_null());
        let raw_a = unsafe { bm_mtl4_new_command_allocator(as_void(&*dev)) };
        assert!(!raw_a.is_null());
        let raw_t = unsafe { bm_mtl4_new_argument_table(as_void(&*dev), 31, 0) };
        assert!(!raw_t.is_null());
        unsafe {
            bm_mtl4_release(raw_t);
            bm_mtl4_release(raw_a);
            bm_mtl4_release(raw_q);
        }
    }

    fn wait_mark(m4: &Mtl4QueueInner, mark: u64) {
        while m4.completion_event.signaledValue() < mark {
            std::thread::yield_now();
        }
    }

    fn add1_pso(
        dev: &ProtocolObject<dyn MTLDevice>,
    ) -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void add1(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 64) buf[i] = buf[i] + 1;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("add1"))
            .expect("fn");
        dev.newComputePipelineStateWithFunction_error(&f)
            .expect("pso")
    }

    #[test]
    fn mtl4_tlab_residency_and_per_slot_isolation_across_ring() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        assert!(m4.tlab_set_allocated_size() >= TLAB_BYTES as u64);

        // Exceeding one slot's partition must fail closed (no wrap into another slot).
        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        let slot = m4.active_slot.expect("active");
        let huge = SLOT_TLAB_BYTES + TLAB_ALIGN;
        assert!(m4.tlab_alloc(huge).is_none(), "oversize alloc must fail");
        // Fill the slot partition, then one more byte must fail.
        let chunk = 4 * 1024;
        let mut allocated = 0usize;
        while allocated + chunk <= SLOT_TLAB_BYTES {
            let (gpu, _) = m4.tlab_alloc(chunk).expect("in-slot alloc");
            let base = m4.tlab_slot_base(slot);
            assert!(
                gpu >= base && gpu < base + SLOT_TLAB_BYTES as u64,
                "alloc must stay inside slot {slot} partition"
            );
            allocated += chunk.next_multiple_of(TLAB_ALIGN).max(TLAB_ALIGN);
        }
        assert!(m4.tlab_alloc(chunk).is_none(), "exhausted slot must not wrap");
        m4.abort_encode(enc, mark);

        // > ALLOCATOR_RING submissions: each slot's TLAB partition is exclusive while busy.
        let pso = add1_pso(&dev);
        const N: usize = 64;
        let mut bufs = Vec::new();
        for _ in 0..(ALLOCATOR_RING + 8) {
            let b = dev
                .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
                .expect("buf");
            unsafe {
                std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0x10, N);
            }
            bufs.push(b);
        }
        let mut marks = Vec::new();
        for (i, buf) in bufs.iter().enumerate() {
            let (mark, enc, args) = m4.begin_unified().expect("begin");
            let slot = m4.active_slot.expect("slot");
            let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&**buf))];
            assert!(m4.prepare_transient_residency(&allocs));
            // Stamp a unique root byte into this slot's TLAB; GPU add1 proves the slice stayed live.
            let root = [(i as u8).wrapping_add(1)];
            assert!(m4.bind_root(args, &root, Some(buf), None));
            let (gpu, _) = m4.tlab_alloc(16).expect("small tlab");
            let base = m4.tlab_slot_base(slot);
            assert!(gpu >= base && gpu < base + SLOT_TLAB_BYTES as u64);
            Mtl4Queue::set_pipeline(enc, &pso);
            Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
            Mtl4Queue::set_argument_table(enc, args);
            Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
            m4.end_and_commit(enc, mark);
            marks.push(mark);
        }
        for mark in marks {
            wait_mark(&m4, mark);
        }
        for buf in &bufs {
            let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
            assert!(out.iter().all(|&b| b == 0x11), "got {:?}", &out[..8]);
        }
    }

    #[test]
    fn mtl4_unified_blit_and_compute_roundtrip_single_encoder() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let src = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("src");
        let dst = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("dst");
        // SAFETY: new shared buffers of N bytes.
        unsafe {
            std::ptr::write_bytes(src.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(dst.contents().as_ptr().cast::<u8>(), 0, N);
        }
        let pso = add1_pso(&dev);

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*src)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*dst)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::fill_buffer(enc, &src, 0, N, 0x10);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, src.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &src, 0, &dst, 0, N);
        m4.end_and_commit(enc, mark);

        wait_mark(&m4, mark);
        // SAFETY: GPU finished; shared buffer contents are stable.
        let out = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), N) };
        assert!(out.iter().all(|&b| b == 0x11), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_intra_blit_barriers_fill_copy_fill_copy_deterministic() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let a = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("a");
        let b = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("b");
        unsafe {
            std::ptr::write_bytes(a.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, N);
        }

        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*a)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*b)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        // Concurrent blit ops without barriers would race on overlapping ranges.
        Mtl4Queue::fill_buffer(enc, &a, 0, N, 0xAA);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &a, 0, &b, 0, N);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::fill_buffer(enc, &a, 0, N / 2, 0x55);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &a, 0, &b, 0, N / 2);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let out_a = unsafe { std::slice::from_raw_parts(a.contents().as_ptr().cast::<u8>(), N) };
        let out_b = unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), N) };
        assert!(out_a[..N / 2].iter().all(|&x| x == 0x55), "a lo {:?}", &out_a[..8]);
        assert!(out_a[N / 2..].iter().all(|&x| x == 0xAA), "a hi {:?}", &out_a[N / 2..N / 2 + 8]);
        assert!(out_b[..N / 2].iter().all(|&x| x == 0x55), "b lo {:?}", &out_b[..8]);
        assert!(out_b[N / 2..].iter().all(|&x| x == 0xAA), "b hi {:?}", &out_b[N / 2..N / 2 + 8]);
    }

    #[test]
    fn mtl4_compute_write_barrier_compute_read_exact() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        let out = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("out");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(out.contents().as_ptr().cast::<u8>(), 0, N);
        }

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void set7(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 64) buf[i] = 7;
                    }
                    kernel void dbl(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 64) buf[i] = buf[i] * 2;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let set7 = lib
            .newFunctionWithName(&NSString::from_str("set7"))
            .expect("set7");
        let dbl = lib
            .newFunctionWithName(&NSString::from_str("dbl"))
            .expect("dbl");
        let pso_set = dev
            .newComputePipelineStateWithFunction_error(&set7)
            .expect("pso_set");
        let pso_dbl = dev
            .newComputePipelineStateWithFunction_error(&dbl)
            .expect("pso_dbl");

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*out)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::set_pipeline(enc, &pso_set);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        // Without this barrier the second dispatch can race the first write.
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::set_pipeline(enc, &pso_dbl);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &buf, 0, &out, 0, N);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let bytes = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), N) };
        assert!(bytes.iter().all(|&b| b == 14), "got {:?}", &bytes[..8]);
    }

    #[test]
    fn mtl4_interop_shared_event_with_metal3_queue() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m3 = dev.newCommandQueue().expect("m3 queue");
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let handshake = dev.newSharedEvent().expect("handshake");
        const N: usize = 32;
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, N);
        }

        // Metal 3: fill 0x20, signal handshake=1.
        {
            let cb = m3.commandBuffer().expect("cb");
            let e = cb.blitCommandEncoder().expect("blit");
            e.fillBuffer_range_value(&buf, NSRange::new(0, N), 0x20);
            e.endEncoding();
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*handshake), 1);
            cb.commit();
        }

        // Metal 4: wait handshake=1, add 1 via compute, signal handshake=2.
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void add1(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 32) buf[i] = buf[i] + 1;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("add1"))
            .expect("fn");
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .expect("pso");

        m4.wait_event(&handshake, 1);
        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [32, 1, 1]);
        m4.end_and_commit(enc, mark);
        m4.signal_event(&handshake, 2);

        // Metal 3: wait handshake=2, copy to verify buffer.
        let out = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("out");
        {
            let cb = m3.commandBuffer().expect("cb2");
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*handshake), 2);
            let e = cb.blitCommandEncoder().expect("blit2");
            unsafe {
                e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&buf, 0, &out, 0, N);
            }
            e.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "{:?}", cb.error());
        }
        let bytes = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), N) };
        assert!(bytes.iter().all(|&b| b == 0x21), "got {:?}", &bytes[..8]);
    }

    #[test]
    fn mtl4_orphan_begin_without_commit_does_not_exhaust_allocator_ring() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        // Simulate submitter early-return: begin + end_encode, never commit/abort.
        // Previously busy_until was set at begin and never signaled → ring wedge / Timeout cascade.
        for _ in 0..(ALLOCATOR_RING * 2 + 4) {
            let (mark, enc, _args) = m4.begin_unified().expect("begin must not hang on orphans");
            assert!(mark > 0);
            m4.end_encode(enc);
            // Deliberately skip commit + abort — next begin must reclaim the orphan.
            assert!(
                m4.allocators.iter().all(|s| s.busy_until == 0),
                "uncommitted recording must not mark allocators busy"
            );
        }
        // A real commit after orphan storms must still complete.
        let (mark, enc, _args) = m4.begin_unified().expect("begin after orphans");
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);
        assert!(m4.completion_event.signaledValue() >= mark);
    }

    #[test]
    fn mtl4_commit_feedback_advances_completion_without_gpu_signal() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        m4.end_encode(enc);
        // commit() alone (no queue signalEvent) must still land the mark via feedback.
        m4.commit();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while m4.completion_event.signaledValue() < mark {
            assert!(
                std::time::Instant::now() < deadline,
                "commit feedback must CPU-signal completion_event mark={mark}"
            );
            std::thread::yield_now();
        }
        m4.reclaim_allocators();
        assert!(
            m4.allocators.iter().all(|s| s.busy_until == 0),
            "allocator slot must reclaim after feedback"
        );
    }

    #[test]
    fn mtl4_allocator_ring_wrap_waits_before_reset() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        // Keep a buffer alive so residency stays valid across the ring.
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x40, N);
        }

        let gate = dev.newSharedEvent().expect("gate");
        // Hold CB0..31 behind `gate=1` so all 32 ring slots are deterministically busy before wrap.
        m4.wait_event(&gate, 1);

        let mut first_marks = Vec::with_capacity(ALLOCATOR_RING);
        for i in 0..ALLOCATOR_RING {
            let (mark, enc, args) = m4.begin_unified().expect("begin fill");
            let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
            assert!(m4.prepare_transient_residency(&allocs));
            if i > 0 {
                Mtl4Queue::barrier_after_queue(enc, STAGE_DISPATCH, STAGE_DISPATCH);
            }
            Mtl4Queue::set_pipeline(enc, &pso);
            Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
            Mtl4Queue::set_argument_table(enc, args);
            Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
            m4.end_and_commit(enc, mark);
            first_marks.push(mark);
        }
        assert!(
            m4.allocators.iter().all(|s| s.busy_until != 0),
            "every ring slot must be busy before wrap"
        );
        // Release the gate from another thread while `begin_unified()` waits on the oldest slot.
        let gate_send = crate::encode_parallel::SendObj(gate);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            gate_send.0.setSignaledValue(1);
        });
        // Wrap: acquire must wait until the oldest mark lands, then reset that allocator.
        let oldest = *first_marks.iter().min().unwrap();
        let (wrap_mark, enc, args) = m4.begin_unified().expect("begin wrap must not hang");
        releaser.join().expect("gate releaser");
        assert!(
            m4.completion_event.signaledValue() >= oldest,
            "wrap acquire must observe oldest completion before reuse"
        );
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::barrier_after_queue(enc, STAGE_DISPATCH, STAGE_DISPATCH);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        m4.end_and_commit(enc, wrap_mark);
        wait_mark(&m4, wrap_mark);
        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        assert!(
            out.iter().all(|&b| b == 0x40 + (ALLOCATOR_RING as u8) + 1),
            "got {:?} after {} wraps",
            &out[..8],
            ALLOCATOR_RING + 1
        );
    }

    #[test]
    fn mtl4_bind_root_clears_stale_argument_slots_between_dispatches() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let heap_a = dev
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .expect("heap_a");
        let heap_b = dev
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .expect("heap_b");
        let (mark, enc, args) = m4.begin_unified().expect("begin");
        assert!(m4.bind_root(args, &[1, 2, 3, 4], Some(&heap_a), Some(&heap_b)));
        // Second dispatch drops sampler heap + empty root: slots must be rewritten to 0 / new heap.
        assert!(m4.bind_root(args, &[], Some(&heap_b), None));
        // Encode a trivial barrier so the CB is non-empty, then abort (no GPU dependency).
        Mtl4Queue::barrier_full(enc, false);
        m4.abort_encode(enc, mark);
        // Re-bind after abort on a fresh recording to prove TLAB partition reset + clear path.
        let (mark2, enc2, args2) = m4.begin_unified().expect("begin2");
        assert!(m4.bind_root(args2, &[9], None, None));
        m4.abort_encode(enc2, mark2);
    }

    #[test]
    fn mtl4_texture_uav_barrier_device_visibility_between_dispatches() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::R8Unorm);
        // SAFETY: positive 2D texture dimensions for test texture descriptor.
        unsafe {
            td.setWidth(8);
            td.setHeight(8);
        }
        td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        td.setStorageMode(MTLStorageMode::Shared);
        let tex = dev.newTextureWithDescriptor(&td).expect("tex");
        let out = dev
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .expect("out");
        unsafe {
            std::ptr::write_bytes(out.contents().as_ptr().cast::<u8>(), 0, 4);
        }
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void paint(texture2d<float, access::write> tex [[texture(0)]],
                                      uint2 gid [[thread_position_in_grid]]) {
                        if (gid.x < 8 && gid.y < 8) tex.write(float4(1.0), gid);
                    }
                    kernel void sample_sum(texture2d<float, access::read> tex [[texture(0)]],
                                           device uchar* out [[buffer(0)]],
                                           uint i [[thread_position_in_grid]]) {
                        if (i == 0) {
                            float s = 0;
                            for (uint y = 0; y < 8; y++)
                                for (uint x = 0; x < 8; x++)
                                    s += tex.read(uint2(x, y)).r;
                            out[0] = (uchar)clamp(s + 0.5, 0.0, 255.0);
                        }
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let pso_paint = dev
            .newComputePipelineStateWithFunction_error(
                &lib.newFunctionWithName(&NSString::from_str("paint")).expect("paint"),
            )
            .expect("pso_paint");
        let pso_sample = dev
            .newComputePipelineStateWithFunction_error(
                &lib
                    .newFunctionWithName(&NSString::from_str("sample_sum"))
                    .expect("sample"),
            )
            .expect("pso_sample");
        // Shared queue table has maxTextureBindCount=0; build a 1-texture table for this test.
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(1);
        desc.setMaxTextureBindCount(1);
        desc.setInitializeBindings(true);
        let tex_args = match dev.newArgumentTableWithDescriptor_error(&desc) {
            Ok(t) => t,
            Err(_) => return,
        };
        let tex_args_raw = Retained::as_ptr(&tex_args) as *mut c_void;

        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*tex)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*out)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        unsafe {
            tex_args.setTexture_atIndex(tex.gpuResourceID(), 0);
        }
        Mtl4Queue::set_pipeline(enc, &pso_paint);
        Mtl4Queue::set_argument_table(enc, tex_args_raw);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [8, 8, 1]);
        // textures=true documents UAV write; Device visibility orders paint → sample.
        Mtl4Queue::barrier_full(enc, true);
        unsafe {
            tex_args.setTexture_atIndex(tex.gpuResourceID(), 0);
            tex_args.setAddress_atIndex(out.gpuAddress(), 0);
        }
        Mtl4Queue::set_pipeline(enc, &pso_sample);
        Mtl4Queue::set_argument_table(enc, tex_args_raw);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [1, 1, 1]);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);
        let bytes = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), 4) };
        assert_eq!(bytes[0], 64, "got {:?}", bytes);
    }

    #[test]
    fn mtl4_unified_compute_blit_compute_stage_barriers_exact() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let a = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("a");
        let b = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("b");
        let c = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("c");
        unsafe {
            std::ptr::write_bytes(a.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(c.contents().as_ptr().cast::<u8>(), 0, N);
        }
        let pso = add1_pso(&dev);

        // Single MTL4ComputeCommandEncoder: Fill(a=0x10) + Fill(b=0x20) [disjoint]
        // -> Blit->Dispatch -> Compute(a += 1 => 0x11)
        // -> Dispatch->Blit -> Copy(a -> c)
        // -> Blit->Dispatch -> Compute(c += 1 => 0x12)
        // -> Dispatch->Blit -> Copy(c -> b)
        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*a)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*b)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*c)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::fill_buffer(enc, &a, 0, N, 0x10);
        Mtl4Queue::fill_buffer(enc, &b, 0, N, 0x20);
        Mtl4Queue::barrier_stages(enc, STAGE_BLIT, STAGE_DISPATCH);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, a.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_stages(enc, STAGE_DISPATCH, STAGE_BLIT);
        Mtl4Queue::copy_buffer(enc, &a, 0, &c, 0, N);
        Mtl4Queue::barrier_stages(enc, STAGE_BLIT, STAGE_DISPATCH);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, c.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_stages(enc, STAGE_DISPATCH, STAGE_BLIT);
        Mtl4Queue::copy_buffer(enc, &c, 0, &b, 0, N);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let out_a = unsafe { std::slice::from_raw_parts(a.contents().as_ptr().cast::<u8>(), N) };
        let out_b = unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), N) };
        let out_c = unsafe { std::slice::from_raw_parts(c.contents().as_ptr().cast::<u8>(), N) };
        assert!(out_a.iter().all(|&x| x == 0x11), "a {:?}", &out_a[..8]);
        assert!(out_c.iter().all(|&x| x == 0x12), "c {:?}", &out_c[..8]);
        assert!(out_b.iter().all(|&x| x == 0x12), "b {:?}", &out_b[..8]);
    }

    #[test]
    fn mtl4_allocator_and_cb_reuse_across_72_frames_with_feedback() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        const FRAMES: usize = 72; // > 2 full 32-slot allocator rings
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x05, N);
        }
        let completed = std::sync::Arc::new(AtomicU64::new(0));
        let failed = std::sync::Arc::new(AtomicU64::new(0));
        let mut last_mark = 0u64;
        for frame in 0..FRAMES {
            let (mark, enc, args) = m4.begin_unified().expect("begin must not hang over 72 frames");
            let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
            assert!(m4.prepare_transient_residency(&allocs));
            if frame > 0 {
                // Metal 4 CBs on one queue execute concurrently unless ordered via queue barrier or event.
                Mtl4Queue::barrier_after_queue(enc, STAGE_DISPATCH, STAGE_DISPATCH);
            }
            Mtl4Queue::set_pipeline(enc, &pso);
            Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
            Mtl4Queue::set_argument_table(enc, args);
            Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
            m4.end_encode(enc);
            let c = completed.clone();
            let f = failed.clone();
            m4.commit_with_feedback(move |err, _start, _end| {
                if err {
                    f.fetch_add(1, Ordering::Relaxed);
                }
                c.fetch_add(1, Ordering::SeqCst);
            });
            m4.signal_completion(mark);
            last_mark = mark;
        }
        wait_mark(&m4, last_mark);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while completed.load(Ordering::SeqCst) < FRAMES as u64 {
            assert!(
                std::time::Instant::now() < deadline,
                "feedback callbacks stalled at {}/{FRAMES}",
                completed.load(Ordering::SeqCst)
            );
            std::thread::yield_now();
        }
        assert_eq!(failed.load(Ordering::Relaxed), 0, "zero GPU errors expected");
        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        let expect = 0x05u8.wrapping_add(FRAMES as u8);
        assert!(
            out.iter().all(|&b| b == expect),
            "expected {expect:#x} after {FRAMES} frames, got {:?}",
            &out[..8]
        );
        // Empty transient reuse must clear `transient_populated` without error.
        let (mark, enc, _args) = m4.begin_unified().expect("empty reuse");
        assert!(m4.prepare_transient_residency(&[]));
        m4.abort_encode(enc, mark);
    }

    #[test]
    fn mtl4_indirect_dispatch_from_tlab_and_aliasing_barrier_roundtrip() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x30, N);
        }

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        // Write indirect threadgroup count [1, 1, 1] into this slot's TLAB partition.
        let (ind_gpu, ind_ptr) = m4.tlab_alloc(12).expect("tlab indirect");
        let indirect_words: [u32; 3] = [1, 1, 1];
        unsafe {
            std::ptr::copy_nonoverlapping(indirect_words.as_ptr().cast::<u8>(), ind_ptr, 12);
        }
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_indirect(enc, ind_gpu, [64, 1, 1]);
        // Exercise ResourceAlias visibility barrier between two indirect dispatches.
        Mtl4Queue::barrier_stages_aliasing(enc, STAGE_DISPATCH, STAGE_DISPATCH);
        Mtl4Queue::dispatch_indirect(enc, ind_gpu, [64, 1, 1]);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        assert!(out.iter().all(|&b| b == 0x32), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_consecutive_cbs_queue_barrier_orders_blit_and_compute_without_shared_event() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        let a = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("a");
        let b = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("b");
        unsafe {
            std::ptr::write_bytes(a.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, N);
        }

        // CB1: Blit fill `a = 0x20`.
        let (mark1, enc1, _args1) = m4.begin_unified().expect("begin1");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*a)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*b)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::fill_buffer(enc1, &a, 0, N, 0x20);
        m4.end_and_commit(enc1, mark1);
        m4.set_last_order_seq(1);
        assert_eq!(m4.last_order_seq(), 1);

        // CB2: No shared-event wait; `barrier_after_queue(STAGE_ALL_UNIFIED, STAGE_ALL_UNIFIED)`
        // orders CB2 compute (`a += 1`) and blit copy (`a -> b`) strictly after CB1.
        let (mark2, enc2, args2) = m4.begin_unified().expect("begin2");
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::barrier_after_queue(enc2, STAGE_ALL_UNIFIED, STAGE_ALL_UNIFIED);
        Mtl4Queue::set_pipeline(enc2, &pso);
        Mtl4Queue::arg_set_address(args2, a.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc2, args2);
        Mtl4Queue::dispatch_direct(enc2, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_stages(enc2, STAGE_DISPATCH, STAGE_BLIT);
        Mtl4Queue::copy_buffer(enc2, &a, 0, &b, 0, N);
        m4.end_and_commit(enc2, mark2);
        m4.set_last_order_seq(2);
        wait_mark(&m4, mark2);

        let out_b = unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), N) };
        assert!(out_b.iter().all(|&x| x == 0x21), "got {:?}", &out_b[..8]);
    }

    #[test]
    fn mtl4_qfo_bridge_with_pending_event_before_blit_encoder_roundtrip() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m = Metal::new()
            .expect("Metal")
            .with_heap_sets()
            .with_queue_fence_order(true);
        let q = m.create_queue().expect("queue");
        let (src, src_base) = m.host_buffer(64).expect("src");
        let (dst, dst_base) = m.host_buffer(64).expect("dst");
        unsafe {
            std::ptr::write_bytes(src_base, 0x5A, 64);
            std::ptr::write_bytes(dst_base, 0, 64);
        }
        // Step 1: Seed QFO fence_started=true AND pending_event_seq() > 0 on Metal 3.
        let prev_force = FORCE_MTL4.with(|c| c.replace(Some(false)));
        let fill_pass = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&src, src_base),
            len: 64,
            value: 0x7B,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &fill_pass,
                signals: &[],
            },
        )
        .expect("metal3 qfo fill");
        assert!(q.fence_started(), "prior Metal 3 submit must have started QFO fence");

        // Step 2: Switch to Metal 4 — exercises QFO -> Metal 4 bridge + unified blit copy.
        set_mtl4_for_test(Some(true));
        let copy_pass = [Pass::Blit(vec![BlitOp::Copy {
            src: (&src, src_base),
            dst: (&dst, dst_base),
            len: 64,
        }])];
        let res = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &copy_pass,
                signals: &[],
            },
        );
        set_mtl4_for_test(prev_force);
        res.expect("metal4 submit after QFO must succeed without API violation");
        q.wait_idle();

        let out = unsafe { std::slice::from_raw_parts(dst_base, 64) };
        assert!(out.iter().all(|&b| b == 0x7B), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_alloc_slot_retained_survives_until_reclaim_and_clears_after_transient_set() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        let gate = dev.newSharedEvent().expect("gate");
        m4.wait_event(&gate, 1);

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let slot = m4.active_slot.expect("active slot");
        let buf = dev
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        let gpu = buf.gpuAddress();
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        // Move ownership into AllocSlot::retained: the caller drops its handle before commit.
        // SAFETY: `MTLBuffer` protocol object is an `AnyObject`.
        m4.retain_for_active_slot(unsafe { Retained::cast_unchecked(buf) });
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, gpu, 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        m4.end_and_commit(enc, mark);

        assert_eq!(m4.allocators[slot].busy_until, mark);
        assert!(m4.allocators[slot].transient_populated);
        assert_eq!(m4.allocators[slot].retained.len(), 1);

        // Before gate opens, reclaim must keep both transient_set and retained alive.
        m4.reclaim_allocators();
        assert_eq!(m4.allocators[slot].retained.len(), 1);

        gate.setSignaledValue(1);
        wait_mark(&m4, mark);
        m4.reclaim_allocators();
        assert_eq!(m4.allocators[slot].busy_until, 0);
        assert!(!m4.allocators[slot].transient_populated);
        assert_eq!(
            m4.allocators[slot]
                .transient_set
                .as_ref()
                .expect("transient_set allocated")
                .allocationCount(),
            0
        );
        assert!(m4.allocators[slot].retained.is_empty());

        // Abort path must likewise clear transient_set first and drop retained immediately.
        let mark2 = m4.begin_cb().expect("begin_cb");
        let slot2 = m4.active_slot.expect("slot2");
        let tmp = dev
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .expect("tmp");
        let tmp_alloc = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*tmp))];
        assert!(m4.prepare_transient_residency(&tmp_alloc));
        m4.retain_for_active_slot(unsafe { Retained::cast_unchecked(tmp) });
        assert_eq!(m4.allocators[slot2].retained.len(), 1);
        m4.abort_cb(mark2);
        assert!(!m4.allocators[slot2].transient_populated);
        assert_eq!(
            m4.allocators[slot2]
                .transient_set
                .as_ref()
                .expect("transient_set allocated")
                .allocationCount(),
            0
        );
        assert!(m4.allocators[slot2].retained.is_empty());
    }

    #[test]
    fn mtl4_same_mtl4_prev_invalidated_by_intervening_m3_epoch() {
        use crate::backend::ComputeBackend as _;
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m = Metal::new().expect("Metal");
        let q = m.create_queue().expect("queue");
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");

        q.3.set(7);
        m4.set_last_order_seq(7);
        m4.set_last_m3_epoch(q.m3_submit_epoch());
        let same_prev = |q: &Queue, m4: &Mtl4QueueInner| {
            !q.fence_started()
                && q.3.get() > 0
                && q.3.get() == m4.last_order_seq()
                && m4.last_m3_epoch() == q.m3_submit_epoch()
        };
        assert!(same_prev(&q, &m4), "matching seq + m3 epoch enables same_mtl4_prev");

        // Intervening Metal 3 submit (even 0-pass / elided leaving q.3 unchanged) bumps epoch.
        q.bump_m3_submit_epoch();
        assert!(
            !same_prev(&q, &m4),
            "intervening M3 submit epoch must invalidate same_mtl4_prev even if queue.3 is unchanged"
        );

        m4.set_last_m3_epoch(q.m3_submit_epoch());
        assert!(same_prev(&q, &m4));
    }

    #[test]
    fn mtl4_render_encoder_clear_and_triangle_smoke() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        // Verify static index_type_consts buffer layout ([0u16, 1u16, 2u16] at 16B offsets).
        assert_eq!(
            m4.index_type_gpu_address(1) - m4.index_type_gpu_address(0),
            INDEX_TYPE_CONST_STRIDE as u64
        );
        assert_eq!(
            m4.index_type_gpu_address(2) - m4.index_type_gpu_address(0),
            (2 * INDEX_TYPE_CONST_STRIDE) as u64
        );

        const W: usize = 8;
        const H: usize = 8;
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: positive 2D dimensions.
        unsafe {
            td.setWidth(W);
            td.setHeight(H);
        }
        td.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        td.setStorageMode(MTLStorageMode::Shared);
        let tex = dev.newTextureWithDescriptor(&td).expect("render target");
        let readback = dev
            .newBufferWithLength_options(W * H * 4, MTLResourceOptions::StorageModeShared)
            .expect("readback");
        unsafe {
            std::ptr::write_bytes(readback.contents().as_ptr().cast::<u8>(), 0, W * H * 4);
        }

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 tri_vs(uint vid [[vertex_id]]) {
                        float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
                        return float4(p, 0.0, 1.0);
                    }
                    fragment float4 tri_fs(constant float4* color [[buffer(0)]]) {
                        return *color;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("tri_vs")).as_deref());
        pd.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("tri_fs")).as_deref());
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pso = dev
            .newRenderPipelineStateWithDescriptor_error(&pd)
            .expect("render pso");

        let rpd = MTL4RenderPassDescriptor::new();
        rpd.setRenderTargetWidth(W);
        rpd.setRenderTargetHeight(H);
        unsafe {
            let ca = rpd.colorAttachments().objectAtIndexedSubscript(0);
            ca.setTexture(Some(&tex));
            ca.setLoadAction(MTLLoadAction::Clear);
            ca.setClearColor(MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 1.0,
                alpha: 1.0,
            });
            ca.setStoreAction(MTLStoreAction::Store);
        }

        let mark = m4.begin_cb().expect("begin_cb");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*tex)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*readback)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        m4.retain_for_active_slot(unsafe { Retained::cast_unchecked(tex.clone()) });
        m4.retain_for_active_slot(unsafe { Retained::cast_unchecked(readback.clone()) });
        m4.retain_for_active_slot(unsafe { Retained::cast_unchecked(pso.clone()) });

        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let red_bytes = unsafe {
            std::slice::from_raw_parts(red.as_ptr().cast::<u8>(), std::mem::size_of_val(&red))
        };
        let color_gpu = m4.tlab_copy(red_bytes).expect("tlab color");
        let fs_args = m4.fs_args_raw();
        Mtl4Queue::arg_set_address(fs_args, color_gpu, 0);

        // Pass 1: Render clear (blue) + fullscreen red triangle via MTL4RenderCommandEncoder.
        let renc = m4.open_render_encoder(&rpd).expect("open_render_encoder");
        Mtl4Queue::renc_set_pipeline(renc, &pso);
        Mtl4Queue::renc_set_viewport(
            renc,
            MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: W as f64,
                height: H as f64,
                znear: 0.0,
                zfar: 1.0,
            },
        );
        Mtl4Queue::renc_set_scissor(
            renc,
            MTLScissorRect {
                x: 0,
                y: 0,
                width: W,
                height: H,
            },
        );
        Mtl4Queue::renc_set_cull_mode(renc, MTLCullMode::None);
        Mtl4Queue::renc_set_front_facing(renc, MTLWinding::Clockwise);
        Mtl4Queue::renc_set_triangle_fill_mode(renc, MTLTriangleFillMode::Fill);
        Mtl4Queue::renc_set_depth_clip_mode(renc, MTLDepthClipMode::Clip);
        Mtl4Queue::renc_set_argument_table(renc, fs_args, MTLRenderStages::Fragment);
        Mtl4Queue::renc_draw_primitives(renc, MTLPrimitiveType::Triangle, 0, 3, 1, 0);
        m4.close_encoder(renc);

        // Pass 2 (same CB): Fragment -> Blit queue barrier + texture copy to readback buffer.
        let cenc = m4.open_compute_encoder().expect("open_compute_encoder");
        Mtl4Queue::barrier_after_queue(cenc, STAGE_FRAGMENT, STAGE_BLIT);
        let ce = unsafe { &*(cenc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>) };
        unsafe {
            ce.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &tex,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: W, height: H, depth: 1 },
                &readback,
                0,
                W * 4,
                W * H * 4,
            );
        }
        m4.close_encoder(cenc);
        m4.end_cb();
        m4.commit();
        m4.signal_completion(mark);
        wait_mark(&m4, mark);

        let pixels = unsafe {
            std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), W * H * 4)
        };
        for px in pixels.chunks_exact(4) {
            assert_eq!(px, [255, 0, 0, 255], "expected fullscreen red triangle pixel");
        }
    }

    struct Mtl4TestFlagsGuard {
        prev_mtl4: Option<bool>,
        prev_render: Option<bool>,
        prev_batch: Option<bool>,
        prev_async: Option<bool>,
    }

    impl Mtl4TestFlagsGuard {
        fn set(mtl4: Option<bool>, render: Option<bool>, batch: Option<bool>) -> Self {
            let prev_mtl4 = FORCE_MTL4.with(|c| c.replace(mtl4));
            let prev_render = FORCE_MTL4_RENDER.with(|c| c.replace(render));
            let prev_batch = FORCE_MTL4_BATCH.with(|c| c.replace(batch));
            let prev_async = crate::gfx::async_encode::set_async_encode_for_test(Some(false));
            Self {
                prev_mtl4,
                prev_render,
                prev_batch,
                prev_async,
            }
        }
    }

    impl Drop for Mtl4TestFlagsGuard {
        fn drop(&mut self) {
            crate::gfx::async_encode::set_async_encode_for_test(self.prev_async);
            FORCE_MTL4.with(|c| c.set(self.prev_mtl4));
            FORCE_MTL4_RENDER.with(|c| c.set(self.prev_render));
            FORCE_MTL4_BATCH.with(|c| c.set(self.prev_batch));
        }
    }

    #[test]
    fn mtl4_zero_pass_wait_and_signal_orders_without_cb() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{GraphicsBackend as _, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let gate = m.create_fence(0).expect("gate");
        let done = m.create_fence(0).expect("done");

        let subs_before = submissions();
        let cbs_before = m.command_buffers();
        let m3_epoch_before = q.m3_submit_epoch();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &[],
                signals: &[(&done, 1)],
            },
        )
        .expect("0-pass wait/signal on MTL4");

        assert_eq!(
            submissions(),
            subs_before + 1,
            "0-pass with unsatisfied wait must commit 1 minimal MTL4 CB (avoids macOS 26 AGX 4s bare wait->signal wedge)"
        );
        assert_eq!(m.command_buffers(), cbs_before + 1, "0-pass unsatisfied wait commits 1 MTL4 CB");
        assert_eq!(q.m3_submit_epoch(), m3_epoch_before, "0-pass must stay on MTL4 queue");
        assert_eq!(m.completed(&done), 0, "signal must wait behind gate");

        m.signal(&gate, 1);
        assert!(m.wait(&done, 1, 5000), "signal must land once gate is released");
        assert_eq!(
            q.5.borrow().as_ref().expect("mtl4 queue").last_order_seq(),
            q.3.get(),
            "last_order_seq must track queue.3 after 0-pass submit"
        );

        // Signal-only 0-pass (no unsatisfied waits) still allocates 0 MTL4 CBs.
        let subs_after_wait = submissions();
        let cbs_after_wait = m.command_buffers();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &[],
                signals: &[(&done, 2)],
            },
        )
        .expect("0-pass satisfied-wait signal on MTL4");
        assert_eq!(submissions(), subs_after_wait, "0-pass with satisfied wait allocates 0 MTL4 CBs");
        assert_eq!(m.command_buffers(), cbs_after_wait, "0-pass with satisfied wait commits 0 CBs");
        assert!(m.wait(&done, 2, 5000), "signal-only 0-pass must land");
    }

    #[test]
    fn mtl4_dispatch_threads_non_multiple_of_threadgroup_exact() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        const GRID: usize = 37; // non-multiple of threadgroup width 32
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        // SAFETY: fresh 64-byte shared buffer.
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x10, N);
        }

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_threads(enc, [GRID, 1, 1], [32, 1, 1]);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        // SAFETY: GPU completed; buffer is shared.
        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        assert!(
            out[..GRID].iter().all(|&b| b == 0x11),
            "first {GRID} lanes must increment: {:?}",
            &out[..GRID]
        );
        assert!(
            out[GRID..].iter().all(|&b| b == 0x10),
            "tail lanes beyond {GRID} must stay untouched: {:?}",
            &out[GRID..]
        );
    }

    #[test]
    fn mtl4_open_batch_merges_two_submits_into_one_cb_and_flushes_on_signal() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");
        let (src, src_base) = m.host_buffer(64).expect("src");
        let (mid, mid_base) = m.host_buffer(64).expect("mid");
        let (dst, dst_base) = m.host_buffer(64).expect("dst");
        // SAFETY: fresh 64-byte shared host buffers.
        unsafe {
            std::ptr::write_bytes(src_base, 0xAB, 64);
            std::ptr::write_bytes(mid_base, 0, 64);
            std::ptr::write_bytes(dst_base, 0, 64);
        }

        use crate::resources::ResourceBackend as _;
        let mut rt_desc = crate::resources::TextureDesc::d2(crate::resources::Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");

        let subs_before = submissions();
        let m3_epoch_before = q.m3_submit_epoch();

        // Submit 1 (render clear, no signals, no CPU-visible blit): stays open inside OpenBatch.
        let clear = [Pass::Render(crate::resources::RenderPass {
            color: vec![crate::resources::ColorTarget {
                texture: &rt,
                clear: Some([0.0, 1.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        })];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &clear,
                signals: &[],
            },
        )
        .expect("batched submit 1");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "submit without signals or CPU-visible blit must keep OpenBatch open"
        );
        assert_eq!(
            submissions(),
            subs_before,
            "open batch must not commit CB until a flush trigger"
        );

        // Submit 2 (with signal + copies): stays merged inside the SAME OpenBatch until flush/wait.
        let copy = [Pass::Blit(vec![
            BlitOp::Copy {
                src: (&src, src_base),
                dst: (&mid, mid_base),
                len: 64,
            },
            BlitOp::Copy {
                src: (&mid, mid_base),
                dst: (&dst, dst_base),
                len: 64,
            },
        ])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &copy,
                signals: &[(&fence, 1)],
            },
        )
        .expect("batched submit 2");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "same-queue signal + Copy must stay coalesced inside OpenBatch"
        );
        assert_eq!(
            submissions(),
            subs_before,
            "coalesced OpenBatch must not commit a CB before flush/wait"
        );
        assert_eq!(q.m3_submit_epoch(), m3_epoch_before, "zero Metal 3 fallbacks");
        assert!(m.wait(&fence, 1, 5000), "batched CB signal did not land");
        assert!(
            !q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "OpenBatch must be flushed after wait"
        );
        assert_eq!(
            submissions(),
            subs_before + 1,
            "two consecutive submits must commit as exactly 1 merged CB on wait flush"
        );

        // SAFETY: GPU finished; shared host buffer is readable.
        let out = unsafe { std::slice::from_raw_parts(dst_base, 64) };
        assert!(out.iter().all(|&b| b == 0xAB), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_signal_event_gpu_stays_on_mtl4_queue_without_circular_deadlock() {
        use crate::backend::ComputeBackend as _;
        use crate::metal::SignalEventOutcome;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let gate = m.create_fence(0).expect("gate");
        let build_done = m.create_fence(0).expect("build_done");
        let final_fence = m.create_fence(0).expect("final_fence");
        let pre_build_ev = crate::gfx::track_event(dev.newSharedEvent().expect("pre_build_ev"));

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        let (c, c_base) = m.host_buffer(64).expect("c");
        // SAFETY: fresh 64-byte host buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0, 64);
            std::ptr::write_bytes(b_base, 0, 64);
            std::ptr::write_bytes(c_base, 0, 64);
        }

        // 1. MTL4 submit gated behind `gate` with no signals (starts an OpenBatch).
        let fill = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&a, a_base),
            len: 64,
            value: 0x5E,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &fill,
                signals: &[],
            },
        )
        .expect("mtl4 gated fill");

        let m3_epoch_before = q.m3_submit_epoch();
        // 2. Simulate `hw_rt_order_after_queue`: flushes OpenBatch and signals on `queue.5`.
        let outcome = q.signal_event_gpu(ProtocolObject::from_ref(&*pre_build_ev), 1);
        assert_eq!(outcome, SignalEventOutcome::Signaled);
        assert_eq!(
            q.m3_submit_epoch(),
            m3_epoch_before,
            "signal_event_gpu must stay on queue.5 when MTL4 owns the queue tip"
        );
        assert!(
            !q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "signal_event_gpu must flush OpenBatch before signaling"
        );

        // 3. Second queue (`build_queue`) waits on `pre_build_ev=1`, copies `a -> b`, signals `build_done=1`.
        let build_queue = dev.newCommandQueue().expect("build_queue");
        {
            let cb = build_queue.commandBuffer().expect("build_cb");
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*pre_build_ev), 1);
            let blit = cb.blitCommandEncoder().expect("build_blit");
            // SAFETY: live 64-byte shared buffers.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &a.buf, 0, &b.buf, 0, 64,
                );
            }
            blit.endEncoding();
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*build_done.0), 1);
            cb.commit();
        }

        // 4. Follow-up MTL4 submit waits on `build_done=1`, copies `b -> c`, signals `final_fence=1`.
        let copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&b, b_base),
            dst: (&c, c_base),
            len: 64,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&build_done, 1)],
                passes: &copy,
                signals: &[(&final_fence, 1)],
            },
        )
        .expect("mtl4 follow-up copy");

        // Release gate: full MTL4 -> signal_event_gpu -> build_queue -> MTL4 chain completes cleanly.
        m.signal(&gate, 1);
        assert!(
            m.wait(&final_fence, 1, 5000),
            "MTL4 -> signal_event_gpu -> build_queue -> MTL4 deadlocked or timed out"
        );
        assert_eq!(q.m3_submit_epoch(), m3_epoch_before, "zero Metal 3 fallbacks on q");

        // SAFETY: GPU finished; shared host buffer is readable.
        let out = unsafe { std::slice::from_raw_parts(c_base, 64) };
        assert!(out.iter().all(|&x| x == 0x5E), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_zero_pass_wait_and_signal_same_fence_rewind_does_not_self_deadlock() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{GraphicsBackend as _, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        // Warm up Mtl4Queue creation before timing the 0-pass submit + wait.
        drop(q.ensure_mtl4(&m));
        let fence = m.create_fence(0).expect("fence");
        m.signal(&fence, 5);
        assert_eq!(m.completed(&fence), 5);

        let start = std::time::Instant::now();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&fence, 5)],
                passes: &[],
                signals: &[(&fence, 1)],
            },
        )
        .expect("0-pass wait(5) + rewind signal(1) on MTL4");
        assert!(
            m.wait(&fence, 1, 2000),
            "0-pass same-fence rewind signal(1) timed out"
        );
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(100),
            "0-pass same-fence rewind took {:?} (must complete immediately, not 4.000s deadlock)",
            elapsed
        );
        assert_eq!(m.completed(&fence), 1);
    }

    #[test]
    fn mtl4_zero_pass_unsatisfied_wait_then_signal_then_m3_interop_does_not_wedge_4s() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{GraphicsBackend as _, PassSubmission};
        use objc2_metal::MTLCommandBuffer as _;
        use objc2_metal::MTLCommandQueue as _;
        use objc2_metal::MTLSharedEvent as _;

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let gate_a = m.create_fence(0).expect("gate_a");
        let gate_b = m.create_fence(0).expect("gate_b");
        let done = m.create_fence(0).expect("done");

        // 1. Unsatisfied 0-pass wait(gate_a=1) + signal(gate_b=1) on MTL4 queue: must commit an
        //    intervening CB rather than emitting bare `waitForEvent:` -> `signalEvent:`.
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&gate_a, 1)],
                passes: &[],
                signals: &[(&gate_b, 1)],
            },
        )
        .expect("0-pass unsatisfied wait+signal");

        // 2. Follow with `signal_event_gpu(pre_build=1)` (as `hw_rt_order_after_queue` does),
        //    a Metal 3 `build_queue` CB waiting on `pre_build=1` and signaling `build_done=1`,
        //    and an MTL4 submit waiting on `build_done=1` and signaling `done=1`.
        let pre_build = dev.newSharedEvent().expect("pre_build");
        let build_done = dev.newSharedEvent().expect("build_done");
        let _ = q.signal_event_gpu(ProtocolObject::from_ref(&*pre_build), 1);

        let m3_build_q = dev.newCommandQueue().expect("m3 build queue");
        let m3_cb = m3_build_q.commandBuffer().expect("m3 cb");
        m3_cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*pre_build), 1);
        m3_cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*build_done), 1);
        m3_cb.commit();

        // Wait on `build_done` then commit a 1-pass Fill CB signaling `done=1` (mirrors RTGI CB).
        let (buf, ptr) = m.host_buffer(64).expect("buf");
        {
            let mut slot = q.ensure_mtl4(&m).expect("ensure_mtl4");
            let mtl4 = slot.as_mut().expect("mtl4").lock();
            mtl4.wait_event(&build_done, 1);
        }
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[crate::resources::Pass::Blit(vec![
                    crate::resources::BlitOp::Fill {
                        dst: (&buf, ptr as *const u8),
                        len: 4,
                        value: 0x5A,
                    },
                ])],
                signals: &[(&done, 1)],
            },
        )
        .expect("trailing blit+signal");

        // 3. Release `gate_a=1` ONLY AFTER all submits are queued.
        let start = std::time::Instant::now();
        m.signal(&gate_a, 1);
        assert!(m.wait(&done, 1, 2000), "pipeline wedged waiting for done=1");
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "unsatisfied 0-pass wait+signal + M3 interop wedged for {:?} (4.000s AGX timeout!)",
            elapsed
        );
        assert_eq!(m.completed(&gate_b), 1);
        assert_eq!(build_done.signaledValue(), 1);
    }

    #[test]
    fn mtl4_extra_set_zero_commits_in_steady_state() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");

        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let rt_a = m.create_texture(&desc).expect("rt_a");
        let rt_b = m.create_texture(&desc).expect("rt_b");

        let m3_epoch_before = q.m3_submit_epoch();
        for frame in 1u64..=10 {
            let clear = RenderPass {
                color: vec![ColorTarget {
                    texture: &rt_a,
                    clear: Some([0.1 * frame as f64, 0.25, 0.5, 1.0]),
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            };
            let blit = vec![BlitOp::CopyTexture {
                src: &rt_a,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [8, 8, 1],
                dst: &rt_b,
                dst_mip: 0,
                dst_slice: 0,
                dst_origin: [0, 0, 0],
            }];
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &[Pass::Render(clear), Pass::Blit(blit)],
                    signals: &[(&fence, frame)],
                },
            )
            .expect("steady-state MTL4 frame");

            let mtl4_ref = q.5.borrow();
            let mtl4 = mtl4_ref.as_ref().expect("mtl4 queue");
            assert_eq!(
                mtl4.extra_set_commits(),
                1,
                "extra_set must commit ONLY once (on first sight), saw {} on frame {frame}",
                mtl4.extra_set_commits()
            );
            assert!(
                mtl4.lock().allocators.iter().all(|s| !s.transient_populated),
                "slot.transient_populated must stay false on steady-state frame {frame}"
            );
        }
        assert!(m.wait(&fence, 10, 5000), "all 10 frames must complete");
        assert_eq!(q.m3_submit_epoch(), m3_epoch_before, "zero Metal 3 fallbacks");
    }

    #[test]
    fn mtl4_cached_tlab_and_index_type_addrs_match_metal_buffers() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        assert_eq!(
            m4.tlab_gpu_base,
            m4.tlab.gpuAddress(),
            "cached tlab_gpu_base must match tlab.gpuAddress()"
        );
        assert_eq!(
            m4.tlab_cpu_base,
            m4.tlab.contents().as_ptr().cast::<u8>(),
            "cached tlab_cpu_base must match tlab.contents()"
        );
        assert_eq!(
            m4.index_type_gpu_base,
            m4.index_type_consts.gpuAddress(),
            "cached index_type_gpu_base must match index_type_consts.gpuAddress()"
        );
        for idx in 0u16..=2 {
            assert_eq!(
                m4.index_type_gpu_address(idx),
                m4.index_type_consts.gpuAddress() + u64::from(idx) * INDEX_TYPE_CONST_STRIDE as u64,
                "index_type_gpu_address({idx}) must match Metal buffer offset"
            );
        }
        let mark = m4.begin_cb().expect("begin_cb");
        let slot = m4.active_slot.expect("active_slot");
        let (gpu, cpu) = m4.tlab_alloc(32).expect("tlab_alloc");
        let expected_off = slot * SLOT_TLAB_BYTES;
        assert_eq!(gpu, m4.tlab.gpuAddress() + expected_off as u64);
        assert_eq!(
            cpu,
            unsafe { m4.tlab.contents().as_ptr().cast::<u8>().add(expected_off) }
        );
        m4.abort_cb(mark);
    }

    #[test]
    fn mtl4_open_batch_batches_same_queue_signal_then_wait_into_single_cb_and_flushes_on_cross_queue_wait() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q1 = m.create_queue().expect("q1");
        let q2 = m.create_queue().expect("q2");
        let f1 = m.create_fence(0).expect("f1");
        let f2 = m.create_fence(0).expect("f2");

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        let (c, c_base) = m.host_buffer(64).expect("c");
        let (d, d_base) = m.host_buffer(64).expect("d");
        // SAFETY: fresh 64-byte shared host buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0xCD, 64);
            std::ptr::write_bytes(b_base, 0, 64);
            std::ptr::write_bytes(c_base, 0, 64);
            std::ptr::write_bytes(d_base, 0, 64);
        }

        let subs_before = submissions();
        let q1_m3_before = q1.m3_submit_epoch();
        let q2_m3_before = q2.m3_submit_epoch();

        // Submit 1 on q1: Copy a -> b, signals f1 = 1 -> stays open inside OpenBatch.
        let copy1 = [Pass::Blit(vec![BlitOp::Copy {
            src: (&a, a_base),
            dst: (&b, b_base),
            len: 64,
        }])];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &copy1,
                signals: &[(&f1, 1)],
            },
        )
        .expect("q1 submit 1");
        assert!(
            q1.5.borrow().as_ref().expect("mtl4 q1").has_open_batch(),
            "q1 submit 1 must stay open with accumulated signal"
        );
        assert_eq!(submissions(), subs_before);

        // Submit 2 on q1: waits on f1 = 1 (self-signaled inside q1 OpenBatch!), Copy b -> c, signals f1 = 2.
        let copy2 = [Pass::Blit(vec![BlitOp::Copy {
            src: (&b, b_base),
            dst: (&c, c_base),
            len: 64,
        }])];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[(&f1, 1)],
                passes: &copy2,
                signals: &[(&f1, 2)],
            },
        )
        .expect("q1 submit 2");
        assert!(
            q1.5.borrow().as_ref().expect("mtl4 q1").has_open_batch(),
            "same-queue self-signaled wait must stay in the same OpenBatch without splitting"
        );
        assert_eq!(
            submissions(),
            subs_before,
            "same-queue signal->wait must hold 0 committed CBs before cross-queue flush"
        );

        // Submit 3 on q2 (DIFFERENT queue): waits on f1 = 2 -> MUST flush q1's OpenBatch immediately!
        let copy3 = [Pass::Blit(vec![BlitOp::Copy {
            src: (&c, c_base),
            dst: (&d, d_base),
            len: 64,
        }])];
        m.submit_passes(
            &q2,
            &PassSubmission {
                waits: &[(&f1, 2)],
                passes: &copy3,
                signals: &[(&f2, 1)],
            },
        )
        .expect("q2 submit 3");
        assert!(
            !q1.5.borrow().as_ref().expect("mtl4 q1").has_open_batch(),
            "cross-queue wait on q2 must flush q1's OpenBatch immediately"
        );
        assert_eq!(
            submissions(),
            subs_before + 1,
            "q1's two same-queue submits must have flushed as 1 single CB"
        );

        // Wait on q2's f2 = 1: flushes q2 and completes the full cross-queue chain cleanly.
        assert!(
            m.wait(&f2, 1, 5000),
            "cross-queue chain q1(signal->wait->signal) -> q2(wait->signal) stalled or deadlocked"
        );
        assert_eq!(
            submissions(),
            subs_before + 2,
            "total CBs must be exactly 2 (1 merged on q1 + 1 on q2)"
        );
        assert_eq!(q1.m3_submit_epoch(), q1_m3_before, "zero M3 fallbacks on q1");
        assert_eq!(q2.m3_submit_epoch(), q2_m3_before, "zero M3 fallbacks on q2");

        // SAFETY: GPU finished; shared host buffer is readable.
        let out = unsafe { std::slice::from_raw_parts(d_base, 64) };
        assert!(out.iter().all(|&x| x == 0xCD), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_collector_fast_path_skips_already_extra_resident_texture() {
        use crate::resources::{Format, ResourceBackend as _, TextureDesc, ViewDesc};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m = Metal::new().expect("Metal").with_heap_sets();
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        desc.render_target = true;
        desc.mips = 2;
        let rt = m.create_texture(&desc).expect("rt");
        let rt_view = m
            .create_texture_view(
                &rt,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (1, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("mip 1 child view");
        let pool_ids = m.pool_set_ids.borrow();

        // Cold pass: root texture is unseen -> 1 extra_alloc + 1 retained.
        let mut cold = crate::gfx::Mtl4TransientCollector::new();
        m4.with_extra_ids(|extra_ids| cold.push_tex(&rt, &pool_ids, extra_ids));
        assert_eq!(cold.extra_allocs_len(), 1);
        assert_eq!(cold.retained_len(), 1);
        m4.ensure_extra_allocations(cold.extra_allocs());
        assert_eq!(m4.extra_set_commits(), 1);

        // Warm pass (steady state): root texture is already in extra_ids -> 0 extra_allocs, 0 retained!
        let mut warm = crate::gfx::Mtl4TransientCollector::new();
        m4.with_extra_ids(|extra_ids| {
            warm.push_tex(&rt, &pool_ids, extra_ids);
            warm.push_tex(&rt, &pool_ids, extra_ids);
        });
        assert_eq!(
            warm.extra_allocs_len(),
            0,
            "steady-state push_tex must emit 0 extra_allocs"
        );
        assert_eq!(
            warm.retained_len(),
            0,
            "steady-state push_tex on root texture must emit 0 duplicate retained entries"
        );

        // Child view whose root is already in extra_ids -> 0 extra_allocs, view retained once.
        let mut child_warm = crate::gfx::Mtl4TransientCollector::new();
        m4.with_extra_ids(|extra_ids| {
            child_warm.push_tex(&rt_view, &pool_ids, extra_ids);
            child_warm.push_tex(&rt_view, &pool_ids, extra_ids);
        });
        assert_eq!(
            child_warm.extra_allocs_len(),
            0,
            "child view of already-resident root must emit 0 extra_allocs"
        );
        assert_eq!(
            child_warm.retained_len(),
            1,
            "distinct child view must be retained once per CB without duplicates"
        );
    }

    #[test]
    fn mtl4_stage_tile_in_render_all_and_zero_draw_passes_preserve_pending_stages() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        // MTLStageTile = 1 << 2 is kept defined, while STAGE_RENDER_ALL excludes STAGE_TILE
        // (title uses no Metal tile shaders; v764c vs v764f proved STAGE_TILE + ResourceAlias
        // across 150+ render passes caused 5x outdoor GPU slowdown and AGX timeouts).
        assert_eq!(STAGE_TILE, 1 << 2, "MTLStageTile must be 1 << 2");
        assert_eq!(STAGE_RENDER_ALL & STAGE_TILE, 0, "STAGE_RENDER_ALL must exclude STAGE_TILE");
        assert_eq!(
            STAGE_ALL_UNIFIED_RENDER & STAGE_TILE,
            0,
            "STAGE_ALL_UNIFIED_RENDER must exclude STAGE_TILE"
        );

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");

        let (a, a_base) = m.host_buffer(256).expect("a");
        let (b, b_base) = m.host_buffer(256).expect("b");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");
        // SAFETY: freshly allocated 256-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x11, 256);
            std::ptr::write_bytes(b_base, 0x00, 256);
        }

        let m3_before = q.m3_submit_epoch();
        // Exercise Blit -> 0-draw Render (clear) -> ClearColorRects -> Blit copy in one CB.
        // 0-draw Render & ClearColorRects must NEVER wipe prior pending_queue_stages and
        // `cb_last_stages` must accumulate all stages.
        let clear_rects = [crate::resources::ClearRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }];
        let passes = [
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&a, a_base),
                len: 256,
                value: 0x7E,
            }]),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt,
                    clear: Some([0.0, 0.0, 1.0, 1.0]),
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::ClearColorRects {
                target: &rt,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: &clear_rects,
            },
            Pass::Blit(vec![BlitOp::Copy {
                src: (&a, a_base),
                dst: (&b, b_base),
                len: 256,
            }]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        )
        .expect("mixed blit + 0-draw render + clear_rects + blit");
        assert!(m.wait(&fence, 1, 5000), "mixed CB did not complete");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        let (last_stages, _) = q.5.borrow().as_ref().expect("mtl4").lock().last_queue_stages();
        assert_ne!(
            last_stages & STAGE_BLIT,
            0,
            "accumulated cb_last_stages must preserve STAGE_BLIT"
        );
        assert_ne!(
            last_stages & STAGE_RENDER_ALL,
            0,
            "accumulated cb_last_stages must preserve STAGE_RENDER_ALL"
        );
        // SAFETY: GPU finished; shared buffer is readable.
        let out = unsafe { std::slice::from_raw_parts(b_base, 256) };
        assert!(out.iter().all(|&x| x == 0x7E), "Blit->0-draw Render->Blit lost fill: {:?}", &out[..8]);
        let mut px = vec![0u8; 8 * 8 * 4];
        m.read_texture(&rt, 0, 0, &mut px, 8 * 4, 0);
        assert_eq!(&px[..4], &[255, 0, 0, 255], "ClearColorRects red rect must apply after blue clear");
        assert_eq!(&px[4 * 4..5 * 4], &[0, 0, 255, 255], "outside rect must remain blue");
    }

    #[test]
    fn mtl4_must_flush_prevents_in_flight_zero_deadlock_on_signals_copy_and_adjacent_write_value_fills() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");

        let (src, src_base) = m.host_buffer(256).expect("src");
        let (dst, dst_base) = m.host_buffer(256).expect("dst");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");

        // SAFETY: freshly allocated 256-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(src_base, 0x33, 256);
            std::ptr::write_bytes(dst_base, 0x00, 256);
        }

        // 1. Title signal on a render pass stays coalesced in `OpenBatch`, AND a CPU poller
        //    calling `completed(&fence)` auto-flushes the stale batch within `OPEN_BATCH_POLL_STALE_US`
        //    so polling can never stall with in_flight=0.
        let subs0 = submissions();
        let clear = [Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([0.2, 0.4, 0.6, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        })];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &clear,
                signals: &[(&fence, 1)],
            },
        )
        .expect("render + signal");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "same-queue title signal must keep OpenBatch open for coalescing"
        );
        assert_eq!(submissions(), subs0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        while m.completed(&fence) < 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "CPU completed(&fence) poller deadlocked with in_flight=0"
            );
            std::thread::yield_now();
        }
        assert_eq!(submissions(), subs0 + 1);

        // 2. BlitOp::Copy (no signals) stays open for coalescing, AND the idle watchdog flushes
        //    it automatically so a direct CPU memory poller (no wait/completed) never stalls.
        let subs1 = submissions();
        let copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&src, src_base),
            dst: (&dst, dst_base),
            len: 64,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &copy,
                signals: &[],
            },
        )
        .expect("copy without signal");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "BlitOp::Copy must stay open in OpenBatch for coalescing"
        );
        let copy_deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        // SAFETY: `dst_base` points to a live 256-byte shared buffer written by GPU.
        while unsafe { std::ptr::read_volatile(dst_base) } != 0x33 {
            assert!(
                std::time::Instant::now() < copy_deadline,
                "BlitOp::Copy without signal stalled CPU memory poller"
            );
            std::thread::yield_now();
        }
        assert_eq!(submissions(), subs1 + 1);

        // 3. BlitOp::CopyTextureToBuffer into shared memory (no signals) MUST flush immediately.
        let subs2 = submissions();
        let readback = [Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
            src: &rt,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [4, 4, 1],
            dst: (&dst, dst_base),
            row_pitch: 16,
            slice_pitch: 64,
            len: 64,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &readback,
                signals: &[],
            },
        )
        .expect("CopyTextureToBuffer without signal");
        assert!(
            !q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "BlitOp::CopyTextureToBuffer MUST flush open_batch immediately"
        );
        assert_eq!(submissions(), subs2 + 1);

        // 4. Adjacent sub-word `BlitOp::Fill` ops matching `write_value(0x70ddb7fa70, 14948, 8)`:
        //    pre-fill with 14946 (0x3a62), then write 14948 (0x3a64) via 1B + 1B + 6B fills in ONE
        //    Blit pass across 64 iterations. Cache-line-aligned blit hazard tracking must prevent
        //    concurrent RMW clobber back to 14946.
        for iter in 0u64..64 {
            let target_val = 14948u64 + iter;
            let prev_val = target_val - 2;
            // SAFETY: 8-byte aligned write to 256-byte shared buffer.
            unsafe {
                std::ptr::write_volatile(dst_base.cast::<u64>(), prev_val);
            }
            let le = target_val.to_le_bytes();
            let fills = [Pass::Blit(vec![
                BlitOp::Fill {
                    dst: (&dst, dst_base),
                    len: 1,
                    value: le[0],
                },
                BlitOp::Fill {
                    dst: (&dst, unsafe { dst_base.add(1) }),
                    len: 1,
                    value: le[1],
                },
                BlitOp::Fill {
                    dst: (&dst, unsafe { dst_base.add(2) }),
                    len: 6,
                    value: 0,
                },
            ])];
            let f_val = 2 + iter;
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &fills,
                    signals: &[(&fence, f_val)],
                },
            )
            .expect("adjacent sub-word write_value fills");
            assert!(m.wait(&fence, f_val, 5000), "iter {iter} timed out");
            // SAFETY: GPU completed; read 64-bit semaphore word.
            let got = unsafe { std::ptr::read_volatile(dst_base.cast::<u64>()) };
            assert_eq!(
                got, target_val,
                "adjacent sub-word BlitOp::Fill raced and clobbered semaphore on iter {iter}: got {got:#x}, want {target_val:#x}"
            );
        }
    }

    #[test]
    fn mtl4_shared_extra_set_avoids_cross_queue_duplication_prunes_evicted_and_lazy_transient_sets() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        // `with_heap_sets()` sets `residency_sets = true, pool_sets = false` (matching 36 GB Mac).
        let m = Metal::new().expect("Metal").with_heap_sets();
        let queues: Vec<_> = (0..5).map(|_| m.create_queue().expect("queue")).collect();
        let fence = m.create_fence(0).expect("fence");

        // Allocate a 4 MiB render target + 4 MiB shared buffer inside an autorelease pool so
        // Objective-C autoreleased refs drain before pruning.
        let mut live_size_after_all_queues = 0u64;
        objc2::rc::autoreleasepool(|_| {
            let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 1024, 1024);
            rt_desc.render_target = true;
            let rt = m.create_texture(&rt_desc).expect("4 MiB rt");
            let (buf, buf_base) = m.host_buffer(4 * 1024 * 1024).expect("4 MiB buf");

            for (qi, q) in queues.iter().enumerate() {
                let f_val = (qi as u64) + 1;
                let passes = [
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &rt,
                            clear: Some([0.1, 0.2, 0.3, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    Pass::Blit(vec![BlitOp::Fill {
                        dst: (&buf, buf_base),
                        len: 64,
                        value: 0xAA,
                    }]),
                ];
                m.submit_passes(
                    q,
                    &PassSubmission {
                        waits: &[],
                        passes: &passes,
                        signals: &[(&fence, f_val)],
                    },
                )
                .expect("submit across 5 queues");
                assert!(m.wait(&fence, f_val, 5000), "queue {qi} timed out");
            }

            // All 5 queues must share ONE device-wide extra_set (1 commit total, NOT 5!) and
            // must have 0 eagerly allocated transient_sets (0 instead of 5 * 64 = 320!).
            let q0_mtl4 = queues[0].5.borrow();
            let q0 = q0_mtl4.as_ref().expect("q0 mtl4");
            assert_eq!(
                q0.extra_set_commits(),
                1,
                "5 queues touching the same 2 resources must commit the shared extra_set ONCE (not 5x)"
            );
            live_size_after_all_queues = q0.lock().extra_set_allocated_size();
            assert!(
                live_size_after_all_queues >= 8 * 1024 * 1024,
                "shared extra_set should cover the 4 MiB RT + 4 MiB buffer, got {live_size_after_all_queues}"
            );
            let q0_extra = Arc::clone(&q0.lock().extra);
            for (qi, q) in queues.iter().enumerate() {
                let mtl4_ref = q.5.borrow();
                let inner = mtl4_ref.as_ref().expect("mtl4").lock();
                assert!(
                    Arc::ptr_eq(&q0_extra, &inner.extra),
                    "queue {qi} must share the exact same Arc<Mutex<Mtl4ExtraResidency>>"
                );
                assert_eq!(
                    inner.allocated_transient_sets(),
                    0,
                    "queue {qi} must lazily create 0 transient_sets on steady-state submits"
                );
                assert_eq!(
                    inner.extra_set_commits(),
                    1,
                    "queue {qi} must observe the same shared extra_set commit count"
                );
            }
            // Drop `rt` and `buf` here — bumps `evicted_gen` and leaves retainCount == 1 in `extra_entries`.
        });

        // After GPU work completed and resources were dropped, pruning must remove them from
        // `extra_set` and release their memory (allocatedSize drops back to 0).
        // Wait until all 5 Metal 4 commit-feedback callbacks have retired their flights (`work_done`),
        // then prune the shared `extra_set` via the `EVICTED_GEN` bump from dropping `rt` and `buf`.
        let mark = crate::gfx::work_mark();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        while !crate::gfx::work_done(mark) {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for MTL4 completion feedback"
            );
            std::thread::yield_now();
        }
        let removed = queues[0]
            .5
            .borrow()
            .as_ref()
            .expect("q0 mtl4")
            .lock()
            .prune_extra_residency(false);
        assert_eq!(
            removed, 2,
            "both dropped resources (4 MiB RT + 4 MiB buf) must be pruned"
        );
        let after_size = queues[0]
            .5
            .borrow()
            .as_ref()
            .expect("q0 mtl4")
            .lock()
            .extra_set_allocated_size();
        assert_eq!(
            after_size, 0,
            "shared extra_set allocatedSize must drop from {live_size_after_all_queues} to 0 after eviction prune"
        );
        assert_eq!(
            queues[0]
                .5
                .borrow()
                .as_ref()
                .expect("q0 mtl4")
                .lock()
                .extra_set_live_len(),
            0
        );
    }

    #[test]
    fn mtl4_commit_batch_with_feedback_commits_multiple_cbs_and_completes() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut q = Mtl4QueueInner::try_create(&dev).expect("Mtl4QueueInner");
        let shared = MTLResourceOptions::StorageModeShared;
        let b0 = dev.newBufferWithLength_options(64, shared).expect("b0");
        let b1 = dev.newBufferWithLength_options(64, shared).expect("b1");
        let b2 = dev.newBufferWithLength_options(64, shared).expect("b2");
        let set = Mtl4QueueInner::new_residency_set(&dev, "batch test set").expect("set");
        set.addAllocation(ProtocolObject::from_ref(&*b0));
        set.addAllocation(ProtocolObject::from_ref(&*b1));
        set.addAllocation(ProtocolObject::from_ref(&*b2));
        set.commit();
        q.ensure_queue_residency_set(&set);

        // SAFETY: 64-byte shared buffers zeroed before GPU batch runs.
        unsafe {
            std::ptr::write_bytes(b0.contents().as_ptr().cast::<u8>(), 0, 64);
            std::ptr::write_bytes(b1.contents().as_ptr().cast::<u8>(), 0, 64);
            std::ptr::write_bytes(b2.contents().as_ptr().cast::<u8>(), 0, 64);
        }

        // Record 3 separate MTL4CommandBuffers using 3 distinct allocator slots, then commit all 3
        // in ONE `[q commit:bufs count:3 options:opts]` call.
        let mut raw_cbs = Vec::with_capacity(3);
        let mut slots = Vec::with_capacity(3);
        let mut last_mark = 0u64;
        for step in 0..3 {
            let mark = q.begin_cb().expect("begin_cb");
            last_mark = mark;
            let slot_idx = q.pending_slot.take().expect("pending_slot");
            let _ = q.pending_completion.take();
            q.allocators[slot_idx].busy_until = mark;
            let enc = q.open_compute_encoder().expect("enc");
            match step {
                0 => Mtl4Queue::fill_buffer(enc, &b0, 0, 64, 0x5E),
                1 => {
                    Mtl4Queue::barrier_after_queue_aliasing(enc, STAGE_BLIT, STAGE_BLIT);
                    Mtl4Queue::copy_buffer(enc, &b0, 0, &b1, 0, 64);
                }
                _ => {
                    Mtl4Queue::barrier_after_queue_aliasing(enc, STAGE_BLIT, STAGE_BLIT);
                    Mtl4Queue::copy_buffer(enc, &b1, 0, &b2, 0, 64);
                }
            }
            q.close_encoder(enc);
            q.end_cb();
            raw_cbs.push(q.allocators[slot_idx].cb_raw);
            slots.push(slot_idx);
        }
        let landed = Arc::new(AtomicBool::new(false));
        let failed_flag = Arc::new(AtomicBool::new(false));
        let l2 = Arc::clone(&landed);
        let f2 = Arc::clone(&failed_flag);
        q.commit_batch_raw_with_feedback(&raw_cbs, last_mark, move |failed, _, _| {
            f2.store(failed, Ordering::Release);
            l2.store(true, Ordering::Release);
        });
        q.signal_completion(last_mark);
        assert!(
            q.completion_event
                .waitUntilSignaledValue_timeoutMS(last_mark, 5_000),
            "batch commit completion event did not land"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        while !landed.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "batch commit feedback handler did not run"
            );
            std::thread::yield_now();
        }
        assert!(!failed_flag.load(Ordering::Acquire), "batch commit failed");
        // SAFETY: GPU finished; shared b2 is readable.
        let out = unsafe { std::slice::from_raw_parts(b2.contents().as_ptr().cast::<u8>(), 64) };
        assert!(
            out.iter().all(|&b| b == 0x5E),
            "3-CB batch commit did not chain Fill->Copy->Copy: {:?}",
            &out[..8]
        );
        q.reclaim_allocators();
        for idx in slots {
            assert_eq!(q.allocators[idx].busy_until, 0, "slot {idx} must be reclaimed");
        }
    }

    #[test]
    fn mtl4_open_batch_coalesces_many_signaled_submits_and_zero_pass_signals_into_single_cb() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");
        // SAFETY: freshly allocated 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x91, 64);
            std::ptr::write_bytes(b_base, 0x00, 64);
        }

        let subs_before = submissions();
        let m3_before = q.m3_submit_epoch();
        let mut val = 0u64;
        // Simulate a fence-bounded frame segment: 10 consecutive signaled submits interleaved with
        // standalone 0-pass `Signal`s -> ALL must coalesce into 1 single Metal 4 CB!
        for step in 0..10u64 {
            val += 1;
            let clear = [Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt,
                    clear: Some([0.0, 1.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            })];
            let waits: Vec<(&crate::metal::Fence, u64)> = if step > 0 {
                vec![(&fence, val - 1)]
            } else {
                Vec::new()
            };
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &waits,
                    passes: &clear,
                    signals: &[(&fence, val)],
                },
            )
            .expect("signaled render submit");

            // Standalone 0-pass `Signal` between submits must attach to OpenBatch, NOT split!
            val += 1;
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &[],
                    signals: &[(&fence, val)],
                },
            )
            .expect("standalone 0-pass signal");
        }
        val += 1;
        let copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&a, a_base),
            dst: (&b, b_base),
            len: 64,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&fence, val - 1)],
                passes: &copy,
                signals: &[(&fence, val)],
            },
        )
        .expect("trailing copy submit");

        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "all 21 same-queue submits + 0-pass signals must stay in 1 OpenBatch"
        );
        assert_eq!(
            submissions(),
            subs_before,
            "0 CBs committed before poll/wait flush"
        );

        // CPU polling `completed(&fence)` auto-flushes the stale OpenBatch cleanly within ~250µs.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        while m.completed(&fence) < val {
            assert!(
                std::time::Instant::now() < deadline,
                "CPU completed(&fence) stalled waiting for coalesced val={val}"
            );
            std::thread::yield_now();
        }
        assert_eq!(
            submissions(),
            subs_before + 1,
            "21 signaled submits + 0-pass signals must commit as EXACTLY 1 coalesced Metal 4 CB"
        );
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        // SAFETY: GPU finished; shared buffer is readable.
        let out = unsafe { std::slice::from_raw_parts(b_base, 64) };
        assert!(out.iter().all(|&x| x == 0x91), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_queue_commit_progress_tracks_order_seq_under_qfo_and_begin_cb_flushes_open_batch() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        // Mirror live config: `BAREMETAL_QUEUE_FENCE_ORDER=1` + `BAREMETAL_METAL4=1`.
        let m = Metal::new()
            .expect("Metal")
            .with_heap_sets()
            .with_queue_fence_order(true);
        let q = m.create_queue().expect("queue");
        let gate = m.create_fence(0).expect("gate");
        let done = m.create_fence(0).expect("done");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");

        // 1. Submit a Metal 4 CB gated on unsignaled `gate=1` with `BATCH=0`-like immediate flush
        //    via a shared `BlitOp::Fill`: `queue_commit_progress(&q)` MUST report `committed > completed`
        //    instead of `(0, 0)` even though `with_queue_fence_order(true)` is enabled.
        let (buf, buf_base) = m.host_buffer(64).expect("buf");
        unsafe { std::ptr::write_bytes(buf_base, 0, 64) };
        let fill_pass = [Pass::Blit(vec![crate::resources::BlitOp::Fill {
            dst: (&buf, buf_base),
            len: 8,
            value: 0x33,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &fill_pass,
                signals: &[(&done, 1)],
            },
        )
        .expect("gated mtl4 submit");
        let (committed, completed) = m
            .queue_commit_progress(&q)
            .expect("Metal 4 queue must report commit progress under QFO=1");
        assert!(
            committed > completed,
            "in-flight Metal 4 CB must report committed ({committed}) > completed ({completed}), not (0, 0)"
        );
        m.signal(&gate, 1);
        assert!(m.wait(&done, 1, 5000), "gated mtl4 submit timed out");
        let (committed2, completed2) = m
            .queue_commit_progress(&q)
            .expect("progress after completion");
        assert!(
            completed2 >= committed2,
            "completed ({completed2}) must catch up to committed ({committed2})"
        );

        // 2. Leave a live `OpenBatch` carrying a pending signal `done=2` on `q`, then invoke
        //    `begin_cb()` directly (as `try_present_mtl4` does): `begin_cb()` MUST flush the
        //    `OpenBatch` instead of dropping it via `abort_orphan_recording()`.
        let clear = [Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([0.0, 1.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        })];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &clear,
                signals: &[(&done, 2)],
            },
        )
        .expect("open batch render submit");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "render submit should sit open in OpenBatch"
        );
        {
            let mtl4_ref = q.5.borrow();
            let mut inner = mtl4_ref.as_ref().expect("mtl4").lock();
            let mark = inner.begin_cb().expect("begin_cb after open_batch");
            assert!(
                !inner.has_open_batch(),
                "begin_cb must flush prior OpenBatch before opening a new CB"
            );
            inner.abort_cb(mark);
        }
        assert!(
            m.wait(&done, 2, 5000),
            "signal inside flushed OpenBatch must land (never silently dropped by begin_cb)"
        );
    }

    #[test]
    fn mtl4_alias_visibility_switch_masks_and_once_lock() {
        // Pure mask builder: unset/off → Device-only; on → Device | ResourceAlias.
        let off = alias_vis_masks_for(false);
        assert_eq!(off.queue, DEVICE_ONLY_VIS);
        assert_eq!(off.intra, DEVICE_ONLY_VIS);
        assert_eq!(
            off.queue & (MTL4VisibilityOptions::ResourceAlias.0 as u64),
            0
        );
        assert_eq!(
            off.intra & (MTL4VisibilityOptions::ResourceAlias.0 as u64),
            0
        );
        let on = alias_vis_masks_for(true);
        assert_eq!(on.queue, DEVICE_ALIAS_VIS);
        assert_eq!(on.intra, DEVICE_ALIAS_VIS);
        assert_ne!(
            on.queue & (MTL4VisibilityOptions::ResourceAlias.0 as u64),
            0
        );
        assert_ne!(
            on.intra & (MTL4VisibilityOptions::ResourceAlias.0 as u64),
            0
        );

        struct AliasVisReset;
        impl Drop for AliasVisReset {
            fn drop(&mut self) {
                set_mtl4_alias_visibility_for_test(None);
            }
        }
        let _reset = AliasVisReset;

        // Live getters follow the switch (FORCE path; does not touch OnceLock).
        set_mtl4_alias_visibility_for_test(Some(false));
        assert_eq!(Mtl4Queue::queue_barrier_vis(), DEVICE_ONLY_VIS);
        assert_eq!(Mtl4Queue::intra_buffer_barrier_vis(), DEVICE_ONLY_VIS);
        set_mtl4_alias_visibility_for_test(Some(true));
        assert_eq!(Mtl4Queue::queue_barrier_vis(), DEVICE_ALIAS_VIS);
        assert_eq!(Mtl4Queue::intra_buffer_barrier_vis(), DEVICE_ALIAS_VIS);

        // OnceLock path: FORCE cleared → env resolved at most once across many calls.
        set_mtl4_alias_visibility_for_test(None);
        let before = ALIAS_VIS_MASKS_INITS.load(Ordering::Relaxed);
        let m1 = alias_vis_masks();
        let m2 = alias_vis_masks();
        let _ = Mtl4Queue::queue_barrier_vis();
        let _ = Mtl4Queue::intra_buffer_barrier_vis();
        let after = ALIAS_VIS_MASKS_INITS.load(Ordering::Relaxed);
        assert_eq!(m1, m2, "cached masks must be stable");
        assert!(
            after - before <= 1,
            "BAREMETAL_MTL4_ALIAS_VISIBILITY must resolve once, not per barrier"
        );
        assert_eq!(
            ALIAS_VIS_MASKS_INITS.load(Ordering::Relaxed),
            after,
            "further barrier-vis reads must not re-init"
        );
        // Default env (unset) is Device-only fail-closed.
        assert_eq!(m1.queue, DEVICE_ONLY_VIS);
        assert_eq!(m1.intra, DEVICE_ONLY_VIS);
    }

    #[test]
    fn mtl4_blit_coalesce_default_on_switch_off_restores_per_pass_today() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_mtl4_blit_coalesce_for_test(None);
            }
        }
        let _reset = Reset;
        set_mtl4_blit_coalesce_for_test(None);
        assert!(mtl4_blit_coalesce_enabled(), "default ON matches WinMac coalesce 2");
        set_mtl4_blit_coalesce_for_test(Some(false));
        assert!(
            !mtl4_blit_coalesce_enabled(),
            "BAREMETAL_MTL4_BLIT_COALESCE=0 is byte-for-byte per-pass today"
        );
        set_mtl4_blit_coalesce_for_test(Some(true));
        assert!(mtl4_blit_coalesce_enabled());
    }

    #[test]
    fn mtl4_concurrent_run_elides_proven_independent_keeps_unproven_switch_off_today() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_metal_concurrent_run_for_test(Option::None);
            }
        }
        let _reset = Reset;

        set_metal_concurrent_run_for_test(Some(0));
        assert!(!metal_concurrent_run_applies(256), "switch-off never applies");
        assert!(
            metal_concurrent_run_needs_barrier(256, true),
            "switch-off keeps today's barrier even when proven independent"
        );

        set_metal_concurrent_run_for_test(Some(128));
        assert!(!metal_concurrent_run_applies(127), "short runs stay today's ordering");
        assert!(metal_concurrent_run_applies(128), ">=128 matches WinMac CONCURRENT_RUN");
        clear_concurrent_run_unproven_kept_for_test();
        assert!(
            !metal_concurrent_run_needs_barrier(128, true),
            "proven-independent long run drops barrier (ordered same-mip path)"
        );
        assert_eq!(
            concurrent_run_unproven_kept_for_test(),
            0,
            "ordered / proven-independent sample must not count as unordered"
        );
        let unproven_before = concurrent_run_unproven_kept_for_test();
        assert!(
            metal_concurrent_run_needs_barrier(128, false),
            "unproven independence fail-closes to today's barrier (unordered sample)"
        );
        assert!(
            concurrent_run_unproven_kept_for_test() > unproven_before,
            "unproven long-run keep must bump CONCURRENT_RUN_UNPROVEN_KEPT"
        );
        assert!(
            metal_concurrent_run_needs_barrier(64, true),
            "short run keeps barrier even when proven independent"
        );
    }

    #[test]
    fn mtl4_compute_barrier_visibility_narrows_proven_stays_alias_when_unproven() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_mtl4_alias_visibility_for_test(None);
            }
        }
        let _reset = Reset;
        set_mtl4_alias_visibility_for_test(Some(false));
        assert_eq!(
            Mtl4Queue::compute_barrier_visibility(false),
            DEVICE_ONLY_VIS,
            "proven standalone compute barrier must be Device-only"
        );
        assert_eq!(
            Mtl4Queue::compute_barrier_visibility(true),
            DEVICE_ALIAS_VIS,
            "unproven/heap-aliased compute barrier must stay Device | ResourceAlias"
        );
        // Encoder helpers must agree with the visibility helper (byte-for-byte mask).
        assert_eq!(
            Mtl4Queue::compute_barrier_visibility(false),
            Mtl4Queue::intra_buffer_barrier_vis()
        );
        assert_eq!(
            Mtl4Queue::compute_barrier_visibility(true),
            Mtl4Queue::ALIASING_BARRIER_VIS
        );
    }

    /// Compute-producer queue barriers keep ResourceAlias; render-only pairs stay Device-only.
    #[test]
    fn mtl4_dispatch_producer_queue_barrier_keeps_resource_alias_render_only_stays_device() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_mtl4_alias_visibility_for_test(None);
            }
        }
        let _reset = Reset;
        set_mtl4_alias_visibility_for_test(Some(false));
        clear_dispatch_alias_queue_barriers_for_test();

        // Reader-after-writer: prior compute (DISPATCH) → render/compute consumer.
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_DISPATCH),
            DEVICE_ALIAS_VIS,
            "compute-written textures need ResourceAlias across encoders"
        );
        let _ = dispatch_alias_queue_barriers_for_test();
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_ALL_UNIFIED),
            DEVICE_ALIAS_VIS,
            "DISPATCH|BLIT producers keep ResourceAlias"
        );
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_ALL_UNIFIED_RENDER),
            DEVICE_ALIAS_VIS,
            "any after-mask carrying DISPATCH keeps ResourceAlias"
        );

        // Independent render-only / blit-only producers: not over-synchronised.
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_FRAGMENT),
            DEVICE_ONLY_VIS,
            "fragment-only producer stays Device-only"
        );
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_RENDER_ALL),
            DEVICE_ONLY_VIS,
            "render-only producer stays Device-only"
        );
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_BLIT),
            DEVICE_ONLY_VIS,
            "blit-only producer stays Device-only (texture blits set pending_aliasing)"
        );

        let alias_bit = MTL4VisibilityOptions::ResourceAlias.0 as u64;
        assert_ne!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_DISPATCH) & alias_bit,
            0
        );
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_FRAGMENT) & alias_bit,
            0
        );
        // Revert guard: Device-only for non-DISPATCH must match today's queue_barrier_vis.
        assert_eq!(
            Mtl4Queue::queue_barrier_vis_for_after(STAGE_FRAGMENT),
            Mtl4Queue::queue_barrier_vis()
        );
    }

    #[test]
    fn mtl4_barrier_visibility_resource_alias_contract_and_intra_buffer_device_only() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ClearRect, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission,
            RenderPass, ResourceBackend as _, TextureDesc,
        };

        struct AliasVisReset;
        impl Drop for AliasVisReset {
            fn drop(&mut self) {
                set_mtl4_alias_visibility_for_test(None);
            }
        }
        let _alias_vis_reset = AliasVisReset;

        // 1. Default (switch unset/off): queue/intra barriers are Device-only (v764c 0-fault
        //    baseline). Aliasing barriers always include Device | ResourceAlias.
        set_mtl4_alias_visibility_for_test(Some(false));
        assert_eq!(
            Mtl4Queue::queue_barrier_vis(),
            MTL4VisibilityOptions::Device.0 as u64,
            "barrier_after_queue default must be Device-only visibility"
        );
        assert_eq!(
            Mtl4Queue::ALIASING_BARRIER_VIS,
            (MTL4VisibilityOptions::Device.0 | MTL4VisibilityOptions::ResourceAlias.0) as u64,
            "aliasing barriers must include Device | ResourceAlias"
        );
        assert_eq!(
            Mtl4Queue::intra_buffer_barrier_vis(),
            MTL4VisibilityOptions::Device.0 as u64,
            "intra-encoder non-aliasing buffer barriers default must be Device-only"
        );
        assert_eq!(
            Mtl4Queue::intra_buffer_barrier_vis()
                & (MTL4VisibilityOptions::ResourceAlias.0 as u64),
            0,
            "intra-encoder non-aliasing buffer barriers must not include ResourceAlias by default"
        );

        // Switch on: both queue and intra masks include ResourceAlias (WinMac ON behaviour).
        set_mtl4_alias_visibility_for_test(Some(true));
        let alias_bit = MTL4VisibilityOptions::ResourceAlias.0 as u64;
        assert_eq!(
            Mtl4Queue::queue_barrier_vis() & alias_bit,
            alias_bit,
            "BAREMETAL_MTL4_ALIAS_VISIBILITY=1: queue barriers must include ResourceAlias"
        );
        assert_eq!(
            Mtl4Queue::intra_buffer_barrier_vis() & alias_bit,
            alias_bit,
            "BAREMETAL_MTL4_ALIAS_VISIBILITY=1: intra barriers must include ResourceAlias"
        );
        assert_eq!(
            Mtl4Queue::queue_barrier_vis(),
            DEVICE_ALIAS_VIS,
            "switch-on queue mask must be Device | ResourceAlias"
        );
        assert_eq!(
            Mtl4Queue::intra_buffer_barrier_vis(),
            DEVICE_ALIAS_VIS,
            "switch-on intra mask must be Device | ResourceAlias"
        );

        // Restore default for the GPU exercise below.
        set_mtl4_alias_visibility_for_test(Some(false));
        assert_eq!(
            STAGE_RENDER_ALL & STAGE_TILE,
            0,
            "STAGE_RENDER_ALL must exclude STAGE_TILE"
        );

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");
        let (a, a_base) = m.host_buffer(256).expect("a");
        let (b, b_base) = m.host_buffer(256).expect("b");
        // SAFETY: freshly allocated 256-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x00, 256);
            std::ptr::write_bytes(b_base, 0x00, 256);
        }

        let m3_before = q.m3_submit_epoch();
        // Submit 1 (first CB on queue -> `!same_mtl4_prev`, initial aliasing barrier) with
        // consecutive Render -> Render -> ClearColorRects -> Blit -> Render.
        let r1 = [ClearRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 8,
        }];
        let r2 = [ClearRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }];
        let passes1 = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt,
                    clear: Some([1.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt,
                    clear: Some([0.0, 0.0, 1.0, 1.0]),
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::ClearColorRects {
                target: &rt,
                color: [0.0, 1.0, 0.0, 1.0],
                rects: &r1,
            },
            Pass::Blit(vec![
                BlitOp::Fill {
                    dst: (&a, a_base),
                    len: 256,
                    value: 0x5A,
                },
                BlitOp::Copy {
                    src: (&a, a_base),
                    dst: (&b, b_base),
                    len: 256,
                },
            ]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes1,
                signals: &[(&done, 1)],
            },
        )
        .expect("submit 1");
        assert!(m.wait(&done, 1, 5000), "submit 1 timed out");

        // Submit 2 (same-queue continuation `same_mtl4_prev == true`, Device-only queue barriers).
        let passes2 = [
            Pass::ClearColorRects {
                target: &rt,
                color: [1.0, 1.0, 0.0, 1.0],
                rects: &r2,
            },
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&a, a_base),
                len: 64,
                value: 0xC3,
            }]),
            Pass::Blit(vec![BlitOp::Copy {
                src: (&a, a_base),
                dst: (&b, b_base),
                len: 64,
            }]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes2,
                signals: &[(&done, 2)],
            },
        )
        .expect("submit 2");
        assert!(m.wait(&done, 2, 5000), "submit 2 timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");

        // Verify `last_pending_aliasing` round-trips across CB boundaries cleanly.
        {
            let mtl4_ref = q.5.borrow();
            let mut inner = mtl4_ref.as_ref().expect("mtl4").lock();
            assert!(!inner.take_last_pending_aliasing());
            inner.set_last_pending_aliasing(true);
            assert!(inner.take_last_pending_aliasing());
            assert!(!inner.take_last_pending_aliasing());
        }

        // Verify GPU results from Device-only inter-pass barriers.
        let mut px = vec![0u8; 8 * 8 * 4];
        m.read_texture(&rt, 0, 0, &mut px, 8 * 4, 0);
        // (0,0) -> yellow (from submit 2 ClearColorRects r2)
        assert_eq!(&px[..4], &[255, 255, 0, 255], "top-left must be yellow");
        // (0,4) -> green (from submit 1 ClearColorRects r1)
        let row4 = 4 * 8 * 4;
        assert_eq!(&px[row4..row4 + 4], &[0, 255, 0, 255], "bottom-left must be green");
        // (4,0) -> blue (from submit 1 second Render clear)
        assert_eq!(&px[4 * 4..5 * 4], &[0, 0, 255, 255], "right half must be blue");
        // SAFETY: GPU finished; shared buffer is readable.
        let out_b = unsafe { std::slice::from_raw_parts(b_base, 256) };
        assert!(out_b[..64].iter().all(|&x| x == 0xC3), "first 64 bytes must be 0xC3");
        assert!(out_b[64..].iter().all(|&x| x == 0x5A), "remaining bytes must stay 0x5A");
    }

    #[test]
    fn mtl4_open_batch_keeps_blit_fill_coalesced_and_flushes_immediately_on_flush_now() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct KeepFillsReset;
        impl Drop for KeepFillsReset {
            fn drop(&mut self) {
                set_mtl4_batch_keep_fills_for_test(None);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let _kf_reset = KeepFillsReset;

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");
        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        // SAFETY: fresh 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x00, 64);
            std::ptr::write_bytes(b_base, 0x00, 64);
        }

        // (a) With `keep_fills` ON, consecutive `BlitOp::Fill` submits coalesce inside ONE OpenBatch.
        set_mtl4_batch_keep_fills_for_test(Some(true));
        let subs_before = submissions();
        let m3_before = q.m3_submit_epoch();

        let fill1 = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&a, a_base),
            len: 64,
            value: 0x3C,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &fill1,
                signals: &[],
            },
        )
        .expect("fill 1");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "BlitOp::Fill must stay coalesced in OpenBatch when keep_fills is ON"
        );
        assert_eq!(submissions(), subs_before, "fill 1 must not flush OpenBatch");

        let fill2 = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&b, b_base),
            len: 64,
            value: 0x7E,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &fill2,
                signals: &[(&done, 1)],
            },
        )
        .expect("fill 2");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "second consecutive BlitOp::Fill must remain coalesced in the same OpenBatch"
        );
        assert_eq!(submissions(), subs_before, "fill 2 must still be coalesced");

        // (b) `flush_mtl4_open_batches_now()` commits the buffered OpenBatch immediately (0 µs).
        let flushed = flush_mtl4_open_batches_now();
        assert!(flushed >= 1, "flush_mtl4_open_batches_now must commit the pending OpenBatch");
        assert!(
            !q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "OpenBatch must be empty immediately after flush_mtl4_open_batches_now"
        );
        assert_eq!(
            submissions(),
            subs_before + 1,
            "both fills must have committed together as 1 single CB"
        );
        assert!(m.wait(&done, 1, 5000), "flushed CB signal must land");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        // SAFETY: GPU finished; shared buffers are readable.
        let out_a = unsafe { std::slice::from_raw_parts(a_base, 64) };
        let out_b = unsafe { std::slice::from_raw_parts(b_base, 64) };
        assert!(out_a.iter().all(|&x| x == 0x3C), "a mismatch: {:?}", &out_a[..8]);
        assert!(out_b.iter().all(|&x| x == 0x7E), "b mismatch: {:?}", &out_b[..8]);

        // Negative control: with `keep_fills` OFF, shared `BlitOp::Fill` flushes immediately.
        set_mtl4_batch_keep_fills_for_test(Some(false));
        let subs_neg = submissions();
        let fill3 = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&a, a_base),
            len: 64,
            value: 0x99,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &fill3,
                signals: &[(&done, 2)],
            },
        )
        .expect("fill 3");
        assert!(
            !q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "keep_fills=false must force-flush OpenBatch immediately on shared BlitOp::Fill"
        );
        assert_eq!(submissions(), subs_neg + 1);
        assert!(m.wait(&done, 2, 5000), "fill 3 did not land");
    }

    #[test]
    fn mtl4_compute_hoists_independent_indirect_gates_into_one_pass_start_dispatch() {
        use crate::backend::{
            BarrierBefore, ComputeBackend as _, Dispatch, HeapAccess, HeapRange, Heaps, RootArgs,
        };
        use crate::resources::{
            GraphicsBackend as _, HeapKind, Pass, PassSubmission, ResourceBackend as _,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str("kernel void noop() {}"), None)
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("noop"))
            .expect("noop");
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .expect("pso");
        let pipe = crate::metal::Pipeline(pso, None, true, false, None);

        let heap = m.create_heap(HeapKind::Resource, 8).expect("heap");
        let (w_buf, w_base) = m.host_buffer(4096).expect("w_buf");
        let (arg_buf, arg_base) = m.host_buffer(4096).expect("arg_buf");
        // Write valid indirect dispatch args [1, 1, 1] at offsets 0, 16, 32.
        for off in [0usize, 16, 32] {
            // SAFETY: fresh 4096-byte shared buffer, 4-byte aligned.
            unsafe {
                let p = arg_base.add(off).cast::<u32>();
                p.write(1);
                p.add(1).write(1);
                p.add(2).write(1);
            }
        }
        m.write_buffer(&heap, 0, &w_buf, w_base, 256);
        m.write_buffer(&heap, 1, &arg_buf, arg_base, 64);

        let w_disjoint = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let w_overlap = [HeapRange {
            start: 1,
            end: 2,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk_ind = |ranges, arg_off: usize, barrier| Dispatch {
            pipeline: &pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: None,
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
                reads_typed_buffers: false,
                unbounded_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                va_aliases: false,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: &[],
            },
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            // SAFETY: `arg_off` is 0, 16, or 32 inside the 4096-byte `arg_buf`.
            indirect: Some((&arg_buf, unsafe { arg_base.add(arg_off).cast_const() })),
            count: None,
            barrier_before: barrier,
        };

        // 1. 3 waves of independent indirect dispatches -> MUST emit exactly 1 hoisted gate dispatch!
        let m3_before = q.m3_submit_epoch();
        let gates_before = m.gate_dispatches();
        let disps_indep = [
            mk_ind(&w_disjoint, 0, BarrierBefore::None),
            mk_ind(&w_disjoint, 16, BarrierBefore::Title),
            mk_ind(&w_disjoint, 32, BarrierBefore::Title),
        ];
        let passes_indep = [Pass::Compute(&disps_indep)];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_indep,
                signals: &[(&done, 1)],
            },
        )
        .expect("3-wave hoisted submit");
        assert!(m.wait(&done, 1, 5000), "3-wave hoisted submit timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        assert_eq!(
            m.gate_dispatches() - gates_before,
            1,
            "3 independent indirect compute waves must hoist into 1 single pass-start gate dispatch"
        );

        // 2. Dependent wave: Wave 0 writes arg_buf[0..64), Wave 1 reads arg_buf[16..28) ->
        //    Wave 0 hoists (1 pass-start gate), Wave 1 CANNOT hoist (1 per-wave gate) => 2 total!
        let gates_dep_before = m.gate_dispatches();
        let disps_dep = [
            mk_ind(&w_overlap, 0, BarrierBefore::None),
            mk_ind(&w_disjoint, 16, BarrierBefore::Title),
        ];
        let passes_dep = [Pass::Compute(&disps_dep)];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_dep,
                signals: &[(&done, 2)],
            },
        )
        .expect("dependent indirect submit");
        assert!(m.wait(&done, 2, 5000), "dependent indirect submit timed out");
        assert_eq!(
            m.gate_dispatches() - gates_dep_before,
            2,
            "wave whose indirect arg buffer overlaps an earlier write must NOT hoist (2 gate dispatches)"
        );
    }

    #[test]
    fn ensure_extra_allocations_with_gate_commits_while_holding_residency_gate_without_reentrant_lock() {
        use crate::resources::{Format, ResourceBackend as _, TextureDesc};
        use std::sync::mpsc;

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m = Metal::new().expect("Metal").with_heap_sets();
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4Queue");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        desc.render_target = true;
        let rt = m.create_texture(&desc).expect("rt");
        let pool_ids = m.pool_set_ids.borrow();

        let mut cold = crate::gfx::Mtl4TransientCollector::new();
        m4.with_extra_ids(|extra_ids| cold.push_tex(&rt, &pool_ids, extra_ids));
        assert_eq!(cold.extra_allocs_len(), 1);

        // Hold a RESIDENCY.changes() read guard AND queue a pending writer on RESIDENCY (exactly
        // the shutdown race with `RESIDENCY.stop()`). Any reentrant `RESIDENCY.changes()` read
        // lock inside `ensure_extra_allocations_with_gate` would self-deadlock on macOS.
        let gate = crate::gfx::RESIDENCY
            .changes()
            .expect("residency gate active");
        let (writer_started_tx, writer_started_rx) = mpsc::channel();
        let (writer_done_tx, writer_done_rx) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            writer_started_tx.send(()).unwrap();
            let _w = crate::gfx::RESIDENCY.write_lock_for_test();
            writer_done_tx.send(()).unwrap();
        });
        writer_started_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));

        m4.ensure_extra_allocations_with_gate(cold.extra_allocs(), &gate);
        assert_eq!(m4.extra_set_commits(), 1);
        assert_eq!(m4.extra_set_live_len(), 1);

        drop(gate);
        writer_done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("queued writer must acquire lock once read guard drops");
        writer.join().unwrap();
    }

    #[test]
    fn owed_fills_caps_watchdog_idle_and_max_age_deadlines() {
        use std::time::Duration;

        // Without owed_fills: base wait and OPEN_BATCH_MAX_AGE_US apply unchanged.
        let (w_plain, age_plain) =
            effective_batch_deadlines(false, DEFAULT_BATCH_WAIT_US, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_plain, Duration::from_micros(DEFAULT_BATCH_WAIT_US));
        assert_eq!(age_plain, Duration::from_micros(OPEN_BATCH_MAX_AGE_US));

        // With owed_fills: idle/max-age stay strictly tighter than base deadlines for raw
        // CPU spin-loop safety, while wide enough (>= 2 ms / >= 8 ms) to avoid mid-frame splits.
        let (w_fill, age_fill) =
            effective_batch_deadlines(true, DEFAULT_BATCH_WAIT_US, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_fill, Duration::from_micros(OPEN_BATCH_OWED_FILL_WAIT_US));
        assert_eq!(
            age_fill,
            Duration::from_micros(OPEN_BATCH_OWED_FILL_MAX_AGE_US)
        );
        assert!(OPEN_BATCH_OWED_FILL_WAIT_US >= 400 && OPEN_BATCH_OWED_FILL_WAIT_US < DEFAULT_BATCH_WAIT_US);
        assert!(OPEN_BATCH_OWED_FILL_MAX_AGE_US >= 2_000 && OPEN_BATCH_OWED_FILL_MAX_AGE_US < OPEN_BATCH_MAX_AGE_US);

        // Smaller user override stays respected even with owed_fills.
        let (w_small, _) = effective_batch_deadlines(true, 250, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_small, Duration::from_micros(250));

        // Immediate flush (0 µs) stays 0 µs even with owed_fills.
        let (w_now, _) = effective_batch_deadlines(true, 0, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_now, Duration::ZERO);
    }

    #[test]
    fn mtl4_render_gate_hoist_batches_consecutive_passes_and_respects_barriers_and_uav() {
        use crate::backend::{ComputeBackend as _, HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::resources::{
            ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend as _, Pass,
            PassSubmission, RenderPass, ResourceBackend as _, TextureDesc, Topology,
        };
        use objc2_metal::{MTLPixelFormat, MTLRenderPipelineDescriptor};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct HoistGuard(Option<bool>);
        impl Drop for HoistGuard {
            fn drop(&mut self) {
                set_mtl4_hoist_render_gates_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let prev_hoist = FORCE_MTL4_HOIST_RENDER_GATES.with(|c| c.replace(Some(true)));
        let _hoist_guard = HoistGuard(prev_hoist);

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     vertex float4 v(uint id [[vertex_id]]) {\n\
                       float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n\
                       return float4(p[id % 3], 0, 1);\n\
                     }\n\
                     fragment float4 f() { return float4(0, 1, 0, 1); }",
                ),
                None,
            )
            .expect("msl");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
        pd.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pipe = crate::gfx::RenderPipeline::test_msl(
            dev.newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("render pso"),
        );

        let mk_rt = || {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            d.render_target = true;
            m.create_texture(&d).expect("rt")
        };
        let rt0 = mk_rt();
        let rt1 = mk_rt();
        let rt2 = mk_rt();
        let (ind_buf, ind_base) = m.host_buffer(4096).expect("ind_buf");
        // Write valid MTLDrawPrimitivesIndirectArguments: [vertexCount=3, instanceCount=1, vertexStart=0, baseInstance=0]
        for off in [0usize, 16, 32] {
            // SAFETY: fresh 4096-byte shared buffer, 4-byte aligned.
            unsafe {
                let p = ind_base.add(off).cast::<u32>();
                p.write(3);
                p.add(1).write(1);
                p.add(2).write(0);
                p.add(3).write(0);
            }
        }

        let clean_access = HeapAccess {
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
        let uav_range = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: true,
            pool_pairs: false,
        }];
        let uav_range_access = HeapAccess {
            ranges: &uav_range,
            ..clean_access
        };
        let untracked_uav_access = HeapAccess {
            untracked_writes: true,
            ..clean_access
        };

        #[allow(clippy::too_many_arguments)]
        fn mk_rp<'a>(
            pipe: &'a crate::gfx::RenderPipeline,
            ind_buf: &'a crate::metal::Buffer,
            ind_base: *mut u8,
            tex: &'a crate::gfx::Texture,
            arg_off: usize,
            access: HeapAccess<'a>,
            barrier_before: bool,
        ) -> RenderPass<'a, Metal> {
            RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: vec![Draw {
                    pipeline: pipe,
                    topology: Topology::Triangles,
                    state: DrawState::default(),
                    root: RootArgs::default(),
                    fragment_root: None,
                    object_root: None,
                    heaps: Heaps::default(),
                    heap_access: access,
                    resources: Vec::new(),
                    vertex_buffers: Vec::new(),
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    // SAFETY: `arg_off` is 0, 16, or 32 inside the 4096-byte `ind_buf`.
                    indirect: Some((ind_buf, unsafe { ind_base.add(arg_off).cast_const() })),
                    count: None,
                }],
                barrier_before,
                discard_color_mask: 0,
                discard_depth: false,
            }
        }

        // (a) 3 consecutive UAV-free indirect Pass::Render passes -> MUST hoist into 1 gate batch!
        let passes_3 = [
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt0, 0, clean_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt1, 16, clean_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt2, 32, clean_access, false)),
        ];
        assert_eq!(
            crate::gfx::mtl4_render_gate_hoist_run_end(&passes_3, 0),
            3,
            "3 consecutive UAV-free render passes must plan into one hoist run"
        );
        let m3_before = q.m3_submit_epoch();
        let gates_before = m.gate_dispatches();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_3,
                signals: &[(&done, 1)],
            },
        )
        .expect("3-pass hoisted render submit");
        assert!(m.wait(&done, 1, 5000), "3-pass hoisted render timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        assert_eq!(
            m.gate_dispatches() - gates_before,
            1,
            "3 consecutive UAV-free indirect render passes must hoist into 1 single gate dispatch"
        );

        // Positive control: disabling BAREMETAL_MTL4_HOIST_RENDER_GATES emits 3 separate gate dispatches.
        set_mtl4_hoist_render_gates_for_test(Some(false));
        let gates_off_before = m.gate_dispatches();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_3,
                signals: &[(&done, 2)],
            },
        )
        .expect("3-pass non-hoisted render submit");
        assert!(m.wait(&done, 2, 5000), "3-pass non-hoisted render timed out");
        assert_eq!(
            m.gate_dispatches() - gates_off_before,
            3,
            "non-hoisted path must emit 1 gate dispatch per indirect render pass"
        );
        set_mtl4_hoist_render_gates_for_test(Some(true));

        // (b) barrier_before on pass 1 starts a new run (never hoists past barrier_before):
        //     Run 1 = [pass 0], Run 2 = [pass 1, pass 2] -> 2 gate dispatches total.
        let passes_barrier = [
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt0, 0, clean_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt1, 16, clean_access, true)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt2, 32, clean_access, false)),
        ];
        assert_eq!(
            crate::gfx::mtl4_render_gate_hoist_run_end(&passes_barrier, 0),
            1,
            "barrier_before on pass 1 must stop run 0 before pass 1"
        );
        assert_eq!(
            crate::gfx::mtl4_render_gate_hoist_run_end(&passes_barrier, 1),
            3,
            "run starting at pass 1 (with barrier_before) still hoists pass 1 + pass 2"
        );
        let gates_bar_before = m.gate_dispatches();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_barrier,
                signals: &[(&done, 3)],
            },
        )
        .expect("barrier split render submit");
        assert!(m.wait(&done, 3, 5000), "barrier split render timed out");
        assert_eq!(
            m.gate_dispatches() - gates_bar_before,
            2,
            "barrier_before on pass 1 must split into 2 gate dispatches"
        );

        // (c1) Pass 1 writing a UAV via `ranges` terminates the run immediately after itself:
        //      Run 1 = [pass 0, pass 1], Run 2 = [pass 2] -> 2 gate dispatches total.
        let passes_uav_range = [
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt0, 0, clean_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt1, 16, uav_range_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt2, 32, clean_access, false)),
        ];
        assert_eq!(
            crate::gfx::mtl4_render_gate_hoist_run_end(&passes_uav_range, 0),
            2,
            "UAV range write on pass 1 must terminate run after pass 1 so pass 2 never hoists past it"
        );
        let gates_uav_before = m.gate_dispatches();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_uav_range,
                signals: &[(&done, 4)],
            },
        )
        .expect("UAV range split render submit");
        assert!(m.wait(&done, 4, 5000), "UAV range split render timed out");
        assert_eq!(
            m.gate_dispatches() - gates_uav_before,
            2,
            "UAV range write on pass 1 must split into 2 gate dispatches"
        );

        // (c2) Pass 1 writing a root UAV via `untracked_writes = true` ALSO terminates the run
        //      immediately after itself so pass 2 NEVER hoists past the root UAV write!
        let passes_uav_untracked = [
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt0, 0, clean_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt1, 16, untracked_uav_access, false)),
            Pass::Render(mk_rp(&pipe, &ind_buf, ind_base, &rt2, 32, clean_access, false)),
        ];
        assert_eq!(
            crate::gfx::mtl4_render_gate_hoist_run_end(&passes_uav_untracked, 0),
            2,
            "untracked_writes on pass 1 must terminate run after pass 1 so pass 2 never hoists past it"
        );
        let gates_untr_before = m.gate_dispatches();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_uav_untracked,
                signals: &[(&done, 5)],
            },
        )
        .expect("untracked UAV split render submit");
        assert!(m.wait(&done, 5, 5000), "untracked UAV split render timed out");
        assert_eq!(
            m.gate_dispatches() - gates_untr_before,
            2,
            "untracked_writes on pass 1 must split into 2 gate dispatches"
        );
    }

    #[test]
    fn mtl4_disjoint_render_passes_defer_barrier_while_same_root_barrier_before_and_uav_still_sync()
    {
        use crate::backend::{ComputeBackend as _, HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::resources::{
            BlitOp, ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend as _, Pass,
            PassSubmission, RenderPass, ResourceBackend as _, TextureDesc, Topology, ViewDesc,
        };
        use objc2_metal::{MTLPixelFormat, MTLRenderPipelineDescriptor};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct DisjointDeferGuard(Option<bool>);
        impl Drop for DisjointDeferGuard {
            fn drop(&mut self) {
                set_mtl4_render_disjoint_defer_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let prev_defer = FORCE_MTL4_RENDER_DISJOINT_DEFER.with(|c| c.replace(Some(true)));
        let _defer_guard = DisjointDeferGuard(prev_defer);

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     vertex float4 v(uint id [[vertex_id]]) {\n\
                       float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n\
                       return float4(p[id % 3], 0, 1);\n\
                     }\n\
                     fragment float4 f_red()   { return float4(1, 0, 0, 1); }\n\
                     fragment float4 f_green() { return float4(0, 1, 0, 1); }\n\
                     fragment float4 f_blue()  { return float4(0, 0, 1, 1); }",
                ),
                None,
            )
            .expect("msl");
        let mk_pipe = |frag_name: &str| {
            let pd = MTLRenderPipelineDescriptor::new();
            pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
            pd.setFragmentFunction(
                lib.newFunctionWithName(&NSString::from_str(frag_name))
                    .as_deref(),
            );
            unsafe {
                pd.colorAttachments()
                    .objectAtIndexedSubscript(0)
                    .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            }
            crate::gfx::RenderPipeline::test_msl(
                dev.newRenderPipelineStateWithDescriptor_error(&pd)
                    .expect("render pso"),
            )
        };
        let pipe_red = mk_pipe("f_red");
        let pipe_green = mk_pipe("f_green");
        let pipe_blue = mk_pipe("f_blue");

        let mk_rt = |mips: usize| {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            d.render_target = true;
            d.mips = mips;
            m.create_texture(&d).expect("rt")
        };
        let rt0 = mk_rt(2);
        let rt1 = mk_rt(1);
        let rt2 = mk_rt(1);
        // Child view via `newTextureViewWithPixelFormat_textureType_levels_slices` targeting mip 0
        // of `rt0`: distinct `MTLTexture` object, identical root pointer via `attachment_key(t).0`.
        let rt0_child = m
            .create_texture_view(
                &rt0,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("rt0 child view");
        assert!(
            m.is_texture_view_of(&rt0_child, &rt0),
            "rt0_child must be a real Metal child texture view of rt0"
        );
        assert_eq!(
            crate::gfx::attachment_key(&rt0_child).0,
            crate::gfx::attachment_key(&rt0).0,
            "rt0_child must share rt0's root texture pointer"
        );

        let (rb_buf, rb_base) = m.host_buffer(256).expect("readback buffer");
        let read_rgba = |offset: usize| -> Vec<[u8; 4]> {
            // SAFETY: `rb_buf` is a 256-byte shared buffer synchronized by `m.wait(&done, ...)`.
            let slice = unsafe { std::slice::from_raw_parts(rb_base.add(offset), 64) };
            slice
                .chunks_exact(4)
                .map(|c| [c[0], c[1], c[2], c[3]])
                .collect()
        };

        let clean_access = HeapAccess {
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
        let uav_range = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: true,
            pool_pairs: false,
        }];
        let uav_range_access = HeapAccess {
            ranges: &uav_range,
            ..clean_access
        };
        let untracked_uav_access = HeapAccess {
            untracked_writes: true,
            ..clean_access
        };

        fn mk_rp<'a>(
            pipe: &'a crate::gfx::RenderPipeline,
            tex: &'a crate::gfx::Texture,
            access: HeapAccess<'a>,
            barrier_before: bool,
        ) -> RenderPass<'a, Metal> {
            RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: vec![Draw {
                    pipeline: pipe,
                    topology: Topology::Triangles,
                    state: DrawState::default(),
                    root: RootArgs::default(),
                    fragment_root: None,
                    object_root: None,
                    heaps: Heaps::default(),
                    heap_access: access,
                    resources: Vec::new(),
                    vertex_buffers: Vec::new(),
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: None,
                    count: None,
                }],
                barrier_before,
                discard_color_mask: 0,
                discard_depth: false,
            }
        }

        // (a) 3 consecutive UAV-free render passes into 3 disjoint textures -> defer 2 barriers
        //     AND produce pixel-exact Red / Green / Blue in rt0 / rt1 / rt2!
        let m3_before = q.m3_submit_epoch();
        let defers_before = crate::gfx::mtl4_disjoint_render_defers();
        let passes_disjoint = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access, false)),
            Pass::Render(mk_rp(&pipe_green, &rt1, clean_access, false)),
            Pass::Render(mk_rp(&pipe_blue, &rt2, clean_access, false)),
            Pass::Blit(vec![
                BlitOp::CopyTextureToBuffer {
                    src: &rt0,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0, 0, 0],
                    size: [4, 4, 1],
                    dst: (&rb_buf, rb_base),
                    row_pitch: 16,
                    slice_pitch: 64,
                    len: 64,
                },
                BlitOp::CopyTextureToBuffer {
                    src: &rt1,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0, 0, 0],
                    size: [4, 4, 1],
                    // SAFETY: offset 64 is within the 256-byte `rb_buf`.
                    dst: (&rb_buf, unsafe { rb_base.add(64) }),
                    row_pitch: 16,
                    slice_pitch: 64,
                    len: 64,
                },
                BlitOp::CopyTextureToBuffer {
                    src: &rt2,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0, 0, 0],
                    size: [4, 4, 1],
                    // SAFETY: offset 128 is within the 256-byte `rb_buf`.
                    dst: (&rb_buf, unsafe { rb_base.add(128) }),
                    row_pitch: 16,
                    slice_pitch: 64,
                    len: 64,
                },
            ]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_disjoint,
                signals: &[(&done, 1)],
            },
        )
        .expect("3-pass disjoint render submit");
        assert!(m.wait(&done, 1, 5000), "3-pass disjoint render timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_before,
            2,
            "3 consecutive disjoint UAV-free render passes must defer exactly 2 inter-pass barriers"
        );
        assert_eq!(read_rgba(0), vec![[255, 0, 0, 255]; 16], "rt0 must be pixel-exact Red");
        assert_eq!(read_rgba(64), vec![[0, 255, 0, 255]; 16], "rt1 must be pixel-exact Green");
        assert_eq!(read_rgba(128), vec![[0, 0, 255, 255]; 16], "rt2 must be pixel-exact Blue");

        // Positive control: disabling BAREMETAL_MTL4_RENDER_DISJOINT_DEFER defers 0 barriers.
        set_mtl4_render_disjoint_defer_for_test(Some(false));
        let defers_off_before = crate::gfx::mtl4_disjoint_render_defers();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_disjoint,
                signals: &[(&done, 2)],
            },
        )
        .expect("3-pass disjoint defer-off submit");
        assert!(m.wait(&done, 2, 5000), "3-pass disjoint defer-off timed out");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_off_before,
            0,
            "disabling BAREMETAL_MTL4_RENDER_DISJOINT_DEFER must defer 0 barriers"
        );
        set_mtl4_render_disjoint_defer_for_test(Some(true));

        // (b1) 2 consecutive passes targeting the SAME root texture (`rt0` -> `rt0`):
        //      0 defers (fail closed!) and pixel-exact final color (Blue).
        let defers_same_before = crate::gfx::mtl4_disjoint_render_defers();
        let passes_same_root = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access, false)),
            Pass::Render(mk_rp(&pipe_blue, &rt0, clean_access, false)),
            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                src: &rt0,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [4, 4, 1],
                dst: (&rb_buf, rb_base),
                row_pitch: 16,
                slice_pitch: 64,
                len: 64,
            }]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_same_root,
                signals: &[(&done, 3)],
            },
        )
        .expect("same-root render submit");
        assert!(m.wait(&done, 3, 5000), "same-root render timed out");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_same_before,
            0,
            "same root texture must fail closed with 0 deferred barriers"
        );
        assert_eq!(
            read_rgba(0),
            vec![[0, 0, 255, 255]; 16],
            "same-root overwrite must render pixel-exact final Blue"
        );

        // (b2) 2 consecutive passes targeting `rt0` then its `newTextureViewWithPixelFormat` child
        //      view `rt0_child`: 0 defers (fail closed!) and pixel-exact final color (Green).
        let defers_child_before = crate::gfx::mtl4_disjoint_render_defers();
        let passes_child_view = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access, false)),
            Pass::Render(mk_rp(&pipe_green, &rt0_child, clean_access, false)),
            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                src: &rt0,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [4, 4, 1],
                dst: (&rb_buf, rb_base),
                row_pitch: 16,
                slice_pitch: 64,
                len: 64,
            }]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_child_view,
                signals: &[(&done, 4)],
            },
        )
        .expect("child-view same-root render submit");
        assert!(m.wait(&done, 4, 5000), "child-view same-root render timed out");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_child_before,
            0,
            "child view sharing root MTLTexture must fail closed with 0 deferred barriers"
        );
        assert_eq!(
            read_rgba(0),
            vec![[0, 255, 0, 255]; 16],
            "child-view overwrite must render pixel-exact final Green"
        );

        // (c1) `rp.barrier_before = true` on pass 1 of disjoint targets -> 0 defers (fail closed!).
        let defers_bar_before = crate::gfx::mtl4_disjoint_render_defers();
        let passes_barrier = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access, false)),
            Pass::Render(mk_rp(&pipe_green, &rt1, clean_access, true)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_barrier,
                signals: &[(&done, 5)],
            },
        )
        .expect("barrier_before render submit");
        assert!(m.wait(&done, 5, 5000), "barrier_before render timed out");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_bar_before,
            0,
            "rp.barrier_before = true must fail closed with 0 deferred barriers"
        );

        // (c2) `writes_uav = true` (range UAV write on pass 1) -> 0 defers (fail closed!).
        let defers_uav_before = crate::gfx::mtl4_disjoint_render_defers();
        let passes_uav_pass1 = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access, false)),
            Pass::Render(mk_rp(&pipe_green, &rt1, uav_range_access, false)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_uav_pass1,
                signals: &[(&done, 6)],
            },
        )
        .expect("uav pass1 render submit");
        assert!(m.wait(&done, 6, 5000), "uav pass1 render timed out");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_uav_before,
            0,
            "writes_uav on pass 1 must fail closed with 0 deferred barriers"
        );

        // (c3) `writes_uav = true` (untracked UAV write on pass 0) -> 0 defers on pass 1!
        let defers_uav0_before = crate::gfx::mtl4_disjoint_render_defers();
        let passes_uav_pass0 = [
            Pass::Render(mk_rp(&pipe_red, &rt0, untracked_uav_access, false)),
            Pass::Render(mk_rp(&pipe_green, &rt1, clean_access, false)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_uav_pass0,
                signals: &[(&done, 7)],
            },
        )
        .expect("uav pass0 render submit");
        assert!(m.wait(&done, 7, 5000), "uav pass0 render timed out");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_uav0_before,
            0,
            "writes_uav on pass 0 must prevent deferring pass 1 (0 deferred barriers)"
        );
    }

    #[test]
    fn mtl4_coalesced_same_queue_submissions_do_not_defer_render_barrier() {
        use crate::backend::{ComputeBackend as _, HeapAccess, Heaps, RootArgs};
        use crate::resources::{
            ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend as _, Pass,
            PassSubmission, RenderPass, ResourceBackend as _, TextureDesc, Topology,
        };
        use objc2_metal::{MTLPixelFormat, MTLRenderPipelineDescriptor};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct DisjointDeferGuard(Option<bool>);
        impl Drop for DisjointDeferGuard {
            fn drop(&mut self) {
                set_mtl4_render_disjoint_defer_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let prev_defer = FORCE_MTL4_RENDER_DISJOINT_DEFER.with(|c| c.replace(Some(true)));
        let _defer_guard = DisjointDeferGuard(prev_defer);

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     vertex float4 v(uint id [[vertex_id]]) {\n\
                       float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n\
                       return float4(p[id % 3], 0, 1);\n\
                     }\n\
                     fragment float4 f_red() { return float4(1, 0, 0, 1); }",
                ),
                None,
            )
            .expect("msl");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
        pd.setFragmentFunction(
            lib.newFunctionWithName(&NSString::from_str("f_red"))
                .as_deref(),
        );
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pipe_red = crate::gfx::RenderPipeline::test_msl(
            dev.newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("render pso"),
        );

        let mk_rt = || {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            d.render_target = true;
            m.create_texture(&d).expect("rt")
        };
        let rt0 = mk_rt();
        let rt1 = mk_rt();
        let clean_access = HeapAccess {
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
        fn mk_rp<'a>(
            pipe: &'a crate::gfx::RenderPipeline,
            tex: &'a crate::gfx::Texture,
            access: HeapAccess<'a>,
        ) -> RenderPass<'a, Metal> {
            RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: vec![Draw {
                    pipeline: pipe,
                    topology: Topology::Triangles,
                    state: DrawState::default(),
                    root: RootArgs::default(),
                    fragment_root: None,
                    object_root: None,
                    heaps: Heaps::default(),
                    heap_access: access,
                    resources: Vec::new(),
                    vertex_buffers: Vec::new(),
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: None,
                    count: None,
                }],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }
        }

        // Positive control: two disjoint render passes in ONE submission defer 1 barrier.
        let m3_before = q.m3_submit_epoch();
        let defers_pos = crate::gfx::mtl4_disjoint_render_defers();
        let passes_pos = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access)),
            Pass::Render(mk_rp(&pipe_red, &rt1, clean_access)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_pos,
                signals: &[(&done, 1)],
            },
        )
        .expect("positive control submit");
        assert!(m.wait(&done, 1, 5000), "positive control timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_pos,
            1,
            "same-submission disjoint render passes must defer 1 barrier"
        );

        // Two consecutive same-queue submissions coalesced into ONE OpenBatch MUST NOT
        // defer Submission 2's initial render barrier (`defers == 0`).
        let subs_before = submissions();
        let defers_p03 = crate::gfx::mtl4_disjoint_render_defers();
        let sub1 = [Pass::Render(mk_rp(&pipe_red, &rt0, clean_access))];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &sub1,
                signals: &[],
            },
        )
        .expect("coalesced sub 1");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "submission 1 must stay open in OpenBatch"
        );
        let sub2 = [Pass::Render(mk_rp(&pipe_red, &rt1, clean_access))];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &sub2,
                signals: &[(&done, 2)],
            },
        )
        .expect("coalesced sub 2");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "submission 2 must coalesce into the same OpenBatch"
        );
        assert_eq!(
            submissions(),
            subs_before,
            "both submissions must remain coalesced inside one uncommitted OpenBatch"
        );
        assert!(m.wait(&done, 2, 5000), "coalesced batch timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_p03,
            0,
            "coalesced submission 2 must NOT defer its initial render barrier"
        );
    }

    #[test]
    fn mtl4_zero_group_compute_barrier_prevents_disjoint_render_defer() {
        use crate::backend::{
            BarrierBefore, ComputeBackend as _, Dispatch, HeapAccess, Heaps, RootArgs,
        };
        use crate::resources::{
            ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend as _, Pass,
            PassSubmission, RenderPass, ResourceBackend as _, TextureDesc, Topology,
        };
        use objc2_metal::{MTLPixelFormat, MTLRenderPipelineDescriptor};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct DisjointDeferGuard(Option<bool>);
        impl Drop for DisjointDeferGuard {
            fn drop(&mut self) {
                set_mtl4_render_disjoint_defer_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let prev_defer = FORCE_MTL4_RENDER_DISJOINT_DEFER.with(|c| c.replace(Some(true)));
        let _defer_guard = DisjointDeferGuard(prev_defer);

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     vertex float4 v(uint id [[vertex_id]]) {\n\
                       float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n\
                       return float4(p[id % 3], 0, 1);\n\
                     }\n\
                     fragment float4 f_red() { return float4(1, 0, 0, 1); }\n\
                     kernel void noop() {}",
                ),
                None,
            )
            .expect("msl");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
        pd.setFragmentFunction(
            lib.newFunctionWithName(&NSString::from_str("f_red"))
                .as_deref(),
        );
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pipe_red = crate::gfx::RenderPipeline::test_msl(
            dev.newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("render pso"),
        );
        let noop_fn = lib
            .newFunctionWithName(&NSString::from_str("noop"))
            .expect("noop");
        let compute_pipe = crate::metal::Pipeline(
            dev.newComputePipelineStateWithFunction_error(&noop_fn)
                .expect("compute pso"),
            None,
            true,
            false,
            None,
        );

        let mk_rt = || {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            d.render_target = true;
            m.create_texture(&d).expect("rt")
        };
        let rt0 = mk_rt();
        let rt1 = mk_rt();
        let clean_access = HeapAccess {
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
        fn mk_rp<'a>(
            pipe: &'a crate::gfx::RenderPipeline,
            tex: &'a crate::gfx::Texture,
            access: HeapAccess<'a>,
        ) -> RenderPass<'a, Metal> {
            RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: vec![Draw {
                    pipeline: pipe,
                    topology: Topology::Triangles,
                    state: DrawState::default(),
                    root: RootArgs::default(),
                    fragment_root: None,
                    object_root: None,
                    heaps: Heaps::default(),
                    heap_access: access,
                    resources: Vec::new(),
                    vertex_buffers: Vec::new(),
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: None,
                    count: None,
                }],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }
        }

        let m3_before = q.m3_submit_epoch();
        let defers_p04 = crate::gfx::mtl4_disjoint_render_defers();
        let zero_group_disp = [Dispatch {
            pipeline: &compute_pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: clean_access,
            root_heap_views: None,
            groups: [0, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Title,
        }];
        let passes_p04 = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access)),
            Pass::Compute(&zero_group_disp),
            Pass::Render(mk_rp(&pipe_red, &rt1, clean_access)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_p04,
                signals: &[(&done, 1)],
            },
        )
        .expect("p04 submit");
        assert!(m.wait(&done, 1, 5000), "p04 timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_p04,
            0,
            "0-group compute dispatch with barrier_before=Title must prevent deferring rt1"
        );
    }

    #[test]
    fn mtl4_heap_placed_attachment_fails_closed_for_disjoint_render_defer() {
        use crate::backend::{ComputeBackend as _, HeapAccess, Heaps, RootArgs};
        use crate::resources::{
            ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend as _, Pass,
            PassSubmission, RenderPass, ResourceBackend as _, TextureDesc, Topology,
        };
        use objc2_metal::{
            MTLDevice as _, MTLHeap as _, MTLHeapDescriptor, MTLPixelFormat,
            MTLRenderPipelineDescriptor, MTLResource, MTLStorageMode, MTLTextureDescriptor,
            MTLTextureType, MTLTextureUsage,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct DisjointDeferGuard(Option<bool>);
        impl Drop for DisjointDeferGuard {
            fn drop(&mut self) {
                set_mtl4_render_disjoint_defer_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let prev_defer = FORCE_MTL4_RENDER_DISJOINT_DEFER.with(|c| c.replace(Some(true)));
        let _defer_guard = DisjointDeferGuard(prev_defer);

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     vertex float4 v(uint id [[vertex_id]]) {\n\
                       float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n\
                       return float4(p[id % 3], 0, 1);\n\
                     }\n\
                     fragment float4 f_red() { return float4(1, 0, 0, 1); }",
                ),
                None,
            )
            .expect("msl");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
        pd.setFragmentFunction(
            lib.newFunctionWithName(&NSString::from_str("f_red"))
                .as_deref(),
        );
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pipe_red = crate::gfx::RenderPipeline::test_msl(
            dev.newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("render pso"),
        );

        let mk_rt = || {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            d.render_target = true;
            m.create_texture(&d).expect("rt")
        };
        let rt0 = mk_rt();
        let rt1 = mk_rt();
        let clean_access = HeapAccess {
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
        fn mk_rp<'a>(
            pipe: &'a crate::gfx::RenderPipeline,
            tex: &'a crate::gfx::Texture,
            access: HeapAccess<'a>,
        ) -> RenderPass<'a, Metal> {
            RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: vec![Draw {
                    pipeline: pipe,
                    topology: Topology::Triangles,
                    state: DrawState::default(),
                    root: RootArgs::default(),
                    fragment_root: None,
                    object_root: None,
                    heaps: Heaps::default(),
                    heap_access: access,
                    resources: Vec::new(),
                    vertex_buffers: Vec::new(),
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: None,
                    count: None,
                }],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }
        }

        let hd = MTLHeapDescriptor::new();
        hd.setSize(1 << 20);
        hd.setStorageMode(MTLStorageMode::Private);
        let mtl_heap = dev
            .newHeapWithDescriptor(&hd)
            .expect("MTLHeap for aliasable attachment test");
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: plain size properties of a fresh descriptor.
        unsafe {
            td.setWidth(4);
            td.setHeight(4);
            td.setMipmapLevelCount(1);
        }
        td.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        td.setStorageMode(MTLStorageMode::Private);
        let placed = mtl_heap
            .newTextureWithDescriptor(&td)
            .expect("heap-placed render target");
        assert!(
            MTLResource::heap(&*placed).is_some(),
            "placed texture must report a backing MTLHeap"
        );
        let heap_rt = crate::gfx::Texture::from_raw_for_test(placed, Format::Rgba8Unorm);

        let m3_before = q.m3_submit_epoch();
        let defers_p11_a = crate::gfx::mtl4_disjoint_render_defers();
        let passes_p11_a = [
            Pass::Render(mk_rp(&pipe_red, &rt0, clean_access)),
            Pass::Render(mk_rp(&pipe_red, &heap_rt, clean_access)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_p11_a,
                signals: &[(&done, 1)],
            },
        )
        .expect("p11 pass1 heap_rt submit");
        assert!(m.wait(&done, 1, 5000), "p11 pass1 heap_rt timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_p11_a,
            0,
            "heap-placed attachment on pass 1 must fail closed with 0 deferred barriers"
        );

        let defers_p11_b = crate::gfx::mtl4_disjoint_render_defers();
        let passes_p11_b = [
            Pass::Render(mk_rp(&pipe_red, &heap_rt, clean_access)),
            Pass::Render(mk_rp(&pipe_red, &rt1, clean_access)),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes_p11_b,
                signals: &[(&done, 2)],
            },
        )
        .expect("p11 pass0 heap_rt submit");
        assert!(m.wait(&done, 2, 5000), "p11 pass0 heap_rt timed out");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        assert_eq!(
            crate::gfx::mtl4_disjoint_render_defers() - defers_p11_b,
            0,
            "heap-placed attachment on pass 0 must prevent deferring pass 1 (0 deferred barriers)"
        );
    }

    #[test]
    fn mtl4_open_batch_survives_1ms_prep_gap_with_owed_fills_and_midframe_completed_poll() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");
        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        // SAFETY: fresh 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x00, 64);
            std::ptr::write_bytes(b_base, 0x00, 64);
        }

        let subs0 = submissions();
        let flush_now0 = flush_reason_count(FlushReason::FlushNow);

        let f1 = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&a, a_base),
            len: 64,
            value: 0x5A,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &f1,
                signals: &[(&fence, 1)],
            },
        )
        .expect("fill 1");

        // Simulate sub-threshold mid-frame CPU prep (~300 µs < 500 µs owed-fill / poll threshold)
        // + active `completed(&fence)` polls: OpenBatch must stay open and merge `f2` into 1 CB.
        std::thread::sleep(std::time::Duration::from_micros(150));
        assert_eq!(m.completed(&fence), 0);
        std::thread::sleep(std::time::Duration::from_micros(150));
        assert_eq!(m.completed(&fence), 0);
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "OpenBatch with owed_fills must survive sub-threshold mid-frame prep + completed() poll"
        );
        assert_eq!(submissions(), subs0, "must not flush during sub-threshold mid-frame prep");

        let f2 = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&b, b_base),
            len: 64,
            value: 0xA5,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &f2,
                signals: &[(&fence, 2)],
            },
        )
        .expect("fill 2");
        assert!(q.5.borrow().as_ref().expect("mtl4").has_open_batch());
        assert_eq!(submissions(), subs0);

        assert!(flush_mtl4_open_batches_now() >= 1);
        assert_eq!(submissions(), subs0 + 1, "both fills must commit in 1 CB");
        assert!(
            flush_reason_count(FlushReason::FlushNow) > flush_now0,
            "FlushReason::FlushNow counter must increment"
        );
        assert!(m.wait(&fence, 2, 5000));
        // SAFETY: GPU finished fence=2.
        let out_a = unsafe { std::slice::from_raw_parts(a_base, 64) };
        let out_b = unsafe { std::slice::from_raw_parts(b_base, 64) };
        assert!(out_a.iter().all(|&x| x == 0x5A));
        assert!(out_b.iter().all(|&x| x == 0xA5));
    }

    #[test]
    fn mtl4_cross_queue_wait_flushes_only_producer_queue_and_preserves_unrelated_queue() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q_prod = m.create_queue().expect("q_prod");
        let q_unrel = m.create_queue().expect("q_unrel");
        let q_cons = m.create_queue().expect("q_cons");
        let f_prod = m.create_fence(0).expect("f_prod");
        let f_unrel = m.create_fence(0).expect("f_unrel");
        let f_cons = m.create_fence(0).expect("f_cons");

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        let (u, u_base) = m.host_buffer(64).expect("u");
        // SAFETY: fresh 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x00, 64);
            std::ptr::write_bytes(b_base, 0x00, 64);
            std::ptr::write_bytes(u_base, 0x00, 64);
        }

        let xq0 = flush_reason_count(FlushReason::CrossQueue);
        m.submit_passes(
            &q_prod,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Blit(vec![BlitOp::Fill {
                    dst: (&a, a_base),
                    len: 64,
                    value: 0x33,
                }])],
                signals: &[(&f_prod, 1)],
            },
        )
        .expect("prod");
        m.submit_passes(
            &q_unrel,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Blit(vec![BlitOp::Fill {
                    dst: (&u, u_base),
                    len: 64,
                    value: 0x77,
                }])],
                signals: &[(&f_unrel, 1)],
            },
        )
        .expect("unrel");
        assert!(q_prod.5.borrow().as_ref().expect("prod").has_open_batch());
        assert!(q_unrel.5.borrow().as_ref().expect("unrel").has_open_batch());

        // Consumer waits on `f_prod = 1`: MUST flush `q_prod`, MUST NOT flush `q_unrel`.
        m.submit_passes(
            &q_cons,
            &PassSubmission {
                waits: &[(&f_prod, 1)],
                passes: &[Pass::Blit(vec![BlitOp::Copy {
                    src: (&a, a_base),
                    dst: (&b, b_base),
                    len: 64,
                }])],
                signals: &[(&f_cons, 1)],
            },
        )
        .expect("cons");
        assert!(
            !q_prod.5.borrow().as_ref().expect("prod").has_open_batch(),
            "producer queue holding awaited event must flush immediately"
        );
        assert!(
            q_unrel.5.borrow().as_ref().expect("unrel").has_open_batch(),
            "unrelated queue's OpenBatch must stay coalesced across another queue's wait"
        );
        assert!(flush_reason_count(FlushReason::CrossQueue) > xq0);

        assert!(m.wait(&f_cons, 1, 5000));
        assert!(m.wait(&f_unrel, 1, 5000));
        // SAFETY: both fences landed.
        let out_b = unsafe { std::slice::from_raw_parts(b_base, 64) };
        let out_u = unsafe { std::slice::from_raw_parts(u_base, 64) };
        assert!(out_b.iter().all(|&x| x == 0x33));
        assert!(out_u.iter().all(|&x| x == 0x77));
    }

    #[test]
    fn mtl4_same_queue_committed_wait_stays_coalesced_without_splitting_open_batch() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("q");
        let ext_gate = m.create_fence(0).expect("ext_gate");
        let f_self = m.create_fence(0).expect("f_self");
        let f_done = m.create_fence(0).expect("f_done");

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        let (c, c_base) = m.host_buffer(64).expect("c");
        // SAFETY: fresh 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x00, 64);
            std::ptr::write_bytes(b_base, 0x00, 64);
            std::ptr::write_bytes(c_base, 0x00, 64);
        }

        // CB #1 on `q`: waits on unsignaled `ext_gate = 1`, fills `a`, signals `f_self = 1`, flushed.
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&ext_gate, 1)],
                passes: &[Pass::Blit(vec![BlitOp::Fill {
                    dst: (&a, a_base),
                    len: 64,
                    value: 0x6C,
                }])],
                signals: &[(&f_self, 1)],
            },
        )
        .expect("cb 1");
        assert!(flush_mtl4_open_batches_now() >= 1);

        // CB #2 open on `q` while CB #1 is STILL blocked on `ext_gate` (`f_self` not yet landed).
        let subs_after_cb1 = submissions();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Blit(vec![BlitOp::Copy {
                    src: (&a, a_base),
                    dst: (&b, b_base),
                    len: 64,
                }])],
                signals: &[],
            },
        )
        .expect("cb 2a");
        assert!(q.5.borrow().as_ref().expect("mtl4").has_open_batch());

        // Submit 2b waits on BOTH `ext_gate = 1` and `f_self = 1` (already committed on `q`!).
        // Must stay coalesced inside CB #2 with ZERO split!
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&ext_gate, 1), (&f_self, 1)],
                passes: &[Pass::Blit(vec![BlitOp::Copy {
                    src: (&b, b_base),
                    dst: (&c, c_base),
                    len: 64,
                }])],
                signals: &[(&f_done, 1)],
            },
        )
        .expect("cb 2b");
        assert!(
            q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "same-queue already-committed waits must not split OpenBatch"
        );
        assert_eq!(submissions(), subs_after_cb1, "no extra CB committed before flush");

        assert!(flush_mtl4_open_batches_now() >= 1);
        assert_eq!(submissions(), subs_after_cb1 + 1, "2a and 2b must merge into 1 CB");

        m.signal(&ext_gate, 1);
        assert!(m.wait(&f_done, 1, 5000));
        // SAFETY: GPU completed f_done=1.
        let out_c = unsafe { std::slice::from_raw_parts(c_base, 64) };
        assert!(out_c.iter().all(|&x| x == 0x6C), "c mismatch: {:?}", &out_c[..8]);
    }

    #[test]
    fn mtl4_standalone_zero_pass_wait_coalesces_with_following_work_into_single_cb() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let m = Metal::new().expect("Metal").with_heap_sets();
        let q_prod = m.create_queue().expect("q_prod");
        let q_cons = m.create_queue().expect("q_cons");
        let ext_gate = m.create_fence(0).expect("ext_gate");
        let f_prod = m.create_fence(0).expect("f_prod");
        let f_done = m.create_fence(0).expect("f_done");

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        // SAFETY: fresh 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0x00, 64);
            std::ptr::write_bytes(b_base, 0x00, 64);
        }

        // Producer queued behind `ext_gate = 1`, signaling `f_prod = 1`.
        m.submit_passes(
            &q_prod,
            &PassSubmission {
                waits: &[(&ext_gate, 1)],
                passes: &[Pass::Blit(vec![BlitOp::Fill {
                    dst: (&a, a_base),
                    len: 64,
                    value: 0x91,
                }])],
                signals: &[(&f_prod, 1)],
            },
        )
        .expect("prod");
        assert!(flush_mtl4_open_batches_now() >= 1);

        let subs_before = submissions();
        // 1. Standalone 0-pass Wait(f_prod = 1) on `q_cons` -> opens a wait-only OpenBatch (0 CBs).
        m.submit_passes(
            &q_cons,
            &PassSubmission {
                waits: &[(&f_prod, 1)],
                passes: &[],
                signals: &[],
            },
        )
        .expect("standalone zero-pass wait");
        assert!(
            q_cons.5.borrow().as_ref().expect("cons").has_open_batch(),
            "standalone 0-pass Wait must open a wait-only OpenBatch"
        );
        assert_eq!(submissions(), subs_before, "standalone Wait must not commit a dummy CB");

        // 2. Following Copy on `q_cons` appends straight into the wait-only OpenBatch.
        m.submit_passes(
            &q_cons,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Blit(vec![BlitOp::Copy {
                    src: (&a, a_base),
                    dst: (&b, b_base),
                    len: 64,
                }])],
                signals: &[(&f_done, 1)],
            },
        )
        .expect("following copy");
        assert!(q_cons.5.borrow().as_ref().expect("cons").has_open_batch());
        assert_eq!(submissions(), subs_before);

        assert!(flush_mtl4_open_batches_now() >= 1);
        assert_eq!(
            submissions(),
            subs_before + 1,
            "0-pass Wait + following Copy must commit as 1 single CB"
        );

        m.signal(&ext_gate, 1);
        assert!(m.wait(&f_done, 1, 5000));
        // SAFETY: GPU finished f_done=1.
        let out_b = unsafe { std::slice::from_raw_parts(b_base, 64) };
        assert!(out_b.iter().all(|&x| x == 0x91), "b mismatch: {:?}", &out_b[..8]);
    }

    /// Real Apple Silicon GPU proof for Task 2:
    /// 1. `MTL4FXTemporalScaler` creates via `MTL4Compiler`, encodes into a real `MTL4CommandBuffer`,
    ///    and produces non-zero upscaled output matching Metal 3 `MTLFXTemporalScaler`.
    /// 2. End-to-end `Metal::submit_passes` with `Pass::Upscale` (`replace: true`, `+Inf` color
    ///    texels sanitized, R32Uint/RGB9E5 primary `output` + companion `output2` UAV 1.20, plus
    ///    trailing `CopyTextureToBuffer` readback in the SAME CB) runs natively on BOTH sync and
    ///    async Metal 4 with **0 Metal 3 fallbacks**!
    #[test]
    fn mtl4_fx_temporal_scaler_upscales_and_copies_output2_zero_fallbacks() {
        use std::rc::Rc;
        use crate::backend::ComputeBackend as _;
        use crate::metalfx_temporal::{Mtl4TemporalScaler, TemporalDesc, TemporalFrame, TemporalScaler};
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc, UpscalePass,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        if !fx_temporal_supported(&dev) {
            eprintln!("skip: MTL4FXTemporalScaler unsupported on this GPU/OS");
            return;
        }
        let compiler = Mtl4Compiler::try_create(&dev).expect("MTL4Compiler");

        // --- Part 1: Direct MTL4FXTemporalScaler vs Metal 3 MTLFXTemporalScaler pixel parity ---
        const IN: [usize; 2] = [64, 36];
        const OUT: [usize; 2] = [96, 54];
        let desc = TemporalDesc {
            input: IN,
            output: OUT,
            color: MTLPixelFormat::RGBA16Float,
            depth: MTLPixelFormat::R32Float,
            motion: MTLPixelFormat::RG16Float,
            output_format: MTLPixelFormat::RGBA16Float,
            auto_exposure: false,
            reactive_mask_format: None,
        };
        let s4 = Mtl4TemporalScaler::new(&dev, &compiler, desc).expect("Mtl4TemporalScaler");
        let s3 = TemporalScaler::new(&dev, desc).expect("MTLFXTemporalScaler");

        let mk_tex = |fmt: MTLPixelFormat, [w, h]: [usize; 2], usage: MTLTextureUsage, storage: MTLStorageMode| {
            // SAFETY: valid positive 2D texture dimensions.
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    fmt, w, h, false,
                )
            };
            td.setStorageMode(storage);
            td.setUsage(usage);
            dev.newTextureWithDescriptor(&td).expect("texture")
        };
        let f16 = |v: f32| -> u16 { crate::gfx::metalfx_upscale::exposure_f16_bits(v) };
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = ((h >> 15) as u32) << 31;
            let exp = ((h >> 10) & 0x1f) as u32;
            let mant = (h & 0x3ff) as u32;
            let bits = match exp {
                0 if mant == 0 => sign,
                0 => return (if sign != 0 { -1.0 } else { 1.0 }) * mant as f32 * 2f32.powi(-24),
                31 => sign | 0x7f80_0000 | (mant << 13),
                _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
            };
            f32::from_bits(bits)
        };

        let color = mk_tex(
            MTLPixelFormat::RGBA16Float,
            IN,
            MTLTextureUsage::ShaderRead,
            MTLStorageMode::Shared,
        );
        let depth = mk_tex(
            MTLPixelFormat::R32Float,
            IN,
            MTLTextureUsage::ShaderRead,
            MTLStorageMode::Shared,
        );
        let motion = mk_tex(
            MTLPixelFormat::RG16Float,
            IN,
            MTLTextureUsage::ShaderRead,
            MTLStorageMode::Shared,
        );
        let exposure = mk_tex(
            MTLPixelFormat::R16Float,
            [1, 1],
            MTLTextureUsage::ShaderRead,
            MTLStorageMode::Shared,
        );
        let out4 = mk_tex(
            MTLPixelFormat::RGBA16Float,
            OUT,
            s4.usage()[3] | MTLTextureUsage::ShaderRead,
            MTLStorageMode::Private,
        );
        let out3 = mk_tex(
            MTLPixelFormat::RGBA16Float,
            OUT,
            s3.usage()[3] | MTLTextureUsage::ShaderRead,
            MTLStorageMode::Private,
        );

        let color_px: Vec<u16> = (0..IN[0] * IN[1])
            .flat_map(|_| [f16(0.25), f16(0.5), f16(0.75), f16(1.0)])
            .collect();
        let depth_px = vec![0.5f32; IN[0] * IN[1]];
        let motion_px = vec![0u16; IN[0] * IN[1] * 2];
        let exp_px = [f16(1.0)];
        let full_reg = |w, h| MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: w, height: h, depth: 1 },
        };
        // SAFETY: shared textures match exact byte layouts above.
        unsafe {
            color.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                full_reg(IN[0], IN[1]),
                0,
                std::ptr::NonNull::new(color_px.as_ptr().cast_mut().cast()).unwrap(),
                IN[0] * 8,
            );
            depth.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                full_reg(IN[0], IN[1]),
                0,
                std::ptr::NonNull::new(depth_px.as_ptr().cast_mut().cast()).unwrap(),
                IN[0] * 4,
            );
            motion.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                full_reg(IN[0], IN[1]),
                0,
                std::ptr::NonNull::new(motion_px.as_ptr().cast_mut().cast()).unwrap(),
                IN[0] * 4,
            );
            exposure.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                full_reg(1, 1),
                0,
                std::ptr::NonNull::new(exp_px.as_ptr().cast_mut().cast()).unwrap(),
                2,
            );
        }

        // Encode 4 jittered frames on Metal 3 `MTLFXTemporalScaler`.
        let q3 = dev.newCommandQueue().expect("m3 queue");
        for n in 0..4usize {
            let cb = q3.commandBuffer().expect("cb3");
            s3.encode(
                &cb,
                &TemporalFrame {
                    color: &color,
                    depth: &depth,
                    motion: &motion,
                    output: &out3,
                    exposure: Some(&exposure),
                    reactive: None,
                    jitter: [((n as f32 * 0.754_877_7).fract() - 0.5), ((n as f32 * 0.569_840_3).fract() - 0.5)],
                    motion_scale: [1.0, 1.0],
                    depth_reversed: true,
                    reset: n == 0,
                    fence: None,
                },
            )
            .expect("m3 encode");
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        }

        // Encode the exact same 4 jittered frames natively on Metal 4 `MTL4FXTemporalScaler`.
        let mut m4 = Mtl4QueueInner::try_create(&dev).expect("Mtl4QueueInner");
        let readback4 = dev
            .newBufferWithLength_options(OUT[0] * OUT[1] * 8, MTLResourceOptions::StorageModeShared)
            .expect("rb4");
        let readback3 = dev
            .newBufferWithLength_options(OUT[0] * OUT[1] * 8, MTLResourceOptions::StorageModeShared)
            .expect("rb3");
        {
            let allocs: Vec<ExtraAlloc> = [
                &color, &depth, &motion, &exposure, &out4,
            ]
            .into_iter()
            .map(|t| {
                let ptr = std::ptr::NonNull::from(ProtocolObject::from_ref(&**t));
                // SAFETY: `MTLTexture` is an `AnyObject`.
                let any: Retained<AnyObject> = unsafe { Retained::cast_unchecked(t.clone()) };
                (ptr, any, None)
            })
            .collect();
            m4.ensure_extra_allocations(&allocs);
            let rb_ptr = std::ptr::NonNull::from(ProtocolObject::from_ref(&*readback4));
            // SAFETY: `MTLBuffer` is an `AnyObject`.
            let rb_any: Retained<AnyObject> = unsafe { Retained::cast_unchecked(readback4.clone()) };
            m4.ensure_extra_allocations(&[(rb_ptr, rb_any, None)]);
        }
        let mut last_mark = 0;
        for n in 0..4usize {
            let mark = m4.begin_cb().expect("begin_cb");
            let cb_raw = m4.active_cb_raw().expect("cb_raw");
            s4.encode_on_mtl4_cb(
                cb_raw,
                &TemporalFrame {
                    color: &color,
                    depth: &depth,
                    motion: &motion,
                    output: &out4,
                    exposure: Some(&exposure),
                    reactive: None,
                    jitter: [((n as f32 * 0.754_877_7).fract() - 0.5), ((n as f32 * 0.569_840_3).fract() - 0.5)],
                    motion_scale: [1.0, 1.0],
                    depth_reversed: true,
                    reset: n == 0,
                    fence: None,
                },
            )
            .expect("m4 scaler encode");
            let enc = m4.open_compute_encoder().expect("post copy enc");
            Mtl4Queue::barrier_after_queue_aliasing(enc, STAGE_ALL_WITH_ML, STAGE_ALL_UNIFIED);
            if n == 3 {
                // SAFETY: live compute encoder + validated private texture -> shared buffer copy.
                unsafe {
                    let e = &*(enc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>);
                    e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        &out4,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: OUT[0], height: OUT[1], depth: 1 },
                        &readback4,
                        0,
                        OUT[0] * 8,
                        OUT[0] * OUT[1] * 8,
                        MTLBlitOption::None,
                    );
                }
            }
            m4.end_and_commit(enc, mark);
            last_mark = mark;
        }
        wait_mark(&m4, last_mark);

        // Read back Metal 3 output too.
        {
            let cb = q3.commandBuffer().expect("cb3 rb");
            let blit = cb.blitCommandEncoder().expect("blit3");
            // SAFETY: validated texture -> buffer copy.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &out3,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width: OUT[0], height: OUT[1], depth: 1 },
                    &readback3,
                    0,
                    OUT[0] * 8,
                    OUT[0] * OUT[1] * 8,
                );
            }
            blit.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }
        // SAFETY: Metal 4 GPU queue completed `last_mark`.
        let px4 = unsafe {
            std::slice::from_raw_parts(readback4.contents().as_ptr().cast::<u16>(), OUT[0] * OUT[1] * 4)
        };
        // SAFETY: Metal 3 GPU queue completed `waitUntilCompleted`.
        let px3 = unsafe {
            std::slice::from_raw_parts(readback3.contents().as_ptr().cast::<u16>(), OUT[0] * OUT[1] * 4)
        };
        let mut max_diff = 0.0f32;
        for (idx, (p4, p3)) in px4
            .as_chunks::<4>()
            .0
            .iter()
            .zip(px3.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let c4 = [f16_to_f32(p4[0]), f16_to_f32(p4[1]), f16_to_f32(p4[2])];
            let c3 = [f16_to_f32(p3[0]), f16_to_f32(p3[1]), f16_to_f32(p3[2])];
            for ch in 0..3 {
                let want = [0.25f32, 0.5, 0.75][ch];
                assert!(
                    (c4[ch] - want).abs() < 0.03,
                    "MTL4FX pixel {idx} ch {ch}: got {} want {want}",
                    c4[ch]
                );
                max_diff = max_diff.max((c4[ch] - c3[ch]).abs());
            }
        }
        assert!(
            max_diff < 0.02,
            "MTL4FXTemporalScaler output diverged from MTLFXTemporalScaler: max_diff={max_diff}"
        );

        // --- Part 2: End-to-end `Metal::submit_passes` (`6-mfx` R32Uint output + output2) on BOTH sync & async Metal 4 ---
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let grey9e5 = |v: f32| -> u32 {
            let m = (v * 512.0).round().min(511.0) as u32;
            m | (m << 9) | (m << 18) | (15 << 27)
        };
        let red9e5 = |w: u32| -> f32 {
            (w & 0x1ff) as f32 * 2f32.powi((w >> 27) as i32 - 24)
        };
        for &is_async in &[false, true] {
            let prev_async = crate::gfx::async_encode::set_async_encode_for_test(Some(is_async));
            let m = Metal::new().expect("Metal").with_heap_sets();
            let q = m.create_queue().expect("queue");
            let done = m.create_fence(0).expect("fence");

            let grey_px = [0x3800u16, 0x3800, 0x3800, 0x3c00]
                .map(u16::to_le_bytes)
                .concat();
            let mut color_bytes = grey_px.repeat(IN[0] * IN[1]);
            // Inject +Inf texels to prove Metal 4 `sanitize_color` runs cleanly before MTL4FX.
            for k in 0..8 {
                let at = (k * 97 * 8) % color_bytes.len();
                color_bytes[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
            }
            let mk_host_tex = |fmt: Format, [w, h]: [usize; 2], bytes: &[u8]| -> Rc<crate::gfx::Texture> {
                let t = m.create_texture(&TextureDesc::d2(fmt, w, h)).expect("tex");
                m.upload_texture(&t, 0, 0, bytes, bytes.len() / h, bytes.len());
                Rc::new(t)
            };
            let color_t = mk_host_tex(Format::Rgba16Float, IN, &color_bytes);
            let depth_t = mk_host_tex(Format::R32Float, IN, &vec![0u8; IN[0] * IN[1] * 4]);
            let motion_t = mk_host_tex(Format::Rg16Float, IN, &vec![0u8; IN[0] * IN[1] * 4]);
            let out1_t = mk_host_tex(
                Format::R32Uint,
                OUT,
                &grey9e5(0.125).to_le_bytes().repeat(OUT[0] * OUT[1]),
            );
            let out2_t = mk_host_tex(Format::R32Uint, OUT, &vec![0u8; OUT[0] * OUT[1] * 4]);
            let scratch_rt = m
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
                .expect("scratch_rt");

            let rb_len = OUT[0] * OUT[1] * 4;
            let (rb1, rb1_base) = m.host_buffer(rb_len).expect("rb1");
            let (rb2, rb2_base) = m.host_buffer(rb_len).expect("rb2");
            // SAFETY: fresh shared readback buffers.
            unsafe {
                std::ptr::write_bytes(rb1_base, 0, rb_len);
                std::ptr::write_bytes(rb2_base, 0, rb_len);
            }

            let up = UpscalePass {
                color: color_t,
                depth: depth_t,
                motion: motion_t,
                output: out1_t.clone(),
                output2: Some(out2_t.clone()),
                jitter: [0.25, -0.25],
                exposure: 1.0,
                reset: true,
                replace: true,
                left_out: false,
                capture_only: false,
            };

            let fb_before = fallbacks();
            let subs_before = submissions();
            let m3_before = q.m3_submit_epoch();
            let passes = [
                Pass::Render(RenderPass {
                    color: vec![ColorTarget {
                        texture: &scratch_rt,
                        clear: Some([0.2, 0.4, 0.6, 1.0]),
                    }],
                    depth: None,
                    draws: Vec::new(),
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                }),
                Pass::Upscale(&up),
                Pass::Blit(vec![
                    BlitOp::CopyTextureToBuffer {
                        src: &*out1_t,
                        src_mip: 0,
                        src_slice: 0,
                        src_origin: [0, 0, 0],
                        size: [OUT[0], OUT[1], 1],
                        dst: (&rb1, rb1_base),
                        len: rb_len,
                        row_pitch: OUT[0] * 4,
                        slice_pitch: rb_len,
                    },
                    BlitOp::CopyTextureToBuffer {
                        src: &*out2_t,
                        src_mip: 0,
                        src_slice: 0,
                        src_origin: [0, 0, 0],
                        size: [OUT[0], OUT[1], 1],
                        dst: (&rb2, rb2_base),
                        len: rb_len,
                        row_pitch: OUT[0] * 4,
                        slice_pitch: rb_len,
                    },
                ]),
            ];
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: &[(&done, 1)],
                },
            )
            .expect("mtl4 upscale submit");
            if is_async {
                crate::gfx::async_encode::drain();
            }
            flush_mtl4_open_batches_now();
            assert!(m.wait(&done, 1, 5000), "is_async={is_async} timed out");
            assert_eq!(
                fallbacks(),
                fb_before,
                "is_async={is_async}: native MTL4FXTemporalScaler must have 0 Metal 3 fallbacks"
            );
            assert_eq!(
                q.m3_submit_epoch(),
                m3_before,
                "is_async={is_async}: must stay on Metal 4 queue (0 M3 epochs)"
            );
            assert!(
                submissions() > subs_before,
                "is_async={is_async}: must commit at least one Metal 4 CB"
            );
            assert!(crate::gfx::metalfx_upscale::running());

            // SAFETY: GPU completed `done = 1` for primary readback buffer.
            let w1 = unsafe { std::slice::from_raw_parts(rb1_base.cast::<u32>(), OUT[0] * OUT[1]) };
            // SAFETY: GPU completed `done = 1` for companion output2 readback buffer.
            let w2 = unsafe { std::slice::from_raw_parts(rb2_base.cast::<u32>(), OUT[0] * OUT[1]) };
            // 8 injected +Inf texels are clamped to 65408.0 by `sanitize_color` (producing local
            // bright filter taps without blacking out or NaN-poisoning the image); >98% of pixels
            // must be exact 0.5 grey and 0 pixels may be black or non-finite.
            let grey1 = w1
                .iter()
                .filter(|&&w| (red9e5(w) - 0.5).abs() <= 0.02)
                .count();
            let non_finite_or_black = w1
                .iter()
                .filter(|&&w| {
                    let r = red9e5(w);
                    !r.is_finite() || r == 0.0
                })
                .count();
            assert_eq!(
                non_finite_or_black, 0,
                "is_async={is_async}: sanitize + MTL4FX must produce 0 black/non-finite texels"
            );
            assert!(
                grey1 * 100 >= w1.len() * 98,
                "is_async={is_async}: only {grey1}/{} pixels matched 0.5 grey",
                w1.len()
            );
            assert_eq!(
                w1, w2,
                "is_async={is_async}: companion output2 must match primary output bit-for-bit"
            );
            crate::gfx::async_encode::set_async_encode_for_test(prev_async);
        }
    }

    #[test]
    fn mtl4_poisoned_queue_recreates_after_consecutive_zero_ms_failures_and_executes_cleanly() {
        let Ok(m) = Metal::new() else {
            return;
        };
        let Some(mut inner) = Mtl4QueueInner::try_create(&m.dev) else {
            return;
        };
        let orig_raw = inner.queue_raw;
        // 1 failure does not trigger recreation yet.
        inner.consecutive_zero_fails.store(1, Ordering::Release);
        assert!(!inner.recover_poisoned_queue_if_needed());
        assert_eq!(inner.queue_raw, orig_raw);

        // >= 2 consecutive 0ms failures triggers fresh MTL4CommandQueue recreation in begin_cb.
        inner.consecutive_zero_fails.store(2, Ordering::Release);
        let mark = inner.begin_cb().expect("begin_cb after poisoned recovery");
        assert_ne!(
            inner.queue_raw, orig_raw,
            "poisoned queue must be replaced by a fresh MTL4CommandQueue"
        );
        assert_eq!(inner.consecutive_zero_fails.load(Ordering::Acquire), 0);
        let enc = inner.open_compute_encoder().expect("compute enc on recovered queue");
        inner.close_encoder(enc);
        inner.end_cb();
        let (tx, rx) = std::sync::mpsc::channel();
        inner.commit_with_feedback(move |failed, _, _| {
            let _ = tx.send(failed);
        });
        let failed = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("commit feedback on recovered queue");
        assert!(!failed, "recovered MTL4CommandQueue must commit without error");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while inner.completion_event.signaledValue() < mark {
            assert!(
                std::time::Instant::now() < deadline,
                "completion_event must advance on recovered queue"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn stage_arg_cache_inline_256_and_overflow_fallback_parity() {
        let mut cache = StageArgCache::default();
        assert_eq!(cache.last_root(), &[]);
        assert!(cache.last_root_overflow.is_none());

        // 1. Small inline root (<= 256): stays inline with zero heap spill.
        let small: Vec<u8> = (0u8..48).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
        cache.set_last_root(&small);
        assert_eq!(cache.last_root(), small.as_slice());
        assert!(cache.last_root_overflow.is_none(), "48B must stay inline");

        // 2. Exact 256-byte boundary: stays inline with zero heap spill.
        let exact: Vec<u8> = (0..STAGE_ARG_INLINE).map(|i| (i as u8) ^ 0xA5).collect();
        cache.set_last_root(&exact);
        assert_eq!(cache.last_root(), exact.as_slice());
        assert!(cache.last_root_overflow.is_none(), "256B must stay inline");

        // 3. Overflow (> 256 bytes): spills to Option<Vec<u8>> and matches byte-for-byte.
        let over1: Vec<u8> = (0..(STAGE_ARG_INLINE + 1)).map(|i| (i as u8).wrapping_mul(7)).collect();
        cache.set_last_root(&over1);
        assert_eq!(cache.last_root(), over1.as_slice());
        assert!(cache.last_root_overflow.is_some(), "257B must spill to Vec");

        let over2: Vec<u8> = (0..512).map(|i| (i as u8).wrapping_add(0x40)).collect();
        cache.set_last_root(&over2);
        assert_eq!(cache.last_root(), over2.as_slice());
        assert!(cache.last_root_overflow.is_some());

        // 4. Transition back to inline (<= 256) and empty (0): clears overflow and returns exact slice.
        cache.set_last_root(&small);
        assert_eq!(cache.last_root(), small.as_slice());
        assert!(cache.last_root_overflow.is_none(), "return to <=256B must clear overflow");

        cache.set_last_root(&[]);
        assert_eq!(cache.last_root(), &[]);
        assert!(cache.last_root_overflow.is_none());

        // 5. Exercise `bind_root_cached` hit/miss dirty flag across inline & overflow roots.
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut inner = Mtl4QueueInner::try_create(&dev).expect("Mtl4QueueInner");
        let mark = inner.begin_cb().expect("begin_cb");
        let table = inner.args_raw();
        let mut bind_cache = StageArgCache::default();
        assert_eq!(
            inner.bind_root_cached(table, &mut bind_cache, &small, 0x1000, 0x2000),
            Some(true),
            "first bind must be dirty"
        );
        assert_eq!(
            inner.bind_root_cached(table, &mut bind_cache, &small, 0x1000, 0x2000),
            Some(false),
            "identical inline root + heaps must be a clean hit"
        );
        assert_eq!(
            inner.bind_root_cached(table, &mut bind_cache, &over1, 0x1000, 0x2000),
            Some(true),
            "switching to >256B overflow root must be dirty"
        );
        assert_eq!(
            inner.bind_root_cached(table, &mut bind_cache, &over1, 0x1000, 0x2000),
            Some(false),
            "identical >256B overflow root must be a clean hit"
        );
        inner.abort_cb(mark);
    }

    #[test]
    fn bind_root_cached_patches_root_bytes_when_heaps_and_table_stable() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        clear_root_bind_slot_stats_for_test();
        set_mtl4_root_slot_patch_for_test(Some(true));
        let mut inner = Mtl4QueueInner::try_create(&dev).expect("Mtl4QueueInner");
        let mark = inner.begin_cb().expect("begin_cb");
        let table = inner.args_raw();
        let mut cache = StageArgCache::default();
        let root_a: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
        let mut root_b = root_a.clone();
        // Only texel-index / root-CB bytes differ; length and heaps stay put.
        root_b[12] = root_b[12].wrapping_add(1);
        root_b[13] = root_b[13].wrapping_add(2);

        assert_eq!(
            inner.bind_root_cached(table, &mut cache, &root_a, 0x1000, 0x2000),
            Some(true),
            "first bind is a full rebuild"
        );
        let (patch0, rebuild0) = root_bind_slot_stats();
        assert_eq!(patch0, 0);
        assert_eq!(rebuild0, 1);
        let gpu_a = cache.last_root_gpu_for_test();
        assert_ne!(gpu_a, 0);

        assert_eq!(
            inner.bind_root_cached(table, &mut cache, &root_b, 0x1000, 0x2000),
            Some(true),
            "same heaps+table+len must dirty via slot-patch"
        );
        let (patch1, rebuild1) = root_bind_slot_stats();
        assert_eq!(patch1, 1, "stable heaps/table root-byte change must slot-patch");
        assert_eq!(rebuild1, 1, "slot-patch must not bump full-rebuild");
        assert_eq!(
            cache.last_root_gpu_for_test(),
            gpu_a,
            "slot-patch must keep the ARGUMENT_BUFFER GPU address"
        );
        assert_eq!(cache.last_root(), root_b.as_slice());

        // Heap GPU change fail-closes to a full rewrite (new TLAB address).
        let mut root_c = root_b.clone();
        root_c[0] = root_c[0].wrapping_add(1);
        assert_eq!(
            inner.bind_root_cached(table, &mut cache, &root_c, 0x1001, 0x2000),
            Some(true)
        );
        let (patch2, rebuild2) = root_bind_slot_stats();
        assert_eq!(patch2, 1);
        assert_eq!(rebuild2, 2);
        assert_ne!(cache.last_root_gpu_for_test(), gpu_a);

        // Switch off is an exact no-op of the old miss path: root-byte change rebuilds TLAB.
        clear_root_bind_slot_stats_for_test();
        set_mtl4_root_slot_patch_for_test(Some(false));
        let mut cache_off = StageArgCache::default();
        let root_d = root_a.clone();
        let mut root_e = root_d.clone();
        root_e[4] = root_e[4].wrapping_add(7);
        assert_eq!(
            inner.bind_root_cached(table, &mut cache_off, &root_d, 0x3000, 0x4000),
            Some(true)
        );
        let gpu_d = cache_off.last_root_gpu_for_test();
        assert_eq!(
            inner.bind_root_cached(table, &mut cache_off, &root_e, 0x3000, 0x4000),
            Some(true)
        );
        assert_eq!(root_bind_slot_stats(), (0, 0), "flag OFF must not touch counters");
        assert_ne!(
            cache_off.last_root_gpu_for_test(),
            gpu_d,
            "flag OFF must full-rebuild TLAB on root-byte miss"
        );

        set_mtl4_root_slot_patch_for_test(None);
        clear_root_bind_slot_stats_for_test();
        inner.abort_cb(mark);
    }

    #[test]
    fn extra_residency_prune_dead_skips_scan_until_evicted_gen_or_force() {
        use crate::resources::{Format, ResourceBackend as _, TextureDesc};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m = Metal::new().expect("Metal").with_heap_sets();
        let mut inner = Mtl4QueueInner::try_create(&dev).expect("Mtl4QueueInner");
        let pool_ids = m.pool_set_ids.borrow();

        // Populate >256 (300) live entries — exceeds old 256 cap, stays below 1024 safety cap.
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        td.render_target = true;
        let mut kept: Vec<_> = (0..300)
            .map(|_| m.create_texture(&td).expect("small rt"))
            .collect();
        let mut col = crate::gfx::Mtl4TransientCollector::new();
        inner.with_extra_ids(|extra_ids| {
            for t in &kept {
                col.push_tex(t, &pool_ids, extra_ids);
            }
        });
        inner.ensure_extra_allocations(col.extra_allocs());
        assert_eq!(inner.extra_set_live_len(), 300);

        // Sync `seen_evicted_gen` once, then verify repeated `prune_dead(false)` calls do 0 scans
        // when `evicted_gen` is unchanged (even with 300 > 256 entries!).
        let _ = inner.prune_extra_residency(false);
        let scans_after_sync = inner.extra_prune_scans();
        for _ in 0..5 {
            assert_eq!(inner.prune_extra_residency(false), 0);
        }
        assert_eq!(
            inner.extra_prune_scans(),
            scans_after_sync,
            "unchanged evicted_gen below 1024 cap must skip O(N) scan"
        );

        // `force_scan == true` must scan immediately even when `evicted_gen` is unchanged.
        assert_eq!(inner.prune_extra_residency(true), 0);
        assert_eq!(
            inner.extra_prune_scans(),
            scans_after_sync + 1,
            "force=true must run a scan"
        );

        // Dropping 1 texture advances `evicted_gen` -> next `prune_dead(false)` must scan & prune it!
        drop(kept.pop());
        let mark = crate::gfx::work_mark();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !crate::gfx::work_done(mark) {
            assert!(std::time::Instant::now() < deadline, "work_done timed out");
            std::thread::yield_now();
        }
        let removed = inner.prune_extra_residency(false);
        assert_eq!(
            inner.extra_prune_scans(),
            scans_after_sync + 2,
            "advancing evicted_gen must trigger a prune scan"
        );
        assert_eq!(removed, 1, "dropped texture must be pruned once evicted_gen advances");
        assert_eq!(inner.extra_set_live_len(), 299);
        drop(kept);
    }

    #[test]
    fn pooled_render_pass_descriptor_resets_unused_slots_between_passes() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut inner = Mtl4QueueInner::try_create(&dev).expect("Mtl4QueueInner");

        let make_tex = |pf: MTLPixelFormat, w: usize, h: usize, layers: usize| {
            let td = MTLTextureDescriptor::new();
            td.setTextureType(if layers > 1 {
                MTLTextureType::Type2DArray
            } else {
                MTLTextureType::Type2D
            });
            td.setPixelFormat(pf);
            td.setStorageMode(MTLStorageMode::Private);
            td.setUsage(MTLTextureUsage::RenderTarget);
            // SAFETY: valid texture dimensions.
            unsafe {
                td.setWidth(w);
                td.setHeight(h);
                td.setArrayLength(layers);
            }
            dev.newTextureWithDescriptor(&td).expect("rt tex")
        };

        let c0 = make_tex(MTLPixelFormat::RGBA8Unorm, 16, 16, 2);
        let c1 = make_tex(MTLPixelFormat::RGBA8Unorm, 16, 16, 2);
        let c2 = make_tex(MTLPixelFormat::RGBA8Unorm, 16, 16, 2);
        let c3 = make_tex(MTLPixelFormat::RGBA8Unorm, 16, 16, 2);
        let ds = make_tex(MTLPixelFormat::Depth32Float_Stencil8, 16, 16, 2);
        let single_c = make_tex(MTLPixelFormat::RGBA8Unorm, 32, 24, 1);
        let scratch = make_tex(MTLPixelFormat::RGBA8Unorm, 8, 8, 1);

        let clear0 = MTLClearColor {
            red: 0.25,
            green: 0.5,
            blue: 0.75,
            alpha: 1.0,
        };
        let mk_color = |tex: &Retained<ProtocolObject<dyn MTLTexture>>, load: MTLLoadAction| {
            Some(crate::gfx::PreparedColorAttachment {
                texture: crate::gfx::SendRetained(tex.clone()),
                load_action: load,
                clear_color: clear0,
                store_action: MTLStoreAction::Store,
            })
        };

        let mark = inner.begin_cb().expect("begin_cb");

        // Pass 1: 4 colors + depth + stencil + 2 layers.
        let prep1 = crate::gfx::PreparedRender {
            colors: [
                mk_color(&c0, MTLLoadAction::Clear),
                mk_color(&c1, MTLLoadAction::Load),
                mk_color(&c2, MTLLoadAction::Clear),
                mk_color(&c3, MTLLoadAction::Load),
                None,
                None,
                None,
                None,
            ],
            color_count: 4,
            depth: Some(crate::gfx::PreparedDepthAttachment {
                texture: crate::gfx::SendRetained(ds.clone()),
                load_action: MTLLoadAction::Clear,
                clear_depth: 1.0,
                store_action: MTLStoreAction::Store,
            }),
            stencil: Some(crate::gfx::PreparedStencilAttachment {
                texture: crate::gfx::SendRetained(ds.clone()),
                load_action: MTLLoadAction::Clear,
                clear_stencil: 0,
                store_action: MTLStoreAction::Store,
            }),
            layers: 2,
            default_raster_sample_count: 1,
            rt_size: (16, 16),
            targetless: false,
            targetless_1x: false,
        };
        let enc1 = inner
            .open_pooled_render_encoder(&prep1)
            .expect("open pass 1");
        {
            let rpd = inner.pooled_rpd();
            assert_eq!(rpd.renderTargetWidth(), 16);
            assert_eq!(rpd.renderTargetHeight(), 16);
            assert_eq!(rpd.renderTargetArrayLength(), 2);
            for i in 0..4 {
                // SAFETY: color slot < 8.
                let a = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(i) };
                assert!(a.texture().is_some(), "pass 1 color[{i}] must be bound");
            }
            assert!(rpd.depthAttachment().texture().is_some(), "pass 1 depth must be bound");
            assert!(rpd.stencilAttachment().texture().is_some(), "pass 1 stencil must be bound");
        }
        inner.close_encoder(enc1);

        // Pass 2: 1 color, no depth, no stencil, 1 layer -> slots 1..4, depth, stencil, layers MUST reset!
        let prep2 = crate::gfx::PreparedRender {
            colors: [
                mk_color(&single_c, MTLLoadAction::Load),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            color_count: 1,
            depth: None,
            stencil: None,
            layers: 1,
            default_raster_sample_count: 1,
            rt_size: (32, 24),
            targetless: false,
            targetless_1x: false,
        };
        let enc2 = inner
            .open_pooled_render_encoder(&prep2)
            .expect("open pass 2");
        {
            let rpd = inner.pooled_rpd();
            assert_eq!(rpd.renderTargetWidth(), 32);
            assert_eq!(rpd.renderTargetHeight(), 24);
            assert_eq!(rpd.renderTargetArrayLength(), 0, "non-layered pass must reset arrayLength to 0");
            // SAFETY: color slots < 8.
            let a0 = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
            assert_eq!(
                a0.texture().as_ref().map(|t| Retained::as_ptr(t)),
                Some(Retained::as_ptr(&single_c))
            );
            for i in 1..4 {
                // SAFETY: color slots < 8.
                let a = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(i) };
                assert!(a.texture().is_none(), "pass 2 must clear unused color[{i}] to None");
            }
            assert!(rpd.depthAttachment().texture().is_none(), "pass 2 must clear depth to None");
            assert!(rpd.stencilAttachment().texture().is_none(), "pass 2 must clear stencil to None");
        }
        inner.close_encoder(enc2);

        // Pass 3: targetless 4x MSAA (0 color, 0 depth) -> color[0] cleared to None, defaultRasterSampleCount == 4.
        let prep3 = crate::gfx::PreparedRender {
            colors: Default::default(),
            color_count: 0,
            depth: None,
            stencil: None,
            layers: 1,
            default_raster_sample_count: 4,
            rt_size: (16, 16),
            targetless: true,
            targetless_1x: false,
        };
        let enc3 = inner
            .open_pooled_render_encoder(&prep3)
            .expect("open pass 3 targetless");
        {
            let rpd = inner.pooled_rpd();
            assert_eq!(rpd.defaultRasterSampleCount(), 4);
            // SAFETY: color slot 0 exists.
            let a0 = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
            assert!(a0.texture().is_none(), "targetless pass must clear color[0] to None");
        }
        inner.close_encoder(enc3);

        // Pass 4: pooled ClearColorRects -> resets defaultRasterSampleCount back to 0 and binds scratch.
        let enc4 = inner
            .open_pooled_clear_rect_encoder(&scratch, (8, 8), clear0)
            .expect("open pass 4 clear rect");
        {
            let rpd = inner.pooled_rpd();
            assert_eq!(rpd.renderTargetWidth(), 8);
            assert_eq!(rpd.renderTargetHeight(), 8);
            assert_eq!(rpd.defaultRasterSampleCount(), 0);
            // SAFETY: color slot 0 exists.
            let a0 = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
            assert_eq!(
                a0.texture().as_ref().map(|t| Retained::as_ptr(t)),
                Some(Retained::as_ptr(&scratch))
            );
            assert_eq!(a0.loadAction(), MTLLoadAction::Clear);
        }
        inner.close_encoder(enc4);

        // `end_cb` (via `abort_cb`) must detach all remaining textures from `pooled_rpd`.
        inner.abort_cb(mark);
        {
            let rpd = inner.pooled_rpd();
            // SAFETY: color slot 0 exists.
            let a0 = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
            assert!(a0.texture().is_none(), "end_cb/abort_cb must detach pooled_rpd textures");
        }
    }

    #[test]
    fn effective_batch_deadlines_with_activity_extends_mid_frame_and_stays_tight_on_idle_or_fills() {
        use std::time::Duration;

        // 1. Mid-frame active CPU without owed_fills: extends idle wait to 3.5 ms (up to 10 ms max_age).
        let (w_act, age_act) = effective_batch_deadlines_with_activity(
            false,
            true,
            DEFAULT_BATCH_WAIT_US,
            OPEN_BATCH_MAX_AGE_US,
        );
        assert_eq!(w_act, Duration::from_micros(OPEN_BATCH_ACTIVE_WAIT_US));
        assert_eq!(w_act, Duration::from_micros(3_500));
        assert_eq!(age_act, Duration::from_micros(OPEN_BATCH_MAX_AGE_US));
        assert_eq!(age_act, Duration::from_micros(10_000));
        assert!(w_act > Duration::from_micros(DEFAULT_BATCH_WAIT_US));

        // Larger base_wait is preserved; base_max_age caps wait; 0 µs stays immediate.
        let (w_big, age_big) =
            effective_batch_deadlines_with_activity(false, true, 6_000, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_big, Duration::from_micros(6_000));
        assert_eq!(age_big, Duration::from_micros(OPEN_BATCH_MAX_AGE_US));
        let (w_cap, age_cap) =
            effective_batch_deadlines_with_activity(false, true, DEFAULT_BATCH_WAIT_US, 2_000);
        assert_eq!(w_cap, Duration::from_micros(2_000));
        assert_eq!(age_cap, Duration::from_micros(2_000));
        let (w_zero, _) =
            effective_batch_deadlines_with_activity(false, true, 0, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_zero, Duration::ZERO);

        // 2. Mid-frame active CPU WITH owed_fills: extends idle wait to 2.5 ms (up to 6 ms max_age)
        //    so WriteValue breadcrumbs coalesce across 1–2.5 ms CPU prep gaps without splitting CBs.
        let (w_fill_def, age_fill_def) = effective_batch_deadlines_with_activity(
            true,
            true,
            DEFAULT_BATCH_WAIT_US,
            OPEN_BATCH_MAX_AGE_US,
        );
        assert_eq!(
            w_fill_def,
            Duration::from_micros(OPEN_BATCH_ACTIVE_OWED_FILL_WAIT_US)
        );
        assert_eq!(w_fill_def, Duration::from_micros(2_500));
        assert_eq!(
            age_fill_def,
            Duration::from_micros(OPEN_BATCH_ACTIVE_OWED_FILL_MAX_AGE_US)
        );
        assert_eq!(age_fill_def, Duration::from_micros(6_000));
        let (w_fill_hi, age_fill_hi) =
            effective_batch_deadlines_with_activity(true, true, 4_000, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_fill_hi, Duration::from_micros(4_000));
        assert_eq!(
            age_fill_hi,
            Duration::from_micros(OPEN_BATCH_ACTIVE_OWED_FILL_MAX_AGE_US)
        );
        let (w_fill_cap, age_fill_cap) =
            effective_batch_deadlines_with_activity(true, true, DEFAULT_BATCH_WAIT_US, 1_500);
        assert_eq!(w_fill_cap, Duration::from_micros(1_500));
        assert_eq!(age_fill_cap, Duration::from_micros(1_500));
        let (w_fill_zero, _) =
            effective_batch_deadlines_with_activity(true, true, 0, OPEN_BATCH_MAX_AGE_US);
        assert_eq!(w_fill_zero, Duration::ZERO);

        // 3. Idle CPU (!cpu_active): keeps fast 800 µs / 500 µs deadlines.
        assert_eq!(
            effective_batch_deadlines_with_activity(
                false,
                false,
                DEFAULT_BATCH_WAIT_US,
                OPEN_BATCH_MAX_AGE_US,
            ),
            effective_batch_deadlines(false, DEFAULT_BATCH_WAIT_US, OPEN_BATCH_MAX_AGE_US)
        );
        assert_eq!(
            effective_batch_deadlines_with_activity(
                true,
                false,
                DEFAULT_BATCH_WAIT_US,
                OPEN_BATCH_MAX_AGE_US,
            ),
            effective_batch_deadlines(true, DEFAULT_BATCH_WAIT_US, OPEN_BATCH_MAX_AGE_US)
        );
        assert_eq!(OPEN_BATCH_POLL_STALE_US, 500);

        // 4. Lock-free activity tracking: RAII guard and monotonic timestamp.
        clear_submit_activity_for_test();
        assert!(!is_cpu_submitting_recently(OPEN_BATCH_ACTIVITY_WINDOW_US));
        {
            let _guard = Mtl4SubmitActivityGuard::enter();
            assert!(is_cpu_submitting_recently(0));
            assert!(remaining_activity_window(OPEN_BATCH_ACTIVITY_WINDOW_US).is_none());
        }
        assert!(is_cpu_submitting_recently(OPEN_BATCH_ACTIVITY_WINDOW_US));
        assert!(remaining_activity_window(OPEN_BATCH_ACTIVITY_WINDOW_US).is_some());
        clear_submit_activity_for_test();
        assert!(!is_cpu_submitting_recently(OPEN_BATCH_ACTIVITY_WINDOW_US));
        note_mtl4_submit_activity();
        assert!(is_cpu_submitting_recently(OPEN_BATCH_ACTIVITY_WINDOW_US));
    }

    #[test]
    fn mtl4_texture_upload_blits_flush_open_batch_immediately_while_render_and_compute_stay_open() {
        use crate::backend::{
            BarrierBefore, ComputeBackend as _, Dispatch, HeapAccess, Heaps, RootArgs,
        };
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let _async_reset = AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(
            false,
        )));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q_copy = m.create_queue().expect("copy queue");
        let q_gfx = m.create_queue().expect("graphics queue");
        let done = m.create_fence(0).expect("fence");

        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str("kernel void noop() {}"), None)
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("noop"))
            .expect("noop");
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .expect("pso");
        let pipe = crate::metal::Pipeline(pso, None, true, false, None);

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let tex_a = m.create_texture(&rt_desc).expect("tex_a");
        let tex_b = m.create_texture(&rt_desc).expect("tex_b");

        let (upload_buf, upload_base) = m.host_buffer(64).expect("upload_buf");
        let (readback_buf, readback_base) = m.host_buffer(64).expect("readback_buf");
        let (page_src, page_src_base) = m.host_buffer(4096).expect("page_src");
        let (page_dst, page_dst_base) = m.host_buffer(4096).expect("page_dst");
        // SAFETY: freshly allocated shared buffers.
        unsafe {
            std::ptr::write_bytes(upload_base, 0x5A, 64);
            std::ptr::write_bytes(readback_base, 0x00, 64);
            std::ptr::write_bytes(page_src_base, 0xA7, 4096);
            std::ptr::write_bytes(page_dst_base, 0x00, 4096);
        }

        flush_mtl4_open_batches_now();
        let m3_copy_before = q_copy.m3_submit_epoch();
        let m3_gfx_before = q_gfx.m3_submit_epoch();
        let subs0 = submissions();
        let blit_flushes0 = flush_reason_count(FlushReason::FlushBlit);

        // --- Part A: Secondary / copy queue (never saw Pass::Render) flushes uploads immediately ---
        let upload = [Pass::Blit(vec![BlitOp::CopyBufferToTexture {
            src: (&upload_buf, upload_base),
            len: 64,
            row_pitch: 16,
            slice_pitch: 64,
            size: [4, 4, 1],
            dst: &tex_a,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0, 0, 0],
        }])];
        m.submit_passes(
            &q_copy,
            &PassSubmission {
                waits: &[],
                passes: &upload,
                signals: &[],
            },
        )
        .expect("copy-queue CopyBufferToTexture submit");
        assert!(
            !q_copy.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "secondary/copy queue CopyBufferToTexture MUST flush OpenBatch immediately"
        );
        assert_eq!(submissions(), subs0 + 1);
        assert_eq!(flush_reason_count(FlushReason::FlushBlit), blit_flushes0 + 1);

        let tex_copy = [Pass::Blit(vec![BlitOp::CopyTexture {
            src: &tex_a,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [4, 4, 1],
            dst: &tex_b,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0, 0, 0],
        }])];
        m.submit_passes(
            &q_copy,
            &PassSubmission {
                waits: &[],
                passes: &tex_copy,
                signals: &[],
            },
        )
        .expect("copy-queue CopyTexture submit");
        assert!(
            !q_copy.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "secondary/copy queue CopyTexture MUST flush OpenBatch immediately"
        );
        assert_eq!(submissions(), subs0 + 2);
        assert_eq!(flush_reason_count(FlushReason::FlushBlit), blit_flushes0 + 2);

        let page_copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&page_src, page_src_base),
            dst: (&page_dst, page_dst_base),
            len: 4096,
        }])];
        m.submit_passes(
            &q_copy,
            &PassSubmission {
                waits: &[],
                passes: &page_copy,
                signals: &[],
            },
        )
        .expect("copy-queue >=4KB BlitOp::Copy submit");
        assert!(
            !q_copy.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "secondary/copy queue >=4KB BlitOp::Copy MUST flush OpenBatch immediately"
        );
        assert_eq!(submissions(), subs0 + 3);
        assert_eq!(flush_reason_count(FlushReason::FlushBlit), blit_flushes0 + 3);

        // --- Part B: Graphics queue (has seen Pass::Render) coalesces blits with aliasing barriers ---
        let subs_gfx0 = submissions();
        let blit_gfx0 = flush_reason_count(FlushReason::FlushBlit);
        let disp = [Dispatch {
            pipeline: &pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: None,
                sampler: None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &[],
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
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }];
        m.submit_passes(
            &q_gfx,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Compute(&disp)],
                signals: &[],
            },
        )
        .expect("pure compute submit");
        assert!(q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch());
        assert_eq!(submissions(), subs_gfx0);

        let clear = [Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &tex_a,
                clear: Some([0.1, 0.2, 0.3, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        })];
        m.submit_passes(
            &q_gfx,
            &PassSubmission {
                waits: &[],
                passes: &clear,
                signals: &[],
            },
        )
        .expect("pure render submit");
        assert!(q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch());
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").lock().has_seen_render(),
            "Pass::Render must mark queue as primary graphics queue"
        );
        assert_eq!(submissions(), subs_gfx0);

        // Overwrite upload/page pattern for graphics-queue intra-CB blit chain.
        // SAFETY: freshly allocated shared buffers; copy-queue work only read `upload_buf`/`page_src`.
        unsafe {
            std::ptr::write_bytes(upload_base, 0x7E, 64);
            std::ptr::write_bytes(page_src_base, 0x3C, 4096);
            std::ptr::write_bytes(page_dst_base, 0x00, 4096);
        }

        // Graphics-queue CopyBufferToTexture, CopyTexture, and >=4KB BlitOp::Copy MUST all stay
        // open in OpenBatch (zero FlushBlit commits) with `pending_aliasing == true`.
        m.submit_passes(
            &q_gfx,
            &PassSubmission {
                waits: &[],
                passes: &upload,
                signals: &[],
            },
        )
        .expect("gfx CopyBufferToTexture submit");
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "graphics-queue CopyBufferToTexture must stay coalesced in OpenBatch"
        );
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").lock().open_batch.as_ref().unwrap().pending_aliasing,
            "CopyBufferToTexture must set pending_aliasing for intra-CB coherence"
        );

        m.submit_passes(
            &q_gfx,
            &PassSubmission {
                waits: &[],
                passes: &tex_copy,
                signals: &[],
            },
        )
        .expect("gfx CopyTexture submit");
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "graphics-queue CopyTexture must stay coalesced in OpenBatch"
        );

        m.submit_passes(
            &q_gfx,
            &PassSubmission {
                waits: &[],
                passes: &page_copy,
                signals: &[],
            },
        )
        .expect("gfx >=4KB BlitOp::Copy submit");
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "graphics-queue >=4KB BlitOp::Copy must stay coalesced in OpenBatch"
        );
        assert!(
            q_gfx.5.borrow().as_ref().expect("mtl4").lock().open_batch.as_ref().unwrap().pending_aliasing,
            "page-sized BlitOp::Copy (>=4KB) must set pending_aliasing for placed-texture coherence"
        );
        assert_eq!(submissions(), subs_gfx0, "zero CB commits across gfx compute+render+3 blits");
        assert_eq!(flush_reason_count(FlushReason::FlushBlit), blit_gfx0);

        // Shared CopyTextureToBuffer readback MUST still flush immediately on the graphics queue
        // and return exact texels + page copy bytes from the coalesced intra-CB blits.
        let readback = [Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
            src: &tex_b,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [4, 4, 1],
            dst: (&readback_buf, readback_base),
            row_pitch: 16,
            slice_pitch: 64,
            len: 64,
        }])];
        m.submit_passes(
            &q_gfx,
            &PassSubmission {
                waits: &[],
                passes: &readback,
                signals: &[(&done, 1)],
            },
        )
        .expect("readback submit");
        assert!(
            !q_gfx.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "shared CopyTextureToBuffer readback MUST flush OpenBatch immediately"
        );
        assert_eq!(submissions(), subs_gfx0 + 1);
        assert_eq!(flush_reason_count(FlushReason::FlushBlit), blit_gfx0 + 1);
        assert!(m.wait(&done, 1, 5000), "readback must complete");
        assert_eq!(q_copy.m3_submit_epoch(), m3_copy_before, "zero M3 fallbacks on copy queue");
        assert_eq!(q_gfx.m3_submit_epoch(), m3_gfx_before, "zero M3 fallbacks on gfx queue");
        // SAFETY: GPU completed `done = 1`; shared readback/page buffers are readable.
        let out = unsafe { std::slice::from_raw_parts(readback_base, 64) };
        let page_out = unsafe { std::slice::from_raw_parts(page_dst_base, 4096) };
        assert!(
            out.iter().all(|&b| b == 0x7E),
            "coalesced gfx CopyBufferToTexture -> CopyTexture must preserve exact texels, got {:?}",
            &out[..8]
        );
        assert!(
            page_out.iter().all(|&b| b == 0x3C),
            "coalesced gfx >=4KB BlitOp::Copy must land exact bytes, got {:?}",
            &page_out[..8]
        );
    }

    #[test]
    fn mtl4_cross_queue_wait_skips_flush_when_signal_already_committed_and_flushes_when_owed() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let _async_reset = AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(
            false,
        )));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let qa = m.create_queue().expect("qa");
        let qb = m.create_queue().expect("qb");
        let qc = m.create_queue().expect("qc");
        let gate = m.create_fence(0).expect("gate");
        let mono = m.create_fence(0).expect("mono");
        let done_b = m.create_fence(0).expect("done_b");
        let done_c = m.create_fence(0).expect("done_c");

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt_a = m.create_texture(&rt_desc).expect("rt_a");
        let rt_b = m.create_texture(&rt_desc).expect("rt_b");
        let rt_c = m.create_texture(&rt_desc).expect("rt_c");
        fn clear<'a>(tex: &'a crate::gfx::Texture) -> [Pass<'a, Metal>; 1] {
            [Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: tex,
                    clear: Some([0.2, 0.3, 0.4, 1.0]),
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            })]
        }

        flush_mtl4_open_batches_now();
        // 1. Queue A commits CB1 waiting on `gate=1` and signaling `mono=1` (in-flight, not landed).
        m.submit_passes(
            &qa,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &clear(&rt_a),
                signals: &[(&mono, 1)],
            },
        )
        .expect("qa cb1");
        flush_mtl4_open_batches_now();
        assert_eq!(m.completed(&mono), 0, "mono=1 must still be gated in flight");

        // 2. Queue A opens a fresh OpenBatch signaling `mono=2` (uncommitted).
        m.submit_passes(
            &qa,
            &PassSubmission {
                waits: &[],
                passes: &clear(&rt_a),
                signals: &[(&mono, 2)],
            },
        )
        .expect("qa cb2");
        assert!(qa.5.borrow().as_ref().expect("mtl4").has_open_batch());

        // 3. Queue B waits on `mono=1` (ALREADY committed by CB1): MUST NOT flush Queue A's OpenBatch!
        let xq0 = flush_reason_count(FlushReason::CrossQueue);
        m.submit_passes(
            &qb,
            &PassSubmission {
                waits: &[(&mono, 1)],
                passes: &clear(&rt_b),
                signals: &[(&done_b, 1)],
            },
        )
        .expect("qb wait mono=1");
        assert!(
            qa.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "waiting on already-committed mono=1 must NOT flush Queue A's OpenBatch holding mono=2"
        );
        assert_eq!(
            flush_reason_count(FlushReason::CrossQueue),
            xq0,
            "CrossQueue flush count must stay unchanged when signal is already committed"
        );

        // 4. Queue C waits on `mono=2` (owed by Queue A's OpenBatch): MUST flush Queue A immediately!
        m.submit_passes(
            &qc,
            &PassSubmission {
                waits: &[(&mono, 2)],
                passes: &clear(&rt_c),
                signals: &[(&done_c, 1)],
            },
        )
        .expect("qc wait mono=2");
        assert!(
            !qa.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "waiting on uncommitted mono=2 MUST flush Queue A's OpenBatch"
        );
        assert_eq!(flush_reason_count(FlushReason::CrossQueue), xq0 + 1);

        // 5. Release `gate=1` and verify all three queues complete with zero deadlock.
        flush_mtl4_open_batches_now();
        m.signal(&gate, 1);
        assert!(m.wait(&done_b, 1, 5000), "qb must complete cleanly");
        assert!(m.wait(&done_c, 1, 5000), "qc must complete cleanly");
    }

    #[test]
    fn mtl4_completed_poll_respects_cpu_activity_and_flushes_once_idle() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(true));
        let _async_reset = AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(
            false,
        )));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("q");
        let fence = m.create_fence(0).expect("fence");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");
        let clear = [Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([0.5, 0.5, 0.5, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        })];

        flush_mtl4_open_batches_now();
        let poll0 = flush_reason_count(FlushReason::CompletedPoll);
        {
            let _active = Mtl4SubmitActivityGuard::enter();
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &clear,
                    signals: &[(&fence, 1)],
                },
            )
            .expect("submit");
            assert!(q.5.borrow().as_ref().expect("mtl4").has_open_batch());
            // Wait past the 500 µs idle poll threshold while still actively submitting mid-frame.
            std::thread::sleep(std::time::Duration::from_micros(700));
            assert_eq!(m.completed(&fence), 0);
            assert!(
                q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
                "mid-frame completed(&fence) poll must NOT split an active OpenBatch at 700 µs"
            );
            assert_eq!(flush_reason_count(FlushReason::CompletedPoll), poll0);
        }
        // Once CPU is idle (no recent submit activity), completed(&fence) flushes immediately (>500 µs).
        clear_submit_activity_for_test();
        let _ = m.completed(&fence);
        assert!(
            !q.5.borrow().as_ref().expect("mtl4").has_open_batch(),
            "idle completed(&fence) poll must flush stale OpenBatch immediately"
        );
        assert_eq!(flush_reason_count(FlushReason::CompletedPoll), poll0 + 1);
        assert!(m.wait(&fence, 1, 5000), "flushed fence must complete on GPU");
    }

    struct InlineClearFlagGuard(Option<bool>);
    impl InlineClearFlagGuard {
        fn set(on: Option<bool>) -> Self {
            let prev = FORCE_MTL4_INLINE_COLOR_CLEARS.with(|c| c.replace(on));
            Self(prev)
        }
    }
    impl Drop for InlineClearFlagGuard {
        fn drop(&mut self) {
            set_mtl4_inline_color_clears_for_test(self.0);
        }
    }

    #[test]
    fn mtl4_inline_color_clear_2d_float_uint_sint_matches_load_action_clear_bit_exact() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");
        let mut fence_val = 0u64;

        // Non-multiple-of-8 dimensions exercise the threadgroup boundary guard.
        const W: usize = 19;
        const H: usize = 13;

        let cases: &[(Format, usize, [f64; 4], &str)] = &[
            (Format::Rgba8Unorm, 4, [0.25, 0.5, 0.75, 1.0], "RGBA8Unorm"),
            (Format::Rgba16Float, 8, [-1.5, 0.25, 3.75, 42.5], "RGBA16Float"),
            (
                Format::R32Uint,
                4,
                [f64::INFINITY, 0.0, 0.0, 0.0],
                "R32Uint(+inf->u32::MAX)",
            ),
            (Format::R32Uint, 4, [123_456.0, 0.0, 0.0, 0.0], "R32Uint(exact)"),
            (
                Format::Rgba16Sint,
                8,
                [-1234.0, 5678.0, f64::NEG_INFINITY, f64::INFINITY],
                "RGBA16Sint(clamp)",
            ),
        ];

        for &(fmt, bpp, color, label) in cases {
            let row_pitch = (W * bpp).next_multiple_of(256);
            let total_bytes = row_pitch * H;
            let mut desc = TextureDesc::d2(fmt, W, H);
            desc.render_target = true;
            desc.unordered_access = true;
            let tex_ref = m.create_texture(&desc).expect("tex_ref");
            let tex_inline = m.create_texture(&desc).expect("tex_inline");

            let sentinel = vec![0xA5u8; total_bytes];
            m.upload_texture(&tex_ref, 0, 0, &sentinel, row_pitch, total_bytes);
            m.upload_texture(&tex_inline, 0, 0, &sentinel, row_pitch, total_bytes);

            let (rb_ref, rb_ref_ptr) = m.host_buffer(total_bytes).expect("rb_ref");
            let (rb_inl, rb_inl_ptr) = m.host_buffer(total_bytes).expect("rb_inl");
            // SAFETY: freshly allocated shared readback buffers.
            unsafe {
                std::ptr::write_bytes(rb_ref_ptr, 0xCC, total_bytes);
                std::ptr::write_bytes(rb_inl_ptr, 0xDD, total_bytes);
            }

            let m3_before = q.m3_submit_epoch();

            // 1. Reference clear via MTLLoadAction::Clear (flag OFF).
            {
                let _off = InlineClearFlagGuard::set(Some(false));
                let counts0 = inline_clear_counts_for_test();
                fence_val += 1;
                let rp_ref = RenderPass {
                    color: vec![ColorTarget {
                        texture: &tex_ref,
                        clear: Some(color),
                    }],
                    depth: None,
                    draws: Vec::new(),
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                };
                assert!(
                    !crate::gfx::can_inline_color_clear_mtl4(&rp_ref),
                    "{label}: flag OFF must report can_inline == false"
                );
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::Render(rp_ref),
                            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                src: &tex_ref,
                                src_mip: 0,
                                src_slice: 0,
                                src_origin: [0, 0, 0],
                                size: [W, H, 1],
                                dst: (&rb_ref, rb_ref_ptr),
                                row_pitch,
                                slice_pitch: total_bytes,
                                len: total_bytes,
                            }]),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("ref submit");
                assert!(m.wait(&done, fence_val, 5000), "{label}: ref wait");
                assert_eq!(
                    inline_clear_counts_for_test(),
                    counts0,
                    "{label}: flag OFF must be a 100% no-op on counters"
                );
            }

            // 2. Inline compute clear (flag ON).
            {
                let _on = InlineClearFlagGuard::set(Some(true));
                let counts0 = inline_clear_counts_for_test();
                fence_val += 1;
                let rp_inl = RenderPass {
                    color: vec![ColorTarget {
                        texture: &tex_inline,
                        clear: Some(color),
                    }],
                    depth: None,
                    draws: Vec::new(),
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                };
                assert!(
                    crate::gfx::can_inline_color_clear_mtl4(&rp_inl),
                    "{label}: flag ON must report can_inline == true"
                );
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::Render(rp_inl),
                            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                src: &tex_inline,
                                src_mip: 0,
                                src_slice: 0,
                                src_origin: [0, 0, 0],
                                size: [W, H, 1],
                                dst: (&rb_inl, rb_inl_ptr),
                                row_pitch,
                                slice_pitch: total_bytes,
                                len: total_bytes,
                            }]),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("inline submit");
                assert!(m.wait(&done, fence_val, 5000), "{label}: inline wait");
                let counts1 = inline_clear_counts_for_test();
                assert_eq!(
                    counts1[InlineClearOutcome::Inlined as usize],
                    counts0[InlineClearOutcome::Inlined as usize] + 1,
                    "{label}: must record exactly 1 inlined clear"
                );
            }

            assert_eq!(
                q.m3_submit_epoch(),
                m3_before,
                "{label}: zero Metal 3 fallbacks"
            );

            // SAFETY: both GPU fences landed; readback buffers are stable.
            let ref_bytes = unsafe { std::slice::from_raw_parts(rb_ref_ptr, total_bytes) };
            let inl_bytes = unsafe { std::slice::from_raw_parts(rb_inl_ptr, total_bytes) };
            for y in 0..H {
                let row_start = y * row_pitch;
                let row_end = row_start + W * bpp;
                assert_eq!(
                    &inl_bytes[row_start..row_end],
                    &ref_bytes[row_start..row_end],
                    "{label}: row {y} must match MTLLoadAction::Clear bit-for-bit"
                );
                assert_ne!(
                    &inl_bytes[row_start..row_end],
                    &sentinel[row_start..row_end],
                    "{label}: row {y} must overwrite sentinel"
                );
            }
        }
    }

    #[test]
    fn mtl4_inline_color_clear_2d_array_clears_exact_target_layers_bit_exact() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TexDim, TextureDesc, ViewDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");
        let mut fence_val = 0u64;

        const W: usize = 17;
        const H: usize = 11;
        const SLICES: usize = 3;

        let cases: &[(Format, usize, [f64; 4], &str)] = &[
            (Format::Rgba16Float, 8, [0.5, -2.0, 1.25, 1.0], "2DArray RGBA16Float"),
            (Format::R32Uint, 4, [0x00DE_ADBEu32 as f64, 0.0, 0.0, 0.0], "2DArray R32Uint"),
            (Format::Rgba16Sint, 8, [-7.0, 42.0, -32768.0, 32767.0], "2DArray RGBA16Sint"),
        ];

        for &(fmt, bpp, color, label) in cases {
            let row_pitch = (W * bpp).next_multiple_of(256);
            let slice_bytes = row_pitch * H;
            let mut desc = TextureDesc::d2(fmt, W, H);
            desc.dim = TexDim::D2Array;
            desc.depth_or_layers = SLICES;
            desc.render_target = true;
            desc.unordered_access = true;

            let tex_ref = m.create_texture(&desc).expect("tex_ref");
            let tex_inl = m.create_texture(&desc).expect("tex_inl");
            let view_desc = ViewDesc {
                format: fmt,
                dim: Some(crate::resources::ViewDim::D2Array),
                mips: (0, 1),
                slices: (0, SLICES),
                swizzle: ViewDesc::IDENTITY,
            };
            let view_ref = m
                .create_layered_target_view(&tex_ref, &view_desc)
                .expect("view_ref");
            let view_inl = m
                .create_layered_target_view(&tex_inl, &view_desc)
                .expect("view_inl");

            for s in 0..SLICES {
                let pat = vec![0x33u8.wrapping_add((s as u8) * 0x22); slice_bytes];
                m.upload_texture(&tex_ref, 0, s, &pat, row_pitch, slice_bytes);
                m.upload_texture(&tex_inl, 0, s, &pat, row_pitch, slice_bytes);
            }

            let (rb_ref, rb_ref_ptr) = m.host_buffer(slice_bytes * SLICES).expect("rb_ref");
            let (rb_inl, rb_inl_ptr) = m.host_buffer(slice_bytes * SLICES).expect("rb_inl");

            // Reference layered clear (flag OFF).
            {
                let _off = InlineClearFlagGuard::set(Some(false));
                fence_val += 1;
                let mut blits = Vec::new();
                for s in 0..SLICES {
                    // SAFETY: within allocated slice_bytes * SLICES buffer.
                    let dst_ptr = unsafe { rb_ref_ptr.add(s * slice_bytes) };
                    blits.push(BlitOp::CopyTextureToBuffer {
                        src: &tex_ref,
                        src_mip: 0,
                        src_slice: s,
                        src_origin: [0, 0, 0],
                        size: [W, H, 1],
                        dst: (&rb_ref, dst_ptr),
                        row_pitch,
                        slice_pitch: slice_bytes,
                        len: slice_bytes,
                    });
                }
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::Render(RenderPass {
                                color: vec![ColorTarget {
                                    texture: &view_ref,
                                    clear: Some(color),
                                }],
                                depth: None,
                                draws: Vec::new(),
                                barrier_before: false,
                                discard_color_mask: 0,
                                discard_depth: false,
                            }),
                            Pass::Blit(blits),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("ref array submit");
                assert!(m.wait(&done, fence_val, 5000));
            }

            // Inline layered clear (flag ON).
            {
                let _on = InlineClearFlagGuard::set(Some(true));
                fence_val += 1;
                let rp = RenderPass {
                    color: vec![ColorTarget {
                        texture: &view_inl,
                        clear: Some(color),
                    }],
                    depth: None,
                    draws: Vec::new(),
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                };
                assert!(crate::gfx::can_inline_color_clear_mtl4(&rp), "{label}");
                let mut blits = Vec::new();
                for s in 0..SLICES {
                    // SAFETY: within allocated slice_bytes * SLICES buffer.
                    let dst_ptr = unsafe { rb_inl_ptr.add(s * slice_bytes) };
                    blits.push(BlitOp::CopyTextureToBuffer {
                        src: &tex_inl,
                        src_mip: 0,
                        src_slice: s,
                        src_origin: [0, 0, 0],
                        size: [W, H, 1],
                        dst: (&rb_inl, dst_ptr),
                        row_pitch,
                        slice_pitch: slice_bytes,
                        len: slice_bytes,
                    });
                }
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Render(rp), Pass::Blit(blits)],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("inline array submit");
                assert!(m.wait(&done, fence_val, 5000));
            }

            // SAFETY: GPU finished; compare every slice and every pixel bit-for-bit.
            let ref_all = unsafe { std::slice::from_raw_parts(rb_ref_ptr, slice_bytes * SLICES) };
            let inl_all = unsafe { std::slice::from_raw_parts(rb_inl_ptr, slice_bytes * SLICES) };
            for s in 0..SLICES {
                let s_off = s * slice_bytes;
                for y in 0..H {
                    let a = s_off + y * row_pitch;
                    let b = a + W * bpp;
                    assert_eq!(
                        &inl_all[a..b],
                        &ref_all[a..b],
                        "{label}: slice {s} row {y} must match MTLLoadAction::Clear bit-for-bit"
                    );
                }
            }
        }

        // Non-layered Type2DArray (target_layers == 1): MUST clear ONLY slice 0, preserving slices 1..SLICES!
        {
            let _on = InlineClearFlagGuard::set(Some(true));
            let row_pitch = (W * 4).next_multiple_of(256);
            let slice_bytes = row_pitch * H;
            let mut desc = TextureDesc::d2(Format::R32Uint, W, H);
            desc.dim = TexDim::D2Array;
            desc.depth_or_layers = SLICES;
            desc.render_target = true;
            desc.unordered_access = true;
            let tex = m.create_texture(&desc).expect("non-layered array tex");
            for s in 0..SLICES {
                let pat = vec![0x11u8.wrapping_add((s as u8) * 0x22); slice_bytes];
                m.upload_texture(&tex, 0, s, &pat, row_pitch, slice_bytes);
            }
            let (rb, rb_ptr) = m.host_buffer(slice_bytes * SLICES).expect("rb");
            let mut blits = Vec::new();
            for s in 0..SLICES {
                // SAFETY: within buffer.
                let dst_ptr = unsafe { rb_ptr.add(s * slice_bytes) };
                blits.push(BlitOp::CopyTextureToBuffer {
                    src: &tex,
                    src_mip: 0,
                    src_slice: s,
                    src_origin: [0, 0, 0],
                    size: [W, H, 1],
                    dst: (&rb, dst_ptr),
                    row_pitch,
                    slice_pitch: slice_bytes,
                    len: slice_bytes,
                });
            }
            fence_val += 1;
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &[
                        Pass::Render(RenderPass {
                            color: vec![ColorTarget {
                                texture: &tex,
                                clear: Some([777.0, 0.0, 0.0, 0.0]),
                            }],
                            depth: None,
                            draws: Vec::new(),
                            barrier_before: false,
                            discard_color_mask: 0,
                            discard_depth: false,
                        }),
                        Pass::Blit(blits),
                    ],
                    signals: &[(&done, fence_val)],
                },
            )
            .expect("non-layered clear");
            assert!(m.wait(&done, fence_val, 5000));
            let out = unsafe { std::slice::from_raw_parts(rb_ptr, slice_bytes * SLICES) };
            let want0 = 777u32.to_le_bytes();
            for y in 0..H {
                for x in 0..W {
                    let off = y * row_pitch + x * 4;
                    assert_eq!(&out[off..off + 4], &want0, "slice 0 must be cleared");
                }
            }
            for s in 1..SLICES {
                let want_byte = 0x11u8.wrapping_add((s as u8) * 0x22);
                for y in 0..H {
                    let a = s * slice_bytes + y * row_pitch;
                    let b = a + W * 4;
                    assert!(
                        out[a..b].iter().all(|&v| v == want_byte),
                        "slice {s} must remain untouched when target_layers == 1"
                    );
                }
            }
        }
    }

    #[test]
    fn mtl4_inline_color_clear_rejects_non_uav_cube_msaa_depth_and_falls_back_cleanly() {
        use crate::backend::ComputeBackend as _;
        use crate::gfx::{InlineColorClearCheck, can_inline_color_clear_mtl4, classify_inline_color_clear_mtl4};
        use crate::resources::{
            BlitOp, ColorTarget, DepthTarget, Format, GraphicsBackend as _, Pass, PassSubmission,
            RenderPass, ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));
        let _on = InlineClearFlagGuard::set(Some(true));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        // 1. Non-ShaderWrite (can_write == false) RT -> rejected, falls back to render encoder!
        let mut non_uav_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        non_uav_desc.render_target = true;
        non_uav_desc.unordered_access = false;
        let tex_non_uav = m.create_texture(&non_uav_desc).expect("tex_non_uav");

        // 2. sRGB UAV RT -> accepted now that sRGB inline clears are supported.
        let mut srgb_desc = TextureDesc::d2(Format::Rgba8UnormSrgb, 8, 8);
        srgb_desc.render_target = true;
        srgb_desc.unordered_access = true;
        let tex_srgb = m.create_texture(&srgb_desc).expect("tex_srgb");

        // 3. MSAA 4x RT -> rejected.
        let msaa_td = MTLTextureDescriptor::new();
        msaa_td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        msaa_td.setTextureType(MTLTextureType::Type2DMultisample);
        // SAFETY: valid 8x8 4x MSAA descriptor.
        unsafe {
            msaa_td.setWidth(8);
            msaa_td.setHeight(8);
            msaa_td.setSampleCount(4);
        }
        msaa_td.setStorageMode(MTLStorageMode::Private);
        msaa_td.setUsage(MTLTextureUsage::RenderTarget);
        let raw_msaa = dev.newTextureWithDescriptor(&msaa_td).expect("raw_msaa");
        let tex_msaa = crate::gfx::Texture::from_raw_for_test(raw_msaa, Format::Rgba8Unorm);

        // 4. UAV color + Depth -> rejected as DepthOrStencil.
        let mut uav_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        uav_desc.render_target = true;
        uav_desc.unordered_access = true;
        let tex_uav = m.create_texture(&uav_desc).expect("tex_uav");
        let mut depth_desc = TextureDesc::d2(Format::D32Float, 8, 8);
        depth_desc.render_target = true;
        let tex_depth = m.create_texture(&depth_desc).expect("tex_depth");

        let rp_non_uav = RenderPass {
            color: vec![ColorTarget {
                texture: &tex_non_uav,
                clear: Some([1.0, 0.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(!can_inline_color_clear_mtl4(&rp_non_uav));
        assert_eq!(
            classify_inline_color_clear_mtl4(&rp_non_uav),
            InlineColorClearCheck::NoShaderWrite
        );

        let rp_srgb = RenderPass {
            color: vec![ColorTarget {
                texture: &tex_srgb,
                clear: Some([0.5, 0.5, 0.5, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(can_inline_color_clear_mtl4(&rp_srgb));

        let rp_msaa = RenderPass {
            color: vec![ColorTarget {
                texture: &tex_msaa,
                clear: Some([0.0, 1.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(!can_inline_color_clear_mtl4(&rp_msaa));

        let rp_depth = RenderPass {
            color: vec![ColorTarget {
                texture: &tex_uav,
                clear: Some([0.0, 0.0, 1.0, 1.0]),
            }],
            depth: Some(DepthTarget {
                texture: &tex_depth,
                clear: Some(1.0),
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(!can_inline_color_clear_mtl4(&rp_depth));
        assert_eq!(
            classify_inline_color_clear_mtl4(&rp_depth),
            InlineColorClearCheck::DepthOrStencil
        );

        // Execute non-UAV and depth-bearing passes on GPU to prove clean fallback to render encoder!
        let row_pitch = 256usize;
        let total_bytes = row_pitch * 8;
        let (rb_a, rb_a_ptr) = m.host_buffer(total_bytes).expect("rb_a");
        let (rb_b, rb_b_ptr) = m.host_buffer(total_bytes).expect("rb_b");
        let counts0 = inline_clear_counts_for_test();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Render(rp_non_uav),
                    Pass::Render(rp_depth),
                    Pass::Blit(vec![
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_non_uav,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [8, 8, 1],
                            dst: (&rb_a, rb_a_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_uav,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [8, 8, 1],
                            dst: (&rb_b, rb_b_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                    ]),
                ],
                signals: &[(&done, 1)],
            },
        )
        .expect("fallback submit");
        assert!(m.wait(&done, 1, 5000));
        let counts1 = inline_clear_counts_for_test();
        assert_eq!(
            counts1[InlineClearOutcome::NoShaderWrite as usize],
            counts0[InlineClearOutcome::NoShaderWrite as usize] + 1
        );
        assert_eq!(
            counts1[InlineClearOutcome::DepthOrStencil as usize],
            counts0[InlineClearOutcome::DepthOrStencil as usize] + 1
        );
        // SAFETY: GPU finished; check first pixel of each fallback-cleared RT.
        let out_a = unsafe { std::slice::from_raw_parts(rb_a_ptr, 4) };
        let out_b = unsafe { std::slice::from_raw_parts(rb_b_ptr, 4) };
        assert_eq!(out_a, &[255, 0, 0, 255], "non-UAV fallback must clear red");
        assert_eq!(out_b, &[0, 0, 255, 255], "depth fallback must clear blue");

        // Direct pixel format & texture type classifier checks.
        assert_eq!(
            inline_clear_value_kind(MTLPixelFormat::RGBA8Unorm_sRGB),
            Some(InlineClearValueKind::Float)
        );
        assert_eq!(
            inline_clear_value_kind(MTLPixelFormat::BGRA8Unorm_sRGB),
            Some(InlineClearValueKind::Float)
        );
        assert!(inline_clear_value_kind(MTLPixelFormat::Depth32Float).is_none());
        assert!(inline_clear_value_kind(MTLPixelFormat::BC7_RGBAUnorm).is_none());
        assert!(InlineClearKernel::select(MTLTextureType::TypeCube, InlineClearValueKind::Float).is_none());
    }

    #[test]
    fn mtl4_inline_color_clear_barrier_coherence_between_compute_passes() {
        use crate::backend::{
            BarrierBefore, ComputeBackend as _, Dispatch, HeapAccess, Heaps, RootArgs,
        };
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));
        let _on = InlineClearFlagGuard::set(Some(true));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        // Real GPU write -> inline color clear -> GPU texture read inside ONE open compute encoder
        // (proving both pre-clear and post-clear AGX Texture L1 barrier coherence, plus multi-RT).
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    struct WriteArgs {
                        texture2d<uint, access::write> tex;
                        uint w;
                        uint h;
                        uint val;
                        uint _pad;
                    };
                    struct ReadArgs {
                        texture2d<uint, access::read> tex;
                        device uint *out;
                        uint w;
                        uint h;
                    };
                    kernel void write_tex(constant WriteArgs &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
                        if (gid.x >= a.w || gid.y >= a.h) return;
                        a.tex.write(uint4(a.val, 0, 0, 0), gid);
                    }
                    kernel void read_tex(constant ReadArgs &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
                        if (gid.x >= a.w || gid.y >= a.h) return;
                        a.out[gid.y * a.w + gid.x] = a.tex.read(gid).x;
                    }
                    "#,
                ),
                Some(&opts),
            )
            .expect("msl");
        let fw = lib.newFunctionWithName(&NSString::from_str("write_tex")).expect("write_tex");
        let fr = lib.newFunctionWithName(&NSString::from_str("read_tex")).expect("read_tex");
        let pso_w = dev.newComputePipelineStateWithFunction_error(&fw).expect("pso_w");
        let pso_r = dev.newComputePipelineStateWithFunction_error(&fr).expect("pso_r");
        let pipe_w = crate::metal::Pipeline(pso_w, None, true, false, None);
        let pipe_r = crate::metal::Pipeline(pso_r, None, true, false, None);

        const W: usize = 19;
        const H: usize = 13;
        let mut desc_u32 = TextureDesc::d2(Format::R32Uint, W, H);
        desc_u32.render_target = true;
        desc_u32.unordered_access = true;
        let tex_u32 = m.create_texture(&desc_u32).expect("tex_u32");

        let mut desc_f16 = TextureDesc::d2(Format::Rgba16Float, W, H);
        desc_f16.render_target = true;
        desc_f16.unordered_access = true;
        let tex_f16 = m.create_texture(&desc_f16).expect("tex_f16");

        let row_pitch_f16 = (W * 8usize).next_multiple_of(256);
        let total_f16 = row_pitch_f16 * H;
        m.upload_texture(&tex_f16, 0, 0, &vec![0x5Au8; total_f16], row_pitch_f16, total_f16);

        let (out_buf, out_ptr) = m.host_buffer(W * H * 4).expect("out_buf");
        let (rb_f16, rb_f16_ptr) = m.host_buffer(total_f16).expect("rb_f16");
        // SAFETY: freshly allocated shared buffer.
        unsafe {
            std::ptr::write_bytes(out_ptr, 0, W * H * 4);
        }

        let mut w_root = Vec::with_capacity(24);
        w_root.extend_from_slice(&tex_u32.gpu_id_for_test().to_le_bytes());
        w_root.extend_from_slice(&(W as u32).to_le_bytes());
        w_root.extend_from_slice(&(H as u32).to_le_bytes());
        w_root.extend_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        w_root.extend_from_slice(&0u32.to_le_bytes());

        let mut r_root = Vec::with_capacity(24);
        r_root.extend_from_slice(&tex_u32.gpu_id_for_test().to_le_bytes());
        r_root.extend_from_slice(&out_buf.buf.gpuAddress().to_le_bytes());
        r_root.extend_from_slice(&(W as u32).to_le_bytes());
        r_root.extend_from_slice(&(H as u32).to_le_bytes());

        let mk_access = |writes_textures: bool| HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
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
        };

        let disp_write = [Dispatch {
            pipeline: &pipe_w,
            root: RootArgs(w_root),
            resources: Vec::new(),
            heaps: Heaps {
                resource: None,
                sampler: None,
            },
            heap_access: mk_access(true),
            root_heap_views: None,
            groups: [W.div_ceil(8), H.div_ceil(8), 1],
            threads_per_group: [8, 8, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }];
        let disp_read = [Dispatch {
            pipeline: &pipe_r,
            root: RootArgs(r_root),
            resources: vec![&out_buf],
            heaps: Heaps {
                resource: None,
                sampler: None,
            },
            heap_access: mk_access(false),
            root_heap_views: None,
            groups: [W.div_ceil(8), H.div_ceil(8), 1],
            threads_per_group: [8, 8, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }];

        let counts0 = inline_clear_counts_for_test();
        let m3_before = q.m3_submit_epoch();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Compute(&disp_write),
                    // Multi-attachment (R32Uint + RGBA16Float) 0-draw inline clear in the SAME encoder!
                    Pass::Render(RenderPass {
                        color: vec![
                            ColorTarget {
                                texture: &tex_u32,
                                clear: Some([999_999.0, 0.0, 0.0, 0.0]),
                            },
                            ColorTarget {
                                texture: &tex_f16,
                                clear: Some([1.0, 2.0, 3.0, 4.0]),
                            },
                        ],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    Pass::Compute(&disp_read),
                    Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                        src: &tex_f16,
                        src_mip: 0,
                        src_slice: 0,
                        src_origin: [0, 0, 0],
                        size: [W, H, 1],
                        dst: (&rb_f16, rb_f16_ptr),
                        row_pitch: row_pitch_f16,
                        slice_pitch: total_f16,
                        len: total_f16,
                    }]),
                ],
                signals: &[(&done, 1)],
            },
        )
        .expect("compute-clear-compute submit");
        assert!(m.wait(&done, 1, 5000));
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks");
        let counts1 = inline_clear_counts_for_test();
        assert_eq!(
            counts1[InlineClearOutcome::Inlined as usize],
            counts0[InlineClearOutcome::Inlined as usize] + 1
        );
        // SAFETY: GPU finished; verify compute read saw exact cleared value for all 19x13 texels.
        let out_u32 = unsafe { std::slice::from_raw_parts(out_ptr.cast::<u32>(), W * H) };
        assert!(
            out_u32.iter().all(|&v| v == 999_999),
            "subsequent compute shader must observe inline-cleared texels via AGX Texture L1 barrier; first 8 = {:?}",
            &out_u32[..8]
        );
        // Verify second attachment (RGBA16Float: [1.0, 2.0, 3.0, 4.0]) was cleared too.
        let want_f16: [u16; 4] = [0x3C00, 0x4000, 0x4200, 0x4400];
        let out_f16 = unsafe { std::slice::from_raw_parts(rb_f16_ptr, total_f16) };
        for y in 0..H {
            for x in 0..W {
                let off = y * row_pitch_f16 + x * 8;
                let got = [
                    u16::from_le_bytes([out_f16[off], out_f16[off + 1]]),
                    u16::from_le_bytes([out_f16[off + 2], out_f16[off + 3]]),
                    u16::from_le_bytes([out_f16[off + 4], out_f16[off + 5]]),
                    u16::from_le_bytes([out_f16[off + 6], out_f16[off + 7]]),
                ];
                assert_eq!(got, want_f16, "f16 pixel ({x},{y}) must match");
            }
        }
    }

    #[test]
    fn mtl4_inline_color_clear_srgb_matches_load_action_clear_bit_exact() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");
        let mut fence_val = 0u64;

        const W: usize = 13;
        const H: usize = 9;
        let row_pitch = (W * 4).next_multiple_of(256);
        let total_bytes = row_pitch * H;

        let colors: &[([f64; 4], &str)] = &[
            ([0.0, 0.0, 0.0, 0.0], "zero"),
            ([1.0, 1.0, 1.0, 1.0], "one"),
            ([0.214, 0.5, 0.73, 0.5], "midtones(0.214,0.5,0.73,a=0.5)"),
            ([0.001, 0.0031308, 0.05, 0.25], "toe-and-knee"),
            ([-0.25, 1.5, 0.214, 0.73], "clamped-out-of-range"),
        ];

        for &(fmt, fmt_label) in &[
            (Format::Rgba8UnormSrgb, "RGBA8Unorm_sRGB"),
            (Format::Bgra8UnormSrgb, "BGRA8Unorm_sRGB"),
        ] {
            let mut desc = TextureDesc::d2(fmt, W, H);
            desc.render_target = true;
            desc.unordered_access = true;
            let tex_ref = m.create_texture(&desc).expect("tex_ref");
            let tex_inl = m.create_texture(&desc).expect("tex_inl");
            let (rb_ref, rb_ref_ptr) = m.host_buffer(total_bytes).expect("rb_ref");
            let (rb_inl, rb_inl_ptr) = m.host_buffer(total_bytes).expect("rb_inl");

            for &(color, c_label) in colors {
                let sentinel = vec![0xA5u8; total_bytes];
                m.upload_texture(&tex_ref, 0, 0, &sentinel, row_pitch, total_bytes);
                m.upload_texture(&tex_inl, 0, 0, &sentinel, row_pitch, total_bytes);

                let m3_before = q.m3_submit_epoch();
                {
                    let _off = InlineClearFlagGuard::set(Some(false));
                    fence_val += 1;
                    m.submit_passes(
                        &q,
                        &PassSubmission {
                            waits: &[],
                            passes: &[
                                Pass::Render(RenderPass {
                                    color: vec![ColorTarget {
                                        texture: &tex_ref,
                                        clear: Some(color),
                                    }],
                                    depth: None,
                                    draws: Vec::new(),
                                    barrier_before: false,
                                    discard_color_mask: 0,
                                    discard_depth: false,
                                }),
                                Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                    src: &tex_ref,
                                    src_mip: 0,
                                    src_slice: 0,
                                    src_origin: [0, 0, 0],
                                    size: [W, H, 1],
                                    dst: (&rb_ref, rb_ref_ptr),
                                    row_pitch,
                                    slice_pitch: total_bytes,
                                    len: total_bytes,
                                }]),
                            ],
                            signals: &[(&done, fence_val)],
                        },
                    )
                    .expect("srgb ref submit");
                    assert!(m.wait(&done, fence_val, 5000));
                }
                {
                    let _on = InlineClearFlagGuard::set(Some(true));
                    let counts0 = inline_clear_counts_for_test();
                    fence_val += 1;
                    let rp = RenderPass {
                        color: vec![ColorTarget {
                            texture: &tex_inl,
                            clear: Some(color),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    };
                    assert!(
                        crate::gfx::can_inline_color_clear_mtl4(&rp),
                        "{fmt_label}/{c_label}: must be eligible for inline clear"
                    );
                    m.submit_passes(
                        &q,
                        &PassSubmission {
                            waits: &[],
                            passes: &[
                                Pass::Render(rp),
                                Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                    src: &tex_inl,
                                    src_mip: 0,
                                    src_slice: 0,
                                    src_origin: [0, 0, 0],
                                    size: [W, H, 1],
                                    dst: (&rb_inl, rb_inl_ptr),
                                    row_pitch,
                                    slice_pitch: total_bytes,
                                    len: total_bytes,
                                }]),
                            ],
                            signals: &[(&done, fence_val)],
                        },
                    )
                    .expect("srgb inline submit");
                    assert!(m.wait(&done, fence_val, 5000));
                    let counts1 = inline_clear_counts_for_test();
                    assert_eq!(
                        counts1[InlineClearOutcome::Inlined as usize],
                        counts0[InlineClearOutcome::Inlined as usize] + 1,
                        "{fmt_label}/{c_label}: must record 1 inlined clear"
                    );
                }
                assert_eq!(q.m3_submit_epoch(), m3_before, "zero M3 fallbacks");

                // SAFETY: GPU finished; readback buffer is stable.
                let ref_bytes = unsafe { std::slice::from_raw_parts(rb_ref_ptr, total_bytes) };
                // SAFETY: GPU finished; readback buffer is stable.
                let inl_bytes = unsafe { std::slice::from_raw_parts(rb_inl_ptr, total_bytes) };
                for y in 0..H {
                    let a = y * row_pitch;
                    let b = a + W * 4;
                    assert_eq!(
                        &inl_bytes[a..b],
                        &ref_bytes[a..b],
                        "{fmt_label}/{c_label}: row {y} first pixel inline={:?} vs ref={:?}",
                        &inl_bytes[a..a + 4],
                        &ref_bytes[a..a + 4]
                    );
                }
            }
        }
    }

    #[test]
    fn mtl4_inline_color_clear_3d_matches_load_action_clear_bit_exact() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TexDim, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");
        let mut fence_val = 0u64;

        const W: usize = 11;
        const H: usize = 9;
        const D: usize = 3;

        let cases: &[(Format, usize, [f64; 4], &str)] = &[
            (Format::Rgba16Float, 8, [0.5, -1.25, 3.0, 1.0], "3D RGBA16Float"),
            (Format::R32Uint, 4, [42_424.0, 0.0, 0.0, 0.0], "3D R32Uint"),
            (Format::Rgba16Sint, 8, [-11.0, 22.0, -33.0, 44.0], "3D RGBA16Sint"),
        ];

        for &(fmt, bpp, color, label) in cases {
            let row_pitch = (W * bpp).next_multiple_of(256);
            let slice_bytes = row_pitch * H;
            let total_bytes = slice_bytes * D;
            let mut desc = TextureDesc::d2(fmt, W, H);
            desc.dim = TexDim::D3;
            desc.depth_or_layers = D;
            desc.render_target = true;
            desc.unordered_access = true;
            let tex_ref = m.create_texture(&desc).expect("tex_ref");
            let tex_inl = m.create_texture(&desc).expect("tex_inl");

            let mut sentinel = vec![0u8; total_bytes];
            for z in 0..D {
                sentinel[z * slice_bytes..(z + 1) * slice_bytes]
                    .fill(0x21u8.wrapping_add((z as u8) * 0x33));
            }
            m.upload_texture(&tex_ref, 0, 0, &sentinel, row_pitch, slice_bytes);
            m.upload_texture(&tex_inl, 0, 0, &sentinel, row_pitch, slice_bytes);

            let (rb_ref, rb_ref_ptr) = m.host_buffer(total_bytes).expect("rb_ref");
            let (rb_inl, rb_inl_ptr) = m.host_buffer(total_bytes).expect("rb_inl");

            {
                let _off = InlineClearFlagGuard::set(Some(false));
                fence_val += 1;
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::Render(RenderPass {
                                color: vec![ColorTarget {
                                    texture: &tex_ref,
                                    clear: Some(color),
                                }],
                                depth: None,
                                draws: Vec::new(),
                                barrier_before: false,
                                discard_color_mask: 0,
                                discard_depth: false,
                            }),
                            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                src: &tex_ref,
                                src_mip: 0,
                                src_slice: 0,
                                src_origin: [0, 0, 0],
                                size: [W, H, D],
                                dst: (&rb_ref, rb_ref_ptr),
                                row_pitch,
                                slice_pitch: slice_bytes,
                                len: total_bytes,
                            }]),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("3d ref submit");
                assert!(m.wait(&done, fence_val, 5000));
            }
            {
                let _on = InlineClearFlagGuard::set(Some(true));
                let counts0 = inline_clear_counts_for_test();
                fence_val += 1;
                let rp = RenderPass {
                    color: vec![ColorTarget {
                        texture: &tex_inl,
                        clear: Some(color),
                    }],
                    depth: None,
                    draws: Vec::new(),
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                };
                assert!(crate::gfx::can_inline_color_clear_mtl4(&rp), "{label}");
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::Render(rp),
                            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                src: &tex_inl,
                                src_mip: 0,
                                src_slice: 0,
                                src_origin: [0, 0, 0],
                                size: [W, H, D],
                                dst: (&rb_inl, rb_inl_ptr),
                                row_pitch,
                                slice_pitch: slice_bytes,
                                len: total_bytes,
                            }]),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("3d inline submit");
                assert!(m.wait(&done, fence_val, 5000));
                let counts1 = inline_clear_counts_for_test();
                assert_eq!(
                    counts1[InlineClearOutcome::Inlined as usize],
                    counts0[InlineClearOutcome::Inlined as usize] + 1,
                    "{label}: must inline"
                );
            }

            // SAFETY: GPU finished; readback buffer is stable.
            let ref_all = unsafe { std::slice::from_raw_parts(rb_ref_ptr, total_bytes) };
            // SAFETY: GPU finished; readback buffer is stable.
            let inl_all = unsafe { std::slice::from_raw_parts(rb_inl_ptr, total_bytes) };
            for z in 0..D {
                for y in 0..H {
                    let a = z * slice_bytes + y * row_pitch;
                    let b = a + W * bpp;
                    assert_eq!(
                        &inl_all[a..b],
                        &ref_all[a..b],
                        "{label}: depth {z} row {y} must match MTLLoadAction::Clear bit-for-bit"
                    );
                }
            }
            // Depth planes 1..D must remain untouched when target_layers == 1.
            for z in 1..D {
                let want = 0x21u8.wrapping_add((z as u8) * 0x33);
                for y in 0..H {
                    let a = z * slice_bytes + y * row_pitch;
                    let b = a + W * bpp;
                    assert!(
                        inl_all[a..b].iter().all(|&v| v == want),
                        "{label}: depth {z} must remain untouched"
                    );
                }
            }
        }
    }

    #[test]
    fn mtl4_inline_color_clear_batches_disjoint_and_flushes_on_overlap_or_barrier() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));
        let _on = InlineClearFlagGuard::set(Some(true));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        const W: usize = 16;
        const H: usize = 16;
        let row_pitch = 256usize;
        let total_bytes = row_pitch * H;

        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, W, H);
        desc.render_target = true;
        desc.unordered_access = true;
        let tex_a = m.create_texture(&desc).expect("tex_a");
        let tex_b = m.create_texture(&desc).expect("tex_b");
        let tex_c = m.create_texture(&desc).expect("tex_c");
        let (seed_buf, seed_ptr) = m.host_buffer(total_bytes).expect("seed_buf");
        // SAFETY: freshly allocated host buffer.
        unsafe { std::ptr::write_bytes(seed_ptr, 0x77, total_bytes) };

        let (rb_a, rb_a_ptr) = m.host_buffer(total_bytes).expect("rb_a");
        let (rb_b, rb_b_ptr) = m.host_buffer(total_bytes).expect("rb_b");
        let (rb_c, rb_c_ptr) = m.host_buffer(total_bytes).expect("rb_c");

        // 1. Prior Blit + 3 consecutive DISJOINT 0-draw inline clears (same D2Float kernel) + Blit readback:
        //    MUST emit EXACTLY 1 pre-barrier, 0 intra-barriers, 1 post-barrier, and 1 set_pipeline!
        let b0 = inline_clear_barriers_for_test();
        let c0 = inline_clear_counts_for_test();
        let m3_before = q.m3_submit_epoch();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Blit(vec![BlitOp::Fill {
                        dst: (&seed_buf, seed_ptr),
                        len: 64,
                        value: 0x33,
                    }]),
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &tex_a,
                            clear: Some([1.0, 0.0, 0.0, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &tex_b,
                            clear: Some([0.0, 1.0, 0.0, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &tex_c,
                            clear: Some([0.0, 0.0, 1.0, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    Pass::Blit(vec![
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_a,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [W, H, 1],
                            dst: (&rb_a, rb_a_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_b,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [W, H, 1],
                            dst: (&rb_b, rb_b_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_c,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [W, H, 1],
                            dst: (&rb_c, rb_c_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                    ]),
                ],
                signals: &[(&done, 1)],
            },
        )
        .expect("3 disjoint clears");
        assert!(m.wait(&done, 1, 5000));
        assert_eq!(q.m3_submit_epoch(), m3_before);

        let b1 = inline_clear_barriers_for_test();
        let c1 = inline_clear_counts_for_test();
        assert_eq!(
            c1[InlineClearOutcome::Inlined as usize] - c0[InlineClearOutcome::Inlined as usize],
            3,
            "all 3 passes must be inlined"
        );
        assert_eq!(
            b1[InlineClearBarrierKind::Pre as usize] - b0[InlineClearBarrierKind::Pre as usize],
            1,
            "3 consecutive disjoint clears must share 1 pre-barrier"
        );
        assert_eq!(
            b1[InlineClearBarrierKind::Intra as usize]
                - b0[InlineClearBarrierKind::Intra as usize],
            0,
            "disjoint clears must emit 0 intra-batch barriers"
        );
        assert_eq!(
            b1[InlineClearBarrierKind::Post as usize] - b0[InlineClearBarrierKind::Post as usize],
            1,
            "3 consecutive disjoint clears must share 1 deferred post-barrier"
        );
        assert_eq!(
            b1[InlineClearBarrierKind::PipelineSet as usize]
                - b0[InlineClearBarrierKind::PipelineSet as usize],
            1,
            "3 consecutive same-kernel clears must call set_pipeline only once"
        );

        for (ptr, want, name) in [
            (rb_a_ptr, [255u8, 0, 0, 255], "tex_a"),
            (rb_b_ptr, [0u8, 255, 0, 255], "tex_b"),
            (rb_c_ptr, [0u8, 0, 255, 255], "tex_c"),
        ] {
            // SAFETY: GPU finished; readback buffer is stable.
            let bytes = unsafe { std::slice::from_raw_parts(ptr, total_bytes) };
            for y in 0..H {
                for x in 0..W {
                    let off = y * row_pitch + x * 4;
                    assert_eq!(&bytes[off..off + 4], &want, "{name} ({x},{y})");
                }
            }
        }

        // 2. Overlapping root (`Pass::Render` clear on tex_a -> `Pass::ClearColorRects` on tex_a,
        //    which cannot be store-elided because the rect is partial) AND explicit
        //    `barrier_before == true` on disjoint `tex_b`:
        //    MUST flush an intra-batch barrier for BOTH cases!
        let overlap_rect = [crate::resources::ClearRect {
            left: 0,
            top: 0,
            right: 8,
            bottom: 8,
        }];
        let b2 = inline_clear_barriers_for_test();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &tex_a,
                            clear: Some([1.0, 0.0, 0.0, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    // Overlapping root (same tex_a) -> intra-batch barrier #1.
                    Pass::ClearColorRects {
                        target: &tex_a,
                        color: [1.0, 1.0, 0.0, 1.0],
                        rects: &overlap_rect,
                    },
                    // Disjoint root but `barrier_before == true` -> intra-batch barrier #2.
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &tex_b,
                            clear: Some([0.0, 1.0, 1.0, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: true,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                    Pass::Blit(vec![
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_a,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [W, H, 1],
                            dst: (&rb_a, rb_a_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                        BlitOp::CopyTextureToBuffer {
                            src: &tex_b,
                            src_mip: 0,
                            src_slice: 0,
                            src_origin: [0, 0, 0],
                            size: [W, H, 1],
                            dst: (&rb_b, rb_b_ptr),
                            row_pitch,
                            slice_pitch: total_bytes,
                            len: total_bytes,
                        },
                    ]),
                ],
                signals: &[(&done, 2)],
            },
        )
        .expect("overlap + barrier_before");
        assert!(m.wait(&done, 2, 5000));

        let b3 = inline_clear_barriers_for_test();
        assert_eq!(
            b3[InlineClearBarrierKind::Intra as usize]
                - b2[InlineClearBarrierKind::Intra as usize],
            2,
            "overlapping root + barrier_before must emit exactly 2 intra-batch barriers"
        );
        assert_eq!(
            b3[InlineClearBarrierKind::Post as usize] - b2[InlineClearBarrierKind::Post as usize],
            1,
            "still only 1 deferred post-barrier at the end of the batch"
        );
        // SAFETY: GPU finished; yellow rect [0..8, 0..8] overwrote red on tex_a, rest stays red.
        let out_a = unsafe { std::slice::from_raw_parts(rb_a_ptr, total_bytes) };
        // SAFETY: GPU finished; tex_b readback buffer is stable.
        let out_b = unsafe { std::slice::from_raw_parts(rb_b_ptr, total_bytes) };
        for y in 0..H {
            for x in 0..W {
                let off = y * row_pitch + x * 4;
                let want_a = if x < 8 && y < 8 {
                    [255u8, 255, 0, 255]
                } else {
                    [255u8, 0, 0, 255]
                };
                assert_eq!(&out_a[off..off + 4], &want_a, "tex_a ({x},{y})");
                assert_eq!(&out_b[off..off + 4], &[0, 255, 255, 255], "tex_b cyan ({x},{y})");
            }
        }
    }

    #[test]
    fn mtl4_inline_clear_color_rects_partial_regions_bit_exact() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{
            BlitOp, ClearRect, Format, GraphicsBackend as _, Pass, PassSubmission,
            ResourceBackend as _, TexDim, TextureDesc, ViewDesc,
        };

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        struct AsyncReset(Option<bool>);
        impl Drop for AsyncReset {
            fn drop(&mut self) {
                crate::gfx::async_encode::set_async_encode_for_test(self.0);
            }
        }
        let _guard = Mtl4TestFlagsGuard::set(Some(true), Some(true), Some(false));
        let _async_reset =
            AsyncReset(crate::gfx::async_encode::set_async_encode_for_test(Some(false)));

        let m = Metal::new().expect("Metal").with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");
        let mut fence_val = 0u64;

        // 1. Type2D (RGBA8Unorm + RGBA8Unorm_sRGB + R32Uint): compare inline ClearColorRects vs
        //    flag-OFF scratch ClearColorRects across every pixel (inside and outside partial rects),
        //    including 2 consecutive ClearColorRects on the SAME target with overlapping rects!
        const W: usize = 23;
        const H: usize = 19;
        let rects1 = [
            ClearRect { left: 2, top: 3, right: 11, bottom: 10 },
            ClearRect { left: 15, top: 1, right: 22, bottom: 7 },
        ];
        // Second pass overlaps rects1[0] at [5..14, 6..15] with a DIFFERENT color.
        let rects2 = [ClearRect { left: 5, top: 6, right: 14, bottom: 15 }];

        type RectCase = (Format, usize, [f64; 4], [f64; 4], &'static str);
        let cases: &[RectCase] = &[
            (
                Format::Rgba8Unorm,
                4,
                [0.25, 0.5, 0.75, 1.0],
                [1.0, 0.0, 0.5, 0.25],
                "Rects RGBA8Unorm",
            ),
            (
                Format::Rgba8UnormSrgb,
                4,
                [0.214, 0.5, 0.73, 1.0],
                [0.05, 0.8, 0.1, 0.5],
                "Rects RGBA8Unorm_sRGB",
            ),
            (
                Format::R32Uint,
                4,
                [111_222.0, 0.0, 0.0, 0.0],
                [f64::INFINITY, 0.0, 0.0, 0.0],
                "Rects R32Uint",
            ),
        ];

        for &(fmt, bpp, color1, color2, label) in cases {
            let row_pitch = (W * bpp).next_multiple_of(256);
            let total_bytes = row_pitch * H;
            let mut desc = TextureDesc::d2(fmt, W, H);
            desc.render_target = true;
            desc.unordered_access = true;
            let tex_ref = m.create_texture(&desc).expect("tex_ref");
            let tex_inl = m.create_texture(&desc).expect("tex_inl");

            // Distinct per-pixel background pattern so any unintended overwrite is immediately caught.
            let mut bg = vec![0u8; total_bytes];
            for y in 0..H {
                for x in 0..W {
                    let off = y * row_pitch + x * bpp;
                    for k in 0..bpp {
                        bg[off + k] = ((x * 7 + y * 13 + k * 29 + 17) & 0xFF) as u8;
                    }
                }
            }
            m.upload_texture(&tex_ref, 0, 0, &bg, row_pitch, total_bytes);
            m.upload_texture(&tex_inl, 0, 0, &bg, row_pitch, total_bytes);

            let (rb_ref, rb_ref_ptr) = m.host_buffer(total_bytes).expect("rb_ref");
            let (rb_inl, rb_inl_ptr) = m.host_buffer(total_bytes).expect("rb_inl");

            // Reference path (flag OFF: scratch RT clear + blit copy).
            {
                let _off = InlineClearFlagGuard::set(Some(false));
                assert!(!crate::gfx::can_inline_clear_color_rects_mtl4(&tex_ref));
                fence_val += 1;
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::ClearColorRects {
                                target: &tex_ref,
                                color: color1,
                                rects: &rects1,
                            },
                            Pass::ClearColorRects {
                                target: &tex_ref,
                                color: color2,
                                rects: &rects2,
                            },
                            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                src: &tex_ref,
                                src_mip: 0,
                                src_slice: 0,
                                src_origin: [0, 0, 0],
                                size: [W, H, 1],
                                dst: (&rb_ref, rb_ref_ptr),
                                row_pitch,
                                slice_pitch: total_bytes,
                                len: total_bytes,
                            }]),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("rect ref submit");
                assert!(m.wait(&done, fence_val, 5000));
            }

            // Inline path (flag ON: direct compute dispatch with origin_x/origin_y).
            {
                let _on = InlineClearFlagGuard::set(Some(true));
                assert!(crate::gfx::can_inline_clear_color_rects_mtl4(&tex_inl), "{label}");
                let b0 = inline_clear_barriers_for_test();
                fence_val += 1;
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::ClearColorRects {
                                target: &tex_inl,
                                color: color1,
                                rects: &rects1,
                            },
                            Pass::ClearColorRects {
                                target: &tex_inl,
                                color: color2,
                                rects: &rects2,
                            },
                            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                                src: &tex_inl,
                                src_mip: 0,
                                src_slice: 0,
                                src_origin: [0, 0, 0],
                                size: [W, H, 1],
                                dst: (&rb_inl, rb_inl_ptr),
                                row_pitch,
                                slice_pitch: total_bytes,
                                len: total_bytes,
                            }]),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("rect inline submit");
                assert!(m.wait(&done, fence_val, 5000));
                let b1 = inline_clear_barriers_for_test();
                assert_eq!(
                    b1[InlineClearBarrierKind::RectInlined as usize]
                        - b0[InlineClearBarrierKind::RectInlined as usize],
                    2,
                    "{label}: both ClearColorRects passes must take inline compute path"
                );
                assert_eq!(
                    b1[InlineClearBarrierKind::Intra as usize]
                        - b0[InlineClearBarrierKind::Intra as usize],
                    1,
                    "{label}: consecutive ClearColorRects on same root must emit 1 intra-batch barrier"
                );
            }

            // SAFETY: GPU finished; reference readback buffer is stable.
            let ref_bytes = unsafe { std::slice::from_raw_parts(rb_ref_ptr, total_bytes) };
            // SAFETY: GPU finished; inline readback buffer is stable.
            let inl_bytes = unsafe { std::slice::from_raw_parts(rb_inl_ptr, total_bytes) };
            let in_rect = |x: usize, y: usize, r: ClearRect| {
                (x as i32) >= r.left
                    && (x as i32) < r.right
                    && (y as i32) >= r.top
                    && (y as i32) < r.bottom
            };
            for y in 0..H {
                for x in 0..W {
                    let off = y * row_pitch + x * bpp;
                    assert_eq!(
                        &inl_bytes[off..off + bpp],
                        &ref_bytes[off..off + bpp],
                        "{label}: pixel ({x},{y}) must match reference ClearColorRects bit-for-bit"
                    );
                    let touched = rects1.iter().chain(rects2.iter()).any(|&r| in_rect(x, y, r));
                    if !touched {
                        assert_eq!(
                            &inl_bytes[off..off + bpp],
                            &bg[off..off + bpp],
                            "{label}: untouched pixel ({x},{y}) must stay bit-exact background"
                        );
                    }
                }
            }
        }

        // 2. Layered Type2DArray partial rect clear (all slices cleared in rect, untouched outside).
        {
            const SLICES: usize = 3;
            let row_pitch = (W * 8).next_multiple_of(256);
            let slice_bytes = row_pitch * H;
            let mut desc = TextureDesc::d2(Format::Rgba16Float, W, H);
            desc.dim = TexDim::D2Array;
            desc.depth_or_layers = SLICES;
            desc.render_target = true;
            desc.unordered_access = true;
            let tex_ref = m.create_texture(&desc).expect("arr_ref");
            let tex_inl = m.create_texture(&desc).expect("arr_inl");
            let view_desc = ViewDesc {
                format: Format::Rgba16Float,
                dim: Some(crate::resources::ViewDim::D2Array),
                mips: (0, 1),
                slices: (0, SLICES),
                swizzle: ViewDesc::IDENTITY,
            };
            let view_ref = m.create_layered_target_view(&tex_ref, &view_desc).expect("vref");
            let view_inl = m.create_layered_target_view(&tex_inl, &view_desc).expect("vinl");
            for s in 0..SLICES {
                let pat = vec![0x44u8.wrapping_add((s as u8) * 0x19); slice_bytes];
                m.upload_texture(&tex_ref, 0, s, &pat, row_pitch, slice_bytes);
                m.upload_texture(&tex_inl, 0, s, &pat, row_pitch, slice_bytes);
            }
            let (rb_ref, rb_ref_ptr) = m.host_buffer(slice_bytes * SLICES).expect("rb_ref");
            let (rb_inl, rb_inl_ptr) = m.host_buffer(slice_bytes * SLICES).expect("rb_inl");

            {
                let _off = InlineClearFlagGuard::set(Some(false));
                fence_val += 1;
                let mut blits = Vec::new();
                for s in 0..SLICES {
                    // SAFETY: within allocated slice_bytes * SLICES buffer.
                    let dst_ptr = unsafe { rb_ref_ptr.add(s * slice_bytes) };
                    blits.push(BlitOp::CopyTextureToBuffer {
                        src: &tex_ref,
                        src_mip: 0,
                        src_slice: s,
                        src_origin: [0, 0, 0],
                        size: [W, H, 1],
                        dst: (&rb_ref, dst_ptr),
                        row_pitch,
                        slice_pitch: slice_bytes,
                        len: slice_bytes,
                    });
                }
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::ClearColorRects {
                                target: &view_ref,
                                color: [1.5, -2.5, 0.25, 1.0],
                                rects: &rects1,
                            },
                            Pass::Blit(blits),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("arr rect ref");
                assert!(m.wait(&done, fence_val, 5000));
            }
            {
                let _on = InlineClearFlagGuard::set(Some(true));
                assert!(crate::gfx::can_inline_clear_color_rects_mtl4(&view_inl));
                fence_val += 1;
                let mut blits = Vec::new();
                for s in 0..SLICES {
                    // SAFETY: within allocated slice_bytes * SLICES buffer.
                    let dst_ptr = unsafe { rb_inl_ptr.add(s * slice_bytes) };
                    blits.push(BlitOp::CopyTextureToBuffer {
                        src: &tex_inl,
                        src_mip: 0,
                        src_slice: s,
                        src_origin: [0, 0, 0],
                        size: [W, H, 1],
                        dst: (&rb_inl, dst_ptr),
                        row_pitch,
                        slice_pitch: slice_bytes,
                        len: slice_bytes,
                    });
                }
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::ClearColorRects {
                                target: &view_inl,
                                color: [1.5, -2.5, 0.25, 1.0],
                                rects: &rects1,
                            },
                            Pass::Blit(blits),
                        ],
                        signals: &[(&done, fence_val)],
                    },
                )
                .expect("arr rect inline");
                assert!(m.wait(&done, fence_val, 5000));
            }
            // SAFETY: GPU finished; reference slice readback buffer is stable.
            let ref_all = unsafe { std::slice::from_raw_parts(rb_ref_ptr, slice_bytes * SLICES) };
            // SAFETY: GPU finished; inline slice readback buffer is stable.
            let inl_all = unsafe { std::slice::from_raw_parts(rb_inl_ptr, slice_bytes * SLICES) };
            for s in 0..SLICES {
                for y in 0..H {
                    let a = s * slice_bytes + y * row_pitch;
                    let b = a + W * 8;
                    assert_eq!(
                        &inl_all[a..b],
                        &ref_all[a..b],
                        "2DArray rect slice {s} row {y} must match bit-for-bit"
                    );
                }
            }
        }
    }
}
