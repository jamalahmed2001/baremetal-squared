//! Off-lock asynchronous Metal command-buffer encoding (`BAREMETAL_METAL_ENCODE_WORKER=1`).
//!
//! The coordinator thread (under the title lock) commits dirty residency sets, pre-plans compute
//! hazards/dependencies, allocates and `enqueue()`s the `MTLCommandBuffer` on the Metal queue
//! (locking in strict FIFO GPU order), encodes any pending guest descriptor commands, captures
//! flat-slab `OwnedPassBundle` data (zero per-draw/per-dispatch heap allocations), and immediately
//! hands encoding + `cb.commit()` to a dedicated `QOS_CLASS_USER_INTERACTIVE` worker thread so
//! Metal encoding overlaps directly with the next submission's CPU `prep`.

use super::parallel_submit::{
    PendingChunkCommit, SideEncode, SideQueueWorker, WorkerShared,
    encode_and_commit_chunk, encode_and_commit_chunk_ex,
    encode_chunk_into_open_cb,
};
use super::*;
use crate::backend::{BarrierBefore, Dispatch};
use crate::encode_parallel::{EncodeContext, ReorderCommitQueue, SendObj};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Condvar, Mutex, OnceLock, mpsc};
use std::time::Duration;

const QUEUE_CAPACITY: usize = 64;

static ASYNC_PENDING: AtomicUsize = AtomicUsize::new(0);
static ASYNC_COMMITTED_SERIAL: AtomicU64 = AtomicU64::new(0);
/// Open (uncommitted) batch CBs held by the async encode worker (`BAREMETAL_ASYNC_CB_BATCH`).
static ASYNC_OPEN_CBS: AtomicUsize = AtomicUsize::new(0);
static BATCH_COMMITTED: AtomicUsize = AtomicUsize::new(0);
static BATCH_JOBS_MERGED: AtomicUsize = AtomicUsize::new(0);
static IDLE_SYNC: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();
static WORKER_TX: OnceLock<mpsc::SyncSender<WorkerMsg>> = OnceLock::new();
/// Per-queue fence carry for the single FIFO async encode worker (`BAREMETAL_QUEUE_FENCE_ORDER`).
/// Maps `queue_id -> (fence_started, last_enc_render)`.
static WORKER_FENCE_STATE: OnceLock<Mutex<HashMap<usize, (bool, bool)>>> = OnceLock::new();
/// Last `queue.2` signal seq from a refuse-fill event fallback on a fence-ordered async CB.
static WORKER_EVENT_SEQ: OnceLock<Mutex<HashMap<usize, u64>>> = OnceLock::new();
/// Per-queue count of async jobs queued in the worker channel or held in an uncommitted `OpenBatchCb`.
static WORKER_QUEUED_JOBS: OnceLock<Mutex<HashMap<usize, u64>>> = OnceLock::new();

fn worker_fence_state() -> &'static Mutex<HashMap<usize, (bool, bool)>> {
    WORKER_FENCE_STATE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn worker_event_seq() -> &'static Mutex<HashMap<usize, u64>> {
    WORKER_EVENT_SEQ.get_or_init(|| Mutex::new(HashMap::new()))
}

fn worker_queued_jobs() -> &'static Mutex<HashMap<usize, u64>> {
    WORKER_QUEUED_JOBS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn add_queued_for_queue(queue_id: usize, n: u64) {
    if n == 0 {
        return;
    }
    let mut map = worker_queued_jobs()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *map.entry(queue_id).or_insert(0) += n;
}

fn sub_queued_for_queue(queue_id: usize, n: u64) {
    if n == 0 {
        return;
    }
    let mut map = worker_queued_jobs()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = map.get_mut(&queue_id) {
        *slot = slot.saturating_sub(n);
        if *slot == 0 {
            map.remove(&queue_id);
        }
    }
}

/// Number of async submissions for `queue_id` not yet pushed into `FLIGHTS`.
#[inline]
pub(crate) fn queued_for_queue(queue_id: usize) -> u64 {
    if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0
        && ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) == 0
    {
        return 0;
    }
    worker_queued_jobs()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&queue_id)
        .copied()
        .unwrap_or(0)
}

fn has_worker_fence_state(queue_id: usize) -> bool {
    worker_fence_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&queue_id)
        || worker_event_seq()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&queue_id)
}

#[inline]
pub(crate) fn has_worker_fence_state_for(queue_id: usize) -> bool {
    if WORKER_FENCE_STATE.get().is_none() && WORKER_EVENT_SEQ.get().is_none() {
        return false;
    }
    has_worker_fence_state(queue_id)
}

#[cfg(test)]
thread_local! {
    static ASYNC_ENCODE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ASYNC_CB_BATCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ASYNC_CB_COALESCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ASYNC_CB_SAME_QUEUE_MERGE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_async_encode_for_test(on: Option<bool>) -> Option<bool> {
    ASYNC_ENCODE_TEST.with(|c| c.replace(on))
}

fn async_cb_batch_enabled() -> bool {
    static ENV_ON: OnceLock<bool> = OnceLock::new();
    let env_on = *ENV_ON
        .get_or_init(|| std::env::var("BAREMETAL_ASYNC_CB_BATCH").ok().as_deref() == Some("1"));
    #[cfg(test)]
    if let Some(override_on) = TEST_ASYNC_CB_BATCH.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

/// `BAREMETAL_ASYNC_CB_COALESCE=1`: hold open batch CBs longer (no min-inflight flush,
/// 8 ms idle window, 160-pass cap) and allow same-queue fence signal→wait chains to stay in
/// one CB so consecutive non-CPU-blocking submits merge toward ≤10 CBs/frame.
fn async_cb_coalesce_enabled() -> bool {
    #[cfg(test)]
    if let Some(override_on) = TEST_ASYNC_CB_COALESCE.with(|c| c.get()) {
        return override_on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_ASYNC_CB_COALESCE").ok().as_deref() == Some("1"))
}

/// `BAREMETAL_ASYNC_CB_SAME_QUEUE_MERGE=1` (opt-in, default off): allow same-queue fence
/// signal→wait chains to stay in the open `WorkerBatch` CB while keeping safe `min_inflight = 1`
/// and a short `1500 us` idle window (never triggers `COALESCE=1`'s 8 ms / `min_inflight = 0`
/// GPU starvation).
fn async_cb_same_queue_merge_enabled() -> bool {
    #[cfg(test)]
    if let Some(override_on) = TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.get()) {
        return override_on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BAREMETAL_ASYNC_CB_SAME_QUEUE_MERGE").ok().as_deref() == Some("1")
    })
}

/// Whether a submission can append into the worker-owned open batch CB (HW-RT binds allowed via
/// coordinator VRT1 heap-slot patching + explicit `hw_rt_wait` + RT residency set; persistent
/// `BAREMETAL_QUEUE_FENCE_ORDER=1` allowed when the queue fence is active and not leaving fence mode).
fn should_use_worker_batch(
    batch_enabled: bool,
    set_on_queue: bool,
    fence_on_barrier: bool,
    queue_fence_order: bool,
    has_queue_fence: bool,
    leaving_queue_fence: bool,
    side_min_dispatches: usize,
) -> bool {
    batch_enabled
        && set_on_queue
        && !fence_on_barrier
        && !leaving_queue_fence
        && (!queue_fence_order || has_queue_fence)
        && side_min_dispatches == 0
}

/// Commit-before-append decision for open batch CBs (`allow_same_queue_signal_wait` keeps
/// true self-signaled same-queue signal→wait chains in one CB while forcing a commit before any
/// unsatisfied external/cross-queue/HW-RT wait whenever `open` already holds work or signals, so
/// `encodeWaitForEvent` is never encoded mid-CB after an encoder and prior writes/signals never
/// stall behind an external wait).
#[allow(clippy::too_many_arguments)]
fn open_batch_must_commit_before_job(
    passes_encoded: usize,
    passes_len: usize,
    max_passes: usize,
    last_signal_seq: u64,
    wait_seq: u64,
    has_external_signal: bool,
    has_external_wait: bool,
    has_self_signaled_wait: bool,
    allow_same_queue_signal_wait: bool,
    open_use_queue_fence: bool,
    job_use_queue_fence: bool,
) -> bool {
    if open_use_queue_fence != job_use_queue_fence || passes_encoded + passes_len > max_passes {
        return true;
    }
    if open_use_queue_fence {
        if wait_seq > 0 {
            return true;
        }
    } else if last_signal_seq != wait_seq {
        return true;
    }
    // Any unsatisfied external/cross-queue/HW-RT wait after prior work or signals in `open` MUST
    // commit `open` first so:
    // 1. Prior passes (including GPU memory writes / ValueWrites) and signals are never trapped
    //    behind a mid-CB `encodeWaitForEvent` (prevents 3-queue kIOGPU deadlocks).
    // 2. Every `encodeWaitForEvent` sits strictly before the first encoder of its CB (PreAllocated parity).
    if has_external_wait && (has_external_signal || passes_encoded > 0) {
        return true;
    }
    // Same-CB self-signal→self-wait is valid on Metal's FIFO queue when merge is enabled.
    !allow_same_queue_signal_wait && has_self_signaled_wait && has_external_signal
}

/// `(max_passes, wait_us, min_inflight)` defaults for `BAREMETAL_ASYNC_CB_BATCH` (± coalesce).
#[cfg_attr(not(test), allow(dead_code))]
fn async_cb_batch_defaults(coalesce: bool) -> (usize, u64, u64) {
    async_cb_batch_defaults_for(coalesce, false)
}

/// `(max_passes, wait_us, min_inflight)` defaults factoring in safe `SAME_QUEUE_MERGE=1`
/// (`(96, 1500, 1)` — keeps `min_inflight = 1` so the GPU is never starved).
fn async_cb_batch_defaults_for(coalesce: bool, same_queue_merge: bool) -> (usize, u64, u64) {
    if coalesce {
        // v384: 96-pass cap split ~211-pass frames into ~18 CBs; 160 fits a typical frame in fewer CBs.
        (160, 8000, 0)
    } else if same_queue_merge {
        (96, 1500, 1)
    } else {
        (48, 2500, 1)
    }
}

fn async_cb_batch_max_passes() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let (default, _, _) = async_cb_batch_defaults_for(
            async_cb_coalesce_enabled(),
            async_cb_same_queue_merge_enabled(),
        );
        std::env::var("BAREMETAL_ASYNC_CB_BATCH_MAX_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map_or(default, |n| n.clamp(4, 256))
    })
}

fn async_cb_batch_wait_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        let (_, default, _) = async_cb_batch_defaults_for(
            async_cb_coalesce_enabled(),
            async_cb_same_queue_merge_enabled(),
        );
        std::env::var("BAREMETAL_ASYNC_CB_BATCH_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map_or(default, |n| n.clamp(0, 10_000))
    })
}

fn async_cb_batch_min_inflight() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        // Coalesce mode: never flush just because the GPU caught up (that split CBs to ~22/f).
        let (_, _, default) = async_cb_batch_defaults_for(
            async_cb_coalesce_enabled(),
            async_cb_same_queue_merge_enabled(),
        );
        std::env::var("BAREMETAL_ASYNC_CB_BATCH_MIN_INFLIGHT")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map_or(default, |n| n.clamp(0, 4))
    })
}

fn idle_sync() -> &'static (Mutex<usize>, Condvar) {
    IDLE_SYNC.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

pub(crate) fn enabled() -> bool {
    static ENV_ON: OnceLock<bool> = OnceLock::new();
    let env_on = *ENV_ON
        .get_or_init(|| std::env::var("BAREMETAL_METAL_ENCODE_WORKER").ok().as_deref() == Some("1"));
    #[cfg(test)]
    if let Some(override_on) = ASYNC_ENCODE_TEST.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

/// Whether Metal 4 submissions offload encoding onto the dedicated FIFO `metal-async-encode`
/// worker thread (`enabled()` AND `BAREMETAL_METAL4_ASYNC == "1"`, honoring `ASYNC_ENCODE_TEST`).
pub(crate) fn mtl4_async_enabled() -> bool {
    if !enabled() {
        return false;
    }
    #[cfg(test)]
    if ASYNC_ENCODE_TEST.with(|c| c.get()) == Some(true) {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BAREMETAL_METAL4_ASYNC").ok().as_deref() == Some("1")
    })
}

/// Records that every async command buffer with serial below `end_serial` has registered its
/// `Flight` (or been CPU-recovered), unblocking `work_done(mark)`.
#[inline]
pub(crate) fn note_committed_serial(end_serial: u64) {
    ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
}

/// Fast atomic check for `work_done(mark)`: returns `false` if any command buffer below `mark`
/// has been enqueued onto the async worker but has not yet pushed its `Flight` and called `commit()`.
#[inline]
pub(crate) fn committed_past(mark: u64) -> bool {
    if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0
        && ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) == 0
    {
        return true;
    }
    ASYNC_COMMITTED_SERIAL.load(AtomicOrdering::Acquire) >= mark
}

/// Whether async-encode work is queued or an open batched CB is held on the worker thread
/// (i.e. `drain()` would force-flush an open CB and block waiting for worker completion).
#[inline]
pub(crate) fn is_busy() -> bool {
    ASYNC_PENDING.load(AtomicOrdering::Acquire) > 0
        || ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) > 0
}

/// Blocks until all in-flight async encode jobs have pushed their `Flight`s and called `cb.commit()`.
#[inline]
pub fn drain() {
    // Fast path: `ASYNC_OPEN_CBS` is raised before `ASYNC_PENDING` drops to 0 on the worker,
    // so reading `ASYNC_PENDING` then `ASYNC_OPEN_CBS` (both Acquire) is race-free when idle.
    if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0
        && ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) == 0
    {
        return;
    }
    loop {
        let mut flushed = false;
        // Flush open batch CBs so drain never returns while a CB sits on the idle timeout.
        if async_cb_batch_enabled() || ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) > 0 {
            if let Some(tx) = WORKER_TX.get() {
                {
                    let (lock, _) = idle_sync();
                    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *pending += 1;
                    ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
                }
                if tx.send(WorkerMsg::Flush).is_err() {
                    let (lock, cv) = idle_sync();
                    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *pending = pending.saturating_sub(1);
                    ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
                    if *pending == 0 {
                        cv.notify_all();
                    }
                    return;
                }
                flushed = true;
            }
        }
        if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0 {
            if ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) == 0 || !flushed {
                return;
            }
        }
        super::encode_worker::with_title_unlocked(|| {
            let (lock, cv) = idle_sync();
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            while *pending > 0 {
                pending = cv.wait(pending).unwrap_or_else(|e| e.into_inner());
            }
        });
        // Re-check after re-acquiring TITLE (under OFFLOCK_PREP a concurrent submit could open a new
        // WorkerBatch CB while TITLE was unlocked; never return with an uncommitted OpenBatchCb).
        if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0
            && ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) == 0
        {
            return;
        }
    }
}

/// Copies FIFO-worker fence carry back onto `queue` after [`drain`] before non-async submits.
#[inline]
pub(crate) fn sync_queue_fence_state(queue: &Queue) {
    let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
    if let Some((started, prior_render)) = worker_fence_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&queue_id)
    {
        queue.set_fence_started(started);
        queue.set_last_enc_render(prior_render);
    }
    if let Some(seq) = worker_event_seq()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&queue_id)
        && seq > 0
    {
        queue.3.set(queue.3.get().max(seq));
    }
}

fn clear_worker_fence_state(queue_id: usize) {
    worker_fence_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&queue_id);
    worker_event_seq()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&queue_id);
}

struct OwnedShared {
    dev: SendObj<dyn MTLDevice>,
    gate_pso: Option<SendObj<dyn MTLComputePipelineState>>,
    gates_pso: Option<SendObj<dyn MTLComputePipelineState>>,
    default_depth: SendObj<dyn MTLDepthStencilState>,
    set_on_queue: bool,
    fence_on_barrier: bool,
    narrow_mode: compute_barriers::Mode,
    batch_gates: bool,
    concurrent: bool,
    dedup: bool,
    rt_vrt1: Option<(SendObj<dyn MTLBuffer>, usize)>,
}

#[derive(Clone, Copy)]
struct OwnedHeaps {
    resource: Option<u32>,
    sampler: Option<u32>,
}

#[derive(Clone, Copy)]
struct ByteRange {
    start: u32,
    len: u32,
}

#[derive(Clone, Copy)]
struct SliceRange {
    start: u32,
    len: u32,
}

struct OwnedDispatch {
    pipeline: u32,
    root: ByteRange,
    resources: SliceRange,
    heaps: OwnedHeaps,
    all_writes: bool,
    heap_write_mask: u8,
    unbounded_buffers: bool,
    unbounded_textures: bool,
    buffer_only: bool,
    writes_textures: bool,
    reads_typed_buffers: bool,
    unbounded_typed_buffers: bool,
    guest_descriptors: bool,
    ranges_complete: bool,
    groups: [usize; 3],
    threads_per_group: [usize; 3],
    indirect: Option<(u32, usize)>,
    count: Option<(u32, usize, u32)>,
    barrier_before: BarrierBefore,
}

struct OwnedColorTarget {
    texture: u32,
    clear: Option<[f64; 4]>,
}

struct OwnedDepthTarget {
    texture: u32,
    clear: Option<f32>,
    clear_stencil: Option<u8>,
}

struct OwnedDraw {
    pipeline: u32,
    topology: Topology,
    state: DrawState,
    root: ByteRange,
    fragment_root: Option<ByteRange>,
    object_root: Option<ByteRange>,
    heaps: OwnedHeaps,
    resources: SliceRange,
    vertex_buffers: SliceRange,
    index_buffer: Option<(u32, usize)>,
    call: DrawCall,
    indirect: Option<(u32, usize)>,
    count: Option<(u32, usize, u32)>,
    pre_frag_heap_read: bool,
    writes_uav: bool,
    buffer_only_no_textures: bool,
}

struct OwnedRenderPass {
    color: SliceRange,
    depth: Option<OwnedDepthTarget>,
    draws: SliceRange,
    barrier_before: bool,
    discard_color_mask: u8,
    discard_depth: bool,
}

struct OwnedUpscalePass {
    color: u32,
    depth: u32,
    motion: u32,
    output: u32,
    output2: Option<u32>,
    jitter: [f32; 2],
    exposure: f32,
    reset: bool,
    replace: bool,
    left_out: bool,
    capture_only: bool,
}

enum OwnedBlitOp {
    Copy {
        src: (u32, usize),
        dst: (u32, usize),
        len: usize,
    },
    Fill {
        dst: (u32, usize),
        len: usize,
        value: u8,
    },
    CopyTexture {
        src: u32,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u32,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyBufferToTexture {
        src: (u32, usize),
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: u32,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyTextureToBuffer {
        src: u32,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: (u32, usize),
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    },
    CopyDepthPlane {
        texture: u32,
        color: u32,
        mip: usize,
        slice: usize,
        stencil: bool,
        to_texture: bool,
        size: [usize; 2],
        row_pitch: usize,
    },
}

enum OwnedPass {
    Compute(SliceRange),
    Render(OwnedRenderPass),
    Blit(SliceRange),
    ClearColorRects(u32),
    Upscale(OwnedUpscalePass),
    Ambient,
}

#[derive(Clone, Copy)]
struct OwnedPlan {
    active: SliceRange,
    buffer_only_synthetic: SliceRange,
    planned_scope: SliceRange,
    resource_barriers: SliceRange,
}

struct OwnedPassBundle {
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    heaps: Vec<Heap>,
    compute_pipelines: Vec<crate::metal::Pipeline>,
    render_pipelines: Vec<RenderPipeline>,
    /// Flat slabs eliminating thousands of tiny per-draw/per-dispatch/per-plan heap allocations on coordinator.
    root_bytes: Vec<u8>,
    buf_indices: Vec<u32>,
    vb_slab: Vec<(usize, u32, usize)>,
    dispatches: Vec<OwnedDispatch>,
    colors: Vec<OwnedColorTarget>,
    draws: Vec<OwnedDraw>,
    blit_ops: Vec<OwnedBlitOp>,
    passes: Vec<OwnedPass>,
    plans: Vec<Option<OwnedPlan>>,
    ambient_passes: Vec<Option<ambient::PreparedAmbient>>,
    plan_active_slab: Vec<(u32, BarrierBefore)>,
    plan_buf_only_slab: Vec<bool>,
    plan_scope_slab: Vec<compute_hazards::PlannedScope>,
    resource_barrier_slab: Vec<Res>,
    resource_barrier_spans: Vec<(u32, u32)>,
}

/// Worker-thread scratch: reuses `RootArgs` / `resources` / `vbs` / pass Vec allocations across jobs.
struct RebuildScratch {
    roots: Vec<Vec<u8>>,
    /// `(capacity, ptr)` of forgotten empty `Vec<T>` allocations (T layout is lifetime-invariant).
    resources_raw: Vec<(usize, *mut u8)>,
    vbs_raw: Vec<(usize, *mut u8)>,
    color_raw: Vec<(usize, *mut u8)>,
    draw_raw: Vec<(usize, *mut u8)>,
    blit_raw: Vec<(usize, *mut u8)>,
    dispatch_raw: Vec<(usize, *mut u8)>,
}

impl RebuildScratch {
    fn new() -> Self {
        Self {
            roots: Vec::new(),
            resources_raw: Vec::new(),
            vbs_raw: Vec::new(),
            color_raw: Vec::new(),
            draw_raw: Vec::new(),
            blit_raw: Vec::new(),
            dispatch_raw: Vec::new(),
        }
    }

    fn take_root(&mut self, bytes: &[u8]) -> RootArgs {
        if bytes.is_empty() {
            return RootArgs(Vec::new());
        }
        let mut v = self.roots.pop().unwrap_or_default();
        v.clear();
        v.extend_from_slice(bytes);
        RootArgs(v)
    }

    fn give_root(&mut self, root: RootArgs) {
        let mut v = root.0;
        let cap = v.capacity();
        if cap == 0 || cap > 4096 || self.roots.len() >= 16_384 {
            return;
        }
        v.clear();
        self.roots.push(v);
    }

    fn fill_resources<'a>(
        &mut self,
        buffers: &'a [Buffer],
        indices: &[u32],
    ) -> Vec<&'a Buffer> {
        if indices.is_empty() {
            return Vec::new();
        }
        let mut v: Vec<&'a Buffer> = match self.resources_raw.pop() {
            Some((0, _)) | None => Vec::new(),
            // SAFETY: ptr/cap from give_resources; empty `Vec<&Buffer>` layout is lifetime-invariant.
            Some((cap, ptr)) => unsafe { Vec::from_raw_parts(ptr as *mut &'a Buffer, 0, cap) },
        };
        v.reserve(indices.len());
        for &i in indices {
            v.push(&buffers[i as usize]);
        }
        v
    }

    fn give_resources<'a>(&mut self, mut v: Vec<&'a Buffer>) {
        v.clear();
        let cap = v.capacity();
        if cap == 0 || cap > 256 || self.resources_raw.len() >= 16_384 {
            return;
        }
        let ptr = v.as_mut_ptr() as *mut u8;
        std::mem::forget(v);
        self.resources_raw.push((cap, ptr));
    }

    fn fill_vbs<'a>(
        &mut self,
        buffers: &'a [Buffer],
        entries: &[(usize, u32, usize)],
    ) -> Vec<(usize, &'a Buffer, *const u8)> {
        if entries.is_empty() {
            return Vec::new();
        }
        let mut v: Vec<(usize, &'a Buffer, *const u8)> = match self.vbs_raw.pop() {
            Some((0, _)) | None => Vec::new(),
            // SAFETY: ptr/cap from give_vbs; empty `Vec<(usize, &Buffer, *const u8)>` layout is lifetime-invariant.
            Some((cap, ptr)) => unsafe {
                Vec::from_raw_parts(ptr as *mut (usize, &'a Buffer, *const u8), 0, cap)
            },
        };
        v.reserve(entries.len());
        for &(slot, i, ptr) in entries {
            v.push((slot, &buffers[i as usize], ptr as *const u8));
        }
        v
    }

    fn give_vbs<'a>(&mut self, mut v: Vec<(usize, &'a Buffer, *const u8)>) {
        v.clear();
        let cap = v.capacity();
        if cap == 0 || cap > 32 || self.vbs_raw.len() >= 16_384 {
            return;
        }
        let ptr = v.as_mut_ptr() as *mut u8;
        std::mem::forget(v);
        self.vbs_raw.push((cap, ptr));
    }

    fn take_color_vec<'a>(&mut self) -> Vec<ColorTarget<'a, Metal>> {
        match self.color_raw.pop() {
            Some((0, _)) | None => Vec::new(),
            // SAFETY: ptr/cap from give_color_vec; ColorTarget layout is lifetime-invariant.
            Some((cap, ptr)) => unsafe {
                Vec::from_raw_parts(ptr as *mut ColorTarget<'a, Metal>, 0, cap)
            },
        }
    }

    fn give_color_vec<'a>(&mut self, mut v: Vec<ColorTarget<'a, Metal>>) {
        v.clear();
        let cap = v.capacity();
        if cap == 0 || cap > 64 || self.color_raw.len() >= 4096 {
            return;
        }
        let ptr = v.as_mut_ptr() as *mut u8;
        std::mem::forget(v);
        self.color_raw.push((cap, ptr));
    }

    fn take_draw_vec<'a>(&mut self) -> Vec<Draw<'a, Metal>> {
        match self.draw_raw.pop() {
            Some((0, _)) | None => Vec::new(),
            Some((cap, ptr)) => unsafe { Vec::from_raw_parts(ptr as *mut Draw<'a, Metal>, 0, cap) },
        }
    }

    fn give_draw_vec<'a>(&mut self, mut v: Vec<Draw<'a, Metal>>) {
        for d in v.drain(..) {
            self.give_root(d.root);
            if let Some(r) = d.fragment_root {
                self.give_root(r);
            }
            if let Some(r) = d.object_root {
                self.give_root(r);
            }
            self.give_resources(d.resources);
            self.give_vbs(d.vertex_buffers);
        }
        let cap = v.capacity();
        if cap == 0 || cap > CAP_DRAWS || self.draw_raw.len() >= 4096 {
            return;
        }
        let ptr = v.as_mut_ptr() as *mut u8;
        std::mem::forget(v);
        self.draw_raw.push((cap, ptr));
    }

    fn take_blit_vec<'a>(&mut self) -> Vec<BlitOp<'a, Metal>> {
        match self.blit_raw.pop() {
            Some((0, _)) | None => Vec::new(),
            Some((cap, ptr)) => unsafe {
                Vec::from_raw_parts(ptr as *mut BlitOp<'a, Metal>, 0, cap)
            },
        }
    }

    fn give_blit_vec<'a>(&mut self, mut v: Vec<BlitOp<'a, Metal>>) {
        v.clear();
        let cap = v.capacity();
        if cap == 0 || cap > CAP_BLIT_OPS || self.blit_raw.len() >= 4096 {
            return;
        }
        let ptr = v.as_mut_ptr() as *mut u8;
        std::mem::forget(v);
        self.blit_raw.push((cap, ptr));
    }

    fn take_dispatch_list<'a>(&mut self) -> Vec<Dispatch<'a, Metal>> {
        match self.dispatch_raw.pop() {
            Some((0, _)) | None => Vec::new(),
            Some((cap, ptr)) => unsafe {
                Vec::from_raw_parts(ptr as *mut Dispatch<'a, Metal>, 0, cap)
            },
        }
    }

    fn give_dispatch_list<'a>(&mut self, mut v: Vec<Dispatch<'a, Metal>>) {
        for d in v.drain(..) {
            self.give_root(d.root);
            self.give_resources(d.resources);
        }
        let cap = v.capacity();
        if cap == 0 || cap > CAP_DISPATCHES || self.dispatch_raw.len() >= 4096 {
            return;
        }
        let ptr = v.as_mut_ptr() as *mut u8;
        std::mem::forget(v);
        self.dispatch_raw.push((cap, ptr));
    }

    fn reclaim_compute<'a>(&mut self, storage: &mut Vec<Vec<Dispatch<'a, Metal>>>) {
        for list in storage.drain(..) {
            self.give_dispatch_list(list);
        }
    }

    fn reclaim_passes<'a>(&mut self, passes: &mut Vec<Pass<'a, Metal>>) {
        for pass in passes.drain(..) {
            match pass {
                Pass::Compute(_) => {}
                Pass::Render(rp) => {
                    self.give_color_vec(rp.color);
                    self.give_draw_vec(rp.draws);
                }
                Pass::Blit(ops) => self.give_blit_vec(ops),
                _ => {}
            }
        }
    }
}

impl Drop for RebuildScratch {
    fn drop(&mut self) {
        // Reconstruct forgotten empty Vecs so their heap allocations are freed.
        for (cap, ptr) in self.resources_raw.drain(..) {
            if cap > 0 {
                // SAFETY: ptr/cap from give_resources; empty so element lifetime is irrelevant.
                unsafe {
                    drop(Vec::from_raw_parts(ptr as *mut &'static Buffer, 0, cap));
                }
            }
        }
        for (cap, ptr) in self.vbs_raw.drain(..) {
            if cap > 0 {
                // SAFETY: ptr/cap from give_vbs; empty so element lifetime is irrelevant.
                unsafe {
                    drop(Vec::from_raw_parts(
                        ptr as *mut (usize, &'static Buffer, *const u8),
                        0,
                        cap,
                    ));
                }
            }
        }
        for (cap, ptr) in self.color_raw.drain(..) {
            if cap > 0 {
                // SAFETY: ptr/cap from give_color_vec; empty so element lifetime is irrelevant.
                unsafe {
                    drop(Vec::from_raw_parts(
                        ptr as *mut ColorTarget<'static, Metal>,
                        0,
                        cap,
                    ));
                }
            }
        }
        for (cap, ptr) in self.draw_raw.drain(..) {
            if cap > 0 {
                unsafe {
                    drop(Vec::from_raw_parts(
                        ptr as *mut Draw<'static, Metal>,
                        0,
                        cap,
                    ));
                }
            }
        }
        for (cap, ptr) in self.blit_raw.drain(..) {
            if cap > 0 {
                unsafe {
                    drop(Vec::from_raw_parts(
                        ptr as *mut BlitOp<'static, Metal>,
                        0,
                        cap,
                    ));
                }
            }
        }
        for (cap, ptr) in self.dispatch_raw.drain(..) {
            if cap > 0 {
                unsafe {
                    drop(Vec::from_raw_parts(
                        ptr as *mut Dispatch<'static, Metal>,
                        0,
                        cap,
                    ));
                }
            }
        }
    }
}

thread_local! {
    static WORKER_REBUILD: std::cell::RefCell<RebuildScratch> =
        std::cell::RefCell::new(RebuildScratch::new());
    static WORKER_MTL4_HEAP_SETS: std::cell::RefCell<Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>> =
        std::cell::RefCell::new(Vec::new());
}

// SAFETY: Every `Buffer`, `Texture`, `Heap`, `Pipeline`, and `RenderPipeline` stored inside
// `OwnedPassBundle` is a freshly created unshared `shallow_snapshot` owning only thread-safe
// `Retained` Metal objects and plain `Copy` metadata (zero shared `Rc`/`RefCell` with the
// coordinator thread and zero Drop side effects on coordinator residency/liveness state).
unsafe impl Send for OwnedPassBundle {}

const BUNDLE_POOL_CAP: usize = 16;
const MTL4_JOB_POOL_CAP: usize = 16;
const CAP_OBJ_TABLE: usize = 2048;
const CAP_HEAPS: usize = 64;
const CAP_ROOT_BYTES: usize = 4 * 1024 * 1024;
const CAP_BUF_INDICES: usize = 65_536;
const CAP_VB_SLAB: usize = 65_536;
const CAP_DISPATCHES: usize = 16_384;
const CAP_COLORS: usize = 2048;
const CAP_DRAWS: usize = 32_768;
const CAP_BLIT_OPS: usize = 16_384;
const CAP_PASSES: usize = 2048;
const CAP_PLAN_SLAB: usize = 16_384;
const CAP_RES_BARRIER_SLAB: usize = 32_768;
const CAP_JOB_SMALL_VEC: usize = 256;
const CAP_INTERN_MAP: usize = 4096;

#[inline]
fn trim_vec_cap<T>(v: &mut Vec<T>, max_cap: usize) {
    if v.capacity() > max_cap {
        *v = Vec::new();
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct BundleEstimates {
    pub(super) passes: usize,
    pub(super) dispatches: usize,
    pub(super) draws: usize,
    pub(super) colors: usize,
    pub(super) blits: usize,
    pub(super) vbs: usize,
    pub(super) root_bytes: usize,
}

static RECYCLE_BUNDLES: OnceLock<Mutex<Vec<OwnedPassBundle>>> = OnceLock::new();

fn take_recycled_bundle() -> OwnedPassBundle {
    let pool = RECYCLE_BUNDLES.get_or_init(|| Mutex::new(Vec::with_capacity(BUNDLE_POOL_CAP)));
    pool.lock()
        .ok()
        .and_then(|mut v| v.pop())
        .unwrap_or_else(OwnedPassBundle::empty)
}

fn return_recycled_bundle(mut bundle: OwnedPassBundle) {
    bundle.clear();
    bundle.trim_excess_capacity();
    let pool = RECYCLE_BUNDLES.get_or_init(|| Mutex::new(Vec::with_capacity(BUNDLE_POOL_CAP)));
    if let Ok(mut v) = pool.lock()
        && v.len() < BUNDLE_POOL_CAP
    {
        v.push(bundle);
    }
}

#[derive(Default)]
struct InternMaps {
    buf_map: FastMap<usize, u32>,
    tex_map: FastMap<usize, u32>,
    heap_map: FastMap<usize, u32>,
    cp_map: FastMap<usize, u32>,
    rp_map: FastMap<usize, u32>,
}

thread_local! {
    static INTERN_MAPS: std::cell::RefCell<InternMaps> = std::cell::RefCell::new(InternMaps::default());
}

struct BundleIntern {
    buf_map: FastMap<usize, u32>,
    tex_map: FastMap<usize, u32>,
    heap_map: FastMap<usize, u32>,
    cp_map: FastMap<usize, u32>,
    rp_map: FastMap<usize, u32>,
    recent_bufs: [(usize, u32); 4],
    recent_buf_slot: usize,
    recent_tex: [(usize, u32); 2],
    recent_tex_slot: usize,
    last_res_heap: (usize, u32),
    last_smp_heap: (usize, u32),
    recent_cp: [(usize, u32); 2],
    recent_cp_slot: usize,
    recent_rp: [(usize, u32); 2],
    recent_rp_slot: usize,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    heaps: Vec<Heap>,
    compute_pipelines: Vec<crate::metal::Pipeline>,
    render_pipelines: Vec<RenderPipeline>,
    root_bytes: Vec<u8>,
    buf_indices: Vec<u32>,
    vb_slab: Vec<(usize, u32, usize)>,
    dispatches: Vec<OwnedDispatch>,
    colors: Vec<OwnedColorTarget>,
    draws: Vec<OwnedDraw>,
    blit_ops: Vec<OwnedBlitOp>,
    plan_active_slab: Vec<(u32, BarrierBefore)>,
    plan_buf_only_slab: Vec<bool>,
    plan_scope_slab: Vec<compute_hazards::PlannedScope>,
    resource_barrier_slab: Vec<Res>,
    resource_barrier_spans: Vec<(u32, u32)>,
}

impl BundleIntern {
    fn from_recycled(
        bundle: OwnedPassBundle,
        est: BundleEstimates,
        mtl4_fast: bool,
    ) -> (Self, Vec<OwnedPass>, Vec<Option<OwnedPlan>>) {
        let mut maps = INTERN_MAPS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        maps.buf_map.clear();
        maps.tex_map.clear();
        maps.heap_map.clear();
        maps.cp_map.clear();
        maps.rp_map.clear();
        let mut buffers = bundle.buffers;
        let mut textures = bundle.textures;
        let mut heaps = bundle.heaps;
        let mut compute_pipelines = bundle.compute_pipelines;
        let mut render_pipelines = bundle.render_pipelines;
        let mut root_bytes = bundle.root_bytes;
        let mut buf_indices = bundle.buf_indices;
        let mut vb_slab = bundle.vb_slab;
        let mut dispatches = bundle.dispatches;
        let mut colors = bundle.colors;
        let mut draws = bundle.draws;
        let mut blit_ops = bundle.blit_ops;
        let mut plan_active_slab = bundle.plan_active_slab;
        let mut plan_buf_only_slab = bundle.plan_buf_only_slab;
        let mut plan_scope_slab = bundle.plan_scope_slab;
        let resource_barrier_slab = bundle.resource_barrier_slab;
        let mut resource_barrier_spans = bundle.resource_barrier_spans;
        if buffers.capacity() < 32 {
            buffers.reserve(32 - buffers.len());
        }
        if textures.capacity() < 32 && (est.colors > 0 || est.blits > 0) {
            textures.reserve(32 - textures.len());
        }
        if heaps.capacity() < 4 && (est.dispatches > 0 || est.draws > 0) {
            heaps.reserve(4 - heaps.len());
        }
        if compute_pipelines.capacity() < 32 && est.dispatches > 0 {
            compute_pipelines.reserve(32 - compute_pipelines.len());
        }
        if render_pipelines.capacity() < 32 && est.draws > 0 {
            render_pipelines.reserve(32 - render_pipelines.len());
        }
        if root_bytes.capacity() < est.root_bytes {
            root_bytes.reserve(est.root_bytes - root_bytes.len());
        }
        if !mtl4_fast {
            let want_bufs = est.dispatches.saturating_add(est.draws).saturating_mul(3);
            if buf_indices.capacity() < want_bufs {
                buf_indices.reserve(want_bufs - buf_indices.len());
            }
            if est.dispatches > 0 && plan_buf_only_slab.capacity() < est.dispatches {
                plan_buf_only_slab.reserve(est.dispatches - plan_buf_only_slab.len());
            }
        }
        if est.vbs > 0 && vb_slab.capacity() < est.vbs {
            vb_slab.reserve(est.vbs - vb_slab.len());
        }
        if est.dispatches > 0 {
            if dispatches.capacity() < est.dispatches {
                dispatches.reserve(est.dispatches - dispatches.len());
            }
            if plan_active_slab.capacity() < est.dispatches {
                plan_active_slab.reserve(est.dispatches - plan_active_slab.len());
            }
            if plan_scope_slab.capacity() < est.dispatches {
                plan_scope_slab.reserve(est.dispatches - plan_scope_slab.len());
            }
            if resource_barrier_spans.capacity() < est.dispatches {
                resource_barrier_spans.reserve(est.dispatches - resource_barrier_spans.len());
            }
        }
        if est.draws > 0 && draws.capacity() < est.draws {
            draws.reserve(est.draws - draws.len());
        }
        if est.colors > 0 && colors.capacity() < est.colors {
            colors.reserve(est.colors - colors.len());
        }
        if est.blits > 0 && blit_ops.capacity() < est.blits {
            blit_ops.reserve(est.blits - blit_ops.len());
        }
        let intern = Self {
            buf_map: maps.buf_map,
            tex_map: maps.tex_map,
            heap_map: maps.heap_map,
            cp_map: maps.cp_map,
            rp_map: maps.rp_map,
            recent_bufs: [(0, 0); 4],
            recent_buf_slot: 0,
            recent_tex: [(0, 0); 2],
            recent_tex_slot: 0,
            last_res_heap: (0, 0),
            last_smp_heap: (0, 0),
            recent_cp: [(0, 0); 2],
            recent_cp_slot: 0,
            recent_rp: [(0, 0); 2],
            recent_rp_slot: 0,
            buffers,
            textures,
            heaps,
            compute_pipelines,
            render_pipelines,
            root_bytes,
            buf_indices,
            vb_slab,
            dispatches,
            colors,
            draws,
            blit_ops,
            plan_active_slab,
            plan_buf_only_slab,
            plan_scope_slab,
            resource_barrier_slab,
            resource_barrier_spans,
        };
        let mut owned_passes = bundle.passes;
        let mut owned_plans = bundle.plans;
        if owned_passes.capacity() < est.passes {
            owned_passes.reserve(est.passes - owned_passes.len());
        }
        if owned_plans.capacity() < est.passes {
            owned_plans.reserve(est.passes - owned_plans.len());
        }
        (intern, owned_passes, owned_plans)
    }

    fn finish(self, passes: Vec<OwnedPass>, plans: Vec<Option<OwnedPlan>>) -> OwnedPassBundle {
        let mut maps = InternMaps {
            buf_map: self.buf_map,
            tex_map: self.tex_map,
            heap_map: self.heap_map,
            cp_map: self.cp_map,
            rp_map: self.rp_map,
        };
        if maps.buf_map.capacity() > CAP_INTERN_MAP {
            maps.buf_map = FastMap::default();
        }
        if maps.tex_map.capacity() > CAP_INTERN_MAP {
            maps.tex_map = FastMap::default();
        }
        if maps.heap_map.capacity() > CAP_INTERN_MAP {
            maps.heap_map = FastMap::default();
        }
        if maps.cp_map.capacity() > CAP_INTERN_MAP {
            maps.cp_map = FastMap::default();
        }
        if maps.rp_map.capacity() > CAP_INTERN_MAP {
            maps.rp_map = FastMap::default();
        }
        INTERN_MAPS.with(|cell| *cell.borrow_mut() = maps);
        OwnedPassBundle {
            buffers: self.buffers,
            textures: self.textures,
            heaps: self.heaps,
            compute_pipelines: self.compute_pipelines,
            render_pipelines: self.render_pipelines,
            root_bytes: self.root_bytes,
            buf_indices: self.buf_indices,
            vb_slab: self.vb_slab,
            dispatches: self.dispatches,
            colors: self.colors,
            draws: self.draws,
            blit_ops: self.blit_ops,
            passes,
            plans,
            ambient_passes: Vec::new(),
            plan_active_slab: self.plan_active_slab,
            plan_buf_only_slab: self.plan_buf_only_slab,
            plan_scope_slab: self.plan_scope_slab,
            resource_barrier_slab: self.resource_barrier_slab,
            resource_barrier_spans: self.resource_barrier_spans,
        }
    }

    fn push_resource_barriers(&mut self, barriers: &mut [Option<Vec<Res>>]) -> SliceRange {
        let start = self.resource_barrier_spans.len() as u32;
        self.resource_barrier_spans.reserve(barriers.len());
        for opt in &mut *barriers {
            match opt {
                None => self.resource_barrier_spans.push((u32::MAX, 0)),
                Some(bufs) => {
                    let slab_start = self.resource_barrier_slab.len() as u32;
                    let len = bufs.len() as u32;
                    // Move Retained handles directly out of PlannedPass (zero objc_retain/release on TITLE).
                    self.resource_barrier_slab.extend(bufs.drain(..));
                    self.resource_barrier_spans.push((slab_start, len));
                }
            }
        }
        SliceRange {
            start,
            len: barriers.len() as u32,
        }
    }

    #[inline]
    fn push_root(&mut self, root: &RootArgs) -> ByteRange {
        if root.0.is_empty() {
            return ByteRange { start: 0, len: 0 };
        }
        let start = self.root_bytes.len() as u32;
        self.root_bytes.extend_from_slice(&root.0);
        ByteRange {
            start,
            len: root.0.len() as u32,
        }
    }

    #[inline]
    fn push_resources(&mut self, res: &[&Buffer]) -> SliceRange {
        if res.is_empty() {
            return SliceRange { start: 0, len: 0 };
        }
        let start = self.buf_indices.len() as u32;
        for b in res {
            let idx = self.buf(b);
            self.buf_indices.push(idx);
        }
        SliceRange {
            start,
            len: res.len() as u32,
        }
    }

    #[inline]
    fn push_vbs(&mut self, vbs: &[(usize, &Buffer, *const u8)]) -> SliceRange {
        if vbs.is_empty() {
            return SliceRange { start: 0, len: 0 };
        }
        let start = self.vb_slab.len() as u32;
        for &(slot, b, ptr) in vbs {
            let idx = self.buf(b);
            self.vb_slab.push((slot, idx, ptr as usize));
        }
        SliceRange {
            start,
            len: vbs.len() as u32,
        }
    }

    #[inline]
    fn buf(&mut self, b: &Buffer) -> u32 {
        let k = b as *const Buffer as usize;
        if k == self.recent_bufs[0].0 {
            return self.recent_bufs[0].1;
        }
        if k == self.recent_bufs[1].0 {
            return self.recent_bufs[1].1;
        }
        if k == self.recent_bufs[2].0 {
            return self.recent_bufs[2].1;
        }
        if k == self.recent_bufs[3].0 {
            return self.recent_bufs[3].1;
        }
        self.buf_slow(k, b)
    }

    #[cold]
    #[inline(never)]
    fn buf_slow(&mut self, k: usize, b: &Buffer) -> u32 {
        let i = if let Some(&i) = self.buf_map.get(&k) {
            i
        } else {
            let i = self.buffers.len() as u32;
            self.buffers.push(b.shallow_snapshot());
            self.buf_map.insert(k, i);
            i
        };
        let slot = self.recent_buf_slot & 3;
        self.recent_bufs[slot] = (k, i);
        self.recent_buf_slot = self.recent_buf_slot.wrapping_add(1);
        i
    }

    #[inline]
    fn tex(&mut self, t: &Texture) -> u32 {
        let k = t as *const Texture as usize;
        if k == self.recent_tex[0].0 {
            return self.recent_tex[0].1;
        }
        if k == self.recent_tex[1].0 {
            return self.recent_tex[1].1;
        }
        self.tex_slow(k, t)
    }

    #[cold]
    #[inline(never)]
    fn tex_slow(&mut self, k: usize, t: &Texture) -> u32 {
        let i = if let Some(&i) = self.tex_map.get(&k) {
            i
        } else {
            let i = self.textures.len() as u32;
            self.textures.push(t.shallow_snapshot());
            self.tex_map.insert(k, i);
            i
        };
        let slot = self.recent_tex_slot & 1;
        self.recent_tex[slot] = (k, i);
        self.recent_tex_slot = self.recent_tex_slot.wrapping_add(1);
        i
    }

    #[cold]
    #[inline(never)]
    fn heap_slow(&mut self, k: usize, h: &Heap) -> u32 {
        if let Some(&i) = self.heap_map.get(&k) {
            i
        } else {
            let i = self.heaps.len() as u32;
            self.heaps.push(h.shallow_snapshot());
            self.heap_map.insert(k, i);
            i
        }
    }

    #[inline]
    fn heaps(&mut self, h: &Heaps<'_, Metal>) -> OwnedHeaps {
        let resource = h.resource.map(|r| {
            let k = r as *const Heap as usize;
            if k == self.last_res_heap.0 {
                self.last_res_heap.1
            } else {
                let i = self.heap_slow(k, r);
                self.last_res_heap = (k, i);
                i
            }
        });
        let sampler = h.sampler.map(|s| {
            let k = s as *const Heap as usize;
            if k == self.last_smp_heap.0 {
                self.last_smp_heap.1
            } else {
                let i = self.heap_slow(k, s);
                self.last_smp_heap = (k, i);
                i
            }
        });
        OwnedHeaps { resource, sampler }
    }

    #[inline]
    fn compute_pipe(&mut self, p: &crate::metal::Pipeline) -> u32 {
        let k = p as *const crate::metal::Pipeline as usize;
        if k == self.recent_cp[0].0 {
            return self.recent_cp[0].1;
        }
        if k == self.recent_cp[1].0 {
            return self.recent_cp[1].1;
        }
        self.compute_pipe_slow(k, p)
    }

    #[cold]
    #[inline(never)]
    fn compute_pipe_slow(&mut self, k: usize, p: &crate::metal::Pipeline) -> u32 {
        let i = if let Some(&i) = self.cp_map.get(&k) {
            i
        } else {
            let i = self.compute_pipelines.len() as u32;
            self.compute_pipelines.push(p.shallow_snapshot());
            self.cp_map.insert(k, i);
            i
        };
        let slot = self.recent_cp_slot & 1;
        self.recent_cp[slot] = (k, i);
        self.recent_cp_slot = self.recent_cp_slot.wrapping_add(1);
        i
    }

    #[inline]
    fn render_pipe(&mut self, p: &RenderPipeline) -> u32 {
        let k = p as *const RenderPipeline as usize;
        if k == self.recent_rp[0].0 {
            return self.recent_rp[0].1;
        }
        if k == self.recent_rp[1].0 {
            return self.recent_rp[1].1;
        }
        self.render_pipe_slow(k, p)
    }

    #[cold]
    #[inline(never)]
    fn render_pipe_slow(&mut self, k: usize, p: &RenderPipeline) -> u32 {
        let i = if let Some(&i) = self.rp_map.get(&k) {
            i
        } else {
            let i = self.render_pipelines.len() as u32;
            self.render_pipelines.push(p.shallow_snapshot());
            self.rp_map.insert(k, i);
            i
        };
        let slot = self.recent_rp_slot & 1;
        self.recent_rp[slot] = (k, i);
        self.recent_rp_slot = self.recent_rp_slot.wrapping_add(1);
        i
    }
}

impl OwnedPassBundle {
    fn empty() -> Self {
        Self {
            buffers: Vec::new(),
            textures: Vec::new(),
            heaps: Vec::new(),
            compute_pipelines: Vec::new(),
            render_pipelines: Vec::new(),
            root_bytes: Vec::new(),
            buf_indices: Vec::new(),
            vb_slab: Vec::new(),
            dispatches: Vec::new(),
            colors: Vec::new(),
            draws: Vec::new(),
            blit_ops: Vec::new(),
            passes: Vec::new(),
            plans: Vec::new(),
            ambient_passes: Vec::new(),
            plan_active_slab: Vec::new(),
            plan_buf_only_slab: Vec::new(),
            plan_scope_slab: Vec::new(),
            resource_barrier_slab: Vec::new(),
            resource_barrier_spans: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.buffers.clear();
        self.textures.clear();
        self.heaps.clear();
        self.compute_pipelines.clear();
        self.render_pipelines.clear();
        self.root_bytes.clear();
        self.buf_indices.clear();
        self.vb_slab.clear();
        self.dispatches.clear();
        self.colors.clear();
        self.draws.clear();
        self.blit_ops.clear();
        self.passes.clear();
        self.plans.clear();
        self.ambient_passes.clear();
        self.plan_active_slab.clear();
        self.plan_buf_only_slab.clear();
        self.plan_scope_slab.clear();
        self.resource_barrier_slab.clear();
        self.resource_barrier_spans.clear();
    }

    fn trim_excess_capacity(&mut self) {
        trim_vec_cap(&mut self.buffers, CAP_OBJ_TABLE);
        trim_vec_cap(&mut self.textures, CAP_OBJ_TABLE);
        trim_vec_cap(&mut self.heaps, CAP_HEAPS);
        trim_vec_cap(&mut self.compute_pipelines, CAP_OBJ_TABLE);
        trim_vec_cap(&mut self.render_pipelines, CAP_OBJ_TABLE);
        trim_vec_cap(&mut self.root_bytes, CAP_ROOT_BYTES);
        trim_vec_cap(&mut self.buf_indices, CAP_BUF_INDICES);
        trim_vec_cap(&mut self.vb_slab, CAP_VB_SLAB);
        trim_vec_cap(&mut self.dispatches, CAP_DISPATCHES);
        trim_vec_cap(&mut self.colors, CAP_COLORS);
        trim_vec_cap(&mut self.draws, CAP_DRAWS);
        trim_vec_cap(&mut self.blit_ops, CAP_BLIT_OPS);
        trim_vec_cap(&mut self.passes, CAP_PASSES);
        trim_vec_cap(&mut self.plans, CAP_PASSES);
        trim_vec_cap(&mut self.ambient_passes, CAP_PASSES);
        trim_vec_cap(&mut self.plan_active_slab, CAP_PLAN_SLAB);
        trim_vec_cap(&mut self.plan_buf_only_slab, CAP_PLAN_SLAB);
        trim_vec_cap(&mut self.plan_scope_slab, CAP_PLAN_SLAB);
        trim_vec_cap(&mut self.resource_barrier_slab, CAP_RES_BARRIER_SLAB);
        trim_vec_cap(&mut self.resource_barrier_spans, CAP_PLAN_SLAB);
    }

    fn estimate_passes(passes: &[Pass<'_, Metal>]) -> BundleEstimates {
        let mut est = BundleEstimates {
            passes: passes.len(),
            ..BundleEstimates::default()
        };
        for p in passes {
            match p {
                Pass::Compute(d) => {
                    est.dispatches = est.dispatches.saturating_add(d.len());
                    for x in *d {
                        est.root_bytes = est.root_bytes.saturating_add(x.root.0.len());
                    }
                }
                Pass::Render(rp) => {
                    est.colors = est.colors.saturating_add(rp.color.len());
                    est.draws = est.draws.saturating_add(rp.draws.len());
                    for d in &rp.draws {
                        est.vbs = est.vbs.saturating_add(d.vertex_buffers.len());
                        est.root_bytes = est.root_bytes.saturating_add(d.root.0.len());
                        if let Some(r) = &d.fragment_root {
                            est.root_bytes = est.root_bytes.saturating_add(r.0.len());
                        }
                        if let Some(r) = &d.object_root {
                            est.root_bytes = est.root_bytes.saturating_add(r.0.len());
                        }
                    }
                }
                Pass::Blit(ops) => {
                    est.blits = est.blits.saturating_add(ops.len());
                }
                _ => {}
            }
        }
        est
    }

    fn capture<'d, 'r>(
        passes: &[Pass<'r, Metal>],
        plans: &mut [Option<compute_hazards::PlannedPass<'d, 'r>>],
    ) -> Self {
        let est = Self::estimate_passes(passes);
        let bundle = take_recycled_bundle();
        Self::capture_into_bundle(bundle, passes, est, false, |pass_idx, _, consume| {
            if let Some(p) = plans.get_mut(pass_idx).and_then(Option::as_mut) {
                consume(p);
            }
        })
    }

    /// Metal 4 async capture into an existing recycled `OwnedPassBundle`: plans each compute pass
    /// on demand right before flattening into recycled slabs (eliminating the outer `Vec<Option<PlannedPass>>`
    /// and keeping temporary `PlannedPass` buffers hot in L1), skips interning already-resident
    /// `d.resources` buffers, skips unused `buf_indices` / `buffer_only_synthetic`, and supports
    /// `Pass::Upscale` without stalling `TITLE` in `drain()`.
    fn capture_mtl4_into<'p, 'r>(
        bundle: OwnedPassBundle,
        passes: &'p [Pass<'r, Metal>],
        est: BundleEstimates,
        mut plan_compute: impl FnMut(&'p [Dispatch<'r, Metal>]) -> compute_hazards::PlannedPass<'p, 'r>,
    ) -> Self {
        Self::capture_into_bundle(bundle, passes, est, true, |_, dispatches, consume| {
            let mut p = plan_compute(dispatches);
            consume(&mut p);
        })
    }

    fn capture_into_bundle<'p, 'd, 'r: 'd>(
        bundle: OwnedPassBundle,
        passes: &'p [Pass<'r, Metal>],
        est: BundleEstimates,
        mtl4_fast: bool,
        mut with_plan: impl FnMut(
            usize,
            &'p [Dispatch<'r, Metal>],
            &mut dyn FnMut(&mut compute_hazards::PlannedPass<'d, 'r>),
        ),
    ) -> Self {
        let (mut intern, mut owned_passes, mut owned_plans) =
            BundleIntern::from_recycled(bundle, est, mtl4_fast);

        for (pass_idx, pass) in passes.iter().enumerate() {
            match pass {
                Pass::Compute(dispatches) => {
                    let base_ptr = dispatches.as_ptr() as usize;
                    let stride = std::mem::size_of::<Dispatch<'_, Metal>>();
                    let start = intern.dispatches.len() as u32;
                    for d in *dispatches {
                        let resources = if mtl4_fast {
                            for b in &d.resources {
                                if !b.is_resident() {
                                    intern.buf(b);
                                }
                            }
                            SliceRange { start: 0, len: 0 }
                        } else {
                            intern.push_resources(&d.resources)
                        };
                        let item = OwnedDispatch {
                            pipeline: intern.compute_pipe(d.pipeline),
                            root: intern.push_root(&d.root),
                            resources,
                            heaps: intern.heaps(&d.heaps),
                            all_writes: d.heap_access.all_writes,
                            heap_write_mask: d.heap_access.heap_write_mask,
                            unbounded_buffers: d.heap_access.unbounded_buffers,
                            unbounded_textures: d.heap_access.unbounded_textures,
                            buffer_only: d.heap_access.buffer_only,
                            writes_textures: d.heap_access.writes_textures,
                            reads_typed_buffers: d.heap_access.reads_typed_buffers,
                            unbounded_typed_buffers: d.heap_access.unbounded_typed_buffers,
                            guest_descriptors: d.heap_access.guest_descriptors,
                            ranges_complete: d.heap_access.ranges_complete,
                            groups: d.groups,
                            threads_per_group: d.threads_per_group,
                            indirect: d.indirect.map(|(b, ptr)| (intern.buf(b), ptr as usize)),
                            count: d.count.map(|(b, ptr, idx)| (intern.buf(b), ptr as usize, idx)),
                            barrier_before: d.barrier_before,
                        };
                        intern.dispatches.push(item);
                    }
                    let mut plan = None;
                    with_plan(pass_idx, dispatches, &mut |p| {
                        let active_start = intern.plan_active_slab.len() as u32;
                        intern.plan_active_slab.extend(p.active.iter().map(|&(d, b)| {
                            let idx = (d as *const Dispatch<'_, Metal> as usize - base_ptr) / stride;
                            (idx as u32, b)
                        }));
                        let (buf_only_start, buf_only_len) = if mtl4_fast {
                            (0u32, 0u32)
                        } else {
                            let s = intern.plan_buf_only_slab.len() as u32;
                            intern
                                .plan_buf_only_slab
                                .extend_from_slice(&p.buffer_only_synthetic);
                            (s, p.buffer_only_synthetic.len() as u32)
                        };
                        let scope_start = intern.plan_scope_slab.len() as u32;
                        intern.plan_scope_slab.extend_from_slice(&p.planned_scope);
                        let resource_barriers =
                            intern.push_resource_barriers(&mut p.resource_barriers);
                        plan = Some(OwnedPlan {
                            active: SliceRange {
                                start: active_start,
                                len: p.active.len() as u32,
                            },
                            buffer_only_synthetic: SliceRange {
                                start: buf_only_start,
                                len: buf_only_len,
                            },
                            planned_scope: SliceRange {
                                start: scope_start,
                                len: p.planned_scope.len() as u32,
                            },
                            resource_barriers,
                        });
                    });
                    owned_passes.push(OwnedPass::Compute(SliceRange {
                        start,
                        len: dispatches.len() as u32,
                    }));
                    owned_plans.push(plan);
                }
                Pass::Render(rp) => {
                    let color_start = intern.colors.len() as u32;
                    for c in &rp.color {
                        let item = OwnedColorTarget {
                            texture: intern.tex(c.texture),
                            clear: c.clear,
                        };
                        intern.colors.push(item);
                    }
                    let depth = rp.depth.as_ref().map(|d| OwnedDepthTarget {
                        texture: intern.tex(d.texture),
                        clear: d.clear,
                        clear_stencil: d.clear_stencil,
                    });
                    let draws_start = intern.draws.len() as u32;
                    for d in &rp.draws {
                        let has_resources = !d.resources.is_empty();
                        let resources = if mtl4_fast {
                            for b in &d.resources {
                                if !b.is_resident() {
                                    intern.buf(b);
                                }
                            }
                            SliceRange { start: 0, len: 0 }
                        } else {
                            intern.push_resources(&d.resources)
                        };
                        let item = OwnedDraw {
                            pipeline: intern.render_pipe(d.pipeline),
                            topology: d.topology,
                            state: d.state.clone(),
                            root: intern.push_root(&d.root),
                            fragment_root: d.fragment_root.as_ref().map(|r| intern.push_root(r)),
                            object_root: d.object_root.as_ref().map(|r| intern.push_root(r)),
                            heaps: intern.heaps(&d.heaps),
                            resources,
                            vertex_buffers: intern.push_vbs(&d.vertex_buffers),
                            index_buffer: d.index_buffer.map(|(b, ptr)| (intern.buf(b), ptr as usize)),
                            call: d.call,
                            indirect: d.indirect.map(|(b, ptr)| (intern.buf(b), ptr as usize)),
                            count: d.count.map(|(b, ptr, idx)| (intern.buf(b), ptr as usize, idx)),
                            pre_frag_heap_read: (mtl4_fast && has_resources)
                                || !d.heap_access.ranges_complete
                                || (d.heap_access.all_stages & STAGE_FIRST != 0)
                                || d.heap_access.ranges.iter().any(|r| !r.fragment && r.start < r.end),
                            writes_uav: parallel_submit::heap_access_may_write_uav(&d.heap_access),
                            buffer_only_no_textures: d.heap_access.buffer_only
                                && !d.heap_access.writes_textures
                                && !d.heap_access.unbounded_textures
                                && !d.heap_access.unbounded_texture_writes()
                                && !d.heap_access.reads_typed_buffers
                                && d.heap_access.ranges_complete,
                        };
                        intern.draws.push(item);
                    }
                    owned_passes.push(OwnedPass::Render(OwnedRenderPass {
                        color: SliceRange {
                            start: color_start,
                            len: rp.color.len() as u32,
                        },
                        depth,
                        draws: SliceRange {
                            start: draws_start,
                            len: rp.draws.len() as u32,
                        },
                        barrier_before: rp.barrier_before,
                        discard_color_mask: rp.discard_color_mask,
                        discard_depth: rp.discard_depth,
                    }));
                    owned_plans.push(None);
                }
                Pass::Blit(ops) => {
                    let start = intern.blit_ops.len() as u32;
                    for op in ops {
                        let item = match op {
                            BlitOp::Copy { src, dst, len } => OwnedBlitOp::Copy {
                                src: (intern.buf(src.0), src.1 as usize),
                                dst: (intern.buf(dst.0), dst.1 as usize),
                                len: *len,
                            },
                            BlitOp::Fill { dst, len, value } => OwnedBlitOp::Fill {
                                dst: (intern.buf(dst.0), dst.1 as usize),
                                len: *len,
                                value: *value,
                            },
                            BlitOp::CopyTexture {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                            } => OwnedBlitOp::CopyTexture {
                                src: intern.tex(src),
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: intern.tex(dst),
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            BlitOp::CopyBufferToTexture {
                                src,
                                len,
                                row_pitch,
                                slice_pitch,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                            } => OwnedBlitOp::CopyBufferToTexture {
                                src: (intern.buf(src.0), src.1 as usize),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                                size: *size,
                                dst: intern.tex(dst),
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            BlitOp::CopyTextureToBuffer {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                dst,
                                len,
                                row_pitch,
                                slice_pitch,
                            } => OwnedBlitOp::CopyTextureToBuffer {
                                src: intern.tex(src),
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: (intern.buf(dst.0), dst.1 as usize),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                            },
                            BlitOp::CopyDepthPlane {
                                texture,
                                color,
                                mip,
                                slice,
                                stencil,
                                to_texture,
                                size,
                                row_pitch,
                            } => OwnedBlitOp::CopyDepthPlane {
                                texture: intern.tex(texture),
                                color: intern.tex(color),
                                mip: *mip,
                                slice: *slice,
                                stencil: *stencil,
                                to_texture: *to_texture,
                                size: *size,
                                row_pitch: *row_pitch,
                            },
                        };
                        intern.blit_ops.push(item);
                    }
                    owned_passes.push(OwnedPass::Blit(SliceRange {
                        start,
                        len: ops.len() as u32,
                    }));
                    owned_plans.push(None);
                }
                Pass::ClearColorRects { target, .. } => {
                    owned_passes.push(OwnedPass::ClearColorRects(intern.tex(target)));
                    owned_plans.push(None);
                }
                Pass::Upscale(up) => {
                    owned_passes.push(OwnedPass::Upscale(OwnedUpscalePass {
                        color: intern.tex(&up.color),
                        depth: intern.tex(&up.depth),
                        motion: intern.tex(&up.motion),
                        output: intern.tex(&up.output),
                        output2: up.output2.as_ref().map(|t| intern.tex(t)),
                        jitter: up.jitter,
                        exposure: up.exposure,
                        reset: up.reset,
                        replace: up.replace,
                        left_out: up.left_out,
                        capture_only: up.capture_only,
                    }));
                    owned_plans.push(None);
                }
                Pass::Ambient(_) => {
                    owned_passes.push(OwnedPass::Ambient);
                    owned_plans.push(None);
                }
            }
        }

        intern.finish(owned_passes, owned_plans)
    }

    #[inline]
    fn root_slice(&self, r: ByteRange) -> &[u8] {
        let s = r.start as usize;
        &self.root_bytes[s..s + r.len as usize]
    }

    #[inline]
    fn resource_indices(&self, r: SliceRange) -> &[u32] {
        let s = r.start as usize;
        &self.buf_indices[s..s + r.len as usize]
    }

    #[inline]
    fn vb_entries(&self, r: SliceRange) -> &[(usize, u32, usize)] {
        let s = r.start as usize;
        &self.vb_slab[s..s + r.len as usize]
    }

    fn build_compute_storage<'a>(
        &'a self,
        scratch: &mut RebuildScratch,
    ) -> Vec<Vec<Dispatch<'a, Metal>>> {
        let mut out = Vec::with_capacity(self.passes.len());
        for p in &self.passes {
            match p {
                OwnedPass::Compute(range) => {
                    let mut list = scratch.take_dispatch_list();
                    list.reserve(range.len as usize);
                    let start = range.start as usize;
                    for d in &self.dispatches[start..start + range.len as usize] {
                        list.push(Dispatch {
                            pipeline: &self.compute_pipelines[d.pipeline as usize],
                            root: scratch.take_root(self.root_slice(d.root)),
                            resources: scratch
                                .fill_resources(&self.buffers, self.resource_indices(d.resources)),
                            heaps: Heaps {
                                resource: d.heaps.resource.map(|i| &self.heaps[i as usize]),
                                sampler: d.heaps.sampler.map(|i| &self.heaps[i as usize]),
                            },
                            heap_access: HeapAccess {
                                all_writes: d.all_writes,
                                heap_write_mask: d.heap_write_mask,
                                unbounded_buffers: d.unbounded_buffers,
                                unbounded_textures: d.unbounded_textures,
                                buffer_only: d.buffer_only,
                                writes_textures: d.writes_textures,
                                reads_typed_buffers: d.reads_typed_buffers,
                                unbounded_typed_buffers: d.unbounded_typed_buffers,
                                guest_descriptors: d.guest_descriptors,
                                ranges_complete: d.ranges_complete,
                                ..HeapAccess::default()
                            },
                            root_heap_views: None,
                            groups: d.groups,
                            threads_per_group: d.threads_per_group,
                            indirect: d
                                .indirect
                                .map(|(i, p)| (&self.buffers[i as usize], p as *const u8)),
                            count: d
                                .count
                                .map(|(i, p, idx)| (&self.buffers[i as usize], p as *const u8, idx)),
                            barrier_before: d.barrier_before,
                        });
                    }
                    out.push(list);
                }
                _ => out.push(Vec::new()),
            }
        }
        out
    }

    fn build_upscale_storage(&self) -> Vec<Option<UpscalePass<Rc<Texture>>>> {
        if !self.passes.iter().any(|p| matches!(p, OwnedPass::Upscale(_))) {
            return Vec::new();
        }
        self.passes
            .iter()
            .map(|p| match p {
                OwnedPass::Upscale(u) => Some(UpscalePass {
                    color: Rc::new(self.textures[u.color as usize].shallow_snapshot()),
                    depth: Rc::new(self.textures[u.depth as usize].shallow_snapshot()),
                    motion: Rc::new(self.textures[u.motion as usize].shallow_snapshot()),
                    output: Rc::new(self.textures[u.output as usize].shallow_snapshot()),
                    output2: u
                        .output2
                        .map(|i| Rc::new(self.textures[i as usize].shallow_snapshot())),
                    jitter: u.jitter,
                    exposure: u.exposure,
                    reset: u.reset,
                    replace: u.replace,
                    left_out: u.left_out,
                    capture_only: u.capture_only,
                }),
                _ => None,
            })
            .collect()
    }

    fn build_passes<'a>(
        &'a self,
        compute_storage: &'a [Vec<Dispatch<'a, Metal>>],
        scratch: &mut RebuildScratch,
    ) -> Vec<Pass<'a, Metal>> {
        self.build_passes_with_upscale(compute_storage, &[], scratch)
    }

    fn build_passes_with_upscale<'a>(
        &'a self,
        compute_storage: &'a [Vec<Dispatch<'a, Metal>>],
        upscale_storage: &'a [Option<UpscalePass<Rc<Texture>>>],
        scratch: &mut RebuildScratch,
    ) -> Vec<Pass<'a, Metal>> {
        let mut out = Vec::with_capacity(self.passes.len());
        for (idx, p) in self.passes.iter().enumerate() {
            out.push(match p {
                OwnedPass::Compute(_) => Pass::Compute(compute_storage[idx].as_slice()),
                OwnedPass::Render(rp) => {
                    let mut color = scratch.take_color_vec();
                    color.reserve(rp.color.len as usize);
                    let cs = rp.color.start as usize;
                    for c in &self.colors[cs..cs + rp.color.len as usize] {
                        color.push(ColorTarget {
                            texture: &self.textures[c.texture as usize],
                            clear: c.clear,
                        });
                    }
                    let mut draws = scratch.take_draw_vec();
                    draws.reserve(rp.draws.len as usize);
                    let ds = rp.draws.start as usize;
                    for d in &self.draws[ds..ds + rp.draws.len as usize] {
                        draws.push(Draw {
                            pipeline: &self.render_pipelines[d.pipeline as usize],
                            topology: d.topology,
                            state: d.state.clone(),
                            root: scratch.take_root(self.root_slice(d.root)),
                            fragment_root: d
                                .fragment_root
                                .map(|r| scratch.take_root(self.root_slice(r))),
                            object_root: d
                                .object_root
                                .map(|r| scratch.take_root(self.root_slice(r))),
                            heaps: Heaps {
                                resource: d.heaps.resource.map(|i| &self.heaps[i as usize]),
                                sampler: d.heaps.sampler.map(|i| &self.heaps[i as usize]),
                            },
                            heap_access: HeapAccess {
                                all_stages: if d.pre_frag_heap_read { STAGE_FIRST } else { 0 },
                                all_writes: d.writes_uav,
                                buffer_only: d.buffer_only_no_textures,
                                ranges_complete: d.buffer_only_no_textures || !d.writes_uav,
                                ..HeapAccess::default()
                            },
                            resources: scratch
                                .fill_resources(&self.buffers, self.resource_indices(d.resources)),
                            vertex_buffers: scratch
                                .fill_vbs(&self.buffers, self.vb_entries(d.vertex_buffers)),
                            index_buffer: d
                                .index_buffer
                                .map(|(i, ptr)| (&self.buffers[i as usize], ptr as *const u8)),
                            call: d.call,
                            indirect: d
                                .indirect
                                .map(|(i, p)| (&self.buffers[i as usize], p as *const u8)),
                            count: d
                                .count
                                .map(|(i, p, idx)| (&self.buffers[i as usize], p as *const u8, idx)),
                        });
                    }
                    Pass::Render(RenderPass {
                        color,
                        depth: rp.depth.as_ref().map(|d| DepthTarget {
                            texture: &self.textures[d.texture as usize],
                            clear: d.clear,
                            clear_stencil: d.clear_stencil,
                        }),
                        draws,
                        barrier_before: rp.barrier_before,
                        discard_color_mask: rp.discard_color_mask,
                        discard_depth: rp.discard_depth,
                    })
                }
                OwnedPass::Blit(range) => {
                    let mut ops = scratch.take_blit_vec();
                    ops.reserve(range.len as usize);
                    let start = range.start as usize;
                    for op in &self.blit_ops[start..start + range.len as usize] {
                        ops.push(match op {
                            OwnedBlitOp::Copy { src, dst, len } => BlitOp::Copy {
                                src: (&self.buffers[src.0 as usize], src.1 as *const u8),
                                dst: (&self.buffers[dst.0 as usize], dst.1 as *const u8),
                                len: *len,
                            },
                            OwnedBlitOp::Fill { dst, len, value } => BlitOp::Fill {
                                dst: (&self.buffers[dst.0 as usize], dst.1 as *const u8),
                                len: *len,
                                value: *value,
                            },
                            OwnedBlitOp::CopyTexture {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                            } => BlitOp::CopyTexture {
                                src: &self.textures[*src as usize],
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: &self.textures[*dst as usize],
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            OwnedBlitOp::CopyBufferToTexture {
                                src,
                                len,
                                row_pitch,
                                slice_pitch,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                            } => BlitOp::CopyBufferToTexture {
                                src: (&self.buffers[src.0 as usize], src.1 as *const u8),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                                size: *size,
                                dst: &self.textures[*dst as usize],
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            OwnedBlitOp::CopyTextureToBuffer {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                dst,
                                len,
                                row_pitch,
                                slice_pitch,
                            } => BlitOp::CopyTextureToBuffer {
                                src: &self.textures[*src as usize],
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: (&self.buffers[dst.0 as usize], dst.1 as *const u8),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                            },
                            OwnedBlitOp::CopyDepthPlane {
                                texture,
                                color,
                                mip,
                                slice,
                                stencil,
                                to_texture,
                                size,
                                row_pitch,
                            } => BlitOp::CopyDepthPlane {
                                texture: &self.textures[*texture as usize],
                                color: &self.textures[*color as usize],
                                mip: *mip,
                                slice: *slice,
                                stencil: *stencil,
                                to_texture: *to_texture,
                                size: *size,
                                row_pitch: *row_pitch,
                            },
                        });
                    }
                    Pass::Blit(ops)
                }
                OwnedPass::ClearColorRects(tex_idx) => Pass::ClearColorRects {
                    target: &self.textures[*tex_idx as usize],
                    color: [0.0; 4],
                    rects: &[],
                },
                OwnedPass::Upscale(_) => Pass::Upscale(
                    upscale_storage[idx]
                        .as_ref()
                        .expect("upscale storage built for OwnedPass::Upscale"),
                ),
                OwnedPass::Ambient => Pass::Blit(scratch.take_blit_vec()),
            });
        }
        out
    }

    fn rebuild_resource_barriers(&self, plan: &OwnedPlan) -> Vec<Option<Vec<Res>>> {
        let s = plan.resource_barriers.start as usize;
        let spans = &self.resource_barrier_spans[s..s + plan.resource_barriers.len as usize];
        let mut out = Vec::with_capacity(spans.len());
        for &(start, len) in spans {
            if start == u32::MAX {
                out.push(None);
            } else {
                let lo = start as usize;
                out.push(Some(
                    self.resource_barrier_slab[lo..lo + len as usize].to_vec(),
                ));
            }
        }
        out
    }

    fn build_plans<'a>(
        &'a self,
        compute_storage: &'a [Vec<Dispatch<'a, Metal>>],
    ) -> Vec<Option<compute_hazards::PlannedPass<'a, 'a>>> {
        self.plans
            .iter()
            .enumerate()
            .map(|(idx, opt)| {
                opt.map(|p| {
                    let a0 = p.active.start as usize;
                    let b0 = p.buffer_only_synthetic.start as usize;
                    let s0 = p.planned_scope.start as usize;
                    compute_hazards::PlannedPass {
                        active: self.plan_active_slab[a0..a0 + p.active.len as usize]
                            .iter()
                            .map(|&(d_idx, b)| (&compute_storage[idx][d_idx as usize], b))
                            .collect(),
                        buffer_only_synthetic: self.plan_buf_only_slab
                            [b0..b0 + p.buffer_only_synthetic.len as usize]
                            .to_vec(),
                        planned_scope: self.plan_scope_slab[s0..s0 + p.planned_scope.len as usize]
                            .to_vec(),
                        resource_barriers: self.rebuild_resource_barriers(&p),
                        title_dep_planned: true,
                    }
                })
            })
            .collect()
    }

    /// Metal 4 worker plan builder: evaluates `mtl4_barrier_needs_resource_alias` directly against
    /// `self.resource_barrier_slab` slices with ZERO `Vec<Res>` clones and ZERO ObjC retain/release.
    #[allow(clippy::type_complexity)]
    fn build_plans_mtl4<'a>(
        &'a self,
        compute_storage: &'a [Vec<Dispatch<'a, Metal>>],
    ) -> (
        Vec<Option<compute_hazards::PlannedPass<'a, 'a>>>,
        Vec<Option<Vec<bool>>>,
    ) {
        let mut plans = Vec::with_capacity(self.plans.len());
        let mut needs_alias = Vec::with_capacity(self.plans.len());
        for (idx, opt) in self.plans.iter().enumerate() {
            match opt {
                Some(p) => {
                    let a0 = p.active.start as usize;
                    let s0 = p.planned_scope.start as usize;
                    let scopes = &self.plan_scope_slab[s0..s0 + p.planned_scope.len as usize];
                    let rb_s = p.resource_barriers.start as usize;
                    let spans = &self.resource_barrier_spans
                        [rb_s..rb_s + p.resource_barriers.len as usize];
                    let mut alias_flags = Vec::with_capacity(scopes.len());
                    for (i, &scope) in scopes.iter().enumerate() {
                        let res_slice = spans.get(i).and_then(|&(start, len)| {
                            if start == u32::MAX {
                                None
                            } else {
                                let lo = start as usize;
                                Some(&self.resource_barrier_slab[lo..lo + len as usize])
                            }
                        });
                        alias_flags.push(compute_hazards::mtl4_barrier_needs_resource_alias(
                            scope, res_slice, false,
                        ));
                    }
                    plans.push(Some(compute_hazards::PlannedPass {
                        active: self.plan_active_slab[a0..a0 + p.active.len as usize]
                            .iter()
                            .map(|&(d_idx, b)| (&compute_storage[idx][d_idx as usize], b))
                            .collect(),
                        buffer_only_synthetic: Vec::new(),
                        planned_scope: scopes.to_vec(),
                        resource_barriers: Vec::new(),
                        title_dep_planned: true,
                    }));
                    needs_alias.push(Some(alias_flags));
                }
                None => {
                    plans.push(None);
                    needs_alias.push(None);
                }
            }
        }
        (plans, needs_alias)
    }
}

type ChunkJobSpec = (
    usize,
    u64,
    SendObj<dyn MTLCommandBuffer>,
    Range<usize>,
    u64,
    u64,
    Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    usize,
    Option<SendObj<dyn MTLFence>>,
);

/// Side-queue payload for `BAREMETAL_SIDE_QUEUE_MIN` (omitted entirely when the threshold is off).
struct AsyncSideJob {
    sets: Vec<SendObj<dyn MTLResidencySet>>,
    pool_set: Option<SendObj<dyn MTLResidencySet>>,
    min_dispatches: usize,
    moves: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// Coordinator-captured state for worker-owned open-CB coalescing (`BAREMETAL_ASYNC_CB_BATCH`).
struct AsyncBatchPayload {
    queue: SendObj<dyn MTLCommandQueue>,
    sets: Vec<SendObj<dyn MTLResidencySet>>,
    guest: Vec<guest::Pending>,
    guest_kernels: Option<[SendObj<dyn MTLComputePipelineState>; 3]>,
    base_serial: u64,
    end_serial: u64,
    wait_seq: u64,
    signal_seq: u64,
    initial_waits: Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    /// Already-committed BVH build queue sync event (`BvhMetalCache::build_queue`); waited on
    /// `open.cb` right before the RT pass without flushing unrelated queues or splitting CBs.
    hw_rt_wait: Option<(SendObj<dyn MTLSharedEvent>, u64)>,
    final_signals: Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    signal_count: usize,
    pass_count: usize,
    use_queue_fence: bool,
    queue_fence: Option<SendObj<dyn MTLFence>>,
    fence_seed: (bool, bool),
}

enum CbTarget {
    PreAllocated {
        chunk_job: ChunkJobSpec,
        use_queue_fence: bool,
        queue_fence: Option<SendObj<dyn MTLFence>>,
        fence_seed: (bool, bool),
        fence_override: Option<(bool, bool)>,
        side: Option<AsyncSideJob>,
    },
    WorkerBatch(AsyncBatchPayload),
}

struct AsyncJob {
    shared: OwnedShared,
    queue_id: usize,
    queue_event: SendObj<dyn MTLSharedEvent>,
    bundle: OwnedPassBundle,
    end_serial: u64,
    has_passes: bool,
    target: CbTarget,
}

struct AsyncSignalEvent {
    queue_id: usize,
    queue: SendObj<dyn MTLCommandQueue>,
    queue_event: SendObj<dyn MTLSharedEvent>,
    event: SendObj<dyn MTLSharedEvent>,
    val: u64,
    use_queue_fence: bool,
    queue_fence: Option<SendObj<dyn MTLFence>>,
    fence_seed: (bool, bool),
    wait_seq: u64,
}

pub(super) struct Mtl4JobMeta {
    pub(super) dev: SendObj<dyn MTLDevice>,
    pub(super) default_depth: Option<SendObj<dyn MTLDepthStencilState>>,
    pub(super) gates_pso: Option<SendObj<dyn MTLComputePipelineState>>,
    pub(super) guest_kernels: Option<[SendObj<dyn MTLComputePipelineState>; 3]>,
    pub(super) depth_scratch: Option<SendObj<dyn MTLBuffer>>,
    pub(super) pool_set_ids: Arc<FastSet<usize>>,
    pub(super) rt_set: Option<SendObj<dyn MTLResidencySet>>,
    pub(super) rt_ring_idx: Option<usize>,
    pub(super) hazard_untracked: bool,
    pub(super) trace_fails: bool,
    pub(super) max_batch_passes: usize,
    pub(super) batch_enabled: bool,
    pub(super) render_on: bool,
    pub(super) gate_dispatches: Arc<AtomicU64>,
    pub(super) queue_id: usize,
    pub(super) queue_ordered: bool,
    pub(super) mtl4_inner: Arc<Mutex<crate::mtl4::Mtl4QueueInner>>,
    pub(super) order_event: SendObj<dyn MTLSharedEvent>,
    pub(super) serial: u64,
    pub(super) end_serial: u64,
    pub(super) prior_order_seq: u64,
    pub(super) order_seq: u64,
    pub(super) m3_epoch: u64,
    pub(super) title_signals_count: usize,
    pub(super) signal_error: Option<String>,
    pub(super) has_render: bool,
    pub(super) mtl4_upscale: Option<Arc<Mutex<super::metalfx_upscale::Mtl4Upscale>>>,
}

/// Pooled Metal 4 async job buffer recycled from `metal-async-encode` back to `TITLE`.
/// All `Vec` slabs keep their capacity across submissions while every retained ObjC handle is
/// dropped on the worker thread in [`Self::clear_for_recycle`] before returning to the free-list.
pub(super) struct AsyncMtl4Job {
    pub(super) meta: Option<Mtl4JobMeta>,
    pub(super) heap_sets: Vec<SendObj<dyn MTLResidencySet>>,
    pub(super) incoming_waits: Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    pub(super) signal_pairs: Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    pub(super) prepared_clears: Vec<Option<super::PreparedClearRect>>,
    pub(super) guest: Vec<guest::Pending>,
    bundle: OwnedPassBundle,
}

impl AsyncMtl4Job {
    fn empty() -> Self {
        Self {
            meta: None,
            heap_sets: Vec::new(),
            incoming_waits: Vec::new(),
            signal_pairs: Vec::new(),
            prepared_clears: Vec::new(),
            guest: Vec::new(),
            bundle: OwnedPassBundle::empty(),
        }
    }

    /// Drops every retained ObjC handle and resets every `Vec` to len 0 while preserving normal
    /// capacities and trimming runaway spike capacities.
    fn clear_for_recycle(&mut self) {
        self.meta = None;
        self.heap_sets.clear();
        self.incoming_waits.clear();
        self.signal_pairs.clear();
        self.prepared_clears.clear();
        self.guest.clear();
        self.bundle.clear();
        trim_vec_cap(&mut self.heap_sets, CAP_JOB_SMALL_VEC);
        trim_vec_cap(&mut self.incoming_waits, CAP_JOB_SMALL_VEC);
        trim_vec_cap(&mut self.signal_pairs, CAP_JOB_SMALL_VEC);
        trim_vec_cap(&mut self.prepared_clears, CAP_JOB_SMALL_VEC);
        trim_vec_cap(&mut self.guest, CAP_JOB_SMALL_VEC);
        self.bundle.trim_excess_capacity();
    }

    pub(super) fn capture_mtl4_into<'p, 'r>(
        &mut self,
        passes: &'p [Pass<'r, Metal>],
        est: BundleEstimates,
        plan_compute: impl FnMut(&'p [Dispatch<'r, Metal>]) -> compute_hazards::PlannedPass<'p, 'r>,
    ) {
        if passes.is_empty() {
            self.bundle.clear();
            return;
        }
        let recycled = std::mem::replace(&mut self.bundle, OwnedPassBundle::empty());
        self.bundle = OwnedPassBundle::capture_mtl4_into(recycled, passes, est, plan_compute);
    }
}

static RECYCLE_MTL4_JOBS: OnceLock<Mutex<Vec<Box<AsyncMtl4Job>>>> = OnceLock::new();

pub(super) fn take_recycled_mtl4_job() -> Box<AsyncMtl4Job> {
    let pool = RECYCLE_MTL4_JOBS.get_or_init(|| Mutex::new(Vec::with_capacity(MTL4_JOB_POOL_CAP)));
    pool.lock()
        .ok()
        .and_then(|mut v| v.pop())
        .unwrap_or_else(|| Box::new(AsyncMtl4Job::empty()))
}

fn return_recycled_mtl4_job(mut job: Box<AsyncMtl4Job>) {
    job.clear_for_recycle();
    let pool = RECYCLE_MTL4_JOBS.get_or_init(|| Mutex::new(Vec::with_capacity(MTL4_JOB_POOL_CAP)));
    if let Ok(mut v) = pool.lock()
        && v.len() < MTL4_JOB_POOL_CAP
    {
        v.push(job);
    }
}

pub(super) struct Mtl4ZeroPassMeta {
    pub(super) queue_id: usize,
    pub(super) mtl4_inner: Arc<Mutex<crate::mtl4::Mtl4QueueInner>>,
    pub(super) order_event: SendObj<dyn MTLSharedEvent>,
    pub(super) serial: u64,
    pub(super) end_serial: u64,
    pub(super) prior_order_seq: u64,
    pub(super) order_seq: u64,
    pub(super) m3_epoch: u64,
    pub(super) title_signals_count: usize,
    pub(super) signal_error: Option<String>,
    pub(super) batch_enabled: bool,
    pub(super) trace_fails: bool,
}

pub(super) struct Mtl4ZeroPassJob {
    pub(super) meta: Option<Mtl4ZeroPassMeta>,
    pub(super) incoming_waits: Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    pub(super) signal_pairs: Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
}

impl Mtl4ZeroPassJob {
    fn empty() -> Self {
        Self {
            meta: None,
            incoming_waits: Vec::new(),
            signal_pairs: Vec::new(),
        }
    }

    fn clear_for_recycle(&mut self) {
        self.meta = None;
        self.incoming_waits.clear();
        self.signal_pairs.clear();
        trim_vec_cap(&mut self.incoming_waits, CAP_JOB_SMALL_VEC);
        trim_vec_cap(&mut self.signal_pairs, CAP_JOB_SMALL_VEC);
    }
}

static RECYCLE_MTL4_ZERO_JOBS: OnceLock<Mutex<Vec<Box<Mtl4ZeroPassJob>>>> = OnceLock::new();

pub(super) fn take_recycled_mtl4_zero_job() -> Box<Mtl4ZeroPassJob> {
    let pool =
        RECYCLE_MTL4_ZERO_JOBS.get_or_init(|| Mutex::new(Vec::with_capacity(MTL4_JOB_POOL_CAP)));
    pool.lock()
        .ok()
        .and_then(|mut v| v.pop())
        .unwrap_or_else(|| Box::new(Mtl4ZeroPassJob::empty()))
}

fn return_recycled_mtl4_zero_job(mut job: Box<Mtl4ZeroPassJob>) {
    job.clear_for_recycle();
    let pool =
        RECYCLE_MTL4_ZERO_JOBS.get_or_init(|| Mutex::new(Vec::with_capacity(MTL4_JOB_POOL_CAP)));
    if let Ok(mut v) = pool.lock()
        && v.len() < MTL4_JOB_POOL_CAP
    {
        v.push(job);
    }
}

struct AsyncMtl4SignalEvent {
    mtl4_inner: Arc<Mutex<crate::mtl4::Mtl4QueueInner>>,
    event: SendObj<dyn MTLSharedEvent>,
    val: u64,
}

enum WorkerMsg {
    Job(AsyncJob),
    SignalEvent(AsyncSignalEvent),
    Mtl4Job(Box<AsyncMtl4Job>),
    Mtl4ZeroPass(Box<Mtl4ZeroPassJob>),
    Mtl4SignalEvent(AsyncMtl4SignalEvent),
    Flush,
}

/// Enqueues a pre-populated recycled Metal 4 job onto the dedicated FIFO `metal-async-encode`
/// worker thread with ZERO `Mtl4QueueInner` mutex locks and ZERO `Box::new` on `TITLE`.
pub(super) fn enqueue_mtl4_job(
    job: Box<AsyncMtl4Job>,
    passes: &[Pass<'_, Metal>],
) -> Result<(), SubmitFailure> {
    let queue_id = job.meta.as_ref().expect("mtl4 job meta populated").queue_id;
    {
        let (lock, _) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending += 1;
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
    }
    add_queued_for_queue(queue_id, 1);
    let tx = worker_tx();
    let msg = WorkerMsg::Mtl4Job(job);
    if let Err(mpsc::SendError(WorkerMsg::Mtl4Job(mut job))) = tx.send(msg) {
        sub_queued_for_queue(queue_id, 1);
        let (lock, cv) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = pending.saturating_sub(1);
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
        if *pending == 0 {
            cv.notify_all();
        }
        let meta = job.meta.take().expect("mtl4 job meta populated");
        let mut owed_fills = Vec::new();
        for pass in passes {
            if let Pass::Blit(ops) = pass {
                for op in ops {
                    if let BlitOp::Fill { dst, len, value } = op {
                        owed_fills.push((
                            dst.0.buf.clone(),
                            dst.1 as usize - dst.0.base as usize,
                            *len,
                            *value,
                        ));
                    }
                }
            }
        }
        let mut events = Vec::with_capacity(job.signal_pairs.len() + 1);
        if meta.order_seq > 0 {
            events.push((meta.order_event.0, meta.order_seq));
        }
        events.extend(job.signal_pairs.drain(..).map(|(e, v)| (e.0, v)));
        let owed = Arc::new(Owed::from_fills(
            events,
            owed_fills,
            meta.title_signals_count,
        ));
        owed.recover();
        owed.completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed.pay_refund();
        }
        note_committed_serial(meta.end_serial);
        return Err(SubmitFailure::uncommitted("async encode worker stopped"));
    }
    Ok(())
}

/// Enqueues a 0-pass Metal 4 wait/signal onto the dedicated FIFO `metal-async-encode` worker
/// with ZERO `drain()`, ZERO `Mtl4QueueInner` mutex locks, and ZERO `Box::new` on `TITLE`.
/// Standalone signals attach directly to an open `OpenBatch` without splitting the command buffer.
pub(super) fn enqueue_mtl4_zero_pass(job: Box<Mtl4ZeroPassJob>) -> Result<(), SubmitFailure> {
    let queue_id = job
        .meta
        .as_ref()
        .expect("mtl4 zero-pass meta populated")
        .queue_id;
    {
        let (lock, _) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending += 1;
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
    }
    add_queued_for_queue(queue_id, 1);
    let tx = worker_tx();
    let msg = WorkerMsg::Mtl4ZeroPass(job);
    if let Err(mpsc::SendError(WorkerMsg::Mtl4ZeroPass(mut job))) = tx.send(msg) {
        sub_queued_for_queue(queue_id, 1);
        let (lock, cv) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = pending.saturating_sub(1);
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
        if *pending == 0 {
            cv.notify_all();
        }
        let meta = job.meta.take().expect("mtl4 zero-pass meta populated");
        let mut events = Vec::with_capacity(job.signal_pairs.len() + 1);
        if meta.order_seq > 0 {
            events.push((meta.order_event.0, meta.order_seq));
        }
        events.extend(job.signal_pairs.drain(..).map(|(e, v)| (e.0, v)));
        let owed = Arc::new(Owed::from_fills(events, Vec::new(), meta.title_signals_count));
        owed.recover();
        owed.completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed.pay_refund();
        }
        note_committed_serial(meta.end_serial);
        return Err(SubmitFailure::uncommitted("async encode worker stopped"));
    }
    Ok(())
}

/// Non-blocking async fast path for [`Queue::signal_event_gpu`] on a Metal 4 queue: enqueues an
/// ordered GPU event signal onto the single FIFO `metal-async-encode` worker (flushing the queue's
/// open MTL4 batch first) so `hw_rt_order_after_queue` never stalls `TITLE` in `drain()` mid-frame.
pub(crate) fn try_enqueue_mtl4_signal_event(
    queue: &Queue,
    event: &ProtocolObject<dyn MTLSharedEvent>,
    val: u64,
) -> Option<crate::metal::SignalEventOutcome> {
    if !mtl4_async_enabled() || queue.fence_started() {
        return None;
    }
    let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
    if has_worker_fence_state_for(queue_id) {
        return None;
    }
    let mtl4_inner = {
        let mtl4_ref = queue.5.borrow();
        let mtl4_q = mtl4_ref.as_ref()?;
        let target = queue.3.get();
        let mtl4_owns_tip = target > 0
            && target == mtl4_q.queued_order_seq()
            && mtl4_q.queued_m3_epoch() == queue.m3_submit_epoch();
        if !mtl4_owns_tip {
            return None;
        }
        if queue.2.signaledValue() >= target {
            return Some(crate::metal::SignalEventOutcome::AlreadyIdle);
        }
        mtl4_q.clone_inner_arc()
    };
    {
        let (lock, _) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending += 1;
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
    }
    let tx = worker_tx();
    let msg = WorkerMsg::Mtl4SignalEvent(AsyncMtl4SignalEvent {
        mtl4_inner,
        event: SendObj(event.retain()),
        val,
    });
    if tx.send(msg).is_err() {
        let (lock, cv) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = pending.saturating_sub(1);
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
        if *pending == 0 {
            cv.notify_all();
        }
        return Some(crate::metal::SignalEventOutcome::Failed);
    }
    Some(crate::metal::SignalEventOutcome::Signaled)
}

/// Non-blocking async fast path for [`Queue::signal_event_gpu`]: enqueues an ordered GPU event
/// signal onto the single FIFO async encode worker (piggybacking on the queue's open `WorkerBatch`
/// CB when present and committing it immediately) so callers like `hw_rt_order_after_queue` never
/// stall `TITLE` in `async_encode::drain()`.
pub(crate) fn try_enqueue_signal_event(
    queue: &Queue,
    event: &ProtocolObject<dyn MTLSharedEvent>,
    val: u64,
) -> Option<crate::metal::SignalEventOutcome> {
    if !enabled() || !queue.1.get() {
        return None;
    }
    let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
    let use_queue_fence = queue.fence_started();
    let wait_seq = if use_queue_fence {
        queue.pending_event_seq()
    } else {
        queue.3.get()
    };
    if !use_queue_fence
        && (wait_seq == 0 || queue.2.signaledValue() >= wait_seq)
        && !is_busy()
    {
        return Some(crate::metal::SignalEventOutcome::AlreadyIdle);
    }
    let queue_fence = if use_queue_fence {
        queue.7.borrow().clone().map(SendObj)
    } else {
        None
    };
    if use_queue_fence && queue_fence.is_none() {
        return None;
    }
    let fence_seed = (use_queue_fence, queue.last_enc_render());
    queue.clear_last_enc_render();
    {
        let (lock, _) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending += 1;
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
    }
    let tx = worker_tx();
    let msg = WorkerMsg::SignalEvent(AsyncSignalEvent {
        queue_id,
        queue: SendObj(queue.0.clone()),
        queue_event: SendObj(queue.2.clone()),
        event: SendObj(event.retain()),
        val,
        use_queue_fence,
        queue_fence,
        fence_seed,
        wait_seq,
    });
    if tx.send(msg).is_err() {
        let (lock, cv) = idle_sync();
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = pending.saturating_sub(1);
        ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
        if *pending == 0 {
            cv.notify_all();
        }
        return Some(crate::metal::SignalEventOutcome::Failed);
    }
    Some(crate::metal::SignalEventOutcome::Signaled)
}

struct OpenBatchCb {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    fence: Retained<ProtocolObject<dyn MTLFence>>,
    queue_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    started: bool,
    last_render_only: bool,
    last_signal_seq: u64,
    end_serial: u64,
    passes_encoded: usize,
    jobs_merged: usize,
    attached_sets: Vec<usize>,
    flights: Vec<(u64, Arc<Owed>)>,
    /// Standalone GPU signals attached via `WorkerMsg::SignalEvent` (recovered on error/shutdown).
    extra_signals: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    held: bool,
    has_external_signal: bool,
    signaled_events: Vec<(usize, u64)>,
    /// External/HW-RT `(event_ptr, val)` waits already encoded at the start of this CB.
    waited_events: Vec<(usize, u64)>,
    use_queue_fence: bool,
    cb_has_encoder: bool,
    opened_at: std::time::Instant,
}

fn worker_tx() -> &'static mpsc::SyncSender<WorkerMsg> {
    WORKER_TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(QUEUE_CAPACITY);
        std::thread::Builder::new()
            .name("metal-async-encode".into())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                {
                    unsafe extern "C" {
                        fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                    }
                    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                    // SAFETY: sets QoS class on this dedicated Metal encode worker thread.
                    unsafe {
                        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    }
                }
                let mut single_ctx = EncodeContext::new(MTLResourceOptions::StorageModePrivate);
                let mut worker_side_queues: HashMap<usize, SideQueueWorker> = HashMap::new();
                let mut open_cbs: HashMap<usize, OpenBatchCb> = HashMap::new();
                let max_passes = async_cb_batch_max_passes();
                let batch_wait_us = async_cb_batch_wait_us();
                let min_inflight = async_cb_batch_min_inflight();
                loop {
                    let msg = if open_cbs.is_empty() {
                        match rx.recv() {
                            Ok(m) => m,
                            Err(_) => break,
                        }
                    } else {
                        match rx.try_recv() {
                            Ok(m) => m,
                            Err(mpsc::TryRecvError::Empty) => {
                                if min_inflight > 0 {
                                    let idle: Vec<usize> = open_cbs
                                        .keys()
                                        .copied()
                                        .filter(|qid| queue_flights_in_flight(*qid) < min_inflight)
                                        .collect();
                                    for qid in idle {
                                        if let Some(open) = open_cbs.remove(&qid) {
                                            commit_open_cb(qid, open, &mut single_ctx);
                                        }
                                    }
                                }
                                if open_cbs.is_empty() {
                                    continue;
                                }
                                if batch_wait_us == 0 {
                                    let qids: Vec<usize> = open_cbs.keys().copied().collect();
                                    for qid in qids {
                                        if let Some(open) = open_cbs.remove(&qid) {
                                            commit_open_cb(qid, open, &mut single_ctx);
                                        }
                                    }
                                    continue;
                                }
                                match rx.recv_timeout(Duration::from_micros(batch_wait_us)) {
                                    Ok(m) => m,
                                    Err(mpsc::RecvTimeoutError::Timeout) => {
                                        let qids: Vec<usize> = open_cbs.keys().copied().collect();
                                        for qid in qids {
                                            if let Some(open) = open_cbs.remove(&qid) {
                                                commit_open_cb(qid, open, &mut single_ctx);
                                            }
                                        }
                                        continue;
                                    }
                                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                                }
                            }
                            Err(mpsc::TryRecvError::Disconnected) => break,
                        }
                    };
                    match msg {
                        WorkerMsg::Flush => {
                            let qids: Vec<usize> = open_cbs.keys().copied().collect();
                            for qid in qids {
                                if let Some(open) = open_cbs.remove(&qid) {
                                    commit_open_cb(qid, open, &mut single_ctx);
                                }
                            }
                        }
                        WorkerMsg::SignalEvent(sig) => {
                            run_signal_event_job(sig, &mut single_ctx, &mut open_cbs);
                        }
                        WorkerMsg::Mtl4Job(job) => {
                            run_mtl4_job(job, &mut single_ctx, &mut open_cbs);
                        }
                        WorkerMsg::Mtl4ZeroPass(job) => {
                            run_mtl4_zero_pass_job(job, &mut single_ctx, &mut open_cbs);
                        }
                        WorkerMsg::Mtl4SignalEvent(sig) => {
                            run_mtl4_signal_event_job(sig, &mut single_ctx, &mut open_cbs);
                        }
                        WorkerMsg::Job(job) => {
                            let job_qid = job.queue_id;
                            handle_async_job(
                                job,
                                &mut single_ctx,
                                &mut worker_side_queues,
                                &mut open_cbs,
                                max_passes,
                            );
                            // Prevent cross-queue starvation: continuous traffic on one queue must
                            // never keep another queue's open CB uncommitted past `batch_wait_us`.
                            if batch_wait_us > 0 && open_cbs.len() > 1 {
                                let max_age = Duration::from_micros(batch_wait_us);
                                let stale: Vec<usize> = open_cbs
                                    .iter()
                                    .filter(|&(&qid, open)| {
                                        qid != job_qid && open.opened_at.elapsed() >= max_age
                                    })
                                    .map(|(&qid, _)| qid)
                                    .collect();
                                for qid in stale {
                                    if let Some(open) = open_cbs.remove(&qid) {
                                        commit_open_cb(qid, open, &mut single_ctx);
                                    }
                                }
                            }
                        }
                    }
                    let (lock, cv) = idle_sync();
                    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *pending = pending.saturating_sub(1);
                    ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
                    if *pending == 0 {
                        cv.notify_all();
                    }
                }
            })
            .expect("spawn metal-async-encode worker thread");
        tx
    })
}

fn run_mtl4_signal_event_job(
    sig: AsyncMtl4SignalEvent,
    single_ctx: &mut EncodeContext,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
) {
    let _pool = SubmitPool::push();
    if !open_cbs.is_empty() {
        let qids: Vec<usize> = open_cbs.keys().copied().collect();
        for qid in qids {
            if let Some(open) = open_cbs.remove(&qid) {
                commit_open_cb(qid, open, single_ctx);
            }
        }
    }
    let AsyncMtl4SignalEvent {
        mtl4_inner,
        event,
        val,
    } = sig;
    let mut inner = mtl4_inner.lock().unwrap_or_else(|e| e.into_inner());
    let qid_serial = if inner.has_open_batch() {
        let qs = inner.open_batch.as_ref().map(|b| (b.queue_id, b.serial));
        let _ = super::flush_mtl4_batch_commit_with_reason(
            &mut inner,
            crate::mtl4::FlushReason::SignalEvent,
        );
        qs
    } else {
        None
    };
    if RESIDENCY.changes().is_some() {
        inner.signal_event(&event.0, val);
        inner.record_committed_event(&event.0, val);
    } else {
        raise_at_least(&event.0, val);
    }
    drop(inner);
    if let Some((qid, serial)) = qid_serial {
        crate::mtl4::unregister_open_batch_queue(qid, serial);
    }
}

fn run_mtl4_zero_pass_job(
    mut job: Box<Mtl4ZeroPassJob>,
    single_ctx: &mut EncodeContext,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
) {
    run_mtl4_zero_pass_job_inner(&mut job, single_ctx, open_cbs);
    return_recycled_mtl4_zero_job(job);
}

fn run_mtl4_zero_pass_job_inner(
    job: &mut Mtl4ZeroPassJob,
    single_ctx: &mut EncodeContext,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
) {
    let _pool = SubmitPool::push();
    if !open_cbs.is_empty() {
        let qids: Vec<usize> = open_cbs.keys().copied().collect();
        for qid in qids {
            if let Some(open) = open_cbs.remove(&qid) {
                commit_open_cb(qid, open, single_ctx);
            }
        }
    }
    let Mtl4ZeroPassMeta {
        queue_id,
        mtl4_inner,
        order_event,
        serial,
        end_serial,
        prior_order_seq,
        order_seq,
        m3_epoch,
        title_signals_count,
        signal_error,
        batch_enabled,
        trace_fails,
    } = job.meta.take().expect("mtl4 zero-pass meta populated");
    let order_event = order_event.into_inner();
    let mut incoming_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
        if job.incoming_waits.is_empty() {
            Vec::new()
        } else {
            job.incoming_waits
                .drain(..)
                .map(|(e, v)| (e.into_inner(), v))
                .filter(|(ev, raw)| *raw > 0 && ev.signaledValue() < *raw)
                .collect()
        };
    let signal_pairs: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
        if job.signal_pairs.is_empty() {
            Vec::new()
        } else {
            job.signal_pairs
                .drain(..)
                .map(|(e, v)| (e.into_inner(), v))
                .collect()
        };

    let recover_cpu = |order_ev: Retained<ProtocolObject<dyn MTLSharedEvent>>,
                       sigs: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>| {
        let mut events = Vec::with_capacity(sigs.len() + 1);
        if order_seq > 0 {
            events.push((order_ev, order_seq));
        }
        events.extend(sigs);
        let owed = Arc::new(Owed::from_fills(events, Vec::new(), title_signals_count));
        owed.recover();
        owed.completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed.pay_refund();
        }
        note_committed_serial(end_serial);
    };

    let Some(_commit_gate) = RESIDENCY.changes() else {
        recover_cpu(order_event, signal_pairs);
        sub_queued_for_queue(queue_id, 1);
        return;
    };

    if !incoming_waits.is_empty() {
        {
            let inner = mtl4_inner.lock().unwrap_or_else(|e| e.into_inner());
            incoming_waits.retain(|(ev, raw)| !inner.wait_satisfied_on_queue(ev, *raw));
        }
        if !incoming_waits.is_empty() {
            let _ = super::flush_other_mtl4_open_batches_for_waits(queue_id, &incoming_waits);
            incoming_waits.retain(|(ev, raw)| *raw > 0 && ev.signaledValue() < *raw);
        }
    }

    let mut inner = mtl4_inner.lock().unwrap_or_else(|e| e.into_inner());
    if !incoming_waits.is_empty() {
        incoming_waits.retain(|(ev, raw)| !inner.wait_satisfied_on_queue(ev, *raw));
    }
    let can_attach = batch_enabled
        && inner.open_batch.as_ref().is_some_and(|b| {
            incoming_waits.is_empty()
                || (signal_pairs.is_empty() && signal_error.is_none() && b.is_wait_only())
        });
    if can_attach {
        let batch = inner.open_batch.as_mut().expect("open_batch checked");
        for (ev, raw) in incoming_waits.drain(..) {
            batch.record_wait(ev, raw);
        }
        for (ev, raw) in signal_pairs {
            batch.record_signal_pair(ev, raw);
        }
        if let Some(e) = signal_error {
            batch.first_error.get_or_insert(e);
        }
        batch.reserved_order_seq = batch.reserved_order_seq.max(order_seq);
        batch.m3_epoch = m3_epoch;
        batch.end_serial = batch.end_serial.max(end_serial);
        batch.title_signals_count = batch
            .title_signals_count
            .saturating_add(title_signals_count);
        batch.submits_coalesced = batch.submits_coalesced.saturating_add(1);
        batch.last_append_at = std::time::Instant::now();
        let b_serial = batch.serial;
        let must_flush = batch.first_error.is_some();
        if must_flush {
            let _ = super::flush_mtl4_batch_commit_with_reason(
                &mut inner,
                crate::mtl4::FlushReason::ZeroPass,
            );
            drop(inner);
            crate::mtl4::unregister_open_batch_queue(queue_id, b_serial);
        } else {
            drop(inner);
            crate::mtl4::register_open_batch_queue(queue_id, b_serial, &mtl4_inner);
        }
        sub_queued_for_queue(queue_id, 1);
        return;
    }

    if let Some(b_serial) = inner.open_batch.as_ref().map(|b| b.serial) {
        let _ = super::flush_mtl4_batch_commit_with_reason(
            &mut inner,
            crate::mtl4::FlushReason::ZeroPass,
        );
        crate::mtl4::unregister_open_batch_queue(queue_id, b_serial);
    }

    incoming_waits.retain(|(ev, raw)| !inner.committed_event_satisfied(ev, *raw));
    let same_mtl4_prev = prior_order_seq > 0
        && prior_order_seq == inner.last_order_seq()
        && inner.last_m3_epoch() == m3_epoch;

    // Coalesce standalone Wait-only 0-pass submits into a fresh wait-only OpenBatch so the
    // immediately following `ExecuteCommandLists` merges into ONE CB (if flushed empty later,
    // `flush_mtl4_batch_commit_with_reason` still emits the 1-encoder AGX wedge guard).
    if batch_enabled
        && signal_pairs.is_empty()
        && signal_error.is_none()
        && !incoming_waits.is_empty()
        && let Some(mark) = inner.begin_cb()
    {
        super::register_mtl4_open_serial(serial);
        inner.open_batch = Some(crate::mtl4::OpenBatch::open(
            &mut inner,
            mark,
            serial,
            end_serial,
            queue_id,
            same_mtl4_prev,
            prior_order_seq,
            order_event,
            order_seq,
            m3_epoch,
            incoming_waits,
            1,
            trace_fails,
        ));
        drop(inner);
        crate::mtl4::register_open_batch_queue(queue_id, serial, &mtl4_inner);
        sub_queued_for_queue(queue_id, 1);
        return;
    }

    if prior_order_seq > 0 && !same_mtl4_prev && order_event.signaledValue() < prior_order_seq {
        incoming_waits.push((order_event.clone(), prior_order_seq));
    }

    if incoming_waits.is_empty() {
        inner.signal_event(&order_event, order_seq);
        for (ev, raw) in &signal_pairs {
            inner.signal_event(ev, *raw);
            inner.record_committed_event(ev, *raw);
        }
        inner.set_last_order_seq(order_seq);
        inner.set_last_m3_epoch(m3_epoch);
        drop(inner);
        note_committed_serial(end_serial);
        sub_queued_for_queue(queue_id, 1);
        return;
    }

    // Unsatisfied external wait: commit a 1-encoder 0-pass CB so macOS 26 AGX never sees bare
    // `waitForEvent:` -> `signalEvent:` without an intervening `commit:` (4.000s wedge guard).
    let Some(mark) = inner.begin_cb() else {
        drop(inner);
        recover_cpu(order_event, signal_pairs);
        sub_queued_for_queue(queue_id, 1);
        return;
    };
    if let Some(enc) = inner.open_compute_encoder() {
        inner.close_encoder(enc);
    } else {
        inner.abort_cb(mark);
        drop(inner);
        recover_cpu(order_event, signal_pairs);
        sub_queued_for_queue(queue_id, 1);
        return;
    }
    let mut events = Vec::with_capacity(signal_pairs.len() + 1);
    events.push((order_event.clone(), order_seq));
    events.extend(signal_pairs.iter().map(|(ev, raw)| (ev.clone(), *raw)));
    let owed = Arc::new(Owed::from_fills(events, Vec::new(), title_signals_count));
    {
        let mut flying = flights();
        flying.push_back(Flight {
            serial,
            queue: queue_id,
            since: std::time::Instant::now(),
            owed: owed.clone(),
        });
        update_min_in_flight(&flying, true);
    }
    note_committed_serial(end_serial);
    let mut emitted_waits: Vec<(super::SendRetained<ProtocolObject<dyn MTLSharedEvent>>, u64, u64)> =
        Vec::new();
    for (ev, raw) in &incoming_waits {
        let cur = ev.signaledValue();
        if *raw > 0 && cur < *raw {
            inner.wait_event(ev, *raw);
            inner.record_committed_event(ev, *raw);
            if trace_fails {
                emitted_waits.push((super::SendRetained(ev.clone()), cur, *raw));
            }
        }
    }
    let submit_t = std::time::Instant::now();
    let owed_done = owed.clone();
    inner.end_cb();
    inner.commit_with_feedback(move |failed, gpu_start, gpu_end| {
        let gpu_ms = if gpu_start > 0.0 && gpu_end >= gpu_start {
            (gpu_end - gpu_start) * 1000.0
        } else {
            0.0
        };
        let wall_ms = submit_t.elapsed().as_secs_f64() * 1000.0;
        if failed || (trace_fails && (gpu_ms > 500.0 || wall_ms > 500.0)) {
            let waits_desc: Vec<String> = emitted_waits
                .iter()
                .map(|(ev, at_commit, raw)| {
                    let ptr = Retained::as_ptr(&ev.0) as *const u8 as usize;
                    format!("z:{ptr:x}({at_commit}->{raw},now={})", ev.0.signaledValue())
                })
                .collect();
            tracing::warn!(
                serial,
                queue = format_args!("{queue_id:x}"),
                passes = 0usize,
                failed,
                gpu_ms = format_args!("{gpu_ms:.1}"),
                wall_ms = format_args!("{wall_ms:.1}"),
                waits = ?waits_desc,
                "metal4: 0-pass command buffer {}",
                if failed { "failed" } else { "slow (>500ms)" }
            );
        }
        landed(serial, queue_id, failed);
        if failed {
            owed_done.recover();
        }
        owed_done
            .completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed_done.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed_done.pay_refund();
        }
        notify_completion();
    });
    inner.signal_event(&order_event, order_seq);
    for (ev, raw) in &signal_pairs {
        inner.signal_event(ev, *raw);
        inner.record_committed_event(ev, *raw);
    }
    inner.signal_completion(mark);
    inner.set_last_order_seq(order_seq);
    inner.set_last_m3_epoch(m3_epoch);
    inner.set_last_queue_stages(crate::mtl4::STAGE_DISPATCH, false);
    inner.note_unaccounted_commit();
    drop(inner);
    crate::mtl4::note_mtl4_commit_count();
    sub_queued_for_queue(queue_id, 1);
}

fn run_mtl4_job(
    mut job: Box<AsyncMtl4Job>,
    single_ctx: &mut EncodeContext,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
) {
    let _pool = SubmitPool::push();
    // Flush any M3 open CBs first so mixed M3->MTL4 transitions never stall.
    if !open_cbs.is_empty() {
        let qids: Vec<usize> = open_cbs.keys().copied().collect();
        for qid in qids {
            if let Some(open) = open_cbs.remove(&qid) {
                commit_open_cb(qid, open, single_ctx);
            }
        }
    }
    let Mtl4JobMeta {
        dev,
        default_depth,
        gates_pso,
        guest_kernels,
        depth_scratch,
        pool_set_ids,
        rt_set,
        rt_ring_idx,
        hazard_untracked,
        trace_fails,
        max_batch_passes,
        batch_enabled,
        render_on,
        gate_dispatches,
        queue_id,
        queue_ordered,
        mtl4_inner,
        order_event,
        serial,
        end_serial,
        prior_order_seq,
        order_seq,
        m3_epoch,
        title_signals_count,
        signal_error,
        has_render,
        mtl4_upscale,
    } = job.meta.take().expect("mtl4 job meta populated");

    let rt_set = rt_set.map(SendObj::into_inner);
    let incoming_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
        if job.incoming_waits.is_empty() {
            Vec::new()
        } else {
            job.incoming_waits
                .drain(..)
                .map(|(e, v)| (e.into_inner(), v))
                .collect()
        };
    let signal_pairs: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
        if job.signal_pairs.is_empty() {
            Vec::new()
        } else {
            job.signal_pairs
                .drain(..)
                .map(|(e, v)| (e.into_inner(), v))
                .collect()
        };
    let guest = if job.guest.is_empty() {
        Vec::new()
    } else {
        std::mem::take(&mut job.guest)
    };
    let guest_kernel_refs = guest_kernels
        .as_ref()
        .map(|[a, b, c]| [&*a.0, &*b.0, &*c.0]);

    WORKER_MTL4_HEAP_SETS.with(|hs_cell| {
        let mut heap_sets = hs_cell.borrow_mut();
        heap_sets.clear();
        heap_sets.extend(job.heap_sets.drain(..).map(SendObj::into_inner));

        WORKER_REBUILD.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut compute_storage = job.bundle.build_compute_storage(&mut scratch);
            let upscale_storage = job.bundle.build_upscale_storage();
            let mut passes = job.bundle.build_passes_with_upscale(
                &compute_storage,
                &upscale_storage,
                &mut scratch,
            );
            let (plans, barrier_needs_alias) = job.bundle.build_plans_mtl4(&compute_storage);

            // Offloaded off `TITLE`: build `MTL4RenderPassDescriptor`s + `store_elide` + clear-folding
            // + TBDR load-elide directly on the dedicated FIFO encode worker thread.
            let prepared_renders_res = if has_render {
                super::build_mtl4_prepared_renders(&dev.0, &passes)
            } else {
                Ok(Vec::new())
            };

            let outcome = match prepared_renders_res {
                Ok(mut prepared_renders) => {
                    let dedup_tables = super::Mtl4DedupTables {
                        buffers: &job.bundle.buffers,
                        textures: &job.bundle.textures,
                        compute_pipelines: &job.bundle.compute_pipelines,
                        render_pipelines: &job.bundle.render_pipelines,
                    };
                    let ctx = super::Mtl4ExecContext {
                        dev: &dev.0,
                        default_depth: default_depth.as_ref().map(|d| &*d.0),
                        gates_pso: gates_pso.as_ref().map(|p| &*p.0),
                        guest_kernels: guest_kernel_refs,
                        depth_scratch: depth_scratch.as_ref().map(|b| &*b.0),
                        pool_set_ids: &pool_set_ids,
                        heap_sets: &heap_sets,
                        rt_set: rt_set.as_ref(),
                        rt_ring_idx,
                        hazard_untracked,
                        trace_fails,
                        max_batch_passes,
                        batch_enabled,
                        render_on,
                        gate_dispatches: &gate_dispatches,
                        interp_inputs: None,
                        interp_capture: false,
                        mtl4_upscale: mtl4_upscale.as_deref(),
                    };
                    let input = super::Mtl4ExecInput {
                        queue_id,
                        queue_ordered,
                        mtl4_arc: &mtl4_inner,
                        order_event: order_event.into_inner(),
                        reserved_serial: Some((serial, end_serial)),
                        reserved_order: Some((prior_order_seq, order_seq)),
                        m3_epoch,
                        incoming_waits,
                        signal_pairs,
                        sync_signals: None,
                        title_signals_count,
                        signal_error,
                        passes: &passes,
                        compute_plans: &plans,
                        barrier_needs_alias: Some(&barrier_needs_alias),
                        dedup_tables: Some(dedup_tables),
                        prepared_renders: &mut prepared_renders,
                        prepared_clears: &mut job.prepared_clears,
                        guest,
                    };
                    super::execute_mtl4_submission(&ctx, input, None)
                }
                Err(()) => super::Mtl4ExecOutcome::Fallback {
                    guest,
                    order_event: order_event.into_inner(),
                    signal_pairs,
                },
            };

            if let super::Mtl4ExecOutcome::Fallback {
                guest: failed_guest,
                order_event: failed_order_event,
                signal_pairs: failed_signals,
            } = outcome
            {
                // Fail-closed worker recovery: CPU-recover owed fills, queue order event, and title
                // signals, then advance `ASYNC_COMMITTED_SERIAL` so nothing can wedge.
                let mut owed_fills = Vec::new();
                for pass in &passes {
                    if let Pass::Blit(ops) = pass {
                        for op in ops {
                            if let BlitOp::Fill { dst, len, value } = op {
                                owed_fills.push((
                                    dst.0.buf.clone(),
                                    dst.1 as usize - dst.0.base as usize,
                                    *len,
                                    *value,
                                ));
                            }
                        }
                    }
                }
                let mut events = Vec::with_capacity(failed_signals.len() + 1);
                if order_seq > 0 {
                    events.push((failed_order_event, order_seq));
                }
                events.extend(failed_signals);
                let owed = Arc::new(Owed::from_fills(events, owed_fills, title_signals_count));
                owed.recover();
                owed.completed
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                    owed.pay_refund();
                }
                drop(failed_guest);
                note_committed_serial(end_serial);
            }

            drop(plans);
            scratch.reclaim_passes(&mut passes);
            scratch.reclaim_compute(&mut compute_storage);
        });

        // Release all retained MTLResidencySet handles on the worker thread before recycling.
        heap_sets.clear();
        trim_vec_cap(&mut heap_sets, CAP_JOB_SMALL_VEC);
    });

    // Explicitly drop remaining worker-side retained handles before returning the cleared job box.
    drop((
        dev,
        default_depth,
        gates_pso,
        guest_kernels,
        depth_scratch,
        pool_set_ids,
        rt_set,
        gate_dispatches,
        mtl4_inner,
        mtl4_upscale,
    ));
    return_recycled_mtl4_job(job);
    sub_queued_for_queue(queue_id, 1);
}

fn run_signal_event_job(
    sig: AsyncSignalEvent,
    single_ctx: &mut EncodeContext,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
) {
    let _pool = SubmitPool::push();
    let AsyncSignalEvent {
        queue_id,
        queue,
        queue_event,
        event,
        val,
        use_queue_fence,
        queue_fence,
        fence_seed,
        wait_seq,
    } = sig;
    if let Some(mut open) = open_cbs.remove(&queue_id) {
        if open.use_queue_fence && open.started && !open.cb_has_encoder {
            if let Some(blit) = open.cb.blitCommandEncoder() {
                blit.waitForFence(&open.fence);
                blit.updateFence(&open.fence);
                blit.endEncoding();
                open.started = true;
                open.last_render_only = false;
                open.cb_has_encoder = true;
            }
        }
        open.cb
            .encodeSignalEvent_value(ProtocolObject::from_ref(&*event.0), val);
        open.extra_signals.push((event.0, val));
        commit_open_cb(queue_id, open, single_ctx);
        return;
    }
    let Some(commit_gate) = RESIDENCY.changes() else {
        raise_at_least(&event.0, val);
        return;
    };
    if use_queue_fence {
        let (started, _prior_render) = {
            let mut map = worker_fence_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *map.entry(queue_id).or_insert(fence_seed)
        };
        // Peek (do not remove) `worker_event_seq`: when `!started`, this side-signal CB does not
        // re-establish `qf`, so the next QFO job must still observe and wait on `pending_event`.
        let pending_event = worker_event_seq()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&queue_id)
            .copied()
            .unwrap_or(0);
        let eff_wait = wait_seq.max(pending_event);
        let need_event_wait = eff_wait > 0 && queue_event.0.signaledValue() < eff_wait;
        if !started && !need_event_wait {
            drop(commit_gate);
            raise_at_least(&event.0, val);
            return;
        }
        let Some(cb) = queue.0.commandBuffer() else {
            drop(commit_gate);
            raise_at_least(&event.0, val);
            return;
        };
        if need_event_wait {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue_event.0), eff_wait);
        }
        if started
            && let Some(qf) = queue_fence
            && let Some(blit) = cb.blitCommandEncoder()
        {
            blit.waitForFence(&qf.0);
            blit.updateFence(&qf.0);
            blit.endEncoding();
            worker_fence_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(queue_id, (true, false));
            if pending_event > 0 {
                worker_event_seq()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&queue_id);
            }
        }
        cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*event.0), val);
        let ev_for_err = event.0.clone();
        let handler = block2::RcBlock::new(
            move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal passes the completed command buffer.
                let done = unsafe { done.as_ref() };
                if crate::encode_parallel::cb_failed(done) {
                    raise_at_least(&ev_for_err, val);
                }
            },
        );
        // SAFETY: Metal retains the completion handler block until execution finishes.
        unsafe { cb.addCompletedHandler(&*handler as *const _ as *mut _) };
        cb.commit();
        drop(commit_gate);
    } else {
        if wait_seq == 0 || queue_event.0.signaledValue() >= wait_seq {
            drop(commit_gate);
            raise_at_least(&event.0, val);
            return;
        }
        let Some(cb) = queue.0.commandBuffer() else {
            drop(commit_gate);
            raise_at_least(&event.0, val);
            return;
        };
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue_event.0), wait_seq);
        cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*event.0), val);
        let ev_for_err = event.0.clone();
        let handler = block2::RcBlock::new(
            move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal passes the completed command buffer.
                let done = unsafe { done.as_ref() };
                if crate::encode_parallel::cb_failed(done) {
                    raise_at_least(&ev_for_err, val);
                }
            },
        );
        // SAFETY: Metal retains the completion handler block until execution finishes.
        unsafe { cb.addCompletedHandler(&*handler as *const _ as *mut _) };
        cb.commit();
        drop(commit_gate);
    }
}

fn handle_async_job(
    job: AsyncJob,
    single_ctx: &mut EncodeContext,
    worker_side_queues: &mut HashMap<usize, SideQueueWorker>,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
    max_passes: usize,
) {
    match job.target {
        CbTarget::PreAllocated {
            chunk_job,
            use_queue_fence,
            queue_fence,
            fence_seed,
            fence_override,
            side,
        } => {
            // Flush ALL open batch CBs across all queues before a PreAllocated job so any
            // cross-queue event it waits on is already committed to Metal.
            let qids: Vec<usize> = open_cbs.keys().copied().collect();
            for qid in qids {
                if let Some(open) = open_cbs.remove(&qid) {
                    commit_open_cb(qid, open, single_ctx);
                }
            }
            run_async_job(
                AsyncJob {
                    shared: job.shared,
                    queue_id: job.queue_id,
                    queue_event: job.queue_event,
                    bundle: job.bundle,
                    end_serial: job.end_serial,
                    has_passes: job.has_passes,
                    target: CbTarget::PreAllocated {
                        chunk_job,
                        use_queue_fence,
                        queue_fence,
                        fence_seed,
                        fence_override,
                        side,
                    },
                },
                single_ctx,
                worker_side_queues,
            );
        }
        CbTarget::WorkerBatch(batch) => {
            run_worker_batch_job(job.shared, job.queue_id, job.queue_event, job.bundle, batch, single_ctx, open_cbs, max_passes);
        }
    }
}

fn run_worker_batch_job(
    owned_shared: OwnedShared,
    queue_id: usize,
    queue_event: SendObj<dyn MTLSharedEvent>,
    bundle: OwnedPassBundle,
    batch: AsyncBatchPayload,
    single_ctx: &mut EncodeContext,
    open_cbs: &mut HashMap<usize, OpenBatchCb>,
    max_passes: usize,
) {
    let _pool = SubmitPool::push();
    let AsyncBatchPayload {
        queue,
        sets,
        guest,
        guest_kernels,
        base_serial,
        end_serial,
        wait_seq,
        signal_seq,
        initial_waits,
        hw_rt_wait,
        final_signals,
        signal_count,
        pass_count,
        use_queue_fence,
        queue_fence,
        fence_seed,
    } = batch;
    let passes_len = pass_count;

    WORKER_REBUILD.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut compute_storage = bundle.build_compute_storage(&mut scratch);
        let mut passes = bundle.build_passes(&compute_storage, &mut scratch);
        let plans = bundle.build_plans(&compute_storage);

        let shared = WorkerShared {
            dev: &owned_shared.dev.0,
            gate_pso: owned_shared.gate_pso.as_ref().map(|p| &*p.0),
            gates_pso: owned_shared.gates_pso.as_ref().map(|p| &*p.0),
            default_depth: &owned_shared.default_depth.0,
            set_on_queue: owned_shared.set_on_queue,
            fence_on_barrier: owned_shared.fence_on_barrier,
            narrow_mode: owned_shared.narrow_mode,
            batch_gates: owned_shared.batch_gates,
            concurrent: owned_shared.concurrent,
            dedup: owned_shared.dedup,
            rt_vrt1: owned_shared.rt_vrt1.as_ref().map(|(h, idx)| (&*h.0, *idx)),
        };

        // Filter out external/HW-RT waits already reached on the GPU so satisfied waits never
        // force unnecessary cross-queue flushes or CB splits.
        let initial_waits: Vec<(SendObj<dyn MTLSharedEvent>, u64)> = initial_waits
            .into_iter()
            .filter(|(ev, val)| ev.0.signaledValue() < *val)
            .collect();
        let hw_rt_wait = hw_rt_wait.filter(|(ev, val)| ev.0.signaledValue() < *val);

        let wait_already_on_open = |open: &OpenBatchCb, ev: &SendObj<dyn MTLSharedEvent>, val: u64| {
            let ptr = Retained::as_ptr(&ev.0) as *const _ as usize;
            open.waited_events
                .iter()
                .any(|&(wptr, wval)| wptr == ptr && wval >= val)
        };
        let wait_self_signaled_on_open =
            |open: &OpenBatchCb, ev: &SendObj<dyn MTLSharedEvent>, val: u64| {
                let ptr = Retained::as_ptr(&ev.0) as *const _ as usize;
                open.signaled_events
                    .iter()
                    .any(|&(sptr, sval)| sptr == ptr && sval >= val)
            };

        // Deadlock prevention: if this job waits on external or HW-RT events not already waited on
        // by our own open CB, commit every OTHER queue's open CB first so any cross-queue signal
        // we wait on is already committed.
        let has_unwaited_external = open_cbs.get(&queue_id).map_or(
            !initial_waits.is_empty() || hw_rt_wait.is_some(),
            |open| {
                hw_rt_wait
                    .as_ref()
                    .is_some_and(|(ev, val)| !wait_already_on_open(open, ev, *val))
                    || initial_waits.iter().any(|(ev, val)| {
                        !wait_already_on_open(open, ev, *val)
                            && !wait_self_signaled_on_open(open, ev, *val)
                    })
            },
        );
        if has_unwaited_external {
            let other_qids: Vec<usize> = open_cbs
                .keys()
                .copied()
                .filter(|&qid| qid != queue_id)
                .collect();
            for qid in other_qids {
                if let Some(open) = open_cbs.remove(&qid) {
                    commit_open_cb(qid, open, single_ctx);
                }
            }
        }
        let allow_same_queue_signal_wait =
            async_cb_coalesce_enabled() || async_cb_same_queue_merge_enabled();
        let need_commit = open_cbs.get(&queue_id).is_some_and(|open| {
            let mut has_external_wait = false;
            let mut has_self_signaled_wait = false;
            if let Some((ev, val)) = &hw_rt_wait
                && !wait_already_on_open(open, ev, *val)
            {
                has_external_wait = true;
            }
            for (ev, val) in &initial_waits {
                if wait_already_on_open(open, ev, *val) {
                    continue;
                }
                if wait_self_signaled_on_open(open, ev, *val) {
                    has_self_signaled_wait = true;
                } else {
                    has_external_wait = true;
                }
            }
            open_batch_must_commit_before_job(
                open.passes_encoded.max(usize::from(open.cb_has_encoder)),
                passes_len,
                max_passes,
                open.last_signal_seq,
                wait_seq,
                open.has_external_signal,
                has_external_wait,
                has_self_signaled_wait,
                allow_same_queue_signal_wait,
                open.use_queue_fence,
                use_queue_fence,
            )
        });
        if need_commit {
            if let Some(open) = open_cbs.remove(&queue_id) {
                commit_open_cb(queue_id, open, single_ctx);
            }
        }

        if !open_cbs.contains_key(&queue_id) {
            let Some(cb) = queue.0.commandBuffer() else {
                drop(plans);
                scratch.reclaim_passes(&mut passes);
                scratch.reclaim_compute(&mut compute_storage);
                return_recycled_bundle(bundle);
                sub_queued_for_queue(queue_id, 1);
                single_ctx.retire_rings(end_serial);
                ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
                return;
            };
            let (fence, started, last_render_only, effective_wait_seq, initial_signal_seq) =
                if use_queue_fence {
                    let Some(qf) = queue_fence.map(SendObj::into_inner) else {
                        drop(plans);
                        scratch.reclaim_passes(&mut passes);
                        scratch.reclaim_compute(&mut compute_storage);
                        return_recycled_bundle(bundle);
                        sub_queued_for_queue(queue_id, 1);
                        single_ctx.retire_rings(end_serial);
                        ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
                        return;
                    };
                    let (st, _prior_render) = {
                        let mut map = worker_fence_state()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        *map.entry(queue_id).or_insert(fence_seed)
                    };
                    let pending_event = worker_event_seq()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&queue_id)
                        .unwrap_or(0);
                    let eff_wait = wait_seq.max(pending_event);
                    let eff_sig = signal_seq.max(eff_wait.saturating_add(1));
                    // Cross-CB boundary starts with `last_render_only = false` (matching PreAllocated).
                    (qf, st, false, eff_wait, eff_sig)
                } else {
                    let Some(fence) = owned_shared.dev.0.newFence() else {
                        drop(plans);
                        scratch.reclaim_passes(&mut passes);
                        scratch.reclaim_compute(&mut compute_storage);
                        return_recycled_bundle(bundle);
                        sub_queued_for_queue(queue_id, 1);
                        single_ctx.retire_rings(end_serial);
                        ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
                        return;
                    };
                    (fence, false, true, wait_seq, 0)
                };
            let mut attached_sets = Vec::with_capacity(sets.len());
            for set in &sets {
                cb.useResidencySet(&set.0);
                attached_sets.push(Retained::as_ptr(&set.0) as *const _ as usize);
            }
            if effective_wait_seq > 0 {
                cb.encodeWaitForEvent_value(
                    ProtocolObject::from_ref(&*queue_event.0),
                    effective_wait_seq,
                );
            }
            open_cbs.insert(
                queue_id,
                OpenBatchCb {
                    cb,
                    fence,
                    queue_event: queue_event.0.clone(),
                    started,
                    last_render_only,
                    last_signal_seq: initial_signal_seq,
                    end_serial,
                    passes_encoded: 0,
                    jobs_merged: 0,
                    attached_sets,
                    flights: Vec::new(),
                    extra_signals: Vec::new(),
                    held: false,
                    has_external_signal: false,
                    signaled_events: Vec::new(),
                    waited_events: Vec::new(),
                    use_queue_fence,
                    cb_has_encoder: false,
                    opened_at: std::time::Instant::now(),
                },
            );
            ASYNC_OPEN_CBS.fetch_add(1, AtomicOrdering::Release);
        } else if let Some(open) = open_cbs.get_mut(&queue_id) {
            for set in &sets {
                let ptr = Retained::as_ptr(&set.0) as *const _ as usize;
                if !open.attached_sets.contains(&ptr) {
                    open.cb.useResidencySet(&set.0);
                    open.attached_sets.push(ptr);
                }
            }
        }

        let open = open_cbs.get_mut(&queue_id).expect("open CB inserted above");
        let record_waited = |waited: &mut Vec<(usize, u64)>, ptr: usize, val: u64| {
            if let Some(existing) = waited.iter_mut().find(|(p, _)| *p == ptr) {
                existing.1 = existing.1.max(val);
            } else {
                waited.push((ptr, val));
            }
        };
        // Encode all unsatisfied external waits and `hw_rt_wait` strictly BEFORE any encoder on
        // `open.cb` (PreAllocated parity). Waits already waited on at the start of `open.cb` or
        // already self-signaled earlier in `open.cb` (ordered by `open.fence`) are elided cleanly.
        for (ev, raw) in &initial_waits {
            let ptr = Retained::as_ptr(&ev.0) as *const _ as usize;
            let already_waited = open
                .waited_events
                .iter()
                .any(|&(wptr, wval)| wptr == ptr && wval >= *raw);
            let self_signaled = open
                .signaled_events
                .iter()
                .any(|&(sptr, sval)| sptr == ptr && sval >= *raw);
            if !already_waited && !self_signaled {
                open.cb
                    .encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev.0), *raw);
                record_waited(&mut open.waited_events, ptr, *raw);
            }
        }
        if let Some((ev, val)) = &hw_rt_wait {
            let ptr = Retained::as_ptr(&ev.0) as *const _ as usize;
            let already_waited = open
                .waited_events
                .iter()
                .any(|&(wptr, wval)| wptr == ptr && wval >= *val);
            if !already_waited {
                open.cb
                    .encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev.0), *val);
                record_waited(&mut open.waited_events, ptr, *val);
            }
        }

        if !guest.is_empty() {
            if let Some(ref kernels) = guest_kernels {
                let krefs = [&*kernels[0].0, &*kernels[1].0, &*kernels[2].0];
                let guest_order = Order::with_persistent_fence(
                    &owned_shared.dev.0,
                    open.fence.clone(),
                    open.started,
                    false,
                );
                if Metal::encode_guest_with_kernels(
                    &open.cb,
                    Some(&guest_order),
                    guest,
                    &krefs,
                )
                .is_ok()
                    && guest_order.updates() > 0
                {
                    open.started = guest_order.is_started();
                    open.last_render_only = false;
                    open.cb_has_encoder = true;
                }
            }
        }

        let had_external_signal = !final_signals.is_empty();
        let new_signaled_events: Vec<(usize, u64)> = final_signals
            .iter()
            .map(|(ev, val)| (Retained::as_ptr(&ev.0) as *const _ as usize, *val))
            .collect();
        single_ctx.reset_counters();
        let range = 0..pass_count;
        let (ended_started, ended_render_only, encoded_any, owed, held) = encode_chunk_into_open_cb(
            &shared,
            single_ctx,
            &open.cb,
            &passes,
            &plans,
            &bundle.ambient_passes,
            &range,
            &open.fence,
            open.started,
            open.last_render_only,
            open.use_queue_fence,
            open.cb_has_encoder,
            final_signals,
            signal_count,
        );
        open.started = ended_started;
        open.last_render_only = ended_render_only;
        if encoded_any {
            open.cb_has_encoder = true;
        }
        if open.use_queue_fence {
            open.last_signal_seq = open.last_signal_seq.max(signal_seq);
        } else {
            open.last_signal_seq = signal_seq;
        }
        open.end_serial = end_serial;
        open.passes_encoded += passes_len;
        open.jobs_merged += 1;
        if had_external_signal {
            open.has_external_signal = true;
            for (ptr, val) in new_signaled_events {
                if let Some(existing) = open.signaled_events.iter_mut().find(|(p, _)| *p == ptr) {
                    existing.1 = existing.1.max(val);
                } else {
                    open.signaled_events.push((ptr, val));
                }
            }
        }
        open.flights.push((base_serial, owed));
        if held {
            open.held = true;
        }

        drop(plans);
        scratch.reclaim_passes(&mut passes);
        scratch.reclaim_compute(&mut compute_storage);
        return_recycled_bundle(bundle);

        let should_commit = open.passes_encoded >= max_passes || open.held;
        if should_commit {
            let open = open_cbs.remove(&queue_id).expect("open CB present");
            commit_open_cb(queue_id, open, single_ctx);
        }
    });
}

fn commit_open_cb(queue_id: usize, open: OpenBatchCb, single_ctx: &mut EncodeContext) {
    let OpenBatchCb {
        cb,
        fence: _,
        queue_event,
        started,
        last_render_only,
        last_signal_seq,
        end_serial,
        passes_encoded: _,
        jobs_merged,
        attached_sets: _,
        flights: job_flights,
        extra_signals,
        held,
        has_external_signal: _,
        signaled_events: _,
        waited_events: _,
        use_queue_fence,
        cb_has_encoder: _,
        opened_at: _,
    } = open;

    let signal_queue_event = if use_queue_fence {
        held && last_signal_seq > 0
    } else {
        last_signal_seq > 0
    };
    if !held && signal_queue_event {
        cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*queue_event), last_signal_seq);
    } else if held && last_signal_seq > 0 {
        if let Some((_, last_owed)) = job_flights.last() {
            last_owed.attach_refund(Vec::new(), vec![(queue_event.clone(), last_signal_seq)]);
        }
    }

    let owed_list: Vec<Arc<Owed>> = job_flights.iter().map(|(_, o)| Arc::clone(o)).collect();
    let serials: Vec<u64> = job_flights.iter().map(|(s, _)| *s).collect();

    let committed = frame_time::enabled().then(|| {
        Arc::new(std::sync::OnceLock::<frame_time::GpuSubmission>::new())
    });
    let completed_commit = committed.clone();
    let queue_event_for_handler = queue_event.clone();
    let extra_signals_for_handler = extra_signals.clone();
    let failed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        // SAFETY: Metal passes the command buffer that completed.
        let done = unsafe { done.as_ref() };
        if let Some(submission) = completed_commit.as_ref().and_then(|t| t.get()) {
            frame_time::completed(
                submission,
                done.GPUStartTime(),
                done.GPUEndTime(),
                done.kernelStartTime(),
                done.kernelEndTime(),
            );
        }
        let failed_cb = crate::encode_parallel::cb_failed(done);
        for &serial in &serials {
            trace_done(serial, done);
            landed(serial, queue_id, failed_cb);
        }
        if failed_cb {
            if let Some(e) = done.error()
                && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20
            {
                eprintln!(
                    "metal: batched command buffer failed: {e:?} ({})",
                    e.localizedDescription()
                );
            }
            for owed in &owed_list {
                owed.recover();
            }
            for (ev, val) in &extra_signals_for_handler {
                raise_at_least(ev, *val);
            }
            if signal_queue_event {
                raise_at_least(&queue_event_for_handler, last_signal_seq);
            }
        } else {
            for owed in &owed_list {
                owed.completed
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                    owed.pay_refund();
                }
            }
        }
        notify_completion();
    });
    // SAFETY: Metal retains the completion handler block until execution finishes.
    unsafe { cb.addCompletedHandler(&*failed as *const _ as *mut _) };

    let Some(commit_gate) = RESIDENCY.changes() else {
        for (_, owed) in &job_flights {
            owed.recover();
        }
        for (ev, val) in &extra_signals {
            raise_at_least(ev, *val);
        }
        if signal_queue_event {
            raise_at_least(&queue_event, last_signal_seq);
        }
        sub_queued_for_queue(queue_id, jobs_merged as u64);
        ASYNC_OPEN_CBS.fetch_sub(1, AtomicOrdering::Release);
        single_ctx.retire_rings(end_serial);
        ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
        return;
    };

    if use_queue_fence {
        if held {
            worker_fence_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(queue_id, (false, false));
            if last_signal_seq > 0 {
                worker_event_seq()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(queue_id, last_signal_seq);
            }
        } else {
            worker_fence_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(queue_id, (started, last_render_only));
        }
    }

    {
        let mut flying = flights();
        for (serial, owed) in job_flights {
            flying.push_back(Flight {
                serial,
                queue: queue_id,
                since: std::time::Instant::now(),
                owed,
            });
        }
        update_min_in_flight(&flying, true);
    }
    sub_queued_for_queue(queue_id, jobs_merged as u64);
    let commit = Timer::counted(Metric::Commit, Metric::Cbs);
    if let (Some(stamp), Some(started_at)) = (&committed, commit.started()) {
        let _ = stamp.set(frame_time::GpuSubmission::begin(started_at));
    }
    super::upload_rounds::wait(super::upload_rounds::started());
    crate::metal::residency_timed("cb_commit", None, || cb.commit());
    drop(commit_gate);
    drop(commit);

    single_ctx.retire_rings(end_serial);
    ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
    ASYNC_OPEN_CBS.fetch_sub(1, AtomicOrdering::Release);

    let n = BATCH_COMMITTED.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    BATCH_JOBS_MERGED.fetch_add(jobs_merged, AtomicOrdering::Relaxed);
    if n % 2000 == 0 {
        tracing::info!(
            committed = n,
            jobs_merged = BATCH_JOBS_MERGED.load(AtomicOrdering::Relaxed),
            "metal: async CB batch commits"
        );
    }
}

fn run_async_job(
    job: AsyncJob,
    single_ctx: &mut EncodeContext,
    worker_side_queues: &mut HashMap<usize, SideQueueWorker>,
) {
    let _pool = SubmitPool::push();
    let AsyncJob {
        shared: owned_shared,
        queue_id,
        queue_event,
        bundle,
        end_serial,
        has_passes: _,
        target,
    } = job;
    let CbTarget::PreAllocated {
        chunk_job,
        use_queue_fence,
        queue_fence,
        fence_seed,
        fence_override,
        side: side_job,
    } = target
    else {
        return;
    };
    WORKER_REBUILD.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut compute_storage = bundle.build_compute_storage(&mut scratch);
        let mut passes = bundle.build_passes(&compute_storage, &mut scratch);
        let plans = bundle.build_plans(&compute_storage);

        let shared = WorkerShared {
            dev: &owned_shared.dev.0,
            gate_pso: owned_shared.gate_pso.as_ref().map(|p| &*p.0),
            gates_pso: owned_shared.gates_pso.as_ref().map(|p| &*p.0),
            default_depth: &owned_shared.default_depth.0,
            set_on_queue: owned_shared.set_on_queue,
            fence_on_barrier: owned_shared.fence_on_barrier,
            narrow_mode: owned_shared.narrow_mode,
            batch_gates: owned_shared.batch_gates,
            concurrent: owned_shared.concurrent,
            dedup: owned_shared.dedup,
            rt_vrt1: owned_shared.rt_vrt1.as_ref().map(|(h, idx)| (&*h.0, *idx)),
        };
        let queue_event = &*queue_event.0;
        let commit_queue = ReorderCommitQueue::<PendingChunkCommit>::new();

        // Lazily open a second Metal queue for this title queue when SIDE_QUEUE_MIN is on.
        let want_side = side_job.is_some();
        let (side_sets, side_pool) = if let Some(sj) = side_job {
            if let std::collections::hash_map::Entry::Vacant(e) = worker_side_queues.entry(queue_id) {
                if let Some(w) =
                    SideQueueWorker::open(&owned_shared.dev.0, sj.min_dispatches, sj.moves.clone())
                {
                    e.insert(w);
                }
            }
            if let Some(w) = worker_side_queues.get_mut(&queue_id) {
                w.min_dispatches = sj.min_dispatches;
            }
            (
                sj.sets.into_iter().map(SendObj::into_inner).collect::<Vec<_>>(),
                sj.pool_set.map(SendObj::into_inner),
            )
        } else {
            (Vec::new(), None)
        };
        let side_encode = if want_side {
            worker_side_queues.get_mut(&queue_id).map(|worker| SideEncode {
                worker,
                sets: &side_sets,
                pool_set: side_pool.as_ref().map(|s| &**s),
            })
        } else {
            None
        };

        single_ctx.reset_counters();
        if use_queue_fence {
            let qf = match queue_fence {
                Some(f) => f,
                None => {
                    // Fail closed: fence flag set without a fence object.
                    let _ = encode_and_commit_chunk(
                        &shared,
                        single_ctx,
                        queue_id,
                        queue_event,
                        &passes,
                        &plans,
                        &bundle.ambient_passes,
                        chunk_job,
                        &commit_queue,
                    );
                    worker_fence_state()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(queue_id, (false, false));
                    drop(plans);
                    scratch.reclaim_passes(&mut passes);
                    scratch.reclaim_compute(&mut compute_storage);
                    return_recycled_bundle(bundle);
                    single_ctx.retire_rings(end_serial);
                    {
                        let flying = flights();
                        update_min_in_flight(&flying, true);
                    }
                    sub_queued_for_queue(queue_id, 1);
                    ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
                    return;
                }
            };
            let (started, prior_render) = if let Some(ovr) = fence_override {
                worker_fence_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(queue_id, ovr);
                ovr
            } else {
                let mut map = worker_fence_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                *map.entry(queue_id).or_insert(fence_seed)
            };
            // Race-free vs a prior refuse-fill event fallback on this queue (FIFO worker).
            let (
                chunk_idx,
                serial,
                cb_obj,
                range,
                wait_seq,
                signal_seq,
                waits,
                signals,
                signal_count,
                pre_fence,
            ) = chunk_job;
            let pending_event = worker_event_seq()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&queue_id)
                .unwrap_or(0);
            let wait_seq = wait_seq.max(pending_event);
            let (refused, _err, ended_started, ended_render_only, used_event) =
                encode_and_commit_chunk_ex(
                    &shared,
                    single_ctx,
                    queue_id,
                    queue_event,
                    &passes,
                    &plans,
                    &bundle.ambient_passes,
                    (
                        chunk_idx,
                        serial,
                        cb_obj,
                        range,
                        wait_seq,
                        signal_seq,
                        waits,
                        signals,
                        signal_count,
                        pre_fence,
                        Some((qf, started, prior_render)),
                        true,
                    ),
                    &commit_queue,
                    side_encode,
                );
            let _ = refused;
            if used_event {
                worker_fence_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(queue_id, (false, false));
                if signal_seq > 0 {
                    worker_event_seq()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(queue_id, signal_seq);
                }
            } else {
                worker_fence_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(queue_id, (ended_started, ended_render_only));
            }
        } else if let Some(side) = side_encode {
            let (a, b, c, d, e, f, g, h, i, pre) = chunk_job;
            let _ = encode_and_commit_chunk_ex(
                &shared,
                single_ctx,
                queue_id,
                queue_event,
                &passes,
                &plans,
                &bundle.ambient_passes,
                (a, b, c, d, e, f, g, h, i, pre, None, false),
                &commit_queue,
                Some(side),
            );
        } else {
            let _ = encode_and_commit_chunk(
                &shared,
                single_ctx,
                queue_id,
                queue_event,
                &passes,
                &plans,
                &bundle.ambient_passes,
                chunk_job,
                &commit_queue,
            );
        }
        drop(plans);
        scratch.reclaim_passes(&mut passes);
        scratch.reclaim_compute(&mut compute_storage);
        return_recycled_bundle(bundle);
        single_ctx.retire_rings(end_serial);

        {
            let flying = flights();
            update_min_in_flight(&flying, true);
        }
        sub_queued_for_queue(queue_id, 1);
        ASYNC_COMMITTED_SERIAL.fetch_max(end_serial, AtomicOrdering::Release);
    });
}

impl Metal {
    /// Hands off Compute/Render/Blit (and 0-pass fence signal/wait!) submissions as 1 CB per
    /// submission to the dedicated off-lock Metal encode worker so encoding + `cb.commit()`
    /// overlap directly with CPU `prep` without inflating CB count or triggering mid-frame drains.
    pub(super) fn try_submit_passes_async(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: &mut Vec<guest::Pending>,
        _per: usize,
        _allow_guest: bool,
    ) -> Option<Result<(), SubmitFailure>> {
        if !enabled()
            || !self.residency_sets
            || !queue.1.get()
            || self.trace_fails
            || self.pass_timing.is_some()
            || self.gate_stats.is_some()
            || indirect_trace().is_some()
            || !work
                .passes
                .iter()
                .all(|p| matches!(p, Pass::Compute(_) | Pass::Render(_) | Pass::Blit(_) | Pass::Ambient(_)))
        {
            return None;
        }
        let has_ambient = work.passes.iter().any(|p| matches!(p, Pass::Ambient(_)));
        let ambient_passes = if has_ambient {
            let mut out = Vec::with_capacity(work.passes.len());
            for p in work.passes {
                match p {
                    Pass::Ambient(ap) => match self.prepare_ambient(ap) {
                        Ok(prep) => out.push(prep),
                        Err(_) => return None,
                    },
                    _ => out.push(None),
                }
            }
            out
        } else {
            Vec::new()
        };
        let has_hw_rt_compute = work.passes.iter().any(|p| match p {
            Pass::Compute(d) => d.iter().any(|x| x.pipeline.3),
            _ => false,
        });
        let has_hw_rt_render = work.passes.iter().any(|p| match p {
            Pass::Render(rp) => rp.draws.iter().any(|x| x.pipeline.uses_hw_rt),
            _ => false,
        });
        let rt_bind = if has_hw_rt_compute || has_hw_rt_render {
            Some(self.hw_rt_vrt1_bind_headers_only()?)
        } else {
            None
        };
        #[cfg(test)]
        if REFUSE_BLITS.with(|r| r.get() != 0) {
            return None;
        }

        let guest = std::mem::take(guest);
        Some(self.submit_passes_async_single(queue, work, guest, rt_bind, ambient_passes))
    }

    fn submit_passes_async_single(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: Vec<guest::Pending>,
        rt_bind: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, [u64; crate::bvh_metal::VRT1_HEADER_COUNT])>,
        ambient_passes: Vec<Option<ambient::PreparedAmbient>>,
    ) -> Result<(), SubmitFailure> {
        let _submitting = SubmittingGuard::enter();
        let has_passes = !work.passes.is_empty();

        // 1. Coordinator: commit dirty heap residency sets.
        let sets = if has_passes {
            self.commit_heaps_and_collect_sets(work.passes)
        } else {
            Vec::new()
        };

        // 2. Coordinator: pre-plan all compute passes.
        let batch_gates = compute_batch_gates();
        let concurrent = concurrent_compute();
        let buffer_barriers = compute_buffer_barriers(concurrent);
        let barriers_enabled = batch_gates || concurrent;
        let narrow_mode = narrow_barriers_mode();
        let mut compute_plans: Vec<Option<compute_hazards::PlannedPass<'_, '_>>> =
            Vec::with_capacity(work.passes.len());
        for pass in work.passes {
            if let Pass::Compute(dispatches) = pass {
                let mut planned = compute_hazards::plan_pass(
                    self,
                    dispatches,
                    buffer_barriers,
                    barriers_enabled,
                );
                if !planned.title_dep_planned && !planned.active.is_empty() && barriers_enabled {
                    compute_dependencies::plan(self, &mut planned.active);
                }
                compute_plans.push(Some(planned));
            } else {
                compute_plans.push(None);
            }
        }

        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        let fence_on_barrier = fence_on_barrier();
        if self.hazard_untracked && !queue.1.get() {
            queue.1.set(true);
        }
        let set_on_queue = queue.1.get();

        // Persistent queue fence (`BAREMETAL_QUEUE_FENCE_ORDER`); guest CBs stay here (enqueue FIFO, no drain).
        let mut use_queue_fence = false;
        let mut queue_fence: Option<SendObj<dyn MTLFence>> = None;
        let mut leave_queue_fence: Option<SendObj<dyn MTLFence>> = None;
        let mut fence_override: Option<(bool, bool)> = None;
        let had_guest = !guest.is_empty();
        let want_fence_order = self.queue_fence_order && set_on_queue && !fence_on_barrier;
        if want_fence_order {
            if let Some(qf) = queue.queue_fence(&self.dev) {
                use_queue_fence = true;
                queue_fence = Some(SendObj(qf));
            } else {
                // Fail closed: no persistent fence — leave via event path.
                drain();
                sync_queue_fence_state(queue);
                if queue.fence_started() {
                    leave_queue_fence = queue.queue_fence(&self.dev).map(SendObj);
                    queue.set_fence_started(false);
                    queue.clear_last_enc_render();
                    clear_worker_fence_state(queue_id);
                }
            }
        } else if self.queue_fence_order
            && (queue.fence_started() || has_worker_fence_state(queue_id))
        {
            // Race-free leave: drain in-flight fence-ordered jobs, sync carry, wait once via pre_fence.
            drain();
            sync_queue_fence_state(queue);
            if queue.fence_started() {
                leave_queue_fence = queue.queue_fence(&self.dev).map(SendObj);
                queue.set_fence_started(false);
                queue.clear_last_enc_render();
                clear_worker_fence_state(queue_id);
            }
        }
        let mut fence_seed = (queue.fence_started(), queue.last_enc_render());

        let want_worker_batch = should_use_worker_batch(
            async_cb_batch_enabled(),
            set_on_queue,
            fence_on_barrier,
            self.queue_fence_order,
            use_queue_fence && queue_fence.is_some(),
            leave_queue_fence.is_some(),
            self.side_min_dispatches,
        );

        let mut initial_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
            Vec::with_capacity(work.waits.len());
        for (f, v) in work.waits {
            if let Some(pair) = f.encode_wait(*v) {
                initial_waits.push(pair);
            }
        }
        let mut pending_event = queue.pending_event_seq();
        let mut base_seq = queue.3.get();

        let mut final_signals: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
            Vec::with_capacity(work.signals.len());
        let mut signal_error: Option<String> = None;
        for (f, v) in work.signals {
            match f.encode_signal(&self.dev, *v) {
                Ok(pairs) => final_signals.extend(pairs),
                Err(e) => {
                    signal_error.get_or_insert_with(|| e.to_string());
                }
            }
        }

        // 4. Capture flat-slab owned passes + plans (or empty bundle for 0-pass fence signal CBs).
        let mut bundle = if has_passes {
            OwnedPassBundle::capture(work.passes, &mut compute_plans)
        } else {
            OwnedPassBundle::empty()
        };
        bundle.ambient_passes = ambient_passes;
        let gate_pso = if has_passes {
            self.gate_pipeline().ok().map(|p| SendObj(p.retain()))
        } else {
            None
        };
        let gates_pso = if has_passes {
            self.gate_kernel(&self.gates, "gates").ok().map(|p| SendObj(p.retain()))
        } else {
            None
        };
        let owned_shared = OwnedShared {
            dev: SendObj(self.dev.clone()),
            gate_pso,
            gates_pso,
            default_depth: SendObj(self.default_depth.clone()),
            set_on_queue,
            fence_on_barrier,
            narrow_mode,
            batch_gates,
            concurrent,
            dedup: encode_dedup(),
            rt_vrt1: rt_bind.as_ref().map(|(h, idx, _)| (SendObj(h.clone()), *idx)),
        };
        let wrap = |v: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>| {
            v.into_iter().map(|(e, val)| (SendObj(e), val)).collect::<Vec<_>>()
        };

        if let Some((_, ring_idx, ref header_vas)) = rt_bind {
            let mut patched_heaps: Vec<*const Heap> = Vec::new();
            for pass in work.passes {
                match pass {
                    Pass::Compute(dispatches) => {
                        for d in *dispatches {
                            if d.pipeline.3
                                && let Some(h) = d.heaps.resource
                            {
                                let key = h as *const Heap;
                                if !patched_heaps.contains(&key) {
                                    patched_heaps.push(key);
                                    self.write_hw_rt_vrt1_heap_slots(h, ring_idx, header_vas);
                                }
                            }
                        }
                    }
                    Pass::Render(rp) => {
                        for d in &rp.draws {
                            if d.pipeline.uses_hw_rt
                                && let Some(h) = d.heaps.resource
                            {
                                let key = h as *const Heap;
                                if !patched_heaps.contains(&key) {
                                    patched_heaps.push(key);
                                    self.write_hw_rt_vrt1_heap_slots(h, ring_idx, header_vas);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let target = if want_worker_batch {
            let guest_kernels = if !guest.is_empty() {
                Some(
                    self.guest_kernels_owned()
                        .map_err(SubmitFailure::uncommitted)?,
                )
            } else {
                None
            };
            let mut batch_sets: Vec<SendObj<dyn MTLResidencySet>> =
                sets.into_iter().map(SendObj).collect();
            let mut hw_rt_wait: Option<(SendObj<dyn MTLSharedEvent>, u64)> = None;
            if rt_bind.is_some() {
                if let Some((ev, val)) = self.hw_rt_sync_event()
                    && val > 0
                    && ev.signaledValue() < val
                {
                    hw_rt_wait = Some((SendObj(ev), val));
                }
                if let Some(rt_set) = self.hw_rt_residency_set() {
                    batch_sets.push(SendObj(rt_set));
                }
            }
            let base_serial = SERIAL.fetch_add(1, AtomicOrdering::AcqRel);
            let end_serial = base_serial + 1;
            let (wait_seq, signal_seq) = if use_queue_fence {
                let wait = if pending_event > 0 {
                    queue.mark_event_drained(pending_event);
                    pending_event
                } else {
                    0
                };
                if has_passes || had_guest {
                    queue.set_fence_started(true);
                }
                (wait, queue.3.get().saturating_add(1))
            } else {
                let prev = queue.3.get();
                let next = queue.next_event_seq();
                (prev, next)
            };
            CbTarget::WorkerBatch(AsyncBatchPayload {
                queue: SendObj(queue.0.clone()),
                sets: batch_sets,
                guest,
                guest_kernels,
                base_serial,
                end_serial,
                wait_seq,
                signal_seq,
                initial_waits: wrap(initial_waits),
                hw_rt_wait,
                final_signals: wrap(final_signals),
                signal_count: work.signals.len(),
                pass_count: work.passes.len(),
                use_queue_fence,
                queue_fence,
                fence_seed,
            })
        } else {
            // PreAllocated: drain open batch CBs first so FIFO enqueue order on queue.0 is preserved.
            if ASYNC_OPEN_CBS.load(AtomicOrdering::Acquire) > 0
                || (async_cb_batch_enabled()
                    && ASYNC_PENDING.load(AtomicOrdering::Acquire) > 0)
            {
                drain();
                sync_queue_fence_state(queue);
                fence_seed = (queue.fence_started(), queue.last_enc_render());
                pending_event = queue.pending_event_seq();
                base_seq = queue.3.get();
            }

            // 3. Coordinator: allocate 1 CB, attach residency sets + HW-RT wait, encode guest, enqueue.
            let cb = self
                .new_command_buffer(queue)
                .map_err(SubmitFailure::uncommitted)?;

            for set in &sets {
                cb.useResidencySet(set);
            }
            let side = if self.side_min_dispatches > 0 {
                Some(AsyncSideJob {
                    sets: sets.iter().map(|s| SendObj(s.clone())).collect(),
                    pool_set: if self.pool_sets {
                        self.pool_set.borrow().as_ref().map(|s| SendObj(s.clone()))
                    } else {
                        None
                    },
                    min_dispatches: self.side_min_dispatches,
                    moves: std::sync::Arc::clone(&self.side_async_moves),
                })
            } else {
                None
            };
            if rt_bind.is_some() {
                self.encode_hw_rt_build_wait(&cb);
            }

            let base_serial = SERIAL.fetch_add(1, AtomicOrdering::AcqRel);
            let end_serial = base_serial + 1;
            let mut pre_fence: Option<SendObj<dyn MTLFence>> = None;
            let mut waits_encoded = false;
            if !guest.is_empty() {
                for (ev, raw) in initial_waits.drain(..) {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), raw);
                }
                if use_queue_fence {
                    if pending_event > 0 {
                        cb.encodeWaitForEvent_value(
                            ProtocolObject::from_ref(&*queue.2),
                            pending_event,
                        );
                        queue.mark_event_drained(pending_event);
                    }
                    let qf = queue_fence
                        .as_ref()
                        .map(|f| f.0.clone())
                        .expect("use_queue_fence sets queue_fence");
                    let guest_order = Order::with_persistent_fence(
                        &self.dev,
                        qf,
                        queue.fence_started(),
                        false,
                    );
                    self.encode_guest(&cb, Some(&guest_order), guest)
                        .map_err(SubmitFailure::uncommitted)?;
                    queue.set_fence_started(true);
                    queue.set_last_enc_render(false);
                    fence_override = Some((true, false));
                    waits_encoded = true;
                } else {
                    if base_seq > 0 {
                        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), base_seq);
                    }
                    let leave_pre = leave_queue_fence.take().map(|f| f.0);
                    let guest_order = set_on_queue.then(|| {
                        Order::new(&self.dev, false)
                            .with_fence_pool(&queue.4)
                            .with_pre_fence(leave_pre)
                    });
                    self.encode_guest(&cb, guest_order.as_ref(), guest)
                        .map_err(SubmitFailure::uncommitted)?;
                    pre_fence = guest_order.and_then(Order::take_guest_fence).map(SendObj);
                    waits_encoded = true;
                }
            } else if let Some(f) = leave_queue_fence.take() {
                pre_fence = Some(f);
            }
            if use_queue_fence && !had_guest && has_passes {
                queue.set_fence_started(true);
            }
            cb.enqueue();

            // Fence-ordered: drain a prior shared-event once via `.9` (never rewind `.3`).
            // signal_seq is only emitted on refuse-fill fallback; bump `.3` then via sync.
            let (wait_seq, signal_seq) = if use_queue_fence {
                let wait = if waits_encoded {
                    0
                } else if pending_event > 0 {
                    queue.mark_event_drained(pending_event);
                    pending_event
                } else {
                    0
                };
                (wait, queue.3.get().saturating_add(1))
            } else {
                let prev = queue.3.get();
                let next = queue.next_event_seq();
                let wait = if waits_encoded { 0 } else { prev };
                (wait, next)
            };

            let chunk_job: ChunkJobSpec = (
                0,
                base_serial,
                SendObj(cb),
                0..work.passes.len(),
                wait_seq,
                signal_seq,
                wrap(initial_waits),
                wrap(final_signals),
                work.signals.len(),
                pre_fence,
            );
            // end_serial for PreAllocated is base_serial + 1 (same as WorkerBatch).
            let _ = end_serial;
            CbTarget::PreAllocated {
                chunk_job,
                use_queue_fence,
                queue_fence,
                fence_seed,
                fence_override,
                side,
            }
        };

        let end_serial = match &target {
            CbTarget::WorkerBatch(b) => b.end_serial,
            CbTarget::PreAllocated { chunk_job, .. } => chunk_job.1 + 1,
        };

        {
            let (lock, _) = idle_sync();
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            *pending += 1;
            ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
        }
        add_queued_for_queue(queue_id, 1);
        let tx = worker_tx();
        let send_res = tx.send(WorkerMsg::Job(AsyncJob {
            shared: owned_shared,
            queue_id,
            queue_event: SendObj(queue.2.clone()),
            bundle,
            end_serial,
            has_passes,
            target,
        }));
        if send_res.is_err() {
            sub_queued_for_queue(queue_id, 1);
            let (lock, cv) = idle_sync();
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            *pending = pending.saturating_sub(1);
            ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
            if *pending == 0 {
                cv.notify_all();
            }
            return Err(SubmitFailure::uncommitted("async encode worker stopped"));
        }
        self.committed.set(self.committed.get() + 1);

        match signal_error {
            Some(error) => Err(SubmitFailure {
                committed: true,
                refused: Vec::new(),
                error,
            }),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ComputeBackend, HeapAccess, Heaps, RootArgs};
    use baremetal_backend::resources::ResourceBackend;
    use objc2::Message;
    use objc2::rc::Retained;
    use objc2_metal::{MTLDevice, MTLLibrary};

    #[test]
    fn owned_plan_preserves_resource_barriers_round_trip_and_recycle() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str("kernel void no_work() {}"),
                None,
            )
            .unwrap();
        let function = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str("no_work"))
            .unwrap();
        let pipe = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            None,
            true,
            false,
            None,
        );
        let (pool0, _) = metal.host_buffer(64).unwrap();
        let (pool1, _) = metal.host_buffer(64).unwrap();
        let r0: Res = ProtocolObject::from_ref(&*pool0.buf).retain();
        let r1: Res = ProtocolObject::from_ref(&*pool1.buf).retain();
        let r0_ptr = Retained::as_ptr(&r0) as *const _ as usize;
        let r1_ptr = Retained::as_ptr(&r1) as *const _ as usize;

        let mk = |barrier_before| Dispatch {
            pipeline: &pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: None,
                sampler: None,
            },
            heap_access: HeapAccess::default(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before,
        };
        let d0 = mk(BarrierBefore::None);
        let d1 = mk(BarrierBefore::Required);
        let d2 = mk(BarrierBefore::None);
        let dispatches = [d0, d1, d2];
        let planned = compute_hazards::PlannedPass {
            active: vec![
                (&dispatches[0], BarrierBefore::None),
                (&dispatches[1], BarrierBefore::Required),
                (&dispatches[2], BarrierBefore::None),
            ],
            buffer_only_synthetic: vec![false, true, false],
            planned_scope: vec![
                compute_hazards::PlannedScope::None,
                compute_hazards::PlannedScope::BuffersScopePlusTexResources,
                compute_hazards::PlannedScope::None,
            ],
            resource_barriers: vec![None, Some(vec![r0.clone(), r1.clone()]), None],
            title_dep_planned: true,
        };
        let passes = [Pass::Compute(&dispatches)];
        let mut plans = [Some(planned)];

        let mut bundle = OwnedPassBundle::capture(&passes, &mut plans);
        assert!(
            plans[0]
                .as_ref()
                .unwrap()
                .resource_barriers[1]
                .as_ref()
                .unwrap()
                .is_empty(),
            "capture must move Res handles out of PlannedPass without retain/release churn"
        );
        assert_eq!(bundle.plan_active_slab.len(), 3);
        assert_eq!(bundle.plan_buf_only_slab, vec![false, true, false]);
        assert_eq!(bundle.plan_scope_slab.len(), 3);
        assert_eq!(bundle.resource_barrier_spans.len(), 3);
        assert_eq!(bundle.resource_barrier_spans[0], (u32::MAX, 0));
        assert_eq!(bundle.resource_barrier_spans[1], (0, 2));
        assert_eq!(bundle.resource_barrier_spans[2], (u32::MAX, 0));
        assert_eq!(bundle.resource_barrier_slab.len(), 2);

        let mut scratch = RebuildScratch::new();
        let compute_storage = bundle.build_compute_storage(&mut scratch);
        let rebuilt = bundle.build_plans(&compute_storage);
        let rebuilt_plan = rebuilt[0].as_ref().expect("compute plan");
        assert_eq!(rebuilt_plan.active.len(), 3);
        assert_eq!(rebuilt_plan.active[1].1, BarrierBefore::Required);
        assert_eq!(rebuilt_plan.buffer_only_synthetic, vec![false, true, false]);
        assert_eq!(
            rebuilt_plan.planned_scope,
            vec![
                compute_hazards::PlannedScope::None,
                compute_hazards::PlannedScope::BuffersScopePlusTexResources,
                compute_hazards::PlannedScope::None,
            ]
        );
        let rb = rebuilt_plan.resource_barriers.as_slice();
        assert!(rb[0].is_none());
        let some = rb[1].as_ref().expect("Some(bufs) preserved");
        assert_eq!(some.len(), 2);
        assert_eq!(
            Retained::as_ptr(&some[0]) as *const _ as usize,
            r0_ptr,
            "first Res handle retained across rebuild"
        );
        assert_eq!(
            Retained::as_ptr(&some[1]) as *const _ as usize,
            r1_ptr,
            "second Res handle retained across rebuild"
        );
        assert!(rb[2].is_none());
        drop(rebuilt);
        drop(compute_storage);

        let active_cap = bundle.plan_active_slab.capacity();
        let buf_only_cap = bundle.plan_buf_only_slab.capacity();
        let scope_cap = bundle.plan_scope_slab.capacity();
        let slab_cap = bundle.resource_barrier_slab.capacity();
        let spans_cap = bundle.resource_barrier_spans.capacity();
        bundle.clear();
        assert!(bundle.plan_active_slab.is_empty());
        assert!(bundle.plan_buf_only_slab.is_empty());
        assert!(bundle.plan_scope_slab.is_empty());
        assert!(bundle.resource_barrier_slab.is_empty());
        assert!(bundle.resource_barrier_spans.is_empty());
        assert!(bundle.plans.is_empty());
        assert!(bundle.plan_active_slab.capacity() >= active_cap);
        assert!(bundle.plan_buf_only_slab.capacity() >= buf_only_cap);
        assert!(bundle.plan_scope_slab.capacity() >= scope_cap);
        assert!(bundle.resource_barrier_slab.capacity() >= slab_cap);
        assert!(bundle.resource_barrier_spans.capacity() >= spans_cap);
        return_recycled_bundle(bundle);
    }

    #[test]
    fn async_encode_worker_clears_and_copies_texture_on_apple9() {
        let Some(m) = Metal::new().ok() else { return };
        let q = m.create_queue().unwrap();
        let f = m.create_fence(0).unwrap();
        let tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let mut out = vec![0u8; 4 * 4 * 4];

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        let clear = Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &tex,
                clear: Some([0.0, 1.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        let res = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[clear],
                signals: &[(&f, 1)],
            },
        );
        // Also exercise 0-pass fence signal path without mid-frame drain.
        let res_sig = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &[(&f, 2)],
            },
        );
        ASYNC_ENCODE_TEST.with(|c| c.set(None));
        res.expect("async submit_passes");
        res_sig.expect("async 0-pass signal");
        assert!(m.wait(&f, 2, 5_000), "async encode fence signaled");
        m.read_texture(&tex, 0, 0, &mut out, 16, 0);
        assert_eq!(&out[..4], &[0, 255, 0, 255], "async clear produced green pixels");
    }

    /// Queue-fence order + encode worker: 4 CBs stay ordered without raising `queue.2`.
    #[test]
    fn async_encode_queue_fence_order_preserves_order() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{GraphicsBackend, Pass, PassSubmission};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 4096;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        if !q.is_ordered() {
            return;
        }
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(3 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 3, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            // SAFETY: GPU idle before submit.
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            // SAFETY: after fence wait.
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        let d1 = [step(0, 1, 2, 1)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d1)], signals: &[] },
        )
        .unwrap();
        let d2 = [step(1, 2, 3, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d2)], signals: &[] },
        )
        .unwrap();
        let d3 = [step(2, 1, 1, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d3)], signals: &[] },
        )
        .unwrap();
        let d4 = [step(1, 2, 1, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d4)], signals: &[(&done, 1)] },
        )
        .unwrap();
        assert!(m.wait(&done, 1, 5000));
        drain();
        sync_queue_fence_state(&q);
        ASYNC_ENCODE_TEST.with(|c| c.set(None));

        assert_eq!(
            q.order_state().1,
            0,
            "fence-ordered async CBs must not raise the queue shared event"
        );
        for j in 0..N {
            let a = j as u32;
            let expect = 3 * (2 * a + 1);
            assert_eq!(get(2, j), expect, "c[{j}]");
            assert_eq!(get(1, j), expect, "b[{j}]");
        }
    }

    /// Empty signal-only CB between two QFO work CBs must relay the fence (wait+update), not drop writes.
    #[test]
    fn async_encode_queue_fence_order_empty_signal_preserves_order() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{GraphicsBackend, Pass, PassSubmission};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 4096;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        if !q.is_ordered() {
            return;
        }
        let mid = m.create_fence(0).unwrap();
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(3 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 3, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            // SAFETY: GPU idle before submit.
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            // SAFETY: after fence wait.
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        // CB1: b = 2a + 1
        let d1 = [step(0, 1, 2, 1)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d1)], signals: &[] },
        )
        .unwrap();
        // CB2: empty signal-only — must wait+update qf, not consume it.
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[], signals: &[(&mid, 1)] },
        )
        .unwrap();
        // CB3: c = 3b (must observe CB1 writes through the relayed fence)
        let d3 = [step(1, 2, 3, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d3)], signals: &[(&done, 1)] },
        )
        .unwrap();
        assert!(m.wait(&mid, 1, 5000), "empty signal CB must raise mid fence");
        assert!(m.wait(&done, 1, 5000), "work after empty signal must complete");
        drain();
        sync_queue_fence_state(&q);
        ASYNC_ENCODE_TEST.with(|c| c.set(None));

        assert_eq!(
            q.order_state().1,
            0,
            "fence-ordered empty signal CB must not raise the queue shared event"
        );
        assert!(q.fence_started(), "empty signal relay must leave the persistent fence started");
        for j in 0..N {
            let a = j as u32;
            let expect = 3 * (2 * a + 1);
            assert_eq!(get(1, j), 2 * a + 1, "b[{j}] from CB1 must not be dropped");
            assert_eq!(get(2, j), expect, "c[{j}] must see CB1 through empty signal CB");
        }
    }

    /// Guest + non-guest CBs under queue-fence order stay ordered without `drain()` / `queue.2` raises.
    #[test]
    fn async_encode_queue_fence_order_guest_and_work_no_drain() {
        use baremetal_backend::guest_descriptor::{
            buffer_dword3, buffer_words, checked_words, GuestEntry, GuestJob, VIEW_TAG,
        };
        use baremetal_shader::emit::HEAP_VIEWS;
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 4096;
        const FIRST: u32 = 8;
        const PAGE: usize = 1 << 16;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        if !q.is_ordered() {
            return;
        }
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(3 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 3, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            // SAFETY: GPU idle before submit.
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            // SAFETY: after fence wait.
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        // Stage one guest translate so CB1 is a `!guest.is_empty()` fence-ordered async submit.
        let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
        let pool_mem = Region::new(PAGE, None).unwrap();
        let pool = m.wrap_title_memory(pool_mem.ptr, PAGE).unwrap();
        m.write_buffer(&heap, (FIRST + 2) as usize, &pool, pool.base, PAGE as u32);
        let (table, table_ptr) = m.host_buffer((4096 + 2) * 4).unwrap();
        // SAFETY: table holds L1 and block 0 entry 0.
        unsafe {
            table_ptr.cast::<u32>().write(0);
            table_ptr.cast::<[u32; 2]>().add(2048).write([FIRST + 2, 0]);
        }
        let words = buffer_words(128, 0, 256, buffer_dword3(true));
        let [check, lo, hi, count, kind] = checked_words([0, 1], words);
        let packed = [VIEW_TAG, 0, 1, check, lo, hi, count, kind];
        let mut slot = [0u8; 32];
        for (bytes, word) in slot.chunks_exact_mut(4).zip(packed) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        let entries = [GuestEntry { index: 0, slot }];
        let (addresses, _) = m.host_buffer(32).unwrap();
        let (strides, _) = m.host_buffer(HEAP_VIEWS as usize * 8).unwrap();
        assert!(m
            .translate_guest(
                &heap,
                &GuestJob {
                    entries: &entries,
                    table: Some(&table),
                    pairs_first: FIRST,
                    addresses: Some(&addresses),
                    strides: Some(&strides),
                    verify: false,
                },
            )
            .is_empty());
        assert!(!m.guest.pending.borrow().is_empty(), "guest pending staged");

        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        // CB1: guest + compute (must not drain).
        let d1 = [step(0, 1, 2, 1)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d1)], signals: &[] },
        )
        .unwrap();
        assert!(m.guest.pending.borrow().is_empty(), "guest consumed without fallback drain");
        // CB2–4: non-guest fence-ordered work continues the chain.
        let d2 = [step(1, 2, 3, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d2)], signals: &[] },
        )
        .unwrap();
        let d3 = [step(2, 1, 1, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d3)], signals: &[] },
        )
        .unwrap();
        let d4 = [step(1, 2, 1, 0)];
        m.submit_passes(
            &q,
            &PassSubmission { waits: &[], passes: &[Pass::Compute(&d4)], signals: &[(&done, 1)] },
        )
        .unwrap();
        assert!(m.wait(&done, 1, 5000));
        drain();
        sync_queue_fence_state(&q);
        ASYNC_ENCODE_TEST.with(|c| c.set(None));

        assert_eq!(
            q.order_state().1,
            0,
            "guest + work fence-ordered async CBs must not raise the queue shared event"
        );
        assert!(q.fence_started(), "persistent fence should have been updated");
        for j in 0..N {
            let a = j as u32;
            let expect = 3 * (2 * a + 1);
            assert_eq!(get(2, j), expect, "c[{j}]");
            assert_eq!(get(1, j), expect, "b[{j}]");
        }
    }

    /// `BAREMETAL_SIDE_QUEUE_MIN` on the async encode worker: a heavy compute pass moves to the
    /// second queue beside the next-in-wave pass; the pass after the next barrier reads its writes.
    #[test]
    fn async_encode_side_queue_overlaps_and_orders_at_next_barrier() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{GraphicsBackend, Pass, PassSubmission};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 4096;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_side_min_dispatches(1);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        if !q.is_ordered() {
            return;
        }
        let done = m.create_fence(0).unwrap();
        let p = m.create_compute_pipeline(AFFINE).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(3 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 3, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            // SAFETY: GPU idle before submit.
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            // SAFETY: after fence wait.
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));

        // b = 2a + 1, moved: the next pass is in its wave.
        let moved = [step(0, 1, 2, 1)];
        // c = 5a, beside it on the first queue; a barrier follows it.
        let beside = [Dispatch {
            barrier_before: BarrierBefore::None,
            ..step(0, 2, 5, 0)
        }];
        // c = 3b, after the barrier — must see the side-queue write.
        let after = [step(1, 2, 3, 0)];

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Compute(&moved),
                    Pass::Compute(&beside),
                    Pass::Compute(&after),
                ],
                signals: &[(&done, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&done, 1, 5000), "side-queue async submit did not complete");
        drain();
        ASYNC_ENCODE_TEST.with(|c| c.set(None));

        for j in 0..N {
            let a = j as u32;
            assert_eq!(get(1, j), 2 * a + 1, "b[{j}]");
            assert_eq!(
                get(2, j),
                3 * (2 * a + 1),
                "c[{j}] must read b after the side queue wrote it"
            );
        }
        assert!(
            m.side_passes() >= 1,
            "at least one compute pass must move to the side queue"
        );
    }

    #[test]
    fn async_cb_coalesce_defaults_hold_cbs_longer() {
        assert_eq!(async_cb_batch_defaults(false), (48, 2500, 1));
        assert_eq!(
            async_cb_batch_defaults(true),
            (160, 8000, 0),
            "COALESCE=1: 160-pass cap, 8ms idle window, no min-inflight flush"
        );
    }

    #[test]
    fn coalesce_keeps_same_queue_signal_wait_in_one_cb() {
        // v374/v375 smoking gun: every submit had final_signals (has_external_signal) and the
        // next often Wait'd that same fence — old rule forced commit → cbs≈submits.
        assert!(
            !open_batch_must_commit_before_job(4, 2, 160, 3, 3, true, false, true, true, false, false),
            "COALESCE: self-signaled same-queue signal then wait must append into the open CB"
        );
        assert!(
            open_batch_must_commit_before_job(4, 2, 160, 3, 3, true, false, true, false, false, false),
            "without COALESCE, external signal+wait still splits CBs"
        );
        assert!(
            open_batch_must_commit_before_job(4, 2, 160, 3, 3, true, true, false, true, false, false),
            "cross-queue / HW-RT wait after an uncommitted signal must ALWAYS commit first"
        );
        // Sequential queue-event timeline coalesces; a seq gap forces commit.
        assert!(!open_batch_must_commit_before_job(0, 1, 160, 1, 1, false, false, false, true, false, false));
        assert!(open_batch_must_commit_before_job(0, 1, 160, 1, 2, false, false, false, true, false, false));
        // Pass cap and explicit flush path: over-cap commits; Flush is separate (drain/wait).
        assert!(open_batch_must_commit_before_job(155, 10, 160, 5, 5, true, false, true, true, false, false));
        assert!(!open_batch_must_commit_before_job(150, 6, 160, 5, 5, true, false, true, true, false, false));
    }

    #[test]
    fn coalesce_simulates_many_signaled_submits_as_one_cb() {
        // Model N consecutive WorkerBatch jobs: each signals a fence and the next waits that same fence.
        let max_passes = 160;
        let mut passes_encoded = 0usize;
        let mut last_signal_seq = 0u64;
        let mut commits = 0u32;
        let submits = 25u32;
        for i in 1..=submits {
            let wait_seq = last_signal_seq;
            let passes_len = 2usize;
            let has_ext = true;
            let has_waits = i > 1;
            if open_batch_must_commit_before_job(
                passes_encoded,
                passes_len,
                max_passes,
                last_signal_seq,
                wait_seq,
                has_ext && passes_encoded > 0,
                false,
                has_waits,
                true,
                false,
                false,
            ) {
                commits += 1;
                passes_encoded = 0;
            }
            passes_encoded += passes_len;
            last_signal_seq = u64::from(i);
        }
        // Final Flush (CPU wait / frame end) commits the open CB.
        commits += 1;
        assert!(
            commits <= 2,
            "25 signal/wait submits under COALESCE must be 1 open CB + Flush, got {commits}"
        );
        // Non-coalesce reproduces the ~23 CB telemetry shape.
        passes_encoded = 0;
        last_signal_seq = 0;
        commits = 0;
        for i in 1..=submits {
            let wait_seq = last_signal_seq;
            let has_waits = i > 1;
            let has_ext = passes_encoded > 0;
            if open_batch_must_commit_before_job(
                passes_encoded,
                2,
                max_passes,
                last_signal_seq,
                wait_seq,
                has_ext,
                false,
                has_waits,
                false,
                false,
                false,
            ) {
                commits += 1;
                passes_encoded = 0;
            }
            passes_encoded += 2;
            last_signal_seq = u64::from(i);
        }
        commits += 1; // Flush
        assert!(
            commits >= 20,
            "without COALESCE, signal+wait should still split nearly every submit ({commits})"
        );
    }

    #[test]
    fn coalesce_160_pass_cap_fits_typical_frame_without_mid_cap_split() {
        // v384: ~211 passes/frame hit the old 96-cap (~3 commits/queue). 160 keeps one open CB
        // across a 150-pass burst; only an over-cap append forces a split.
        let max_passes = 160;
        assert!(!open_batch_must_commit_before_job(
            150, 10, max_passes, 5, 5, true, false, true, true, false, false
        ));
        assert!(open_batch_must_commit_before_job(
            155, 10, max_passes, 5, 5, true, false, true, true, false, false
        ));
        // Simulate 211 passes in ~10-pass submits under COALESCE: at most 2 commits + Flush.
        let mut passes_encoded = 0usize;
        let mut commits = 0u32;
        let mut remaining = 211usize;
        while remaining > 0 {
            let passes_len = remaining.min(10);
            if open_batch_must_commit_before_job(
                passes_encoded,
                passes_len,
                max_passes,
                1,
                1,
                true,
                false,
                passes_encoded > 0,
                true,
                false,
                false,
            ) {
                commits += 1;
                passes_encoded = 0;
            }
            passes_encoded += passes_len;
            remaining -= passes_len;
        }
        commits += 1; // Flush
        assert!(
            commits <= 3,
            "211-pass frame under 160-cap COALESCE must be ≤2 mid commits + Flush, got {commits}"
        );
    }

    #[test]
    fn hw_rt_submits_append_into_worker_batch_without_draining_or_splitting() {
        // HW-RT submits stay inside WorkerBatch instead of draining to PreAllocated.
        assert!(should_use_worker_batch(true, true, false, false, false, false, 0));
        // QUEUE_FENCE_ORDER=1 is allowed when the persistent queue fence is active and not leaving.
        assert!(should_use_worker_batch(true, true, false, true, true, false, 0));
        // Fail-closed exclusions stay intact.
        assert!(!should_use_worker_batch(false, true, false, false, false, false, 0));
        assert!(!should_use_worker_batch(true, false, false, false, false, false, 0));
        assert!(!should_use_worker_batch(true, true, true, false, false, false, 0));
        assert!(!should_use_worker_batch(true, true, false, true, false, false, 0)); // missing qf
        assert!(!should_use_worker_batch(true, true, false, true, true, true, 0)); // leaving qf
        assert!(!should_use_worker_batch(true, true, false, false, false, false, 1));

        // Any unsatisfied external/HW-RT wait after prior work or signals in `open` MUST commit
        // `open` first (so `encodeWaitForEvent` never sits mid-CB behind encoders/ValueWrites),
        // while a fresh empty `open` (`passes_encoded == 0`, `!has_external_signal`) or an
        // already-waited HW-RT event (`has_external_wait == false`) appends without splitting.
        let (max_passes, _, min_inflight) = async_cb_batch_defaults_for(false, false);
        assert_eq!(min_inflight, 1);
        assert!(!open_batch_must_commit_before_job(
            0,
            8,
            max_passes,
            4,
            4,
            false,
            true,
            false,
            false,
            false,
            false,
        ));
        assert!(!open_batch_must_commit_before_job(
            12,
            8,
            max_passes,
            4,
            4,
            false,
            false,
            false,
            false,
            false,
            false,
        ));
        assert!(open_batch_must_commit_before_job(
            12,
            8,
            max_passes,
            4,
            4,
            false,
            true,
            false,
            false,
            false,
            false,
        ));
        assert!(open_batch_must_commit_before_job(
            12,
            8,
            max_passes,
            4,
            4,
            true,
            true,
            false,
            true,
            false,
            false,
        ));
        // Same under QUEUE_FENCE_ORDER=1 (`wait_seq == 0` steady state).
        assert!(!open_batch_must_commit_before_job(
            12,
            8,
            max_passes,
            1,
            0,
            false,
            false,
            false,
            false,
            true,
            true,
        ));
        assert!(open_batch_must_commit_before_job(
            12,
            8,
            max_passes,
            1,
            0,
            false,
            true,
            false,
            false,
            true,
            true,
        ));
        assert!(open_batch_must_commit_before_job(
            12,
            8,
            max_passes,
            1,
            0,
            true,
            true,
            false,
            true,
            true,
            true,
        ));
    }

    #[test]
    fn same_queue_merge_keeps_min_inflight_one_and_merges_without_coalesce_starvation() {
        // Safe SAME_QUEUE_MERGE=1 uses (96, 1500, 1) — never COALESCE=1's (160, 8000, 0).
        assert_eq!(async_cb_batch_defaults_for(false, false), (48, 2500, 1));
        assert_eq!(async_cb_batch_defaults_for(false, true), (96, 1500, 1));
        assert_eq!(async_cb_batch_defaults_for(true, false), (160, 8000, 0));
        assert_eq!(async_cb_batch_defaults_for(true, true), (160, 8000, 0));

        // Under SAME_QUEUE_MERGE=1 (`allow_same_queue_signal_wait = true`), sequential same-queue
        // self-signaled signal→wait submits stay in one CB up to the 96-pass cap, while seq gaps
        // and external cross-queue waits still split.
        let (max_passes, wait_us, min_inflight) = async_cb_batch_defaults_for(false, true);
        assert_eq!((max_passes, wait_us, min_inflight), (96, 1500, 1));
        assert!(!open_batch_must_commit_before_job(
            16, 8, max_passes, 7, 7, true, false, true, true, false, false
        ));
        assert!(open_batch_must_commit_before_job(
            16, 8, max_passes, 7, 8, true, false, true, true, false, false
        ));
        assert!(open_batch_must_commit_before_job(
            90, 8, max_passes, 7, 7, true, false, true, true, false, false
        ));

        // Queue-fence-ordered batch rules: steady-state `wait_seq == 0` merges even with
        // `last_signal_seq > 0`, while mode flips, `wait_seq > 0` drains, cross-queue waits,
        // and pass caps split.
        assert!(!open_batch_must_commit_before_job(
            16, 8, max_passes, 1, 0, true, false, true, true, true, true
        ));
        assert!(open_batch_must_commit_before_job(
            16, 8, max_passes, 1, 0, true, true, false, true, true, true
        ));
        assert!(open_batch_must_commit_before_job(
            16, 8, max_passes, 1, 0, true, false, true, false, true, true
        ));
        assert!(open_batch_must_commit_before_job(
            16, 8, max_passes, 1, 1, false, false, false, true, true, true
        ));
        assert!(open_batch_must_commit_before_job(
            16, 8, max_passes, 1, 0, false, false, false, true, true, false
        ));
        assert!(open_batch_must_commit_before_job(
            16, 8, max_passes, 1, 0, false, false, false, true, false, true
        ));
        assert!(open_batch_must_commit_before_job(
            90, 8, max_passes, 1, 0, false, false, false, true, true, true
        ));

        // Thread-local override round-trip.
        TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(Some(true)));
        assert!(async_cb_same_queue_merge_enabled());
        TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(Some(false)));
        assert!(!async_cb_same_queue_merge_enabled());
        TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(None));
    }

    /// `BAREMETAL_QUEUE_FENCE_ORDER=1` + `BAREMETAL_ASYNC_CB_BATCH=1`:
    /// 1. Consecutive dependent compute submits coalesce in WorkerBatch without raising `queue.2`.
    /// 2. Cross-queue wait commits queue 1's open QFO batch CB before queue 2 waits (zero deadlock).
    /// 3. Empty signal-only submit relays `qf` cleanly (fresh CB and open CB) without dropping work.
    /// 4. `drain()` + `sync_queue_fence_state()` reflects exact `(fence_started, last_enc_render)`.
    #[test]
    fn async_encode_worker_batch_under_queue_fence_order_merges_orders_and_syncs_state() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{ColorTarget, GraphicsBackend, Pass, PassSubmission, RenderPass};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 4096;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q1 = m.create_queue().unwrap();
        let q2 = m.create_queue().unwrap();
        if !q1.is_ordered() || !q2.is_ordered() {
            return;
        }
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mid = m.create_fence(0).unwrap();
        let relay = m.create_fence(0).unwrap();
        let done = m.create_fence(0).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(3 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 3, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            // SAFETY: GPU idle before submit.
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            // SAFETY: after fence wait.
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));

        let merged_before = BATCH_JOBS_MERGED.load(AtomicOrdering::Relaxed);
        let committed_before = BATCH_COMMITTED.load(AtomicOrdering::Relaxed);

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        TEST_ASYNC_CB_BATCH.with(|c| c.set(Some(true)));

        // 1. 4 dependent submits on q1 under QFO + WorkerBatch.
        let d1 = [step(0, 1, 2, 1)]; // b = 2a + 1
        let d2 = [step(1, 2, 3, 0)]; // c = 3b
        let d3 = [step(2, 1, 1, 0)]; // b = c
        let d4 = [step(1, 2, 1, 0)]; // c = b
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d1)], signals: &[] }).unwrap();
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d2)], signals: &[] }).unwrap();
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d3)], signals: &[] }).unwrap();
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d4)], signals: &[(&done, 1)] }).unwrap();
        assert!(m.wait(&done, 1, 5_000), "QFO WorkerBatch compute chain timed out");
        drain();
        sync_queue_fence_state(&q1);

        let merged_delta = BATCH_JOBS_MERGED.load(AtomicOrdering::Relaxed) - merged_before;
        let committed_delta = BATCH_COMMITTED.load(AtomicOrdering::Relaxed) - committed_before;
        assert_eq!(merged_delta, 4, "all 4 QFO submits must route through WorkerBatch");
        assert!(
            committed_delta < merged_delta,
            "QFO WorkerBatch must coalesce consecutive submits (committed={committed_delta}, merged={merged_delta})"
        );
        assert_eq!(q1.order_state().1, 0, "QFO WorkerBatch must not raise queue.2 shared event");
        assert!(q1.fence_started(), "sync_queue_fence_state must report fence_started=true");
        assert!(!q1.last_enc_render(), "compute-ending batch must report last_enc_render=false");
        for j in 0..N {
            let expect = 3 * (2 * j as u32 + 1);
            assert_eq!(get(1, j), expect, "b[{j}]");
            assert_eq!(get(2, j), expect, "c[{j}]");
        }

        // 2. Empty signal-only submit on a fresh QFO WorkerBatch CB (must relay qf via blit)
        //    followed by dependent compute work!
        set(1, &(|_| 0));
        set(2, &(|_| 0));
        let d_pre = [step(0, 1, 2, 1)]; // b = 2a + 1
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d_pre)], signals: &[] }).unwrap();
        drain(); // Commit CB so the next empty signal-only submit opens a fresh CB with started=true!
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[], signals: &[(&relay, 1)] }).unwrap();
        let d_post = [step(1, 2, 4, 0)]; // c = 4b
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d_post)], signals: &[(&done, 2)] }).unwrap();
        assert!(m.wait(&relay, 1, 5_000), "QFO WorkerBatch empty signal relay timed out");
        assert!(m.wait(&done, 2, 5_000), "QFO WorkerBatch work after empty signal timed out");
        drain();
        sync_queue_fence_state(&q1);
        assert_eq!(q1.order_state().1, 0, "empty signal relay must not raise queue.2");
        assert!(q1.fence_started());
        for j in 0..N {
            assert_eq!(get(2, j), 4 * (2 * j as u32 + 1), "c[{j}] after relay");
        }

        // 3. Cross-queue wait: q1 writes b = 2a + 1 and signals `mid` (open QFO batch CB),
        //    q2 waits on `mid` and computes c = 5b (must commit q1's open CB first -> zero deadlock).
        set(1, &(|_| 0));
        set(2, &(|_| 0));
        let d_q1 = [step(0, 1, 2, 1)];
        let d_q2 = [step(1, 2, 5, 0)];
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d_q1)], signals: &[(&mid, 1)] }).unwrap();
        m.submit_passes(&q2, &PassSubmission { waits: &[(&mid, 1)], passes: &[Pass::Compute(&d_q2)], signals: &[(&done, 3)] }).unwrap();
        assert!(m.wait(&done, 3, 5_000), "cross-queue wait on QFO WorkerBatch deadlocked/timed out");
        drain();
        sync_queue_fence_state(&q1);
        sync_queue_fence_state(&q2);
        assert_eq!(q1.order_state().1, 0);
        assert_eq!(q2.order_state().1, 0);
        for j in 0..N {
            assert_eq!(get(2, j), 5 * (2 * j as u32 + 1), "cross-queue c[{j}]");
        }

        // 4. Render-ending QFO WorkerBatch CB carries `last_enc_render = true` through drain + sync.
        let tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let clear = Pass::Render(RenderPass {
            color: vec![ColorTarget { texture: &tex, clear: Some([0.0, 0.0, 1.0, 1.0]) }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[clear], signals: &[(&done, 4)] }).unwrap();
        assert!(m.wait(&done, 4, 5_000), "render-ending QFO WorkerBatch timed out");
        drain();
        sync_queue_fence_state(&q1);
        assert!(q1.fence_started(), "render-ending QFO batch must keep fence_started=true");
        assert!(q1.last_enc_render(), "render-ending QFO batch must sync last_enc_render=true");
        let mut px = vec![0u8; 4 * 4 * 4];
        m.read_texture(&tex, 0, 0, &mut px, 16, 0);
        assert_eq!(&px[..4], &[0, 0, 255, 255]);

        TEST_ASYNC_CB_BATCH.with(|c| c.set(None));
        ASYNC_ENCODE_TEST.with(|c| c.set(None));
    }

    /// Regression test for QFO=1 + WorkerBatch multi-queue soundness:
    /// 1. Prior work (no external signal, e.g. GPU ValueWrite) MUST commit before a subsequent
    ///    external wait on the same queue (never trapping Job 1 behind Job 2's wait).
    /// 2. 3-queue ping-pong (`q1 -> q2 -> q3 -> q1`) with SAME_QUEUE_MERGE=1 completes cleanly
    ///    with exact data parity and zero `queue.2` event raises.
    /// 3. An elided no-op render pass with a signal on a fresh QFO CB still relays `qf` cleanly.
    #[test]
    fn qfo_worker_batch_commits_prior_work_before_external_wait_and_handles_three_queue_chain() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{ColorTarget, GraphicsBackend, Pass, PassSubmission, RenderPass};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 1024;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q1 = m.create_queue().unwrap();
        let q2 = m.create_queue().unwrap();
        let q3 = m.create_queue().unwrap();
        if !q1.is_ordered() || !q2.is_ordered() || !q3.is_ordered() {
            return;
        }
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let gate = m.create_fence(0).unwrap();
        let f12 = m.create_fence(0).unwrap();
        let f23 = m.create_fence(0).unwrap();
        let f31 = m.create_fence(0).unwrap();
        let f_self = m.create_fence(0).unwrap();
        let noop_sig = m.create_fence(0).unwrap();
        let done = m.create_fence(0).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(4 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 4, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        TEST_ASYNC_CB_BATCH.with(|c| c.set(Some(true)));
        TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(Some(true)));

        // 1. Prior work with NO external signal (GPU memory write) followed by an external wait
        //    that the CPU only releases AFTER observing Job 1's memory write (WITHOUT calling
        //    `drain()` first, and while asserting Job 1 committed into its own CB before Job 2!).
        set(0, &(|i| i as u32 + 1));
        set(1, &(|_| 0));
        set(2, &(|_| 0));
        let committed_before_wait = BATCH_COMMITTED.load(AtomicOrdering::Relaxed);
        let d_write = [step(0, 1, 3, 7)]; // slot 1 = 3*(i+1) + 7 (non-zero, no external signal!)
        let d_after_gate = [step(1, 2, 2, 1)]; // slot 2 = 2*slot1 + 1 (waits on gate=1)
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d_write)], signals: &[] }).unwrap();
        m.submit_passes(&q1, &PassSubmission { waits: &[(&gate, 1)], passes: &[Pass::Compute(&d_after_gate)], signals: &[(&done, 1)] }).unwrap();
        // Do NOT call drain() yet: Job 2's external wait must have already committed Job 1's CB!
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while get(1, 0) != 10 {
            assert!(
                std::time::Instant::now() < deadline,
                "Job 1 memory write was trapped behind Job 2's external wait (deadlock!)"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            BATCH_COMMITTED.load(AtomicOrdering::Relaxed) > committed_before_wait,
            "Job 1 must commit before Job 2's external wait"
        );
        m.signal(&gate, 1);
        assert!(m.wait(&done, 1, 5_000), "Job 2 after gate timed out");
        assert_eq!(get(2, 0), 21);
        assert_eq!(get(2, N - 1), 2 * (3 * N as u32 + 7) + 1);

        // 2. 3-queue ping-pong (q1 -> q2 -> q3 -> q1) with same-queue self-signal→self-wait merge.
        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));
        set(3, &(|_| 0));
        let q1_a = [step(0, 1, 2, 1)]; // b = 2a + 1
        let q1_b = [step(1, 1, 1, 3)]; // b = b + 3 = 2a + 4 (self-wait on f_self=1)
        let q2_a = [step(1, 2, 3, 0)]; // c = 3b = 6a + 12 (waits f12=1)
        let q3_a = [step(2, 3, 1, 5)]; // d = c + 5 = 6a + 17 (waits f23=1)
        let q1_c = [step(3, 1, 2, 0)]; // b = 2d = 12a + 34 (waits f31=1)
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[Pass::Compute(&q1_a)], signals: &[(&f_self, 1)] }).unwrap();
        m.submit_passes(&q1, &PassSubmission { waits: &[(&f_self, 1)], passes: &[Pass::Compute(&q1_b)], signals: &[(&f12, 1)] }).unwrap();
        m.submit_passes(&q2, &PassSubmission { waits: &[(&f12, 1)], passes: &[Pass::Compute(&q2_a)], signals: &[(&f23, 1)] }).unwrap();
        m.submit_passes(&q3, &PassSubmission { waits: &[(&f23, 1)], passes: &[Pass::Compute(&q3_a)], signals: &[(&f31, 1)] }).unwrap();
        m.submit_passes(&q1, &PassSubmission { waits: &[(&f31, 1)], passes: &[Pass::Compute(&q1_c)], signals: &[(&done, 2)] }).unwrap();
        assert!(m.wait(&done, 2, 5_000), "3-queue QFO WorkerBatch ping-pong deadlocked/timed out");
        drain();
        sync_queue_fence_state(&q1);
        sync_queue_fence_state(&q2);
        sync_queue_fence_state(&q3);
        assert_eq!(q1.order_state().1, 0);
        assert_eq!(q2.order_state().1, 0);
        assert_eq!(q3.order_state().1, 0);
        for j in 0..N {
            assert_eq!(get(1, j), 12 * j as u32 + 34, "3-queue result[{j}]");
        }

        // 3. Elided no-op render pass (draws=[], clear=None) with a signal on a fresh QFO CB
        //    must still relay `qf` via blit before `encodeSignalEvent`.
        let tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let noop_render = Pass::Render(RenderPass {
            color: vec![ColorTarget { texture: &tex, clear: None }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        m.submit_passes(&q1, &PassSubmission { waits: &[], passes: &[noop_render], signals: &[(&noop_sig, 1)] }).unwrap();
        assert!(m.wait(&noop_sig, 1, 5_000), "elided noop render QFO signal relay timed out");
        drain();
        sync_queue_fence_state(&q1);
        assert!(q1.fence_started(), "elided noop render relay must keep qf started");
        assert!(!q1.last_enc_render(), "blit relay must not claim render-only");

        TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(None));
        TEST_ASYNC_CB_BATCH.with(|c| c.set(None));
        ASYNC_ENCODE_TEST.with(|c| c.set(None));
    }

    /// `BAREMETAL_QUEUE_FENCE_ORDER=1` + `BAREMETAL_ASYNC_CB_BATCH=1` non-draining fast paths:
    /// 1. `queue_commit_progress` tracks monotonic `(committed, completed)` accurately under QFO
    ///    while `queue.order_state().1` stays 0 (preventing unbounded `Title::pump` lowering bursts).
    /// 2. `Queue::signal_event_gpu` stays async/non-draining (piggybacks on an open QFO batch CB
    ///    and also handles fresh CBs) while strictly ordering prior GPU writes ahead of waiters.
    #[test]
    fn qfo_worker_batch_progress_and_signal_event_gpu_stay_async() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::metal::SignalEventOutcome;
        use crate::resources::{GraphicsBackend, Pass, PassSubmission};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 2048;

        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_heap_sets().with_queue_fence_order(true);
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q = m.create_queue().unwrap();
        if !q.is_ordered() {
            return;
        }
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let gate = m.create_fence(0).unwrap();
        let done = m.create_fence(0).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(2 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 2, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        for j in 0..N {
            // SAFETY: GPU idle before submit.
            unsafe {
                at(0).add(j).write_volatile(j as u32);
                at(1).add(j).write_volatile(0);
            }
        }
        let step = |mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(0))
                .address(gpu(1)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        struct ResetFlags;
        impl Drop for ResetFlags {
            fn drop(&mut self) {
                TEST_ASYNC_CB_BATCH.with(|c| c.set(None));
                ASYNC_ENCODE_TEST.with(|c| c.set(None));
            }
        }
        let _reset = ResetFlags;
        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        TEST_ASYNC_CB_BATCH.with(|c| c.set(Some(true)));

        // 1. Gated QFO submissions must report real `(committed, completed)` backlog (> 0 ahead)
        //    rather than `(0, 0)`, while keeping `queue.2` untouched (`order_state().1 == 0`).
        let d_gated = [step(2, 1)];
        let d_next = [step(3, 2)];
        m.submit_passes(&q, &PassSubmission { waits: &[(&gate, 1)], passes: &[Pass::Compute(&d_gated)], signals: &[] }).unwrap();
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &[Pass::Compute(&d_next)], signals: &[(&done, 1)] }).unwrap();
        let (committed, completed) = m.queue_commit_progress(&q).expect("ordered queue progress");
        assert_eq!(committed, 2, "two QFO submissions recorded");
        assert!(
            committed.saturating_sub(completed) >= 1,
            "QFO queue_commit_progress must report in-flight backlog while gated: committed={committed} completed={completed}"
        );
        assert!(q.in_flight_cbs() >= 1, "QFO in_flight_cbs must include queued/in-flight jobs");
        assert_eq!(q.order_state().1, 0, "QFO must not raise queue.2");

        // 2. `signal_event_gpu` stays async/non-draining under QFO+WorkerBatch: even while `q`
        //    is gated on `gate=1`, enqueuing `signal_event_gpu` returns immediately without blocking
        //    on GPU completion, and only signals `ev` AFTER `q`'s prior compute work finishes.
        let ev = m.dev.newSharedEvent().expect("shared event");
        let t0 = std::time::Instant::now();
        let outcome = q.signal_event_gpu(ProtocolObject::from_ref(&*ev), 1);
        assert_eq!(outcome, SignalEventOutcome::Signaled);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "async signal_event_gpu must not stall waiting on gated GPU work"
        );
        assert_eq!(ev.signaledValue(), 0, "event must not fire before gated prior work runs");

        // Release `gate` -> prior work runs -> `ev` signals 1 -> `done` signals 1.
        m.signal(&gate, 1);
        assert!(
            ev.waitUntilSignaledValue_timeoutMS(1, 5_000),
            "async signal_event_gpu on open QFO CB did not signal"
        );
        assert!(m.wait(&done, 1, 5_000), "gated QFO chain did not complete");
        drain();

        // Wait briefly for Metal completion handler to retire flights and verify progress catches up.
        let wait_done = std::time::Instant::now() + Duration::from_secs(5);
        while m.queue_commit_progress(&q) != Some((2, 2)) && std::time::Instant::now() < wait_done {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(m.queue_commit_progress(&q), Some((2, 2)));
        for j in 0..N {
            // SAFETY: GPU completed `done = 1`.
            let got = unsafe { at(1).add(j).read_volatile() };
            assert_eq!(got, 3 * j as u32 + 2, "result[{j}]");
        }

        // 3. `signal_event_gpu` on a fresh CB (no open batch CB on `q`, `fence_started == true`)
        //    must still relay `qf` and signal `ev = 2` cleanly.
        assert_eq!(
            q.signal_event_gpu(ProtocolObject::from_ref(&*ev), 2),
            SignalEventOutcome::Signaled
        );
        assert!(
            ev.waitUntilSignaledValue_timeoutMS(2, 5_000),
            "async signal_event_gpu on fresh QFO CB did not signal"
        );
        drain();
        sync_queue_fence_state(&q);
        assert!(q.fence_started());
        assert_eq!(q.order_state().1, 0);

        // 4. After a refused-fill fallback (`worker_fence_state = (false, false)` + pending
        //    `worker_event_seq`), `signal_event_gpu` must wait on `queue_event` WITHOUT erasing
        //    `worker_event_seq` for the next QFO job.
        let qid = Retained::as_ptr(&q.0) as *const u8 as usize;
        let fallback_seq = q.3.get().saturating_add(1);
        q.2.setSignaledValue(fallback_seq);
        worker_fence_state()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(qid, (false, false));
        worker_event_seq()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(qid, fallback_seq);
        assert_eq!(
            q.signal_event_gpu(ProtocolObject::from_ref(&*ev), 3),
            SignalEventOutcome::Signaled
        );
        assert!(
            ev.waitUntilSignaledValue_timeoutMS(3, 5_000),
            "signal_event_gpu after fallback must still signal"
        );
        drain();
        assert_eq!(
            worker_event_seq()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&qid)
                .copied(),
            Some(fallback_seq),
            "signal_event_gpu with started=false must preserve worker_event_seq for the next QFO job"
        );
        clear_worker_fence_state(qid);
    }

    /// `BAREMETAL_METAL4=1` + `BAREMETAL_QUEUE_FENCE_ORDER=1` + `BAREMETAL_ASYNC_CB_BATCH=1` +
    /// `BAREMETAL_ASYNC_CB_SAME_QUEUE_MERGE=1`:
    /// 1. QFO -> Metal 4 bridge orders unified Compute+Blit strictly after prior QFO WorkerBatch work.
    /// 2. Metal 4 -> QFO re-entry orders subsequent QFO WorkerBatch work strictly after Metal 4.
    /// 3. Cross-queue `q1 (Metal 4) -> q2 (QFO WorkerBatch) -> q1 (Metal 4)` completes with zero
    ///    `pending_fence` hang and exact GPU results.
    /// 4. 40+ back-to-back Metal 4 unified compute+blit submits wrap the 32-slot allocator ring cleanly.
    #[test]
    fn mtl4_with_qfo_worker_batch_and_same_queue_merge_interop_zero_deadlock() {
        use crate::backend::{ComputeBackend, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend, Pass, PassSubmission, RenderPass,
            ResourceBackend as _, TextureDesc,
        };

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 2048;

        let Some(m) = Metal::for_shader_test() else { return };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets().with_queue_fence_order(true);
        if !m.pool_sets {
            return;
        }
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let q1 = m.create_queue().unwrap();
        let q2 = m.create_queue().unwrap();
        if !q1.is_ordered() || !q2.is_ordered() {
            return;
        }
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let mid = m.create_fence(0).unwrap();
        let back = m.create_fence(0).unwrap();
        let done = m.create_fence(0).unwrap();

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).unwrap();

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(4 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 4, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        let set = |i: usize, f: &dyn Fn(usize) -> u32| {
            // SAFETY: GPU idle before submit.
            (0..N).for_each(|j| unsafe { at(i).add(j).write_volatile(f(j)) });
        };
        let get = |i: usize, j: usize| -> u32 {
            // SAFETY: after fence wait.
            unsafe { at(i).add(j).read_volatile() }
        };
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let step = |src: usize, dst: usize, mul: u32, add: u32| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(src))
                .address(gpu(dst)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };

        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                crate::mtl4::set_mtl4_for_test(None);
                TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(None));
                TEST_ASYNC_CB_BATCH.with(|c| c.set(None));
                ASYNC_ENCODE_TEST.with(|c| c.set(None));
                drain();
            }
        }
        let _guard = Guard;

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        TEST_ASYNC_CB_BATCH.with(|c| c.set(Some(true)));
        TEST_ASYNC_CB_SAME_QUEUE_MERGE.with(|c| c.set(Some(true)));
        crate::mtl4::set_mtl4_for_test(Some(true));

        let mtl4_before = crate::mtl4::submissions();

        // 1. Seed `q1` in QFO WorkerBatch with a Render + Compute pass (`fence_started == true`).
        set(0, &(|i| i as u32));
        set(1, &(|_| 0));
        set(2, &(|_| 0));
        set(3, &(|_| 0));
        let d_qfo = [step(0, 1, 2, 1)]; // buf1 = 2*i + 1
        let rp = RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([0.25, 0.5, 0.75, 1.0]),
            }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Render(rp), Pass::Compute(&d_qfo)],
                signals: &[],
            },
        )
        .unwrap();

        // 2. Immediately submit unified [Blit + Compute + Blit] on `q1` -> Metal 4 path must bridge
        //    QFO's `qf` -> `queue.2`, run on `MTL4ComputeCommandEncoder`, and signal `mid=1`!
        let d_m4 = [step(2, 3, 3, 0)]; // buf3 = 3 * buf2
        let copy_1_to_2 = vec![BlitOp::Copy {
            src: (&buf, at(1).cast()),
            dst: (&buf, at(2).cast()),
            len: N * 4,
        }];
        let copy_3_to_1 = vec![BlitOp::Copy {
            src: (&buf, at(3).cast()),
            dst: (&buf, at(1).cast()),
            len: N * 4,
        }];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Blit(copy_1_to_2),
                    Pass::Compute(&d_m4),
                    Pass::Blit(copy_3_to_1),
                ],
                signals: &[(&mid, 1)],
            },
        )
        .unwrap();
        assert!(
            crate::mtl4::submissions() > mtl4_before,
            "unified Compute+Blit submission must route through Metal 4"
        );
        assert!(
            !q1.fence_started(),
            "QFO -> Metal 4 bridge must leave fence_started=false"
        );

        // 3. Cross-queue: `q2` (Render + Compute under QFO WorkerBatch) waits `mid=1` from `q1` (Metal 4),
        //    computes buf2 = buf1 + 7, signals `back=1`.
        let rp2 = RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([0.0, 0.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let d_q2 = [step(1, 2, 1, 7)]; // buf2 = buf1 + 7
        m.submit_passes(
            &q2,
            &PassSubmission {
                waits: &[(&mid, 1)],
                passes: &[Pass::Render(rp2), Pass::Compute(&d_q2)],
                signals: &[(&back, 1)],
            },
        )
        .unwrap();

        // 4. `q1` re-enters Metal 4 waiting `back=1` from `q2`, adds 1 via compute -> buf3, signals `done=1`.
        let d_final = [step(2, 3, 1, 1)]; // buf3 = 3*(2*i + 1) + 7 + 1 = 6*i + 11
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[(&back, 1)],
                passes: &[Pass::Compute(&d_final)],
                signals: &[(&done, 1)],
            },
        )
        .unwrap();

        assert!(
            m.wait(&done, 1, 5_000),
            "QFO <-> Metal 4 cross-queue chain deadlocked or timed out"
        );
        for j in 0..N {
            let expect = 6 * (j as u32) + 11;
            assert_eq!(get(3, j), expect, "mismatch at index {j}");
        }

        // 5. Wrap the 32-slot Metal 4 allocator ring (40 submissions) with unified blit+compute.
        set(0, &(|_| 1));
        set(1, &(|_| 0));
        let d_inc = [step(0, 1, 1, 1)];
        for k in 0..40u64 {
            let sig: &[(&crate::metal::Fence, u64)] = if k == 39 { &[(&done, 2)] } else { &[] };
            let c_back = vec![BlitOp::Copy {
                src: (&buf, at(1).cast()),
                dst: (&buf, at(0).cast()),
                len: N * 4,
            }];
            m.submit_passes(
                &q1,
                &PassSubmission {
                    waits: &[],
                    passes: &[Pass::Compute(&d_inc), Pass::Blit(c_back)],
                    signals: sig,
                },
            )
            .unwrap();
        }
        assert!(
            m.wait(&done, 2, 5_000),
            "40-submission Metal 4 ring wrap timed out"
        );
        assert_eq!(get(0, 0), 41, "expected 1 + 40 = 41 after 40 ring-wrap submissions");
        assert_eq!(get(0, N - 1), 41, "tail element mismatch after 40 ring-wrap submissions");

        // 6. Verify `q1` can seamlessly re-enter Metal 3 QFO WorkerBatch after Metal 4 ring wrap.
        let rp3 = RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([1.0, 1.0, 1.0, 1.0]),
            }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let d_reenter = [step(0, 1, 2, 0)]; // 41 * 2 = 82
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Render(rp3), Pass::Compute(&d_reenter)],
                signals: &[(&done, 3)],
            },
        )
        .unwrap();
        assert!(
            m.wait(&done, 3, 5_000),
            "Metal 4 -> QFO WorkerBatch re-entry deadlocked or timed out"
        );
        assert_eq!(get(1, 0), 82);
        assert_eq!(get(1, N - 1), 82);
    }

    struct Mtl4AsyncTestGuard {
        prev_async: Option<bool>,
    }

    impl Mtl4AsyncTestGuard {
        fn new(render: bool, batch: bool) -> Self {
            let prev_async = set_async_encode_for_test(Some(true));
            crate::mtl4::set_mtl4_for_test(Some(true));
            crate::mtl4::set_mtl4_render_for_test(Some(render));
            crate::mtl4::set_mtl4_batch_for_test(Some(batch));
            Self { prev_async }
        }
    }

    impl Drop for Mtl4AsyncTestGuard {
        fn drop(&mut self) {
            drain();
            crate::gfx::flush_other_mtl4_open_batches_by_id(0);
            crate::mtl4::set_mtl4_batch_for_test(None);
            crate::mtl4::set_mtl4_render_for_test(None);
            crate::mtl4::set_mtl4_for_test(None);
            set_async_encode_for_test(self.prev_async);
        }
    }

    #[test]
    fn mtl4_async_encode_merges_open_batch_and_completes_on_apple9() {
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            TextureDesc,
        };

        let Some(m) = Metal::new().ok() else { return };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let _guard = Mtl4AsyncTestGuard::new(true, true);

        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");
        let (src, src_base) = m.host_buffer(64).expect("src");
        let (mid, mid_base) = m.host_buffer(64).expect("mid");
        let (dst, dst_base) = m.host_buffer(64).expect("dst");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");

        // SAFETY: freshly allocated 64-byte shared host buffers.
        unsafe {
            std::ptr::write_bytes(src_base, 0x5A, 64);
            std::ptr::write_bytes(mid_base, 0, 64);
            std::ptr::write_bytes(dst_base, 0, 64);
        }

        let subs_before = crate::mtl4::submissions();
        let m3_before = q.m3_submit_epoch();

        // Submit 1 (render clear, no signals, no CPU-visible blit): stays open in `OpenBatch`.
        let p1 = [Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([0.0, 0.0, 1.0, 1.0]),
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
                passes: &p1,
                signals: &[],
            },
        )
        .expect("async mtl4 submit 1");

        // Submit 2 (dependent copies + signal): merges into the same `OpenBatch` and flushes on signal.
        let p2 = [
            Pass::Blit(vec![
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
            ]),
        ];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &p2,
                signals: &[(&fence, 1)],
            },
        )
        .expect("async mtl4 submit 2");

        // `Metal::wait` drains async encode + waits for the single merged CB.
        assert!(m.wait(&fence, 1, 5_000), "async MTL4 merged batch did not complete");
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        assert_eq!(
            crate::mtl4::submissions(),
            subs_before + 1,
            "two consecutive async MTL4 submits must merge into 1 committed CB"
        );

        // SAFETY: GPU finished; shared host buffer is readable.
        let out = unsafe { std::slice::from_raw_parts(dst_base, 64) };
        assert!(out.iter().all(|&b| b == 0x5A), "got {:?}", &out[..8]);
        let mut px = vec![0u8; 4 * 4 * 4];
        m.read_texture(&rt, 0, 0, &mut px, 16, 0);
        assert_eq!(&px[..4], &[0, 0, 255, 255], "async MTL4 render clear must produce blue");
    }

    #[test]
    fn mtl4_async_encode_cross_queue_wait_and_m3_fallback_order() {
        use crate::resources::{
            BlitOp, ColorTarget, Format, GraphicsBackend as _, Pass, PassSubmission, RenderPass,
            TextureDesc,
        };

        let Some(m) = Metal::new().ok() else { return };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let _guard = Mtl4AsyncTestGuard::new(true, true);

        let q1 = m.create_queue().expect("q1");
        let q2 = m.create_queue().expect("q2");
        let f1 = m.create_fence(0).expect("f1");
        let f2 = m.create_fence(0).expect("f2");
        let f3 = m.create_fence(0).expect("f3");

        let (a, a_base) = m.host_buffer(64).expect("a");
        let (b, b_base) = m.host_buffer(64).expect("b");
        let (c, c_base) = m.host_buffer(64).expect("c");
        let (d, d_base) = m.host_buffer(64).expect("d");
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");

        // SAFETY: freshly allocated 64-byte shared host buffers.
        unsafe {
            std::ptr::write_bytes(a_base, 0xCC, 64);
            std::ptr::write_bytes(b_base, 0, 64);
            std::ptr::write_bytes(c_base, 0, 64);
            std::ptr::write_bytes(d_base, 0, 64);
        }

        // 1. Cross-queue wait: q1 async MTL4 (open batch) -> q2 async MTL4 waits f1=1 -> zero deadlock.
        let p_q1 = [Pass::Blit(vec![BlitOp::Copy {
            src: (&a, a_base),
            dst: (&b, b_base),
            len: 64,
        }])];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &p_q1,
                signals: &[(&f1, 1)],
            },
        )
        .expect("q1 async mtl4");

        let p_q2 = [Pass::Blit(vec![BlitOp::Copy {
            src: (&b, b_base),
            dst: (&c, c_base),
            len: 64,
        }])];
        m.submit_passes(
            &q2,
            &PassSubmission {
                waits: &[(&f1, 1)],
                passes: &p_q2,
                signals: &[(&f2, 1)],
            },
        )
        .expect("q2 async mtl4");

        assert!(m.wait(&f2, 1, 5_000), "cross-queue async MTL4 wait timed out");
        // SAFETY: GPU completed f2=1.
        let out_c = unsafe { std::slice::from_raw_parts(c_base, 64) };
        assert!(out_c.iter().all(|&x| x == 0xCC), "cross-queue copy mismatch: {:?}", &out_c[..8]);

        // 2. Async MTL4 -> M3 fallback ordering -> async MTL4 re-entry on q1.
        // SAFETY: GPU idle on q1 after wait above.
        unsafe {
            std::ptr::write_bytes(a_base, 0x33, 64);
            std::ptr::write_bytes(b_base, 0, 64);
            std::ptr::write_bytes(c_base, 0, 64);
            std::ptr::write_bytes(d_base, 0, 64);
        }
        let m3_before = q1.m3_submit_epoch();
        let p_m4 = [Pass::Blit(vec![BlitOp::Copy {
            src: (&a, a_base),
            dst: (&b, b_base),
            len: 64,
        }])];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &p_m4,
                signals: &[],
            },
        )
        .expect("q1 async mtl4 before fallback");

        // Force M3 fallback via render pass with MTL4 render disabled: must drain + flush q1 first!
        crate::mtl4::set_mtl4_render_for_test(Some(false));
        let p_m3 = [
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
            Pass::Blit(vec![BlitOp::Copy {
                src: (&b, b_base),
                dst: (&c, c_base),
                len: 64,
            }]),
        ];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &p_m3,
                signals: &[],
            },
        )
        .expect("q1 M3 fallback");
        assert!(
            q1.m3_submit_epoch() > m3_before,
            "M3 fallback must bump m3_submit_epoch"
        );

        // Re-enter async MTL4 on q1: must wait for M3 work before copying c -> d.
        crate::mtl4::set_mtl4_render_for_test(Some(true));
        let p_reenter = [Pass::Blit(vec![BlitOp::Copy {
            src: (&c, c_base),
            dst: (&d, d_base),
            len: 64,
        }])];
        m.submit_passes(
            &q1,
            &PassSubmission {
                waits: &[],
                passes: &p_reenter,
                signals: &[(&f3, 1)],
            },
        )
        .expect("q1 async mtl4 re-entry");

        assert!(m.wait(&f3, 1, 5_000), "async MTL4 -> M3 -> async MTL4 chain timed out");
        // SAFETY: GPU completed f3=1.
        let out_d = unsafe { std::slice::from_raw_parts(d_base, 64) };
        assert!(out_d.iter().all(|&x| x == 0x33), "ordering mismatch across M3 fallback: {:?}", &out_d[..8]);
    }

    #[test]
    fn mtl4_async_encode_preserves_writes_uav_and_clear_color_rects_round_trip() {
        use crate::backend::HeapRange;
        use crate::resources::{
            ClearRect, ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend as _, Pass,
            PassSubmission, RenderPass, TextureDesc, Topology,
        };
        use objc2_foundation::NSString;
        use objc2_metal::{MTLPixelFormat, MTLRenderPipelineDescriptor};

        let Some(m) = Metal::new().ok() else { return };
        let m = m.with_heap_sets();

        let library = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 v(uint i [[vertex_id]]) {
                        return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    }
                    fragment float4 f() { return float4(0.0, 1.0, 0.0, 1.0); }
                "#,
                ),
                None,
            )
            .expect("msl");
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&library.newFunctionWithName(&NSString::from_str("v")).unwrap()));
        desc.setFragmentFunction(Some(&library.newFunctionWithName(&NSString::from_str("f")).unwrap()));
        // SAFETY: color attachment 0 always exists on a fresh descriptor.
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let rp_pipe = RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .expect("pso"),
        );

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        rt_desc.render_target = true;
        let tex = m.create_texture(&rt_desc).expect("tex");
        assert_ne!(tex.root_ptr, 0, "real texture must carry non-zero root_ptr");

        let mk_draw = |heap_access| Draw {
            pipeline: &rp_pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps {
                resource: None,
                sampler: None,
            },
            heap_access,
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
        };
        let uav_range = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: true,
            pool_pairs: false,
        }];
        let clean_access = HeapAccess {
            all_stages: 0,
            all_writes: false,
            ranges: &[],
            ranges_complete: true,
            ..HeapAccess::default()
        };
        let uav_access = HeapAccess {
            all_stages: 0,
            all_writes: false,
            ranges: &uav_range,
            ranges_complete: true,
            ..HeapAccess::default()
        };
        let incomplete_access = HeapAccess::default();
        let rects = [ClearRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }];

        let passes = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &tex,
                    clear: None,
                }],
                depth: None,
                draws: vec![mk_draw(clean_access)],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &tex,
                    clear: None,
                }],
                depth: None,
                draws: vec![mk_draw(uav_access)],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &tex,
                    clear: None,
                }],
                depth: None,
                draws: vec![mk_draw(incomplete_access)],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::ClearColorRects {
                target: &tex,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: &rects,
            },
        ];
        let mut plans = [None, None, None, None];
        let bundle = OwnedPassBundle::capture(&passes, &mut plans);
        let mut scratch = RebuildScratch::new();
        let compute_storage = bundle.build_compute_storage(&mut scratch);
        let rebuilt = bundle.build_passes(&compute_storage, &mut scratch);

        match &rebuilt[0] {
            Pass::Render(rp) => {
                assert!(
                    !parallel_submit::render_pass_writes_uav(rp),
                    "clean UAV-free draw must preserve writes_uav=false across OwnedPassBundle"
                );
                assert!(
                    super::render_allows_rr_frag_wait(rp),
                    "clean UAV-free draw must preserve Fragment->Fragment TBDR overlap"
                );
            }
            _ => panic!("expected Pass::Render at 0"),
        }
        match &rebuilt[1] {
            Pass::Render(rp) => {
                assert!(
                    parallel_submit::render_pass_writes_uav(rp),
                    "UAV-writing draw must preserve writes_uav=true across OwnedPassBundle"
                );
                assert!(
                    !super::render_allows_rr_frag_wait(rp),
                    "UAV-writing draw must block Fragment->Fragment shortcut"
                );
            }
            _ => panic!("expected Pass::Render at 1"),
        }
        match &rebuilt[2] {
            Pass::Render(rp) => {
                assert!(
                    parallel_submit::render_pass_writes_uav(rp),
                    "incomplete HeapAccess must fail closed with writes_uav=true"
                );
                assert!(
                    !super::render_allows_rr_frag_wait(rp),
                    "incomplete HeapAccess must block Fragment->Fragment shortcut"
                );
            }
            _ => panic!("expected Pass::Render at 2"),
        }
        match &rebuilt[3] {
            Pass::ClearColorRects { target, .. } => {
                assert_eq!(
                    Retained::as_ptr(&target.tex),
                    Retained::as_ptr(&tex.tex),
                    "ClearColorRects must preserve target texture across OwnedPassBundle"
                );
                assert_eq!(
                    target.root_ptr, tex.root_ptr,
                    "Texture::shallow_snapshot must preserve root_ptr for O(1) extra_ids dedup"
                );
            }
            _ => panic!("expected Pass::ClearColorRects at 3"),
        }
        drop(rebuilt);
        drop(compute_storage);
        return_recycled_bundle(bundle);

        // Live GPU execution of ClearColorRects through async MTL4 when available.
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let _guard = Mtl4AsyncTestGuard::new(true, true);
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("done");
        let clear_bg = Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &tex,
                clear: Some([0.0, 0.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        let clear_rect = Pass::ClearColorRects {
            target: &tex,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: &rects,
        };
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[clear_bg, clear_rect],
                signals: &[(&done, 1)],
            },
        )
        .expect("async mtl4 ClearColorRects");
        assert!(m.wait(&done, 1, 5_000), "async mtl4 ClearColorRects timed out");
        let mut out = vec![0u8; 8 * 8 * 4];
        m.read_texture(&tex, 0, 0, &mut out, 8 * 4, 0);
        assert_eq!(&out[0..4], &[255, 0, 0, 255], "top-left rect pixel must be red");
        let far = (5 * 8 + 5) * 4;
        assert_eq!(
            &out[far..far + 4],
            &[0, 0, 0, 255],
            "pixel outside ClearColorRects must stay black"
        );
    }

    #[test]
    fn mtl4_async_encode_signal_event_gpu_ordering() {
        use crate::metal::SignalEventOutcome;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let Some(m) = Metal::new().ok() else { return };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let _guard = Mtl4AsyncTestGuard::new(true, true);

        let q = m.create_queue().expect("queue");
        let gate = m.create_fence(0).expect("gate");
        let done = m.create_fence(0).expect("done");
        let ev = m.dev.newSharedEvent().expect("shared event");
        let (src, src_base) = m.host_buffer(64).expect("src");
        let (dst, dst_base) = m.host_buffer(64).expect("dst");

        // SAFETY: freshly allocated 64-byte shared host buffers.
        unsafe {
            std::ptr::write_bytes(src_base, 0x7E, 64);
            std::ptr::write_bytes(dst_base, 0, 64);
        }

        let m3_before = q.m3_submit_epoch();
        let copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&src, src_base),
            dst: (&dst, dst_base),
            len: 64,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &copy,
                signals: &[(&done, 1)],
            },
        )
        .expect("gated async mtl4 submit");

        // Non-blocking async MTL4 `signal_event_gpu`: must return immediately and stay ordered
        // strictly behind the gated copy on MTL4 (zero M3 fallback).
        let t0 = std::time::Instant::now();
        let outcome = q.signal_event_gpu(ProtocolObject::from_ref(&*ev), 1);
        assert_eq!(outcome, SignalEventOutcome::Signaled);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "async MTL4 signal_event_gpu must not stall TITLE waiting on gated work"
        );
        assert_eq!(
            ev.signaledValue(),
            0,
            "event must not fire before gated prior MTL4 work executes"
        );

        m.signal(&gate, 1);
        assert!(
            ev.waitUntilSignaledValue_timeoutMS(1, 5_000),
            "async MTL4 signal_event_gpu did not raise event after gate opened"
        );
        assert!(m.wait(&done, 1, 5_000), "gated async MTL4 copy did not complete");
        drain();
        assert_eq!(q.m3_submit_epoch(), m3_before, "signal_event_gpu must stay on MTL4");

        // SAFETY: GPU completed done=1.
        let out = unsafe { std::slice::from_raw_parts(dst_base, 64) };
        assert!(out.iter().all(|&b| b == 0x7E), "got {:?}", &out[..8]);

        // Once all prior MTL4 work has landed, `signal_event_gpu` reports AlreadyIdle.
        assert_eq!(
            q.signal_event_gpu(ProtocolObject::from_ref(&*ev), 2),
            SignalEventOutcome::AlreadyIdle
        );
    }

    #[test]
    fn mtl4_async_encode_offloads_render_pass_desc_and_coalesces_zero_pass_signals() {
        use crate::resources::{
            BlitOp, ColorTarget, DepthTarget, Format, GraphicsBackend as _, Pass, PassSubmission,
            RenderPass, TextureDesc,
        };

        let Some(m) = Metal::new().ok() else { return };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let _guard = Mtl4AsyncTestGuard::new(true, true);

        let q = m.create_queue().expect("queue");
        let fence = m.create_fence(0).expect("fence");
        let (src, src_base) = m.host_buffer(64).expect("src");
        let (dst, dst_base) = m.host_buffer(64).expect("dst");
        // SAFETY: fresh 64-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(src_base, 0x42, 64);
            std::ptr::write_bytes(dst_base, 0x00, 64);
        }

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rt_desc.render_target = true;
        let rt = m.create_texture(&rt_desc).expect("rt");

        let subs_before = crate::mtl4::submissions();
        let m3_before = q.m3_submit_epoch();

        // 1. Multiple consecutive async MTL4 render submits + standalone 0-pass `Signal`s + Copy:
        //    `prepare_mtl4_render_pass_desc` runs on `metal-async-encode`, and all submits coalesce
        //    into 1 single CB without draining on 0-pass `Signal`.
        let p_red = [Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &rt,
                clear: Some([1.0, 0.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        })];
        let p_green = [Pass::Render(RenderPass {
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
        let p_copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&src, src_base),
            dst: (&dst, dst_base),
            len: 64,
        }])];

        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &p_red,
                signals: &[(&fence, 1)],
            },
        )
        .expect("async render 1");
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &[(&fence, 2)],
            },
        )
        .expect("async 0-pass signal 2");
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&fence, 2)],
                passes: &p_green,
                signals: &[(&fence, 3)],
            },
        )
        .expect("async render 2");
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[(&fence, 3)],
                passes: &p_copy,
                signals: &[(&fence, 4)],
            },
        )
        .expect("async copy 4");

        // CPU polling `completed(&fence)` auto-flushes the stale async OpenBatch cleanly.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        while m.completed(&fence) < 4 {
            assert!(
                std::time::Instant::now() < deadline,
                "async MTL4 completed(&fence) poller stalled"
            );
            std::thread::yield_now();
        }
        assert_eq!(q.m3_submit_epoch(), m3_before, "zero Metal 3 fallbacks expected");
        assert_eq!(
            crate::mtl4::submissions(),
            subs_before + 1,
            "4 async MTL4 submits including 0-pass Signal must coalesce into 1 CB"
        );

        let mut px = vec![0u8; 4 * 4 * 4];
        m.read_texture(&rt, 0, 0, &mut px, 16, 0);
        assert_eq!(&px[..4], &[0, 255, 0, 255], "second async render clear must produce green");
        // SAFETY: GPU finished; shared buffer readable.
        let out = unsafe { std::slice::from_raw_parts(dst_base, 64) };
        assert!(out.iter().all(|&b| b == 0x42), "copy mismatch: {:?}", &out[..8]);

        // 2. Pure-Rust TITLE-side attachment validation MUST fail-closed cleanly on mismatched
        //    layered slice counts (color=1 layer, depth=2 layers) before async MTL4 handoff.
        let mut arr_depth_desc = TextureDesc::d2(Format::D32Float, 4, 4);
        arr_depth_desc.dim = crate::resources::TexDim::D2Array;
        arr_depth_desc.depth_or_layers = 2;
        arr_depth_desc.render_target = true;
        if let Ok(mut arr_depth) = m.create_texture(&arr_depth_desc) {
            arr_depth.target_layers = 2;
            let bad_rp = RenderPass {
                color: vec![ColorTarget {
                    texture: &rt,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: Some(DepthTarget {
                    texture: &arr_depth,
                    clear: Some(1.0),
                    clear_stencil: None,
                }),
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            };
            assert!(
                super::validate_mtl4_render_pass_attachments(&bad_rp).is_err(),
                "validate_mtl4_render_pass_attachments must reject mismatched layer counts"
            );
            let fb_before = crate::mtl4::fallbacks();
            let bad = [Pass::Render(bad_rp)];
            let _ = m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &bad,
                    signals: &[],
                },
            );
            assert!(
                crate::mtl4::fallbacks() > fb_before && q.m3_submit_epoch() > m3_before,
                "mismatched layered slice counts must fail-closed to Metal 3 before async MTL4 handoff"
            );
        }
    }

    #[test]
    fn mtl4_async_enabled_defaults_off_while_test_override_works() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ASYNC_ENCODE_TEST.with(|c| c.set(None));
            }
        }
        let _reset = Reset;

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(false)));
        assert!(!mtl4_async_enabled(), "disabled async encode must keep mtl4_async_enabled=false");

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        assert!(mtl4_async_enabled(), "ASYNC_ENCODE_TEST=Some(true) must keep unit tests working");

        ASYNC_ENCODE_TEST.with(|c| c.set(None));
        if std::env::var("BAREMETAL_METAL4_ASYNC").ok().as_deref() != Some("1") {
            assert!(
                !mtl4_async_enabled(),
                "mtl4_async_enabled must default to OFF unless BAREMETAL_METAL4_ASYNC=1"
            );
        }
    }

    #[test]
    fn mtl4_async_standalone_zero_pass_wait_and_already_signaled_wait_coalesce_into_single_cb() {
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let Some(m) = Metal::new().ok() else { return };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let _guard = Mtl4AsyncTestGuard::new(true, true);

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

        // Producer gated behind `ext_gate = 1`, signaling `f_prod = 1`.
        m.submit_passes(
            &q_prod,
            &PassSubmission {
                waits: &[(&ext_gate, 1)],
                passes: &[Pass::Blit(vec![BlitOp::Fill {
                    dst: (&a, a_base),
                    len: 64,
                    value: 0x5C,
                }])],
                signals: &[(&f_prod, 1)],
            },
        )
        .expect("prod");
        drain();
        assert!(crate::mtl4::flush_mtl4_open_batches_now() >= 1);

        let subs_before = crate::mtl4::submissions();
        // Standalone async 0-pass Wait + following Copy + trailing 0-pass Signal on `q_cons`
        // must all coalesce into ONE single CB!
        m.submit_passes(
            &q_cons,
            &PassSubmission {
                waits: &[(&f_prod, 1)],
                passes: &[],
                signals: &[],
            },
        )
        .expect("async 0-pass wait");
        m.submit_passes(
            &q_cons,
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
        .expect("async copy");
        m.submit_passes(
            &q_cons,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &[(&f_done, 1)],
            },
        )
        .expect("async 0-pass signal");
        drain();
        assert_eq!(
            crate::mtl4::submissions(),
            subs_before,
            "async 0-pass Wait + Copy + 0-pass Signal must remain coalesced in one OpenBatch"
        );
        assert!(crate::mtl4::flush_mtl4_open_batches_now() >= 1);
        assert_eq!(
            crate::mtl4::submissions(),
            subs_before + 1,
            "all 3 async submits must commit as 1 single CB"
        );

        m.signal(&ext_gate, 1);
        assert!(m.wait(&f_done, 1, 5_000));
        // SAFETY: GPU finished f_done=1.
        let out_b = unsafe { std::slice::from_raw_parts(b_base, 64) };
        assert!(out_b.iter().all(|&x| x == 0x5C), "b mismatch: {:?}", &out_b[..8]);
    }

    /// Real Apple Silicon GPU proof for Task 1:
    /// Async Metal 4 offloads BOTH `Pass::Render` and `Pass::ClearColorRects` `MTL4RenderPassDescriptor`
    /// construction onto the worker (plus `capture_mtl4` + `Mtl4DedupTables` + `build_plans_mtl4`),
    /// producing byte-for-byte identical rendered output to sync Metal 4 with 0 Metal 3 fallbacks.
    #[test]
    fn mtl4_async_render_and_clear_rects_match_sync_pixel_exact() {
        let Some(m) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let run_mode = |is_async: bool, fence_val: u64| -> Vec<u8> {
            let prev_async = set_async_encode_for_test(Some(is_async));
            crate::mtl4::set_mtl4_for_test(Some(true));
            crate::mtl4::set_mtl4_render_for_test(Some(true));
            crate::mtl4::set_mtl4_batch_for_test(Some(true));

            const W: usize = 32;
            const H: usize = 32;
            let rt = m
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, W, H))
                .expect("rt");
            let len = W * H * 4;
            let (rb, rb_base) = m.host_buffer(len).expect("rb");
            // SAFETY: fresh shared readback buffer.
            unsafe {
                std::ptr::write_bytes(rb_base, 0, len);
            }

            let fb_before = crate::mtl4::fallbacks();
            let m3_before = q.m3_submit_epoch();
            let rects = [
                baremetal_backend::resources::ClearRect {
                    left: 4,
                    top: 6,
                    right: 20,
                    bottom: 24,
                },
                baremetal_backend::resources::ClearRect {
                    left: 16,
                    top: 2,
                    right: 30,
                    bottom: 12,
                },
            ];
            let passes = [
                Pass::Render(RenderPass {
                    color: vec![ColorTarget {
                        texture: &rt,
                        clear: Some([0.25, 0.5, 0.75, 1.0]),
                    }],
                    depth: None,
                    draws: Vec::new(),
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                }),
                Pass::ClearColorRects {
                    target: &rt,
                    color: [1.0, 0.25, 0.0, 1.0],
                    rects: &rects,
                },
                Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                    src: &rt,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0, 0, 0],
                    size: [W, H, 1],
                    dst: (&rb, rb_base),
                    len,
                    row_pitch: W * 4,
                    slice_pitch: len,
                }]),
            ];
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: &[(&done, fence_val)],
                },
            )
            .expect("submit");
            if is_async {
                drain();
            }
            crate::mtl4::flush_mtl4_open_batches_now();
            assert!(m.wait(&done, fence_val, 5_000), "is_async={is_async} timed out");
            assert_eq!(
                crate::mtl4::fallbacks(),
                fb_before,
                "is_async={is_async}: must have 0 Metal 3 fallbacks"
            );
            assert_eq!(
                q.m3_submit_epoch(),
                m3_before,
                "is_async={is_async}: must stay on Metal 4"
            );

            // SAFETY: GPU completed `fence_val`.
            let out = unsafe { std::slice::from_raw_parts(rb_base, len) }.to_vec();

            crate::mtl4::set_mtl4_batch_for_test(None);
            crate::mtl4::set_mtl4_render_for_test(None);
            crate::mtl4::set_mtl4_for_test(None);
            set_async_encode_for_test(prev_async);
            out
        };

        let sync_pixels = run_mode(false, 1);
        let async_pixels = run_mode(true, 2);

        // Positive control: background pixel (0,0) = [64, 128, 191, 255]; rect pixel (10,10) = [255, 64, 0, 255].
        assert_eq!(&sync_pixels[0..4], &[64, 128, 191, 255], "bg clear mismatch");
        let rect_off = (10 * 32 + 10) * 4;
        assert_eq!(
            &sync_pixels[rect_off..rect_off + 4],
            &[255, 64, 0, 255],
            "ClearColorRects region mismatch"
        );
        assert_eq!(
            async_pixels, sync_pixels,
            "async Metal 4 render + ClearColorRects output must match sync byte-for-byte"
        );
    }

    #[test]
    fn mtl4_recycled_job_pool_preserves_capacities_drops_objc_handles_and_caps_pool() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str("kernel void no_work() {}"),
                None,
            )
            .unwrap();
        let function = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str("no_work"))
            .unwrap();
        let pipe = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            None,
            true,
            false,
            None,
        );

        // Drain any pre-existing pooled slots so this test observes exact box reuse & pool caps.
        if let Some(pool) = RECYCLE_MTL4_JOBS.get() {
            pool.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(pool) = RECYCLE_MTL4_ZERO_JOBS.get() {
            pool.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }

        // Ephemeral ObjC handles owned ONLY by the job once local `Retained`s drop.
        let ephemeral_event = metal.dev.newSharedEvent().expect("shared event");
        let weak_event = objc2::rc::Weak::from_retained(&ephemeral_event);
        let ephemeral_buf = metal
            .dev
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .expect("ephemeral buf");
        let weak_buf = objc2::rc::Weak::from_retained(&ephemeral_buf);

        let res_heap = metal.create_heap(HeapKind::Resource, 8).expect("res heap");
        let smp_heap = metal.create_heap(HeapKind::Sampler, 8).expect("smp heap");
        let (buf0, buf0_base) = metal.host_buffer(256).expect("buf0");

        let mut job = take_recycled_mtl4_job();
        let box_addr = &*job as *const AsyncMtl4Job as usize;
        let root_payload = RootArgs(vec![0xAA; 64]);
        let d0 = Dispatch {
            pipeline: &pipe,
            root: root_payload.clone(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&res_heap),
                sampler: Some(&smp_heap),
            },
            heap_access: HeapAccess::default(),
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Some((&buf0, buf0_base)),
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let d1 = Dispatch {
            pipeline: &pipe,
            root: root_payload,
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&res_heap),
                sampler: Some(&smp_heap),
            },
            heap_access: HeapAccess::default(),
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: Some((&buf0, buf0_base)),
            count: None,
            barrier_before: BarrierBefore::Required,
        };
        let dispatches = [d0, d1];
        let passes = [Pass::Compute(&dispatches)];
        let est = BundleEstimates {
            passes: 1,
            dispatches: 2,
            draws: 0,
            colors: 0,
            blits: 0,
            vbs: 0,
            root_bytes: 128,
        };
        let res_handle: Res = ProtocolObject::from_ref(&*ephemeral_buf).retain();
        job.capture_mtl4_into(&passes, est, |ds| compute_hazards::PlannedPass {
            active: vec![
                (&ds[0], BarrierBefore::None),
                (&ds[1], BarrierBefore::Required),
            ],
            buffer_only_synthetic: vec![false, false],
            planned_scope: vec![
                compute_hazards::PlannedScope::None,
                compute_hazards::PlannedScope::Buffers,
            ],
            resource_barriers: vec![None, Some(vec![res_handle.clone()])],
            title_dep_planned: true,
        });
        drop(res_handle);

        // Verify exact MTL4 estimates did not over-reserve unused slabs.
        assert_eq!(job.bundle.buf_indices.capacity(), 0, "mtl4_fast must not reserve buf_indices");
        assert_eq!(
            job.bundle.plan_buf_only_slab.capacity(),
            0,
            "mtl4_fast must not reserve plan_buf_only_slab"
        );
        assert_eq!(job.bundle.draws.capacity(), 0, "compute-only submit must not reserve draws");
        assert_eq!(job.bundle.blit_ops.capacity(), 0, "compute-only submit must not reserve blit_ops");
        assert_eq!(job.bundle.heaps.len(), 2, "resource + sampler heaps deduplicated cleanly");
        assert_eq!(job.bundle.buffers.len(), 1, "shared indirect buffer deduplicated cleanly");
        assert_eq!(job.bundle.compute_pipelines.len(), 1);

        // Attach ephemeral ObjC handles into job Vecs and drop local refs.
        job.incoming_waits.push((SendObj(ephemeral_event.clone()), 1));
        job.signal_pairs.push((SendObj(ephemeral_event), 2));
        drop(ephemeral_buf);
        assert!(weak_event.load().is_some(), "event must stay retained while job is live");
        assert!(weak_buf.load().is_some(), "resource barrier buffer must stay retained while job is live");

        let disp_cap = job.bundle.dispatches.capacity();
        let root_cap = job.bundle.root_bytes.capacity();
        let waits_cap = job.incoming_waits.capacity();
        let sigs_cap = job.signal_pairs.capacity();
        assert!(disp_cap >= 2 && root_cap >= 128 && waits_cap >= 1 && sigs_cap >= 1);

        // Recycle on a separate thread (mirroring `metal-async-encode` worker thread).
        std::thread::spawn(move || {
            let _pool = SubmitPool::push();
            return_recycled_mtl4_job(job);
        })
        .join()
        .expect("worker recycle thread");

        // All retained ObjC handles must be released BEFORE the box sits idle in the free-list.
        assert!(
            weak_event.load().is_none(),
            "recycled Mtl4AsyncJob must drop MTLSharedEvent handles on worker before returning to pool"
        );
        assert!(
            weak_buf.load().is_none(),
            "recycled Mtl4AsyncJob must drop MTLBuffer handles on worker before returning to pool"
        );

        // Pop back from pool: exact same Box allocation, empty Vecs, preserved capacities.
        let mut reused = take_recycled_mtl4_job();
        assert_eq!(
            &*reused as *const AsyncMtl4Job as usize, box_addr,
            "take_recycled_mtl4_job must reuse the exact recycled Box<AsyncMtl4Job>"
        );
        assert!(reused.meta.is_none());
        assert!(reused.incoming_waits.is_empty());
        assert!(reused.signal_pairs.is_empty());
        assert!(reused.bundle.dispatches.is_empty());
        assert!(reused.bundle.root_bytes.is_empty());
        assert!(reused.bundle.resource_barrier_slab.is_empty());
        assert!(reused.bundle.dispatches.capacity() >= disp_cap);
        assert!(reused.bundle.root_bytes.capacity() >= root_cap);
        assert!(reused.incoming_waits.capacity() >= waits_cap);
        assert!(reused.signal_pairs.capacity() >= sigs_cap);

        // Giant spike capacity trimming prevents unbounded memory retention.
        reused.bundle.draws.reserve(CAP_DRAWS + 512);
        reused.bundle.root_bytes.reserve(CAP_ROOT_BYTES + 4096);
        reused.incoming_waits.reserve(CAP_JOB_SMALL_VEC + 64);
        assert!(reused.bundle.draws.capacity() > CAP_DRAWS);
        assert!(reused.bundle.root_bytes.capacity() > CAP_ROOT_BYTES);
        assert!(reused.incoming_waits.capacity() > CAP_JOB_SMALL_VEC);
        reused.clear_for_recycle();
        assert!(reused.bundle.draws.capacity() <= CAP_DRAWS, "oversized draws slab must be trimmed");
        assert!(
            reused.bundle.root_bytes.capacity() <= CAP_ROOT_BYTES,
            "oversized root_bytes slab must be trimmed"
        );
        assert!(
            reused.incoming_waits.capacity() <= CAP_JOB_SMALL_VEC,
            "oversized incoming_waits must be trimmed"
        );
        return_recycled_mtl4_job(reused);

        // Pool caps cleanly at MTL4_JOB_POOL_CAP (16) for both job pools.
        for _ in 0..(MTL4_JOB_POOL_CAP + 8) {
            return_recycled_mtl4_job(Box::new(AsyncMtl4Job::empty()));
            return_recycled_mtl4_zero_job(Box::new(Mtl4ZeroPassJob::empty()));
        }
        let main_len = RECYCLE_MTL4_JOBS
            .get()
            .unwrap()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let zero_len = RECYCLE_MTL4_ZERO_JOBS
            .get()
            .unwrap()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        assert_eq!(main_len, MTL4_JOB_POOL_CAP, "Mtl4AsyncJob pool must cap at 16 slots");
        assert_eq!(zero_len, MTL4_JOB_POOL_CAP, "Mtl4ZeroPassJob pool must cap at 16 slots");
    }

    #[test]
    fn mtl4_async_multi_submit_recycled_jobs_match_sync_bit_for_bit() {
        use crate::backend::{ComputeBackend as _, RootArgs};
        use crate::mem::{Region, page_size};
        use crate::resources::{BlitOp, ColorTarget, GraphicsBackend as _, Pass, PassSubmission, RenderPass};

        const AFFINE: &[u8] = include_bytes!("../../tests/affine.dxil");
        const N: usize = 1024;

        let Some(m) = Metal::for_shader_test() else {
            return;
        };
        if !crate::mtl4::shim_available(&m.dev) {
            return;
        }
        let m = m.with_heap_sets();
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let pipe = m.create_compute_pipeline(AFFINE).expect("compile affine");
        let q = m.create_queue().expect("queue");
        let done = m.create_fence(0).expect("fence");

        let run_sequence = |is_async: bool, base_fence: u64| -> (Vec<u32>, Vec<u8>) {
            let prev_async = set_async_encode_for_test(Some(is_async));
            crate::mtl4::set_mtl4_for_test(Some(true));
            crate::mtl4::set_mtl4_render_for_test(Some(true));
            crate::mtl4::set_mtl4_batch_for_test(Some(true));

            let part = (N * 4).next_multiple_of(page_size());
            let region = Region::new(2 * part, None).expect("region");
            let buf = m
                .wrap_title_memory(region.ptr, region.len)
                .expect("wrap title memory");
            // SAFETY: fresh page-aligned region holding `2 * part` bytes.
            let src_ptr = region.ptr;
            // SAFETY: `part` is within `region.len == 2 * part`.
            let dst_ptr = unsafe { region.ptr.add(part) };
            // SAFETY: GPU idle before submit; initializing `N` u32s in both halves.
            unsafe {
                let sp = src_ptr as *mut u32;
                let dp = dst_ptr as *mut u32;
                for i in 0..N {
                    sp.add(i).write(i as u32 + 1);
                    dp.add(i).write(0);
                }
            }
            let (copy_buf, copy_base) = m.host_buffer(N * 4).expect("copy buf");
            // SAFETY: fresh shared copy buffer.
            unsafe {
                std::ptr::write_bytes(copy_base, 0, N * 4);
            }
            let rt = m
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
                .expect("rt");

            let fb_before = crate::mtl4::fallbacks();
            let m3_before = q.m3_submit_epoch();

            let src_gpu = m.gpu_address(&buf, src_ptr);
            let dst_gpu = m.gpu_address(&buf, dst_ptr);
            let disp = [Dispatch {
                pipeline: &pipe,
                root: RootArgs::default()
                    .constants(&[3u32, 7u32])
                    .address(src_gpu)
                    .address(dst_gpu),
                resources: vec![&buf],
                heaps: Default::default(),
                heap_access: Default::default(),
                root_heap_views: None,
                groups: [N / 64, 1, 1],
                threads_per_group: [64, 1, 1],
                indirect: None,
                count: None,
                barrier_before: BarrierBefore::Required,
            }];

            // 6 consecutive submissions exercising recycled `AsyncMtl4Job` + `Mtl4ZeroPassJob`
            // across Compute, Blit, Render, and 0-pass Signal/Wait.
            for round in 0..3u64 {
                let f_sig = base_fence + round * 2 + 1;
                let f_zero = base_fence + round * 2 + 2;
                let clear_g = (round as f64 + 1.0) * 0.25;
                let passes = [
                    Pass::Compute(&disp),
                    Pass::Blit(vec![BlitOp::Copy {
                        src: (&buf, dst_ptr),
                        dst: (&copy_buf, copy_base),
                        len: N * 4,
                    }]),
                    Pass::Render(RenderPass {
                        color: vec![ColorTarget {
                            texture: &rt,
                            clear: Some([0.5, clear_g, 0.25, 1.0]),
                        }],
                        depth: None,
                        draws: Vec::new(),
                        barrier_before: false,
                        discard_color_mask: 0,
                        discard_depth: false,
                    }),
                ];
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &passes,
                        signals: &[(&done, f_sig)],
                    },
                )
                .expect("multi-pass submit");
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[(&done, f_sig)],
                        passes: &[],
                        signals: &[(&done, f_zero)],
                    },
                )
                .expect("0-pass submit");
                if is_async {
                    drain();
                }
            }
            crate::mtl4::flush_mtl4_open_batches_now();
            let final_val = base_fence + 6;
            assert!(m.wait(&done, final_val, 5_000), "is_async={is_async} timed out");
            assert_eq!(
                crate::mtl4::fallbacks(),
                fb_before,
                "is_async={is_async}: zero Metal 3 fallbacks expected"
            );
            assert_eq!(
                q.m3_submit_epoch(),
                m3_before,
                "is_async={is_async}: must remain on Metal 4"
            );
            if is_async {
                assert!(
                    RECYCLE_MTL4_JOBS
                        .get()
                        .is_some_and(|p| !p.lock().unwrap_or_else(|e| e.into_inner()).is_empty()),
                    "worker must recycle AsyncMtl4Job back to pool"
                );
                assert!(
                    RECYCLE_MTL4_ZERO_JOBS
                        .get()
                        .is_some_and(|p| !p.lock().unwrap_or_else(|e| e.into_inner()).is_empty()),
                    "worker must recycle Mtl4ZeroPassJob back to pool"
                );
            }

            // SAFETY: GPU finished `final_val`.
            let out_u32 =
                unsafe { std::slice::from_raw_parts(copy_base as *const u32, N) }.to_vec();
            let mut px = vec![0u8; 8 * 8 * 4];
            m.read_texture(&rt, 0, 0, &mut px, 8 * 4, 0);

            crate::mtl4::set_mtl4_batch_for_test(None);
            crate::mtl4::set_mtl4_render_for_test(None);
            crate::mtl4::set_mtl4_for_test(None);
            set_async_encode_for_test(prev_async);
            drop(region);
            (out_u32, px)
        };

        let (sync_buf, sync_px) = run_sequence(false, 0);
        let (async_buf, async_px) = run_sequence(true, 10);

        assert_eq!(sync_buf[0], 10, "affine positive control: 3*1 + 7 = 10");
        assert_eq!(sync_buf[N - 1], 3 * (N as u32) + 7);
        assert_eq!(
            async_buf, sync_buf,
            "async Metal 4 recycled jobs compute+blit output must match sync bit-for-bit"
        );
        assert_eq!(
            async_px, sync_px,
            "async Metal 4 recycled jobs render output must match sync bit-for-bit"
        );
    }
}
