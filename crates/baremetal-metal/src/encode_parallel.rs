//! Coordinator / worker parallel Metal command encoding (`W3-02`).
//!
//! Splits large multi-pass submissions across 2–4 worker threads into FIFO-enqueued
//! `MTLCommandBuffer`s ordered by monotonic `MTLSharedEvent` tickets and a strict
//! [`MonotonicCommitGate`], and splits single large render passes (256 draws by default)
//! across subordinate encoders of an `MTLParallelRenderCommandEncoder`.
//!
//! Thread-safety contract:
//! - All `MTLResidencySet` reconciliation (`Heap::commit_set`) and `cb.useResidencySet`
//!   calls run serially on the coordinator thread before any worker starts.
//! - Compute hazard and dependency planning run serially on the coordinator thread so
//!   no worker borrows `Heap::guest` or `Metal::compute_pool_ranges`.
//! - Each worker owns an exclusive `&mut EncodeContext` (its own gate staging scratch,
//!   dedup set, `BufferRing`s, `MTLFence` pool, and local counters).
//! - Workers never receive `&Metal`; they read only thread-safe Metal objects and
//!   atomic `Buffer` metadata (`gpu`, `is_resident`).

use crate::frame_time::{self, Metric, Timer};
use crate::gfx::{
    BufferRing, Encoding, GATE_RING_ALIGN, GATE_STRIDE, GateRecord, SubmitPool,
    encode_render_draws_slice, size,
};
use crate::metal::{Buffer, Metal};
use crate::resources::Draw;
use baremetal_core::fast_hash::HashSet;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDepthStencilState, MTLDevice, MTLFence,
    MTLRenderCommandEncoder, MTLRenderStages, MTLResourceOptions, MTLResourceUsage, MTLSharedEvent,
};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Condvar, Mutex};

/// Minimum pass count in a submission before splitting across multiple parallel command buffers.
pub(crate) const PARALLEL_MIN_PASSES: usize = 4;

/// Maximum concurrent encode workers (sized for Apple Silicon P-cores without oversubscription).
pub(crate) const PARALLEL_MAX_WORKERS: usize = 4;

/// Dirty-mask state shadow for one Metal encoder: emit a setter only when the value differs.
/// Cleared on encoder switch so nothing carries across encoders (fail closed).
#[derive(Clone, Debug, Default)]
pub(crate) struct StateShadow<T: PartialEq + Copy> {
    last: Option<T>,
    emits: u64,
}

impl<T: PartialEq + Copy> StateShadow<T> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            last: None,
            emits: 0,
        }
    }

    /// Forget last value after ending / replacing the encoder.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.last = None;
    }

    /// `true` when the Metal setter must run (value differs from what this encoder last got).
    #[inline]
    pub(crate) fn take_if_changed(&mut self, v: T) -> bool {
        if self.last == Some(v) {
            return false;
        }
        self.last = Some(v);
        self.emits += 1;
        true
    }

    #[inline]
    pub(crate) fn emits(&self) -> u64 {
        self.emits
    }
}

/// Gates for a draw loop: never allocates a `None` per draw when `gates` is empty
/// (`encode_render_draws_slice` already treats a missing index as ungated).
#[inline]
pub(crate) fn parallel_gates_for_draws<'a>(
    gates: &'a [Option<usize>],
    _draw_count: usize,
) -> &'a [Option<usize>] {
    gates
}

/// Subordinate-encoder gates window: empty → empty (no `gates[slice]` panic / no `vec![None; N]`).
#[inline]
pub(crate) fn parallel_gates_slice<'a>(
    gates: &'a [Option<usize>],
    slice: Range<usize>,
) -> &'a [Option<usize>] {
    if gates.is_empty() {
        gates
    } else {
        &gates[slice]
    }
}

/// Minimum draw count in a render pass before splitting with `MTLParallelRenderCommandEncoder`.
pub(crate) fn parallel_render_min_draws() -> usize {
    static MIN_DRAWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_DRAWS.get_or_init(|| {
        let raw = baremetal_core::switches::PARALLEL_RENDER_MIN_DRAWS.var();
        parse_parallel_render_min_draws(raw.ok().as_deref())
    })
}

fn parse_parallel_render_min_draws(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n != 0)
        .map_or(256, |n| n.max(16))
}

/// Returns the number of parallel workers to use for `max_chunks` pieces (`1..=PARALLEL_MAX_WORKERS`).
pub(crate) fn worker_count(max_chunks: usize) -> usize {
    if max_chunks <= 1 {
        return 1;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    // Keep 2..=4 workers when at least 2 cores exist, never exceeding `max_chunks`.
    cpus.clamp(1, PARALLEL_MAX_WORKERS).min(max_chunks)
}

/// Partitions `weights.len()` ordered passes into `2..=max_workers` balanced contiguous chunks.
/// Returns a single range `0..weights.len()` when splitting is not beneficial.
pub(crate) fn plan_pass_chunks(weights: &[usize], max_workers: usize) -> Vec<Range<usize>> {
    let n = weights.len();
    let max_chunks = (n / 2).min(max_workers);
    if n < 2 || max_chunks < 2 {
        return if n == 0 {
            Vec::new()
        } else {
            std::iter::once(0..n).collect()
        };
    }
    let total: usize = weights.iter().map(|&w| w.max(1)).sum();
    let target = total.div_ceil(max_chunks).max(1);
    let mut chunks = Vec::with_capacity(max_chunks);
    let mut start = 0usize;
    while start < n && chunks.len() + 1 < max_chunks {
        let remaining_chunks = max_chunks - chunks.len();
        let max_end = n - (remaining_chunks - 1);
        let mut end = start;
        let mut acc = 0usize;
        while end < max_end {
            let w = weights[end].max(1);
            if end > start && acc + w > target && acc.abs_diff(target) <= (acc + w).abs_diff(target)
            {
                break;
            }
            acc += w;
            end += 1;
            if acc >= target {
                break;
            }
        }
        if end == start {
            end = start + 1;
        }
        chunks.push(start..end);
        start = end;
    }
    if start < n {
        chunks.push(start..n);
    }
    chunks
}

/// Partitions `0..draw_count` into `2..=max_workers` balanced non-empty contiguous draw slices.
pub(crate) fn plan_draw_slices(draw_count: usize, max_workers: usize) -> Vec<Range<usize>> {
    let workers = max_workers.min(draw_count).min(PARALLEL_MAX_WORKERS);
    if workers < 2 {
        return if draw_count == 0 {
            Vec::new()
        } else {
            std::iter::once(0..draw_count).collect()
        };
    }
    let base = draw_count / workers;
    let extra = draw_count % workers;
    let mut slices = Vec::with_capacity(workers);
    let mut start = 0usize;
    for i in 0..workers {
        let len = base + usize::from(i < extra);
        let end = start + len;
        slices.push(start..end);
        start = end;
    }
    slices
}

/// Per-worker encoding scratch and Metal resource pools (owned exclusively by one worker at a time).
pub(crate) struct EncodeContext {
    pub(crate) gate_table_scratch: Vec<u8>,
    pub(crate) gate_used_scratch: HashSet<usize>,
    pub(crate) gate_ring: crate::gfx::BufferRing,
    pub(crate) gate_table_ring: crate::gfx::BufferRing,
    pub(crate) fence_pool: Vec<Retained<ProtocolObject<dyn MTLFence>>>,
    pub(crate) use_resource_count: u64,
    pub(crate) gate_dispatch_count: u64,
}

impl EncodeContext {
    pub(crate) fn new(gate_ring_opts: MTLResourceOptions) -> Self {
        Self {
            gate_table_scratch: Vec::new(),
            gate_used_scratch: HashSet::default(),
            gate_ring: crate::gfx::BufferRing::new(gate_ring_opts, 256 * 1024),
            gate_table_ring: crate::gfx::BufferRing::new(
                MTLResourceOptions::StorageModeShared,
                256 * 1024,
            ),
            fence_pool: Vec::new(),
            use_resource_count: 0,
            gate_dispatch_count: 0,
        }
    }

    pub(crate) fn reset_counters(&mut self) {
        self.use_resource_count = 0;
        self.gate_dispatch_count = 0;
    }

    pub(crate) fn retire_rings(&mut self, mark: u64) {
        self.gate_ring.retire_submitted(mark);
        self.gate_table_ring.retire_submitted(mark);
    }
}

// SAFETY: `EncodeContext` holds only plain Rust collections and thread-safe Metal objects
// (`MTLBuffer` slabs in `BufferRing`, `MTLFence`s in `fence_pool`). Ownership is transferred
// exclusively to one scoped worker thread at a time.
unsafe impl Send for EncodeContext {}

/// Persistent pool of per-worker [`EncodeContext`]s and reusable OS threads owned by `Metal` so
/// worker ring-buffer slabs, `MTLFence`s, and threads are reused across submissions without
/// per-submission `pthread_create` or buffer allocations.
pub(crate) struct EncodeWorkerPool {
    gate_ring_opts: MTLResourceOptions,
    workers: Vec<EncodeContext>,
    threads: Option<ScopedPool>,
}

struct ScopedTask {
    func: *mut (dyn FnMut() + Send),
}

// SAFETY: `ScopedTask` is only executed by one worker thread while the coordinator is blocked in
// `ScopedPool::run` waiting for `remaining == 0` (even on panic), guaranteeing the pointee lives
// for the entire duration of execution.
unsafe impl Send for ScopedTask {}

struct PoolState {
    epoch: u64,
    tasks: Vec<Option<ScopedTask>>,
    remaining: usize,
    shutdown: bool,
}

pub(crate) struct ScopedPool {
    state: std::sync::Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl ScopedPool {
    fn new(num_threads: usize) -> Self {
        let state = std::sync::Arc::new((
            Mutex::new(PoolState {
                epoch: 0,
                tasks: Vec::new(),
                remaining: 0,
                shutdown: false,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(num_threads);
        for slot in 0..num_threads {
            let shared = std::sync::Arc::clone(&state);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("metal-encode-{slot}"))
                    .spawn(move || {
                        #[cfg(target_os = "macos")]
                        {
                            unsafe extern "C" {
                                fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                            }
                            const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                            // SAFETY: sets QoS class on the current persistent encode worker thread only.
                            unsafe {
                                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                            }
                        }
                        let (lock, wake, done) = &*shared;
                        let mut seen_epoch = 0u64;
                        loop {
                            let task = {
                                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                                while g.epoch == seen_epoch && !g.shutdown {
                                    g = wake.wait(g).unwrap_or_else(|e| e.into_inner());
                                }
                                if g.shutdown {
                                    break;
                                }
                                seen_epoch = g.epoch;
                                g.tasks.get_mut(slot).and_then(Option::take)
                            };
                            if let Some(task) = task {
                                // Run inside catch_unwind so a panic still decrements `remaining`
                                // and never deadlocks the coordinator.
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || {
                                        // SAFETY: coordinator blocks in `WaitGuard` until
                                        // `remaining == 0`, so `task.func` is valid and exclusive.
                                        unsafe { (*task.func)() };
                                    },
                                ));
                                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                                g.remaining -= 1;
                                if g.remaining == 0 {
                                    done.notify_one();
                                }
                            }
                        }
                    })
                    .expect("spawn metal-encode worker"),
            );
        }
        Self { state, handles }
    }

    /// Runs `jobs[0..n]` concurrently on persistent worker threads while executing `local` on the
    /// calling thread, blocking until every worker job has finished (even if `local` unwinds).
    fn run<'a, F, L>(&self, mut jobs: Vec<F>, local: L)
    where
        F: FnMut() + Send + 'a,
        L: FnOnce(),
    {
        let count = jobs.len();
        if count == 0 {
            local();
            return;
        }
        assert!(
            count <= self.handles.len(),
            "ScopedPool::run received {count} jobs for {} workers",
            self.handles.len()
        );
        struct WaitGuard<'s>(&'s (Mutex<PoolState>, Condvar, Condvar));
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let (lock, _, done) = self.0;
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                while g.remaining != 0 {
                    g = done.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        // Zero-allocation dispatch: `jobs` lives untouched on this frame until `WaitGuard`
        // joins all workers (even on panic), so pointing directly into `jobs`'s backing buffer
        // eliminates per-submission `Box<dyn FnMut()>` and `Vec` heap allocations.
        let (lock, wake, _) = &*self.state;
        {
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.tasks.clear();
            for job in &mut jobs {
                let raw: *mut (dyn FnMut() + Send + 'a) = job;
                // SAFETY: `jobs` is never moved/reallocated/dropped before `_guard` joins all
                // workers, and each worker receives an exclusive slot `i`.
                let erased: *mut (dyn FnMut() + Send + 'static) =
                    unsafe { std::mem::transmute(raw) };
                g.tasks.push(Some(ScopedTask { func: erased }));
            }
            g.remaining = count;
            g.epoch = g.epoch.wrapping_add(1);
            wake.notify_all();
        }
        let _guard = WaitGuard(&self.state);
        local();
        drop(_guard);
        drop(jobs);
    }
}

impl Drop for ScopedPool {
    fn drop(&mut self) {
        let (lock, wake, _) = &*self.state;
        {
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.shutdown = true;
            wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl EncodeWorkerPool {
    pub(crate) fn new(gate_ring_opts: MTLResourceOptions) -> Self {
        Self {
            gate_ring_opts,
            workers: Vec::new(),
            threads: None,
        }
    }

    /// Ensures at least `count` worker contexts (and `PARALLEL_MAX_WORKERS - 1` persistent threads)
    /// exist, resets per-submission counters, and runs `f` with the active contexts + scoped pool.
    pub(crate) fn with_scoped<R>(
        &mut self,
        count: usize,
        f: impl FnOnce(&mut [EncodeContext], &ScopedPool) -> R,
    ) -> R {
        while self.workers.len() < count {
            self.workers.push(EncodeContext::new(self.gate_ring_opts));
        }
        for ctx in &mut self.workers[..count] {
            ctx.reset_counters();
        }
        let threads = self
            .threads
            .get_or_insert_with(|| ScopedPool::new(PARALLEL_MAX_WORKERS.saturating_sub(1)));
        f(&mut self.workers[..count], threads)
    }

    /// Runs `f` with the persistent [`ScopedPool`] without allocating per-CB `EncodeContext`s.
    pub(crate) fn with_threads<R>(&mut self, f: impl FnOnce(&ScopedPool) -> R) -> R {
        let threads = self
            .threads
            .get_or_insert_with(|| ScopedPool::new(PARALLEL_MAX_WORKERS.saturating_sub(1)));
        f(threads)
    }

    /// Retires ring slabs used across the active workers against `mark`.
    pub(crate) fn retire_all(&mut self, mark: u64) {
        for ctx in &mut self.workers {
            ctx.retire_rings(mark);
        }
    }
}

impl ScopedPool {
    pub(crate) fn dispatch<'a, F, L>(&self, jobs: Vec<F>, local: L)
    where
        F: FnMut() + Send + 'a,
        L: FnOnce(),
    {
        self.run(jobs, local);
    }
}

/// Cache-line-padded (128-byte Apple Silicon L2 line) atomic sequence counter preventing false
/// sharing across concurrent queue/worker sequence reservations.
#[repr(align(128))]
pub(crate) struct CachePaddedAtomicU64(pub(crate) std::sync::atomic::AtomicU64);

impl CachePaddedAtomicU64 {
    pub(crate) const fn new(v: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(v))
    }
}

impl std::ops::Deref for CachePaddedAtomicU64 {
    type Target = std::sync::atomic::AtomicU64;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// O(1) per-queue FIFO reorder ring restoring strict submission order from out-of-order parallel
/// encode completions without sorting or hash-map lookups.
pub(crate) struct QueueReorder<T> {
    next_seq: u64,
    slots: std::collections::VecDeque<Option<T>>,
}

impl<T> QueueReorder<T> {
    pub(crate) fn new() -> Self {
        Self {
            next_seq: 0,
            slots: std::collections::VecDeque::with_capacity(64),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn next_seq(&self) -> u64 {
        self.next_seq
    }

    #[inline]
    pub(crate) fn insert(&mut self, seq: u64, item: T) {
        let off = (seq - self.next_seq) as usize;
        if off >= self.slots.len() {
            self.slots.resize_with(off + 1, || None);
        }
        self.slots[off] = Some(item);
    }

    #[inline]
    pub(crate) fn pop_ready(&mut self) -> Option<T> {
        if self.slots.front().is_some_and(Option::is_some) {
            self.next_seq += 1;
            self.slots.pop_front().flatten()
        } else {
            None
        }
    }
}

/// Non-blocking FIFO commit reorder queue built on [`QueueReorder`]: workers push finished CBs
/// out-of-order and immediately drain & commit all contiguous ready chunks `next_seq..` in strict
/// FIFO order without ever blocking on slower earlier chunks.
pub(crate) struct ReorderCommitQueue<T> {
    reorder: Mutex<QueueReorder<T>>,
}

impl<T> ReorderCommitQueue<T> {
    pub(crate) fn new() -> Self {
        Self {
            reorder: Mutex::new(QueueReorder::new()),
        }
    }

    pub(crate) fn push_and_drain(&self, seq: u64, item: T, mut commit: impl FnMut(T)) {
        let mut g = self.reorder.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(seq, item);
        while let Some(ready) = g.pop_ready() {
            commit(ready);
        }
    }
}

/// Monotonic commit ring ensuring chunk `i + 1` (which waits on chunk `i`'s signal event)
/// never calls `MTLCommandBuffer::commit()` ahead of chunk `i`.
#[cfg(test)]
pub(crate) struct MonotonicCommitGate {
    next: Mutex<usize>,
    cv: Condvar,
}

#[cfg(test)]
impl MonotonicCommitGate {
    pub(crate) fn new() -> Self {
        Self {
            next: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    /// Waits until all chunks `< chunk_index` have committed, executes `commit()`, advances
    /// `next` to `chunk_index + 1`, and wakes waiting chunks even if `commit()` unwinds.
    pub(crate) fn commit_in_order<R>(&self, chunk_index: usize, commit: impl FnOnce() -> R) -> R {
        struct Advance<'a> {
            gate: &'a MonotonicCommitGate,
            next_val: usize,
        }
        impl Drop for Advance<'_> {
            fn drop(&mut self) {
                let mut next = self.gate.next.lock().unwrap_or_else(|e| e.into_inner());
                *next = self.next_val;
                self.gate.cv.notify_all();
            }
        }
        {
            let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
            while *next != chunk_index {
                next = self.cv.wait(next).unwrap_or_else(|e| e.into_inner());
            }
        }
        let _advance = Advance {
            gate: self,
            next_val: chunk_index + 1,
        };
        commit()
    }
}

/// Owned Metal protocol object transferred to one scoped worker thread.
pub(crate) struct SendObj<T: ?Sized>(pub(crate) Retained<ProtocolObject<T>>);

impl<T: ?Sized> SendObj<T> {
    #[inline]
    pub(crate) fn into_inner(self) -> Retained<ProtocolObject<T>> {
        self.0
    }
}

// SAFETY: Metal protocol objects (`MTLCommandBuffer`, `MTLRenderCommandEncoder`, `MTLSharedEvent`,
// `MTLFence`, `MTLBuffer`) are documented thread-safe for cross-thread transfer; each instance is
// owned exclusively by its receiving worker thread (or read-only for shared events/buffers).
unsafe impl<T: ?Sized> Send for SendObj<T> {}
unsafe impl<T: ?Sized> Sync for SendObj<T> {}

/// Scoped read-only reference shared across parallel encode workers.
///
/// Construct ONLY for types audited to perform zero unsynchronized interior mutation during
/// worker encoding (immutable Metal references, pre-planned pass slices, atomic `Buffer` fields,
/// already-committed `Heap::buf()`).
pub(crate) struct SendRef<'a, T: ?Sized>(pub(crate) &'a T);

impl<'a, T: ?Sized> SendRef<'a, T> {
    #[inline]
    pub(crate) fn get(self) -> &'a T {
        self.0
    }
}

impl<T: ?Sized> Clone for SendRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized> Copy for SendRef<'_, T> {}

// SAFETY: Call sites uphold the thread-safety audit documented on this type: workers never mutate
// non-atomic interior fields of the referenced data.
unsafe impl<T: ?Sized> Send for SendRef<'_, T> {}
unsafe impl<T: ?Sized> Sync for SendRef<'_, T> {}

/// Returns `true` if a completed `MTLCommandBuffer` ended in error/abort (`MTLCommandBufferStatus::Error`
/// or a non-nil `error()`), requiring CPU recovery of all events it was supposed to signal.
#[inline]
pub(crate) fn cb_failed(done: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
    done.status() == MTLCommandBufferStatus::Error || done.error().is_some()
}

/// Raises each `(event, target_value)` pair to at least `target_value` on the CPU (monotonic,
/// never lowers an already-higher value).
pub(crate) fn signal_events_cpu(events: &[(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)]) {
    for (event, value) in events {
        if event.signaledValue() < *value {
            event.setSignaledValue(*value);
        }
    }
}

/// Attaches a completion handler to `cb` that unconditionally signals every `(event, value)` pair
/// if `cb` completes with `MTLCommandBufferStatus::Error` (or any error), preventing a failed
/// producer CB from triggering Metal's 5-second `kIOGPUCommandBufferCallbackErrorTimeout` cascade
/// on downstream `encodeWaitForEvent` consumers.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn attach_error_signal_handler(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
) {
    if events.is_empty() {
        return;
    }
    let handler = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal invokes the completion handler with the completed command buffer.
        let done = unsafe { done.as_ref() };
        if cb_failed(done) {
            signal_events_cpu(&events);
        }
    });
    // SAFETY: Metal retains the block until the completion handler finishes.
    unsafe { cb.addCompletedHandler(&*handler as *const _ as *mut _) };
}

/// Encodes a batch of indirect draw/dispatch gate records into `e` using the provided scratch and
/// ring buffer (shared by serial and parallel encode paths).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gates_core(
    dev: &ProtocolObject<dyn MTLDevice>,
    gates_pso: &ProtocolObject<dyn MTLComputePipelineState>,
    gate_stats: Option<&ProtocolObject<dyn MTLBuffer>>,
    table: &mut Vec<u8>,
    used: &mut HashSet<usize>,
    gate_table_ring: &mut BufferRing,
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    records: &[GateRecord<'_>],
    set_on_queue: bool,
    dedup_uses: bool,
    (out, out_base, out_first): (&ProtocolObject<dyn MTLBuffer>, usize, usize),
    pre_scope: Option<MTLBarrierScope>,
    post_barrier: bool,
    mut on_use_resource: impl FnMut(),
    mut on_gate_dispatch: impl FnMut(),
) -> Result<(), String> {
    let _gate = Timer::new(Metric::EncGate);
    frame_time::count(Metric::Gates, records.len() as u64);
    if let Some(r) = records.iter().find(|r| r.words as usize * 8 > GATE_STRIDE) {
        return Err(format!(
            "a gated record of {} words: more than its place in the gates' buffer",
            r.words
        ));
    }
    table.clear();
    table.reserve(records.len() * GATE_STRIDE);
    used.clear();
    for r in records {
        let counted = u32::from(r.count.is_some());
        let (count, at, index) = r.count.unwrap_or((r.record.0, r.record.1, 0));
        for b in [count, r.record.0] {
            if !(set_on_queue && b.is_resident()) {
                on_use_resource();
                let ptr = Retained::as_ptr(&b.buf) as *const u8 as usize;
                if !dedup_uses || used.insert(ptr) {
                    e.useResource_usage(ProtocolObject::from_ref(&*b.buf), MTLResourceUsage::Read);
                }
            }
        }
        table.extend(count.gpu_address_at(at).to_le_bytes());
        table.extend(r.record.0.gpu_address_at(r.record.1).to_le_bytes());
        for word in [index, r.words, counted, r.kind, r.pipe, r.extra] {
            table.extend(word.to_le_bytes());
        }
    }
    let table_buf = if table.len() > 4096 {
        let (buf, off) = gate_table_ring.alloc(dev, table.len(), GATE_RING_ALIGN)?;
        // SAFETY: `off + table.len() <= buf.length()` in a shared ring slab exclusive until completion.
        unsafe {
            std::ptr::copy_nonoverlapping(
                table.as_ptr(),
                buf.contents().as_ptr().cast::<u8>().add(off),
                table.len(),
            );
        }
        Some((buf, off))
    } else {
        None
    };
    if let Some(stats) = gate_stats {
        e.useResource_usage(
            ProtocolObject::from_ref(stats),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
    }
    if let Some(scope) = pre_scope {
        e.memoryBarrierWithScope(scope);
    }
    e.setComputePipelineState(gates_pso);
    let trace = [u32::from(gate_stats.is_some()), 0, records.len() as u32, out_first as u32];
    // SAFETY: live buffers; inline bytes (<= 4 KiB) are copied before returning.
    unsafe {
        match &table_buf {
            Some((buf, off)) => e.setBuffer_offset_atIndex(Some(buf), *off, 20),
            None => e.setBytes_length_atIndex(
                NonNull::new(table.as_ptr().cast_mut().cast())
                    .ok_or("no indirect records to gate")?,
                table.len(),
                20,
            ),
        }
        e.setBuffer_offset_atIndex(Some(out), out_base, 22);
        e.setBytes_length_atIndex(
            NonNull::new(trace.as_ptr().cast_mut().cast()).unwrap(),
            16,
            24,
        );
        e.setBuffer_offset_atIndex(Some(gate_stats.unwrap_or(out)), 0, 25);
    }
    let width = records.len().min(64);
    e.dispatchThreadgroups_threadsPerThreadgroup(
        size([records.len().div_ceil(width), 1, 1]),
        size([width, 1, 1]),
    );
    frame_time::count(Metric::Dispatches, 1);
    on_gate_dispatch();
    if post_barrier {
        let res = NonNull::from(ProtocolObject::from_ref(out));
        // SAFETY: `out` is a live buffer resource holding only this dispatch's gate output words.
        unsafe { e.memoryBarrierWithResources_count(NonNull::from(&res), 1) };
    }
    Ok(())
}

/// Encodes a single indirect gate dispatch into `e` (shared by serial and parallel encode paths).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gate_core(
    gate_pso: &ProtocolObject<dyn MTLComputePipelineState>,
    gate_stats: Option<&ProtocolObject<dyn MTLBuffer>>,
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    count: Option<(&Buffer, *const u8, u32)>,
    (record, title): (&Buffer, *const u8),
    words: u32,
    kind: u32,
    set_on_queue: bool,
    pipe: u32,
    (out, out_at): (&ProtocolObject<dyn MTLBuffer>, usize),
    mut on_use_resource: impl FnMut(),
    mut on_gate_dispatch: impl FnMut(),
) -> Result<(), String> {
    let _gate = Timer::counted(Metric::EncGate, Metric::Gates);
    if words as usize * 8 > GATE_STRIDE {
        return Err(format!(
            "a gated record of {words} words: more than its place in the gates' buffer"
        ));
    }
    let counted = u32::from(count.is_some());
    let (count, at, index) = count.unwrap_or((record, title, 0));
    for b in [count, record] {
        if !(set_on_queue && b.is_resident()) {
            on_use_resource();
            e.useResource_usage(ProtocolObject::from_ref(&*b.buf), MTLResourceUsage::Read);
        }
    }
    if let Some(stats) = gate_stats {
        e.useResource_usage(
            ProtocolObject::from_ref(stats),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
    }
    e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    e.setComputePipelineState(gate_pso);
    let args = [index, words, counted, kind];
    let trace = [u32::from(gate_stats.is_some()), pipe, 0, 0];
    // SAFETY: live title ranges and inline bytes.
    unsafe {
        e.setBuffer_offset_atIndex(Some(&count.buf), at as usize - count.base as usize, 20);
        e.setBuffer_offset_atIndex(Some(&record.buf), title as usize - record.base as usize, 21);
        e.setBuffer_offset_atIndex(Some(out), out_at, 22);
        e.setBytes_length_atIndex(
            NonNull::new(args.as_ptr().cast_mut().cast()).unwrap(),
            16,
            23,
        );
        e.setBytes_length_atIndex(
            NonNull::new(trace.as_ptr().cast_mut().cast()).unwrap(),
            16,
            24,
        );
        e.setBuffer_offset_atIndex(Some(gate_stats.unwrap_or(out)), 0, 25);
    }
    e.dispatchThreadgroups_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, 1]));
    frame_time::count(Metric::Dispatches, 1);
    on_gate_dispatch();
    e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    Ok(())
}

/// Runs `slices` of a large render pass concurrently across pre-created subordinate
/// `MTLRenderCommandEncoder`s, calling `endEncoding()` on each subordinate encoder and returning
/// `(total_use_resource, first_error)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_parallel_render_slices(
    pool: &ScopedPool,
    mut subs: Vec<SendObj<dyn MTLRenderCommandEncoder>>,
    mut update_fences: Vec<Option<Retained<ProtocolObject<dyn MTLFence>>>>,
    slices: &[Range<usize>],
    draws: &[Draw<'_, Metal>],
    gates: &[Option<usize>],
    gated: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    default_depth: &ProtocolObject<dyn MTLDepthStencilState>,
    rt_size: (usize, usize),
    targetless: bool,
    targetless_1x: bool,
    set_on_queue: bool,
    dedup: bool,
) -> (u64, Option<String>) {
    let default_depth = SendRef(default_depth);
    let gated_send = gated.map(|(g, off)| (SendRef(g), off));
    let draws_ref = SendRef(draws);
    let gates_ref = SendRef(gates);
    let mut results: Vec<Result<u64, String>> =
        vec![Err("parallel render worker panicked".to_string()); slices.len()];
    let last_idx = slices.len() - 1;
    let last_sub = subs.pop().unwrap();
    let last_uf = update_fences.pop().unwrap();
    let last_slice = slices[last_idx].clone();
    let (worker_results, last_result_slice) = results.split_at_mut(last_idx);
    let last_result = &mut last_result_slice[0];
    let worker_fences: Vec<Option<SendObj<dyn MTLFence>>> =
        update_fences.into_iter().map(|f| f.map(SendObj)).collect();

    let jobs: Vec<_> = subs
        .into_iter()
        .zip(worker_fences)
        .zip(slices[..last_idx].iter().cloned())
        .zip(worker_results.iter_mut())
        .map(|(((sub, uf), slice), res_slot)| {
            let mut work = Some((sub, uf, slice, res_slot));
            move || {
                let Some((sub, uf, slice, res_slot)) = work.take() else { return };
                let _pool = SubmitPool::push();
                let enc = Encoding::new(sub.into_inner());
                let mut uses = 0u64;
                // Empty gates: do not slice (and never allocate vec![None; draws]); draw loop treats missing as ungated.
                let gate_slice = parallel_gates_slice(gates_ref.get(), slice.clone());
                let r = encode_render_draws_slice(
                    &enc,
                    &draws_ref.get()[slice.clone()],
                    gate_slice,
                    gated_send.map(|(g, off)| (g.get(), off)),
                    default_depth.get(),
                    rt_size,
                    targetless,
                    targetless_1x,
                    set_on_queue,
                    dedup,
                    None,
                    |_| {},
                    || uses += 1,
                );
                if let Some(f) = uf {
                    let f = f.into_inner();
                    enc.updateFence_afterStages(&f, MTLRenderStages::Fragment);
                }
                enc.end();
                *res_slot = r.map(|()| uses);
            }
        })
        .collect();

    pool.dispatch(jobs, || {
        // Encode the last draw slice on the coordinator thread.
        let enc = Encoding::new(last_sub.into_inner());
        let mut uses = 0u64;
        let gate_slice = parallel_gates_slice(gates_ref.get(), last_slice.clone());
        let r = encode_render_draws_slice(
            &enc,
            &draws_ref.get()[last_slice.clone()],
            gate_slice,
            gated_send.map(|(g, off)| (g.get(), off)),
            default_depth.get(),
            rt_size,
            targetless,
            targetless_1x,
            set_on_queue,
            dedup,
            None,
            |_| {},
            || uses += 1,
        );
        if let Some(f) = &last_uf {
            enc.updateFence_afterStages(f, MTLRenderStages::Fragment);
        }
        enc.end();
        *last_result = r.map(|()| uses);
    });

    let mut total_uses = 0u64;
    let mut first_err = None;
    for r in results {
        match r {
            Ok(u) => total_uses += u,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    (total_uses, first_err)
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn draw_loop_state_shadow_skips_unchanged_setter_and_emits_after_encoder_switch() {
        // Counter moved: enc_compute / execute (redundant setComputePipelineState / heap sets).
        let mut pso = StateShadow::<usize>::new();
        assert!(pso.take_if_changed(0xA));
        assert!(!pso.take_if_changed(0xA), "unchanged value must not emit twice in a row");
        assert_eq!(pso.emits(), 1);
        assert!(pso.take_if_changed(0xB));
        assert_eq!(pso.emits(), 2);
        pso.clear();
        assert!(
            pso.take_if_changed(0xB),
            "encoder switch must re-emit the same value"
        );
        assert_eq!(pso.emits(), 3);

        // ~5k draws sharing one PSO → one emit (not 5k).
        let mut shared = StateShadow::new();
        let mut emits = 0u64;
        for _ in 0..5_000usize {
            if shared.take_if_changed(0xC) {
                emits += 1;
            }
        }
        assert_eq!(emits, 1);
        assert_eq!(shared.emits(), 1);
    }

    #[test]
    fn draw_loop_hot_path_avoids_per_draw_empty_gates_allocation() {
        // Counter moved: enc_render / execute (no vec![None; N] before the draw loop).
        const N: usize = 5_000;
        let empty: Vec<Option<usize>> = Vec::new();
        let gates = parallel_gates_for_draws(&empty, N);
        assert!(gates.is_empty());
        assert_eq!(empty.capacity(), 0, "empty gates must not allocate N Option slots");
        // N draws: missing index is ungated — zero heap growth for a gates fallback.
        let mut none_hits = 0usize;
        for k in 0..N {
            none_hits += usize::from(gates.get(k).copied().flatten().is_none());
        }
        assert_eq!(none_hits, N);
        // Old path: `vec![None; N]` capacity == N; new path keeps capacity 0 across N lookups.
        assert_eq!(empty.capacity(), 0);
        assert_eq!(parallel_gates_for_draws(&[], N).len(), 0);
        // Subordinate slice of empty gates stays empty (no panic, no fallback alloc).
        assert!(parallel_gates_slice(&[], 0..75).is_empty());
        assert!(parallel_gates_slice(&[], 150..225).is_empty());
        let filled = vec![None, Some(0), None];
        assert_eq!(parallel_gates_slice(&filled, 1..3), &[Some(0), None]);
    }

    #[test]
    fn render_threshold_parses_positive_counts_and_falls_back() {
        use baremetal_core::switches::PARALLEL_RENDER_MIN_DRAWS;

        assert_eq!(parse_parallel_render_min_draws(None), 256);
        assert_eq!(
            parse_parallel_render_min_draws(Some(PARALLEL_RENDER_MIN_DRAWS.default)),
            256
        );
        for raw in ["", "invalid", "0", "-1", "18446744073709551616"] {
            assert_eq!(parse_parallel_render_min_draws(Some(raw)), 256);
        }
        for (raw, expected) in [("1", 16), ("16", 16), ("64", 64), ("96", 96)] {
            assert_eq!(parse_parallel_render_min_draws(Some(raw)), expected);
        }
    }

    #[test]
    fn guest_parallel_encoding_requires_opt_in() {
        use baremetal_core::switches::PARALLEL_ENCODE_GUEST;
        use std::ffi::OsStr;

        assert!(!PARALLEL_ENCODE_GUEST.on_for(None));
        assert!(!PARALLEL_ENCODE_GUEST.on_for(Some(OsStr::new("0"))));
        assert!(PARALLEL_ENCODE_GUEST.on_for(Some(OsStr::new("1"))));
    }

    #[test]
    fn plan_pass_chunks_balances_weights_and_preserves_order() {
        assert_eq!(plan_pass_chunks(&[], 4), Vec::<Range<usize>>::new());
        assert_eq!(plan_pass_chunks(&[10], 4), Vec::from([0..1]));
        assert_eq!(plan_pass_chunks(&[10, 10, 10], 4), Vec::from([0..3]));

        // 8 equal passes across 4 workers -> 4 chunks of 2 passes each.
        let chunks = plan_pass_chunks(&[10; 8], 4);
        assert_eq!(chunks, vec![0..2, 2..4, 4..6, 6..8]);

        // Skewed weights: one heavy pass (100) + three light passes (1, 1, 1) across 2 chunks.
        let skewed = plan_pass_chunks(&[100, 1, 1, 1], 4);
        assert_eq!(skewed.len(), 2);
        assert_eq!(skewed[0].start, 0);
        assert_eq!(skewed.last().unwrap().end, 4);
        for w in skewed.windows(2) {
            assert_eq!(w[0].end, w[1].start);
            assert!(w[0].start < w[0].end);
            assert!(w[1].start < w[1].end);
        }
    }

    #[test]
    fn plan_draw_slices_covers_all_draws_evenly() {
        assert_eq!(plan_draw_slices(0, 4), Vec::<Range<usize>>::new());
        assert_eq!(plan_draw_slices(1, 4), Vec::from([0..1]));
        assert_eq!(plan_draw_slices(256, 4), vec![0..64, 64..128, 128..192, 192..256]);
        assert_eq!(plan_draw_slices(259, 4), vec![0..65, 65..130, 130..195, 195..259]);
    }

    #[test]
    fn monotonic_commit_gate_serializes_commits_in_strict_chunk_order() {
        let gate = Arc::new(MonotonicCommitGate::new());
        let order = Arc::new(Mutex::new(Vec::<usize>::new()));
        std::thread::scope(|s| {
            // Spawn workers in reverse order with staggered delays so later chunks arrive first.
            for idx in (0..4usize).rev() {
                let gate = Arc::clone(&gate);
                let order = Arc::clone(&order);
                s.spawn(move || {
                    if idx == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(15));
                    } else if idx == 1 {
                        std::thread::sleep(std::time::Duration::from_millis(8));
                    }
                    gate.commit_in_order(idx, || {
                        order.lock().unwrap().push(idx);
                    });
                });
            }
        });
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn parallel_multi_cb_encoding_matches_serial_ordering_and_outputs() {
        use crate::backend::{BarrierBefore, ComputeBackend, Dispatch, HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::metal::{Metal, Pipeline};
        use crate::resources::{BlitOp, GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if !metal.residency_sets() {
            return;
        }
        // Compute kernel: reads uint32 array at descriptor slot 0 (`src`), writes `src[i] * mul + add`
        // to descriptor slot 1 (`dst`) via heap buffer(0) and root args buffer(2).
        let src = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Entry { ulong gpu; ulong tex; ulong meta; };
            struct Args { uint mul; uint add; uint count; uint _pad; };
            kernel void affine_step(
                device const Entry* heap [[buffer(0)]],
                constant Args& args [[buffer(2)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid >= args.count) return;
                device const uint* src = (device const uint*)heap[0].gpu;
                device uint* dst = (device uint*)heap[1].gpu;
                dst[tid] = src[tid] * args.mul + args.add;
            }
        "#;
        let library = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), None)
            .unwrap();
        let func = library
            .newFunctionWithName(&NSString::from_str("affine_step"))
            .unwrap();
        let pso = Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&func)
                .unwrap(),
            None,
            true,
            false,
            None,
        );

        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        const N: usize = 64;
        const BYTES: usize = N * 4;
        let (buf_a, ptr_a) = metal.host_buffer(BYTES).unwrap();
        let (buf_b, ptr_b) = metal.host_buffer(BYTES).unwrap();
        let (buf_c, ptr_c) = metal.host_buffer(BYTES).unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        metal.write_buffer(&heap, 0, &buf_a, ptr_a, BYTES as u32);
        metal.write_buffer(&heap, 1, &buf_b, ptr_b, BYTES as u32);
        // Make queue ordered (`set_on_queue = true`) so per-chunk fences + order events are exercised.
        queue.1.set(true);

        let ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let mk_dispatch = |mul: u32, add: u32| -> Dispatch<'_, Metal> {
            let mut root = Vec::with_capacity(16);
            for w in [mul, add, N as u32, 0u32] {
                root.extend_from_slice(&w.to_le_bytes());
            }
            Dispatch {
                pipeline: &pso,
                root: RootArgs(root),
                resources: vec![&buf_a, &buf_b],
                heaps: Heaps {
                    resource: Some(&heap),
                    sampler: None,
                },
                heap_access: HeapAccess {
                    all_stages: 0,
                    all_writes: false,
                    ranges: &ranges,
                    ranges_complete: true,
                    guest_descriptors: false,
                    buffer_only: true,
                    unbounded_buffers: false,
                    va_aliases: false,
                    reads_typed_buffers: false,
                    ..HeapAccess::default()
                },
                root_heap_views: None,
                groups: [1, 1, 1],
                threads_per_group: [N, 1, 1],
                indirect: None,
                count: None,
                barrier_before: BarrierBefore::Title,
            }
        };
        let d0 = [mk_dispatch(3, 1)];
        let d1 = [mk_dispatch(5, 7)];
        let d2 = [mk_dispatch(2, 11)];
        let d3 = [mk_dispatch(7, 13)];

        // 8-pass dependent chain (Fill -> Compute -> Copy -> Compute -> Copy -> Compute -> Copy -> Compute)
        // splits across 4 parallel CB chunks on a >=4-core Mac. Any ordering bug corrupts the final value!
        let build_passes = || {
            vec![
                Pass::Blit(vec![BlitOp::Fill { dst: (&buf_a, ptr_a), len: BYTES, value: 0x02 }]),
                Pass::Compute(&d0),
                Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_a, ptr_a), len: BYTES }]),
                Pass::Compute(&d1),
                Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_a, ptr_a), len: BYTES }]),
                Pass::Compute(&d2),
                Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_a, ptr_a), len: BYTES }]),
                Pass::Compute(&d3),
            ]
        };

        // Run 3 iterations through the parallel multi-CB path to also exercise EncodeWorkerPool reuse.
        let mut fence_val = 0u64;
        for _ in 0..3 {
            let committed_before = metal.committed.get();
            let passes = build_passes();
            fence_val += 1;
            let signals = [(&fence, fence_val)];
            metal
                .submit_passes(&queue, &PassSubmission { waits: &[], passes: &passes, signals: &signals })
                .unwrap();
            let committed_delta = metal.committed.get() - committed_before;
            assert!(
                committed_delta >= 2,
                "8-pass submission should split across >=2 parallel CBs (got {committed_delta})"
            );
            assert!(metal.wait(&fence, fence_val, 5000));
        }
        // SAFETY: GPU finished (`fence` signaled); `ptr_b` backs `buf_b` for `N` u32s.
        let parallel_out = unsafe { std::slice::from_raw_parts(ptr_b.cast::<u32>(), N) }.to_vec();

        // Execute the exact same 8 passes serially (1 pass per submission) into `buf_b` -> copy to `buf_c`.
        for pass in build_passes() {
            fence_val += 1;
            let single = [pass];
            let signals = [(&fence, fence_val)];
            metal
                .submit_passes(&queue, &PassSubmission { waits: &[], passes: &single, signals: &signals })
                .unwrap();
            assert!(metal.wait(&fence, fence_val, 5000));
        }
        fence_val += 1;
        let copy_out = [Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_c, ptr_c), len: BYTES }])];
        let signals = [(&fence, fence_val)];
        metal
            .submit_passes(&queue, &PassSubmission { waits: &[], passes: &copy_out, signals: &signals })
            .unwrap();
        assert!(metal.wait(&fence, fence_val, 5000));
        // SAFETY: GPU finished; `ptr_c` backs `buf_c` for `N` u32s.
        let serial_out = unsafe { std::slice::from_raw_parts(ptr_c.cast::<u32>(), N) }.to_vec();

        // Compute exact expected mathematical value: fill 0x02 => 0x02020202u32, then 4 affine steps.
        let expected = 0x0202_0202u32
            .wrapping_mul(3)
            .wrapping_add(1)
            .wrapping_mul(5)
            .wrapping_add(7)
            .wrapping_mul(2)
            .wrapping_add(11)
            .wrapping_mul(7)
            .wrapping_add(13);
        assert_eq!(serial_out, vec![expected; N]);
        assert_eq!(
            parallel_out, serial_out,
            "parallel multi-CB encoding must match serial output bit-for-bit"
        );
    }

    #[test]
    fn parallel_render_encoder_matches_serial_pixels_across_300_draws() {
        use crate::backend::{ComputeBackend, HeapAccess, Heaps, RootArgs};
        use crate::gfx::RenderPipeline;
        use crate::metal::Metal;
        use crate::resources::{
            BlitOp, ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend, Pass,
            PassSubmission, RenderPass, ResourceBackend, TextureDesc, Topology, Viewport,
        };
        use objc2_foundation::NSString;
        use objc2_metal::{
            MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor,
        };

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if !metal.residency_sets() {
            return;
        }
        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct DrawArgs { float4 rect; float4 color; };
            struct VOut { float4 pos [[position]]; float4 color; };
            vertex VOut vs_rect(uint vid [[vertex_id]], constant DrawArgs& a [[buffer(2)]]) {
                const float2 uv[6] = {
                    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
                    float2(1.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
                };
                float2 p = mix(a.rect.xy, a.rect.zw, uv[vid % 6]);
                VOut out;
                out.pos = float4(p, 0.0, 1.0);
                out.color = a.color;
                return out;
            }
            fragment float4 fs_rect(VOut in [[stage_in]]) {
                return in.color;
            }
        "#;
        let library = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(msl), None)
            .unwrap();
        let vs = library
            .newFunctionWithName(&NSString::from_str("vs_rect"))
            .unwrap();
        let fs = library
            .newFunctionWithName(&NSString::from_str("fs_rect"))
            .unwrap();
        let pso_desc = MTLRenderPipelineDescriptor::new();
        pso_desc.setVertexFunction(Some(&vs));
        pso_desc.setFragmentFunction(Some(&fs));
        // SAFETY: color attachment 0 is in range.
        unsafe {
            pso_desc
                .colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let mtl_pso = metal
            .dev
            .newRenderPipelineStateWithDescriptor_error(&pso_desc)
            .unwrap();
        let pipeline = RenderPipeline::test_msl(mtl_pso);

        const W: usize = 256;
        const H: usize = 64;
        const ROW_PITCH: usize = W * 4;
        const PIXEL_BYTES: usize = ROW_PITCH * H;

        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, W, H);
        rt_desc.render_target = true;
        let rt_par = metal.create_texture(&rt_desc).unwrap();
        let rt_ser = metal.create_texture(&rt_desc).unwrap();
        let (read_par, ptr_par) = metal.host_buffer(PIXEL_BYTES).unwrap();
        let (read_ser, ptr_ser) = metal.host_buffer(PIXEL_BYTES).unwrap();

        let queue = metal.create_queue().unwrap();
        queue.1.set(true);
        let fence = metal.create_fence(0).unwrap();

        // Build 300 draws (>= PARALLEL_RENDER_MIN_DRAWS = 256):
        // Draws 0..256 fill distinct 8x8 tiles across the 256x64 target;
        // Draws 256..300 intentionally overdraw the center (64..192, 16..48) in strict painter's
        // order with varying scissors so draw 299's exact color MUST win at the center!
        let make_draws = || -> Vec<Draw<'_, Metal>> {
            let mut draws = Vec::with_capacity(300);
            for i in 0..300usize {
                let (rect, color, scissor) = if i < 256 {
                    let tx = (i % 32) as f32;
                    let ty = (i / 32) as f32;
                    let x0 = (tx / 32.0) * 2.0 - 1.0;
                    let x1 = ((tx + 1.0) / 32.0) * 2.0 - 1.0;
                    let y0 = (ty / 8.0) * 2.0 - 1.0;
                    let y1 = ((ty + 1.0) / 8.0) * 2.0 - 1.0;
                    let r = ((i * 7 + 13) & 0xff) as f32 / 255.0;
                    let g = ((i * 19 + 37) & 0xff) as f32 / 255.0;
                    let b = ((i * 43 + 71) & 0xff) as f32 / 255.0;
                    ([x0, y0, x1, y1], [r, g, b, 1.0], None)
                } else {
                    let step = (i - 256) as f32 / 44.0;
                    let r = ((i * 11 + 5) & 0xff) as f32 / 255.0;
                    let g = ((i * 23 + 17) & 0xff) as f32 / 255.0;
                    let b = ((i * 31 + 29) & 0xff) as f32 / 255.0;
                    (
                        [-0.5 + step * 0.05, -0.5, 0.5, 0.5],
                        [r, g, b, 1.0],
                        Some([64, 16, 192, 48]),
                    )
                };
                let mut root = Vec::with_capacity(32);
                for f in rect.into_iter().chain(color) {
                    root.extend_from_slice(&f.to_le_bytes());
                }
                draws.push(Draw {
                    pipeline: &pipeline,
                    root: RootArgs(root),
                    fragment_root: None,
                    object_root: None,
                    resources: Vec::new(),
                    heaps: Heaps { resource: None, sampler: None },
                    heap_access: HeapAccess::default(),
                    vertex_buffers: Vec::new(),
                    index_buffer: None,
                    topology: Topology::Triangles,
                    state: DrawState {
                        viewport: Some(Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: W as f32,
                            height: H as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }),
                        scissor,
                        ..DrawState::default()
                    },
                    call: DrawCall::Arrays {
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: None,
                    count: None,
                });
            }
            draws
        };

        // 1. Parallel path: single render pass with 300 draws (>= 256) -> MTLParallelRenderCommandEncoder,
        //    followed by a blit readback pass verifying fence update ordering after parallel render.
        let passes_par = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt_par,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: make_draws(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                src: &rt_par,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [W, H, 1],
                dst: (&read_par, ptr_par),
                len: PIXEL_BYTES,
                row_pitch: ROW_PITCH,
                slice_pitch: PIXEL_BYTES,
            }]),
        ];
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[],
                    passes: &passes_par,
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5000));

        // 2. Serial reference: split the same 300 draws into two 150-draw serial passes (< 256 each)
        //    so each uses a standard single MTLRenderCommandEncoder with identical draw order.
        let mut all_ser = make_draws();
        let second_half = all_ser.split_off(150);
        let passes_ser = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt_ser,
                    clear: Some([0.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: all_ser,
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &rt_ser,
                    clear: None,
                }],
                depth: None,
                draws: second_half,
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
                src: &rt_ser,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [W, H, 1],
                dst: (&read_ser, ptr_ser),
                len: PIXEL_BYTES,
                row_pitch: ROW_PITCH,
                slice_pitch: PIXEL_BYTES,
            }]),
        ];
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[],
                    passes: &passes_ser,
                    signals: &[(&fence, 2)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 2, 5000));

        // SAFETY: both GPU submissions completed (`fence` reached 2).
        let px_par = unsafe { std::slice::from_raw_parts(ptr_par, PIXEL_BYTES) };
        let px_ser = unsafe { std::slice::from_raw_parts(ptr_ser, PIXEL_BYTES) };
        assert_eq!(
            px_par, px_ser,
            "MTLParallelRenderCommandEncoder output must match serial single-encoder pixels bit-for-bit"
        );
        // Verify the center overdraw pixel (128, 32) holds draw 299's exact RGBA color.
        let center_off = (32 * W + 128) * 4;
        assert_eq!(
            &px_par[center_off..center_off + 4],
            &[((299 * 11 + 5) & 0xff) as u8, ((299 * 23 + 17) & 0xff) as u8, ((299 * 31 + 29) & 0xff) as u8, 255],
            "last draw must win painter's-order overdraw across subordinate encoders"
        );
    }

    #[test]
    fn error_handler_signals_shared_event_and_queue_tracks_in_flight_cbs() {
        use crate::backend::ComputeBackend;
        use crate::metal::Metal;
        use crate::resources::{BlitOp, GraphicsBackend, Pass, PassSubmission};
        use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let queue = metal.create_queue().unwrap();
        queue.1.set(true);
        assert_eq!(queue.in_flight_cbs(), 0);

        let (buf, ptr) = metal.host_buffer(256).unwrap();
        let gate_fence = metal.create_fence(0).unwrap();
        let done_fence = metal.create_fence(0).unwrap();

        // 1. Submit a CB waiting on `gate_fence = 1` so it stays in flight while we inspect `in_flight_cbs`.
        let fill = [Pass::Blit(vec![BlitOp::Fill { dst: (&buf, ptr), len: 64, value: 0x5A }])];
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[(&gate_fence, 1)],
                    passes: &fill,
                    signals: &[(&done_fence, 1)],
                },
            )
            .unwrap();
        assert_eq!(
            queue.in_flight_cbs(),
            1,
            "committed ordered CB waiting on gate fence must count as 1 in-flight CB"
        );

        // Release `gate_fence` so the CB completes cleanly and `in_flight_cbs` drops to 0.
        metal.signal(&gate_fence, 1);
        assert!(metal.wait(&done_fence, 1, 5000));
        // Poll briefly for queue.2 order event (encoded right before done_fence on the same CB).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while queue.in_flight_cbs() != 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(queue.in_flight_cbs(), 0);

        // 1b. Unordered queue (`queue.1 == false`) must also report accurate in-flight CB count
        //     via `FLIGHTS` (so W3-03's `queue_in_flight <= 2` guard never sees a false 0).
        let umetal = metal.with_residency_sets(false);
        let uqueue = umetal.create_queue().unwrap();
        assert!(!uqueue.1.get());
        assert_eq!(uqueue.in_flight_cbs(), 0);
        let ugate = umetal.create_fence(0).unwrap();
        let udone = umetal.create_fence(0).unwrap();
        umetal
            .submit_passes(
                &uqueue,
                &PassSubmission {
                    waits: &[(&ugate, 1)],
                    passes: &fill,
                    signals: &[(&udone, 1)],
                },
            )
            .unwrap();
        assert_eq!(
            uqueue.in_flight_cbs(),
            1,
            "committed unordered CB waiting on gate fence must count as 1 in-flight CB"
        );
        umetal.signal(&ugate, 1);
        assert!(umetal.wait(&udone, 1, 5000));
        let udeadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while uqueue.in_flight_cbs() != 0 && std::time::Instant::now() < udeadline {
            std::thread::yield_now();
        }
        assert_eq!(uqueue.in_flight_cbs(), 0);
        let metal = umetal;

        // 2. Verify error-safe completion handler & downstream consumer unblock:
        //    Attach `attach_error_signal_handler` to a CB and verify a normal CB does NOT spuriously
        //    fire the CPU error recovery, while `signal_events_cpu` (invoked on CB error/abort)
        //    immediately unblocks a downstream consumer CB waiting via `encodeWaitForEvent`.
        let ev = metal.dev.newSharedEvent().unwrap();
        assert_eq!(ev.signaledValue(), 0);
        let ok_cb = queue.0.commandBuffer().unwrap();
        attach_error_signal_handler(&ok_cb, vec![(ev.clone(), 42)]);
        ok_cb.commit();
        ok_cb.waitUntilCompleted();
        assert!(!cb_failed(&ok_cb));
        assert_eq!(
            ev.signaledValue(),
            0,
            "completed-without-error CB must not trigger CPU error event recovery"
        );

        // Enqueue a consumer CB waiting on `ev == 42`; simulate producer CB error recovery via
        // `signal_events_cpu` (monotonic, idempotent) and verify consumer completes immediately
        // instead of hanging until Metal's 5s timeout.
        let consumer_cb = queue.0.commandBuffer().unwrap();
        consumer_cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), 42);
        consumer_cb.commit();
        signal_events_cpu(&[(ev.clone(), 42)]);
        assert_eq!(ev.signaledValue(), 42);
        // Never lowers an already-higher value.
        signal_events_cpu(&[(ev.clone(), 10)]);
        assert_eq!(ev.signaledValue(), 42);
        let t0 = std::time::Instant::now();
        consumer_cb.waitUntilCompleted();
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "consumer CB should unblock immediately after error event recovery"
        );
        assert!(!cb_failed(&consumer_cb));
    }

    #[test]
    fn queue_reorder_restores_strict_fifo_and_cache_padding_aligns_128() {
        assert_eq!(std::mem::align_of::<CachePaddedAtomicU64>(), 128);
        let seq = CachePaddedAtomicU64::new(0);
        assert_eq!(seq.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(seq.0.load(std::sync::atomic::Ordering::Relaxed), 1);

        let mut reorder = QueueReorder::<u64>::new();
        reorder.insert(2, 200);
        reorder.insert(0, 100);
        assert_eq!(reorder.pop_ready(), Some(100));
        assert_eq!(reorder.pop_ready(), None);
        assert_eq!(reorder.next_seq(), 1);
        reorder.insert(3, 300);
        reorder.insert(1, 150);
        assert_eq!(reorder.pop_ready(), Some(150));
        assert_eq!(reorder.pop_ready(), Some(200));
        assert_eq!(reorder.pop_ready(), Some(300));
        assert_eq!(reorder.pop_ready(), None);
        assert_eq!(reorder.next_seq(), 4);

        // Verify `ReorderCommitQueue` drains out-of-order parallel completions in strict FIFO
        // order without blocking workers that finish ahead of earlier chunks.
        let commit_q = std::sync::Arc::new(ReorderCommitQueue::<u64>::new());
        let committed = std::sync::Arc::new(Mutex::new(Vec::<u64>::new()));
        std::thread::scope(|s| {
            for seq in (0u64..8).rev() {
                let q = std::sync::Arc::clone(&commit_q);
                let out = std::sync::Arc::clone(&committed);
                s.spawn(move || {
                    std::thread::sleep(std::time::Duration::from_micros((7 - seq) * 50));
                    q.push_and_drain(seq, seq * 10, |val| {
                        out.lock().unwrap().push(val);
                    });
                });
            }
        });
        assert_eq!(*committed.lock().unwrap(), vec![0, 10, 20, 30, 40, 50, 60, 70]);
    }

    #[test]
    fn guest_parallel_eligibility_and_chunk_zero_ordering() {
        use crate::backend::{BarrierBefore, ComputeBackend, Dispatch, HeapAccess, HeapRange, Heaps, RootArgs};
        use crate::metal::{Metal, Pipeline};
        use crate::resources::{BlitOp, GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend};
        use baremetal_backend::guest_descriptor::{
            GuestCompactEntry, GuestCompactJob, buffer_dword3, buffer_words,
        };
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let mut metal = metal.with_residency_sets(true);
        if !metal.residency_sets() {
            return;
        }
        metal.passes_per_buffer = None;
        // Compute kernel: reads uint32 array at descriptor slot 0 (`src`, populated by GPU guest
        // descriptor translation!), writes `src[i] + 1` to descriptor slot 1 (`dst`).
        let src = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Entry { ulong gpu; ulong tex; ulong meta; };
            struct Args { uint count; };
            kernel void inc_step(
                device const Entry* heap [[buffer(0)]],
                constant Args& args [[buffer(2)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid >= args.count) return;
                device const uint* s = (device const uint*)heap[0].gpu;
                device uint* d = (device uint*)heap[1].gpu;
                d[tid] = s[tid] + 1u;
            }
        "#;
        let library = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), None)
            .unwrap();
        let func = library
            .newFunctionWithName(&NSString::from_str("inc_step"))
            .unwrap();
        let pso = Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&func)
                .unwrap(),
            None,
            true,
            false,
            None,
        );

        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        queue.1.set(true);

        const N: usize = 64;
        const BYTES: usize = N * 4;
        const PAGE: usize = 1 << 16;
        const FIRST: u32 = 8;
        let (buf_a, ptr_a) = metal.host_buffer(PAGE).unwrap();
        let (buf_b, ptr_b) = metal.host_buffer(PAGE).unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        let pair = FIRST + 2;
        // Write pool view at `pair` and destination at slot 1; slot 0 is populated by GPU guest pass!
        metal.write_buffer(&heap, pair as usize, &buf_a, ptr_a, PAGE as u32);
        metal.write_buffer(&heap, 1, &buf_b, ptr_b, BYTES as u32);

        let (table, table_ptr) = metal.host_buffer((4096 + 8192 + 4) * 4).unwrap();
        // SAFETY: `table` holds L1 (`L1[0] = 1`), null block 0, and block 1 entry 1 mapping
        // non-zero VA `0x1_0000` -> `pair` offset 0.
        unsafe {
            std::ptr::write_bytes(table_ptr, 0, (4096 + 8192 + 4) * 4);
            table_ptr.cast::<u32>().write(1);
            let at = 4096 + 2 * ((1usize << 12) | 1);
            table_ptr.cast::<u32>().add(at).write(pair);
            table_ptr.cast::<u32>().add(at + 1).write(0x1_0000);
        }
        let src_v = buffer_words(0x1_0000, 0, BYTES as u32, buffer_dword3(true));
        let stage_guest = || {
            let fallbacks = metal.translate_guest_compact(
                &heap,
                &GuestCompactJob {
                    entries: &[GuestCompactEntry { index: 0, v: src_v }],
                    max_index: 0,
                    table: Some(&table),
                    pairs_first: FIRST,
                    addresses: None,
                    strides: None,
                },
            );
            assert!(fallbacks.is_empty());
        };
        stage_guest();

        let ranges = [
            HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: true, fragment: false, pool_pairs: false },
        ];
        let mk_dispatch = || Dispatch {
            pipeline: &pso,
            root: RootArgs((N as u32).to_le_bytes().to_vec()),
            resources: vec![&buf_a, &buf_b],
            heaps: Heaps {
                resource: Some(&heap),
                sampler: None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                ranges: &ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                unbounded_buffers: false,
                va_aliases: false,
                reads_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [N, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Title,
        };
        // Small submissions stay on a single CB even with guest parallelism enabled.
        let d_batch: Vec<_> = (0..12).map(|_| mk_dispatch()).collect();
        let passes = [
            Pass::Blit(vec![BlitOp::Fill { dst: (&buf_a, ptr_a), len: BYTES, value: 0x05 }]),
            Pass::Compute(&d_batch),
            Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_a, ptr_a), len: BYTES }]),
            Pass::Compute(&d_batch),
            Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_a, ptr_a), len: BYTES }]),
            Pass::Compute(&d_batch),
            Pass::Blit(vec![BlitOp::Copy { src: (&buf_b, ptr_b), dst: (&buf_a, ptr_a), len: BYTES }]),
            Pass::Compute(&d_batch),
        ];

        let work = PassSubmission { waits: &[], passes: &passes, signals: &[(&fence, 1)] };
        let committed_before = metal.committed.get();
        assert!(metal.try_submit_guest_parallel_for_test(&queue, &work).is_none());
        metal.submit_passes(&queue, &work).unwrap();
        let committed_delta = metal.committed.get() - committed_before;
        assert_eq!(
            committed_delta, 1,
            "guest-bearing submission must stay single-CB (got {committed_delta})"
        );
        assert!(metal.wait(&fence, 1, 5000));
        // SAFETY: GPU finished (`fence` reached 1); `ptr_b` holds `N` u32s.
        let out = unsafe { std::slice::from_raw_parts(ptr_b.cast::<u32>(), N) };
        // Initial fill 0x05050505 + 4 passes of (+1) (each batch overwrites dst = src + 1).
        assert_eq!(out, &vec![0x0505_0505u32 + 4; N]);

        // 2. Unordered queue (`queue.1 == false`, e.g. 24 GB heap residency mode) MUST NOT split
        //    or bump `queue.3` even when `guest` is empty.
        let unordered_q = metal.create_queue().unwrap();
        unordered_q.1.set(false);
        assert!(!unordered_q.1.get());
        let fence2 = metal.create_fence(0).unwrap();
        let before_unord = metal.committed.get();
        metal
            .submit_passes(
                &unordered_q,
                &PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: &[(&fence2, 1)],
                },
            )
            .unwrap();
        assert_eq!(metal.committed.get() - before_unord, 1);
        assert_eq!(unordered_q.3.get(), 0, "unordered queue must keep queue.3 == 0");
        assert!(metal.wait(&fence2, 1, 5000));
        // SAFETY: GPU finished (`fence2` reached 1); `ptr_b` holds `N` u32s.
        let out2 = unsafe { std::slice::from_raw_parts(ptr_b.cast::<u32>(), N) };
        assert_eq!(out2, &vec![0x0505_0505u32 + 4; N]);

        // Start with a valid stale descriptor so the first compute pass must see the
        // chunk 0 guest update to read buf_a. Each subsequent pass consumes the last result.
        metal.write_buffer(&heap, 0, &buf_b, ptr_b, BYTES as u32);
        stage_guest();
        let heavy: Vec<_> = (0..64).map(|_| mk_dispatch()).collect();
        let short = [Pass::Compute(&heavy), Pass::Compute(&heavy), Pass::Compute(&heavy)];
        let short_work = PassSubmission { waits: &[], passes: &short, signals: &[] };
        assert!(metal.try_submit_guest_parallel_for_test(&queue, &short_work).is_none());

        let copy_back = || Pass::Blit(vec![BlitOp::Copy {
            src: (&buf_b, ptr_b),
            dst: (&buf_a, ptr_a),
            len: BYTES,
        }]);
        let mut large = [
            Pass::Compute(&heavy[..31]),
            copy_back(),
            Pass::Compute(&heavy[..32]),
            copy_back(),
            Pass::Compute(&heavy[..32]),
            copy_back(),
            Pass::Compute(&heavy[..32]),
        ];
        let below_threshold = PassSubmission { waits: &[], passes: &large, signals: &[] };
        assert!(metal.try_submit_guest_parallel_for_test(&queue, &below_threshold).is_none());
        large[0] = Pass::Compute(&heavy[..32]);

        // Release the submission wait and previous queue ticket in both orders.
        for (run, release_queue_first) in [false, true].into_iter().enumerate() {
            if run > 0 {
                metal.write_buffer(&heap, 0, &buf_b, ptr_b, BYTES as u32);
                stage_guest();
            }
            let base = queue.3.get() + 1;
            queue.3.set(base);
            let gate = metal.create_fence(0).unwrap();
            let value = 2 + run as u64;
            let work = PassSubmission {
                waits: &[(&gate, 1)],
                passes: &large,
                signals: &[(&fence, value)],
            };
            let before_parallel = metal.committed.get();
            let result = metal.try_submit_guest_parallel_for_test(&queue, &work);
            let release_queue = || queue.2.setSignaledValue(queue.2.signaledValue().max(base));
            let release_submission = || metal.signal(&gate, 1);
            let blocked = if release_queue_first {
                release_queue();
                let blocked = !metal.wait(&fence, value, 20);
                release_submission();
                blocked
            } else {
                release_submission();
                let blocked = !metal.wait(&fence, value, 20);
                release_queue();
                blocked
            };

            result.expect("128 dispatches should split across command buffers").unwrap();
            assert!(metal.wait(&fence, value, 5000));
            assert!(blocked);
            let chunks = metal.committed.get() - before_parallel;
            assert!(chunks >= 2);
            assert_eq!(queue.3.get(), base + chunks);
            assert_eq!(queue.2.signaledValue(), base + chunks);
            // SAFETY: the last chunk signaled the fence after all readback writes.
            let out = unsafe { std::slice::from_raw_parts(ptr_b.cast::<u32>(), N) };
            assert_eq!(out, &[0x0505_0505u32 + 7 + 3 * run as u32; N]);
        }
    }

    #[test]
    fn encode_worker_pool_with_threads_reuses_persistent_threads() {
        let mut pool = EncodeWorkerPool::new(MTLResourceOptions::StorageModeShared);
        let mut ids_first = [std::thread::current().id(); 3];
        let mut ids_second = [std::thread::current().id(); 3];
        pool.with_threads(|threads| {
            let jobs: Vec<_> = ids_first
                .iter_mut()
                .map(|slot| move || *slot = std::thread::current().id())
                .collect();
            threads.dispatch(jobs, || {});
        });
        pool.with_threads(|threads| {
            let jobs: Vec<_> = ids_second
                .iter_mut()
                .map(|slot| move || *slot = std::thread::current().id())
                .collect();
            threads.dispatch(jobs, || {});
        });
        assert_eq!(ids_first, ids_second);
        for id in ids_first {
            assert_ne!(id, std::thread::current().id());
        }

        // A panicking worker does not deadlock the coordinator, and pre-filled Err slots surface
        // the panic instead of silently succeeding.
        let mut outcomes: [Result<u64, &'static str>; 2] = [Err("panicked"), Err("panicked")];
        pool.with_threads(|threads| {
            let jobs: Vec<_> = outcomes
                .iter_mut()
                .enumerate()
                .map(|(idx, slot)| {
                    move || {
                        if idx == 0 {
                            panic!("synthetic worker panic");
                        }
                        *slot = Ok(42);
                    }
                })
                .collect();
            threads.dispatch(jobs, || {});
        });
        assert_eq!(outcomes, [Err("panicked"), Ok(42)]);
    }
}
