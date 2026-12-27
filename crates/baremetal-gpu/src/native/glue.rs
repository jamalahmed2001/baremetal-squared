//! The one native host the title-facing objects call on macOS: `queue.rs`, `fence.rs`, `list.rs`,
//! `descriptor.rs` and `resource.rs` forward to the functions here (the same call sites that go to
//! `crate::host` on Windows).
//!
//! Threads. The title calls from many threads; the backend's objects and the `Rc`s inside
//! [`Title`] are not thread safe, so everything that touches them runs under one lock (`TITLE`),
//! taken before a list's own lock when both are needed. Plain scalar list updates use only the
//! list lock; operations that clone/drop shared `Rc`s still require TITLE. Lists are dropped under
//! it. The GPU never waits on the lock: submissions are asynchronous, and a timer thread moves held
//! work and fence values along.

use super::dispatch_how::How;
use super::fence_access;
use super::memory::{PoolObserver, PoolTable};
use super::pipeline_trace::{self, Skip, Work};
use super::state::Graphics;
use super::title::{why, Guessed, Pipe, TargetFormats, Title, TitleList, Wait};
use crate::object::This;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use baremetal_backend::resources::{HeapKind};
use baremetal_metal::frame_time::{self, Metric, Timer};
use baremetal_metal::metal::Metal;

pub type MetalTitle = Title<Metal>;
pub type MetalList = TitleList<Metal>;

struct Shared(MetalTitle, TitleDeferScratch);
// SAFETY: every access to the title's `Rc`s and Objective-C objects is under `TITLE`.
unsafe impl Send for Shared {}

static TITLE: Mutex<Option<Shared>> = Mutex::new(None);
static TITLE_READY: AtomicBool = AtomicBool::new(false);
static TITLE_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static REFRESH_DEFERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SUBMIT_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
static SUBMIT_PACING: AtomicBool = AtomicBool::new(false);
/// Guest threads currently blocked in [`fence_wait`]: disables timer/offlock pump deferral.
static ACTIVE_FENCE_WAITERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// Bounds pre-lock `SubmitHandoff` timer skips to at most one tick between actual pumps (#721).
static TIMER_PRELOCK_YIELDED: AtomicBool = AtomicBool::new(false);
static TIMER_PENDING: AtomicBool = AtomicBool::new(true);
/// Held queues / fills need `pump()` — timer must take `TITLE` on the short poll.
static TIMER_PUMP_NEEDED: AtomicBool = AtomicBool::new(false);
/// Guest fence waits or copy-back pending — fence sync must stay timely.
static TIMER_FENCE_WAIT: AtomicBool = AtomicBool::new(false);
static TIMER_LAST_FENCE_NS: AtomicU64 = AtomicU64::new(0);
static REFRESH_DUE: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);
static POOLS: OnceLock<Arc<PoolTable>> = OnceLock::new();

/// The table of the title's memory pools. Feed it through [`pool_observer`].
pub fn pools() -> &'static Arc<PoolTable> {
    POOLS.get_or_init(Default::default)
}

/// What `baremetal_hle`'s physical-memory observer forwards its four calls to
/// (`pool_created`, `pool_released`, `mapped`, `unmapped`): a plain handle on the pool table the
/// native host reads, safe to call from any title thread, before or after the GPU exists.
pub fn pool_observer() -> Arc<dyn PoolObserver> {
    pools().clone()
}

/// Called with the event handle (as the title gave it) when a fence a title waits on with
/// `SetEventOnCompletion` is reached. The runtime sets it; without one, events are not signalled.
static EVENT_HOOK: OnceLock<fn(usize)> = OnceLock::new();

pub fn set_event_hook(hook: fn(usize)) {
    let _ = EVENT_HOOK.set(hook);
}

pub(crate) fn signal_event(event: usize) {
    if let Some(hook) = EVENT_HOOK.get() {
        hook(event);
    }
}

struct TitleGuard {
    guard: Option<std::sync::MutexGuard<'static, Option<Shared>>>,
    held: Option<frame_time::LockTiming>,
    kind: Metric,
    /// Nanoseconds of `held` spent draining the queues, billed to their own counters, not `kind`.
    drained: u64,
}

thread_local! {
    static CURRENT_TITLE_GUARD: std::cell::Cell<*mut TitleGuard> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
}

struct CurrentTitleGuardReset;
impl Drop for CurrentTitleGuardReset {
    fn drop(&mut self) {
        CURRENT_TITLE_GUARD.with(|c| c.set(std::ptr::null_mut()));
    }
}

impl TitleGuard {
    /// Release TITLE without Drop side-effects (no refresh / deferred drain), run `f`, re-take.
    /// PREP_GATE blocks other `with_title` takes; mid-submit drain skipped.
    fn unlock_while<R>(&mut self, f: impl FnOnce() -> R) -> R {
        super::offlock_prep::gate_enter();
        CURRENT_TITLE_GUARD.with(|c| c.set(std::ptr::null_mut()));
        let kind = self.kind;
        if let Some(held) = self.held.take() {
            frame_time::lock_released(held, kind, self.drained);
        }
        self.drained = 0;
        drop(self.guard.take());
        let r = f();
        let waiting = frame_time::start();
        let guard = TITLE.lock().unwrap_or_else(|e| e.into_inner());
        self.held = waiting.map(|waiting| frame_time::lock_acquired(waiting, kind));
        self.guard = Some(guard);
        CURRENT_TITLE_GUARD.with(|c| c.set(std::ptr::from_mut(self)));
        self.drain_retired();
        // Do not drain `RESOURCE_HANDOFF` mid-call: callers (e.g. `Heap::commit_set_mode` -> `async_encode::drain`) may hold `RefCell` borrows into `Heap.dense`.
        super::offlock_prep::gate_leave();
        r
    }

    /// Drains retired command lists (`list_local`), billing the time to `DrainRetired` instead of
    /// whichever kind locked.
    fn drain_retired(&mut self) {
        let started = frame_time::start();
        super::list_local::drain_retired();
        if let Some(started) = started {
            let ns = started.elapsed().as_nanos() as u64;
            self.drained += ns;
            frame_time::count(Metric::DrainRetired, ns);
        }
    }

    /// Drains queued off-lock resource lifecycle handoffs (`RESOURCE_HANDOFF`) into `Title` before
    /// any caller inspects or mutates host state.
    fn drain_resources(&mut self) {
        if !RESOURCE_HANDOFF_ANY.load(Ordering::Acquire) {
            return;
        }
        if let Some(Shared(t, scratch)) = self.as_mut() {
            drain_resource_handoff(t, &mut scratch.resource_buf);
        }
    }

    /// Drains deferred descriptor mirrors at explicit submit / heap-release / present boundaries,
    /// billing the time to `DrainDeferred` (and `Drain`) instead of `self.kind`.
    fn drain_deferred(&mut self, prepared: Option<&mut PreparedDrain>) {
        let has_prepared = prepared.as_ref().is_some_and(|p| p.batch.is_some());
        if !has_prepared && !DEFERRED_ANY.load(Ordering::Acquire) {
            return;
        }
        let started = frame_time::start();
        if let Some(Shared(t, scratch)) = self.as_mut() {
            let _drain = Timer::new(Metric::Drain);
            if let Some(slot) = prepared
                && let Some(batch) = slot.batch.as_mut()
            {
                apply_prepared_deferred(t, scratch, &mut batch.ops, batch.total_ops, batch.skipped);
            }
            if DEFERRED_ANY.load(Ordering::Acquire) {
                drain_deferred_in(t, scratch);
            }
        }
        if let Some(started) = started {
            let ns = started.elapsed().as_nanos() as u64;
            self.drained += ns;
            frame_time::count(Metric::DrainDeferred, ns);
        }
    }

    fn may_reclaim_memory(&self) -> bool {
        if ON_SUBMIT_THREAD.with(|on| on.get()) {
            return false;
        }
        // Only genuine title D3D12 threads may drop deferred `RawMemory`, since `XMemFree` can
        // invoke a title hook (never run on the background timer thread or the Cocoa UI thread).
        matches!(
            self.kind,
            Metric::HoldSubmit
                | Metric::HoldResource
                | Metric::HoldList
                | Metric::HoldListTargets
                | Metric::HoldListClearRtv
                | Metric::HoldListClearDsv
                | Metric::HoldListCopyResource
                | Metric::HoldListCopyRegion
                | Metric::HoldFence
                | Metric::HoldMirror
                | Metric::HoldSync
        )
    }
}

/// Run `f` with TITLE unlocked when OFFLOCK_PREP or `BAREMETAL_TITLE_SPLIT=1` is on and this
/// thread holds TITLE. Flag-off matches base: `f` runs inline with TITLE still held.
pub(crate) fn with_title_unlocked<R>(f: impl FnOnce() -> R) -> R {
    if !super::offlock_prep::unlock_enabled() {
        return f();
    }
    CURRENT_TITLE_GUARD.with(|cell| {
        let p = cell.get();
        if p.is_null() {
            return f();
        }
        // SAFETY: set only for the live with_title_untraced stack frame on this thread.
        unsafe { (*p).unlock_while(f) }
    })
}

impl std::ops::Deref for TitleGuard {
    type Target = Option<Shared>;

    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().expect("live TITLE guard")
    }
}

impl std::ops::DerefMut for TitleGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.as_mut().expect("live TITLE guard")
    }
}

/// `BAREMETAL_LIST_TARGETS_LOCAL` (#167). Recording targets, clears and `DREW` off `TITLE` is
/// always on here (`list_local::try_targets`, `defer_drew`); the switch keeps only the skipped
/// refresh on sync and submit lock drops.
fn list_targets_local() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::LIST_TARGETS_LOCAL)
}

impl Drop for TitleGuard {
    fn drop(&mut self) {
        self.drain_retired();
        let may_reclaim = self.may_reclaim_memory();
        let mut ready_memory = Vec::new();
        let mut wake_timer = false;
        let mut offlock_refresh = false;
        if let Some(guard) = self.guard.as_mut() {
            if !std::thread::panicking()
                && REFRESH_DUE.load(Ordering::Acquire)
                // BAREMETAL_LIST_TARGETS_LOCAL (#167): a sync or submit hold leaves the refresh to
                // the next lock drop.
                && !(matches!(self.kind, Metric::HoldSync | Metric::HoldSubmit) && list_targets_local())
                && let Some(t) = guard.as_mut()
            {
                let all_fences_pending = super::fence_access::timer_pump_all_fences_pending();
                let no_pump_needed = !t.0.timer_pump_needed() || all_fences_pending;
                if super::pump_offlock::should_defer() {
                    // Publish completed fence values before unlock (<5 us, no pump/remirror) so
                    // fence waiters never starve while heavy `pump()` is deferred or coalesced.
                    publish_completed_fences(&mut t.0);
                    let _ = REFRESH_DUE.swap(false, Ordering::AcqRel);
                    REFRESH_DEFERS.store(0, Ordering::Release);
                    let coalescing = super::pump_offlock::coalesce_active();
                    if !no_pump_needed || coalescing {
                        super::pump_offlock::mark_deferred();
                    }
                    offlock_refresh = !no_pump_needed && !coalescing;
                } else {
                    const MAX_CONSECUTIVE_DEFERS: u32 = 4;
                    if no_pump_needed {
                        // No held work can run right now: publish completed fences (<50 us) and
                        // clear `REFRESH_DUE` without running `pump()`.
                        publish_completed_fences(&mut t.0);
                        let _ = REFRESH_DUE.swap(false, Ordering::AcqRel);
                        REFRESH_DEFERS.store(0, Ordering::Release);
                    } else if ACTIVE_FENCE_WAITERS.load(Ordering::Acquire) == 0
                        && (TITLE_WAITERS.load(Ordering::Acquire) > 0
                            || (submit_worker_active()
                                && !matches!(self.kind, Metric::HoldTimer | Metric::HoldSubmit)))
                        && REFRESH_DEFERS.fetch_add(1, Ordering::AcqRel) < MAX_CONSECUTIVE_DEFERS
                    {
                        // Cooperative yield (bounded to avoid starvation): publish completed fence
                        // values now and defer heavy `pump()` work for up to 4 contended or
                        // mid-submit lock drops so guest CPU threads are not hijacked for 15-20 ms.
                        publish_completed_fences(&mut t.0);
                        wake_timer = true;
                    } else if REFRESH_DUE.swap(false, Ordering::AcqRel) {
                        REFRESH_DEFERS.store(0, Ordering::Release);
                        frame_time::count(Metric::TimerTicks, 1);
                        refresh(&mut t.0);
                    }
                }
            }
            if !std::thread::panicking()
                && may_reclaim
                && let Some(t) = guard.as_mut()
            {
                ready_memory = t.0.host.take_ready_memory();
            }
            if let Some(t) = guard.as_ref() {
                t.0.publish_fence_access();
            }
            super::fence_access::publish_timer_pump_heads(guard.as_ref().map(|t| &t.0));
            let pending = guard.as_ref().is_some_and(|t| t.0.timer_needed());
            TIMER_PENDING.store(pending, Ordering::Release);
            if let Some(t) = guard.as_ref() {
                TIMER_PUMP_NEEDED.store(t.0.timer_pump_needed(), Ordering::Release);
                TIMER_FENCE_WAIT.store(t.0.timer_fence_wait_needed(), Ordering::Release);
            } else {
                TIMER_PUMP_NEEDED.store(false, Ordering::Release);
                TIMER_FENCE_WAIT.store(false, Ordering::Release);
            }
            if super::timer_wake::enabled() {
                wake_timer |= super::timer_wake::publish(
                    pending,
                    guard.as_ref().is_some_and(|t| t.0.timer_poll_needed()),
                );
            }
        }
        if let Some(held) = self.held.take() {
            frame_time::lock_released(held, self.kind, self.drained);
        }
        // Unlock `TITLE` before dropping deferred host memory (`XMemFree` must never run under
        // `TITLE`).
        drop(self.guard.take());
        if offlock_refresh {
            flush_deferred_pump();
        }
        if wake_timer {
            super::timer_wake::wake();
        }
        drop(ready_memory);
    }
}

/// After TITLE unlock: run one deferred `refresh` under HoldTimer when uncontended, unless
/// `submit_now` coalesce still holds the bit for the submit boundary. Never blocks a title thread
/// on a contended `TITLE`: re-arms `REFRESH_DUE` and wakes the timer so the active holder services it.
fn with_guard_current<R>(guard: &mut TitleGuard, f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    CURRENT_TITLE_GUARD.with(|cell| {
        cell.set(std::ptr::from_mut(guard));
        let _reset = CurrentTitleGuardReset;
        guard.as_mut().map(|t| f(&mut t.0))
    })
}

fn publish_fences_offlock_and_note() -> fence_access::OfflockPublish {
    let out = fence_access::publish_completed_fences_offlock();
    if out != fence_access::OfflockPublish::FallbackLocked {
        note_timer_fence_sync();
    }
    out
}

fn flush_deferred_pump() {
    if !super::pump_offlock::take_deferred_for_flush() {
        return;
    }
    let submit_active = submit_worker_active();
    if super::pump_offlock::should_defer_flush(
        TITLE_WAITERS.load(Ordering::Acquire),
        submit_active,
        ACTIVE_FENCE_WAITERS.load(Ordering::Acquire),
    ) {
        let _ = publish_fences_offlock_and_note();
        if !submit_active {
            REFRESH_DUE.store(true, Ordering::Release);
        }
        super::timer_wake::wake();
        return;
    }
    struct LeaveFlush;
    impl Drop for LeaveFlush {
        fn drop(&mut self) { super::pump_offlock::leave_flush(); }
    }
    super::pump_offlock::enter_flush();
    let _leave = LeaveFlush;
    let Some(mut guard) = try_lock_kind(Metric::HoldTimer) else {
        let _ = publish_fences_offlock_and_note();
        REFRESH_DUE.store(true, Ordering::Release);
        super::timer_wake::wake();
        return;
    };
    with_guard_current(&mut guard, |t| {
        let allow_pump = t.timer_pump_needed() && !fence_access::timer_pump_all_fences_pending();
        if allow_pump || t.timer_fence_wait_needed() || timer_fence_sync_due() {
            frame_time::count(Metric::TimerTicks, 1);
            refresh_with_mode(t, allow_pump);
        }
    });
}

/// Coalesce deferred offlock pumps for the duration of [`submit_now`].
struct SubmitPumpCoalesce(bool);
impl Drop for SubmitPumpCoalesce {
    fn drop(&mut self) {
        if self.0 {
            super::pump_offlock::end_coalesce();
            flush_deferred_pump();
        }
    }
}

fn lock(kind: Metric) -> TitleGuard {
    struct WaiterGuard;
    impl Drop for WaiterGuard {
        fn drop(&mut self) {
            TITLE_WAITERS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    // Re-check PREP_GATE after TITLE: a waiter that passed wait_gate() before prep re-entered
    // must release TITLE and wait, so no thread holds TITLE while an off-lock prep is active.
    let (guard, held) = loop {
        super::offlock_prep::wait_gate();
        let waiting = frame_time::start();
        let guard = match TITLE.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                TITLE_WAITERS.fetch_add(1, Ordering::AcqRel);
                let _waiter = WaiterGuard;
                TITLE.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        if !super::offlock_prep::gate_busy() {
            let held = waiting.map(|waiting| frame_time::lock_acquired(waiting, kind));
            break (guard, held);
        }
        drop(guard);
    };
    let mut guard = TitleGuard { guard: Some(guard), held, kind, drained: 0 };
    guard.drain_retired();
    guard.drain_resources();
    guard
}

/// Off-lock handoff for resource and pipeline lifecycle updates so device threads never block on
/// `TITLE` while `baremetal submit` holds it. Drained in strict FIFO order on every `TITLE`
/// acquisition before any closure sees `Title`.
enum ResourceOp {
    BufferCreated { key: usize, addr: u64, len: u64, own: bool },
    TextureCreated { key: usize, info: Box<super::textures::TextureInfo> },
    CreatedGpuOwned { key: usize },
    PipelineReleased { key: usize },
    ResourceReleased { key: usize },
    TextureCpuWritten { key: usize, unmapped: bool, was_pending_drew: bool },
}
// SAFETY: `TextureInfo::memory` is a guest virtual address moved by value and only read under
// `TITLE` (matching `Shared` and `Queued`).
unsafe impl Send for ResourceOp {}

static RESOURCE_HANDOFF: Mutex<Vec<ResourceOp>> = Mutex::new(Vec::new());
static RESOURCE_HANDOFF_ANY: AtomicBool = AtomicBool::new(false);

fn enqueue_resource_op(op: ResourceOp) {
    let mut q = RESOURCE_HANDOFF.lock().unwrap_or_else(|e| e.into_inner());
    q.push(op);
    RESOURCE_HANDOFF_ANY.store(true, Ordering::Release);
}

fn drain_resource_handoff(t: &mut MetalTitle, buf: &mut Vec<ResourceOp>) {
    buf.clear();
    {
        let mut q = RESOURCE_HANDOFF.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            RESOURCE_HANDOFF_ANY.store(false, Ordering::Release);
            return;
        }
        std::mem::swap(&mut *q, buf);
        RESOURCE_HANDOFF_ANY.store(false, Ordering::Release);
    }
    for op in buf.drain(..) {
        match op {
            ResourceOp::BufferCreated { key, addr, len, own } => {
                if own {
                    t.host.register_own_buffer(key, addr, len);
                } else {
                    t.host.register_buffer(key, addr, len);
                }
            }
            ResourceOp::TextureCreated { key, info } => {
                t.texture_created(key, *info);
            }
            ResourceOp::CreatedGpuOwned { key } => {
                t.gpu_owned_by_barrier(key);
            }
            ResourceOp::PipelineReleased { key } => {
                t.pipelines.remove(&key);
                t.rect_pipes.retain(|(k, _, _), _| *k != key);
                t.console_pipes.retain(|(k, _), _| *k != key);
                t.thread_pipes.remove(&key);
            }
            ResourceOp::ResourceReleased { key } => {
                t.host.release_resource(key);
                t.texture_released(key);
            }
            ResourceOp::TextureCpuWritten { key, unmapped, was_pending_drew } => {
                if was_pending_drew {
                    let _ = t.realize(key);
                    t.gpu_written(key);
                }
                t.cpu_wrote_texture(key, unmapped);
            }
        }
    }
}

/// `BAREMETAL_MIRROR_DEFER=0` disables off-lock queuing of device descriptor creations and copies
/// (#93, #182). By default, once [`TITLE`] is initialized, `Create*View`, `CreateSampler*` and
/// `CopyDescriptors*` do not acquire `TITLE`: creations capture their 12-byte record and any
/// placed/object realization value up front (so staging-slot reuse before drain cannot lose a
/// placed texture), non-heap creations that realize nothing return immediately, and the rest queue
/// into [`DEFERRED`] in write order. [`DEFERRED`] is drained only at explicit submission,
/// heap-release, and present boundaries (never by arbitrary `TitleGuard` locks), coalescing
/// overwritten heap slots through persistent per-heap dirty bitsets.
fn mirror_defer() -> bool {
    // Tests free their records as soon as they are done, without releasing a heap (which takes the
    // lock, and so drains the queue first): a mirror queued for one could read freed memory. Only
    // the tests of the queue itself defer, on their own threads.
    #[cfg(test)]
    {
        TEST_DEFER.with(|d| d.get())
    }
    #[cfg(not(test))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("BAREMETAL_MIRROR_DEFER").as_deref() != Ok("0"))
    }
}

#[cfg(test)]
thread_local! {
    static TEST_DEFER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Serializes `glue.rs` unit tests that share process-global [`TITLE`], [`DEFERRED`],
/// [`REFRESH_DUE`], or [`Title::covered_history`] across unlocked `TITLE` boundaries.
/// Never held by background `holder` threads that only acquire [`TITLE`].
#[cfg(test)]
static TITLE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
#[path = "fence_access_tests.rs"]
mod fence_access_tests;

#[derive(Clone, Copy)]
enum DeferredOp {
    Created {
        handle: u64,
        record: [u8; 12],
        realize: crate::descriptor::CreatedRealize,
        in_heap: bool,
    },
    Copied {
        handle: u64,
        record: [u8; 12],
        in_heap: bool,
    },
}

#[cfg(test)]
impl DeferredOp {
    fn handle(&self) -> u64 {
        match *self {
            Self::Created { handle, .. } | Self::Copied { handle, .. } => handle,
        }
    }

    fn record(&self) -> [u8; 12] {
        match *self {
            Self::Created { record, .. } | Self::Copied { record, .. } => record,
        }
    }
}

/// Device descriptor creations and copies queued by [`mirror_defer`] in the order the title wrote
/// them. `DEFERRED_ANY` is updated exclusively under `DEFERRED`'s lock so it equals `!q.is_empty()`
/// outside that lock.
static DEFERRED: Mutex<Vec<DeferredOp>> = Mutex::new(Vec::new());
static DEFERRED_ANY: AtomicBool = AtomicBool::new(false);

fn slot_record(handle: u64) -> Option<[u8; 12]> {
    let mut r = [0u8; 12];
    (handle != 0 && super::safe_read(handle as *const u8, &mut r)).then_some(r)
}

fn enqueue_deferred(op: DeferredOp) {
    let mut q = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
    q.push(op);
    frame_time::count(Metric::MirrorsDeferred, 1);
    DEFERRED_ANY.store(true, Ordering::Release);
}

fn enqueue_deferred_many(ops: Vec<DeferredOp>) {
    if ops.is_empty() {
        return;
    }
    let mut q = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
    let added = ops.len() as u64;
    q.extend(ops);
    frame_time::count(Metric::MirrorsDeferred, added);
    DEFERRED_ANY.store(true, Ordering::Release);
}

fn take_deferred_into(dst: &mut Vec<DeferredOp>) {
    dst.clear();
    if !DEFERRED_ANY.load(Ordering::Acquire) {
        return;
    }
    let mut q = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
    DEFERRED_ANY.store(false, Ordering::Release);
    std::mem::swap(&mut *q, dst);
}

#[cfg(test)]
fn take_deferred() -> Vec<DeferredOp> {
    let mut out = Vec::new();
    take_deferred_into(&mut out);
    out
}

fn drain_deferred_fast_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::DRAIN_DEFERRED_FAST.value().as_str() == "1")
}

/// Cap dense dirty bitsets at 2M slots (8 MiB `last_op` + 256 KiB bitset); larger synthetic heaps
/// fall back to `overflow_last`. Real D3D12 Tier-3 heaps stay well below this bound.
const MAX_DENSE_DIRTY_SLOTS: usize = 2 * 1024 * 1024;

struct HeapDirty {
    start: u64,
    end: u64,
    step_shift: u32,
    dirty: super::entries::DirtySlots,
}

impl HeapDirty {
    fn new(start: u64, end: u64, step: u64, count: usize) -> Self {
        Self {
            start,
            end,
            step_shift: step.trailing_zeros(),
            dirty: super::entries::DirtySlots::new(count),
        }
    }

    #[inline]
    fn slot_of(&self, handle: u64) -> Option<usize> {
        if handle >= self.start && handle < self.end {
            let slot = ((handle - self.start) >> self.step_shift) as usize;
            (slot < self.dirty.len()).then_some(slot)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
enum PreparedDeferredOp {
    Created {
        handle: u64,
        record: [u8; 12],
        realize: crate::descriptor::CreatedRealize,
        placed_key: usize,
        mirror: bool,
    },
    Copied {
        handle: u64,
        record: [u8; 12],
        realize: crate::descriptor::CreatedRealize,
        placed_key: usize,
        in_heap: bool,
    },
}

struct PreparedBatch {
    ops: Vec<PreparedDeferredOp>,
    total_ops: usize,
    skipped: u64,
}

/// Serializes all [`DEFERRED`] drainers (`submit_now`, `present_now`, `heap_released`) strictly
/// ahead of [`TITLE`] so an off-lock prepared batch can never be overtaken and applied out of
/// FIFO order by a concurrent drainer. Never taken by non-submit `TitleGuard` locks.
static DEFER_DRAIN_ORDER: Mutex<()> = Mutex::new(());

struct PreparedDrain {
    order: Option<std::sync::MutexGuard<'static, ()>>,
    batch: Option<PreparedBatch>,
}

/// True when `record` can never resolve to a `VIEWS` entry (`CreatedRealize::Nothing` is
/// guaranteed): non-`vVIE` records (zero/null/sampler/foreign) and lock-free direct-guest buffer
/// records.
#[inline]
fn is_non_realize_record(record: [u8; 12]) -> bool {
    record[..4] != baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes()
        || crate::descriptor::is_direct_guest_record(&record)
}

/// Reusable coalescing scratch (used both off-lock before `TITLE` and for any in-lock tail).
#[derive(Default)]
struct CoalesceScratch {
    queued: Vec<DeferredOp>,
    heap_meta: Vec<(u64, u64, u64, usize)>,
    heaps: Vec<HeapDirty>,
    op_slot: Vec<(u16, u32)>,
    overflow_last: baremetal_core::fast_hash::HashMap<u64, usize>,
}

impl CoalesceScratch {
    fn forget_heap(&mut self, start: u64) {
        self.heaps.retain(|h| h.start != start);
    }

    fn sync_heaps(&mut self) {
        self.heap_meta.clear();
        {
            let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
            for &(start, end, samplers, count, _) in heaps.iter() {
                if count > 0 && count <= MAX_DENSE_DIRTY_SLOTS {
                    let step = if samplers { 16 } else { 32 };
                    self.heap_meta.push((start, end, step, count));
                }
            }
        }
        self.heaps.retain(|h| {
            self.heap_meta
                .iter()
                .any(|&(s, e, step, c)| h.start == s && h.end == e && h.step_shift == step.trailing_zeros() && h.dirty.len() == c)
        });
        for &(start, end, step, count) in &self.heap_meta {
            let shift = step.trailing_zeros();
            if !self
                .heaps
                .iter()
                .any(|h| h.start == start && h.end == end && h.step_shift == shift && h.dirty.len() == count)
            {
                self.heaps.push(HeapDirty::new(start, end, step, count));
            }
        }
    }

    /// Coalesces `self.queued` in write order using persistent per-heap `DirtySlots` bitsets and
    /// resolves `view_records()` for surviving `Copied` ops, appending into `out`.
    fn prepare(&mut self, out: &mut Vec<PreparedDeferredOp>) -> (usize, u64) {
        out.clear();
        let total_ops = self.queued.len();
        if total_ops == 0 {
            return (0, 0);
        }
        self.sync_heaps();
        self.op_slot.clear();
        self.op_slot.reserve(total_ops.saturating_sub(self.op_slot.capacity()));
        self.overflow_last.clear();

        let mut last_heap = 0usize;
        let max_dense_heaps = self.heaps.len().min(u16::MAX as usize);
        for (i, op) in self.queued.iter().enumerate() {
            let (handle, in_heap) = match *op {
                DeferredOp::Created { handle, in_heap, .. }
                | DeferredOp::Copied { handle, in_heap, .. } => (handle, in_heap),
            };
            if !in_heap {
                self.op_slot.push((u16::MAX, 0));
                continue;
            }
            let mut mapped = (u16::MAX, 0u32);
            if i < u32::MAX as usize && max_dense_heaps > 0 {
                if let Some(h) = self.heaps.get_mut(last_heap)
                    && let Some(slot) = h.slot_of(handle)
                {
                    h.dirty.mark(slot, i as u32);
                    mapped = (last_heap as u16, slot as u32);
                } else {
                    for idx in 0..max_dense_heaps {
                        if idx == last_heap {
                            continue;
                        }
                        if let Some(slot) = self.heaps[idx].slot_of(handle) {
                            self.heaps[idx].dirty.mark(slot, i as u32);
                            last_heap = idx;
                            mapped = (idx as u16, slot as u32);
                            break;
                        }
                    }
                }
            }
            if mapped.0 == u16::MAX {
                self.overflow_last.insert(handle, i);
            }
            self.op_slot.push(mapped);
        }

        let mut skipped = 0u64;
        let mut views_guard = None;
        let mut last_copy_rec: Option<([u8; 12], crate::descriptor::CreatedRealize, usize)> = None;
        for (i, op) in self.queued.drain(..).enumerate() {
            let (h_idx, slot) = self.op_slot[i];
            let is_last = |handle: u64| -> bool {
                if h_idx != u16::MAX {
                    self.heaps[h_idx as usize].dirty.is_last(slot as usize, i as u32)
                } else {
                    self.overflow_last.get(&handle) == Some(&i)
                }
            };
            match op {
                DeferredOp::Created { handle, record, realize, in_heap } => {
                    let mirror = in_heap && is_last(handle);
                    if in_heap && !mirror {
                        skipped += 1;
                    }
                    let placed_key = match realize {
                        crate::descriptor::CreatedRealize::Placed(addr, ref res) => {
                            super::textures::placed_key(addr, res)
                        }
                        _ => 0,
                    };
                    out.push(PreparedDeferredOp::Created { handle, record, realize, placed_key, mirror });
                }
                DeferredOp::Copied { handle, record, in_heap } => {
                    if in_heap && !is_last(handle) {
                        skipped += 1;
                        continue;
                    }
                    let (realize, placed_key) = if is_non_realize_record(record) {
                        (crate::descriptor::CreatedRealize::Nothing, 0)
                    } else if let Some((prev_rec, prev_realize, prev_key)) = last_copy_rec
                        && prev_rec == record
                    {
                        (prev_realize, prev_key)
                    } else {
                        let views = views_guard.get_or_insert_with(crate::descriptor::view_records);
                        let realize = views
                            .get(record)
                            .ok()
                            .map(crate::descriptor::view_realize)
                            .unwrap_or(crate::descriptor::CreatedRealize::Nothing);
                        let placed_key = match realize {
                            crate::descriptor::CreatedRealize::Placed(addr, ref res) => {
                                super::textures::placed_key(addr, res)
                            }
                            _ => 0,
                        };
                        last_copy_rec = Some((record, realize, placed_key));
                        (realize, placed_key)
                    };
                    out.push(PreparedDeferredOp::Copied { handle, record, realize, placed_key, in_heap });
                }
            }
        }
        drop(views_guard);
        for h in &mut self.heaps {
            h.dirty.clear_dirty();
        }
        self.overflow_last.clear();
        self.op_slot.clear();
        (total_ops, skipped)
    }
}

#[derive(Default)]
struct OfflockDeferScratch {
    coalesce: CoalesceScratch,
    recycled: Vec<PreparedDeferredOp>,
}

static OFFLOCK_DEFER: Mutex<Option<OfflockDeferScratch>> = Mutex::new(None);

/// Acquires [`DEFER_DRAIN_ORDER`] and drains [`DEFERRED`] off `TITLE` before submission/present,
/// coalescing overwritten slots through persistent per-heap dirty bitsets and resolving
/// `view_records()` for surviving copies. The returned [`PreparedDrain`] keeps `DEFER_DRAIN_ORDER`
/// held until [`with_title_draining_kind`] applies the batch under `TITLE`.
fn prepare_deferred_offlock() -> PreparedDrain {
    let order = DEFER_DRAIN_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    let batch = if DEFERRED_ANY.load(Ordering::Acquire) && drain_deferred_fast_on() {
        let mut guard = OFFLOCK_DEFER.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = guard.get_or_insert_with(OfflockDeferScratch::default);
        let mut ops = std::mem::take(&mut scratch.recycled);
        take_deferred_into(&mut scratch.coalesce.queued);
        if scratch.coalesce.queued.is_empty() {
            scratch.recycled = ops;
            None
        } else {
            let (total_ops, skipped) = scratch.coalesce.prepare(&mut ops);
            Some(PreparedBatch { ops, total_ops, skipped })
        }
    } else {
        None
    };
    PreparedDrain { order: Some(order), batch }
}

fn recycle_prepared(mut drain: PreparedDrain) {
    drop(drain.order.take());
    let Some(mut batch) = drain.batch.take() else { return };
    batch.ops.clear();
    let mut guard = OFFLOCK_DEFER.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = guard.get_or_insert_with(OfflockDeferScratch::default);
    if batch.ops.capacity() > scratch.recycled.capacity() {
        scratch.recycled = batch.ops;
    }
}

fn forget_offlock_heap(start: u64) {
    let mut guard = OFFLOCK_DEFER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(scratch) = guard.as_mut() {
        scratch.coalesce.forget_heap(start);
    }
}

/// Persistent `TITLE`-side scratch for applying deferred descriptor mirrors and resource handoffs
/// without per-drain heap allocations, plus epoch-guarded fast realized-key sets.
#[derive(Default)]
struct TitleDeferScratch {
    coalesce: CoalesceScratch,
    tail_prepared: Vec<PreparedDeferredOp>,
    to_mirror: Vec<(Rc<super::list::NativeHeap<Metal>>, usize, u64, bool, [u8; 12])>,
    cache_epoch: (u64, u64),
    /// Placed keys known to `t.host.knows(key)` at `cache_epoch`, with cached byte size when known.
    known_placed: baremetal_core::fast_hash::HashMap<usize, Option<usize>>,
    placed_done: baremetal_core::fast_hash::HashSet<(u64, usize)>,
    resource_buf: Vec<ResourceOp>,
}

impl TitleDeferScratch {
    #[inline]
    fn sync_epoch(&mut self, t: &MetalTitle) {
        let epoch = (t.host.resources_epoch(), t.host.memory().generation());
        if self.cache_epoch != epoch {
            self.known_placed.clear();
            self.placed_done.clear();
            self.cache_epoch = epoch;
        }
    }
}

fn placed_pool_id(
    pools: &PoolTable,
    address: u64,
    info: &super::textures::TextureInfo,
) -> Option<usize> {
    pools
        .resolve(address, 1)
        .map(|(p, _)| p.id)
        .or_else(|| pools.first_pool_in(address, info.size as u64))
        .or_else(|| {
            if address == 0 {
                return None;
            }
            let mut probe = [0u8; 1];
            let tail_off = info.layout.mips.last().map_or(0, |m| m.offset);
            let end_off = info.size.saturating_sub(1) as u64;
            let readable = super::safe_read(address as *const u8, &mut probe)
                || (tail_off != 0
                    && address
                        .checked_add(tail_off)
                        .is_some_and(|a| super::safe_read(a as *const u8, &mut probe)))
                || (end_off != 0
                    && end_off != tail_off
                    && address
                        .checked_add(end_off)
                        .is_some_and(|a| super::safe_read(a as *const u8, &mut probe)));
            readable.then_some(usize::MAX)
        })
}

fn apply_realize_fast(
    t: &mut MetalTitle,
    scratch: &mut TitleDeferScratch,
    realize: crate::descriptor::CreatedRealize,
    placed_key: usize,
    placement: bool,
) {
    match realize {
        crate::descriptor::CreatedRealize::Nothing => {}
        crate::descriptor::CreatedRealize::Object(r) => {
            if !t.has_pending_texture(r) && t.host.texture_at(r).is_some() {
                return;
            }
            let _realize = Timer::new(Metric::Realize);
            t.realize(r);
        }
        crate::descriptor::CreatedRealize::Placed(address, res) => {
            scratch.sync_epoch(t);
            let key = placed_key;
            if !placement {
                if !t.covered.is_empty() {
                    t.copied_while_covered(key);
                }
                if scratch.known_placed.contains_key(&key) {
                    return;
                }
                if t.host.knows(key) {
                    scratch.known_placed.insert(key, None);
                    return;
                }
                if let Some(info) = crate::resource::placed_info(address, &res)
                    && let Some(pool_id) = placed_pool_id(&t.host.memory(), address, &info)
                {
                    let size = info.size;
                    let _realize = Timer::new(Metric::Realize);
                    t.placed_view(address, key, pool_id, info, false);
                    scratch.sync_epoch(t);
                    if t.host.knows(key) {
                        scratch.known_placed.insert(key, Some(size));
                    }
                }
                return;
            }
            if !t.reread_placed
                && !t.host.is_covered(key)
                && !t.covered.contains_key(&key)
                && scratch.placed_done.contains(&(address, key))
                && t.placed.get(&address).is_some_and(|&(k, _)| k == key)
            {
                return;
            }
            if let Some(&Some(size)) = scratch.known_placed.get(&key)
                && t.host.knows(key)
                && let Some(pool_id) = t
                    .host
                    .memory()
                    .resolve(address, 1)
                    .map(|(p, _)| p.id)
                    .or_else(|| t.host.memory().first_pool_in(address, size as u64))
            {
                let _realize = Timer::new(Metric::Realize);
                t.texture_placed(address, key, pool_id, size);
                scratch.sync_epoch(t);
                if t.host.knows(key) {
                    scratch.known_placed.insert(key, Some(size));
                    scratch.placed_done.insert((address, key));
                }
                return;
            }
            if let Some(info) = crate::resource::placed_info(address, &res)
                && let Some(pool_id) = placed_pool_id(&t.host.memory(), address, &info)
            {
                let size = info.size;
                let _realize = Timer::new(Metric::Realize);
                t.placed_view(address, key, pool_id, info, true);
                scratch.sync_epoch(t);
                if t.host.knows(key) {
                    scratch.known_placed.insert(key, Some(size));
                    scratch.placed_done.insert((address, key));
                }
            }
        }
    }
}

fn apply_prepared_deferred(
    t: &mut MetalTitle,
    scratch: &mut TitleDeferScratch,
    prepared: &mut Vec<PreparedDeferredOp>,
    total_ops: usize,
    skipped: u64,
) {
    if prepared.is_empty() {
        if total_ops > 0 {
            super::fast_trace::drain_deferred(total_ops, skipped);
        }
        return;
    }
    t.host.begin_mirror_scope();
    scratch.sync_epoch(t);
    scratch.to_mirror.clear();
    let mut cached_heap: Option<(u64, u64, u64, Rc<super::list::NativeHeap<Metal>>, bool)> = None;
    let resolve_slot = |host: &super::host::NativeHost<Metal>,
                        cache: &mut Option<(u64, u64, u64, Rc<super::list::NativeHeap<Metal>>, bool)>,
                        handle: u64|
     -> Option<(Rc<super::list::NativeHeap<Metal>>, usize, bool)> {
        if let Some((start, end, step, heap, readable)) = cache.as_ref()
            && handle >= *start
            && handle < *end
        {
            return Some((heap.clone(), ((handle - *start) / *step) as usize, *readable));
        }
        let (heap, index, readable, end, step) = host.heap_at_readable(handle)?;
        *cache = Some((heap.start, end, step, heap.clone(), readable));
        Some((heap, index, readable))
    };
    for op in prepared.drain(..) {
        match op {
            PreparedDeferredOp::Created { handle, record, realize, placed_key, mirror } => {
                apply_realize_fast(t, scratch, realize, placed_key, true);
                if mirror
                    && let Some((heap, index, readable)) = resolve_slot(&t.host, &mut cached_heap, handle)
                {
                    scratch.to_mirror.push((heap, index, handle, readable, record));
                }
            }
            PreparedDeferredOp::Copied { handle, mut record, mut realize, mut placed_key, in_heap } => {
                let resolved = if in_heap {
                    resolve_slot(&t.host, &mut cached_heap, handle)
                } else {
                    None
                };
                if in_heap {
                    let cur = if let Some((_, _, readable)) = &resolved
                        && *readable
                    {
                        // SAFETY: `readable` came from `records_readable` in this scope and `handle` is inside the heap.
                        unsafe { super::host::record_loaded(handle) }
                    } else {
                        super::host::record_at(handle)
                    };
                    if !super::host::same_record(&cur, &record) {
                        if &cur[..4] != b"vVIE" {
                            continue;
                        }
                        realize = {
                            let views = crate::descriptor::view_records();
                            views
                                .get(cur)
                                .ok()
                                .map(crate::descriptor::view_realize)
                                .unwrap_or(crate::descriptor::CreatedRealize::Nothing)
                        };
                        placed_key = match realize {
                            crate::descriptor::CreatedRealize::Placed(address, ref res) => {
                                super::textures::placed_key(address, res)
                            }
                            _ => 0,
                        };
                        record = cur;
                    }
                }
                apply_realize_fast(t, scratch, realize, placed_key, false);
                if let Some((heap, index, readable)) = resolved {
                    scratch.to_mirror.push((heap, index, handle, readable, record));
                }
            }
        }
    }
    for (handle, e) in t.host.mirror_expected_batch(&scratch.to_mirror) {
        not_mirrored(handle, &e);
    }
    scratch.to_mirror.clear();
    super::fast_trace::drain_deferred(total_ops, skipped);
}

fn drain_deferred_in(t: &mut MetalTitle, scratch: &mut TitleDeferScratch) {
    take_deferred_into(&mut scratch.coalesce.queued);
    if scratch.coalesce.queued.is_empty() {
        return;
    }
    if !drain_deferred_fast_on() {
        let queued = std::mem::take(&mut scratch.coalesce.queued);
        apply_deferred_slow(t, queued);
        return;
    }
    let mut prepared = std::mem::take(&mut scratch.tail_prepared);
    let (total_ops, skipped) = scratch.coalesce.prepare(&mut prepared);
    apply_prepared_deferred(t, scratch, &mut prepared, total_ops, skipped);
    scratch.tail_prepared = prepared;
}

fn apply_deferred_slow(t: &mut MetalTitle, queued: Vec<DeferredOp>) {
    t.host.begin_mirror_scope();
    for op in queued {
        match op {
            DeferredOp::Created { handle, record, realize, in_heap } => {
                apply_realize(t, realize, true);
                if in_heap {
                    mirror_slot_expected(t, handle, Some(record));
                }
            }
            DeferredOp::Copied { handle, record, in_heap } => {
                if in_heap && !t.host.slot_matches(handle, record) {
                    continue;
                }
                let realize = crate::descriptor::view_records()
                    .get(record)
                    .ok()
                    .map(crate::descriptor::view_realize)
                    .unwrap_or(crate::descriptor::CreatedRealize::Nothing);
                apply_realize(t, realize, false);
                if in_heap {
                    mirror_slot_expected(t, handle, Some(record));
                }
            }
        }
    }
}

#[cfg(test)]
fn apply_deferred(t: &mut MetalTitle, queued: Vec<DeferredOp>) {
    if queued.is_empty() {
        return;
    }
    if !drain_deferred_fast_on() {
        apply_deferred_slow(t, queued);
        return;
    }
    let mut scratch = TitleDeferScratch::default();
    scratch.coalesce.queued = queued;
    let mut prepared = Vec::new();
    let (total_ops, skipped) = scratch.coalesce.prepare(&mut prepared);
    apply_prepared_deferred(t, &mut scratch, &mut prepared, total_ops, skipped);
}

/// `TITLE` if no other thread holds it (with retired lists and resource handoffs drained, but NOT
/// deferred mirrors), else `None`.
fn try_lock_kind(kind: Metric) -> Option<TitleGuard> {
    if super::offlock_prep::gate_busy() {
        return None;
    }
    let waiting = frame_time::start();
    let guard = match TITLE.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    // Same TOCTOU close as `lock`: never return a TITLE guard while prep is active.
    if super::offlock_prep::gate_busy() {
        drop(guard);
        return None;
    }
    let held = waiting.map(|waiting| frame_time::lock_acquired(waiting, kind));
    let mut guard = TitleGuard { guard: Some(guard), held, kind, drained: 0 };
    guard.drain_retired();
    guard.drain_resources();
    Some(guard)
}

#[cfg(test)]
pub(super) fn lock_for_test() -> impl Drop {
    lock(Metric::HoldOther)
}

use super::textures::{lock_traced, SYNC_PHASES};

/// With [`lock_traced`]: `ExecuteIndirect` executions recorded, their records, and microseconds
/// under the lock finding the pipeline (`graphics`, `pipe`) and recording the records.
static INDIRECT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Adds one `ExecuteIndirect` of `records` to [`INDIRECT`]: begun at `start`, its pipeline found
/// at `found`, its records recorded now.
fn note_indirect(records: u32, start: std::time::Instant, found: std::time::Instant) {
    if lock_traced() {
        INDIRECT[0].fetch_add(1, Ordering::Relaxed);
        INDIRECT[1].fetch_add(u64::from(records), Ordering::Relaxed);
        INDIRECT[2].fetch_add((found - start).as_micros() as u64, Ordering::Relaxed);
        INDIRECT[3].fetch_add(found.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Adds one taking of `TITLE` at `at` (file, line) to the trace, and logs it once a second.
fn note_lock(at: (&'static str, u32), wait: std::time::Duration, hold: std::time::Duration) {
    type Stats = std::collections::HashMap<(&'static str, u32), [u64; 4]>;
    static STATS: Mutex<Option<(std::time::Instant, Stats)>> = Mutex::new(None);
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let (since, by) = stats.get_or_insert_with(|| (std::time::Instant::now(), Default::default()));
    let s = by.entry(at).or_default();
    let (wait, hold) = (wait.as_micros() as u64, hold.as_micros() as u64);
    *s = [s[0] + 1, s[1] + wait, s[2] + hold, s[3].max(hold)];
    if since.elapsed().as_secs() < 1 {
        return;
    }
    let secs = since.elapsed().as_secs_f32();
    let mut rows: Vec<_> = by.drain().collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[2]));
    let held: u64 = rows.iter().map(|(_, s)| s[2]).sum();
    let waited: u64 = rows.iter().map(|(_, s)| s[1]).sum();
    let top: Vec<String> = rows
        .iter()
        .take(12)
        .map(|((file, line), s)| {
            let file = file.rsplit('/').next().unwrap_or(file);
            format!("{file}:{line} n={} held={}ms waited={}ms longest={}ms", s[0], s[2] / 1000, s[1] / 1000, s[3] / 1000)
        })
        .collect();
    let phase = |i: usize| SYNC_PHASES[i].swap(0, Ordering::Relaxed) / 1000;
    let indirect = |i: usize| INDIRECT[i].swap(0, Ordering::Relaxed);
    tracing::info!(
        "title lock in the last {secs:.1} s: held {} ms, waited {} ms; at submissions: keep_named {} ms, keep_to_budget {} ms, give_up_covered {} ms, probes {} ms; ExecuteIndirect: {} executions, {} records, pipelines {} ms, records {} ms; {}",
        held / 1000,
        waited / 1000,
        phase(0),
        phase(1),
        phase(2),
        phase(3),
        indirect(0),
        indirect(1),
        indirect(2) / 1000,
        indirect(3) / 1000,
        top.join("; ")
    );
    *stats = None;
}

/// Runs `f` on the native host, made on first use; `None` if there is no Metal device (the call
/// is then ignored, as when there is no host GPU on Windows).
#[track_caller]
pub(crate) fn with_title<R>(f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    with_title_kind(Metric::HoldOther, f)
}

/// [`with_title`], the time the lock is held counted under `kind`; with [`lock_traced`], also
/// under the caller's line. Does NOT drain deferred descriptor mirrors.
#[track_caller]
fn with_title_kind<R>(kind: Metric, f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    with_title_inner(kind, None, f)
}

/// [`with_title_kind`], draining any pre-prepared deferred batch plus any remaining [`DEFERRED`]
/// mirrors under `TITLE` before releasing [`DEFER_DRAIN_ORDER`] and running `f`.
#[track_caller]
fn with_title_draining_kind<R>(
    kind: Metric,
    prepared: &mut PreparedDrain,
    f: impl FnOnce(&mut MetalTitle) -> R,
) -> Option<R> {
    with_title_inner(kind, Some(prepared), f)
}

#[track_caller]
fn with_title_inner<R>(
    kind: Metric,
    prepared: Option<&mut PreparedDrain>,
    f: impl FnOnce(&mut MetalTitle) -> R,
) -> Option<R> {
    if !lock_traced() {
        return with_title_untraced(kind, prepared, f);
    }
    let at = std::panic::Location::caller();
    let asked = std::time::Instant::now();
    let mut got = None;
    let r = with_title_untraced(kind, prepared, |t| {
        got = Some(std::time::Instant::now());
        f(t)
    });
    if let Some(got) = got {
        note_lock((at.file(), at.line()), got - asked, got.elapsed());
    }
    r
}

fn with_title_untraced<R>(
    kind: Metric,
    prepared: Option<&mut PreparedDrain>,
    f: impl FnOnce(&mut MetalTitle) -> R,
) -> Option<R> {
    if FAILED.load(Ordering::Relaxed) { return None; }
    // `lock` waits on PREP_GATE and re-checks after acquiring TITLE.
    let mut guard = lock(kind);
    if guard.is_none() {
        if FAILED.load(Ordering::Relaxed) {
            return None;
        }
        match Metal::new() {
            Ok(metal) => {
                let console = crate::console::current();
                let (gpu_optimal, standard) = console.title_memory();
                let budget =
                    super::textures::texture_budget(std::env::var("BAREMETAL_METAL_TEXTURE_BUDGET_MB").ok().as_deref());
                let suggested = super::textures::suggested_texture_budget(
                    metal.recommended_working_set(),
                    (gpu_optimal + standard) as u64,
                );
                tracing::info!(
                    console = console.name(),
                    title_memory_mib = (gpu_optimal + standard) / (1 << 20),
                    recommended_working_set_mib = metal.recommended_working_set() / (1 << 20),
                    texture_budget_mib = budget >> 20,
                    suggested_texture_budget_mib = suggested >> 20,
                    "native host: Metal"
                );
                let mut title = Title::new(metal, pools().clone());
                title.set_texture_budget(budget);
                title.handles.hw_rt_drain = super::hw_rt_feed::drain_batches_on_host;
                fence_access::install(&mut title);
                fence_access::install_timer_pump_probe(&title);
                super::list_local::reset_all();
                *guard = Some(Shared(title, TitleDeferScratch::default()));
                TITLE_READY.store(true, Ordering::Release);
                start_timer();
                baremetal_metal::gfx::encode_worker::install_title_unlock(|body| {
                    with_title_unlocked(|| body());
                });
            }
            Err(e) => {
                FAILED.store(true, Ordering::Relaxed);
                tracing::warn!(error = %e, "no native host GPU");
                return None;
            }
        }
    }
    if let Some(prepared) = prepared {
        guard.drain_deferred(Some(prepared));
        // Release `DEFER_DRAIN_ORDER` as soon as the deferred batch is applied under `TITLE` so
        // `f` (e.g. `segments`/`submit_synced`/`present`) does not hold the drain-order lock.
        drop(prepared.order.take());
    }
    let (r, completed_presents) = CURRENT_TITLE_GUARD.with(|cell| {
        cell.set(std::ptr::from_mut(&mut guard));
        let r = guard.as_mut().map(|t| f(&mut t.0));
        let n = guard.as_mut().map_or(0, |t| t.0.take_completed_presents());
        cell.set(std::ptr::null_mut());
        (r, n)
    });
    drop(guard);
    for _ in 0..completed_presents {
        super::ab::present(true, &SUBMIT_ORDER);
    }
    r
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TimerTickPlan {
    /// Skip acquiring `TITLE` (nothing needs `pump()` and no fence sync is due).
    Skip,
    /// Acquire `TITLE` and publish completed fences only (<50 us, no `t.pump()`).
    FenceOnly,
    /// Acquire `TITLE`, publish completed fences, and run `t.pump()` if `refresh_should_pump`.
    FullRefresh,
}

fn timer_tick_plan(
    pending: bool,
    refresh_due: bool,
    pump_needed: bool,
    all_fences_pending: bool,
    fence_wait: bool,
    fence_sync_due: bool,
    coalesce_yield: bool,
) -> TimerTickPlan {
    if !pending && !refresh_due {
        return TimerTickPlan::Skip;
    }
    if pump_needed && !all_fences_pending && !coalesce_yield {
        return TimerTickPlan::FullRefresh;
    }
    if refresh_due || fence_wait || fence_sync_due {
        TimerTickPlan::FenceOnly
    } else {
        TimerTickPlan::Skip
    }
}

fn submit_worker_depth() -> usize {
    submit_worker().map_or(0, |w| w.depth.load(Ordering::Acquire))
}

fn submit_worker_has_queued() -> bool {
    submit_worker_depth() > 0
}

fn submit_worker_active() -> bool {
    !SUBMIT_PACING.load(Ordering::Acquire)
        && (super::timer_wake::SubmitHandoff::imminent()
            || SUBMIT_IN_PROGRESS.load(Ordering::Acquire)
            || submit_worker_has_queued())
}

fn note_pump_ran() {
    TIMER_PRELOCK_YIELDED.store(false, Ordering::Release);
    super::timer_wake::note_pump_ran();
}

struct SubmitPacingGuard;
impl SubmitPacingGuard {
    fn enter() -> Self {
        SUBMIT_PACING.store(true, Ordering::Release);
        if TIMER_PUMP_NEEDED.load(Ordering::Acquire) { super::timer_wake::wake(); }
        Self
    }
}
impl Drop for SubmitPacingGuard {
    fn drop(&mut self) { SUBMIT_PACING.store(false, Ordering::Release); }
}

struct FenceWaiterGuard;
impl FenceWaiterGuard {
    fn enter() -> Self {
        ACTIVE_FENCE_WAITERS.fetch_add(1, Ordering::AcqRel);
        if TIMER_PUMP_NEEDED.load(Ordering::Acquire) { super::timer_wake::wake(); }
        Self
    }
}
impl Drop for FenceWaiterGuard {
    fn drop(&mut self) { ACTIVE_FENCE_WAITERS.fetch_sub(1, Ordering::AcqRel); }
}

/// Moves held work along and raises the title's copies of fence values as the GPU signals them
/// (titles read a fence's value from memory), without a call of the title's to drive it.
/// Unless `BAREMETAL_TIMER_NONBLOCK=0`, a tick while another thread holds [`TITLE`] marks
/// [`REFRESH_DUE`] instead of parking in `Mutex::lock`, and [`TitleGuard::drop`] runs [`refresh`]
/// right before releasing `TITLE`.
fn start_timer() {
    let _ = std::thread::Builder::new()
        .name("baremetal native host".into())
        .spawn(|| {
            let idle_check = std::env::var("BAREMETAL_TIMER_IDLE").as_deref() != Ok("0");
            let nonblock = std::env::var("BAREMETAL_TIMER_NONBLOCK").as_deref() != Ok("0");
            let completion_wake = idle_check && super::timer_wake::enabled();
            if completion_wake {
                super::timer_wake::install();
            }
            let mut defer_window =
                super::timer_wake::SubmitDeferWindow::new(super::timer_wake::SUBMIT_DEFER_BUDGET);
            loop {
                if completion_wake {
                    super::timer_wake::wait();
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let pending = TIMER_PENDING.load(Ordering::Acquire);
                if idle_check && !pending {
                    frame_time::count(Metric::TimerSkipped, 1);
                    continue;
                }
                let refresh_due = REFRESH_DUE.load(Ordering::Acquire);
                let pump_needed = TIMER_PUMP_NEEDED.load(Ordering::Acquire);
                let all_fences_pending =
                    pump_needed && super::fence_access::timer_pump_all_fences_pending();
                let pump_epoch = super::timer_wake::pump_epoch();
                let coalesce_yield = if pump_needed && !all_fences_pending {
                    let deferred = defer_window.should_defer_at(
                        std::time::Instant::now(),
                        pump_epoch,
                        super::timer_wake::coalesce_pump() && submit_worker_active(),
                        submit_worker_depth(),
                        TITLE_WAITERS.load(Ordering::Acquire) > 0,
                        ACTIVE_FENCE_WAITERS.load(Ordering::Acquire) > 0,
                    );
                    if deferred { TIMER_PRELOCK_YIELDED.store(true, Ordering::Release); }
                    deferred
                } else {
                    defer_window.reset(pump_epoch);
                    false
                };
                let plan = timer_tick_plan(
                    pending,
                    refresh_due,
                    pump_needed,
                    all_fences_pending,
                    TIMER_FENCE_WAIT.load(Ordering::Acquire),
                    timer_fence_sync_due(),
                    coalesce_yield,
                );
                if nonblock && plan == TimerTickPlan::Skip {
                    frame_time::count(Metric::TimerSkipped, 1);
                    continue;
                }
                if nonblock && plan == TimerTickPlan::FenceOnly {
                    match publish_fences_offlock_and_note() {
                        fence_access::OfflockPublish::Published => {
                            if refresh_due && (!pump_needed || all_fences_pending) {
                                REFRESH_DUE.store(false, Ordering::Release);
                            }
                            frame_time::count(Metric::TimerSkipped, 1);
                            continue;
                        }
                        fence_access::OfflockPublish::NeedsStuckCheck
                            if !super::timer_wake::stuck_scan_ready() =>
                        {
                            frame_time::count(Metric::TimerSkipped, 1);
                            continue;
                        }
                        _ => {}
                    }
                }
                if nonblock {
                    let Some(mut guard) = try_lock_kind(Metric::HoldTimer) else {
                        let _ = publish_fences_offlock_and_note();
                        if pending && !REFRESH_DUE.load(Ordering::Relaxed) {
                            REFRESH_DUE.store(true, Ordering::Release);
                        }
                        continue;
                    };
                    let got = std::time::Instant::now();
                    REFRESH_DUE.store(false, Ordering::Release);
                    let completed = with_guard_current(&mut guard, |t| {
                        frame_time::count(Metric::TimerTicks, 1);
                        refresh_with_mode(t, plan == TimerTickPlan::FullRefresh);
                        t.take_completed_presents()
                    })
                    .unwrap_or(0);
                    drop(guard);
                    for _ in 0..completed {
                        super::ab::present(true, &SUBMIT_ORDER);
                    }
                    if lock_traced() {
                        note_lock(("timer refresh", 0), std::time::Duration::ZERO, got.elapsed());
                    }
                } else {
                    let asked = std::time::Instant::now();
                    let mut guard = lock(Metric::HoldTimer);
                    let got = std::time::Instant::now();
                    let completed = with_guard_current(&mut guard, |t| {
                        frame_time::count(Metric::TimerTicks, 1);
                        refresh_with_mode(t, plan == TimerTickPlan::FullRefresh);
                        t.take_completed_presents()
                    })
                    .unwrap_or(0);
                    drop(guard);
                    for _ in 0..completed {
                        super::ab::present(true, &SUBMIT_ORDER);
                    }
                    if lock_traced() {
                        note_lock(("timer refresh", 0), got - asked, got.elapsed());
                    }
                }
            }
        });
}

fn refresh_should_pump<B: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
    t: &mut Title<B>,
) -> bool {
    let depth = submit_worker_depth();
    let queue_light = depth <= super::timer_wake::SUBMIT_DEFER_MAX_DEPTH;
    let submit_imminent = queue_light
        && (super::timer_wake::SubmitHandoff::imminent()
            || (depth > 0 && !SUBMIT_PACING.load(Ordering::Acquire)));
    !super::timer_wake::coalesce_pump() || t.timer_should_pump(submit_imminent)
}

/// Only force-flush open Metal 4 batches when a deferred/fence-only tick actually has a CPU
/// waiter or an idle-submit fence/copy-back wait (avoids splitting active submit OpenBatches;
/// the 500-800 us Metal 4 watchdog and bounded timer pump still guarantee zero deadlocks).
fn should_flush_open_batches_without_pump(
    timer_poll_needed: bool,
    active_fence_waiters: usize,
    timer_fence_wait_needed: bool,
    submit_active: bool,
) -> bool {
    timer_poll_needed && (active_fence_waiters > 0 || (!submit_active && timer_fence_wait_needed))
}

/// Fence-only timer ticks may skip `TITLE` for a few ms when nothing is waiting on values.
fn timer_fence_sync_due() -> bool {
    const MIN_NS: u64 = 2_000_000; // 2 ms
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let last = TIMER_LAST_FENCE_NS.load(Ordering::Relaxed);
    now.saturating_sub(last) >= MIN_NS
}

fn note_timer_fence_sync() {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    TIMER_LAST_FENCE_NS.store(now, Ordering::Relaxed);
}

fn publish_completed_fences(t: &mut MetalTitle) {
    let _fences = Timer::new(Metric::TimerFences);
    for (fence, value) in t.completed() {
        crate::fence::sync_host(fence as This, value);
    }
    note_timer_fence_sync();
}

fn refresh(t: &mut MetalTitle) {
    refresh_with_mode(t, true);
}

fn refresh_with_mode(t: &mut MetalTitle, allow_pump: bool) {
    super::pump_offlock::clear_deferred();
    // Publish already-completed fences BEFORE `t.pump()` (<50 us) so CPU fence waiters never
    // stall behind a 10-36 ms `t.pump()` execute pass.
    let pre_fences = t.timer_fence_wait_needed() || timer_fence_sync_due();
    if pre_fences {
        publish_completed_fences(t);
    }
    let pumped = allow_pump && refresh_should_pump(t);
    if pumped {
        let _pump = Timer::new(Metric::TimerPump);
        t.pump();
        note_pump_ran();
    } else if should_flush_open_batches_without_pump(
        t.timer_poll_needed(),
        ACTIVE_FENCE_WAITERS.load(Ordering::Acquire),
        t.timer_fence_wait_needed(),
        submit_worker_active(),
    ) && baremetal_metal::has_any_mtl4_open_batch()
    {
        baremetal_metal::flush_mtl4_open_batches_now();
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|l| l.elapsed().as_secs() >= 5)
            && super::timer_wake::stuck_scan_due()
        {
            let stuck = t.stuck(std::time::Duration::from_secs(2));
            if !stuck.is_empty() {
                if baremetal_metal::has_any_mtl4_open_batch() {
                    baremetal_metal::flush_mtl4_open_batches_now();
                }
                *last = Some(std::time::Instant::now());
                tracing::warn!("pending queue work or incomplete fence: {stuck:?}");
                // What a held queue or a fence waits for may be owed by a command buffer the GPU
                // lost (out of memory): those are paid from the CPU so the title goes on.
                let lost = baremetal_metal::gfx::recover_lost();
                if lost > 0 {
                    tracing::warn!("recovered {lost} command buffers the GPU never reported on");
                }
                // Nothing is submitted while every queue is held, so the per-submission report
                // of command buffers the GPU has not finished would stay silent.
                if env_set!("BAREMETAL_TRACE_GPU_FAILS") {
                    let flying = baremetal_metal::gfx::report_in_flight();
                    let order: Vec<String> = t
                        .backend_queues()
                        .map(|(k, q)| (k, q.order_state()))
                        .filter(|(_, (done, made))| done != made)
                        .map(|(k, (done, made))| format!("queue {k:#x} at {done} of {made}"))
                        .collect();
                    tracing::warn!(
                        "command buffers in flight while work is held: {flying}; order events behind: {order:?}; commands dropped at unmapped memory so far: {}",
                        t.host.unmapped()
                    );
                }
            }
        }
    }
    // Re-publish fences after `t.pump()` (CPU-paid fills or synchronous signals may have raised a
    // fence), or when `!pre_fences` and a fence sync became due.
    if pumped || (!pre_fences && (t.timer_fence_wait_needed() || timer_fence_sync_due())) {
        publish_completed_fences(t);
    }
}

/// Runs `f` on the native host and a title list's recording.
#[track_caller]
pub(crate) fn with_list<R>(
    this: This,
    f: impl FnOnce(&mut MetalTitle, &mut MetalList) -> R,
) -> Option<R> {
    with_list_kind(Metric::HoldList, this, f)
}

/// [`with_list`], the time the lock is held counted under `kind`.
#[track_caller]
fn with_list_kind<R>(
    kind: Metric,
    this: This,
    f: impl FnOnce(&mut MetalTitle, &mut MetalList) -> R,
) -> Option<R> {
    if this.is_null() {
        return None;
    }
    with_title_kind(kind, |t| {
        let list = crate::list::native(this);
        let mut list = list.lock().unwrap_or_else(|e| e.into_inner());
        super::list_local::materialize(t, &mut list);
        let out = f(t, &mut list);
        super::list_local::dematerialize_state(t, &mut list);
        out
    })
}

#[track_caller]
fn with_list_raw_kind<R>(
    kind: Metric,
    this: This,
    f: impl FnOnce(&mut MetalTitle, &mut MetalList) -> R,
) -> Option<R> {
    if pass_on() || !super::list_local::enabled() {
        return with_list_kind(kind, this, f);
    }
    if this.is_null() {
        return None;
    }
    with_title_kind(kind, |t| {
        let list = crate::list::native(this);
        let mut list = list.lock().unwrap_or_else(|e| e.into_inner());
        f(t, &mut list)
    })
}

/// Only operations which cannot clone/drop an Rc or touch the host may use this helper.
/// The caller owns a live list reference. Its mutex excludes other recording and snapshots; release it
/// before acquiring TITLE.
fn with_plain_list<R>(this: This, f: impl FnOnce(&mut MetalList) -> R) -> Option<R> {
    if this.is_null() { return None; }
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("BAREMETAL_LIST_LOCAL").as_deref() != Ok("0")) {
        return with_list(this, |_, l| f(l));
    }
    with_plain_list_inner(this, f)
}

pub(super) fn with_plain_list_inner<R>(this: This, f: impl FnOnce(&mut MetalList) -> R) -> Option<R> {
    if this.is_null() { return None; }
    let mut list = crate::list::native(this).lock().unwrap_or_else(|e| e.into_inner());
    frame_time::count(Metric::ListLocal, 1);
    Some(f(&mut list))
}

/// The work list-local recording takes (`list_local::try_*`), for the switches below that send
/// only some of it through the locked path (#16).
pub(super) const FAST_DISPATCH: u8 = 1;
pub(super) const FAST_THREADS: u8 = 2;
pub(super) const FAST_MESH: u8 = 4;
pub(super) const FAST_DRAW: u8 = 8;
pub(super) const FAST_INDIRECT_DISPATCH: u8 = 16;
pub(super) const FAST_INDIRECT_DRAW: u8 = 32;
const FAST_ALL: u8 = 63;

/// Each switch that sends recording through the locked path, the work it does so for, and
/// whether it is on. The locked path runs that switch's hook for each command of that work; the
/// list-local path runs none. `BAREMETAL_TRACE_FLOW_SNAP` needs `BAREMETAL_TRACE_FLOW`'s capture,
/// so it is that row. `BAREMETAL_UPSCALER=9`'s hooks only see FidelityFX's programs, which
/// `list_local::try_dispatch` sends to the locked path alone (`metalfx::takes_lock`).
pub(super) type FastOff = (&'static str, u8, fn() -> bool);
pub(super) const FAST_RECORDING_OFF: [FastOff; 14] = [
    ("BAREMETAL_LIST_LOCAL=0 or BAREMETAL_LIST_BINDS_LOCAL=0", FAST_ALL, || !super::list_local::enabled()),
    // `pass_note` reads the title's textures for each command.
    ("BAREMETAL_TRACE_PASSES (its window)", FAST_ALL, pass_on),
    // `trace_flow_*` and `flow_snap_*` read the title and bracket commands with snapshots.
    ("BAREMETAL_TRACE_FLOW (its capture)", FAST_ALL, flow_capturing),
    // `trace_bump`, `dropped_dispatch` and the mesh refusals count per command under TITLE.
    ("BAREMETAL_TRACE_TARGETS", FAST_ALL, tracing_targets),
    // `trace_root_memory` (every draw) and `trace_compute_root` read the host's pools.
    ("BAREMETAL_TRACE_ROOT_MEMORY", FAST_ALL, || !root_trace_hashes().is_empty()),
    // Changes the picture: drops draws. Kept everywhere (not narrowed) to be safe.
    ("BAREMETAL_SKIP_DRAWS", FAST_ALL, || skipping().is_some()),
    // `rec_trace::note` copies records under TITLE.
    ("BAREMETAL_TRACE_RECORDS", FAST_ALL, super::rec_trace::is_enabled),
    // `ic_trace::after` snapshots views under TITLE.
    ("BAREMETAL_TRACE_IC or BAREMETAL_TRACE_BVH_COPIES", FAST_ALL, super::ic_trace::is_enabled),
    // `ambient::after` follows each pass; its list-local port is `BAREMETAL_AMBIENT_FAST=1` (#598).
    ("BAREMETAL_AMBIENT (without BAREMETAL_AMBIENT_FAST=1)", FAST_ALL, || super::ambient::on() && !super::ambient::fast()),
    // Changes the picture: fills a texture from the CPU before the dispatch, under TITLE.
    ("BAREMETAL_DEBUG_FILL_INPUT", FAST_ALL, || env_set!("BAREMETAL_DEBUG_FILL_INPUT")),
    // `trace_record_dispatch` (direct and indirect dispatches) reads the tables under TITLE.
    ("BAREMETAL_TRACE_RECORD_WRITERS", FAST_DISPATCH | FAST_INDIRECT_DISPATCH, tracing_record_writers),
    // The first records of each pipeline's indirect dispatches, logged by the locked path.
    ("BAREMETAL_TRACE_DISPATCH_FLAGS", FAST_INDIRECT_DISPATCH, crate::list::trace_dispatch_flags),
    // `trace_present_draw` (draws and mesh dispatches) reads the host's arguments.
    ("BAREMETAL_TRACE_PRESENT", FAST_DRAW | FAST_MESH, || present_every().is_some()),
    // Rectangle-list draws and drops, logged by the locked draw paths.
    ("BAREMETAL_TRACE_RECTS", FAST_DRAW | FAST_INDIRECT_DRAW, || env_set!("BAREMETAL_TRACE_RECTS")),
];

/// The switches of `off` that send `work` through the locked path, `on` saying which are on.
fn fast_recording_off(off: &[FastOff], work: u8, on: impl Fn(&FastOff) -> bool) -> Vec<&'static str> {
    off.iter().filter(|c| c.1 & work != 0 && on(c)).map(|c| c.0).collect()
}

/// Whether list-local recording may take `work` (`FAST_*`): no switch that needs it locked is on.
pub(super) fn fast_recording_allowed(work: u8) -> bool {
    !FAST_RECORDING_OFF.iter().any(|c| c.1 & work != 0 && (c.2)())
}

#[test]
fn each_switch_sends_only_its_work_through_the_locked_path() {
    let only = |name: &str, work| fast_recording_off(&FAST_RECORDING_OFF, work, |c| c.0.starts_with(name));
    for name in ["BAREMETAL_LIST_LOCAL", "BAREMETAL_TRACE_PASSES", "BAREMETAL_TRACE_FLOW", "BAREMETAL_AMBIENT", "BAREMETAL_SKIP_DRAWS"] {
        for work in [FAST_DISPATCH, FAST_THREADS, FAST_MESH, FAST_DRAW, FAST_INDIRECT_DISPATCH, FAST_INDIRECT_DRAW] {
            assert_eq!(only(name, work).len(), 1, "{name} turns off all work");
        }
    }
    // Narrowed (#16): these traces now leave the rest of the work list-local.
    assert!(only("BAREMETAL_TRACE_PRESENT", FAST_DRAW | FAST_MESH).len() == 1);
    assert!(only("BAREMETAL_TRACE_PRESENT", FAST_ALL & !(FAST_DRAW | FAST_MESH)).is_empty());
    assert!(only("BAREMETAL_TRACE_DISPATCH_FLAGS", FAST_ALL & !FAST_INDIRECT_DISPATCH).is_empty());
    assert!(only("BAREMETAL_TRACE_RECORD_WRITERS", FAST_DRAW | FAST_THREADS | FAST_MESH | FAST_INDIRECT_DRAW).is_empty());
    assert!(only("BAREMETAL_TRACE_RECTS", FAST_DISPATCH | FAST_THREADS | FAST_MESH | FAST_INDIRECT_DISPATCH).is_empty());
    // Removed: MetalFX sends only FidelityFX's programs through the locked path.
    assert!(FAST_RECORDING_OFF.iter().all(|c| !c.0.contains("UPSCALER")));
    assert!(fast_recording_off(&FAST_RECORDING_OFF, FAST_ALL, |_| false).is_empty());
}

// --- queues and fences ---

/// Whether submissions take the shipped paths: the submit thread and the probe worker (each behind
/// its switch outside tests) and the probes and uploads off the title lock. Always, except in tests
/// outside [`production_paths`].
#[cfg(not(test))]
fn production() -> bool {
    true
}

#[cfg(test)]
static PRODUCTION: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn production() -> bool {
    PRODUCTION.load(Ordering::Acquire)
}

/// While held, this process's submissions take the shipped paths (submit thread and probe worker
/// running whatever the environment says, probes off the lock). One holder at a time; other tests must
/// not run meanwhile, which the crate's one test thread ensures.
#[cfg(test)]
pub(crate) struct ProductionPaths(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
pub(crate) fn production_paths() -> ProductionPaths {
    static ONE: Mutex<()> = Mutex::new(());
    let held = ONE.lock().unwrap_or_else(|e| e.into_inner());
    PRODUCTION.store(true, Ordering::Release);
    ProductionPaths(held)
}

#[cfg(test)]
impl ProductionPaths {
    /// Whether the submit thread and the probe worker are running.
    pub(crate) fn workers(&self) -> (bool, bool) {
        (submit_worker().is_some(), probe_worker().is_some())
    }
}

#[cfg(test)]
impl Drop for ProductionPaths {
    fn drop(&mut self) {
        // Jobs still queued run first, or the next submissions, run inline, would overtake them.
        if let Some(w) = SUBMIT_WORKER.get().and_then(Option::as_ref) {
            flush(w);
        }
        PRODUCTION.store(false, Ordering::Release);
    }
}

/// The worker thread of `BAREMETAL_PROBES_ASYNC=1`: one round of probe reads at a time.
struct ProbeWorker {
    jobs: Mutex<std::sync::mpsc::Sender<super::textures::ProbeJobs>>,
    results: Mutex<std::sync::mpsc::Receiver<super::textures::ProbeResults>>,
    busy: AtomicBool,
}

impl ProbeWorker {
    /// The results of the round the worker finished, if any (never waits).
    fn take_finished(&self) -> Option<super::textures::ProbeResults> {
        let r = self.results.lock().unwrap_or_else(|e| e.into_inner()).try_recv().ok();
        if r.is_some() {
            self.busy.store(false, Ordering::Release);
        }
        r
    }

    fn idle(&self) -> bool {
        !self.busy.load(Ordering::Acquire)
    }

    fn hand_over(&self, jobs: super::textures::ProbeJobs) {
        self.busy.store(true, Ordering::Release);
        if self.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(jobs).is_err() {
            self.busy.store(false, Ordering::Release);
        }
    }
}

fn probe_worker() -> Option<&'static ProbeWorker> {
    static WORKER: OnceLock<Option<ProbeWorker>> = OnceLock::new();
    if !production() {
        return None;
    }
    WORKER
        .get_or_init(|| {
            if !cfg!(test) && !baremetal_core::switches::PROBES_ASYNC.on() {
                return None;
            }
            ProbeWorker::spawn()
        })
        .as_ref()
}

impl ProbeWorker {
    fn spawn() -> Option<ProbeWorker> {
            let (jobs_tx, jobs_rx) = std::sync::mpsc::channel::<super::textures::ProbeJobs>();
            let (results_tx, results_rx) = std::sync::mpsc::channel();
            std::thread::Builder::new()
                .name("baremetal probes".into())
                .spawn(move || {
                    for jobs in jobs_rx {
                        let timer = Timer::new(Metric::SyncProbe);
                        let results = super::textures::read_probes(jobs);
                        drop(timer);
                        if results_tx.send(results).is_err() {
                            break;
                        }
                    }
                })
                .ok()?;
            Some(ProbeWorker { jobs: Mutex::new(jobs_tx), results: Mutex::new(results_rx), busy: AtomicBool::new(false) })
    }
}

#[cfg(test)]
#[test]
fn the_probe_worker_takes_a_round_without_blocking_and_hands_its_results_back() {
    let w = ProbeWorker::spawn().expect("worker thread");
    assert!(w.idle());
    assert!(w.take_finished().is_none(), "nothing handed over yet");
    w.hand_over(super::textures::ProbeJobs::empty(pools().clone(), 7));
    assert!(!w.idle(), "busy until its results are taken");
    let started = std::time::Instant::now();
    let results = loop {
        if let Some(r) = w.take_finished() {
            break r;
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "no results");
        std::thread::yield_now();
    };
    assert_eq!(results.serial_for_tests(), 7);
    assert!(w.idle(), "idle again once the results are taken");
}

/// `BAREMETAL_SUBMIT_THREAD=1`: what the "baremetal submit" thread runs, in the order the title's
/// calls came. Submissions, queue signals and waits, queue and fence releases and presents all go
/// through the one [`Fifo`], so a fence is signalled only after the work submitted before it and
/// the queues keep the order the title gave them.
enum Job {
    /// The lists' recordings, moved out of the title's lists: `(list, Some(recording))`, or
    /// `(list, None)` for a list executed again, whose recording the thread kept ([`Kept`]).
    Submit { queue: usize, lists: Vec<(usize, Option<MetalList>)> },
    /// The list was reset or released: its kept recording goes.
    ForgetList(usize),
    Signal { queue: usize, fence: usize, initial: u64, value: u64 },
    Wait { queue: usize, fence: usize, initial: u64, value: u64 },
    QueueReleased(usize),
    Present { queue: usize, keys: Vec<usize> },
    /// Answered once every job before it has run.
    Flush(std::sync::mpsc::Sender<()>),
}

impl Job {
    fn kind(&self) -> &'static str {
        match self {
            Job::Submit { .. } => "submit",
            Job::ForgetList(_) => "forget_list",
            Job::Signal { .. } => "signal",
            Job::Wait { .. } => "wait",
            Job::QueueReleased(_) => "queue_released",
            Job::Present { .. } => "present",
            Job::Flush(_) => "flush",
        }
    }
}

/// The recordings the submit thread has run, by list: D3D12 lets a closed list be executed again
/// without `Reset`. Dropped on `Reset` or release ([`Job::ForgetList`]) or when the list is
/// recorded and submitted anew.
struct Kept<T>(baremetal_core::fast_hash::HashMap<usize, T>);

impl<T> Kept<T> {
    /// Keeps the fresh recordings; gives back the keys in order and the recordings they replaced.
    fn store(&mut self, lists: Vec<(usize, Option<T>)>) -> (Vec<usize>, Vec<T>) {
        let mut replaced = Vec::new();
        let keys = lists
            .into_iter()
            .map(|(key, recording)| {
                replaced.extend(recording.and_then(|r| self.0.insert(key, r)));
                key
            })
            .collect();
        (keys, replaced)
    }
}

thread_local! {
    static KEPT: std::cell::RefCell<Kept<MetalList>> = std::cell::RefCell::new(Kept(Default::default()));
}

struct Queued(Job);
// SAFETY: the `Rc`s and Objective-C objects inside a queued recording are moved by value, never
// cloned or dropped off `TITLE`: the thread that runs the job builds its segments under `TITLE`
// and retires the recording (`retire_list`) like a `Reset` list.
unsafe impl Send for Queued {}

thread_local! {
    /// Set on the submit thread, which is not a title thread: it must not run `XMemFree`.
    static ON_SUBMIT_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn submit_thread_offlock_arena() -> bool {
    ON_SUBMIT_THREAD.with(|on| on.get())
}

#[cfg(test)]
pub(super) fn set_submit_thread_for_test(on: bool) {
    ON_SUBMIT_THREAD.with(|c| c.set(on));
}

/// Clear retired submit arenas off `TITLE` (submit-thread TLS owned by `host`).
pub(super) fn drain_offlock_arenas() {
    super::host::drain_offlock_arenas();
}

/// A bounded queue with one consumer thread, which runs the jobs in the order they were pushed.
struct Fifo<J: Send + 'static> {
    tx: std::sync::mpsc::SyncSender<J>,
    /// Jobs pushed and not yet finished.
    depth: Arc<std::sync::atomic::AtomicUsize>,
}

impl<J: Send + 'static> Fifo<J> {
    fn spawn(name: &str, capacity: usize, mut run: impl FnMut(J) + Send + 'static) -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
        let depth = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let queued = depth.clone();
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                for job in rx {
                    run(job);
                    queued.fetch_sub(1, Ordering::AcqRel);
                }
            })
            .ok()?;
        Some(Fifo { tx, depth })
    }

    /// Queues `job` behind the earlier ones, waiting while the queue is full; gives it back if
    /// the consumer is gone.
    fn push(&self, job: J) -> Result<(), J> {
        let depth = self.depth.fetch_add(1, Ordering::AcqRel) + 1;
        frame_time::maximum(Metric::SubmitQueueDepth, depth as u64);
        self.tx.send(job).map_err(|e| {
            self.depth.fetch_sub(1, Ordering::AcqRel);
            e.0
        })
    }
}

/// Cap on same-queue Signals absorbed onto one Submit.
const SUBMIT_SIGNAL_COALESCE: usize = 8;
/// Cap on additional same-queue Submits absorbed onto one Submit.
const SUBMIT_SUBMIT_COALESCE: usize = 4;
/// Cap on total list recordings in one coalesced Submit.
const SUBMIT_LISTS_COALESCE: usize = 16;

/// Consecutive same-queue Submits may merge (default ON; `BAREMETAL_COALESCE_SUBMITS=0` off).
fn coalesce_submits_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COALESCE_SUBMITS").as_deref() != Ok("0"))
}

/// Peeked FIFO job shape for Submit coalescing decisions (keys only; no recordings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoalesceNext<'a> {
    Submit { queue: usize, keys: &'a [usize] },
    Signal { queue: usize },
    Other,
}

/// Whether one peeked job may join the current Submit window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbsorbAction {
    TakeSubmit,
    TakeSignal,
    Stop,
}

/// Pure state machine for absorbing a peeked job onto an in-flight Submit.
/// Never [`AbsorbAction::TakeSubmit`] after `signal_phase` (Submit must run after that Signal).
fn try_absorb_submit_or_signal(
    queue: usize,
    current_keys: &[usize],
    absorbed_submits: usize,
    signals_len: usize,
    signal_phase: bool,
    next: CoalesceNext<'_>,
) -> AbsorbAction {
    match next {
        CoalesceNext::Submit { queue: sq, keys }
            if !signal_phase
                && sq == queue
                && absorbed_submits < SUBMIT_SUBMIT_COALESCE
                && current_keys.len() + keys.len() <= SUBMIT_LISTS_COALESCE
                && keys.iter().all(|k| !current_keys.contains(k)) =>
        {
            AbsorbAction::TakeSubmit
        }
        CoalesceNext::Signal { queue: sq } if sq == queue && signals_len < SUBMIT_SIGNAL_COALESCE => {
            AbsorbAction::TakeSignal
        }
        _ => AbsorbAction::Stop,
    }
}

/// Submit worker with Submit+Signal CB coalescing; keeps [`Fifo::spawn`] for its unit test.
fn spawn_submit_fifo(name: &str, capacity: usize) -> Option<Fifo<Queued>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
    let depth = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let queued = depth.clone();
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            ON_SUBMIT_THREAD.with(|on| on.set(true));
            let mut pending: Option<Queued> = None;
            loop {
                let Queued(job) = match pending.take() {
                    Some(q) => q,
                    None => match rx.recv() {
                        Ok(q) => q,
                        Err(_) => break,
                    },
                };
                let _busy = Timer::new(Metric::SubmitBusy);
                let kind = job.kind();
                // A dead thread would leave its queued fence signals unrun (the title hangs in a
                // fence wait) and drop recordings off `TITLE`: end the run as a title panic does.
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_submit_job(&rx, &queued, job, &mut pending);
                }))
                .is_err()
                {
                    tracing::error!("the submit thread panicked in a {kind} job: aborting");
                    std::process::abort();
                }
                if queued.fetch_sub(1, Ordering::AcqRel) == 1
                    && TIMER_PUMP_NEEDED.load(Ordering::Acquire)
                {
                    super::timer_wake::wake();
                }
            }
        })
        .ok()?;
    Some(Fifo { tx, depth })
}

/// Deep enough to absorb bursts of submissions + signals during a 15-30 ms `pump()` sweep without
/// blocking guest CPU threads inside `submit_enqueue` (48 overflowed to depth 58 on heavy scenes).
const SUBMIT_QUEUE: usize = 64;

static SUBMIT_WORKER: OnceLock<Option<Fifo<Queued>>> = OnceLock::new();

fn submit_worker() -> Option<&'static Fifo<Queued>> {
    if !production() {
        return None;
    }
    SUBMIT_WORKER
        .get_or_init(|| {
            if !cfg!(test) && !baremetal_core::switches::SUBMIT_THREAD.on() {
                return None;
            }
            spawn_submit_fifo("baremetal submit", SUBMIT_QUEUE)
        })
        .as_ref()
}

fn enqueue(w: &Fifo<Queued>, job: Job) {
    let timer = Timer::new(Metric::SubmitEnqueue);
    let pushed = w.push(Queued(job));
    drop(timer);
    if pushed.is_ok()
        && w.depth.load(Ordering::Acquire) == super::timer_wake::SUBMIT_DEFER_MAX_DEPTH + 1
        && TIMER_PUMP_NEEDED.load(Ordering::Acquire)
    {
        super::timer_wake::wake();
    }
    // The thread is gone: run it here.
    if let Err(Queued(job)) = pushed {
        run_job(job);
    }
}

/// Runs `job` after everything queued before it, or now without the submit thread.
fn send(job: Job) {
    match submit_worker() {
        Some(w) => enqueue(w, job),
        None => run_job(job),
    }
}

/// Returns once every job queued so far has run.
fn flush(w: &Fifo<Queued>) {
    let (tx, rx) = std::sync::mpsc::channel();
    if w.push(Queued(Job::Flush(tx))).is_ok() {
        let _ = rx.recv();
    }
}

fn run_job(job: Job) {
    match job {
        Job::Submit { queue, lists } => KEPT.with_borrow_mut(|kept| {
            let (keys, replaced) = kept.store(lists);
            replaced.into_iter().for_each(super::list_local::retire_list);
            let recordings: Vec<&MetalList> = keys.iter().filter_map(|k| kept.0.get(k)).collect();
            submit_now(queue as This, &Lists::Owned(&recordings));
        }),
        Job::ForgetList(list) => {
            if let Some(recording) = KEPT.with_borrow_mut(|kept| kept.0.remove(&list)) {
                super::list_local::retire_list(recording);
            }
        }
        Job::Signal { queue, fence, initial, value } => {
            fence_access::prepare_queue(queue);
            with_title_kind(Metric::HoldFence, |t| {
                let _ = t.ensure_queue(queue);
                t.signal_queue(queue, fence, initial, value);
            });
        }
        Job::Wait { queue, fence, initial, value } => {
            fence_access::prepare_queue(queue);
            with_title_kind(Metric::HoldFence, |t| {
                let _ = t.ensure_queue(queue);
                t.wait_queue(queue, fence, initial, value);
            });
        }
        Job::QueueReleased(queue) => {
            with_title_kind(Metric::HoldResource, |t| {
                t.forget_queue(queue);
                fence_access::forget_queue(queue);
            });
        }
        Job::Present { queue, keys } => {
            present_now(queue, &keys);
        }
        Job::Flush(done) => {
            let _ = done.send(());
        }
    }
}

/// Coalesce consecutive same-queue Submits then trailing same-queue Signals; other jobs use [`run_job`].
fn run_submit_job(
    rx: &std::sync::mpsc::Receiver<Queued>,
    depth: &std::sync::atomic::AtomicUsize,
    job: Job,
    pending: &mut Option<Queued>,
) {
    let Job::Submit { queue, mut lists } = job else {
        run_job(job);
        return;
    };
    let mut signals = Vec::new();
    let mut absorbed = 0usize;
    let mut absorbed_submits = 0usize;
    let mut signal_phase = !coalesce_submits_enabled();
    loop {
        if signal_phase && signals.len() >= SUBMIT_SIGNAL_COALESCE {
            break;
        }
        match rx.try_recv() {
            Ok(Queued(next)) => {
                let current_keys: Vec<usize> = lists.iter().map(|(k, _)| *k).collect();
                let action = match &next {
                    Job::Submit { queue: sq, lists: more } => {
                        let more_keys: Vec<usize> = more.iter().map(|(k, _)| *k).collect();
                        try_absorb_submit_or_signal(
                            queue,
                            &current_keys,
                            absorbed_submits,
                            signals.len(),
                            signal_phase,
                            CoalesceNext::Submit {
                                queue: *sq,
                                keys: &more_keys,
                            },
                        )
                    }
                    Job::Signal { queue: sq, .. } => try_absorb_submit_or_signal(
                        queue,
                        &current_keys,
                        absorbed_submits,
                        signals.len(),
                        signal_phase,
                        CoalesceNext::Signal { queue: *sq },
                    ),
                    _ => AbsorbAction::Stop,
                };
                match action {
                    AbsorbAction::TakeSubmit => {
                        let Job::Submit { lists: more, .. } = next else {
                            unreachable!("TakeSubmit only for Submit");
                        };
                        lists.extend(more);
                        absorbed += 1;
                        absorbed_submits += 1;
                    }
                    AbsorbAction::TakeSignal => {
                        let Job::Signal {
                            fence,
                            initial,
                            value,
                            ..
                        } = next
                        else {
                            unreachable!("TakeSignal only for Signal");
                        };
                        signals.push((fence, initial, value));
                        absorbed += 1;
                        signal_phase = true;
                    }
                    AbsorbAction::Stop => {
                        *pending = Some(Queued(next));
                        break;
                    }
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty)
            | Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
        }
    }
    for _ in 0..signals.len() {
        fence_access::prepare_queue(queue);
    }
    KEPT.with_borrow_mut(|kept| {
        let (keys, replaced) = kept.store(lists);
        replaced.into_iter().for_each(super::list_local::retire_list);
        let recordings: Vec<&MetalList> = keys.iter().filter_map(|k| kept.0.get(k)).collect();
        submit_now_with_signals(queue as This, &Lists::Owned(&recordings), &signals);
    });
    // Main job is decremented by the worker loop; subtract every absorbed Submit/Signal here.
    if absorbed > 0 {
        depth.fetch_sub(absorbed, Ordering::AcqRel);
    }
}

#[cfg(test)]
#[test]
fn the_submit_queue_runs_jobs_in_order_and_counts_them() {
    let (done, finished) = std::sync::mpsc::channel();
    let mut ran = Vec::new();
    let q = Fifo::spawn("test submit", 2, move |n: u32| {
        std::thread::sleep(std::time::Duration::from_millis(1));
        ran.push(n);
        if n == 19 {
            done.send(std::mem::take(&mut ran)).unwrap();
        }
    })
    .expect("worker thread");
    // More jobs than the bound: pushes wait for room, and nothing is reordered or lost.
    for n in 0..20 {
        q.push(n).expect("consumer alive");
    }
    let ran = finished.recv_timeout(std::time::Duration::from_secs(10)).expect("all jobs ran");
    assert_eq!(ran, (0..20).collect::<Vec<_>>());
    let started = std::time::Instant::now();
    while q.depth.load(Ordering::Acquire) != 0 {
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "depth never returned to 0");
        std::thread::yield_now();
    }
}

#[cfg(test)]
#[test]
fn submit_coalesce_state_machine_absorbs_submits_then_signals() {
    // Two same-queue Submits with disjoint keys + one same-queue Signal → one Submit + one Signal.
    let mut keys = vec![1usize, 2];
    let mut absorbed_submits = 0;
    let mut signals = 0usize;
    let mut signal_phase = false;
    let mut pending_kind = None::<&'static str>;
    let peeked = [
        CoalesceNext::Submit {
            queue: 7,
            keys: &[3, 4],
        },
        CoalesceNext::Signal { queue: 7 },
        CoalesceNext::Other,
    ];
    for next in peeked {
        match try_absorb_submit_or_signal(7, &keys, absorbed_submits, signals, signal_phase, next) {
            AbsorbAction::TakeSubmit => {
                if let CoalesceNext::Submit { keys: more, .. } = next {
                    keys.extend_from_slice(more);
                    absorbed_submits += 1;
                }
            }
            AbsorbAction::TakeSignal => {
                signals += 1;
                signal_phase = true;
            }
            AbsorbAction::Stop => {
                pending_kind = Some(match next {
                    CoalesceNext::Submit { .. } => "submit",
                    CoalesceNext::Signal { .. } => "signal",
                    CoalesceNext::Other => "other",
                });
                break;
            }
        }
    }
    assert_eq!(keys, vec![1, 2, 3, 4]);
    assert_eq!(absorbed_submits, 1);
    assert_eq!(signals, 1);
    assert_eq!(pending_kind, Some("other"));

    // Duplicate list key between two same-queue Submits → not coalesced (FIFO preserved).
    assert_eq!(
        try_absorb_submit_or_signal(
            1,
            &[10, 11],
            0,
            0,
            false,
            CoalesceNext::Submit {
                queue: 1,
                keys: &[11, 12],
            },
        ),
        AbsorbAction::Stop
    );

    // Submit → Signal → Submit: second Submit must not absorb before the Signal runs.
    assert_eq!(
        try_absorb_submit_or_signal(
            1,
            &[1],
            0,
            1,
            true,
            CoalesceNext::Submit {
                queue: 1,
                keys: &[2],
            },
        ),
        AbsorbAction::Stop
    );

    // Submit(q1) → Wait(q1) → Submit(q1): Wait stops coalescing.
    assert_eq!(
        try_absorb_submit_or_signal(1, &[1], 0, 0, false, CoalesceNext::Other),
        AbsorbAction::Stop
    );
}

/// Where a submission's lists are: the title's, locked one at a time, or ones the submit thread owns.
pub(super) enum Lists<'a> {
    Live(&'a [This]),
    Owned(&'a [&'a MetalList]),
}

impl Lists<'_> {
    pub(super) fn each(&self, mut f: impl FnMut(&MetalList)) {
        match self {
            Lists::Live(lists) => {
                for &l in lists.iter().filter(|l| !l.is_null()) {
                    f(&crate::list::native(l).lock().unwrap_or_else(|e| e.into_inner()));
                }
            }
            Lists::Owned(lists) => lists.iter().for_each(|&l| f(l)),
        }
    }
}

/// Submission order, also held when an A/B phase changes at a present boundary.
static SUBMIT_ORDER: Mutex<()> = Mutex::new(());

/// `ExecuteCommandLists`.
pub(crate) fn submit(queue: This, lists: &[This]) {
    frame_time::count(Metric::Submits, 1);
    if env_set!("BAREMETAL_TRACE_WRITES") {
        tracing::warn!("submit to queue {queue:p}: lists {lists:?}");
    }
    if let Some(w) = submit_worker() {
        let live = || lists.iter().filter(|l| !l.is_null());
        let taken = live()
            .map(|&l| {
                let mut list = crate::list::native(l).lock().unwrap_or_else(|e| e.into_inner());
                if list.fast.taken {
                    // Executed again without `Reset`: the thread resubmits the recording it kept.
                    frame_time::count(Metric::SubmitReexec, 1);
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| tracing::warn!("a list executed again without Reset: resubmitting its kept recording"));
                    return (l as usize, None);
                }
                let recording = std::mem::take(&mut *list);
                list.fast.taken = true;
                (l as usize, Some(recording))
            })
            .collect();
        // Move completed draw/clear marks to `PENDING_DREW` without acquiring `TITLE`; the submit
        // worker drains them before sync/probes so `submit` never blocks the title thread.
        defer_drew();
        enqueue(w, Job::Submit { queue: queue as usize, lists: taken });
        return;
    }
    submit_now(queue, &Lists::Live(lists));
}

/// Moves recorded draw/clear targets from [`DREW`] into [`PENDING_DREW`] without touching `TITLE`.
fn defer_drew() {
    if !DREW_ANY.load(Ordering::Acquire) {
        return;
    }
    let taken = {
        let mut drew = DREW.lock().unwrap_or_else(|e| e.into_inner());
        DREW_ANY.store(false, Ordering::Release);
        if drew.is_empty() {
            return;
        }
        std::mem::take(&mut *drew)
    };
    let mut pending = PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_empty() {
        *pending = taken;
    } else {
        pending.extend(taken);
    }
    PENDING_DREW_ANY.store(true, Ordering::Release);
}

/// Applies all submitted-but-unsynced [`PENDING_DREW`] marks to `t`.
fn drain_pending_drew(t: &mut MetalTitle) {
    if !PENDING_DREW_ANY.load(Ordering::Acquire) {
        return;
    }
    let taken = {
        let mut pending = PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner());
        PENDING_DREW_ANY.store(false, Ordering::Release);
        if pending.is_empty() {
            return;
        }
        std::mem::take(&mut *pending)
    };
    for key in taken {
        let _ = t.realize(key);
        t.gpu_written(key);
    }
}

/// A list's kept recording goes when the list is reset or released.
pub(crate) fn forget_list(this: This) {
    if this.is_null() {
        return;
    }
    let Some(w) = submit_worker() else { return };
    if crate::list::native(this).lock().unwrap_or_else(|e| e.into_inner()).fast.taken {
        enqueue(w, Job::ForgetList(this as usize));
    }
}

fn submit_now(queue: This, lists: &Lists) {
    submit_now_with_signals(queue, lists, &[]);
}

fn submit_now_with_signals(queue: This, lists: &Lists, signals: &[(usize, u64, u64)]) {
    // One submission at a time, in the order they came: the lock below is let go while the
    // textures are read, and the next submission must not overtake this one meanwhile.
    let order_wait = Timer::new(Metric::OrderWait);
    let _order = SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    drop(order_wait);
    // s344: coalesce REFRESH_DUE offlock flushes across HoldSync takes into one end flush
    // (submit_synced already pumps under HoldSubmit before we return to the guest).
    let _coalesce = SubmitPumpCoalesce(super::pump_offlock::begin_coalesce());
    // Cap mid-frame global CB flights strictly outside `TITLE.lock()` (single atomic load fast path
    // below 42; drains to 38 when a single heavy frame approaches AGX's ~48-CB cliff).
    {
        let _pacing = SubmitPacingGuard::enter();
        baremetal_metal::gfx::pace_submit_flights();
    }
    struct SubmitInProgressGuard;
    impl Drop for SubmitInProgressGuard {
        fn drop(&mut self) {
            SUBMIT_IN_PROGRESS.store(false, Ordering::Release);
        }
    }
    SUBMIT_IN_PROGRESS.store(true, Ordering::Release);
    let _submit_in_progress = SubmitInProgressGuard;
    fence_access::prepare_queue(queue as usize);
    // Arm SubmitHandoff after `pace_submit_flights()` so the timer coalesces at most one tick
    // across off-lock probe/prepare while never starving a submit waiting on GPU CB completions.
    let mut handoff = super::timer_wake::SubmitHandoff::default();
    handoff.arm();
    // Tests share one title and count the uploads of their own `sync_dirty` calls, which another
    // test's submission with textures read but not yet uploaded would upset: there the lock is
    // kept from the probes to the uploads (`Title::submit`), outside [`production_paths`].
    let unlocked = production();
    // The lists' snapshots hold `Rc`s the recording threads share: they are taken and dropped
    // under the title lock, once here and once for the submission below.
    let segments = |t: &mut MetalTitle| {
        let _segments = Timer::new(Metric::Segments);
        let mut segments = Vec::new();
        lists.each(|l| segments.extend(super::list_local::build_segments(t, l)));
        segments
    };
    let mut named = Default::default();
    if unlocked {
        static OFFLOCK_PROBES: OnceLock<bool> = OnceLock::new();
        let offlock_probes = *OFFLOCK_PROBES.get_or_init(|| std::env::var("BAREMETAL_SYNC_PROBES_OFFLOCK").as_deref() != Ok("0"));
        let mut probes = None;
        // BAREMETAL_PROBES_ASYNC=1: the probe reads run on a worker thread ([`ProbeWorker`]);
        // a submission applies what the worker finished since the last one and hands it the next
        // round only when it is idle, so the title's submitting thread never waits for the reads.
        let worker = offlock_probes.then(probe_worker).flatten();
        let finished = worker.and_then(ProbeWorker::take_finished);
        let hand_over = worker.is_some_and(ProbeWorker::idle);
        // Coalesce deferred descriptor mirrors and look up view records off `TITLE` before sync.
        let mut prepared_sync = prepare_deferred_offlock();
        let prepared_bake = super::packet_prep::bake::prepare(lists);
        let mut jobs = with_title_draining_kind(Metric::HoldSync, &mut prepared_sync, |t| {
            let _t = Timer::new(Metric::SyncJobs);
            if t.holds() {
                // Skip `t.pump()` under HoldSync only when `held_fence_wait_heads()` proves every
                // held queue head is a pure FenceWait whose Metal fence is still incomplete (no
                // ValueWait, Unmade, holds_fills, ghosts, hold_limit, or lowerable signal).
                let all_fences_pending = t.held_fence_wait_heads().is_some_and(|heads| {
                    !heads.is_empty()
                        && heads.iter().all(|(f, target)| {
                            baremetal_backend::backend::ComputeBackend::completed(
                                &t.host.backend,
                                f,
                            ) < *target
                        })
                });
                if !all_fences_pending {
                    t.pump();
                    note_pump_ran();
                }
            }
            drain_pending_drew(t);
            take_dispatch_writes(t);
            {
                let _named = Timer::new(Metric::SyncNamed);
                named = t.keep_submission_names(lists, prepared_bake, |_| Vec::new());
            }
            // BAREMETAL_PROBE_ONCE_A_FRAME=1 (from the Halfwave Metal fork, 0xjohnnydev): only the
            // first submission of a frame takes a round of probes; the others sync what is already
            // known dirty or not loaded (`Title::take_probe_round`).
            let frame = crate::frame::current();
            let jobs = if let Some(w) = worker {
                let mut earlier = finished.map(|results| t.apply_probes(results)).unwrap_or_default();
                let mut jobs = if hand_over && t.take_probe_round(frame) {
                    let (initial, snapshot) = t.probe_jobs();
                    w.hand_over(snapshot);
                    initial
                } else if hand_over {
                    let (initial, blank) = t.blank_probe_jobs();
                    if let Some(snapshot) = blank {
                        w.hand_over(snapshot);
                    }
                    initial
                } else {
                    t.dirty_jobs()
                };
                // Keep the current write-event snapshot when both rounds name the same copy.
                use super::textures::write_watch::{Mode, mode};
                if matches!(mode(), Mode::On | Mode::Blank | Mode::Hot) {
                    jobs.extend(earlier);
                    jobs
                } else {
                    earlier.extend(jobs);
                    earlier
                }
            } else if !t.take_probe_round(frame) {
                if offlock_probes {
                    let (jobs, blank) = t.blank_probe_jobs();
                    probes = blank;
                    jobs
                } else {
                    t.dirty_jobs()
                }
            } else if offlock_probes {
                let (jobs, snapshot) = t.probe_jobs();
                probes = Some(snapshot);
                jobs
            } else { t.sync_jobs() };
            if jobs.is_empty() && probes.is_none() {
                handoff.arm();
            }
            jobs
        })
        .unwrap_or_default();
        recycle_prepared(prepared_sync);
        if worker.is_some() {
            let mut keys = baremetal_core::fast_hash::HashSet::default();
            jobs.retain(|j| keys.insert(j.key));
        }
        if let Some(probes) = probes {
            // Reclaim any finished detached upload round so the kept helpers are free for probes.
            super::textures::join_uploads();
            let timer = Timer::new(Metric::SyncProbe);
            let results = super::textures::read_probes(probes);
            drop(timer);
            let extra = with_title_kind(Metric::HoldSync, |t| {
                let _t = Timer::new(Metric::SyncApplyProbes);
                t.apply_probes(results)
            })
            .unwrap_or_default();
            let mut keys: baremetal_core::fast_hash::HashSet<_> = jobs.iter().map(|j| j.key).collect();
            jobs.extend(extra.into_iter().filter(|j| keys.insert(j.key)));
        }
        for batch in super::textures::batches(jobs) {
            // The last batch's uploads may still run: this one's prepare wants the helpers.
            super::textures::join_uploads();
            // Without the lock: the title's other threads go on recording.
            let prepare = Timer::new(Metric::SyncPrepare);
            let prepared = super::textures::prepare(&batch);
            drop(prepare);
            let pending = with_title_kind(Metric::HoldSync, |t| {
                let _t = Timer::new(Metric::SyncUpload);
                t.begin_sync_apply(prepared)
            });
            if let Some(mut pending) = pending
                && pending.has_uploads()
            {
                struct ClearUploadFlag(bool);
                impl Drop for ClearUploadFlag {
                    fn drop(&mut self) {
                        if self.0 {
                            with_title_kind(Metric::HoldSync, |t| {
                                t.upload_in_flight = false;
                            });
                        }
                    }
                }
                let mut guard = ClearUploadFlag(true);
                let upload_offlock = Timer::new(Metric::SyncPrepare);
                if !super::textures::start_sync_uploads(&mut pending) {
                    super::textures::execute_sync_uploads(&pending);
                }
                drop(upload_offlock);
                with_title_kind(Metric::HoldSync, |t| {
                    let _t = Timer::new(Metric::SyncUpload);
                    t.finish_sync_apply(pending);
                });
                guard.0 = false;
            }
        }
    }
    // Prepare any deferred descriptor mirrors off `TITLE` before the submit critical section
    // (covers both the `!unlocked` path and descriptors queued during off-lock texture prep).
    let mut prepared_submit = prepare_deferred_offlock();
    handoff.arm();
    with_title_draining_kind(Metric::HoldSubmit, &mut prepared_submit, |t| {
        if super::textures::barrier_ownership() {
            drain_barrier_owned(t);
            if !unlocked {
                for key in t.host.take_gpu_written() {
                    t.gpu_written(key);
                }
            }
        }
        // Resolve list-local render targets and clears first so newly created targets are
        // realized before `gpu_written` marks them GPU-owned.
        let segments = {
            let _t = Timer::new(Metric::SubmitPrepTitle);
            segments(t)
        };
        // What the GPU drew, cleared or wrote through views is no longer filled from title
        // memory, which the title changes under its render targets (noise uploaded over them).
        drain_pending_drew(t);
        let drew = if DREW_ANY.load(Ordering::Acquire) {
            let mut d = DREW.lock().unwrap_or_else(|e| e.into_inner());
            DREW_ANY.store(false, Ordering::Release);
            std::mem::take(&mut *d)
        } else {
            std::collections::BTreeSet::new()
        };
        for key in drew.into_iter().chain(t.host.take_gpu_written()) {
            let _ = t.realize(key);
            t.gpu_written(key);
        }
        // Textures made while this submission read title memory off the lock: their first upload
        // before the work below writes them, not at the next sync over what it wrote.
        if unlocked && super::textures::load_before_write() {
            t.load_before_gpu_writes();
        }
        super::hw_rt_feed::drain(t);
        // A queue that cannot be made yet still takes the work: the pump makes it when the work
        // may run, or pays the work's value writes on the CPU (#532).
        let _ = t.ensure_queue(queue as usize);
        if signals.is_empty() {
            if unlocked {
                t.submit_synced(queue as usize, segments);
            } else {
                t.submit(queue as usize, segments);
            }
        } else {
            // Coalesced Signals only arrive from the submit worker (unlocked sync already done).
            t.submit_with_signals(queue as usize, segments, signals);
        }
        // `submit_*` above already ran `t.pump()`. Reset the pre-lock timer yield allowance, and
        // when `REFRESH_DUE` (or a PUMP_OFFLOCK defer) arrived mid-submit, publish completed fences
        // here and clear the flags so neither `TitleGuard::drop` nor `SubmitPumpCoalesce::drop`
        // runs a duplicate `t.pump()`.
        note_pump_ran();
        if REFRESH_DUE.load(Ordering::Acquire) || super::pump_offlock::deferred() {
            publish_completed_fences(t);
            REFRESH_DUE.store(false, Ordering::Release);
            REFRESH_DEFERS.store(0, Ordering::Release);
            super::pump_offlock::clear_deferred();
        }
        t.finish_submission_names(named);
        // `BAREMETAL_TRACE_DESCRIPTORS=sites`: the heaps' pages are closed again for the next
        // interval, so the title's first store into each is seen.
        if super::descriptor_trace::sites() {
            baremetal_platform::watch::watch(&t.host.heap_ranges());
        }
    });
    drain_offlock_arenas();
    recycle_prepared(prepared_submit);
}

pub(crate) fn queue_signal(queue: This, fence: This, value: u64) {
    let initial = crate::fence::initial(fence);
    send(Job::Signal { queue: queue as usize, fence: fence as usize, initial, value });
}

pub(crate) fn queue_wait(queue: This, fence: This, value: u64) {
    let initial = crate::fence::initial(fence);
    send(Job::Wait { queue: queue as usize, fence: fence as usize, initial, value });
}

pub(crate) fn queue_released(queue: This) {
    send(Job::QueueReleased(queue as usize));
}

/// `ID3D12Fence::Signal`.
pub(crate) fn fence_signal(fence: This, value: u64) -> bool {
    if fence_access::signal(fence, value).is_some() {
        return true;
    }
    let initial = crate::fence::initial(fence);
    with_title_kind(Metric::HoldFence, |t| {
        let _pause = fence_access::pause_offlock_publish();
        t.signal_cpu(fence as usize, initial, value);
        note_pump_ran();
        crate::fence::set(fence, value);
    })
    .is_some()
}

/// Syncs fence `fence`'s completed value from the host, queues pumped first. When `TITLE` is
/// contended by an active `submit_now`, flags `REFRESH_DUE` (so `TitleGuard::drop` publishes
/// completed fence values immediately on unlock) instead of stalling the polling thread.
pub(crate) fn fence_poll(fence: This) {
    frame_time::count(Metric::FencePolls, 1);
    if fence_access::read(fence, None).is_some() {
        return;
    }
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    #[cfg(not(test))]
    {
        use std::sync::atomic::AtomicU64;
        static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
        static LAST_POLL_US: AtomicU64 = AtomicU64::new(0);
        const MIN_POLL_GAP_US: u64 = 250;
        let now_us = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64;
        let prev = LAST_POLL_US.load(Ordering::Relaxed);
        if now_us.saturating_sub(prev) < MIN_POLL_GAP_US
            || LAST_POLL_US
                .compare_exchange(prev, now_us, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
    }
    let initial = crate::fence::initial(fence);
    if let Some(mut guard) = try_lock_kind(Metric::HoldFence) {
        let ran = with_guard_current(&mut guard, |t| {
            let got = lock_traced().then(std::time::Instant::now);
            t.pump();
            note_pump_ran();
            let value = t.fence_value(fence as usize, initial);
            crate::fence::sync_host(fence, value);
            got
        });
        drop(guard);
        if let Some(got) = ran {
            if let Some(got) = got {
                note_lock(("fence_poll", 0), std::time::Duration::ZERO, got.elapsed());
            }
            return;
        }
    } else if SUBMIT_IN_PROGRESS.load(Ordering::Acquire) {
        REFRESH_DUE.store(true, Ordering::Release);
        return;
    }
    with_title_kind(Metric::HoldFence, |t| {
        t.pump();
        note_pump_ran();
        let value = t.fence_value(fence as usize, initial);
        crate::fence::sync_host(fence, value);
    });
}

/// `GetCompletedValue` of a fence that has no GPU behind it yet: nothing to ask.
pub(crate) fn fence_released(fence: This) {
    // The fence's state is read and written at once on this thread: a queued forget could wipe a
    // new fence that took the address.
    if let Some(w) = submit_worker() {
        flush(w);
    }
    with_title_kind(Metric::HoldResource, |t| {
        t.forget_fence(fence as usize);
        fence_access::forget_fence(fence as usize);
    });
}

/// Blocks until fence `fence` reaches `value` (the title's `SetEventOnCompletion` with no event):
/// held work keeps moving while it waits. False after `timeout`.
pub(crate) fn fence_wait(fence: This, value: u64, timeout: std::time::Duration) -> bool {
    let _fence_waiter = FenceWaiterGuard::enter();
    let _wait = Timer::counted(Metric::FenceWait, Metric::FenceWaits);
    let initial = crate::fence::initial(fence);
    let start = std::time::Instant::now();
    loop {
        // Nothing held to pump: block on the GPU's event, a few ms at a time so work another
        // thread holds meanwhile still gets pumped. Held work to release: poll as before.
        enum Step {
            Reached,
            Poll,
            Block(Box<dyn FnOnce(u64) -> bool>),
        }
        let offlock = fence_access::read(fence, Some(value)).map(|(done, blocker)| {
            if done >= value { Step::Reached } else { blocker.map_or(Step::Poll, Step::Block) }
        });
        let step = offlock.or_else(|| with_title_kind(Metric::HoldFence, |t| {
            t.pump();
            note_pump_ran();
            let done = t.fence_value(fence as usize, initial);
            crate::fence::sync_host(fence, done);
            if done >= value {
                Step::Reached
            } else {
                t.blocker(fence as usize, initial, value).map_or(Step::Poll, Step::Block)
            }
        }));
        let left = timeout.saturating_sub(start.elapsed());
        match step {
            None => return false,
            Some(Step::Reached) => return true,
            _ if left.is_zero() => return false,
            Some(Step::Block(block)) => {
                block((left.as_millis() as u64).clamp(1, 4));
            }
            Some(Step::Poll) => std::thread::sleep(std::time::Duration::from_micros(200)),
        }
    }
}

// --- present ---

/// Gives the host the app's drawable layer (a `CAMetalLayer`, by address; it must outlive the
/// host): frames the title presents are drawn into it from then on. Without one, `PresentX` shows
/// nothing.
pub fn set_layer(layer: *mut std::ffi::c_void) -> Result<(), String> {
    with_title(|t| t.set_surface(layer)).unwrap_or_else(|| Err("no native host GPU".into()))
}

/// A layer drawing to the host's device, `width` by `height`, for an app that has none (or a test):
/// hand [`baremetal_metal::present::Layer::as_ptr`] to [`set_layer`] and keep the layer alive.
pub fn create_layer(width: usize, height: usize) -> Result<baremetal_metal::present::Layer, String> {
    with_title(|t| t.host.backend.create_layer(width, height)).ok_or_else(|| "no native host GPU".into())
}

/// `BAREMETAL_TRACE_TARGETS=1`: per frame, what drew into or cleared which title texture, and what
/// was presented (logged at each present).
pub(crate) fn tracing_targets() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("BAREMETAL_TRACE_TARGETS"))
}

/// Draws and clears by title texture since the last present, and dropped texture operations.
static TRACE: Mutex<Option<std::collections::HashMap<usize, [u32; 3]>>> = Mutex::new(None);
/// Draws dropped since the last present, by reason (with `BAREMETAL_TRACE_TARGETS`).
static DROP_REASONS: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
/// Draws dropped since the last present for want of a host pipeline, by shaders and targets.
static DROP_PIPES: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
static DROPPED_OPS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Textures a recorded draw or clear writes, made the GPU's ([`Title::gpu_written`]) at the next
/// submission.
static DREW: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());
static DREW_ANY: AtomicBool = AtomicBool::new(false);

/// Targets moved out of [`DREW`] at async `submit` and applied before the worker's next sync or
/// any earlier `texture_cpu_written` on the title thread.
static PENDING_DREW: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());
static PENDING_DREW_ANY: AtomicBool = AtomicBool::new(false);

/// Textures marked GPU-owned by an enhanced barrier (`UNDEFINED` or `DISCARD`) while recording,
/// drained before `sync_jobs` so `Watch` and `unloaded` skip them.
static BARRIER_OWNED: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());
static BARRIER_OWNED_ANY: AtomicBool = AtomicBool::new(false);

pub(crate) fn barrier_gpu_owned(resource: This) {
    if !resource.is_null() && crate::resource::is_resource(resource) {
        BARRIER_OWNED.lock().unwrap_or_else(|e| e.into_inner()).insert(resource as usize);
        BARRIER_OWNED_ANY.store(true, Ordering::Release);
    }
}

/// Before a submission's sync reads title memory: the barrier-owned textures
/// (`BAREMETAL_BARRIER_OWNERSHIP`), and under it or `BAREMETAL_WRITTEN_BEFORE_SYNC` what earlier
/// submissions' dispatches wrote, are the GPU's (off, those marks are taken after the sync, so a
/// change in their memory meanwhile is still uploaded over what the dispatches wrote).
pub(super) fn take_dispatch_writes(t: &mut MetalTitle) {
    if super::textures::barrier_ownership() {
        drain_barrier_owned(t);
    }
    if super::textures::barrier_ownership() || super::textures::written_before_sync() {
        for key in t.host.take_gpu_written() {
            t.gpu_written(key);
        }
    }
}

pub(crate) fn drain_barrier_owned(t: &mut MetalTitle) {
    if !BARRIER_OWNED_ANY.load(Ordering::Acquire) {
        return;
    }
    let owned = {
        let mut b = BARRIER_OWNED.lock().unwrap_or_else(|e| e.into_inner());
        BARRIER_OWNED_ANY.store(false, Ordering::Release);
        std::mem::take(&mut *b)
    };
    for key in owned {
        t.gpu_owned_by_barrier(key);
    }
}

/// A texture made in layout `UNDEFINED` (`create_at_address`): GPU-owned from creation, before
/// any view realizes it, so it never shares a memory-watched copy (`identical_copy`).
pub(crate) fn created_gpu_owned(resource: This) {
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    let key = resource as usize;
    if TITLE_READY.load(Ordering::Acquire) {
        enqueue_resource_op(ResourceOp::CreatedGpuOwned { key });
        return;
    }
    with_title_kind(Metric::HoldResource, |t| t.gpu_owned_by_barrier(key));
}

pub(crate) fn texture_cpu_written(resource: This, unmapped: bool) {
    if resource.is_null() || FAILED.load(Ordering::Relaxed) {
        return;
    }
    let key = resource as usize;
    // A draw recorded but not yet submitted still runs after this CPU write: `DREW` keeps it.
    if BARRIER_OWNED_ANY.load(Ordering::Acquire) {
        let mut b = BARRIER_OWNED.lock().unwrap_or_else(|e| e.into_inner());
        b.remove(&key);
        if b.is_empty() {
            BARRIER_OWNED_ANY.store(false, Ordering::Release);
        }
    }
    let was_pending_drew = if PENDING_DREW_ANY.load(Ordering::Acquire) {
        let mut p = PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner());
        let removed = p.remove(&key);
        if p.is_empty() {
            PENDING_DREW_ANY.store(false, Ordering::Release);
        }
        removed
    } else {
        false
    };
    if TITLE_READY.load(Ordering::Acquire) {
        enqueue_resource_op(ResourceOp::TextureCpuWritten { key, unmapped, was_pending_drew });
        return;
    }
    with_title_kind(Metric::HoldResource, |t| {
        if was_pending_drew {
            let _ = t.realize(key);
            t.gpu_written(key);
        }
        t.cpu_wrote_texture(key, unmapped);
    });
}

pub(super) fn mark_targets_drawn(keys: &[usize]) {
    if keys.is_empty() {
        return;
    }
    let mut drew = DREW.lock().unwrap_or_else(|e| e.into_inner());
    for &k in keys {
        drew.insert(k);
    }
    DREW_ANY.store(true, Ordering::Release);
}

/// Counts texture `key` for the frame trace: `which` 0 drawn or copied into, 1 cleared, 2 a draw
/// into it dropped. Drawn and cleared, it is also the GPU's from the next submission on ([`DREW`]).
fn trace_bump(key: usize, which: usize) {
    if which < 2 {
        DREW.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
        DREW_ANY.store(true, Ordering::Release);
    }
    if tracing_targets() {
        TRACE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry(key).or_default()[which] += 1;
    }
}

/// `BAREMETAL_DUMP_TITLE=<dir>,<seconds>,<seconds>...`: at the first present after each time, the
/// title memory behind every 8-bit colour target drawn to since the last present is read whole,
/// the fraction of non-zero bytes logged, and the memory detiled into a scratch texture and
/// written as `<dir>/m<time>_<n>.ppm`: what the title (CPU, DMA) put there, whatever the GPU did.
#[inline(never)]
fn dump_title_memory(stats: &std::collections::HashMap<usize, [u32; 3]>) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static DONE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let start = START.get_or_init(std::time::Instant::now);
    let Ok(v) = std::env::var("BAREMETAL_DUMP_TITLE") else { return };
    let mut parts = v.split(',');
    let dir = parts.next().unwrap_or(".").to_owned();
    let now = start.elapsed().as_secs();
    let Some(time) = parts
        .filter_map(|p| p.parse::<u64>().ok())
        .find(|&t| now >= t && !DONE.lock().unwrap_or_else(|e| e.into_inner()).contains(&t))
    else {
        return;
    };
    DONE.lock().unwrap_or_else(|e| e.into_inner()).push(time);
    with_title(|t| {
        for (n, key) in stats.keys().enumerate() {
            let Some(info) = crate::resource::texture_info(*key as This) else { continue };
            if !matches!(info.format, 28 | 87 | 91 | 29) {
                continue;
            }
            let tiled = super::textures::read_memory(info.memory, info.size);
            let nz = tiled.iter().filter(|&&b| b != 0).count();
            tracing::info!(time, n, key = format!("{key:#x}"), at = format!("{:#x}", info.memory as usize), size = info.size, nonzero = nz, fraction = nz as f64 / tiled.len().max(1) as f64, "title memory of a colour target");
            let Some(desc) = info.desc() else { continue };
            let Ok(tex) = t.host.texture(&desc) else { continue };
            if super::textures::upload(&t.host.backend, &tex, &info, &tiled).is_err() {
                continue;
            }
            let (w, h) = (info.width as usize, info.height as usize);
            let mut px = vec![0u8; w * h * 4];
            baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut px, w * 4, w * h * 4);
            let bgra = matches!(info.format, 87 | 91);
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            write_dump(&dir, &format!("m{time}_{n}.ppm"), &out);
        }
    });
}

/// Writes one image of a dump switch (`BAREMETAL_DUMP_TITLE`, `BAREMETAL_DUMP_TARGETS`,
/// `BAREMETAL_TRACE_PASSES`) into `dir`, making the folder first. The first write that fails is
/// logged; later failures are not, so a bad folder costs one line, not one per image.
fn write_dump(dir: &str, name: &str, bytes: &[u8]) -> bool {
    static WARNED: AtomicBool = AtomicBool::new(false);
    let dir = std::path::Path::new(dir);
    let result = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(dir.join(name), bytes));
    if let Err(e) = &result {
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(error = %e, "dump image {} not written (later failures are not logged)", dir.join(name).display());
        }
    }
    result.is_ok()
}

#[cfg(test)]
#[test]
fn a_dump_makes_its_folder_and_reports_a_write_it_cannot_make() {
    let base = std::env::temp_dir().join(format!("baremetal-dump-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("not/made/yet");
    assert!(write_dump(dir.to_str().unwrap(), "p0.ppm", b"P6\n1 1\n255\n\0\0\0"));
    assert_eq!(std::fs::read(dir.join("p0.ppm")).unwrap().len(), 14);
    // A file where the folder should be: the write fails and says so, without a panic.
    let blocked = base.join("file");
    std::fs::write(&blocked, b"").unwrap();
    assert!(!write_dump(blocked.join("sub").to_str().unwrap(), "p1.ppm", b""));
    let _ = std::fs::remove_dir_all(&base);
}

/// `BAREMETAL_DUMP_TARGETS=<dir>,<seconds>`: once, at the first present after that many seconds,
/// every 8-bit colour target drawn to since the last present is written as `<dir>/t<n>.ppm`; HDR
/// and packed colour targets (DXGI 2, 10, 24, 26, 67) are tone-mapped into `..._f<format>.ppm`, their range logged.
fn dump_targets(stats: &std::collections::HashMap<usize, [u32; 3]>) {
    use std::sync::atomic::AtomicBool;
    static DONE: AtomicBool = AtomicBool::new(false);
    static LAST: Mutex<Option<u64>> = Mutex::new(None);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    let Ok(v) = std::env::var("BAREMETAL_DUMP_TARGETS") else { return };
    // `<dir>,<seconds>[,<every>]`: from that second on, once or every that many seconds.
    let mut parts = v.split(',');
    let dir = parts.next().unwrap_or(".").to_owned();
    let secs = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(25);
    let every = parts.next().and_then(|s| s.parse::<u64>().ok());
    let now = start.elapsed().as_secs();
    let due = match (every, *LAST.lock().unwrap_or_else(|e| e.into_inner())) {
        (Some(e), Some(last)) => now >= last + e,
        _ => true,
    };
    if now < secs || !due || (every.is_none() && DONE.swap(true, Ordering::Relaxed)) {
        return;
    }
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
    // Which frame the dumps are of, and whether `BAREMETAL_SKIP_DRAWS` dropped its draws.
    tracing::info!(present = PRESENTS.load(Ordering::Relaxed), skip_draws = skipping().is_some(), secs = now, "targets dumped of this frame");
    with_title(|t| {
        for (n, key) in stats.keys().enumerate() {
            let Some(info) = crate::resource::texture_info(*key as This) else { continue };
            let (w, h) = (info.width as usize, info.height as usize);
            if let Some(bpp) = hdr_target_bpp(info.format) {
                // HDR and packed colour targets: tone-mapped to 8 bits, with their range logged.
                let Some(tex) = t.texture_of(*key) else { continue };
                let mut raw = vec![0u8; w * h * bpp];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                let rgb: Vec<[f32; 3]> = raw.chunks_exact(bpp).map(|p| decode_hdr(info.format, p)).collect();
                let finite = rgb.iter().flatten().filter(|v| v.is_finite());
                let (mut max, mut sum, mut count, mut lit) = (0f32, 0f64, 0usize, 0usize);
                for v in finite {
                    max = max.max(*v);
                    sum += f64::from(*v);
                    count += 1;
                    lit += usize::from(*v > 1e-4);
                }
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                out.extend(rgb.iter().flat_map(|c| c.map(|v| if v.is_finite() && v > 0.0 { ((v / (1.0 + v)).sqrt() * 255.0) as u8 } else { 0 })));
                write_dump(&dir, &format!("t{n}_{now}_{:x}_f{}.ppm", info.memory as usize, info.format), &out);
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, max, mean = sum / count.max(1) as f64, lit = lit as f64 / (rgb.len() * 3).max(1) as f64, "target dumped");
                continue;
            }
            // 16- and 32-bit single-channel targets (depth and shadow maps among them): no image,
            // but how much of the target differs from its first texel says whether anything was
            // rasterised into it. Depth with stencil (DXGI 19, 20, 44 to 47) cannot be read back.
            if let Some(bpp) = match info.format { 53..=59 => Some(2usize), 39..=43 => Some(4), _ => None } {
                let Some(tex) = t.texture_of(*key) else { continue };
                let mut raw = vec![0u8; w * h * bpp];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                let first = raw[..bpp].to_vec();
                let differ = raw.chunks_exact(bpp).filter(|p| *p != first.as_slice()).count();
                let distinct = raw.chunks_exact(bpp).step_by(7).collect::<std::collections::HashSet<_>>().len();
                let grey = |p: &[u8]| if bpp == 2 { p[1] } else { (f32::from_le_bytes([p[0], p[1], p[2], p[3]]).clamp(0.0, 1.0) * 255.0) as u8 };
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                out.extend(raw.chunks_exact(bpp).flat_map(|p| [grey(p); 3]));
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("t{n}_{now}_{:x}_single{}.ppm", info.memory as usize, info.format)), out);
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, first = format!("{first:02x?}"), differ = differ as f64 / (w * h).max(1) as f64, distinct, "single-channel target dumped");
                continue;
            }
            // Two-channel half floats (DXGI 34, motion vectors among them): the texels as they
            // are, with each channel's mean and largest magnitude logged.
            if info.format == 34 {
                let Some(tex) = t.texture_of(*key) else { continue };
                let mut raw = vec![0u8; w * h * 4];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * 4, w * h * 4);
                let (mut sum, mut max) = ([0f64; 2], [0f32; 2]);
                for (i, p) in raw.chunks_exact(2).enumerate() {
                    let v = half(p[0], p[1]).abs();
                    if v.is_finite() {
                        sum[i % 2] += f64::from(v);
                        max[i % 2] = max[i % 2].max(v);
                    }
                }
                write_dump(&dir, &format!("t{n}_{now}_{:x}_rg{}.bin", info.memory as usize, info.format), &raw);
                let mean = sum.map(|s| s / (w * h).max(1) as f64);
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, mean_abs = ?mean, max_abs = ?max, "two-channel target dumped");
                continue;
            }
            if !matches!(info.format, 28 | 87 | 91 | 29) {
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, draws = ?stats.get(key), "target not dumped (format not read back)");
                continue;
            }
            let Some(tex) = t.texture_of(*key) else { continue };
            let mut px = vec![0u8; w * h * 4];
            baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut px, w * 4, w * h * 4);
            let bgra = matches!(info.format, 87 | 91);
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            write_dump(&dir, &format!("t{n}_{now}_{:x}.ppm", info.memory as usize), &out);
            // The alpha channel as grey.
            let mut alpha = format!("P6\n{w} {h}\n255\n").into_bytes();
            alpha.extend(px.as_chunks::<4>().0.iter().flat_map(|p| [p[3], p[3], p[3]]));
            write_dump(&dir, &format!("t{n}_{now}_{:x}_alpha.ppm", info.memory as usize), &alpha);
            tracing::info!(n, key = format!("{key:#x}"), w, h, "target dumped");
        }
    });
}

/// Bytes per texel for HDR and packed colour targets decoded by [`decode_hdr`].
fn hdr_target_bpp(format: u32) -> Option<usize> {
    match format {
        2 => Some(16),
        10 => Some(8),
        24 | 26 | 67 => Some(4),
        _ => None,
    }
}

/// One texel of an HDR or packed colour target (DXGI 2, 10, 24, 26, 67) as linear RGB.
fn decode_hdr(format: u32, p: &[u8]) -> [f32; 3] {
    let word = |i: usize| u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
    // The magnitude of a small float with `mbits` mantissa bits and a 5-bit exponent.
    let small = |v: u32, mbits: u32| {
        let (e, m) = ((v >> mbits) & 0x1f, v & ((1 << mbits) - 1));
        match (e, m) {
            (0, m) => m as f32 * 2f32.powi(-14 - mbits as i32),
            (31, 0) => f32::INFINITY,
            (31, _) => f32::NAN,
            _ => (1.0 + m as f32 / (1 << mbits) as f32) * 2f32.powi(e as i32 - 15),
        }
    };
    match format {
        2 => [0, 4, 8].map(|i| f32::from_bits(word(i))),
        10 => [0, 2, 4].map(|i| {
            let h = u32::from(u16::from_le_bytes([p[i], p[i + 1]]));
            let v = small(h & 0x7fff, 10);
            if h >> 15 == 1 { -v } else { v }
        }),
        24 => [0, 10, 20].map(|s| ((word(0) >> s) & 0x3ff) as f32 / 1023.0),
        // RGB9E5: 9-bit mantissas (no implicit leading 1) with one shared 5-bit exponent (bias 15);
        // no infinities or NaNs.
        67 => {
            let v = word(0);
            let scale = 2f32.powi((v >> 27) as i32 - 24);
            [0, 9, 18].map(|s| ((v >> s) & 0x1ff) as f32 * scale)
        }
        _ => {
            let v = word(0);
            [small(v & 0x7ff, 6), small((v >> 11) & 0x7ff, 6), small(v >> 22, 5)]
        }
    }
}

#[test]
fn hdr_dump_preserves_non_finite_channels() {
    let rgba16 = |words: [u16; 4]| {
        let bytes: Vec<u8> = words.into_iter().flat_map(u16::to_le_bytes).collect();
        decode_hdr(10, &bytes)
    };
    let rgb11 = |r: u32, g: u32, b: u32| {
        decode_hdr(26, &(r | (g << 11) | (b << 22)).to_le_bytes())
    };

    let [r, g, b] = rgba16([0x7c00, 0xfc00, 0xfe00, 0]);
    assert_eq!(r, f32::INFINITY);
    assert_eq!(g, f32::NEG_INFINITY);
    assert!(b.is_nan());
    assert_eq!(rgba16([0x3c00, 0xb800, 1, 0]), [1.0, -0.5, 2f32.powi(-24)]);

    let [r, g, b] = rgb11(0x7c0, 0x7e0, 0x3e0);
    assert_eq!(r, f32::INFINITY);
    assert!(g.is_nan());
    assert_eq!(b, f32::INFINITY);
    assert_eq!(rgb11(0x3c0, 1, 0x1c0), [1.0, 2f32.powi(-20), 0.5]);
}

#[test]
fn hdr_dump_decodes_rgb9e5() {
    assert_eq!(hdr_target_bpp(2), Some(16));
    assert_eq!(hdr_target_bpp(10), Some(8));
    assert_eq!(hdr_target_bpp(24), Some(4));
    assert_eq!(hdr_target_bpp(26), Some(4));
    assert_eq!(hdr_target_bpp(67), Some(4));
    assert_eq!(hdr_target_bpp(28), None);

    let rgb9 = |exp: u32, r: u32, g: u32, b: u32| {
        decode_hdr(67, &((exp << 27) | (b << 18) | (g << 9) | r).to_le_bytes())
    };

    // Channel order and shared-exponent scaling.
    assert_eq!(rgb9(16, 256, 128, 64), [1.0, 0.5, 0.25]);
    assert_eq!(rgb9(24, 1, 2, 3), [1.0, 2.0, 3.0]);
    // Exponent boundaries: smallest positive (2^-24), zero at max exponent, largest finite (511 * 2^7).
    assert_eq!(rgb9(0, 1, 0, 0), [2f32.powi(-24), 0.0, 0.0]);
    assert_eq!(rgb9(31, 0, 0, 0), [0.0; 3]);
    assert_eq!(rgb9(31, 0, 0, 511), [0.0, 0.0, 65_408.0]);
    assert_eq!(decode_hdr(67, &u32::MAX.to_le_bytes()), [65_408.0; 3]);
}

/// A texture operation the native host does not do (copies, resolves), counted by the trace.
pub(crate) fn dropped_op(what: &str, dst: This, src: This) {
    TEXTURE_COPIES_DROPPED.fetch_add(1, Ordering::Relaxed);
    warn_once("a texture copy or resolve");
    // Once per operation and title formats (0: a buffer or not a texture), so a refused kind of
    // copy shows what it was.
    static SEEN: Mutex<Vec<(String, u32, u32)>> = Mutex::new(Vec::new());
    let format = |r: This| crate::resource::texture_info(r).map_or(0, |i| i.format);
    let key = (what.to_owned(), format(src), format(dst));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&key) {
        tracing::warn!(what, src_format = key.1, dst_format = key.2, "a texture copy refused (first of this kind)");
        seen.push(key);
    }
    drop(seen);
    if tracing_targets() {
        DROPPED_OPS.lock().unwrap_or_else(|e| e.into_inner()).push(format!("{what} {src:?}->{dst:?}"));
    }
}

/// `BAREMETAL_TRACE_RECORD_WRITERS`: one compute program's dispatches since the last present, run
/// or dropped: the buffers its tables hold for unordered access (title memory start and size),
/// and the textures they hold as shader resources and for unordered access.
#[derive(Default)]
struct RecordDispatches {
    buffers: std::collections::BTreeSet<(u64, u64)>,
    reads: std::collections::BTreeSet<usize>,
    writes: std::collections::BTreeSet<usize>,
}

/// `BAREMETAL_TRACE_RECORD_WRITERS`: the compute dispatches since the last present by program and
/// outcome, and each indirect mesh execution's first record address with its records and how
/// many had a group count of 0 in title memory as the execution was recorded.
#[derive(Default)]
struct RecordTrace {
    dispatches: std::collections::BTreeMap<String, RecordDispatches>,
    executions: std::collections::BTreeMap<u64, [u64; 2]>,
}

static RECORD_TRACE: Mutex<Option<RecordTrace>> = Mutex::new(None);

fn tracing_record_writers() -> bool {
    env_set!("BAREMETAL_TRACE_RECORD_WRITERS")
}

/// `BAREMETAL_TRACE_RECORD_WRITERS=<hash>[,<hash>...]`: the records watched are those of the
/// indirect dispatches of these compute shaders, not the mesh records (`None`: the mesh records).
fn record_writers_of() -> Option<&'static str> {
    static OF: OnceLock<Option<String>> = OnceLock::new();
    OF.get_or_init(|| std::env::var("BAREMETAL_TRACE_RECORD_WRITERS").ok().filter(|v| v.len() >= 16)).as_deref()
}

/// The records and zero records of the executions whose first record is inside one of `buffers`.
fn records_in(buffers: &std::collections::BTreeSet<(u64, u64)>, executions: &std::collections::BTreeMap<u64, [u64; 2]>) -> [u64; 2] {
    executions
        .iter()
        .filter(|(at, _)| buffers.iter().any(|&(start, size)| (start..start.saturating_add(size)).contains(at)))
        .fold([0; 2], |a, (_, n)| [a[0] + n[0], a[1] + n[1]])
}

#[cfg(test)]
struct TestDeferGuard;

#[cfg(test)]
impl TestDeferGuard {
    fn enter() -> Self {
        TEST_DEFER.with(|d| d.set(true));
        Self
    }
}

#[cfg(test)]
impl Drop for TestDeferGuard {
    fn drop(&mut self) {
        TEST_DEFER.with(|d| d.set(false));
    }
}

#[cfg(test)]
struct DeferredTitleCleanup {
    holder: Option<(std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>)>,
    keys: Vec<usize>,
    heap_start: Option<u64>,
    pool_info: Option<super::memory::PoolInfo>,
}

#[cfg(test)]
impl Drop for DeferredTitleCleanup {
    fn drop(&mut self) {
        use super::memory::PoolObserver;

        TEST_DEFER.with(|d| d.set(false));
        if let Some((done_tx, holder)) = self.holder.take() {
            let _ = done_tx.send(());
            let _ = holder.join();
        }
        let _ = take_deferred();
        if !self.keys.is_empty() {
            with_title(|t| {
                for &key in &self.keys {
                    t.host.release_resource(key);
                    t.texture_released(key);
                    crate::descriptor::forget(key);
                }
            });
        }
        if let Some(start) = self.heap_start.take() {
            heap_released(start);
        }
        if let Some(info) = self.pool_info.take() {
            pools().pool_released(&info);
        }
        with_title(|t| t.sync_dirty());
    }
}

#[cfg(test)]
#[test]
fn creations_and_copies_while_the_title_is_held_queue_without_waiting_and_survive_staging_reuse() {
    use super::memory::{PoolInfo, PoolObserver};

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x10000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_id = usize::MAX - 0x182;
    let pool_info = PoolInfo { id: pool_id, base, len: 0x4000, memory_entry: None };

    // Shader-visible view heap of four slots (`d0`, `d1`, `s_vis`, unused) plus a CPU-only staging
    // slot (`s_cpu` outside `HEAPS`) to cover both shader-visible and staging-only reuse.
    let slots = Box::new([0u32; 8 * 4]);
    let cpu_staging = Box::new([0u32; 8]);
    let start = slots.as_ptr() as u64;
    let s_cpu = cpu_staging.as_ptr() as u64;

    pools().pool_created(&pool_info);
    pools().mapped(base, 0x4000, &pool_info, 0);
    heap_created(start, false, 4, false);
    let mut cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: Some(start),
        pool_info: Some(pool_info),
    };
    with_title(|t| heap_of(t, start)).flatten().expect("a host heap");
    let (s_vis, d0, d1) = (start, start + 32, start + 64);
    let record = |h: u64| -> [u8; 12] {
        // SAFETY: inside `slots` or `cpu_staging`, alive until the end of the test.
        unsafe { std::ptr::read_unaligned(h as *const [u8; 12]) }
    };

    let mut placed_res = [0u32; 14];
    (
        placed_res[0],
        placed_res[4],
        placed_res[6],
        placed_res[7],
        placed_res[8],
        placed_res[9],
        placed_res[11],
    ) = (3, 16, 16, 1 | (1 << 16), 28, 1, 1);
    let mut placed_srv = [0u32; 16];
    (placed_srv[0], placed_srv[1], placed_srv[5], placed_srv[10], placed_srv[11]) =
        (28, 4, 1, base as u32, (base >> 32) as u32);
    let placed_key = super::textures::placed_key(base as u64, &placed_res);
    cleanup.keys.push(placed_key);

    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        with_title(|_| {
            held_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(10));
        });
    });
    cleanup.holder = Some((done_tx, holder));
    held_rx.recv().unwrap();

    {
        let _defer = TestDeferGuard::enter();
        let asked = std::time::Instant::now();
        // 1. Create CBV A in `s_vis`, copy `s_vis -> d0`, then overwrite `s_vis` with CBV B: neither
        // creation nor copy waits for `TITLE`.
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base as u32), (base >> 32) as u32, 256, 0], s_vis);
        let a = record(s_vis);
        crate::descriptor::copy_simple(std::ptr::null_mut(), 1, d0, s_vis, 0);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[((base + 256) as u32), ((base + 256) >> 32) as u32, 256, 0], s_vis);
        let b = record(s_vis);
        assert_ne!(a, b);

        // 2. Create a placed texture SRV in CPU-only staging slot `s_cpu`, copy `s_cpu -> d1`, and
        // immediately overwrite `s_cpu` with a CBV while `TITLE` is still held: the non-heap CBV needs
        // no queue entry, while the placed texture's captured `CreatedRealize::Placed` stays queued!
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &placed_res, &placed_srv, s_cpu);
        let tex_rec = record(s_cpu);
        crate::descriptor::copy_simple(std::ptr::null_mut(), 1, d1, s_cpu, 0);
        let queued_before_noop = DEFERRED.lock().unwrap().len();
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base as u32), (base >> 32) as u32, 256, 0], s_cpu);
        let queued_after_noop = DEFERRED.lock().unwrap().len();
        assert_eq!(queued_after_noop, queued_before_noop, "non-heap CBV creation should not enqueue work");
        assert!(asked.elapsed() < std::time::Duration::from_secs(2), "creations or copies waited for TITLE");
        assert!(DEFERRED.lock().unwrap().iter().any(|op| op.handle() == d0 && op.record() == a));
        assert!(DEFERRED.lock().unwrap().iter().any(|op| op.handle() == s_vis && op.record() == b));
        assert!(DEFERRED.lock().unwrap().iter().any(|op| op.handle() == d1 && op.record() == tex_rec));
        drop(_defer);

        if let Some((done_tx, holder)) = cleanup.holder.take() {
            done_tx.send(()).unwrap();
            holder.join().unwrap();
        }

        // Non-submit `TitleGuard` acquisitions must NOT drain `DEFERRED`.
        with_title(|_| ());
        assert!(!DEFERRED.lock().unwrap().is_empty(), "plain with_title must not drain DEFERRED");

        // Submission drains `DEFERRED` in order: `d0` shows A, `s_vis` shows B, the placed
        // texture from reused `s_cpu` is registered, and `d1` shows that placed texture.
        let mut prepared = prepare_deferred_offlock();
        with_title_draining_kind(Metric::HoldSubmit, &mut prepared, |t| {
            assert_eq!(t.host.mirrored_record(d0), Some(a), "d0 shows view A");
            assert_eq!(t.host.mirrored_record(s_vis), Some(b), "s_vis shows view B");
            assert!(t.host.knows(placed_key), "placed texture from reused staging slot was realized");
            assert_eq!(t.host.mirrored_record(d1), Some(tex_rec), "d1 shows the placed texture SRV");
        });
        drain_offlock_arenas();
        recycle_prepared(prepared);
    }
    assert!(DEFERRED.lock().unwrap().is_empty(), "the queue was drained");
    drop(cleanup);
    drop(cpu_staging);
    drop(slots);
    drop(region);
}

#[cfg(test)]
#[test]
fn a_contended_timer_refresh_runs_when_the_current_holder_unlocks() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    struct ResetRefresh;
    impl Drop for ResetRefresh {
        fn drop(&mut self) {
            REFRESH_DUE.store(false, Ordering::Release);
            super::pump_offlock::set_test_mode(None);
            super::pump_offlock::clear_deferred();
        }
    }
    let _reset = ResetRefresh;
    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence),
        crate::object::S_OK
    );
    with_title(|t| {
        // Advance the host side of `fence` without touching its guest value, and mark a timer
        // refresh due as `start_timer` does when `try_lock_kind` observes contention.
        t.signal_cpu(fence as usize, 0, 7);
        assert_eq!(crate::fence::value(fence), 0);
        REFRESH_DUE.store(true, Ordering::Release);
    });
    assert!(
        !REFRESH_DUE.load(Ordering::Acquire),
        "TitleGuard::drop must clear REFRESH_DUE before releasing TITLE"
    );
    assert_eq!(
        crate::fence::value(fence),
        7,
        "TitleGuard::drop must run refresh() and sync completed fence values when REFRESH_DUE was set"
    );
    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[cfg(test)]
#[test]
fn pump_offlock_refresh_after_unlock_still_syncs_fence() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            REFRESH_DUE.store(false, Ordering::Release);
            super::pump_offlock::set_test_mode(None);
            super::pump_offlock::clear_deferred();
        }
    }
    let _reset = Reset;
    super::pump_offlock::set_test_mode(Some(super::pump_offlock::Mode::On));
    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence),
        crate::object::S_OK
    );
    with_title(|t| {
        t.signal_cpu(fence as usize, 0, 11);
        assert_eq!(crate::fence::value(fence), 0);
        REFRESH_DUE.store(true, Ordering::Release);
    });
    assert!(!REFRESH_DUE.load(Ordering::Acquire));
    assert!(
        !super::pump_offlock::deferred(),
        "offlock flush after unlock must clear deferred"
    );
    assert_eq!(
        crate::fence::value(fence),
        11,
        "PUMP_OFFLOCK must sync fences after unlock before returning to the guest"
    );
    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[cfg(test)]
#[test]
fn pump_offlock_publishes_fences_during_coalesce_and_does_not_block_contended_flush() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            REFRESH_DUE.store(false, Ordering::Release);
            super::pump_offlock::set_test_mode(None);
            super::pump_offlock::clear_deferred();
        }
    }
    let _reset = Reset;
    super::pump_offlock::set_test_mode(Some(super::pump_offlock::Mode::On));
    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence),
        crate::object::S_OK
    );

    // 1. While submit_now coalesce is active, dropping a HoldSync-like lock with REFRESH_DUE
    //    must STILL publish completed fence values immediately (zero fence-waiter starvation)
    //    while keeping `deferred == true` so heavy `pump()` stays coalesced until submit end.
    let active = super::pump_offlock::begin_coalesce();
    assert!(active);
    with_title(|t| {
        t.signal_cpu(fence as usize, 0, 23);
        assert_eq!(crate::fence::value(fence), 0);
        REFRESH_DUE.store(true, Ordering::Release);
    });
    assert_eq!(
        crate::fence::value(fence),
        23,
        "deferred drop during coalesce must still publish completed fences immediately"
    );
    assert!(
        super::pump_offlock::deferred(),
        "heavy pump must remain deferred while submit coalesce is active"
    );
    super::pump_offlock::end_coalesce();

    // 2. When TITLE is contended, `flush_deferred_pump()` must NOT block waiting on `TITLE`:
    //    it re-arms `REFRESH_DUE` so the active holder services it on drop.
    let holder = lock(Metric::HoldResource);
    let flushed_without_blocking = std::thread::spawn(|| {
        super::pump_offlock::set_test_mode(Some(super::pump_offlock::Mode::On));
        super::pump_offlock::mark_deferred();
        flush_deferred_pump();
        let rearmed = REFRESH_DUE.load(Ordering::Acquire);
        super::pump_offlock::set_test_mode(None);
        rearmed
    })
    .join()
    .expect("contended flush must return immediately without deadlocking on TITLE");
    assert!(
        flushed_without_blocking,
        "contended flush_deferred_pump must re-arm REFRESH_DUE when TITLE is held"
    );
    drop(holder);
    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[cfg(test)]
#[test]
fn overwriting_a_deferred_copy_with_a_placed_creation_skips_the_stale_copy_at_drain() {
    use super::memory::{PoolInfo, PoolObserver};

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x10000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_id = usize::MAX - 0x149;
    let pool_info = PoolInfo { id: pool_id, base, len: 0x10000, memory_entry: None };

    let slots = Box::new([0u32; 8 * 4]);
    let start = slots.as_ptr() as u64;
    pools().pool_created(&pool_info);
    pools().mapped(base, 0x10000, &pool_info, 0);
    heap_created(start, false, 4, false);
    let mut cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: Some(start),
        pool_info: Some(pool_info),
    };
    let (s, d, cover_slot) = (start, start + 32, start + 64);

    let placed_desc = |addr: u64, size: u32| -> ([u32; 14], [u32; 16]) {
        let mut res = [0u32; 14];
        (res[0], res[4], res[6], res[7], res[8], res[9], res[11]) =
            (3, size, size, 1 | (1 << 16), 28, 1, 1);
        let mut srv = [0u32; 16];
        (srv[0], srv[1], srv[5], srv[10], srv[11]) =
            (28, 4, 1, addr as u32, (addr >> 32) as u32);
        (res, srv)
    };
    let (old_res, old_srv) = placed_desc(base as u64, 32);
    let (cov_res, cov_srv) = placed_desc((base + 0x800) as u64, 16);
    let old_key = super::textures::placed_key(base as u64, &old_res);
    let cov_key = super::textures::placed_key((base + 0x800) as u64, &cov_res);
    cleanup.keys.extend([old_key, cov_key]);

    // Place `old`, cover it with `cov`, overwrite `d`, and sweep `old` inside one `TITLE` lock
    // via `TEST_DEFER` so no concurrent `sync_dirty()` can call `give_up_covered()` in between.
    let copied_before = with_title(|t| {
        heap_of(t, start).expect("a host heap");
        {
            let _defer = TestDeferGuard::enter();
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &old_res, &old_srv, d);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &cov_res, &cov_srv, cover_slot);
            // Overwrite `d` before sweeping so `old_key` is no longer shown by any live heap entry.
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 256, 0], d);
        }
        apply_deferred(t, take_deferred());

        assert!(t.covered.contains_key(&old_key), "cov must cover old before the sweep");
        for _ in 0..32 {
            t.give_up_covered();
            if t.host.is_covered(old_key) {
                break;
            }
        }
        assert!(t.host.is_covered(old_key), "old must be given up as covered");
        t.covered_history.copied
    })
    .unwrap();

    // Stage a distinct CBV in `s` while unlocked.
    crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 512, 0], s);

    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        with_title(|_| {
            held_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(10));
        });
    });
    cleanup.holder = Some((done_tx, holder));
    held_rx.recv().unwrap();

    {
        // Copy `s` -> `d` while `TITLE` is held: queues `(d, cbv_record)`.
        let _defer = TestDeferGuard::enter();
        unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, 32) };
        mirror_ranges(&[(d, 1, 32)]);
        assert!(DEFERRED.lock().unwrap().iter().any(|op| op.handle() == d));

        // Create placed view `old` directly in `d` while `TITLE` is still held: writes `old`'s record
        // into `d` immediately and queues the creation without waiting for `TITLE`.
        let create_asked = std::time::Instant::now();
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &old_res, &old_srv, d);
        assert!(create_asked.elapsed() < std::time::Duration::from_secs(2), "placed creation waited for TITLE");
    }

    if let Some((done_tx, holder)) = cleanup.holder.take() {
        done_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    let old_record = unsafe { std::ptr::read_unaligned(d as *const [u8; 12]) };
    let mut prepared = prepare_deferred_offlock();
    with_title_draining_kind(Metric::HoldSubmit, &mut prepared, |t| {
        assert_eq!(t.host.mirrored_record(d), Some(old_record));
        // A fresh placement of `old` reclaims it via `texture_placed` without exempting `(cov, old)`
        // as a copied stale record; had `drain_deferred` replayed `(d, false)` against `old`'s newly
        // written record, `placed_view(.., false)` -> `covered_history.revived` would have incremented
        // `covered_history.copied` and exempted `(cov, old)` for good.
        assert_eq!(
            t.covered_history.copied, copied_before,
            "overwritten deferred copy must not run placed_view(.., false) -> revived on the new view"
        );
    });
    drain_offlock_arenas();
    recycle_prepared(prepared);
    drop(cleanup);
    drop(slots);
    drop(region);
}

#[cfg(test)]
#[test]
fn placed_cover_survives_concurrent_sync_dirty_until_sweep_and_skips_overwritten_copy() {
    use super::memory::{PoolInfo, PoolObserver};

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x10000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_id = usize::MAX - 0x14a;
    let pool_info = PoolInfo { id: pool_id, base, len: 0x10000, memory_entry: None };

    let slots = Box::new([0u32; 8 * 4]);
    let start = slots.as_ptr() as u64;
    pools().pool_created(&pool_info);
    pools().mapped(base, 0x10000, &pool_info, 0);
    heap_created(start, false, 4, false);
    let mut cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: Some(start),
        pool_info: Some(pool_info),
    };
    let (s, d, cover_slot) = (start, start + 32, start + 64);

    let placed_desc = |addr: u64, size: u32| -> ([u32; 14], [u32; 16]) {
        let mut res = [0u32; 14];
        (res[0], res[4], res[6], res[7], res[8], res[9], res[11]) =
            (3, size, size, 1 | (1 << 16), 28, 1, 1);
        let mut srv = [0u32; 16];
        (srv[0], srv[1], srv[5], srv[10], srv[11]) =
            (28, 4, 1, addr as u32, (addr >> 32) as u32);
        (res, srv)
    };
    let (old_res, old_srv) = placed_desc(base as u64, 32);
    let (cov_res, cov_srv) = placed_desc((base + 0x800) as u64, 16);
    let old_key = super::textures::placed_key(base as u64, &old_res);
    let cov_key = super::textures::placed_key((base + 0x800) as u64, &cov_res);
    cleanup.keys.extend([old_key, cov_key]);

    // Stress `TITLE` with concurrent `sync_dirty()` calls throughout the test to verify no
    // `begin_sync()` -> `give_up_covered()` can race between placement and sweep or drain.
    let stop_sync = Arc::new(AtomicBool::new(false));
    struct StopSync(Arc<AtomicBool>, Option<std::thread::JoinHandle<()>>);
    impl Drop for StopSync {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
            if let Some(h) = self.1.take() {
                let _ = h.join();
            }
        }
    }
    let stop_flag = Arc::clone(&stop_sync);
    let _sync_hammer = StopSync(
        stop_sync,
        Some(std::thread::spawn(move || {
            while !stop_flag.load(Ordering::Acquire) {
                with_title(|t| t.sync_dirty());
                std::thread::yield_now();
            }
        })),
    );

    let copied_before = with_title(|t| {
        heap_of(t, start).expect("a host heap");
        {
            let _defer = TestDeferGuard::enter();
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &old_res, &old_srv, d);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &cov_res, &cov_srv, cover_slot);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 256, 0], d);
        }
        apply_deferred(t, take_deferred());

        assert!(t.covered.contains_key(&old_key), "old must stay covered until give_up_covered()");
        assert!(!t.host.is_covered(old_key));
        for _ in 0..32 {
            t.give_up_covered();
            if t.host.is_covered(old_key) {
                break;
            }
        }
        assert!(t.host.is_covered(old_key));
        assert!(!t.covered.contains_key(&old_key));
        t.covered_history.copied
    })
    .unwrap();

    crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 512, 0], s);

    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        with_title(|_| {
            held_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(10));
        });
    });
    cleanup.holder = Some((done_tx, holder));
    held_rx.recv().unwrap();

    {
        let _defer = TestDeferGuard::enter();
        unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, 32) };
        mirror_ranges(&[(d, 1, 32)]);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &old_res, &old_srv, d);
    }

    if let Some((done_tx, holder)) = cleanup.holder.take() {
        done_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    let old_record = unsafe { std::ptr::read_unaligned(d as *const [u8; 12]) };
    let mut prepared = prepare_deferred_offlock();
    with_title_draining_kind(Metric::HoldSubmit, &mut prepared, |t| {
        assert_eq!(t.host.mirrored_record(d), Some(old_record));
        assert_eq!(t.covered_history.copied, copied_before);
    });
    drain_offlock_arenas();
    recycle_prepared(prepared);
    drop(_sync_hammer);
    drop(cleanup);
    drop(slots);
    drop(region);
}

#[cfg(test)]
#[test]
fn non_submit_title_locks_do_not_drain_deferred_mirrors_and_submit_drains_in_order() {
    use super::memory::{PoolInfo, PoolObserver};

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x10000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_id = usize::MAX - 0x2021;
    let pool_info = PoolInfo { id: pool_id, base, len: 0x4000, memory_entry: None };

    let slots = Box::new([0u32; 8 * 8]);
    let start = slots.as_ptr() as u64;
    pools().pool_created(&pool_info);
    pools().mapped(base, 0x4000, &pool_info, 0);
    heap_created(start, false, 8, false);
    let mut cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: Some(start),
        pool_info: Some(pool_info),
    };
    with_title(|t| heap_of(t, start)).flatten().expect("a host heap");
    let (s0, s1, s2) = (start, start + 32, start + 64);
    let record = |h: u64| -> [u8; 12] {
        // SAFETY: inside `slots`, alive for the test.
        unsafe { std::ptr::read_unaligned(h as *const [u8; 12]) }
    };

    let (r0_final, r1_final, r2_final) = {
        let _defer = TestDeferGuard::enter();
        // Write s0 twice (first write superseded by second), copy s0 -> s1, overwrite s0 again,
        // and write s2: tests persistent per-heap DirtySlots coalescing and strict write order.
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[base as u32, (base >> 32) as u32, 256, 0], s0);
        let r_a = record(s0);
        crate::descriptor::copy_simple(std::ptr::null_mut(), 1, s1, s0, 0);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base + 256) as u32, ((base + 256) >> 32) as u32, 256, 0], s0);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base + 512) as u32, ((base + 512) >> 32) as u32, 256, 0], s0);
        let r_c = record(s0);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base + 768) as u32, ((base + 768) >> 32) as u32, 256, 0], s2);
        let r_d = record(s2);
        (r_c, r_a, r_d)
    };
    let queued_before = DEFERRED.lock().unwrap().len();
    assert!(queued_before >= 4, "expected deferred ops queued");

    // Non-submit TitleGuard kinds must NEVER drain DEFERRED.
    for (name, kind) in [
        ("HoldOther", Metric::HoldOther),
        ("HoldFence", Metric::HoldFence),
        ("HoldTimer", Metric::HoldTimer),
        ("HoldResource", Metric::HoldResource),
        ("HoldList", Metric::HoldList),
    ] {
        with_title_kind(kind, |_| ());
        assert_eq!(
            DEFERRED.lock().unwrap().len(),
            queued_before,
            "non-submit TitleGuard ({name}) must not drain DEFERRED"
        );
    }
    {
        let _g = try_lock_kind(Metric::HoldTimer).expect("uncontended try_lock_kind");
    }
    assert_eq!(
        DEFERRED.lock().unwrap().len(),
        queued_before,
        "try_lock_kind must not drain DEFERRED"
    );

    // Submitting drains all deferred ops in strict write order before prep/execute.
    let q = crate::queue::test_queue(false);
    submit_now(q, &Lists::Live(&[]));
    assert!(DEFERRED.lock().unwrap().is_empty(), "submit_now must drain DEFERRED");
    assert!(!DEFERRED_ANY.load(Ordering::Acquire));

    with_title(|t| {
        assert_eq!(t.host.mirrored_record(s0), Some(r0_final), "s0 shows final overwritten CBV");
        assert_eq!(t.host.mirrored_record(s1), Some(r1_final), "s1 shows earlier copied CBV");
        assert_eq!(t.host.mirrored_record(s2), Some(r2_final), "s2 shows CBV");
    });

    // Also verify with SUBMIT_THREAD=on (`production_paths`).
    let r2_async = {
        let _defer = TestDeferGuard::enter();
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base + 1024) as u32, ((base + 1024) >> 32) as u32, 256, 0], s2);
        record(s2)
    };
    assert!(!DEFERRED.lock().unwrap().is_empty());
    {
        let paths = production_paths();
        assert!(paths.workers().0, "submit worker runs under production_paths");
        submit(q, &[]);
        drop(paths); // flushes the submit worker
    }
    assert!(DEFERRED.lock().unwrap().is_empty(), "async submit worker must drain DEFERRED");
    with_title(|t| {
        assert_eq!(t.host.mirrored_record(s2), Some(r2_async), "async submit mirrored s2");
    });

    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    cleanup.keys.clear();
    drop(cleanup);
    drop(slots);
    drop(region);
}

#[cfg(test)]
#[test]
fn concurrent_resource_lifecycle_and_recording_do_not_stall_during_submission() {
    use super::memory::{PoolInfo, PoolObserver};
    use baremetal_formats::texture::Swizzle;

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x40000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_id = usize::MAX - 0x2022;
    let pool_info = PoolInfo { id: pool_id, base, len: 0x40000, memory_entry: None };
    pools().pool_created(&pool_info);
    pools().mapped(base, 0x40000, &pool_info, 0);
    let mut cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: None,
        pool_info: Some(pool_info),
    };

    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence), crate::object::S_OK);
    with_title(|t| {
        t.signal_cpu(fence as usize, 0, 42);
    });
    assert_eq!(crate::fence::value(fence), 0);

    // Hold `TITLE` on a background thread while simulating an active `submit_now` (`SUBMIT_IN_PROGRESS`).
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        with_title(|_| {
            SUBMIT_IN_PROGRESS.store(true, Ordering::Release);
            held_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(10));
            SUBMIT_IN_PROGRESS.store(false, Ordering::Release);
        });
    });
    cleanup.holder = Some((done_tx, holder));
    held_rx.recv().unwrap();

    let started = std::time::Instant::now();
    // 1. Create buffers and textures while `TITLE` is held: must NOT block.
    let buf_key = 0x2022_0001usize as This;
    let buf_rel_key = 0x2022_0002usize as This;
    buffer_created(buf_key, base as u64, 4096, false);
    buffer_created(buf_rel_key, (base + 4096) as u64, 4096, false);
    resource_released(buf_rel_key);
    let tex = crate::resource::test_texture_at(base as u64 + 0x10000, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    cleanup.keys.push(tex as usize);
    created_gpu_owned(tex);
    texture_cpu_written(tex, false);

    // 2. Pipeline release & list-local recording while `TITLE` is held: must NOT block.
    let pipe_key = 0x2022_0003usize as This;
    pipeline_released(pipe_key);
    let list = crate::list::test_list(false, std::ptr::null());
    set_pipeline(list, pipe_key);
    wait_value(list, Wait { address: base as u64, bytes: 4, comparison: 3, reference: 1, mask: u64::MAX });

    // 3. `fence_poll` during active submission contention: must NOT block, and must arm `REFRESH_DUE`.
    fence_poll(fence);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "resource lifecycle, recording, or fence_poll stalled while TITLE was held during submission"
    );
    assert!(
        REFRESH_DUE.load(Ordering::Acquire)
            || (fence_access::enabled() && crate::fence::value(fence) == 42),
        "contended fence_poll must publish directly or arm REFRESH_DUE"
    );
    assert!(RESOURCE_HANDOFF_ANY.load(Ordering::Acquire), "resource ops queued off-lock");

    // Release the holder: `TitleGuard::drop` runs `refresh()` for `REFRESH_DUE` -> syncs fence!
    if let Some((done_tx, holder)) = cleanup.holder.take() {
        done_tx.send(()).unwrap();
        holder.join().unwrap();
    }
    assert_eq!(crate::fence::value(fence), 42, "TitleGuard::drop must sync fence after contended fence_poll");

    // Next `TITLE` acquisition drains `RESOURCE_HANDOFF` in strict FIFO order.
    with_title(|t| {
        assert!(!RESOURCE_HANDOFF_ANY.load(Ordering::Acquire));
        assert!(t.host.knows(buf_key as usize), "queued buffer_created became visible");
        assert!(!t.host.knows(buf_rel_key as usize), "queued resource_released ran after buffer_created");
        assert!(t.texture_of(tex as usize).is_some(), "queued texture_created became visible and realizable");
    });

    resource_released(buf_key);
    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(tex, 0x10)(tex), 0);
    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 0);
    assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    drop(cleanup);
    drop(region);
}

#[cfg(test)]
#[test]
fn concurrent_deferred_drains_preserve_strict_fifo_across_offlock_prepare_and_heap_release() {
    use super::memory::{PoolInfo, PoolObserver};

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x10000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_id = usize::MAX - 0x2023;
    let pool_info = PoolInfo { id: pool_id, base, len: 0x4000, memory_entry: None };
    let slots = Box::new([0u32; 8 * 4]);
    let start = slots.as_ptr() as u64;
    pools().pool_created(&pool_info);
    pools().mapped(base, 0x4000, &pool_info, 0);
    heap_created(start, false, 4, false);
    let mut cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: Some(start),
        pool_info: Some(pool_info),
    };
    with_title(|t| heap_of(t, start)).flatten().expect("a host heap");
    let (s0, s1) = (start, start + 32);
    let record = |h: u64| -> [u8; 12] {
        // SAFETY: inside `slots`, alive until after threads join.
        unsafe { std::ptr::read_unaligned(h as *const [u8; 12]) }
    };

    // Hold `TITLE` on a helper thread so Thread A prepares batch B1 off-lock and then blocks on
    // `TITLE`, while Thread B tries to drain newer batch B2 concurrently.
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        with_title(|_| {
            held_tx.send(()).unwrap();
            let _ = release_rx.recv_timeout(std::time::Duration::from_secs(10));
        });
    });
    cleanup.holder = Some((release_tx, holder));
    held_rx.recv().unwrap();

    // Enqueue B1: write CBV A into `s0` and copy `s0 -> s1`.
    let rec_a = {
        let _defer = TestDeferGuard::enter();
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[base as u32, (base >> 32) as u32, 256, 0], s0);
        let a = record(s0);
        crate::descriptor::copy_simple(std::ptr::null_mut(), 1, s1, s0, 0);
        a
    };

    // Thread A pops and prepares B1 off-lock (holding `DEFER_DRAIN_ORDER`), then waits on `TITLE`.
    let (b1_prepared_tx, b1_prepared_rx) = std::sync::mpsc::channel();
    let order_log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let log_a = Arc::clone(&order_log);
    let thread_a = std::thread::spawn(move || {
        let mut prepared = prepare_deferred_offlock();
        b1_prepared_tx.send(()).unwrap();
        with_title_draining_kind(Metric::HoldSubmit, &mut prepared, |t| {
            log_a.lock().unwrap().push("A");
            // When A runs, B1 has been applied and B2 (which arrived after B1 was prepared) is
            // also drained or queued behind A — never applied before B1.
            assert!(t.host.mirrored_record(s1).is_some(), "B1 copy must have been mirrored");
        });
        drain_offlock_arenas();
        recycle_prepared(prepared);
    });
    b1_prepared_rx.recv().unwrap();

    // Enqueue newer B2 (overwrite `s0` with CBV B) and start Thread B trying to drain concurrently.
    let rec_b = {
        let _defer = TestDeferGuard::enter();
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base + 512) as u32, ((base + 512) >> 32) as u32, 256, 0], s0);
        record(s0)
    };
    assert_ne!(rec_a, rec_b);
    let log_b = Arc::clone(&order_log);
    let thread_b = std::thread::spawn(move || {
        let mut prepared = prepare_deferred_offlock();
        with_title_draining_kind(Metric::HoldOther, &mut prepared, |t| {
            log_b.lock().unwrap().push("B");
            assert_eq!(t.host.mirrored_record(s0), Some(rec_b), "B must see newer B2 after A");
            assert_eq!(t.host.mirrored_record(s1), Some(rec_a), "s1 must keep B1's copied CBV A");
        });
        recycle_prepared(prepared);
    });
    // Give Thread B a moment to contend on `DEFER_DRAIN_ORDER` before releasing `TITLE`.
    std::thread::sleep(std::time::Duration::from_millis(5));

    if let Some((release_tx, holder)) = cleanup.holder.take() {
        release_tx.send(()).unwrap();
        holder.join().unwrap();
    }
    thread_a.join().unwrap();
    thread_b.join().unwrap();
    assert_eq!(*order_log.lock().unwrap(), vec!["A", "B"], "drainer A must apply B1 before drainer B proceeds");

    // Also verify `heap_released` waits behind an in-flight `prepare_deferred_offlock()`.
    let (held2_tx, held2_rx) = std::sync::mpsc::channel();
    let (release2_tx, release2_rx) = std::sync::mpsc::channel::<()>();
    let holder2 = std::thread::spawn(move || {
        with_title(|_| {
            held2_tx.send(()).unwrap();
            let _ = release2_rx.recv_timeout(std::time::Duration::from_secs(10));
        });
    });
    cleanup.holder = Some((release2_tx, holder2));
    held2_rx.recv().unwrap();

    let rec_c = {
        let _defer = TestDeferGuard::enter();
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[(base + 1024) as u32, ((base + 1024) >> 32) as u32, 256, 0], s0);
        record(s0)
    };
    let (p2_tx, p2_rx) = std::sync::mpsc::channel();
    let thread_c = std::thread::spawn(move || {
        let mut prepared = prepare_deferred_offlock();
        p2_tx.send(()).unwrap();
        with_title_draining_kind(Metric::HoldSubmit, &mut prepared, |t| {
            // The heap must NOT have been dropped by `heap_released` before `prepared` applied!
            assert_eq!(t.host.mirrored_record(s0), Some(rec_c), "heap must stay live until B1 applies");
        });
        drain_offlock_arenas();
        recycle_prepared(prepared);
    });
    p2_rx.recv().unwrap();

    cleanup.heap_start = None;
    let thread_rel = std::thread::spawn(move || {
        heap_released(start);
    });
    std::thread::sleep(std::time::Duration::from_millis(5));
    if let Some((release2_tx, holder2)) = cleanup.holder.take() {
        release2_tx.send(()).unwrap();
        holder2.join().unwrap();
    }
    thread_c.join().unwrap();
    thread_rel.join().unwrap();

    drop(cleanup);
    drop(slots);
    drop(region);
}

#[cfg(test)]
#[test]
fn records_are_counted_for_the_buffers_that_hold_their_first_record() {
    let executions = [(0x1000, [4, 4]), (0x1ff4, [2, 1]), (0x2000, [8, 0])].into_iter().collect();
    assert_eq!(records_in(&[(0x1000, 0x1000)].into_iter().collect(), &executions), [6, 5]);
    assert_eq!(records_in(&[(0x1000, 0x1000), (0x1800, 0x1000)].into_iter().collect(), &executions), [14, 5]);
    assert_eq!(records_in(&[(0x3000, 0x10), (u64::MAX, 2)].into_iter().collect(), &executions), [0, 0]);
}

fn trace_record_dispatch(t: &MetalTitle, l: &MetalList, outcome: &str) {
    if !tracing_record_writers() {
        return;
    }
    let (buffers, reads, writes) = t.host.table_views(l.list.compute_args());
    let mut trace = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let d = trace.get_or_insert_default().dispatches.entry(format!("{:?} {outcome}", stage_hashes(l.pipeline))).or_default();
    d.buffers.extend(buffers);
    d.reads.extend(reads);
    d.writes.extend(writes);
}

/// `BAREMETAL_TRACE_RECORD_WRITERS`, at each present: the frame's indirect mesh records and how
/// many were 0 as recorded (the GPU may still write them: a culling pass that ran fills them
/// later, one that was dropped never does); each compute program whose tables hold a record
/// buffer for unordered access, with the records in those buffers and the textures it reads;
/// and for each such texture, the compute programs that hold it for unordered access.
#[inline(never)]
fn trace_record_writers() {
    let Some(trace) = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let total = trace.executions.values().fold([0u64; 2], |a, n| [a[0] + n[0], a[1] + n[1]]);
    if total[0] == 0 {
        return;
    }
    let texture = |r: usize| {
        let i = crate::resource::texture_info(r as This);
        let (f, w, h) = i.map_or((0, 0, 0), |i| (i.format, i.width, i.height));
        format!("{r:#x} fmt {f} {w}x{h}")
    };
    tracing::info!(records = total[0], zero = total[1], "mesh records");
    let mut read = std::collections::BTreeSet::new();
    for (name, d) in &trace.dispatches {
        let n = records_in(&d.buffers, &trace.executions);
        if n[0] == 0 {
            continue;
        }
        read.extend(&d.reads);
        let reads: Vec<String> = d.reads.iter().map(|&r| texture(r)).collect();
        tracing::info!(records = n[0], zero = n[1], holder = name, ?reads, "mesh record buffer holder");
    }
    for r in read {
        let writers: Vec<&String> = trace.dispatches.iter().filter(|(_, d)| d.writes.contains(&r)).map(|(n, _)| n).collect();
        tracing::info!(texture = texture(r), ?writers, "texture read by a mesh record buffer holder");
    }
}

#[inline(never)]
fn trace_present(resource: This, planes: &[This]) {
        let stats = TRACE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let ops = std::mem::take(&mut *DROPPED_OPS.lock().unwrap_or_else(|e| e.into_inner()));
        let reasons = std::mem::take(&mut *DROP_REASONS.lock().unwrap_or_else(|e| e.into_inner()));
        let mut pipes = std::mem::take(&mut *DROP_PIPES.lock().unwrap_or_else(|e| e.into_inner()));
        pipes.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        for (what, n) in &pipes {
            tracing::info!(n, what, "draws dropped (no host pipeline, or an indirect execution)");
        }
        let described: Vec<String> = with_title(|t| {
            stats
                .iter()
                .map(|(k, [d, c, x])| {
                    let i = crate::resource::texture_info(*k as This);
                    let (f, w, h, a) = i.map_or((0, 0, 0, 0), |i| (i.format, i.width, i.height, i.memory as usize));
                    let mark = if *k == resource as usize { " PRESENTED" } else { "" };
                    let _ = &t;
                    format!("{k:#x} fmt {f} {w}x{h} at {a:#x} draws {d} clears {c} dropped {x}{mark}")
                })
                .collect()
        })
        .unwrap_or_default();
        dump_targets(&stats);
        dump_title_memory(&stats);
        let pi = crate::resource::texture_info(resource);
        tracing::info!(
            present = ?resource,
            ?planes,
            at = pi.as_ref().map_or(0, |i| i.memory as usize),
            fmt = pi.as_ref().map_or(0, |i| i.format),
            targets = ?described,
            dropped_ops = ?ops.iter().take(8).collect::<Vec<_>>(),
            dropped = ops.len(),
            copies = COPIES[1].swap(0, Ordering::Relaxed),
            ?reasons,
            "frame targets"
        );
}

/// `BAREMETAL_TRACE_PRESENT=<every>`: the title resources `PresentX` has shown.
static PRESENTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn present_every() -> Option<u32> {
    static EVERY: OnceLock<Option<u32>> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("BAREMETAL_TRACE_PRESENT").ok().and_then(|v| v.parse().ok()))
}

/// `BAREMETAL_TRACE_PRESENT=<every>`: a draw into a texture the title has presented (its present
/// pass), the first and then every `<every>`th, at most 12: its pipeline's shaders, root
/// parameters and binding, which textures its tables hold and how much of each is non-zero, and
/// the first bytes of its constant buffers, all as the draw is recorded.
fn trace_present_draw(t: &MetalTitle, l: &MetalList) {
    use std::sync::atomic::AtomicU32;
    static N: AtomicU32 = AtomicU32::new(0);
    let Some(every) = present_every().map(|e| e.max(1)) else { return };
    {
        let shown = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
        if !l.target_keys.iter().any(|k| shown.contains(k)) {
            return;
        }
    }
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n % every != 0 || n / every >= 12 {
        return;
    }
    let shaders = stage_hashes(l.pipeline);
    let targets: Vec<String> = l.target_keys.iter().map(|k| format!("{k:#x}")).collect();
    tracing::info!(n, pipeline = format!("{:#x}", l.pipeline), ?shaders, ?targets, "present draw");
    let (root, binding) = l.list.graphics_args();
    if let Some(b) = binding {
        // Filter, address u v w, mip LOD bias, anisotropy, comparison, border, min and max LOD.
        let ps = b.ps.as_ref().map(|p| &p.static_samplers);
        tracing::info!(vs = ?b.static_samplers, ?ps, "present draw static samplers");
    }
    t.host.trace_args(root, binding);
}

/// `PresentX` on title queue `queue`: title textures `planes` over the layer, the first under the
/// others (`Title::present`). The traces name the first.
pub(crate) fn present(queue: This, planes: &[This]) {
    let Some(&resource) = planes.first() else { return };
    let present = Timer::new(Metric::Present);
    if present_every().is_some() {
        let mut shown = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
        for &p in planes {
            if !shown.contains(&(p as usize)) {
                shown.push(p as usize);
            }
        }
    }
    // Diagnostic: BAREMETAL_PRESENT_DELAY_MS slows every present, to tell a trigger that follows
    // frames from one that follows time.
    static DELAY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *DELAY.get_or_init(|| {
        std::env::var("BAREMETAL_PRESENT_DELAY_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    });
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
    flow_present();
    if tracing_record_writers() {
        trace_record_writers();
    }
    if tracing_targets() {
        trace_present(resource, planes);
    }
    let frame = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    pipeline_trace::present(frame);
    note_present_gap();
    super::exposure::presented();
    pass_present(resource);
    let keys: Vec<usize> = planes.iter().map(|&p| p as usize).collect();
    send(Job::Present { queue: queue as usize, keys });
    drop(present);
    super::textures::maybe_log_watch_trace(false);
    // The frame line is written by `present_now` (`ab::present`), on the submit thread when queued.
}

fn present_now(queue: usize, keys: &[usize]) {
    baremetal_metal::gfx::async_encode::drain();
    fence_access::prepare_queue(queue);
    // Put-off refusals are not cached: a later draw retries, so the hole is one presented frame.
    arm_put_off_present_hold();
    let mut prepared = prepare_deferred_offlock();
    let shown = with_title_draining_kind(Metric::HoldOther, &mut prepared, |t| {
        super::ic_trace::present(t);
        super::rec_trace::present(t);
        let _ = t.ensure_queue(queue);
        baremetal_metal::present::set_movie_plane_active(t.has_active_movie_plane());
        t.present(queue, keys)
    });
    recycle_prepared(prepared);
    let presented = matches!(&shown, Some(Ok(true)));
    match shown {
        Some(Err(e)) => tracing::warn!(error = %e, "a frame was not presented"),
        Some(Ok(false)) => {
            NO_TEXTURE.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    // Completed `QueuedAction::Present`s already reported via `take_completed_presents` on TITLE
    // release; only unpresented frames (no surface / no texture) report here.
    if !presented {
        baremetal_metal::metal::note_frame_boundary();
        super::ab::present(false, &SUBMIT_ORDER);
    }
    super::present_dump::presented(queue, keys);
    {
        let _pacing = SubmitPacingGuard::enter();
        baremetal_metal::gfx::pace_frame_flights(
            frame_pace_target(),
            baremetal_metal::gfx::FRAME_BOUNDARY_PACE_TIMEOUT,
        );
    }
}

/// `BAREMETAL_FRAME_PACE_TARGET`, read once: the in-flight command buffers a present waits down to.
fn frame_pace_target() -> u64 {
    static TARGET: OnceLock<u64> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let default = baremetal_metal::gfx::FRAME_BOUNDARY_TARGET_FLIGHTS;
        let Ok(raw) = baremetal_core::switches::FRAME_PACE_TARGET.var() else { return default };
        // Above the pre-commit high water the boundary wait would never run.
        match raw.trim().parse::<u64>() {
            Ok(n) if n <= baremetal_metal::gfx::PRE_COMMIT_HIGH_WATER => {
                tracing::info!(target_flights = n, "frame boundary pacing (BAREMETAL_FRAME_PACE_TARGET)");
                n
            }
            _ => {
                tracing::warn!(raw, default, "BAREMETAL_FRAME_PACE_TARGET is not 0..=42: keeping the default");
                default
            }
        }
    })
}

/// Nanoseconds since the first present, at the last present.
static LAST_PRESENT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The longest gap between two presents since [`frame_stats`] last read it.
static WORST_GAP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_present_gap() {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    let now = ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64;
    let last = LAST_PRESENT_NS.swap(now, Ordering::Relaxed);
    if last != 0 {
        WORST_GAP_NS.fetch_max(now - last, Ordering::Relaxed);
    }
}

/// For the window title: frames the title has presented so far, and the longest frame time
/// (ms) since the last call. Lock-free, so the main thread never waits on the GPU thread.
pub fn frame_stats() -> (u64, f64) {
    (PRESENTS.load(Ordering::Relaxed), WORST_GAP_NS.swap(0, Ordering::Relaxed) as f64 / 1e6)
}

/// Frames presented to the layer so far.
pub fn frames_presented() -> u64 {
    with_title(|t| t.surface().map_or(0, |s| s.frames())).unwrap_or(0)
}

/// The pixels (BGRA) of the last frame presented, once the GPU has drawn it; for tests.
pub fn last_frame() -> Option<(usize, usize, Vec<u8>)> {
    with_title(|t| t.surface().and_then(|s| s.read_last())).flatten()
}

// --- resources and descriptors ---

/// A buffer resource object `res` of `len` bytes at title address `addr`.
/// `own`: its memory is the host's (committed, or in a heap), not title memory a pool holds.
pub(crate) fn buffer_created(res: This, addr: u64, len: u64, own: bool) {
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    let key = res as usize;
    if TITLE_READY.load(Ordering::Acquire) {
        enqueue_resource_op(ResourceOp::BufferCreated { key, addr, len, own });
        return;
    }
    with_title_kind(Metric::HoldResource, |t| match own {
        true => t.host.register_own_buffer(key, addr, len),
        false => t.host.register_buffer(key, addr, len),
    });
}

/// A pipeline object's last reference went: the host pipelines made for it are forgotten, as the
/// title makes thousands of variants (device slot 0x1b8) a minute and a new one often gets a freed
/// one's address (which drew text with the old variant's blend state: glyphs as boxes).
pub(crate) fn pipeline_released(pipeline: This) {
    let key = pipeline as usize;
    super::list_local::forget_pipeline(key);
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    if TITLE_READY.load(Ordering::Acquire) {
        enqueue_resource_op(ResourceOp::PipelineReleased { key });
        return;
    }
    with_title_kind(Metric::HoldResource, |t| {
        t.pipelines.remove(&key);
        t.rect_pipes.retain(|(k, _, _), _| *k != key);
        t.console_pipes.retain(|(k, _), _| *k != key);
        t.thread_pipes.remove(&key);
    });
}

pub(crate) fn resource_released(res: This) {
    let key = res as usize;
    if BARRIER_OWNED_ANY.load(Ordering::Acquire) {
        let mut b = BARRIER_OWNED.lock().unwrap_or_else(|e| e.into_inner());
        b.remove(&key);
        if b.is_empty() {
            BARRIER_OWNED_ANY.store(false, Ordering::Release);
        }
    }
    if DREW_ANY.load(Ordering::Acquire) {
        let mut d = DREW.lock().unwrap_or_else(|e| e.into_inner());
        d.remove(&key);
        if d.is_empty() {
            DREW_ANY.store(false, Ordering::Release);
        }
    }
    if PENDING_DREW_ANY.load(Ordering::Acquire) {
        let mut p = PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner());
        p.remove(&key);
        if p.is_empty() {
            PENDING_DREW_ANY.store(false, Ordering::Release);
        }
    }
    super::list_local::forget_resource(key);
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    if TITLE_READY.load(Ordering::Acquire) {
        enqueue_resource_op(ResourceOp::ResourceReleased { key });
        return;
    }
    with_title_kind(Metric::HoldResource, |t| {
        t.host.release_resource(key);
        t.texture_released(key);
    });
}

/// Hands a dropping host-memory allocation to the native host if any live or pending `own_buffer`
/// wrap overlaps its range; otherwise drops it immediately on the caller's thread.
///
/// Never initializes `TITLE` and never holds `TITLE` across `RawMemory::drop` (which may call
/// the title's `XMemFree` hook).
pub(crate) fn release_memory(raw: crate::resource::RawMemory) {
    if !TITLE_READY.load(Ordering::Acquire) || !super::host::has_live_own_wraps() {
        drop(raw);
        return;
    }
    let returned = {
        let mut guard = lock(Metric::HoldResource);
        match guard.as_mut() {
            Some(t) => t.0.host.defer_or_return_memory(raw),
            None => Some(raw),
        }
    };
    drop(returned);
}

/// A title texture object: its host texture is made, and filled from title memory when work is
/// next submitted.
pub(crate) fn texture_created(res: This) {
    if let Some(info) = crate::resource::texture_info(res) {
        let key = res as usize;
        super::list_local::publish_target_meta(key, &info);
        if FAILED.load(Ordering::Relaxed) {
            return;
        }
        if TITLE_READY.load(Ordering::Acquire) {
            enqueue_resource_op(ResourceOp::TextureCreated { key, info: Box::new(info) });
            return;
        }
        with_title_kind(Metric::HoldResource, |t| t.texture_created(key, info));
    }
}

/// `OMSetRenderTargets`: the host textures of the views' resources, in the views' formats.
pub(crate) fn targets(this: This, color: &[u64], depth: u64) {
    if super::list_local::try_targets(this, color, depth) {
        return;
    }
    with_list_raw_kind(Metric::HoldListTargets, this, |t, l| {
        let views: Vec<_> = color.iter().map(|&h| crate::descriptor::rtv_record(h)).collect();
        let depth_view = crate::descriptor::dsv_record(depth);
        let depth_key = depth_view.map(|r| r.resource as usize);
        let subresources = baremetal_core::switch_on!(baremetal_core::switches::DSV_SUBRESOURCES);
        let depth = if subresources {
            depth_view.and_then(|record| t.depth_target_of(record))
        } else {
            depth_key.and_then(|key| t.texture_of(key).zip(t.format_of(key)))
        };
        l.target_keys = views.iter().flatten().map(|r| r.resource as usize).chain(depth_key).collect();
        // A view the host cannot make keeps its slot: binding the rest would move every later
        // target down one, and `SV_TargetN` would write a surface this pass does not own.
        let made: Option<Vec<_>> = views
            .iter()
            .map(|slot| slot.and_then(|r| t.target_of(r)))
            .collect();
        let Some(made) = made.filter(|_| !subresources || depth_view.is_none() || depth.is_some()) else {
            l.targets_ready = false;
            l.targets = TargetFormats::default();
            l.target_keys.clear();
            l.list.set_render_targets(&[], None);
            super::list_local::sync_targets(l);
            warn_once("a render target the host cannot make; the passes that use it are refused");
            return;
        };
        l.targets_ready = true;
        l.targets = TargetFormats {
            color: made.iter().map(|(_, format)| *format).collect(),
            depth: depth.as_ref().map(|(_, format)| *format),
        };
        let color: Vec<_> = made.into_iter().map(|(texture, _)| texture).collect();
        // Debugging: no depth attachment at all.
        let drop_depth = env_set!("BAREMETAL_DEBUG_NO_DEPTH_ATTACH");
        if drop_depth {
            l.targets.depth = None;
        }
        l.list.set_render_targets(&color, depth.as_ref().filter(|_| !drop_depth).map(|(texture, _)| texture));
        super::list_local::sync_targets(l);
    });
}

/// `ClearUnorderedAccessViewUint` / `...Float` of the view at descriptor slot `cpu` (ignored on
/// the native host before): a texture view's level is cleared as a render pass's load action
/// does, if the texture is also a render target; a depth texture's on the plane of its
/// writable twin the view names. The uint clear copies each value's low bits into its channel
/// (D3D12), and a buffer clear requires an element of repeated bytes: [`super::uav_clear`] (#528).
/// All zeros clear any supported target, even when its format is unknown.
pub(crate) fn clear_unordered(this: This, cpu: u64, values: [u32; 4], float: bool, rects: &[crate::list::Rect]) {
    let Some(view) = crate::descriptor::view_used(cpu, "unordered access clear") else {
        warn_once("an unordered access clear of a slot without a view");
        return;
    };
    with_list(this, |t, l| {
        let regions = baremetal_core::switch_on!(baremetal_core::switches::UAV_CLEAR_REGIONS);
        let placed = regions.then(|| super::uav_clear_regions::placed_texture(&view)).flatten();
        if let Some((address, desc)) = placed {
            apply_realize(t, crate::descriptor::CreatedRealize::Placed(address, *desc), false);
        }
        // The texture the view names is realized first (the host only knows realized ones).
        if let crate::descriptor::View::Unordered(r, ..) = &view
            && crate::resource::is_resource(*r as This)
            && crate::resource::texture_info(*r as This).is_some()
        {
            let _ = t.texture_of(*r);
        }
        let Some((target, format, size)) = t.host.unordered_clear_target(&view) else {
            warn_once("an unordered access clear of a view the host cannot make");
            return;
        };
        if tracing_targets() {
            static SEEN: Mutex<Vec<(String, [u32; 4], bool)>> = Mutex::new(Vec::new());
            let what = format!("{format} {size:?}");
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 96 && !seen.contains(&(what.clone(), values, float)) {
                tracing::info!(what, values = format!("{values:08x?}"), float, "unordered access clear (first with these values)");
                seen.push((what, values, float));
            }
        }
        use super::host::ClearTarget;
        let staged = matches!(target, ClearTarget::StagedTexture(..));
        match target {
            ClearTarget::Texture(texture, format) | ClearTarget::StagedTexture(texture, format) => {
                let color = if values == [0; 4] {
                    [0.0; 4]
                } else if float {
                    values.map(|v| f64::from(f32::from_bits(v)))
                } else if let Some(color) = format.and_then(|f| super::uav_clear::uint_clear_color(f, values)) {
                    color
                } else {
                    warn_once("an unordered access uint clear of a texture whose format no clear colour sets to those bits: not done");
                    return;
                };
                if regions {
                    match view {
                        crate::descriptor::View::Unordered(resource, ..) => trace_bump(resource, 1),
                        _ => {
                            if let Some((address, desc)) = placed {
                                trace_bump(super::textures::placed_key(address, desc), 1);
                            }
                        }
                    }
                }
                if regions && !rects.is_empty() {
                    l.list.clear_render_target_rects_exact(&texture, color, rects);
                } else if staged {
                    let whole = crate::list::Rect { left: 0, top: 0, right: i32::MAX, bottom: i32::MAX };
                    l.list.clear_render_target_rects_exact(&texture, color, &[whole]);
                } else {
                    l.list.clear_render_target_exact(&texture, color);
                }
            }
            ClearTarget::Buffer(addr, len) => match super::uav_clear::buffer_clear_byte(&view, values, float) {
                Some(byte) => l.list.fill(addr, len, byte),
                None => warn_once("an unordered access clear of a buffer to an element that is not one byte repeated: not done"),
            },
        }
    });
}

/// `ClearRenderTargetView` against the attachment named by the descriptor.
pub(crate) fn clear_rtv(this: This, handle: u64, color: [f32; 4], rects: &[crate::list::Rect]) {
    if super::list_local::try_clear_rtv(this, handle, color, rects) {
        return;
    }
    with_list_raw_kind(Metric::HoldListClearRtv, this, |t, l| {
        if let Some(record) = crate::descriptor::rtv_record(handle)
            && let Some((texture, _)) = t.target_of(record)
        {
            trace_bump(record.resource as usize, 1);
            if pass_on() {
                pass_note_op(l, &format!("clear-rtv {color:?} rects={}", rects.len()), None, Some(record.resource as usize));
            }
            if rects.is_empty() {
                l.list.clear_render_target(&texture, color);
            } else {
                l.list.clear_render_target_rects(&texture, color, rects);
            }
        }
    });
}

#[inline(never)]
fn trace_clear_dsv(flags: u32, depth: f32) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 6 || (n % 40 == 0 && n < 3000) {
        tracing::info!(flags, depth, n, "ClearDepthStencilView");
    }
}

/// `ClearDepthStencilView`: depth (flag 1) and stencil (flag 2) are independent.
pub(crate) fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32) {
    if tracing_targets() {
        trace_clear_dsv(flags, depth);
    }
    // Rectangle depth clears remain unsupported.
    if count != 0 || flags & 3 == 0 {
        return;
    }
    let Some(record) = crate::descriptor::dsv_record(handle) else {
        return;
    };
    let subresources = baremetal_core::switch_on!(baremetal_core::switches::DSV_SUBRESOURCES);
    let flags = if subresources { flags & record.writable_dsv_planes() } else { flags };
    if flags & 3 == 0 || (!subresources && (!record.native_dsv_base_view()
        || !crate::resource::native_dsv_clear_supported(record.resource)))
    {
        return;
    }
    if super::list_local::try_clear_dsv(this, record, flags, depth, stencil, subresources) {
        return;
    }
    with_list_raw_kind(Metric::HoldListClearDsv, this, |t, l| {
        let tex = if subresources {
            t.depth_target_of(record).map(|(texture, _)| texture)
        } else {
            t.texture_of(record.resource as usize)
        };
        if let Some(tex) = tex {
            trace_bump(record.resource as usize, 1);
            if pass_on() {
                pass_note_op(l, &format!("clear-dsv flags={flags} depth={depth}"), None, Some(record.resource as usize));
            }
            l.list.clear_depth_stencil(
                &tex,
                (flags & 1 != 0).then_some(depth),
                (flags & 2 != 0).then_some(stencil),
            );
        }
    });
}

/// Shader-visible descriptor heaps by address range: start, end, sampler heap, count. The host
/// heap is made when a list first names the heap, from what the title wrote by then.
/// The title's shader-visible heaps: start, end, samplers, count, and whether the heap object
/// owns the descriptor memory (the title did not place it).
static HEAPS: RwLock<Vec<(u64, u64, bool, usize, bool)>> = RwLock::new(Vec::new());
static HEAP_HULL_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static HEAP_HULL_MAX: AtomicU64 = AtomicU64::new(0);

fn refresh_heap_hull(heaps: &[(u64, u64, bool, usize, bool)]) {
    let (mut min, mut max) = (u64::MAX, 0u64);
    for &(s, e, ..) in heaps {
        if s < e {
            min = min.min(s);
            max = max.max(e);
        }
    }
    HEAP_HULL_MIN.store(min, Ordering::Release);
    HEAP_HULL_MAX.store(max, Ordering::Release);
}

/// Fast lock-free hull check for raw `memcpy` / `memmove` into a shader-visible descriptor heap.
#[inline]
pub fn note_descriptor_copy(dst: usize, n: usize) {
    if n == 0 || dst == 0 {
        return;
    }
    let start = dst as u64;
    let end = start.saturating_add(n as u64);
    let hull_min = HEAP_HULL_MIN.load(Ordering::Acquire);
    let hull_max = HEAP_HULL_MAX.load(Ordering::Acquire);
    if end <= hull_min || start >= hull_max {
        return;
    }
    note_descriptor_copy_slow(start, end);
}

fn descriptor_copy_ranges(
    heaps: &[(u64, u64, bool, usize, bool)],
    start: u64,
    end: u64,
) -> Vec<(u64, u32, u64)> {
    let mut ranges = Vec::new();
    for &(hs, he, samplers, _, _) in heaps {
        if start >= he || end <= hs || hs >= he {
            continue;
        }
        let step = if samplers { 16u64 } else { 32u64 };
        let lo = start.max(hs);
        let hi = end.min(he);
        let first = (lo - hs) / step;
        let last = (hi - hs).div_ceil(step);
        if last > first {
            let slot_start = hs + first * step;
            let count = u32::try_from(last - first).unwrap_or(u32::MAX);
            ranges.push((slot_start, count, step));
        }
    }
    ranges
}

#[cold]
fn note_descriptor_copy_slow(start: u64, end: u64) {
    let ranges = {
        let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
        descriptor_copy_ranges(&heaps, start, end)
    };
    if !ranges.is_empty() {
        mirror_copied_ranges(&ranges);
    }
}

pub(crate) fn heap_created(start: u64, samplers: bool, count: usize, owned: bool) {
    let step = if samplers { 16 } else { 32 };
    let end = start.saturating_add(step * count as u64);
    let mut heaps = HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.push((start, end, samplers, count, owned));
    if count > 0 {
        HEAP_HULL_MIN.fetch_min(start, Ordering::Release);
        HEAP_HULL_MAX.fetch_max(end, Ordering::Release);
    }
}

pub(crate) fn heap_released(start: u64) {
    {
        let mut heaps = HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|h| h.0 != start);
        refresh_heap_hull(&heaps);
    }
    if FAILED.load(Ordering::Relaxed) {
        forget_offlock_heap(start);
        return;
    }
    // Serialize with any in-progress `prepare_deferred_offlock()` so a batch already popped from
    // `DEFERRED` applies under `TITLE` strictly before `heap_released` drains newer ops or drops
    // the heap. Lock order: `DEFER_DRAIN_ORDER -> OFFLOCK_DEFER / TITLE`.
    let drain_order = DEFER_DRAIN_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    forget_offlock_heap(start);
    let mut guard = lock(Metric::HoldResource);
    guard.drain_deferred(None);
    drop(drain_order);
    if let Some(Shared(t, scratch)) = guard.as_mut() {
        scratch.coalesce.forget_heap(start);
        super::list_local::forget_heap(start);
        t.host.drop_heap(start);
    }
}

pub(super) fn heap_defined(handle: u64) -> bool {
    HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|h| (h.0..h.1).contains(&handle))
}

#[cfg(test)]
pub(super) fn realize_heap_for_test(t: &mut MetalTitle, handle: u64) -> Option<usize> {
    heap_of(t, handle).map(|(_, i)| i)
}

/// The host heap the descriptor at `handle` is in (made now if it was not) and its index.
fn heap_of(t: &mut MetalTitle, handle: u64) -> Option<(Rc<super::list::NativeHeap<Metal>>, usize)> {
    if let Some(found) = t.host.heap_at(handle) {
        super::list_local::ensure_published_heap(t, &found.0);
        return Some(found);
    }
    let (start, end, samplers, count, owned) = HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|h| (h.0..h.1).contains(&handle))?;
    let kind = if samplers {
        HeapKind::Sampler
    } else {
        HeapKind::Resource
    };
    let step = if samplers { 16 } else { 32 };
    match t.host.heap(kind, start, count) {
        Ok(heap) => {
            // Its memory lives until the title releases the heap, which drops this one first.
            // Asked of the kernel once all the same: the allocator behind it is the embedder's.
            if owned && super::readable(start, count as u64 * step) {
                heap.records.set(super::list::Records::Owned);
            }
            // What the title wrote before the heap was made.
            static UNORDERED_NOW_BYTES: OnceLock<u64> = OnceLock::new();
            let limit = *UNORDERED_NOW_BYTES.get_or_init(|| {
                baremetal_core::switches::UNORDERED_NOW_KB.value()
                    .trim().parse::<u64>().ok()
                    .unwrap_or(0)
                    .saturating_mul(1024)
            });
            t.mirror_heap_contents(&heap, limit);
            super::list_local::publish_heap(t, start, end, step, samplers, &heap);
            t.host.heap_at(handle).or(Some((heap, 0)))
        }
        Err(e) => {
            tracing::warn!(error = %e, "no host descriptor heap");
            None
        }
    }
}

/// The title created a view at `handle` with captured `record` and `realize` (`descriptor::record`).
pub(crate) fn mirror_created(
    handle: u64,
    record: [u8; 12],
    realize: crate::descriptor::CreatedRealize,
) {
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    let _mirror = Timer::counted(Metric::DeviceMirror, Metric::DeviceMirrors);
    if mirror_defer() && TITLE_READY.load(Ordering::Acquire) {
        let in_heap = heap_defined(handle);
        if !in_heap && matches!(realize, crate::descriptor::CreatedRealize::Nothing) {
            return;
        }
        enqueue_deferred(DeferredOp::Created { handle, record, realize, in_heap });
        return;
    }
    with_title_kind(Metric::HoldMirror, |t| {
        apply_realize(t, realize, true);
        mirror_slot_expected(t, handle, Some(record));
    });
}

/// The title created a view (`placement`) or copied an existing descriptor to `handle`.
pub(crate) fn mirror(handle: u64, placement: bool) {
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    let _mirror = Timer::counted(Metric::DeviceMirror, Metric::DeviceMirrors);
    if mirror_defer() && TITLE_READY.load(Ordering::Acquire) {
        let Some(record) = slot_record(handle) else {
            return;
        };
        let in_heap = heap_defined(handle);
        if placement {
            let realize = crate::descriptor::view_records()
                .get(record)
                .ok()
                .map(crate::descriptor::view_realize)
                .unwrap_or(crate::descriptor::CreatedRealize::Nothing);
            if !in_heap && matches!(realize, crate::descriptor::CreatedRealize::Nothing) {
                return;
            }
            enqueue_deferred(DeferredOp::Created { handle, record, realize, in_heap });
        } else if in_heap || !is_non_realize_record(record) {
            enqueue_deferred(DeferredOp::Copied { handle, record, in_heap });
        }
        return;
    }
    with_title_kind(Metric::HoldMirror, |t| mirror_in(t, handle, placement));
}

/// Destinations just written by `CopyDescriptorsSimple` or `CopyDescriptors` on this thread.
pub(crate) fn mirror_copied_ranges(ranges: &[(u64, u32, u64)]) {
    mirror_ranges_inner(ranges, true);
}

/// Destinations of a descriptor copy whose memory was not written by `copy_range` right here.
#[cfg(test)]
pub(crate) fn mirror_ranges(ranges: &[(u64, u32, u64)]) {
    mirror_ranges_inner(ranges, false);
}

fn mirror_ranges_inner(ranges: &[(u64, u32, u64)], trusted_mapped: bool) {
    if FAILED.load(Ordering::Relaxed) || ranges.iter().all(|r| r.1 == 0) {
        return;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("BAREMETAL_MIRROR_BATCH").as_deref() != Ok("0")) {
        for &(start, count, step) in ranges {
            for i in 0..u64::from(count) {
                mirror(start + i * step, false);
            }
        }
        return;
    }
    let _mirror = Timer::new(Metric::DeviceMirror);
    frame_time::count(Metric::DeviceMirrors, ranges.iter().map(|r| u64::from(r.1)).sum());
    frame_time::count(Metric::MirrorBatches, 1);
    if mirror_defer() && TITLE_READY.load(Ordering::Acquire) {
        let read_record = |h: u64| {
            if trusted_mapped {
                // SAFETY: `descriptor::copy_range` just copied `count * step` bytes
                // (`step >= 16`) into `start..` on this thread.
                (h != 0).then(|| unsafe { (h as *const [u8; 12]).read_unaligned() })
            } else {
                slot_record(h)
            }
        };
        if let &[(handle, 1, step)] = ranges {
            let in_heap = heap_defined(handle);
            if !in_heap && step == 16 {
                return;
            }
            if let Some(record) = read_record(handle)
                && (in_heap || !is_non_realize_record(record))
            {
                enqueue_deferred(DeferredOp::Copied { handle, record, in_heap });
            }
            return;
        }
        let mut ops = Vec::new();
        {
            let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
            for &(start, count, step) in ranges {
                if count == 0 {
                    continue;
                }
                let end_last = start + u64::from(count - 1) * step;
                let whole_in_heap = heaps
                    .iter()
                    .any(|&(hs, he, ..)| start >= hs && end_last < he);
                let none_in_heap = !whole_in_heap
                    && heaps
                        .iter()
                        .all(|&(hs, he, ..)| end_last < hs || start >= he);
                if none_in_heap && step == 16 {
                    continue;
                }
                for i in 0..u64::from(count) {
                    let h = start + i * step;
                    let in_heap = if whole_in_heap {
                        true
                    } else if none_in_heap {
                        false
                    } else {
                        heaps.iter().any(|&(hs, he, ..)| (hs..he).contains(&h))
                    };
                    if !in_heap && step == 16 {
                        continue;
                    }
                    let Some(record) = read_record(h) else {
                        continue;
                    };
                    if !in_heap && is_non_realize_record(record) {
                        continue;
                    }
                    ops.push(DeferredOp::Copied { handle: h, record, in_heap });
                }
            }
        }
        enqueue_deferred_many(ops);
        return;
    }
    with_title_kind(Metric::HoldMirror, |t| {
        for &(start, count, step) in ranges {
            for i in 0..u64::from(count) {
                mirror_in(t, start + i * step, false);
            }
        }
    });
}

fn apply_realize(
    t: &mut MetalTitle,
    realize: crate::descriptor::CreatedRealize,
    placement: bool,
) {
    match realize {
        // A texture the title placed in its own memory has no resource object: the host
        // reuses a GPU-written object's texture there, or makes one at the first view.
        crate::descriptor::CreatedRealize::Placed(address, res) => {
            let key = super::textures::placed_key(address, &res);
            // A copy of the record of a view another placement covers shows the view in use.
            if !placement {
                t.copied_while_covered(key);
            }
            if (placement || !t.host.knows(key))
                && let Some(info) = crate::resource::placed_info(address, &res)
                && let Some(pool_id) = placed_pool_id(&t.host.memory(), address, &info)
            {
                let _realize = Timer::new(Metric::Realize);
                t.placed_view(address, key, pool_id, info, placement);
            }
        }
        // A view of a texture object that no list has used yet.
        crate::descriptor::CreatedRealize::Object(r) => {
            let _realize = Timer::new(Metric::Realize);
            t.realize(r);
        }
        crate::descriptor::CreatedRealize::Nothing => {}
    }
}

fn mirror_slot_expected(t: &mut MetalTitle, handle: u64, expected: Option<[u8; 12]>) {
    if let Err(e) = t.host.mirror_expected(handle, expected) {
        not_mirrored(handle, &e);
    }
}

fn not_mirrored(handle: u64, e: &str) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 3000 {
        tracing::info!(error = %e, handle = format!("{handle:#x}"), "a descriptor was not mirrored");
    }
}

fn mirror_in(t: &mut MetalTitle, handle: u64, placement: bool) {
    let realize = crate::descriptor::with_view(handle, |view| {
        view.map(crate::descriptor::view_realize)
            .unwrap_or(crate::descriptor::CreatedRealize::Nothing)
    });
    apply_realize(t, realize, placement);
    mirror_slot_expected(t, handle, None);
}

// --- list recording ---

pub(crate) fn set_pipeline(this: This, pipeline: This) {
    with_plain_list(this, |l| l.pipeline = pipeline as usize);
}

/// A title barrier call (`what`) in the pass trace's window, at the command it comes before, so
/// `PASS ... kind=title-barrier` lines sit between the dispatches around them.
pub(crate) fn pass_note_barrier(this: This, what: &str) {
    with_plain_list(this, |l| {
        let at = l.list.cmds.len();
        l.list.notes.push((at, format!("kind=title-barrier {what}")));
    });
}

pub(crate) fn barrier(this: This) {
    with_plain_list(this, |l| {
        if l.fast.has_cmd_at(l.done.len(), l.list.cmds_len()) || !l.list.ends_with_full_barrier() {
            l.list.barrier();
        }
    });
}

pub(crate) fn barrier_buffers(this: This) {
    with_plain_list(this, |l| {
        if l.fast.has_cmd_at(l.done.len(), l.list.cmds_len()) || !l.list.ends_with_barrier() {
            l.list.barrier_buffers();
        }
    });
}

pub(crate) fn barrier_buffers_targeted(this: This, targets: &[(u64, u64)]) {
    if targets.is_empty() || targets.len() > super::list::MAX_BUFFER_BARRIER_TARGETS {
        barrier_buffers(this);
        return;
    }
    with_plain_list(this, |l| {
        if l.fast.has_cmd_at(l.done.len(), l.list.cmds_len()) || !l.list.ends_with_barrier() {
            l.list.barrier_buffers_targeted(targets);
        }
    });
}

pub(crate) fn non_compute_barrier(this: This) {
    with_plain_list(this, |l| {
        if l.fast.has_cmd_at(l.done.len(), l.list.cmds_len()) || !l.list.ends_with_non_compute_barrier() {
            l.list.non_compute_barrier();
        }
    });
}

/// The host pipeline of title pipeline `key` for a draw into `targets`, made at first use. A
/// console pipeline's state names no target formats, so it is made again for each set of targets.
/// `one`: a rectangle list's variant for instances of one rectangle ([`state::Graphics::one_rect`]).
fn pipe(t: &mut MetalTitle, key: usize, targets: &TargetFormats, rect: bool, one: bool) -> Pipe<Metal> {
    pipe_lookup(t, key, targets, rect, one, false)
}

fn pipe_lookup(t: &mut MetalTitle, key: usize, targets: &TargetFormats, rect: bool, one: bool, resuming_mesh: bool) -> Pipe<Metal> {
    if rect && let Some(p) = t.rect_pipes.get(&(key, targets.clone(), one)) {
        return p.clone();
    }
    if !rect && let Some(p) = t.pipelines.get(&key) {
        return p.clone();
    }
    let console_key = (key, targets.clone());
    if !rect && let Some(p) = t.console_pipes.get(&console_key) {
        return p.clone();
    }
    // The ray-tracing structure builder's pipelines are never put off ([`builder_made`]).
    if !rect && crate::pipeline::is_builder(key as This) {
        let wait = std::mem::replace(&mut t.compile_wait, BUILDER_WAIT);
        let put_off = t.shaders.put_off;
        let (made, _) = make_pipe(t, key, targets, false, false, true);
        t.compile_wait = wait;
        if baremetal_metal::metal::render_compile_wait_pending() {
            if super::pipeline_manifest::manifest_enabled()
                && let Some((stages, graphics)) = crate::pipeline::native_stages(key as This)
            {
                note_pso_manifest_demand(key, targets, false, false, &stages, graphics.as_ref());
            }
            return made;
        }
        let made = builder_made(key, made, t.shaders.put_off != put_off, "group counts");
        super::list_local::publish_direct_pipe(t, key, &made);
        t.pipelines.insert(key, made.clone());
        return made;
    }
    // A cold first world frame binds ~1,300 pipelines; translating them all here holds the frame
    // past the title's watchdog. Once the frame has spent its budget, a pipeline whose shaders are
    // not translated yet is put off: its work is dropped this time (not cached, so a later draw
    // makes it), and its shaders go to the front of the prewarm pool. Off-lock rounds skip this
    // early put-off so translation is deferred unlocked and the draw is retried, not lost.
    let is_bake = is_bake_pipeline(targets, Some(key));
    let left = frame_left();
    // The first lookup already admitted this pipeline's preparation under the frame's budget.
    if !is_bake && !resuming_mesh && left.is_zero() && !offlock_can_defer()
        && let Some((stages, graphics)) = crate::pipeline::native_stages(key as This)
        && stages.iter().any(|(_, s)| !s.native_ready())
    {
        // Capture first-demand before deferral so transition misses still land in the manifest.
        note_pso_manifest_demand(key, targets, rect, one, &stages, graphics.as_ref());
        defer_translations(stages.iter().map(|(_, shader)| shader));
        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
    }
    // A pipeline Metal is still compiling when the budget ends is put off the same way.
    // Opt-in `BAREMETAL_PIPELINE_WAIT_BAKE=1`: wait up to 3s for one-shot 2D skin/outfit/decal
    // bake draws (`depth.is_none() && !color.is_empty()`) and small (`<= 48 KiB`) compute
    // compressors (`CS_CompressBC*`, `CS_Decoration*`), while keeping 3D world/camera-turn
    // draws on the normal 16 ms budget so turning the camera never hangs.
    t.compile_wait = if is_bake {
        std::time::Duration::from_secs(3)
    } else {
        compile_wait(t)
    };
    let put_off = t.shaders.put_off;
    let (made, console) = make_pipe(t, key, targets, rect, one, is_bake);
    if t.shaders.put_off != put_off
        || baremetal_metal::metal::render_compile_wait_pending()
        || cold_pending()
        || matches!(made, Pipe::Refused(r) if why::is_put_off(r))
    {
        if super::pipeline_manifest::manifest_enabled()
            && let Some((stages, graphics)) = crate::pipeline::native_stages(key as This)
        {
            note_pso_manifest_demand(key, targets, rect, one, &stages, graphics.as_ref());
        }
        return made;
    }
    if rect {
        super::list_local::publish_rect_pipe(t, key, targets, one, &made);
        t.rect_pipes.insert((key, targets.clone(), one), made.clone());
    } else if console {
        super::list_local::publish_console_pipe(t, key, targets, &made);
        t.console_pipes.insert(console_key, made.clone());
    } else {
        super::list_local::publish_direct_pipe(t, key, &made);
        t.pipelines.insert(key, made.clone());
    }
    if matches!(made, Pipe::Compute(_) | Pipe::Render(..)) {
        if let Some((stages, graphics)) = crate::pipeline::native_stages(key as This) {
            note_pso_manifest_demand(key, targets, rect, one, &stages, graphics.as_ref());
        }
    }
    made
}

fn defer_translations<'a>(shaders: impl IntoIterator<Item = &'a Arc<crate::pipeline::Shader>>) {
    for shader in shaders.into_iter().filter(|shader| !shader.native_ready()) {
        crate::pipeline::prewarm_next(shader);
    }
    let n = PUT_OFF.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(frame = crate::frame::current(), put_off = n, "pipelines put off for their translations so far");
    }
}

/// What the current frame has left of its budget for new pipelines (zero: spent).
fn frame_left() -> std::time::Duration {
    BUDGET.lock().unwrap_or_else(|e| e.into_inner()).left(crate::frame::current(), std::time::Instant::now(), crate::prewarm::FIRST_BIND_BUDGET)
}

/// [`frame_left`] for tests, which read it to see whether a compile spent its frame.
#[cfg(test)]
pub(crate) fn frame_left_now() -> std::time::Duration {
    frame_left()
}

/// Spends what the current frame has left of its budget for new pipelines: from here on [`pipe`]
/// puts off the frame's pipelines whose shaders are not translated yet, and [`compile_wait`] waits
/// 20 ms a pipeline then nothing, until the next frame starts with the budget whole again.
pub(crate) fn spend_frame_budget() {
    BUDGET.lock().unwrap_or_else(|e| e.into_inner()).spend(crate::frame::current(), std::time::Instant::now());
}

/// A pipeline compile that ended in `error`: if Metal's compiler died on it rather than refusing
/// a shader the host cannot run ([`baremetal_metal::is_compiler_crash`]), the frame spends the rest
/// of its pipeline budget. One frame on 27 November spent 7.3 s on nine crashes of the same
/// pipeline's compiles (issue #181), about 0.85 s each; with the budget spent, that frame's other
/// new pipelines are put off and retried in later frames, where the crash memory refuses the bad
/// ones at once. A single crash can still cost the frame the ~0.85 s it takes, or on macOS 15 the
/// ~30 s the compiler retries for, out of its budget.
pub(crate) fn compile_failed(name: &str, error: &str) {
    if !baremetal_metal::is_compiler_crash(error) {
        return;
    }
    spend_frame_budget();
    // The frame this was last logged for: one warning a frame, however many pipelines crash.
    static WARNED: Mutex<u64> = Mutex::new(u64::MAX);
    let frame = crate::frame::current();
    let mut warned = WARNED.lock().unwrap_or_else(|e| e.into_inner());
    if *warned != frame {
        *warned = frame;
        tracing::warn!(frame, pipeline = name, "a compile crashed Metal's compiler; no new pipelines this frame");
    }
}

/// A compile that ended in a crash of Metal's compiler spends the rest of the frame's budget
/// (issue #181: nine of them held one frame for 7.3 s) and is what `compile_wait` sees, so the
/// frame is handed no new pipeline; one refused for a reason of the host's spends nothing.
#[cfg(test)]
#[test]
fn a_compiler_crash_spends_the_frame_budget() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fn whole_frame() {
        *BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = crate::prewarm::FrameBudget::new();
    }
    struct Whole;
    impl Drop for Whole {
        fn drop(&mut self) {
            whole_frame();
        }
    }
    // The budget is the process's and every other test reads it under `TITLE`: hold it, and start
    // the frame here, so no test of theirs runs while this one has spent the budget.
    let _title = lock(Metric::HoldOther);
    whole_frame();
    let _whole = Whole;
    let before = frame_left_now();
    assert!(!before.is_zero(), "a frame starts with its budget");
    // A refusal of `make_render`'s, not a crash.
    compile_failed("a guessed pipeline", "a target format the host does not know");
    let left = frame_left_now();
    assert!(!left.is_zero(), "a refusal is not a crash");
    assert!(left <= before);
    assert!(!frame_spent_by_crash());

    compile_failed(
        "a guessed pipeline",
        "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED. \
         This error occurred after multiple retries.",
    );
    assert!(frame_left_now().is_zero(), "a crash spends the frame");
    assert!(frame_spent_by_crash(), "and `compile_wait` tells it from a frame out of time");
}

/// How long a new pipeline may hold the current frame while Metal makes it: what the frame has
/// left of its budget; past it, the few ms a pipeline the disk cache and the archive hold takes
/// (so a warm frame that outlasts its budget puts none off), until one is not made in them; then
/// nothing. A cold world frame asks for some 800 past its budget: 20 ms each would be 16 s. A
/// frame a crash spent gets nothing: the compiler service is down for the rest of it, and the
/// 20 ms window let 12 pipelines of one frame fail within 0.22 s, each refused and remembered as
/// a crash of its own.
fn pipeline_wait_bake_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::env_on("BAREMETAL_PIPELINE_WAIT_BAKE"))
}

fn is_bake_pipeline(targets: &TargetFormats, key: Option<usize>) -> bool {
    const SMALL_BAKE_COMPUTE_BYTES: usize = 49_152;
    if !pipeline_wait_bake_enabled() || frame_spent_by_crash() {
        return false;
    }
    // Catch both single-target and MRT (albedo+normal+roughness) 2D texture-bake passes
    // (`depth.is_none()`), while keeping 3D world/camera-turn passes (`depth.is_some()`)
    // on the non-blocking 16 ms frame budget.
    let is_2d_bake_render = targets.depth.is_none() && !targets.color.is_empty();
    let is_small_bake_compute = targets.depth.is_none()
        && targets.color.is_empty()
        && key.is_some_and(|k| {
            crate::pipeline::compute_shader(k as This)
                .is_some_and(|s| s.size <= SMALL_BAKE_COMPUTE_BYTES)
        });
    is_2d_bake_render || is_small_bake_compute
}

fn compile_wait_for(
    t: &MetalTitle,
    targets: &TargetFormats,
    key: Option<usize>,
) -> std::time::Duration {
    if is_bake_pipeline(targets, key) {
        return std::time::Duration::from_secs(3);
    }
    compile_wait(t)
}

fn compile_wait(t: &MetalTitle) -> std::time::Duration {
    // Metal binary-archive deserialization takes 25-170 ms on complex mesh+pixel PSOs; 20 ms
    // dropped 1,300+ mesh draws ("pop-in") whenever a single archived load exceeded 20 ms.
    const ARCHIVED: std::time::Duration = std::time::Duration::from_millis(200);
    const MAX_PUT_OFF_BEFORE_CLIFF: u64 = 4;
    /// The frame last past its budget, and the pipelines put off before that.
    static PAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    // BAREMETAL_PIPELINE_WAIT=1: wait like the BVH builder; crash-spent frames still get nothing.
    if crate::prewarm::pipeline_wait_enabled() && !frame_spent_by_crash() {
        return crate::prewarm::PIPELINE_WAIT_CAP;
    }
    let left = frame_left();
    if !left.is_zero() {
        return left;
    }
    if frame_spent_by_crash() {
        return std::time::Duration::ZERO;
    }
    // Off-lock capture needs a non-zero budget: zero returns put-off with no wait and the draw is
    // dropped instead of deferred (wait runs unlocked via ColdWork::Compile, not under TITLE).
    if offlock_can_defer() {
        return ARCHIVED;
    }
    let frame = crate::frame::current();
    let mut past = PAST.lock().unwrap_or_else(|e| e.into_inner());
    if past.0 != frame {
        *past = (frame, t.shaders.put_off);
    }
    if t.shaders.put_off.saturating_sub(past.1) < MAX_PUT_OFF_BEFORE_CLIFF { ARCHIVED } else { left }
}

/// Whether a compile that crashed Metal's compiler spent the current frame ([`frame_left`] is
/// zero for a frame that is merely past its time too; this tells the two apart).
fn frame_spent_by_crash() -> bool {
    BUDGET.lock().unwrap_or_else(|e| e.into_inner()).spent_by_crash()
}

/// When this frame made its first new pipeline, and pipelines put off since ([`pipe`]).
static BUDGET: Mutex<crate::prewarm::FrameBudget> = Mutex::new(crate::prewarm::FrameBudget::new());
static PUT_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Runs a translation `what` names on a thread of its own, once at a time per name, for a
/// pipeline put off past the frame's budget ([`guess`]).
fn put_off(what: String, translate: impl FnOnce() + Send + 'static) {
    static RUNNING: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    if !RUNNING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(what.clone()) {
        return;
    }
    let n = PUT_OFF.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(put_off = n, "pipelines put off for their translations so far");
    }
    let _ = std::thread::Builder::new().name("shader-put-off".into()).spawn(move || {
        crate::prewarm::lower_priority();
        translate();
        if let Some(r) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            r.remove(&what);
        }
    });
}

// Pass trace (`BAREMETAL_TRACE_PASSES=<dir>,<skip>,<presents>`, docs/native-host.md): every draw,
// dispatch, clear and copy of a few world frames in queue order (`PASS`), the commands the host
// could not prepare (`PASSFAIL`), and at the window's last present each texture they named
// (`PASSTEX`, with a .ppm in <dir>). Off unless the variable is set: callers test `pass_on()`
// before building a line, so with it unset no line is formatted and nothing is kept.
use super::pass_on;
static PASS_KEYS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
// Why the last draw on this thread was dropped, for its `PASS` line.
thread_local! { static LAST_WHY: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") }; }

/// `BAREMETAL_TRACE_PASSES`' value: the folder for images, how many world presents to let pass
/// first, and how many presents the window lasts after the one that opens it.
fn pass_config(v: &str) -> (String, u64, i64) {
    let mut parts = v.split(',');
    let dir = parts.next().filter(|d| !d.is_empty()).unwrap_or(".").to_owned();
    let skip = parts.next().and_then(|s| s.trim().parse().ok()).unwrap_or(100);
    let presents = parts.next().and_then(|s| s.trim().parse().ok()).unwrap_or(4);
    (dir, skip, presents)
}

/// Whether the pass trace's window opens at this present: `skip` world presents have gone by
/// and, with `BAREMETAL_TRACE_PASSES_WHEN=<file>`, that file exists, or with
/// `BAREMETAL_TRACE_PASSES_EVERY=<seconds>`, that long has passed since the last window opened
/// (`since`, `None` before the first). A person playing can then open a window at a moment of
/// play (`touch <file>`; the window removes the file, so touch it again for another), or leave
/// windows to open on their own through a long run, without guessing a present count.
fn pass_due(world: u64, skip: u64, when: Option<&std::path::Path>, every: Option<u64>, since: Option<u64>) -> bool {
    let timed = every.map(|e| since.is_none_or(|s| s >= e));
    world >= skip
        && match (when, timed) {
            (None, None) => true,
            (when, timed) => when.is_some_and(std::path::Path::exists) || timed == Some(true),
        }
}
#[cfg(test)]
#[test]
fn pass_trace_waits_for_its_file_when_given_one() {
    let file = std::env::temp_dir().join(format!("baremetal-pass-when-{}", std::process::id()));
    let _ = std::fs::remove_file(&file);
    assert!(!pass_due(3, 4, None, None, None));
    assert!(pass_due(4, 4, None, None, None));
    assert!(!pass_due(9, 4, Some(&file), None, None));
    // On a timer: the first window after `skip`, then one each `every` seconds.
    assert!(pass_due(9, 4, None, Some(90), None));
    assert!(!pass_due(9, 4, None, Some(90), Some(89)));
    assert!(pass_due(9, 4, None, Some(90), Some(90)));
    assert!(!pass_due(3, 4, None, Some(90), None));
    std::fs::write(&file, b"").unwrap();
    assert!(!pass_due(3, 4, Some(&file), None, None));
    assert!(pass_due(9, 4, Some(&file), None, None));
    // Both: the file opens one before the timer is due.
    assert!(pass_due(9, 4, Some(&file), Some(90), Some(10)));
    let _ = std::fs::remove_file(&file);
    assert!(!pass_due(9, 4, Some(&file), Some(90), Some(10)));
}
#[cfg(test)]
#[test]
fn skip_draws_takes_full_hashes_only() {
    assert_eq!(skip_hashes(" 99EFD78FE89B1349,abc,0f8f96e17fabe141x,0f8f96e17fabe141 "), ["99efd78fe89b1349", "0f8f96e17fabe141"]);
    assert!(skip_hashes("").is_empty());
}

#[cfg(test)]
#[test]
fn root_mapped_finds_where_the_mapping_ends() {
    assert_eq!(root_mapped(|_| false, 1 << 24), 0);
    assert_eq!(root_mapped(|_| true, 1 << 24), 1 << 24);
    let got = root_mapped(|len| len <= 300_000, 1 << 24);
    assert!((300_000 - 4096..=300_000).contains(&got), "{got}");
}

#[cfg(test)]
#[test]
fn pass_trace_reads_its_switch_and_stays_off_without_it() {
    assert_eq!(pass_config("/tmp/p,8,5"), ("/tmp/p".into(), 8, 5));
    assert_eq!(pass_config("/tmp/p"), ("/tmp/p".into(), 100, 4));
    assert_eq!(pass_config(",x,"), (".".into(), 100, 4));
    // No test sets `BAREMETAL_TRACE_PASSES`, so the window never opens and nothing is noted.
    assert!(!pass_on());
}

fn pass_tex(k: usize) -> String {
    match crate::resource::texture_info(k as This) {
        Some(i) => format!("{k:#x}:f{}:{}x{}@{:#x}", i.format, i.width, i.height, i.memory as usize),
        None => format!("{k:#x}:?"),
    }
}

/// One piece of work, as it is recorded: its shaders, targets and the textures its tables name.
fn pass_note(t: &MetalTitle, l: &mut MetalList, kind: &str, outcome: &str, compute: bool, n: u32) {
    let sh = stage_hashes(l.pipeline);
    let (reads, writes, none, keys) = if compute {
        // Every entry the shader declares (#54: a writer at entry 81 was hidden); past 24, only
        // views it can write, so a window over thousands of dispatches still finishes.
        let limits = super::host::compute_pass_limits(l.list.compute_binding());
        t.host.pass_views(l.list.compute_args(), &limits, l.list.compute_binding(), super::host::PASS_READS_LISTED)
    } else {
        let (root, binding) = l.list.graphics_args();
        let mut limits: Vec<(u8, usize)> = Vec::new();
        if let Some(b) = binding.filter(|_| outcome.starts_with("ran")) {
            limits.extend(b.table_entries.iter().copied());
            if let Some(ps) = &b.ps {
                limits.extend(ps.table_entries.iter().copied());
            }
            if limits.is_empty() { limits.push((255, 0)); }
        }
        t.host.pass_views(root, &limits, binding, usize::MAX)
    };
    let tg: Vec<String> = if compute { Vec::new() } else { l.target_keys.iter().map(|&k| pass_tex(k)).collect() };
    {
        let mut ks = PASS_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        for k in keys.iter().chain(if compute { [].iter() } else { l.target_keys.iter() }) {
            if !ks.contains(k) { ks.push(*k); }
        }
    }
    let at = l.list.cmds.len();
    l.list.notes.push((at, format!("kind={kind} n={n} out={outcome:?} sh={sh:?} tg={tg:?} rd={reads:?} wr={writes:?} none={none} topo={}", l.topology)));
}

fn pass_note_op(l: &mut MetalList, what: &str, src: Option<usize>, dst: Option<usize>) {
    {
        let mut ks = PASS_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        for k in src.iter().chain(dst.iter()) {
            if !ks.contains(k) { ks.push(*k); }
        }
    }
    let at = l.list.cmds.len();
    l.list.notes.push((at, format!("kind={what} src={:?} dst={:?}", src.map(pass_tex), dst.map(pass_tex))));
}

/// The description of a texture the pass trace named: the title's object at `key`, else the
/// host's own record (`host`). A placed texture's key is no object's address
/// (`textures::placed_key` sets its top bit), so only the host's record describes it: reading it
/// as an object crashed the game at the window's last present.
fn pass_info(key: usize, host: impl Fn(usize) -> Option<super::textures::TextureInfo>) -> Option<super::textures::TextureInfo> {
    if key >> (usize::BITS - 1) != 0 {
        return host(key);
    }
    crate::resource::texture_info(key as This).or_else(|| host(key))
}

#[cfg(test)]
#[test]
fn the_pass_trace_reads_no_object_at_a_placed_textures_key() {
    let key = super::textures::placed_key(0x1000, &[0; 14]);
    assert!(pass_info(key, |_| None).is_none());
}

/// A short hash of each slice of `raw` (`slice` bytes each), so that two presents' `PASSTEX`
/// lines show which layers of a texture changed between them (a noise table that should move
/// with the frame, #67). At most 64 slices are named.
fn slice_hashes(raw: &[u8], slice: usize) -> Vec<String> {
    raw.chunks_exact(slice.max(1)).take(64).map(|s| blake3::hash(s).to_hex()[..8].to_string()).collect()
}

#[cfg(test)]
#[test]
fn slice_hashes_tell_changed_layers_apart() {
    let a = [[1u8; 4], [2; 4], [1; 4]].concat();
    let h = slice_hashes(&a, 4);
    assert_eq!(h.len(), 3);
    assert_eq!(h[0], h[2]);
    assert_ne!(h[0], h[1]);
    assert_eq!(h[0].len(), 8);
}

/// `BAREMETAL_TRACE_PASSES_KEY=1`: F9 in the game window was pressed since the last present.
static PASS_KEY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The window's key (F9 in the game window, `BAREMETAL_TRACE_PASSES_KEY=1`): the next present
/// opens a pass-trace window, if none is open.
pub fn pass_key() {
    PASS_KEY.store(true, Ordering::Relaxed);
}

/// Whether this present opens a pass-trace window. `left` is the window's presents to go
/// (`i64::MIN` before the first window, below 0 once one has closed). Without the key, the one
/// window opens after `skip` world presents; with it, each press opens one when none is open.
fn window_opens(key_mode: bool, pressed: bool, world: u64, skip: u64, left: i64) -> bool {
    if key_mode {
        pressed && left < 0
    } else {
        left == i64::MIN && world >= skip
    }
}

#[cfg(test)]
#[test]
fn a_key_opens_a_pass_window_only_when_none_is_open() {
    assert!(window_opens(false, false, 120, 120, i64::MIN));
    assert!(!window_opens(false, false, 119, 120, i64::MIN));
    assert!(!window_opens(false, false, 500, 120, -1), "one window without the key");
    assert!(!window_opens(true, false, 500, 0, i64::MIN), "the key ignores the world count");
    assert!(window_opens(true, true, 0, 120, i64::MIN));
    assert!(window_opens(true, true, 0, 0, -1), "again after a window closes");
    assert!(!window_opens(true, true, 0, 0, 2), "not while one is open");
}

/// At each present: switch the window on and off, and while on write every texture the window's
/// work named: its range, how much is non-zero and not finite, and (colour formats) an image.
fn pass_present(resource: This) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LEFT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MIN);
    static NUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CONFIG: OnceLock<Option<(String, u64, i64)>> = OnceLock::new();
    let Some((dir, skip, presents)) =
        CONFIG.get_or_init(|| std::env::var("BAREMETAL_TRACE_PASSES").ok().map(|v| pass_config(&v)))
    else {
        return;
    };
    let (skip, presents) = (*skip, *presents);
    let num = NUM.fetch_add(1, Ordering::Relaxed);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let left = LEFT.load(Ordering::Relaxed);
    // `skip` counts world presents (500 draws or more recorded since the last present).
    static LASTREC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let rec = RECORDED.load(Ordering::Relaxed);
    if rec - LASTREC.swap(rec, Ordering::Relaxed) >= 500 {
        WORLD.fetch_add(1, Ordering::Relaxed);
    }
    static KEY_MODE: OnceLock<bool> = OnceLock::new();
    let key_mode = *KEY_MODE.get_or_init(|| baremetal_core::env_on("BAREMETAL_TRACE_PASSES_KEY"));
    let pressed = key_mode && PASS_KEY.swap(false, Ordering::Relaxed);
    static WHEN: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let when = WHEN.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_PASSES_WHEN").map(Into::into)).as_deref();
    static EVERY: OnceLock<Option<u64>> = OnceLock::new();
    let every = *EVERY.get_or_init(|| std::env::var("BAREMETAL_TRACE_PASSES_EVERY").ok().and_then(|v| v.trim().parse().ok()));
    // When the last window opened (seconds from the first present), `u64::MAX` before the first.
    static OPENED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let opened = OPENED.load(Ordering::Relaxed);
    let since = (opened != u64::MAX).then(|| now.saturating_sub(opened));
    let world = WORLD.load(Ordering::Relaxed);
    // With a file or a timer, those open windows (and the key too) whenever none is open.
    let opens = if when.is_some() || every.is_some() {
        left < 0 && (pressed || pass_due(world, skip, when, every, since))
    } else {
        window_opens(key_mode, pressed, world, skip, left)
    };
    if opens {
        OPENED.store(now, Ordering::Relaxed);
        // The file is used up: `touch` it again for another window.
        if let Some(file) = when {
            let _ = std::fs::remove_file(file);
        }
        LEFT.store(presents, Ordering::Relaxed);
        // Only textures this window's work names are dumped at its end.
        PASS_KEYS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        super::PASS_ON.store(true, Ordering::Relaxed);
        eprintln!("PASSWINDOW start present={num} t={now}{}", if pressed { " key" } else { "" });
        return;
    }
    if left < 0 {
        return;
    }
    eprintln!("PASSPRESENT present={num} left={left} resource={}", pass_tex(resource as usize));
    let dump = left == 0 || std::env::var("BAREMETAL_TRACE_PASSES_DUMP_EACH").is_ok();
    if left == 0 {
        super::PASS_ON.store(false, Ordering::Relaxed);
    }
    LEFT.store(left - 1, Ordering::Relaxed);
    if !dump {
        return;
    }
    let mut keys = PASS_KEYS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if !keys.contains(&(resource as usize)) { keys.push(resource as usize); }
    with_title(|t| {
        for key in keys {
            let Some(info) = pass_info(key, |k| t.info_of(k).cloned()) else { continue };
            let (w, h) = (info.width as usize, info.height as usize);
            let hdr_bpp = hdr_target_bpp(info.format);
            let bpp = hdr_bpp.unwrap_or(match info.format {
                11 | 16 => 8,
                28 | 29 | 34 | 41 | 42 | 87 | 91 => 4,
                49 | 54 | 56 | 57 => 2,
                61 | 62 | 65 => 1,
                _ => 0,
            });
            // A 3D texture (a colour grading table) is read whole, and a 2D array (a noise or
            // dither table whose layer a shader may pick by frame) layer by layer: either is
            // written as one image of its slices stacked top to bottom.
            let array = info.dimension != baremetal_formats::texture::Dimension::Tex3d && info.depth_or_layers > 1;
            let d = info.depth_or_layers.max(1) as usize;
            let d = if info.dimension == baremetal_formats::texture::Dimension::Tex3d || array { d } else { 1 };
            if bpp == 0 || w * h == 0 || w * h * d > 3840 * 2160 {
                eprintln!("PASSTEX present={num} key={key:#x} fmt={} {w}x{h} layers={} skipped{}", info.format, info.depth_or_layers, pass_mips(t, key, &info));
                continue;
            }
            let Some(tex) = t.texture_of(key) else {
                eprintln!("PASSTEX present={num} key={key:#x} fmt={} {w}x{h} no host texture", info.format);
                continue;
            };
            // The line keeps the title's size; the image is of what the host texture has.
            let (tw, th) = (w, h);
            let (top, w, h, raw) = pass_read(t, key, &tex, [w, h, d], array, bpp);
            let nonzero = raw.chunks_exact(bpp).filter(|p| p.iter().any(|&b| b != 0)).count() as f64 / (w * h * d) as f64;
            let mut slices = String::new();
            if d > 1 {
                let lit = raw.chunks_exact(w * h * bpp).filter(|s| s.iter().any(|&b| b != 0)).count();
                let distinct = raw.chunks_exact(bpp).collect::<std::collections::HashSet<_>>().len();
                let label = if array { "layers" } else { "depth" };
                slices = format!(" {label}={d} slices_nonzero={lit} distinct_texels={distinct} slice_hashes=[{}]", slice_hashes(&raw, w * h * bpp).join(","));
            }
            let name = format!("p{num}_{key:x}_f{}_{w}x{h}.ppm", info.format);
            let mut out = format!("P6\n{w} {}\n255\n", h * d).into_bytes();
            let mut extra = String::new();
            match info.format {
                _ if hdr_bpp.is_some() => {
                    let rgb: Vec<[f32; 3]> = raw.chunks_exact(bpp).map(|p| decode_hdr(info.format, p)).collect();
                    // Keep the existing raw half-component count, including alpha.
                    let infnan16 = if info.format == 10 {
                        raw.chunks_exact(2).filter(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7c00 == 0x7c00).count()
                    } else {
                        0
                    };
                    extra = pass_hdr_stats(&rgb, infnan16);
                    // A few texels of 32-bit floats (exposure and histogram results): every channel, alpha too.
                    if info.format == 2 && w * h <= 16 {
                        let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                        extra += &format!(" values={v:?}");
                    }
                    out.extend(rgb.iter().flat_map(|c| c.map(|v| if v.is_finite() && v > 0.0 { ((v / (1.0 + v)).sqrt() * 255.0) as u8 } else { 0 })));
                }
                28 | 29 | 87 | 91 => {
                    let bgra = matches!(info.format, 87 | 91);
                    out.extend(raw.chunks_exact(4).flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
                }
                _ => {
                    // Any other: the low byte of up to three channels, as grey or colour.
                    out.extend(raw.chunks_exact(bpp).flat_map(|p| [p[0], p[bpp / 2], p[bpp - 1]]));
                }
            }
            write_dump(dir, &name, &out);
            let dropped = if top > 0 { format!(" dropped={top} image={w}x{h}") } else { String::new() };
            eprintln!("PASSTEX present={num} key={key:#x} fmt={} {tw}x{th}{dropped} at={:#x} nonzero={nonzero:.4}{slices}{extra} file={name}", info.format, info.memory as usize);
        }
    });
}

/// Report finite RGB coverage independently of the legacy raw-byte and channel counts.
fn pass_hdr_stats(rgb: &[[f32; 3]], infnan16: usize) -> String {
    let (mut max, mut min, mut sum) = (f32::MIN, f32::MAX, 0f64);
    let (mut bad, mut negative) = (0, 0);
    let (mut finite_nonzero_texels, mut nonfinite_texels) = (0, 0);
    for texel in rgb {
        let mut nonzero = false;
        let mut finite = true;
        for &channel in texel {
            if !channel.is_finite() {
                bad += 1;
                finite = false;
                continue;
            }
            max = max.max(channel);
            min = min.min(channel);
            sum += f64::from(channel);
            negative += usize::from(channel < 0.0);
            nonzero |= channel != 0.0;
        }
        finite_nonzero_texels += usize::from(finite && nonzero);
        nonfinite_texels += usize::from(!finite);
    }
    let mean = sum / (rgb.len() * 3).max(1) as f64;
    format!(
        " max={max} min={min} mean={mean} notfinite={bad} infnan16={infnan16} negative={negative} finite_nonzero_texels={finite_nonzero_texels} nonfinite_texels={nonfinite_texels}"
    )
}

#[test]
fn pass_hdr_coverage_excludes_nonfinite_texels_and_ignores_alpha() {
    // R11G11B10: all zero, finite red, invalid red and green, and finite red with invalid blue.
    let packed = [0u32, 0x3c0, 0x7c1 | (0x7c0 << 11), 0x3c0 | (0x3e0 << 22)];
    let rgb = packed.map(|bits| decode_hdr(26, &bits.to_le_bytes()));
    let stats = pass_hdr_stats(&rgb, 0);
    assert!(stats.contains(" notfinite=3 "));
    assert!(stats.ends_with(" finite_nonzero_texels=1 nonfinite_texels=2"));

    // RGBA16F: alpha alone (even infinity) and signed zero do not contribute to RGB coverage.
    let halves = [0u64, 0x7c00_0000_0000_8000, 0x0000_0000_0000_b800];
    let rgb = halves.map(|bits| decode_hdr(10, &bits.to_le_bytes()));
    let stats = pass_hdr_stats(&rgb, 1);
    assert!(stats.contains(" notfinite=0 infnan16=1 negative=1 "));
    assert!(stats.ends_with(" finite_nonzero_texels=1 nonfinite_texels=0"));
}

/// What `PASSTEX` reads for the image of title texture `key` (`w` x `h`, `d` slices, `bpp` bytes
/// a texel): the host texture's level 0, each layer of an array in turn (a 3D texture whole).
/// Returns the title level that is (`NativeHost::top_level`), its size and its texels.
pub(super) fn pass_read(
    t: &MetalTitle,
    key: usize,
    tex: &<Metal as baremetal_backend::resources::ResourceBackend>::Texture,
    [w, h, d]: [usize; 3],
    array: bool,
    bpp: usize,
) -> (usize, usize, usize, Vec<u8>) {
    let (top, w, h) = t.host.top_level(key, w, h);
    let mut raw = vec![0u8; w * h * d * bpp];
    if array {
        for (layer, out) in raw.chunks_exact_mut(w * h * bpp).enumerate() {
            baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, tex, 0, layer, out, w * bpp, w * h * bpp);
        }
    } else {
        baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
    }
    (top, w, h, raw)
}

/// For a single 2D texture `PASSTEX` decodes no image of (block-compressed ones): the share of
/// non-zero elements (blocks) in each mip of the host texture (`-` for a level it was made
/// without, `NativeHost::host_level`), and in the title memory the host read it from (mips in the tail,
/// which share a block, are left out), so a trace shows which mips the title had not filled and
/// which the host had not uploaded.
pub(super) fn pass_mips(t: &mut MetalTitle, key: usize, info: &super::textures::TextureInfo) -> String {
    let l = &info.layout;
    let n = l.desc.element_bytes as usize;
    if info.depth_or_layers > 1 || info.dimension != baremetal_formats::texture::Dimension::Tex2d || n == 0 {
        return String::new();
    }
    let Some(tex) = t.texture_of(key) else { return " no host texture".into() };
    if let Some(depth) = pass_depth(t, &tex, l.mips[0].width as usize * l.mips[0].height as usize) {
        return format!(" at={:#x}{depth}", info.memory as usize);
    }
    let share = |bytes: &[u8]| bytes.chunks_exact(n).filter(|e| e.iter().any(|&b| b != 0)).count() as f64 / (bytes.len() / n).max(1) as f64;
    let (mut host, mut title) = (Vec::new(), Vec::new());
    for (mip, m) in l.mips.iter().enumerate() {
        let (w, h) = (m.width as usize, m.height as usize);
        host.push(t.host.host_level(key, mip).map_or_else(
            || "-".to_owned(),
            |level| {
                let mut out = vec![0u8; w * h * n];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, level, 0, &mut out, w * n, w * h * n);
                format!("{:.3}", share(&out))
            },
        ));
        if (mip as u32) < l.first_tail_mip {
            let bytes = super::textures::read_memory(info.memory.wrapping_add(m.offset as usize), (m.pitch * m.rows) as usize * n);
            title.push(format!("{:.3}", share(&bytes)));
        }
    }
    format!(" at={:#x} mips_nonzero=[{}] title_mips_nonzero=[{}]", info.memory as usize, host.join(","), title.join(","))
}

/// A depth texture's level 0 for `PASSTEX`: the share of texels that are not 0 and the lowest
/// and highest depth. `read_texture` gives a combined depth and stencil texture no bytes, so the
/// trace read every such target as all zero; this reads the depth plane through a blit
/// (`debug_read_depth`).
/// `None` for a texture that is not depth.
fn pass_depth(t: &MetalTitle, tex: &<Metal as baremetal_backend::resources::ResourceBackend>::Texture, texels: usize) -> Option<String> {
    let mut raw = vec![0u8; texels * 4];
    let texel = t.host.backend.debug_read_depth(tex, &mut raw)?;
    Some(depth_stats(&raw[..texels * texel], texel))
}

/// [`pass_depth`]'s line from the depth plane's bytes (32-bit floats, or 16-bit normalised).
fn depth_stats(raw: &[u8], texel: usize) -> String {
    let v: Vec<f32> = raw
        .chunks_exact(texel)
        .map(|b| if texel == 4 { f32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0 })
        .collect();
    let nonzero = v.iter().filter(|&&d| d != 0.0).count() as f64 / v.len().max(1) as f64;
    let (min, max) = v.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
    format!(" depth_nonzero={nonzero:.3} depth_min={min} depth_max={max}")
}

/// Work dropped because its pipeline has no host pipeline.
static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A draw into `l`'s targets that the host drops, counted per target for the trace.
fn trace_drop(l: &MetalList) {
    l.target_keys.iter().for_each(|&k| trace_bump(k, 2));
}

/// `n` dropped draws or executions, by what they were (their shaders and targets), for the frame
/// trace.
pub(crate) fn trace_drop_pipe(key: String, n: u32) {
    tally(&mut DROP_PIPES.lock().unwrap_or_else(|e| e.into_inner()), key, n);
}

/// Adds `n` to `key`'s count in `counts`, a new key last.
fn tally(counts: &mut Vec<(String, u32)>, key: String, n: u32) {
    match counts.iter_mut().find(|(k, _)| *k == key) {
        Some((_, c)) => *c += n,
        None => counts.push((key, n)),
    }
}

/// `BAREMETAL_TRACE_TARGETS` (the caller checks): `n` refused mesh dispatches of `l`'s pipeline,
/// counted by its shaders, why and targets in the frame's "draws dropped" lines (all of
/// `mesh_refused_*`).
fn trace_mesh_refused(l: &MetalList, why: &str, n: u32) {
    trace_drop_pipe(mesh_refused_key(&stage_hashes(l.pipeline), why, &l.targets), n);
}

/// [`trace_mesh_refused`] for a mesh dispatch refused before it reached the list's pipeline
/// (`DispatchMeshX` with a payload or unknown flags).
pub(crate) fn trace_mesh_refused_on(this: This, why: &str) {
    if tracing_targets() {
        with_list(this, |_, l| trace_mesh_refused(l, why, 1));
    }
}

/// What a refused mesh dispatch is counted as in the "draws dropped" lines: its pipeline's shaders
/// (mesh and pixel), why it was refused, and the formats of its targets.
fn mesh_refused_key(shaders: &[String], why: &str, targets: &TargetFormats) -> String {
    format!("{shaders:?} mesh refused {why} into {targets:?}")
}

/// What a refused draw is counted as: its pipeline's stage hashes, why, and target formats.
fn draw_refused_key(shaders: &[String], why: &str, targets: &TargetFormats) -> String {
    format!("{shaders:?} draw refused {why} into {targets:?}")
}

/// Put-off draws under an offlock round are deferred for retry (not counted as permanently lost).
fn defer_put_off_draw(why: &str) -> bool {
    offlock_can_defer() && why::is_put_off(why)
}

#[cfg(test)]
#[test]
fn refused_mesh_dispatches_are_counted_by_pipeline_and_reason() {
    use baremetal_backend::resources::Format;
    let gbuffer = TargetFormats { color: vec![Format::Rgba8Unorm, Format::Rgba16Float], depth: None };
    let pair = ["mesh 6727d4b9c8c84c2f".to_string(), "pixel c1e97a61dd4cb575".to_string()];
    let key = mesh_refused_key(&pair, "NoPipeline", &gbuffer);
    assert!(key.contains("mesh 6727d4b9c8c84c2f") && key.contains("pixel c1e97a61dd4cb575"), "{key}");
    assert!(key.contains("mesh refused NoPipeline into") && key.contains("Rgba16Float"), "{key}");
    let mut counts = Vec::new();
    tally(&mut counts, key.clone(), 37);
    tally(&mut counts, mesh_refused_key(&pair, "OverLimit", &gbuffer), 2);
    tally(&mut counts, mesh_refused_key(&pair[..1], "NoPipeline (DispatchMeshX payload)", &TargetFormats::default()), 1);
    tally(&mut counts, key.clone(), 3);
    assert_eq!(counts.len(), 3, "one entry per pipeline, reason and targets");
    assert_eq!(counts[0], (key, 40), "an execution of n records counts n");
}

#[cfg(test)]
#[test]
fn refused_draws_are_reported_with_pipeline_key_and_reason() {
    use baremetal_backend::resources::Format;
    let targets = TargetFormats { color: vec![Format::Rgba8Unorm], depth: Some(Format::D32Float) };
    let stages = ["vertex 58d926085fca4999".to_string(), "pixel edc1cad8ffb79bc9".to_string()];
    let key = draw_refused_key(&stages, why::PUT_OFF_COMPILE, &targets);
    assert!(key.contains("vertex 58d926085fca4999") && key.contains("pixel edc1cad8ffb79bc9"), "{key}");
    assert!(key.contains("draw refused") && key.contains(why::PUT_OFF_COMPILE), "{key}");
    assert!(key.contains("Rgba8Unorm") && key.contains("D32Float"), "{key}");
    let mut counts = Vec::new();
    tally(&mut counts, key.clone(), 1);
    tally(&mut counts, draw_refused_key(&stages, why::CONVERSION, &targets), 1);
    tally(&mut counts, key.clone(), 2);
    assert_eq!(counts.len(), 2, "one entry per pipeline key and reason");
    assert_eq!(counts[0], (key, 3));
}

#[cfg(test)]
#[test]
fn put_off_draws_under_offlock_are_deferred_not_lost() {
    assert!(!defer_put_off_draw(why::PUT_OFF_COMPILE), "no offlock: may drop for this frame");
    assert!(!defer_put_off_draw(why::CONVERSION), "hard refusal is never deferred");
    OFFLOCK_ACTIVE.set(true);
    let _clear = Defer(|| OFFLOCK_ACTIVE.set(false));
    assert!(defer_put_off_draw(why::PUT_OFF_COMPILE), "offlock put-off is deferred and retried");
    assert!(defer_put_off_draw(why::PUT_OFF_TRANSLATION));
    assert!(!defer_put_off_draw(why::NO_SHADERS), "missing shaders stay refused");
    // Deferred path schedules cold work so with_list_cold retries instead of dropped_for.
    let before = DROPPED.load(Ordering::Relaxed);
    assert!(defer_put_off_draw(why::PUT_OFF_COMPILE));
    schedule_cold_work(ColdWork::Translate(Vec::new()));
    assert!(cold_pending(), "deferred put-off leaves work for another round");
    assert!(finish_cold_work());
    assert_eq!(DROPPED.load(Ordering::Relaxed), before, "deferred put-off must not count as lost");
}

/// Work dropped since the last present, by reason, for the `BAREMETAL_TRACE_TARGETS` frame line.
pub(crate) fn trace_reason(why: &'static str) {
    if tracing_targets() {
        let mut r = DROP_REASONS.lock().unwrap_or_else(|e| e.into_inner());
        match r.iter_mut().find(|(w, _)| *w == why) {
            Some((_, n)) => *n += 1,
            None => r.push((why, 1)),
        }
    }
}

/// Counts a draw or dispatch the host drops, and warns the first time for each `why`.
pub(super) fn dropped(why: &'static str) {
    dropped_for(why, "");
}

/// Work dropped so far by what it was and why, for the "dropped work by reason" line.
static DROP_TOTALS: Mutex<Vec<(&'static str, &'static str, u64)>> = Mutex::new(Vec::new());

/// Draws and dispatches dropped because their pipeline was put off (a later one makes it), also
/// in `no_pipeline`: `no_pipeline - put_off` is what refusals cost.
static PUT_OFF_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Put-off draws since the last present: a later guest draw retries, so the hole is one frame.
static PUT_OFF_SINCE_PRESENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_put_off_draws(n: u64) {
    PUT_OFF_DRAWS.fetch_add(n, Ordering::Relaxed);
    PUT_OFF_SINCE_PRESENT.fetch_add(n, Ordering::Relaxed);
}

/// Arms present to hold the previous complete frame when this tick dropped a put-off draw.
fn arm_put_off_present_hold() {
    if PUT_OFF_SINCE_PRESENT.swap(0, Ordering::Relaxed) > 0 {
        baremetal_metal::present::hold_previous_complete_frame();
    }
}

#[cfg(test)]
#[test]
fn put_off_since_present_arms_hold_once_then_clears() {
    let _ = PUT_OFF_SINCE_PRESENT.swap(0, Ordering::Relaxed);
    note_put_off_draws(2);
    assert_eq!(PUT_OFF_SINCE_PRESENT.load(Ordering::Relaxed), 2);
    arm_put_off_present_hold();
    assert_eq!(PUT_OFF_SINCE_PRESENT.load(Ordering::Relaxed), 0);
    // A complete tick leaves the hold disarmed.
    arm_put_off_present_hold();
    assert_eq!(PUT_OFF_SINCE_PRESENT.load(Ordering::Relaxed), 0);
}

/// [`dropped`] work `what` whose pipeline is missing for reason `why` (a [`why`] constant):
/// warned the first time for each pair, and counted by pair.
pub(super) fn dropped_for(what: &'static str, why: &'static str) {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    if why::is_put_off(why) {
        note_put_off_draws(1);
    }
    let reason = if why.is_empty() { what } else { why };
    if pass_on() {
        LAST_WHY.with(|w| w.set(reason));
    }
    trace_reason(reason);
    let mut d = DROP_TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    match d.iter_mut().find(|(w, y, _)| *w == what && *y == why) {
        Some((_, _, n)) => *n += 1,
        None => {
            d.push((what, why, 1));
            let sep = if why.is_empty() { "" } else { ": " };
            tracing::warn!("native host drops work: {what}{sep}{why} (first time; counted in \"native draws so far\")");
        }
    }
}

/// A warning logged once per distinct `what` for the run.
pub(crate) fn warn_once(what: &'static str) {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&what) {
        seen.push(what);
        tracing::warn!("native host drops work: {what} (first time; counted in \"native draws so far\")");
    }
}

/// Draws the title recorded, and those that went on to the host list.
static RECORDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static ENCODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static TEXTURE_COPIES_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Presents whose resource had no host texture.
static NO_TEXTURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(draws recorded, draws handed to the host list, draws dropped for want of a host pipeline,
/// presents that found no host texture)`, for the frame log.
pub(crate) fn draw_counts() -> (u64, u64, u64, u64) {
    (
        RECORDED.load(Ordering::Relaxed),
        ENCODED.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Relaxed),
        NO_TEXTURE.load(Ordering::Relaxed),
    )
}


/// The frame log's line of native draw counters, and the commands dropped by kind (kept out of
/// `PresentX`, whose frame it would otherwise enlarge).
#[inline(never)]
pub(crate) fn log_draw_counts(frame: u64) {
    let (recorded, encoded, no_pipeline, no_texture) = draw_counts();
    let [mesh, mesh_indirect] = MESH_DROPPED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let copies_recorded = COPIES[0].load(Ordering::Relaxed);
    let copies = TEXTURE_COPIES_DROPPED.load(Ordering::Relaxed);
    let [mesh_drawn, mesh_refused_over_limit, mesh_refused_conversion, mesh_refused_no_pipeline] = MESH_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let mesh_split_drawn = MESH_SPLIT_DRAWN.load(Ordering::Relaxed);
    let indirect = crate::list::indirect_dropped();
    let [capped_dispatch, capped_draw, capped_mesh] = super::list::capped();
    let bvh_builder_skipped = BVH_BUILDER_SKIPPED.load(Ordering::Relaxed);
    let put_off = PUT_OFF_DRAWS.load(Ordering::Relaxed);
    let (r, heap_cleared, [dropped_unset_root, dropped_unmapped, dropped_failed, typed_views, resource_heaps, twin_copies], metal_mb) = with_title(|t| {
        let h = &t.host;
        (h.backend.residency_counts(), h.cleared(), [h.unset_roots(), h.unmapped(), h.failed(), h.typed_views(), h.resource_heaps() as u64, h.twin_copies()], baremetal_backend::backend::ComputeBackend::allocated_bytes(&h.backend) >> 20)
    })
    .unwrap_or_default();
    // Where the memory is when command buffers stall (#79): Metal's own count and the process footprint.
    #[cfg(target_os = "macos")]
    let footprint_mb = baremetal_platform::mem::footprint() >> 20;
    #[cfg(not(target_os = "macos"))]
    let footprint_mb = 0usize;
    tracing::info!(frame, recorded, encoded, no_pipeline, put_off, no_texture, mesh, mesh_indirect, indirect, texture_copies = copies, copies_recorded, mesh_drawn, mesh_split_drawn, mesh_refused_over_limit, mesh_refused_conversion, mesh_refused_no_pipeline, bvh_builder_skipped, twin_copies, use_resource = r.use_resource, heap_resources = r.heap_resources, heap_entries = r.heap_entries, heap_allocations = r.heap_allocations, heap_set_mb = r.heap_set_bytes >> 20, metal_mb, footprint_mb, heap_cleared, dropped_unset_root, dropped_unmapped, dropped_failed, typed_views, resource_heaps, capped_dispatch, capped_draw, capped_mesh, "native draws so far");
    let totals = DROP_TOTALS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if !totals.is_empty() {
        let by: Vec<String> = totals.iter().map(|(what, why, n)| format!("{n} {what}{}{why}", if why.is_empty() { "" } else { ": " })).collect();
        tracing::info!(frame, "dropped work by reason so far: {}", by.join("; "));
    }
    if let Some(n) = super::host::heap_set_trace()
        && let Some([all, idle, never]) = with_title(|t| t.host.heap_set_report(n)).flatten()
    {
        let mb = |b: u64| b >> 20;
        tracing::info!(frame, idle_frames = n, textures = all.0, textures_mb = mb(all.1), buffers = all.2, buffers_mb = mb(all.3), idle_textures = idle.0, idle_textures_mb = mb(idle.1), idle_buffers = idle.2, idle_buffers_mb = mb(idle.3), never_textures = never.0, never_textures_mb = mb(never.1), never_buffers = never.2, never_buffers_mb = mb(never.3), "heap set: allocations (once over all heaps) no bound table named for that many frames (idle), or ever (never)");
    }
    if dropped_unmapped > 0 && env_set!("BAREMETAL_TRACE_TARGETS") {
        let (kinds, top) = with_title(|t| t.host.unmapped_kinds(12)).unwrap_or_default();
        tracing::info!(frame, kinds, ?top, "commands dropped at unmapped title memory so far, by kind");
    }
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_SHADER_CACHE").is_some_and(|v| !v.is_empty() && v != "0")) {
        let (shaders_cached, shaders_translated) = crate::shader_cache::counts();
        let (libraries_cached, libraries_converted) = baremetal_metal::disk::counts();
        tracing::info!(frame, shaders_cached, shaders_translated, libraries_cached, libraries_converted, "native shader cache so far");
    }
    let (typed_views, typed_views_live) =
        with_title(|t| (t.host.typed_views(), t.host.live_typed_views())).unwrap_or_default();
    if typed_views > 0 {
        tracing::info!(frame, typed_views, typed_views_live, "native typed buffer views");
    }
    super::descriptor_trace::log(frame);
    // What copying GPU-written textures back costs (all of it under the title lock).
    if let Some(s) = with_title(|t| t.host.collecting_written().then(|| t.stats.clone())).flatten() {
        let (kib, cached_kib, us) = (s.copied_back_bytes >> 10, s.copied_back_cached_bytes >> 10, s.copy_back_time.as_micros() as u64);
        tracing::info!(frame, textures = s.copied_back, checks = s.copy_back_checks, kib, cached_kib, us, "textures copied back so far");
    }
}

/// `BAREMETAL_DEBUG_DEPTH_ALWAYS=<hash>[+w],...`: pipelines with a stage of one of these hashes
/// draw with the depth test ALWAYS (`+w`: and write depth), to tell a depth test that fails from
/// a pixel shader that writes nothing. `Some(write)` for such a pipeline.
fn debug_depth_always(stages: &[(&'static str, std::sync::Arc<crate::pipeline::Shader>)]) -> Option<bool> {
    static LIST: OnceLock<Vec<(String, bool)>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("BAREMETAL_DEBUG_DEPTH_ALWAYS")
            .map(|v| v.split(',').filter(|h| !h.is_empty()).map(|h| (h.trim_end_matches("+w").to_owned(), h.ends_with("+w"))).collect())
            .unwrap_or_default()
    });
    stages.iter().find_map(|(_, sh)| list.iter().find(|(h, _)| sh.hash.ends_with(h.as_str())).map(|&(_, w)| w))
}

/// A title pipeline object's host pipeline: its shaders translated for the host, then converted.
/// The second result says the pipeline depends on the draw's targets.
fn make_pipe(t: &mut MetalTitle, key: usize, targets: &TargetFormats, rect: bool, one: bool, is_bake: bool) -> (Pipe<Metal>, bool) {
    let Some((stages, graphics)) = crate::pipeline::native_stages(key as This) else {
        return (Pipe::Refused(why::NO_SHADERS), false);
    };
    let mut graphics = graphics.map(|g| {
        if g.targets_match(&targets.color, targets.depth) {
            g
        } else {
            super::console_state::graphics_state_for(&g, targets.color.clone(), targets.depth)
        }
    });
    let console = graphics.is_some();
    if console && env_set!("BAREMETAL_TRACE_BIND") {
        tracing::info!(pipeline = key, ?targets, state = ?graphics, "console pipeline state at its draw");
    }
    if let (Some(g), Some(write)) = (graphics.as_mut(), debug_depth_always(&stages)) {
        g.debug_depth_always(write);
    }
    if let Some(g) = graphics.as_mut().filter(|_| rect && one) {
        g.one_rect();
    }
    (make_host_pipe(t, stages, graphics, rect, is_bake), console)
}

/// The host pipeline of compute pipeline `key` for dispatches of thread counts, made at first
/// use: its shader translated for them (`Options::thread_counts`).
fn thread_pipe(t: &mut MetalTitle, key: usize) -> Pipe<Metal> {
    if let Some(p) = t.thread_pipes.get(&key) {
        return p.clone();
    }
    let builder = crate::pipeline::is_builder(key as This);
    let is_bake = is_bake_pipeline(&TargetFormats::default(), Some(key));
    if !builder
        && !is_bake
        && frame_left().is_zero()
        && let Some(s) = crate::pipeline::compute_shader(key as This)
        && !s.threads_ready()
    {
        note_pso_manifest_compute(key, true);
        put_off(format!("{} threads", s.hash), move || drop(s.native_threads_shader()));
        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
    }
    let (hash, shader) = crate::pipeline::native_threads(key as This);
    let name = format!("compute {hash} by thread counts");
    t.compile_wait = if builder {
        BUILDER_WAIT
    } else if is_bake {
        std::time::Duration::from_secs(3)
    } else {
        compile_wait(t)
    };
    let put_off = t.shaders.put_off;
    let made = match shader {
        Ok(cs) => {
            let made = t.compute_pipe(&cs, &name);
            if matches!(made, Pipe::Refused(why::CONVERSION))
                && !super::shaders::options().atomic_locks
                && t.shaders.has_atomic64_refusal(&name)
                && let Some(src) = crate::pipeline::compute_shader(key as This)
                && let Ok(cs_al) = src.translate_threads_with_atomic_locks()
            {
                let prev_wait = t.compile_wait;
                if !frame_spent_by_crash() {
                    t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                }
                let retried = super::shaders::with_atomic_locks_retry(|| t.compute_pipe(&cs_al, &name));
                t.compile_wait = prev_wait;
                let (resolved, ok) = resolve_atomic64_retry(made, retried);
                if ok {
                    t.shaders.clear_atomic64_refusal(&name);
                }
                resolved
            } else {
                made
            }
        }
        Err(e) => {
            t.refused_translation(&name, e);
            Pipe::Refused(why::TRANSLATION)
        }
    };
    if baremetal_metal::metal::render_compile_wait_pending() {
        note_pso_manifest_compute(key, true);
        return made;
    }
    if builder {
        let made = builder_made(key, made, t.shaders.put_off != put_off, "thread counts");
        super::list_local::publish_thread_pipe(t, key, &made);
        t.thread_pipes.insert(key, made.clone());
        return made;
    }
    if t.shaders.put_off != put_off || matches!(made, Pipe::Refused(r) if why::is_put_off(r)) {
        note_pso_manifest_compute(key, true);
    } else {
        super::list_local::publish_thread_pipe(t, key, &made);
        t.thread_pipes.insert(key, made.clone());
        if matches!(made, Pipe::Compute(_)) {
            note_pso_manifest_compute(key, true);
        }
    }
    made
}

/// Resolves a converter-aware `atomic_locks` retry against the original conversion refusal.
/// Ready pipelines replace the refusal; pending compiles (`PUT_OFF_*`) stay pending so off-lock
/// waits complete and later fallbacks (e.g. `f16_packed`) do not overwrite them with `CONVERSION`.
pub(crate) fn resolve_atomic64_retry<B: baremetal_backend::resources::GraphicsBackend>(
    original: Pipe<B>,
    retried: Pipe<B>,
) -> (Pipe<B>, bool) {
    match &retried {
        Pipe::Compute(_) | Pipe::Render(_, _) => (retried, true),
        Pipe::Refused(reason) if why::is_put_off(reason) => (retried, false),
        _ => (original, false),
    }
}

fn make_host_pipe(
    t: &mut MetalTitle,
    stages: Vec<(&'static str, Arc<crate::pipeline::Shader>)>,
    graphics: Option<Graphics>,
    rect: bool,
    is_bake: bool,
) -> Pipe<Metal> {
    if stages.is_empty() && graphics.as_ref().is_some_and(|g| g.is_guessed()) {
        return Pipe::Skipped;
    }
    let name = stages
        .iter()
        .map(|(stage, s)| format!("{stage} {}", s.hash))
        .collect::<Vec<_>>()
        .join(" ");
    if let Some((_, mesh)) = stages.iter().find(|s| s.0 == "mesh") {
        if stages.iter().any(|s| !matches!(s.0, "mesh" | "pixel")) {
            t.refused_translation(&name, "console amplification/other stages are not translated".into());
            return Pipe::MeshRefused(super::title::MeshRefusal::ConversionFailed);
        }
        let pixel_arc = stages.iter().find(|s| s.0 == "pixel").map(|s| Arc::clone(&s.1));
        let pixel = pixel_arc.as_deref();
        let spent = !is_bake && frame_left().is_zero();
        let can_defer = !is_bake && offlock_can_defer();
        if spent && !mesh.linked_ready(pixel) {
            let mesh = Arc::clone(mesh);
            let label = match &pixel_arc {
                Some(p) => format!("{} {} linked", mesh.hash, p.hash),
                None => format!("{} linked", mesh.hash),
            };
            put_off(label, move || {
                let _ = mesh.native_linked(pixel_arc.as_deref());
            });
            t.shaders.put_off += 1;
            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
        }
        return match (graphics.as_ref(), mesh.native_linked(pixel)) {
            // Use the source mesh identity for the once-per-shader output-limit warning,
            // regardless of the stream's stage order or which pixel shader it pairs with.
            (Some(g), Ok(mut linked)) => {
                let mesh_name = format!("mesh {}", mesh.hash);
                let ps_hash = pixel.and_then(|p| u64::from_str_radix(&p.hash, 16).ok());
                let proactive_al = linked.passes.iter().any(|p| super::shaders::needs_atomic_locks_for_msc(p))
                    || linked.pixel.as_deref().is_some_and(super::shaders::needs_atomic_locks_for_msc);
                if proactive_al {
                    if !mesh.linked_atomic_locks_in_memory(pixel) {
                        if can_defer && !spent {
                            schedule_cold_work(ColdWork::LinkAtomicLocks(Arc::clone(mesh), pixel_arc.clone()));
                            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                        }
                        if spent && !mesh.linked_atomic_locks_ready(pixel) {
                            let mesh = Arc::clone(mesh);
                            let pixel_bg = pixel_arc.clone();
                            let label = match &pixel_bg {
                                Some(p) => format!("{} {} linked_al", mesh.hash, p.hash),
                                None => format!("{} linked_al", mesh.hash),
                            };
                            put_off(label, move || {
                                let _ = mesh.native_linked_with_atomic_locks(pixel_bg.as_deref());
                            });
                            t.shaders.put_off += 1;
                            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                        }
                    }
                    match mesh.native_linked_with_atomic_locks(pixel) {
                        Ok(al) => linked = al,
                        Err(e) => {
                            t.refused_translation(&name, e);
                            return Pipe::MeshRefused(super::title::MeshRefusal::ConversionFailed);
                        }
                    }
                }
                let more: Vec<&baremetal_shader::emit::HostShader> = linked.passes[1..].iter().map(|p| &**p).collect();
                let made = if proactive_al {
                    let prev_wait = t.compile_wait;
                    if !frame_spent_by_crash() {
                        t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                    }
                    let made = super::shaders::with_atomic_locks_retry(|| {
                        t.render_pipe_passes_with_ps_hash(&linked.passes[0], &more, linked.pixel.as_deref(), g, &mesh_name, ps_hash)
                    });
                    t.compile_wait = prev_wait;
                    made
                } else {
                    t.render_pipe_passes_with_ps_hash(&linked.passes[0], &more, linked.pixel.as_deref(), g, &mesh_name, ps_hash)
                };
                let made = if !proactive_al
                    && matches!(
                        made,
                        Pipe::MeshRefused(super::title::MeshRefusal::ConversionFailed)
                            | Pipe::Refused(why::CONVERSION)
                    )
                    && !super::shaders::options().atomic_locks
                    && t.shaders.has_atomic64_refusal(&mesh_name)
                    && let Ok(al) = mesh.native_linked_with_atomic_locks(pixel)
                {
                    let prev_wait = t.compile_wait;
                    if !frame_spent_by_crash() {
                        t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                    }
                    let more_al: Vec<&baremetal_shader::emit::HostShader> = al.passes[1..].iter().map(|p| &**p).collect();
                    let retried = super::shaders::with_atomic_locks_retry(|| {
                        t.render_pipe_passes_with_ps_hash(&al.passes[0], &more_al, al.pixel.as_deref(), g, &mesh_name, ps_hash)
                    });
                    t.compile_wait = prev_wait;
                    let (resolved, ok) = resolve_atomic64_retry(made, retried);
                    if ok {
                        t.shaders.clear_atomic64_refusal(&mesh_name);
                    }
                    resolved
                } else {
                    made
                };
                if matches!(
                    made,
                    Pipe::MeshRefused(super::title::MeshRefusal::ConversionFailed)
                        | Pipe::Refused(why::CONVERSION)
                ) && baremetal_shader::emit::f16_packed_enabled()
                    && let Ok(fb) = mesh.native_linked_no_f16_packed(pixel)
                {
                    let prev_wait = t.compile_wait;
                    if !frame_spent_by_crash() {
                        t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                    }
                    let more_fb: Vec<&baremetal_shader::emit::HostShader> = fb.passes[1..].iter().map(|p| &**p).collect();
                    let retried = t.render_pipe_passes_with_ps_hash(&fb.passes[0], &more_fb, fb.pixel.as_deref(), g, &mesh_name, ps_hash);
                    t.compile_wait = prev_wait;
                    retried
                } else {
                    made
                }
            }
            (_, Err(e)) => {
                t.refused_translation(&name, e);
                Pipe::MeshRefused(super::title::MeshRefusal::ConversionFailed)
            }
            _ => Pipe::MeshRefused(super::title::MeshRefusal::NoPipeline),
        };
    }
    // A pixel shader drawing into integer targets is translated for them (Metal refuses a float
    // output for an integer attachment).
    let integer = graphics.as_ref().and_then(|g| g.color_formats().ok()).map_or(0, |c| super::shaders::integer_targets(&c));
    let mut hosts = Vec::new();
    let mut needs_atomic_locks = false;
    for (stage, shader) in &stages {
        let rectangle = rect && *stage == "vertex" && graphics.as_ref().is_some_and(|g| !g.is_guessed());
        let spent = !is_bake && frame_left().is_zero();
        let can_defer = !is_bake && offlock_can_defer();
        let mut stage_pre_al = false;
        let made = if rectangle && let Some(pre) = take_pretranslated_rect_atomic_locks(shader) {
            stage_pre_al = true;
            needs_atomic_locks = true;
            pre
        } else if *stage == "pixel" && integer != 0
            && let Some(pre) = take_pretranslated_targets_atomic_locks(shader, integer)
        {
            stage_pre_al = true;
            needs_atomic_locks = true;
            pre.map_err(|e| format!("integer targets {integer:#b}: {e}"))
        } else if *stage == "pixel" && integer != 0 {
            if let Some(pre) = take_pretranslated_targets(shader, integer) {
                pre.map_err(|e| format!("integer targets {integer:#b}: {e}"))
            } else if can_defer && !spent {
                schedule_cold_work(ColdWork::TranslateTargets(shader.clone(), integer));
                return Pipe::Refused(why::PUT_OFF_TRANSLATION);
            } else {
                if spent && !shader.targets_cached(integer) {
                    let s = shader.clone();
                    put_off(format!("{} targets {integer}", s.hash), move || drop(s.translate_targets(integer)));
                    // Counted as put off, so `pipe` does not keep the refusal.
                    t.shaders.put_off += 1;
                    return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                }
                shader.translate_targets(integer).map_err(|e| format!("integer targets {integer:#b}: {e}"))
            }
        } else {
            if rectangle {
                if !shader.rect_ready() {
                    if can_defer && !spent {
                        schedule_cold_work(ColdWork::TranslateRect(shader.clone()));
                        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                    }
                    if spent {
                        let shader = shader.clone();
                        put_off(format!("{} rect", shader.hash), move || { let _ = shader.native_rect(); });
                        t.shaders.put_off += 1;
                        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                    }
                }
            } else if can_defer && !spent && !shader.native_in_memory() {
                schedule_cold_work(ColdWork::Translate(vec![shader.clone()]));
                return Pipe::Refused(why::PUT_OFF_TRANSLATION);
            }
            (if rectangle { shader.native_rect() } else { shader.native() }).map(Arc::clone).map_err(str::to_owned)
        };
        let made = match made {
            Ok(h) if !stage_pre_al && graphics.is_some() && super::shaders::needs_atomic_locks_for_msc(&h) => {
                needs_atomic_locks = true;
                if rectangle {
                    if can_defer && !spent {
                        schedule_cold_work(ColdWork::TranslateRectAtomicLocks(shader.clone()));
                        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                    }
                    if spent && !shader.rect_atomic_locks_cached() {
                        let s = shader.clone();
                        put_off(format!("{} rect_al", s.hash), move || drop(s.translate_rect_with_atomic_locks()));
                        t.shaders.put_off += 1;
                        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                    }
                    shader.translate_rect_with_atomic_locks()
                } else if *stage == "pixel" && integer != 0 {
                    if can_defer && !spent {
                        schedule_cold_work(ColdWork::TranslateTargetsAtomicLocks(shader.clone(), integer));
                        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                    }
                    if spent && !shader.targets_atomic_locks_cached(integer) {
                        let s = shader.clone();
                        put_off(format!("{} targets_al {integer}", s.hash), move || drop(s.translate_targets_with_atomic_locks(integer)));
                        t.shaders.put_off += 1;
                        return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                    }
                    shader.translate_targets_with_atomic_locks(integer).map_err(|e| format!("integer targets {integer:#b}: {e}"))
                } else {
                    if !shader.atomic_locks_ready() {
                        if can_defer && !spent {
                            schedule_cold_work(ColdWork::TranslateAtomicLocks(shader.clone()));
                            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                        }
                        if spent && !shader.atomic_locks_cached() {
                            let s = shader.clone();
                            put_off(format!("{} al", s.hash), move || drop(s.native_with_atomic_locks()));
                            t.shaders.put_off += 1;
                            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
                        }
                    }
                    shader.native_with_atomic_locks()
                }
            }
            made => made,
        };
        match made {
            Ok(h) => hosts.push((*stage, h)),
            Err(e) => {
                t.refused_translation(&name, e.to_string());
                return Pipe::Refused(why::TRANSLATION);
            }
        }
    }
    let find = |stage: &str| hosts.iter().find(|h| h.0 == stage).map(|h| &*h.1);
    match graphics {
        None => match find("compute") {
            Some(cs) => {
                let made = t.compute_pipe(cs, &name);
                let made = if matches!(made, Pipe::Refused(why::CONVERSION))
                    && !super::shaders::options().atomic_locks
                    && t.shaders.has_atomic64_refusal(&name)
                    && let Some((_, src)) = stages.iter().find(|s| s.0 == "compute")
                    && let Ok(cs_al) = src.native_with_atomic_locks()
                {
                    let prev_wait = t.compile_wait;
                    if !frame_spent_by_crash() {
                        t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                    }
                    let retried = super::shaders::with_atomic_locks_retry(|| t.compute_pipe(&cs_al, &name));
                    t.compile_wait = prev_wait;
                    let (resolved, ok) = resolve_atomic64_retry(made, retried);
                    if ok {
                        t.shaders.clear_atomic64_refusal(&name);
                        tracing::info!(shader = %name, "converter-aware atomic64 fallback compiled");
                    }
                    resolved
                } else {
                    made
                };
                if matches!(made, Pipe::Refused(why::CONVERSION))
                    && baremetal_shader::emit::f16_packed_enabled()
                    && let Some((_, src)) = stages.iter().find(|s| s.0 == "compute")
                    && let Ok(cs_fb) = src.native_no_f16_packed()
                {
                    let prev_wait = t.compile_wait;
                    if !frame_spent_by_crash() {
                        t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                    }
                    let retried = t.compute_pipe(&cs_fb, &name);
                    t.compile_wait = prev_wait;
                    retried
                } else {
                    made
                }
            }
            None => Pipe::Refused(why::NO_COMPUTE),
        },
        Some(g) if g.is_guessed() => match hosts.iter().find(|h| h.0 == "vertex") {
            Some((_, vs)) => Pipe::Guess(Rc::new(Guessed {
                vs_source: stages.iter().find(|s| s.0 == "vertex").expect("a vertex stage").1.clone(),
                vs: vs.clone(),
                ps: hosts.iter().find(|h| h.0 == "pixel").map(|h| h.1.clone()),
                name,
                state: g.clone(),
                made: Default::default(),
            })),
            None => Pipe::Refused(why::NO_VERTEX),
        },
        Some(g) => match find("vertex") {
            Some(vs) => {
                let made = if needs_atomic_locks {
                    let prev_wait = t.compile_wait;
                    if !frame_spent_by_crash() {
                        t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                    }
                    let made = super::shaders::with_atomic_locks_retry(|| {
                        t.render_pipe(vs, find("pixel"), &g, &name)
                    });
                    t.compile_wait = prev_wait;
                    made
                } else {
                    t.render_pipe(vs, find("pixel"), &g, &name)
                };
                let made = if !needs_atomic_locks
                    && matches!(made, Pipe::Refused(why::CONVERSION))
                    && !super::shaders::options().atomic_locks
                    && t.shaders.has_atomic64_refusal(&name)
                {
                    let ps_al = stages.iter().find(|s| s.0 == "pixel").and_then(|(_, s)| {
                        if integer != 0 {
                            s.translate_targets_with_atomic_locks(integer).ok()
                        } else {
                            s.native_with_atomic_locks().ok()
                        }
                    });
                    let vs_al = stages.iter().find(|s| s.0 == "vertex").and_then(|(_, s)| {
                        if rect {
                            s.translate_rect_with_atomic_locks().ok()
                        } else {
                            s.native_with_atomic_locks().ok()
                        }
                    });
                    if ps_al.is_some() || vs_al.is_some() {
                        let prev_wait = t.compile_wait;
                        if !frame_spent_by_crash() {
                            t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                        }
                        let retried = super::shaders::with_atomic_locks_retry(|| {
                            t.render_pipe(
                                vs_al.as_deref().unwrap_or(vs),
                                ps_al.as_deref().or_else(|| find("pixel")),
                                &g,
                                &name,
                            )
                        });
                        t.compile_wait = prev_wait;
                        let (resolved, ok) = resolve_atomic64_retry(made, retried);
                        if ok {
                            t.shaders.clear_atomic64_refusal(&name);
                            tracing::info!(shader = %name, "converter-aware atomic64 fallback compiled");
                        }
                        resolved
                    } else {
                        made
                    }
                } else {
                    made
                };
                if matches!(made, Pipe::Refused(why::CONVERSION))
                    && baremetal_shader::emit::f16_packed_enabled()
                {
                    let vs_fb = stages
                        .iter()
                        .find(|s| s.0 == "vertex")
                        .and_then(|(_, s)| s.native_no_f16_packed().ok());
                    let ps_fb = stages.iter().find(|s| s.0 == "pixel").and_then(|(_, s)| {
                        if integer != 0 {
                            s.translate_targets_no_f16_packed(integer).ok()
                        } else {
                            s.native_no_f16_packed().ok()
                        }
                    });
                    if vs_fb.is_some() || ps_fb.is_some() {
                        let prev_wait = t.compile_wait;
                        if !frame_spent_by_crash() {
                            t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
                        }
                        let retried = t.render_pipe(
                            vs_fb.as_deref().unwrap_or(vs),
                            ps_fb.as_deref().or_else(|| find("pixel")),
                            &g,
                            &name,
                        );
                        t.compile_wait = prev_wait;
                        retried
                    } else {
                        made
                    }
                } else {
                    made
                }
            }
            None => {
                t.refused_translation(&name, "a graphics pipeline without a vertex shader".into());
                Pipe::Refused(why::NO_VERTEX)
            }
        },
    }
}

/// The shader path's counters: pipelines made and cached, refusals by reason.
pub fn shader_stats() -> Option<super::shaders::ShaderStats> {
    with_title(|t| t.shaders.clone())
}

/// Outcome and cache hit/miss deltas of [`prepare_compute`] (#19).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreparedCompute {
    pub made: usize,
    pub failed: usize,
    pub unsupported: usize,
    pub failed_names: Vec<String>,
    pub conversions_hit: u64,
    pub conversions_miss: u64,
    pub archive_hit: u64,
    pub archive_miss: u64,
}

/// Makes the compute pipelines of `shaders` (the name a dispatch gives one, its translation) before
/// the title runs, into the library its dispatches look in, so its first frames compile none of
/// them (`baremetal`'s prewarm before the title). The compiles run side by side on the
/// `pipeline-compile` threads; the title lock is taken a round at a time. `done` counts the ones
/// finished. Returns how many were made, how many failed (the title's own use refuses those), and
/// how many Metal conversion and pipeline-archive lookups hit or missed during this pass.
pub fn prepare_compute(
    shaders: Vec<(String, baremetal_shader::emit::HostShader)>,
    done: &std::sync::atomic::AtomicUsize,
) -> PreparedCompute {
    // A queued Metal compile owns a copy of its DXIL (#8). Bound the queue and release each
    // batch's original translations as soon as its pipelines are ready.
    const BATCH_SIZE: usize = 64;
    let (conv_h0, conv_m0) = baremetal_metal::disk::counts();
    let (arch_h0, arch_m0) = baremetal_metal::archive_counts();
    let (mut made, mut unsupported, mut completed) = (0, 0, 0);
    let mut failed_names = Vec::new();
    let mut shaders = shaders.into_iter();
    'batches: loop {
        let batch: Vec<_> = shaders.by_ref().take(BATCH_SIZE).collect();
        if batch.is_empty() {
            break;
        }
        let mut left: Vec<_> = batch.iter().collect();
        while !left.is_empty() {
            let Some((still, m, f, u)) = with_title(|t| t.prepare_compute_round_detailed(std::mem::take(&mut left))) else { break 'batches };
            left = still;
            made += m;
            unsupported += u;
            failed_names.extend(f);
            done.store(completed + batch.len() - left.len(), Ordering::Relaxed);
            if !left.is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        completed += batch.len();
    }
    let (conv_h1, conv_m1) = baremetal_metal::disk::counts();
    let (arch_h1, arch_m1) = baremetal_metal::archive_counts();
    PreparedCompute {
        made,
        failed: failed_names.len(),
        unsupported,
        failed_names,
        conversions_hit: conv_h1.saturating_sub(conv_h0),
        conversions_miss: conv_m1.saturating_sub(conv_m0),
        archive_hit: arch_h1.saturating_sub(arch_h0),
        archive_miss: arch_m1.saturating_sub(arch_m0),
    }
}

/// Makes title pipeline `key` the compute pipeline of a pre-translated DXIL container with the
/// given group size (what a translated shader's pipeline is made of); for diagnostics and tests.
pub fn install_compute_pipeline(key: usize, dxil: &[u8], threads: [usize; 3]) -> Result<(), String> {
    with_title(|t| {
        let pso = t.host.compute_pipeline(dxil, threads)?;
        let made = Pipe::Compute(pso);
        super::list_local::forget_pipeline(key);
        super::list_local::publish_direct_pipe(t, key, &made);
        t.pipelines.insert(key, made);
        Ok(())
    })
    .unwrap_or_else(|| Err("no native host GPU".into()))
}

/// Requested dispatches suppressed by the builder policy; indirect counts are the maximum
/// records requested, since the count buffer belongs to the GPU and is never read on the CPU.
static BVH_BUILDER_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Soft software-RTGI ray-march hashes; override with BAREMETAL_RTGI_SOFT_HASHES.
const RTGI_SOFT_DEFAULT_HASHES: &[&str] = &[
    "b5aeed17cd88c433",
    "894806380e7f04bd",
    "5fd877ee998f6c60",
    "3048643ae4211a69",
    "2a08ee16bcd5e3a8",
];
const RTGI_SOFT_WARMUP_FRAMES: u64 = 64;

static RTGI_SOFT_SKIPPED: AtomicU64 = AtomicU64::new(0);
static RTGI_SOFT_FRAME: AtomicU64 = AtomicU64::new(0);
static RTGI_SOFT_LAST_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);

static RTGI_HW_SKIPPED: AtomicU64 = AtomicU64::new(0);
static RTGI_HW_FRAME: AtomicU64 = AtomicU64::new(0);
static RTGI_HW_LAST_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Default builder-active frames at full rate before cadence can skip (`BAREMETAL_BVH_REFIT_WARMUP`).
pub(crate) const BVH_REFIT_DEFAULT_WARMUP: u64 = 160;
/// Full-rate burst when a brand-new `is_builder` pipeline is first seen.
pub(crate) const BVH_REFIT_NEW_PIPE_BURST: u64 = 8;

static BVH_REFIT_FRAME: AtomicU64 = AtomicU64::new(0);
static BVH_REFIT_LAST_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);
static BVH_REFIT_DECIDED_PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);
static BVH_REFIT_SKIP_FRAME: AtomicBool = AtomicBool::new(false);
static BVH_REFIT_BURST_LEFT: AtomicU64 = AtomicU64::new(0);

/// `BAREMETAL_RTGI_SOFT_HALF_RATE`: 0/unset off; 2 (and "1") every 2nd soft world frame; 3 every 3rd.
#[inline]
fn rtgi_soft_half_rate() -> u32 {
    static RATE: OnceLock<u32> = OnceLock::new();
    *RATE.get_or_init(|| {
        parse_rtgi_soft_half_rate(std::env::var("BAREMETAL_RTGI_SOFT_HALF_RATE").ok().as_deref())
    })
}

/// Parse `BAREMETAL_RTGI_SOFT_HALF_RATE` (`0`/`unset` → off; `"1"` aliases `"2"`).
#[inline]
pub(crate) fn parse_rtgi_soft_half_rate(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        None | Some("") | Some("0") => 0,
        Some("1") | Some("2") => 2,
        Some("3") => 3,
        Some(other) => other.parse::<u32>().ok().filter(|&n| n >= 2).unwrap_or(0),
    }
}

/// `BAREMETAL_BVH_REFIT_CADENCE`: 0/1/unset off; N≥2 → run all builder dispatches every Nth
/// builder-active world frame (atomic all-or-nothing per present).
#[inline]
pub(crate) fn parse_bvh_refit_cadence(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        None | Some("") | Some("0") | Some("1") => 0,
        Some(other) => other.parse::<u32>().ok().filter(|&n| n >= 2).unwrap_or(0),
    }
}

/// `BAREMETAL_BVH_REFIT_WARMUP`: builder-active frames at full rate; unset/empty → 160.
#[inline]
pub(crate) fn parse_bvh_refit_warmup(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        None | Some("") => BVH_REFIT_DEFAULT_WARMUP,
        Some(other) => other.parse::<u64>().unwrap_or(BVH_REFIT_DEFAULT_WARMUP),
    }
}

/// Parse `BAREMETAL_RTGI_SOFT_HASHES` (comma-separated 16-hex); unset/empty → the five defaults.
pub(crate) fn parse_rtgi_soft_hashes(value: Option<&str>) -> Vec<String> {
    let raw = value.map(str::trim).unwrap_or("");
    if raw.is_empty() {
        return RTGI_SOFT_DEFAULT_HASHES.iter().map(|s| (*s).to_owned()).collect();
    }
    raw.split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(hash, "BAREMETAL_RTGI_SOFT_HASHES expects 16-digit shader hashes");
                None
            }
        })
        .collect()
}

fn rtgi_soft_hashes() -> &'static std::collections::HashSet<String> {
    static HASHES: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        parse_rtgi_soft_hashes(std::env::var("BAREMETAL_RTGI_SOFT_HASHES").ok().as_deref())
            .into_iter()
            .collect()
    })
}

/// Pure soft half-rate predicate (`rate` from [`parse_rtgi_soft_half_rate`]).
#[inline]
pub(crate) fn should_skip_rtgi_soft_with(rate: u32, soft_frame: u64, is_soft_rtgi: bool) -> bool {
    if rate == 0 || !is_soft_rtgi {
        return false;
    }
    if soft_frame < RTGI_SOFT_WARMUP_FRAMES {
        return false;
    }
    soft_frame % u64::from(rate) != 0
}

/// Pure BVH builder refit-cadence predicate. After `warmup`, run when
/// `(builder_frame - warmup) % cadence == 0`; a non-zero `burst_remaining` forces full rate
/// (new `is_builder` pipeline window). Cadence below 2 never skips.
#[inline]
pub(crate) fn should_skip_bvh_refit_with(
    cadence: u32,
    builder_frame: u64,
    warmup: u64,
    burst_remaining: u64,
) -> bool {
    if cadence < 2 {
        return false;
    }
    if builder_frame < warmup {
        return false;
    }
    if burst_remaining > 0 {
        return false;
    }
    (builder_frame - warmup) % u64::from(cadence) != 0
}

/// Re-arm length when a brand-new builder pipeline appears (`>=` [`BVH_REFIT_NEW_PIPE_BURST`]).
#[inline]
pub(crate) fn bvh_refit_burst_on_new_pipeline(_prev: u64) -> u64 {
    BVH_REFIT_NEW_PIPE_BURST
}

fn note_rtgi_soft_world_frame(present: u64) -> u64 {
    let last = RTGI_SOFT_LAST_PRESENT.load(Ordering::Relaxed);
    if last == present {
        return RTGI_SOFT_FRAME.load(Ordering::Relaxed);
    }
    match RTGI_SOFT_LAST_PRESENT.compare_exchange(last, present, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            if last == u64::MAX {
                RTGI_SOFT_FRAME.store(0, Ordering::Relaxed);
                0
            } else {
                RTGI_SOFT_FRAME.fetch_add(1, Ordering::Relaxed) + 1
            }
        }
        Err(_) => RTGI_SOFT_FRAME.load(Ordering::Relaxed),
    }
}

fn note_bvh_refit_world_frame(present: u64) -> u64 {
    let last = BVH_REFIT_LAST_PRESENT.load(Ordering::Relaxed);
    if last == present {
        return BVH_REFIT_FRAME.load(Ordering::Relaxed);
    }
    match BVH_REFIT_LAST_PRESENT.compare_exchange(last, present, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            if last == u64::MAX {
                BVH_REFIT_FRAME.store(0, Ordering::Relaxed);
                0
            } else {
                BVH_REFIT_FRAME.fetch_add(1, Ordering::Relaxed) + 1
            }
        }
        Err(_) => BVH_REFIT_FRAME.load(Ordering::Relaxed),
    }
}

fn pipeline_is_rtgi_soft(pipeline: usize) -> bool {
    static CACHE: OnceLock<Mutex<baremetal_core::fast_hash::FxHashMap<usize, bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(baremetal_core::fast_hash::FxHashMap::default()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&hit) = guard.get(&pipeline) {
            return hit;
        }
    }
    let Some((stages, _)) = crate::pipeline::native_stages(pipeline as This) else {
        return false;
    };
    let hashes = rtgi_soft_hashes();
    let hit = stages.iter().any(|(_, sh)| hashes.contains(&sh.hash));
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(pipeline, hit);
    hit
}

/// Opt-in soft RTGI half-rate; off = one OnceLock load.
pub(super) fn skip_rtgi_soft_dispatches(pipeline: usize, count: u32) -> bool {
    let rate = rtgi_soft_half_rate();
    if rate == 0 {
        return false;
    }
    if !pipeline_is_rtgi_soft(pipeline) {
        return false;
    }
    let soft_frame = note_rtgi_soft_world_frame(PRESENTS.load(Ordering::Relaxed));
    if !should_skip_rtgi_soft_with(rate, soft_frame, true) {
        return false;
    }
    let prev = RTGI_SOFT_SKIPPED.fetch_add(u64::from(count), Ordering::Relaxed);
    let total = prev + u64::from(count);
    if prev == 0 || total / 1024 > prev / 1024 {
        tracing::info!(
            skipped = total,
            rate,
            soft_frame,
            "soft software-RTGI half-rate skipped dispatches"
        );
    }
    true
}

fn note_rtgi_hw_world_frame(present: u64) -> u64 {
    let last = RTGI_HW_LAST_PRESENT.load(Ordering::Relaxed);
    if last == present {
        return RTGI_HW_FRAME.load(Ordering::Relaxed);
    }
    match RTGI_HW_LAST_PRESENT.compare_exchange(last, present, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            if last == u64::MAX {
                RTGI_HW_FRAME.store(0, Ordering::Relaxed);
                0
            } else {
                RTGI_HW_FRAME.fetch_add(1, Ordering::Relaxed) + 1
            }
        }
        Err(_) => RTGI_HW_FRAME.load(Ordering::Relaxed),
    }
}

/// VRT1 translated compute with `uses_hw_rt` (builders/safe-mode shadows never qualify).
fn pipeline_is_rtgi_hw_diffuse(pipeline: usize) -> bool {
    if !super::hw_rt::vrt1_mode() {
        return false;
    }
    static CACHE: OnceLock<Mutex<baremetal_core::fast_hash::FxHashMap<usize, bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(baremetal_core::fast_hash::FxHashMap::default()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&hit) = guard.get(&pipeline) {
            return hit;
        }
    }
    let Some((stages, _)) = crate::pipeline::native_stages(pipeline as This) else {
        return false;
    };
    let hit = stages.iter().any(|(_, sh)| {
        sh.native_in_memory() && matches!(sh.native(), Ok(h) if h.uses_hw_rt)
    });
    // Cache once every stage is translated so cold pipelines can still flip to diffuse later.
    if stages.iter().all(|(_, sh)| sh.native_in_memory()) {
        cache.lock().unwrap_or_else(|e| e.into_inner()).insert(pipeline, hit);
    }
    hit
}

/// Opt-in VRT1 diffuse GI half-rate (`BAREMETAL_RTGI_HALF_RATE` / [`super::hw_rt::should_skip_rtgi_frame`]).
pub(super) fn skip_rtgi_hw_dispatches(pipeline: usize, count: u32) -> bool {
    if super::hw_rt::rtgi_half_rate() == 0 {
        return false;
    }
    if crate::pipeline::is_builder(pipeline as This) {
        return false;
    }
    if !pipeline_is_rtgi_hw_diffuse(pipeline) {
        return false;
    }
    let frame = note_rtgi_hw_world_frame(PRESENTS.load(Ordering::Relaxed));
    if !super::hw_rt::should_skip_rtgi_frame(frame, true) {
        return false;
    }
    let prev = RTGI_HW_SKIPPED.fetch_add(u64::from(count), Ordering::Relaxed);
    let total = prev + u64::from(count);
    if prev == 0 || total / 1024 > prev / 1024 {
        tracing::info!(
            skipped = total,
            rate = super::hw_rt::rtgi_half_rate(),
            frame,
            "VRT1 RTGI half-rate skipped diffuse GI dispatches"
        );
    }
    true
}

#[inline]
fn bvh_refit_cadence() -> u32 {
    static CADENCE: OnceLock<u32> = OnceLock::new();
    *CADENCE.get_or_init(|| {
        parse_bvh_refit_cadence(std::env::var("BAREMETAL_BVH_REFIT_CADENCE").ok().as_deref())
    })
}

#[inline]
fn bvh_refit_warmup() -> u64 {
    static WARMUP: OnceLock<u64> = OnceLock::new();
    *WARMUP.get_or_init(|| {
        parse_bvh_refit_warmup(std::env::var("BAREMETAL_BVH_REFIT_WARMUP").ok().as_deref())
    })
}

/// Remember `pipeline` as seen; on first sight re-arm the new-pipe full-rate burst.
fn note_bvh_refit_builder_pipeline(pipeline: usize) {
    static SEEN: OnceLock<Mutex<baremetal_core::fast_hash::FxHashSet<usize>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(baremetal_core::fast_hash::FxHashSet::default()));
    let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
    if guard.insert(pipeline) {
        let burst = bvh_refit_burst_on_new_pipeline(BVH_REFIT_BURST_LEFT.load(Ordering::Relaxed));
        BVH_REFIT_BURST_LEFT.store(burst, Ordering::Relaxed);
    }
}

/// Latch the all-or-nothing run/skip bit for this present (opt-in path only).
fn latch_bvh_refit_frame(present: u64, cadence: u32) {
    if BVH_REFIT_DECIDED_PRESENT.load(Ordering::Relaxed) == present {
        return;
    }
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if BVH_REFIT_DECIDED_PRESENT.load(Ordering::Relaxed) == present {
        return;
    }
    let frame = note_bvh_refit_world_frame(present);
    let warmup = bvh_refit_warmup();
    let burst = BVH_REFIT_BURST_LEFT.load(Ordering::Relaxed);
    let skip = should_skip_bvh_refit_with(cadence, frame, warmup, burst);
    BVH_REFIT_SKIP_FRAME.store(skip, Ordering::Relaxed);
    if burst > 0 {
        BVH_REFIT_BURST_LEFT.store(burst - 1, Ordering::Relaxed);
    }
    BVH_REFIT_DECIDED_PRESENT.store(present, Ordering::Relaxed);
}

/// Opt-in BVH builder refit cadence; off = one OnceLock load. Decision is latched once per
/// present so every `is_builder` dispatch in a frame runs or skips together.
fn skip_bvh_refit_dispatches(pipeline: usize, count: u32) -> bool {
    let cadence = bvh_refit_cadence();
    if cadence == 0 {
        return false;
    }
    note_bvh_refit_builder_pipeline(pipeline);
    let present = PRESENTS.load(Ordering::Relaxed);
    latch_bvh_refit_frame(present, cadence);
    if !BVH_REFIT_SKIP_FRAME.load(Ordering::Relaxed) {
        return false;
    }
    BVH_BUILDER_SKIPPED.fetch_add(u64::from(count), Ordering::Relaxed);
    true
}

/// Whether a dispatch of `pipeline` is dropped as the builder's: the builder is off
/// (`BAREMETAL_BVH_BUILDER`), or held back since one of its pipelines was not made ([`builder_made`]);
/// or by opt-in BVH refit cadence ([`skip_bvh_refit_dispatches`]); or by opt-in VRT1 RTGI
/// half-rate ([`skip_rtgi_hw_dispatches`]); or by opt-in soft software-RTGI half-rate
/// ([`skip_rtgi_soft_dispatches`]).
pub(super) fn skip_builder_dispatches(pipeline: usize, count: u32) -> bool {
    if crate::pipeline::is_builder(pipeline as This) {
        if !super::shaders::builder_runs() || builder_held() {
            BVH_BUILDER_SKIPPED.fetch_add(u64::from(count), Ordering::Relaxed);
            return true;
        }
        if skip_bvh_refit_dispatches(pipeline, count) {
            return true;
        }
        return false;
    }
    if skip_rtgi_hw_dispatches(pipeline, count) {
        return true;
    }
    skip_rtgi_soft_dispatches(pipeline, count)
}

/// How long one of the builder's pipelines may take to translate and compile: it is not put off.
const BUILDER_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Set once a pipeline of the builder was not made: none of its dispatches run from then on.
static BUILDER_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn builder_held() -> bool {
    BUILDER_HELD.load(Ordering::Relaxed)
}

/// The ray-tracing structure builder (the title's 52 compute programs that build and refit the
/// structures its probe and shadow rays walk, `crate::pipeline::is_builder`) runs whole or not at
/// all. Its stages run one after another on what the previous ones wrote, many of them only while
/// a level streams in, and what they build then is not built again. Put off past the frame's
/// budget for new pipelines like any other pipeline, its dispatches were dropped during the world
/// load (some 7,700 of them across 28 of its programs in one run), so the structures stayed half
/// built for the whole run. So its pipelines are made at their first dispatch however long that
/// takes ([`BUILDER_WAIT`], for group and for thread counts); and once one of them is not made
/// (refused, or still compiling after the wait: `put_off`), every dispatch of the builder is
/// dropped from then on, so that no stage runs on what a missing one never wrote (the structures
/// keep what they held). Returns what to use for pipeline `key`: `made`, or `Refused` if put off.
fn builder_made(key: usize, made: Pipe<Metal>, put_off: bool, how: &str) -> Pipe<Metal> {
    static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !put_off && matches!(made, Pipe::Compute(_)) {
        let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(made = n, how, "BVH builder pipelines made at their first dispatch (never put off)");
        }
        return made;
    }
    if !BUILDER_HELD.swap(true, Ordering::Relaxed) {
        tracing::warn!(pipeline = format_args!("{key:#x}"), hashes = ?stage_hashes(key), how, put_off, "a BVH builder pipeline was not made: every dispatch of the builder is dropped from now on");
    }
    Pipe::Refused(why::BUILDER_HELD)
}

/// [`pipe`] (group counts) or [`thread_pipe`] (thread counts) of compute pipeline `key`, for tests.
#[cfg(test)]
pub(crate) fn test_compute_pipe(t: &mut MetalTitle, key: This, threads: bool) -> Pipe<Metal> {
    if threads { thread_pipe(t, key as usize) } else { pipe(t, key as usize, &TargetFormats::default(), false, false) }
}

/// Whether dispatches of the builder are held back ([`builder_made`]); `undo` lets them run again
/// (tests).
#[cfg(test)]
pub(crate) fn test_builder_held(undo: bool) -> bool {
    if undo { BUILDER_HELD.swap(false, Ordering::Relaxed) } else { builder_held() }
}

/// The current frame's budget for new pipelines whole again (tests, under the title's lock).
#[cfg(test)]
pub(crate) fn test_whole_frame_budget() {
    *BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = crate::prewarm::FrameBudget::new();
}


/// Debugging, `BAREMETAL_DEBUG_FILL_INPUT=<shader hash>:<root slot>.<entry>:<byte>`: each time a
/// compute shader with that hash is dispatched, level 0 of the texture its table at that root
/// slot shows at that entry is filled with the byte, from the CPU, at once (not ordered with
/// the GPU's work: for a texture nothing else writes). Stands in for a pass the host does not
/// run yet: `5741294cf872ffb9:0.95:255` gives the tiled lighting a sun shadow mask of "lit
/// everywhere" where the tiled cascade shadow shaders that write it are refused.
fn debug_fill_input(t: &mut MetalTitle, l: &MetalList) {
    static SPEC: OnceLock<Option<(String, usize, usize, u8)>> = OnceLock::new();
    let Some((hash, slot, entry, byte)) = SPEC.get_or_init(|| {
        let v = std::env::var("BAREMETAL_DEBUG_FILL_INPUT").ok()?;
        let mut parts = v.split(':');
        let (hash, at, byte) = (parts.next()?, parts.next()?, parts.next()?);
        let (slot, entry) = at.split_once('.')?;
        Some((hash.to_owned(), slot.parse().ok()?, entry.parse().ok()?, byte.parse().ok()?))
    }) else {
        return;
    };
    if !stage_hashes(l.pipeline).iter().any(|s| s.ends_with(hash.as_str())) {
        return;
    }
    let Some(key) = t.host.table_texture(l.list.compute_args(), *slot, *entry) else { return };
    if !crate::resource::is_resource(key as This) {
        return;
    }
    let Some(info) = crate::resource::texture_info(key as This) else { return };
    let (Some((bytes, 1)), Some(tex)) = (crate::resource::element(info.format), t.texture_of(key)) else { return };
    let (w, h) = (info.width as usize, info.height as usize);
    let row = w * bytes as usize;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::warn!(shader = hash, slot, entry, byte, format = info.format, w, h, "BAREMETAL_DEBUG_FILL_INPUT: a compute shader's input texture is filled before each of its dispatches"));
    baremetal_backend::resources::ResourceBackend::upload_texture(&t.host.backend, &tex, 0, 0, &vec![*byte; row * h], row, row * h);
}

#[cfg(test)]
pub(crate) fn install_test_render_pipeline(
    key: usize,
    pso: Rc<<Metal as baremetal_backend::resources::GraphicsBackend>::RenderPipeline>,
) {
    with_title(|t| {
        let made = Pipe::Render(pso, None);
        super::list_local::forget_pipeline(key);
        super::list_local::publish_direct_pipe(t, key, &made);
        t.pipelines.insert(key, made);
    });
}

#[derive(Clone, Copy)]
enum ComputeDispatch {
    Groups,
    Threads,
}

impl ComputeDispatch {
    fn shader_ready(self, shader: &crate::pipeline::Shader) -> bool {
        match self {
            Self::Groups => shader.native_ready(),
            Self::Threads => shader.threads_ready(),
        }
    }

    fn translate(self, shader: &crate::pipeline::Shader) {
        let start = std::time::Instant::now();
        match self {
            Self::Groups => { let _ = shader.native(); }
            Self::Threads => { let _ = shader.native_threads_shader(); }
        }
        let ms = start.elapsed().as_millis();
        if ms >= 1000 {
            tracing::info!(shader = %shader.hash, ms, "compute shader prepared outside the title lock");
        }
    }
}

/// `BAREMETAL_COMPUTE_DEFER_COLD`: off / `1` = all non-builder / `<kb>` = size floor (KiB, >= 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComputeDeferCold {
    Off,
    All,
    MinKiB(usize),
}

fn parse_compute_defer_cold(raw: Option<&str>) -> ComputeDeferCold {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("0") => ComputeDeferCold::Off,
        Some("1") => ComputeDeferCold::All,
        Some(s) => match s.parse::<usize>() {
            Ok(kb) if kb >= 2 => ComputeDeferCold::MinKiB(kb),
            _ => ComputeDeferCold::Off,
        },
    }
}

fn compute_defer_cold() -> ComputeDeferCold {
    #[cfg(test)]
    if let Some(mode) = TEST_COMPUTE_DEFER_COLD.with(|c| c.get()) {
        return mode;
    }
    static MODE: OnceLock<ComputeDeferCold> = OnceLock::new();
    *MODE.get_or_init(|| parse_compute_defer_cold(std::env::var("BAREMETAL_COMPUTE_DEFER_COLD").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    static TEST_COMPUTE_DEFER_COLD: std::cell::Cell<Option<ComputeDeferCold>> = const { std::cell::Cell::new(None) };
}

/// Test-only override for [`compute_defer_cold`] (OnceLock is process-latched).
#[cfg(test)]
fn force_compute_defer_cold(mode: Option<ComputeDeferCold>) {
    TEST_COMPUTE_DEFER_COLD.with(|c| c.set(mode));
}

/// Never for builders; else when defer-cold is on and `presents >= 1`.
fn should_defer_cold_compute(is_builder: bool, size: usize, presents: u64) -> bool {
    if is_builder || presents == 0 {
        return false;
    }
    match compute_defer_cold() {
        ComputeDeferCold::Off => false,
        ComputeDeferCold::All => true,
        ComputeDeferCold::MinKiB(kb) => size >= kb.saturating_mul(1024),
    }
}

/// Background translate via `put_off` (deduplicated per hash; works even with `NO_SHADER_PREWARM=1`).
fn put_off_cold_compute(kind: ComputeDispatch, shader: &Arc<crate::pipeline::Shader>) {
    match kind {
        ComputeDispatch::Groups => {
            let shader = Arc::clone(shader);
            put_off(format!("{} cs", shader.hash), move || {
                let _ = shader.native();
            });
        }
        ComputeDispatch::Threads => {
            let shader = Arc::clone(shader);
            put_off(format!("{} threads", shader.hash), move || {
                let _ = shader.native_threads_shader();
            });
        }
    }
}

/// Prepares a cold compute shader with neither lock held, then checks the list again before
/// recording. Both ordinary and indirect dispatches use this path so neither can wait on the
/// other's in-flight translation under TITLE. Pipeline creation and recording still hold TITLE.
fn with_compute_dispatch(
    this: This,
    count: u32,
    how: How,
    kind: ComputeDispatch,
    translate: impl Fn(ComputeDispatch, &crate::pipeline::Shader),
    record: impl FnOnce(&mut MetalTitle, &mut MetalList, Pipe<Metal>, Option<std::time::Instant>),
) {
    let mut record = Some(record);
    let rounds = std::cell::Cell::new(0);
    while let Some(Some(cold)) = with_list(this, |t, l| {
        if skip_builder_dispatches(l.pipeline, count) {
            if count != 0 {
                flow_snap_compute_missed(l, "dropped (builder policy)");
            }
            return None;
        }
        if has_skipped_pipelines() && skipped_dispatch(t, l, how) {
            return None;
        }
        let lookup_started = (how == How::Indirect && lock_traced()).then(std::time::Instant::now);
        let cached = match kind {
            ComputeDispatch::Groups => t.pipelines.get(&l.pipeline),
            ComputeDispatch::Threads => t.thread_pipes.get(&l.pipeline),
        };
        let pso = if let Some(pso) = cached {
            pso.clone()
        } else if let Some(shader) = crate::pipeline::compute_shader(l.pipeline as This)
            .filter(|shader| shader.stage == "compute" && !kind.shader_ready(shader))
        {
            // BVH builder stages and 2D skin/outfit/decal bake compute compressors
            // (`BAREMETAL_PIPELINE_WAIT_BAKE=1`, <= 48 KiB) always translate synchronously so
            // NPC faces/outfits can never bake pitch black.
            let builder = crate::pipeline::is_builder(l.pipeline as This);
            let bake_compute = is_bake_pipeline(&TargetFormats::default(), Some(l.pipeline));
            if builder || bake_compute {
                return Some(ComputeCold::Translate(shader));
            }
            // Opt-in cold defer, or the usual past-budget put-off: never block the render thread
            // on a large office/cutscene compute translation while WASAPI keeps playing.
            if should_defer_cold_compute(false, shader.size, presents()) || frame_left().is_zero() {
                note_pso_manifest_compute(l.pipeline, matches!(kind, ComputeDispatch::Threads));
                put_off_cold_compute(kind, &shader);
                Pipe::Refused(why::PUT_OFF_TRANSLATION)
            } else {
                return Some(ComputeCold::Translate(shader));
            }
        } else {
            let look = |t: &mut MetalTitle| match kind {
                ComputeDispatch::Groups => pipe(t, l.pipeline, &TargetFormats::default(), false, false),
                ComputeDispatch::Threads => thread_pipe(t, l.pipeline),
            };
            // `BAREMETAL_COMPUTE_COMPILE_OFFLOCK=1`: a cold pipeline's Metal compile is waited for
            // with both locks released, then the dispatch is recorded again (last round inline).
            if baremetal_metal::metal::compute_offlock() && rounds.get() < COLD_ROUNDS {
                let (made, wait) = baremetal_metal::metal::defer_render_compile(|| look(t));
                if let Some(wait) = wait {
                    return Some(ComputeCold::Wait(wait));
                }
                made
            } else {
                look(t)
            }
        };
        if let Pipe::Refused(reason) = &pso {
            pipeline_trace::record(Work::Compute, Skip::from_reason(reason), count);
        }
        record.take().unwrap()(t, l, pso, lookup_started);
        None
    }) {
        match cold {
            ComputeCold::Translate(shader) => translate(kind, &shader),
            ComputeCold::Wait(wait) => {
                let _timed = Timer::counted(Metric::PipeOfflock, Metric::PipeOfflocks);
                wait.wait();
                rounds.set(rounds.get() + 1);
            }
        }
    }
}

/// What [`with_compute_dispatch`] does with neither lock held before it records again.
enum ComputeCold {
    Translate(Arc<crate::pipeline::Shader>),
    Wait(baremetal_metal::metal::RenderCompileWait),
}

/// `BAREMETAL_PSO_MANIFEST=<path>`: append first-demand / successful pipeline keys for the next warm.
fn note_pso_manifest_compute(key: usize, thread_counts: bool) {
    let Some(shader) = crate::pipeline::compute_shader(key as This) else {
        return;
    };
    super::pipeline_manifest::note_compute_demand_threads(shader.hash.clone(), thread_counts);
}

fn note_pso_manifest_demand(
    _key: usize,
    targets: &TargetFormats,
    rect: bool,
    one: bool,
    stages: &[(&'static str, Arc<crate::pipeline::Shader>)],
    graphics: Option<&super::state::Graphics>,
) {
    if !super::pipeline_manifest::manifest_enabled() || stages.is_empty() {
        return;
    }
    let kind = if stages.iter().any(|(s, _)| *s == "mesh") {
        super::pipeline_manifest::ManifestKind::Mesh
    } else if stages.iter().any(|(s, _)| *s == "compute") {
        super::pipeline_manifest::ManifestKind::Compute
    } else {
        super::pipeline_manifest::ManifestKind::Render
    };
    if kind == super::pipeline_manifest::ManifestKind::Compute {
        if let Some((_, s)) = stages.iter().find(|(r, _)| *r == "compute") {
            super::pipeline_manifest::note_compute_demand(s.hash.clone());
        }
        return;
    }
    let Some(graphics) = graphics else {
        // No graphics state: still record stage roles + targets as an exact-enough demand line.
        let stage_refs: Vec<_> = stages
            .iter()
            .map(|(role, s)| super::pipeline_manifest::StageRef {
                role: (*role).into(),
                hash: s.hash.clone(),
            })
            .collect();
        let key = super::pipeline_manifest::PipelineManifestKey {
            exactness: super::pipeline_manifest::ManifestExactness::ExactV2,
            kind,
            stages: stage_refs,
            color: Some(targets.color.clone()),
            depth: Some(targets.depth),
            rect,
            one_rect: rect && one,
            thread_counts: false,
            graphics: None,
        };
        super::pipeline_manifest::note_manifest_line(key.to_line());
        return;
    };
    let stage_refs: Vec<_> = stages
        .iter()
        .map(|(role, s)| super::pipeline_manifest::StageRef {
            role: (*role).into(),
            hash: s.hash.clone(),
        })
        .collect();
    super::pipeline_manifest::note_graphics_demand(kind, stage_refs, graphics, targets, rect, one);
}

/// Pure helper for tests: a deferred graphics lookup must emit a first-demand manifest line.
#[cfg(test)]
fn first_demand_line_before_deferral(
    stages: &[(&str, &str)],
    graphics: &super::state::Graphics,
    targets: &TargetFormats,
    rect: bool,
    one: bool,
) -> String {
    let kind = if stages.iter().any(|(s, _)| *s == "mesh") {
        super::pipeline_manifest::ManifestKind::Mesh
    } else {
        super::pipeline_manifest::ManifestKind::Render
    };
    let stage_refs: Vec<_> = stages
        .iter()
        .map(|(role, hash)| super::pipeline_manifest::StageRef {
            role: (*role).into(),
            hash: (*hash).into(),
        })
        .collect();
    super::pipeline_manifest::PipelineManifestKey::from_live(
        kind, stage_refs, graphics, targets, rect, one,
    )
    .to_line()
}

#[test]
fn deferred_graphics_request_captures_first_demand_manifest_before_return() {
    let g = super::state::Graphics::default().with_targets(
        vec![baremetal_backend::resources::Format::Rgba8Unorm],
        Some(baremetal_backend::resources::Format::D32Float),
    );
    let targets = TargetFormats {
        color: vec![baremetal_backend::resources::Format::Rgba8Unorm],
        depth: Some(baremetal_backend::resources::Format::D32Float),
    };
    let line = first_demand_line_before_deferral(
        &[("vertex", "aaaaaaaaaaaaaaaa"), ("pixel", "bbbbbbbbbbbbbbbb")],
        &g,
        &targets,
        false,
        false,
    );
    assert!(line.starts_with("v2 render"), "{line}");
    assert!(line.contains("stages=vertex:aaaaaaaaaaaaaaaa,pixel:bbbbbbbbbbbbbbbb"), "{line}");
    assert!(line.contains("exact=1"), "{line}");
    let parsed = super::pipeline_manifest::parse_manifest_line(&line).expect("v2 line");
    assert_eq!(parsed.exactness, super::pipeline_manifest::ManifestExactness::ExactV2);
    assert!(parsed.requires_pixel());
}

#[test]
fn parse_compute_defer_cold_reads_off_all_and_kib_threshold() {
    assert_eq!(parse_compute_defer_cold(None), ComputeDeferCold::Off);
    assert_eq!(parse_compute_defer_cold(Some("")), ComputeDeferCold::Off);
    assert_eq!(parse_compute_defer_cold(Some("0")), ComputeDeferCold::Off);
    assert_eq!(parse_compute_defer_cold(Some("1")), ComputeDeferCold::All);
    assert_eq!(parse_compute_defer_cold(Some("128")), ComputeDeferCold::MinKiB(128));
    assert_eq!(parse_compute_defer_cold(Some("2")), ComputeDeferCold::MinKiB(2));
    assert_eq!(parse_compute_defer_cold(Some("nope")), ComputeDeferCold::Off);
}

#[test]
fn defer_cold_policy_keeps_builders_sync_and_defers_non_builders() {
    force_compute_defer_cold(Some(ComputeDeferCold::All));
    assert!(!should_defer_cold_compute(true, 200_000, 100), "builders stay synchronous");
    assert!(!should_defer_cold_compute(false, 200_000, 0), "boot presents stay on the budget path");
    assert!(should_defer_cold_compute(false, 200_000, 1), "world non-builder defers with =1");
    force_compute_defer_cold(Some(ComputeDeferCold::MinKiB(100)));
    assert!(!should_defer_cold_compute(false, 50 * 1024, 10), "tiny shaders under the KiB floor stay sync");
    assert!(should_defer_cold_compute(false, 130 * 1024, 10), "office-sized CS defers at the KiB floor");
    force_compute_defer_cold(Some(ComputeDeferCold::Off));
    assert!(!should_defer_cold_compute(false, 200_000, 10));
    force_compute_defer_cold(None);
}

#[test]
fn indirect_compute_translation_releases_title_and_list_locks() {
    use std::cell::Cell;

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pipeline = crate::pipeline::test_compute(b"off-lock indirect test: refused synthetic shader");
    let list = crate::list::test_list(false, pipeline);
    let shader = crate::pipeline::compute_shader(pipeline).unwrap();
    assert!(!shader.native_ready());

    {
        let _title = lock(Metric::HoldOther);
        *BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = crate::prewarm::FrameBudget::new();
    }
    let translated = Cell::new(0);
    let recorded = Cell::new(0);
    with_compute_dispatch(list, 1, How::Indirect, ComputeDispatch::Groups, |kind, shader| {
        assert!(TITLE.try_lock().is_ok(), "translation must release TITLE");
        assert!(crate::list::native(list).try_lock().is_ok(), "translation must release the list");
        translated.set(translated.get() + 1);
        kind.translate(shader);
    }, |_, l, pso, _| {
        assert_eq!(l.pipeline, pipeline as usize);
        assert!(matches!(pso, Pipe::Refused(why::TRANSLATION)));
        recorded.set(recorded.get() + 1);
    });
    assert_eq!(translated.get(), 1);
    assert_eq!(recorded.get(), 1);
    assert!(shader.native_ready());

    with_compute_dispatch(list, 1, How::Indirect, ComputeDispatch::Groups, |_, _| {
        panic!("a refused shader must not be translated again");
    }, |_, _, pso, _| assert!(matches!(pso, Pipe::Refused(why::TRANSLATION))));

    for object in [list, pipeline] {
        let release: extern "system" fn(This) -> u32 = crate::object::slot(object, 0x10);
        release(object);
    }
}

pub(crate) fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if super::list_local::try_dispatch(this, x, y, z) {
        return;
    }
    let how = How::Groups([x, y, z]);
    with_compute_dispatch(this, 1, how, ComputeDispatch::Groups, ComputeDispatch::translate, |t, l, pso, _| {
        match pso {
            Pipe::Compute(_) if super::metalfx::skip(l) => super::metalfx::after(l, true),
            Pipe::Compute(pso) => {
                let previous_len = l.list.cmds_len();
                trace_record_dispatch(t, l, "ran");
                trace_compute_root(t, l, [x, y, z]);
                if pass_on() {
                    pass_note(t, l, &format!("dispatch[{x},{y},{z}]"), "ran", true, 1);
                }
                if flow_capturing() {
                    trace_flow_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), "encoded", how, None);
                }
                debug_fill_input(t, l);
                l.list.set_compute_pipeline(&pso);
                if let Err(e) = flow_snap_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), ![x, y, z].contains(&0), |l| l.list.dispatch(x, y, z)) {
                    tracing::warn!(error = %e, "dispatch");
                }
                super::ic_trace::after(t, l, &pso);
                super::ambient::after(l, previous_len, Some(&pso), [x, y, z].contains(&0));
                super::metalfx::after(l, false);
            }
            p => {
                flow_snap_compute_missed(l, if matches!(p, Pipe::Refused(_)) { "refused" } else { "dropped" });
                dropped_dispatch(t, l, how, None, &p);
            }
        }
    });
}

/// Encoded mesh dispatches and refused dispatches (over limit, conversion, no pipeline).
pub(super) static MESH_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Encoded mesh dispatches whose program is drawn in several passes to fit Metal's mesh output
/// limit (`baremetal_shader::emit::MeshSplit`); counted once each, in `mesh_drawn` too.
pub(super) static MESH_SPLIT_DRAWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Refused direct and indirect mesh dispatches, alongside their detailed reasons.
pub(crate) static MESH_DROPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn refuse_mesh(reason: super::title::MeshRefusal, indirect: bool) {
    MESH_DROPPED[usize::from(indirect)].fetch_add(1, Ordering::Relaxed);
    use super::title::MeshRefusal::*;
    let i = match reason { OverLimit => 1, ConversionFailed => 2, NoPipeline => 3 };
    MESH_COUNTS[i].fetch_add(1, Ordering::Relaxed);
}

/// Mesh work uses graphics root arguments and targets, with counts kept on the GPU for indirect work.
pub(crate) fn dispatch_mesh(this: This, groups: [u32; 3], record: Option<u64>) {
    dispatch_mesh_from(this, groups, record, None, (0, 1));
}

/// `BAREMETAL_TRACE_MESH_COUNTS=1`: what the mesh dispatches ask for, read from title memory when
/// they are recorded: the thread-group counts of each record and the value of its count buffer.
/// The GPU writes both (culling), so these are the values of the frame before; a tally every
/// 20,000 dispatches says how many ask for no groups at all, and the first 24 are listed.
fn trace_mesh_counts(groups: [u32; 3], record: Option<u64>, count: Option<(u64, u32)>) {
    use std::sync::atomic::AtomicU64;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| env_set!("BAREMETAL_TRACE_MESH_COUNTS")) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    static EMPTY: AtomicU64 = AtomicU64::new(0);
    static PAST_COUNT: AtomicU64 = AtomicU64::new(0);
    static UNREAD: AtomicU64 = AtomicU64::new(0);
    static GROUPS: AtomicU64 = AtomicU64::new(0);
    let read3 = |at: u64| {
        let mut b = [0u8; 12];
        super::safe_read(at as *const u8, &mut b).then(|| [0, 4, 8].map(|i| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])))
    };
    // Indirect, a non-zero `groups` word is fixed (a `DispatchMeshX` record holds x only).
    let asked = match record {
        Some(at) => read3(at).map(|r| [0, 1, 2].map(|w| if groups[w] != 0 { groups[w] } else { r[w] })),
        None => Some(groups),
    };
    let limit = count.and_then(|(at, _)| {
        let mut b = [0u8; 4];
        super::safe_read(at as *const u8, &mut b).then(|| u32::from_le_bytes(b))
    });
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    match asked {
        None => drop(UNREAD.fetch_add(1, Ordering::Relaxed)),
        Some(g) if g.contains(&0) => drop(EMPTY.fetch_add(1, Ordering::Relaxed)),
        Some(g) => drop(GROUPS.fetch_add(g.iter().map(|&x| u64::from(x)).product(), Ordering::Relaxed)),
    }
    if let (Some((_, index)), Some(limit)) = (count, limit) && index >= limit {
        PAST_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    if n <= 24 {
        tracing::info!(n, ?asked, record = record.map(|r| format!("{r:#x}")), count_value = ?limit, index = count.map(|c| c.1), "mesh dispatch asked");
    }
    if n % 20_000 == 0 {
        tracing::info!(
            dispatches = n,
            no_groups = EMPTY.load(Ordering::Relaxed),
            past_count = PAST_COUNT.load(Ordering::Relaxed),
            unread = UNREAD.load(Ordering::Relaxed),
            groups = GROUPS.load(Ordering::Relaxed),
            "mesh dispatches so far (values of the frame before)"
        );
    }
}

/// Work a mesh recorder can finish after it releases the title and list locks.
enum MeshPreparation {
    Link(Arc<crate::pipeline::Shader>, Option<Arc<crate::pipeline::Shader>>),
    Cold(ColdWork),
    Metal(baremetal_metal::metal::RenderCompileWait),
}

/// A mesh dispatch of `groups`, or with `record` the `n` records of an `ExecuteIndirect` from
/// that title address on, `stride` bytes apart (`count`: its count buffer); a single indirect
/// record is `(0, 1)`. The pipeline is found once and the records are one command
/// (`NativeList::indirect_records`); every record is counted as its own dispatch.
fn dispatch_mesh_from(this: This, groups: [u32; 3], record: Option<u64>, count: Option<u64>, (stride, n): (u32, u32)) {
    if n == 0 {
        return;
    }
    let records = u64::from(n);
    RECORDED.fetch_add(records, Ordering::Relaxed);
    for i in 0..n {
        trace_mesh_counts(groups, record.map(|r| r + u64::from(i) * u64::from(stride)), count.map(|c| (c, i)));
    }
    if super::list_local::try_dispatch_mesh(this, groups, record, count, (stride, n)) {
        return;
    }
    let mut prepared = None;
    let mut round = 0usize;
    let _clear_pretranslated = Defer(|| {
        OFFLOCK_ACTIVE.set(false);
        COLD_INLINE.set(false);
        COLD_WORK.with_borrow_mut(|w| *w = None);
        PRETRANSLATED.with_borrow_mut(|p| *p = None);
    });
    loop {
        let inline_final = round >= COLD_ROUNDS;
        COLD_INLINE.set(inline_final);
        OFFLOCK_ACTIVE.set(!inline_final);
        let next = with_list(this, |t, l| {
            use super::title::MeshRefusal;
            let start = std::time::Instant::now();
            let identity = (l.pipeline, l.targets.clone());
            let resuming = prepared.as_ref() == Some(&identity);
            // Past the frame budget, still defer translation unlocked so the mesh is retried,
            // not refused as NoPipeline for want of a sync wait under TITLE.
            if !inline_final
                && render_offlock()
                && !t.pipelines.contains_key(&identity.0)
                && !t.console_pipes.contains_key(&identity)
                && let Some(cold) = crate::pipeline::cold_mesh_stages(identity.0 as This)
            {
                let prep = match cold {
                    crate::pipeline::ColdMeshStages::Link(mesh, pixel) => MeshPreparation::Link(mesh, pixel),
                    crate::pipeline::ColdMeshStages::Translate(shaders) => {
                        MeshPreparation::Cold(ColdWork::Translate(shaders))
                    }
                };
                return Some((identity, prep));
            }
            // A described mesh stage (a stream pipeline) is made by `pipe`; a guessed pipeline whose
            // vertex program exports primitives is made for this dispatch's targets by `guess`.
            // Both are mesh pipelines of the host: `Pipe::Render` with a mesh thread-group size.
            let (made, wait) = if !inline_final && render_offlock() {
                baremetal_metal::metal::defer_render_compile(|| {
                    match pipe_lookup(t, identity.0, &identity.1, false, false, resuming) {
                        Pipe::Guess(g) if l.targets_ready => guess(t, l, &g, false, false),
                        p => p,
                    }
                })
            } else {
                let made = match pipe_lookup(t, identity.0, &identity.1, false, false, resuming) {
                    Pipe::Guess(g) if l.targets_ready => guess(t, l, &g, false, false),
                    p => p,
                };
                (made, None)
            };
            if let Some(work) = COLD_WORK.take() {
                return Some((identity, MeshPreparation::Cold(work)));
            }
            if let Some(wait) = wait {
                return Some((identity, MeshPreparation::Metal(wait)));
            }
            let failure = match made {
                Pipe::Render(pso, binding) if l.targets_ready && pso.mesh_threads().is_some() => {
                    // A mesh shader declares its own topology and ignores the list's.
                    let split = pso.mesh_passes() > 1;
                    l.list.set_graphics_pipeline(&pso, baremetal_backend::resources::Topology::Triangles);
                    l.list.set_graphics_binding(binding);
                    let found = std::time::Instant::now();
                    let _timed = Defer(|| if record.is_some() { note_indirect(n, start, found) });
                    if pass_on() {
                        pass_note(t, l, &format!("mesh{groups:?} record={record:?}"), "ran", false, n);
                    }
                    let [x, y, z] = groups;
                    let result = match record {
                        Some(record) => l.list.indirect_records(record, stride, n, count, |l, r, c| l.dispatch_mesh_indirect(r, c, groups)),
                        None => l.list.dispatch_mesh(x, y, z),
                    };
                    match result {
                        Ok(()) => {
                            ENCODED.fetch_add(records, Ordering::Relaxed);
                            MESH_COUNTS[0].fetch_add(records, Ordering::Relaxed);
                            MESH_SPLIT_DRAWN.fetch_add(u64::from(split) * records, Ordering::Relaxed);
                            l.target_keys.iter().for_each(|&k| (0..n).for_each(|_| trace_bump(k, 0)));
                            trace_present_draw(t, l);
                            return None;
                        }
                        Err(e) => tracing::warn!(error = %e, "mesh dispatch"),
                    }
                    MeshRefusal::NoPipeline
                }
                Pipe::MeshRefused(r) => {
                    pipeline_trace::record(Work::Mesh, Skip::Refused, n);
                    r
                }
                Pipe::Refused(reason) => {
                    pipeline_trace::record(Work::Mesh, Skip::from_reason(reason), n);
                    if why::is_put_off(reason) {
                        // Off-lock: put-off with no wait yet — retry this recording, do not refuse.
                        if !inline_final && render_offlock() {
                            return Some((identity, MeshPreparation::Cold(ColdWork::Translate(Vec::new()))));
                        }
                        note_put_off_draws(records);
                    }
                    MeshRefusal::NoPipeline
                }
                Pipe::Skipped => {
                    warn_once("a mesh dispatch whose guessed 0x1c8 stage registers are undecoded");
                    MeshRefusal::NoPipeline
                }
                _ => MeshRefusal::NoPipeline,
            };
            // The frame trace's "dropped" of the targets this dispatch would have drawn into.
            if pass_on() {
                pass_note(t, l, "mesh", &format!("refused {failure:?}"), false, n);
            }
            if tracing_targets() {
                trace_mesh_refused(l, &format!("{failure:?}"), n);
            }
            for _ in 0..n {
                trace_drop(l);
                refuse_mesh(failure, record.is_some());
            }
            None
        });
        OFFLOCK_ACTIVE.set(false);
        let Some(Some((identity, preparation))) = next else {
            break;
        };
        match preparation {
            MeshPreparation::Link(mesh, pixel) => {
                let _timed = Timer::counted(Metric::PipeOfflock, Metric::PipeOfflocks);
                let _ = mesh.native_linked(pixel.as_deref());
            }
            MeshPreparation::Cold(work) => run_cold_work(work),
            MeshPreparation::Metal(wait) => {
                let _timed = Timer::counted(Metric::PipeOfflock, Metric::PipeOfflocks);
                wait.wait();
            }
        }
        // Recheck the list after the off-lock step and collect through normal pipeline lookup.
        prepared = Some(identity);
        round += 1;
    }
}

/// `BAREMETAL_TRACE_FLOW=<seconds>[,<frames>]`: every compute dispatch and indirect mesh execution
/// recorded in `frames` (default 2) presents, from the first present `seconds` after the first
/// one on: its shaders, whether it was encoded or dropped, its group counts or the address and
/// values of its indirect record (read from title memory as it is when recorded), and the views
/// its root parameters name (`NativeHost::root_views`). The lines are "flow: ..." in recording
/// order, so what writes the buffers a later dispatch reads can be followed through a frame.
fn flow_capturing() -> bool {
    FLOW_ON.load(Ordering::Relaxed)
}

static FLOW_ON: AtomicBool = AtomicBool::new(false);
/// The indirect records the capture saw, to be read again once the GPU has run the frame
/// (`flow_late`): sequence number, whether a mesh execution's, address.
static FLOW_RECORDS: Mutex<Vec<(u32, bool, u64)>> = Mutex::new(Vec::new());
static FLOW_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The R32_FLOAT textures the captured compute work names (depth pyramids among them), read
/// back with the late records.
static FLOW_TEXTURES: Mutex<Vec<FlowTexture>> = Mutex::new(Vec::new());

/// Keep the view's level-0 extent and address: placed keys have no resource object to query later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FlowTexture {
    key: usize,
    address: u64,
    format: u32,
    width: usize,
    height: usize,
    depth: usize,
    dim: baremetal_backend::resources::TexDim,
}

/// Both `sN.M tex 0x...` and `uN.M placed tex 0x...` from `NativeHost::root_views`.
fn flow_texture_view(view: &str) -> Option<(&str, FlowTexture)> {
    let (head, rest) = view.split_once(" tex 0x")?;
    let name = head.strip_suffix(" placed").unwrap_or(head);
    let (slot, entry) = name.strip_prefix(['s', 'u'])?.split_once('.')?;
    slot.parse::<usize>().ok()?;
    entry.parse::<usize>().ok()?;
    let (key, rest) = rest.split_once(" at 0x")?;
    let (address, rest) = rest.split_once(" fmt ")?;
    let (format, rest) = rest.split_once(' ')?;
    let (size, mip) = rest.split_once(" mip ")?;
    let (width, height) = size.split_once('x')?;
    mip.parse::<usize>().ok()?;
    Some((name, FlowTexture {
        key: usize::from_str_radix(key, 16).ok()?,
        address: u64::from_str_radix(address, 16).ok()?,
        format: format.parse().ok()?,
        width: width.parse().ok()?,
        height: height.parse().ok()?,
        depth: 1,
        dim: baremetal_backend::resources::TexDim::D2,
    }))
}

fn flow_resource_texture(key: usize) -> Option<FlowTexture> {
    // `texture_info` dereferences an object; a placed key must never reach it.
    let info = crate::resource::is_resource(key as This).then(|| crate::resource::texture_info(key as This)).flatten()?;
    let desc = info.desc()?;
    Some(FlowTexture {
        key, address: info.memory as u64, format: info.format, width: desc.width, height: desc.height,
        depth: if desc.dim == baremetal_backend::resources::TexDim::D3 { desc.depth_or_layers } else { 1 },
        dim: desc.dim,
    })
}

/// Canonical DXGI numbers for placed keys, whose format comes from `Title::format_of`.
fn flow_dxgi_format(format: baremetal_backend::resources::Format) -> u32 {
    use baremetal_backend::resources::Format::*;
    match format {
        Rgba8Unorm => 28,
        Rgba8UnormSrgb => 29,
        Bgra8Unorm => 87,
        Bgra8UnormSrgb => 91,
        Rgba16Float => 10,
        R32Float => 41,
        D32Float => 40,
        D32FloatS8 => 20,
        X32Stencil8 => 22,
        Bc1 => 71,
        Bc2 => 74,
        Bc3 => 77,
        Bc4 => 80,
        Bc5 => 83,
        Bc6h => 95,
        Bc7 => 98,
        R8Unorm => 61,
        A8Unorm => 65,
        R16Unorm => 56,
        Rgba32Float => 2,
        Rg32Float => 16,
        Rgb10a2Unorm => 24,
        Rg11b10Float => 26,
        Rgba8Uint => 30,
        Rg16Float => 34,
        Rg16Unorm => 35,
        R32Uint => 42,
        R8Uint => 62,
        Rgb9e5Float => 67,
        Bc7Srgb => 99,
        Rgba32Uint => 3,
        Rgba16Unorm => 11,
        Rgba16Snorm => 13,
        Rg32Uint => 17,
        Rg16Uint => 36,
        Rg8Unorm => 49,
        Rg8Uint => 50,
        Rg8Snorm => 51,
        R16Float => 54,
        R16Uint => 57,
        D16Unorm => 55,
        Bc1Srgb => 72,
        Bc2Srgb => 75,
        Bc3Srgb => 78,
        Bgr5a1Unorm => 86,
        Abgr4Unorm => 115,
        Bc6hSigned => 96,
        Rgba16Uint => 12,
        Rgb10a2Uint => 25,
        Rgba8Snorm => 31,
        Rg16Snorm => 37,
        R16Snorm => 58,
        R8Snorm => 63,
        Rgba32Sint => 4,
        Rgba16Sint => 14,
        Rg32Sint => 18,
        Rgba8Sint => 32,
        Rg16Sint => 38,
        R32Sint => 43,
        Rg8Sint => 52,
        R16Sint => 59,
        R8Sint => 64,
        Bc4Snorm => 81,
        Bc5Snorm => 84,
    }
}

/// Called after realization or registry lookup. Shared placed views keep their named format.
/// Returns the title level the host texture's level 0 is (`NativeHost::top_level`), and the
/// texture with that level's size: what the late readbacks and the snapshots read.
fn flow_texture_info(t: &MetalTitle, named: FlowTexture) -> Option<(usize, FlowTexture)> {
    let desc = t.title_desc(named.key)?;
    let (top, width, height) = t.host.top_level(named.key, desc.width, desc.height);
    Some((top, FlowTexture {
        format: t.format_of(named.key).map_or(named.format, flow_dxgi_format),
        width,
        height,
        depth: if desc.dim == baremetal_backend::resources::TexDim::D3 { desc.depth_or_layers } else { 1 },
        dim: desc.dim,
        ..flow_resource_texture(named.key).unwrap_or(named)
    }))
}

fn flow_note_textures(views: &[String]) {
    let mut seen = FLOW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    for (_, texture) in views.iter().filter_map(|v| flow_texture_view(v)) {
        if texture.format == 41
            && !seen.iter().any(|t| t.key == texture.key)
            && seen.len() < 12
        {
            seen.push(texture);
        }
    }
}

/// Level 0 of each noted texture: its range, the share of texels that are 0 and that are 1 or
/// more, and the mean of each cell of an 8 x 4 grid.
fn flow_late_textures(after: u32) {
    let keys = FLOW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    with_title(|t| {
        for named in keys {
            let key = named.key;
            let Some(tex) = t.texture_of(key).or_else(|| t.host.texture_at(key)) else { continue };
            let Some((top, info)) = flow_texture_info(t, named) else { continue };
            let (w, h, depth) = (info.width, info.height, info.depth);
            if info.format != 41 || flow_texels([w, h, depth]).is_none() {
                continue;
            }
            let mut raw = vec![0u8; w * h * depth * 4];
            baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * 4, w * h * 4);
            let px: Vec<f32> = raw.chunks_exact(4).map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]])).collect();
            let (mut min, mut max, mut zero, mut one) = (f32::INFINITY, f32::NEG_INFINITY, 0usize, 0usize);
            for &v in &px {
                min = min.min(v);
                max = max.max(v);
                zero += usize::from(v == 0.0);
                one += usize::from(v >= 1.0);
            }
            let grid: Vec<String> = (0..4)
                .map(|gy| {
                    (0..8)
                        .map(|gx| {
                            let (x0, x1, y0, y1) = (gx * w / 8, ((gx + 1) * w / 8).max(gx * w / 8 + 1), gy * h / 4, ((gy + 1) * h / 4).max(gy * h / 4 + 1));
                            let (mut sum, mut n) = (0f64, 0u32);
                            for z in 0..depth {
                                for y in y0..y1.min(h) {
                                    for x in x0..x1.min(w) {
                                        sum += f64::from(px[(z * h + y) * w + x]);
                                        n += 1;
                                    }
                                }
                            }
                            format!("{:.5}", sum / f64::from(n.max(1)))
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect();
            let n = (w * h * depth) as f64;
            tracing::info!(after, key = format!("{key:#x}"), at = format!("{:#x}", info.address), w, h, depth = format!("depth {depth}"), dropped = top, min, max, zero = zero as f64 / n, one_or_more = one as f64 / n, ?grid, "flow: late texture");
            // The other levels (a depth pyramid's coarse levels are what large objects are tested
            // against): each level's range, and its texels where there are 32 or fewer. Named by
            // the title's level and read from the host's (`NativeHost::host_level`). Host level 0
            // is the line above.
            let levels = crate::resource::is_resource(key as This)
                .then(|| crate::resource::texture_info(key as This)).flatten()
                .map_or(1, |i| i.layout.mips.len().min(12));
            let mut ranges = Vec::new();
            for mip in 1..levels {
                let Some(level) = t.host.host_level(key, mip).filter(|&level| level > 0) else { continue };
                let (mw, mh, md) = ((w >> level).max(1), (h >> level).max(1), (depth >> level).max(1));
                let mut raw = vec![0u8; mw * mh * md * 4];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, level, 0, &mut raw, mw * 4, mw * mh * 4);
                let px: Vec<f32> = raw.chunks_exact(4).map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]])).collect();
                let lo = px.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = px.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let zero = px.iter().filter(|v| **v == 0.0).count() as f64 / px.len().max(1) as f64;
                let nan = px.iter().filter(|v| !v.is_finite()).count();
                let texels = if px.len() <= 32 { format!(" {px:?}") } else { String::new() };
                ranges.push(format!("mip {mip} {mw}x{mh} depth {md} min {lo} max {hi} zero {zero:.4} not_finite {nan}{texels}"));
            }
            if !ranges.is_empty() {
                tracing::info!(after, key = format!("{key:#x}"), ?ranges, "flow: late texture levels");
            }
        }
    });
}

/// The textures the captured draws into HDR targets name or draw into (any format), read back
/// with the late records (`flow_late_draw_textures`).
static FLOW_DRAW_TEXTURES: Mutex<Vec<FlowTexture>> = Mutex::new(Vec::new());

/// `BAREMETAL_TRACE_FLOW_DUMP=<hash>,<hash>`: for these shaders, the words (at most 96) of every
/// buffer of `limit` bytes or fewer they name, as title memory has them when the dispatch or
/// draw is recorded (constants the title's CPU wrote).
fn flow_buffer_words(hashes: &[String], views: &[String], limit: u64) {
    static DUMP: OnceLock<Vec<String>> = OnceLock::new();
    let dump = DUMP.get_or_init(|| {
        std::env::var("BAREMETAL_TRACE_FLOW_DUMP").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default()
    });
    if !hashes.iter().any(|h| dump.iter().any(|d| h.ends_with(d.as_str()))) {
        return;
    }
    for v in views {
        let mut parts = v.split(' ');
        let (Some(name), Some(range)) = (parts.next(), parts.next()) else { continue };
        let Some((at, len)) = range.split_once('+') else { continue };
        let parse = |x: &str| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok();
        let (Some(at), Some(len)) = (parse(at), parse(len)) else { continue };
        if len == 0 || len > limit {
            continue;
        }
        let mut bytes = vec![0u8; len.min(384) as usize];
        if super::safe_read(at as *const u8, &mut bytes) {
            let words: Vec<String> = bytes.chunks_exact(4).map(|b| format!("{:08x}", u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect();
            tracing::info!(shader = ?hashes, view = name, at = format!("{at:#x}"), words = words.join(" "), "flow: buffer words");
        }
    }
}

/// `BAREMETAL_TRACE_FLOW` with `BAREMETAL_TRACE_FLOW_DRAWS=1`: every draw the capture records into
/// a set of targets with an HDR colour target (DXGI 10 or 26): its shaders, the call, whether
/// it was encoded, its targets and the views its root parameters name; the pipeline's depth,
/// stencil, cull and colour state the first time the capture meets it.
fn trace_flow_draw(t: &MetalTitle, l: &MetalList, state: &str, how: &str) {
    if !flow_capturing() || !env_set!("BAREMETAL_TRACE_FLOW_DRAWS") {
        return;
    }
    let hdr = l.target_keys.iter().any(|&k| crate::resource::texture_info(k as This).is_some_and(|i| matches!(i.format, 10 | 26)));
    if !hdr {
        return;
    }
    let hashes = stage_hashes(l.pipeline);
    let (root, binding) = l.list.graphics_args();
    let entries: Option<Vec<(u8, usize)>> =
        binding.map(|b| b.table_entries.iter().chain(b.ps.iter().flat_map(|ps| &ps.table_entries)).copied().collect());
    let views = t.host.root_views(root, entries.as_deref());
    let targets: Vec<String> = l
        .target_keys
        .iter()
        .map(|&k| {
            let i = crate::resource::texture_info(k as This);
            let (f, w, h) = i.map_or((0, 0, 0), |i| (i.format, i.width, i.height));
            format!("{k:#x} fmt {f} {w}x{h}")
        })
        .collect();
    {
        let mut seen = FLOW_DRAW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let named = views.iter().filter_map(|v| flow_texture_view(v).map(|(_, t)| t));
        for texture in l.target_keys.iter().filter_map(|&k| flow_resource_texture(k)).chain(named) {
            if !seen.iter().any(|t| t.key == texture.key) && seen.len() < 400 {
                seen.push(texture);
            }
        }
    }
    static STATES: Mutex<Vec<(usize, TargetFormats)>> = Mutex::new(Vec::new());
    let id = (l.pipeline, l.targets.clone());
    let new = {
        let mut seen = STATES.lock().unwrap_or_else(|e| e.into_inner());
        !seen.contains(&id) && {
            seen.push(id);
            true
        }
    };
    let seq = flow_seq(false, None);
    if new && let Some((_, Some(g))) = crate::pipeline::native_stages(l.pipeline as This) {
        let described = g.names_targets();
        let g = if described { g } else { super::console_state::graphics_state_for(&g, l.targets.color.clone(), l.targets.depth) };
        tracing::info!(seq, pipeline = ?hashes, described, guessed = g.is_guessed(), depth = ?g.depth_test(), stencil = ?g.stencil(), cull = ?g.cull(), color = ?g.color_state(), "flow: draw pipeline state");
    }
    tracing::info!(seq, pipeline = ?hashes, state, how, topology = l.topology, ?targets, depth_target = ?l.targets.depth, ?views, "flow: draw");
    // The constants of the first few draws of the shaders `BAREMETAL_TRACE_FLOW_DUMP` names.
    static DUMPED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if DUMPED.load(Ordering::Relaxed) < 6 {
        let constants: Vec<String> = views.iter().filter(|v| v.starts_with('c')).cloned().collect();
        flow_buffer_words(&hashes, &constants, 0x1000);
        DUMPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Where in a `w` x `h` level the texels `hit` names lie: 8 rows of 14 cells, each the
/// percentage of its texels that are hits (a tile of the title's 7 x 4 lighting tiles is two
/// cells by two, so a half-drawn tile shows as three cells of its four).
fn texel_grid(w: usize, h: usize, hit: impl Fn(usize) -> bool) -> Vec<String> {
    let (cols, rows) = (14usize, 8usize);
    let mut cells = vec![(0u32, 0u32); cols * rows];
    for y in 0..h {
        for x in 0..w {
            let c = &mut cells[(y * rows / h.max(1)) * cols + x * cols / w.max(1)];
            c.1 += 1;
            c.0 += u32::from(hit(y * w + x));
        }
    }
    cells.chunks(cols).map(|r| r.iter().map(|&(n, of)| format!("{:3}", n * 100 / of.max(1))).collect::<Vec<_>>().join("")).collect()
}

/// The eight most common values of `values`, with their counts.
fn top_values(values: impl Iterator<Item = u64>) -> String {
    let mut counts = std::collections::HashMap::<u64, u32>::new();
    values.for_each(|v| *counts.entry(v).or_default() += 1);
    let mut list: Vec<_> = counts.into_iter().collect();
    list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    list.iter().take(8).map(|(v, n)| format!("{v:x}x{n}")).collect::<Vec<_>>().join(" ")
}

/// What a texture level holds, for the flow trace: the share of texels that are not zero, the
/// bitwise OR of all texels (first 8 bytes), every texel if there are 64 or fewer, else the
/// eight most common texels with their counts (hexadecimal, as little-endian words).
fn texel_stats(raw: &[u8], bpp: usize) -> String {
    let texels = raw.len() / bpp.max(1);
    let hex = |p: &[u8]| p.iter().rev().map(|b| format!("{b:02x}")).collect::<String>();
    let nonzero = raw.chunks_exact(bpp).filter(|p| p.iter().any(|&b| b != 0)).count();
    let mut or = [0u8; 8];
    for p in raw.chunks_exact(bpp) {
        p.iter().take(8).enumerate().for_each(|(i, b)| or[i] |= b);
    }
    let detail = if texels <= 64 {
        format!("all [{}]", raw.chunks_exact(bpp).map(hex).collect::<Vec<_>>().join(" "))
    } else {
        let mut counts: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
        for p in raw.chunks_exact(bpp) {
            *counts.entry(p).or_default() += 1;
        }
        let distinct = counts.len();
        let mut top: Vec<_> = counts.into_iter().collect();
        top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        top.truncate(8);
        format!("distinct {distinct} top [{}]", top.iter().map(|(p, n)| format!("{}x{n}", hex(p))).collect::<Vec<_>>().join(" "))
    };
    format!("nonzero {:.5} or {} {detail}", nonzero as f64 / texels.max(1) as f64, hex(&or[..bpp.min(8)]))
}

/// `BAREMETAL_TRACE_FLOW_IMAGES=<dir>` (a folder that exists): slice 0 of each texture the late
/// statistics read, as a picture (`late_<address>_f<format>_<w>x<h>.ppm`), so the inputs of the
/// lighting and the outputs of the compute passes named can be looked at: an integer texture the
/// title samples as R9G9B9E5 (DXGI 42 as 67) and the HDR formats tone-mapped (`v / (1 + v)`,
/// gamma 2), 16- and 32-bit single channels by their low byte's neighbour and their float
/// value. Textures smaller than 16 texels a side are left out.
fn flow_image(address: usize, format: u32, [w, h, _]: [usize; 3], raw: &[u8], bpp: usize) {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| std::env::var("BAREMETAL_TRACE_FLOW_IMAGES").ok()) else { return };
    if w < 16 || h < 16 || raw.len() < w * h * bpp {
        return;
    }
    let tone = |v: f32| if v.is_finite() && v > 0.0 { ((v / (1.0 + v)).sqrt() * 255.0) as u8 } else { 0 };
    let texel = |p: &[u8]| -> [u8; 3] {
        let word = || u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        match (format, bpp) {
            (42 | 67, 4) => decode_hdr(67, p).map(tone),
            (10 | 26, _) => decode_hdr(format, p).map(tone),
            (24, 4) => decode_hdr(24, p).map(|v| (v * 255.0) as u8),
            (41, 4) => [tone(f32::from_bits(word()).abs()); 3],
            (34, 4) => [tone(half(p[0], p[1]).abs()), tone(half(p[2], p[3]).abs()), 0],
            (54, 2) => [tone(half(p[0], p[1]).abs()); 3],
            (_, 4) => [p[0], p[1], p[2]],
            (_, 2) => [p[1], p[0], 0],
            (_, 1) => [p[0]; 3],
            _ => [p[0], p[bpp / 2], p[bpp - 1]],
        }
    };
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend(raw[..w * h * bpp].chunks_exact(bpp).flat_map(texel));
    let _ = std::fs::write(std::path::Path::new(dir).join(format!("late_{address:x}_f{format}_{w}x{h}.ppm")), out);
}

/// A 16-bit float.
fn half(lo: u8, hi: u8) -> f32 {
    let h = u32::from(u16::from_le_bytes([lo, hi]));
    let (e, m) = ((h >> 10) & 0x1f, (h & 0x3ff) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15),
    };
    if h >> 15 == 1 { -v } else { v }
}

/// Level 0 of each texture the captured HDR draws name (and the compute shaders of
/// `BAREMETAL_TRACE_FLOW_TEXTURES=<hash>,...`), of every depth twin plane, and of the copies
/// `BAREMETAL_TRACE_FLOW_SNAP` made: [`texel_stats`], and for the HDR formats (DXGI 10, 26) the
/// largest finite channel and how many channels are not finite (NaN or infinity: #133).
fn flow_late_draw_textures(after: u32) {
    let keys = FLOW_DRAW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    with_title(|t| {
        let hdr_max = |format: u32, raw: &[u8], bpp: usize| {
            matches!(format, 10 | 26).then(|| raw.chunks_exact(bpp).flat_map(|p| decode_hdr(format, p)).filter(|v| v.is_finite()).fold(0f32, f32::max))
        };
        let not_finite = |format: u32, raw: &[u8], bpp: usize| match format {
            // Half floats by their bits: `decode_hdr` folds infinities.
            10 => Some(raw.chunks_exact(2).filter(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7c00 == 0x7c00).count()),
            26 => Some(raw.chunks_exact(bpp).flat_map(|p| decode_hdr(format, p)).filter(|v| !v.is_finite()).count()),
            _ => None,
        };
        for named in keys {
            let key = named.key;
            let Some(tex) = t.texture_of(key).or_else(|| t.host.texture_at(key)) else { continue };
            let Some((top, info)) = flow_texture_info(t, named) else { continue };
            let (w, h, depth) = (info.width, info.height, info.depth);
            let Some((bytes, block)) = crate::resource::element(info.format) else { continue };
            // Depth cannot be read back this way; block formats are source art.
            if block != 1 || matches!(info.format, 19 | 20 | 39 | 40 | 44..=47 | 53 | 55 | 118..=120) || flow_texels([w, h, depth]).is_none() {
                continue;
            }
            let bpp = bytes as usize;
            let mut raw = vec![0u8; w * h * depth * bpp];
            baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
            tracing::info!(after, key = format!("{key:#x}"), at = format!("{:#x}", info.address), format = info.format, w, h, depth = format!("depth {depth}"), dropped = top, stats = texel_stats(&raw, bpp), hdr_max = ?hdr_max(info.format, &raw, bpp), not_finite = ?not_finite(info.format, &raw, bpp), "flow: late draw texture");
            if after == 1 {
                flow_image(info.address as usize, info.format, [w, h, depth], &raw, bpp);
            }
            // The title's material number is the low five bits of a G-buffer target's alpha.
            if after == 1 && matches!(info.format, 28 | 29) && w * h > 1 << 16 {
                tracing::info!(key = format!("{key:#x}"), format = info.format, alpha = top_values(raw.chunks_exact(4).map(|p| u64::from(p[3]))), alpha_low5 = top_values(raw.chunks_exact(4).map(|p| u64::from(p[3] & 31))), "flow: late draw texture alpha");
            }
            if after == 1 && depth == 1 && matches!(info.format, 10) && w * h > 1 << 16 {
                tracing::info!(key = format!("{key:#x}"), w, h, grid = ?texel_grid(w, h, |i| raw[i * bpp..][..bpp].iter().any(|&b| b != 0)), "flow: late draw texture where not zero");
            }
        }
        if after == 1 {
            for (key, plane, tex, [w, h, bpp]) in t.host.twin_planes() {
                if bpp == 0 || w * h > 1 << 22 {
                    continue;
                }
                let info = crate::resource::is_resource(key as This).then(|| crate::resource::texture_info(key as This)).flatten();
                let mut raw = vec![0u8; w * h * bpp];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                tracing::info!(key = format!("{key:#x}"), at = format!("{:#x}", info.as_ref().map_or(0, |i| i.memory as usize)), format = info.as_ref().map_or(0, |i| i.format), plane, w, h, stats = texel_stats(&raw, bpp), "flow: late twin plane");
            }
            // Each twin's depth texture next to its twin's depth plane, both as they are now:
            // the texels that differ, what the depth texture holds there (with
            // `BAREMETAL_DEBUG_DEPTH_ALWAYS=<hash>+w` the depth those draws rasterised), and where.
            for (key, depth, plane, [w, h, bpp]) in t.host.twin_depths() {
                if bpp != 4 || w * h == 0 || w * h > 1 << 22 {
                    continue;
                }
                let (mut d, mut p) = (vec![0u8; w * h * 4], vec![0u8; w * h * 4]);
                if t.host.backend.debug_read_depth(&depth, &mut d) != Some(4) {
                    continue;
                }
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &plane, 0, 0, &mut p, w * 4, w * h * 4);
                let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                let differ: Vec<usize> = (0..w * h).filter(|&i| word(&d, i) != word(&p, i)).collect();
                tracing::info!(
                    key = format!("{key:#x}"),
                    w,
                    h,
                    differ = differ.len() as f64 / (w * h) as f64,
                    depth = texel_stats(&d, 4),
                    depth_where_differs = top_values(differ.iter().map(|&i| u64::from(word(&d, i)))),
                    twin_where_differs = top_values(differ.iter().map(|&i| u64::from(word(&p, i)))),
                    grid = ?texel_grid(w, h, |i| word(&d, i) != word(&p, i)),
                    "flow: late depth texture against its twin"
                );
            }
            for (seq, what, tex, format, [w, h, depth]) in std::mem::take(&mut t.flow_snaps) {
                let Some((bytes, _)) = crate::resource::element(format) else { continue };
                let Some(texels) = flow_texels([w, h, depth]) else { continue };
                let bpp = bytes as usize;
                let mut raw = vec![0u8; texels * bpp];
                baremetal_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                tracing::info!(seq, what, format, w, h, depth = format!("depth {depth}"), stats = texel_stats(&raw, bpp), hdr_max = ?hdr_max(format, &raw, bpp), not_finite = ?not_finite(format, &raw, bpp), grid = ?(depth == 1).then(|| texel_grid(w, h, |i| raw[i * bpp..][..bpp].iter().any(|&b| b != 0))), "flow: target as the GPU had it");
            }
        }
    });
}

/// Reads back title texture `key` as the flow trace's late records do ("flow: late draw texture"),
/// as if a captured draw had named it.
#[cfg(test)]
pub(super) fn flow_read_back_late(key: usize) {
    let Some(texture) = flow_resource_texture(key) else { return };
    *FLOW_DRAW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()) = vec![texture];
    flow_late_draw_textures(2);
    FLOW_DRAW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// `BAREMETAL_TRACE_FLOW_SNAP=<hash>,...`: after the 1st, 30th, 60th, 90th and 120th captured
/// draw of a pipeline with one of these stage hashes (`BAREMETAL_TRACE_FLOW_SNAP_AT=<n>,<n>,...`
/// names other draws, at most 16), a copy of its first colour target, made on the GPU where the
/// draw is (read back after the capture: "flow: target as the GPU had it"). With pixel shader
/// hashes the count is of those pipelines' draws alone.
fn flow_snap_target(t: &mut MetalTitle, l: &mut MetalList) {
    static AT: OnceLock<Vec<u32>> = OnceLock::new();
    static DRAWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let hashes = flow_snap_hashes();
    if hashes.is_empty() || !flow_capturing() {
        return;
    }
    let stages = stage_hashes(l.pipeline);
    if !stages.iter().any(|s| hashes.iter().any(|h| s.ends_with(h.as_str()))) {
        return;
    }
    let n = DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
    let at = AT.get_or_init(|| snap_draws(std::env::var("BAREMETAL_TRACE_FLOW_SNAP_AT").ok().as_deref()));
    if !at.contains(&n) {
        return;
    }
    let Some(&key) = l.target_keys.first() else { return };
    let Some(info) = crate::resource::texture_info(key as This) else { return };
    let (Some(desc), Some(src)) = (info.desc(), t.texture_of(key)) else { return };
    let (w, h) = (desc.width, desc.height);
    if !flow_snap_copyable(desc.format, [w, h, 1]) { return };
    let Ok(copy) = t.host.texture(&baremetal_backend::resources::TextureDesc { mips: 1, depth_or_layers: 1, render_target: false, unordered_access: false, ..desc }) else { return };
    l.list.copy_texture_region(&src, 0, 0, [0; 3], [w, h, 1], &copy, 0, 0, [0; 3]);
    let seq = FLOW_SEQ.load(Ordering::Relaxed);
    t.flow_snaps.push((seq, format!("draw {n} of {stages:?}"), copy, info.format, [w, h, 1]));
}

/// Whether a capture with `BAREMETAL_TRACE_FLOW_SNAP` is running: an `ExecuteIndirect` is then
/// recorded a record at a time, so a snapshot is beside the one record it names.
fn flow_snapping() -> bool {
    flow_capturing() && !flow_snap_hashes().is_empty()
}

fn flow_snap_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| std::env::var("BAREMETAL_TRACE_FLOW_SNAP").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default())
}

/// Claim a compute hash once, independently of the draw counter and `_SNAP_AT`.
fn snap_compute_hash(stages: &[String], hashes: &[String], seen: &mut Vec<String>) -> Option<String> {
    let hash = stages.iter().filter_map(|s| s.strip_prefix("compute "))
        .find(|s| hashes.iter().any(|h| s.ends_with(h.as_str())))?;
    if seen.iter().any(|s| s == hash) {
        return None;
    }
    seen.push(hash.to_owned());
    Some(hash.to_owned())
}

fn flow_snap_compute_hash(pipeline: usize) -> Option<String> {
    if !flow_capturing() || flow_snap_hashes().is_empty() {
        return None;
    }
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    snap_compute_hash(&stage_hashes(pipeline), flow_snap_hashes(), &mut SEEN.lock().unwrap_or_else(|e| e.into_inner()))
}

fn flow_snap_compute_missed(l: &MetalList, state: &str) {
    if let Some(hash) = flow_snap_compute_hash(l.pipeline) {
        tracing::info!(hash, state, "flow: snapshot dispatch was not encoded");
    }
}

/// Only table UAV textures, with repeated views of one key represented by the first name.
fn flow_uav_textures(views: &[String]) -> Vec<(&str, FlowTexture)> {
    let mut seen = std::collections::HashSet::new();
    views.iter().filter_map(|v| flow_texture_view(v))
        .filter(|(name, texture)| name.starts_with('u') && seen.insert(texture.key)).collect()
}

/// Whole mips only: never mistake a truncated readback for empty depth slices.
fn flow_texels([w, h, depth]: [usize; 3]) -> Option<usize> {
    w.checked_mul(h)?.checked_mul(depth).filter(|&n| n > 0 && n <= 1 << 22)
}

fn flow_snap_copyable(format: baremetal_backend::resources::Format, size: [usize; 3]) -> bool {
    !format.is_depth() && format.block().0 == 1 && flow_texels(size).is_some()
}

fn flow_snap_copy(t: &mut MetalTitle, l: &mut MetalList, src: &Rc<baremetal_metal::gfx::Texture>, info: FlowTexture, what: String) {
    let Some(format) = super::descriptors::format(info.format) else { return };
    let size = [info.width, info.height, info.depth];
    if !flow_snap_copyable(format, size) { return };
    let desc = baremetal_backend::resources::TextureDesc {
        dim: info.dim,
        depth_or_layers: info.depth,
        ..baremetal_backend::resources::TextureDesc::d2(format, info.width, info.height)
    };
    let Ok(copy) = t.host.texture(&desc) else { return };
    l.list.copy_texture_region(src, 0, 0, [0; 3], size, &copy, 0, 0, [0; 3]);
    t.flow_snaps.push((FLOW_SEQ.load(Ordering::Relaxed), what, copy, info.format, size));
}

/// Bracket the first captured dispatch of each requested compute hash, including one indirect
/// record, with at most four level-0 UAV copies on each side. `CopyTexture` commands split the
/// host's compute batches into separate blit / compute / blit passes, so no copy is encoded
/// inside a compute encoder that still binds the source as a UAV.
fn flow_snap_compute(
    t: &mut MetalTitle,
    l: &mut MetalList,
    entries: Option<&[(u8, usize)]>,
    has_work: bool,
    encode: impl FnOnce(&mut MetalList) -> Result<(), String>,
) -> Result<(), String> {
    let Some(hash) = flow_snap_compute_hash(l.pipeline) else { return encode(l) };
    if !has_work {
        tracing::info!(hash, state = "zero groups", "flow: snapshot dispatch was not encoded");
        return encode(l);
    }
    let views = t.host.root_views(l.list.compute_args(), entries);
    let mut sources = Vec::new();
    let textures: Vec<_> = flow_uav_textures(&views).into_iter().filter_map(|(name, named)| {
        let src = t.texture_of(named.key).or_else(|| t.host.texture_at(named.key))?;
        let (_, info) = flow_texture_info(t, named)?;
        let format = super::descriptors::format(info.format)?;
        if !flow_snap_copyable(format, [info.width, info.height, info.depth]) || sources.iter().any(|s| Rc::ptr_eq(s, &src)) {
            return None;
        }
        sources.push(src.clone());
        Some((name, info, src))
    }).take(4).collect();
    let start = t.flow_snaps.len();
    for (name, info, src) in &textures {
        flow_snap_copy(t, l, src, *info, format!("before compute {hash} {name}"));
    }
    let result = encode(l);
    if let Err(error) = &result {
        // The diagnostic copies stay ordered in the list, but are not reported as a dispatch.
        t.flow_snaps.truncate(start);
        tracing::info!(hash, state = "refused", %error, "flow: snapshot dispatch was not encoded");
    } else {
        for (name, info, src) in &textures {
            flow_snap_copy(t, l, src, *info, format!("after compute {hash} {name}"));
        }
    }
    result
}

/// The draws `BAREMETAL_TRACE_FLOW_SNAP` copies the target after: the numbers `list` names (from
/// 1, at most 16 of them), or the 1st, 30th, 60th, 90th and 120th.
fn snap_draws(list: Option<&str>) -> Vec<u32> {
    let named: Vec<u32> =
        list.map(|v| v.split(',').filter_map(|n| n.trim().parse().ok()).filter(|&n| n > 0).take(16).collect()).unwrap_or_default();
    if named.is_empty() { vec![1, 30, 60, 90, 120] } else { named }
}

fn flow_seq(mesh: bool, record: Option<u64>) -> u32 {
    let seq = FLOW_SEQ.fetch_add(1, Ordering::Relaxed);
    if let Some(r) = record {
        FLOW_RECORDS.lock().unwrap_or_else(|e| e.into_inner()).push((seq, mesh, r));
    }
    seq
}

/// The captured records as title memory has them `after` presents after the capture ended:
/// what the GPU wrote there, where the GPU writes them. One line per compute record, and the
/// mesh records as counts (asking for no groups, asking for some, unreadable) with the sequence
/// numbers of up to 400 that ask for some.
fn flow_late(after: u32) {
    let records = FLOW_RECORDS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (mut none, mut some, mut unread, mut groups) = (0u32, Vec::new(), 0u32, 0u64);
    let mut persistent = (0u32, 0u32);
    for (seq, mesh, at) in records {
        let now = flow_words(at);
        if !mesh {
            tracing::info!(after, seq, record = format!("{at:#x}"), ?now, "flow: late compute record");
            continue;
        }
        // Records in the title's persistent buffers (the high pools here) still hold what the
        // GPU wrote; per-frame memory may have been reused by now.
        if at >= 0xa_0000_0000 {
            match now {
                Some(g) if !g.contains(&0) => persistent.1 += 1,
                Some(_) => persistent.0 += 1,
                None => {}
            }
        }
        match now {
            None => unread += 1,
            Some(g) if g.contains(&0) => none += 1,
            Some(g) => {
                groups += g.iter().map(|&x| u64::from(x)).product::<u64>();
                some.push((seq, g[0]));
            }
        }
    }
    some.truncate(400);
    tracing::info!(after, none, some = some.len(), unread, persistent_none = persistent.0, persistent_some = persistent.1, groups, with_groups = ?some, "flow: late mesh records");
}

/// Whether the flow capture may start, its seconds gone by: with `BAREMETAL_TRACE_FLOW_WHEN=<file>`,
/// once that file exists, so a person playing can start it at a moment of play (#133's dark
/// picture comes after minutes of play, at no fixed time).
fn flow_due(when: Option<&std::path::Path>) -> bool {
    when.is_none_or(std::path::Path::exists)
}
#[cfg(test)]
#[test]
fn flow_capture_waits_for_its_file_when_given_one() {
    let file = std::env::temp_dir().join(format!("baremetal-flow-when-{}", std::process::id()));
    let _ = std::fs::remove_file(&file);
    assert!(flow_due(None));
    assert!(!flow_due(Some(&file)));
    std::fs::write(&file, b"").unwrap();
    assert!(flow_due(Some(&file)));
    let _ = std::fs::remove_file(&file);
}

/// At a present: starts and stops the capture.
fn flow_present() {
    use std::sync::atomic::AtomicU32;
    static OPTIONS: OnceLock<Option<(u64, u32)>> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LEFT: AtomicU32 = AtomicU32::new(u32::MAX);
    let Some((after, frames)) = *OPTIONS.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_FLOW").ok()?;
        let mut parts = v.split(',');
        let after = parts.next()?.parse().ok()?;
        Some((after, parts.next().and_then(|f| f.parse().ok()).unwrap_or(2)))
    }) else {
        return;
    };
    if START.get_or_init(std::time::Instant::now).elapsed().as_secs() < after {
        return;
    }
    // `BAREMETAL_TRACE_FLOW_WHEN=<file>`: the capture also waits for that file (removed as it starts).
    static WHEN: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let when = WHEN.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_FLOW_WHEN").map(Into::into)).as_deref();
    match LEFT.load(Ordering::Relaxed) {
        u32::MAX if !flow_due(when) => {}
        u32::MAX => {
            if let Some(file) = when {
                let _ = std::fs::remove_file(file);
            }
            LEFT.store(frames, Ordering::Relaxed);
            FLOW_ON.store(true, Ordering::Relaxed);
            tracing::info!("flow: capture starts");
        }
        0 => {
            // The presents after the capture: the records again, three times.
            static AFTER: AtomicU32 = AtomicU32::new(0);
            let after = AFTER.fetch_add(1, Ordering::Relaxed) + 1;
            if after <= 3 {
                flow_late(after);
                flow_late_snapshots(after);
                flow_late_textures(after);
                flow_late_draw_textures(after);
            }
        }
        n => {
            LEFT.store(n - 1, Ordering::Relaxed);
            tracing::info!(left = n - 1, "flow: present");
            if n == 1 {
                FLOW_ON.store(false, Ordering::Relaxed);
            }
        }
    }
}

fn flow_words(at: u64) -> Option<[u32; 3]> {
    let mut b = [0u8; 12];
    super::safe_read(at as *const u8, &mut b).then(|| [0, 4, 8].map(|i| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])))
}

/// Record pages as the GPU has them when the captured mesh work reads them. The values of
/// persistent record buffers read from the CPU say little: the title's reset pass and its
/// cullers rewrite them every frame, and the GPU runs behind the recording. So the first time a
/// captured mesh execution takes a record from a 64 KiB page for a set of targets, a GPU copy of
/// the page into memory of the host's own is recorded just before it, in order with the cullers
/// that wrote it; [`flow_late_snapshots`] reads the copies.
struct FlowSnapshots {
    /// The copies' memory (a pool of its own in the pool table, shown at its host address).
    base: usize,
    /// `(sequence number of the mesh execution, title page, targets, first target)` per slot.
    taken: Vec<(u32, u64, usize, usize)>,
    seen: std::collections::HashSet<(u64, Vec<usize>)>,
}

const FLOW_SNAPSHOT_SLOTS: usize = 128;
const FLOW_PAGE: usize = 1 << 16;
static FLOW_SNAPSHOTS: Mutex<Option<FlowSnapshots>> = Mutex::new(None);

/// Records the copy of `records`' page for `targets` if this capture has none yet.
fn flow_snapshot(l: &mut MetalList, seq: u32, records: u64) {
    use super::memory::{PoolInfo, PoolObserver};
    let mut guard = FLOW_SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let len = FLOW_SNAPSHOT_SLOTS * FLOW_PAGE;
        let Some(region) = baremetal_metal::mem::Region::new(len, None) else { return };
        let base = region.ptr as usize;
        // Kept for the run: the GPU writes it.
        std::mem::forget(region);
        let info = PoolInfo { id: usize::MAX - 0xF10, base, len, memory_entry: None };
        pools().pool_created(&info);
        pools().mapped(base, len, &info, 0);
        *guard = Some(FlowSnapshots { base, taken: Vec::new(), seen: Default::default() });
    }
    let snaps = guard.as_mut().expect("made above");
    let page = records & !(FLOW_PAGE as u64 - 1);
    if snaps.taken.len() >= FLOW_SNAPSHOT_SLOTS || !snaps.seen.insert((page, l.target_keys.clone())) {
        return;
    }
    let slot = snaps.taken.len();
    snaps.taken.push((seq, page, l.target_keys.len(), l.target_keys.first().copied().unwrap_or(0)));
    l.list.copy_buffer_region((snaps.base + slot * FLOW_PAGE) as u64, page, FLOW_PAGE);
}

/// The snapshot pages: for each, the captured mesh records in it from its execution on (up to
/// the next snapshot of the same page), how many ask for groups, and the first of those.
fn flow_late_snapshots(after: u32) {
    let guard = FLOW_SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(snaps) = guard.as_ref() else { return };
    let records = FLOW_RECORDS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (slot, &(seq, page, targets, first)) in snaps.taken.iter().enumerate() {
        let until = snaps.taken[slot + 1..].iter().find(|s| s.1 == page).map_or(u32::MAX, |s| s.0);
        let (mut n, mut some, mut groups, mut list) = (0u32, 0u32, 0u64, Vec::new());
        for &(rseq, mesh, at) in &records {
            if !mesh || rseq < seq || rseq >= until || at & !(FLOW_PAGE as u64 - 1) != page {
                continue;
            }
            n += 1;
            let copy = snaps.base + slot * FLOW_PAGE + (at - page) as usize;
            if (at - page) as usize + 12 > FLOW_PAGE {
                continue;
            }
            // SAFETY: inside the snapshot memory, which is never unmapped.
            let g: [u32; 3] = unsafe { (copy as *const [u32; 3]).read_unaligned() };
            if !g.contains(&0) {
                some += 1;
                groups = groups.saturating_add(g.iter().map(|&x| u64::from(x)).fold(1u64, u64::saturating_mul));
                if list.len() < 40 {
                    list.push((rseq, g[0]));
                }
            }
        }
        tracing::info!(after, slot, seq, page = format!("{page:#x}"), targets, first_target = format!("{first:#x}"), records = n, with_groups = some, groups, first = ?list, "flow: record page as the GPU had it");
    }
}

fn trace_flow_mesh(this: This, records: u64, stride: u32, max: u32) {
    if !flow_capturing() {
        return;
    }
    with_list(this, |t, l| {
        let hashes = stage_hashes(l.pipeline);
        let (root, binding) = l.list.graphics_args();
        let entries: Option<Vec<(u8, usize)>> = binding.map(|b| {
            b.table_entries.iter().chain(b.ps.iter().flat_map(|ps| &ps.table_entries)).copied().collect()
        });
        let views = t.host.root_views(root, entries.as_deref());
        let targets: Vec<String> = l.target_keys.iter().map(|k| format!("{k:#x}")).collect();
        let seq = flow_seq(true, Some(records));
        flow_snapshot(l, seq, records);
        // The pipeline's depth and stencil state, the first time the capture meets it.
        static STATES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let new = {
            let mut seen = STATES.lock().unwrap_or_else(|e| e.into_inner());
            !seen.contains(&l.pipeline) && {
                seen.push(l.pipeline);
                true
            }
        };
        if new && let Some((_, Some(g))) = crate::pipeline::native_stages(l.pipeline as This) {
            tracing::info!(seq, pipeline = ?hashes, depth = ?g.depth_test(), stencil = ?g.stencil(), color = ?g.color_state(), "flow: mesh pipeline state");
        }
        tracing::info!(seq, pipeline = ?hashes, record = format!("{records:#x}"), stride, max, asked = ?flow_words(records), ?targets, ?views, "flow: mesh");
    });
}

fn trace_flow_compute(t: &MetalTitle, l: &MetalList, entries: Option<&[(u8, usize)]>, state: &str, how: How, record: Option<u64>) {
    if !flow_capturing() {
        return;
    }
    // Logged as text, as before the tag (#15).
    let how = &*how.to_string();
    let hashes = stage_hashes(l.pipeline);
    let views = t.host.root_views(l.list.compute_args(), entries);
    flow_note_textures(&views);
    // `BAREMETAL_TRACE_FLOW_TEXTURES=<hash>,...`: every texture these shaders name is read back
    // with the draws' ("flow: late draw texture").
    static NOTE: OnceLock<Vec<String>> = OnceLock::new();
    let note = NOTE.get_or_init(|| std::env::var("BAREMETAL_TRACE_FLOW_TEXTURES").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default());
    if hashes.iter().any(|h| note.iter().any(|d| h.ends_with(d.as_str()))) {
        let mut seen = FLOW_DRAW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        for (_, texture) in views.iter().filter_map(|v| flow_texture_view(v)) {
            if !seen.iter().any(|t| t.key == texture.key) && seen.len() < 400 {
                seen.push(texture);
            }
        }
    }
    flow_buffer_words(&hashes, &views, 0x200);
    let seq = flow_seq(false, record);
    tracing::info!(seq, shader = ?hashes, state, how, record = record.map(|r| format!("{r:#x}")), asked = ?record.and_then(flow_words), ?views, "flow: compute");
}

/// A dispatch dropped for want of a host compute pipeline; with `BAREMETAL_TRACE_TARGETS`, counted
/// by its shader, `how` (group counts, or indirect) and the textures its tables hold as
/// unordered-access views (what it may have written) for the frame line.
fn dropped_dispatch(t: &MetalTitle, l: &mut MetalList, how: How, record: Option<u64>, p: &Pipe<Metal>) {
    dropped_for("a dispatch without a host compute pipeline", refused_why(p));
    trace_flow_compute(t, l, None, "dropped", how, record);
    if pass_on() {
        pass_note(t, l, &format!("dispatch {how}"), "a dispatch without a host compute pipeline", true, 1);
    }
    trace_record_dispatch(t, l, "dropped");
    if tracing_targets() {
        let uavs: Vec<String> = t
            .host
            .table_uav_textures(l.list.compute_args())
            .into_iter()
            .map(|r| {
                let i = crate::resource::texture_info(r as This);
                let (f, w, h) = i.map_or((0, 0, 0), |i| (i.format, i.width, i.height));
                format!("{r:#x} fmt {f} {w}x{h}")
            })
            .collect();
        trace_drop_pipe(format!("{:?} {how} uavs {uavs:?}", stage_hashes(l.pipeline)), 1);
    }
}

/// Why `p`, not a compute pipeline, runs no dispatch.
fn refused_why(p: &Pipe<Metal>) -> &'static str {
    match p {
        Pipe::Refused(why) => why,
        Pipe::Compute(_) => "",
        _ => "a graphics pipeline",
    }
}

/// `BAREMETAL_TRACE_RECTS=1`: the first 16 indexed rectangle-list draws the host drops, with
/// their shaders, targets, arguments (`how`) and the first 12 indices from `first` as title memory
/// holds them now. Off unless set.
fn trace_rect_drop(l: &MetalList, first: u32, how: &str) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !env_set!("BAREMETAL_TRACE_RECTS") || N.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let indices = l.list.index_buffer().map(|(at, size, wide)| {
        let width = if wide { 4 } else { 2 };
        let at = at + u64::from(first) * width;
        let bytes = super::textures::read_memory(at as *const u8, (12 * width) as usize);
        let ix: Vec<u32> = bytes
            .chunks_exact(width as usize)
            .map(|c| if wide { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) } else { u32::from(u16::from_le_bytes([c[0], c[1]])) })
            .collect();
        format!("{at:#x} size {size} wide {wide} first {ix:?}")
    });
    tracing::info!(shaders = ?stage_hashes(l.pipeline), targets = ?l.targets, how, ?indices, "dropped indexed rectangle list");
}

/// Whether the bound index buffer holds one rectangle, its 3 to 5 indices counting up from 0: an
/// indexed rectangle list of it is instances of that rectangle (`DrawCall::InstancedRect`).
/// Guess: the title's instanced tiles bind an 8-byte buffer of `[0, 1, 2, 3]`; a larger buffer
/// would need the vertex program to read its indices, and stays dropped.
pub(super) fn one_rect_indices(l: &MetalList) -> bool {
    let Some((at, size, wide)) = l.list.index_buffer() else { return false };
    let width = if wide { 4 } else { 2 };
    if !(3..=5).contains(&(size / width)) {
        return false;
    }
    // Keep reading the advertised range, including a possible partial final index.
    // Five 32-bit indices and up to three trailing bytes are the largest accepted range.
    let mut storage = [0u8; 5 * 4 + 3];
    let bytes = &mut storage[..size as usize];
    super::safe_read(at as *const u8, bytes) && super::state::one_rect(bytes, wide)
}

#[test]
fn rectangle_index_probe_accepts_only_a_small_sequential_buffer() {
    let mut list = MetalList::default();
    assert!(!one_rect_indices(&list));

    let narrow = [0u8, 0, 1, 0, 2, 0];
    list.list.set_index_buffer_sized(narrow.as_ptr() as u64, narrow.len() as u32, false);
    assert!(one_rect_indices(&list));

    // Preserve the behavior for a readable but incomplete trailing index.
    let wide = [0u8, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 9, 9, 9];
    list.list.set_index_buffer_sized(wide.as_ptr() as u64, wide.len() as u32, true);
    assert!(one_rect_indices(&list));

    list.list.set_index_buffer_sized(wide.as_ptr() as u64, 24, true);
    assert!(!one_rect_indices(&list));
    list.list.set_index_buffer_sized(u64::MAX, 12, true);
    assert!(!one_rect_indices(&list));
}


/// The stages of title pipeline `pipeline` with their shader hashes (for traces).
fn stage_hashes(pipeline: usize) -> Vec<String> {
    crate::pipeline::native_stages(pipeline as This)
        .map(|(stages, _)| stages.iter().map(|(s, sh)| format!("{s} {}", sh.hash)).collect())
        .unwrap_or_default()
}

fn skipped_pipeline_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        crate::pipeline::parse_skip_hashes(&std::env::var("BAREMETAL_SKIP_PIPELINES").unwrap_or_default())
    })
}

fn has_skipped_pipelines() -> bool {
    !skipped_pipeline_hashes().is_empty()
}

/// `BAREMETAL_SKIP_PIPELINES=<hash>[,<hash>...]` (debugging): whether title pipeline `pipeline`
/// has a shader of one of the listed 16-digit hashes, so that its draws and dispatches are
/// dropped (to see which work makes a fault in the picture). Read once; off when unset.
pub(super) fn skipped_pipeline(pipeline: usize) -> bool {
    let hashes = skipped_pipeline_hashes();
    !hashes.is_empty() && crate::pipeline::has_any_hash(pipeline as This, hashes)
}

/// A dispatch of a pipeline `BAREMETAL_SKIP_PIPELINES` lists: counted as dropped and noted in the
/// pass trace. Returns whether it was skipped.
fn skipped_dispatch(t: &MetalTitle, l: &mut MetalList, how: How) -> bool {
    if !skipped_pipeline(l.pipeline) {
        return false;
    }
    dropped("a dispatch skipped by BAREMETAL_SKIP_PIPELINES");
    if pass_on() {
        pass_note(t, l, &format!("dispatch {how}"), "skipped by BAREMETAL_SKIP_PIPELINES", true, 1);
    }
    true
}

/// `DispatchX` with thread counts (`crate::list::dispatch_x`). Without the translation for
/// them it is dropped: run as group counts, its lanes past the counts would write over memory
/// that is not theirs.
pub(crate) fn dispatch_threads(this: This, threads: [u32; 3]) {
    if super::list_local::try_dispatch_threads(this, threads) {
        return;
    }
    let how = How::Threads(threads);
    with_compute_dispatch(this, 1, how, ComputeDispatch::Threads, ComputeDispatch::translate, |t, l, pso, _| {
        match pso {
            Pipe::Compute(pso) => {
                let previous_len = l.list.cmds_len();
                if pass_on() {
                    pass_note(t, l, &format!("dispatch-threads{threads:?}"), "ran", true, 1);
                }
                if flow_capturing() {
                    trace_flow_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), "encoded", how, None);
                }
                l.list.set_compute_pipeline(&pso);
                if let Err(e) = flow_snap_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), !threads.contains(&0), |l| l.list.dispatch_threads(threads)) {
                    tracing::warn!(error = %e, "dispatch of thread counts");
                }
                super::ic_trace::after(t, l, &pso);
                super::ambient::after(l, previous_len, Some(&pso), threads.contains(&0));
            }
            p => {
                dropped_for("a dispatch of thread counts without a host compute pipeline", refused_why(&p));
                if pass_on() {
                    pass_note(t, l, &format!("dispatch-threads{threads:?}"), "a dispatch of thread counts without a host compute pipeline", true, 1);
                }
                flow_snap_compute_missed(l, if matches!(p, Pipe::Refused(_)) { "refused" } else { "dropped" });
            }
        }
    });
}

/// `IASetPrimitiveTopology`.
pub(crate) fn topology(this: This, topology: u32) {
    with_plain_list(this, |l| l.topology = topology);
}

/// `RSSetViewports`: the first one.
pub(crate) fn viewports(this: This, first: Option<[f32; 6]>) {
    if tracing_targets() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(?first, "viewport set");
        }
    }
    with_plain_list(this, |l| {
        l.list.set_viewport(first.map(|v| baremetal_backend::resources::Viewport {
            x: v[0],
            y: v[1],
            width: v[2],
            height: v[3],
            min_depth: v[4],
            max_depth: v[5],
        }))
    });
}

/// `RSSetScissorRects`: the first one (left, top, right, bottom).
pub(crate) fn scissors(this: This, first: Option<[i32; 4]>) {
    with_plain_list(this, |l| l.list.set_scissor(first));
}

pub(crate) fn blend_factor(this: This, factor: Option<[f32; 4]>) {
    with_plain_list(this, |l| l.list.set_blend_factor(factor.unwrap_or([1.0; 4])));
}

pub(crate) fn stencil_ref(this: This, reference: u32) {
    with_plain_list(this, |l| l.list.set_stencil_ref(reference));
}

pub(crate) fn sample_mask(this: This, mask: u64) {
    if super::shaders::sample_mask_on() {
        with_plain_list(this, |l| l.list.set_sample_mask(mask));
    }
}

/// `IASetIndexBuffer`: the buffer's address, byte size, and whether its indices are 32 bits.
pub(crate) fn index_buffer(this: This, view: Option<(u64, u32, bool)>) {
    with_plain_list(this, |l| match view {
        Some((address, size, wide)) => l.list.set_index_buffer_sized(address, size, wide),
        None => l.list.clear_index_buffer(),
    });
}

/// Title ABI for `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
pub(crate) struct VertexBufferView {
    address: u64,
    size: u32,
    stride: u32,
}

pub(crate) fn vertex_buffers(this: This, start: u32, count: u32, views: &[VertexBufferView]) {
    with_plain_list(this, |l| {
        let fast_vb = super::list_local::enabled();
        for i in 0..count as usize {
            let slot = start as usize + i;
            let (address, size, stride) = match views.get(i) {
                Some(v) if v.address != 0 && v.size != 0 => (v.address, v.size, v.stride),
                _ => (0, 0, 0),
            };
            if fast_vb {
                super::list_local::set_vertex_buffer(l, slot, address, size);
            } else {
                l.list.set_vertex_buffer_sized(slot, address, size);
            }
            if l.strides.len() <= slot {
                l.strides.resize(slot + 1, 0);
            }
            l.strides[slot] = stride;
        }
    });
}

/// The host pipeline of a guessed pipeline for the targets and vertex buffers the list has bound.
fn guess(t: &mut MetalTitle, l: &MetalList, g: &Guessed<Metal>, rect: bool, one: bool) -> Pipe<Metal> {
    let key = (l.strides.clone(), rect);
    if let Some(p) = g.made.borrow().get(&key) {
        super::list_local::publish_guessed_pipe(t, l.pipeline, &l.targets, &l.strides, rect, one, p);
        return p.clone();
    }
    // As in `pipe`: past the frame's budget, a translation not made yet goes to a worker and the
    // draw is dropped this time (nothing is cached; the worker's result is, on disk or in the
    // shader).
    let spent = frame_left().is_zero();
    if rect && !g.vs_source.rect_ready() {
        if offlock_can_defer() && !spent {
            schedule_cold_work(ColdWork::TranslateRect(g.vs_source.clone()));
            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
        }
        if spent {
            let s = g.vs_source.clone();
            put_off(format!("{} rect", s.hash), move || { let _ = s.native_rect(); });
            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
        }
    }
    let rect_vs = if rect {
        match g.vs_source.native_rect() {
            Ok(h) => Some(h.clone()),
            Err(e) => {
                t.refused_translation(&g.name, format!("rectangle list: {e}"));
                return Pipe::Refused(why::TRANSLATION);
            }
        }
    } else {
        None
    };
    // Parameters the pixel shader reads and the vertex shader does not write: written (undefined)
    // too, as the converter refuses a pipeline whose fragment inputs the vertex stage lacks.
    let base_vs = rect_vs.as_deref().unwrap_or(&g.vs);
    let extra = g.ps.as_ref().map_or(0, |ps| {
        super::state::texcoords(&ps.dxil, baremetal_shader::FourCC::ISG1)
            & !super::state::texcoords(&base_vs.dxil, baremetal_shader::FourCC::OSG1)
    });
    // Halves the pixel shader reads and the vertex shader's guess left out for room: exported
    // instead of the halves and parameters the pixel shader does not read.
    let reads = g.ps.as_ref().and_then(|ps| {
        let halves = super::state::halves(&ps.dxil, baremetal_shader::FourCC::ISG1);
        (halves & !super::state::halves(&base_vs.dxil, baremetal_shader::FourCC::OSG1) != 0)
            .then(|| (super::state::texcoords(&ps.dxil, baremetal_shader::FourCC::ISG1), halves))
    });
    let widened = if extra != 0 || reads.is_some() {
        let mut copy = [0u8; 32];
        for &(orig, new) in g.ps.as_ref().map_or(&[][..], |ps| &ps.splits[..]) {
            if orig < 32 && new < 32 {
                copy[new as usize] = orig as u8 + 1;
            }
        }
        let translated = if let Some(pre) = take_pretranslated_extra(&g.vs_source, rect, extra, copy, reads) {
            pre
        } else if offlock_can_defer() && !spent {
            schedule_cold_work(ColdWork::TranslateExtra {
                shader: g.vs_source.clone(),
                rect,
                extra,
                copy,
                reads,
            });
            return Pipe::Refused(why::PUT_OFF_TRANSLATION);
        } else {
            if spent && !g.vs_source.extra_cached(rect, extra, copy, reads) {
                let s = g.vs_source.clone();
                put_off(format!("{} {rect} {extra} {copy:?} {reads:?}", s.hash), move || drop(s.translate_extra(rect, extra, copy, reads)));
                return Pipe::Refused(why::PUT_OFF_TRANSLATION);
            }
            g.vs_source.translate_extra(rect, extra, copy, reads)
        };
        match translated {
            Ok(h) => Some(h),
            Err(e) => {
                t.refused_translation(&g.name, format!("extra outputs: {e}"));
                return Pipe::Refused(why::TRANSLATION);
            }
        }
    } else {
        None
    };
    let vs = widened.as_deref().unwrap_or(base_vs);
    let reads = super::state::vertex_inputs(&vs.dxil).unwrap_or_default();
    let state = g.state.for_draw(l.targets.color.clone(), l.targets.depth, l.strides.clone(), &reads, rect);
    t.compile_wait = compile_wait_for(t, &l.targets, None);
    let put_off = t.shaders.put_off;
    let needs_al = vs.view_marks || g.ps.as_deref().is_some_and(|p| p.view_marks);
    let made = if needs_al {
        let prev_wait = t.compile_wait;
        if !frame_spent_by_crash() {
            t.compile_wait = prev_wait.max(std::time::Duration::from_millis(200));
        }
        let made = super::shaders::with_atomic_locks_retry(|| {
            t.render_pipe(vs, g.ps.as_deref(), &state, &g.name)
        });
        t.compile_wait = prev_wait;
        made
    } else {
        t.render_pipe(vs, g.ps.as_deref(), &state, &g.name)
    };
    // Put off, it is asked for again at every draw until Metal has made it: logged once made.
    if t.shaders.put_off == put_off
        && !baremetal_metal::metal::render_compile_wait_pending()
        && !cold_pending()
        && !matches!(made, Pipe::Refused(r) if why::is_put_off(r))
    {
        tracing::info!(name = %g.name, ?reads, targets = ?l.targets, strides = ?l.strides, "guessed pipeline");
        if tracing_targets() {
            tracing::info!(name = %g.name, ?state, depth_test = ?state.depth_test(), stencil = ?state.stencil(), cull = ?state.cull(), color = ?state.color_state(), "guessed pipeline state");
        }
        super::list_local::publish_guessed_pipe(t, l.pipeline, &l.targets, &l.strides, rect, one, &made);
        g.made.borrow_mut().insert(key, made.clone());
    }
    made
}

/// Sets pipeline, topology and bindings. Returns whether the draw uses guessed rectangle strips.
/// `mesh`: the call is a mesh dispatch, which only a mesh pipeline runs (and a draw only a vertex
/// pipeline).
/// `one`: an indexed rectangle-list draw of one rectangle ([`one_rect_indices`]).
fn graphics(t: &mut MetalTitle, l: &mut MetalList, mesh: bool, one: bool, records: u32) -> Option<bool> {
    if !pass_on() {
        return graphics_inner(t, l, mesh, one, records);
    }
    LAST_WHY.with(|w| w.set(""));
    let r = graphics_inner(t, l, mesh, one, records);
    if cold_pending() {
        return None;
    }
    let why = LAST_WHY.with(|w| w.get());
    let out = match r {
        Some(true) => "ran-rect",
        Some(false) => "ran",
        None if why.is_empty() => "dropped: a mesh pipeline without a vertex stage",
        None => why,
    };
    pass_note(t, l, if mesh { "mesh" } else { "draw" }, out, false, 1);
    r
}

/// Presents so far ([`skipped_draw`]).
static PRESENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// `BAREMETAL_SKIP_DRAWS=<16-digit hash>,...` (diagnostics): whether a draw whose pipeline has
/// one of those shaders is dropped; with `BAREMETAL_SKIP_DRAWS_ALTERNATE=1`, only in frames after
/// an even number of presents, so that one run's consecutive frames show the scene with and
/// without them.
fn skipped_draw(pipeline: usize) -> bool {
    skipping().is_some_and(|hashes| {
        stage_hashes(pipeline).iter().any(|s| s.split(' ').nth(1).is_some_and(|h| hashes.iter().any(|x| x == h)))
    })
}

/// `BAREMETAL_TRACE_ROOT_MEMORY=<hash>,...` (diagnostics): for the first 400 draws whose pipeline
/// has one of those shaders, each root view's title address and how much title memory after it
/// the host's pools map: the bytes in one pool from the address (`mapped`, up to 16 MiB), and the
/// 64 KiB pages of the 16 MiB from the address's page that no pool maps (`unmapped`, with the first
/// eight as page offsets). A program that reads title memory through the page table reads 0 there.
fn trace_root_memory(t: &MetalTitle, l: &MetalList) {
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(names) = root_traced(l.pipeline) else { return };
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    if n >= 400 {
        return;
    }
    const SPAN: u64 = 16 << 20;
    let memory = t.host.memory();
    for (slot, address) in l.list.graphics_root_views() {
        let mapped = root_mapped(|len| memory.resolve(address, len).is_some(), SPAN);
        let page = address & !0xFFFF;
        let unmapped: Vec<u64> = (0..SPAN >> 16).map(|k| page + (k << 16)).filter(|&p| memory.resolve(p, 1).is_none()).collect();
        let first: Vec<String> = unmapped.iter().take(8).map(|p| format!("+{:#x}", p - page)).collect();
        tracing::info!(draw = n, present = PRESENTS.load(Ordering::Relaxed), shaders = ?names, slot, address = format!("{address:#x}"), mapped, unmapped = unmapped.len(), first = ?first, "root view memory");
    }
}

/// `BAREMETAL_TRACE_ROOT_MEMORY` for the first 400 direct dispatches of those programs: the compute
/// root as the title set it (`compute root`, a line a parameter): constants as they are, a table's
/// first entry, and for a root view its title address, whether a pool maps what was read and its
/// first 256 bytes (128, 64 or 32 near the end of a mapping: `root_words`) as title memory holds
/// them when the dispatch is recorded (the GPU reads them later). A program handed title addresses in root views (the ray-tracing structure builder's)
/// names no view the pass trace can list: this is where its buffers and counts show.
fn trace_compute_root(t: &MetalTitle, l: &MetalList, groups: [u32; 3]) {
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(names) = root_traced(l.pipeline) else { return };
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    if n >= 400 {
        return;
    }
    let memory = t.host.memory();
    for (slot, root) in l.list.compute_args().iter().enumerate() {
        match root {
            Some(super::list::Root::Constants(c)) => {
                let constants: Vec<String> = c.iter().map(|w| format!("{w:08x}")).collect();
                tracing::info!(dispatch = n, shaders = ?names, ?groups, slot, ?constants, "compute root");
            }
            Some(super::list::Root::View(address)) => {
                let (read, head) = super::root_words::view_words(*address);
                tracing::info!(dispatch = n, shaders = ?names, ?groups, slot, address = format!("{address:#x}"), mapped = memory.resolve(*address, head.len() as u64 * 4).is_some(), read, ?head, "compute root");
            }
            Some(super::list::Root::Table(_, index)) => tracing::info!(dispatch = n, shaders = ?names, ?groups, slot, table = index, "compute root"),
            None => {}
        }
    }
}

/// The stage names of `pipeline` when it has a shader `BAREMETAL_TRACE_ROOT_MEMORY` names.
fn root_traced(pipeline: usize) -> Option<Vec<String>> {
    let hashes = root_trace_hashes();
    if hashes.is_empty() {
        return None;
    }
    let names = stage_hashes(pipeline);
    names.iter().any(|s| s.split(' ').nth(1).is_some_and(|h| hashes.iter().any(|x| x == h))).then_some(names)
}

fn root_trace_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| skip_hashes(&std::env::var("BAREMETAL_TRACE_ROOT_MEMORY").unwrap_or_default()))
}

/// `BAREMETAL_TRACE_ROOT_MEMORY` also logs the first 400 draws' arguments of those pipelines
/// (`draw arguments`): a guessed vertex program that splits `SV_VertexID` itself depends on the
/// first vertex and instance.
fn trace_draw_arguments(l: &MetalList, args: [i64; 5]) {
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(names) = root_traced(l.pipeline) else { return };
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    if n < 400 {
        let [count, instances, first, base, first_instance] = args;
        tracing::info!(draw = n, shaders = ?names, count, instances, first, base, first_instance, "draw arguments");
    }
}

/// The largest length up to `most` (to 4 KiB) for which `covered(len)` holds, `covered` holding
/// for every length below one it holds for; 0 when it does not hold for 1 byte.
fn root_mapped(covered: impl Fn(u64) -> bool, most: u64) -> u64 {
    if !covered(1) {
        return 0;
    }
    if covered(most) {
        return most;
    }
    let (mut lo, mut hi) = (1, most);
    while hi - lo > 4096 {
        let mid = lo + (hi - lo) / 2;
        if covered(mid) { lo = mid } else { hi = mid }
    }
    lo
}

/// The hashes `BAREMETAL_SKIP_DRAWS` names when this frame's draws of them are dropped.
fn skipping() -> Option<&'static [String]> {
    static SKIP: OnceLock<(Vec<String>, bool)> = OnceLock::new();
    let (hashes, alternate) = SKIP.get_or_init(|| {
        let v = std::env::var("BAREMETAL_SKIP_DRAWS").unwrap_or_default();
        (skip_hashes(&v), env_set!("BAREMETAL_SKIP_DRAWS_ALTERNATE"))
    });
    (!hashes.is_empty() && (!alternate || PRESENTS.load(Ordering::Relaxed) % 2 == 0)).then_some(&hashes[..])
}

/// The 16-digit hex hashes of a comma list, lower case; anything else is left out.
fn skip_hashes(v: &str) -> Vec<String> {
    v.split(',')
        .map(str::trim)
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .collect()
}

/// What a cold graphics pipeline lookup asks of its caller, which then records again with the
/// title and list locks released (#202): translate the pipeline's shaders (including rectangle,
/// integer-target, and extra-output variants), or wait for Metal's compile thread.
enum ColdWork {
    Translate(Vec<Arc<crate::pipeline::Shader>>),
    TranslateAtomicLocks(Arc<crate::pipeline::Shader>),
    TranslateRect(Arc<crate::pipeline::Shader>),
    TranslateRectAtomicLocks(Arc<crate::pipeline::Shader>),
    TranslateTargets(Arc<crate::pipeline::Shader>, u8),
    TranslateTargetsAtomicLocks(Arc<crate::pipeline::Shader>, u8),
    LinkAtomicLocks(Arc<crate::pipeline::Shader>, Option<Arc<crate::pipeline::Shader>>),
    TranslateExtra {
        shader: Arc<crate::pipeline::Shader>,
        rect: bool,
        extra: u32,
        copy: [u8; 32],
        reads: Option<(u32, u64)>,
    },
    Compile(baremetal_metal::metal::RenderCompileWait),
}

enum Pretranslated {
    Targets {
        shader: usize,
        integer: u8,
        result: Result<Arc<baremetal_shader::emit::HostShader>, String>,
    },
    TargetsAtomicLocks {
        shader: usize,
        integer: u8,
        result: Result<Arc<baremetal_shader::emit::HostShader>, String>,
    },
    RectAtomicLocks {
        shader: usize,
        result: Result<Arc<baremetal_shader::emit::HostShader>, String>,
    },
    Extra {
        shader: usize,
        rect: bool,
        extra: u32,
        copy: [u8; 32],
        reads: Option<(u32, u64)>,
        result: Result<Arc<baremetal_shader::emit::HostShader>, String>,
    },
}

thread_local! {
    static COLD_WORK: std::cell::RefCell<Option<ColdWork>> = const { std::cell::RefCell::new(None) };
    /// Single-slot handoff of an off-lock `translate_targets`/`translate_extra` result into the
    /// immediately following retry round under `TITLE`.
    static PRETRANSLATED: std::cell::RefCell<Option<Pretranslated>> = const { std::cell::RefCell::new(None) };
    /// True while inside an off-lock-capable retry loop (`with_list_cold` or `dispatch_mesh_from`).
    static OFFLOCK_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set for the last round of [`with_list_cold`]: the lookup waits under the lock, as it did
    /// before the off-lock path, so the draw is not dropped.
    static COLD_INLINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn cold_pending() -> bool {
    COLD_WORK.with_borrow(|w| w.is_some())
}

fn offlock_can_defer() -> bool {
    OFFLOCK_ACTIVE.get() && render_offlock()
}

fn schedule_cold_work(work: ColdWork) {
    COLD_WORK.with_borrow_mut(|w| *w = Some(work));
}

fn take_pretranslated_targets(
    shader: &Arc<crate::pipeline::Shader>,
    integer: u8,
) -> Option<Result<Arc<baremetal_shader::emit::HostShader>, String>> {
    let key = Arc::as_ptr(shader) as usize;
    PRETRANSLATED.with_borrow_mut(|slot| match slot.as_ref() {
        Some(Pretranslated::Targets { shader: s, integer: i, .. }) if *s == key && *i == integer => {
            let Some(Pretranslated::Targets { result, .. }) = slot.take() else { unreachable!() };
            Some(result)
        }
        _ => None,
    })
}

fn take_pretranslated_targets_atomic_locks(
    shader: &Arc<crate::pipeline::Shader>,
    integer: u8,
) -> Option<Result<Arc<baremetal_shader::emit::HostShader>, String>> {
    let key = Arc::as_ptr(shader) as usize;
    PRETRANSLATED.with_borrow_mut(|slot| match slot.as_ref() {
        Some(Pretranslated::TargetsAtomicLocks { shader: s, integer: i, .. }) if *s == key && *i == integer => {
            let Some(Pretranslated::TargetsAtomicLocks { result, .. }) = slot.take() else { unreachable!() };
            Some(result)
        }
        _ => None,
    })
}

fn take_pretranslated_rect_atomic_locks(
    shader: &Arc<crate::pipeline::Shader>,
) -> Option<Result<Arc<baremetal_shader::emit::HostShader>, String>> {
    let key = Arc::as_ptr(shader) as usize;
    PRETRANSLATED.with_borrow_mut(|slot| match slot.as_ref() {
        Some(Pretranslated::RectAtomicLocks { shader: s, .. }) if *s == key => {
            let Some(Pretranslated::RectAtomicLocks { result, .. }) = slot.take() else { unreachable!() };
            Some(result)
        }
        _ => None,
    })
}

fn take_pretranslated_extra(
    shader: &Arc<crate::pipeline::Shader>,
    rect: bool,
    extra: u32,
    copy: [u8; 32],
    reads: Option<(u32, u64)>,
) -> Option<Result<Arc<baremetal_shader::emit::HostShader>, String>> {
    let key = Arc::as_ptr(shader) as usize;
    PRETRANSLATED.with_borrow_mut(|slot| match slot.as_ref() {
        Some(Pretranslated::Extra { shader: s, rect: r, extra: e, copy: c, reads: rd, .. })
            if *s == key && *r == rect && *e == extra && *c == copy && *rd == reads =>
        {
            let Some(Pretranslated::Extra { result, .. }) = slot.take() else { unreachable!() };
            Some(result)
        }
        _ => None,
    })
}

/// `BAREMETAL_RENDER_COMPILE_OFFLOCK` (on unless `0`): see [`ColdWork`].
fn render_offlock() -> bool {
    baremetal_metal::metal::render_offlock() && !COLD_INLINE.get()
}

fn run_cold_work(work: ColdWork) {
    let _timed = Timer::counted(Metric::PipeOfflock, Metric::PipeOfflocks);
    match work {
        ColdWork::Translate(shaders) => {
            for shader in shaders {
                let _ = shader.native();
            }
        }
        ColdWork::TranslateAtomicLocks(shader) => {
            let _ = shader.native_with_atomic_locks();
        }
        ColdWork::TranslateRect(shader) => {
            let _ = shader.native_rect();
        }
        ColdWork::TranslateRectAtomicLocks(shader) => {
            let result = shader.translate_rect_with_atomic_locks();
            let key = Arc::as_ptr(&shader) as usize;
            PRETRANSLATED.with_borrow_mut(|p| *p = Some(Pretranslated::RectAtomicLocks { shader: key, result }));
        }
        ColdWork::TranslateTargets(shader, integer) => {
            let result = shader.translate_targets(integer);
            let key = Arc::as_ptr(&shader) as usize;
            PRETRANSLATED.with_borrow_mut(|p| *p = Some(Pretranslated::Targets { shader: key, integer, result }));
        }
        ColdWork::TranslateTargetsAtomicLocks(shader, integer) => {
            let result = shader.translate_targets_with_atomic_locks(integer);
            let key = Arc::as_ptr(&shader) as usize;
            PRETRANSLATED.with_borrow_mut(|p| {
                *p = Some(Pretranslated::TargetsAtomicLocks { shader: key, integer, result });
            });
        }
        ColdWork::LinkAtomicLocks(mesh, pixel) => {
            let _ = mesh.native_linked_with_atomic_locks(pixel.as_deref());
        }
        ColdWork::TranslateExtra { shader, rect, extra, copy, reads } => {
            let result = shader.translate_extra(rect, extra, copy, reads);
            let key = Arc::as_ptr(&shader) as usize;
            PRETRANSLATED.with_borrow_mut(|p| {
                *p = Some(Pretranslated::Extra { shader: key, rect, extra, copy, reads, result });
            });
        }
        ColdWork::Compile(wait) => wait.wait(),
    }
}

/// Runs the off-lock step [`graphics_inner`] left, if any: `true` means record the command again.
/// It holds neither lock. Each step either leaves the next lookup a cache hit or spends the wait
/// the lookup would have made, so a second round is the ordinary path.
fn finish_cold_work() -> bool {
    let Some(work) = COLD_WORK.take() else {
        return false;
    };
    run_cold_work(work);
    true
}

/// Records `record` on list `this` until no cold-pipeline step is left to run unlocked (at most
/// [`COLD_ROUNDS`] times: the last round's lookup is made inline).
fn with_list_cold<R>(this: This, record: impl Fn(&mut MetalTitle, &mut MetalList) -> R) -> Option<R> {
    let _cleanup = Defer(|| {
        OFFLOCK_ACTIVE.set(false);
        COLD_INLINE.set(false);
        COLD_WORK.with_borrow_mut(|w| *w = None);
        PRETRANSLATED.with_borrow_mut(|p| *p = None);
    });
    for _ in 0..COLD_ROUNDS {
        OFFLOCK_ACTIVE.set(true);
        let out = with_list(this, &record);
        OFFLOCK_ACTIVE.set(false);
        if !finish_cold_work() {
            return out;
        }
    }
    COLD_INLINE.set(true);
    let out = with_list(this, &record);
    COLD_INLINE.set(false);
    out
}

const COLD_ROUNDS: usize = 6;

#[test]
fn cold_work_is_taken_once_and_asks_for_one_more_round() {
    assert!(!finish_cold_work());
    COLD_WORK.with_borrow_mut(|w| *w = Some(ColdWork::Translate(Vec::new())));
    assert!(cold_pending());
    assert!(finish_cold_work());
    assert!(!cold_pending() && !finish_cold_work());
}

fn graphics_inner(t: &mut MetalTitle, l: &mut MetalList, mesh: bool, one: bool, records: u32) -> Option<bool> {
    if skipped_pipeline(l.pipeline) {
        dropped("a draw skipped by BAREMETAL_SKIP_PIPELINES");
        trace_drop(l);
        return None;
    }
    if skipped_draw(l.pipeline) {
        dropped("a draw BAREMETAL_SKIP_DRAWS names");
        trace_drop(l);
        return None;
    }
    trace_root_memory(t, l);
    if !l.targets_ready {
        dropped("a draw of a pass whose render targets the host cannot make");
        trace_drop(l);
        return None;
    }
    // Guessed pipelines keep their attribute-based strips. Described pipelines replay the
    // vertex program and complete its outputs; the backend expands their draw arguments.
    let rect = l.topology == 17;
    let targets = l.targets.clone();
    // A pipeline neither cached nor a builder's: its translation and Metal compile wait run
    // with the locks released, and the command is recorded again (callers: `with_list_cold`).
    // `COLD_WORK` empty after a call means the lookup finished (a hit, or made inline).
    let (looked, guessed) = if !mesh && render_offlock() && !crate::pipeline::is_builder(l.pipeline as This) {
        if !rect && !t.pipelines.contains_key(&l.pipeline) && !t.console_pipes.contains_key(&(l.pipeline, targets.clone())) {
            let cold: Vec<_> = crate::pipeline::native_stages(l.pipeline as This)
                .map(|(stages, _)| stages.into_iter().map(|s| s.1).filter(|s| !s.native_ready()).collect())
                .unwrap_or_default();
            // Past the frame budget, offlock still defers translation unlocked so the draw is retried.
            if !cold.is_empty() && (!frame_left().is_zero() || offlock_can_defer()) {
                COLD_WORK.with_borrow_mut(|w| *w = Some(ColdWork::Translate(cold)));
                return None;
            }
        }
        let ((made, guessed), wait) = baremetal_metal::metal::defer_render_compile(|| {
            match pipe(t, l.pipeline, &targets, rect, one) {
                Pipe::Guess(g) => (guess(t, l, &g, rect, one), true),
                p => (p, false),
            }
        });
        if cold_pending() {
            return None;
        }
        if let Some(wait) = wait {
            COLD_WORK.with_borrow_mut(|w| *w = Some(ColdWork::Compile(wait)));
            return None;
        }
        (made, guessed)
    } else {
        match pipe(t, l.pipeline, &targets, rect, one) {
            Pipe::Guess(g) => (guess(t, l, &g, rect, one), true),
            p => (p, false),
        }
    };
    let (made, strip) = match looked {
        Pipe::Skipped => {
            warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            trace_reason("a mesh pipeline");
            trace_drop(l);
            return None;
        }
        // A described pipeline's rectangles with stage-in attributes are strips too.
        p => {
            let strip = if guessed { rect } else { rect && matches!(&p, Pipe::Render(_, Some(b)) if b.rect_strip) };
            (p, strip)
        }
    };
    let Pipe::Render(pso, binding) = made else {
        let reason = match &made {
            Pipe::Refused(reason) => {
                pipeline_trace::record(Work::Draw, Skip::from_reason(reason), records);
                *reason
            }
            Pipe::MeshRefused(_) => {
                pipeline_trace::record(Work::Draw, Skip::Refused, records);
                "a mesh pipeline the host refused"
            }
            Pipe::Compute(_) => "a compute pipeline",
            _ => "a guessed pipeline that made none",
        };
        // Always report the pipeline key; TRACE_TARGETS no longer gates observability.
        trace_drop_pipe(draw_refused_key(&stage_hashes(l.pipeline), reason, &l.targets), records.max(1));
        // Put-off under offlock: defer and retry this recording; do not count as a lost draw.
        if defer_put_off_draw(reason) {
            schedule_cold_work(ColdWork::Translate(Vec::new()));
            return None;
        }
        dropped_for("a draw without a host render pipeline", reason);
        trace_drop(l);
        return None;
    };
    if pso.mesh_threads().is_some() != mesh {
        dropped(if mesh { "a mesh dispatch of a vertex pipeline" } else { "a draw of a mesh pipeline" });
        trace_drop(l);
        return None;
    }
    let topology = if strip {
        Some(baremetal_backend::resources::Topology::TriangleStrip)
    } else if rect && !mesh {
        Some(baremetal_backend::resources::Topology::Rectangles)
    } else if mesh {
        // A mesh shader declares its own topology and ignores the list's.
        Some(baremetal_backend::resources::Topology::Triangles)
    } else {
        super::state::topology(l.topology)
    };
    let Some(topology) = topology else {
        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if l.topology < 64 && SEEN.fetch_or(1 << l.topology, Ordering::Relaxed) >> l.topology & 1 == 0 {
            tracing::warn!(topology = l.topology, "a draw dropped for its primitive topology");
        }
        dropped("a draw of a primitive topology the host does not draw");
        trace_drop(l);
        return None;
    };
    l.list.set_graphics_pipeline(&pso, topology);
    l.list.set_graphics_binding(binding);
    Some(strip)
}

pub(crate) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    RECORDED.fetch_add(1, Ordering::Relaxed);
    if !root_trace_hashes().is_empty() {
        with_list(this, |_, l| trace_draw_arguments(l, [vertices.into(), instances.into(), first.into(), 0, first_instance.into()]));
    }
    if tracing_targets() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let late = START.get_or_init(std::time::Instant::now).elapsed().as_secs() >= 26;
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n < 8 || (late && n % 7 == 0 && n < 4000) {
            with_list(this, |_, l| {
                let mut head = [0u8; 72];
                let at = l.list.vertex_buffer_address(0);
                let ok = at.is_some_and(|a| super::safe_read(a as *const u8, &mut head));
                tracing::info!(vertices, instances, first, topology = l.topology, vb0 = ?at, ok, head = ?head, strides = ?l.strides, formats = ?l.targets, "draw");
            });
        }
    }
    // Debugging: only indexed draws (the content), not the boot passes.
    if env_set!("BAREMETAL_DEBUG_ONLY_INDEXED") {
        return;
    }
    if super::list_local::try_draw_instanced(this, vertices, instances, first, first_instance) {
        return;
    }
    with_list_cold(this, |t, l| {
        let previous_len = l.list.cmds_len();
        let made = graphics(t, l, false, false, 1);
        if cold_pending() {
            return;
        }
        if flow_capturing() {
            trace_flow_draw(t, l, if made.is_some() { "encoded" } else { "dropped" }, &format!("draw vertices {vertices} instances {instances} first {first} first_instance {first_instance}"));
        }
        if let Some(rect) = made {
            if rect && env_set!("BAREMETAL_TRACE_RECTS") {
                static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap();
                if seen.iter().filter(|&&p| p == l.pipeline as usize).count() < 3 {
                    seen.push(l.pipeline as usize);
                    let stride = l.strides.first().copied().unwrap_or(0) as usize;
                    let mut head = vec![0u8; (stride * 3).clamp(12, 192)];
                    let at = l.list.vertex_buffer_address(0).map(|a| a + (first as u64) * stride as u64);
                    let ok = at.is_some_and(|a| super::safe_read(a as *const u8, &mut head));
                    let floats: Vec<f32> = head.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    tracing::info!(pipeline = ?l.pipeline, vertices, first, strides = ?l.strides, ok, ?floats, "rect draw");
                }
            }
            let call = if rect {
                l.list.draw_instanced(4, vertices / 3, 0, first / 3)
            } else {
                l.list.draw_instanced(vertices, instances, first, first_instance)
            };
            match call {
                Ok(()) => {
                    ENCODED.fetch_add(1, Ordering::Relaxed);
                    trace_present_draw(t, l);
                    super::ambient::after(l, previous_len, None, false);
                    l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                }
                Err(e) => tracing::warn!(error = %e, "draw"),
            }
        }
    });
}

/// A direct mesh dispatch (`DispatchMesh`, or `DispatchMeshX` without an argument address): the
/// bound mesh pipeline runs `[x, y, z]` groups, as an indirect one runs its record's (#353). With
/// no mesh pipeline it is dropped for the reason `graphics` gives, and counted in the frame line's
/// `mesh=` as before.

pub(crate) fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    RECORDED.fetch_add(1, Ordering::Relaxed);
    if !root_trace_hashes().is_empty() {
        with_list(this, |_, l| trace_draw_arguments(l, [indices.into(), instances.into(), first.into(), base.into(), first_instance.into()]));
    }
    if super::list_local::try_draw_indexed(this, indices, instances, first, base, first_instance) {
        return;
    }
    with_list_cold(this, |t, l| {
        let previous_len = l.list.cmds_len();
        let one = l.topology == 17 && one_rect_indices(l);
        let made = graphics(t, l, false, one, 1);
        if cold_pending() {
            return;
        }
        if flow_capturing() {
            trace_flow_draw(t, l, if made.is_some() { "encoded" } else { "dropped" }, &format!("indexed indices {indices} instances {instances} first {first} base {base}"));
        }
        if let Some(rect) = made {
            // Instances of the index buffer's one rectangle, as the gate draws an indirect one.
            if one && rect && (3..=5).contains(&indices) && i64::from(first) + i64::from(base) == 0 {
                match l.list.draw_instanced(4, instances, 0, first_instance) {
                    Ok(()) => {
                        ENCODED.fetch_add(1, Ordering::Relaxed);
                        trace_present_draw(t, l);
                        super::ambient::after(l, previous_len, None, false);
                        l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                    }
                    Err(e) => tracing::warn!(error = %e, "indexed rectangle draw"),
                }
                return;
            }
            if rect || l.topology == 17 {
                // Indexed expansion also needs the other two indices, not just a vertex ID.
                trace_rect_drop(l, first, &format!("direct indices {indices} instances {instances} first {first} base {base} first_instance {first_instance}"));
                dropped("an indexed rectangle-list draw");
                if pass_on() {
                    pass_note_op(l, "DROPPED-indexed-rect-list", None, None);
                }
                trace_drop(l);
                return;
            }
            match l.list.draw_indexed_instanced(indices, instances, first, base, first_instance) {
                Ok(()) => {
                    ENCODED.fetch_add(1, Ordering::Relaxed);
                    trace_present_draw(t, l);
                    super::ambient::after(l, previous_len, None, false);
                    l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                }
                Err(e) => tracing::warn!(error = %e, "indexed draw"),
            }
        }
    });
}

/// `ExecuteIndirect` of a single-command signature: `max` draws or dispatches, record `i` at title
/// address `records + i * stride`, each read on the GPU; with a count buffer at title address
/// `count`, record `i` runs only if `i` is below the count, also read on the GPU (D3D12 runs
/// min(count, max) records). False when the host cannot run it; the caller logs
/// that. Indexed rectangle lists drop here.
pub(crate) fn execute_indirect(
    this: This,
    command: crate::signature::Command,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    use crate::signature::Command;
    let at = |i: u32| records + u64::from(i) * u64::from(stride);
    match command {
        Command::DispatchMesh => {
            trace_flow_mesh(this, records, stride, max);
            if tracing_record_writers() && record_writers_of().is_none() {
                let zero = (0..max)
                    .filter(|&i| super::textures::read_memory(at(i) as *const u8, 4).iter().all(|&b| b == 0))
                    .count() as u64;
                let mut trace = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner());
                let n = trace.get_or_insert_default().executions.entry(at(0)).or_default();
                n[0] += u64::from(max);
                n[1] += zero;
            }
            dispatch_mesh_from(this, [0; 3], Some(records), count, (stride, max));
            true
        },
        Command::Dispatch => {
            if super::list_local::try_indirect_dispatch(this, stride, max, records, count) {
                return true;
            }
            with_compute_dispatch(this, max, How::Indirect, ComputeDispatch::Groups, ComputeDispatch::translate, |t, l, pso, lookup_started| {
                match pso {
                    Pipe::Compute(pso) => {
                        let previous_len = l.list.cmds_len();
                        let timing = lookup_started.map(|start| (start, std::time::Instant::now()));
                        let _timed = Defer(|| {
                            if let Some((start, found)) = timing {
                                note_indirect(max, start, found);
                            }
                        });
                        trace_record_dispatch(t, l, "ran");
                        if pass_on() {
                            pass_note(t, l, "indirect dispatch", "ran", true, max);
                        }
                        trace_flow_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), "encoded", How::Indirect, Some(records));
                        super::rec_trace::note(t, l, &stage_hashes(l.pipeline), records, count, "ran");
                        l.list.set_compute_pipeline(&pso);
                        // The snapshots bracket one record: each is then its own command.
                        let each = flow_snapping();
                        for i in 0..max {
                            if let Some(of) = record_writers_of()
                                && stage_hashes(l.pipeline).iter().any(|h| h.strip_prefix("compute ").is_some_and(|h| of.contains(h)))
                            {
                                let zero = super::textures::read_memory(at(i) as *const u8, 4).iter().all(|&b| b == 0);
                                let mut trace = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner());
                                let n = trace.get_or_insert_default().executions.entry(at(i)).or_default();
                                n[0] += 1;
                                n[1] += u64::from(zero);
                            }
                            if crate::list::trace_dispatch_flags() {
                                static SEEN: Mutex<Vec<(usize, bool)>> = Mutex::new(Vec::new());
                                let mut seen = SEEN.lock().unwrap();
                                let key = (l.pipeline as usize, count.is_some());
                                if seen.iter().filter(|k| **k == key).count() < 3 {
                                    seen.push(key);
                                    // What title memory holds now, not what the GPU will read.
                                    let now: Vec<u32> = super::textures::read_memory(at(i) as *const u8, 12)
                                        .chunks_exact(4)
                                        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                                        .collect();
                                    tracing::warn!(shader = ?stage_hashes(l.pipeline), ?command, counted = count.is_some(), stride, record = format_args!("{:#x}", at(i)), ?now, "an indirect dispatch (the first three of each pipeline)");
                                }
                            }
                            if each {
                                let r = flow_snap_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), true, |l| match count {
                                    Some(c) => l.list.dispatch_indirect_counted(at(i), c, i),
                                    None => l.list.dispatch_indirect(at(i)),
                                });
                                if let Err(e) = r {
                                    tracing::warn!(error = %e, "indirect dispatch");
                                }
                            }
                        }
                        if !each {
                            let r = l.list.indirect_records(at(0), stride, max, count, |l, r, c| match c {
                                Some((c, i)) => l.dispatch_indirect_counted(r, c, i),
                                None => l.dispatch_indirect(r),
                            });
                            if let Err(e) = r {
                                tracing::warn!(error = %e, "indirect dispatch");
                            }
                        }
                        super::ic_trace::after(t, l, &pso);
                        super::ambient::after(l, previous_len, Some(&pso), false);
                    }
                    p => {
                        // A zero maximum records no dispatch, so it cannot consume the hash's snapshot.
                        if max > 0 {
                            flow_snap_compute_missed(l, if matches!(p, Pipe::Refused(_)) { "refused" } else { "dropped" });
                        }
                        super::rec_trace::note(t, l, &stage_hashes(l.pipeline), records, count, "dropped");
                        dropped_dispatch(t, l, How::Indirect, Some(records), &p);
                    }
                }
            });
            true
        }
        Command::Draw | Command::DrawIndexed => {
            RECORDED.fetch_add(u64::from(max), Ordering::Relaxed);
            if super::list_local::try_indirect_draw(this, command == Command::DrawIndexed, stride, max, records, count) {
                return true;
            }
            let one = |l: &MetalList| command == Command::DrawIndexed && l.topology == 17 && one_rect_indices(l);
            with_list_cold(this, |t, l| {
            let start = std::time::Instant::now();
            let made = graphics(t, l, false, one(l), max);
            if cold_pending() {
                return true;
            }
            match made {
                // shortcut: an indexed rectangle list is drawn only when its index buffer holds one
                // rectangle (`one_rect_indices`), as directly.
                Some(rect) if (rect || l.topology == 17) && command == Command::DrawIndexed && !(rect && one(l)) => {
                    let words = flow_words(records).zip(flow_words(records + 12));
                    let first = words.map_or(0, |(a, _)| a[2]);
                    trace_rect_drop(l, first, &format!("indirect max {max} stride {stride} counted {} record {records:#x} words now {words:?}", count.is_some()));
                    dropped("an indirect rectangle-list draw");
                    if pass_on() {
                        pass_note_op(l, &format!("DROPPED-indirect-rect-list n={max}"), None, None);
                    }
                    trace_drop(l);
                    true
                }
                Some(rect) => {
                    let found = std::time::Instant::now();
                    let _timed = Defer(|| note_indirect(max, start, found));
                    if flow_capturing() {
                        trace_flow_draw(t, l, "encoded", &format!("indirect max {max} records {records:#x} now {:?}", flow_words(records)));
                    }
                    let indexed = command == Command::DrawIndexed;
                    let one = rect && one(l);
                    // The snapshots are after one record's draw: each is then its own command.
                    if flow_snapping() {
                        for i in 0..max {
                            let r = match count {
                                // As a direct one: four-vertex instances, the record rewritten on the GPU.
                                _ if one => l.list.draw_one_rect_indirect(at(i), count.map(|c| (c, i))),
                                _ if rect => l.list.draw_rects_indirect(at(i), count.map(|c| (c, i))),
                                Some(c) => l.list.draw_indirect_counted(at(i), indexed, c, i),
                                None => l.list.draw_indirect(at(i), indexed),
                            };
                            match r {
                                Ok(()) => {
                                    ENCODED.fetch_add(1, Ordering::Relaxed);
                                    l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                                    flow_snap_target(t, l);
                                }
                                Err(e) => tracing::warn!(error = %e, "indirect draw"),
                            }
                        }
                        return true;
                    }
                    let r = l.list.indirect_records(at(0), stride, max, count, |l, r, c| match c {
                        // As a direct one: four-vertex instances, the record rewritten on the GPU.
                        _ if one => l.draw_one_rect_indirect(r, c),
                        _ if rect => l.draw_rects_indirect(r, c),
                        Some((c, i)) => l.draw_indirect_counted(r, indexed, c, i),
                        None => l.draw_indirect(r, indexed),
                    });
                    match r {
                        Ok(()) => {
                            ENCODED.fetch_add(u64::from(max), Ordering::Relaxed);
                            l.target_keys.iter().for_each(|&k| (0..max).for_each(|_| trace_bump(k, 0)));
                        }
                        Err(e) => tracing::warn!(error = %e, "indirect draw"),
                    }
                    true
                }
                None => true,
            }})
            .unwrap_or(true)
        }
    }
}

pub(crate) fn root_constants(this: This, compute: bool, slot: u32, offset: u32, words: &[u32]) {
    if super::list_local::enabled() {
        with_plain_list(this, |l| super::list_local::set_root_constants(l, compute, slot as usize, offset as usize, words));
        return;
    }
    let write = |l: &mut MetalList| l.list.set_root_constants_at(compute, slot as usize, offset as usize, words);
    if with_plain_list(this, |l| {
        if !l.list.plain_root(compute, slot as usize) { return false; }
        write(l);
        true
    }) == Some(false) {
        frame_time::count(Metric::ListFallback, 1);
        with_list(this, |_, l| write(l));
    }
}

pub(crate) fn root_view(this: This, compute: bool, slot: u32, address: u64) {
    if super::list_local::enabled() {
        with_plain_list(this, |l| super::list_local::set_root_view(l, compute, slot as usize, address));
        return;
    }
    let write = |l: &mut MetalList| {
        if compute { l.list.set_compute_root_view(slot as usize, address); }
        else { l.list.set_graphics_root_view(slot as usize, address); }
    };
    if with_plain_list(this, |l| {
        if !l.list.plain_root(compute, slot as usize) { return false; }
        write(l);
        true
    }) == Some(false) {
        frame_time::count(Metric::ListFallback, 1);
        with_list(this, |_, l| write(l));
    }
}

pub(crate) fn root_table(this: This, compute: bool, slot: u32, handle: u64) {
    if super::list_local::try_root_table(this, compute, slot, handle) {
        return;
    }
    with_list(this, |t, l| {
        let Some((heap, index)) = heap_of(t, handle) else {
            return;
        };
        if compute {
            l.list.set_compute_root_table(slot as usize, &heap, index)
        } else {
            l.list.set_graphics_root_table(slot as usize, &heap, index)
        }
    });
}

/// `SetDescriptorHeaps`: the title's heap objects.
pub(crate) fn set_heaps(this: This, heaps: &[This]) {
    if super::list_local::try_set_heaps(this, heaps) {
        return;
    }
    with_list(this, |t, l| {
        let (mut views, mut samplers) = (None, None);
        for &h in heaps {
            let Some((start, sampler, _)) = crate::descriptor::span(h) else {
                continue;
            };
            let Some((heap, _)) = heap_of(t, start) else {
                continue;
            };
            if sampler {
                samplers = Some(heap);
            } else {
                views = Some(heap);
            }
        }
        l.list.set_heaps(views.as_ref(), samplers.as_ref());
    });
}

/// `CopyBufferRegion` between title buffers.
pub(crate) fn copy_buffer(this: This, dst: (This, u64), src: (This, u64), len: u64) {
    let (Some((to, to_size)), Some((from, from_size))) = (
        crate::resource::buffer_bytes(dst.0),
        crate::resource::buffer_bytes(src.0),
    ) else {
        return;
    };
    if dst.1.saturating_add(len) > to_size || src.1.saturating_add(len) > from_size {
        tracing::warn!(len, "copy outside its buffer");
        return;
    }
    // SAFETY: inside the buffers, checked above.
    let (to, from) = unsafe { (to.add(dst.1 as usize), from.add(src.1 as usize)) };
    copy_memory(this, to as u64, from as u64, len);
}

/// `CopyMemoryToMemoryX` and buffer copies: title addresses.
pub(crate) fn copy_memory(this: This, dst: u64, src: u64, len: u64) {
    if flow_capturing() {
        let seq = flow_seq(false, None);
        tracing::info!(seq, dst = format!("{dst:#x}"), src = format!("{src:#x}"), len, "flow: copy");
    }
    with_plain_list(this, |l| {
        l.list.copy_buffer_region(dst, src, len as usize);
    });
}

fn subresource_mip_slice(info: &super::textures::TextureInfo, subresource: u32) -> Option<(usize, usize)> {
    let mips = info.layout.mips.len().max(1);
    let slices = if info.dimension == baremetal_formats::texture::Dimension::Tex3d {
        1
    } else {
        info.layout.slices.max(1) as usize
    };
    let sub = subresource as usize;
    (sub < mips * slices).then(|| (sub % mips, sub / mips))
}

/// The host texture's level for title level `mip`: `None` for a top level the host texture was
/// made without (`BAREMETAL_TEXTURE_DROP_TOP_MIP`). Host level `mip - dropped` has the title level's
/// size. Shortcut: a copy to or from a dropped level is skipped, not scaled; the switch is off by
/// default.
/// `BAREMETAL_TRACE_TARGETS`: a copy of plain texels into compressed blocks or back (a GPU encoder's
/// output into its texture), the first 256: both textures, the title and host levels (`None`: a
/// level the host texture was made without, the copy skipped), and the placed views at the
/// destination's memory, which show what the destination's host texture holds only if they share
/// it ([`super::textures`], `BAREMETAL_PLACED_SHARE`).
fn trace_encoder_copy(
    t: &MetalTitle,
    (src, si, sf): (usize, &super::textures::TextureInfo, baremetal_backend::resources::Format),
    (dst, di, df): (usize, &super::textures::TextureInfo, baremetal_backend::resources::Format),
    mips: (usize, usize),
    levels: (Option<usize>, Option<usize>),
) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 256 {
        return;
    }
    let placed = t.placed.get(&(di.memory as u64)).map(|&(k, _)| (format!("{k:#x}"), t.host.texture_at(k).zip(t.host.texture_at(dst)).is_some_and(|(a, b)| Rc::ptr_eq(&a, &b))));
    tracing::info!(
        src = format!("{src:#x}"), ?sf, src_size = ?(si.width, si.height, si.layout.mips.len()),
        dst = format!("{dst:#x}"), ?df, dst_size = ?(di.width, di.height, di.layout.mips.len()),
        dst_memory = format!("{:#x}", di.memory as usize), title_mips = ?mips, host_levels = ?levels,
        dst_dropped = t.host.dropped_count(dst), ?placed,
        "a copy between plain texels and compressed blocks"
    );
}

fn mip_dims(info: &super::textures::TextureInfo, mip: usize) -> [usize; 3] {
    [
        (info.width as usize >> mip).max(1),
        (info.height.max(1) as usize >> mip).max(1),
        info.layout.subresource_depth(mip as u32).max(1) as usize,
    ]
}

fn copy_box(
    info: &super::textures::TextureInfo,
    mip: usize,
    source_box: Option<[u32; 6]>,
) -> Option<([usize; 3], [usize; 3])> {
    let dims = mip_dims(info, mip);
    let Some([l, t, f, r, b, back]) = source_box else {
        return Some(([0, 0, 0], dims));
    };
    if r < l || b < t || back < f {
        return None;
    }
    let origin = [l as usize, t as usize, f as usize];
    let size = [(r - l) as usize, (b - t) as usize, (back - f) as usize];
    (0..3).all(|i| origin[i].saturating_add(size[i]) <= dims[i]).then_some((origin, size))
}

fn footprint_span(
    res: This,
    fp: &crate::resource::PlacedFootprint,
    at: [u32; 3],
    size: [u32; 3],
) -> Option<(u64, usize, usize, usize)> {
    // 115 (B4G4R4A4_UNORM) needs CPU nibble rotation; depth formats need plane-separated copies.
    if fp.format == 115 {
        return None;
    }
    let fmt = super::descriptors::format(fp.format)?;
    // A depth and stencil footprint names both planes in one element; the host copies the depth
    // plane alone (as a 4-byte format: `R32_TYPELESS` and the like).
    if fmt == baremetal_backend::resources::Format::D32FloatS8 {
        return None;
    }
    let (_, block) = crate::resource::element(fp.format)?;
    let (base, buf_size) = crate::resource::buffer_bytes(res)?;
    let (start, end) = fp.span(at, size)?;
    let byte_end = fp.offset.checked_add(end)?;
    if byte_end > buf_size {
        return None;
    }
    let addr = (base as u64).checked_add(fp.offset + start)?;
    let len = usize::try_from(end - start).ok()?;
    let row_pitch = fp.row_pitch as usize;
    let slice_pitch = row_pitch.checked_mul((fp.height as usize).div_ceil(block as usize))?;
    Some((addr, len, row_pitch, slice_pitch))
}

/// Texture copies recorded so far, and since the last present (the `BAREMETAL_TRACE_TARGETS` frame
/// line).
static COPIES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A texture copy was recorded: counted, logged once per kind with `BAREMETAL_TRACE_TARGETS`, and its
/// destination texture (if any) is the GPU's from now on ([`Title::gpu_written`]).
fn copied(t: &mut MetalTitle, what: &str, src: This, dst: Option<This>) {
    COPIES[0].fetch_add(1, Ordering::Relaxed);
    COPIES[1].fetch_add(1, Ordering::Relaxed);
    if let Some(d) = dst {
        t.gpu_written(d as usize);
        trace_bump(d as usize, 0);
    }
    if tracing_targets() {
        static KINDS: Mutex<Vec<(String, Option<baremetal_backend::resources::Format>, Option<baremetal_backend::resources::Format>)>> = Mutex::new(Vec::new());
        let kind = (what.to_owned(), t.format_of(src as usize), dst.and_then(|d| t.format_of(d as usize)));
        let mut kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner());
        if !kinds.contains(&kind) {
            tracing::info!(what, src = ?kind.1, dst = ?kind.2, "a texture copy (first of its kind)");
            kinds.push(kind);
        }
    }
}

/// Whether texels of `src` copy into `dst` on the host: one blit (the same format, or plain
/// formats of one size through a view), or through a buffer, formats of one block size where one
/// is block-compressed or depth (plain texels into a GPU encoder's compressed blocks, a depth
/// plane into a 4-byte float), as D3D12 copies them.
fn copy_formats(src: baremetal_backend::resources::Format, dst: baremetal_backend::resources::Format) -> bool {
    use baremetal_backend::resources::Format;
    let bytes = |f: Format| if f == Format::D32FloatS8 { 4 } else { f.block().1 };
    let special = |f: Format| f.block().0 > 1 || f.is_depth();
    baremetal_metal::gfx::direct_copy(src, dst) || ((special(src) || special(dst)) && bytes(src) == bytes(dst))
}

/// `size` source texels in the destination's texels: a plain texel is a whole compressed block
/// (cut at the destination's edge, from `at`), and a block one texel.
fn dest_size(src: baremetal_backend::resources::Format, dst: baremetal_backend::resources::Format, size: [usize; 3], at: [usize; 3], dims: [usize; 3]) -> [usize; 3] {
    let (sw, dw) = (src.block().0, dst.block().0);
    std::array::from_fn(|i| match i {
        2 => size[2],
        _ if dw > sw => (size[i] * dw).min(dims[i].saturating_sub(at[i])),
        _ if sw > dw => size[i].div_ceil(sw),
        _ => size[i],
    })
}

/// Whether a footprint's rows hold the texels of a texture (a depth and stencil texture's: its
/// 4-byte depth plane).
fn rows_match(fp: &crate::resource::PlacedFootprint, info: &super::textures::TextureInfo) -> bool {
    match (super::descriptors::format(fp.format), info.desc()) {
        (Some(f), Some(d)) => copy_formats(f, d.format),
        _ => false,
    }
}

/// `ResolveSubresource`: host textures have one sample, so a resolve copies what both
/// subresources hold (the console clips a larger source to the destination, as the D3D12 host
/// does); the format argument names a view the copy makes when it needs one.
pub(crate) fn resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32) -> bool {
    let (Some(si), Some(di)) = (crate::resource::texture_info(src), crate::resource::texture_info(dst)) else {
        return false;
    };
    let (Some((sm, _)), Some((dm, _))) = (subresource_mip_slice(&si, src_sub), subresource_mip_slice(&di, dst_sub)) else {
        return false;
    };
    let (a, b) = (mip_dims(&si, sm), mip_dims(&di, dm));
    let region = [0, 0, 0, a[0].min(b[0]) as u32, a[1].min(b[1]) as u32, a[2].min(b[2]) as u32];
    copy_texture_region(this, crate::list::CopyLocation::sub(dst, dst_sub), [0; 3], crate::list::CopyLocation::sub(src, src_sub), Some(region))
}

/// `CopyResource` between two title textures. Returns `false` if the host cannot copy them.
pub(crate) fn copy_texture_resource(this: This, dst: This, src: This) -> bool {
    let (Some(src_info), Some(dst_info)) = (
        crate::resource::texture_info(src),
        crate::resource::texture_info(dst),
    ) else {
        return false;
    };
    let mips = src_info.layout.mips.len().max(1).min(dst_info.layout.mips.len().max(1));
    let src_slices = if src_info.dimension == baremetal_formats::texture::Dimension::Tex3d {
        1
    } else {
        src_info.layout.slices.max(1) as usize
    };
    let dst_slices = if dst_info.dimension == baremetal_formats::texture::Dimension::Tex3d {
        1
    } else {
        dst_info.layout.slices.max(1) as usize
    };
    let slices = src_slices.min(dst_slices);
    with_list_raw_kind(Metric::HoldListCopyResource, this, |t, l| {
        if t.texture_of(src as usize).is_none() || t.texture_of(dst as usize).is_none() {
            return false;
        }
        let (Some(sf), Some(df)) = (t.format_of(src as usize), t.format_of(dst as usize)) else {
            return false;
        };
        if !copy_formats(sf, df) {
            return false;
        }
        // Host levels first: a level a host texture was made without may give it all of them.
        let levels: Vec<_> = (0..mips).map(|mip| (t.copy_level(src as usize, mip), t.copy_level(dst as usize, mip))).collect();
        let (Some(src_tex), Some(dst_tex)) = (t.texture_of(src as usize), t.texture_of(dst as usize)) else {
            return false;
        };
        for slice in 0..slices {
            for (mip, &levels) in levels.iter().enumerate() {
                let (Some(src_mip), Some(dst_mip)) = levels else {
                    continue;
                };
                let s = mip_dims(&src_info, mip);
                let d = mip_dims(&dst_info, mip);
                let size = [s[0].min(d[0]), s[1].min(d[1]), s[2].min(d[2])];
                l.list.copy_texture_region(
                    &src_tex,
                    src_mip,
                    slice,
                    [0, 0, 0],
                    size,
                    &dst_tex,
                    dst_mip,
                    slice,
                    [0, 0, 0],
                );
            }
        }
        copied(t, "CopyResource", src, Some(dst));
        if pass_on() {
            pass_note_op(l, "copy-resource", Some(src as usize), Some(dst as usize));
        }
        true
    })
    .unwrap_or(false)
}

/// `CopyTextureRegion` on macOS: texture-to-texture and placed footprint <-> texture.
pub(crate) fn copy_texture_region(
    this: This,
    dst: crate::list::CopyLocation,
    origin: [u32; 3],
    src: crate::list::CopyLocation,
    source_box: Option<[u32; 6]>,
) -> bool {
    const SUBRESOURCE: u32 = 0;
    const FOOTPRINT: u32 = 1;
    let dst_origin = [origin[0] as usize, origin[1] as usize, origin[2] as usize];
    match (dst.kind, src.kind) {
        (SUBRESOURCE, SUBRESOURCE) => {
            let (Some(src_info), Some(dst_info)) = (
                crate::resource::texture_info(src.resource),
                crate::resource::texture_info(dst.resource),
            ) else {
                return false;
            };
            let Some((src_mip, src_slice)) = subresource_mip_slice(&src_info, src.footprint.offset as u32) else {
                return false;
            };
            let Some((dst_mip, dst_slice)) = subresource_mip_slice(&dst_info, dst.footprint.offset as u32) else {
                return false;
            };
            let Some((src_origin, size)) = copy_box(&src_info, src_mip, source_box) else {
                return false;
            };
            let (Some(sf), Some(df)) = (src_info.desc().map(|d| d.format), dst_info.desc().map(|d| d.format)) else {
                return false;
            };
            if !copy_formats(sf, df) {
                return false;
            }
            let dst_dims = mip_dims(&dst_info, dst_mip);
            let to = dest_size(sf, df, size, dst_origin, dst_dims);
            if (0..3).any(|i| dst_origin[i].saturating_add(to[i]) > dst_dims[i]) {
                return false;
            }
            if size.contains(&0) {
                return true;
            }
            let title_mips = (src_mip, dst_mip);
            with_list_raw_kind(Metric::HoldListCopyRegion, this, |t, l| {
                let (Some(mut src_tex), Some(mut dst_tex)) =
                    (t.texture_of(src.resource as usize), t.texture_of(dst.resource as usize))
                else {
                    return false;
                };
                let (src_lvl, src_remade) = t.copy_level_after_texture(src.resource as usize, src_mip);
                let (dst_lvl, dst_remade) = t.copy_level_after_texture(dst.resource as usize, dst_mip);
                let levels = (src_lvl, dst_lvl);
                if tracing_targets() && sf.block().0 != df.block().0 {
                    trace_encoder_copy(t, (src.resource as usize, &src_info, sf), (dst.resource as usize, &dst_info, df), title_mips, levels);
                }
                let (Some(src_mip), Some(dst_mip)) = levels else {
                    return true;
                };
                if src_remade || dst_remade {
                    let (Some(s), Some(d)) =
                        (t.texture_of(src.resource as usize), t.texture_of(dst.resource as usize))
                    else {
                        return false;
                    };
                    src_tex = s;
                    dst_tex = d;
                }
                l.list.copy_texture_region(
                    &src_tex,
                    src_mip,
                    src_slice,
                    src_origin,
                    size,
                    &dst_tex,
                    dst_mip,
                    dst_slice,
                    dst_origin,
                );
                copied(t, "CopyTextureRegion", src.resource, Some(dst.resource));
                if pass_on() {
                    pass_note_op(l, "copy-region", Some(src.resource as usize), Some(dst.resource as usize));
                }
                true
            })
            .unwrap_or(false)
        }
        (SUBRESOURCE, FOOTPRINT) => {
            let Some(dst_info) = crate::resource::texture_info(dst.resource).filter(|i| rows_match(&src.footprint, i)) else {
                return false;
            };
            let Some((dst_mip, dst_slice)) = subresource_mip_slice(&dst_info, dst.footprint.offset as u32) else {
                return false;
            };
            let (src_at, size_u32) = match source_box {
                Some([l, t, f, r, b, back]) if r >= l && b >= t && back >= f => {
                    ([l, t, f], [r - l, b - t, back - f])
                }
                Some(_) => return false,
                None => (
                    [0, 0, 0],
                    [src.footprint.width, src.footprint.height, src.footprint.depth],
                ),
            };
            let size = size_u32.map(|v| v as usize);
            if size.contains(&0) {
                return true;
            }
            let dst_dims = mip_dims(&dst_info, dst_mip);
            if (0..3).any(|i| dst_origin[i].saturating_add(size[i]) > dst_dims[i]) {
                return false;
            }
            let Some((src_addr, len, row_pitch, slice_pitch)) =
                footprint_span(src.resource, &src.footprint, src_at, size_u32)
            else {
                return false;
            };
            with_list_raw_kind(Metric::HoldListCopyRegion, this, |t, l| {
                let Some(mut dst_tex) = t.texture_of(dst.resource as usize) else {
                    return false;
                };
                let (Some(dst_mip), remade) = t.copy_level_after_texture(dst.resource as usize, dst_mip) else {
                    return true;
                };
                if remade {
                    let Some(d) = t.texture_of(dst.resource as usize) else {
                        return false;
                    };
                    dst_tex = d;
                }
                l.list.copy_buffer_to_texture(
                    src_addr,
                    len,
                    row_pitch,
                    slice_pitch,
                    size,
                    &dst_tex,
                    dst_mip,
                    dst_slice,
                    dst_origin,
                );
                copied(t, "CopyTextureRegion", src.resource, Some(dst.resource));
                if pass_on() {
                    pass_note_op(l, "copy-region", Some(src.resource as usize), Some(dst.resource as usize));
                }
                true
            })
            .unwrap_or(false)
        }
        (FOOTPRINT, SUBRESOURCE) => {
            let Some(src_info) = crate::resource::texture_info(src.resource).filter(|i| rows_match(&dst.footprint, i)) else {
                return false;
            };
            let Some((src_mip, src_slice)) = subresource_mip_slice(&src_info, src.footprint.offset as u32) else {
                return false;
            };
            let Some((src_origin, size)) = copy_box(&src_info, src_mip, source_box) else {
                return false;
            };
            if size.contains(&0) {
                return true;
            }
            let size_u32 = size.map(|v| v as u32);
            let Some((dst_addr, len, row_pitch, slice_pitch)) =
                footprint_span(dst.resource, &dst.footprint, origin, size_u32)
            else {
                return false;
            };
            with_list_raw_kind(Metric::HoldListCopyRegion, this, |t, l| {
                let Some(mut src_tex) = t.texture_of(src.resource as usize) else {
                    return false;
                };
                let (Some(src_mip), remade) = t.copy_level_after_texture(src.resource as usize, src_mip) else {
                    return true;
                };
                if remade {
                    let Some(s) = t.texture_of(src.resource as usize) else {
                        return false;
                    };
                    src_tex = s;
                }
                l.list.copy_texture_to_buffer(
                    &src_tex,
                    src_mip,
                    src_slice,
                    src_origin,
                    size,
                    dst_addr,
                    len,
                    row_pitch,
                    slice_pitch,
                );
                copied(t, "CopyTextureRegion", src.resource, None);
                if pass_on() {
                    pass_note_op(l, "copy-to-buffer", Some(src.resource as usize), None);
                }
                true
            })
            .unwrap_or(false)
        }
        _ => false,
    }
}

/// A bottom-of-pipe value write of `value`, `bytes` long.
pub(crate) fn write_value(this: This, address: u64, value: u64, bytes: usize) -> bool {
    if env_set!("BAREMETAL_TRACE_WRITES") {
        let inside = pools().resolve(address, bytes as u64).is_some();
        tracing::warn!("list write {value:#x} ({bytes} bytes) at {address:#x}, in a pool: {inside}, list {this:p}");
    }
    with_plain_list(this, |l| l.list.write_value(address, value, bytes)).is_some()
}

/// A wait for a memory value, recorded at the current position of the list.
pub(crate) fn wait_value(this: This, w: Wait) {
    if env_set!("BAREMETAL_TRACE_WRITES") {
        tracing::warn!("list wait at {:#x} cmp {} ref {:#x}, list {this:p}", w.address, w.comparison, w.reference);
    }
    with_plain_list(this, |l| l.wait(w));
}

/// An `XboxBvhBuilder` HW-RT batch recorded at the current position of `this` list.
pub(crate) fn record_hw_rt_batch(this: This, batch_id: u64) {
    with_plain_list(this, |l| l.hw_rt_batch(batch_id));
}

/// `Reset`: forgets what was recorded; retired `Rc`s are dropped by the next `TITLE` holder.
pub(crate) fn reset_list(this: This) {
    forget_list(this);
    if super::list_local::enabled() {
        with_plain_list(this, |l| super::list_local::retire_list(std::mem::take(l)));
        return;
    }
    with_list(this, |_, l| l.reset());
}

/// Drops a list object, whose `Rc`s must be dropped under the lock.
pub(crate) fn locked<R>(f: impl FnOnce() -> R) -> R {
    let mut f = Some(f);
    match with_title(|_| (f.take().expect("once"))()) {
        Some(r) => r,
        None => (f.take().expect("not run"))(),
    }
}

/// Counters of the host for tests and the frame line.
pub fn stats() -> Option<super::title::Stats> {
    with_title(|t| t.stats.clone())
}

/// Runs its closure when dropped (the end of a scope).
struct Defer<F: FnMut()>(F);

impl<F: FnMut()> Drop for Defer<F> {
    fn drop(&mut self) {
        (self.0)()
    }
}

#[cfg(test)]
pub(crate) fn with_spent_frame_budget<R>(f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            *BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = crate::prewarm::FrameBudget::new();
        }
    }
    let _title = lock(Metric::HoldOther);
    let _reset = Reset;
    spend_frame_budget();
    f()
}

#[cfg(test)]
pub(crate) fn make_host_pipe_for_test(
    t: &mut MetalTitle,
    stages: Vec<(&'static str, Arc<crate::pipeline::Shader>)>,
    graphics: Option<Graphics>,
) -> Pipe<Metal> {
    make_host_pipe(t, stages, graphics, false, false)
}

#[cfg(test)]
mod flow_tests {
    use super::{FlowTexture, flow_dxgi_format, flow_snap_copyable, flow_texture_view, flow_uav_textures, snap_compute_hash, snap_draws, texel_grid, top_values};

    #[test]
    fn texture_views_keep_keys_and_level_zero_extents_including_placed_views() {
        assert_eq!(flow_texture_view("s2.7 tex 0x123 at 0x9000 fmt 10 128x64 mip 3"), Some(("s2.7", FlowTexture {
            key: 0x123, address: 0x9000, format: 10, width: 128, height: 64, depth: 1, dim: baremetal_backend::resources::TexDim::D2,
        })));
        assert_eq!(flow_texture_view("u0.95 placed tex 0x8000000000000123 at 0xa00000000 fmt 41 7x4 mip 0"), Some(("u0.95", FlowTexture {
            key: 0x8000000000000123, address: 0xa00000000, format: 41, width: 7, height: 4, depth: 1, dim: baremetal_backend::resources::TexDim::D2,
        })));
        for view in [
            "u0.1 0x123+0x100", "r0 0x123", "k0 [00000000]",
            "s0.0 placed tex at 0x123 fmt 10 2x2 mip 0",
            "s0.0 tex 0xno at 0x123 fmt 10 2x2 mip 0",
            "u0.0 tex 0x1 at 0xno fmt 10 2x2 mip 0",
            "u0.0 tex 0x1 at 0x123 fmt bad 2x2 mip 0",
            "u0.0 tex 0x1 at 0x123 fmt 10 bad mip 0",
            "u0.0 tex 0x1 at 0x123 fmt 10 2x2 mip bad",
            "u.0 tex 0x1 at 0x123 fmt 10 2x2 mip 0",
            "c0.0 tex 0x1 at 0x123 fmt 10 2x2 mip 0",
        ] {
            assert_eq!(flow_texture_view(view), None, "{view}");
        }
    }

    #[test]
    fn snapshot_uavs_exclude_srvs_buffers_and_duplicate_texture_keys() {
        let views: Vec<String> = [
            "s0.0 tex 0x1 at 0x1000 fmt 10 16x16 mip 0",
            "u0.1 0x2000+0x400",
            "u0.2 tex 0x1 at 0x1000 fmt 10 16x16 mip 0",
            "u1.4 tex 0x1 at 0x1000 fmt 10 16x16 mip 1",
            "u1.5 placed tex 0x8000000000000002 at 0x3000 fmt 41 8x4 mip 2",
            "s1.6 placed tex 0x8000000000000003 at 0x4000 fmt 61 7x4 mip 0",
        ].map(str::to_owned).into();
        let picked: Vec<_> = flow_uav_textures(&views).into_iter().map(|(name, t)| (name, t.key, t.width, t.height)).collect();
        assert_eq!(picked, [("u0.2", 1, 16, 16), ("u1.5", 0x8000000000000002, 8, 4)]);
    }

    #[test]
    fn snapshot_texture_limits_skip_depth_blocks_empty_and_overflowing_extents() {
        use baremetal_backend::resources::Format;
        assert!(flow_snap_copyable(Format::Rgba16Float, [2048, 1024, 2]));
        assert!(flow_snap_copyable(Format::R32Float, [7, 4, 17]));
        for size in [[2048, 1025, 2], [1, 1, 0], [0, 1, 1], [1, 0, 1], [usize::MAX, 2, 1], [2, 1, usize::MAX]] {
            assert!(!flow_snap_copyable(Format::R8Unorm, size));
        }
        for format in [Format::D32Float, Format::D32FloatS8, Format::D16Unorm, Format::Bc1, Format::Bc7] {
            assert!(!flow_snap_copyable(format, [16, 16, 4]));
        }
    }

    #[test]
    fn snapshot_compute_hashes_are_once_per_shader_and_separate_from_draws() {
        let hashes = ["abcd".to_owned(), "5678".to_owned()];
        let mut seen = Vec::new();
        assert_eq!(snap_compute_hash(&["pixel 0000abcd".into()], &hashes, &mut seen), None);
        assert_eq!(snap_compute_hash(&["compute 0000ffff".into()], &hashes, &mut seen), None);
        assert!(seen.is_empty());
        assert_eq!(snap_compute_hash(&["compute 0000abcd".into()], &hashes, &mut seen).as_deref(), Some("0000abcd"));
        assert_eq!(snap_compute_hash(&["compute 0000abcd".into()], &hashes, &mut seen), None);
        assert_eq!(snap_compute_hash(&["compute 00005678".into()], &hashes, &mut seen).as_deref(), Some("00005678"));
        assert_eq!(snap_compute_hash(&["compute 1111abcd".into()], &[], &mut seen), None);
        assert_eq!(seen, ["0000abcd", "00005678"]);
    }

    #[test]
    fn placed_host_formats_keep_their_texel_interpretation() {
        for dxgi in 0..=191 {
            if let Some(format) = super::super::descriptors::format(dxgi) {
                let canonical = flow_dxgi_format(format);
                assert_eq!(super::super::descriptors::format(canonical), Some(format), "DXGI {dxgi}");
                assert!(crate::resource::element(canonical).is_some());
            }
        }
        use baremetal_backend::resources::Format;
        assert_eq!(flow_dxgi_format(Format::R32Float), 41);
        assert_eq!(flow_dxgi_format(Format::Rgba16Float), 10);
        assert_eq!(flow_dxgi_format(Format::Rg11b10Float), 26);
    }

    /// The snapshots are after the draws the switch names, or after the usual five.
    #[test]
    fn the_snapshot_draws_are_the_ones_named() {
        assert_eq!(snap_draws(None), [1, 30, 60, 90, 120]);
        assert_eq!(snap_draws(Some("")), [1, 30, 60, 90, 120]);
        assert_eq!(snap_draws(Some("2, 38,x,0,44")), [2, 38, 44]);
        assert_eq!(snap_draws(Some(&(1..40).map(|n| n.to_string()).collect::<Vec<_>>().join(","))).len(), 16);
    }

    /// The grid is 8 rows of 14 cells with the percentage of hits in each: a 28 x 16 level whose
    /// upper-left triangle of the first 4 x 4 block is hit shows it in that block's cells only.
    #[test]
    fn the_texel_grid_places_hits_in_their_cells() {
        let (w, h) = (28usize, 16usize);
        let grid = texel_grid(w, h, |i| {
            let (x, y) = (i % w, i / w);
            x + y < 4
        });
        assert_eq!(grid.len(), 8);
        assert!(grid.iter().all(|row| row.len() == 14 * 3));
        // Cells are 2 x 2 texels: (0, 0) all hit, (1, 0) and (0, 1) three of four, (1, 1) none.
        assert_eq!(&grid[0][..9], "100 75  0");
        assert_eq!(&grid[1][..6], " 75  0");
        assert!(grid[2..].iter().all(|row| row.split_whitespace().all(|c| c == "0")));
        // A level smaller than the grid does not divide by zero.
        assert_eq!(texel_grid(1, 1, |_| true).len(), 8);
    }

    #[test]
    fn the_top_values_are_ordered_by_count_then_value() {
        assert_eq!(top_values([6u64, 0, 6, 30, 6, 0, 7].into_iter()), "6x3 0x2 7x1 1ex1");
        assert_eq!(top_values(std::iter::empty()), "");
    }
}

/// The pass trace's depth line counts texels by their depth, 32-bit or 16-bit.
#[cfg(test)]
#[test]
fn a_depth_plane_is_counted_by_its_depth() {
    let f32s: Vec<u8> = [0.0f32, 0.25, 0.5, 0.0].iter().flat_map(|d| d.to_le_bytes()).collect();
    assert_eq!(depth_stats(&f32s, 4), " depth_nonzero=0.500 depth_min=0 depth_max=0.5");
    let u16s: Vec<u8> = [0u16, 65535].iter().flat_map(|d| d.to_le_bytes()).collect();
    assert_eq!(depth_stats(&u16s, 2), " depth_nonzero=0.500 depth_min=0 depth_max=1");
}

/// Deferred host-memory reclamation through `glue::release_memory` and `TitleGuard::drop` must
/// keep `RawMemory` alive while a Metal command buffer is in flight, and drop it on a title
/// thread strictly *outside* `TITLE` (so `XMemFree` hooks never deadlock on `TITLE`).
#[cfg(test)]
#[test]
fn deferred_memory_reclaim_runs_outside_title_lock_on_title_thread() {
    use baremetal_backend::backend::ComputeBackend;
    use std::sync::atomic::AtomicU8;

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((queue, gate, done)) = with_title(|t| {
        (
            t.host.backend.create_queue().unwrap(),
            std::rc::Rc::new(t.host.backend.create_fence(0).unwrap()),
            t.host.backend.create_fence(0).unwrap(),
        )
    }) else {
        return;
    };

    let drop_state = Arc::new(AtomicU8::new(0));
    let raw = {
        let state = drop_state.clone();
        crate::resource::RawMemory::zeroed_with_drop(65536, 65536, move || {
            // `TITLE.try_lock()` succeeds iff `TITLE` is NOT held during `RawMemory::drop`.
            let unlocked = TITLE.try_lock().is_ok();
            state.store(if unlocked { 1 } else { 2 }, Ordering::Release);
        })
    };
    let own_addr = raw.address();
    const OWN_KEY: usize = 0x7100_BEEF;

    with_title_kind(Metric::HoldResource, |t| {
        t.host.register_own_buffer(OWN_KEY, own_addr, 65536);
        let mut list = super::list::NativeList::default();
        list.copy_buffer_region(own_addr + 64, own_addr, 16);
        t.host
            .execute(&queue, &[&list], &[(&gate, 1)], &[(&done, 1)])
            .unwrap();
        t.host.release_resource(OWN_KEY);
    });

    // `release_memory` sees the in-flight wrap and defers `raw` without dropping it.
    release_memory(raw);
    assert_eq!(drop_state.load(Ordering::Acquire), 0, "RawMemory must stay alive while Metal CB is in flight");

    // Signal the gate fence and wait for completion under `HoldOther` (which never reclaims
    // deferred memory) so we can verify that `HoldTimer` never drops `RawMemory` even once GPU
    // work has finished.
    with_title(|t| {
        t.host.backend.signal(&gate, 1);
        assert!(t.host.backend.wait(&done, 1, 10_000), "Metal CB did not finish");
    });

    // Wait briefly for Metal's GCD command-buffer deallocator to finish while polling under
    // `HoldTimer`: a timer-kind lock must NEVER drop `RawMemory`.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        let mut timer_guard = lock(Metric::HoldTimer);
        let ready = timer_guard
            .as_mut()
            .is_some_and(|t| !super::host::has_live_own_wraps() || t.0.host.has_ready_memory_for_test());
        drop(timer_guard);
        assert_eq!(drop_state.load(Ordering::Acquire), 0, "HoldTimer must never drop deferred RawMemory");
        if ready {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    // Now a title-thread lock (`HoldResource`) must reclaim and drop `raw` strictly after
    // releasing `TITLE`.
    {
        let _title_guard = lock(Metric::HoldResource);
    }
    assert_eq!(
        drop_state.load(Ordering::Acquire),
        1,
        "RawMemory::drop must run on a title thread strictly after releasing TITLE (2 = ran under TITLE!)"
    );
}

#[cfg(test)]
#[test]
fn a_list_executed_again_resubmits_its_kept_recording() {
    let mut kept = Kept(Default::default());
    let (keys, replaced) = kept.store(vec![(1, Some("draws")), (2, Some("more"))]);
    assert_eq!((keys, replaced), (vec![1, 2], vec![]));
    // Executed again: nothing new, the same recording is still there.
    let (keys, replaced) = kept.store(vec![(1, None)]);
    assert_eq!((keys, replaced), (vec![1], vec![]));
    assert_eq!(kept.0.get(&1), Some(&"draws"));
    // Recorded anew after a reset: the old recording is given back to be retired.
    let (_, replaced) = kept.store(vec![(1, Some("again"))]);
    assert_eq!(replaced, vec!["draws"]);
}

#[cfg(test)]
#[test]
fn submit_handoff_suppresses_timer_pump_when_completion_wake_enabled() {
    use crate::native::host::mirror_tests::Recording;
    use baremetal_backend::backend::ComputeBackend;

    let _guard = SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    assert!(super::timer_wake::enabled(), "TIMER_COMPLETION_WAKE is enabled by default");
    assert!(super::timer_wake::coalesce_pump(), "TIMER_COALESCE_PUMP is enabled by default");

    let mut t = Title::new(Recording::default(), Arc::new(super::memory::PoolTable::default()));
    let fence = t.fence(2, 0).unwrap();
    t.wait_queue(1, 2, 0, 1);
    t.host.backend.signal(&fence, 1);

    let mut handoff = super::timer_wake::SubmitHandoff::default();
    handoff.arm();
    assert!(super::timer_wake::SubmitHandoff::imminent());
    assert!(
        !refresh_should_pump(&mut t),
        "SubmitHandoff::imminent must suppress timer_pump even when TIMER_COMPLETION_WAKE=on"
    );
    assert!(
        refresh_should_pump(&mut t),
        "only one tick is deferred so a stalled submit cannot starve progress"
    );
    t.pump();
    drop(handoff);
    assert!(!super::timer_wake::SubmitHandoff::imminent());
}

#[cfg(test)]
#[test]
fn timer_tick_plan_coalesces_pending_fences_and_bounds_submit_yield_without_starvation() {
    // Idle with no due refresh: skip TITLE entirely.
    assert_eq!(
        timer_tick_plan(false, false, false, false, false, false, false),
        TimerTickPlan::Skip
    );
    // All held queue heads still waiting on incomplete Metal fences, no fence sync due: skip.
    assert_eq!(
        timer_tick_plan(true, false, true, true, false, false, false),
        TimerTickPlan::Skip
    );
    // All held queue heads still waiting on incomplete Metal fences, but guest fence wait or
    // periodic sync is due: FenceOnly (publish completed fences without invoking `t.pump()`).
    assert_eq!(
        timer_tick_plan(true, false, true, true, true, false, false),
        TimerTickPlan::FenceOnly
    );
    assert_eq!(
        timer_tick_plan(true, false, true, true, false, true, false),
        TimerTickPlan::FenceOnly
    );
    // Ready held queue head during the single bounded submit-handoff yield tick: FenceOnly when
    // fences are due, Skip otherwise.
    assert_eq!(
        timer_tick_plan(true, false, true, false, true, false, true),
        TimerTickPlan::FenceOnly
    );
    assert_eq!(
        timer_tick_plan(true, false, true, false, false, false, true),
        TimerTickPlan::Skip
    );
    // Once the single yield tick is consumed (`coalesce_yield == false`), FullRefresh runs
    // immediately so held work can never starve or deadlock.
    assert_eq!(
        timer_tick_plan(true, false, true, false, true, false, false),
        TimerTickPlan::FullRefresh
    );
    // Explicit REFRESH_DUE with all fences pending still publishes fences (FenceOnly), while
    // ready held work runs FullRefresh.
    assert_eq!(
        timer_tick_plan(true, true, true, true, false, false, false),
        TimerTickPlan::FenceOnly
    );
    assert_eq!(
        timer_tick_plan(true, true, true, false, false, false, false),
        TimerTickPlan::FullRefresh
    );
}

#[cfg(test)]
#[test]
fn refresh_with_mode_publishes_fences_in_fence_only_mode_and_resets_prelock_yield_on_pump() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence),
        crate::object::S_OK
    );
    let ran = with_title(|t| {
        t.signal_cpu(fence as usize, 0, 77);
        assert_eq!(crate::fence::value(fence), 0);

        // Fence-only refresh (`allow_pump = false`) must still publish completed fences promptly
        // without pumping a held queue or clearing `TIMER_PRELOCK_YIELDED`.
        t.wait_queue(0x7210, fence as usize, 0, 78);
        assert!(t.holds(), "unsatisfied fence wait must hold the queue");
        TIMER_PRELOCK_YIELDED.store(true, Ordering::Release);
        TIMER_LAST_FENCE_NS.store(0, Ordering::Release);
        refresh_with_mode(t, false);
        assert_eq!(
            crate::fence::value(fence),
            77,
            "fence-only timer refresh must keep guest fence values fresh"
        );
        assert!(t.holds(), "unsatisfied wait stays held");

        // Once the GPU raises the backend fence to 78, full refresh (`allow_pump = true`) pumps
        // held work, publishes the new fence value, and resets `TIMER_PRELOCK_YIELDED`.
        let backend_fence = t.fence(fence as usize, 0).unwrap();
        baremetal_backend::backend::ComputeBackend::signal(&t.host.backend, &backend_fence, 78);
        assert!(t.holds(), "queue remains held until refresh pumps it");
        refresh_with_mode(t, true);
        assert!(!t.holds(), "full refresh must pump satisfied held queue without deadlock");
        assert_eq!(crate::fence::value(fence), 78, "full refresh must publish raised fence");
        assert!(
            !TIMER_PRELOCK_YIELDED.load(Ordering::Acquire),
            "actual pump must reset TIMER_PRELOCK_YIELDED"
        );
        t.forget_fence(fence as usize);
        fence_access::forget_fence(fence as usize);
    });
    assert!(ran.is_some());
}

#[cfg(test)]
#[test]
fn offlock_fence_publish_syncs_completed_metal_fence_while_title_is_held_and_respects_pause_and_forget() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence),
        crate::object::S_OK
    );
    let key = fence as usize;
    // Register the Metal fence in `Title` and release `TITLE` so `TitleGuard::drop` publishes it.
    with_title(|t| {
        t.fence(key, 0).expect("backend fence");
    });

    // Hold `TITLE` continuously on this thread: any path that acquires `TITLE` would deadlock.
    {
        let mut guard = lock(Metric::HoldSubmit);
        let t = &mut guard.as_mut().unwrap().0;
        let backend_fence = t.fence(key, 0).expect("backend fence");
        baremetal_backend::backend::ComputeBackend::signal(&t.host.backend, &backend_fence, 99);
        assert_eq!(crate::fence::value(fence), 0);

        let outcome = std::thread::spawn(fence_access::publish_completed_fences_offlock)
            .join()
            .expect("offlock publish must not deadlock on held TITLE");
        assert_eq!(outcome, fence_access::OfflockPublish::Published);
        assert_eq!(
            crate::fence::value(fence),
            99,
            "offlock publish must sync completed Metal fence while TITLE is held"
        );

        // Active CPU signal pauses offlock publish to serialize rewinds/signals.
        let pause = fence_access::pause_offlock_publish();
        assert_eq!(
            fence_access::publish_completed_fences_offlock(),
            fence_access::OfflockPublish::FallbackLocked
        );
        drop(pause);

        // Pending copy-back fails closed until TitleGuard::drop confirms none is pending.
        fence_access::note_copy_back_pending();
        assert_eq!(
            fence_access::publish_completed_fences_offlock(),
            fence_access::OfflockPublish::FallbackLocked
        );
    }

    // After unlocking `TITLE` with no pending copy-back, offlock publish is live again.
    assert_eq!(
        fence_access::publish_completed_fences_offlock(),
        fence_access::OfflockPublish::Published
    );
    // Releasing the COM fence removes it from the snapshot before freeing `Box<Fence>`.
    assert_eq!(
        crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence),
        0
    );
    assert_eq!(
        fence_access::publish_completed_fences_offlock(),
        fence_access::OfflockPublish::Published
    );
}

#[cfg(test)]
#[test]
fn pump_offlock_flush_defers_while_submit_active_and_wakes_for_fence_waiter() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SUBMIT_IN_PROGRESS.store(false, Ordering::Release);
            ACTIVE_FENCE_WAITERS.store(0, Ordering::Release);
            REFRESH_DUE.store(false, Ordering::Release);
            super::pump_offlock::set_test_mode(None);
            super::pump_offlock::clear_deferred();
        }
    }
    let _reset = Reset;
    let iid = crate::object::guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence),
        crate::object::S_OK
    );
    let key = fence as usize;
    with_title(|t| {
        t.fence(key, 0).expect("backend fence");
    });

    {
        let mut guard = lock(Metric::HoldSubmit);
        let t = &mut guard.as_mut().unwrap().0;
        let backend_fence = t.fence(key, 0).expect("backend fence");
        baremetal_backend::backend::ComputeBackend::signal(&t.host.backend, &backend_fence, 55);
        SUBMIT_IN_PROGRESS.store(true, Ordering::Release);
        REFRESH_DUE.store(false, Ordering::Release);

        // 1. While submit is active and no fence waiter is blocked, `flush_deferred_pump()`
        //    defers without blocking on TITLE, publishes fences off-lock, and does not arm REFRESH_DUE.
        let rearmed_during_submit = std::thread::spawn(|| {
            super::pump_offlock::set_test_mode(Some(super::pump_offlock::Mode::On));
            super::pump_offlock::mark_deferred();
            flush_deferred_pump();
            let rearmed = REFRESH_DUE.load(Ordering::Acquire);
            super::pump_offlock::set_test_mode(None);
            rearmed
        })
        .join()
        .expect("offlock flush must not deadlock");
        assert!(!rearmed_during_submit, "active submit should absorb deferred pump without ping-ponging REFRESH_DUE");
        assert_eq!(crate::fence::value(fence), 55, "deferred flush must still publish completed fences off-TITLE");

        // 2. When a guest thread is blocked in `fence_wait` (`ACTIVE_FENCE_WAITERS > 0`),
        //    `flush_deferred_pump()` refuses to defer and re-arms `REFRESH_DUE` on contended TITLE.
        ACTIVE_FENCE_WAITERS.store(1, Ordering::Release);
        let rearmed_for_waiter = std::thread::spawn(|| {
            super::pump_offlock::set_test_mode(Some(super::pump_offlock::Mode::On));
            super::pump_offlock::mark_deferred();
            flush_deferred_pump();
            let rearmed = REFRESH_DUE.load(Ordering::Acquire);
            super::pump_offlock::set_test_mode(None);
            rearmed
        })
        .join()
        .expect("contended flush for waiter must not deadlock");
        assert!(rearmed_for_waiter, "active fence waiter must never be starved by submit defer");
        ACTIVE_FENCE_WAITERS.store(0, Ordering::Release);
        SUBMIT_IN_PROGRESS.store(false, Ordering::Release);
    }

    assert_eq!(
        crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence),
        0
    );
}

#[cfg(test)]
#[test]
fn submit_queue_capacity_and_open_batch_flush_gating() {
    assert_eq!(SUBMIT_QUEUE, 64);

    // No polling head -> never force-flush without pump.
    assert!(!should_flush_open_batches_without_pump(false, 0, false, false));
    assert!(!should_flush_open_batches_without_pump(false, 1, true, false));

    // Active CPU fence waiter -> always flush immediately (0 us latency, zero starvation).
    assert!(should_flush_open_batches_without_pump(true, 1, false, true));
    assert!(should_flush_open_batches_without_pump(true, 2, true, true));
    assert!(should_flush_open_batches_without_pump(true, 1, true, false));

    // Active submit worker with no CPU fence waiter -> do NOT prematurely split OpenBatch.
    assert!(!should_flush_open_batches_without_pump(true, 0, true, true));
    assert!(!should_flush_open_batches_without_pump(true, 0, false, true));

    // Idle submit worker with a pending fence/copy-back -> flush immediately.
    assert!(should_flush_open_batches_without_pump(true, 0, true, false));
    // Idle submit worker with no fence/copy-back and no CPU waiter -> let watchdog handle it.
    assert!(!should_flush_open_batches_without_pump(true, 0, false, false));
}

#[cfg(test)]
#[test]
fn pending_drew_orders_submitted_and_cpu_written_targets() {
    let _guard = SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    DREW.lock().unwrap_or_else(|e| e.into_inner()).clear();
    PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner()).clear();

    mark_targets_drawn(&[101, 102]);
    defer_drew();
    assert!(DREW.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
    assert!(PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner()).contains(&101));
    assert!(PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner()).contains(&102));

    // Unsubmitted draw 103 stays in `DREW`; submitted draw 101 stays in `PENDING_DREW` until drained or CPU-written.
    mark_targets_drawn(&[103]);
    assert!(PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner()).remove(&101));
    assert!(DREW.lock().unwrap_or_else(|e| e.into_inner()).contains(&103));

    PENDING_DREW.lock().unwrap_or_else(|e| e.into_inner()).clear();
    DREW.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

#[cfg(test)]
#[test]
fn non_realize_record_skips_off_heap_deferred_copies_and_prepare_view_locks() {
    use baremetal_backend::guest_descriptor::VIEW_TAG;
    use crate::descriptor::{CreatedRealize, DIRECT_GUEST_INDEX, VIEW_LOCKS, View};

    let tag = VIEW_TAG.to_le_bytes();
    let direct_rec = [
        tag[0], tag[1], tag[2], tag[3],
        DIRECT_GUEST_INDEX.to_le_bytes()[0],
        DIRECT_GUEST_INDEX.to_le_bytes()[1],
        DIRECT_GUEST_INDEX.to_le_bytes()[2],
        DIRECT_GUEST_INDEX.to_le_bytes()[3],
        1, 0, 0, 0,
    ];
    let mut direct_uav = direct_rec;
    direct_uav[4..8].copy_from_slice(&crate::descriptor::DIRECT_GUEST_UAV_INDEX.to_le_bytes());
    assert!(is_non_realize_record(direct_uav));
    let foreign_rec = *b"vSAM\x01\0\0\0\x02\0\0\0";
    let real_rec = [tag[0], tag[1], tag[2], tag[3], 7, 0, 0, 0, 1, 0, 0, 0];

    assert!(is_non_realize_record([0u8; 12]));
    assert!(is_non_realize_record(foreign_rec));
    assert!(is_non_realize_record(direct_rec));
    assert!(!is_non_realize_record(real_rec));

    // `CoalesceScratch::prepare` skips `view_records()` for surviving `in_heap` copies of
    // non-realize records while keeping them for mirroring with `CreatedRealize::Nothing`.
    let mut scratch = CoalesceScratch::default();
    scratch.queued.push(DeferredOp::Copied { handle: 0x1000, record: [0u8; 12], in_heap: true });
    scratch.queued.push(DeferredOp::Copied { handle: 0x1020, record: foreign_rec, in_heap: true });
    scratch.queued.push(DeferredOp::Copied { handle: 0x1040, record: direct_rec, in_heap: true });
    scratch.queued.push(DeferredOp::Copied { handle: 0x1060, record: direct_uav, in_heap: true });
    let mut prepared = Vec::new();
    VIEW_LOCKS.set(0);
    let (total, skipped) = scratch.prepare(&mut prepared);
    assert_eq!(VIEW_LOCKS.get(), 0, "non-realize copies must not lock view_records()");
    assert_eq!((total, skipped, prepared.len()), (4, 0, 4));
    for op in &prepared {
        assert!(matches!(
            op,
            PreparedDeferredOp::Copied { realize: CreatedRealize::Nothing, placed_key: 0, in_heap: true, .. }
        ));
    }

    // Exercise `mirror_ranges` / `mirror_copied_ranges` on CPU-only staging slots (`!in_heap`).
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let _ = take_deferred();
    let mut staging = vec![[0u8; 32]; 4];
    let base = staging.as_mut_ptr() as u64;
    staging[1][..12].copy_from_slice(&foreign_rec);
    staging[2][..12].copy_from_slice(&direct_rec);
    let tex_key = 0x5e00_9911usize;
    crate::descriptor::record(base + 96, View::Shader(tex_key, None));
    let srv_rec: [u8; 12] = staging[3][..12].try_into().unwrap();
    assert!(!is_non_realize_record(srv_rec));

    {
        let _defer = TestDeferGuard::enter();
        // Single-slot zero-alloc fast path: all three non-realize `!in_heap` copies are skipped.
        mirror_copied_ranges(&[(base, 1, 32)]);
        mirror_copied_ranges(&[(base + 32, 1, 32)]);
        mirror_copied_ranges(&[(base + 64, 1, 32)]);
        assert!(take_deferred().is_empty(), "single-slot !in_heap non-realize copies must enqueue nothing");

        // Multi-slot path: non-realize `!in_heap` slots are skipped while the real SRV is enqueued.
        mirror_copied_ranges(&[(base, 4, 32)]);
        let ops = take_deferred();
        assert_eq!(ops.len(), 1, "only the real SRV !in_heap copy should be enqueued");
        assert!(matches!(
            ops[0],
            DeferredOp::Copied { handle, record, in_heap: false } if handle == base + 96 && record == srv_rec
        ));

        // Single-slot fast path still enqueues and realizes a real `!in_heap` texture SRV.
        mirror_ranges(&[(base + 96, 1, 32)]);
        let ops = take_deferred();
        assert_eq!(ops.len(), 1);
        scratch.queued = ops;
        prepared.clear();
        scratch.prepare(&mut prepared);
        assert!(matches!(
            prepared.as_slice(),
            [PreparedDeferredOp::Copied { realize: CreatedRealize::Object(k), in_heap: false, .. }] if *k == tex_key
        ));
    }
    drop(staging);
}

#[cfg(test)]
#[test]
fn rtgi_hw_half_rate_predicate_off_and_non_gi_never_skip() {
    use super::hw_rt::{parse_rtgi_half_rate, should_skip_rtgi_frame_with};
    assert_eq!(parse_rtgi_half_rate(None), 0);
    assert_eq!(parse_rtgi_half_rate(Some("0")), 0);
    assert_eq!(parse_rtgi_half_rate(Some("1")), 1);
    assert_eq!(parse_rtgi_half_rate(Some("2")), 2);
    for frame in 0..8u64 {
        assert!(
            !should_skip_rtgi_frame_with(0, frame, true),
            "rate 0 must never skip frame {frame}"
        );
        assert!(
            !should_skip_rtgi_frame_with(1, frame, false),
            "non-GI (shadows/reflections) must never skip frame {frame}"
        );
    }
}

#[cfg(test)]
#[test]
fn rtgi_hw_half_rate_predicate_rate_one_skips_odd_frames() {
    use super::hw_rt::should_skip_rtgi_frame_with;
    assert!(!should_skip_rtgi_frame_with(1, 0, true));
    assert!(should_skip_rtgi_frame_with(1, 1, true));
    assert!(!should_skip_rtgi_frame_with(1, 2, true));
    assert!(should_skip_rtgi_frame_with(1, 3, true));
}

#[cfg(test)]
#[test]
fn rtgi_soft_half_rate_default_never_skips() {
    assert_eq!(parse_rtgi_soft_half_rate(None), 0);
    assert_eq!(parse_rtgi_soft_half_rate(Some("")), 0);
    assert_eq!(parse_rtgi_soft_half_rate(Some("0")), 0);
    assert!(!should_skip_rtgi_soft_with(0, 0, true));
    assert!(!should_skip_rtgi_soft_with(0, 100, true));
    assert!(!should_skip_rtgi_soft_with(2, 100, false));
}

#[cfg(test)]
#[test]
fn rtgi_soft_half_rate_warmup_then_even_odd() {
    assert_eq!(parse_rtgi_soft_half_rate(Some("1")), 2);
    assert_eq!(parse_rtgi_soft_half_rate(Some("2")), 2);
    for frame in 0..RTGI_SOFT_WARMUP_FRAMES {
        assert!(
            !should_skip_rtgi_soft_with(2, frame, true),
            "warmup frame {frame} must run"
        );
    }
    // After warmup: even frames run, odd frames skip.
    assert!(!should_skip_rtgi_soft_with(2, 64, true));
    assert!(should_skip_rtgi_soft_with(2, 65, true));
    assert!(!should_skip_rtgi_soft_with(2, 66, true));
    assert!(should_skip_rtgi_soft_with(2, 67, true));
}

#[cfg(test)]
#[test]
fn rtgi_soft_half_rate_every_third_frame() {
    assert_eq!(parse_rtgi_soft_half_rate(Some("3")), 3);
    for frame in 0..RTGI_SOFT_WARMUP_FRAMES {
        assert!(!should_skip_rtgi_soft_with(3, frame, true));
    }
    // rate=3 → run frames 66, 69, … (mod 3 == 0); skip the rest after warmup.
    assert!(should_skip_rtgi_soft_with(3, 64, true));
    assert!(should_skip_rtgi_soft_with(3, 65, true));
    assert!(!should_skip_rtgi_soft_with(3, 66, true));
    assert!(should_skip_rtgi_soft_with(3, 67, true));
    assert!(should_skip_rtgi_soft_with(3, 68, true));
    assert!(!should_skip_rtgi_soft_with(3, 69, true));
}

#[cfg(test)]
#[test]
fn bvh_refit_cadence_default_never_skips() {
    assert_eq!(parse_bvh_refit_cadence(None), 0);
    assert_eq!(parse_bvh_refit_cadence(Some("")), 0);
    assert_eq!(parse_bvh_refit_cadence(Some("0")), 0);
    assert_eq!(parse_bvh_refit_cadence(Some("1")), 0);
    assert_eq!(parse_bvh_refit_warmup(None), BVH_REFIT_DEFAULT_WARMUP);
    assert_eq!(parse_bvh_refit_warmup(Some("")), BVH_REFIT_DEFAULT_WARMUP);
    assert_eq!(parse_bvh_refit_warmup(Some("80")), 80);
    for frame in [0, 160, 999] {
        assert!(
            !should_skip_bvh_refit_with(0, frame, 160, 0),
            "cadence 0 must never skip frame {frame}"
        );
        assert!(!should_skip_bvh_refit_with(1, frame, 160, 0));
    }
}

#[cfg(test)]
#[test]
fn bvh_refit_cadence_warmup_then_every_third_atomic() {
    assert_eq!(parse_bvh_refit_cadence(Some("3")), 3);
    let warmup = 160u64;
    let cadence = 3u32;
    for frame in 0..warmup {
        assert!(
            !should_skip_bvh_refit_with(cadence, frame, warmup, 0),
            "warmup frame {frame} must run 100%"
        );
    }
    // After warmup: frames 160, 163, 166… run; intermediates skip (whole frame).
    for frame in warmup..warmup + 12 {
        let skip = should_skip_bvh_refit_with(cadence, frame, warmup, 0);
        let expect_run = (frame - warmup) % u64::from(cadence) == 0;
        assert_eq!(!skip, expect_run, "frame {frame}");
    }
    assert!(!should_skip_bvh_refit_with(cadence, 160, warmup, 0));
    assert!(should_skip_bvh_refit_with(cadence, 161, warmup, 0));
    assert!(should_skip_bvh_refit_with(cadence, 162, warmup, 0));
    assert!(!should_skip_bvh_refit_with(cadence, 163, warmup, 0));
    assert!(!should_skip_bvh_refit_with(cadence, 166, warmup, 0));
}

#[cfg(test)]
#[test]
fn bvh_refit_cadence_new_pipeline_rearms_burst() {
    let cadence = 3u32;
    let warmup = 160u64;
    // Past warmup, a skip-eligible frame would skip without burst…
    assert!(should_skip_bvh_refit_with(cadence, 161, warmup, 0));
    // …but a brand-new is_builder pipeline re-arms >= 8 full-rate frames.
    let burst = bvh_refit_burst_on_new_pipeline(0);
    assert!(burst >= BVH_REFIT_NEW_PIPE_BURST);
    for left in (1..=burst).rev() {
        assert!(
            !should_skip_bvh_refit_with(cadence, 161, warmup, left),
            "burst left={left} must force full rate"
        );
    }
    assert!(should_skip_bvh_refit_with(cadence, 161, warmup, 0));
}

#[cfg(test)]
#[test]
fn rtgi_soft_hashes_parse_defaults_and_overrides() {
    let defaults = parse_rtgi_soft_hashes(None);
    assert_eq!(defaults.len(), 5);
    assert_eq!(defaults[0], "b5aeed17cd88c433");
    assert_eq!(defaults[4], "2a08ee16bcd5e3a8");
    assert_eq!(parse_rtgi_soft_hashes(Some("")), defaults);

    let custom = parse_rtgi_soft_hashes(Some("AABBCCDDEEFF0011, 1122334455667788"));
    assert_eq!(custom, vec!["aabbccddeeff0011", "1122334455667788"]);

    let mixed = parse_rtgi_soft_hashes(Some("b5aeed17cd88c433,not-a-hash,3048643ae4211a69"));
    assert_eq!(mixed, vec!["b5aeed17cd88c433", "3048643ae4211a69"]);
}

#[cfg(test)]
#[test]
fn note_descriptor_copy_hull_check_aligns_and_queues_heap_copies() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }

    // Pure alignment & boundary clipping across resource (32B) and sampler (16B) heaps.
    let heaps = [
        (0x1000u64, 0x1080u64, false, 4usize, true),
        (0x2000u64, 0x2040u64, true, 4usize, true),
    ];
    assert_eq!(descriptor_copy_ranges(&heaps, 0x0f00, 0x1000), Vec::new());
    assert_eq!(descriptor_copy_ranges(&heaps, 0x1080, 0x1100), Vec::new());
    assert_eq!(descriptor_copy_ranges(&heaps, 0x1010, 0x1030), vec![(0x1000, 2, 32)]);
    assert_eq!(descriptor_copy_ranges(&heaps, 0x0fe0, 0x1020), vec![(0x1000, 1, 32)]);
    assert_eq!(descriptor_copy_ranges(&heaps, 0x2008, 0x2024), vec![(0x2000, 3, 16)]);

    // Live hull + deferred queueing when raw memcpy writes into a shader-visible heap.
    let mut slots = Box::new([[0u32; 8]; 4]);
    let start = slots.as_mut_ptr() as u64;
    let end = start + 4 * 32;
    let outside = Box::new([0u32; 8]);
    let _ = take_deferred();

    heap_created(start, false, 4, false);
    assert!(HEAP_HULL_MIN.load(Ordering::Acquire) <= start);
    assert!(HEAP_HULL_MAX.load(Ordering::Acquire) >= end);

    let key = 0x5d00_1234usize;
    crate::descriptor::record(outside.as_ptr() as u64, crate::descriptor::View::Shader(key, None));
    let rec: [u8; 12] = unsafe { std::ptr::read_unaligned(outside.as_ptr().cast()) };

    {
        let _defer = TestDeferGuard::enter();
        // Copy completely outside the heap hull: fast-path no-op, queues nothing.
        note_descriptor_copy(0x1000, 32);
        assert!(take_deferred().is_empty(), "copy outside HEAP_HULL must enqueue nothing");

        // Raw byte copy into slot 1 of the shader-visible heap + note_descriptor_copy.
        slots[1] = *outside;
        note_descriptor_copy((start + 32 + 4) as usize, 16);
        let ops = take_deferred();
        assert_eq!(ops.len(), 1, "raw copy into heap must enqueue aligned mirror op");
        assert!(matches!(
            ops[0],
            DeferredOp::Copied { handle, record, in_heap: true } if handle == start + 32 && record == rec
        ));
    }

    crate::descriptor::forget(key);
    heap_released(start);
    let _ = take_deferred();
    drop((outside, slots));
}

#[cfg(test)]
#[test]
fn apply_prepared_deferred_mirrors_overwritten_vvie_record_in_heap() {
    use super::memory::{PoolInfo, PoolObserver};

    let _serial = TITLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let Some(region) = baremetal_metal::mem::Region::new(0x10000, None) else {
        return;
    };
    let base = region.ptr as usize;
    let pool_info = PoolInfo { id: usize::MAX - 0x199, base, len: 0x4000, memory_entry: None };
    let mut slots = Box::new([[0u32; 8]; 4]);
    let start = slots.as_mut_ptr() as u64;

    pools().pool_created(&pool_info);
    pools().mapped(base, 0x4000, &pool_info, 0);
    heap_created(start, false, 4, false);
    let cleanup = DeferredTitleCleanup {
        holder: None,
        keys: Vec::new(),
        heap_start: Some(start),
        pool_info: Some(pool_info),
    };
    with_title(|t| heap_of(t, start)).flatten().expect("a host heap");

    let slot0 = start;
    let mut staging_b = [0u32; 8];
    crate::descriptor::create_cbv(std::ptr::null_mut(), &[base as u32, (base >> 32) as u32, 256, 0], slot0);
    let rec_a: [u8; 12] = unsafe { std::ptr::read_unaligned(slot0 as *const [u8; 12]) };
    crate::descriptor::create_cbv(
        std::ptr::null_mut(),
        &[(base + 256) as u32, ((base + 256) >> 32) as u32, 256, 0],
        staging_b.as_mut_ptr() as u64,
    );
    let rec_b: [u8; 12] = unsafe { std::ptr::read_unaligned(staging_b.as_ptr().cast()) };
    assert_ne!(rec_a, rec_b);
    assert_eq!(&rec_b[..4], b"vVIE");

    let _ = take_deferred();
    {
        let _defer = TestDeferGuard::enter();
        // Enqueue a deferred `Copied` for `rec_a`, then overwrite the slot in place with `rec_b`
        // (simulating an untracked write before drain).
        enqueue_deferred(DeferredOp::Copied { handle: slot0, record: rec_a, in_heap: true });
        slots[0] = staging_b;
    }

    let mut prepared = prepare_deferred_offlock();
    with_title_draining_kind(Metric::HoldSubmit, &mut prepared, |t| {
        assert_eq!(
            t.host.mirrored_record(slot0),
            Some(rec_b),
            "apply_prepared_deferred must realize+mirror overwritten vVIE record instead of dropping it"
        );
    });
    drain_offlock_arenas();
    recycle_prepared(prepared);

    drop(cleanup);
    drop(slots);
    drop(region);
}
