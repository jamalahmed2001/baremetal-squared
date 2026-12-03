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

use super::memory::{PoolObserver, PoolTable};
use super::state::Graphics;
use super::title::{Guessed, Pipe, TargetFormats, Title, TitleList, Wait};
use crate::object::This;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use victory_backend::resources::{HeapKind, ResourceBackend};
use victory_metal::frame_time::{self, Metric, Timer};
use victory_metal::metal::Metal;

pub type MetalTitle = Title<Metal>;
pub type MetalList = TitleList<Metal>;

struct Shared(MetalTitle);
// SAFETY: every access to the title's `Rc`s and Objective-C objects is under `TITLE`.
unsafe impl Send for Shared {}

static TITLE: Mutex<Option<Shared>> = Mutex::new(None);
/// Live title for [`super::packet`] worker encode (no TITLE mutex). Set under TITLE at ensure.
static PACKET_TITLE: AtomicPtr<MetalTitle> = AtomicPtr::new(std::ptr::null_mut());
static TIMER_PENDING: AtomicBool = AtomicBool::new(true);
/// Set by refresh when depth ≥ 2 advanced a piece and more held work remains (skip timer sleep).
static TIMER_MORE_PIECES: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);
static POOLS: OnceLock<Arc<PoolTable>> = OnceLock::new();

/// The table of the title's memory pools. Feed it through [`pool_observer`].
pub fn pools() -> &'static Arc<PoolTable> {
    POOLS.get_or_init(Default::default)
}

/// Crash diagnostics: what GPU memory or views cover `at`, if the native host is up.
pub fn describe(at: u64) -> Option<String> {
    let guard = TITLE.try_lock().ok()?;
    guard.as_ref().map(|t| t.0.host.describe(at))
}

/// Live title-span cover for av-trace (no `TITLE`; needs `VICTORY_TRACE_TITLE_WRITE=1`).
pub fn span_cover_line(at: u64) -> String {
    crate::native::span_cover::line(at as usize)
}

/// Freed-allocator cover for av-trace (`VICTORY_TRACE_FREED=1`).
pub fn freed_line(at: u64) -> String {
    crate::native::freed::line(at)
}

/// What `victory_hle`'s physical-memory observer forwards its four calls to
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
    held: Option<std::time::Instant>,
    kind: Metric,
    /// Callsite for [`frame_time::note_lock_site`] / [`note_lock`] (set only on real acquires).
    site: Option<(&'static str, u32)>,
    asked: Option<std::time::Instant>,
    got: Option<std::time::Instant>,
}

impl TitleGuard {
    fn kind(mut self, kind: Metric) -> Self {
        self.kind = kind;
        self
    }

    fn may_reclaim_memory(&self) -> bool {
        // Only genuine title D3D12 threads may drop deferred `RawMemory`, since `XMemFree` can
        // invoke a title hook (never run on the background timer thread or the Cocoa UI thread).
        matches!(
            self.kind,
            Metric::HoldSubmit
                | Metric::HoldResource
                | Metric::HoldList
                | Metric::HoldFence
                | Metric::HoldMirror
                | Metric::HoldSync
        )
    }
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

impl Drop for TitleGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        let may_reclaim = super::host::defer_own_buffer() && self.may_reclaim_memory();
        #[cfg(target_os = "macos")]
        let mut ready_memory = Vec::new();
        if let Some(guard) = self.guard.as_mut() {
            #[cfg(target_os = "macos")]
            if may_reclaim && let Some(t) = guard.as_mut() {
                ready_memory = t.0.host.take_ready_memory();
            }
            TIMER_PENDING.store(guard.as_ref().is_some_and(|t| t.0.timer_needed()), Ordering::Release);
        }
        if let (Some(site), Some(asked), Some(got)) = (self.site, self.asked, self.got) {
            let wait = got.saturating_duration_since(asked);
            let hold = got.elapsed();
            if frame_time::enabled() {
                frame_time::note_lock_site(site.0, site.1, wait, hold);
            }
            if lock_traced() {
                note_lock(site, wait, hold);
            }
            if super::submit_owned::on_worker() {
                super::submit_owned::note_title_take(wait + hold);
            }
        }
        if let Some(held) = self.held {
            frame_time::lock_released(held, self.kind);
        }
        // Unlock `TITLE` before dropping deferred host memory (`XMemFree` must never run under
        // `TITLE`).
        drop(self.guard.take());
        #[cfg(target_os = "macos")]
        drop(ready_memory);
    }
}

static TITLE_TAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// Preferred lock-site label for the next [`lock`] / [`try_lock`] (nested scopes restore).
    static LOCK_SITE: std::cell::Cell<Option<(&'static str, u32)>> = const { std::cell::Cell::new(None) };
}

struct SiteScope {
    prev: Option<(&'static str, u32)>,
}

impl SiteScope {
    #[track_caller]
    fn push() -> Self {
        let at = std::panic::Location::caller();
        let prev = LOCK_SITE.with(|c| c.replace(Some((at.file(), at.line()))));
        Self { prev }
    }

    fn push_named(file: &'static str, line: u32) -> Self {
        let prev = LOCK_SITE.with(|c| c.replace(Some((file, line))));
        Self { prev }
    }
}

impl Drop for SiteScope {
    fn drop(&mut self) {
        LOCK_SITE.with(|c| c.set(self.prev));
    }
}

fn lock_site() -> Option<(&'static str, u32)> {
    LOCK_SITE.with(|c| c.get())
}

fn lock() -> TitleGuard {
    TITLE_TAKES.fetch_add(1, Ordering::Relaxed);
    let asked = std::time::Instant::now();
    let waiting = frame_time::start();
    let guard = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    let got = std::time::Instant::now();
    let held = waiting.map(frame_time::lock_acquired);
    TitleGuard {
        guard: Some(guard),
        held,
        kind: Metric::HoldOther,
        site: Some(lock_site().unwrap_or(("glue::lock", 0))),
        asked: Some(asked),
        got: Some(got),
    }
}

fn try_lock() -> Option<TitleGuard> {
    // Submit-owned / packet encode owns the raw title via ENCODING; do not race it.
    if super::packet::encoding() {
        return None;
    }
    // Parallel encode / split TRANSLATE: timer must not pump the same Title mutably under try_lock.
    if (super::exec::title_free() || super::exec::split()) && super::exec::encoding_active() {
        return None;
    }
    let asked = std::time::Instant::now();
    let waiting = frame_time::start();
    let guard = TITLE.try_lock().ok()?;
    TITLE_TAKES.fetch_add(1, Ordering::Relaxed);
    let got = std::time::Instant::now();
    let held = waiting.map(frame_time::lock_acquired);
    Some(TitleGuard {
        guard: Some(guard),
        held,
        kind: Metric::HoldOther,
        site: Some(lock_site().unwrap_or(("glue::try_lock", 0))),
        asked: Some(asked),
        got: Some(got),
    })
}

#[cfg(test)]
pub(crate) fn title_lock_takes() -> u64 {
    TITLE_TAKES.load(Ordering::Relaxed)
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
/// under the caller's line. With `VICTORY_TRACE_FRAME_TIME`, every real TITLE acquire is attributed
/// via [`SiteScope`] → [`lock`] / [`try_lock`] (nested reuse does not invent a site take).
#[track_caller]
fn with_title_kind<R>(kind: Metric, f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    let _site = SiteScope::push();
    with_title_untraced(kind, f)
}

/// Soft release after this many ops so one thread does not keep TITLE forever.
const RUN_OP_LIMIT: usize = 256;

/// Target of a held TITLE run: consecutive mirrors, or consecutive ops on one list.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RunKind {
    Mirror,
    List(usize),
}

struct HeldRun {
    guard: TitleGuard,
    kind: RunKind,
    ops: usize,
}

/// Soft flush size for Create*View mirrors queued without holding TITLE between COM returns.
const PENDING_MIRROR_FLUSH: usize = 64;

/// Soft flush size for Create*Resource / release ops queued the same way (prologue buffer storm).
const PENDING_RESOURCE_FLUSH: usize = 64;

/// Soft flush size for draw/dispatch list COM calls (take-storm frames: one TITLE take per call).
const PENDING_LIST_FLUSH: usize = 64;

thread_local! {
    static TITLE_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LOCK_BATCH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static HELD_RUN: std::cell::RefCell<Option<HeldRun>> = const { std::cell::RefCell::new(None) };
    static HELD_TITLE: std::cell::Cell<*mut MetalTitle> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    /// True while [`flush_pending_list_ops`] applies a batch — re-entrant COM helpers must not re-queue.
    static FLUSHING_LIST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static PENDING_MIRRORS: Mutex<Vec<(u64, bool)>> = Mutex::new(Vec::new());

/// Create/release of title resources queued under `VICTORY_LOCK_BATCH` (FIFO; flush before mirrors).
/// Pointers are title COM object addresses (usize); applied under TITLE only.
#[derive(Clone)]
enum PendingResource {
    Buffer {
        res: usize,
        addr: u64,
        len: u64,
        own: bool,
    },
    Texture {
        res: usize,
    },
    Released {
        res: usize,
    },
    PipelineReleased {
        pipeline: usize,
    },
}

static PENDING_RESOURCES: Mutex<Vec<PendingResource>> = Mutex::new(Vec::new());

/// List COM shapes that storm TITLE takes on draw-heavy frames (run 1250). Queued under
/// `VICTORY_LOCK_BATCH` like Create*Resource — flush every [`PENDING_LIST_FLUSH`] or on the next
/// non-queued list/submit/mirror take. Never parks TITLE across a COM return (runs 389–393).
#[derive(Clone)]
enum PendingListOp {
    Dispatch {
        list: usize,
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchThreads {
        list: usize,
        threads: [u32; 3],
    },
    DispatchMesh {
        list: usize,
        groups: [u32; 3],
        record: Option<u64>,
        count: Option<u64>,
        stride: u32,
        n: u32,
    },
    ExecuteIndirect {
        list: usize,
        command: crate::signature::Command,
        stride: u32,
        max: u32,
        records: u64,
        count: Option<u64>,
    },
    Draw {
        list: usize,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    DrawIndexed {
        list: usize,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    SetHeaps {
        list: usize,
        heaps: Vec<usize>,
    },
}

static PENDING_LIST: Mutex<Vec<PendingListOp>> = Mutex::new(Vec::new());

fn publish_packet_title(guard: &mut TitleGuard) {
    if let Some(shared) = guard.as_mut() {
        PACKET_TITLE.store(std::ptr::from_mut(&mut shared.0), Ordering::Release);
    }
}

fn fill_title_tex_from_metal(key: usize, dst: *mut u8, len: usize) -> bool {
    with_title(|t| {
        let Some(tex) = t.textures.get(&key) else {
            return false;
        };
        if tex.info.size != len {
            return false;
        }
        // SAFETY: restore owns `dst..+len` (texture payload).
        let tiled = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        super::textures::download(&t.host.backend, &tex.texture, &tex.info, tiled).is_ok()
    })
    .unwrap_or(false)
}

fn ensure_title(guard: &mut TitleGuard) -> bool {
    if guard.is_some() {
        publish_packet_title(guard);
        return true;
    }
    if FAILED.load(Ordering::Relaxed) {
        return false;
    }
    match Metal::new() {
        Ok(metal) => {
            let console = crate::console::current();
            let (gpu_optimal, standard) = console.title_memory();
            let budget = super::textures::texture_budget(
                std::env::var("VICTORY_METAL_TEXTURE_BUDGET_MB").ok().as_deref(),
                victory_metal::metal::physical_memory(),
            );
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
            tracing::info!(
                no_inline = no_inline_compiles(),
                "pipeline compiles: frame waits off by default (VICTORY_INLINE_COMPILES=1 restores)"
            );
            let mut title = Title::new(metal, pools().clone());
            title.set_texture_budget(budget);
            **guard = Some(Shared(title));
            publish_packet_title(guard);
            #[cfg(target_os = "macos")]
            super::title_tex_release::register_fill(fill_title_tex_from_metal);
            start_timer();
            true
        }
        Err(e) => {
            FAILED.store(true, Ordering::Relaxed);
            tracing::warn!(error = %e, "no native host GPU");
            false
        }
    }
}

fn with_title_untraced<R>(kind: Metric, f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    if FAILED.load(Ordering::Relaxed) {
        return None;
    }
    // Packet worker encodes off TITLE under SUBMIT; guest host paths wait so the raw title
    // pointer is exclusive for that window (lock_max_hold no longer includes encode).
    super::packet::wait_if_encoding();
    // Resource registrations must land before mirrors that realize them.
    if !matches!(kind, Metric::HoldResource) {
        flush_pending_resources();
    }
    if !matches!(kind, Metric::HoldMirror | Metric::HoldResource) {
        flush_pending_mirrors();
    }
    // Queued draw/dispatch land before submit / fence / sync takes.
    if !matches!(kind, Metric::HoldMirror | Metric::HoldResource | Metric::HoldList) {
        flush_pending_list_ops();
    }
    let live = HELD_TITLE.get();
    if !live.is_null() {
        TITLE_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        // SAFETY: pointer set only for the duration of run_with_guard on this thread.
        let r = f(unsafe { &mut *live });
        TITLE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        return Some(r);
    }
    // Reuse a held run's TITLE so a nested/intervening take cannot deadlock.
    let reused = HELD_RUN.with(|cell| cell.borrow_mut().take());
    if let Some(mut held) = reused {
        held.guard.kind = kind;
        let r = run_with_guard(&mut held.guard, f);
        HELD_RUN.with(|cell| *cell.borrow_mut() = Some(held));
        return r;
    }
    if !matches!(kind, Metric::HoldMirror) {
        flush_pending_mirrors();
    }
    let mut guard = lock().kind(kind);
    if !ensure_title(&mut guard) {
        return None;
    }
    run_with_guard(&mut guard, f)
}

fn lock_batch_on() -> bool {
    if let Some(v) = LOCK_BATCH_OVERRIDE.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LOCK_BATCH").as_deref() != Ok("0"))
}

#[cfg(test)]
pub(crate) fn with_lock_batch<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = LOCK_BATCH_OVERRIDE.replace(Some(on));
    let r = f();
    LOCK_BATCH_OVERRIDE.set(prev);
    end_held_run();
    flush_pending_resources();
    flush_pending_mirrors();
    flush_pending_list_ops();
    r
}

/// Release a held TITLE run (end of list, submit, tests, soft limit).
pub(crate) fn end_held_run() {
    HELD_RUN.with(|h| {
        *h.borrow_mut() = None;
    });
}

fn end_held_run_if(kind: RunKind) {
    HELD_RUN.with(|h| {
        let end = h.borrow().as_ref().is_some_and(|r| r.kind == kind);
        if end {
            *h.borrow_mut() = None;
        }
    });
}

fn run_with_guard<R>(guard: &mut TitleGuard, f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    guard.as_mut().map(|t| {
        TITLE_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        HELD_TITLE.set(&mut t.0 as *mut MetalTitle);
        let r = f(&mut t.0);
        HELD_TITLE.set(std::ptr::null_mut());
        TITLE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        r
    })
}

/// Apply `f` under TITLE. Reuses a held run of the same `kind` when one is open on this thread
/// (explicit `with_held_run` / nested); otherwise one take for this call — never parks TITLE
/// across a COM return (that idled the GPU: runs 389–393). Pending resource registrations and
/// Create*View mirrors flush first so a later list/submit take sees them without a per-op acquire.
#[track_caller]
fn with_run_title<R>(kind: RunKind, metric: Metric, f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    if !lock_batch_on() {
        return with_title_kind(metric, f);
    }
    if FAILED.load(Ordering::Relaxed) {
        return None;
    }
    flush_pending_resources();
    if !matches!(kind, RunKind::Mirror) {
        flush_pending_mirrors();
    }
    // Non-list takes (and list takes that are not applying a pending batch) drain queued COM ops.
    if !matches!(kind, RunKind::List(_)) || !FLUSHING_LIST.get() {
        if !matches!(kind, RunKind::Mirror) {
            flush_pending_list_ops();
        }
    }
    let live = HELD_TITLE.get();
    if !live.is_null() {
        TITLE_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        // SAFETY: pointer set only for the duration of run_with_guard on this thread.
        let r = f(unsafe { &mut *live });
        TITLE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        return Some(r);
    }
    let _site = SiteScope::push();
    HELD_RUN.with(|cell| {
        let reuse = matches!(
            cell.borrow().as_ref(),
            Some(h) if h.kind == kind && h.ops < RUN_OP_LIMIT
        );
        if reuse {
            let mut held = cell.borrow_mut().take().expect("held run");
            held.guard.kind = metric;
            let r = run_with_guard(&mut held.guard, f);
            held.ops = held.ops.saturating_add(1);
            *cell.borrow_mut() = Some(held);
            return r;
        }
        // Singular call: take, apply, release. No cross-COM hold.
        let mut guard = lock().kind(metric);
        if !ensure_title(&mut guard) {
            return None;
        }
        if matches!(kind, RunKind::Mirror) {
            frame_time::count(Metric::MirrorBatches, 1);
        }
        run_with_guard(&mut guard, f)
    })
}

/// Open a TITLE run for `kind` for the duration of `f` so consecutive ops inside share one take.
#[track_caller]
fn with_held_run<R>(kind: RunKind, metric: Metric, f: impl FnOnce() -> R) -> Option<R> {
    if !lock_batch_on() {
        return Some(f());
    }
    if FAILED.load(Ordering::Relaxed) {
        return None;
    }
    let _site = SiteScope::push();
    HELD_RUN.with(|cell| {
        *cell.borrow_mut() = None;
        let mut guard = lock().kind(metric);
        if !ensure_title(&mut guard) {
            return None;
        }
        if matches!(kind, RunKind::Mirror) {
            frame_time::count(Metric::MirrorBatches, 1);
        }
        *cell.borrow_mut() = Some(HeldRun { guard, kind, ops: 0 });
        let r = f();
        flush_pending_mirrors();
        flush_pending_list_ops();
        *cell.borrow_mut() = None;
        Some(r)
    })
}

/// TITLE held across consecutive ops on the same list; list mutex taken per op.
#[track_caller]
fn with_run_list<R>(
    this: This,
    metric: Metric,
    f: impl FnOnce(&mut MetalTitle, &mut MetalList) -> R,
) -> Option<R> {
    if this.is_null() {
        return None;
    }
    flush_pending_for_list(this);
    with_run_title(RunKind::List(this as usize), metric, |t| {
        let mut list = crate::list::native(this).lock().unwrap_or_else(|e| e.into_inner());
        resolve_pending_roots(t, &mut list);
        f(t, &mut list)
    })
}

/// Resolve [`Root::PendingTable`] slots to heaps under TITLE (set without the lock).
fn resolve_pending_roots(t: &mut MetalTitle, l: &mut MetalList) {
    if !l.list.has_pending_tables() {
        return;
    }
    for compute in [false, true] {
        let n = if compute {
            l.list.compute_args().len()
        } else {
            l.list.graphics_args().0.len()
        };
        for slot in 0..n {
            let handle = {
                let roots = if compute {
                    l.list.compute_args()
                } else {
                    l.list.graphics_args().0
                };
                match roots.get(slot) {
                    Some(Some(super::list::Root::PendingTable(h))) => *h,
                    _ => continue,
                }
            };
            let Some((heap, index)) = heap_of(t, handle) else {
                // Same as the old root_table early-return: leave no Table Rc to drop.
                if compute {
                    l.list.set_compute_root_view(slot, 0);
                } else {
                    l.list.set_graphics_root_view(slot, 0);
                }
                continue;
            };
            if compute {
                l.list.set_compute_root_table(slot, &heap, index);
            } else {
                l.list.set_graphics_root_table(slot, &heap, index);
            }
        }
    }
}

/// Moves held work and fence values along. try_lock (no TITLE wait); idle ticks back off to 8 ms.
fn start_timer() {
    let _ = std::thread::Builder::new()
        .name("victory native host".into())
        .spawn(|| {
            victory_platform::thread::apply_host_role(
                victory_platform::qos::HostQosRole::Interactive,
            );
            let idle_check = std::env::var("VICTORY_TIMER_IDLE").as_deref() != Ok("0");
            let mut sleep_ms = 1u64;
            loop {
                // Depth ≥ 2 drains with TITLE released between pieces: skip sleep while work advances.
                if sleep_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                }
                if idle_check && !TIMER_PENDING.load(Ordering::Acquire) {
                    frame_time::count(Metric::TimerSkipped, 1);
                    sleep_ms = 1;
                    continue;
                }
                let _site = SiteScope::push_named("timer refresh", 0);
                let Some(mut guard) = try_lock() else {
                    frame_time::count(Metric::TimerBusy, 1);
                    sleep_ms = 1;
                    continue;
                };
                guard = guard.kind(Metric::HoldTimer);
                let mut progressed = false;
                if let Some(t) = guard.as_mut() {
                    frame_time::count(Metric::TimerTicks, 1);
                    TITLE_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
                    progressed = refresh(&mut t.0);
                    TITLE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
                }
                let more_pieces = TIMER_MORE_PIECES.swap(false, Ordering::AcqRel);
                drop(guard);
                if progressed {
                    // Yield TITLE between pieces without a 1 ms gap when another piece is ready.
                    sleep_ms = if more_pieces { 0 } else { 1 };
                } else {
                    frame_time::count(Metric::TimerIdle, 1);
                    sleep_ms = timer_backoff_ms(sleep_ms.max(1));
                }
            }
        });
}

pub(super) fn timer_backoff_ms(prev: u64) -> u64 {
    (prev.saturating_mul(2)).clamp(1, 8)
}

fn order_wait_snapshot(
    t: &MetalTitle,
) -> (
    Vec<victory_metal::HeldMemWait>,
    Vec<victory_metal::TitleOrderState>,
) {
    let memory = t.host.memory();
    let read = |address: u64, bytes: u8| super::title::read_title(&memory, address, bytes);
    let held = t
        .held
        .blocked(&read)
        .into_iter()
        .filter(|(.., since, unmet)| *since >= std::time::Duration::from_secs(1) && !unmet.is_empty())
        .flat_map(|(q, _, since, unmet)| {
            let held_ms = since.as_millis().min(u128::from(u64::MAX)) as u64;
            unmet.into_iter().map(move |w| victory_metal::HeldMemWait {
                queue: q,
                address: w.address,
                reference: w.reference,
                now: read(w.address, w.bytes),
                held_ms,
            })
        })
        .collect();
    let orders = t
        .backend_queues()
        .map(|(title_queue, q)| {
            let (done, made) = q.order_state();
            victory_metal::TitleOrderState {
                title_queue,
                metal_queue: q.metal_id(),
                done,
                made,
                held: t.held.holds_work(title_queue),
            }
        })
        .collect();
    (held, orders)
}

fn refresh(t: &mut MetalTitle) -> bool {
    // Fences first; TimerPump/host.execute only when a queue still holds work.
    let mut fences_moved = false;
    {
        let _fences = Timer::new(Metric::TimerFences);
        for (fence, value) in t.completed() {
            fences_moved |= crate::fence::sync_host_changed(fence as This, value);
        }
    }
    // #721: with coalesce on, give an imminent submit one periodic refresh without a pump.
    let should_pump = !super::timer_coalesce::coalesce_pump()
        || t.timer_should_pump(super::timer_coalesce::SubmitHandoff::imminent());
    let pumped = if t.holds() && should_pump {
        let _pump = Timer::new(Metric::TimerPump);
        if super::frame_depth::frame_depth() >= 2 && !super::feed_ahead::feed_ahead() {
            t.pump_budget(Some(1))
        } else {
            t.pump()
        }
    } else {
        false
    };
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|l| l.elapsed().as_secs() >= 5) && super::timer_coalesce::stuck_scan_due()
        {
            let stuck = t.stuck(std::time::Duration::from_secs(2));
            if !stuck.is_empty() {
                *last = Some(std::time::Instant::now());
                tracing::warn!("pending queue work or incomplete fence: {stuck:?}");
                // What a held queue or a fence waits for may be owed by a command buffer the GPU
                // lost (out of memory): those are paid from the CPU so the title goes on.
                let lost = victory_metal::gfx::recover_lost();
                if lost > 0 {
                    tracing::warn!("recovered {lost} command buffers the GPU never reported on");
                }
                // Nothing is submitted while every queue is held, so the per-submission report
                // of command buffers the GPU has not finished would stay silent.
                if env_set!("VICTORY_TRACE_GPU_FAILS") {
                    let flying = victory_metal::gfx::report_in_flight();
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
                if victory_metal::order_wait_traced() {
                    let cbs = victory_metal::gfx::order_wait_flights();
                    let (held, orders) = order_wait_snapshot(t);
                    for line in victory_metal::format_order_wait_join(&cbs, &held, &orders) {
                        tracing::warn!("{line}");
                    }
                }
            }
        }
    }
    // Stash whether another piece is ready so the timer can skip sleep (not fence-only wakes).
    TIMER_MORE_PIECES.store(
        pumped && super::frame_depth::frame_depth() >= 2 && t.holds(),
        Ordering::Release,
    );
    // Fence-only wakes must not keep the 1 ms poll; hold_timer is host.execute under TITLE.
    pumped || (fences_moved && t.holds())
}

/// End of list recording (`Close`): release a held TITLE run for this list.
pub(crate) fn finish_list(this: This) {
    if this.is_null() {
        return;
    }
    flush_pending_for_list(this);
    flush_pending_list_ops();
    end_held_run_if(RunKind::List(this as usize));
}

/// Runs `f` on the native host and a title list's recording.
/// With `VICTORY_LOCK_BATCH`, consecutive calls for the same list share one TITLE take.
#[track_caller]
pub(crate) fn with_list<R>(
    this: This,
    f: impl FnOnce(&mut MetalTitle, &mut MetalList) -> R,
) -> Option<R> {
    with_run_list(this, Metric::HoldList, f)
}

/// Only operations which cannot clone/drop an Rc or touch the host may use this helper.
/// The caller owns a live list reference. Its mutex excludes other recording and snapshots; release it
/// before acquiring TITLE. Root-table replacement and list reset therefore stay on with_list.
fn with_plain_list<R>(this: This, f: impl FnOnce(&mut MetalList) -> R) -> Option<R> {
    if this.is_null() { return None; }
    // A queued draw (`97623091` LOCK_BATCH) reads this list's state when it flushes, so a state op
    // applied here must stay in order with it: flush the pending draws first. Without this the
    // state was applied immediately while the draws waited, so a `DrawIndexed` flushed after its
    // index buffer had already been changed or cleared and was dropped as "indexed draw without an
    // index buffer" - the intro's guessed-pipeline background drew black (#regression).
    flush_pending_for_list(this);
    flush_pending_list_ops();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_LIST_LOCAL").as_deref() != Ok("0")) {
        return with_list(this, |_, l| f(l));
    }
    let mut list = crate::list::native(this).lock().unwrap_or_else(|e| e.into_inner());
    frame_time::count(Metric::ListLocal, 1);
    Some(f(&mut list))
}

// --- queues and fences ---

/// `VICTORY_SUBMIT_THREAD=1`: what the "victory submit" thread runs, in the order the title's
/// calls came. Submissions, queue signals and waits, queue releases and presents all go through
/// the one [`Fifo`], so a fence is signalled only after the work submitted before it.
enum Job {
    /// `(list, Some(recording))`, or `(list, None)` to re-execute a kept recording.
    Submit { queue: usize, lists: Vec<(usize, Option<MetalList>)> },
    ForgetList(usize),
    Signal { queue: usize, fence: usize, initial: u64, value: u64 },
    Wait { queue: usize, fence: usize, initial: u64, value: u64 },
    QueueReleased(usize),
    Present { queue: usize, keys: Vec<usize> },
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

/// Recordings the submit thread has run, by list: D3D12 lets a closed list be executed again
/// without `Reset`. Dropped on `Reset` or release ([`Job::ForgetList`]) or when re-recorded.
struct Kept<T>(std::collections::HashMap<usize, T>);

impl<T> Kept<T> {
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
    static KEPT: std::cell::RefCell<Kept<MetalList>> = std::cell::RefCell::new(Kept(std::collections::HashMap::new()));
}

struct Queued(Job);
// SAFETY: `Rc`s inside a queued recording are moved by value and only dropped under TITLE.
unsafe impl Send for Queued {}

struct Fifo<J: Send + 'static> {
    tx: std::sync::mpsc::SyncSender<J>,
    depth: Arc<AtomicUsize>,
}

impl<J: Send + 'static> Fifo<J> {
    fn spawn(name: &str, capacity: usize, mut run: impl FnMut(J) + Send + 'static) -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
        let depth = Arc::new(AtomicUsize::new(0));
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

    /// Blocks while the bounded queue is full (`sync_channel` capacity); runs inline if the
    /// consumer is gone.
    fn push(&self, job: J) -> Result<(), J> {
        let depth = self.depth.fetch_add(1, Ordering::AcqRel) + 1;
        frame_time::maximum(Metric::SubmitQueueDepth, depth as u64);
        self.tx.send(job).map_err(|e| {
            self.depth.fetch_sub(1, Ordering::AcqRel);
            e.0
        })
    }
}

const SUBMIT_QUEUE: usize = 96;

/// Whether SUBMIT_THREAD may start. `Err` = refuse (both SUBMIT_OWNED). `Ok(false)` = stay sync.
fn submit_thread_may_start(submit_thread: bool, packet: bool, sync_model: bool, owned: bool) -> Result<bool, &'static str> {
    if !submit_thread {
        return Ok(false);
    }
    if owned {
        return Err("VICTORY_SUBMIT_THREAD and VICTORY_SUBMIT_OWNED cannot both be set");
    }
    if packet || sync_model {
        return Ok(false);
    }
    Ok(true)
}

fn submit_worker() -> Option<&'static Fifo<Queued>> {
    static WORKER: OnceLock<Option<Fifo<Queued>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            if cfg!(test) {
                return None;
            }
            let want = std::env::var("VICTORY_SUBMIT_THREAD").as_deref() == Ok("1");
            match submit_thread_may_start(
                want,
                super::packet::enabled(),
                super::sync_model::enabled(),
                super::submit_owned::enabled(),
            ) {
                Err(msg) => {
                    tracing::error!("{msg}: aborting");
                    std::process::abort();
                }
                Ok(false) => {
                    if want && (super::packet::enabled() || super::sync_model::enabled()) {
                        tracing::warn!("VICTORY_SUBMIT_THREAD ignored while PACKET_SPLIT or SYNC_MODEL is on");
                    }
                    None
                }
                Ok(true) => Fifo::spawn("victory submit", SUBMIT_QUEUE, |Queued(job)| {
                    let _busy = Timer::new(Metric::SubmitBusy);
                    let kind = job.kind();
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(job))).is_err() {
                        tracing::error!("the submit thread panicked in a {kind} job: aborting");
                        std::process::abort();
                    }
                }),
            }
        })
        .as_ref()
}

fn enqueue(w: &Fifo<Queued>, job: Job) {
    let _enqueue = Timer::new(Metric::SubmitEnqueue);
    if let Err(Queued(job)) = w.push(Queued(job)) {
        run_job(job);
    }
}

fn send(job: Job) {
    match submit_worker() {
        Some(w) => enqueue(w, job),
        None => run_job(job),
    }
}

fn flush(w: &Fifo<Queued>) {
    let (tx, rx) = std::sync::mpsc::channel();
    if w.push(Queued(Job::Flush(tx))).is_ok() {
        let _ = rx.recv();
    }
}

fn retire_list(list: MetalList) {
    let _ = with_title(|_| drop(list));
}

fn run_job(job: Job) {
    match job {
        Job::Submit { queue, lists } => {
            let (keys, mut owned) = KEPT.with(|kept| {
                let mut kept = kept.borrow_mut();
                let (keys, replaced) = kept.store(lists);
                replaced.into_iter().for_each(retire_list);
                let owned: Vec<MetalList> = keys.iter().filter_map(|k| kept.0.remove(k)).collect();
                (keys, owned)
            });
            submit_now(queue as This, &mut Lists::Owned(&mut owned));
            KEPT.with(|kept| {
                let mut kept = kept.borrow_mut();
                for (k, rec) in keys.into_iter().zip(owned) {
                    kept.0.insert(k, rec);
                }
            });
        }
        Job::ForgetList(list) => {
            if let Some(recording) = KEPT.with(|kept| kept.borrow_mut().0.remove(&list)) {
                retire_list(recording);
            }
        }
        Job::Signal { queue, fence, initial, value } => {
            with_title_kind(Metric::HoldFence, |t| {
                let _ = t.ensure_queue(queue);
                t.signal_queue(queue, fence, initial, value);
            });
        }
        Job::Wait { queue, fence, initial, value } => {
            with_title_kind(Metric::HoldFence, |t| {
                let _ = t.ensure_queue(queue);
                t.wait_queue(queue, fence, initial, value);
            });
        }
        Job::QueueReleased(queue) => {
            with_title_kind(Metric::HoldResource, |t| t.forget_queue(queue));
        }
        Job::Present { queue, keys } => {
            present_now(queue, &keys);
        }
        Job::Flush(done) => {
            let _ = done.send(());
        }
    }
}

/// Where a submission's lists are: the title's, or ones the submit thread owns.
enum Lists<'a> {
    Live(&'a [This]),
    Owned(&'a mut [MetalList]),
}

impl Lists<'_> {
    fn each_mut(&mut self, mut f: impl FnMut(&mut MetalList)) {
        match self {
            Lists::Live(lists) => {
                for &l in lists.iter().filter(|l| !l.is_null()) {
                    f(&mut crate::list::native(l).lock().unwrap_or_else(|e| e.into_inner()));
                }
            }
            Lists::Owned(lists) => {
                for l in lists.iter_mut() {
                    f(l);
                }
            }
        }
    }

    fn each(&self, mut f: impl FnMut(&MetalList)) {
        match self {
            Lists::Live(lists) => {
                for &l in lists.iter().filter(|l| !l.is_null()) {
                    f(&crate::list::native(l).lock().unwrap_or_else(|e| e.into_inner()));
                }
            }
            Lists::Owned(lists) => {
                for l in lists.iter() {
                    f(l);
                }
            }
        }
    }
}


/// Shared by `submit` and `present`: PresentX must not run in submit's unlocked prepare window.
static SUBMIT_ORDER: Mutex<()> = Mutex::new(());

/// `ExecuteCommandLists`.
pub(crate) fn submit(queue: This, lists: &[This]) {
    frame_time::count(Metric::Submits, 1);
    if env_set!("VICTORY_TRACE_WRITES") {
        tracing::warn!("submit to queue {queue:p}: lists {lists:?}");
    }
    // Apply queued Create*View mirrors and draw/dispatch COM batches first.
    flush_pending_mirrors();
    for &l in lists.iter().filter(|l| !l.is_null()) {
        flush_pending_for_list(l);
    }
    flush_pending_list_ops();
    // Ops already applied under held runs; release this thread's hold before submit takes TITLE.
    end_held_run();
    if let Some(w) = submit_worker() {
        let live = || lists.iter().filter(|l| !l.is_null());
        let taken = live()
            .map(|&l| {
                let mut list = crate::list::native(l).lock().unwrap_or_else(|e| e.into_inner());
                if list.taken {
                    frame_time::count(Metric::SubmitReexec, 1);
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        tracing::warn!("a list executed again without Reset: resubmitting its kept recording")
                    });
                    return (l as usize, None);
                }
                let recording = std::mem::take(&mut *list);
                list.taken = true;
                (l as usize, Some(recording))
            })
            .collect();
        apply_drew();
        enqueue(w, Job::Submit { queue: queue as usize, lists: taken });
        return;
    }
    submit_now(queue, &mut Lists::Live(lists));
}

/// A list's kept recording goes when the list is reset or released.
pub(crate) fn forget_list(this: This) {
    if this.is_null() {
        return;
    }
    let Some(w) = submit_worker() else { return };
    if crate::list::native(this).lock().unwrap_or_else(|e| e.into_inner()).taken {
        enqueue(w, Job::ForgetList(this as usize));
    }
}

fn apply_drew() {
    let drew = std::mem::take(&mut *DREW.lock().unwrap_or_else(|e| e.into_inner()));
    if !drew.is_empty() {
        with_title_kind(Metric::HoldSubmit, |t| drew.into_iter().for_each(|key| t.gpu_written(key)));
    }
}

/// `VICTORY_PROBES_ASYNC=1`: off-lock probe reads on a worker so submit never waits for them.
#[cfg(target_os = "macos")]
struct ProbeWorker {
    jobs: Mutex<std::sync::mpsc::Sender<super::textures::ProbeJobs>>,
    results: Mutex<std::sync::mpsc::Receiver<super::textures::ProbeResults>>,
    busy: AtomicBool,
    /// Results/jobs channel died: stop using the worker; submit falls back to sync offlock probes.
    dead: AtomicBool,
}

#[cfg(target_os = "macos")]
impl ProbeWorker {
    fn alive(&self) -> bool {
        !self.dead.load(Ordering::Acquire)
    }

    fn mark_dead(&self) {
        if !self.dead.swap(true, Ordering::AcqRel) {
            tracing::warn!("victory probes worker died; falling back to sync off-lock probes");
        }
    }

    fn take_finished(&self) -> Option<super::textures::ProbeResults> {
        use std::sync::mpsc::TryRecvError;
        match self.results.lock().unwrap_or_else(|e| e.into_inner()).try_recv() {
            Ok(r) => {
                self.busy.store(false, Ordering::Release);
                Some(r)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                // Fail closed: clear busy and stop using this worker (sync offlock path next).
                self.busy.store(false, Ordering::Release);
                self.mark_dead();
                None
            }
        }
    }

    fn idle(&self) -> bool {
        !self.busy.load(Ordering::Acquire)
    }

    fn hand_over(&self, jobs: super::textures::ProbeJobs) {
        self.busy.store(true, Ordering::Release);
        if self.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(jobs).is_err() {
            self.busy.store(false, Ordering::Release);
            self.mark_dead();
        }
    }

    fn spawn() -> Option<ProbeWorker> {
        let (jobs_tx, jobs_rx) = std::sync::mpsc::channel::<super::textures::ProbeJobs>();
        let (results_tx, results_rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("victory probes".into())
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
        Some(ProbeWorker {
            jobs: Mutex::new(jobs_tx),
            results: Mutex::new(results_rx),
            busy: AtomicBool::new(false),
            dead: AtomicBool::new(false),
        })
    }

    /// Drop the jobs sender so the worker thread exits and the results channel disconnects.
    #[cfg(test)]
    fn kill_for_test(&self) {
        let (tx, rx) = std::sync::mpsc::channel();
        drop(rx);
        let old = std::mem::replace(&mut *self.jobs.lock().unwrap_or_else(|e| e.into_inner()), tx);
        drop(old);
    }
}

#[cfg(target_os = "macos")]
fn probe_worker() -> Option<&'static ProbeWorker> {
    static WORKER: OnceLock<Option<ProbeWorker>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            if cfg!(test) || std::env::var("VICTORY_PROBES_ASYNC").as_deref() != Ok("1") {
                return None;
            }
            ProbeWorker::spawn()
        })
        .as_ref()
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn probe_worker_takes_a_round_without_blocking_and_hands_results_back() {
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
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "no results"
        );
        std::thread::yield_now();
    };
    assert_eq!(results.serial_for_tests(), 7);
    assert!(w.idle(), "idle again once the results are taken");
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn probe_worker_disconnected_fails_closed_and_clears_busy() {
    let w = ProbeWorker::spawn().expect("worker thread");
    w.hand_over(super::textures::ProbeJobs::empty(pools().clone(), 3));
    assert!(!w.idle(), "busy while a round is in flight");
    w.kill_for_test();
    let started = std::time::Instant::now();
    // In-flight round may still deliver once; after the thread exits, Disconnected marks dead.
    loop {
        let _ = w.take_finished();
        if !w.alive() {
            break;
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "worker never marked dead"
        );
        std::thread::yield_now();
    }
    assert!(w.idle(), "busy cleared on Disconnected");
    assert!(!w.alive(), "dead worker is not reused");
    assert!(w.take_finished().is_none());
    assert!(w.idle());
    assert!(!w.alive());
}

fn submit_now(queue: This, lists: &mut Lists<'_>) {
    // One submission at a time; PresentX shares SUBMIT_ORDER so it cannot show a buffer mid-prepare.
    let order_wait = Timer::new(Metric::OrderWait);
    let _order = SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    drop(order_wait);
    let mut handoff = super::timer_coalesce::SubmitHandoff::default();
    // Tests share one title and count the uploads of their own `sync_dirty` calls, which another
    // test's submission with textures read but not yet uploaded would upset: there the lock is
    // kept from the probes to the uploads (`Title::submit`).
    let unlocked = !cfg!(test);
    // The lists' snapshots hold `Rc`s the recording threads share: they are taken and dropped
    // under the title lock, once here and once for the submission below.
    let resolve_lists = |t: &mut MetalTitle, lists: &mut Lists<'_>| {
        lists.each_mut(|list| resolve_pending_roots(t, list));
    };
    let segments = |t: &MetalTitle, lists: &Lists<'_>| {
        let _segments = Timer::new(Metric::Segments);
        let mut segments = Vec::new();
        lists.each(|list| segments.extend(list.segments(t)));
        segments
    };
    let mut named = Default::default();
    // Closed-list snapshots reused from keep_named → submit (one TITLE Rc clone when names_wanted).
    let mut segs = None;
    if unlocked {
        static OFFLOCK_PROBES: OnceLock<bool> = OnceLock::new();
        let offlock_probes = *OFFLOCK_PROBES.get_or_init(|| std::env::var("VICTORY_SYNC_PROBES_OFFLOCK").as_deref() != Ok("0"));
        let mut probes = None;
        // names_wanted: snapshot under TITLE, resources_named (safe_read) outside, stamp under TITLE.
        let mut held_for_named = None;
        let want_named = with_title_kind(Metric::HoldSync, |t| {
            resolve_lists(t, lists);
            if t.names_wanted() {
                let snap = segments(t, lists);
                held_for_named = Some(t.held_named_lists());
                segs = Some(snap);
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
        if want_named {
            let held = held_for_named.take().unwrap_or_default();
            let since = std::time::Instant::now();
            let keys = {
                let submit_lists = segs.as_ref().map(|s| s.iter().map(|(l, _)| l).collect::<Vec<_>>()).unwrap_or_default();
                let mut all: Vec<&super::list::NativeList<Metal>> = submit_lists;
                all.extend(held.iter().map(|l| &**l));
                super::host::NativeHost::<Metal>::resources_named(all.into_iter())
            };
            if lock_traced() {
                SYNC_PHASES[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            named = with_title_kind(Metric::HoldSync, |t| t.keep_named_keys(keys)).unwrap_or_default();
        }
        // VICTORY_PROBES_ASYNC=1 (+ SYNC_PROBES_OFFLOCK): worker reads; apply finished; hand if idle.
        // Disconnected marks dead inside take_finished; re-filter so that submit uses sync offlock.
        #[cfg(target_os = "macos")]
        let worker_slot = offlock_probes.then(probe_worker).flatten();
        #[cfg(target_os = "macos")]
        let finished = worker_slot.filter(|w| w.alive()).and_then(ProbeWorker::take_finished);
        #[cfg(target_os = "macos")]
        let worker = worker_slot.filter(|w| w.alive());
        #[cfg(target_os = "macos")]
        let hand_over = worker.is_some_and(ProbeWorker::idle);
        let mut jobs = with_title_kind(Metric::HoldSync, |t| {
            #[cfg(target_os = "macos")]
            let jobs = if let Some(w) = worker {
                let mut earlier = finished.map(|results| t.apply_probes(results)).unwrap_or_default();
                let mut next = if hand_over {
                    let (initial, snapshot) = t.probe_jobs();
                    w.hand_over(snapshot);
                    initial
                } else {
                    t.dirty_jobs()
                };
                earlier.extend(next.drain(..));
                earlier
            } else if offlock_probes {
                let (jobs, snapshot) = t.probe_jobs();
                probes = Some(snapshot);
                jobs
            } else {
                t.sync_jobs()
            };
            #[cfg(not(target_os = "macos"))]
            let jobs = t.sync_jobs();
            if jobs.is_empty() && probes.is_none() {
                handoff.arm();
            }
            jobs
        })
        .unwrap_or_default();
        #[cfg(target_os = "macos")]
        if worker.is_some() {
            let mut keys = std::collections::HashSet::new();
            jobs.retain(|j| keys.insert(j.key));
        }
        if let Some(probes) = probes {
            let timer = Timer::new(Metric::SyncProbe);
            let results = super::textures::read_probes(probes);
            drop(timer);
            let extra = with_title_kind(Metric::HoldSync, |t| t.apply_probes(results)).unwrap_or_default();
            let mut keys: std::collections::HashSet<_> = jobs.iter().map(|j| j.key).collect();
            jobs.extend(extra.into_iter().filter(|j| keys.insert(j.key)));
        }
        // Hold BLOCK across all offlock batches so a deferred Present cannot sample between uploads.
        let mut offlock = false;
        for batch in super::textures::batches(jobs) {
            // Without the lock: the title's other threads go on recording.
            let prepare = Timer::new(Metric::SyncPrepare);
            let prepared = super::textures::prepare(&batch);
            drop(prepare);
            // Bookkeep under TITLE; uploads outside with pump blocked (timer exclusion).
            // Backend pointer: ORDER holds across offlock; blit_* is submit-path only.
            let (pending, backend) = with_title_kind(Metric::HoldSync, |t| {
                let pending = t.sync_apply_bookkeep(prepared);
                let backend = &raw const t.host.backend;
                (pending, backend)
            })
            .map_or_else(
                || (super::textures::PendingUploads::empty(), std::ptr::null()),
                |(p, b)| (p, b),
            );
            if !pending.is_empty() {
                // Hold BLOCK across ALL offlock batches (present-flicker) so a deferred Present
                // cannot sample between uploads; GPU blit kept off-lock via the backend (stalls Shape 2).
                if !offlock {
                    super::BLOCK_TITLE_PUMP.store(true, Ordering::Release);
                    offlock = true;
                }
                // SAFETY: TITLE mutex released but Metal lives in TITLE for the process;
                // ORDER serializes this window; blit_* is only touched on the submit path.
                let backend = unsafe { &*backend };
                pending.run_offlock(backend);
            }
        }
        if offlock {
            super::BLOCK_TITLE_PUMP.store(false, Ordering::Release);
        }
    }
    handoff.arm();
    // DREW is its own mutex: take it before TITLE so HoldSubmit does not nest the two.
    let drew = std::mem::take(&mut *DREW.lock().unwrap_or_else(|e| e.into_inner()));
    // Watch arming needs only owned ranges; collect under TITLE, arm after release.
    let mut arm_heaps = None;
    let mut arm_textures = None;
    let mut arm_sites = false;
    let mut arm_clear = false;
    let segs_ready = segs.is_some();
    // Submit-owned / packet split: guest HoldSubmit = owned segments only; worker pumps.
    let submit_owned = unlocked && super::submit_owned::enabled();
    let packet_split = unlocked && !submit_owned && super::packet::enabled();
    let owned_handoff = submit_owned || packet_split;
    let sync_model = unlocked && !owned_handoff && super::sync_model::enabled();
    // VICTORY_EXEC=parallel|check: hold under TITLE, pump with TITLE released (legacy).
    let exec_parallel = unlocked && !owned_handoff && !sync_model && super::exec::parallel();
    let exec_check = unlocked && !owned_handoff && !sync_model && super::exec::checking();
    let exec_split = unlocked && !owned_handoff && !sync_model && super::exec::split();
    let exec_title_free = exec_parallel || exec_check;
    // Depth ≥ 2: one segment per piece. Feed-ahead (default) keeps TITLE and re-promotes
    // between commits; `VICTORY_FEED_AHEAD=0` yields TITLE between pieces (overlap-3).
    // Submit-owned keeps the caller's frame depth (does not force depth 2).
    let depth2 = unlocked && !sync_model && !owned_handoff && !exec_title_free && !exec_split && super::frame_depth::frame_depth() >= 2;
    let feed = depth2 && super::feed_ahead::feed_ahead();
    let yield_pieces = depth2 && !feed;
    let mut named = Some(named);
    let mut abandoned = false;
    let mut packet = None;
    let mut check_queues: Option<Vec<usize>> = None;
    with_title_kind(Metric::HoldSubmit, |t| {
        for key in drew.into_iter().chain(t.host.take_gpu_written()) {
            t.gpu_written(key);
        }
        if t.ensure_queue(queue as usize).is_err() {
            if let Some(n) = named.take() {
                t.let_named_go(n);
            }
            abandoned = true;
            return;
        }
        // keep_named path already resolved; only resolve when we still need a fresh snapshot.
        if !segs_ready {
            resolve_lists(t, lists);
        }
        let segments = segs.take().unwrap_or_else(|| segments(t, lists));
        if owned_handoff {
            // Publish descriptor twin for heaps this packet touches (shared MTLBuffer / write marks).
            t.host.sync_heaps(None);
            let heap_starts = packet_heap_starts(&segments);
            packet = Some(super::packet::FramePacket::from_owned(
                super::packet::next_generation(),
                queue as usize,
                segments,
                named.take().unwrap_or_default(),
                heap_starts,
            ));
        } else if sync_model || exec_title_free || exec_split {
            t.hold_segments(queue as usize, segments);
            if exec_check {
                check_queues = Some(t.pending_queues());
            }
        } else if feed || yield_pieces {
            t.hold_segments(queue as usize, segments);
            if feed {
                let _ = t.pump();
            }
        } else if unlocked {
            t.submit_synced(queue as usize, segments);
        } else {
            t.submit(queue as usize, segments);
        }
        if !sync_model && !owned_handoff && !yield_pieces && !exec_title_free && !exec_split {
            if let Some(n) = named.take() {
                t.let_named_go(n);
            }
            if super::change_proportional::descriptor_signal() {
                arm_heaps = Some(t.host.heap_ranges());
                arm_textures = Some(t.texture_watch_ranges());
            } else if super::store_sites::wanted() || super::descriptor_trace::sites() {
                arm_heaps = Some(t.host.heap_ranges());
                arm_sites = true;
            } else if victory_platform::watch::active() {
                arm_clear = true;
            }
        }
        if owned_handoff || sync_model || exec_title_free || exec_split {
            if super::change_proportional::descriptor_signal() {
                arm_heaps = Some(t.host.heap_ranges());
                arm_textures = Some(t.texture_watch_ranges());
            } else if super::store_sites::wanted() || super::descriptor_trace::sites() {
                arm_heaps = Some(t.host.heap_ranges());
                arm_sites = true;
            } else if victory_platform::watch::active() {
                arm_clear = true;
            }
        }
    });
    if owned_handoff && !abandoned {
        if let Some(p) = packet.take() {
            super::packet::post(p);
        }
    } else if exec_split && !abandoned {
        // Take all pending FIFOs + immutable snap under TITLE; TRANSLATE gated; COMMIT ordered.
        let threads = super::exec::exec_threads();
        let checking = super::exec::split_checking();
        let mut jobs: Option<Vec<super::exec::TranslateJob>> = None;
        let mut snap = None;
        let mut serial: Option<Vec<Vec<super::exec::Effect>>> = None;
        let mut flag_off: Option<Vec<super::exec::FlagOffOp>> = None;
        let mut flag_off_queues: Option<Vec<(usize, Vec<crate::hold::ItemShape>)>> = None;
        with_title_kind(Metric::HoldSubmit, |t| {
            let qid = queue as usize;
            let mut queues = t.pending_queues();
            if !queues.contains(&qid) {
                queues.push(qid);
                queues.sort_unstable();
            }
            // Serial pump promotes while work is still held.
            t.promote_waits_for_split();
            let mut taken: Vec<super::exec::TranslateJob> = queues
                .into_iter()
                .map(|q| super::exec::TranslateJob {
                    queue: q,
                    fifo: t.take_queue_fifo(q),
                    effects: Vec::new(),
                })
                .filter(|j| !j.fifo.is_empty() || j.queue == qid)
                .collect();
            if taken.is_empty() {
                taken.push(super::exec::TranslateJob {
                    queue: qid,
                    fifo: Default::default(),
                    effects: Vec::new(),
                });
            }
            let refs: Vec<_> = taken.iter().map(|j| &j.fifo).collect();
            snap = Some(t.bake_translate_snap(&refs));
            if checking {
                serial = Some(
                    taken
                        .iter()
                        .map(|j| {
                            let mut clone = j.fifo.clone();
                            t.translate_live(j.queue, &mut clone)
                        })
                        .collect(),
                );
                // Real flag-off path: clones back into held, promote_waits + pump_held.
                for j in &taken {
                    t.put_queue_fifo(j.queue, j.fifo.clone());
                }
                super::exec::begin_flag_off_record();
                let _ = t.pump_flag_off_for_check();
                flag_off = Some(super::exec::end_flag_off_record());
                flag_off_queues = Some(t.held_queue_shapes());
                // Clear flag-off leftovers so on-path COMMIT puts into an empty held.
                for q in t.pending_queues() {
                    let _ = t.take_queue_fifo(q);
                }
            }
            let _ = t.host.publish_remirror_snap();
            jobs = Some(taken);
        });
        let snap = snap.expect("split bake under TITLE");
        let mut jobs = jobs.expect("split jobs under TITLE");
        super::exec::with_translate_gate(|| {
            super::exec::translate_jobs(&mut jobs, &snap, threads);
        });
        if let Some(serial) = serial {
            for (job, ser) in jobs.iter().zip(serial) {
                if job.effects != ser {
                    panic!(
                        "VICTORY_EXEC=split-check: split≠serial queue={} split={:?} serial={:?}",
                        job.queue,
                        job.effects.iter().map(|e| e.kind()).collect::<Vec<_>>(),
                        ser.iter().map(|e| e.kind()).collect::<Vec<_>>(),
                    );
                }
            }
        }
        if let Some(ref flag_off) = flag_off {
            let flat: Vec<_> = jobs.iter().flat_map(|j| j.effects.iter().cloned()).collect();
            super::exec::assert_split_matches_flag_off(&flat, flag_off);
        }
        super::exec::with_commit(|| {
            with_title_kind(Metric::HoldSubmit, |t| {
                for job in &mut jobs {
                    t.commit_effects(&job.effects, &mut job.fifo);
                    t.put_queue_fifo(job.queue, std::mem::take(&mut job.fifo));
                }
                if let Some(off_q) = flag_off_queues {
                    let on_q = t.held_queue_shapes();
                    if on_q != off_q {
                        panic!(
                            "VICTORY_EXEC=split-check: held queues after COMMIT ≠ flag-off pump on={on_q:?} off={off_q:?}"
                        );
                    }
                }
                if let Some(n) = named.take() {
                    t.let_named_go(n);
                }
            });
        });
    } else if exec_title_free && !abandoned {
        // TITLE released: per-queue FIFO ownership; guest with_title waits on encoding_active.
        let ptr = PACKET_TITLE.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: encoding_active gates guest with_title; FIFOs taken per queue.
            let t = unsafe { &mut *ptr };
            if exec_check {
                let queues = check_queues.take().unwrap_or_else(|| vec![queue as usize]);
                super::exec::check_around_pump(|| {
                    super::exec::pump_pending_title_free(t, &queues);
                });
            } else {
                super::exec::pump_title_free(t, queue as usize);
            }
        }
        with_title_kind(Metric::HoldSubmit, |t| {
            if let Some(n) = named.take() {
                t.let_named_go(n);
            }
        });
    } else if sync_model && !abandoned {
        // TITLE released: worker encodes; guest must not wait (G4 / arch-p2).
        let named_hand = named.take().unwrap_or_default();
        super::sync_model::post_pump(named_hand);
    } else if yield_pieces && !abandoned {
        while with_title_kind(Metric::HoldSubmit, |t| t.pump_budget(Some(1))).unwrap_or(false) {}
        with_title_kind(Metric::HoldSubmit, |t| {
            if let Some(n) = named.take() {
                t.let_named_go(n);
            }
            if super::change_proportional::descriptor_signal() {
                arm_heaps = Some(t.host.heap_ranges());
                arm_textures = Some(t.texture_watch_ranges());
            } else if super::store_sites::wanted() || super::descriptor_trace::sites() {
                arm_heaps = Some(t.host.heap_ranges());
                arm_sites = true;
            } else if victory_platform::watch::active() {
                arm_clear = true;
            }
        });
    }
    if let (Some(heaps), Some(textures)) = (arm_heaps.as_ref(), arm_textures.as_ref()) {
        super::change_proportional::arm(heaps, textures);
    } else if arm_sites {
        if let Some(heaps) = arm_heaps.as_ref() {
            if super::store_sites::wanted() {
                #[cfg(target_arch = "aarch64")]
                victory_platform::watch::prefer_store_hook(
                    victory_platform::watch::store_hook_available(),
                );
                #[cfg(not(target_arch = "aarch64"))]
                victory_platform::watch::prefer_store_hook(false);
            } else {
                victory_platform::watch::prefer_store_hook(false);
            }
            victory_platform::watch::watch(heaps);
        }
    } else if arm_clear {
        victory_platform::watch::watch(&[]);
    }
}

/// One held piece under HoldSubmit for [`super::sync_model`], then TITLE is released.
pub(crate) fn sync_model_pump_once() -> bool {
    flush_pending_mirrors();
    with_title_kind(Metric::HoldSubmit, |t| t.pump_budget(Some(1))).unwrap_or(false)
}

pub(crate) fn sync_model_ahead(f: impl FnOnce(&mut MetalTitle)) {
    let _ = with_title_kind(Metric::HoldSync, f);
}

pub(crate) fn sync_model_release_named(named: Vec<std::collections::HashSet<usize>>) {
    let _ = with_title_kind(Metric::HoldSubmit, |t| {
        for n in named {
            t.let_named_go(n);
        }
    });
}

fn packet_heap_starts(segments: &[(super::list::NativeList<Metal>, Vec<super::title::Wait>)]) -> Vec<u64> {
    use super::list::{Cmd, Root};
    let mut starts = Vec::new();
    for (list, _) in segments {
        for cmd in &list.cmds {
            let root = match cmd {
                Cmd::Dispatch { root, .. } | Cmd::Draw { root, .. } => root,
                _ => continue,
            };
            for r in root.iter().flatten() {
                if let Root::Table(h, _) = r {
                    if !starts.contains(&h.start) {
                        starts.push(h.start);
                    }
                }
            }
        }
    }
    starts
}

/// Packet / submit-owned worker. Submit-owned: one fat `pump` (no segment flush). `=1` is TITLE-free
/// under ENCODING; `=check` keeps the same fat pump under TITLE. Packet-split stays piece-TITLE.
pub(crate) fn packet_worker_run(packet: super::packet::FramePacket) {
    if super::submit_owned::enabled() {
        if super::submit_owned::title_free() {
            submit_owned_worker_run(packet);
        } else {
            submit_owned_worker_run_titled(packet);
        }
        return;
    }
    flush_pending_mirrors();
    let queue = packet.queue;
    let segments = packet.segments;
    let named = packet.named;
    let _ = packet.heap_starts;
    let _ = with_title_kind(Metric::HoldSubmit, |t| {
        let _ = t.ensure_queue(queue);
        t.hold_segments(queue, segments);
    });
    while with_title_kind(Metric::HoldSubmit, |t| t.pump_budget(Some(1))).unwrap_or(false) {}
    if super::heap_mirror::ahead_on() {
        let budget = super::heap_mirror::pause().unwrap_or(std::time::Duration::from_millis(8));
        let started = std::time::Instant::now();
        let _ = with_title_kind(Metric::HoldSync, |t| {
            t.host.sync_heaps_ahead(&|| started.elapsed() >= budget);
        });
    }
    let _ = with_title_kind(Metric::HoldSubmit, |t| t.let_named_go(named));
}

fn submit_owned_worker_run_titled(packet: super::packet::FramePacket) {
    flush_pending_mirrors();
    let queue = packet.queue;
    let segments = packet.segments;
    let named = packet.named;
    let _ = packet.heap_starts;
    let _ = with_title_kind(Metric::HoldSubmit, |t| {
        let _ = t.ensure_queue(queue);
        t.hold_segments(queue, segments);
        let _ = t.pump();
        if super::heap_mirror::ahead_on() {
            let budget = super::heap_mirror::pause().unwrap_or(std::time::Duration::from_millis(8));
            let started = std::time::Instant::now();
            t.host.sync_heaps_ahead(&|| started.elapsed() >= budget);
        }
        t.let_named_go(named);
    });
}

fn submit_owned_worker_run(packet: super::packet::FramePacket) {
    let ptr = PACKET_TITLE.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    // SAFETY: ENCODING + SUBMIT held; guest with_title waits; timer try_lock sees encoding().
    let t = unsafe { &mut *ptr };
    flush_pending_mirrors_on(t);
    let queue = packet.queue;
    let segments = packet.segments;
    let named = packet.named;
    let _ = packet.heap_starts;
    let _ = t.ensure_queue(queue);
    t.hold_segments(queue, segments);
    // Fat pump: same batching as submit_synced (no FEED_FLUSH_SEGMENTS / packet segment split).
    let _ = t.pump();
    if super::heap_mirror::ahead_on() {
        let budget = super::heap_mirror::pause().unwrap_or(std::time::Duration::from_millis(8));
        let started = std::time::Instant::now();
        t.host.sync_heaps_ahead(&|| started.elapsed() >= budget);
    }
    t.let_named_go(named);
}

fn take_pending_mirrors() -> Vec<(u64, bool)> {
    if super::mirror_local::local() {
        let local = super::mirror_local::take_all();
        if super::mirror_local::checking() {
            let global =
                std::mem::take(&mut *PENDING_MIRRORS.lock().unwrap_or_else(|e| e.into_inner()));
            if global.len() != local.len() {
                super::mirror_local::note_check_mismatch();
                tracing::error!(
                    local = local.len(),
                    global = global.len(),
                    "VICTORY_MIRROR_LOCAL=check mismatch; using global batch"
                );
                return global;
            }
        }
        return local;
    }
    std::mem::take(&mut *PENDING_MIRRORS.lock().unwrap_or_else(|e| e.into_inner()))
}

fn flush_pending_mirrors_on(t: &mut MetalTitle) {
    flush_pending_resources_on(t);
    let raw = take_pending_mirrors();
    if raw.is_empty() {
        return;
    }
    let batch: Vec<MirrorPlan> = raw.into_iter().map(|(h, p)| mirror_plan(h, p)).collect();
    frame_time::count(Metric::MirrorBatches, 1);
    apply_mirror_batch(t, batch);
}

fn resource_to_local(op: PendingResource) -> super::resource_local::Op {
    match op {
        PendingResource::Buffer { res, addr, len, own } => {
            super::resource_local::Op::Buffer { res, addr, len, own }
        }
        PendingResource::Texture { res } => super::resource_local::Op::Texture { res },
        PendingResource::Released { res } => super::resource_local::Op::Released { res },
        PendingResource::PipelineReleased { pipeline } => {
            super::resource_local::Op::PipelineReleased { pipeline }
        }
    }
}

fn resource_from_local(op: super::resource_local::Op) -> PendingResource {
    match op {
        super::resource_local::Op::Buffer { res, addr, len, own } => {
            PendingResource::Buffer { res, addr, len, own }
        }
        super::resource_local::Op::Texture { res } => PendingResource::Texture { res },
        super::resource_local::Op::Released { res } => PendingResource::Released { res },
        super::resource_local::Op::PipelineReleased { pipeline } => {
            PendingResource::PipelineReleased { pipeline }
        }
    }
}

fn take_pending_resources() -> Vec<PendingResource> {
    if super::resource_local::local() {
        let local: Vec<_> = super::resource_local::take_all()
            .into_iter()
            .map(resource_from_local)
            .collect();
        if super::resource_local::checking() {
            let global =
                std::mem::take(&mut *PENDING_RESOURCES.lock().unwrap_or_else(|e| e.into_inner()));
            if global.len() != local.len() {
                super::resource_local::note_check_mismatch();
                tracing::error!(
                    local = local.len(),
                    global = global.len(),
                    "VICTORY_RESOURCE_LOCAL=check mismatch; using global batch"
                );
                return global;
            }
        }
        return local;
    }
    std::mem::take(&mut *PENDING_RESOURCES.lock().unwrap_or_else(|e| e.into_inner()))
}

fn flush_pending_resources_on(t: &mut MetalTitle) {
    let batch = take_pending_resources();
    if batch.is_empty() {
        return;
    }
    apply_resource_batch(t, batch);
}

pub(crate) fn queue_signal(queue: This, fence: This, value: u64) {
    let initial = crate::fence::initial(fence);
    send(Job::Signal {
        queue: queue as usize,
        fence: fence as usize,
        initial,
        value,
    });
}

pub(crate) fn queue_wait(queue: This, fence: This, value: u64) {
    let initial = crate::fence::initial(fence);
    send(Job::Wait {
        queue: queue as usize,
        fence: fence as usize,
        initial,
        value,
    });
}

pub(crate) fn queue_released(queue: This) {
    send(Job::QueueReleased(queue as usize));
}

/// `ID3D12Fence::Signal`.
pub(crate) fn fence_signal(fence: This, value: u64) -> bool {
    let initial = crate::fence::initial(fence);
    with_title_kind(Metric::HoldFence, |t| {
        t.signal_cpu(fence as usize, initial, value);
        crate::fence::set(fence, value);
    })
    .is_some()
}

/// Syncs fence `fence`'s completed value from the host, queues pumped first.
pub(crate) fn fence_poll(fence: This) {
    frame_time::count(Metric::FencePolls, 1);
    let initial = crate::fence::initial(fence);
    with_title_kind(Metric::HoldFence, |t| {
        t.pump();
        let value = t.fence_value(fence as usize, initial);
        crate::fence::sync_host(fence, value);
    });
}

/// `GetCompletedValue` of a fence that has no GPU behind it yet: nothing to ask.
pub(crate) fn fence_released(fence: This) {
    // Flush first: a queued forget could wipe a new fence that reused the address.
    if let Some(w) = submit_worker() {
        flush(w);
    }
    with_title_kind(Metric::HoldResource, |t| t.forget_fence(fence as usize));
}

/// Blocks until fence `fence` reaches `value` (the title's `SetEventOnCompletion` with no event):
/// held work keeps moving while it waits. False after `timeout`.
pub(crate) fn fence_wait(fence: This, value: u64, timeout: std::time::Duration) -> bool {
    let _wait = Timer::counted(Metric::FenceWait, Metric::FenceWaits);
    let initial = crate::fence::initial(fence);
    let start = std::time::Instant::now();
    loop {
        match with_title_kind(Metric::HoldFence, |t| t.try_wait(fence as usize, initial, value)) {
            Some(true) => return true,
            None => return false,
            Some(false) => {}
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_micros(200));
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
/// hand [`victory_metal::present::Layer::as_ptr`] to [`set_layer`] and keep the layer alive.
pub fn create_layer(width: usize, height: usize) -> Result<victory_metal::present::Layer, String> {
    with_title(|t| t.host.backend.create_layer(width, height)).ok_or_else(|| "no native host GPU".into())
}

/// `VICTORY_TRACE_TARGETS=1`: per frame, what drew into or cleared which title texture, and what
/// was presented (logged at each present).
pub(crate) fn tracing_targets() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("VICTORY_TRACE_TARGETS"))
}

/// Draws and clears by title texture since the last present, and dropped texture operations.
static TRACE: Mutex<Option<std::collections::HashMap<usize, [u32; 3]>>> = Mutex::new(None);
/// Draws dropped since the last present, by reason (with `VICTORY_TRACE_TARGETS`).
static DROP_REASONS: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
/// Draws dropped since the last present for want of a host pipeline, by shaders and targets.
static DROP_PIPES: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
static DROPPED_OPS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Textures a recorded draw or clear writes, made the GPU's ([`Title::gpu_written`]) at the next
/// submission.
static DREW: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());

/// Counts texture `key` for the frame trace: `which` 0 drawn or copied into, 1 cleared, 2 a draw
/// into it dropped. Drawn and cleared, it is also the GPU's from the next submission on ([`DREW`]).
fn trace_bump(key: usize, which: usize) {
    if which < 2 {
        DREW.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
    }
    if tracing_targets() {
        TRACE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry(key).or_default()[which] += 1;
    }
}

/// `VICTORY_DUMP_TITLE=<dir>,<seconds>,<seconds>...`: at the first present after each time, the
/// title memory behind every 8-bit colour target drawn to since the last present is read whole,
/// the fraction of non-zero bytes logged, and the memory detiled into a scratch texture and
/// written as `<dir>/m<time>_<n>.ppm`: what the title (CPU, DMA) put there, whatever the GPU did.
#[inline(never)]
fn dump_title_memory(stats: &std::collections::HashMap<usize, [u32; 3]>) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static DONE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let start = START.get_or_init(std::time::Instant::now);
    let Ok(v) = std::env::var("VICTORY_DUMP_TITLE") else { return };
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
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut px, w * 4, w * h * 4);
            let bgra = matches!(info.format, 87 | 91);
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            write_dump(&dir, &format!("m{time}_{n}.ppm"), &out);
        }
    });
}

/// Writes one image of a dump switch (`VICTORY_DUMP_TITLE`, `VICTORY_DUMP_TARGETS`,
/// `VICTORY_TRACE_PASSES`) into `dir`, making the folder first. The first write that fails is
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
    let base = std::env::temp_dir().join(format!("victory-dump-test-{}", std::process::id()));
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

/// `VICTORY_DUMP_TARGETS=<dir>,<seconds>`: once, at the first present after that many seconds,
/// every 8-bit colour target drawn to since the last present is written as `<dir>/t<n>.ppm`; HDR
/// and 10-bit targets (DXGI 2, 10, 24, 26) are tone-mapped into `..._f<format>.ppm`, their range logged.
fn dump_targets(stats: &std::collections::HashMap<usize, [u32; 3]>) {
    use std::sync::atomic::AtomicBool;
    static DONE: AtomicBool = AtomicBool::new(false);
    static LAST: Mutex<Option<u64>> = Mutex::new(None);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    let Ok(v) = std::env::var("VICTORY_DUMP_TARGETS") else { return };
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
    with_title(|t| {
        for (n, key) in stats.keys().enumerate() {
            let Some(info) = crate::resource::texture_info(*key as This) else { continue };
            let (w, h) = (info.width as usize, info.height as usize);
            if matches!(info.format, 2 | 10 | 24 | 26) {
                // HDR and 10-bit targets: tone-mapped to 8 bits, with their range logged.
                let Some(tex) = t.texture_of(*key) else { continue };
                let bpp = match info.format { 2 => 16, 10 => 8, _ => 4 };
                let mut raw = vec![0u8; w * h * bpp];
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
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
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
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
            if !matches!(info.format, 28 | 87 | 91 | 29) {
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, draws = ?stats.get(key), "target not dumped (format not read back)");
                continue;
            }
            let Some(tex) = t.texture_of(*key) else { continue };
            let mut px = vec![0u8; w * h * 4];
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut px, w * 4, w * h * 4);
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

/// One texel of an HDR or 10-bit colour target (DXGI 2, 10, 24, 26) as linear RGB.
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

/// `VICTORY_TRACE_RECORD_WRITERS`: one compute program's dispatches since the last present, run
/// or dropped: the buffers its tables hold for unordered access (title memory start and size),
/// and the textures they hold as shader resources and for unordered access.
#[derive(Default)]
struct RecordDispatches {
    buffers: std::collections::BTreeSet<(u64, u64)>,
    reads: std::collections::BTreeSet<usize>,
    writes: std::collections::BTreeSet<usize>,
}

/// `VICTORY_TRACE_RECORD_WRITERS`: the compute dispatches since the last present by program and
/// outcome, and each indirect mesh execution's first record address with its records and how
/// many had a group count of 0 in title memory as the execution was recorded.
#[derive(Default)]
struct RecordTrace {
    dispatches: std::collections::BTreeMap<String, RecordDispatches>,
    executions: std::collections::BTreeMap<u64, [u64; 2]>,
}

static RECORD_TRACE: Mutex<Option<RecordTrace>> = Mutex::new(None);

fn tracing_record_writers() -> bool {
    env_set!("VICTORY_TRACE_RECORD_WRITERS")
}

/// `VICTORY_TRACE_RECORD_WRITERS=<hash>[,<hash>...]`: the records watched are those of the
/// indirect dispatches of these compute shaders, not the mesh records (`None`: the mesh records).
fn record_writers_of() -> Option<&'static str> {
    static OF: OnceLock<Option<String>> = OnceLock::new();
    OF.get_or_init(|| std::env::var("VICTORY_TRACE_RECORD_WRITERS").ok().filter(|v| v.len() >= 16)).as_deref()
}

/// The records and zero records of the executions whose first record is inside one of `buffers`.
fn records_in(buffers: &std::collections::BTreeSet<(u64, u64)>, executions: &std::collections::BTreeMap<u64, [u64; 2]>) -> [u64; 2] {
    executions
        .iter()
        .filter(|(at, _)| buffers.iter().any(|&(start, size)| (start..start.saturating_add(size)).contains(at)))
        .fold([0; 2], |a, (_, n)| [a[0] + n[0], a[1] + n[1]])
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

/// `VICTORY_TRACE_RECORD_WRITERS`, at each present: the frame's indirect mesh records and how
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

/// `VICTORY_TRACE_PRESENT=<every>`: the title resources `PresentX` has shown.
static PRESENTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn present_every() -> Option<u32> {
    static EVERY: OnceLock<Option<u32>> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_TRACE_PRESENT").ok().and_then(|v| v.parse().ok()))
}

/// `VICTORY_TRACE_PRESENT=<every>`: a draw into a texture the title has presented (its present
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
    victory_platform::thread::apply_host_role(victory_platform::qos::HostQosRole::Interactive);
    let present = Timer::new(Metric::Present);
    if present_every().is_some() {
        let mut shown = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
        for &p in planes {
            if !shown.contains(&(p as usize)) {
                shown.push(p as usize);
            }
        }
    }
    // Diagnostic: VICTORY_PRESENT_DELAY_MS slows every present, to tell a trigger that follows
    // frames from one that follows time.
    static DELAY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *DELAY.get_or_init(|| {
        std::env::var("VICTORY_PRESENT_DELAY_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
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
    pass_present(resource);
    let keys: Vec<usize> = planes.iter().map(|&p| p as usize).collect();
    send(Job::Present {
        queue: queue as usize,
        keys,
    });
    drop(present);
    // Dump/hud on the caller; the frame line runs in `present_now` (submit thread when queued).
    let presented = crate::queue::presented();
    #[cfg(target_os = "macos")]
    super::title_tex_release::on_present(presented);
    // Opt-in: `VICTORY_MEMORY_SUMMARY=1` (s25 had this always-on; gated so flags-off matches all-in).
    if presented > 0 && presented.is_multiple_of(600) && memory_summary_enabled() {
        memory_summary_line(presented);
    }
    if crate::native::frame_trace::configured() {
        crate::native::frame_trace::snapshot_dirty(presented);
        if crate::native::frame_trace::dump_present() {
            if let Some((w, h, bgra)) = last_frame().or_else(|| present_source_bgra(resource)) {
                crate::native::frame_trace::record_present_pixels(presented, w, h, &bgra);
            }
        }
    }
    if frame_time::enabled() {
        frame_time::count(
            Metric::FrameDepth,
            super::frame_depth::frame_depth() as u64,
        );
    }
    if submit_worker().is_none() {
        victory_metal::gpu_passes::report();
    }
}

fn present_now(queue: usize, keys: &[usize]) {
    let _order = SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    let shown = with_title(|t| {
        let _ = t.ensure_queue(queue);
        t.present(queue, keys)
    });
    match shown {
        Some(Err(e)) => tracing::warn!(error = %e, "a frame was not presented"),
        Some(Ok(false)) => {
            NO_TEXTURE.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    let presented = crate::queue::presented();
    // Opt-in: `VICTORY_MEMORY_SUMMARY=1` (s25 had this always-on; gated so flags-off matches all-in).
    if presented > 0 && presented.is_multiple_of(600) && memory_summary_enabled() {
        memory_summary_line(presented);
    }
    frame_time::pace(presented);
    let timing = frame_time::report();
    if let Some(snap) = timing {
        crate::native::frame_trace::on_present(
            presented,
            &crate::native::frame_trace::Timings {
                wall_ms: snap.wall_ms,
                execute_ms: snap.execute_ms,
                gpu_ms: snap.gpu_ms,
                host_ms: snap.host_ms,
                lock_held_ms: snap.lock_held_ms,
                lock_wait_ms: snap.lock_wait_ms,
                lock_takes: snap.lock_takes,
                lock_max_hold_ms: snap.lock_max_hold_ms,
                guest_ms: snap.guest_ms,
                guest_host_ms: snap.guest_host_ms,
                mirror_ms: snap.mirror_ms,
                prep_ms: snap.prep_ms,
                cmds: snap.cmds,
                draws: snap.draws,
                dispatches: snap.dispatches,
                passes_compute: snap.passes_compute,
                passes_render: snap.passes_render,
                passes_blit: snap.passes_blit,
                passes_clear: snap.passes_clear,
            },
        );
    } else if crate::native::frame_trace::configured() {
        crate::native::frame_trace::on_present(
            presented,
            &crate::native::frame_trace::Timings::default(),
        );
    }
    if submit_worker().is_some() {
        victory_metal::gpu_passes::report();
    }
}

/// Window-title HUD: frames presented, draws recorded, draws dropped, GPU µs (0 until metal exposes it).
pub fn hud() -> (u64, u64, u64, u64) {
    let (recorded, _encoded, dropped, _no_texture) = draw_counts();
    (crate::queue::presented(), recorded, dropped, 0)
}

/// Frames presented to the layer so far.
pub fn frames_presented() -> u64 {
    with_title(|t| t.surface().map_or(0, |s| s.frames())).unwrap_or(0)
}

/// The pixels (BGRA) of the last frame presented, once the GPU has drawn it; for tests.
pub fn last_frame() -> Option<(usize, usize, Vec<u8>)> {
    with_title(|t| t.surface().and_then(|s| s.read_last())).flatten()
}

/// Host texels of title texture `resource` as BGRA8 (for TRACE_RUN_PRESENT).
fn present_source_bgra(resource: This) -> Option<(usize, usize, Vec<u8>)> {
    with_title(|t| {
        let info = crate::resource::texture_info(resource)?;
        let tex = t.texture_of(resource as usize)?;
        let (w, h) = (info.width as usize, info.height as usize);
        if w == 0 || h == 0 || w.saturating_mul(h) > 16 << 20 {
            return None;
        }
        let mut rgba = vec![0u8; w * h * 4];
        victory_backend::resources::ResourceBackend::read_texture(
            &t.host.backend, &tex, 0, 0, &mut rgba, w * 4, w * h * 4,
        );
        // Host colour targets are RGBA; present dumps and `read_last` use BGRA rows.
        for px in rgba.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        Some((w, h, rgba))
    })
    .flatten()
}

// --- resources and descriptors ---

/// A buffer resource object `res` of `len` bytes at title address `addr`.
/// `own`: its memory is the host's (committed, or in a heap), not title memory a pool holds.
/// With `VICTORY_LOCK_BATCH`, queues and flushes in batches of [`PENDING_RESOURCE_FLUSH`] (or on
/// the next list/submit/mirror take) — no TITLE park across Create* COM returns.
pub(crate) fn buffer_created(res: This, addr: u64, len: u64, own: bool) {
    if !lock_batch_on() {
        with_title_kind(Metric::HoldResource, |t| match own {
            true => t.host.register_own_buffer(res as usize, addr, len),
            false => t.host.register_buffer(res as usize, addr, len),
        });
        return;
    }
    queue_pending_resource(PendingResource::Buffer {
        res: res as usize,
        addr,
        len,
        own,
    });
}

/// A pipeline object's last reference went: the host pipelines made for it are forgotten, as the
/// title makes thousands of variants (device slot 0x1b8) a minute and a new one often gets a freed
/// one's address (which drew text with the old variant's blend state: glyphs as boxes).
pub(crate) fn pipeline_released(pipeline: This) {
    if !lock_batch_on() {
        let key = pipeline as usize;
        with_title_kind(Metric::HoldResource, |t| {
            t.pipelines.remove(&key);
            t.rect_pipes.retain(|(k, _), _| *k != key);
            t.console_pipes.retain(|(k, _), _| *k != key);
            t.thread_pipes.remove(&key);
        });
        return;
    }
    queue_pending_resource(PendingResource::PipelineReleased {
        pipeline: pipeline as usize,
    });
}

pub(crate) fn resource_released(res: This) {
    if !lock_batch_on() {
        with_title_kind(Metric::HoldResource, |t| {
            t.host.release_resource(res as usize);
            t.texture_released(res as usize);
        });
        return;
    }
    queue_pending_resource(PendingResource::Released { res: res as usize });
}


/// Hands a dropping host-memory allocation to the native host if any live or pending `own_buffer`
/// wrap overlaps its range; otherwise drops it immediately on the caller's thread.
///
/// Never initializes `TITLE` and never holds `TITLE` across `RawMemory::drop` (which may call
/// the title's `XMemFree` hook).
#[cfg(target_os = "macos")]
pub(crate) fn release_memory(raw: crate::resource::RawMemory) {
    if !super::host::defer_own_buffer() || !super::host::has_live_own_wraps() {
        drop(raw);
        return;
    }
    let returned = {
        let mut guard = lock().kind(Metric::HoldResource);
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
    if !lock_batch_on() {
        if let Some(info) = crate::resource::texture_info(res) {
            with_title_kind(Metric::HoldResource, |t| t.texture_created(res as usize, info));
        }
        return;
    }
    queue_pending_resource(PendingResource::Texture { res: res as usize });
}

/// `OMSetRenderTargets`: the host textures of the views' resources, in the views' formats.
pub(crate) fn targets(this: This, color: &[u64], depth: u64) {
    with_list(this, |t, l| {
        let views: Vec<_> = color.iter().map(|&h| crate::descriptor::rtv_record(h)).collect();
        let depth_view = crate::descriptor::dsv_record(depth);
        let depth_key = depth_view.map(|r| r.resource as usize);
        // BareMetal DSV_SUBRESOURCES: always on (no Victory switches table).
        let depth = depth_view.and_then(|record| t.depth_target_of(record));
        l.target_keys = views.iter().flatten().map(|r| r.resource as usize).chain(depth_key).collect();
        // A view the host cannot make keeps its slot: binding the rest would move every later
        // target down one, and `SV_TargetN` would write a surface this pass does not own.
        let made: Option<Vec<_>> = views
            .iter()
            .map(|slot| slot.and_then(|r| t.target_of(r)))
            .collect();
        let Some(made) = made.filter(|_| depth_view.is_none() || depth.is_some()) else {
            l.targets_ready = false;
            l.targets = TargetFormats::default();
            l.target_keys.clear();
            l.list.set_render_targets(&[], None);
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
        let drop_depth = env_set!("VICTORY_DEBUG_NO_DEPTH_ATTACH");
        if drop_depth {
            l.targets.depth = None;
        }
        let depth = depth.map(|(texture, _)| texture);
        l.list.set_render_targets(&color, depth.as_ref().filter(|_| !drop_depth));
    });
}

/// `ClearUnorderedAccessViewUint` / `...Float` of the view at descriptor slot `cpu`: a texture
/// view's selected mip/slices (and optional rectangles) clear as a render pass load or via a
/// scratch blit for UAV-only targets; a depth twin plane in its own format; a buffer filled when
/// its element is one byte repeated. Uint clears copy each value's low bits ([`super::uav_clear`]).
pub(crate) fn clear_unordered(this: This, cpu: u64, values: [u32; 4], float: bool, rects: &[crate::list::Rect]) {
    let Some(view) = crate::descriptor::view(cpu) else {
        warn_once("an unordered access clear of a slot without a view");
        return;
    };
    with_list(this, |t, l| {
        let regions = super::uav_clear_regions::on();
        let placed = regions.then(|| super::uav_clear_regions::placed_texture(&view)).flatten();
        if let Some((address, desc)) = placed {
            let key = super::textures::placed_key(address, desc);
            if let Some(info) = crate::resource::placed_info(address, desc)
                && let Some((pool, _)) = t.host.memory().resolve(address, 1)
            {
                t.placed_view(address, key, pool.id, info, false);
            }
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
    with_list(this, |t, l| {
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
    // BareMetal DSV_SUBRESOURCES: always on. Plane write-mask from the DSV flags word.
    let flags = flags & record.writable_dsv_planes();
    if flags & 3 == 0 {
        return;
    }
    with_list(this, |t, l| {
        if let Some((tex, _)) = t.depth_target_of(record) {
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
static HEAPS: Mutex<Vec<(u64, u64, bool, usize, bool)>> = Mutex::new(Vec::new());

pub(crate) fn heap_created(start: u64, samplers: bool, count: usize, owned: bool) {
    let step = if samplers { 16 } else { 32 };
    HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((start, start + step * count as u64, samplers, count, owned));
}

pub(crate) fn heap_released(start: u64) {
    HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|h| h.0 != start);
    with_title_kind(Metric::HoldResource, |t| {
        t.forget_ensure_memo(start);
        t.host.drop_heap(start);
    });
}

/// The host heap the descriptor at `handle` is in (made now if it was not) and its index.
fn heap_of(t: &mut MetalTitle, handle: u64) -> Option<(Rc<super::list::NativeHeap<Metal>>, usize)> {
    if let Some(found) = t.host.heap_at(handle) {
        return Some(found);
    }
    let (start, _, samplers, count, owned) = HEAPS
        .lock()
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
            for i in 0..count as u64 {
                let _ = t.host.mirror(start + i * step);
            }
            t.host.heap_at(handle).or(Some((heap, 0)))
        }
        Err(e) => {
            tracing::warn!(error = %e, "no host descriptor heap");
            None
        }
    }
}

fn apply_resource_batch(t: &mut MetalTitle, batch: Vec<PendingResource>) {
    for op in batch {
        match op {
            PendingResource::Buffer { res, addr, len, own } => match own {
                true => t.host.register_own_buffer(res, addr, len),
                false => t.host.register_buffer(res, addr, len),
            },
            PendingResource::Texture { res } => {
                if let Some(info) = crate::resource::texture_info(res as This) {
                    t.texture_created(res, info);
                }
            }
            PendingResource::Released { res } => {
                t.host.release_resource(res);
                t.texture_released(res);
            }
            PendingResource::PipelineReleased { pipeline } => {
                t.pipelines.remove(&pipeline);
                t.rect_pipes.retain(|(k, _), _| *k != pipeline);
                t.console_pipes.retain(|(k, _), _| *k != pipeline);
                t.thread_pipes.remove(&pipeline);
            }
        }
    }
}

fn flush_pending_resources() {
    let batch = take_pending_resources();
    if batch.is_empty() {
        return;
    }
    let live = HELD_TITLE.get();
    if !live.is_null() {
        // SAFETY: pointer set only for the duration of run_with_guard on this thread.
        apply_resource_batch(unsafe { &mut *live }, batch);
        return;
    }
    if let Some(mut held) = HELD_RUN.with(|cell| cell.borrow_mut().take()) {
        held.guard.kind = Metric::HoldResource;
        let _ = run_with_guard(&mut held.guard, |t| apply_resource_batch(t, batch));
        HELD_RUN.with(|cell| *cell.borrow_mut() = Some(held));
        return;
    }
    let _site = SiteScope::push_named("flush_pending_resources", 0);
    let mut guard = lock().kind(Metric::HoldResource);
    if !ensure_title(&mut guard) {
        return;
    }
    let _ = run_with_guard(&mut guard, |t| apply_resource_batch(t, batch));
}

fn queue_pending_resource(op: PendingResource) {
    if super::resource_local::local() {
        let for_global = super::resource_local::checking().then(|| op.clone());
        let flush =
            super::resource_local::queue(resource_to_local(op), PENDING_RESOURCE_FLUSH);
        if let Some(op) = for_global {
            PENDING_RESOURCES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(op);
        }
        if flush {
            super::resource_local::publish_local();
            flush_pending_resources();
        }
        return;
    }
    let flush = {
        let mut p = PENDING_RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
        p.push(op);
        p.len() >= PENDING_RESOURCE_FLUSH
    };
    if flush {
        flush_pending_resources();
    }
}

/// Apply queued Create*View mirrors under one TITLE take. Does not hold TITLE between COM calls
/// (unlike parking, which blocked boot when Create*View was followed by Sleep).
fn apply_mirror_batch(t: &mut MetalTitle, batch: Vec<MirrorPlan>) {
    for plan in batch {
        mirror_apply(t, plan);
    }
}

fn flush_pending_mirrors() {
    // Packet / submit-owned / sync_model: Create*View applies on the submit worker, not the record thread.
    if (super::packet::handoff_enabled() && !super::packet::on_worker() && !super::submit_owned::on_worker())
        || (super::sync_model::enabled() && !super::sync_model::on_worker())
    {
        // Publish TLS so the worker's later drain sees this thread's Create*View queue.
        if super::mirror_local::local() {
            super::mirror_local::publish_local();
        }
        return;
    }
    flush_pending_resources();
    let raw = take_pending_mirrors();
    if raw.is_empty() {
        return;
    }
    // Plan offlock (descriptor / placed_info); apply needs TITLE.
    let batch: Vec<MirrorPlan> = raw.into_iter().map(|(h, p)| mirror_plan(h, p)).collect();
    frame_time::count(Metric::MirrorBatches, 1);
    let live = HELD_TITLE.get();
    if !live.is_null() {
        // SAFETY: pointer set only for the duration of run_with_guard on this thread.
        apply_mirror_batch(unsafe { &mut *live }, batch);
        return;
    }
    // Same-thread held run already owns TITLE — must not lock() again (deadlock).
    if let Some(mut held) = HELD_RUN.with(|cell| cell.borrow_mut().take()) {
        held.guard.kind = Metric::HoldMirror;
        let _ = run_with_guard(&mut held.guard, |t| apply_mirror_batch(t, batch));
        HELD_RUN.with(|cell| *cell.borrow_mut() = Some(held));
        return;
    }
    // lock() directly — not with_title_kind — so callers that flush before taking TITLE cannot recurse.
    let _site = SiteScope::push_named("flush_pending_mirrors", 0);
    let mut guard = lock().kind(Metric::HoldMirror);
    if !ensure_title(&mut guard) {
        return;
    }
    let _ = run_with_guard(&mut guard, |t| apply_mirror_batch(t, batch));
}

fn pending_list_op_list(op: &PendingListOp) -> This {
    match op {
        PendingListOp::Dispatch { list, .. }
        | PendingListOp::DispatchThreads { list, .. }
        | PendingListOp::DispatchMesh { list, .. }
        | PendingListOp::ExecuteIndirect { list, .. }
        | PendingListOp::Draw { list, .. }
        | PendingListOp::DrawIndexed { list, .. }
        | PendingListOp::SetHeaps { list, .. } => *list as This,
    }
}

fn to_local_op(op: PendingListOp) -> super::title::PendingLocalOp {
    match op {
        PendingListOp::Dispatch { x, y, z, .. } => super::title::PendingLocalOp::Dispatch { x, y, z },
        PendingListOp::DispatchThreads { threads, .. } => {
            super::title::PendingLocalOp::DispatchThreads { threads }
        }
        PendingListOp::DispatchMesh {
            groups,
            record,
            count,
            stride,
            n,
            ..
        } => super::title::PendingLocalOp::DispatchMesh {
            groups,
            record,
            count,
            stride,
            n,
        },
        PendingListOp::ExecuteIndirect {
            command,
            stride,
            max,
            records,
            count,
            ..
        } => super::title::PendingLocalOp::ExecuteIndirect {
            command,
            stride,
            max,
            records,
            count,
        },
        PendingListOp::Draw {
            vertices,
            instances,
            first,
            first_instance,
            ..
        } => super::title::PendingLocalOp::Draw {
            vertices,
            instances,
            first,
            first_instance,
        },
        PendingListOp::DrawIndexed {
            indices,
            instances,
            first,
            base,
            first_instance,
            ..
        } => super::title::PendingLocalOp::DrawIndexed {
            indices,
            instances,
            first,
            base,
            first_instance,
        },
        PendingListOp::SetHeaps { heaps, .. } => super::title::PendingLocalOp::SetHeaps { heaps },
    }
}

fn from_local_op(list: usize, op: super::title::PendingLocalOp) -> PendingListOp {
    match op {
        super::title::PendingLocalOp::Dispatch { x, y, z } => PendingListOp::Dispatch { list, x, y, z },
        super::title::PendingLocalOp::DispatchThreads { threads } => {
            PendingListOp::DispatchThreads { list, threads }
        }
        super::title::PendingLocalOp::DispatchMesh {
            groups,
            record,
            count,
            stride,
            n,
        } => PendingListOp::DispatchMesh {
            list,
            groups,
            record,
            count,
            stride,
            n,
        },
        super::title::PendingLocalOp::ExecuteIndirect {
            command,
            stride,
            max,
            records,
            count,
        } => PendingListOp::ExecuteIndirect {
            list,
            command,
            stride,
            max,
            records,
            count,
        },
        super::title::PendingLocalOp::Draw {
            vertices,
            instances,
            first,
            first_instance,
        } => PendingListOp::Draw {
            list,
            vertices,
            instances,
            first,
            first_instance,
        },
        super::title::PendingLocalOp::DrawIndexed {
            indices,
            instances,
            first,
            base,
            first_instance,
        } => PendingListOp::DrawIndexed {
            list,
            indices,
            instances,
            first,
            base,
            first_instance,
        },
        super::title::PendingLocalOp::SetHeaps { heaps } => PendingListOp::SetHeaps { list, heaps },
    }
}

fn apply_pending_list_op(t: &mut MetalTitle, op: PendingListOp) {
    let list_ptr = pending_list_op_list(&op);
    if list_ptr.is_null() {
        return;
    }
    let mut list = crate::list::native(list_ptr)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    resolve_pending_roots(t, &mut list);
    match op {
        PendingListOp::Dispatch { x, y, z, .. } => dispatch_in(t, &mut list, x, y, z),
        PendingListOp::DispatchThreads { threads, .. } => dispatch_threads_in(t, &mut list, threads),
        PendingListOp::DispatchMesh {
            groups,
            record,
            count,
            stride,
            n,
            ..
        } => dispatch_mesh_in(t, &mut list, groups, record, count, (stride, n)),
        PendingListOp::ExecuteIndirect {
            command,
            stride,
            max,
            records,
            count,
            ..
        } => {
            // Drop the list lock before re-entering execute_indirect (it takes the list itself).
            drop(list);
            let _ = execute_indirect(list_ptr, command, stride, max, records, count);
            return;
        }
        PendingListOp::Draw {
            vertices,
            instances,
            first,
            first_instance,
            ..
        } => draw_in(t, &mut list, vertices, instances, first, first_instance),
        PendingListOp::DrawIndexed {
            indices,
            instances,
            first,
            base,
            first_instance,
            ..
        } => draw_indexed_in(t, &mut list, indices, instances, first, base, first_instance),
        PendingListOp::SetHeaps { heaps, .. } => {
            let heaps: Vec<This> = heaps.into_iter().map(|h| h as This).collect();
            set_heaps_in(t, &mut list, &heaps);
        }
    }
}

fn apply_pending_batch(t: &mut MetalTitle, batch: Vec<PendingListOp>) {
    for op in batch {
        apply_pending_list_op(t, op);
    }
}

fn run_pending_batch(batch: Vec<PendingListOp>) {
    if batch.is_empty() {
        return;
    }
    flush_pending_mirrors();
    FLUSHING_LIST.set(true);
    let live = HELD_TITLE.get();
    if !live.is_null() {
        // SAFETY: pointer set only for the duration of run_with_guard on this thread.
        apply_pending_batch(unsafe { &mut *live }, batch);
        FLUSHING_LIST.set(false);
        return;
    }
    if let Some(mut held) = HELD_RUN.with(|cell| cell.borrow_mut().take()) {
        held.guard.kind = Metric::HoldList;
        let _ = run_with_guard(&mut held.guard, |t| apply_pending_batch(t, batch));
        HELD_RUN.with(|cell| *cell.borrow_mut() = Some(held));
        FLUSHING_LIST.set(false);
        return;
    }
    let _site = SiteScope::push_named("flush_pending_list_ops", 0);
    let mut guard = lock().kind(Metric::HoldList);
    if !ensure_title(&mut guard) {
        FLUSHING_LIST.set(false);
        return;
    }
    let _ = run_with_guard(&mut guard, |t| apply_pending_batch(t, batch));
    FLUSHING_LIST.set(false);
}

fn take_local_pending(list: This) -> Vec<PendingListOp> {
    if list.is_null() {
        return Vec::new();
    }
    let mut guard = crate::list::native(list)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let local = std::mem::take(&mut guard.pending_local);
    local
        .into_iter()
        .map(|op| from_local_op(list as usize, op))
        .collect()
}

/// Drain `VICTORY_PENDING_LOCAL` ops queued on this list (existing list mutex; no process lock).
fn flush_pending_for_list(list: This) {
    if FLUSHING_LIST.get() || list.is_null() || !super::pending_local::local() {
        return;
    }
    let batch = take_local_pending(list);
    if batch.is_empty() {
        return;
    }
    if super::pending_local::checking() {
        let global = {
            let mut p = PENDING_LIST.lock().unwrap_or_else(|e| e.into_inner());
            let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *p)
                .into_iter()
                .partition(|op| pending_list_op_list(op) == list);
            *p = rest;
            mine
        };
        if global.len() != batch.len() {
            super::pending_local::note_check_mismatch();
            tracing::error!(
                local = batch.len(),
                global = global.len(),
                "VICTORY_PENDING_LOCAL=check mismatch; using global batch"
            );
            run_pending_batch(global);
            return;
        }
    }
    super::pending_local::note_local_flush();
    run_pending_batch(batch);
}

fn flush_pending_list_ops() {
    if FLUSHING_LIST.get() {
        return;
    }
    // Local/check: per-list queues own apply; Close/submit/with_plain_list call flush_pending_for_list.
    if super::pending_local::local() {
        return;
    }
    let batch = std::mem::take(&mut *PENDING_LIST.lock().unwrap_or_else(|e| e.into_inner()));
    if batch.is_empty() {
        return;
    }
    run_pending_batch(batch);
}

fn queue_pending_list_op(op: PendingListOp) {
    if super::pending_local::local() {
        let list = pending_list_op_list(&op);
        if list.is_null() {
            return;
        }
        let for_global = super::pending_local::checking().then(|| op.clone());
        let flush = {
            let mut guard = crate::list::native(list)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.pending_local.push(to_local_op(op));
            guard.pending_local.len() >= PENDING_LIST_FLUSH
        };
        if let Some(op) = for_global {
            PENDING_LIST
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(op);
        }
        if flush {
            flush_pending_for_list(list);
        }
        return;
    }
    let flush = {
        let mut p = PENDING_LIST.lock().unwrap_or_else(|e| e.into_inner());
        p.push(op);
        p.len() >= PENDING_LIST_FLUSH
    };
    if flush {
        flush_pending_list_ops();
    }
}

fn list_batch_queue(op: PendingListOp) -> bool {
    lock_batch_on() && !FLUSHING_LIST.get() && HELD_TITLE.get().is_null()
        && HELD_RUN.with(|c| c.borrow().is_none())
        && {
            queue_pending_list_op(op);
            true
        }
}

/// The title created a view (`placement`) or copied an existing descriptor to `handle`.
/// With `VICTORY_LOCK_BATCH`, Create*View mirrors queue and flush in batches of
/// [`PENDING_MIRROR_FLUSH`] (or sooner on list/submit TITLE takes) — one acquire per batch.
pub(crate) fn mirror(handle: u64, placement: bool) {
    let _mirror = Timer::counted(Metric::DeviceMirror, Metric::DeviceMirrors);
    if !lock_batch_on() {
        let plan = mirror_plan(handle, placement);
        with_run_title(RunKind::Mirror, Metric::HoldMirror, |t| mirror_apply(t, plan));
        return;
    }
    if super::mirror_local::local() {
        let for_global = super::mirror_local::checking().then_some((handle, placement));
        let flush = super::mirror_local::queue(handle, placement, PENDING_MIRROR_FLUSH);
        if let Some(pair) = for_global {
            PENDING_MIRRORS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(pair);
        }
        if flush {
            // Publish before TITLE flush so other threads' drain sees a full batch boundary.
            super::mirror_local::publish_local();
            flush_pending_mirrors();
        }
        return;
    }
    let flush = {
        let mut p = PENDING_MIRRORS.lock().unwrap_or_else(|e| e.into_inner());
        p.push((handle, placement));
        p.len() >= PENDING_MIRROR_FLUSH
    };
    if flush {
        flush_pending_mirrors();
    }
}

/// Destinations of one CopyDescriptors call. Small copies queue like Create*View under
/// `VICTORY_LOCK_BATCH` (prologue 1-wide bursts share flushes); a large single call still takes
/// TITLE once. Flush before list/submit so heap-indexing shaders see the mirrors.
pub(crate) fn mirror_ranges(ranges: &[(u64, u32, u64)]) {
    if ranges.iter().all(|r| r.1 == 0) { return; }
    let total: usize = ranges.iter().map(|r| r.1 as usize).sum();
    if lock_batch_on() && total <= PENDING_MIRROR_FLUSH {
        for &(start, count, step) in ranges {
            for i in 0..u64::from(count) {
                mirror(start + i * step, false);
            }
        }
        return;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_MIRROR_BATCH").as_deref() != Ok("0")) {
        let _ = with_held_run(RunKind::Mirror, Metric::HoldMirror, || {
            for &(start, count, step) in ranges {
                for i in 0..u64::from(count) {
                    mirror(start + i * step, false);
                }
            }
        });
        return;
    }
    let _mirror = Timer::new(Metric::DeviceMirror);
    frame_time::count(Metric::DeviceMirrors, ranges.iter().map(|r| u64::from(r.1)).sum());
    frame_time::count(Metric::MirrorBatches, 1);
    // Descriptor reads + placed_info outside TITLE; apply (realize / host.mirror) under one hold.
    let plans: Vec<MirrorPlan> = ranges
        .iter()
        .flat_map(|&(start, count, step)| {
            (0..u64::from(count)).map(move |i| mirror_plan(start + i * step, false))
        })
        .collect();
    with_title_kind(Metric::HoldMirror, |t| {
        for plan in plans {
            mirror_apply(t, plan);
        }
    });
}

/// What a view needs made before it can be mirrored: decided without TITLE (descriptor table +
/// `placed_info` only). Host knows/resolve/realize/mirror still need the lock.
enum MirrorPlan {
    Nothing(u64),
    Placed {
        handle: u64,
        placement: bool,
        address: u64,
        key: usize,
        info: Option<super::textures::TextureInfo>,
    },
    Object { handle: u64, resource: usize },
}

fn mirror_plan(handle: u64, placement: bool) -> MirrorPlan {
    crate::descriptor::with_view(handle, |view| match view {
        Some(crate::descriptor::View::Placed(_, res, d)) if res[0] > 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let key = super::textures::placed_key(address, res);
            let info = crate::resource::placed_info(address, res);
            MirrorPlan::Placed { handle, placement, address, key, info }
        }
        Some(crate::descriptor::View::Shader(r, _) | crate::descriptor::View::Unordered(r, ..)) => {
            MirrorPlan::Object { handle, resource: *r }
        }
        _ => MirrorPlan::Nothing(handle),
    })
}

fn mirror_apply(t: &mut MetalTitle, plan: MirrorPlan) {
    let handle = match &plan {
        MirrorPlan::Nothing(h) => *h,
        MirrorPlan::Placed { handle, placement, address, key, info } => {
            if !placement {
                t.copied_while_covered(*key);
            }
            if (*placement || !t.host.knows(*key))
                && let Some(info) = info.clone()
                && let Some((pool, _)) = t.host.memory().resolve(*address, 1)
            {
                let _realize = Timer::new(Metric::Realize);
                t.placed_view(*address, *key, pool.id, info, *placement);
            }
            *handle
        }
        MirrorPlan::Object { handle, resource } => {
            let _realize = Timer::new(Metric::Realize);
            t.realize(*resource);
            *handle
        }
    };
    if let Err(e) = t.host.mirror(handle) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 3000 {
            tracing::info!(error = %e, handle = format!("{handle:#x}"), "a descriptor was not mirrored");
        }
    }
}

// --- list recording ---

pub(crate) fn set_pipeline(this: This, pipeline: This) {
    with_plain_list(this, |l| l.pipeline = pipeline as usize);
}

/// The host pipeline of title pipeline `key` for a draw into `targets`, made at first use. A
/// console pipeline's state names no target formats, so it is made again for each set of targets.
fn pipe(t: &mut MetalTitle, key: usize, targets: &TargetFormats, rect: bool) -> Pipe<Metal> {
    if rect && let Some(p) = t.rect_pipes.get(&(key, targets.clone())) {
        return p.clone();
    }
    if !rect && let Some(p) = t.pipelines.get(&key) {
        return p.clone();
    }
    let console_key = (key, targets.clone());
    if !rect && let Some(p) = t.console_pipes.get(&console_key) {
        return p.clone();
    }
    // A cold first world frame binds ~1,300 pipelines; translating them all here holds the frame
    // past the title's watchdog. By default (`no_inline_compiles`) the frame never translates or
    // waits: unready shaders are put off and their work dropped this time (retried later), and
    // Metal compiles run only on `pipeline-compile` workers. `VICTORY_INLINE_COMPILES=1` restores
    // the old budget wait (10 s then 20 ms).
    let frame = crate::frame::current();
    let left = frame_left();
    if (no_inline_compiles() || left.is_zero())
        && let Some((stages, _)) = crate::pipeline::native_stages(key as This)
        && stages.iter().any(|(_, s)| !s.native_ready())
    {
        for (_, s) in stages.iter().filter(|(_, s)| !s.native_ready()) {
            crate::pipeline::prewarm_next(s);
        }
        let n = PUT_OFF.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(frame, put_off = n, "pipelines put off for their translations so far");
        }
        return Pipe::Refused;
    }
    // A pipeline Metal is still compiling when the budget ends (or with no-inline always) is put off.
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let (made, console) = make_pipe(t, key, targets, rect);
    if t.shaders.put_off != put_off {
        return made;
    }
    if rect {
        t.rect_pipes.insert(console_key, made.clone());
    } else if console {
        t.console_pipes.insert(console_key, made.clone());
    } else {
        t.pipelines.insert(key, made.clone());
    }
    made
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
/// a shader the host cannot run ([`victory_metal::is_compiler_crash`]), the frame spends the rest
/// of its pipeline budget. One frame on 27 November spent 7.3 s on nine crashes of the same
/// pipeline's compiles (issue #181), about 0.85 s each; with the budget spent, that frame's other
/// new pipelines are put off and retried in later frames, where the crash memory refuses the bad
/// ones at once. A single crash can still cost the frame the ~0.85 s it takes, or on macOS 15 the
/// ~30 s the compiler retries for, out of its budget.
pub(crate) fn compile_failed(name: &str, error: &str) {
    if !victory_metal::is_compiler_crash(error) {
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
    let _title = lock();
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

/// Default: the frame never waits on Metal compiles (`Duration::ZERO`). Set
/// `VICTORY_INLINE_COMPILES=1` to restore the old budget (10 s, then 20 ms for archive hits).
fn no_inline_compiles() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var_os("VICTORY_INLINE_COMPILES").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// How long a new pipeline may hold the current frame while Metal makes it.
///
/// Default is zero (queue the compile, put the draw off). With `VICTORY_INLINE_COMPILES=1`: what
/// the frame has left of its budget; past it, 20 ms for an archive/disk hit, then nothing. A cold
/// world frame asking for ~800 past budget at 20 ms each would be 16 s. A crash-spent frame gets
/// nothing.
fn compile_wait(t: &MetalTitle) -> std::time::Duration {
    if no_inline_compiles() {
        return std::time::Duration::ZERO;
    }
    const ARCHIVED: std::time::Duration = std::time::Duration::from_millis(20);
    /// The frame last past its budget, and the pipelines put off before that.
    static PAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let left = frame_left();
    if !left.is_zero() {
        return left;
    }
    if frame_spent_by_crash() {
        return std::time::Duration::ZERO;
    }
    let frame = crate::frame::current();
    let mut past = PAST.lock().unwrap_or_else(|e| e.into_inner());
    if past.0 != frame {
        *past = (frame, t.shaders.put_off);
    }
    if past.1 == t.shaders.put_off { ARCHIVED } else { left }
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

// Pass trace (`VICTORY_TRACE_PASSES=<dir>,<skip>,<presents>`, docs/native-host.md): every draw,
// dispatch, clear and copy of a few world frames in queue order (`PASS`), the commands the host
// could not prepare (`PASSFAIL`), and at the window's last present each texture they named
// (`PASSTEX`, with a .ppm in <dir>). Off unless the variable is set: callers test `pass_on()`
// before building a line, so with it unset no line is formatted and nothing is kept.
use super::pass_on;
static PASS_KEYS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
// Why the last draw on this thread was dropped, for its `PASS` line.
thread_local! { static LAST_WHY: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") }; }

/// `VICTORY_TRACE_PASSES`' value: the folder for images, how many world presents to let pass
/// first, and how many presents the window lasts after the one that opens it.
fn pass_config(v: &str) -> (String, u64, i64) {
    let mut parts = v.split(',');
    let dir = parts.next().filter(|d| !d.is_empty()).unwrap_or(".").to_owned();
    let skip = parts.next().and_then(|s| s.trim().parse().ok()).unwrap_or(100);
    let presents = parts.next().and_then(|s| s.trim().parse().ok()).unwrap_or(4);
    (dir, skip, presents)
}

#[cfg(test)]
#[test]
fn pass_trace_reads_its_switch_and_stays_off_without_it() {
    assert_eq!(pass_config("/tmp/p,8,5"), ("/tmp/p".into(), 8, 5));
    assert_eq!(pass_config("/tmp/p"), ("/tmp/p".into(), 100, 4));
    assert_eq!(pass_config(",x,"), (".".into(), 100, 4));
    // No test sets `VICTORY_TRACE_PASSES`, so the window never opens and nothing is noted.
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
        t.host.pass_views(l.list.compute_args(), &[])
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
        t.host.pass_views(root, &limits)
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

/// At each present: switch the window on and off, and while on write every texture the window's
/// work named: its range, how much is non-zero and not finite, and (colour formats) an image.
fn pass_present(resource: This) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LEFT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MIN);
    static NUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CONFIG: OnceLock<Option<(String, u64, i64)>> = OnceLock::new();
    let Some((dir, skip, presents)) =
        CONFIG.get_or_init(|| std::env::var("VICTORY_TRACE_PASSES").ok().map(|v| pass_config(&v)))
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
    if left == i64::MIN {
        if WORLD.load(Ordering::Relaxed) >= skip {
            LEFT.store(presents, Ordering::Relaxed);
            super::PASS_ON.store(true, Ordering::Relaxed);
            eprintln!("PASSWINDOW start present={num} t={now}");
        }
        return;
    }
    if left < 0 {
        return;
    }
    eprintln!("PASSPRESENT present={num} left={left} resource={}", pass_tex(resource as usize));
    let dump = left == 0 || std::env::var("VICTORY_TRACE_PASSES_DUMP_EACH").is_ok();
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
            let bpp = match info.format { 2 => 16, 10 | 11 | 16 => 8, 24 | 26 | 28 | 29 | 34 | 41 | 42 | 67 | 87 | 91 => 4, 49 | 54 | 56 | 57 => 2, 61 | 62 | 65 => 1, _ => 0 };
            // A 3D texture (a colour grading table) is read whole; arrays are skipped.
            let d = if info.dimension == victory_formats::texture::Dimension::Tex3d { info.depth_or_layers.max(1) as usize } else { 1 };
            if bpp == 0 || w * h == 0 || w * h > 3840 * 2160 || d == 1 && info.depth_or_layers > 1 && info.format != 28 {
                eprintln!("PASSTEX present={num} key={key:#x} fmt={} {w}x{h} layers={} skipped{}", info.format, info.depth_or_layers, pass_mips(t, key, &info));
                continue;
            }
            let Some(tex) = t.texture_of(key) else {
                eprintln!("PASSTEX present={num} key={key:#x} fmt={} {w}x{h} no host texture", info.format);
                continue;
            };
            let mut raw = vec![0u8; w * h * d * bpp];
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
            let nonzero = raw.chunks_exact(bpp).filter(|p| p.iter().any(|&b| b != 0)).count() as f64 / (w * h * d) as f64;
            let mut slices = String::new();
            if d > 1 {
                let lit = raw.chunks_exact(w * h * bpp).filter(|s| s.iter().any(|&b| b != 0)).count();
                let distinct = raw.chunks_exact(bpp).collect::<std::collections::HashSet<_>>().len();
                slices = format!(" depth={d} slices_nonzero={lit} distinct_texels={distinct}");
            }
            let name = format!("p{num}_{key:x}_f{}_{w}x{h}.ppm", info.format);
            let mut out = format!("P6\n{w} {}\n255\n", h * d).into_bytes();
            let mut extra = String::new();
            match info.format {
                2 | 10 | 24 | 26 => {
                    let rgb: Vec<[f32; 3]> = raw.chunks_exact(bpp).map(|p| decode_hdr(info.format, p)).collect();
                    let (mut max, mut min, mut sum, mut bad, mut neg) = (f32::MIN, f32::MAX, 0f64, 0usize, 0usize);
                    for v in rgb.iter().flatten() {
                        if !v.is_finite() { bad += 1; continue; }
                        max = max.max(*v); min = min.min(*v); sum += f64::from(*v); neg += usize::from(*v < 0.0);
                    }
                    // format 10: count infinities and NaNs by their bits (decode_hdr folds inf).
                    let mut nan16 = 0usize;
                    if info.format == 10 {
                        nan16 = raw.chunks_exact(2).filter(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7c00 == 0x7c00).count();
                    }
                    extra = format!(" max={max} min={min} mean={} notfinite={bad} infnan16={nan16} negative={neg}", sum / (rgb.len() * 3).max(1) as f64);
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
            eprintln!("PASSTEX present={num} key={key:#x} fmt={} {w}x{h} at={:#x} nonzero={nonzero:.4}{slices}{extra} file={name}", info.format, info.memory as usize);
        }
    });
}

/// For a single 2D texture `PASSTEX` decodes no image of (block-compressed ones): the share of
/// non-zero elements (blocks) in each mip of the host texture, and in the title memory the
/// host read it from (mips in the tail, which share a block, are left out), so a trace shows
/// which mips the title had not filled and which the host had not uploaded.
fn pass_mips(t: &mut MetalTitle, key: usize, info: &super::textures::TextureInfo) -> String {
    let l = &info.layout;
    let n = l.desc.element_bytes as usize;
    if info.depth_or_layers > 1 || info.dimension != victory_formats::texture::Dimension::Tex2d || n == 0 {
        return String::new();
    }
    let Some(tex) = t.texture_of(key) else { return " no host texture".into() };
    let share = |bytes: &[u8]| bytes.chunks_exact(n).filter(|e| e.iter().any(|&b| b != 0)).count() as f64 / (bytes.len() / n).max(1) as f64;
    let (mut host, mut title) = (Vec::new(), Vec::new());
    for (mip, m) in l.mips.iter().enumerate() {
        let (w, h) = (m.width as usize, m.height as usize);
        let mut out = vec![0u8; w * h * n];
        victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, mip, 0, &mut out, w * n, w * h * n);
        host.push(format!("{:.3}", share(&out)));
        if (mip as u32) < l.first_tail_mip {
            let bytes = super::textures::read_memory(info.memory.wrapping_add(m.offset as usize), (m.pitch * m.rows) as usize * n);
            title.push(format!("{:.3}", share(&bytes)));
        }
    }
    format!(" at={:#x} mips_nonzero=[{}] title_mips_nonzero=[{}]", info.memory as usize, host.join(","), title.join(","))
}

/// Work dropped because its pipeline has no host pipeline.
static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A draw into `l`'s targets that the host drops, counted per target for the trace.
fn trace_drop(l: &MetalList) {
    l.target_keys.iter().for_each(|&k| trace_bump(k, 2));
}

/// A dropped draw or execution, by what it was (its shaders and targets), for the frame trace.
pub(crate) fn trace_drop_pipe(key: String) {
    let mut d = DROP_PIPES.lock().unwrap_or_else(|e| e.into_inner());
    match d.iter_mut().find(|(k, _)| *k == key) {
        Some((_, n)) => *n += 1,
        None => d.push((key, 1)),
    }
}

/// Work dropped since the last present, by reason, for the `VICTORY_TRACE_TARGETS` frame line.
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
fn dropped(why: &'static str) {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    if pass_on() {
        LAST_WHY.with(|w| w.set(why));
    }
    warn_once(why);
    trace_reason(why);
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
static ENCODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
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


fn memory_summary_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_MEMORY_SUMMARY").as_deref(), Ok("1")))
}

/// One-line memory summary every 600 presents: `task_info` footprint plus last-known Metal /
/// title counters (atomics / try-lock; never blocks the present path on TITLE). Also host-side
/// rows: title_resident (mincore), malloc zones, mirror_cache entries, host_own buffers, scanner
/// skip/read under `VICTORY_SCAN_RESIDENT`.
fn memory_summary_line(presented: u64) {
    #[cfg(target_os = "macos")]
    let footprint_mib = victory_platform::mem::footprint() >> 20;
    #[cfg(not(target_os = "macos"))]
    let footprint_mib = 0usize;
    #[cfg(target_os = "macos")]
    let malloc_mib = victory_platform::mem::malloc_in_use_bytes() >> 20;
    #[cfg(not(target_os = "macos"))]
    let malloc_mib = 0usize;
    let (scan_skip_mib, scan_read_mib, scan_check_mismatch) =
        super::textures::scan_resident_stats_mib();
    // Best-effort snapshot without waiting on TITLE.
    let snap = match TITLE.try_lock() {
        Ok(guard) => {
            let Some(shared) = guard.as_ref() else {
                tracing::info!(
                    presented,
                    footprint_mib,
                    title_touched_mib = 0u64,
                    title_resident_mib = 0u64,
                    metal_tex_mib = 0u64,
                    metal_buf_mib = 0u64,
                    metal_rt_mib = 0u64,
                    metal_ml_elig_mib = 0u64,
                    metal_twin_mib = 0u64,
                    metal_depth_mib = 0u64,
                    metal_heap_mib = 0u64,
                    metal_heap_gap_mib = 0u64,
                    metal_own_buf_mib = 0u64,
                    over_mem_mib = 0u64,
                    copy_tex_mib = 0u64,
                    over_fmt_mib = "",
                    copy_fmt_mib = "",
                    rt_one_refuse_n = 0u64,
                    rt_one_refuse_mib = 0u64,
                    rt_one_ok_mib = 0u64,
                    malloc_mib,
                    mirror_cache_n = 0usize,
                    host_own_mib = 0u64,
                    entry_pages = 0usize,
                    scan_skip_mib,
                    scan_read_mib,
                    scan_check_mismatch,
                    "memory summary"
                );
                return;
            };
            let t = &shared.0;
            let pools = t.host.memory();
            let (_, tables) = pools.mappings();
            let mut pool_lens = std::collections::HashMap::<usize, (usize, usize)>::new();
            for (_, _, p, _) in &tables {
                pool_lens.entry(p.id).or_insert((p.base, p.len));
            }
            let title_touched_mib =
                pool_lens.values().map(|&(_, l)| l as u64).sum::<u64>() >> 20;
            #[cfg(target_os = "macos")]
            let title_resident_mib = pool_lens
                .values()
                .map(|&(base, len)| victory_platform::mem::resident_bytes(base, len) as u64)
                .sum::<u64>()
                >> 20;
            #[cfg(not(target_os = "macos"))]
            let title_resident_mib = title_touched_mib;
            let mut metal_tex = 0u64;
            let mut metal_rt = 0u64;
            let mut metal_ml_elig = 0u64;
            let mut over_mem = 0u64;
            let mut copy_tex = 0u64;
            let mut over_by_fmt = std::collections::BTreeMap::<u32, u64>::new();
            let mut copy_by_fmt = std::collections::BTreeMap::<u32, u64>::new();
            #[cfg(target_os = "macos")]
            let (rt_one_refuse_n, rt_one_refuse_mib, rt_one_ok_mib) =
                super::textures::rt_one_copy::refusal_stats();
            #[cfg(not(target_os = "macos"))]
            let (rt_one_refuse_n, rt_one_refuse_mib, rt_one_ok_mib) = (0u64, 0u64, 0u64);
            let mut seen = std::collections::HashSet::new();
            for ttex in t.textures.values() {
                let (shared, accounted, fmt) = ttex.summary_tex_bytes();
                if shared {
                    over_mem += accounted;
                    *over_by_fmt.entry(fmt).or_default() += accounted;
                } else {
                    copy_tex += accounted;
                    *copy_by_fmt.entry(fmt).or_default() += accounted;
                }
                let ptr = std::rc::Rc::as_ptr(&ttex.texture);
                if !seen.insert(ptr) {
                    continue;
                }
                let b = t.host.backend.texture_bytes(&ttex.texture);
                metal_tex += b;
                if ttex.info.render_target() {
                    metal_rt += b;
                    if let Some(d) = ttex.info.desc() {
                        if victory_metal::gfx::memoryless_eligible(&d) {
                            metal_ml_elig += b;
                        }
                    }
                }
            }
            let classes = t.host.memory_class_bytes();
            let metal_all =
                victory_backend::backend::ComputeBackend::allocated_bytes(&t.host.backend);
            let metal_tex_mib = metal_tex >> 20;
            let metal_buf_mib = metal_all.saturating_sub(metal_tex) >> 20;
            let (mirror_cache_n, host_own_mib, entry_pages) = t.host.host_memory_counters();
            let fmt_mib = |m: &std::collections::BTreeMap<u32, u64>| -> String {
                m.iter()
                    .map(|(f, b)| format!("{f}:{}", b >> 20))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            (
                title_touched_mib,
                title_resident_mib,
                metal_tex_mib,
                metal_buf_mib,
                metal_rt >> 20,
                metal_ml_elig >> 20,
                classes.twin >> 20,
                classes.depth >> 20,
                classes.heap >> 20,
                classes.heap_gap >> 20,
                classes.own >> 20,
                mirror_cache_n,
                host_own_mib,
                entry_pages,
                over_mem >> 20,
                copy_tex >> 20,
                fmt_mib(&over_by_fmt),
                fmt_mib(&copy_by_fmt),
                rt_one_refuse_n,
                rt_one_refuse_mib,
                rt_one_ok_mib,
            )
        }
        Err(_) => (
            0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0usize, 0u64, 0usize,
            0u64, 0u64, String::new(), String::new(), 0u64, 0u64, 0u64,
        ),
    };
    let (
        title_touched_mib,
        title_resident_mib,
        metal_tex_mib,
        metal_buf_mib,
        metal_rt_mib,
        metal_ml_elig_mib,
        metal_twin_mib,
        metal_depth_mib,
        metal_heap_mib,
        metal_heap_gap_mib,
        metal_own_buf_mib,
        mirror_cache_n,
        host_own_mib,
        entry_pages,
        over_mem_mib,
        copy_tex_mib,
        over_fmt_mib,
        copy_fmt_mib,
        rt_one_refuse_n,
        rt_one_refuse_mib,
        rt_one_ok_mib,
    ) = snap;
    tracing::info!(
        presented,
        footprint_mib,
        title_touched_mib,
        title_resident_mib,
        metal_tex_mib,
        metal_buf_mib,
        metal_rt_mib,
        metal_ml_elig_mib,
        metal_twin_mib,
        metal_depth_mib,
        metal_heap_mib,
        metal_heap_gap_mib,
        metal_own_buf_mib,
        over_mem_mib,
        copy_tex_mib,
        over_fmt_mib = over_fmt_mib.as_str(),
        copy_fmt_mib = copy_fmt_mib.as_str(),
        rt_one_refuse_n,
        rt_one_refuse_mib,
        rt_one_ok_mib,
        malloc_mib,
        mirror_cache_n,
        host_own_mib,
        entry_pages,
        scan_skip_mib,
        scan_read_mib,
        scan_check_mismatch,
        "memory summary"
    );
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
    let bvh_builder_skipped = BVH_BUILDER_SKIPPED.load(Ordering::Relaxed);
    let (r, heap_cleared, [dropped_unset_root, dropped_unmapped, dropped_failed, typed_views, resource_heaps, twin_copies], metal_mb) = with_title(|t| {
        let h = &t.host;
        (h.backend.residency_counts(), h.cleared(), [h.unset_roots(), h.unmapped(), h.failed(), h.typed_views(), h.resource_heaps() as u64, h.twin_copies()], victory_backend::backend::ComputeBackend::allocated_bytes(&h.backend) >> 20)
    })
    .unwrap_or_default();
    // Where the memory is when command buffers stall (#79): Metal's own count and the process footprint.
    #[cfg(target_os = "macos")]
    let footprint_mb = victory_platform::mem::footprint() >> 20;
    #[cfg(not(target_os = "macos"))]
    let footprint_mb = 0usize;
    tracing::info!(frame, recorded, encoded, no_pipeline, no_texture, mesh, mesh_indirect, indirect, texture_copies = copies, copies_recorded, mesh_drawn, mesh_split_drawn, mesh_refused_over_limit, mesh_refused_conversion, mesh_refused_no_pipeline, bvh_builder_skipped, twin_copies, use_resource = r.use_resource, heap_resources = r.heap_resources, heap_entries = r.heap_entries, heap_allocations = r.heap_allocations, heap_set_mb = r.heap_set_bytes >> 20, metal_mb, footprint_mb, heap_cleared, dropped_unset_root, dropped_unmapped, dropped_failed, typed_views, resource_heaps, "native draws so far");
    if let Some(n) = super::host::heap_set_trace()
        && let Some([all, idle, never]) = with_title(|t| t.host.heap_set_report(n)).flatten()
    {
        let mb = |b: u64| b >> 20;
        tracing::info!(frame, idle_frames = n, textures = all.0, textures_mb = mb(all.1), buffers = all.2, buffers_mb = mb(all.3), idle_textures = idle.0, idle_textures_mb = mb(idle.1), idle_buffers = idle.2, idle_buffers_mb = mb(idle.3), never_textures = never.0, never_textures_mb = mb(never.1), never_buffers = never.2, never_buffers_mb = mb(never.3), "heap set: allocations (once over all heaps) no bound table named for that many frames (idle), or ever (never)");
    }
    if dropped_unmapped > 0 && env_set!("VICTORY_TRACE_TARGETS") {
        let (kinds, top) = with_title(|t| t.host.unmapped_kinds(12)).unwrap_or_default();
        tracing::info!(frame, kinds, ?top, "commands dropped at unmapped title memory so far, by kind");
    }
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var_os("VICTORY_TRACE_SHADER_CACHE").is_some_and(|v| !v.is_empty() && v != "0")) {
        let (shaders_cached, shaders_translated) = crate::shader_cache::counts();
        let (libraries_cached, libraries_converted) = victory_metal::disk::counts();
        tracing::info!(frame, shaders_cached, shaders_translated, libraries_cached, libraries_converted, "native shader cache so far");
    }
    let (typed_views, typed_views_live) =
        with_title(|t| (t.host.typed_views(), t.host.live_typed_views())).unwrap_or_default();
    if typed_views > 0 {
        tracing::info!(frame, typed_views, typed_views_live, "native typed buffer views");
    }
    super::descriptor_trace::log(frame);
}

/// `VICTORY_DEBUG_DEPTH_ALWAYS=<hash>[+w],...`: pipelines with a stage of one of these hashes
/// draw with the depth test ALWAYS (`+w`: and write depth), to tell a depth test that fails from
/// a pixel shader that writes nothing. `Some(write)` for such a pipeline.
fn debug_depth_always(stages: &[(&'static str, std::sync::Arc<crate::pipeline::Shader>)]) -> Option<bool> {
    static LIST: OnceLock<Vec<(String, bool)>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_DEBUG_DEPTH_ALWAYS")
            .map(|v| v.split(',').filter(|h| !h.is_empty()).map(|h| (h.trim_end_matches("+w").to_owned(), h.ends_with("+w"))).collect())
            .unwrap_or_default()
    });
    stages.iter().find_map(|(_, sh)| list.iter().find(|(h, _)| sh.hash.ends_with(h.as_str())).map(|&(_, w)| w))
}

/// A title pipeline object's host pipeline: its shaders translated for the host, then converted.
/// The second result says the pipeline depends on the draw's targets.
fn make_pipe(t: &mut MetalTitle, key: usize, targets: &TargetFormats, rect: bool) -> (Pipe<Metal>, bool) {
    let Some((stages, graphics)) = crate::pipeline::native_stages(key as This) else {
        return (Pipe::Refused, false);
    };
    let graphics = graphics.map(|g| {
        if g.names_targets() {
            (g, false)
        } else {
            (super::console_state::graphics_state_for(&g, targets.color.clone(), targets.depth), true)
        }
    });
    let console = graphics.as_ref().is_some_and(|g| g.1);
    if console && env_set!("VICTORY_TRACE_BIND") {
        tracing::info!(pipeline = key, ?targets, state = ?graphics.as_ref().map(|g| &g.0), "console pipeline state at its draw");
    }
    let mut graphics = graphics.map(|g| g.0);
    if let (Some(g), Some(write)) = (graphics.as_mut(), debug_depth_always(&stages)) {
        g.debug_depth_always(write);
    }
    (make_host_pipe(t, stages, graphics, rect), console)
}

/// The host pipeline of compute pipeline `key` for dispatches of thread counts, made at first
/// use: its shader translated for them (`Options::thread_counts`).
fn thread_pipe(t: &mut MetalTitle, key: usize) -> Pipe<Metal> {
    if let Some(p) = t.thread_pipes.get(&key) {
        return p.clone();
    }
    if (no_inline_compiles() || frame_left().is_zero())
        && let Some(s) = crate::pipeline::compute_shader(key as This)
        && !s.threads_ready()
    {
        put_off(format!("{} threads", s.hash), move || drop(s.native_threads_shader()));
        return Pipe::Refused;
    }
    let (hash, shader) = crate::pipeline::native_threads(key as This);
    let name = format!("compute {hash} by thread counts");
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let made = match shader {
        Ok(cs) => t.compute_pipe(&cs, &name),
        Err(e) => {
            t.refused_translation(&name, e);
            Pipe::Refused
        }
    };
    if t.shaders.put_off == put_off {
        t.thread_pipes.insert(key, made.clone());
    }
    made
}

fn make_host_pipe(
    t: &mut MetalTitle,
    stages: Vec<(&'static str, Arc<crate::pipeline::Shader>)>,
    graphics: Option<Graphics>,
    rect: bool,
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
        let pixel = stages.iter().find(|s| s.0 == "pixel").map(|s| s.1.clone());
        if (no_inline_compiles() || frame_left().is_zero()) && !mesh.linked_ready(pixel.as_deref()) {
            let mesh = mesh.clone();
            let pixel = pixel.clone();
            put_off(format!("{} linked", mesh.hash), move || {
                drop(mesh.native_linked(pixel.as_deref()));
            });
            t.shaders.put_off += 1;
            return Pipe::Refused;
        }
        return match (graphics.as_ref(), mesh.native_linked(pixel.as_deref())) {
            // Use the source mesh identity for the once-per-shader output-limit warning,
            // regardless of the stream's stage order or which pixel shader it pairs with.
            (Some(g), Ok(linked)) => {
                let more: Vec<&victory_shader::emit::HostShader> = linked.passes[1..].iter().map(|p| &**p).collect();
                t.render_pipe_passes(&linked.passes[0], &more, linked.pixel.as_deref(), g, &format!("mesh {}", mesh.hash))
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
    for (stage, shader) in &stages {
        let rectangle = rect && *stage == "vertex" && graphics.as_ref().is_some_and(|g| !g.is_guessed());
        if rectangle && (no_inline_compiles() || frame_left().is_zero()) && !shader.rect_ready() {
            let shader = shader.clone();
            put_off(format!("{} rect", shader.hash), move || { let _ = shader.native_rect(); });
            t.shaders.put_off += 1;
            return Pipe::Refused;
        }
        let made = (if rectangle { shader.native_rect() } else { shader.native() }).map(Arc::clone).map_err(str::to_owned);
        let made = match made {
            Ok(_) if *stage == "pixel" && integer != 0 => {
                if (no_inline_compiles() || frame_left().is_zero()) && !shader.targets_cached(integer) {
                    let s = shader.clone();
                    put_off(format!("{} targets {integer}", s.hash), move || drop(s.translate_targets(integer)));
                    // Counted as put off, so `pipe` does not keep the refusal.
                    t.shaders.put_off += 1;
                    return Pipe::Refused;
                }
                shader.translate_targets(integer).map_err(|e| format!("integer targets {integer:#b}: {e}"))
            }
            made => made,
        };
        match made {
            Ok(h) => hosts.push((*stage, h)),
            Err(e) => {
                t.refused_translation(&name, e.to_string());
                return Pipe::Refused;
            }
        }
    }
    let find = |stage: &str| hosts.iter().find(|h| h.0 == stage).map(|h| &*h.1);
    match graphics {
        None => match find("compute") {
            Some(cs) => t.compute_pipe(cs, &name),
            None => Pipe::Refused,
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
            None => Pipe::Refused,
        },
        Some(g) => match find("vertex") {
            Some(vs) => t.render_pipe(vs, find("pixel"), &g, &name),
            None => {
                t.refused_translation(&name, "a graphics pipeline without a vertex shader".into());
                Pipe::Refused
            }
        },
    }
}

/// The shader path's counters: pipelines made and cached, refusals by reason.
pub fn shader_stats() -> Option<super::shaders::ShaderStats> {
    with_title(|t| t.shaders.clone())
}

/// Makes title pipeline `key` the compute pipeline of a pre-translated DXIL container with the
/// given group size (what a translated shader's pipeline is made of); for diagnostics and tests.
pub fn install_compute_pipeline(key: usize, dxil: &[u8], threads: [usize; 3]) -> Result<(), String> {
    with_title(|t| {
        let pso = t.host.compute_pipeline(dxil, threads)?;
        t.pipelines.insert(key, Pipe::Compute(pso));
        Ok(())
    })
    .unwrap_or_else(|| Err("no native host GPU".into()))
}

/// Requested dispatches suppressed by the builder policy; indirect counts are the maximum
/// records requested, since the count buffer belongs to the GPU and is never read on the CPU.
static BVH_BUILDER_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn skip_builder_dispatches(pipeline: usize, count: u32) -> bool {
    if crate::pipeline::is_builder(pipeline as This) && !super::shaders::builder_runs() {
        BVH_BUILDER_SKIPPED.fetch_add(u64::from(count), Ordering::Relaxed);
        return true;
    }
    false
}


/// Debugging, `VICTORY_DEBUG_FILL_INPUT=<shader hash>:<root slot>.<entry>:<byte>`: each time a
/// compute shader with that hash is dispatched, level 0 of the texture its table at that root
/// slot shows at that entry is filled with the byte, from the CPU, at once (not ordered with
/// the GPU's work: for a texture nothing else writes). Stands in for a pass the host does not
/// run yet: `5741294cf872ffb9:0.95:255` gives the tiled lighting a sun shadow mask of "lit
/// everywhere" where the tiled cascade shadow shaders that write it are refused.
fn debug_fill_input(t: &mut MetalTitle, l: &MetalList) {
    static SPEC: OnceLock<Option<(String, usize, usize, u8)>> = OnceLock::new();
    let Some((hash, slot, entry, byte)) = SPEC.get_or_init(|| {
        let v = std::env::var("VICTORY_DEBUG_FILL_INPUT").ok()?;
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
    ONCE.call_once(|| tracing::warn!(shader = hash, slot, entry, byte, format = info.format, w, h, "VICTORY_DEBUG_FILL_INPUT: a compute shader's input texture is filled before each of its dispatches"));
    victory_backend::resources::ResourceBackend::upload_texture(&t.host.backend, &tex, 0, 0, &vec![*byte; row * h], row, row * h);
}

#[cfg(test)]
pub(crate) fn install_test_render_pipeline(
    key: usize,
    pso: Rc<<Metal as victory_backend::resources::GraphicsBackend>::RenderPipeline>,
) {
    with_title(|t| {
        t.pipelines.insert(key, Pipe::Render(pso, None));
    });
}

fn dispatch_in(t: &mut MetalTitle, l: &mut MetalList, x: u32, y: u32, z: u32) {
    if skip_builder_dispatches(l.pipeline, 1) {
        flow_snap_compute_missed(l, "dropped (builder policy)");
        return;
    }
    match pipe(t, l.pipeline, &TargetFormats::default(), false) {
        _ if skipped_dispatch(t, l, &format!("groups [{x}, {y}, {z}]")) => {}
        Pipe::Compute(pso) => {
            trace_record_dispatch(t, l, "ran");
            if pass_on() {
                pass_note(t, l, &format!("dispatch[{x},{y},{z}]"), "ran", true, 1);
            }
            trace_flow_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), "encoded", &format!("groups [{x}, {y}, {z}]"), None);
            debug_fill_input(t, l);
            l.list.set_compute_pipeline(&pso);
            if let Err(e) = flow_snap_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), ![x, y, z].contains(&0), |l| l.list.dispatch(x, y, z)) {
                tracing::warn!(error = %e, "dispatch");
            }
        }
        p => {
            flow_snap_compute_missed(l, if matches!(p, Pipe::Refused) { "refused" } else { "dropped" });
            dropped_dispatch(t, l, &format!("groups [{x}, {y}, {z}]"), None);
        }
    }
}

pub(crate) fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if this.is_null() {
        return;
    }
    if list_batch_queue(PendingListOp::Dispatch {
        list: this as usize,
        x,
        y,
        z,
    }) {
        return;
    }
    with_run_list(this, Metric::HoldList, |t, l| dispatch_in(t, l, x, y, z));
}

/// Encoded mesh dispatches and refused dispatches (over limit, conversion, no pipeline).
static MESH_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Encoded mesh dispatches whose program is drawn in several passes to fit Metal's mesh output
/// limit (`victory_shader::emit::MeshSplit`); counted once each, in `mesh_drawn` too.
static MESH_SPLIT_DRAWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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

/// `VICTORY_TRACE_MESH_COUNTS=1`: what the mesh dispatches ask for, read from title memory when
/// they are recorded: the thread-group counts of each record and the value of its count buffer.
/// The GPU writes both (culling), so these are the values of the frame before; a tally every
/// 20,000 dispatches says how many ask for no groups at all, and the first 24 are listed.
fn trace_mesh_counts(groups: [u32; 3], record: Option<u64>, count: Option<(u64, u32)>) {
    use std::sync::atomic::AtomicU64;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| env_set!("VICTORY_TRACE_MESH_COUNTS")) {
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
    let asked = match record { Some(at) => read3(at), None => Some(groups) };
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

/// A mesh dispatch of `groups`, or with `record` the `n` records of an `ExecuteIndirect` from
/// that title address on, `stride` bytes apart (`count`: its count buffer); a single indirect
/// record is `(0, 1)`. The pipeline is found once and the records are one command
/// (`NativeList::indirect_records`); every record is counted as its own dispatch.
fn dispatch_mesh_in(
    t: &mut MetalTitle,
    l: &mut MetalList,
    groups: [u32; 3],
    record: Option<u64>,
    count: Option<u64>,
    (stride, n): (u32, u32),
) {
    use super::title::MeshRefusal;
    let records = u64::from(n);
    let start = std::time::Instant::now();
    let targets = l.targets.clone();
    let made = match pipe(t, l.pipeline, &targets, false) {
        Pipe::Guess(g) if l.targets_ready => guess(t, l, &g, false),
        p => p,
    };
    let failure = match made {
        Pipe::Render(pso, binding) if l.targets_ready && pso.mesh_threads().is_some() => {
            let split = pso.mesh_passes() > 1;
            l.list
                .set_graphics_pipeline(&pso, victory_backend::resources::Topology::Triangles);
            l.list.set_graphics_binding(binding);
            let found = std::time::Instant::now();
            let _timed = Defer(|| {
                if record.is_some() {
                    note_indirect(n, start, found)
                }
            });
            if pass_on() {
                pass_note(
                    t,
                    l,
                    &format!("mesh{groups:?} record={record:?}"),
                    "ran",
                    false,
                    n,
                );
            }
            let [x, y, z] = groups;
            let result = match record {
                Some(record) => l
                    .list
                    .indirect_records(record, stride, n, count, |l, r, c| l.dispatch_mesh_indirect(r, c)),
                None => l.list.dispatch_mesh(x, y, z),
            };
            match result {
                Ok(()) => {
                    ENCODED.fetch_add(records, Ordering::Relaxed);
                    MESH_COUNTS[0].fetch_add(records, Ordering::Relaxed);
                    MESH_SPLIT_DRAWN.fetch_add(u64::from(split) * records, Ordering::Relaxed);
                    l.target_keys
                        .iter()
                        .for_each(|&k| (0..n).for_each(|_| trace_bump(k, 0)));
                    trace_present_draw(t, l);
                    return;
                }
                Err(e) => tracing::warn!(error = %e, "mesh dispatch"),
            }
            MeshRefusal::NoPipeline
        }
        Pipe::MeshRefused(r) => r,
        Pipe::Skipped => {
            warn_once("a mesh dispatch whose guessed 0x1c8 stage registers are undecoded");
            MeshRefusal::NoPipeline
        }
        _ => MeshRefusal::NoPipeline,
    };
    if pass_on() {
        pass_note(t, l, "mesh", &format!("refused {failure:?}"), false, n);
    }
    for _ in 0..n {
        trace_drop(l);
        refuse_mesh(failure, record.is_some());
    }
}

fn dispatch_mesh_from(this: This, groups: [u32; 3], record: Option<u64>, count: Option<u64>, (stride, n): (u32, u32)) {
    if n == 0 {
        return;
    }
    let records = u64::from(n);
    RECORDED.fetch_add(records, Ordering::Relaxed);
    for i in 0..n {
        trace_mesh_counts(groups, record.map(|r| r + u64::from(i) * u64::from(stride)), count.map(|c| (c, i)));
    }
    if this.is_null() {
        return;
    }
    if list_batch_queue(PendingListOp::DispatchMesh {
        list: this as usize,
        groups,
        record,
        count,
        stride,
        n,
    }) {
        return;
    }
    with_list(this, |t, l| dispatch_mesh_in(t, l, groups, record, count, (stride, n)));
}

/// `VICTORY_TRACE_FLOW=<seconds>[,<frames>]`: every compute dispatch and indirect mesh execution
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
    dim: victory_backend::resources::TexDim,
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
        dim: victory_backend::resources::TexDim::D2,
    }))
}

fn flow_resource_texture(key: usize) -> Option<FlowTexture> {
    // `texture_info` dereferences an object; a placed key must never reach it.
    let info = crate::resource::is_resource(key as This).then(|| crate::resource::texture_info(key as This)).flatten()?;
    let desc = info.desc()?;
    Some(FlowTexture {
        key, address: info.memory as u64, format: info.format, width: desc.width, height: desc.height,
        depth: if desc.dim == victory_backend::resources::TexDim::D3 { desc.depth_or_layers } else { 1 },
        dim: desc.dim,
    })
}

/// Canonical DXGI numbers for placed keys, whose format comes from `Title::format_of`.
fn flow_dxgi_format(format: victory_backend::resources::Format) -> u32 {
    use victory_backend::resources::Format::*;
    match format {
        Rgba8Unorm => 28,
        Rgba8UnormSrgb => 29,
        Bgra8Unorm => 87,
        Bgra8UnormSrgb => 91,
        Rgba16Float => 10,
        R32Float => 41,
        D32Float => 40,
        D32FloatS8 => 20,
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
        Bc3Srgb => 78,
        Bgr5a1Unorm => 86,
        Abgr4Unorm => 115,
        Bc6hSigned => 96,
        Rgba32Sint => 4,
        Rgba16Uint => 12,
        Rgba16Sint => 14,
        Rg32Sint => 18,
        Rgb10a2Uint => 25,
        Rgba8Snorm => 31,
        Rgba8Sint => 32,
        Rg16Snorm => 37,
        Rg16Sint => 38,
        R32Sint => 43,
        Rg8Sint => 52,
        R16Snorm => 58,
        R16Sint => 59,
        R8Snorm => 63,
        R8Sint => 64,
        Bc4Snorm => 81,
        Bc5Snorm => 84,
        // Formats only buffer views use have no texture statistics.
        _ => 0,
    }
}

/// Called after realization or registry lookup. Shared placed views keep their named format.
fn flow_texture_info(t: &MetalTitle, named: FlowTexture) -> Option<FlowTexture> {
    let desc = t.texture_desc(named.key)?;
    Some(FlowTexture {
        format: t.format_of(named.key).map_or(named.format, flow_dxgi_format),
        width: desc.width,
        height: desc.height,
        depth: if desc.dim == victory_backend::resources::TexDim::D3 { desc.depth_or_layers } else { 1 },
        dim: desc.dim,
        ..flow_resource_texture(named.key).unwrap_or(named)
    })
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
            let Some(info) = flow_texture_info(t, named) else { continue };
            let (w, h, depth) = (info.width, info.height, info.depth);
            if info.format != 41 || flow_texels([w, h, depth]).is_none() {
                continue;
            }
            let mut raw = vec![0u8; w * h * depth * 4];
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * 4, w * h * 4);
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
            tracing::info!(after, key = format!("{key:#x}"), at = format!("{:#x}", info.address), w, h, depth = format!("depth {depth}"), min, max, zero = zero as f64 / n, one_or_more = one as f64 / n, ?grid, "flow: late texture");
            // The other levels (a depth pyramid's coarse levels are what large objects are tested
            // against): each level's range, and its texels where there are 32 or fewer.
            let levels = crate::resource::is_resource(key as This)
                .then(|| crate::resource::texture_info(key as This)).flatten()
                .map_or(1, |i| i.layout.mips.len().min(12));
            let mut ranges = Vec::new();
            for mip in 1..levels {
                let (mw, mh, md) = ((w >> mip).max(1), (h >> mip).max(1), (depth >> mip).max(1));
                let mut raw = vec![0u8; mw * mh * md * 4];
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, mip, 0, &mut raw, mw * 4, mw * mh * 4);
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

/// `VICTORY_TRACE_FLOW_DUMP=<hash>,<hash>`: for these shaders, the words (at most 96) of every
/// buffer of `limit` bytes or fewer they name, as title memory has them when the dispatch or
/// draw is recorded (constants the title's CPU wrote).
fn flow_buffer_words(hashes: &[String], views: &[String], limit: u64) {
    static DUMP: OnceLock<Vec<String>> = OnceLock::new();
    let dump = DUMP.get_or_init(|| {
        std::env::var("VICTORY_TRACE_FLOW_DUMP").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default()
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

/// `VICTORY_TRACE_FLOW` with `VICTORY_TRACE_FLOW_DRAWS=1`: every draw the capture records into
/// a set of targets with an HDR colour target (DXGI 10 or 26): its shaders, the call, whether
/// it was encoded, its targets and the views its root parameters name; the pipeline's depth,
/// stencil, cull and colour state the first time the capture meets it.
fn trace_flow_draw(t: &MetalTitle, l: &MetalList, state: &str, how: &str) {
    if !flow_capturing() || !env_set!("VICTORY_TRACE_FLOW_DRAWS") {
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
    // The constants of the first few draws of the shaders `VICTORY_TRACE_FLOW_DUMP` names.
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

/// `VICTORY_TRACE_FLOW_IMAGES=<dir>` (a folder that exists): slice 0 of each texture the late
/// statistics read, as a picture (`late_<address>_f<format>_<w>x<h>.ppm`), so the inputs of the
/// lighting and the outputs of the compute passes named can be looked at: an integer texture the
/// title samples as R9G9B9E5 (DXGI 42 as 67) and the HDR formats tone-mapped (`v / (1 + v)`,
/// gamma 2), 16- and 32-bit single channels by their low byte's neighbour and their float
/// value. Textures smaller than 16 texels a side are left out.
fn flow_image(address: usize, format: u32, [w, h, _]: [usize; 3], raw: &[u8], bpp: usize) {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| std::env::var("VICTORY_TRACE_FLOW_IMAGES").ok()) else { return };
    if w < 16 || h < 16 || raw.len() < w * h * bpp {
        return;
    }
    let tone = |v: f32| if v.is_finite() && v > 0.0 { ((v / (1.0 + v)).sqrt() * 255.0) as u8 } else { 0 };
    let texel = |p: &[u8]| -> [u8; 3] {
        let word = || u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        match (format, bpp) {
            (42 | 67, 4) => {
                let v = word();
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                [v & 0x1ff, (v >> 9) & 0x1ff, (v >> 18) & 0x1ff].map(|m| tone(m as f32 * scale))
            }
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
/// `VICTORY_TRACE_FLOW_TEXTURES=<hash>,...`), of every depth twin plane, and of the copies
/// `VICTORY_TRACE_FLOW_SNAP` made: [`texel_stats`], and the largest finite channel of the HDR
/// formats (DXGI 10, 26).
fn flow_late_draw_textures(after: u32) {
    let keys = FLOW_DRAW_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    with_title(|t| {
        let hdr_max = |format: u32, raw: &[u8], bpp: usize| {
            matches!(format, 10 | 26).then(|| raw.chunks_exact(bpp).flat_map(|p| decode_hdr(format, p)).filter(|v| v.is_finite()).fold(0f32, f32::max))
        };
        for named in keys {
            let key = named.key;
            let Some(tex) = t.texture_of(key).or_else(|| t.host.texture_at(key)) else { continue };
            let Some(info) = flow_texture_info(t, named) else { continue };
            let (w, h, depth) = (info.width, info.height, info.depth);
            let Some((bytes, block)) = crate::resource::element(info.format) else { continue };
            // Depth cannot be read back this way; block formats are source art.
            if block != 1 || matches!(info.format, 19 | 20 | 39 | 40 | 44..=47 | 53 | 55 | 118..=120) || flow_texels([w, h, depth]).is_none() {
                continue;
            }
            let bpp = bytes as usize;
            let mut raw = vec![0u8; w * h * depth * bpp];
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
            tracing::info!(after, key = format!("{key:#x}"), at = format!("{:#x}", info.address), format = info.format, w, h, depth = format!("depth {depth}"), stats = texel_stats(&raw, bpp), hdr_max = ?hdr_max(info.format, &raw, bpp), "flow: late draw texture");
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
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                tracing::info!(key = format!("{key:#x}"), at = format!("{:#x}", info.as_ref().map_or(0, |i| i.memory as usize)), format = info.as_ref().map_or(0, |i| i.format), plane, w, h, stats = texel_stats(&raw, bpp), "flow: late twin plane");
            }
            // Each twin's depth texture next to its twin's depth plane, both as they are now:
            // the texels that differ, what the depth texture holds there (with
            // `VICTORY_DEBUG_DEPTH_ALWAYS=<hash>+w` the depth those draws rasterised), and where.
            for (key, depth, plane, [w, h, bpp]) in t.host.twin_depths() {
                if bpp != 4 || w * h == 0 || w * h > 1 << 22 {
                    continue;
                }
                let (mut d, mut p) = (vec![0u8; w * h * 4], vec![0u8; w * h * 4]);
                if !t.host.backend.debug_read_depth(&depth, &mut d) {
                    continue;
                }
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &plane, 0, 0, &mut p, w * 4, w * h * 4);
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
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                tracing::info!(seq, what, format, w, h, depth = format!("depth {depth}"), stats = texel_stats(&raw, bpp), hdr_max = ?hdr_max(format, &raw, bpp), grid = ?(depth == 1).then(|| texel_grid(w, h, |i| raw[i * bpp..][..bpp].iter().any(|&b| b != 0))), "flow: target as the GPU had it");
            }
        }
    });
}

/// `VICTORY_TRACE_FLOW_SNAP=<hash>,...`: after the 1st, 30th, 60th, 90th and 120th captured
/// draw of a pipeline with one of these stage hashes (`VICTORY_TRACE_FLOW_SNAP_AT=<n>,<n>,...`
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
    let at = AT.get_or_init(|| snap_draws(std::env::var("VICTORY_TRACE_FLOW_SNAP_AT").ok().as_deref()));
    if !at.contains(&n) {
        return;
    }
    let Some(&key) = l.target_keys.first() else { return };
    let Some(info) = crate::resource::texture_info(key as This) else { return };
    let (Some(desc), Some(src)) = (info.desc(), t.texture_of(key)) else { return };
    let (w, h) = (desc.width, desc.height);
    if !flow_snap_copyable(desc.format, [w, h, 1]) { return };
    let Ok(copy) = t.host.texture(&victory_backend::resources::TextureDesc {
        mips: 1,
        depth_or_layers: 1,
        render_target: false,
        unordered_access: false,
        shader_resource: true,
        ..desc
    }) else {
        return;
    };
    l.list.copy_texture_region(&src, 0, 0, [0; 3], [w, h, 1], &copy, 0, 0, [0; 3]);
    let seq = FLOW_SEQ.load(Ordering::Relaxed);
    t.flow_snaps.push((seq, format!("draw {n} of {stages:?}"), copy, info.format, [w, h, 1]));
}

/// Whether a capture with `VICTORY_TRACE_FLOW_SNAP` is running: an `ExecuteIndirect` is then
/// recorded a record at a time, so a snapshot is beside the one record it names.
fn flow_snapping() -> bool {
    flow_capturing() && !flow_snap_hashes().is_empty()
}

fn flow_snap_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| std::env::var("VICTORY_TRACE_FLOW_SNAP").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default())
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

fn flow_snap_copyable(format: victory_backend::resources::Format, size: [usize; 3]) -> bool {
    !format.is_depth() && format.block().0 == 1 && flow_texels(size).is_some()
}

fn flow_snap_copy(t: &mut MetalTitle, l: &mut MetalList, src: &Rc<victory_metal::gfx::Texture>, info: FlowTexture, what: String) {
    let Some(format) = super::descriptors::format(info.format) else { return };
    let size = [info.width, info.height, info.depth];
    if !flow_snap_copyable(format, size) { return };
    let desc = victory_backend::resources::TextureDesc {
        dim: info.dim,
        depth_or_layers: info.depth,
        ..victory_backend::resources::TextureDesc::d2(format, info.width, info.height)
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
        let info = flow_texture_info(t, named)?;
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

/// The draws `VICTORY_TRACE_FLOW_SNAP` copies the target after: the numbers `list` names (from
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

/// At a present: starts and stops the capture.
fn flow_present() {
    use std::sync::atomic::AtomicU32;
    static OPTIONS: OnceLock<Option<(u64, u32)>> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LEFT: AtomicU32 = AtomicU32::new(u32::MAX);
    let Some((after, frames)) = *OPTIONS.get_or_init(|| {
        let v = std::env::var("VICTORY_TRACE_FLOW").ok()?;
        let mut parts = v.split(',');
        let after = parts.next()?.parse().ok()?;
        Some((after, parts.next().and_then(|f| f.parse().ok()).unwrap_or(2)))
    }) else {
        return;
    };
    if START.get_or_init(std::time::Instant::now).elapsed().as_secs() < after {
        return;
    }
    match LEFT.load(Ordering::Relaxed) {
        u32::MAX => {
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
        let Some(region) = victory_metal::mem::Region::new(len, None) else { return };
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

fn trace_flow_compute(t: &MetalTitle, l: &MetalList, entries: Option<&[(u8, usize)]>, state: &str, how: &str, record: Option<u64>) {
    if !flow_capturing() {
        return;
    }
    let hashes = stage_hashes(l.pipeline);
    let views = t.host.root_views(l.list.compute_args(), entries);
    flow_note_textures(&views);
    // `VICTORY_TRACE_FLOW_TEXTURES=<hash>,...`: every texture these shaders name is read back
    // with the draws' ("flow: late draw texture").
    static NOTE: OnceLock<Vec<String>> = OnceLock::new();
    let note = NOTE.get_or_init(|| std::env::var("VICTORY_TRACE_FLOW_TEXTURES").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default());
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

/// A dispatch dropped for want of a host compute pipeline; with `VICTORY_TRACE_TARGETS`, counted
/// by its shader, `how` (group counts, or indirect) and the textures its tables hold as
/// unordered-access views (what it may have written) for the frame line.
fn dropped_dispatch(t: &MetalTitle, l: &mut MetalList, how: &str, record: Option<u64>) {
    dropped("a dispatch without a host compute pipeline");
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
        trace_drop_pipe(format!("{:?} {how} uavs {uavs:?}", stage_hashes(l.pipeline)));
    }
}

/// The stages of title pipeline `pipeline` with their shader hashes (for traces).
fn stage_hashes(pipeline: usize) -> Vec<String> {
    crate::pipeline::native_stages(pipeline as This)
        .map(|(stages, _)| stages.iter().map(|(s, sh)| format!("{s} {}", sh.hash)).collect())
        .unwrap_or_default()
}

/// `VICTORY_SKIP_PIPELINES=<hash>[,<hash>...]` (debugging): whether title pipeline `pipeline`
/// has a shader of one of the listed 16-digit hashes, so that its draws and dispatches are
/// dropped (to see which work makes a fault in the picture). Read once; off when unset.
fn skipped_pipeline(pipeline: usize) -> bool {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        crate::pipeline::parse_skip_hashes(&std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default())
    });
    !hashes.is_empty()
        && crate::pipeline::native_stages(pipeline as This)
            .is_some_and(|(stages, _)| stages.iter().any(|(_, sh)| hashes.contains(&sh.hash)))
}

/// A dispatch of a pipeline `VICTORY_SKIP_PIPELINES` lists: counted as dropped and noted in the
/// pass trace. Returns whether it was skipped.
fn skipped_dispatch(t: &MetalTitle, l: &mut MetalList, how: &str) -> bool {
    if !skipped_pipeline(l.pipeline) {
        return false;
    }
    dropped("a dispatch skipped by VICTORY_SKIP_PIPELINES");
    if pass_on() {
        pass_note(t, l, &format!("dispatch {how}"), "skipped by VICTORY_SKIP_PIPELINES", true, 1);
    }
    true
}

/// `DispatchX` with thread counts (`crate::list::dispatch_x`). Without the translation for
/// them it is dropped: run as group counts, its lanes past the counts would write over memory
/// that is not theirs.
fn dispatch_threads_in(t: &mut MetalTitle, l: &mut MetalList, threads: [u32; 3]) {
    if skip_builder_dispatches(l.pipeline, 1) {
        flow_snap_compute_missed(l, "dropped (builder policy)");
        return;
    }
    match thread_pipe(t, l.pipeline) {
        _ if skipped_dispatch(t, l, &format!("threads {threads:?}")) => {}
        Pipe::Compute(pso) => {
            if pass_on() {
                pass_note(t, l, &format!("dispatch-threads{threads:?}"), "ran", true, 1);
            }
            trace_flow_compute(
                t,
                l,
                pso.binding.as_ref().map(|b| b.table_entries.as_slice()),
                "encoded",
                &format!("threads {threads:?}"),
                None,
            );
            l.list.set_compute_pipeline(&pso);
            if let Err(e) = flow_snap_compute(
                t,
                l,
                pso.binding.as_ref().map(|b| b.table_entries.as_slice()),
                !threads.contains(&0),
                |l| l.list.dispatch_threads(threads),
            ) {
                tracing::warn!(error = %e, "dispatch of thread counts");
            }
        }
        p => {
            dropped("a dispatch of thread counts without a host compute pipeline");
            if pass_on() {
                pass_note(
                    t,
                    l,
                    &format!("dispatch-threads{threads:?}"),
                    "a dispatch of thread counts without a host compute pipeline",
                    true,
                    1,
                );
            }
            flow_snap_compute_missed(l, if matches!(p, Pipe::Refused) { "refused" } else { "dropped" });
        }
    }
}

pub(crate) fn dispatch_threads(this: This, threads: [u32; 3]) {
    if this.is_null() {
        return;
    }
    if list_batch_queue(PendingListOp::DispatchThreads {
        list: this as usize,
        threads,
    }) {
        return;
    }
    with_list(this, |t, l| dispatch_threads_in(t, l, threads));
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
        l.list.set_viewport(first.map(|v| victory_backend::resources::Viewport {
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
        for i in 0..count as usize {
            let slot = start as usize + i;
            let (address, size, stride) = match views.get(i) {
                Some(v) if v.address != 0 && v.size != 0 => (v.address, v.size, v.stride),
                _ => (0, 0, 0),
            };
            l.list.set_vertex_buffer_sized(slot, address, size);
            if l.strides.len() <= slot {
                l.strides.resize(slot + 1, 0);
            }
            l.strides[slot] = stride;
        }
    });
}

/// The host pipeline of a guessed pipeline for the targets and vertex buffers the list has bound.
fn guess(t: &mut MetalTitle, l: &MetalList, g: &Guessed<Metal>, rect: bool) -> Pipe<Metal> {
    let key = format!("{:?}{rect}", l.strides);
    if let Some(p) = g.made.borrow().get(&key) {
        return p.clone();
    }
    // As in `pipe`: with no-inline (default) or past the frame's budget, a translation not made
    // yet goes to a worker and the draw is dropped this time.
    let spent = no_inline_compiles() || frame_left().is_zero();
    if spent && rect && !g.vs_source.rect_ready() {
        let s = g.vs_source.clone();
        put_off(format!("{} rect", s.hash), move || drop(s.native_rect()));
        return Pipe::Refused;
    }
    let rect_vs = if rect {
        match g.vs_source.native_rect() {
            Ok(h) => Some(h.clone()),
            Err(e) => {
                t.refused_translation(&g.name, format!("rectangle list: {e}"));
                return Pipe::Refused;
            }
        }
    } else {
        None
    };
    // Parameters the pixel shader reads and the vertex shader does not write: written (undefined)
    // too, as the converter refuses a pipeline whose fragment inputs the vertex stage lacks.
    let base_vs = rect_vs.as_deref().unwrap_or(&g.vs);
    let extra = g.ps.as_ref().map_or(0, |ps| {
        super::state::texcoords(&ps.dxil, victory_shader::FourCC::ISG1)
            & !super::state::texcoords(&base_vs.dxil, victory_shader::FourCC::OSG1)
    });
    // Halves the pixel shader reads and the vertex shader's guess left out for room: exported
    // instead of the halves and parameters the pixel shader does not read.
    let reads = g.ps.as_ref().and_then(|ps| {
        let halves = super::state::halves(&ps.dxil, victory_shader::FourCC::ISG1);
        (halves & !super::state::halves(&base_vs.dxil, victory_shader::FourCC::OSG1) != 0)
            .then(|| (super::state::texcoords(&ps.dxil, victory_shader::FourCC::ISG1), halves))
    });
    let widened = if extra != 0 || reads.is_some() {
        let mut copy = [0u8; 32];
        for &(orig, new) in g.ps.as_ref().map_or(&[][..], |ps| &ps.splits[..]) {
            if orig < 32 && new < 32 {
                copy[new as usize] = orig as u8 + 1;
            }
        }
        if spent && !g.vs_source.extra_cached(rect, extra, copy, reads) {
            let s = g.vs_source.clone();
            put_off(format!("{} {rect} {extra} {copy:?} {reads:?}", s.hash), move || drop(s.translate_extra(rect, extra, copy, reads)));
            return Pipe::Refused;
        }
        match g.vs_source.translate_extra(rect, extra, copy, reads) {
            Ok(h) => Some(h),
            Err(e) => {
                t.refused_translation(&g.name, format!("extra outputs: {e}"));
                return Pipe::Refused;
            }
        }
    } else {
        None
    };
    let vs = widened.as_deref().unwrap_or(base_vs);
    let reads = super::state::vertex_inputs(&vs.dxil).unwrap_or_default();
    let state = g.state.for_draw(l.targets.color.clone(), l.targets.depth, l.strides.clone(), &reads, rect);
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let made = t.render_pipe(vs, g.ps.as_deref(), &state, &g.name);
    // Put off, it is asked for again at every draw until Metal has made it: logged once made.
    if t.shaders.put_off == put_off {
        tracing::info!(name = %g.name, ?reads, targets = ?l.targets, strides = ?l.strides, "guessed pipeline");
        if tracing_targets() {
            tracing::info!(name = %g.name, ?state, depth_test = ?state.depth_test(), stencil = ?state.stencil(), cull = ?state.cull(), color = ?state.color_state(), "guessed pipeline state");
        }
        g.made.borrow_mut().insert(key, made.clone());
    }
    made
}

/// Sets pipeline, topology and bindings. Returns whether the draw uses guessed rectangle strips.
/// `mesh`: the call is a mesh dispatch, which only a mesh pipeline runs (and a draw only a vertex
/// pipeline).
fn graphics(t: &mut MetalTitle, l: &mut MetalList, mesh: bool) -> Option<bool> {
    if !pass_on() {
        return graphics_inner(t, l, mesh);
    }
    LAST_WHY.with(|w| w.set(""));
    let r = graphics_inner(t, l, mesh);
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

fn graphics_inner(t: &mut MetalTitle, l: &mut MetalList, mesh: bool) -> Option<bool> {
    if skipped_pipeline(l.pipeline) {
        dropped("a draw skipped by VICTORY_SKIP_PIPELINES");
        trace_drop(l);
        return None;
    }
    if !l.targets_ready {
        dropped("a draw of a pass whose render targets the host cannot make");
        trace_drop(l);
        return None;
    }
    // Guessed pipelines keep their attribute-based strips. Described pipelines replay the
    // vertex program and complete its outputs; the backend expands their draw arguments.
    let rect = l.topology == 17;
    let targets = l.targets.clone();
    let (made, strip) = match pipe(t, l.pipeline, &targets, rect) {
        Pipe::Guess(g) => (guess(t, l, &g, rect), rect),
        Pipe::Skipped => {
            warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            trace_reason("a mesh pipeline");
            trace_drop(l);
            return None;
        }
        // A described pipeline's rectangles with stage-in attributes are strips too.
        p => {
            let strip = rect && matches!(&p, Pipe::Render(_, Some(b)) if b.rect_strip);
            (p, strip)
        }
    };
    let Pipe::Render(pso, binding) = made else {
        dropped("a draw without a host render pipeline (refused or not translated)");
        trace_drop(l);
        if tracing_targets() {
            trace_drop_pipe(format!("{:?} into {:?}", stage_hashes(l.pipeline), l.targets));
        }
        return None;
    };
    if pso.mesh_threads().is_some() != mesh {
        dropped(if mesh { "a mesh dispatch of a vertex pipeline" } else { "a draw of a mesh pipeline" });
        trace_drop(l);
        return None;
    }
    let topology = if strip {
        Some(victory_backend::resources::Topology::TriangleStrip)
    } else if rect && !mesh {
        Some(victory_backend::resources::Topology::Rectangles)
    } else if mesh {
        // A mesh shader declares its own topology and ignores the list's.
        Some(victory_backend::resources::Topology::Triangles)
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
    let heap_reads = binding.as_ref().is_some_and(|b| b.heap || b.ps.as_ref().is_some_and(|p| p.heap));
    l.list.set_graphics_pipeline(&pso, topology);
    l.list.set_graphics_binding(binding);
    if heap_reads && super::textures::switch::on(super::textures::switch::BAKE_SOURCES) {
        heap_draw_sources(t, l);
    }
    Some(strip)
}

/// `VICTORY_BAKE_SOURCES=1`: a draw whose shaders take views from the resource heap at indices
/// they compute (a decoration bake picks its sources by indices in its constants): the textures
/// its root constants and constant buffers name by index are on the host and shown before the
/// draw is recorded (`textures/bake.rs`).
fn heap_draw_sources(t: &mut MetalTitle, l: &MetalList) {
    let Some(heap) = l.list.resource_heap().cloned() else { return };
    let since = std::time::Instant::now();
    let (root, binding) = l.list.graphics_args();
    // Through the kernel: a pool's pages need not all be mapped readable.
    let indices = super::textures::bake::candidates(root, heap.count, |at, out| super::safe_read(at as *const u8, out));
    let name = binding.map_or_else(|| Rc::from(""), |b| b.name.clone());
    t.heap_draw_sources(&heap, &indices, &name);
    super::textures::bake::BAKE_NS.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn draw_in(
    t: &mut MetalTitle,
    l: &mut MetalList,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    let made = graphics(t, l, false);
    trace_flow_draw(
        t,
        l,
        if made.is_some() { "encoded" } else { "dropped" },
        &format!("draw vertices {vertices} instances {instances} first {first} first_instance {first_instance}"),
    );
    if let Some(rect) = made {
        if rect && env_set!("VICTORY_TRACE_RECTS") {
            static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap();
            if seen.iter().filter(|&&p| p == l.pipeline as usize).count() < 3 {
                seen.push(l.pipeline as usize);
                let stride = l.strides.first().copied().unwrap_or(0) as usize;
                let mut head = vec![0u8; (stride * 3).clamp(12, 192)];
                let at = l
                    .list
                    .vertex_buffer_address(0)
                    .map(|a| a + (first as u64) * stride as u64);
                let ok = at.is_some_and(|a| super::safe_read(a as *const u8, &mut head));
                let floats: Vec<f32> = head
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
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
                l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
            }
            Err(e) => tracing::warn!(error = %e, "draw"),
        }
    }
}

pub(crate) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    if !FLUSHING_LIST.get() {
        RECORDED.fetch_add(1, Ordering::Relaxed);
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
    if env_set!("VICTORY_DEBUG_ONLY_INDEXED") {
        return;
    }
    if this.is_null() {
        return;
    }
    if list_batch_queue(PendingListOp::Draw {
        list: this as usize,
        vertices,
        instances,
        first,
        first_instance,
    }) {
        return;
    }
    with_list(this, |t, l| draw_in(t, l, vertices, instances, first, first_instance));
}

/// A direct mesh dispatch (`DispatchMesh`, or `DispatchMeshX` without an argument address): the
/// bound mesh pipeline runs `[x, y, z]` groups, as an indirect one runs its record's (#353). With
/// no mesh pipeline it is dropped for the reason `graphics` gives, and counted in the frame line's
/// `mesh=` as before.

fn draw_indexed_in(
    t: &mut MetalTitle,
    l: &mut MetalList,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    let made = graphics(t, l, false);
    trace_flow_draw(
        t,
        l,
        if made.is_some() { "encoded" } else { "dropped" },
        &format!("indexed indices {indices} instances {instances} first {first} base {base}"),
    );
    if let Some(rect) = made {
        if rect || l.topology == 17 {
            dropped("an indexed rectangle-list draw");
            if pass_on() {
                pass_note_op(l, "DROPPED-indexed-rect-list", None, None);
            }
            trace_drop(l);
            return;
        }
        match l
            .list
            .draw_indexed_instanced(indices, instances, first, base, first_instance)
        {
            Ok(()) => {
                ENCODED.fetch_add(1, Ordering::Relaxed);
                trace_present_draw(t, l);
                l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
            }
            Err(e) => tracing::warn!(error = %e, "indexed draw"),
        }
    }
}

pub(crate) fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    if !FLUSHING_LIST.get() {
        RECORDED.fetch_add(1, Ordering::Relaxed);
    }
    if this.is_null() {
        return;
    }
    if list_batch_queue(PendingListOp::DrawIndexed {
        list: this as usize,
        indices,
        instances,
        first,
        base,
        first_instance,
    }) {
        return;
    }
    with_list(this, |t, l| {
        draw_indexed_in(t, l, indices, instances, first, base, first_instance)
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
            if list_batch_queue(PendingListOp::ExecuteIndirect {
                list: this as usize,
                command,
                stride,
                max,
                records,
                count,
            }) {
                return true;
            }
            with_list(this, |t, l| {
                let start = std::time::Instant::now();
                if skip_builder_dispatches(l.pipeline, max) {
                    if max > 0 {
                        flow_snap_compute_missed(l, "dropped (builder policy)");
                    }
                    return;
                }
                if skipped_dispatch(t, l, "indirect") {
                    return;
                }
                match pipe(t, l.pipeline, &TargetFormats::default(), false) {
                    Pipe::Compute(pso) => {
                        let found = std::time::Instant::now();
                        let _timed = Defer(|| note_indirect(max, start, found));
                        trace_record_dispatch(t, l, "ran");
                        if pass_on() {
                            pass_note(t, l, "indirect dispatch", "ran", true, max);
                        }
                        trace_flow_compute(t, l, pso.binding.as_ref().map(|b| b.table_entries.as_slice()), "encoded", "indirect", Some(records));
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
                    }
                    p => {
                        // A zero maximum records no dispatch, so it cannot consume the hash's snapshot.
                        if max > 0 {
                            flow_snap_compute_missed(l, if matches!(p, Pipe::Refused) { "refused" } else { "dropped" });
                        }
                        dropped_dispatch(t, l, "indirect", Some(records));
                    }
                }
            });
            true
        }
        Command::Draw | Command::DrawIndexed => {
            if !FLUSHING_LIST.get() {
                RECORDED.fetch_add(u64::from(max), Ordering::Relaxed);
            }
            if list_batch_queue(PendingListOp::ExecuteIndirect {
                list: this as usize,
                command,
                stride,
                max,
                records,
                count,
            }) {
                return true;
            }
            let mut start = std::time::Instant::now();
            with_list(this, |t, l| match (start = std::time::Instant::now(), graphics(t, l, false)).1 {
                // shortcut: an indexed rectangle list is not drawn, as directly.
                Some(rect) if (rect || l.topology == 17) && command == Command::DrawIndexed => {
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
                    trace_flow_draw(t, l, "encoded", &format!("indirect max {max} records {records:#x} now {:?}", flow_words(records)));
                    let indexed = command == Command::DrawIndexed;
                    // The snapshots are after one record's draw: each is then its own command.
                    if flow_snapping() {
                        for i in 0..max {
                            let r = match count {
                                // As a direct one: four-vertex instances, the record rewritten on the GPU.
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
            })
            .unwrap_or(true)
        }
    }
}

pub(crate) fn root_constants(this: This, compute: bool, slot: u32, offset: u32, words: &[u32]) {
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
    // Bound heaps already hold the Rc: resolve the index without TITLE.
    // Otherwise store the handle only; heap_of runs under TITLE on the next with_list.
    with_plain_list(this, |l| {
        let try_heap = |heap: &Rc<super::list::NativeHeap<Metal>>, step: u64| {
            let end = heap.start.saturating_add(heap.count as u64 * step);
            (heap.start..end).contains(&handle).then(|| ((handle - heap.start) / step) as usize)
        };
        if let Some(heap) = l.list.resource_heap().cloned()
            && let Some(index) = try_heap(&heap, 32)
        {
            if compute {
                l.list.set_compute_root_table(slot as usize, &heap, index);
            } else {
                l.list.set_graphics_root_table(slot as usize, &heap, index);
            }
            return;
        }
        if let Some(heap) = l.list.sampler_heap().cloned()
            && let Some(index) = try_heap(&heap, 16)
        {
            if compute {
                l.list.set_compute_root_table(slot as usize, &heap, index);
            } else {
                l.list.set_graphics_root_table(slot as usize, &heap, index);
            }
            return;
        }
        l.list.set_root_pending_table(compute, slot as usize, handle);
    });
}

fn set_heaps_in(t: &mut MetalTitle, l: &mut MetalList, heaps: &[This]) {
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
}

/// `SetDescriptorHeaps`: the title's heap objects.
pub(crate) fn set_heaps(this: This, heaps: &[This]) {
    if this.is_null() {
        return;
    }
    if list_batch_queue(PendingListOp::SetHeaps {
        list: this as usize,
        heaps: heaps.iter().map(|&h| h as usize).collect(),
    }) {
        return;
    }
    with_list(this, |t, l| set_heaps_in(t, l, heaps));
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
    let slices = if info.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        info.layout.slices.max(1) as usize
    };
    let sub = subresource as usize;
    (sub < mips * slices).then(|| (sub % mips, sub / mips))
}

/// The host texture's level for title level `mip`: `None` for a top level the host texture was
/// made without (`VICTORY_TEXTURE_DROP_TOP_MIP`). Host level `mip - dropped` has the title level's
/// size. Shortcut: a copy to or from a dropped level is skipped, not scaled; the switch is off by
/// default.
/// `VICTORY_TRACE_TARGETS`: a copy of plain texels into compressed blocks or back (a GPU encoder's
/// output into its texture), the first 256: both textures, the title and host levels (`None`: a
/// level the host texture was made without, the copy skipped), and the placed views at the
/// destination's memory, which show what the destination's host texture holds only if they share
/// it ([`super::textures`], `VICTORY_PLACED_SHARE`).
fn trace_encoder_copy(
    t: &MetalTitle,
    (src, si, sf): (usize, &super::textures::TextureInfo, victory_backend::resources::Format),
    (dst, di, df): (usize, &super::textures::TextureInfo, victory_backend::resources::Format),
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
    if fmt == victory_backend::resources::Format::D32FloatS8 {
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

/// Texture copies recorded so far, and since the last present (the `VICTORY_TRACE_TARGETS` frame
/// line).
static COPIES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A texture copy was recorded: counted, logged once per kind with `VICTORY_TRACE_TARGETS`, and its
/// destination texture (if any) is the GPU's from now on ([`Title::gpu_written`]).
fn copied(t: &mut MetalTitle, what: &str, src: This, dst: Option<This>) {
    COPIES[0].fetch_add(1, Ordering::Relaxed);
    COPIES[1].fetch_add(1, Ordering::Relaxed);
    if let Some(d) = dst {
        t.gpu_written(d as usize);
        trace_bump(d as usize, 0);
    }
    if tracing_targets() {
        static KINDS: Mutex<Vec<(String, Option<victory_backend::resources::Format>, Option<victory_backend::resources::Format>)>> = Mutex::new(Vec::new());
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
fn copy_formats(src: victory_backend::resources::Format, dst: victory_backend::resources::Format) -> bool {
    use victory_backend::resources::Format;
    let bytes = |f: Format| if f == Format::D32FloatS8 { 4 } else { f.block().1 };
    let special = |f: Format| f.block().0 > 1 || f.is_depth();
    victory_metal::gfx::direct_copy(src, dst) || ((special(src) || special(dst)) && bytes(src) == bytes(dst))
}

/// `size` source texels in the destination's texels: a plain texel is a whole compressed block
/// (cut at the destination's edge, from `at`), and a block one texel.
fn dest_size(src: victory_backend::resources::Format, dst: victory_backend::resources::Format, size: [usize; 3], at: [usize; 3], dims: [usize; 3]) -> [usize; 3] {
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
    let src_slices = if src_info.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        src_info.layout.slices.max(1) as usize
    };
    let dst_slices = if dst_info.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        dst_info.layout.slices.max(1) as usize
    };
    let slices = src_slices.min(dst_slices);
    with_list(this, |t, l| {
        if t.texture_of(src as usize).is_none() || t.texture_of(dst as usize).is_none() {
            return false;
        }
        let (Some(sf), Some(df)) = (t.format_of(src as usize), t.format_of(dst as usize)) else {
            return false;
        };
        if !copy_formats(sf, df) {
            return false;
        }
        #[cfg(target_os = "macos")]
        if !t.prepare_texture_copy_destination(dst as usize) {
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
            with_list(this, |t, l| {
                if t.texture_of(src.resource as usize).is_none() || t.texture_of(dst.resource as usize).is_none() {
                    return false;
                }
                let levels = (t.copy_level(src.resource as usize, src_mip), t.copy_level(dst.resource as usize, dst_mip));
                if tracing_targets() && sf.block().0 != df.block().0 {
                    trace_encoder_copy(t, (src.resource as usize, &src_info, sf), (dst.resource as usize, &dst_info, df), title_mips, levels);
                }
                let (Some(src_mip), Some(dst_mip)) = levels else {
                    return true;
                };
                #[cfg(target_os = "macos")]
                if !t.prepare_texture_copy_destination(dst.resource as usize) {
                    return false;
                }
                let (Some(src_tex), Some(dst_tex)) =
                    (t.texture_of(src.resource as usize), t.texture_of(dst.resource as usize))
                else {
                    return false;
                };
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
            with_list(this, |t, l| {
                if t.texture_of(dst.resource as usize).is_none() {
                    return false;
                }
                let Some(dst_mip) = t.copy_level(dst.resource as usize, dst_mip) else {
                    return true;
                };
                #[cfg(target_os = "macos")]
                if !t.prepare_texture_copy_destination(dst.resource as usize) {
                    return false;
                }
                let Some(dst_tex) = t.texture_of(dst.resource as usize) else {
                    return false;
                };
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
            with_list(this, |t, l| {
                if t.texture_of(src.resource as usize).is_none() {
                    return false;
                }
                let Some(src_mip) = t.copy_level(src.resource as usize, src_mip) else {
                    return true;
                };
                let Some(src_tex) = t.texture_of(src.resource as usize) else {
                    return false;
                };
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
    if env_set!("VICTORY_TRACE_WRITES") {
        let inside = pools().resolve(address, bytes as u64).is_some();
        tracing::warn!("list write {value:#x} ({bytes} bytes) at {address:#x}, in a pool: {inside}, list {this:p}");
    }
    with_plain_list(this, |l| l.list.write_value(address, value, bytes)).is_some()
}

/// A wait for a memory value, recorded at the current position of the list.
pub(crate) fn wait_value(this: This, w: Wait) {
    if env_set!("VICTORY_TRACE_WRITES") {
        tracing::warn!("list wait at {:#x} cmp {} ref {:#x}, list {this:p}", w.address, w.comparison, w.reference);
    }
    with_list(this, |_, l| l.wait(w));
}

/// `Reset`: forgets what was recorded (the host objects it named go with it, under the lock).
pub(crate) fn reset_list(this: This) {
    forget_list(this);
    flush_pending_list_ops();
    with_list(this, |_, l| l.reset());
}

/// Drops a list object, whose `Rc`s must be dropped under the lock.
pub(crate) fn locked<R>(f: impl FnOnce() -> R) -> R {
    end_held_run();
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

/// Whether the host Metal device supports `MTLFXTemporalScaler`.
pub fn metalfx_available() -> bool {
    with_title(|t| victory_metal::metalfx::supported(t.host.backend.device())).unwrap_or(false)
}

pub fn metalfx_destroy(id: usize) {
    victory_metal::metalfx::destroy(id);
}

/// Record a MetalFX upscale into the title list; creates/refreshes the scaler from texture formats.
#[allow(clippy::too_many_arguments)]
pub fn metalfx_dispatch(
    list: This,
    scaler: usize,
    color: This,
    depth: This,
    motion: This,
    output: This,
    exposure: Option<This>,
    reactive: Option<This>,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render: [u32; 2],
    output_size: [u32; 2],
    reset: bool,
    pre_exposure: f32,
    depth_reversed: bool,
    auto_exposure: bool,
) -> Result<(), String> {
    with_list(list, |t, l| {
        let color_tex = t.texture_of(color as usize).ok_or("MetalFX: no colour texture")?;
        let depth_tex = t.texture_of(depth as usize).ok_or("MetalFX: no depth texture")?;
        let motion_tex = t.texture_of(motion as usize).ok_or("MetalFX: no motion texture")?;
        let output_tex = t.texture_of(output as usize).ok_or("MetalFX: no output texture")?;
        let exposure_tex = exposure.and_then(|r| t.texture_of(r as usize));
        let reactive_tex = reactive.and_then(|r| t.texture_of(r as usize));
        if render[0] == 0 || output_size[0] == 0 {
            return Err("MetalFX: render/output sizes missing".into());
        }
        victory_metal::metalfx::ensure(
            scaler,
            t.host.backend.device(),
            color_tex.mtl_format(),
            depth_tex.mtl_format(),
            motion_tex.mtl_format(),
            output_tex.mtl_format(),
            render,
            output_size,
            auto_exposure,
            reactive_tex.is_some(),
        )?;
        l.list.upscale(
            scaler,
            color_tex,
            depth_tex,
            motion_tex,
            output_tex,
            exposure_tex,
            reactive_tex,
            jitter,
            motion_scale,
            render,
            reset,
            pre_exposure,
            depth_reversed,
            auto_exposure,
        );
        Ok(())
    })
    .unwrap_or_else(|| Err("MetalFX: no title list".into()))
}

/// Runs its closure when dropped (the end of a scope).
struct Defer<F: FnMut()>(F);

impl<F: FnMut()> Drop for Defer<F> {
    fn drop(&mut self) {
        (self.0)()
    }
}

#[cfg(test)]
mod lock_batch_tests {
    use super::*;

    /// Serialize: TITLE_TAKES is process-global and the timer shares it.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn recorded_handles(n: usize) -> (Vec<u32>, Vec<u64>) {
        let mut words = vec![0u32; n * 8];
        let start = words.as_mut_ptr() as u64;
        let handles: Vec<u64> = (0..n).map(|i| start + (i * 32) as u64).collect();
        with_lock_batch(true, || {
            for &h in &handles {
                crate::descriptor::record(h, crate::descriptor::View::Constant(0x7000_0000, 256));
            }
            end_held_run();
        });
        (words, handles)
    }

    fn one_run(takes: u64) {
        // Timer refresh may add one take during the window.
        assert!(takes >= 1 && takes <= 2, "expected one TITLE run take, got {takes}");
    }

    #[test]
    fn held_mirror_run_takes_one_title_lock_for_many_handles() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let (_keep, handles) = recorded_handles(64);
        let unbatched = with_lock_batch(false, || {
            let before = title_lock_takes();
            for &h in &handles {
                mirror(h, true);
            }
            title_lock_takes() - before
        });
        let batched = with_lock_batch(true, || {
            let before = title_lock_takes();
            with_held_run(RunKind::Mirror, Metric::HoldMirror, || {
                for &h in &handles {
                    mirror(h, true);
                }
            });
            title_lock_takes() - before
        });
        assert!(unbatched >= 64, "unbatched={unbatched}");
        one_run(batched);
        assert!(batched < unbatched);
    }

    #[test]
    fn pending_mirrors_flush_one_title_take_per_batch() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let (_keep, handles) = recorded_handles(PENDING_MIRROR_FLUSH);
        with_lock_batch(true, || {
            end_held_run();
            flush_pending_mirrors();
            let before = title_lock_takes();
            for &h in &handles {
                mirror(h, true);
            }
            // Exact flush size triggers one take inside mirror(); no cross-COM TITLE park.
            one_run(title_lock_takes() - before);
        });
    }

    #[test]
    fn mirror_local_queues_without_process_mutex() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else {
            return;
        };
        let _ = with_title(|_| ());
        let (_keep, handles) = recorded_handles(PENDING_MIRROR_FLUSH);
        super::super::mirror_local::with_mode(super::super::mirror_local::Mode::On, || {
            super::super::mirror_local::reset_for_test();
            with_lock_batch(true, || {
                end_held_run();
                flush_pending_mirrors();
                let before = title_lock_takes();
                for &h in &handles[..PENDING_MIRROR_FLUSH - 1] {
                    mirror(h, true);
                }
                assert_eq!(title_lock_takes(), before, "below flush: no TITLE");
                assert!(
                    PENDING_MIRRORS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty(),
                    "process PENDING_MIRRORS must stay empty under VICTORY_MIRROR_LOCAL=1"
                );
                assert_eq!(
                    super::super::mirror_local::local_len(),
                    PENDING_MIRROR_FLUSH - 1
                );
                mirror(handles[PENDING_MIRROR_FLUSH - 1], true);
                one_run(title_lock_takes() - before);
                assert_eq!(super::super::mirror_local::local_len(), 0);
                assert!(super::super::mirror_local::publishes() >= 1);
            });
        });
    }

    #[test]
    fn root_table_stores_pending_without_title_lock() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let list = crate::list::test_list(true, std::ptr::null());
        let before = title_lock_takes();
        for i in 0..32u32 {
            root_table(list, false, 0, 0xB000_0000 + u64::from(i) * 32);
        }
        assert_eq!(title_lock_takes(), before, "root_table must not take TITLE");
        let pending = crate::list::native(list)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .list
            .has_pending_tables();
        assert!(pending, "pending root tables expected");
    }

    #[test]
    fn timer_backoff_doubles_until_eight_ms() {
        assert_eq!(super::timer_backoff_ms(1), 2);
        assert_eq!(super::timer_backoff_ms(2), 4);
        assert_eq!(super::timer_backoff_ms(4), 8);
        assert_eq!(super::timer_backoff_ms(8), 8);
        assert_eq!(super::timer_backoff_ms(0), 1);
    }

    #[test]
    fn draw_resolves_pending_root_tables_under_one_title_take() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let list = crate::list::test_list(true, std::ptr::null());
        // A real heap so heap_of can resolve (placement mirrors still need TITLE once).
        let words = vec![0u32; 8];
        let handle = words.as_ptr() as u64;
        crate::descriptor::record(handle, crate::descriptor::View::Constant(0x7000_0000, 256));
        root_table(list, false, 0, handle);
        let before = title_lock_takes();
        // with_list resolves pending then runs: one TITLE take, pending cleared.
        let cleared = with_list(list, |_, l| !l.list.has_pending_tables());
        assert_eq!(cleared, Some(true));
        one_run(title_lock_takes() - before);
    }


    #[test]
    fn singular_ops_do_not_park_title_across_calls() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let list = crate::list::test_list(true, std::ptr::null());
        // LOCK_BATCH off: one TITLE take per COM call; never park across returns.
        with_lock_batch(false, || {
            let before = title_lock_takes();
            for _ in 0..8u32 {
                dispatch(list, 1, 1, 1);
            }
            let takes = title_lock_takes() - before;
            assert!(takes >= 8, "takes={takes}");
            assert!(
                HELD_RUN.with(|c| c.borrow().is_none()),
                "TITLE must not stay parked across COM returns"
            );
        });
    }

    #[test]
    fn pending_list_ops_flush_one_title_take_per_batch() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else {
            return;
        };
        let _ = with_title(|_| ());
        let list = crate::list::test_list(true, std::ptr::null());
        with_lock_batch(true, || {
            end_held_run();
            flush_pending_list_ops();
            let before = title_lock_takes();
            for _ in 0..PENDING_LIST_FLUSH {
                dispatch(list, 1, 1, 1);
            }
            one_run(title_lock_takes() - before);
        });
    }

    #[test]
    fn pending_local_queues_on_the_list_not_the_process_mutex() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else {
            return;
        };
        let _ = with_title(|_| ());
        let a = crate::list::test_list(true, std::ptr::null());
        let b = crate::list::test_list(true, std::ptr::null());
        super::super::pending_local::reset_counters();
        super::super::pending_local::with_mode(super::super::pending_local::Mode::On, || {
            with_lock_batch(true, || {
                end_held_run();
                flush_pending_for_list(a);
                flush_pending_for_list(b);
                let before = title_lock_takes();
                for _ in 0..(PENDING_LIST_FLUSH - 1) {
                    dispatch(a, 1, 1, 1);
                    dispatch(b, 1, 1, 1);
                }
                assert_eq!(title_lock_takes(), before, "below flush: no TITLE");
                assert!(
                    PENDING_LIST
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty(),
                    "process PENDING_LIST must stay empty under VICTORY_PENDING_LOCAL=1"
                );
                let na = crate::list::native(a)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pending_local
                    .len();
                let nb = crate::list::native(b)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pending_local
                    .len();
                assert_eq!(na, PENDING_LIST_FLUSH - 1);
                assert_eq!(nb, PENDING_LIST_FLUSH - 1);
                dispatch(a, 1, 1, 1);
                one_run(title_lock_takes() - before);
                assert_eq!(
                    crate::list::native(a)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pending_local
                        .len(),
                    0
                );
                assert_eq!(
                    crate::list::native(b)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pending_local
                        .len(),
                    PENDING_LIST_FLUSH - 1
                );
                finish_list(b);
                assert_eq!(
                    crate::list::native(b)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pending_local
                        .len(),
                    0
                );
                assert!(super::super::pending_local::local_flushes() >= 2);
            });
        });
    }

    #[test]
    fn finish_list_ends_an_open_list_run() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let list = crate::list::test_list(true, std::ptr::null());
        with_lock_batch(true, || {
            let before = title_lock_takes();
            with_held_run(RunKind::List(list as usize), Metric::HoldList, || {
                for _ in 0..8u32 {
                    dispatch(list, 1, 1, 1);
                }
                finish_list(list);
                dispatch(list, 1, 1, 1);
            });
            // finish_list ends the run; the dispatch after it takes again,
            // plus the outer with_held_run take → at least 2.
            assert!(title_lock_takes() - before >= 2);
        });
    }

    #[test]
    fn block_title_pump_skips_encoding() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        crate::native::BLOCK_TITLE_PUMP.store(true, Ordering::Release);
        with_title(|t| t.pump());
        crate::native::BLOCK_TITLE_PUMP.store(false, Ordering::Release);
    }

    /// `BLOCK_TITLE_PUMP` skips pump only — TITLE stays usable (prep cannot offlock; `reports/pipeline.md`).
    #[test]
    fn block_title_pump_still_allows_title_takes() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        crate::native::BLOCK_TITLE_PUMP.store(true, Ordering::Release);
        let took = with_title(|t| t.holds());
        crate::native::BLOCK_TITLE_PUMP.store(false, Ordering::Release);
        assert!(took.is_some(), "TITLE remains usable while pump is blocked");
    }


    /// Present shares submit's order lock: a thread holding it blocks PresentX from queueing.
    #[test]
    fn present_waits_behind_submit_order() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let (ready, started) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let _order = super::SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
            ready.send(()).ok();
            wait.recv().ok();
        });
        started.recv().expect("holder took SUBMIT_ORDER");
        let before = std::time::Instant::now();
        let probe = std::thread::spawn(move || {
            let _order = super::SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
            before.elapsed()
        });
        std::thread::sleep(std::time::Duration::from_millis(30));
        go.send(()).ok();
        let waited = probe.join().expect("probe");
        holder.join().ok();
        assert!(
            waited >= std::time::Duration::from_millis(20),
            "present/submit order lock did not block: waited {waited:?}"
        );
    }

    #[test]
    fn mirror_ranges_plans_outside_title_still_one_take() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        // total > PENDING_MIRROR_FLUSH → one-shot plan/apply (not the small-copy queue).
        let (_keep, handles) = recorded_handles(PENDING_MIRROR_FLUSH + 1);
        let ranges: Vec<(u64, u32, u64)> = handles.iter().map(|&h| (h, 1, 32)).collect();
        with_lock_batch(true, || {
            flush_pending_mirrors();
            let before = title_lock_takes();
            mirror_ranges(&ranges);
            one_run(title_lock_takes() - before);
        });
    }

    #[test]
    fn pending_resources_flush_one_title_take_per_batch() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        with_lock_batch(true, || {
            end_held_run();
            flush_pending_resources();
            let before = title_lock_takes();
            for i in 0..PENDING_RESOURCE_FLUSH {
                buffer_created(std::ptr::null_mut(), 0xA000_0000 + (i as u64) * 256, 256, false);
            }
            // Exact flush size triggers one take inside queue; no cross-COM TITLE park.
            one_run(title_lock_takes() - before);
        });
    }

    #[test]
    fn resource_local_queues_without_process_mutex() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else {
            return;
        };
        let _ = with_title(|_| ());
        super::super::resource_local::with_mode(super::super::resource_local::Mode::On, || {
            super::super::resource_local::reset_for_test();
            with_lock_batch(true, || {
                end_held_run();
                flush_pending_resources();
                let before = title_lock_takes();
                for i in 0..(PENDING_RESOURCE_FLUSH - 1) {
                    buffer_created(
                        std::ptr::null_mut(),
                        0xA000_0000 + (i as u64) * 256,
                        256,
                        false,
                    );
                }
                assert_eq!(title_lock_takes(), before, "below flush: no TITLE");
                assert!(
                    PENDING_RESOURCES
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty(),
                    "process PENDING_RESOURCES must stay empty under VICTORY_RESOURCE_LOCAL=1"
                );
                assert_eq!(
                    super::super::resource_local::local_len(),
                    PENDING_RESOURCE_FLUSH - 1
                );
                buffer_created(
                    std::ptr::null_mut(),
                    0xA000_0000 + ((PENDING_RESOURCE_FLUSH - 1) as u64) * 256,
                    256,
                    false,
                );
                one_run(title_lock_takes() - before);
                assert_eq!(super::super::resource_local::local_len(), 0);
                assert!(super::super::resource_local::publishes() >= 1);
            });
        });
    }

    #[test]
    fn small_mirror_ranges_queue_like_create_view() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        let (_keep, handles) = recorded_handles(PENDING_MIRROR_FLUSH);
        with_lock_batch(true, || {
            end_held_run();
            flush_pending_mirrors();
            let before = title_lock_takes();
            for &h in &handles {
                mirror_ranges(&[(h, 1, 32)]);
            }
            // Each 1-wide CopyDescriptors queues; flush at PENDING_MIRROR_FLUSH → one take.
            one_run(title_lock_takes() - before);
        });
    }

    #[test]
    fn singular_buffer_created_does_not_park_across_calls() {
        let _serial = serial();
        let Ok(_) = victory_metal::metal::Metal::new() else { return; };
        let _ = with_title(|_| ());
        with_lock_batch(false, || {
            let before = title_lock_takes();
            for i in 0..8u64 {
                buffer_created(std::ptr::null_mut(), 0xB000_0000 + i * 64, 64, false);
            }
            let takes = title_lock_takes() - before;
            assert!(takes >= 8, "takes={takes}");
        });
    }
}

#[cfg(test)]
mod flow_tests {
    use super::{
        FlowTexture, Kept, flow_dxgi_format, flow_snap_copyable, flow_texture_view, flow_uav_textures,
        snap_compute_hash, snap_draws, submit_thread_may_start, texel_grid, top_values,
    };

    #[test]
    fn texture_views_keep_keys_and_level_zero_extents_including_placed_views() {
        assert_eq!(flow_texture_view("s2.7 tex 0x123 at 0x9000 fmt 10 128x64 mip 3"), Some(("s2.7", FlowTexture {
            key: 0x123, address: 0x9000, format: 10, width: 128, height: 64, depth: 1, dim: victory_backend::resources::TexDim::D2,
        })));
        assert_eq!(flow_texture_view("u0.95 placed tex 0x8000000000000123 at 0xa00000000 fmt 41 7x4 mip 0"), Some(("u0.95", FlowTexture {
            key: 0x8000000000000123, address: 0xa00000000, format: 41, width: 7, height: 4, depth: 1, dim: victory_backend::resources::TexDim::D2,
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
        use victory_backend::resources::Format;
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
        use victory_backend::resources::Format;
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

    #[test]
    fn a_list_executed_again_resubmits_its_kept_recording() {
        let mut kept = Kept(std::collections::HashMap::new());
        let (keys, replaced) = kept.store(vec![(1, Some("draws")), (2, Some("more"))]);
        assert_eq!((keys, replaced), (vec![1, 2], vec![]));
        let (keys, replaced) = kept.store(vec![(1, None)]);
        assert_eq!((keys, replaced), (vec![1], vec![]));
        assert_eq!(kept.0.get(&1), Some(&"draws"));
        let (_, replaced) = kept.store(vec![(1, Some("again"))]);
        assert_eq!(replaced, vec!["draws"]);
    }

    #[test]
    fn submit_thread_refuses_when_submit_owned_is_also_set() {
        assert_eq!(
            submit_thread_may_start(true, false, false, true),
            Err("VICTORY_SUBMIT_THREAD and VICTORY_SUBMIT_OWNED cannot both be set")
        );
        assert_eq!(submit_thread_may_start(true, false, false, false), Ok(true));
        assert_eq!(submit_thread_may_start(true, true, false, false), Ok(false));
        assert_eq!(submit_thread_may_start(true, false, true, false), Ok(false));
        assert_eq!(submit_thread_may_start(false, false, false, true), Ok(false));
    }
}
