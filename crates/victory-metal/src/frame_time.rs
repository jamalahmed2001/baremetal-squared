//! Optional native-host wall-time accounting. Durations are inclusive, attributed when a
//! scope ends; GPU work is attributed when its completion handler runs. Relaxed swaps give
//! approximate interval boundaries across threads, not an atomic snapshot of the whole host.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static ORIGIN: OnceLock<Instant> = OnceLock::new();

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TRACE_FRAME_TIME").is_some_and(|v| v == "1");
        if on {
            let _ = ORIGIN.set(Instant::now());
        }
        on
    })
}

#[derive(Clone, Copy)]
enum Unit {
    Ms,
    Count,
}

macro_rules! metrics {
    ($($metric:ident => ($name:literal, $unit:ident)),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub enum Metric { $($metric),+ }
        const FIELDS: &[(&str, Unit)] = &[$(($name, Unit::$unit)),+];
    };
}

metrics! {
    LockHeld => ("lock_held", Ms),
    LockWait => ("lock_wait", Ms),
    LockTakes => ("lock_takes", Count),
    LockMaxHold => ("lock_max_hold", Ms),
    HoldSubmit => ("hold_submit", Ms),
    HoldSync => ("hold_sync", Ms),
    HoldTimer => ("hold_timer", Ms),
    HoldList => ("hold_list", Ms),
    HoldMirror => ("hold_mirror", Ms),
    HoldFence => ("hold_fence", Ms),
    HoldResource => ("hold_resource", Ms),
    HoldOther => ("hold_other", Ms),
    Guest => ("guest", Ms),
    GuestHost => ("guest_host", Ms),
    Guests => ("guests", Count),
    TimerPump => ("timer_pump", Ms),
    TimerFences => ("timer_fences", Ms),
    Submits => ("submits", Count),
    OrderWait => ("order_wait", Ms),
    SyncProbe => ("sync_probe", Ms),
    ProbeReads => ("probe_reads", Count),
    ProbeStale => ("probe_stale", Count),
    SyncPrepare => ("sync_prepare", Ms),
    Pump => ("pump", Ms),
    Pumps => ("pumps", Count),
    Execute => ("execute", Ms),
    Executes => ("executes", Count),
    Prep => ("prep", Ms),
    Cmds => ("cmds", Count),
    Mirror => ("mirror", Ms),
    Mirrors => ("mirrors", Count),
    PoolLast => ("pool_last", Count),
    PoolSearch => ("pool_search", Count),
    BufferFast => ("buffer_fast", Count),
    BufferRetained => ("buffer_retained", Count),
    TableClean => ("table_clean", Count),
    TableScan => ("table_scan", Count),
    TableEntriesSkipped => ("table_entries_skipped", Count),
    MissCold => ("miss_cold", Count),
    MissEvicted => ("miss_evicted", Count),
    MissStale => ("miss_stale", Count),
    MissUncacheable => ("miss_uncacheable", Count),
    MissDisabled => ("miss_disabled", Count),
    MissConstant => ("miss_constant", Count),
    MissTyped => ("miss_typed", Count),
    MissBuffer => ("miss_buffer", Count),
    MissImage => ("miss_image", Count),
    MissSampler => ("miss_sampler", Count),
    MissNull => ("miss_null", Count),
    MissUnknown => ("miss_unknown", Count),
    MissEmpty => ("miss_empty", Count),
    MissForeign => ("miss_foreign", Count),
    MissDeadView => ("miss_dead_view", Count),
    MissUnregistered => ("miss_unregistered", Count),
    MirrorQuick => ("mirror_quick", Count),
    RecordLoads => ("record_loads", Count),
    RegionQueries => ("region_queries", Count),
    CacheWorking => ("cache_working", Count),
    CacheEntriesMax => ("cache_entries_max", Count),
    CacheEvictions => ("cache_evictions", Count),
    MirrorCached => ("mirror_cached", Count),
    MirrorSame => ("mirror_same", Count),
    StampRevalidated => ("stamp_revalidated", Count),
    MirrorBuffer => ("mirror_buffer", Count),
    MirrorTyped => ("mirror_typed", Count),
    MirrorImage => ("mirror_image", Count),
    MirrorSampler => ("mirror_sampler", Count),
    MirrorNull => ("mirror_null", Count),
    ViewMade => ("view_made", Count),
    ViewCached => ("view_cached", Count),
    TexbufMade => ("texbuf_made", Count),
    TexbufCached => ("texbuf_cached", Count),
    EntrySame => ("entry_same", Count),
    SetCommits => ("set_commits", Count),
    SetAdds => ("set_adds", Count),
    SetRemoves => ("set_removes", Count),
    SetCommit => ("set_commit", Ms),
    SafeReads => ("safe_reads", Count),
    SafeRead => ("safe_read", Ms),
    ListFallback => ("list_fallback", Count),
    ListLocal => ("list_local", Count),
    MirrorBatches => ("mirror_batches", Count),
    DeviceMirrors => ("device_mirrors", Count),
    DeviceMirror => ("device_mirror", Ms),
    Realize => ("realize", Ms),
    Remirror => ("remirror", Ms),
    Remirrors => ("remirrors", Count),
    RefreshSpans => ("refresh_spans", Ms),
    Follow => ("follow", Ms),
    FollowCheck => ("follow_check", Count),
    FollowSkip => ("follow_skip", Count),
    Twin => ("twin", Ms),
    Group => ("group", Ms),
    Resident => ("resident", Ms),
    PrepReuse => ("prep_reuse", Count),
    Backend => ("backend", Ms),
    Cbs => ("cbs", Count),
    PassesCompute => ("passes_compute", Count),
    PassesRender => ("passes_render", Count),
    PassesBlit => ("passes_blit", Count),
    PassesClear => ("passes_clear", Count),
    Dispatches => ("dispatches", Count),
    Gates => ("gates", Count),
    IcbRuns => ("icb_runs", Count),
    IcbCmds => ("icb_cmds", Count),
    Draws => ("draws", Count),
    EncCompute => ("enc_compute", Ms),
    EncRender => ("enc_render", Ms),
    EncBlit => ("enc_blit", Ms),
    Commit => ("commit", Ms),
    HeapSets => ("heap_sets", Ms),
    Gpu => ("gpu", Ms),
    Kernel => ("kernel", Ms),
    CbsDone => ("cbs_done", Count),
    CbLatency => ("cb_latency", Ms),
    CbLatencyMax => ("cb_latency_max", Ms),
    Present => ("present", Ms),
    Drawable => ("drawable", Ms),
    FenceWait => ("fence_wait", Ms),
    FenceWaits => ("fence_waits", Count),
    FencePolls => ("fence_polls", Count),
    TimerSkipped => ("timer_skipped", Count),
    TimerTicks => ("timer_ticks", Count),
}

const N: usize = FIELDS.len();

struct Counters {
    values: [AtomicU64; N],
    gpu_first: AtomicU64,
    gpu_last: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            values: [const { AtomicU64::new(0) }; N],
            gpu_first: AtomicU64::new(u64::MAX),
            gpu_last: AtomicU64::new(0),
        }
    }

    fn add(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_add(value, Relaxed);
    }

    fn max(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_max(value, Relaxed);
    }

    fn gpu_range(&self, first: u64, last: u64) {
        self.gpu_first.fetch_min(first, Relaxed);
        self.gpu_last.fetch_max(last, Relaxed);
    }

    fn snapshot(&self) -> Snapshot {
        let values = std::array::from_fn(|i| self.values[i].swap(0, Relaxed));
        let first = self.gpu_first.swap(u64::MAX, Relaxed);
        let last = self.gpu_last.swap(0, Relaxed);
        Snapshot {
            values,
            gpu_span: last.saturating_sub(first),
        }
    }
}

static TOTAL: Counters = Counters::new();

struct Snapshot {
    values: [u64; N],
    gpu_span: u64,
}

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for ((name, unit), value) in FIELDS.iter().zip(self.values) {
            match unit {
                Unit::Ms => write!(f, " {name}={:.1}", value as f64 / 1_000_000.0)?,
                Unit::Count => write!(f, " {name}={value}")?,
            }
        }
        write!(f, " gpu_span={:.1}", self.gpu_span as f64 / 1_000_000.0)
    }
}

#[inline]
pub fn count(metric: Metric, n: u64) {
    if enabled() {
        TOTAL.add(metric, n);
    }
}

/// Largest observed value in the current frame interval (diagnostics only).
#[inline]
pub fn maximum(metric: Metric, n: u64) {
    if enabled() { TOTAL.max(metric, n); }
}

#[inline]
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

fn nanos(time: Duration) -> u64 {
    time.as_nanos().min(u128::from(u64::MAX)) as u64
}

/// A disabled timer neither reads the clock nor updates counters. Counted scopes record
/// their time and count together on exit, including early returns and errors.
pub struct Timer {
    started: Option<Instant>,
    metric: Metric,
    count: Option<Metric>,
}

impl Timer {
    #[inline]
    pub fn new(metric: Metric) -> Self {
        Self {
            started: start(),
            metric,
            count: None,
        }
    }

    #[inline]
    pub fn counted(metric: Metric, count: Metric) -> Self {
        Self {
            started: start(),
            metric,
            count: Some(count),
        }
    }

    #[inline]
    pub fn started(&self) -> Option<Instant> {
        self.started
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            TOTAL.add(self.metric, nanos(started.elapsed()));
            if let Some(count) = self.count {
                TOTAL.add(count, 1);
            }
        }
    }
}

/// Called just after TITLE.lock(), only when `start()` returned a timestamp.
pub fn lock_acquired(waiting: Instant) -> Instant {
    let held = Instant::now();
    TOTAL.add(Metric::LockWait, nanos(held.duration_since(waiting)));
    TOTAL.add(Metric::LockTakes, 1);
    guest_host_enter();
    held
}

/// Called immediately before the TITLE guard unlocks.
pub fn lock_released(held: Instant, kind: Metric) {
    let ns = nanos(held.elapsed());
    TOTAL.add(Metric::LockHeld, ns);
    TOTAL.add(kind, ns);
    TOTAL.max(Metric::LockMaxHold, ns);
    guest_host_leave(ns);
}

thread_local! {
    static GUEST_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static GUEST_PURE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    static GUEST_HOST_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Outermost entry into lifted title code (`rt_call_guest` / bridge `call_win64`).
pub fn guest_enter() {
    if !enabled() {
        return;
    }
    GUEST_DEPTH.with(|d| {
        let n = d.get().saturating_add(1);
        d.set(n);
        if n == 1 {
            GUEST_PURE.set(Some(Instant::now()));
            TOTAL.add(Metric::Guests, 1);
        }
    });
}

/// Matching leave for [`guest_enter`].
pub fn guest_leave() {
    if !enabled() {
        return;
    }
    GUEST_DEPTH.with(|d| {
        let n = d.get();
        if n == 0 {
            return;
        }
        if n == 1 {
            flush_guest_pure();
        }
        d.set(n - 1);
    });
}

fn flush_guest_pure() {
    if let Some(started) = GUEST_PURE.take() {
        if GUEST_HOST_DEPTH.get() == 0 {
            TOTAL.add(Metric::Guest, nanos(started.elapsed()));
        }
    }
}

fn guest_host_enter() {
    if GUEST_DEPTH.get() == 0 {
        return;
    }
    GUEST_HOST_DEPTH.with(|h| {
        let n = h.get().saturating_add(1);
        h.set(n);
        if n == 1 {
            flush_guest_pure();
        }
    });
}

fn guest_host_leave(hold_ns: u64) {
    GUEST_HOST_DEPTH.with(|h| {
        let n = h.get();
        if n == 0 {
            return;
        }
        if n == 1 {
            TOTAL.add(Metric::GuestHost, hold_ns);
            if GUEST_DEPTH.get() > 0 {
                GUEST_PURE.set(Some(Instant::now()));
            }
        }
        h.set(n - 1);
    });
}

type LockSiteKey = (&'static str, u32);
type LockSiteStats = [u64; 4]; // takes, wait_ns, hold_ns, wait_max_ns

fn lock_sites() -> &'static Mutex<std::collections::HashMap<LockSiteKey, LockSiteStats>> {
    static SITES: OnceLock<Mutex<std::collections::HashMap<LockSiteKey, LockSiteStats>>> =
        OnceLock::new();
    SITES.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// One TITLE acquire at `file:line` (wait before the lock, hold after). Caller gates on [`enabled`].
pub fn note_lock_site(file: &'static str, line: u32, wait: Duration, hold: Duration) {
    let wait_ns = nanos(wait);
    let hold_ns = nanos(hold);
    let mut sites = lock_sites().lock().unwrap_or_else(|e| e.into_inner());
    let s = sites.entry((file, line)).or_insert([0; 4]);
    s[0] = s[0].saturating_add(1);
    s[1] = s[1].saturating_add(wait_ns);
    s[2] = s[2].saturating_add(hold_ns);
    s[3] = s[3].max(wait_ns);
}

fn take_lock_wait_line() -> Option<String> {
    let mut sites = lock_sites().lock().unwrap_or_else(|e| e.into_inner());
    if sites.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = sites.drain().collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
    let top: Vec<String> = rows
        .into_iter()
        .take(8)
        .map(|((file, line), s)| {
            let file = file.rsplit('/').next().unwrap_or(file);
            format!(
                "{file}:{line} n={} wait={:.1}ms hold={:.1}ms max_wait={:.1}ms",
                s[0],
                s[1] as f64 / 1e6,
                s[2] as f64 / 1e6,
                s[3] as f64 / 1e6
            )
        })
        .collect();
    Some(top.join("; "))
}

/// Only called by an enabled completion handler. Metal timestamps are seconds in one
/// monotonic clock domain; failed buffers may report zero or unavailable intervals.
pub fn completed(
    latency: Duration,
    gpu_start: f64,
    gpu_end: f64,
    kernel_start: f64,
    kernel_end: f64,
) {
    TOTAL.add(Metric::CbsDone, 1);
    let latency = nanos(latency);
    TOTAL.add(Metric::CbLatency, latency);
    TOTAL.max(Metric::CbLatencyMax, latency);
    let valid = |first: f64, last: f64| {
        first.is_finite() && last.is_finite() && first > 0.0 && last >= first
    };
    if valid(gpu_start, gpu_end) {
        TOTAL.add(Metric::Gpu, ((gpu_end - gpu_start) * 1e9) as u64);
        TOTAL.gpu_range((gpu_start * 1e9) as u64, (gpu_end * 1e9) as u64);
    }
    if valid(kernel_start, kernel_end) {
        TOTAL.add(Metric::Kernel, ((kernel_end - kernel_start) * 1e9) as u64);
    }
}

/// Force frame-time accounting on (offline replay). Call before the first [`enabled`] check.
pub fn enable_for_replay() {
    let _ = ORIGIN.set(Instant::now());
    // SAFETY: replay is a single-threaded startup path before Metal work begins.
    unsafe { std::env::set_var("VICTORY_TRACE_FRAME_TIME", "1") };
    let _ = enabled();
}

/// Drain Metal GPU time accumulated since the last take (ms). Same metric as in-game `gpu=`.
pub fn take_gpu_ms() -> f64 {
    if !enabled() {
        return 0.0;
    }
    let snap = TOTAL.snapshot();
    snap.values[Metric::Gpu as usize] as f64 / 1e6
}

/// How many command buffers have completed since the last take (drains with [`take_gpu_ms`]).
pub fn peek_cbs_done() -> u64 {
    if !enabled() {
        return 0;
    }
    TOTAL.values[Metric::CbsDone as usize].load(Relaxed)
}

/// Selected frame-time fields for `VICTORY_TRACE_FRAME` / `VICTORY_TRACE_RUN` (ms / counts).
#[derive(Clone, Debug, Default)]
pub struct FrameTimingSnap {
    pub wall_ms: f64,
    pub execute_ms: f64,
    pub gpu_ms: f64,
    /// TITLE hold (`lock_held`) — host substrate reference for offline CPU replay.
    pub host_ms: f64,
    pub lock_held_ms: f64,
    pub lock_wait_ms: f64,
    pub lock_takes: u64,
    pub lock_max_hold_ms: f64,
    pub guest_ms: f64,
    pub guest_host_ms: f64,
    pub mirror_ms: f64,
    pub prep_ms: f64,
    pub follow_ms: f64,
    pub sync_prepare_ms: f64,
    pub hold_sync_ms: f64,
    pub backend_ms: f64,
    pub cmds: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub passes_compute: u64,
    pub passes_render: u64,
    pub passes_blit: u64,
    pub passes_clear: u64,
}

/// One line at the end of every glue::present, after its TITLE guard and present timer drop.
/// Returns the interval snapshot when the switch is on (for frame-trace flush).
pub fn report() -> Option<FrameTimingSnap> {
    if !enabled() {
        return None;
    }
    // Serialize reports only; writers keep using relaxed atomics without taking this mutex.
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let wall = now.duration_since(last.replace(now).unwrap_or(*ORIGIN.get().expect("enabled")));
    let snapshot = TOTAL.snapshot();
    let wall_ms = wall.as_secs_f64() * 1e3;
    tracing::warn!("frame time: wall={wall_ms:.1}{snapshot}");
    if let Some(waits) = take_lock_wait_line() {
        tracing::warn!("frame lock waits: {waits}");
    }
    let guest = snapshot.values[Metric::Guest as usize] as f64 / 1e6;
    let guest_host = snapshot.values[Metric::GuestHost as usize] as f64 / 1e6;
    let lock_held = snapshot.values[Metric::LockHeld as usize] as f64 / 1e6;
    let lock_wait = snapshot.values[Metric::LockWait as usize] as f64 / 1e6;
    let fence_wait = snapshot.values[Metric::FenceWait as usize] as f64 / 1e6;
    let present = snapshot.values[Metric::Present as usize] as f64 / 1e6;
    let drawable = snapshot.values[Metric::Drawable as usize] as f64 / 1e6;
    let gpu = snapshot.values[Metric::Gpu as usize] as f64 / 1e6;
    // guest is TITLE-excluded lifted CPU; guest_host overlaps lock_held. lock_wait is summed over threads.
    let cpu = guest + lock_held;
    let residual = wall_ms - cpu;
    tracing::warn!(
        "frame account: guest={guest:.1} guest_host={guest_host:.1} lock_held={lock_held:.1} lock_wait={lock_wait:.1} \
         fence_wait={fence_wait:.1} present={present:.1} drawable={drawable:.1} gpu={gpu:.1} \
         cpu_guest_plus_held={cpu:.1} residual_wall_minus_cpu={residual:.1}"
    );
    Some(FrameTimingSnap {
        wall_ms,
        execute_ms: snapshot.values[Metric::Execute as usize] as f64 / 1e6,
        gpu_ms: gpu,
        host_ms: lock_held,
        lock_held_ms: lock_held,
        lock_wait_ms: lock_wait,
        lock_takes: snapshot.values[Metric::LockTakes as usize],
        lock_max_hold_ms: snapshot.values[Metric::LockMaxHold as usize] as f64 / 1e6,
        guest_ms: guest,
        guest_host_ms: guest_host,
        mirror_ms: snapshot.values[Metric::Mirror as usize] as f64 / 1e6,
        prep_ms: snapshot.values[Metric::Prep as usize] as f64 / 1e6,
        follow_ms: snapshot.values[Metric::Follow as usize] as f64 / 1e6,
        sync_prepare_ms: snapshot.values[Metric::SyncPrepare as usize] as f64 / 1e6,
        hold_sync_ms: snapshot.values[Metric::HoldSync as usize] as f64 / 1e6,
        backend_ms: snapshot.values[Metric::Backend as usize] as f64 / 1e6,
        cmds: snapshot.values[Metric::Cmds as usize],
        draws: snapshot.values[Metric::Draws as usize],
        dispatches: snapshot.values[Metric::Dispatches as usize],
        passes_compute: snapshot.values[Metric::PassesCompute as usize],
        passes_render: snapshot.values[Metric::PassesRender as usize],
        passes_blit: snapshot.values[Metric::PassesBlit as usize],
        passes_clear: snapshot.values[Metric::PassesClear as usize],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_snapshot_reset_totals_maxima_and_gpu_bounds() {
        // Local counters, independent of both the process environment and concurrent users.
        let counters = Counters::new();
        counters.add(Metric::Submits, 1);
        counters.add(Metric::Submits, 2);
        counters.add(Metric::LockHeld, 1_500_000);
        counters.add(Metric::LockHeld, 2_000_000);
        counters.max(Metric::LockMaxHold, 2_000_000);
        counters.max(Metric::LockMaxHold, 1_500_000);
        counters.gpu_range(10_000_000, 12_000_000);
        counters.gpu_range(9_000_000, 11_000_000);
        let snapshot = counters.snapshot();
        assert_eq!(snapshot.values[Metric::Submits as usize], 3);
        assert_eq!(snapshot.values[Metric::LockHeld as usize], 3_500_000);
        assert_eq!(snapshot.values[Metric::LockMaxHold as usize], 2_000_000);
        assert_eq!(snapshot.gpu_span, 3_000_000);
        let line = snapshot.to_string();
        assert!(line.contains(" lock_held=3.5"));
        assert!(line.contains(" submits=3 "));
        assert!(line.contains(" guest="));
        assert!(line.ends_with(" gpu_span=3.0"));
        let empty = counters.snapshot();
        assert_eq!(empty.values, [0; N]);
        assert_eq!(empty.gpu_span, 0);
        counters.gpu_range(20_000_000, 21_000_000);
        assert_eq!(counters.snapshot().gpu_span, 1_000_000);
    }

    #[test]
    fn lock_site_wait_ranks_by_wait_time() {
        note_lock_site("a.rs", 1, Duration::from_millis(1), Duration::from_millis(2));
        note_lock_site("b.rs", 2, Duration::from_millis(5), Duration::from_millis(1));
        note_lock_site("a.rs", 1, Duration::from_millis(1), Duration::from_millis(1));
        let line = take_lock_wait_line().expect("sites");
        assert!(line.starts_with("b.rs:2 "), "{line}");
        assert!(line.contains("a.rs:1 "), "{line}");
        assert!(take_lock_wait_line().is_none());
    }
}
