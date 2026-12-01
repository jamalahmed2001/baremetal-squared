//! Optional native-host wall-time accounting. Durations are inclusive, attributed when a
//! scope ends; GPU work is attributed when its completion handler runs. Relaxed swaps give
//! approximate interval boundaries across threads, not an atomic snapshot of the whole host.

use std::ffi::{CStr, c_char};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static ORIGIN: OnceLock<Instant> = OnceLock::new();

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TRACE_FRAME_TIME")
            .is_some_and(|v| v == "1" || v == "2");
        if on {
            let _ = ORIGIN.set(Instant::now());
        }
        on
    })
}

/// `VICTORY_TRACE_FRAME_TIME=2`: GPU idle split by cause on the frame line (#625).
pub fn idle_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled()
            && std::env::var_os("VICTORY_TRACE_FRAME_TIME").is_some_and(|v| v == "2")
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
    GuestMax => ("guest_max", Ms),
    GuestHost => ("guest_host", Ms),
    Guests => ("guests", Count),
    // import / import_max / import_wait: outermost import_call (sum / hottest / Wait*-class).
    Import => ("import", Ms),
    ImportMax => ("import_max", Ms),
    ImportWait => ("import_wait", Ms),
    Imports => ("imports", Count),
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
    InplaceFallback => ("inplace_fallback", Count),
    InplaceStrided => ("inplace_strided", Count),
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
    EncodeReplay => ("encode_replay", Count),
    FingerDup => ("finger_dup", Count),
    FingerRecent => ("finger_recent", Count),
    FingerConstDup => ("finger_const_dup", Count),
    FingerViewDup => ("finger_view_dup", Count),
    FingerAddrDup => ("finger_addr_dup", Count),
    FingerShapeDup => ("finger_shape_dup", Count),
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
    FencePromote => ("fence_promote", Count),
    MemWaitPromote => ("mem_wait_promote", Count),
    FrameDepth => ("frame_depth", Count),
    GpuIdle => ("gpu_idle", Ms),
    GpuIdleGaps => ("gpu_idle_gaps", Count),
    FeedGap => ("feed_gap", Ms),
    DepStall => ("dep_stall", Ms),
    BurstCbs => ("burst_cbs", Count),
    TimerSkipped => ("timer_skipped", Count),
    TimerTicks => ("timer_ticks", Count),
    TimerBusy => ("timer_busy", Count),
    TimerIdle => ("timer_idle", Count),
    Segments => ("segments", Ms),
    NoteWritten => ("note_written", Ms),
    Typed => ("typed", Ms),
    Args => ("args", Ms),
    MemoryTable => ("memory_table", Ms),
    MemoryTables => ("memory_tables", Count),
    MoreRecords => ("more_records", Ms),
    Texbuf => ("texbuf", Ms),
    InlineCompiles => ("inline_compiles", Count),
    InlineCompileWait => ("inline_compile_wait", Ms),
    SubmitTitleTakes => ("submit_title_takes", Count),
    SubmitTitleMs => ("submit_title_ms", Ms),
}

const N: usize = FIELDS.len();

struct Counters {
    values: [AtomicU64; N],
    gpu_first: AtomicU64,
    gpu_last: AtomicU64,
    /// Per-CB GPU `[start_ns, end_ns)` in Metal's clock; drained into idle on snapshot.
    gpu_intervals: Mutex<Vec<(u64, u64)>>,
}

impl Counters {
    const fn new() -> Self {
        Self {
            values: [const { AtomicU64::new(0) }; N],
            gpu_first: AtomicU64::new(u64::MAX),
            gpu_last: AtomicU64::new(0),
            gpu_intervals: Mutex::new(Vec::new()),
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
        if let Ok(mut spans) = self.gpu_intervals.lock() {
            spans.push((first, last));
        }
    }

    fn snapshot(&self) -> Snapshot {
        let mut values = std::array::from_fn(|i| self.values[i].swap(0, Relaxed));
        let first = self.gpu_first.swap(u64::MAX, Relaxed);
        let last = self.gpu_last.swap(0, Relaxed);
        let intervals = self
            .gpu_intervals
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let (idle_ns, gaps) = gpu_idle_from_intervals(&intervals);
        values[Metric::GpuIdle as usize] = idle_ns;
        values[Metric::GpuIdleGaps as usize] = gaps;
        Snapshot {
            values,
            gpu_span: last.saturating_sub(first),
        }
    }
}

/// Gaps between consecutive CB GPU intervals after merging overlaps (ns, gap count).
fn gpu_idle_from_intervals(intervals: &[(u64, u64)]) -> (u64, u64) {
    if intervals.len() < 2 {
        return (0, 0);
    }
    let mut spans: Vec<(u64, u64)> = intervals
        .iter()
        .copied()
        .filter(|(s, e)| e >= s)
        .collect();
    spans.sort_by_key(|(s, _)| *s);
    let mut idle = 0u64;
    let mut gaps = 0u64;
    let mut cur_end = spans[0].1;
    for &(start, end) in &spans[1..] {
        if start > cur_end {
            idle += start - cur_end;
            gaps += 1;
            cur_end = end;
        } else {
            cur_end = cur_end.max(end);
        }
    }
    (idle, gaps)
}

static TOTAL: Counters = Counters::new();

/// Bumped each [`report`] so hosts can reset per-frame identity sets with the interval.
static INTERVAL: AtomicU64 = AtomicU64::new(1);

/// Current frame-time interval id (changes each present when the switch is on).
pub fn interval_id() -> u64 {
    INTERVAL.load(Relaxed)
}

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

/// Commit-to-completion stamp: host Instant for CB latency, and `CACurrentMediaTime` for idle split.
#[derive(Clone, Copy, Debug)]
pub struct LatencyStamp {
    pub started: Instant,
    /// [`commit_host_time`] (0 with the idle trace off).
    pub commit: f64,
}

/// `VICTORY_TRACE_FRAME_TIME=2`: where the GPU's idle time between command buffers goes (#625).
static CBS: Mutex<Vec<[f64; 3]>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT_MAX: AtomicU64 = AtomicU64::new(0);
/// Nanoseconds this frame: queue heads held on a memory value, on a fence, on an action;
/// title fence events from SetEventOnCompletion to set; frame-thread sleep to the next origin tick.
static WAITS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[derive(Clone, Copy)]
pub enum Wait {
    HeldValue,
    HeldFence,
    HeldAction,
    Event,
    Origin,
}

pub fn waited(kind: Wait, time: Duration) {
    if idle_enabled() {
        WAITS[kind as usize].fetch_add(nanos(time), Relaxed);
    }
}

/// Host time (`CACurrentMediaTime`, the clock of `GPUStartTime`) of a commit about to happen,
/// 0 with the idle trace off. Counts the command buffer in flight.
pub fn commit_host_time() -> f64 {
    if !idle_enabled() {
        return 0.0;
    }
    let n = IN_FLIGHT.fetch_add(1, Relaxed) + 1;
    IN_FLIGHT_MAX.fetch_max(n, Relaxed);
    objc2_quartz_core::CACurrentMediaTime()
}

/// GPU idle split by cause over command buffers `[commit, start, end]` (seconds), in ms:
/// `(busy, idle_starved, idle_sched, sched_lat)`. A gap before a CB committed after the GPU
/// last went idle is starved (host prep) up to that commit; the rest is the GPU's own wait.
fn idle_split(cbs: &mut [[f64; 3]]) -> [f64; 4] {
    cbs.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let (mut busy, mut starved, mut sched, mut lat) = (0.0, 0.0, 0.0, 0.0);
    let mut end = cbs.first().map_or(0.0, |c| c[1]);
    for &[commit, start, stop] in cbs.iter() {
        if start > end {
            let gap = start - end;
            let s = (commit - end).clamp(0.0, gap);
            starved += s;
            sched += gap - s;
        }
        busy += (stop - start.max(end)).max(0.0);
        end = end.max(stop);
        lat += (start - commit).max(0.0);
    }
    [busy * 1e3, starved * 1e3, sched * 1e3, lat * 1e3]
}

fn idle_report() -> String {
    let mut cbs = std::mem::take(&mut *CBS.lock().unwrap_or_else(|e| e.into_inner()));
    let [busy, starved, sched, lat] = idle_split(&mut cbs);
    let w: Vec<f64> = WAITS.iter().map(|w| w.swap(0, Relaxed) as f64 / 1e6).collect();
    let max = IN_FLIGHT_MAX.swap(IN_FLIGHT.load(Relaxed), Relaxed);
    format!(
        " gpu_busy={busy:.1} idle_starved={starved:.1} idle_sched={sched:.1} sched_lat={lat:.1} in_flight_max={max} held_value={:.1} held_fence={:.1} held_action={:.1} event_wait={:.1} origin_wait={:.1}",
        w[0], w[1], w[2], w[3], w[4]
    )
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
    static GUEST_HOST_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    // import_call nesting: pauses pure guest so HLE waits do not echo wall into guest_max.
    static GUEST_IMPORT_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static GUEST_OPEN_SLOT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static IMPORT_OPEN_SLOT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

// Open pure-guest clocks for report(); None in a reserved slot = paused (import/TITLE).
fn open_guest_pure() -> &'static Mutex<Vec<Option<Instant>>> {
    static OPEN: OnceLock<Mutex<Vec<Option<Instant>>>> = OnceLock::new();
    OPEN.get_or_init(|| Mutex::new(Vec::new()))
}

fn guest_pure_should_run() -> bool {
    GUEST_DEPTH.get() > 0 && GUEST_HOST_DEPTH.get() == 0 && GUEST_IMPORT_DEPTH.get() == 0
}

fn start_guest_pure() {
    let now = Instant::now();
    let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = GUEST_OPEN_SLOT.get() {
        open[slot] = Some(now);
        return;
    }
    let slot = open.iter().position(|e| e.is_none()).unwrap_or_else(|| {
        open.push(None);
        open.len() - 1
    });
    open[slot] = Some(now);
    GUEST_OPEN_SLOT.set(Some(slot));
}

fn flush_guest_pure() {
    let Some(slot) = GUEST_OPEN_SLOT.get() else {
        return;
    };
    let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(started) = open[slot].take() {
        let ns = nanos(started.elapsed());
        TOTAL.add(Metric::Guest, ns);
        TOTAL.max(Metric::GuestMax, ns);
    }
}

fn sync_guest_pure() {
    if !enabled() {
        return;
    }
    if guest_pure_should_run() {
        let running = GUEST_OPEN_SLOT.get().is_some_and(|slot| {
            let open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
            open.get(slot).and_then(|e| e.as_ref()).is_some()
        });
        if !running {
            start_guest_pure();
        }
    } else {
        flush_guest_pure();
    }
}

fn charge_open_guest_pures(since_last: Duration) {
    let now = Instant::now();
    let cap = nanos(since_last);
    let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
    let mut max_ns = 0u64;
    for slot in open.iter_mut() {
        if let Some(started) = *slot {
            let ns = nanos(now.duration_since(started)).min(cap);
            TOTAL.add(Metric::Guest, ns);
            max_ns = max_ns.max(ns);
            *slot = Some(now);
        }
    }
    if max_ns > 0 {
        TOTAL.max(Metric::GuestMax, max_ns);
    }
}

/// This thread's outermost guest nesting depth (0 = no open entry).
pub fn guest_depth() -> u32 {
    GUEST_DEPTH.get()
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
            TOTAL.add(Metric::Guests, 1);
        }
    });
    sync_guest_pure();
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
            if let Some(slot) = GUEST_OPEN_SLOT.take() {
                let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
                if slot < open.len() {
                    open[slot] = None;
                }
            }
        }
        d.set(n - 1);
    });
    if GUEST_DEPTH.get() > 0 {
        sync_guest_pure();
    }
}

fn guest_host_enter() {
    if GUEST_DEPTH.get() == 0 {
        return;
    }
    GUEST_HOST_DEPTH.with(|h| {
        h.set(h.get().saturating_add(1));
    });
    sync_guest_pure();
}

fn guest_host_leave(hold_ns: u64) {
    GUEST_HOST_DEPTH.with(|h| {
        let n = h.get();
        if n == 0 {
            return;
        }
        if n == 1 {
            TOTAL.add(Metric::GuestHost, hold_ns);
        }
        h.set(n - 1);
    });
    sync_guest_pure();
}

/// Optional: resolve the current import name (`rt_current_import`). Set from the arm64 host.
static IMPORT_NAME_FN: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Install a `rt_current_import`-style getter so import attribution can name sites.
pub fn set_import_name_fn(f: unsafe extern "C" fn() -> *const c_char) {
    IMPORT_NAME_FN.store(f as *mut (), Relaxed);
}

fn current_import_name() -> &'static str {
    let f = IMPORT_NAME_FN.load(Relaxed);
    if f.is_null() {
        return "?";
    }
    let f: unsafe extern "C" fn() -> *const c_char =
        // SAFETY: installed only with a matching C getter.
        unsafe { std::mem::transmute(f) };
    let raw = unsafe { f() };
    if raw.is_null() {
        return "?";
    }
    // SAFETY: runtime returns a permanent strdup or null.
    let Ok(s) = unsafe { CStr::from_ptr(raw) }.to_str() else {
        return "?";
    };
    if s.is_empty() {
        return "?";
    }
    // SAFETY: pointer lives for process life.
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(raw.cast(), s.len())) }
}

fn import_is_wait(name: &str) -> bool {
    let base = name.rsplit(['!', '/']).next().unwrap_or(name);
    base.starts_with("Wait")
        || base.starts_with("Sleep")
        || base.starts_with("NtWait")
        || base == "WaitOnAddress"
        || base == "RtlWaitOnAddress"
}

type ImportOpen = Option<(Instant, &'static str)>;

fn open_imports() -> &'static Mutex<Vec<ImportOpen>> {
    static OPEN: OnceLock<Mutex<Vec<ImportOpen>>> = OnceLock::new();
    OPEN.get_or_init(|| Mutex::new(Vec::new()))
}

type ImportSiteStats = [u64; 4]; // n, sum_ns, max_ns, wait_ns

fn import_sites() -> &'static Mutex<std::collections::HashMap<&'static str, ImportSiteStats>> {
    static SITES: OnceLock<Mutex<std::collections::HashMap<&'static str, ImportSiteStats>>> =
        OnceLock::new();
    SITES.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn charge_import_ns(name: &'static str, ns: u64) {
    if ns == 0 {
        return;
    }
    TOTAL.add(Metric::Import, ns);
    TOTAL.max(Metric::ImportMax, ns);
    TOTAL.add(Metric::Imports, 1);
    let wait = import_is_wait(name);
    if wait {
        TOTAL.add(Metric::ImportWait, ns);
    }
    let mut sites = import_sites().lock().unwrap_or_else(|e| e.into_inner());
    let s = sites.entry(name).or_insert([0; 4]);
    s[0] = s[0].saturating_add(1);
    s[1] = s[1].saturating_add(ns);
    s[2] = s[2].max(ns);
    if wait {
        s[3] = s[3].saturating_add(ns);
    }
}

fn start_import_open(name: &'static str) {
    let now = Instant::now();
    let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = IMPORT_OPEN_SLOT.get() {
        open[slot] = Some((now, name));
        return;
    }
    let slot = open.iter().position(|e| e.is_none()).unwrap_or_else(|| {
        open.push(None);
        open.len() - 1
    });
    open[slot] = Some((now, name));
    IMPORT_OPEN_SLOT.set(Some(slot));
}

fn flush_import_open() {
    let Some(slot) = IMPORT_OPEN_SLOT.get() else {
        return;
    };
    let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((started, name)) = open[slot].take() {
        charge_import_ns(name, nanos(started.elapsed()));
    }
}

fn charge_open_imports(since_last: Duration) {
    let now = Instant::now();
    let cap = nanos(since_last);
    let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
    let mut max_ns = 0u64;
    for slot in open.iter_mut() {
        if let Some((started, name)) = *slot {
            let ns = nanos(now.duration_since(started)).min(cap);
            if ns > 0 {
                TOTAL.add(Metric::Import, ns);
                max_ns = max_ns.max(ns);
                if import_is_wait(name) {
                    TOTAL.add(Metric::ImportWait, ns);
                }
                let mut sites = import_sites().lock().unwrap_or_else(|e| e.into_inner());
                let s = sites.entry(name).or_insert([0; 4]);
                // Open-interval charge: do not bump n (call still in flight).
                s[1] = s[1].saturating_add(ns);
                s[2] = s[2].max(ns);
                if import_is_wait(name) {
                    s[3] = s[3].saturating_add(ns);
                }
            }
            *slot = Some((now, name));
        }
    }
    if max_ns > 0 {
        TOTAL.max(Metric::ImportMax, max_ns);
    }
}

fn format_import_sites(rows: &[(&'static str, ImportSiteStats)]) -> String {
    rows.iter()
        .map(|(name, s)| {
            format!(
                "{name} n={} ms={:.1} max={:.1} wait={:.1}",
                s[0],
                s[1] as f64 / 1e6,
                s[2] as f64 / 1e6,
                s[3] as f64 / 1e6
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn take_import_site_lines() -> Option<String> {
    let mut sites = import_sites().lock().unwrap_or_else(|e| e.into_inner());
    if sites.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = sites.drain().collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
    rows.truncate(8);
    Some(format_import_sites(&rows))
}

/// Lifted code entered a host import (`import_call`).
pub fn guest_import_enter(name: &'static str) {
    if !enabled() || GUEST_DEPTH.get() == 0 {
        return;
    }
    let n = GUEST_IMPORT_DEPTH.get().saturating_add(1);
    GUEST_IMPORT_DEPTH.set(n);
    if n == 1 {
        start_import_open(name);
    }
    sync_guest_pure();
}

/// Matching leave for [`guest_import_enter`].
pub fn guest_import_leave(_name: &'static str) {
    if !enabled() {
        return;
    }
    let n = GUEST_IMPORT_DEPTH.get();
    if n == 0 {
        return;
    }
    if n == 1 {
        flush_import_open();
        if let Some(slot) = IMPORT_OPEN_SLOT.take() {
            let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
            if slot < open.len() {
                open[slot] = None;
            }
        }
    }
    GUEST_IMPORT_DEPTH.set(n - 1);
    sync_guest_pure();
}

/// C-callable enter for `librt` `import_call`.
pub unsafe extern "C" fn guest_import_enter_c() {
    guest_import_enter(current_import_name());
}

/// C-callable leave for [`guest_import_enter_c`].
pub unsafe extern "C" fn guest_import_leave_c() {
    guest_import_leave(current_import_name());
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

fn format_lock_sites(rows: &[(LockSiteKey, LockSiteStats)]) -> String {
    rows.iter()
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
        .collect::<Vec<_>>()
        .join("; ")
}

fn take_lock_site_lines() -> Option<(String, String)> {
    let mut sites = lock_sites().lock().unwrap_or_else(|e| e.into_inner());
    if sites.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = sites.drain().collect();
    let attributed: u64 = rows.iter().map(|(_, s)| s[0]).sum();
    let mut by_wait = rows.clone();
    by_wait.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
    by_wait.truncate(8);
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[0]));
    rows.truncate(8);
    let takes = format!("attributed={attributed}; {}", format_lock_sites(&rows));
    Some((format_lock_sites(&by_wait), takes))
}

/// Only called by an enabled completion handler. Metal timestamps are seconds in one
/// monotonic clock domain; failed buffers may report zero or unavailable intervals.
pub fn completed(
    stamp: &LatencyStamp,
    gpu_start: f64,
    gpu_end: f64,
    kernel_start: f64,
    kernel_end: f64,
) {
    TOTAL.add(Metric::CbsDone, 1);
    let commit = stamp.commit;
    if commit > 0.0 {
        IN_FLIGHT.fetch_sub(1, Relaxed);
        if gpu_start > 0.0 && gpu_end >= gpu_start {
            CBS.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push([commit, gpu_start, gpu_end]);
        }
    }
    let latency = nanos(stamp.started.elapsed());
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
    // Charge in-flight pure guest capped to this interval (else guest=0.0 on long-lived entries).
    charge_open_guest_pures(wall);
    // Same for outermost imports that span presents (long Wait/Sleep).
    charge_open_imports(wall);
    let snapshot = TOTAL.snapshot();
    INTERVAL.fetch_add(1, Relaxed);
    let wall_ms = wall.as_secs_f64() * 1e3;
    let idle = if idle_enabled() {
        idle_report()
    } else {
        String::new()
    };
    tracing::warn!("frame time: wall={wall_ms:.1}{snapshot}{idle}");
    if let Some((waits, takes)) = take_lock_site_lines() {
        tracing::warn!("frame lock waits: {waits}");
        tracing::warn!("frame lock takes: {takes}");
    }
    if let Some(imports) = take_import_site_lines() {
        tracing::warn!("frame imports: {imports}");
    }
    let guest = snapshot.values[Metric::Guest as usize] as f64 / 1e6;
    let guest_max = snapshot.values[Metric::GuestMax as usize] as f64 / 1e6;
    let guest_host = snapshot.values[Metric::GuestHost as usize] as f64 / 1e6;
    let lock_held = snapshot.values[Metric::LockHeld as usize] as f64 / 1e6;
    let lock_wait = snapshot.values[Metric::LockWait as usize] as f64 / 1e6;
    let fence_wait = snapshot.values[Metric::FenceWait as usize] as f64 / 1e6;
    let present = snapshot.values[Metric::Present as usize] as f64 / 1e6;
    let drawable = snapshot.values[Metric::Drawable as usize] as f64 / 1e6;
    let gpu = snapshot.values[Metric::Gpu as usize] as f64 / 1e6;
    let import = snapshot.values[Metric::Import as usize] as f64 / 1e6;
    let import_max = snapshot.values[Metric::ImportMax as usize] as f64 / 1e6;
    let import_wait = snapshot.values[Metric::ImportWait as usize] as f64 / 1e6;
    // guest = sum of pure guest CPU across threads (can exceed wall); guest_max = hottest thread.
    // guest_host overlaps lock_held. lock_wait is summed over threads.
    // import/import_wait are summed over threads (can exceed residual); import_max is hottest.
    let cpu = guest_max + lock_held;
    let residual = wall_ms - cpu;
    tracing::warn!(
        "frame account: guest={guest:.1} guest_max={guest_max:.1} guest_host={guest_host:.1} lock_held={lock_held:.1} \
         lock_wait={lock_wait:.1} fence_wait={fence_wait:.1} present={present:.1} drawable={drawable:.1} gpu={gpu:.1} \
         import={import:.1} import_max={import_max:.1} import_wait={import_wait:.1} \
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
        assert_eq!(snapshot.values[Metric::GpuIdle as usize], 0);
        let line = snapshot.to_string();
        assert!(line.contains(" lock_held=3.5"));
        assert!(line.contains(" submits=3 "));
        assert!(line.contains(" guest="));
        assert!(line.contains(" gpu_idle=0.0"));
        assert!(line.ends_with(" gpu_span=3.0"));
        let empty = counters.snapshot();
        assert_eq!(empty.values, [0; N]);
        assert_eq!(empty.gpu_span, 0);
        counters.gpu_range(20_000_000, 21_000_000);
        assert_eq!(counters.snapshot().gpu_span, 1_000_000);
    }

    #[test]
    fn gpu_idle_sums_gaps_between_command_buffers() {
        assert_eq!(gpu_idle_from_intervals(&[]), (0, 0));
        assert_eq!(gpu_idle_from_intervals(&[(1, 2)]), (0, 0));
        // 0-10, gap 5, 15-20, gap 10, 30-35 → idle 15 over 2 gaps
        let (idle, gaps) = gpu_idle_from_intervals(&[(15, 20), (0, 10), (30, 35)]);
        assert_eq!((idle, gaps), (15, 2));
        // Overlap merges: no idle
        assert_eq!(gpu_idle_from_intervals(&[(0, 10), (5, 12), (11, 15)]), (0, 0));
        let counters = Counters::new();
        counters.gpu_range(0, 10_000_000);
        counters.gpu_range(25_000_000, 30_000_000);
        let snap = counters.snapshot();
        assert_eq!(snap.values[Metric::GpuIdle as usize], 15_000_000);
        assert_eq!(snap.values[Metric::GpuIdleGaps as usize], 1);
        assert_eq!(snap.gpu_span, 30_000_000);
    }

    #[test]
    fn idle_gaps_are_split_into_waiting_for_the_cpu_and_the_gpus_own() {
        // [commit, start, end] in seconds, out of order as completion handlers report them.
        let mut cbs = [
            [0.009, 0.010, 0.012], // committed while the GPU was busy: 1 ms of its own wait
            [0.000, 0.001, 0.005],
            [0.004, 0.005, 0.009], // back to back with the first
            [0.020, 0.021, 0.022], // committed 8 ms after the GPU went idle: 8 starved, 1 own
            [0.020, 0.021, 0.0215], // overlaps the one before (another queue)
        ];
        let [busy, starved, sched, lat] = idle_split(&mut cbs);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(near(busy, 11.0), "{busy}");
        assert!(near(starved, 8.0), "{starved}");
        assert!(near(sched, 2.0), "{sched}");
        assert!(near(lat, 5.0), "{lat}");
        assert_eq!(idle_split(&mut []), [0.0; 4]);
    }

    #[test]
    fn submission_prep_timers_read_no_clock_and_stay_zero_with_tracing_off() {
        if enabled() {
            return; // Run with VICTORY_TRACE_FRAME_TIME set: nothing to check.
        }
        use Metric::*;
        let timed = [
            Segments,
            NoteWritten,
            Typed,
            Args,
            MoreRecords,
            Texbuf,
        ];
        for metric in timed {
            assert!(Timer::new(metric).started().is_none());
        }
        let table = Timer::counted(MemoryTable, MemoryTables);
        assert!(table.started().is_none());
        drop(table);
        for metric in timed.into_iter().chain([MemoryTable, MemoryTables]) {
            assert_eq!(TOTAL.values[metric as usize].load(Relaxed), 0);
        }
    }

    #[test]
    fn lock_site_wait_ranks_by_wait_time() {
        note_lock_site("a.rs", 1, Duration::from_millis(1), Duration::from_millis(2));
        note_lock_site("b.rs", 2, Duration::from_millis(5), Duration::from_millis(1));
        note_lock_site("a.rs", 1, Duration::from_millis(1), Duration::from_millis(1));
        let (waits, takes) = take_lock_site_lines().expect("sites");
        assert!(waits.starts_with("b.rs:2 "), "{waits}");
        assert!(waits.contains("a.rs:1 "), "{waits}");
        // a.rs:1 has n=2; b.rs:2 has n=1 → take-rank leads with a.
        assert!(takes.starts_with("attributed=3; a.rs:1 "), "{takes}");
        assert!(take_lock_site_lines().is_none());
    }

    fn guest_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reset_guest_metrics() {
        let _ = TOTAL.values[Metric::Guest as usize].swap(0, Relaxed);
        let _ = TOTAL.values[Metric::GuestMax as usize].swap(0, Relaxed);
        let _ = TOTAL.values[Metric::Guests as usize].swap(0, Relaxed);
        let _ = TOTAL.values[Metric::GuestHost as usize].swap(0, Relaxed);
    }

    fn force_frame_time_on() {
        // Must set the env before the first enabled() in the process (OnceLock).
        // SAFETY: test-only.
        unsafe { std::env::set_var("VICTORY_TRACE_FRAME_TIME", "1") };
        let _ = ORIGIN.set(Instant::now());
        assert!(enabled(), "frame-time switch must be on for guest tests");
    }

    fn clear_open_slot() {
        flush_guest_pure();
        if let Some(slot) = GUEST_OPEN_SLOT.take() {
            let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
            if slot < open.len() {
                open[slot] = None;
            }
        }
        flush_import_open();
        if let Some(slot) = IMPORT_OPEN_SLOT.take() {
            let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
            if slot < open.len() {
                open[slot] = None;
            }
        }
        let _ = import_sites().lock().unwrap_or_else(|e| e.into_inner()).drain();
        GUEST_DEPTH.set(0);
        GUEST_HOST_DEPTH.set(0);
        GUEST_IMPORT_DEPTH.set(0);
    }

    #[test]
    fn charge_open_guest_pures_moves_in_flight_time_into_guest() {
        let _lock = guest_test_lock();
        clear_open_slot();
        reset_guest_metrics();
        start_guest_pure();
        std::thread::sleep(Duration::from_millis(5));
        let before = TOTAL.values[Metric::Guest as usize].load(Relaxed);
        charge_open_guest_pures(Duration::from_millis(100));
        let after = TOTAL.values[Metric::Guest as usize].load(Relaxed);
        let got = after.saturating_sub(before);
        assert!(
            got >= 4_000_000,
            "expected ≥4ms charged, got {got} ns (before={before} after={after})"
        );
        let max = TOTAL.values[Metric::GuestMax as usize].load(Relaxed);
        assert!(max >= 4_000_000, "guest_max {max}");
        start_guest_pure();
        std::thread::sleep(Duration::from_millis(5));
        reset_guest_metrics();
        charge_open_guest_pures(Duration::from_millis(1));
        let capped = TOTAL.values[Metric::Guest as usize].load(Relaxed);
        assert!(
            capped <= 1_500_000,
            "expected cap ~1ms, got {capped} ns"
        );
        clear_open_slot();
        reset_guest_metrics();
    }

    #[test]
    fn open_guest_entry_without_leave_is_detected() {
        let _lock = guest_test_lock();
        force_frame_time_on();
        clear_open_slot();
        assert_eq!(guest_depth(), 0, "precondition: no open guest");
        guest_enter();
        assert!(
            guest_depth() > 0,
            "guest entry left open: depth must be > 0 after enter"
        );
        guest_leave();
        assert_eq!(guest_depth(), 0, "leave must close the entry");
        reset_guest_metrics();
    }

    #[test]
    fn guest_max_does_not_echo_wall_while_paused_in_import() {
        let _lock = guest_test_lock();
        force_frame_time_on();
        clear_open_slot();
        reset_guest_metrics();
        guest_enter();
        guest_import_enter("WaitForSingleObject");
        std::thread::sleep(Duration::from_millis(8));
        charge_open_guest_pures(Duration::from_millis(8));
        let max = TOTAL.values[Metric::GuestMax as usize].load(Relaxed);
        let sum = TOTAL.values[Metric::Guest as usize].load(Relaxed);
        assert!(
            max < 2_000_000 && sum < 2_000_000,
            "paused open guest must not charge ~wall; guest_max={max} guest={sum}"
        );
        guest_import_leave("WaitForSingleObject");
        guest_leave();
        clear_open_slot();
        reset_guest_metrics();
    }

    #[test]
    fn import_wait_ranks_and_charges_open_interval() {
        let _lock = guest_test_lock();
        force_frame_time_on();
        clear_open_slot();
        let _ = TOTAL.values[Metric::Import as usize].swap(0, Relaxed);
        let _ = TOTAL.values[Metric::ImportMax as usize].swap(0, Relaxed);
        let _ = TOTAL.values[Metric::ImportWait as usize].swap(0, Relaxed);
        let _ = TOTAL.values[Metric::Imports as usize].swap(0, Relaxed);
        guest_enter();
        guest_import_enter("WaitForSingleObject");
        std::thread::sleep(Duration::from_millis(5));
        charge_open_imports(Duration::from_millis(100));
        let import = TOTAL.values[Metric::Import as usize].load(Relaxed);
        let wait = TOTAL.values[Metric::ImportWait as usize].load(Relaxed);
        let max = TOTAL.values[Metric::ImportMax as usize].load(Relaxed);
        assert!(
            import >= 4_000_000 && wait >= 4_000_000 && max >= 4_000_000,
            "open wait import must charge; import={import} wait={wait} max={max}"
        );
        guest_import_leave("WaitForSingleObject");
        guest_import_enter("QueryPerformanceCounter");
        std::thread::sleep(Duration::from_millis(1));
        guest_import_leave("QueryPerformanceCounter");
        let line = take_import_site_lines().expect("sites");
        assert!(
            line.starts_with("WaitForSingleObject "),
            "wait should rank first: {line}"
        );
        assert!(line.contains("QueryPerformanceCounter "), "{line}");
        guest_leave();
        clear_open_slot();
        reset_guest_metrics();
    }
}
