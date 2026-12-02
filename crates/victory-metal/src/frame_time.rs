//! Optional native-host wall-time accounting. Durations are inclusive, attributed when a
//! scope ends; GPU work is attributed when its completion handler runs.
//! `VICTORY_TRACE_FRAME_TIME=1` uses per-thread plain counters (Present sums); `=legacy` is the
//! old global-mutex path; `=check` runs both and fails closed on mismatch.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

static ORIGIN: OnceLock<Instant> = OnceLock::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    /// Per-thread plain counters; Present sums (default for `=1`).
    Tls,
    /// Pre-TLS global mutex open-slot path.
    Legacy,
    /// TLS publishes; legacy also updated; Present compares and fails closed on mismatch.
    Check,
}

#[cfg(test)]
static TEST_MODE: AtomicU64 = AtomicU64::new(0); // 0 = use env; else Mode discriminant+1

fn mode() -> Mode {
    #[cfg(test)]
    {
        match TEST_MODE.load(Relaxed) {
            1 => return Mode::Off,
            2 => return Mode::Tls,
            3 => return Mode::Legacy,
            4 => return Mode::Check,
            _ => {}
        }
    }
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| {
        let m = match std::env::var("VICTORY_TRACE_FRAME_TIME").ok().as_deref() {
            None | Some("" | "0") => Mode::Off,
            Some("legacy") => Mode::Legacy,
            Some("check") => Mode::Check,
            Some(_) => Mode::Tls,
        };
        if m != Mode::Off {
            let _ = ORIGIN.set(Instant::now());
        }
        m
    })
}

#[inline]
pub fn enabled() -> bool {
    mode() != Mode::Off
}

#[inline]
fn use_tls() -> bool {
    matches!(mode(), Mode::Tls | Mode::Check)
}

#[inline]
fn use_legacy() -> bool {
    matches!(mode(), Mode::Legacy | Mode::Check)
}

/// Draws since last Present when [`frame_pace_enabled`]; used by [`pace`].
static PACE_DRAWS: AtomicU64 = AtomicU64::new(0);

fn frame_pace_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_FRAME_PACE").as_deref(), Ok("1")))
}

/// Opt-in (`VICTORY_FRAME_PACE=1`) lock-free line every 64 presents for band-gating.
#[inline]
pub fn pace(frame: u64) {
    if !frame_pace_enabled() {
        return;
    }
    let draws = PACE_DRAWS.swap(0, Relaxed);
    if frame != 0 && frame.is_multiple_of(64) {
        tracing::info!(frame, draws, "frame pace");
    }
}

#[cfg(target_os = "macos")]
#[inline]
fn ticks_now() -> u64 {
    // SAFETY: mach_absolute_time is always safe to call.
    #[allow(deprecated)]
    unsafe {
        libc::mach_absolute_time()
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
fn ticks_now() -> u64 {
    Instant::now()
        .duration_since(*ORIGIN.get_or_init(Instant::now))
        .as_nanos()
        .min(u128::from(u64::MAX)) as u64
}

#[cfg(target_os = "macos")]
fn ticks_to_ns(ticks: u64) -> u64 {
    static TB: OnceLock<(u64, u64)> = OnceLock::new();
    let &(num, den) = TB.get_or_init(|| {
        #[allow(deprecated)]
        {
            let mut info = libc::mach_timebase_info_data_t { numer: 0, denom: 0 };
            // SAFETY: out-param info is valid.
            unsafe { libc::mach_timebase_info(&mut info) };
            (u64::from(info.numer), u64::from(info.denom).max(1))
        }
    });
    ticks.saturating_mul(num) / den
}

#[cfg(not(target_os = "macos"))]
fn ticks_to_ns(ticks: u64) -> u64 {
    ticks
}

#[cfg(test)]
static HOT_LOCK_TAKES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
fn note_hot_lock() {
    HOT_LOCK_TAKES.fetch_add(1, Relaxed);
}

#[cfg(not(test))]
#[inline]
fn note_hot_lock() {}

/// Test hook: hot-path mutex takes since last reset (legacy open-slot locks only).
#[cfg(test)]
pub fn hot_lock_takes() -> u64 {
    HOT_LOCK_TAKES.load(Relaxed)
}

#[cfg(test)]
pub fn reset_hot_lock_takes() {
    HOT_LOCK_TAKES.store(0, Relaxed);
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
    SubmitReexec => ("submit_reexec", Count),
    SubmitQueueDepth => ("submit_queue_depth", Count),
    SubmitBusy => ("submit_busy", Ms),
    SubmitEnqueue => ("submit_enqueue", Ms),
    OrderWait => ("order_wait", Ms),
    SyncProbe => ("sync_probe", Ms),
    ProbeReads => ("probe_reads", Count),
    ProbeStale => ("probe_stale", Count),
    SyncPrepare => ("sync_prepare", Ms),
    SyncUpload => ("sync_upload", Ms),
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
    EntriesPageLiveMismatch => ("entries_page_live_mismatch", Count),
    NoteWrittenMemoMismatch => ("note_written_memo_mismatch", Count),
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
    DirtyCandidates => ("dirty_candidates", Ms),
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
    PageMap => ("page_map", Ms),
    TextureCensus => ("texture_census", Ms),

    MoreRecords => ("more_records", Ms),
    Texbuf => ("texbuf", Ms),
    InlineCompiles => ("inline_compiles", Count),
    InlineCompileWait => ("inline_compile_wait", Ms),
    SubmitTitleTakes => ("submit_title_takes", Count),
    SubmitTitleMs => ("submit_title_ms", Ms),
    // Presenting-thread four-way split (filled at report from that thread's TLS).
    PresentThreadGuest => ("present_thread_guest_ms", Ms),
    PresentThreadHost => ("present_thread_host_ms", Ms),
    PresentThreadTitleWait => ("present_thread_title_wait_ms", Ms),
    PresentThreadBlocked => ("present_thread_blocked_ms", Ms),
    EncodeWorkers => ("encode_workers", Count),
    EncodePieces => ("encode_pieces", Count),
    EncodeCbs => ("encode_cbs", Count),
    EncodeFails => ("encode_fails", Count),
    ZeroCopyTextures => ("zero_copy_textures", Count),
    ZeroCopyBytes => ("zero_copy_bytes", Count),
    ZeroCopyChecked => ("zero_copy_checked", Count),
    ZeroCopyDifferences => ("zero_copy_differences", Count),
    ZeroCopyCheckSkipped => ("zero_copy_check_skipped", Count),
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
    if matches!(metric, Metric::Draws) && frame_pace_enabled() {
        PACE_DRAWS.fetch_add(n, Relaxed);
    }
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
    let wait_ns = nanos(held.duration_since(waiting));
    if use_tls() {
        with_tls(|s| {
            let a = unsafe { &mut *s.accum.get() };
            a.lock_wait_ns = a.lock_wait_ns.saturating_add(wait_ns);
            a.lock_takes = a.lock_takes.saturating_add(1);
        });
        guest_host_enter_tls();
    }
    if use_legacy() {
        TOTAL.add(Metric::LockWait, wait_ns);
        TOTAL.add(Metric::LockTakes, 1);
        guest_host_enter_legacy();
    }
    held
}

/// Called immediately before the TITLE guard unlocks.
pub fn lock_released(held: Instant, kind: Metric) {
    let ns = nanos(held.elapsed());
    if use_tls() {
        with_tls(|s| {
            let a = unsafe { &mut *s.accum.get() };
            a.lock_held_ns = a.lock_held_ns.saturating_add(ns);
            a.lock_max_hold_ns = a.lock_max_hold_ns.max(ns);
            if let Some(i) = hold_index(kind) {
                a.hold_ns[i] = a.hold_ns[i].saturating_add(ns);
            }
        });
        guest_host_leave_tls(ns);
    }
    if use_legacy() {
        TOTAL.add(Metric::LockHeld, ns);
        TOTAL.add(kind, ns);
        TOTAL.max(Metric::LockMaxHold, ns);
        guest_host_leave_legacy(ns);
    }
}

fn hold_index(kind: Metric) -> Option<usize> {
    Some(match kind {
        Metric::HoldSubmit => 0,
        Metric::HoldSync => 1,
        Metric::HoldTimer => 2,
        Metric::HoldList => 3,
        Metric::HoldMirror => 4,
        Metric::HoldFence => 5,
        Metric::HoldResource => 6,
        Metric::HoldOther => 7,
        _ => return None,
    })
}

fn hold_metric(i: usize) -> Metric {
    match i {
        0 => Metric::HoldSubmit,
        1 => Metric::HoldSync,
        2 => Metric::HoldTimer,
        3 => Metric::HoldList,
        4 => Metric::HoldMirror,
        5 => Metric::HoldFence,
        6 => Metric::HoldResource,
        _ => Metric::HoldOther,
    }
}

type LockSiteKey = (&'static str, u32);
type LockSiteStats = [u64; 4]; // takes, wait_ns, hold_ns, wait_max_ns
type ImportSiteStats = [u64; 4]; // n, sum_ns, max_ns, wait_ns

#[derive(Default, Clone)]
struct Accum {
    guest_ns: u64,
    guest_max_ns: u64,
    guests: u64,
    guest_host_ns: u64,
    import_ns: u64,
    import_max_ns: u64,
    import_wait_ns: u64,
    imports: u64,
    lock_wait_ns: u64,
    lock_held_ns: u64,
    lock_takes: u64,
    lock_max_hold_ns: u64,
    hold_ns: [u64; 8],
}

impl Accum {
    fn add_from(&mut self, o: &Accum) {
        self.guest_ns = self.guest_ns.saturating_add(o.guest_ns);
        self.guest_max_ns = self.guest_max_ns.max(o.guest_max_ns);
        self.guests = self.guests.saturating_add(o.guests);
        self.guest_host_ns = self.guest_host_ns.saturating_add(o.guest_host_ns);
        self.import_ns = self.import_ns.saturating_add(o.import_ns);
        self.import_max_ns = self.import_max_ns.max(o.import_max_ns);
        self.import_wait_ns = self.import_wait_ns.saturating_add(o.import_wait_ns);
        self.imports = self.imports.saturating_add(o.imports);
        self.lock_wait_ns = self.lock_wait_ns.saturating_add(o.lock_wait_ns);
        self.lock_held_ns = self.lock_held_ns.saturating_add(o.lock_held_ns);
        self.lock_takes = self.lock_takes.saturating_add(o.lock_takes);
        self.lock_max_hold_ns = self.lock_max_hold_ns.max(o.lock_max_hold_ns);
        for i in 0..8 {
            self.hold_ns[i] = self.hold_ns[i].saturating_add(o.hold_ns[i]);
        }
    }

    fn take(&mut self) -> Accum {
        let out = self.clone();
        *self = Accum::default();
        out
    }
}

/// Per-thread slot: owner writes plain fields; Present sums under the registry lock (approx).
struct ThreadSlot {
    accum: UnsafeCell<Accum>,
    guest_pure_start: UnsafeCell<u64>,
    import_start: UnsafeCell<u64>,
    import_name: UnsafeCell<&'static str>,
    guest_depth: UnsafeCell<u32>,
    guest_host_depth: UnsafeCell<u32>,
    guest_import_depth: UnsafeCell<u32>,
    import_sites: UnsafeCell<HashMap<&'static str, ImportSiteStats>>,
    lock_sites: UnsafeCell<HashMap<LockSiteKey, LockSiteStats>>,
}

// SAFETY: only the owning thread writes; Present reads for an approximate drain.
unsafe impl Send for ThreadSlot {}
unsafe impl Sync for ThreadSlot {}

impl ThreadSlot {
    fn new() -> Self {
        Self {
            accum: UnsafeCell::new(Accum::default()),
            guest_pure_start: UnsafeCell::new(0),
            import_start: UnsafeCell::new(0),
            import_name: UnsafeCell::new("?"),
            guest_depth: UnsafeCell::new(0),
            guest_host_depth: UnsafeCell::new(0),
            guest_import_depth: UnsafeCell::new(0),
            import_sites: UnsafeCell::new(HashMap::new()),
            lock_sites: UnsafeCell::new(HashMap::new()),
        }
    }
}

struct Registry {
    live: Vec<Arc<ThreadSlot>>,
    folded: Accum,
    folded_import_sites: HashMap<&'static str, ImportSiteStats>,
    folded_lock_sites: HashMap<LockSiteKey, LockSiteStats>,
}

fn registry() -> &'static Mutex<Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(|| {
        Mutex::new(Registry {
            live: Vec::new(),
            folded: Accum::default(),
            folded_import_sites: HashMap::new(),
            folded_lock_sites: HashMap::new(),
        })
    })
}

struct TlsGuard(Arc<ThreadSlot>);

impl Drop for TlsGuard {
    fn drop(&mut self) {
        let slot = &self.0;
        flush_guest_pure_tls(slot);
        flush_import_open_tls(slot);
        let taken = unsafe { (*slot.accum.get()).take() };
        let imports = unsafe { std::mem::take(&mut *slot.import_sites.get()) };
        let locks = unsafe { std::mem::take(&mut *slot.lock_sites.get()) };
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        reg.live.retain(|s| !Arc::ptr_eq(s, slot));
        reg.folded.add_from(&taken);
        merge_import_sites(&mut reg.folded_import_sites, imports);
        merge_lock_sites(&mut reg.folded_lock_sites, locks);
    }
}

thread_local! {
    static TLS_GUARD: RefCell<Option<TlsGuard>> = const { RefCell::new(None) };
    // Legacy-only open-slot indices (global Vec under mutex).
    static GUEST_OPEN_SLOT: Cell<Option<usize>> = const { Cell::new(None) };
    static IMPORT_OPEN_SLOT: Cell<Option<usize>> = const { Cell::new(None) };
    // Legacy nesting (TLS path uses ThreadSlot depths).
    static GUEST_DEPTH: Cell<u32> = const { Cell::new(0) };
    static GUEST_HOST_DEPTH: Cell<u32> = const { Cell::new(0) };
    static GUEST_IMPORT_DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn with_tls<R>(f: impl FnOnce(&ThreadSlot) -> R) -> R {
    TLS_GUARD.with(|g| {
        if g.borrow().is_none() {
            let slot = Arc::new(ThreadSlot::new());
            registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .live
                .push(Arc::clone(&slot));
            *g.borrow_mut() = Some(TlsGuard(slot));
        }
        let guard = g.borrow();
        f(&guard.as_ref().expect("tls registered").0)
    })
}

fn current_tls() -> Option<Arc<ThreadSlot>> {
    TLS_GUARD.with(|g| g.borrow().as_ref().map(|t| Arc::clone(&t.0)))
}

// --- TLS guest clocks (no mutex) -----------------------------------------------------------

fn guest_pure_should_run_tls(s: &ThreadSlot) -> bool {
    unsafe {
        *s.guest_depth.get() > 0
            && *s.guest_host_depth.get() == 0
            && *s.guest_import_depth.get() == 0
    }
}

fn start_guest_pure_tls(s: &ThreadSlot) {
    unsafe {
        *s.guest_pure_start.get() = ticks_now();
    }
}

fn flush_guest_pure_tls(s: &ThreadSlot) {
    unsafe {
        let start = *s.guest_pure_start.get();
        if start == 0 {
            return;
        }
        *s.guest_pure_start.get() = 0;
        let ns = ticks_to_ns(ticks_now().saturating_sub(start));
        let a = &mut *s.accum.get();
        a.guest_ns = a.guest_ns.saturating_add(ns);
        a.guest_max_ns = a.guest_max_ns.max(ns);
    }
}

fn sync_guest_pure_tls(s: &ThreadSlot) {
    if guest_pure_should_run_tls(s) {
        let running = unsafe { *s.guest_pure_start.get() != 0 };
        if !running {
            start_guest_pure_tls(s);
        }
    } else {
        flush_guest_pure_tls(s);
    }
}

fn guest_host_enter_tls() {
    with_tls(|s| {
        let depth = unsafe { *s.guest_depth.get() };
        if depth == 0 {
            return;
        }
        unsafe {
            let h = s.guest_host_depth.get();
            *h = (*h).saturating_add(1);
        }
        sync_guest_pure_tls(s);
    });
}

fn guest_host_leave_tls(hold_ns: u64) {
    with_tls(|s| {
        unsafe {
            let h = s.guest_host_depth.get();
            let n = *h;
            if n == 0 {
                return;
            }
            if n == 1 {
                let a = &mut *s.accum.get();
                a.guest_host_ns = a.guest_host_ns.saturating_add(hold_ns);
            }
            *h = n - 1;
        }
        sync_guest_pure_tls(s);
    });
}

// --- Legacy guest clocks (global mutex; hot-path locks counted) -----------------------------

fn open_guest_pure() -> &'static Mutex<Vec<Option<Instant>>> {
    static OPEN: OnceLock<Mutex<Vec<Option<Instant>>>> = OnceLock::new();
    OPEN.get_or_init(|| Mutex::new(Vec::new()))
}

fn guest_pure_should_run_legacy() -> bool {
    GUEST_DEPTH.get() > 0 && GUEST_HOST_DEPTH.get() == 0 && GUEST_IMPORT_DEPTH.get() == 0
}

fn start_guest_pure_legacy() {
    let now = Instant::now();
    note_hot_lock();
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

fn flush_guest_pure_legacy() {
    let Some(slot) = GUEST_OPEN_SLOT.get() else {
        return;
    };
    note_hot_lock();
    let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(started) = open[slot].take() {
        let ns = nanos(started.elapsed());
        TOTAL.add(Metric::Guest, ns);
        TOTAL.max(Metric::GuestMax, ns);
    }
}

fn sync_guest_pure_legacy() {
    if guest_pure_should_run_legacy() {
        let running = GUEST_OPEN_SLOT.get().is_some_and(|slot| {
            note_hot_lock();
            let open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
            open.get(slot).and_then(|e| e.as_ref()).is_some()
        });
        if !running {
            start_guest_pure_legacy();
        }
    } else {
        flush_guest_pure_legacy();
    }
}

fn charge_open_guest_pures_legacy(since_last: Duration) {
    let now = Instant::now();
    let cap = nanos(since_last);
    note_hot_lock();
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

fn guest_host_enter_legacy() {
    if GUEST_DEPTH.get() == 0 {
        return;
    }
    GUEST_HOST_DEPTH.with(|h| {
        h.set(h.get().saturating_add(1));
    });
    sync_guest_pure_legacy();
}

fn guest_host_leave_legacy(hold_ns: u64) {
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
    sync_guest_pure_legacy();
}

/// This thread's outermost guest nesting depth (0 = no open entry).
pub fn guest_depth() -> u32 {
    if use_tls() {
        return current_tls()
            .map(|s| unsafe { *s.guest_depth.get() })
            .unwrap_or(0);
    }
    GUEST_DEPTH.get()
}

/// Outermost entry into lifted title code (`rt_call_guest` / bridge `call_win64`).
pub fn guest_enter() {
    if !enabled() {
        return;
    }
    if use_tls() {
        with_tls(|s| {
            unsafe {
                let d = s.guest_depth.get();
                let n = (*d).saturating_add(1);
                *d = n;
                if n == 1 {
                    (*s.accum.get()).guests = (*s.accum.get()).guests.saturating_add(1);
                }
            }
            sync_guest_pure_tls(s);
        });
    }
    if use_legacy() {
        GUEST_DEPTH.with(|d| {
            let n = d.get().saturating_add(1);
            d.set(n);
            if n == 1 {
                TOTAL.add(Metric::Guests, 1);
            }
        });
        sync_guest_pure_legacy();
    }
}

/// Matching leave for [`guest_enter`].
pub fn guest_leave() {
    if !enabled() {
        return;
    }
    if use_tls() {
        with_tls(|s| {
            unsafe {
                let d = s.guest_depth.get();
                let n = *d;
                if n == 0 {
                    return;
                }
                if n == 1 {
                    flush_guest_pure_tls(s);
                    *s.guest_pure_start.get() = 0;
                }
                *d = n - 1;
            }
            if unsafe { *s.guest_depth.get() } > 0 {
                sync_guest_pure_tls(s);
            }
        });
    }
    if use_legacy() {
        GUEST_DEPTH.with(|d| {
            let n = d.get();
            if n == 0 {
                return;
            }
            if n == 1 {
                flush_guest_pure_legacy();
                if let Some(slot) = GUEST_OPEN_SLOT.take() {
                    note_hot_lock();
                    let mut open = open_guest_pure().lock().unwrap_or_else(|e| e.into_inner());
                    if slot < open.len() {
                        open[slot] = None;
                    }
                }
            }
            d.set(n - 1);
        });
        if GUEST_DEPTH.get() > 0 {
            sync_guest_pure_legacy();
        }
    }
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

fn import_sites_legacy() -> &'static Mutex<HashMap<&'static str, ImportSiteStats>> {
    static SITES: OnceLock<Mutex<HashMap<&'static str, ImportSiteStats>>> = OnceLock::new();
    SITES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn bump_import_site(map: &mut HashMap<&'static str, ImportSiteStats>, name: &'static str, ns: u64, wait: bool, count: bool) {
    let s = map.entry(name).or_insert([0; 4]);
    if count {
        s[0] = s[0].saturating_add(1);
    }
    s[1] = s[1].saturating_add(ns);
    s[2] = s[2].max(ns);
    if wait {
        s[3] = s[3].saturating_add(ns);
    }
}

fn merge_import_sites(dst: &mut HashMap<&'static str, ImportSiteStats>, src: HashMap<&'static str, ImportSiteStats>) {
    for (name, s) in src {
        let d = dst.entry(name).or_insert([0; 4]);
        d[0] = d[0].saturating_add(s[0]);
        d[1] = d[1].saturating_add(s[1]);
        d[2] = d[2].max(s[2]);
        d[3] = d[3].saturating_add(s[3]);
    }
}

fn merge_lock_sites(dst: &mut HashMap<LockSiteKey, LockSiteStats>, src: HashMap<LockSiteKey, LockSiteStats>) {
    for (k, s) in src {
        let d = dst.entry(k).or_insert([0; 4]);
        d[0] = d[0].saturating_add(s[0]);
        d[1] = d[1].saturating_add(s[1]);
        d[2] = d[2].saturating_add(s[2]);
        d[3] = d[3].max(s[3]);
    }
}

fn charge_import_ns_tls(s: &ThreadSlot, name: &'static str, ns: u64) {
    if ns == 0 {
        return;
    }
    let wait = import_is_wait(name);
    unsafe {
        let a = &mut *s.accum.get();
        a.import_ns = a.import_ns.saturating_add(ns);
        a.import_max_ns = a.import_max_ns.max(ns);
        a.imports = a.imports.saturating_add(1);
        if wait {
            a.import_wait_ns = a.import_wait_ns.saturating_add(ns);
        }
    }
    unsafe {
        bump_import_site(&mut *s.import_sites.get(), name, ns, wait, true);
    }
}

fn start_import_open_tls(s: &ThreadSlot, name: &'static str) {
    unsafe {
        *s.import_start.get() = ticks_now();
        *s.import_name.get() = name;
    }
}

fn flush_import_open_tls(s: &ThreadSlot) {
    unsafe {
        let start = *s.import_start.get();
        if start == 0 {
            return;
        }
        let name = *s.import_name.get();
        *s.import_start.get() = 0;
        let ns = ticks_to_ns(ticks_now().saturating_sub(start));
        charge_import_ns_tls(s, name, ns);
    }
}

fn charge_import_ns_legacy(name: &'static str, ns: u64) {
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
    note_hot_lock();
    let mut sites = import_sites_legacy().lock().unwrap_or_else(|e| e.into_inner());
    bump_import_site(&mut sites, name, ns, wait, true);
}

fn start_import_open_legacy(name: &'static str) {
    let now = Instant::now();
    note_hot_lock();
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

fn flush_import_open_legacy() {
    let Some(slot) = IMPORT_OPEN_SLOT.get() else {
        return;
    };
    note_hot_lock();
    let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((started, name)) = open[slot].take() {
        charge_import_ns_legacy(name, nanos(started.elapsed()));
    }
}

fn charge_open_imports_legacy(since_last: Duration) {
    let now = Instant::now();
    let cap = nanos(since_last);
    note_hot_lock();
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
                note_hot_lock();
                let mut sites = import_sites_legacy().lock().unwrap_or_else(|e| e.into_inner());
                bump_import_site(&mut sites, name, ns, import_is_wait(name), false);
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
    let mut sites: HashMap<&'static str, ImportSiteStats> = HashMap::new();
    if use_tls() {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        merge_import_sites(&mut sites, std::mem::take(&mut reg.folded_import_sites));
        for slot in &reg.live {
            unsafe {
                merge_import_sites(&mut sites, std::mem::take(&mut *slot.import_sites.get()));
            }
        }
    }
    if use_legacy() {
        let mut legacy = import_sites_legacy().lock().unwrap_or_else(|e| e.into_inner());
        merge_import_sites(&mut sites, std::mem::take(&mut *legacy));
    }
    if sites.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = sites.into_iter().collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
    rows.truncate(8);
    Some(format_import_sites(&rows))
}

/// Lifted code entered a host import (`import_call`).
pub fn guest_import_enter(name: &'static str) {
    if !enabled() {
        return;
    }
    if use_tls() {
        with_tls(|s| {
            let depth = unsafe { *s.guest_depth.get() };
            if depth == 0 {
                return;
            }
            unsafe {
                let d = s.guest_import_depth.get();
                let n = (*d).saturating_add(1);
                *d = n;
                if n == 1 {
                    start_import_open_tls(s, name);
                }
            }
            sync_guest_pure_tls(s);
        });
    }
    if use_legacy() {
        if GUEST_DEPTH.get() == 0 {
            return;
        }
        let n = GUEST_IMPORT_DEPTH.get().saturating_add(1);
        GUEST_IMPORT_DEPTH.set(n);
        if n == 1 {
            start_import_open_legacy(name);
        }
        sync_guest_pure_legacy();
    }
}

/// Matching leave for [`guest_import_enter`].
pub fn guest_import_leave(_name: &'static str) {
    if !enabled() {
        return;
    }
    if use_tls() {
        with_tls(|s| {
            unsafe {
                let d = s.guest_import_depth.get();
                let n = *d;
                if n == 0 {
                    return;
                }
                if n == 1 {
                    flush_import_open_tls(s);
                }
                *d = n - 1;
            }
            sync_guest_pure_tls(s);
        });
    }
    if use_legacy() {
        let n = GUEST_IMPORT_DEPTH.get();
        if n == 0 {
            return;
        }
        if n == 1 {
            flush_import_open_legacy();
            if let Some(slot) = IMPORT_OPEN_SLOT.take() {
                note_hot_lock();
                let mut open = open_imports().lock().unwrap_or_else(|e| e.into_inner());
                if slot < open.len() {
                    open[slot] = None;
                }
            }
        }
        GUEST_IMPORT_DEPTH.set(n - 1);
        sync_guest_pure_legacy();
    }
}

/// C-callable enter for `librt` `import_call`.
pub unsafe extern "C" fn guest_import_enter_c() {
    guest_import_enter(current_import_name());
}

/// C-callable leave for [`guest_import_enter_c`].
pub unsafe extern "C" fn guest_import_leave_c() {
    guest_import_leave(current_import_name());
}

fn lock_sites_legacy() -> &'static Mutex<HashMap<LockSiteKey, LockSiteStats>> {
    static SITES: OnceLock<Mutex<HashMap<LockSiteKey, LockSiteStats>>> = OnceLock::new();
    SITES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// One TITLE acquire at `file:line` (wait before the lock, hold after). Caller gates on [`enabled`].
pub fn note_lock_site(file: &'static str, line: u32, wait: Duration, hold: Duration) {
    let wait_ns = nanos(wait);
    let hold_ns = nanos(hold);
    if use_tls() {
        with_tls(|slot| unsafe {
            let sites = &mut *slot.lock_sites.get();
            let s = sites.entry((file, line)).or_insert([0; 4]);
            s[0] = s[0].saturating_add(1);
            s[1] = s[1].saturating_add(wait_ns);
            s[2] = s[2].saturating_add(hold_ns);
            s[3] = s[3].max(wait_ns);
        });
    }
    if use_legacy() {
        let mut sites = lock_sites_legacy().lock().unwrap_or_else(|e| e.into_inner());
        let s = sites.entry((file, line)).or_insert([0; 4]);
        s[0] = s[0].saturating_add(1);
        s[1] = s[1].saturating_add(wait_ns);
        s[2] = s[2].saturating_add(hold_ns);
        s[3] = s[3].max(wait_ns);
    }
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
    let mut sites: HashMap<LockSiteKey, LockSiteStats> = HashMap::new();
    if use_tls() {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        merge_lock_sites(&mut sites, std::mem::take(&mut reg.folded_lock_sites));
        for slot in &reg.live {
            unsafe {
                merge_lock_sites(&mut sites, std::mem::take(&mut *slot.lock_sites.get()));
            }
        }
    }
    if use_legacy() {
        let mut legacy = lock_sites_legacy().lock().unwrap_or_else(|e| e.into_inner());
        merge_lock_sites(&mut sites, std::mem::take(&mut *legacy));
    }
    if sites.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = sites.into_iter().collect();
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
    pub cmds: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub passes_compute: u64,
    pub passes_render: u64,
    pub passes_blit: u64,
    pub passes_clear: u64,
}

fn charge_open_tls(slot: &ThreadSlot, cap_ns: u64, now_ticks: u64) {
    unsafe {
        let start = *slot.guest_pure_start.get();
        if start != 0 {
            let ns = ticks_to_ns(now_ticks.saturating_sub(start)).min(cap_ns);
            let a = &mut *slot.accum.get();
            a.guest_ns = a.guest_ns.saturating_add(ns);
            a.guest_max_ns = a.guest_max_ns.max(ns);
            *slot.guest_pure_start.get() = now_ticks;
        }
        let start = *slot.import_start.get();
        if start != 0 {
            let name = *slot.import_name.get();
            let ns = ticks_to_ns(now_ticks.saturating_sub(start)).min(cap_ns);
            if ns > 0 {
                let wait = import_is_wait(name);
                let a = &mut *slot.accum.get();
                a.import_ns = a.import_ns.saturating_add(ns);
                a.import_max_ns = a.import_max_ns.max(ns);
                if wait {
                    a.import_wait_ns = a.import_wait_ns.saturating_add(ns);
                }
                bump_import_site(&mut *slot.import_sites.get(), name, ns, wait, false);
            }
            *slot.import_start.get() = now_ticks;
        }
    }
}

fn drain_tls(cap_ns: u64) -> (Accum, Accum) {
    let now_ticks = ticks_now();
    let present = current_tls();
    let mut sum = Accum::default();
    let mut present_acc = Accum::default();
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    sum.add_from(&reg.folded.take());
    for slot in &reg.live {
        charge_open_tls(slot, cap_ns, now_ticks);
        let taken = unsafe { (*slot.accum.get()).take() };
        if present.as_ref().is_some_and(|p| Arc::ptr_eq(p, slot)) {
            present_acc.add_from(&taken);
        }
        sum.add_from(&taken);
    }
    (sum, present_acc)
}

fn apply_accum(snap: &mut Snapshot, a: &Accum) {
    snap.values[Metric::Guest as usize] = a.guest_ns;
    snap.values[Metric::GuestMax as usize] = a.guest_max_ns;
    snap.values[Metric::Guests as usize] = a.guests;
    snap.values[Metric::GuestHost as usize] = a.guest_host_ns;
    snap.values[Metric::Import as usize] = a.import_ns;
    snap.values[Metric::ImportMax as usize] = a.import_max_ns;
    snap.values[Metric::ImportWait as usize] = a.import_wait_ns;
    snap.values[Metric::Imports as usize] = a.imports;
    snap.values[Metric::LockWait as usize] = a.lock_wait_ns;
    snap.values[Metric::LockHeld as usize] = a.lock_held_ns;
    snap.values[Metric::LockTakes as usize] = a.lock_takes;
    snap.values[Metric::LockMaxHold as usize] = a.lock_max_hold_ns;
    for i in 0..8 {
        snap.values[hold_metric(i) as usize] = a.hold_ns[i];
    }
}

fn hot_mismatch(tls: &Accum, legacy: &Snapshot) -> Option<&'static str> {
    let close = |a: u64, b: u64| {
        let d = a.abs_diff(b);
        d <= 2_000_000 || d <= a.max(b) / 4 // 2ms or 25% — clocks differ (mach vs Instant)
    };
    if !close(tls.imports, legacy.values[Metric::Imports as usize]) {
        return Some("imports");
    }
    if !close(tls.lock_takes, legacy.values[Metric::LockTakes as usize]) {
        return Some("lock_takes");
    }
    if !close(tls.guests, legacy.values[Metric::Guests as usize]) {
        return Some("guests");
    }
    None
}

/// One line at the end of every glue::present, after its TITLE guard and present timer drop.
/// Returns the interval snapshot when the switch is on (for frame-trace flush).
pub fn report() -> Option<FrameTimingSnap> {
    if !enabled() {
        return None;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let wall = now.duration_since(last.replace(now).unwrap_or(*ORIGIN.get().expect("enabled")));
    let cap_ns = nanos(wall);

    if use_legacy() {
        charge_open_guest_pures_legacy(wall);
        charge_open_imports_legacy(wall);
    }

    let mut snapshot = TOTAL.snapshot();
    let mut present_acc = Accum::default();
    if use_tls() {
        let (tls_sum, present) = drain_tls(cap_ns);
        present_acc = present;
        if mode() == Mode::Check {
            if let Some(field) = hot_mismatch(&tls_sum, &snapshot) {
                tracing::error!(field, "frame time check: TLS vs legacy mismatch; failing closed");
                INTERVAL.fetch_add(1, Relaxed);
                return None;
            }
            // Prefer TLS numbers for the published line.
            apply_accum(&mut snapshot, &tls_sum);
        } else {
            apply_accum(&mut snapshot, &tls_sum);
        }
    }

    let host_ns = present_acc
        .lock_held_ns
        .saturating_add(present_acc.import_ns.saturating_sub(present_acc.import_wait_ns));
    snapshot.values[Metric::PresentThreadGuest as usize] = present_acc.guest_ns;
    snapshot.values[Metric::PresentThreadHost as usize] = host_ns;
    snapshot.values[Metric::PresentThreadTitleWait as usize] = present_acc.lock_wait_ns;
    snapshot.values[Metric::PresentThreadBlocked as usize] = present_acc.import_wait_ns;

    INTERVAL.fetch_add(1, Relaxed);
    let wall_ms = wall.as_secs_f64() * 1e3;
    tracing::warn!("frame time: wall={wall_ms:.1}{snapshot}");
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
    // guest_max = longest uninterrupted pure-guest slice (import/TITLE ends it), not hottest-thread total.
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
    use std::sync::Barrier;

    fn set_test_mode(m: Mode) {
        let _ = ORIGIN.set(Instant::now());
        TEST_MODE.store(
            match m {
                Mode::Off => 1,
                Mode::Tls => 2,
                Mode::Legacy => 3,
                Mode::Check => 4,
            },
            Relaxed,
        );
    }

    fn guest_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn clear_tls_thread() {
        if let Some(slot) = current_tls() {
            flush_guest_pure_tls(&slot);
            flush_import_open_tls(&slot);
            unsafe {
                *slot.accum.get() = Accum::default();
                *slot.guest_depth.get() = 0;
                *slot.guest_host_depth.get() = 0;
                *slot.guest_import_depth.get() = 0;
                *slot.guest_pure_start.get() = 0;
                *slot.import_start.get() = 0;
                (*slot.import_sites.get()).clear();
                (*slot.lock_sites.get()).clear();
            }
        }
        GUEST_DEPTH.set(0);
        GUEST_HOST_DEPTH.set(0);
        GUEST_IMPORT_DEPTH.set(0);
        GUEST_OPEN_SLOT.set(None);
        IMPORT_OPEN_SLOT.set(None);
    }

    #[test]
    fn add_and_snapshot_reset_totals_maxima_and_gpu_bounds() {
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
        assert!(line.contains(" present_thread_guest_ms="));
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
        let (idle, gaps) = gpu_idle_from_intervals(&[(15, 20), (0, 10), (30, 35)]);
        assert_eq!((idle, gaps), (15, 2));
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
    fn lock_site_wait_ranks_by_wait_time() {
        let _lock = guest_test_lock();
        set_test_mode(Mode::Tls);
        clear_tls_thread();
        note_lock_site("a.rs", 1, Duration::from_millis(1), Duration::from_millis(2));
        note_lock_site("b.rs", 2, Duration::from_millis(5), Duration::from_millis(1));
        note_lock_site("a.rs", 1, Duration::from_millis(1), Duration::from_millis(1));
        let (waits, takes) = take_lock_site_lines().expect("sites");
        assert!(waits.starts_with("b.rs:2 "), "{waits}");
        assert!(waits.contains("a.rs:1 "), "{waits}");
        // a.rs:1 has n=2; b.rs:2 has n=1 → take-rank leads with a.
        assert!(takes.starts_with("attributed=3; a.rs:1 "), "{takes}");
        assert!(take_lock_site_lines().is_none());
        set_test_mode(Mode::Off);
    }

    #[test]
    fn tracing_off_takes_zero_hot_locks() {
        let _lock = guest_test_lock();
        set_test_mode(Mode::Off);
        reset_hot_lock_takes();
        clear_tls_thread();
        for _ in 0..1000 {
            guest_enter();
            guest_import_enter("WaitForSingleObject");
            guest_import_leave("WaitForSingleObject");
            guest_leave();
        }
        assert_eq!(hot_lock_takes(), 0, "tracing off must not take hot-path locks");
    }

    #[test]
    fn tls_n_threads_sum_at_drain() {
        let _lock = guest_test_lock();
        set_test_mode(Mode::Tls);
        reset_hot_lock_takes();
        let n = 4usize;
        let barrier = Arc::new(Barrier::new(n + 1));
        let mut handles = Vec::new();
        for _ in 0..n {
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                guest_enter();
                guest_import_enter("QueryPerformanceCounter");
                std::thread::sleep(Duration::from_millis(2));
                guest_import_leave("QueryPerformanceCounter");
                guest_leave();
                b.wait();
                b.wait();
            }));
        }
        barrier.wait();
        let (sum, _) = drain_tls(u64::MAX);
        assert_eq!(sum.imports, n as u64, "imports from {n} threads");
        assert_eq!(sum.guests, n as u64, "guests from {n} threads");
        assert!(sum.import_ns >= 1_000_000, "import_ns {}", sum.import_ns);
        assert_eq!(hot_lock_takes(), 0, "TLS path must not take hot locks");
        barrier.wait();
        for h in handles {
            h.join().unwrap();
        }
        set_test_mode(Mode::Off);
    }

    #[test]
    fn thread_exit_mid_frame_folds_counters() {
        let _lock = guest_test_lock();
        set_test_mode(Mode::Tls);
        let _ = drain_tls(u64::MAX); // drop leftovers from earlier tests
        {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.folded = Accum::default();
            reg.folded_import_sites.clear();
            reg.folded_lock_sites.clear();
        }
        let handle = std::thread::spawn(|| {
            guest_enter();
            guest_import_enter("NtWaitForSingleObject");
            std::thread::sleep(Duration::from_millis(2));
            guest_import_leave("NtWaitForSingleObject");
            guest_leave();
        });
        handle.join().unwrap();
        let (sum, _) = drain_tls(u64::MAX);
        assert_eq!(sum.imports, 1, "exited thread must fold imports");
        assert_eq!(sum.guests, 1);
        assert!(sum.import_wait_ns >= 1_000_000, "wait ns {}", sum.import_wait_ns);
        set_test_mode(Mode::Off);
    }

    #[test]
    fn guest_max_does_not_echo_wall_while_paused_in_import() {
        let _lock = guest_test_lock();
        set_test_mode(Mode::Tls);
        clear_tls_thread();
        guest_enter();
        guest_import_enter("WaitForSingleObject");
        std::thread::sleep(Duration::from_millis(8));
        let (sum, _) = drain_tls(8_000_000);
        assert!(
            sum.guest_max_ns < 2_000_000 && sum.guest_ns < 2_000_000,
            "paused open guest must not charge ~wall; guest_max={} guest={}",
            sum.guest_max_ns,
            sum.guest_ns
        );
        guest_import_leave("WaitForSingleObject");
        guest_leave();
        clear_tls_thread();
        set_test_mode(Mode::Off);
    }

    #[test]
    fn import_enter_exit_microbench_tls_vs_legacy() {
        let _lock = guest_test_lock();
        const N: u32 = 50_000;
        let run = |m: Mode| {
            set_test_mode(m);
            clear_tls_thread();
            reset_hot_lock_takes();
            guest_enter();
            let t0 = Instant::now();
            for _ in 0..N {
                guest_import_enter("QueryPerformanceCounter");
                guest_import_leave("QueryPerformanceCounter");
            }
            let ns = t0.elapsed().as_nanos() as u64;
            guest_leave();
            let locks = hot_lock_takes();
            clear_tls_thread();
            (ns / u64::from(N), locks)
        };
        let (legacy_ns, legacy_locks) = run(Mode::Legacy);
        let (tls_ns, tls_locks) = run(Mode::Tls);
        eprintln!(
            "import enter+exit: legacy={legacy_ns} ns/call (locks={legacy_locks}) tls={tls_ns} ns/call (locks={tls_locks})"
        );
        assert!(legacy_locks > 0, "legacy must take hot locks");
        assert_eq!(tls_locks, 0, "tls must take zero hot locks");
        assert!(
            tls_ns <= legacy_ns.saturating_mul(2).max(200),
            "tls {tls_ns} ns vs legacy {legacy_ns} ns"
        );
        set_test_mode(Mode::Off);
    }

    #[test]
    fn open_guest_entry_without_leave_is_detected() {
        let _lock = guest_test_lock();
        set_test_mode(Mode::Tls);
        clear_tls_thread();
        assert_eq!(guest_depth(), 0);
        guest_enter();
        assert!(guest_depth() > 0);
        guest_leave();
        assert_eq!(guest_depth(), 0);
        set_test_mode(Mode::Off);
    }
}
