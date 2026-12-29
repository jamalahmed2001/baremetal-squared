//! Optional native-host wall-time accounting. Legacy counters charge a scope at its end
//! and a GPU buffer at its callback. The interval tracker clips CPU and GPU spans to the
//! same present boundaries and allows two presents for timestamps to arrive.
//!
//! Logical frame ids live on the interval tracker ([`record_frame`]); submissions and the
//! `frame time:` line reuse that id. Put-off must not record (or must [`abandon_frame`]).
//! pass_timing / present_interp / glue draw lines cannot see the id without owns-outside wiring.

mod hitch;
mod intervals;
pub(crate) mod rt_queue;

use self::intervals::{Totals, Tracker, Window};
pub(crate) use self::rt_queue::RtCommitInfo;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static ORIGIN: OnceLock<Instant> = OnceLock::new();
static INTERVALS: Mutex<Tracker<Option<(u64, bool)>>> = Mutex::new(Tracker::new());

fn host_clock() -> u64 {
    host_nanos(objc2_quartz_core::CACurrentMediaTime())
}

fn host_nanos(seconds: f64) -> u64 {
    (seconds * 1e9).round() as u64
}

fn intervals() -> std::sync::MutexGuard<'static, Tracker<Option<(u64, bool)>>> {
    INTERVALS.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switches::TRACE_FRAME_TIME.on()
            || baremetal_core::switches::AB_SCHEDULE.var().is_ok_and(|s| !s.trim().is_empty());
        if on {
            let _ = ORIGIN.set(Instant::now());
            intervals().start(host_clock());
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
    HoldBakeScan => ("hold_bake_scan", Ms),
    HoldTimer => ("hold_timer", Ms),
    SyncJobs => ("sync_jobs", Ms),
    SyncBakeReads => ("sync_bake_kernel_reads", Count),
    SyncApplyProbes => ("sync_apply_probes", Ms),
    SyncUpload => ("sync_upload", Ms),
    SyncBegin => ("sync_begin", Ms),
    SyncPoolAliases => ("sync_pool_aliases", Ms),
    SyncBudget => ("sync_budget", Ms),
    SyncNamed => ("sync_named", Ms),
    SyncNamedListScan => ("sync_named_list_scan", Ms),
    SyncNamedScanTexIdx => ("sync_named_scan_tex_idx", Ms),
    SyncNamedScanTables => ("sync_named_scan_tables", Ms),
    SyncNamedScanBufs => ("sync_named_scan_bufs", Ms),
    SyncNamedFrameNames => ("sync_named_frame_names", Ms),
    SyncNamedScanHeld => ("sync_named_scan_held", Ms),
    HeldRevalRecords => ("held_reval_records", Ms),
    HeldRevalWords => ("held_reval_words", Ms),
    HeldRevalBufs => ("held_reval_bufs", Ms),
    HeldRevalRecordCount => ("held_reval_record_count", Count),
    HeldRevalBytes => ("held_reval_bytes", Count),
    HeldHashRecordDisagreements => ("held_hash_record_disagreements", Count),
    HeldHashBufferDisagreements => ("held_hash_buffer_disagreements", Count),
    SyncNamedEnsure => ("sync_named_ensure", Ms),
    BakeHeldScanned => ("bake_held_scanned", Count),
    BakeHeldSkipped => ("bake_held_skipped", Count),
    BakeHeldRevalidated => ("bake_held_revalidated", Count),
    BakeHeldChanged => ("bake_held_changed", Count),
    BakeSkipMissed => ("bake_skip_missed", Count),
    BakeHeldMissedSegs => ("bake_held_missed_segs", Count),
    BakeHeldRace => ("bake_held_race", Count),
    BakeHeldTwiceDiffers => ("bake_held_twice_differs", Count),
    BakeHeldTwiceMissed => ("bake_held_twice_missed", Count),
    BakeMemoHits => ("bake_memo_hits", Count),
    BakeMemoMissed => ("bake_memo_missed", Count),
    BakeScanFastBufs => ("bake_scan_fast_bufs", Count),
    BakeScanRawViewHits => ("bake_scan_raw_view_hits", Count),
    BakeScanFastMismatch => ("bake_scan_fast_mismatch", Count),
    EnsureFastHits => ("ensure_fast_hits", Count),
    EnsureFastNonVvie => ("ensure_fast_non_vvie", Count),
    EnsureFastNegHits => ("ensure_fast_neg_hits", Count),
    EnsureFastMismatch => ("ensure_fast_mismatch", Count),
    MemoryTableFastBuilds => ("memory_table_fast_builds", Count),
    MemoryTableFastReused => ("memory_table_fast_reused", Count),
    MemoryTableFastMismatch => ("memory_table_fast_mismatch", Count),
    NoteWrittenFastHits => ("note_written_fast_hits", Count),
    NoteWrittenFastMismatch => ("note_written_fast_mismatch", Count),
    ResourceRegistryHits => ("resource_registry_hits", Count),
    ResourceRegistryMismatch => ("resource_registry_mismatch", Count),
    DrainDeferredFastOps => ("drain_deferred_fast_ops", Count),
    DrainDeferredFastSkipped => ("drain_deferred_fast_skipped", Count),
    TwinFastHits => ("twin_fast_hits", Count),
    TwinFastMismatch => ("twin_fast_mismatch", Count),
    EnsureFastRefreshed => ("ensure_fast_refreshed", Count),
    SyncSnapshot => ("sync_snapshot", Ms),
    SubmitPrepTitle => ("submit_segments", Ms),
    HoldList => ("hold_list", Ms),
    HoldMirror => ("hold_mirror", Ms),
    HoldFence => ("hold_fence", Ms),
    HoldResource => ("hold_resource", Ms),
    HoldOther => ("hold_other", Ms),
    HoldListTargets => ("hold_list_targets", Ms),
    HoldListClearRtv => ("hold_list_clear_rtv", Ms),
    HoldListClearDsv => ("hold_list_clear_dsv", Ms),
    HoldListCopyResource => ("hold_list_copy_resource", Ms),
    HoldListCopyRegion => ("hold_list_copy_region", Ms),
    SubmitQueueDepth => ("submit_queue_depth", Count),
    SubmitBusy => ("submit_busy", Ms),
    PaceFrame => ("pace_frame", Ms),
    PaceFrameWaits => ("pace_frame_waits", Count),
    PaceSubmit => ("pace_submit", Ms),
    PaceSubmitWaits => ("pace_submit_waits", Count),
    SubmitEnqueue => ("submit_enqueue", Ms),
    DrainDeferred => ("drain_deferred", Ms),
    DrainRetired => ("drain_retired", Ms),
    TimerPump => ("timer_pump", Ms),
    TimerFences => ("timer_fences", Ms),
    Submits => ("submits", Count),
    SubmitReexec => ("submit_reexec", Count),
    OrderWait => ("order_wait", Ms),
    SyncProbe => ("sync_probe", Ms),
    PipeOfflock => ("pipe_offlock", Ms),
    PipeOfflocks => ("pipe_offlocks", Count),
    ProbeReads => ("probe_reads", Count),
    ProbeStale => ("probe_stale", Count),
    SyncPrepare => ("sync_prepare", Ms),
    // TRACE_TEXTURE_SYNC: sync_prepare split (probe/upload already timed separately).
    SyncHash => ("sync_hash", Ms),
    SyncDetile => ("sync_detile", Ms),
    TextureScanEntries => ("texture_scan_entries", Count),
    TextureScanBytes => ("texture_scan_bytes", Count),
    Pump => ("pump", Ms),
    Pumps => ("pumps", Count),
    Execute => ("execute", Ms),
    Executes => ("executes", Count),
    Prep => ("prep", Ms),
    Cmds => ("cmds", Count),
    PrepDispatch => ("prep_dispatch", Ms),
    PrepDispatches => ("prep_dispatches", Count),
    PrepDraw => ("prep_draw", Ms),
    PrepDraws => ("prep_draws", Count),
    PrepOtherCmd => ("prep_other", Ms),
    PrepOthers => ("prep_others", Count),
    PrepForget => ("prep_forget", Ms),
    PrepResolve => ("prep_resolve", Ms),
    PrepTrace => ("prep_trace", Ms),
    PrepRemirror => ("prep_remirror", Ms),
    PrepTyped => ("prep_typed", Ms),
    PrepTranslated => ("prep_translated", Ms),
    PrepMemory => ("prep_memory", Ms),
    PrepViewAddr => ("prep_view_addr", Ms),
    GuestSlots => ("guest_slots", Count),
    GuestFallback => ("guest_fallback", Count),
    GuestLateFallback => ("guest_late_fallback", Count),
    GuestRejectRange => ("guest_reject_range", Count),
    GuestRejectNoPair => ("guest_reject_no_pair", Count),
    GuestRejectMixed => ("guest_reject_mixed", Count),
    GuestRejectNullPair => ("guest_reject_null_pair", Count),
    GuestRejectPastEnd => ("guest_reject_past_end", Count),
    GdDirectConstant => ("gd_direct_constant", Count),
    GdDirectShader => ("gd_direct_shader", Count),
    GdDirectPlaced => ("gd_direct_placed", Count),
    GdDirectUavKept => ("gd_direct_uav_kept", Count),
    GdDirectRejected => ("gd_direct_rejected", Count),
    PrepPairs => ("prep_pairs", Ms),
    PrepLocks => ("prep_locks", Ms),
    PrepRootArgs => ("prep_root_args", Ms),
    PrepRanges => ("prep_ranges", Ms),
    PrepNoteWritten => ("prep_note_written", Ms),
    NoteWrittenMemoMismatch => ("note_written_memo_mismatch", Count),
    EntriesPageLiveMismatch => ("entries_page_live_mismatch", Count),
    PrepMore => ("prep_more", Ms),
    Mirror => ("mirror", Ms),
    Mirrors => ("mirrors", Count),
    PoolLast => ("pool_last", Count),
    PoolSearch => ("pool_search", Count),
    PoolMapSignatureCompared => ("pool_map_signature_compared", Count),
    PoolMapSignatureMismatch => ("pool_map_signature_mismatch", Count),
    BufferFast => ("buffer_fast", Count),
    BufferRetained => ("buffer_retained", Count),
    TableClean => ("table_clean", Count),
    TableScan => ("table_scan", Count),
    TableEntriesSkipped => ("table_entries_skipped", Count),
    TableEntriesScanned => ("table_entries_scanned", Count),
    RemirrorFastMismatch => ("remirror_fast_mismatch", Count),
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
    DeadViewUsed => ("dead_view_used", Count),
    MissUnregistered => ("miss_unregistered", Count),
    MirrorQuick => ("mirror_quick", Count),
    QuickBufferCleanupCompared => ("quick_buffer_cleanup_compared", Count),
    QuickBufferCleanupMismatch => ("quick_buffer_cleanup_mismatch", Count),
    GuestMatch => ("guest_match", Count),
    GuestMismatch => ("guest_mismatch", Count),
    GuestGpuDiffers => ("guest_gpu_differs", Count),
    GuestSizeDiffers => ("guest_size_differs", Count),
    GuestCpuPending => ("guest_cpu_pending", Count),
    GuestPendingDead => ("guest_pending_dead", Count),
    GuestPendingUnregistered => ("guest_pending_unregistered", Count),
    GuestPendingDeferred => ("guest_pending_deferred", Count),
    GuestPendingNever => ("guest_pending_never", Count),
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
    EntryCacheHits => ("entry_cache_hits", Count),
    EntryCacheMissed => ("entry_cache_missed", Count),
    SetCommits => ("set_commits", Count),
    SetAdds => ("set_adds", Count),
    SetRemoves => ("set_removes", Count),
    SetCommit => ("set_commit", Ms),
    SafeReads => ("safe_reads", Count),
    SafeRead => ("safe_read", Ms),
    PlainReads => ("plain_reads", Count),
    KernelReads => ("kernel_reads", Count),
    ListFallback => ("list_fallback", Count),
    ListLocal => ("list_local", Count),
    MirrorBatches => ("mirror_batches", Count),
    MirrorsDeferred => ("mirrors_deferred", Count),
    DeviceMirrors => ("device_mirrors", Count),
    DeviceMirror => ("device_mirror", Ms),
    Realize => ("realize", Ms),
    Remirror => ("remirror", Ms),
    Remirrors => ("remirrors", Count),
    RefreshSpans => ("refresh_spans", Ms),
    Twin => ("twin", Ms),
    Backend => ("backend", Ms),
    UploadRoundWait => ("upload_round_wait", Ms),
    Follow => ("follow", Ms),
    FollowVisited => ("follow_visited", Count),
    Released => ("released", Ms),
    Resident => ("resident", Ms),
    Build => ("build", Ms),
    Cbs => ("cbs", Count),
    PassesCompute => ("passes_compute", Count),
    PassesRender => ("passes_render", Count),
    PassesBlit => ("passes_blit", Count),
    PassesClear => ("passes_clear", Count),
    // #745 C5.1: compute passes encoded on a second queue (`BAREMETAL_SIDE_QUEUE`).
    SidePasses => ("side_passes", Count),
    // #745 C1.2: render pass boundaries between draws on the same texture levels through
    // different view objects (one pass with `BAREMETAL_MERGE_SAME_TARGETS=1`), and render passes
    // on the targets of the render pass before them with other passes between.
    RpSameSubresource => ("rp_same_subresource", Count),
    RpRepeatTargets => ("rp_repeat_targets", Count),
    Dispatches => ("dispatches", Count),
    BarrierCalls => ("barrier_calls", Count),
    BarrierCallsKept => ("barrier_calls_kept", Count),
    BarrierTransitionCalls => ("barrier_transition_calls", Count),
    BarrierTransition => ("barrier_transition", Count),
    BarrierTransitionKept => ("barrier_transition_kept", Count),
    BarrierAliasingCalls => ("barrier_aliasing_calls", Count),
    BarrierAliasing => ("barrier_aliasing", Count),
    BarrierAliasingKept => ("barrier_aliasing_kept", Count),
    BarrierUavCalls => ("barrier_uav_calls", Count),
    BarrierUav => ("barrier_uav", Count),
    BarrierUavKept => ("barrier_uav_kept", Count),
    BarrierOtherCalls => ("barrier_other_calls", Count),
    BarrierOther => ("barrier_other", Count),
    BarrierOtherKept => ("barrier_other_kept", Count),
    BarrierEnhancedCalls => ("barrier_enhanced_calls", Count),
    BarrierSyncCalls => ("barrier_sync_calls", Count),
    BarrierMarkersRecorded => ("barrier_markers_recorded", Count),
    BarrierMarkersSubmitted => ("barrier_markers_submitted", Count),
    ComputeDispatches => ("compute_dispatches", Count),
    ComputeBarriersTitle => ("compute_barriers_title", Count),
    ComputeBarriersList => ("compute_barriers_list", Count),
    ComputeBarriersSynthetic => ("compute_barriers_synthetic", Count),
    ComputeHazardRaw => ("compute_hazard_barriers_raw", Count),
    ComputeHazardWaw => ("compute_hazard_barriers_waw", Count),
    ComputeHazardWar => ("compute_hazard_barriers_war", Count),
    ComputeHazardExact => ("compute_hazard_barriers_exact", Count),
    ComputeHazardConservative => ("compute_hazard_barriers_conservative", Count),
    ComputeHazardWholeBuffer => ("compute_hazard_barriers_whole_buffer", Count),
    ComputeHazardHeapUnknown => ("compute_hazard_barriers_heap_unknown", Count),
    ComputeHazardAllWrites => ("compute_hazard_barriers_all_writes", Count),
    ComputeHazardRawBindless => ("compute_hazard_barriers_raw_bindless", Count),
    ComputeHazardCoveredSynthetic => ("compute_hazard_barriers_covered_synthetic", Count),
    ComputeHazardCoveredTitle => ("compute_hazard_barriers_covered_title", Count),
    ComputeHazardSamePipeline => ("compute_hazard_barriers_same_pipeline", Count),
    ComputeHazardIdentical => ("compute_hazard_barriers_identical", Count),
    ComputeHazardPartial => ("compute_hazard_barriers_partial", Count),
    ComputeHazardBarriersDropped => ("compute_hazard_barriers_dropped", Count),
    ComputeBarriersSkippable => ("compute_barriers_skippable", Count),
    ComputeBarriersFull => ("compute_barriers_full", Count),
    ComputeBarriersBuffers => ("compute_barriers_buffers", Count),
    ComputeBarriersVerifyDiff => ("compute_barriers_verify_diff", Count),
    ComputeBarrierPassBoundaries => ("compute_barrier_pass_boundaries", Count),
    RenderBarrierPassBoundaries => ("render_barrier_pass_boundaries", Count),
    Draws => ("draws", Count),
    EncCompute => ("enc_compute", Ms),
    EncRender => ("enc_render", Ms),
    EncBlit => ("enc_blit", Ms),
    EncGate => ("enc_gate", Ms),
    Gates => ("gates", Count),
    Commit => ("commit", Ms),
    // #1085: per-CB commit drain stages (outside legacy cpu_union until sampled below).
    CbCommitGate => ("cb_commit_gate", Ms),
    CbCommitMetal => ("cb_commit_metal", Ms),
    CbHeapWalk => ("cb_heap_walk", Ms),
    CbHeapVisits => ("cb_heap_visits", Count),
    // Serialization cut: mid-submit MIN_IN_FLIGHT publish vs work_done FLIGHTS-mutex drain.
    SerialCutPublish => ("serial_cut_publish", Count),
    SerialCutFast => ("serial_cut_fast", Count),
    SerialCutLock => ("serial_cut_lock", Count),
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
    FenceOfflockHits => ("fence_offlock_hits", Count),
    TimerSkipped => ("timer_skipped", Count),
    TimerTicks => ("timer_ticks", Count),
    Segments => ("segments", Ms),
    Drain => ("drain", Ms),
    NoteWritten => ("note_written", Ms),
    Typed => ("typed", Ms),
    Args => ("args", Ms),
    MemoryTable => ("memory_table", Ms),
    MemoryTables => ("memory_tables", Count),
    MoreRecords => ("more_records", Ms),
    Texbuf => ("texbuf", Ms),
    CopyBack => ("copy_back", Ms),
    CopyBackBytes => ("copy_back_bytes", Count),
    InterpEncodes => ("interp_encodes", Count),
    InterpShown => ("interp_shown", Count),
    InterpGpu => ("interp_gpu", Ms),
}

impl Metric {
    fn samples_cpu(self) -> bool {
        matches!(
            self,
            Self::HoldSubmit | Self::HoldSync | Self::HoldTimer | Self::HoldList
                | Self::HoldMirror | Self::HoldResource | Self::HoldFence
                | Self::SyncProbe | Self::SyncPrepare | Self::Execute | Self::Backend
                // #1085: charge submit-path waits/walks into cpu_union so wall gaps are attributed.
                | Self::CbCommitGate | Self::CbCommitMetal | Self::CbHeapWalk
                | Self::UploadRoundWait
        )
    }
}

/// Per-CB submit-path stages that can explain a wall gap with idle GPU (#1085).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CbSubmitStages {
    pub gate_ns: u64,
    pub upload_ns: u64,
    pub metal_ns: u64,
    pub heap_walk_ns: u64,
    pub heap_visits: u64,
    pub reexec: u64,
    pub set_commits: u64,
    pub cbs: u64,
}

/// Which candidate owns the submit-path stall: (a) wait, (b) heap walk, (c) re-prep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbSubmitStall {
    /// (a) residency gate, upload-round wait, or Metal `commit()` blocked off the GPU.
    Wait,
    /// (b) heap-set walk / dirty commit cost on the coordinator.
    HeapWalk,
    /// (c) submission re-executed or residency sets recommitted every CB.
    Reprep,
    None,
}

impl CbSubmitStall {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::HeapWalk => "heap_walk",
            Self::Reprep => "reprep",
            Self::None => "none",
        }
    }
}

/// Floor below which a stage is noise (1 ms). Stalled story-save CBs are ~0.7 s.
pub const CB_SUBMIT_STALL_FLOOR_NS: u64 = 1_000_000;

/// Pick (a)/(b)/(c) from timed stages + reprep counters. Fail closed to [`CbSubmitStall::None`].
pub fn classify_cb_submit_stall(s: &CbSubmitStages) -> CbSubmitStall {
    let wait = s
        .gate_ns
        .saturating_add(s.upload_ns)
        .saturating_add(s.metal_ns);
    let heap = s.heap_walk_ns;
    let reprep = s.reexec > 0 || (s.cbs > 0 && s.set_commits > s.cbs);
    let wait_hit = wait >= CB_SUBMIT_STALL_FLOOR_NS;
    let heap_hit = heap >= CB_SUBMIT_STALL_FLOOR_NS;
    match (wait_hit, heap_hit, reprep) {
        (true, true, _) if heap > wait => CbSubmitStall::HeapWalk,
        (true, _, _) => CbSubmitStall::Wait,
        (false, true, _) => CbSubmitStall::HeapWalk,
        (false, false, true) => CbSubmitStall::Reprep,
        _ => CbSubmitStall::None,
    }
}

pub(crate) fn cb_submit_stages_from_snapshot(snapshot: &Snapshot) -> CbSubmitStages {
    CbSubmitStages {
        gate_ns: snapshot.values[Metric::CbCommitGate as usize],
        upload_ns: snapshot.values[Metric::UploadRoundWait as usize],
        metal_ns: snapshot.values[Metric::CbCommitMetal as usize],
        heap_walk_ns: snapshot.values[Metric::CbHeapWalk as usize],
        heap_visits: snapshot.values[Metric::CbHeapVisits as usize],
        reexec: snapshot.values[Metric::SubmitReexec as usize],
        set_commits: snapshot.values[Metric::SetCommits as usize],
        cbs: snapshot.values[Metric::Cbs as usize],
    }
}

/// Charge a simulated (or measured) per-CB submit into the process counters.
pub fn record_cb_submit_stages(s: &CbSubmitStages) {
    if !enabled() {
        return;
    }
    TOTAL.add(Metric::CbCommitGate, s.gate_ns);
    TOTAL.add(Metric::UploadRoundWait, s.upload_ns);
    TOTAL.add(Metric::CbCommitMetal, s.metal_ns);
    TOTAL.add(Metric::CbHeapWalk, s.heap_walk_ns);
    TOTAL.add(Metric::CbHeapVisits, s.heap_visits);
    TOTAL.add(Metric::SubmitReexec, s.reexec);
    TOTAL.add(Metric::SetCommits, s.set_commits);
    TOTAL.add(Metric::Cbs, s.cbs);
}

const N: usize = FIELDS.len();

pub(crate) struct Counters {
    values: [AtomicU64; N],
    gpu_first: AtomicU64,
    gpu_last: AtomicU64,
}

impl Counters {
    pub(crate) const fn new() -> Self {
        Self {
            values: [const { AtomicU64::new(0) }; N],
            gpu_first: AtomicU64::new(u64::MAX),
            gpu_last: AtomicU64::new(0),
        }
    }

    pub(crate) fn add(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_add(value, Relaxed);
    }

    fn max(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_max(value, Relaxed);
    }

    fn gpu_range(&self, first: u64, last: u64) {
        self.gpu_first.fetch_min(first, Relaxed);
        self.gpu_last.fetch_max(last, Relaxed);
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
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

pub(crate) struct Snapshot {
    pub(crate) values: [u64; N],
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
        let full = self.values[Metric::ComputeBarriersFull as usize];
        let dispatches = self.values[Metric::Dispatches as usize];
        if dispatches > 0 {
            write!(f, " compute_barriers_full_pct={:.2}", 100.0 * full as f64 / dispatches as f64)?;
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

/// Hash/detile nanos into the frame line (Timer TOTAL plumbing); no-op unless frame-time tracing is on.
#[inline]
pub fn charge_texture_sync_split(hash_ns: u64, detile_ns: u64) {
    if !enabled() {
        return;
    }
    if hash_ns != 0 {
        TOTAL.add(Metric::SyncHash, hash_ns);
    }
    if detile_ns != 0 {
        TOTAL.add(Metric::SyncDetile, detile_ns);
    }
}

/// Scanner entries compared / bytes hashed; no-op unless frame-time tracing is on.
#[inline]
pub fn charge_texture_scan(entries: u64, bytes: u64) {
    if !enabled() {
        return;
    }
    if entries != 0 {
        TOTAL.add(Metric::TextureScanEntries, entries);
    }
    if bytes != 0 {
        TOTAL.add(Metric::TextureScanBytes, bytes);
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

/// A timed host-work scope. Use after acquiring any explicit pacing waits.
pub(crate) struct CpuScope(u64);

impl CpuScope {
    pub(crate) fn new() -> Option<Self> {
        enabled().then(Self::start)
    }

    fn start() -> Self {
        let mut tracker = intervals();
        let start = host_clock();
        tracker.cpu_start(start);
        Self(start)
    }
}

impl Drop for CpuScope {
    fn drop(&mut self) {
        intervals().cpu_end(self.0, host_clock());
    }
}

/// A disabled timer neither reads the clock nor updates counters. Counted scopes record
/// their time and count together on exit, including early returns and errors.
/// The CPU's virtual counter: a register read, where `Instant::now` (`mach_absolute_time`) took
/// 10 ms a frame on the submit thread with the dozens of timers each command runs.
#[cfg(target_arch = "aarch64")]
#[inline]
fn ticks() -> u64 {
    let t: u64;
    // SAFETY: reading `cntvct_el0` is allowed at EL0 and has no side effects.
    unsafe { std::arch::asm!("mrs {}, cntvct_el0", out(reg) t, options(nomem, nostack, preserves_flags)) };
    t
}

#[cfg(target_arch = "aarch64")]
fn tick_nanos(t: u64) -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    let f = *FREQ.get_or_init(|| {
        let f: u64;
        // SAFETY: as for `ticks`.
        unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack, preserves_flags)) };
        f.max(1)
    });
    (u128::from(t) * 1_000_000_000 / u128::from(f)) as u64
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn ticks() -> u64 {
    nanos(ORIGIN.get_or_init(Instant::now).elapsed())
}

#[cfg(not(target_arch = "aarch64"))]
fn tick_nanos(t: u64) -> u64 {
    t
}

pub struct Timer {
    started: Option<u64>,
    metric: Metric,
    count: Option<Metric>,
    _cpu: Option<CpuScope>,
}

impl Timer {
    #[inline]
    pub fn new(metric: Metric) -> Self {
        Self::with_count(metric, None)
    }

    #[inline]
    pub fn counted(metric: Metric, count: Metric) -> Self {
        Self::with_count(metric, Some(count))
    }

    #[inline]
    fn with_count(metric: Metric, count: Option<Metric>) -> Self {
        let started = enabled().then(ticks);
        let cpu = started.filter(|_| metric.samples_cpu()).map(|_| CpuScope::start());
        Self { started, metric, count, _cpu: cpu }
    }

    #[inline]
    pub fn started(&self) -> Option<Instant> {
        // Callers take it right after making the timer: now is when it started, to the microsecond.
        self.started.map(|_| Instant::now())
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            TOTAL.add(self.metric, tick_nanos(ticks().wrapping_sub(started)));
            if let Some(count) = self.count {
                TOTAL.add(count, 1);
            }
        }
    }
}

pub struct LockTiming {
    held: Instant,
    _cpu: Option<CpuScope>,
}

/// Called just after TITLE.lock(), only when `start()` returned a timestamp.
pub fn lock_acquired(waiting: Instant, kind: Metric) -> LockTiming {
    let held = Instant::now();
    TOTAL.add(Metric::LockWait, nanos(held.duration_since(waiting)));
    TOTAL.add(Metric::LockTakes, 1);
    LockTiming { held, _cpu: kind.samples_cpu().then(CpuScope::start) }
}

/// Called immediately before the TITLE guard unlocks. `drained` nanoseconds of the hold were
/// billed to their own counters, so `kind` does not get them.
pub fn lock_released(timing: LockTiming, kind: Metric, drained: u64) {
    let ns = nanos(timing.held.elapsed());
    TOTAL.add(Metric::LockHeld, ns);
    TOTAL.add(kind, ns.saturating_sub(drained));
    TOTAL.max(Metric::LockMaxHold, ns);
}

/// `BAREMETAL_TRACE_FRAME_TIME=2`: where the GPU's idle time
/// between command buffers goes, appended to the frame line (#23).
pub fn idle_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled() && baremetal_core::switches::TRACE_FRAME_TIME.var().is_ok_and(|v| v.trim() == "2")
    })
}

/// Command buffers completed this frame: `[commit, GPU start, GPU end]` in host seconds.
static CBS: Mutex<Vec<[f64; 3]>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT_MAX: AtomicU64 = AtomicU64::new(0);
/// Nanoseconds this frame: queue heads held on a memory value, on a fence, on an action (a
/// present waiting for its drawable, a signal retried); title fence events from
/// SetEventOnCompletion to set; the frame thread's sleep to the next origin tick.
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

/// The host time (`CACurrentMediaTime`, the clock of `GPUStartTime`) of a commit about to happen,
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
/// `(busy, idle_starved, idle_sched, sched_lat)`. A gap before a command buffer committed after
/// the GPU last went idle is starved (the GPU waited for the CPU) up to that commit; the rest of
/// the gap is the GPU's own (event waits, scheduling).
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

/// Crosses the commit-to-completion boundary of a traced command buffer.
pub(crate) struct GpuSubmission {
    started: Instant,
    submitted: u64,
    /// [`commit_host_time`] (0 with the idle trace off).
    commit: f64,
    /// Logical frame id open at submit; same value presentation reports when recorded.
    frame_id: Option<u64>,
}

impl GpuSubmission {
    pub(crate) fn begin(started: Instant) -> Self {
        let mut tracker = intervals();
        let submitted = host_clock();
        tracker.gpu_start(submitted);
        let frame_id = tracker.open_frame();
        Self { started, submitted, commit: commit_host_time(), frame_id }
    }

    /// Starts interval tracking for a present command buffer whose completion handler calls
    /// [`Self::execution`] (not [`completed`]), so it must not increment `IN_FLIGHT`.
    pub(crate) fn begin_present(started: Instant) -> Self {
        let mut tracker = intervals();
        let submitted = host_clock();
        tracker.gpu_start(submitted);
        let frame_id = tracker.open_frame();
        Self { started, submitted, commit: 0.0, frame_id }
    }

    /// Same interval registration as [`Self::begin`] for the dedicated AS/RT queue.
    pub(crate) fn begin_rt(started: Instant) -> Self {
        Self::begin(started)
    }

    /// Logical frame id stamped at submit, when a frame was recorded.
    pub(crate) fn frame_id(&self) -> Option<u64> {
        self.frame_id
    }

    pub(crate) fn execution(&self, first: f64, last: f64) {
        let execution = valid_timestamps(first, last).then(|| Window {
            start: host_nanos(first),
            end: host_nanos(last),
        });
        intervals().gpu_end(self.submitted, host_clock(), execution);
    }
}

/// Allocate the next logical frame id for a frame that will be recorded (not put-off).
/// No-op when frame-time tracing is off.
pub fn record_frame() -> Option<u64> {
    enabled().then(|| intervals().record_frame())
}

/// Open logical frame id, if a frame was recorded and not yet presented or abandoned.
pub fn logical_frame() -> Option<u64> {
    enabled()
        .then(|| intervals().open_frame())
        .flatten()
}

/// Roll back a recorded id when the frame is put-off or dropped before presentation.
pub fn abandon_frame() {
    if enabled() {
        intervals().abandon_frame();
    }
}

/// Host-nanosecond clock used by RT-queue records (matches GPU timestamp conversion).
pub(crate) fn rt_host_clock_ns() -> u64 {
    host_clock()
}

pub(crate) fn rt_host_nanos(seconds: f64) -> u64 {
    host_nanos(seconds)
}

fn valid_timestamps(first: f64, last: f64) -> bool {
    first.is_finite() && last.is_finite() && first > 0.0 && last >= first
}

/// Only called by the existing submit-path completion handlers.
pub(crate) fn completed(
    submission: &GpuSubmission,
    gpu_start: f64,
    gpu_end: f64,
    kernel_start: f64,
    kernel_end: f64,
) {
    TOTAL.add(Metric::CbsDone, 1);
    let commit = submission.commit;
    if commit > 0.0 {
        IN_FLIGHT.fetch_sub(1, Relaxed);
        if gpu_start > 0.0 && gpu_end >= gpu_start {
            CBS.lock().unwrap_or_else(|e| e.into_inner()).push([commit, gpu_start, gpu_end]);
        }
    }
    let latency = nanos(submission.started.elapsed());
    TOTAL.add(Metric::CbLatency, latency);
    TOTAL.max(Metric::CbLatencyMax, latency);
    submission.execution(gpu_start, gpu_end);
    if valid_timestamps(gpu_start, gpu_end) {
        TOTAL.add(Metric::Gpu, ((gpu_end - gpu_start) * 1e9) as u64);
        TOTAL.gpu_range((gpu_start * 1e9) as u64, (gpu_end * 1e9) as u64);
    }
    if valid_timestamps(kernel_start, kernel_end) {
        TOTAL.add(Metric::Kernel, ((kernel_end - kernel_start) * 1e9) as u64);
    }
}

/// The A/B settings used since this instant. An untagged report uses the launch settings.
#[derive(Clone, Copy)]
pub struct Phase {
    pub number: u64,
    pub started: Instant,
}

struct FrameLine<'a> {
    phase: Option<Phase>,
    /// Logical frame id closed by this present, when one was recorded.
    frame_id: Option<u64>,
    now: Instant,
    wall: Duration,
    snapshot: &'a Snapshot,
    unions: Option<&'a Totals<Option<(u64, bool)>>>,
}

impl fmt::Display for FrameLine<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "frame time: wall={:.1}", self.wall.as_secs_f64() * 1e3)?;
        if let Some(id) = self.frame_id {
            write!(f, " frame={id}")?;
        }
        if let Some((phase, settled)) = phase_tag(self.phase, self.now, self.wall) {
            write!(f, " ab_phase={phase} ab_settled={}", u8::from(settled))?;
        }
        write!(f, "{}", self.snapshot)?;
        if let Some(totals) = self.unions {
            let ms = |ns: u64| ns as f64 / 1_000_000.0;
            // Wall not covered by cpu∨gpu spans: the #1085 submit-path gap lands here.
            let unaccounted = intervals::unaccounted_ns(totals.wall, totals.cpu, totals.gpu, totals.overlap);
            write!(
                f,
                " union_lag={} union_wall={:.1} cpu_union={:.1} gpu_union={:.1} cpu_gpu_overlap={:.1} gpu_union_complete={} unaccounted_union={:.1}",
                intervals::LAG, ms(totals.wall), ms(totals.cpu), ms(totals.gpu),
                ms(totals.overlap), u8::from(totals.gpu_complete), ms(unaccounted),
            )?;
            if let Some(id) = totals.frame_id {
                write!(f, " union_frame={id}")?;
            }
            if let Some((phase, settled)) = totals.tag {
                write!(f, " union_phase={phase} union_settled={}", u8::from(settled))?;
            }
        }
        write!(f, "{}", hitch::hitch_suffix(self.wall, self.snapshot))?;
        // #1085: cb_stall fields stay on this owned summary line (not hitch.rs).
        write!(f, "{}", cb_submit_stall_suffix(self.snapshot))?;
        // Same #1085 line: archive reuse vs miss, so recurring compiles are visible without a
        // parallel stall classifier.
        write!(f, "{}", archive_reuse_suffix())?;
        Ok(())
    }
}

/// Compact (a)/(b)/(c) fields for the frame-time line from the same snapshot counters.
fn cb_submit_stall_suffix(snapshot: &Snapshot) -> String {
    let stages = cb_submit_stages_from_snapshot(snapshot);
    let stall = classify_cb_submit_stall(&stages);
    let ms = |ns: u64| ns as f64 / 1_000_000.0;
    format!(
        " cb_stall={} cb_commit_gate_ms={:.1} cb_commit_upload_ms={:.1} cb_commit_metal_ms={:.1} cb_heap_walk_ms={:.1} cb_heap_visits={}",
        stall.as_str(),
        ms(stages.gate_ns),
        ms(stages.upload_ns),
        ms(stages.metal_ns),
        ms(stages.heap_walk_ns),
        stages.heap_visits,
    )
}

/// Process-lifetime archive hit / miss / same-run session reuse on the #1085 summary line.
fn archive_reuse_suffix() -> String {
    let (hits, misses) = crate::archive::archive_counts();
    format!(
        " archive_hit={} archive_miss={} archive_session={}",
        hits,
        misses,
        crate::archive::archive_session_hits(),
    )
}

fn phase_tag(phase: Option<Phase>, now: Instant, wall: Duration) -> Option<(u64, bool)> {
    phase.map(|phase| {
        let age = now.duration_since(phase.started);
        let settled = age.saturating_sub(wall) >= Duration::from_secs(5);
        (phase.number, settled)
    })
}

/// One line after the title lock and present timer drop. Report before changing A/B settings.
pub fn report(phase: Option<Phase>) {
    if !enabled() {
        return;
    }
    // Serialize the snapshots and their log lines. Interval writers use a separate mutex.
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let wall = now.duration_since(last.replace(now).unwrap_or(*ORIGIN.get().expect("enabled")));
    let snapshot = TOTAL.snapshot();
    let (frame_id, unions) = intervals().present(host_clock(), phase_tag(phase, now, wall));
    let idle = if idle_enabled() { idle_report() } else { String::new() };
    let line = FrameLine {
        phase,
        frame_id,
        now,
        wall,
        snapshot: &snapshot,
        unions: unions.as_ref(),
    };
    tracing::warn!("{line}{idle}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_compute_barrier_fraction_uses_the_existing_dispatch_count() {
        let counters = Counters::new();
        counters.add(Metric::Dispatches, 8);
        counters.add(Metric::ComputeDispatches, 4);
        counters.add(Metric::ComputeBarriersFull, 1);
        counters.add(Metric::ComputeBarriersBuffers, 2);
        assert!(counters.snapshot().to_string().contains(" compute_barriers_full_pct=12.50 "));
    }

    #[test]
    fn report_tags_the_completed_phase_and_excludes_intervals_that_overlap_warmup() {
        let started = Instant::now();
        let snapshot = Counters::new().snapshot();
        let line = |number: Option<u64>, elapsed_ms, wall_ms| {
            let phase = number.map(|number| Phase { number, started });
            let now = started + Duration::from_millis(elapsed_ms);
            let wall = Duration::from_millis(wall_ms);
            FrameLine {
                phase,
                frame_id: None,
                now,
                wall,
                snapshot: &snapshot,
                unions: None,
            }
            .to_string()
        };
        assert!(line(None, 0, 16).starts_with("frame time: wall=16.0 lock_held=0.0"));
        assert!(line(Some(1), 5015, 16).starts_with("frame time: wall=16.0 ab_phase=1 ab_settled=0 "));
        assert!(line(Some(1), 5016, 16).starts_with("frame time: wall=16.0 ab_phase=1 ab_settled=1 "));
        assert!(line(Some(2), 16, 16).starts_with("frame time: wall=16.0 ab_phase=2 ab_settled=0 "));
    }

    #[test]
    fn line_labels_delayed_clocks_with_their_own_ab_phase() {
        let now = Instant::now();
        let snapshot = Counters::new().snapshot();
        let unions = Totals {
            tag: Some((1, true)),
            frame_id: Some(7),
            wall: 10_000_000,
            cpu: 8_000_000,
            gpu: 5_000_000,
            overlap: 4_000_000,
            gpu_complete: true,
        };
        let line = FrameLine {
            phase: Some(Phase { number: 2, started: now }),
            frame_id: Some(9),
            now,
            wall: Duration::from_millis(11),
            snapshot: &snapshot,
            unions: Some(&unions),
        }
        .to_string();
        assert!(line.starts_with("frame time: wall=11.0 frame=9 ab_phase=2 ab_settled=0 "));
        assert!(line.contains(
            " union_lag=2 union_wall=10.0 cpu_union=8.0 gpu_union=5.0 cpu_gpu_overlap=4.0 gpu_union_complete=1 unaccounted_union=1.0 union_frame=7 union_phase=1 union_settled=1"
        ), "{line}");
    }

    #[test]
    fn classify_cb_submit_stall_charges_wait_stage_on_simulated_submission() {
        // Stalled CB: Metal commit blocked ~0.7 s; GPU/CPU unions would stay tiny.
        let stalled = CbSubmitStages {
            gate_ns: 0,
            upload_ns: 2_000_000,
            metal_ns: 700_000_000,
            heap_walk_ns: 500_000,
            heap_visits: 4,
            reexec: 0,
            set_commits: 1,
            cbs: 1,
        };
        assert_eq!(classify_cb_submit_stall(&stalled), CbSubmitStall::Wait);
        let counters = Counters::new();
        counters.add(Metric::CbCommitMetal, stalled.metal_ns);
        counters.add(Metric::UploadRoundWait, stalled.upload_ns);
        counters.add(Metric::Cbs, stalled.cbs);
        let snap = counters.snapshot();
        let stages = cb_submit_stages_from_snapshot(&snap);
        assert_eq!(classify_cb_submit_stall(&stages), CbSubmitStall::Wait);
        assert!(snap.to_string().contains(" cb_commit_metal=700.0"));
    }

    #[test]
    fn classify_cb_submit_stall_charges_heap_walk_not_wait() {
        let walk = CbSubmitStages {
            gate_ns: 0,
            upload_ns: 0,
            metal_ns: 100_000,
            heap_walk_ns: 650_000_000,
            heap_visits: 250_000,
            reexec: 0,
            set_commits: 1,
            cbs: 1,
        };
        assert_eq!(classify_cb_submit_stall(&walk), CbSubmitStall::HeapWalk);
    }

    #[test]
    fn classify_cb_submit_stall_charges_reprep_when_sets_recommit_every_cb() {
        let reprep = CbSubmitStages {
            gate_ns: 0,
            upload_ns: 0,
            metal_ns: 0,
            heap_walk_ns: 0,
            heap_visits: 0,
            reexec: 3,
            set_commits: 8,
            cbs: 2,
        };
        assert_eq!(classify_cb_submit_stall(&reprep), CbSubmitStall::Reprep);
    }

    #[test]
    fn normal_cb_submit_stays_unclassified() {
        let normal = CbSubmitStages {
            gate_ns: 50_000,
            upload_ns: 20_000,
            metal_ns: 200_000,
            heap_walk_ns: 100_000,
            heap_visits: 2,
            reexec: 0,
            set_commits: 1,
            cbs: 1,
        };
        assert_eq!(classify_cb_submit_stall(&normal), CbSubmitStall::None);
    }

    #[test]
    fn simulated_submit_stages_land_on_snapshot_line() {
        // Local counters mirror what `record_cb_submit_stages` charges when tracing is on.
        let stalled = CbSubmitStages {
            gate_ns: 1_500_000,
            upload_ns: 0,
            metal_ns: 698_000_000,
            heap_walk_ns: 0,
            heap_visits: 3,
            reexec: 0,
            set_commits: 1,
            cbs: 1,
        };
        assert_eq!(classify_cb_submit_stall(&stalled), CbSubmitStall::Wait);
        let counters = Counters::new();
        counters.add(Metric::CbCommitGate, stalled.gate_ns);
        counters.add(Metric::CbCommitMetal, stalled.metal_ns);
        counters.add(Metric::CbHeapVisits, stalled.heap_visits);
        counters.add(Metric::Cbs, stalled.cbs);
        let snap = counters.snapshot();
        let line = snap.to_string();
        assert!(line.contains(" cb_commit_gate=1.5"), "{line}");
        assert!(line.contains(" cb_commit_metal=698.0"), "{line}");
        assert!(line.contains(" cb_heap_visits=3 "), "{line}");
        let summary = FrameLine {
            phase: None,
            frame_id: None,
            now: Instant::now(),
            wall: Duration::from_millis(16),
            snapshot: &snap,
            unions: None,
        }
        .to_string();
        assert!(summary.contains(" cb_stall=wait"), "{summary}");
        assert!(summary.contains(" cb_commit_metal_ms=698.0"), "{summary}");
        assert!(summary.contains(" cb_heap_visits=3"), "{summary}");
        // #1085 line also carries archive reuse (no parallel stall classifier).
        assert!(summary.contains(" archive_hit="), "{summary}");
        assert!(summary.contains(" archive_miss="), "{summary}");
        assert!(summary.contains(" archive_session="), "{summary}");
        assert!(
            archive_reuse_suffix().contains("archive_session="),
            "revert of archive_reuse_suffix drops session counter from the #1085 line"
        );
        // Quiet path: a normal CB must not flip the classifier.
        assert_eq!(
            classify_cb_submit_stall(&CbSubmitStages {
                metal_ns: 250_000,
                cbs: 1,
                set_commits: 1,
                ..CbSubmitStages::default()
            }),
            CbSubmitStall::None
        );
        assert!(
            cb_submit_stall_suffix(&Counters::new().snapshot()).contains(" cb_stall=none"),
            "normal snapshot must not regress to a stall class"
        );
    }

    #[test]
    fn simulated_submission_reuses_one_logical_frame_id_through_execute_and_present() {
        // Local tracker: same contract the global path uses when TRACE_FRAME_TIME is on.
        let mut trace = intervals::Tracker::<()>::new();
        trace.start(0);
        let id = trace.record_frame();
        let at_record = trace.open_frame();
        let at_execute = trace.open_frame();
        assert_eq!(at_record, Some(id));
        assert_eq!(at_execute, Some(id));
        let (at_present, _) = trace.present(1, ());
        assert_eq!(at_present, Some(id));

        let line = FrameLine {
            phase: None,
            frame_id: at_present,
            now: Instant::now(),
            wall: Duration::from_millis(16),
            snapshot: &Counters::new().snapshot(),
            unions: None,
        }
        .to_string();
        assert!(line.starts_with(&format!("frame time: wall=16.0 frame={id} ")), "{line}");

        // Put-off: no record → present carries no id and the next record reuses the sequence.
        let (put_off_id, _) = trace.present(2, ());
        assert!(put_off_id.is_none());
        assert_eq!(trace.record_frame(), id + 1);
    }

    #[test]
    fn gpu_submission_stamps_the_open_logical_frame_id() {
        intervals().start(host_clock());
        let id = intervals().record_frame();
        let sub = GpuSubmission::begin_present(Instant::now());
        assert_eq!(sub.frame_id(), Some(id));
        sub.execution(0.0, 0.0);
        assert_eq!(sub.frame_id(), Some(id));
        let (presented, _) = intervals().present(host_clock(), None);
        assert_eq!(presented, Some(id));
        let sub_put_off = GpuSubmission::begin_present(Instant::now());
        assert!(sub_put_off.frame_id().is_none());
        sub_put_off.execution(0.0, 0.0);
        let (put_off_presented, _) = intervals().present(host_clock(), None);
        assert!(put_off_presented.is_none());
        assert_eq!(intervals().record_frame(), id + 1);
    }

    #[test]
    fn metal_execution_timestamps_use_the_present_clock() {
        use objc2_foundation::NSRange;
        use objc2_metal::*;

        let Some(device) = MTLCreateSystemDefaultDevice() else {
            assert!(!baremetal_core::switches::REQUIRE_GPU.on(), "Metal device required");
            return;
        };
        objc2::rc::autoreleasepool(|_| {
            let queue = device.newCommandQueue().expect("command queue");
            let cb = queue.commandBuffer().expect("command buffer");
            let buf = device
                .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .expect("buffer");
            let blit = cb.blitCommandEncoder().expect("blit encoder");
            blit.fillBuffer_range_value(&buf, NSRange::new(0, 4096), 1);
            blit.endEncoding();

            let submitted = host_clock();
            cb.commit();
            cb.waitUntilCompleted();
            let completed = host_clock();
            let first = cb.GPUStartTime();
            let last = cb.GPUEndTime();
            assert!(cb.error().is_none(), "{:?}", cb.error());
            assert!(valid_timestamps(first, last));
            assert!(submitted <= host_nanos(first));
            assert!(host_nanos(last) <= completed);
        });
    }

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
        assert!(line.ends_with(" gpu_span=3.0"));
        let empty = counters.snapshot();
        assert_eq!(empty.values, [0; N]);
        assert_eq!(empty.gpu_span, 0);
        counters.gpu_range(20_000_000, 21_000_000);
        assert_eq!(counters.snapshot().gpu_span, 1_000_000);
    }

    #[test]
    fn baseline_counters_sum_and_print_in_their_units() {
        let counters = Counters::new();
        counters.add(Metric::CopyBack, 1_000_000);
        counters.add(Metric::CopyBack, 200_000);
        counters.add(Metric::CopyBackBytes, 65_536);
        counters.add(Metric::CopyBackBytes, 4096);
        let line = counters.snapshot().to_string();
        let expected = " copy_back=1.2 copy_back_bytes=69632 ";
        assert!(line.contains(expected), "{line}");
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
            return; // Run with BAREMETAL_TRACE_FRAME_TIME set: nothing to check.
        }
        use Metric::*;
        let timed = [
            Segments,
            Drain,
            NoteWritten,
            Typed,
            Args,
            MoreRecords,
            Texbuf,
            CopyBack,
        ];
        for metric in timed {
            assert!(Timer::new(metric).started().is_none());
        }
        count(CopyBackBytes, 4096);
        let table = Timer::counted(MemoryTable, MemoryTables);
        assert!(table.started().is_none());
        drop(table);
        let counted = [MemoryTable, MemoryTables, CopyBackBytes];
        for metric in timed.into_iter().chain(counted) {
            assert_eq!(TOTAL.values[metric as usize].load(Relaxed), 0);
        }
    }

    #[test]
    fn texture_sync_trace_metrics_name_the_prepare_split_and_scan() {
        assert_eq!(FIELDS[Metric::SyncHash as usize].0, "sync_hash");
        assert_eq!(FIELDS[Metric::SyncDetile as usize].0, "sync_detile");
        assert_eq!(FIELDS[Metric::TextureScanEntries as usize].0, "texture_scan_entries");
        assert_eq!(FIELDS[Metric::TextureScanBytes as usize].0, "texture_scan_bytes");
        if enabled() {
            return;
        }
        charge_texture_sync_split(1_000_000, 2_000_000);
        charge_texture_scan(3, 4);
        assert_eq!(TOTAL.values[Metric::SyncHash as usize].load(Relaxed), 0);
        assert_eq!(TOTAL.values[Metric::SyncDetile as usize].load(Relaxed), 0);
        assert_eq!(TOTAL.values[Metric::TextureScanEntries as usize].load(Relaxed), 0);
        assert_eq!(TOTAL.values[Metric::TextureScanBytes as usize].load(Relaxed), 0);
    }

    #[test]
    fn begin_present_does_not_increment_in_flight() {
        let before = IN_FLIGHT.load(Relaxed);
        let sub = GpuSubmission::begin_present(Instant::now());
        assert_eq!(sub.commit, 0.0);
        assert_eq!(IN_FLIGHT.load(Relaxed), before);
        sub.execution(0.0, 0.0);
        assert_eq!(IN_FLIGHT.load(Relaxed), before);
    }

    #[test]
    fn serial_cut_metrics_name_the_flights_drain_cut() {
        // Boat5: cb_stall=reprep (~88%) via submit_reexec; timed gate/heap/metal/order≈0.
        // Among commit-gate / heap-walk / order-fence / drain, the flight-machinery drain of
        // work_done→FLIGHTS is the cut (serial_cut_* counters on the frame line).
        assert_eq!(FIELDS[Metric::SerialCutPublish as usize].0, "serial_cut_publish");
        assert_eq!(FIELDS[Metric::SerialCutFast as usize].0, "serial_cut_fast");
        assert_eq!(FIELDS[Metric::SerialCutLock as usize].0, "serial_cut_lock");
        let counters = Counters::new();
        counters.add(Metric::SerialCutPublish, 3);
        counters.add(Metric::SerialCutFast, 9);
        counters.add(Metric::SerialCutLock, 1);
        let line = counters.snapshot().to_string();
        assert!(line.contains(" serial_cut_publish=3 "), "{line}");
        assert!(line.contains(" serial_cut_fast=9 "), "{line}");
        assert!(line.contains(" serial_cut_lock=1 "), "{line}");
        // Revert of Metric::SerialCut* drops the names from the frame-time line.
        let empty = counters.snapshot().to_string();
        assert!(empty.contains(" serial_cut_publish=0 "), "{empty}");
    }
}
