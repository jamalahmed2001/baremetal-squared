//! RT AS-queue submit records for frame-time unions (join by ID; no GPU waits).

use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::cmp::Ordering as CmpOrdering;

/// Cap on retained completed records for late join-by-ID across presents.
const RETAINED: usize = 256;
/// Worst intervals kept for diagnostics (longest GPU execution first).
const WORST: usize = 20;

/// Lifecycle of one RT-queue command buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtSubmitStatus {
    Pending,
    Complete,
    /// Shared-event signal was unavailable at commit (no consumer wait value).
    MissingEvent,
    /// Command buffer completed with a Metal error / failed status.
    Failed,
}

/// One committed AS-queue buffer, joinable by [`RtQueueRecord::submit_id`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtQueueRecord {
    pub queue_id: u64,
    pub submit_id: u64,
    /// Producer (title-queue) event value the build CB waited on; 0 if none.
    pub producer_event: u64,
    /// Consumer (build-queue) event value signaled at commit; 0 if missing.
    pub consumer_event: u64,
    pub build_serial: u64,
    pub blas_count: u32,
    pub tlas_count: u32,
    pub commit_ns: u64,
    pub start_ns: Option<u64>,
    pub end_ns: Option<u64>,
    pub completion_ns: Option<u64>,
    pub status: RtSubmitStatus,
    pub scratch_wraps: u32,
}

impl RtQueueRecord {
    /// GPU execution duration in nanoseconds when both ends are known.
    pub fn duration_ns(&self) -> Option<u64> {
        match (self.start_ns, self.end_ns) {
            (Some(s), Some(e)) if e >= s => Some(e - s),
            _ => None,
        }
    }
}

/// Rolling counters over completed / failed RT submits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RtQueueAggregates {
    pub submits: u64,
    pub completed: u64,
    pub failed: u64,
    pub missing_event: u64,
    pub total_gpu_ns: u64,
    pub total_blas: u64,
    pub total_tlas: u64,
    pub total_scratch_wraps: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WorstEntry {
    duration_ns: u64,
    submit_id: u64,
}

impl PartialOrd for WorstEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for WorstEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Min-heap by duration so the shortest of the worst-N is at the top.
        other
            .duration_ns
            .cmp(&self.duration_ns)
            .then_with(|| other.submit_id.cmp(&self.submit_id))
    }
}

/// Synthetic / production tracker for RT-queue commits.
#[derive(Debug)]
pub struct RtQueueTracker {
    next_submit_id: u64,
    open: HashMap<u64, RtQueueRecord>,
    /// Completed (or failed) records retained for cross-frame join by ID.
    by_id: BTreeMap<u64, RtQueueRecord>,
    aggregates: RtQueueAggregates,
    worst: BinaryHeap<WorstEntry>,
}

impl Default for RtQueueTracker {
    fn default() -> Self {
        Self {
            next_submit_id: 1,
            open: HashMap::new(),
            by_id: BTreeMap::new(),
            aggregates: RtQueueAggregates::default(),
            worst: BinaryHeap::new(),
        }
    }
}

/// Inputs captured at commit time (no Metal types).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtCommitInfo {
    pub queue_id: u64,
    pub producer_event: u64,
    pub consumer_event: u64,
    pub build_serial: u64,
    pub blas_count: u32,
    pub tlas_count: u32,
    pub scratch_wraps: u32,
    /// True when the commit could not signal a consumer event.
    pub missing_event: bool,
}

impl RtQueueTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a commit. Returns the join key (`submit_id`).
    pub fn begin(&mut self, commit_ns: u64, info: RtCommitInfo) -> u64 {
        let submit_id = self.next_submit_id;
        self.next_submit_id = self.next_submit_id.wrapping_add(1).max(1);
        let status = if info.missing_event {
            RtSubmitStatus::MissingEvent
        } else {
            RtSubmitStatus::Pending
        };
        let record = RtQueueRecord {
            queue_id: info.queue_id,
            submit_id,
            producer_event: info.producer_event,
            consumer_event: info.consumer_event,
            build_serial: info.build_serial,
            blas_count: info.blas_count,
            tlas_count: info.tlas_count,
            commit_ns,
            start_ns: None,
            end_ns: None,
            completion_ns: None,
            status,
            scratch_wraps: info.scratch_wraps,
        };
        self.aggregates.submits = self.aggregates.submits.saturating_add(1);
        self.aggregates.total_blas = self
            .aggregates
            .total_blas
            .saturating_add(u64::from(info.blas_count));
        self.aggregates.total_tlas = self
            .aggregates
            .total_tlas
            .saturating_add(u64::from(info.tlas_count));
        self.aggregates.total_scratch_wraps = self
            .aggregates
            .total_scratch_wraps
            .saturating_add(u64::from(info.scratch_wraps));
        if info.missing_event {
            self.aggregates.missing_event = self.aggregates.missing_event.saturating_add(1);
            self.retain(record);
        } else {
            self.open.insert(submit_id, record);
        }
        submit_id
    }

    /// Completion with GPU timestamps (overlap / delayed completion join by ID).
    pub fn complete(
        &mut self,
        submit_id: u64,
        start_ns: Option<u64>,
        end_ns: Option<u64>,
        completion_ns: u64,
    ) {
        let Some(mut record) = self.open.remove(&submit_id).or_else(|| self.by_id.remove(&submit_id))
        else {
            return;
        };
        if record.status == RtSubmitStatus::Pending {
            record.status = RtSubmitStatus::Complete;
            self.aggregates.completed = self.aggregates.completed.saturating_add(1);
        }
        record.start_ns = start_ns;
        record.end_ns = end_ns;
        record.completion_ns = Some(completion_ns);
        if let Some(dur) = record.duration_ns() {
            self.aggregates.total_gpu_ns = self.aggregates.total_gpu_ns.saturating_add(dur);
            self.push_worst(dur, submit_id);
        }
        self.retain(record);
    }

    /// Failed command-buffer status (still joinable by ID).
    pub fn fail(&mut self, submit_id: u64, completion_ns: u64) {
        let Some(mut record) = self.open.remove(&submit_id).or_else(|| self.by_id.remove(&submit_id))
        else {
            return;
        };
        record.status = RtSubmitStatus::Failed;
        record.completion_ns = Some(completion_ns);
        self.aggregates.failed = self.aggregates.failed.saturating_add(1);
        self.retain(record);
    }

    pub fn get(&self, submit_id: u64) -> Option<&RtQueueRecord> {
        self.open
            .get(&submit_id)
            .or_else(|| self.by_id.get(&submit_id))
    }

    pub fn aggregates(&self) -> &RtQueueAggregates {
        &self.aggregates
    }

    /// Worst intervals (longest first), at most [`WORST`].
    pub fn worst_intervals(&self) -> Vec<(u64, u64)> {
        let mut entries: Vec<_> = self
            .worst
            .iter()
            .map(|e| (e.submit_id, e.duration_ns))
            .collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entries
    }

    /// Open (not yet completed) submit count — used by overlap tests.
    pub fn open_count(&self) -> usize {
        self.open.len()
    }

    fn push_worst(&mut self, duration_ns: u64, submit_id: u64) {
        if self.worst.len() < WORST {
            self.worst.push(WorstEntry {
                duration_ns,
                submit_id,
            });
            return;
        }
        if let Some(min) = self.worst.peek()
            && duration_ns > min.duration_ns
        {
            self.worst.pop();
            self.worst.push(WorstEntry {
                duration_ns,
                submit_id,
            });
        }
    }

    fn retain(&mut self, record: RtQueueRecord) {
        self.by_id.insert(record.submit_id, record);
        while self.by_id.len() > RETAINED {
            let _ = self.by_id.pop_first();
        }
    }
}

/// Process-global tracker used when frame-time tracing is on.
static RT_QUEUE: std::sync::OnceLock<std::sync::Mutex<RtQueueTracker>> = std::sync::OnceLock::new();

pub(super) fn tracker() -> std::sync::MutexGuard<'static, RtQueueTracker> {
    RT_QUEUE
        .get_or_init(|| std::sync::Mutex::new(RtQueueTracker::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Register an RT-queue commit when tracing is enabled. Returns `None` with tracing off so the
/// caller commits exactly as before (no handler, no IDs).
pub(crate) fn begin_traced(commit_ns: u64, info: RtCommitInfo) -> Option<u64> {
    if !super::enabled() {
        return None;
    }
    Some(tracker().begin(commit_ns, info))
}

pub(crate) fn complete_traced(
    submit_id: u64,
    start_ns: Option<u64>,
    end_ns: Option<u64>,
    completion_ns: u64,
) {
    tracker().complete(submit_id, start_ns, end_ns, completion_ns);
}

pub(crate) fn fail_traced(submit_id: u64, completion_ns: u64) {
    tracker().fail(submit_id, completion_ns);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(queue_id: u64) -> RtCommitInfo {
        RtCommitInfo {
            queue_id,
            producer_event: 3,
            consumer_event: 7,
            build_serial: 7,
            blas_count: 2,
            tlas_count: 1,
            scratch_wraps: 0,
            missing_event: false,
        }
    }

    #[test]
    fn overlap_keeps_two_open_submits_on_separate_queue_ids() {
        let mut t = RtQueueTracker::new();
        let a = t.begin(
            1_000,
            RtCommitInfo {
                queue_id: 1,
                ..info(1)
            },
        );
        let b = t.begin(
            1_100,
            RtCommitInfo {
                queue_id: 2,
                producer_event: 4,
                consumer_event: 8,
                build_serial: 8,
                blas_count: 1,
                tlas_count: 0,
                scratch_wraps: 1,
                missing_event: false,
            },
        );
        assert_eq!(t.open_count(), 2);
        assert_ne!(a, b);
        assert_eq!(t.get(a).unwrap().queue_id, 1);
        assert_eq!(t.get(b).unwrap().queue_id, 2);
        assert_eq!(t.get(b).unwrap().scratch_wraps, 1);
        // Overlapping execution windows; both remain joinable.
        t.complete(a, Some(1_050), Some(1_400), 1_410);
        assert_eq!(t.open_count(), 1);
        t.complete(b, Some(1_200), Some(1_350), 1_360);
        assert_eq!(t.open_count(), 0);
        assert_eq!(t.aggregates().completed, 2);
        assert_eq!(t.aggregates().total_gpu_ns, 350 + 150);
        assert_eq!(t.aggregates().total_scratch_wraps, 1);
    }

    #[test]
    fn delayed_completion_joins_across_frames_by_submit_id() {
        let mut t = RtQueueTracker::new();
        let id = t.begin(10_000, info(9));
        // Simulate presents advancing while the RT CB is still in flight.
        assert_eq!(t.get(id).unwrap().status, RtSubmitStatus::Pending);
        assert!(t.get(id).unwrap().completion_ns.is_none());
        t.complete(id, Some(10_500), Some(12_000), 12_100);
        let rec = t.get(id).expect("retained for cross-frame join");
        assert_eq!(rec.status, RtSubmitStatus::Complete);
        assert_eq!(rec.completion_ns, Some(12_100));
        assert_eq!(rec.duration_ns(), Some(1_500));
        assert_eq!(t.worst_intervals(), vec![(id, 1_500)]);
    }

    #[test]
    fn missing_event_status_is_recorded_at_commit() {
        let mut t = RtQueueTracker::new();
        let id = t.begin(
            50,
            RtCommitInfo {
                missing_event: true,
                consumer_event: 0,
                build_serial: 0,
                ..info(4)
            },
        );
        let rec = t.get(id).unwrap();
        assert_eq!(rec.status, RtSubmitStatus::MissingEvent);
        assert_eq!(rec.consumer_event, 0);
        assert_eq!(t.open_count(), 0);
        assert_eq!(t.aggregates().missing_event, 1);
        assert_eq!(t.aggregates().submits, 1);
    }

    #[test]
    fn failed_buffer_status_invalidates_pending_without_counting_complete() {
        let mut t = RtQueueTracker::new();
        let id = t.begin(100, info(5));
        t.fail(id, 200);
        let rec = t.get(id).unwrap();
        assert_eq!(rec.status, RtSubmitStatus::Failed);
        assert_eq!(rec.completion_ns, Some(200));
        assert_eq!(t.aggregates().failed, 1);
        assert_eq!(t.aggregates().completed, 0);
        assert_eq!(t.open_count(), 0);
    }

    #[test]
    fn worst_twenty_retains_longest_intervals_only() {
        let mut t = RtQueueTracker::new();
        for i in 0..30u64 {
            let id = t.begin(i * 10, info(1));
            // Durations 1..=30 ns; worst 20 should be 11..=30.
            t.complete(id, Some(0), Some(i + 1), i + 2);
        }
        let worst = t.worst_intervals();
        assert_eq!(worst.len(), 20);
        assert_eq!(worst[0].1, 30);
        assert_eq!(worst[19].1, 11);
        assert_eq!(t.aggregates().completed, 30);
        assert_eq!(t.aggregates().total_gpu_ns, (1..=30).sum());
    }

    #[test]
    fn begin_traced_is_noop_when_frame_time_disabled() {
        // Production contract: tracing off must not allocate submit IDs.
        if super::super::enabled() {
            return;
        }
        assert!(begin_traced(0, info(1)).is_none());
    }
}
