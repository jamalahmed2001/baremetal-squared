//! Disjoint host-clock intervals for the frame timing diagnostic.

use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub start: u64,
    pub end: u64,
}

impl Window {
    fn duration(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    fn clip(self, window: Self) -> Self {
        Self {
            start: self.start.max(window.start),
            end: self.end.min(window.end),
        }
    }
}

#[derive(Default)]
struct Union(Vec<Window>);

impl Union {
    fn insert(&mut self, span: Window) {
        if span.start >= span.end {
            return;
        }
        let first = self.0.partition_point(|entry| entry.end < span.start);
        let last = self.0.partition_point(|entry| entry.start <= span.end);
        if first == last {
            self.0.insert(first, span);
        } else {
            self.0[first] = Window {
                start: self.0[first].start.min(span.start),
                end: self.0[last - 1].end.max(span.end),
            };
            self.0.drain(first + 1..last);
        }
    }

    fn in_window(&self, window: Window) -> impl Iterator<Item = Window> + '_ {
        let first = self.0.partition_point(|entry| entry.end <= window.start);
        self.0[first..]
            .iter()
            .take_while(move |entry| entry.start < window.end)
            .map(move |entry| entry.clip(window))
    }

    fn overlap(&self, other: &Self, window: Window) -> u64 {
        let mut cpu_spans = self.in_window(window).peekable();
        let mut gpu_spans = other.in_window(window).peekable();
        let mut overlap = 0;
        while let (Some(cpu), Some(gpu)) = (cpu_spans.peek(), gpu_spans.peek()) {
            overlap += cpu.clip(*gpu).duration();
            if cpu.end <= gpu.end {
                cpu_spans.next();
            } else {
                gpu_spans.next();
            }
        }
        overlap
    }

    fn discard_through(&mut self, end: u64) {
        let first = self.0.partition_point(|entry| entry.end <= end);
        self.0.drain(..first);
    }
}

pub(super) struct Totals<T> {
    pub tag: T,
    /// Logical frame id recorded for this window, when one was assigned.
    pub frame_id: Option<u64>,
    pub wall: u64,
    pub cpu: u64,
    pub gpu: u64,
    pub overlap: u64,
    pub gpu_complete: bool,
}

/// Keep two presents of callback slack. A long-running command buffer must not delay frame
/// logs indefinitely. Its window reports partial GPU time and a failed coverage check.
pub(super) const LAG: usize = 2;

/// Nanoseconds of a present window covered by neither CPU nor GPU unions.
#[inline]
pub(super) fn unaccounted_ns(wall: u64, cpu: u64, gpu: u64, overlap: u64) -> u64 {
    // covered = cpu ∪ gpu = cpu + gpu − overlap
    wall.saturating_sub(cpu.saturating_add(gpu).saturating_sub(overlap))
}

pub(super) struct Tracker<T> {
    last: Option<u64>,
    cpu: Union,
    gpu: Union,
    unknown_gpu: Union,
    active_cpu: BTreeMap<u64, usize>,
    active_gpu: BTreeMap<u64, usize>,
    /// Present windows carry the logical frame id assigned at record time (not a parallel counter).
    windows: VecDeque<(Window, T, Option<u64>)>,
    /// Next logical frame id to hand out; advances only in [`Self::record_frame`].
    next_id: u64,
    /// Frame recorded and not yet closed by present / abandon.
    open: Option<u64>,
}

impl<T> Tracker<T> {
    pub(super) const fn new() -> Self {
        Self {
            last: None,
            cpu: Union(Vec::new()),
            gpu: Union(Vec::new()),
            unknown_gpu: Union(Vec::new()),
            active_cpu: BTreeMap::new(),
            active_gpu: BTreeMap::new(),
            windows: VecDeque::new(),
            next_id: 0,
            open: None,
        }
    }

    pub(super) fn start(&mut self, clock: u64) {
        self.last = Some(clock);
    }

    /// One new logical frame for a frame that will be recorded (not put-off / dropped).
    pub(super) fn record_frame(&mut self) -> u64 {
        let id = self.next_id.saturating_add(1);
        self.next_id = id;
        self.open = Some(id);
        id
    }

    /// The open recorded frame, if any (shared by execution and presentation).
    pub(super) fn open_frame(&self) -> Option<u64> {
        self.open
    }

    /// Put-off / dropped after a speculative record: roll the id back so it is not consumed.
    pub(super) fn abandon_frame(&mut self) {
        if self.open.take().is_some() {
            self.next_id = self.next_id.saturating_sub(1);
        }
    }

    pub(super) fn cpu_start(&mut self, clock: u64) {
        *self.active_cpu.entry(clock).or_default() += 1;
    }

    pub(super) fn cpu_end(&mut self, start: u64, end: u64) {
        remove(&mut self.active_cpu, start);
        self.cpu.insert(Window { start, end });
    }

    pub(super) fn gpu_start(&mut self, clock: u64) {
        *self.active_gpu.entry(clock).or_default() += 1;
    }

    pub(super) fn gpu_end(&mut self, submitted: u64, callback: u64, execution: Option<Window>) {
        remove(&mut self.active_gpu, submitted);
        match execution {
            Some(span) if span.start >= submitted && span.end <= callback => self.gpu.insert(span),
            _ => self.unknown_gpu.insert(Window {
                start: submitted,
                end: callback,
            }),
        }
    }

    /// Closes the current present window. Returns `(frame_id just closed, lagged totals)`.
    /// A put-off that never recorded yields `frame_id = None` and does not advance `next_id`.
    pub(super) fn present(&mut self, end: u64, tag: T) -> (Option<u64>, Option<Totals<T>>) {
        let start = self.last.replace(end).expect("enabled trace");
        if let Some((&active, _)) = self.active_cpu.first_key_value() {
            self.cpu.insert(Window {
                start: active.max(start),
                end,
            });
        }
        let frame_id = self.open.take();
        self.windows.push_back((Window { start, end }, tag, frame_id));
        if self.windows.len() <= LAG {
            return (frame_id, None);
        }

        let (window, tag, lagged_id) = self.windows.pop_front().expect("queued window");
        let cpu = self.cpu.in_window(window).map(Window::duration).sum();
        let gpu = self.gpu.in_window(window).map(Window::duration).sum();
        let overlap = self.cpu.overlap(&self.gpu, window);
        let gpu_complete = self.active_gpu.range(..window.end).next().is_none()
            && self.unknown_gpu.in_window(window).next().is_none();
        self.cpu.discard_through(window.end);
        self.gpu.discard_through(window.end);
        self.unknown_gpu.discard_through(window.end);
        (
            frame_id,
            Some(Totals {
                tag,
                frame_id: lagged_id,
                wall: window.duration(),
                cpu,
                gpu,
                overlap,
                gpu_complete,
            }),
        )
    }
}

fn remove(active: &mut BTreeMap<u64, usize>, start: u64) {
    if let std::collections::btree_map::Entry::Occupied(mut entry) = active.entry(start) {
        *entry.get_mut() -= 1;
        if *entry.get() == 0 {
            entry.remove();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_nested_and_live_cpu_scopes_and_overlapping_gpu_buffers_to_the_same_window() {
        let mut trace = Tracker::new();
        trace.start(10);
        trace.cpu_start(12);
        trace.cpu_start(13);
        trace.cpu_end(13, 16);
        trace.gpu_start(15);
        trace.gpu_start(16);
        assert!(trace.present(20, 1).1.is_none());
        trace.cpu_end(12, 23);
        trace.gpu_end(16, 26, Some(Window { start: 18, end: 25 }));
        trace.gpu_end(15, 27, Some(Window { start: 17, end: 21 }));
        assert!(trace.present(30, 2).1.is_none());
        let first = trace.present(40, 3).1.unwrap();
        assert_eq!(
            (first.tag, first.wall, first.cpu, first.gpu, first.overlap),
            (1, 10, 8, 3, 3)
        );
        assert!(first.gpu_complete);
        let second = trace.present(50, 4).1.unwrap();
        assert_eq!(
            (
                second.tag,
                second.wall,
                second.cpu,
                second.gpu,
                second.overlap
            ),
            (2, 10, 3, 5, 3)
        );
        assert!(second.gpu_complete);
        assert_eq!(trace.present(60, 5).1.unwrap().gpu, 0);
    }

    #[test]
    fn marks_unreported_and_invalid_gpu_timestamps_without_delaying_presents() {
        let mut trace = Tracker::new();
        trace.start(10);
        trace.gpu_start(15);
        assert!(trace.present(20, ()).1.is_none());
        assert!(trace.present(30, ()).1.is_none());
        assert!(!trace.present(40, ()).1.unwrap().gpu_complete);
        trace.gpu_end(15, 41, Some(Window { start: 1, end: 2 }));
        trace.gpu_start(44);
        trace.gpu_end(44, 46, None);
        assert!(!trace.present(50, ()).1.unwrap().gpu_complete);
        assert!(!trace.present(60, ()).1.unwrap().gpu_complete);
        assert!(!trace.present(70, ()).1.unwrap().gpu_complete);
        assert!(trace.present(80, ()).1.unwrap().gpu_complete);
    }

    #[test]
    fn logical_frame_id_is_shared_across_record_execute_and_present() {
        let mut trace = Tracker::new();
        trace.start(0);
        let id = trace.record_frame();
        assert_eq!(id, 1);
        // Execution observes the same open id (GPU completion has no separate counter).
        assert_eq!(trace.open_frame(), Some(id));
        let (presented, unions) = trace.present(10, ());
        assert_eq!(presented, Some(id));
        assert!(unions.is_none());
        assert!(trace.open_frame().is_none());

        let id2 = trace.record_frame();
        assert_eq!(id2, 2);
        assert_eq!(trace.open_frame(), Some(id2));
        let (presented2, _) = trace.present(20, ());
        assert_eq!(presented2, Some(id2));
        let (presented3, lagged) = trace.present(30, ());
        assert!(presented3.is_none());
        let lagged = lagged.expect("first window after lag");
        assert_eq!(lagged.frame_id, Some(id));
    }

    #[test]
    fn put_off_or_dropped_frame_does_not_consume_a_logical_frame_id() {
        let mut trace = Tracker::new();
        trace.start(0);
        // Put-off that never recorded: present closes a timing window with no id.
        let (id, _) = trace.present(10, ());
        assert!(id.is_none());
        assert_eq!(trace.record_frame(), 1);

        // Speculative record then abandon (put-off after arming): id is rolled back.
        let speculative = trace.record_frame();
        assert_eq!(speculative, 2);
        trace.abandon_frame();
        assert!(trace.open_frame().is_none());
        assert_eq!(trace.record_frame(), 2);
    }

    #[test]
    fn unaccounted_union_is_wall_minus_cpu_or_gpu_coverage() {
        // wall=10, cpu=8, gpu=5, overlap=4 → covered=9 → unaccounted=1
        assert_eq!(unaccounted_ns(10_000_000, 8_000_000, 5_000_000, 4_000_000), 1_000_000);
        // Fully covered by CPU alone.
        assert_eq!(unaccounted_ns(10, 10, 0, 0), 0);
        // Idle GPU + idle CPU: the whole wall is the #1085 gap.
        assert_eq!(unaccounted_ns(8_504_000_000, 17_900_000, 2_500_000, 0), 8_483_600_000);
    }
}
