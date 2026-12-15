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
    pub wall: u64,
    pub cpu: u64,
    pub gpu: u64,
    pub overlap: u64,
    pub gpu_complete: bool,
}

/// Keep two presents of callback slack. A long-running command buffer must not delay frame
/// logs indefinitely. Its window reports partial GPU time and a failed coverage check.
pub(super) const LAG: usize = 2;

pub(super) struct Tracker<T> {
    last: Option<u64>,
    cpu: Union,
    gpu: Union,
    unknown_gpu: Union,
    active_cpu: BTreeMap<u64, usize>,
    active_gpu: BTreeMap<u64, usize>,
    windows: VecDeque<(Window, T)>,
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
        }
    }

    pub(super) fn start(&mut self, clock: u64) {
        self.last = Some(clock);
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

    pub(super) fn present(&mut self, end: u64, tag: T) -> Option<Totals<T>> {
        let start = self.last.replace(end).expect("enabled trace");
        if let Some((&active, _)) = self.active_cpu.first_key_value() {
            self.cpu.insert(Window {
                start: active.max(start),
                end,
            });
        }
        self.windows.push_back((Window { start, end }, tag));
        if self.windows.len() <= LAG {
            return None;
        }

        let (window, tag) = self.windows.pop_front().expect("queued window");
        let cpu = self.cpu.in_window(window).map(Window::duration).sum();
        let gpu = self.gpu.in_window(window).map(Window::duration).sum();
        let overlap = self.cpu.overlap(&self.gpu, window);
        let gpu_complete = self.active_gpu.range(..window.end).next().is_none()
            && self.unknown_gpu.in_window(window).next().is_none();
        self.cpu.discard_through(window.end);
        self.gpu.discard_through(window.end);
        self.unknown_gpu.discard_through(window.end);
        Some(Totals {
            tag,
            wall: window.duration(),
            cpu,
            gpu,
            overlap,
            gpu_complete,
        })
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
        assert!(trace.present(20, 1).is_none());
        trace.cpu_end(12, 23);
        trace.gpu_end(16, 26, Some(Window { start: 18, end: 25 }));
        trace.gpu_end(15, 27, Some(Window { start: 17, end: 21 }));
        assert!(trace.present(30, 2).is_none());
        let first = trace.present(40, 3).unwrap();
        assert_eq!(
            (first.tag, first.wall, first.cpu, first.gpu, first.overlap),
            (1, 10, 8, 3, 3)
        );
        assert!(first.gpu_complete);
        let second = trace.present(50, 4).unwrap();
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
        assert_eq!(trace.present(60, 5).unwrap().gpu, 0);
    }

    #[test]
    fn marks_unreported_and_invalid_gpu_timestamps_without_delaying_presents() {
        let mut trace = Tracker::new();
        trace.start(10);
        trace.gpu_start(15);
        assert!(trace.present(20, ()).is_none());
        assert!(trace.present(30, ()).is_none());
        assert!(!trace.present(40, ()).unwrap().gpu_complete);
        trace.gpu_end(15, 41, Some(Window { start: 1, end: 2 }));
        trace.gpu_start(44);
        trace.gpu_end(44, 46, None);
        assert!(!trace.present(50, ()).unwrap().gpu_complete);
        assert!(!trace.present(60, ()).unwrap().gpu_complete);
        assert!(!trace.present(70, ()).unwrap().gpu_complete);
        assert!(trace.present(80, ()).unwrap().gpu_complete);
    }
}
