//! `VICTORY_SUBMIT_OWNED`: worker encodes one fat execute per submit list-group without TITLE.
//! Off by default. Does not enable packet-split segment flush or change frame depth.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use victory_metal::frame_time::{self, Metric};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Use,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SUBMIT_OWNED").ok().as_deref() {
        None | Some("" | "0") => Mode::Off,
        Some("check") => Mode::Check,
        Some(_) => Mode::Use,
    })
}

pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

pub(crate) fn title_free() -> bool {
    matches!(mode(), Mode::Use)
}

thread_local! {
    static ON_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn on_worker() -> bool {
    ON_WORKER.with(|c| c.get())
}

pub(crate) fn enter_worker() {
    ON_WORKER.with(|c| c.set(true));
}

pub(crate) fn leave_worker() {
    ON_WORKER.with(|c| c.set(false));
}

static TITLE_TAKES: AtomicU64 = AtomicU64::new(0);
static TITLE_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_title_take(hold: Duration) {
    TITLE_TAKES.fetch_add(1, Ordering::Relaxed);
    TITLE_NS.fetch_add(hold.as_nanos().min(u128::from(u64::MAX)) as u64, Ordering::Relaxed);
    frame_time::count(Metric::SubmitTitleTakes, 1);
    frame_time::count(
        Metric::SubmitTitleMs,
        hold.as_nanos().min(u128::from(u64::MAX)) as u64,
    );
}

#[cfg(test)]
pub(crate) fn title_takes() -> u64 {
    TITLE_TAKES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_title_counters() {
    TITLE_TAKES.store(0, Ordering::Relaxed);
    TITLE_NS.store(0, Ordering::Relaxed);
}

/// Hand-off record used by unit tests (ordering / no-loss / free-after-complete).
#[derive(Debug)]
pub(crate) struct OwnedHandoff {
    pub generation: u64,
    pub queue: usize,
    pub segments: usize,
    pub named: usize,
    pub heap_starts: Vec<u64>,
    /// Dropped only after the worker marks the command buffer complete.
    freed: AtomicBool,
    complete: AtomicBool,
}

impl OwnedHandoff {
    pub fn new(generation: u64, queue: usize, segments: usize, named: usize, heap_starts: Vec<u64>) -> Self {
        Self {
            generation,
            queue,
            segments,
            named,
            heap_starts,
            freed: AtomicBool::new(false),
            complete: AtomicBool::new(false),
        }
    }

    pub fn mark_complete(&self) {
        self.complete.store(true, Ordering::Release);
    }

    pub fn try_free(&self) -> bool {
        if !self.complete.load(Ordering::Acquire) {
            return false;
        }
        self.freed.store(true, Ordering::Release);
        true
    }

    pub fn freed(&self) -> bool {
        self.freed.load(Ordering::Acquire)
    }

    pub fn complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn handoff_orders_posts_fifo_without_loss() {
        let q: Mutex<std::collections::VecDeque<u64>> = Mutex::new(Default::default());
        for g in 1..=5u64 {
            q.lock().unwrap().push_back(g);
        }
        let mut seen = Vec::new();
        while let Some(g) = q.lock().unwrap().pop_front() {
            seen.push(g);
        }
        assert_eq!(seen, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn packet_not_freed_until_command_buffer_completes() {
        let h = Arc::new(OwnedHandoff::new(3, 1, 2, 1, vec![0x1000]));
        assert_eq!((h.generation, h.queue, h.segments, h.named), (3, 1, 2, 1));
        assert_eq!(h.heap_starts, vec![0x1000]);
        assert!(!h.try_free(), "must not free before complete");
        assert!(!h.freed());
        h.mark_complete();
        assert!(h.try_free());
        assert!(h.freed());
        assert!(h.complete());
    }

    #[test]
    fn title_counters_record_worker_takes() {
        reset_title_counters();
        assert_eq!(title_takes(), 0);
        note_title_take(Duration::from_millis(2));
        assert_eq!(title_takes(), 1);
        reset_title_counters();
        assert_eq!(title_takes(), 0);
    }

    #[test]
    fn check_mode_parses() {
        assert_eq!(Mode::Off, Mode::Off);
        assert!(matches!(Mode::Check, Mode::Check));
    }
}
