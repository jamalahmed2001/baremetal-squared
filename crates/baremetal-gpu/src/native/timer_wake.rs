//! Let Metal completion drive fence progress, as Halfwave does with its completion worker (#627).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

const IDLE: u8 = 0;
const FENCE: u8 = 1;
const POLL: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(IDLE);
static THREAD: OnceLock<Thread> = OnceLock::new();

pub(super) fn enabled() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TIMER_COMPLETION_WAKE)
        && baremetal_core::switch_on!(baremetal_core::switches::TIMER_IDLE)
}

pub(super) fn coalesce_pump() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TIMER_COALESCE_PUMP)
}

// Only the submission holding ORDER can arm this hint. The timer can read it
// while owning TITLE, including at the end of another thread's TITLE guard.
static SUBMIT_IMMINENT: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
pub(super) struct SubmitHandoff(bool);

impl SubmitHandoff {
    pub(super) fn arm(&mut self) {
        if !self.0 && coalesce_pump() {
            SUBMIT_IMMINENT.store(true, Ordering::Release);
            self.0 = true;
        }
    }

    pub(super) fn imminent() -> bool {
        SUBMIT_IMMINENT.load(Ordering::Acquire)
    }
}

impl Drop for SubmitHandoff {
    fn drop(&mut self) {
        if self.0 {
            SUBMIT_IMMINENT.store(false, Ordering::Release);
        }
    }
}

#[derive(Default)]
pub(super) struct PumpHandoff {
    yielded: bool,
}

impl PumpHandoff {
    // A submit can stall before getting TITLE. Yield once between actual
    // pumps so a waiting submit never becomes the only driver of progress.
    pub(super) fn should_run(&mut self, submit_imminent: bool) -> bool {
        if submit_imminent && !self.yielded {
            self.yielded = true;
            return false;
        }
        true
    }

    pub(super) fn pumped(&mut self) {
        self.yielded = false;
    }
}

pub(super) fn install() {
    let _ = THREAD.set(thread::current());
    baremetal_metal::gfx::set_completion_wake(|| {
        if wake_on_completion(MODE.load(Ordering::Acquire), coalesce_pump()) {
            wake();
        }
    });
}

fn wake_on_completion(mode: u8, coalesce: bool) -> bool {
    // Every command buffer calls back. The 1 ms poll already covers CPU
    // stores, retries and unrelated completions while a polling head exists.
    mode == FENCE || (mode == POLL && !coalesce)
}

pub(super) fn wake() {
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

/// Returns whether to wake after releasing TITLE. A completion can precede publication.
pub(super) fn publish(pending: bool, polling: bool) -> bool {
    let mode = match (pending, polling) {
        (_, true) => POLL,
        (true, false) => FENCE,
        _ => IDLE,
    };
    mode > MODE.swap(mode, Ordering::AcqRel)
}

fn delay(mode: u8) -> Duration {
    // Keep a fallback for missed notifications, failed commands and fence rewinds.
    Duration::from_millis(match mode {
        POLL => 1,
        FENCE => 8,
        _ => 32,
    })
}

pub(super) fn wait() {
    thread::park_timeout(delay(MODE.load(Ordering::Acquire)));
}

/// Checking for a wedged queue can walk every fence and read title memory. Keep it off the
/// regular progress path between checks. The stuck threshold remains two seconds.
pub(super) fn stuck_scan_due() -> bool {
    if !enabled() && !coalesce_pump() {
        return true;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    take_scan(&mut last, Instant::now())
}

fn take_scan(last: &mut Option<Instant>, now: Instant) -> bool {
    if last.is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(100)) {
        return false;
    }
    *last = Some(now);
    true
}

#[test]
fn a_clear_stuck_scan_also_limits_the_next_check() {
    let start = Instant::now();
    let mut last = None;
    assert!(take_scan(&mut last, start));
    assert!(!take_scan(&mut last, start + Duration::from_millis(99)));
    assert!(take_scan(&mut last, start + Duration::from_millis(100)));
    assert!(!take_scan(&mut last, start + Duration::from_millis(101)));
}

#[test]
fn externally_written_values_keep_the_short_retry() {
    assert_eq!(delay(POLL), Duration::from_millis(1));
    assert_eq!(delay(FENCE), Duration::from_millis(8));
    assert_eq!(delay(IDLE), Duration::from_millis(32));
}

#[test]
fn completion_wakes_fence_mode_but_does_not_interrupt_short_polls() {
    assert!(!wake_on_completion(IDLE, true));
    assert!(wake_on_completion(FENCE, true));
    assert!(!wake_on_completion(POLL, true));
    assert!(wake_on_completion(POLL, false));
}
