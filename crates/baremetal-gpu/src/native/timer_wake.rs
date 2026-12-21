//! Let Metal completion drive fence progress, as Halfwave does with its completion worker (#627).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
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

// Bumped on every Metal command-buffer completion; coalesce skip detects new completions via this.
static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);
// PUMP_LAST_NS written before PUMP_NOTED_SEQ: reader with fresh PUMP_NOTED_SEQ always sees matching PUMP_LAST_NS.
static PUMP_NOTED_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
static PUMP_LAST_NS: AtomicU64 = AtomicU64::new(0);

fn current_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    // Bias by 10s so timestamps are never 0 ("no pump yet") and test subtractions never saturate to 0.
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 10_000_000_000
}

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
    // Completion seq and wall-ns captured the last time pumped() was called.
    last_completion: u64,
    last_ns: u64,
}

impl PumpHandoff {
    // A submit can stall before getting TITLE. Yield once between actual
    // pumps so a waiting submit never becomes the only driver of progress.
    pub(super) fn should_run(&mut self, submit_imminent: bool) -> bool {
        if submit_imminent && !self.yielded {
            self.yielded = true;
            return false;
        }
        // Suppress redundant pumps: skip if no new completion arrived and last pump ran <2 ms ago.
        if !submit_imminent && coalesce_pump() && self.last_ns != 0 {
            let seq = COMPLETION_SEQ.load(Ordering::Acquire);
            if seq == self.last_completion
                && current_ns().saturating_sub(self.last_ns) < 2_000_000
            {
                return false;
            }
        }
        true
    }

    pub(super) fn pumped(&mut self) {
        self.yielded = false;
        if coalesce_pump() {
            self.last_completion = COMPLETION_SEQ.load(Ordering::Acquire);
            self.last_ns = current_ns();
        }
    }
}

pub(super) fn install() {
    let _ = THREAD.set(thread::current());
    baremetal_metal::gfx::set_completion_wake(|| {
        COMPLETION_SEQ.fetch_add(1, Ordering::AcqRel);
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

/// True when no new GPU completion arrived since the last pump and the pump ran <2 ms ago.
pub(super) fn pump_coalesce_skip() -> bool {
    if !coalesce_pump() {
        return false;
    }
    let seq = COMPLETION_SEQ.load(Ordering::Acquire);
    let noted = PUMP_NOTED_SEQ.load(Ordering::Acquire);
    if seq != noted {
        return false;
    }
    let last_ns = PUMP_LAST_NS.load(Ordering::Relaxed);
    if last_ns == 0 {
        return false;
    }
    current_ns().saturating_sub(last_ns) < 2_000_000
}

/// Snapshot of the current Metal completion sequence (take BEFORE `pump()` so completions
/// arriving during `pump()` are never falsely marked as already handled).
pub(super) fn completion_seq() -> u64 {
    COMPLETION_SEQ.load(Ordering::Acquire)
}

/// Publishes the pre-pump completion `seq` and timestamp so the pre-lock skip suppresses
/// redundant TITLE grabs without masking completions that arrived during `pump()`.
pub(super) fn note_pump(seq: u64) {
    if !coalesce_pump() {
        return;
    }
    PUMP_LAST_NS.store(current_ns(), Ordering::Relaxed);
    PUMP_NOTED_SEQ.store(seq, Ordering::Release);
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

#[test]
fn pump_handoff_suppresses_on_recent_pump_no_new_completion() {
    // All tests run with --test-threads=1, so global mutation is safe.
    COMPLETION_SEQ.store(5, Ordering::SeqCst);
    PUMP_NOTED_SEQ.store(u64::MAX, Ordering::SeqCst);
    PUMP_LAST_NS.store(0, Ordering::SeqCst);

    let mut h = PumpHandoff::default();
    // No prior pump (last_ns==0) → must run regardless of seq match.
    assert!(h.should_run(false), "first run must proceed when no prior pump");
    h.pumped(); // records seq=5, last_ns=now

    // Same seq, pump ran just now → suppress.
    assert!(!h.should_run(false), "must skip: no new completion and pump was just now");

    // New completion arrives → seq mismatch → must run.
    COMPLETION_SEQ.fetch_add(1, Ordering::SeqCst);
    assert!(h.should_run(false), "new completion must unblock pump");
    h.pumped(); // records seq=6

    // Imminent submit always gets one yield slot regardless.
    assert!(!h.yielded);
    assert!(!h.should_run(true), "first imminent call must yield");
    assert!(h.yielded);
    assert!(h.should_run(true), "second imminent call must run (already yielded)");
}

#[test]
fn pump_coalesce_skip_lifecycle() {
    COMPLETION_SEQ.store(10, Ordering::SeqCst);
    PUMP_NOTED_SEQ.store(10, Ordering::SeqCst);
    // Pump ran 1 ms ago — within the 2 ms window.
    let recent = current_ns().saturating_sub(1_000_000);
    PUMP_LAST_NS.store(recent, Ordering::SeqCst);

    // Same seq, recent pump → skip pre-lock TITLE acquisition.
    assert!(pump_coalesce_skip(), "should skip when recent pump and no new completion");

    // New completion → seq mismatch → must not skip.
    COMPLETION_SEQ.fetch_add(1, Ordering::SeqCst);
    assert!(!pump_coalesce_skip(), "new completion must unblock pre-lock skip");

    // After noting the pre-pump seq the skip re-arms.
    let seq = completion_seq();
    note_pump(seq);
    assert!(pump_coalesce_skip(), "note_pump must re-arm the skip");

    // Completion arriving during pump (after pre-pump snapshot) must NOT be masked.
    let before = completion_seq();
    COMPLETION_SEQ.fetch_add(1, Ordering::SeqCst);
    note_pump(before);
    assert!(!pump_coalesce_skip(), "in-flight completion during pump must still trigger next pump");
}

#[test]
fn pump_coalesce_skip_expires_after_two_ms() {
    COMPLETION_SEQ.store(20, Ordering::SeqCst);
    PUMP_NOTED_SEQ.store(20, Ordering::SeqCst);
    // Pump ran 3 ms ago — older than the 2 ms window.
    let old = current_ns().saturating_sub(3_000_000);
    PUMP_LAST_NS.store(old, Ordering::SeqCst);
    assert!(!pump_coalesce_skip(), "must allow after 2 ms window expires");
}
