//! Let Metal completion drive fence progress, as Halfwave does with its completion worker (#627).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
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

/// Max defer while `submit_worker` has a light queue (`depth <= SUBMIT_DEFER_MAX_DEPTH`)
/// or title threads contend on `TITLE`.
pub(super) const SUBMIT_DEFER_BUDGET: Duration = Duration::from_micros(1500);
/// Above this queue depth, `submit_worker` is backed up and `timer` helps run `pump()` immediately.
pub(super) const SUBMIT_DEFER_MAX_DEPTH: usize = 4;
static PUMP_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_pump_ran() { PUMP_EPOCH.fetch_add(1, Ordering::Release); }
pub(super) fn pump_epoch() -> u64 { PUMP_EPOCH.load(Ordering::Acquire) }

#[derive(Debug)]
pub(super) struct SubmitDeferWindow {
    budget: Duration,
    first_deferred: Option<Instant>,
    pump_epoch_seen: u64,
}

impl SubmitDeferWindow {
    pub(super) fn new(budget: Duration) -> Self {
        Self { budget, first_deferred: None, pump_epoch_seen: 0 }
    }

    pub(super) fn reset(&mut self, epoch: u64) {
        self.first_deferred = None;
        self.pump_epoch_seen = epoch;
    }

    /// Defers timer `pump()` within `budget` when `submit_worker`'s queue is light
    /// (`submit_depth <= SUBMIT_DEFER_MAX_DEPTH`); immediately returns `false` on fence wait,
    /// backed-up submit queue, or idle.
    pub(super) fn should_defer_at(
        &mut self,
        now: Instant,
        epoch: u64,
        submit_active: bool,
        submit_depth: usize,
        title_contended: bool,
        fence_waiter_active: bool,
    ) -> bool {
        if epoch != self.pump_epoch_seen {
            self.reset(epoch);
        }
        if fence_waiter_active
            || submit_depth > SUBMIT_DEFER_MAX_DEPTH
            || (!submit_active && !title_contended)
        {
            self.first_deferred = None;
            return false;
        }
        let start = *self.first_deferred.get_or_insert(now);
        now.saturating_duration_since(start) < self.budget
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

static LAST_STUCK_SCAN: Mutex<Option<Instant>> = Mutex::new(None);

/// Checking for a wedged queue can walk every fence and read title memory. Keep it off the
/// regular progress path between checks. The stuck threshold remains two seconds.
pub(super) fn stuck_scan_due() -> bool {
    if !enabled() && !coalesce_pump() {
        return true;
    }
    let mut last = LAST_STUCK_SCAN.lock().unwrap_or_else(|e| e.into_inner());
    take_scan(&mut last, Instant::now())
}

/// Read-only peek of [`stuck_scan_due`] without consuming the 100 ms interval.
pub(super) fn stuck_scan_ready() -> bool {
    (!enabled() && !coalesce_pump())
        || scan_ready(*LAST_STUCK_SCAN.lock().unwrap_or_else(|e| e.into_inner()), Instant::now())
}

fn scan_ready(last: Option<Instant>, now: Instant) -> bool {
    !last.is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(100))
}

fn take_scan(last: &mut Option<Instant>, now: Instant) -> bool {
    if !scan_ready(*last, now) {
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
fn submit_defer_window_absorbs_rapid_wakes_and_never_starves_fence_waiters_or_stalled_submits() {
    let t0 = Instant::now();
    let mut win = SubmitDeferWindow::new(SUBMIT_DEFER_BUDGET);
    assert!(SUBMIT_DEFER_BUDGET <= Duration::from_micros(1500));
    assert_eq!(SUBMIT_DEFER_MAX_DEPTH, 4);

    // Rapid Metal completion wakes during light submit prep all defer within the 1.5 ms budget.
    for us in [0, 250, 500, 1000, 1499] {
        assert!(
            win.should_defer_at(t0 + Duration::from_micros(us), 1, true, 1, false, false),
            "should defer at +{us}us while submit_worker queue is light"
        );
    }

    // Once the 1.5 ms budget expires without an actual pump, timer MUST run FullRefresh (no deadlock).
    assert!(
        !win.should_defer_at(t0 + SUBMIT_DEFER_BUDGET, 1, true, 1, false, false),
        "expired defer budget must allow timer pump"
    );

    // An actual pump (`epoch` advances) refreshes the window cleanly for the next light submit.
    assert!(win.should_defer_at(t0 + Duration::from_millis(2), 2, true, SUBMIT_DEFER_MAX_DEPTH, false, false));

    // Once submit_worker backs up past SUBMIT_DEFER_MAX_DEPTH (> 4), timer immediately helps pump
    // even if TITLE is contended so submit_worker never stalls guest threads in submit_enqueue.
    assert!(
        !win.should_defer_at(
            t0 + Duration::from_micros(2100),
            2,
            true,
            SUBMIT_DEFER_MAX_DEPTH + 1,
            true,
            false,
        ),
        "heavy submit queue (>4) must immediately allow timer pump"
    );

    // Any active guest `fence_wait` immediately cancels deferral (zero fence starvation).
    assert!(!win.should_defer_at(t0 + Duration::from_millis(3), 2, true, 1, false, true));

    // Idle or pacing submit worker with no TITLE contention immediately pumps.
    assert!(!win.should_defer_at(t0 + Duration::from_millis(4), 2, false, 0, false, false));
}

#[test]
fn stuck_scan_ready_peeks_without_consuming_the_interval() {
    let start = Instant::now();
    let mut last = None;
    assert!(scan_ready(last, start));
    assert!(take_scan(&mut last, start));
    assert!(!scan_ready(last, start + Duration::from_millis(99)));
    assert!(scan_ready(last, start + Duration::from_millis(100)));
    assert!(take_scan(&mut last, start + Duration::from_millis(100)));
}
