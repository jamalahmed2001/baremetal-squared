//! Metal completion wakes (#627) and optional once-per-frame / on-demand timer pumps (`TIMER_FRAME_PUMP`).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

const IDLE: u8 = 0;
const FENCE: u8 = 1;
const POLL: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(IDLE);
static THREAD: OnceLock<Thread> = OnceLock::new();

static FRAME_PUMPED: AtomicBool = AtomicBool::new(false);
static DEMAND: AtomicBool = AtomicBool::new(false);

pub(super) fn enabled() -> bool {
    (baremetal_core::switch_on!(baremetal_core::switches::TIMER_COMPLETION_WAKE)
        || frame_pump())
        && baremetal_core::switch_on!(baremetal_core::switches::TIMER_IDLE)
}

pub(super) fn coalesce_pump() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TIMER_COALESCE_PUMP) || frame_pump()
}

pub(super) fn frame_pump() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TIMER_FRAME_PUMP)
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FramePumpState {
    pub pumped_this_frame: bool,
    pub demand: bool,
}

/// Timer refresh may pump/sync: switch off always allows; on → once/frame or demand (fills/hold-limit fail closed).
pub(super) fn allow_refresh_work(
    enabled: bool,
    state: &mut FramePumpState,
    fills: bool,
    hold_limit: bool,
) -> bool {
    if !enabled {
        return true;
    }
    if hold_limit || fills {
        state.demand = false;
        state.pumped_this_frame = true;
        return true;
    }
    if state.demand {
        state.demand = false;
        state.pumped_this_frame = true;
        return true;
    }
    if !state.pumped_this_frame {
        state.pumped_this_frame = true;
        return true;
    }
    false
}

#[cfg(test)]
fn note_guest_pump_state(state: &mut FramePumpState) {
    state.pumped_this_frame = true;
    state.demand = false;
}

#[cfg(test)]
fn note_frame_state(state: &mut FramePumpState) {
    state.pumped_this_frame = false;
}

#[cfg(test)]
fn note_demand_state(state: &mut FramePumpState) {
    state.demand = true;
}

pub(super) fn frame_pump_delay_ms(pending: bool) -> u64 {
    if pending {
        8
    } else {
        32
    }
}

pub(super) fn allow_timer_refresh_work(fills: bool, hold_limit: bool) -> bool {
    if !frame_pump() {
        return true;
    }
    let mut state = FramePumpState {
        pumped_this_frame: FRAME_PUMPED.load(Ordering::Acquire),
        demand: DEMAND.load(Ordering::Acquire),
    };
    let allow = allow_refresh_work(true, &mut state, fills, hold_limit);
    FRAME_PUMPED.store(state.pumped_this_frame, Ordering::Release);
    DEMAND.store(state.demand, Ordering::Release);
    allow
}

pub(super) fn note_guest_pump() {
    if !frame_pump() {
        return;
    }
    FRAME_PUMPED.store(true, Ordering::Release);
    DEMAND.store(false, Ordering::Release);
}

pub(super) fn note_frame() {
    if !frame_pump() {
        return;
    }
    FRAME_PUMPED.store(false, Ordering::Release);
}

pub(super) fn note_demand() {
    if !frame_pump() {
        return;
    }
    DEMAND.store(true, Ordering::Release);
    wake();
}

pub(super) fn refresh_due_on_contention(pending: bool) -> bool {
    if !pending {
        return false;
    }
    if !frame_pump() {
        return true;
    }
    !FRAME_PUMPED.load(Ordering::Acquire) || DEMAND.load(Ordering::Acquire)
}

pub(super) fn install() {
    let _ = THREAD.set(thread::current());
    baremetal_metal::gfx::set_completion_wake(|| {
        if frame_pump() {
            // Wake only unless a future path arms demand; every-CB note_demand defeated once/frame.
            if frame_pump_completion_arms_demand() {
                note_demand();
            } else {
                wake();
            }
            return;
        }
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

/// Frame-pump CB callbacks arm demand only while fence-held work is pending (s330 hang fix).
/// Idle once/frame stays wake-only; MODE=FENCE means a held queue waits on GPU progress.
fn frame_pump_completion_arms_demand() -> bool {
    MODE.load(Ordering::Acquire) == FENCE
}

pub(super) fn wake() {
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

/// Returns whether to wake after releasing TITLE. A completion can precede publication.
pub(super) fn publish(pending: bool, polling: bool) -> bool {
    // Frame-pump never 1 ms-polls value waits: fence/idle delays + demand wakes only.
    let polling = polling && !frame_pump();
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
    if frame_pump() {
        let pending = MODE.load(Ordering::Acquire) != IDLE;
        thread::park_timeout(Duration::from_millis(frame_pump_delay_ms(pending)));
        return;
    }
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

#[test]
fn frame_pump_cb_completion_wakes_without_arming_demand_when_idle() {
    MODE.store(IDLE, Ordering::Release);
    assert!(
        !frame_pump_completion_arms_demand(),
        "idle CB must not arm demand (s329 timer_pump)"
    );
}

#[test]
fn frame_pump_cb_completion_arms_demand_when_fence_held() {
    MODE.store(FENCE, Ordering::Release);
    assert!(
        frame_pump_completion_arms_demand(),
        "held fence work must arm demand or it starves (s330)"
    );
    MODE.store(IDLE, Ordering::Release);
}

#[test]
fn held_work_is_drained_under_frame_pump() {
    // Once/frame slot consumed; without demand further pumps are skipped → hung held queue.
    let mut s = FramePumpState {
        pumped_this_frame: true,
        demand: false,
    };
    assert!(
        !allow_refresh_work(true, &mut s, false, false),
        "starves without demand after the frame slot"
    );
    // Completion with MODE=FENCE arms demand (see frame_pump_completion_arms_demand).
    note_demand_state(&mut s);
    assert!(
        allow_refresh_work(true, &mut s, false, false),
        "demand from fence completion drains held work"
    );
    assert!(
        !allow_refresh_work(true, &mut s, false, false),
        "demand is single-shot"
    );
}

#[test]
fn frame_pump_allows_once_then_only_on_demand() {
    let mut s = FramePumpState::default();
    assert!(allow_refresh_work(true, &mut s, false, false), "first slot in the frame");
    assert!(!allow_refresh_work(true, &mut s, false, false), "no poll after the slot is used");
    note_demand_state(&mut s);
    assert!(allow_refresh_work(true, &mut s, false, false), "demand re-arms a pump");
    assert!(!allow_refresh_work(true, &mut s, false, false));
    note_frame_state(&mut s);
    assert!(allow_refresh_work(true, &mut s, false, false), "present opens the next slot");
}

#[test]
fn frame_pump_off_matches_the_old_path() {
    let mut s = FramePumpState::default();
    for _ in 0..86 {
        assert!(
            allow_refresh_work(false, &mut s, false, false),
            "switch off must fail closed to always-pump"
        );
    }
}

#[test]
fn guest_pump_consumes_the_frame_slot() {
    let mut s = FramePumpState::default();
    note_guest_pump_state(&mut s);
    assert!(
        !allow_refresh_work(true, &mut s, false, false),
        "timer must not redo guest-visible work a submit already did"
    );
}

#[test]
fn fills_and_hold_limit_fail_closed_to_pumping() {
    let mut s = FramePumpState {
        pumped_this_frame: true,
        demand: false,
    };
    assert!(allow_refresh_work(true, &mut s, true, false));
    s.pumped_this_frame = true;
    s.demand = false;
    assert!(allow_refresh_work(true, &mut s, false, true));
}

#[test]
fn frame_pump_never_uses_one_ms_poll_delay() {
    assert_eq!(frame_pump_delay_ms(true), 8);
    assert_eq!(frame_pump_delay_ms(false), 32);
}

#[test]
fn offline_world_frame_timer_ticks_drop_from_56_to_1_without_demand() {
    // q-s322b-null3 world median: timer_ticks≈56, timer_pump≈56.3 ms → ~1.0 ms/tick.
    // With frame-pump and no mid-frame demand, only the once-per-frame slot runs.
    let mut s = FramePumpState::default();
    let mut allowed = 0u32;
    for _ in 0..56 {
        if allow_refresh_work(true, &mut s, false, false) {
            allowed += 1;
        }
    }
    assert_eq!(allowed, 1);
    let old_ms = 56.3;
    let new_ms = old_ms * (allowed as f64) / 56.0;
    assert!(
        (new_ms - 1.005).abs() < 0.02,
        "ESTIMATE timer_pump {new_ms:.3} ms from {allowed}/56 ticks of {old_ms} ms"
    );
}

#[test]
fn refresh_due_on_contention_drops_lock_while_waiting() {
    assert!(refresh_due_logic(false, true, false, true), "old path marks due whenever pending");
    assert!(!refresh_due_logic(true, true, false, true), "already pumped, no demand: drop the lock");
    assert!(refresh_due_logic(true, true, true, true), "demand still asks the holder");
    assert!(!refresh_due_logic(true, false, false, false), "nothing pending");
    assert!(refresh_due_logic(true, false, false, true), "unused frame slot still asks");
}

#[cfg(test)]
fn refresh_due_logic(frame_pump_on: bool, pumped: bool, demand: bool, pending: bool) -> bool {
    if !pending {
        return false;
    }
    if !frame_pump_on {
        return true;
    }
    !pumped || demand
}
