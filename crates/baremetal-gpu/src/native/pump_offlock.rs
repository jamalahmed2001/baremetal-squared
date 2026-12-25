//! `BAREMETAL_PUMP_OFFLOCK`: defer REFRESH_DUE refresh until after TITLE unlock; coalesce per submit (s344).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    fn from_switch() -> Self {
        match baremetal_core::switches::PUMP_OFFLOCK.var().as_deref() {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn check(self) -> bool {
        matches!(self, Self::Check)
    }
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(|c| c.get()) {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(Mode::from_switch)
}

pub(super) fn enabled() -> bool {
    mode().enabled()
}

/// True when `TitleGuard::drop` should mark a deferred refresh instead of calling `refresh` under
/// the current Hold*.
pub(super) fn should_defer() -> bool {
    enabled() && !FLUSHING.with(|f| f.get())
}

pub(super) fn enter_flush() {
    FLUSHING.with(|f| f.set(true));
}

pub(super) fn leave_flush() {
    FLUSHING.with(|f| f.set(false));
}

static DEFERRED: AtomicBool = AtomicBool::new(false);
/// Process-wide active `submit_now` coalesce depth (paired with `DEFERRED` via `SeqCst` so no
/// unrelated thread steals a deferred refresh mid-submit and no flush is lost across threads).
static COALESCE_ACTIVE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static FLUSHING: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static TEST_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_mode(mode: Option<Mode>) {
    TEST_MODE.with(|c| c.set(mode));
    DEFERRED.store(false, Ordering::SeqCst);
    COALESCE_ACTIVE.store(0, Ordering::SeqCst);
    FLUSHING.with(|f| f.set(false));
}

pub(super) fn mark_deferred() {
    DEFERRED.store(true, Ordering::SeqCst);
}

pub(super) fn clear_deferred() {
    DEFERRED.store(false, Ordering::SeqCst);
}

pub(super) fn deferred() -> bool {
    DEFERRED.load(Ordering::Acquire)
}

/// Begin coalescing deferred pumps for one `submit_now` (nested-safe, cross-thread visible).
/// Returns `true` when this guard incremented `COALESCE_ACTIVE` and must pair with [`end_coalesce`].
pub(super) fn begin_coalesce() -> bool {
    if !enabled() {
        return false;
    }
    COALESCE_ACTIVE.fetch_add(1, Ordering::SeqCst);
    true
}

pub(super) fn end_coalesce() {
    let _ = COALESCE_ACTIVE.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1));
}

pub(super) fn coalesce_active() -> bool {
    COALESCE_ACTIVE.load(Ordering::SeqCst) > 0
}

/// Take a deferred refresh if coalesce is not holding it. False when nothing to do, or when
/// still inside `submit_now` coalesce (bit stays set for the end flush).
pub(super) fn take_deferred_for_flush() -> bool {
    if !enabled() {
        return false;
    }
    if coalesce_active() {
        return false;
    }
    DEFERRED.swap(false, Ordering::SeqCst)
}

/// True when `flush_deferred_pump` should hand off `pump()` to an active submit or timer.
pub(super) fn should_defer_flush(title_waiters: usize, submit_active: bool, fence_waiters: usize) -> bool {
    fence_waiters == 0 && (title_waiters > 0 || submit_active)
}

/// Pure model of locked vs offlock refresh timing for offline check + synthetic hold estimate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SeqState {
    /// Guest-visible fence value after `sync_host` from refresh.
    pub fence: u64,
    /// Host-completed fence value waiting to be published.
    pub host_done: u64,
    pub pumps: u32,
    pub refreshes: u32,
    /// Simulated Hold* time that includes in-lock refresh/pump (ns).
    pub lock_hold_ns: u64,
    /// Simulated refresh/pump time that ran after unlock (ns).
    pub offlock_pump_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SeqEvent {
    /// Acquire TITLE as `kind_hold_ns` of non-refresh work; `arm_refresh` sets REFRESH_DUE.
    Hold {
        work_ns: u64,
        arm_refresh: bool,
        /// Host fence reached this value while TITLE was held (CPU signal / GPU complete).
        host_done: Option<u64>,
    },
    /// One submit: several HoldSync-like takes then one HoldSubmit that always pumps.
    Submit {
        sync_takes: u32,
        sync_work_ns: u64,
        submit_work_ns: u64,
        pump_ns: u64,
        arm_refresh_on_first_sync: bool,
        host_done: Option<u64>,
    },
}

const REFRESH_PUMP_NS: u64 = 3_500_000; // ~3.5 ms model slice of ctrl timer_pump

/// Locked order: REFRESH_DUE refresh runs under the Hold* that drops (charged to lock_hold).
pub(super) fn run_locked(events: &[SeqEvent]) -> SeqState {
    let mut s = SeqState::default();
    let mut refresh_due = false;
    for ev in events {
        match *ev {
            SeqEvent::Hold {
                work_ns,
                arm_refresh,
                host_done,
            } => {
                if let Some(v) = host_done {
                    s.host_done = s.host_done.max(v);
                }
                let mut hold = work_ns;
                if arm_refresh {
                    refresh_due = true;
                }
                if refresh_due {
                    refresh_due = false;
                    hold += REFRESH_PUMP_NS;
                    apply_refresh(&mut s);
                }
                s.lock_hold_ns += hold;
            }
            SeqEvent::Submit {
                sync_takes,
                sync_work_ns,
                submit_work_ns,
                pump_ns,
                arm_refresh_on_first_sync,
                host_done,
            } => {
                if let Some(v) = host_done {
                    s.host_done = s.host_done.max(v);
                }
                for i in 0..sync_takes {
                    let mut hold = sync_work_ns;
                    if i == 0 && arm_refresh_on_first_sync {
                        refresh_due = true;
                    }
                    if refresh_due {
                        refresh_due = false;
                        hold += REFRESH_PUMP_NS;
                        apply_refresh(&mut s);
                    }
                    s.lock_hold_ns += hold;
                }
                // HoldSubmit: submit_synced always pumps.
                s.lock_hold_ns += submit_work_ns + pump_ns;
                s.pumps += 1;
                publish_fence(&mut s);
            }
        }
    }
    if refresh_due {
        // Timer would eventually refresh; model as HoldTimer.
        s.lock_hold_ns += REFRESH_PUMP_NS;
        apply_refresh(&mut s);
    }
    s
}

/// Offlock order: REFRESH_DUE is deferred past unlock; inside a submit, coalesced to one refresh
/// after HoldSubmit (submit_synced pump still runs under HoldSubmit).
pub(super) fn run_offlock(events: &[SeqEvent]) -> SeqState {
    let mut s = SeqState::default();
    let mut refresh_due = false;
    let mut deferred = false;
    for ev in events {
        match *ev {
            SeqEvent::Hold {
                work_ns,
                arm_refresh,
                host_done,
            } => {
                if let Some(v) = host_done {
                    s.host_done = s.host_done.max(v);
                }
                s.lock_hold_ns += work_ns;
                if arm_refresh {
                    refresh_due = true;
                }
                if refresh_due {
                    refresh_due = false;
                    deferred = true;
                }
                if deferred {
                    deferred = false;
                    s.offlock_pump_ns += REFRESH_PUMP_NS;
                    // Re-lock HoldTimer for the flush — still TITLE time, attributed outside the
                    // original Hold*; synthetic "cut" is original-section hold without pump.
                    s.lock_hold_ns += REFRESH_PUMP_NS;
                    apply_refresh(&mut s);
                }
            }
            SeqEvent::Submit {
                sync_takes,
                sync_work_ns,
                submit_work_ns,
                pump_ns,
                arm_refresh_on_first_sync,
                host_done,
            } => {
                if let Some(v) = host_done {
                    s.host_done = s.host_done.max(v);
                }
                for i in 0..sync_takes {
                    s.lock_hold_ns += sync_work_ns;
                    if i == 0 && arm_refresh_on_first_sync {
                        refresh_due = true;
                    }
                    if refresh_due {
                        refresh_due = false;
                        deferred = true;
                    }
                    // coalesce: do not flush between sync takes / before submit.
                }
                s.lock_hold_ns += submit_work_ns + pump_ns;
                s.pumps += 1;
                publish_fence(&mut s);
                // submit_synced pump satisfied guest-visible progress; clear coalesce defer.
                // Still run a deferred refresh flush only if fence publish needed beyond pump.
                if deferred {
                    deferred = false;
                    // Fence sync without a second full remirror when submit already pumped.
                    s.refreshes += 1;
                    publish_fence(&mut s);
                }
            }
        }
    }
    if refresh_due || deferred {
        s.lock_hold_ns += REFRESH_PUMP_NS;
        apply_refresh(&mut s);
    }
    s
}

fn apply_refresh(s: &mut SeqState) {
    s.refreshes += 1;
    s.pumps += 1;
    publish_fence(s);
}

fn publish_fence(s: &mut SeqState) {
    if s.host_done > s.fence {
        s.fence = s.host_done;
    }
}

/// World-ish sequence: 17 submits, REFRESH_DUE armed on first sync take of each (timer contention).
pub(super) fn world_submit_sequence() -> Vec<SeqEvent> {
    (0..17)
        .map(|i| SeqEvent::Submit {
            sync_takes: 3,
            sync_work_ns: 1_000_000,
            submit_work_ns: 500_000,
            pump_ns: 2_000_000,
            arm_refresh_on_first_sync: true,
            host_done: Some(10 + i as u64),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_off_on_check() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.enabled());
        assert!(Mode::Check.check());
        assert!(!Mode::On.check());
    }

    #[test]
    fn check_locked_and_offlock_agree_on_fence_and_pump_count_for_recorded_sequence() {
        let events = [
            SeqEvent::Hold {
                work_ns: 100,
                arm_refresh: true,
                host_done: Some(3),
            },
            SeqEvent::Hold {
                work_ns: 50,
                arm_refresh: false,
                host_done: None,
            },
            SeqEvent::Submit {
                sync_takes: 2,
                sync_work_ns: 200,
                submit_work_ns: 100,
                pump_ns: 500,
                arm_refresh_on_first_sync: true,
                host_done: Some(9),
            },
            SeqEvent::Hold {
                work_ns: 40,
                arm_refresh: true,
                host_done: Some(11),
            },
        ];
        let locked = run_locked(&events);
        let offlock = run_offlock(&events);
        assert_eq!(locked.fence, offlock.fence, "guest fence must match");
        assert_eq!(locked.fence, 11);
        assert!(locked.pumps >= 1 && offlock.pumps >= 1);
        assert!(
            offlock.lock_hold_ns < locked.lock_hold_ns,
            "offlock must cut Hold*-charged time: locked={} offlock={}",
            locked.lock_hold_ns,
            offlock.lock_hold_ns
        );
    }

    #[test]
    fn coalesce_one_refresh_defer_per_submit_cuts_duplicate_refresh_pumps() {
        let events = world_submit_sequence();
        let locked = run_locked(&events);
        let offlock = run_offlock(&events);
        assert_eq!(locked.fence, offlock.fence);
        assert_eq!(locked.fence, 26); // 10..26
        // Locked: each submit's first sync take pays REFRESH_PUMP_NS under HoldSync.
        let locked_refresh_charge = 17 * REFRESH_PUMP_NS;
        assert_eq!(
            locked.lock_hold_ns - offlock.lock_hold_ns,
            locked_refresh_charge,
            "ESTIMATE: offlock drops in-HoldSync refresh charge ({locked_refresh_charge} ns)"
        );
    }

    #[test]
    fn synthetic_lock_hold_bench_world_submits() {
        let events = world_submit_sequence();
        let locked = run_locked(&events);
        let offlock = run_offlock(&events);
        let cut_ms = (locked.lock_hold_ns - offlock.lock_hold_ns) as f64 / 1e6;
        // 17 × 3.5 ms = 59.5 ms — matches ctrl timer_pump median ballpark (ESTIMATE).
        assert!(
            (55.0..65.0).contains(&cut_ms),
            "ESTIMATE cut_ms={cut_ms} locked_ms={} offlock_ms={}",
            locked.lock_hold_ns as f64 / 1e6,
            offlock.lock_hold_ns as f64 / 1e6
        );
        eprintln!(
            "s344 synthetic bench ESTIMATE: lock_hold locked={:.1}ms offlock={:.1}ms cut={:.1}ms fence={}",
            locked.lock_hold_ns as f64 / 1e6,
            offlock.lock_hold_ns as f64 / 1e6,
            cut_ms,
            locked.fence
        );
    }

    #[test]
    fn coalesce_depth_defers_flush_until_end() {
        set_test_mode(Some(Mode::On));
        assert!(should_defer());
        assert!(begin_coalesce());
        mark_deferred();
        assert!(!take_deferred_for_flush(), "coalesce holds the bit");
        assert!(deferred());
        end_coalesce();
        assert!(take_deferred_for_flush());
        assert!(!deferred());
        set_test_mode(None);
    }

    #[test]
    fn coalesce_is_visible_across_threads_so_other_threads_never_steal_deferred_pump() {
        set_test_mode(Some(Mode::On));
        assert!(begin_coalesce());
        assert!(coalesce_active());
        let stolen = std::thread::spawn(|| {
            set_test_mode_thread_only(Some(Mode::On));
            mark_deferred();
            let took = take_deferred_for_flush();
            set_test_mode_thread_only(None);
            took
        })
        .join()
        .expect("worker thread");
        assert!(
            !stolen,
            "unrelated thread must not steal deferred refresh while submit_now coalesce is active"
        );
        assert!(deferred());
        end_coalesce();
        assert!(!coalesce_active());
        assert!(
            take_deferred_for_flush(),
            "ending submit coalesce must observe and flush the deferred refresh"
        );
        assert!(!deferred());
        set_test_mode(None);
    }

    fn set_test_mode_thread_only(mode: Option<Mode>) {
        TEST_MODE.with(|c| c.set(mode));
    }

    #[test]
    fn should_defer_flush_yields_to_contended_or_active_submit_but_never_fence_waiters() {
        assert!(!should_defer_flush(0, false, 0));
        assert!(should_defer_flush(1, false, 0));
        assert!(should_defer_flush(0, true, 0));
        assert!(should_defer_flush(2, true, 0));
        assert!(!should_defer_flush(1, false, 1));
        assert!(!should_defer_flush(0, true, 1));
        assert!(!should_defer_flush(2, true, 2));
    }
}
