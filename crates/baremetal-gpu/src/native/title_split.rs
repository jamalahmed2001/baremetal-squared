//! W2-02 step 1: unlock TITLE for remirror select + encode-ack (v514 keep HoldSync pump; v515 no timer yield during submit). `BAREMETAL_TITLE_SPLIT=0` kills.

use std::cell::Cell;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    fn from_env() -> Self {
        match std::env::var("BAREMETAL_TITLE_SPLIT").as_deref() {
            Ok("0") | Ok("off") | Ok("false") => Self::Off,
            Ok("check") => Self::Check,
            _ => Self::On,
        }
    }

    pub(super) fn unlock(self) -> bool {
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
    *MODE.get_or_init(Mode::from_env)
}

pub(super) fn unlock_enabled() -> bool {
    mode().unlock()
}

pub(super) fn checking() -> bool {
    mode().check()
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_mode(mode: Option<Mode>) {
    TEST_MODE.with(|c| c.set(mode));
}

/// v514: HoldSync must pump while queues are held.
pub(super) fn hold_sync_must_pump(holds: bool) -> bool {
    holds
}

/// v515: never skip the timer's TITLE take because submit is active.
pub(super) fn timer_may_yield_title_for_submit(yield_for_submit: bool) -> bool {
    !yield_for_submit
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct HoldModel {
    pub lock_hold_ns: u64,
    pub unlocked_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SubmitSlice {
    pub locked_work_ns: u64,
    pub remirror_select_ns: u64,
    pub encode_ack_ns: u64,
}

const WORLD_LOCKED_WORK_NS: u64 = 5_200_000;
const WORLD_REMIRROR_SELECT_NS: u64 = 4_000_000;
const WORLD_ENCODE_ACK_NS: u64 = 3_500_000;

pub(super) fn run_locked(slices: &[SubmitSlice]) -> HoldModel {
    let mut m = HoldModel::default();
    for s in slices {
        m.lock_hold_ns += s.locked_work_ns + s.remirror_select_ns + s.encode_ack_ns;
    }
    m
}

pub(super) fn run_unlocked(slices: &[SubmitSlice]) -> HoldModel {
    let mut m = HoldModel::default();
    for s in slices {
        m.lock_hold_ns += s.locked_work_ns;
        m.unlocked_ns += s.remirror_select_ns + s.encode_ack_ns;
    }
    m
}

pub(super) fn world_submit_slices() -> Vec<SubmitSlice> {
    vec![SubmitSlice {
        locked_work_ns: WORLD_LOCKED_WORK_NS,
        remirror_select_ns: WORLD_REMIRROR_SELECT_NS,
        encode_ack_ns: WORLD_ENCODE_ACK_NS,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_split_defaults_on() {
        assert!(Mode::from_env().unlock(), "unset BAREMETAL_TITLE_SPLIT must unlock");
        assert!(!Mode::Off.unlock());
        assert!(Mode::On.unlock());
        assert!(Mode::Check.unlock() && Mode::Check.check());
    }

    #[test]
    fn title_split_test_mode_overrides_unlock() {
        set_test_mode(Some(Mode::Off));
        assert!(!unlock_enabled());
        set_test_mode(Some(Mode::On));
        assert!(unlock_enabled());
        set_test_mode(Some(Mode::Check));
        assert!(unlock_enabled() && checking());
        set_test_mode(None);
    }

    #[test]
    fn hold_sync_pump_invariant_rejects_skip_when_holds() {
        assert!(hold_sync_must_pump(true), "v514: HoldSync must pump while held");
        assert!(!hold_sync_must_pump(false));
    }

    #[test]
    fn timer_must_not_yield_title_while_submit_active() {
        assert!(
            !timer_may_yield_title_for_submit(true),
            "v515: submit-yield starves held-queue waits"
        );
        assert!(timer_may_yield_title_for_submit(false));
    }

    #[test]
    fn offlock_title_split_unlock_cuts_hold_submit_lock_held() {
        let slices = world_submit_slices();
        let locked = run_locked(&slices);
        let unlocked = run_unlocked(&slices);
        assert_eq!(
            locked.lock_hold_ns - unlocked.lock_hold_ns,
            WORLD_REMIRROR_SELECT_NS + WORLD_ENCODE_ACK_NS
        );
        assert!(unlocked.lock_hold_ns < locked.lock_hold_ns);
        let cut_ms = (locked.lock_hold_ns - unlocked.lock_hold_ns) as f64 / 1e6;
        assert!(
            (4.0..12.0).contains(&cut_ms),
            "ESTIMATE title_split cut_ms={cut_ms} (want >= 4 ms)"
        );
        eprintln!(
            "title_split ESTIMATE: lock_hold locked={:.1}ms unlocked={:.1}ms cut={:.1}ms",
            locked.lock_hold_ns as f64 / 1e6,
            unlocked.lock_hold_ns as f64 / 1e6,
            cut_ms
        );
    }

    #[test]
    fn world_frame_17_submits_cut_stays_in_band() {
        let one = world_submit_slices();
        let frame: Vec<_> = (0..17).flat_map(|_| one.iter().copied()).collect();
        let locked = run_locked(&frame);
        let unlocked = run_unlocked(&frame);
        let cut_ms = (locked.lock_hold_ns - unlocked.lock_hold_ns) as f64 / 1e6;
        assert!((120.0..140.0).contains(&cut_ms), "frame-sum cut_ms={cut_ms}");
        let per_submit = cut_ms / 17.0;
        assert!(
            (4.0..12.0).contains(&per_submit),
            "per-submit title_split cut {per_submit} ms"
        );
    }
}
