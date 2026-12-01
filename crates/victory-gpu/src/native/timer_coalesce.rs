//! Coalesce empty timer pumps near submission (BareMetalVI #721 / `VICTORY_TIMER_COALESCE_PUMP=1`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub(super) fn coalesce_pump() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TIMER_COALESCE_PUMP").as_deref() == Ok("1"))
}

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

pub(super) fn stuck_scan_due() -> bool {
    if !coalesce_pump() {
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn pump_handoff_defers_only_once() {
        let mut h = PumpHandoff::default();
        assert!(!h.should_run(true));
        assert!(h.should_run(true));
        h.pumped();
        assert!(!h.should_run(true));
        assert!(h.should_run(false));
    }
}
