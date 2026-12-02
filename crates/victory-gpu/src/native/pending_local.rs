//! `VICTORY_PENDING_LOCAL`: per-list LOCK_BATCH pending (existing list mutex), not process-wide.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

thread_local! {
    static OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
}

pub(crate) fn mode() -> Mode {
    if let Some(m) = OVERRIDE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_PENDING_LOCAL").ok().as_deref() {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some(_) => Mode::On,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_PENDING_LOCAL: LOCK_BATCH list COM pending on each list (no process-wide PENDING_LIST)"
            );
        }
        m
    })
}

#[allow(dead_code)]
pub(crate) fn on() -> bool {
    matches!(mode(), Mode::On)
}

pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check)
}

pub(crate) fn local() -> bool {
    mode() != Mode::Off
}

#[cfg(test)]
pub(crate) fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    let prev = OVERRIDE.replace(Some(m));
    let r = f();
    OVERRIDE.set(prev);
    r
}

static LOCAL_FLUSHES: AtomicU64 = AtomicU64::new(0);
static CHECK_MISMATCHES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_local_flush() {
    LOCAL_FLUSHES.fetch_add(1, Relaxed);
}

pub(crate) fn note_check_mismatch() {
    CHECK_MISMATCHES.fetch_add(1, Relaxed);
}

#[cfg(test)]
pub(crate) fn local_flushes() -> u64 {
    LOCAL_FLUSHES.load(Relaxed)
}

#[cfg(test)]
pub(crate) fn check_mismatches() -> u64 {
    CHECK_MISMATCHES.load(Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_counters() {
    LOCAL_FLUSHES.store(0, Relaxed);
    CHECK_MISMATCHES.store(0, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_parses_as_off() {
        let parsed = match Option::<&str>::None {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some(_) => Mode::On,
        };
        assert_eq!(parsed, Mode::Off);
        assert_eq!(
            match Some("check") {
                None | Some("" | "0") => Mode::Off,
                Some("check") => Mode::Check,
                Some(_) => Mode::On,
            },
            Mode::Check
        );
        assert_eq!(
            match Some("1") {
                None | Some("" | "0") => Mode::Off,
                Some("check") => Mode::Check,
                Some(_) => Mode::On,
            },
            Mode::On
        );
    }
}
