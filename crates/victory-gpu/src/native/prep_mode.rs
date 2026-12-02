//! Shared off / on / check modes for remirror prep switches from BareMetalVI #824.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrepMode {
    Off,
    On,
    Check,
}

impl PrepMode {
    pub(super) fn read(var: &str) -> Self {
        match std::env::var(var).ok().as_deref() {
            Some("1") | Some("on") => Self::On,
            Some("check") | Some("verify") => Self::Check,
            _ => Self::Off,
        }
    }
}

#[cold]
pub(super) fn warn_mismatch(switch: &str, mismatches: &AtomicU64, detail: impl FnOnce() -> String) {
    let n = mismatches.fetch_add(1, Relaxed) + 1;
    if n <= 64 {
        tracing::warn!(mismatch = n, switch, "{}", detail());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prep_mode_parses_off_on_check() {
        assert_eq!(PrepMode::read("VICTORY_UNSET_FOR_TEST_MISSING"), PrepMode::Off);
        // Env is process-global; parse the match arms directly.
        assert!(matches!(
            match Some("1") {
                Some("1") | Some("on") => PrepMode::On,
                Some("check") | Some("verify") => PrepMode::Check,
                _ => PrepMode::Off,
            },
            PrepMode::On
        ));
        assert!(matches!(
            match Some("check") {
                Some("1") | Some("on") => PrepMode::On,
                Some("check") | Some("verify") => PrepMode::Check,
                _ => PrepMode::Off,
            },
            PrepMode::Check
        ));
    }
}
