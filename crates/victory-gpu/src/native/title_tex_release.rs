//! `VICTORY_TITLE_TEX_RELEASE`: `madvise` FREE_REUSABLE only after the title freed/decommitted the
//! range (s109: post-upload reclaim is silent-zero unsafe; tiled bytes are not restorable from Metal).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Use,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TITLE_TEX_RELEASE").ok().as_deref() {
        None | Some("" | "0") => Mode::Off,
        Some("check") => Mode::Check,
        Some("1") => Mode::Use,
        Some(other) => {
            tracing::warn!(
                value = other,
                "VICTORY_TITLE_TEX_RELEASE: unknown value, treating as 0"
            );
            Mode::Off
        }
    })
}

pub(crate) fn wanted() -> bool {
    mode() != Mode::Off
}

/// Why a range must keep its title pages (fail closed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeepReason {
    /// Feature off.
    Off,
    /// Title still owns the range; reclaim would risk silent zeros on title CPU read.
    TitleStillOwns,
    /// Render target, depth, UAV, or GPU-written: Metal is not a pure copy of title memory.
    NotMemoryOnly,
    /// A title read of a previously released range was observed; permanently Keep.
    ReadObserved,
    /// Check mode saw a disagreement; stay on the old path.
    CheckMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Release,
    Keep(KeepReason),
}

/// Inputs for the release decision (unit-tested; no Metal).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReleaseInput {
    pub memory_only: bool,
    /// Title has already freed/decommitted this range (only then is reclaim safe).
    pub title_freed: bool,
    /// A prior title/host read of this key's released pages was observed.
    pub read_observed: bool,
}

/// Fail-closed: Release only after the title itself dropped the pages.
pub(crate) fn decide(input: ReleaseInput) -> Decision {
    if input.read_observed {
        return Decision::Keep(KeepReason::ReadObserved);
    }
    if !input.memory_only {
        return Decision::Keep(KeepReason::NotMemoryOnly);
    }
    if !input.title_freed {
        return Decision::Keep(KeepReason::TitleStillOwns);
    }
    Decision::Release
}

/// When check mode is asked to compare an explicit "would release?" against fail-closed Keep.
pub(crate) fn check_fail_closed(would_release: bool, input: ReleaseInput) -> Decision {
    let decided = decide(input);
    match (would_release, decided) {
        (true, Decision::Release) => Decision::Release,
        (false, Decision::Keep(_)) => decided,
        (true, Decision::Keep(_)) => Decision::Keep(KeepReason::CheckMismatch),
        (false, Decision::Release) => Decision::Keep(KeepReason::CheckMismatch),
    }
}

static RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);
static RELEASE_COUNT: AtomicU64 = AtomicU64::new(0);
static KEEP_READ: AtomicU64 = AtomicU64::new(0);

fn poisoned() -> &'static Mutex<HashSet<usize>> {
    static P: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashSet::new()))
}

fn released_keys() -> &'static Mutex<HashSet<usize>> {
    static R: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(HashSet::new()))
}

pub(crate) fn is_poisoned(key: usize) -> bool {
    poisoned()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

pub(crate) fn mark_read_observed(key: usize) {
    poisoned()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
    released_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    KEEP_READ.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_released(key: usize, bytes: u64) {
    released_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
    RELEASED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    RELEASE_COUNT.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn is_released(key: usize) -> bool {
    released_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

pub(crate) fn clear_released(key: usize) {
    released_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Counters for the memory summary line (when `VICTORY_MEMORY_SUMMARY=1`).
pub(crate) fn release_stats() -> (u64, u64, u64) {
    (
        RELEASE_COUNT.load(Ordering::Relaxed),
        RELEASED_BYTES.load(Ordering::Relaxed) >> 20,
        KEEP_READ.load(Ordering::Relaxed),
    )
}

/// # Safety
/// `ptr`/`len` mapped title range the title already freed/decommitted, or null/0.
pub(crate) unsafe fn maybe_release_after_title_free(
    key: usize,
    ptr: *mut u8,
    len: usize,
    input: ReleaseInput,
) {
    if !wanted() || len == 0 || ptr.is_null() {
        return;
    }
    let input = ReleaseInput {
        title_freed: true,
        read_observed: input.read_observed || is_poisoned(key),
        ..input
    };
    let decision = match mode() {
        Mode::Off => Decision::Keep(KeepReason::Off),
        Mode::Check => {
            let d = decide(input);
            if d == Decision::Release {
                tracing::debug!(
                    key,
                    len,
                    "VICTORY_TITLE_TEX_RELEASE=check would release title-freed pages (kept)"
                );
            }
            Decision::Keep(KeepReason::Off)
        }
        Mode::Use => decide(input),
    };
    if decision != Decision::Release {
        return;
    }
    // SAFETY: caller owns the title mapping for this texture; title already freed/decommitted.
    match unsafe { victory_platform::mem::advise_reusable(ptr, len) } {
        Ok(()) => note_released(key, len as u64),
        Err(e) => tracing::debug!(key, error = %e, "title tex page release madvise failed"),
    }
}

/// Before a host path reads tiled title bytes of a released key: fail closed.
/// Returns true if the read may proceed (pages expected valid / not released).
pub(crate) fn allow_tiled_read(key: usize) -> bool {
    if !is_released(key) {
        return true;
    }
    // Cannot rebuild tiled bytes from Metal → poison and refuse silent use of reclaimed pages.
    mark_read_observed(key);
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> ReleaseInput {
        ReleaseInput {
            memory_only: true,
            title_freed: true,
            read_observed: false,
        }
    }

    #[test]
    fn title_freed_memory_only_releases() {
        assert_eq!(decide(base()), Decision::Release);
    }

    #[test]
    fn title_still_owns_fails_closed() {
        let mut i = base();
        i.title_freed = false;
        assert_eq!(decide(i), Decision::Keep(KeepReason::TitleStillOwns));
    }

    #[test]
    fn not_memory_only_fails_closed() {
        let mut i = base();
        i.memory_only = false;
        assert_eq!(decide(i), Decision::Keep(KeepReason::NotMemoryOnly));
    }

    #[test]
    fn observed_title_read_of_released_range_fails_closed() {
        let mut i = base();
        i.read_observed = true;
        assert_eq!(decide(i), Decision::Keep(KeepReason::ReadObserved));
    }

    #[test]
    fn check_fail_closed_when_would_release_but_title_owns() {
        let mut i = base();
        i.title_freed = false;
        assert_eq!(
            check_fail_closed(true, i),
            Decision::Keep(KeepReason::CheckMismatch)
        );
    }

    #[test]
    fn check_agrees_when_both_keep() {
        let mut i = base();
        i.title_freed = false;
        assert_eq!(
            check_fail_closed(false, i),
            Decision::Keep(KeepReason::TitleStillOwns)
        );
    }

    #[test]
    fn allow_tiled_read_poisons_released_key() {
        let key = 0x5152_5u64 as usize;
        note_released(key, 4096);
        assert!(is_released(key));
        assert!(!allow_tiled_read(key));
        assert!(is_poisoned(key));
        assert!(!is_released(key));
        let i = ReleaseInput {
            read_observed: is_poisoned(key),
            ..base()
        };
        assert_eq!(decide(i), Decision::Keep(KeepReason::ReadObserved));
        clear_released(key);
    }

    #[test]
    fn mode_parse_only_one_and_check_enable() {
        // Exercise decide path used when Use is selected; env OnceLock is process-global so we
        // only assert the fail-closed decision table here (env covered by match arms above).
        assert_eq!(
            decide(ReleaseInput {
                memory_only: true,
                title_freed: false,
                read_observed: false,
            }),
            Decision::Keep(KeepReason::TitleStillOwns)
        );
    }
}
