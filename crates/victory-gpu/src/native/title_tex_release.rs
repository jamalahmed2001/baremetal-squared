//! `VICTORY_TITLE_TEX_RELEASE`: after a memory-only sampled texture is uploaded to Metal, offer
//! the title's tiled pages back to the system (`madvise` FREE_REUSABLE) so phys_footprint can drop
//! the second copy. Default off.
//!
//! Detection / serve contract:
//! - **Writes:** PoolTable dirty ranges and/or the platform write-watch mark the range dirty; the
//!   next prepare re-uploads from title memory (pages are touched by the title write first).
//! - **Reads:** GFX10 tiled bytes cannot be rebuilt from the linear Metal texture for general
//!   formats. A title CPU read of a reclaimed range would see zeros with no fault. Fail closed:
//!   do not release unless a read trap is armed; if a read of a released range is observed,
//!   permanently Keep that key.
//!
//! `=check`: compute the would-release decision against the old Keep path and warn on disagreement
//! (never madvise). Fail toward Keep when the write oracle is missing or a read cannot be served.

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
        Some(_) => Mode::Use,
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
    /// Render target, depth, UAV, or GPU-written: Metal is not a pure copy of title memory.
    NotMemoryOnly,
    /// First / must-hash / no dirty oracle: prepare may read title bytes while pages could be gone.
    ReadMayOccur,
    /// Write-watch / pool dirty oracle not armed: a later title write would not be noticed.
    WatchNotArmed,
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
    /// Prepare can skip reading title bytes when clean (dirty oracle / write-watch).
    pub write_oracle_armed: bool,
    /// Prepare (or another host path) may still need to read title tiled bytes while clean.
    pub host_may_read_tiled: bool,
    /// A prior title read of this key's released pages was observed.
    pub read_observed: bool,
}

/// Fail-closed decision: Release only when writes are detectable and no tiled read is required.
pub(crate) fn decide(input: ReleaseInput) -> Decision {
    if input.read_observed {
        return Decision::Keep(KeepReason::ReadObserved);
    }
    if !input.memory_only {
        return Decision::Keep(KeepReason::NotMemoryOnly);
    }
    if !input.write_oracle_armed {
        return Decision::Keep(KeepReason::WatchNotArmed);
    }
    if input.host_may_read_tiled {
        return Decision::Keep(KeepReason::ReadMayOccur);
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

/// Counters for the always-on memory summary line.
pub(crate) fn release_stats() -> (u64, u64, u64) {
    (
        RELEASE_COUNT.load(Ordering::Relaxed),
        RELEASED_BYTES.load(Ordering::Relaxed) >> 20,
        KEEP_READ.load(Ordering::Relaxed),
    )
}

/// Offer title pages after a successful upload when Use mode decides Release.
///
/// # Safety
/// `ptr`/`len` must be the mapped title range for `key`.
pub(crate) unsafe fn maybe_release_after_upload(
    key: usize,
    ptr: *mut u8,
    len: usize,
    input: ReleaseInput,
) {
    if !wanted() || len == 0 || ptr.is_null() {
        return;
    }
    let input = ReleaseInput {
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
                    "VICTORY_TITLE_TEX_RELEASE=check would release title pages (kept)"
                );
            }
            // Never madvise in check mode.
            Decision::Keep(KeepReason::Off)
        }
        Mode::Use => decide(input),
    };
    if decision != Decision::Release {
        return;
    }
    // SAFETY: caller owns the title mapping for this texture.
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
            write_oracle_armed: true,
            host_may_read_tiled: false,
            read_observed: false,
        }
    }

    #[test]
    fn memory_only_with_write_oracle_and_no_tiled_read_releases() {
        assert_eq!(decide(base()), Decision::Release);
    }

    #[test]
    fn missing_write_oracle_fails_closed() {
        let mut i = base();
        i.write_oracle_armed = false;
        assert_eq!(decide(i), Decision::Keep(KeepReason::WatchNotArmed));
    }

    #[test]
    fn host_tiled_read_fails_closed() {
        let mut i = base();
        i.host_may_read_tiled = true;
        assert_eq!(decide(i), Decision::Keep(KeepReason::ReadMayOccur));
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
    fn check_fail_closed_when_would_release_but_oracle_missing() {
        let mut i = base();
        i.write_oracle_armed = false;
        assert_eq!(
            check_fail_closed(true, i),
            Decision::Keep(KeepReason::CheckMismatch)
        );
    }

    #[test]
    fn check_agrees_when_both_keep() {
        let mut i = base();
        i.host_may_read_tiled = true;
        assert_eq!(
            check_fail_closed(false, i),
            Decision::Keep(KeepReason::ReadMayOccur)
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
}
