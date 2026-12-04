//! Delayed `BAREMETAL_CUT_ALL` window (s341): active only after world frame FROM,
//! optionally for FOR frames. Shared so Metal can force CPU fences while active.

use std::sync::atomic::{AtomicBool, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether the ceiling probe is active for the current world frame.
#[inline]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Publish the desired active bit. Returns `true` when the value changed.
pub fn set_active(want: bool) -> bool {
    ACTIVE.swap(want, Ordering::Relaxed) != want
}

/// Whether `frame` lies inside the CUT_ALL window.
pub fn active_at(enabled: bool, from: u64, for_frames: Option<u64>, frame: u64) -> bool {
    if !enabled {
        return false;
    }
    if frame < from {
        return false;
    }
    match for_frames {
        None | Some(0) => true,
        Some(m) => frame < from.saturating_add(m),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_from_and_for() {
        assert!(!active_at(false, 0, None, 0));
        assert!(active_at(true, 0, None, 0));
        assert!(!active_at(true, 3500, None, 3499));
        assert!(active_at(true, 3500, None, 3500));
        assert!(active_at(true, 3500, Some(1500), 3500));
        assert!(active_at(true, 3500, Some(1500), 4999));
        assert!(!active_at(true, 3500, Some(1500), 5000));
        assert!(active_at(true, 3500, Some(0), 99999));
    }
}
