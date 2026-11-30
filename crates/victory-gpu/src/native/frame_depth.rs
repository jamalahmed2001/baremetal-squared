//! `VICTORY_FRAME_DEPTH` (1..=3, default 1): promote waits to GPU events; depth ≥2 yields TITLE between pieces.
//! Default stays 1: depth≥2+offlock cut gpu_idle/span but raised wall (`reports/feed-overlap.md`).

use std::cell::Cell;

thread_local! {
    static FORCE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Pipeline depth from `VICTORY_FRAME_DEPTH` (1..=3, default 1).
pub fn frame_depth() -> usize {
    if let Some(d) = FORCE.with(|c| c.get()) {
        return d;
    }
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        std::env::var("VICTORY_FRAME_DEPTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
            .clamp(1, 3)
    })
}

/// Test-only: pin [`frame_depth`] for this thread until the guard drops.
#[cfg(test)]
pub fn force_frame_depth(depth: usize) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(None));
        }
    }
    FORCE.with(|c| c.set(Some(depth.clamp(1, 3))));
    Guard
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_depth(v: Option<&str>) -> usize {
        v.and_then(|s| s.parse().ok()).unwrap_or(1).clamp(1, 3)
    }

    #[test]
    fn depth_clamps_to_one_through_three() {
        let _g = force_frame_depth(0);
        assert_eq!(frame_depth(), 1);
        drop(_g);
        let _g = force_frame_depth(9);
        assert_eq!(frame_depth(), 3);
    }

    #[test]
    fn parse_defaults_to_one() {
        assert_eq!(parse_depth(None), 1);
        assert_eq!(parse_depth(Some("1")), 1);
        assert_eq!(parse_depth(Some("2")), 2);
        assert_eq!(parse_depth(Some("3")), 3);
        assert_eq!(parse_depth(Some("9")), 3);
        assert_eq!(parse_depth(Some("0")), 1);
        assert_eq!(parse_depth(Some("nope")), 1);
    }
}
