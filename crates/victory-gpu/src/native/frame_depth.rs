//! `VICTORY_FRAME_DEPTH` (1..=3, default 2): promote CPU-held queue/memory waits to GPU
//! event waits once their producer is in flight, so host prep of frame N+1 can overlap GPU of N.

use std::cell::Cell;

thread_local! {
    static FORCE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Pipeline depth from `VICTORY_FRAME_DEPTH` (1..=3, default 2).
pub fn frame_depth() -> usize {
    if let Some(d) = FORCE.with(|c| c.get()) {
        return d;
    }
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        std::env::var("VICTORY_FRAME_DEPTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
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

    #[test]
    fn depth_clamps_to_one_through_three() {
        let _g = force_frame_depth(0);
        assert_eq!(frame_depth(), 1);
        drop(_g);
        let _g = force_frame_depth(9);
        assert_eq!(frame_depth(), 3);
    }
}
