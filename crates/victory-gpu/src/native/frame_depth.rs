//! `VICTORY_FRAME_DEPTH` (1..=3, default 1): promote CPU-held queue/memory waits to GPU
//! event waits once their producer is in flight, so host prep of frame N+1 can overlap GPU of N.

use std::cell::Cell;

thread_local! {
    static FORCE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Pipeline depth from `VICTORY_FRAME_DEPTH` (1..=3).
/// Default 1; with `VICTORY_PACKET_SPLIT=1` default 2 so N+1 can record while N prepares.
pub fn frame_depth() -> usize {
    if let Some(d) = FORCE.with(|c| c.get()) {
        return d;
    }
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        #[cfg(target_os = "macos")]
        let default = if super::packet::enabled() { 2 } else { 1 };
        #[cfg(not(target_os = "macos"))]
        let default = 1;
        std::env::var("VICTORY_FRAME_DEPTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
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
