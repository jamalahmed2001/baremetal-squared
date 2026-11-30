//! Feed-ahead (`VICTORY_FEED_AHEAD`, default on): re-promote + prep-ahead burst inside each
//! one-piece pump. TITLE yield between pieces is owned by `VICTORY_FRAME_DEPTH` ≥ 2.

use std::sync::OnceLock;

/// `VICTORY_FEED_AHEAD` default on; `=0` off.
pub fn feed_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_FEED_AHEAD")
            .ok()
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// One segment per piece when set. Default off: short CBs (~0.5 ms) with host gaps
/// pay a DVFS tax on busy `gpu` (`reports/gpu-efficiency.md`); batching segments
/// keeps ~2 ms/CB like depth-1 runs.
pub fn flush_each_segment() -> bool {
    static FLUSH: OnceLock<bool> = OnceLock::new();
    let want = *FLUSH.get_or_init(|| {
        std::env::var("VICTORY_FEED_FLUSH_SEGMENTS")
            .ok()
            .map(|v| v == "1")
            .unwrap_or(false)
    });
    want && feed_ahead() && super::frame_depth::frame_depth() >= 2
}

/// Lead-commit + burst-tail (`VICTORY_PREP_AHEAD`). Default on with feed-ahead: first ready
/// piece commits immediately so the GPU starts; later encodes flush back-to-back
/// (`reports/prep-ahead.md`). `=0` restores encode-then-commit per piece.
pub fn prep_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let want = *ON.get_or_init(|| {
        std::env::var("VICTORY_PREP_AHEAD")
            .ok()
            .map(|v| v != "0")
            .unwrap_or(true)
    });
    want && feed_ahead()
}

/// Parse helpers for tests (no process-global OnceLock).
fn parse_feed_ahead(v: Option<&str>) -> bool {
    v.map(|s| s != "0").unwrap_or(true)
}

fn parse_flush_segments(v: Option<&str>) -> bool {
    v.map(|s| s == "1").unwrap_or(false)
}

fn parse_prep_ahead(v: Option<&str>) -> bool {
    v.map(|s| s != "0").unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feed_ahead_defaults_on_unless_exact_zero() {
        assert!(parse_feed_ahead(None));
        assert!(parse_feed_ahead(Some("1")));
        assert!(!parse_feed_ahead(Some("0")));
    }

    #[test]
    fn flush_segments_defaults_off_unless_exact_one() {
        assert!(!parse_flush_segments(None));
        assert!(!parse_flush_segments(Some("0")));
        assert!(parse_flush_segments(Some("1")));
        assert!(!parse_flush_segments(Some("yes")));
    }

    #[test]
    fn prep_ahead_defaults_on_unless_exact_zero() {
        assert!(parse_prep_ahead(None));
        assert!(parse_prep_ahead(Some("1")));
        assert!(!parse_prep_ahead(Some("0")));
    }

    #[test]
    fn flush_at_depth_one_is_off() {
        let _g = super::super::frame_depth::force_frame_depth(1);
        assert!(!flush_each_segment());
    }
}
