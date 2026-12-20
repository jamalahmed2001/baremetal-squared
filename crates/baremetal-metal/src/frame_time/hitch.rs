//! Structured stall-cause fields for frames over a wall threshold.
//! Zero work when `TRACE_FRAME_TIME` is off (caller gates via [`super::enabled`]);
//! on sub-threshold frames returns an empty suffix so the present path stays quiet.

use super::{Metric, Snapshot};
use std::time::Duration;

/// Wall time above which a hitch suffix is appended to the frame-time line.
pub const HITCH_WALL: Duration = Duration::from_millis(50);

/// Compact cause fields drawn from the same snapshot as the full frame-time line.
pub(super) fn hitch_suffix(wall: Duration, snapshot: &Snapshot) -> String {
    if wall < HITCH_WALL {
        return String::new();
    }
    let ms = |m: Metric| snapshot.values[m as usize] as f64 / 1_000_000.0;
    format!(
        " hitch pso_miss_ms={:.1} tex_upload_ms={:.1} residency_ms={:.1} submit_encode_ms={:.1} fence_wait_ms={:.1} remirror_ms={:.1} hold_submit_ms={:.1}",
        ms(Metric::PipeOfflock),
        ms(Metric::SyncUpload),
        ms(Metric::Resident),
        ms(Metric::Backend),
        ms(Metric::FenceWait),
        ms(Metric::Remirror),
        ms(Metric::HoldSubmit),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_time::Counters;

    #[test]
    fn hitch_suffix_is_empty_under_threshold() {
        let snap = Counters::new().snapshot();
        assert!(hitch_suffix(Duration::from_millis(49), &snap).is_empty());
        assert!(hitch_suffix(Duration::ZERO, &snap).is_empty());
    }

    #[test]
    fn hitch_suffix_reports_cause_fields_when_wall_spikes() {
        let counters = Counters::new();
        counters.add(Metric::PipeOfflock, 12_500_000);
        counters.add(Metric::SyncUpload, 3_000_000);
        counters.add(Metric::Resident, 1_500_000);
        counters.add(Metric::Backend, 40_000_000);
        counters.add(Metric::FenceWait, 2_000_000);
        counters.add(Metric::Remirror, 58_800_000);
        counters.add(Metric::HoldSubmit, 187_100_000);
        let snap = counters.snapshot();
        let line = hitch_suffix(Duration::from_millis(50), &snap);
        assert!(line.contains("hitch pso_miss_ms=12.5"), "{line}");
        assert!(line.contains("tex_upload_ms=3.0"), "{line}");
        assert!(line.contains("residency_ms=1.5"), "{line}");
        assert!(line.contains("submit_encode_ms=40.0"), "{line}");
        assert!(line.contains("fence_wait_ms=2.0"), "{line}");
        assert!(line.contains("remirror_ms=58.8"), "{line}");
        assert!(line.contains("hold_submit_ms=187.1"), "{line}");
    }
}
