//! The decision table of [`PresentPair`], one test per row, on made-up present times.

use super::*;

const PICTURE: Picture = Picture {
    size: [1920, 1080],
    format: 70,
};

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// A pair in `mode` fed real frames at the given milliseconds; returns each step.
fn feed(pair: &mut PresentPair, start: Instant, times: &[u64]) -> Vec<Step> {
    times
        .iter()
        .map(|t| pair.real_frame(start + ms(*t), PICTURE))
        .collect()
}

#[test]
fn the_switch_values_parse_and_others_are_refused() {
    assert_eq!(Mode::parse(None), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("")), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("off")), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("0")), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("check")), Ok(Mode::Check));
    assert_eq!(Mode::parse(Some("on")), Ok(Mode::On));
    assert_eq!(Mode::parse(Some("1")), Ok(Mode::On));
    let err = Mode::parse(Some("yes")).unwrap_err();
    assert!(err.contains("yes") && err.contains("check"), "{err}");
}

#[test]
fn off_does_nothing_and_counts_nothing() {
    let mut pair = PresentPair::new(Mode::Off);
    let steps = feed(&mut pair, Instant::now(), &[0, 100, 200, 300]);
    assert!(steps.iter().all(|s| *s == Step::Off), "{steps:?}");
    assert_eq!(pair.counters, Counters::default());
}

#[test]
fn the_first_frame_is_only_kept() {
    let mut pair = PresentPair::new(Mode::On);
    assert_eq!(pair.real_frame(Instant::now(), PICTURE), Step::Keep);
    assert_eq!(pair.counters.real, 1);
    assert_eq!(pair.counters.encodes, 0);
    assert_eq!(pair.counters.resets, 1);
}

#[test]
fn the_second_frame_encodes_with_a_reset() {
    let mut pair = PresentPair::new(Mode::On);
    let steps = feed(&mut pair, Instant::now(), &[0, 100]);
    assert_eq!(
        steps[1],
        Step::Encode {
            reset: true,
            delta: ms(100),
            ready: None
        }
    );
    assert_eq!(pair.counters.encodes, 1);
    assert_eq!(pair.counters.warm_up, 1);
}

/// MetalFX returns the current picture for the reset encode and the one after it (measured in
/// `metalfx_interpolate_tests`): only the third encode is a real midpoint.
#[test]
fn two_warm_up_encodes_are_not_ready_and_the_third_is() {
    let mut pair = PresentPair::new(Mode::On);
    let steps = feed(&mut pair, Instant::now(), &[0, 100, 200, 300, 400]);
    let ready: Vec<_> = steps
        .iter()
        .map(|s| match s {
            Step::Encode { ready, .. } => *ready,
            _ => None,
        })
        .collect();
    assert_eq!(ready, vec![None, None, None, Some(ms(50)), Some(ms(50))]);
    assert_eq!(pair.counters.encodes, 4);
    assert_eq!(pair.counters.warm_up, 2);
    assert_eq!(pair.counters.ready, 2);
}

#[test]
fn the_half_interval_is_half_the_median_of_the_last_four_gaps() {
    let mut pace = Pace::default();
    let t = Instant::now();
    // Gaps 100, 60, 140, 100.
    for at in [0, 100, 160, 300, 400] {
        pace.note(t + ms(at));
    }
    // Last four gaps: 100, 60, 140, 100 -> sorted 60, 100, 100, 140, median 100.
    assert_eq!(pace.half_interval(), Some(ms(50)));
    // Two more gaps of 40 push out the oldest two (100, 60): 140, 100, 40, 40 -> median 70.
    pace.note(t + ms(440));
    pace.note(t + ms(480));
    assert_eq!(pace.half_interval(), Some(ms(35)));
}

#[test]
fn there_is_no_pace_until_two_gaps() {
    let mut pace = Pace::default();
    let t = Instant::now();
    assert_eq!(pace.half_interval(), None);
    pace.note(t);
    assert_eq!(pace.half_interval(), None);
    pace.note(t + ms(100));
    assert_eq!(pace.half_interval(), None);
    pace.note(t + ms(200));
    assert_eq!(pace.half_interval(), Some(ms(50)));
}

/// Warm, but the pace was lost: the encode happens, the generated picture is not shown.
#[test]
fn warm_without_a_pace_is_not_ready() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    pair.pace.clear();
    // One gap only after the clear.
    let step = pair.real_frame(t + ms(400), PICTURE);
    assert_eq!(
        step,
        Step::Encode {
            reset: false,
            delta: ms(100),
            ready: None
        }
    );
    assert_eq!(pair.counters.skipped_pace, 1);
}

/// A gap over [`STALL`] (loading, a pause) is not halved: the history is dropped and the warm-up
/// starts again.
#[test]
fn a_long_stall_resets_and_is_not_halved() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let steps = feed(&mut pair, t, &[700, 800, 900, 1000, 1100]);
    assert_eq!(
        steps[0],
        Step::Encode {
            reset: true,
            delta: STALL,
            ready: None
        }
    );
    assert!(
        matches!(
            steps[1],
            Step::Encode {
                reset: false,
                ready: None,
                ..
            }
        ),
        "{:?}",
        steps[1]
    );
    // The third encode after the reset, with two gaps since the stall: ready again.
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: false,
            delta: ms(100),
            ready: Some(ms(50))
        }
    );
    assert_eq!(steps[3], steps[2]);
    assert_eq!(pair.counters.resets, 2);
    assert_eq!(pair.counters.stalls, 1);
}

#[test]
fn a_size_change_drops_the_previous_picture() {
    let mut pair = PresentPair::new(Mode::Check);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let small = Picture {
        size: [1280, 720],
        ..PICTURE
    };
    assert_eq!(pair.real_frame(t + ms(400), small), Step::Keep);
    assert_eq!(
        pair.real_frame(t + ms(500), small),
        Step::Encode {
            reset: true,
            delta: ms(100),
            ready: None
        }
    );
    assert_eq!(pair.counters.resets, 2);
}

#[test]
fn a_format_change_drops_the_previous_picture() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let hdr = Picture {
        format: 90,
        ..PICTURE
    };
    assert_eq!(pair.real_frame(t + ms(400), hdr), Step::Keep);
    assert!(matches!(
        pair.real_frame(t + ms(500), hdr),
        Step::Encode { reset: true, .. }
    ));
}

/// A cut the caller knows of (a camera cut, a menu): the next encode resets, the pace stays.
#[test]
fn a_scene_cut_resets_the_next_encode() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    pair.reset();
    let steps = feed(&mut pair, t, &[400, 500, 600]);
    assert_eq!(
        steps[0],
        Step::Encode {
            reset: true,
            delta: ms(100),
            ready: None
        }
    );
    assert!(matches!(steps[1], Step::Encode { ready: None, .. }));
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: false,
            delta: ms(100),
            ready: Some(ms(50))
        }
    );
}

/// `check` decides as `on` does (so its counters say what `on` would show) but never shows.
#[test]
fn check_is_ready_as_on_and_the_caller_counts_what_it_shows() {
    let t = Instant::now();
    let mut check = PresentPair::new(Mode::Check);
    let mut on = PresentPair::new(Mode::On);
    let times = [0, 100, 200, 300, 400];
    assert_eq!(feed(&mut check, t, &times), feed(&mut on, t, &times));
    on.shown();
    on.no_drawable();
    on.failed();
    assert_eq!(
        (
            on.counters.shown,
            on.counters.skipped_no_drawable,
            on.counters.failed
        ),
        (1, 1, 1)
    );
    assert_eq!(check.counters.shown, 0);
}

/// MetalFX takes the seconds between the two pictures; after a stall that is capped.
#[test]
fn the_delta_is_the_gap_capped_at_the_stall() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    let steps = feed(&mut pair, t, &[0, 33, 5033]);
    assert_eq!(
        steps[1],
        Step::Encode {
            reset: true,
            delta: ms(33),
            ready: None
        }
    );
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: true,
            delta: STALL,
            ready: None
        }
    );
}

/// A hard cut found in the pictures (the GPU's difference, read a frame later): counted, and the
/// next encode resets and warms up again, as for a cut the caller knows of.
#[test]
fn a_detected_cut_is_counted_and_resets_the_next_encode() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let before = pair.counters.resets;
    pair.cut();
    let steps = feed(&mut pair, t, &[400, 500, 600]);
    assert!(matches!(steps[0], Step::Encode { reset: true, ready: None, .. }), "{steps:?}");
    assert!(matches!(steps[1], Step::Encode { ready: None, .. }));
    assert!(matches!(steps[2], Step::Encode { ready: Some(_), .. }));
    assert_eq!((pair.counters.cuts, pair.counters.resets), (1, before + 1));
}

/// A cut in the frame after a stall is one reset, two reasons.
#[test]
fn a_cut_after_a_stall_is_one_reset() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let before = pair.counters.resets;
    feed(&mut pair, t, &[1000]);
    pair.cut();
    pair.cut();
    feed(&mut pair, t, &[1100]);
    assert_eq!((pair.counters.cuts, pair.counters.stalls), (2, 1));
    assert_eq!(pair.counters.resets, before + 2, "the stall's, and one for the cuts");
}

#[test]
fn a_difference_above_the_threshold_is_a_cut() {
    assert!(!is_cut(0.0));
    assert!(!is_cut(CUT));
    assert!(is_cut(CUT + 0.01));
    assert!(is_cut(1.0));
    assert!(!is_cut(f32::NAN), "an unknown difference is no cut");
}
