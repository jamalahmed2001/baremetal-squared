//! The decision table of [`PresentPair`], one test per row, on made-up present times.

use super::*;

const PICTURE: Picture = Picture {
    size: [1920, 1080],
    format: 70,
    input: [1280, 720],
    depth_format: 252,
    motion_format: 65,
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
    let steps = feed(&mut pair, Instant::now(), &[0, 30, 60, 90]);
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
    let steps = feed(&mut pair, Instant::now(), &[0, 40]);
    assert_eq!(
        steps[1],
        Step::Encode {
            reset: true,
            delta: ms(40),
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
    let steps = feed(&mut pair, Instant::now(), &[0, 40, 80, 120, 160]);
    let ready: Vec<_> = steps
        .iter()
        .map(|s| match s {
            Step::Encode { ready, .. } => *ready,
            _ => None,
        })
        .collect();
    assert_eq!(ready, vec![None, None, None, Some(ms(20)), Some(ms(20))]);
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
    pace.note(t + ms(40));
    assert_eq!(pace.half_interval(), None);
    pace.note(t + ms(80));
    assert_eq!(pace.half_interval(), Some(ms(20)));
}

/// Warm, but the pace was lost: the encode happens, the generated picture is not shown.
#[test]
fn warm_without_a_pace_is_not_ready() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    pair.pace.clear();
    // One gap only after the clear.
    let step = pair.real_frame(t + ms(160), PICTURE);
    assert_eq!(
        step,
        Step::Encode {
            reset: false,
            delta: ms(40),
            ready: None
        }
    );
    assert_eq!(pair.counters.skipped_pace, 1);
}

/// Raw frame time > 42 ms (< ~23.8 raw FPS) auto-bypasses, clears pace, and requires 2
/// consecutive frames <= 42 ms to re-arm with `reset = true`; explicit overrides (e.g. 80 ms via
/// `BAREMETAL_INTERP_MAX_MS`) remain honored.
#[test]
fn slow_frame_over_42ms_bypasses_and_rearms_after_two_good_frames() {
    let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
    let t = Instant::now();
    // Warm up at 42 ms (exact boundary is still eligible) and 33 ms frames stay eligible.
    let warm = feed(&mut pair, t, &[0, 33, 66, 108]);
    assert!(matches!(warm[3], Step::Encode { ready: Some(_), .. }));

    // Frame at +43 ms (> 42 ms) triggers slow auto-bypass.
    assert_eq!(pair.real_frame(t + ms(151), PICTURE), Step::Bypass);
    // 1st consecutive good frame (36 ms <= 42 ms): still bypassed by hysteresis.
    assert_eq!(pair.real_frame(t + ms(187), PICTURE), Step::Bypass);
    // 2nd consecutive good frame (36 ms <= 42 ms): re-arms with reset=true (warm-up 1 of 2).
    assert_eq!(
        pair.real_frame(t + ms(223), PICTURE),
        Step::Encode {
            reset: true,
            delta: ms(36),
            ready: None
        }
    );
    // Warm-up 2 of 2.
    assert_eq!(
        pair.real_frame(t + ms(259), PICTURE),
        Step::Encode {
            reset: false,
            delta: ms(36),
            ready: None
        }
    );
    // Ready again at 36 ms -> 18 ms half interval.
    assert_eq!(
        pair.real_frame(t + ms(295), PICTURE),
        Step::Encode {
            reset: false,
            delta: ms(36),
            ready: Some(ms(18))
        }
    );
    assert_eq!(pair.counters.skipped_slow, 2);

    // Override (e.g. BAREMETAL_INTERP_MAX_MS=80): 55 ms frames stay active and > 80 ms bypasses.
    let mut tuned = PresentPair::with_slow_frame(Mode::On, Duration::from_millis(80));
    let tuned_warm = feed(&mut tuned, t, &[0, 55, 110, 190]);
    assert!(matches!(tuned_warm[3], Step::Encode { ready: Some(_), .. }));
    assert_eq!(tuned.real_frame(t + ms(271), PICTURE), Step::Bypass);
}

/// Oscillating around 42 ms (43, 33, 43, 33, 43) stays bypassed without strobing on/off.
#[test]
fn oscillating_around_42ms_never_strobes_on() {
    let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 33, 66, 99]);
    let mut now = 99u64;
    for gap in [43, 33, 43, 33, 43, 33, 43] {
        now += gap;
        assert_eq!(
            pair.real_frame(t + ms(now), PICTURE),
            Step::Bypass,
            "gap {gap} ms at t={now} must stay bypassed"
        );
    }
    assert_eq!(pair.counters.skipped_slow, 7);
}

/// A gap over [`STALL`] (loading, a pause) counts a stall, bypasses, and re-arms after two good
/// frames with a reset and warm-up.
#[test]
fn a_long_stall_resets_and_is_not_halved() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    // 400 ms stall, then 30 ms good frames:
    // +400 -> Bypass (stall + slow)
    // +40  -> Bypass (good 1 of 2)
    // +40  -> Encode reset=true (good 2 of 2, warm-up 1)
    // +40  -> Encode reset=false (warm-up 2)
    // +40  -> Encode reset=false, ready=Some(20ms)
    let steps = feed(&mut pair, t, &[520, 560, 600, 640, 680, 720]);
    assert_eq!(steps[0], Step::Bypass);
    assert_eq!(steps[1], Step::Bypass);
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: true,
            delta: ms(40),
            ready: None
        }
    );
    assert_eq!(
        steps[3],
        Step::Encode {
            reset: false,
            delta: ms(40),
            ready: None
        }
    );
    assert_eq!(
        steps[4],
        Step::Encode {
            reset: false,
            delta: ms(40),
            ready: Some(ms(20))
        }
    );
    assert_eq!(steps[5], steps[4]);
    assert_eq!(pair.counters.resets, 2);
    assert_eq!(pair.counters.stalls, 1);
    assert_eq!(pair.counters.skipped_slow, 2);
}

#[test]
fn a_size_or_input_change_drops_the_previous_picture() {
    let mut pair = PresentPair::new(Mode::Check);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    let small = Picture {
        size: [1280, 720],
        ..PICTURE
    };
    assert_eq!(pair.real_frame(t + ms(160), small), Step::Keep);
    assert_eq!(
        pair.real_frame(t + ms(200), small),
        Step::Encode {
            reset: true,
            delta: ms(40),
            ready: None
        }
    );
    // Dynamic render-scale change on input (depth/motion) also drops history.
    let drs = Picture {
        input: [960, 540],
        ..small
    };
    assert_eq!(pair.real_frame(t + ms(240), drs), Step::Keep);
    assert_eq!(
        pair.real_frame(t + ms(280), drs),
        Step::Encode {
            reset: true,
            delta: ms(40),
            ready: None
        }
    );
    assert_eq!(pair.counters.resets, 3);
}

#[test]
fn a_format_change_drops_the_previous_picture() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    let hdr = Picture {
        format: 90,
        ..PICTURE
    };
    assert_eq!(pair.real_frame(t + ms(160), hdr), Step::Keep);
    assert!(matches!(
        pair.real_frame(t + ms(200), hdr),
        Step::Encode { reset: true, .. }
    ));
    let depth_changed = Picture {
        depth_format: 55,
        ..hdr
    };
    assert_eq!(pair.real_frame(t + ms(240), depth_changed), Step::Keep);
}

/// A cut the caller knows of (a camera cut, a menu): the next encode resets, the pace stays.
#[test]
fn a_scene_cut_resets_the_next_encode() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    pair.reset();
    let steps = feed(&mut pair, t, &[160, 200, 240]);
    assert_eq!(
        steps[0],
        Step::Encode {
            reset: true,
            delta: ms(40),
            ready: None
        }
    );
    assert!(matches!(steps[1], Step::Encode { ready: None, .. }));
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: false,
            delta: ms(40),
            ready: Some(ms(20))
        }
    );
}

/// Missing real inputs (`bypass_no_inputs`) and movie bypass (`bypass_movie`) drop history and
/// force `reset = true` on the next eligible frame.
#[test]
fn missing_inputs_and_movie_bypass_force_reset_on_recovery() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    pair.bypass_no_inputs(t + ms(160));
    assert_eq!(pair.counters.skipped_no_inputs, 1);
    let step = pair.real_frame(t + ms(200), PICTURE);
    assert_eq!(
        step,
        Step::Encode {
            reset: true,
            delta: ms(40),
            ready: None
        }
    );
    feed(&mut pair, t, &[240, 280]);
    pair.bypass_movie(t + ms(320));
    let step = pair.real_frame(t + ms(360), PICTURE);
    assert_eq!(
        step,
        Step::Encode {
            reset: true,
            delta: ms(40),
            ready: None
        }
    );
}

/// `check` decides as `on` does (so its counters say what `on` would show) but never shows.
#[test]
fn check_is_ready_as_on_and_the_caller_counts_what_it_shows() {
    let t = Instant::now();
    let mut check = PresentPair::new(Mode::Check);
    let mut on = PresentPair::new(Mode::On);
    let times = [0, 40, 80, 120, 160];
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

/// A hard cut found in the pictures (the GPU's difference, read a frame later): counted, and the
/// next encode resets and warms up again, as for a cut the caller knows of.
#[test]
fn a_detected_cut_is_counted_and_resets_the_next_encode() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    let before = pair.counters.resets;
    pair.cut();
    let steps = feed(&mut pair, t, &[160, 200, 240]);
    assert!(
        matches!(
            steps[0],
            Step::Encode {
                reset: true,
                ready: None,
                ..
            }
        ),
        "{steps:?}"
    );
    assert!(matches!(steps[1], Step::Encode { ready: None, .. }));
    assert!(matches!(steps[2], Step::Encode { ready: Some(_), .. }));
    assert_eq!((pair.counters.cuts, pair.counters.resets), (1, before + 1));
}

/// A cut in the frame after a stall is one reset, two reasons.
#[test]
fn a_cut_after_a_stall_is_one_reset() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 40, 80, 120]);
    let before = pair.counters.resets;
    feed(&mut pair, t, &[1000]);
    pair.cut();
    pair.cut();
    feed(&mut pair, t, &[1040, 1080]);
    assert_eq!((pair.counters.cuts, pair.counters.stalls), (2, 1));
    assert_eq!(
        pair.counters.resets,
        before + 1,
        "stall and cuts before the next encode coalesce into one pending reset"
    );
}

#[test]
fn a_difference_above_the_threshold_is_a_cut() {
    assert!(!is_cut(0.0));
    assert!(!is_cut(CUT));
    assert!(is_cut(CUT + 0.01));
    assert!(is_cut(1.0));
    assert!(!is_cut(f32::NAN), "an unknown difference is no cut");
}
