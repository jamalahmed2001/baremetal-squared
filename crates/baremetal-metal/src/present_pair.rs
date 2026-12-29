//! When to show a generated picture between two real ones (MetalFX frame interpolation at
//! present, #153): pure pacing and state, no Metal calls.
//!
//! Each real frame the title presents is fed in with the time it is presented and what its
//! picture is ([`PresentPair::real_frame`]). The answer ([`Step`]) says whether to keep the
//! picture only (the first one, or one of a new size or format: there is nothing to interpolate
//! from), or to encode the interpolation, with or without dropping MetalFX's history, and whether
//! the result is a real midpoint that can be shown. A shown one goes on screen at once and the
//! real picture half an interval later, so presents come at an even pace; half an interval is
//! half the median of the last few gaps between real frames.
//!
//! The history is dropped after a gap over [`STALL`] (loading, a pause), on a change of size or
//! format, and when the caller says so ([`PresentPair::reset`]: a camera cut). After a drop the
//! first [`WARM_UP`] encodes return the current picture unchanged (measured in
//! `metalfx_interpolate_tests`), so they are encoded but not ready.
//!
//! Presentation latency stays bounded without an extra tripwire: kept gaps are ≤ [`STALL`] so a
//! ready half-interval is ≤ [`STALL`] / 2, the deferred present offset is also capped by
//! [`READY_MAX`] (so a slow median cannot push the real picture out by more than that), and a
//! deferred real the caller cannot stage (no second drawable / no spare) is presented at once via
//! [`PresentPair::no_drawable`]. A put-off / held frame must call [`PresentPair::bypass_put_off`]
//! so history is dropped instead of blending across the hole.
//!
//! Cadence: a generated midpoint must never delay a real. Once the paced interval is at least
//! [`READY_MAX`], a real whose gap is more than 1.5× that interval skips the midpoint for that
//! pair (`ready = None`, [`Counters::skipped_cadence`]) rather than queueing — queueing one slow
//! real turns into two late presents. Smaller test/micro paces are left alone.
//!
//! Native FPS for logs and the window title is real presents only ([`native_fps`]); generated
//! midpoints are counted separately (`shown` / `presented_fps`) and must not be folded in.

use std::time::{Duration, Instant};

/// A gap between real frames longer than this is a stall, not a frame time: it is not halved and
/// the history is dropped.
pub const STALL: Duration = Duration::from_millis(250);

/// Default raw frame interval limit (42 ms = ~23.8 raw FPS) above which interpolation auto-bypasses
/// the midpoint (safety). Mere hitches keep history; gaps over [`STALL`] still reset. Re-arms after
/// [`SLOW_REARM_FRAMES`] consecutive eligible frames. Override via `BAREMETAL_INTERP_MAX_MS`
/// (clamped to 20..=200 ms).
pub const SLOW_FRAME: Duration = Duration::from_millis(42);

/// Resolve the configured slow-frame bypass limit from `BAREMETAL_INTERP_MAX_MS` (default 42 ms).
pub fn configured_slow_frame() -> Duration {
    std::env::var("BAREMETAL_INTERP_MAX_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|ms| Duration::from_millis(ms.clamp(20, 200)))
        .unwrap_or(SLOW_FRAME)
}

/// Consecutive real frames with delta <= [`SLOW_FRAME`] required to re-arm after a slow bypass,
/// preventing strobing on/off when raw frame time hovers around the bypass limit.
pub const SLOW_REARM_FRAMES: u32 = 2;

/// Cap on the deferred real present offset after a generated midpoint (measured P95 rose ~44 ms
/// with uncapped ~28 ms halves at ~16 native FPS); midpoint still encodes, real lands sooner.
pub const READY_MAX: Duration = Duration::from_millis(20);

/// Encodes after a reset that return the current picture rather than a midpoint.
pub const WARM_UP: u32 = 2;

/// Real presents per second over `secs`; generated midpoints must not be passed as `real`.
pub fn native_fps(real: u64, secs: f64) -> f64 {
    if secs > 0.0 {
        real as f64 / secs
    } else {
        0.0
    }
}

/// The mean luminance difference (0 to 1, on a 32 by 18 grid, [`crate::present_cut`]) above
/// which two pictures are a hard cut: no midpoint is shown between them. On high-contrast blobs a
/// pan of 48 pixels at 1080p measured 0.05 and one of 96 pixels 0.10; another scene 0.35
/// (`present_cut_tests`). In the title's intro, frames 0.12 to 0.14 apart showed double images
/// at about 8 real fps; in the world the difference stays near 0.02 (#153).
pub const CUT: f32 = 0.10;

/// Whether a difference of the cut metric is a hard cut; an unknown (NaN) one is not.
pub fn is_cut(diff: f32) -> bool {
    diff > CUT
}

/// How many of the last gaps the pace looks at.
const GAPS: usize = 4;

/// `BAREMETAL_PRESENT_INTERPOLATION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Present as before.
    Off,
    /// Encode the interpolation each frame, present as before, and count.
    Check,
    /// Show the generated picture, then the real one.
    On,
}

impl Mode {
    /// Unset, empty, `off` or `0` is off; `check`; `on` or `1`.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "off" | "0") => Ok(Self::Off),
            Some("check") => Ok(Self::Check),
            Some("on" | "1") => Ok(Self::On),
            Some(other) => Err(format!("{other:?} is not off, check or on")),
        }
    }
}

/// What a real frame shows, as far as the interpolator cares: any change in presented colour or
/// render-resolution depth/motion geometry/formats drops the history and rebuilds the interpolator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture {
    /// Presented colour / output size (width, height).
    pub size: [usize; 2],
    /// Presented colour pixel format, as a number (Metal's).
    pub format: usize,
    /// Depth and motion render size (width, height).
    pub input: [usize; 2],
    /// Depth pixel format, as a number (Metal's).
    pub depth_format: usize,
    /// Motion pixel format, as a number (Metal's).
    pub motion_format: usize,
}

/// The gaps between the last real frames.
#[derive(Default)]
pub struct Pace {
    last: Option<Instant>,
    /// Oldest first, at most [`GAPS`], none over [`STALL`].
    gaps: Vec<Duration>,
}

impl Pace {
    /// A real frame at `now`: the gap since the one before, if there was one. A gap over
    /// [`STALL`] is returned but not kept, and the kept ones are dropped.
    pub fn note(&mut self, now: Instant) -> Option<Duration> {
        let gap = self
            .last
            .replace(now)
            .map(|last| now.saturating_duration_since(last))?;
        if gap > STALL {
            self.gaps.clear();
        } else {
            if self.gaps.len() == GAPS {
                self.gaps.remove(0);
            }
            self.gaps.push(gap);
        }
        Some(gap)
    }

    /// Half the median of the kept gaps, once there are two.
    pub fn half_interval(&self) -> Option<Duration> {
        if self.gaps.len() < 2 {
            return None;
        }
        let mut sorted = self.gaps.clone();
        sorted.sort_unstable();
        let n = sorted.len();
        let median = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        };
        Some(median / 2)
    }

    /// Forget the kept gaps; the time of the last frame stays.
    pub fn clear(&mut self) {
        self.gaps.clear();
    }
}

/// What to do with a real frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The mode is off: present as before.
    Off,
    /// Keep this picture as the previous one; encode nothing.
    Keep,
    /// Raw frame time exceeded [`SLOW_FRAME`] or is waiting for [`SLOW_REARM_FRAMES`] good
    /// frames to re-arm: do not emit an interpolated frame (safety bypass). History is kept when
    /// the surface identity is unchanged; only a gap over [`STALL`] arms a reset.
    Bypass,
    /// Encode the picture between the previous one and this one, then keep this one.
    Encode {
        /// Drop MetalFX's history first.
        reset: bool,
        /// The time between the two pictures (for MetalFX), at most [`STALL`].
        delta: Duration,
        /// A real midpoint: show it now and the real picture this much later. `None` in the
        /// warm-up and while there is no pace.
        ready: Option<Duration>,
    },
}

/// Why history was dropped: one counter per call site for the summary line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetReason {
    /// First picture, or presented size / format / input geometry changed.
    Picture,
    /// Gap over [`STALL`] (pause / load) entered through the slow-frame path.
    Slow,
    /// No real depth/motion inputs for this frame.
    NoInputs,
    /// CPU movie / video plane active.
    Movie,
    /// Put-off / held present skipped encoding.
    PutOff,
    /// Stale or duplicate capture seq (not a forward multi-capture gap).
    CaptureHole,
    /// Hard cut ([`PresentPair::cut`] or GPU cut metric).
    Cut,
    /// Upscaler `inputs.reset` accepted by the present-interp filter.
    Upscale,
    /// Interpolator build / encode refused the frame.
    Failed,
    /// Generic [`PresentPair::reset`] (tests / unspecified caller).
    Caller,
}

/// What happened so far, for the periodic log line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Real frames fed in (mode not off).
    pub real: u64,
    pub encodes: u64,
    /// Encodes that were real midpoints with a pace.
    pub ready: u64,
    /// Generated pictures put on screen.
    pub shown: u64,
    /// History drops: first picture, size or format change, stall, cut, bypass.
    pub resets: u64,
    /// Hard cuts found in the pictures ([`PresentPair::cut`]).
    pub cuts: u64,
    pub stalls: u64,
    /// Encodes in the warm-up after a reset.
    pub warm_up: u64,
    /// Warm encodes not ready because there was no pace.
    pub skipped_pace: u64,
    /// Encodes whose midpoint was skipped: this real's gap overran the paced interval.
    pub skipped_cadence: u64,
    /// Frames bypassed because raw frame delta exceeded [`SLOW_FRAME`] (or during re-arm hysteresis).
    pub skipped_slow: u64,
    /// Frames bypassed because no real depth/motion inputs were captured for this frame.
    pub skipped_no_inputs: u64,
    /// Frames bypassed because a put-off / held present left a hole in the pair stream.
    pub skipped_put_off: u64,
    /// Ready pictures not shown because a second drawable was not there.
    pub skipped_no_drawable: u64,
    /// Shown pairs whose real picture the drawable worker presented (no second drawable at the
    /// present).
    pub deferred: u64,
    /// Frames the interpolator could not be made or encoded for.
    pub failed: u64,
    /// Per-site reset attempts (count even when coalesced into one pending drop).
    pub reset_picture: u64,
    pub reset_slow: u64,
    pub reset_no_inputs: u64,
    pub reset_movie: u64,
    pub reset_put_off: u64,
    pub reset_capture_hole: u64,
    pub reset_cut: u64,
    pub reset_upscale: u64,
    pub reset_failed: u64,
    pub reset_caller: u64,
}

impl Counters {
    /// Bump the counter for one reset call site.
    pub fn note_reset_reason(&mut self, reason: ResetReason) {
        match reason {
            ResetReason::Picture => self.reset_picture += 1,
            ResetReason::Slow => self.reset_slow += 1,
            ResetReason::NoInputs => self.reset_no_inputs += 1,
            ResetReason::Movie => self.reset_movie += 1,
            ResetReason::PutOff => self.reset_put_off += 1,
            ResetReason::CaptureHole => self.reset_capture_hole += 1,
            ResetReason::Cut => self.reset_cut += 1,
            ResetReason::Upscale => self.reset_upscale += 1,
            ResetReason::Failed => self.reset_failed += 1,
            ResetReason::Caller => self.reset_caller += 1,
        }
    }

    /// Compact `picture:N,…` list of non-zero per-site reset counts for the log line.
    pub fn reset_reasons_tag(&self) -> Option<String> {
        let parts: [(&str, u64); 10] = [
            ("picture", self.reset_picture),
            ("slow", self.reset_slow),
            ("no_inputs", self.reset_no_inputs),
            ("movie", self.reset_movie),
            ("put_off", self.reset_put_off),
            ("capture_hole", self.reset_capture_hole),
            ("cut", self.reset_cut),
            ("upscale", self.reset_upscale),
            ("failed", self.reset_failed),
            ("caller", self.reset_caller),
        ];
        let mut out = String::new();
        for (name, n) in parts {
            if n == 0 {
                continue;
            }
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(name);
            out.push(':');
            out.push_str(&n.to_string());
        }
        (!out.is_empty()).then_some(out)
    }
}

/// The pacing and history state of one surface.
pub struct PresentPair {
    mode: Mode,
    slow_frame: Duration,
    pace: Pace,
    picture: Option<Picture>,
    /// Encodes since the last reset (the reset one is 1).
    since_reset: u32,
    reset_next: bool,
    /// True after a raw frame delta > `slow_frame` until [`SLOW_REARM_FRAMES`] consecutive
    /// frames <= `slow_frame` arrive.
    slow_bypass: bool,
    good_since_slow: u32,
    pub counters: Counters,
}

impl PresentPair {
    pub fn new(mode: Mode) -> Self {
        Self::with_slow_frame(mode, configured_slow_frame())
    }

    pub fn with_slow_frame(mode: Mode, slow_frame: Duration) -> Self {
        Self {
            mode,
            slow_frame,
            pace: Pace::default(),
            picture: None,
            since_reset: 0,
            reset_next: true,
            slow_bypass: false,
            good_since_slow: 0,
            counters: Counters::default(),
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// A real frame showing `picture` is presented at `now`.
    pub fn real_frame(&mut self, now: Instant, picture: Picture) -> Step {
        if self.mode == Mode::Off {
            return Step::Off;
        }
        self.counters.real += 1;
        // Paced interval before this gap: used so a slow current frame cannot inflate the bar.
        let paced = self.pace.half_interval().map(|h| h + h);
        let gap = self.pace.note(now);
        if self.picture.replace(picture) != Some(picture) {
            // Always count: initial reset_next is already armed, and a new size/format is a new drop.
            self.counters.note_reset_reason(ResetReason::Picture);
            self.counters.resets += 1;
            self.reset_next = true;
            self.slow_bypass = false;
            self.good_since_slow = 0;
            if let Some(gap) = gap
                && gap > self.slow_frame
            {
                if gap > STALL {
                    self.counters.stalls += 1;
                }
                self.pace.clear();
                self.slow_bypass = true;
            }
            return Step::Keep;
        }
        let gap = gap.unwrap_or_default();
        if gap > self.slow_frame {
            // Stall (pause/load) genuinely invalidates temporal history; a mere hitch does not —
            // surface identity is unchanged, so only skip the midpoint (safety bypass).
            if gap > STALL {
                self.counters.stalls += 1;
                self.arm_reset(ResetReason::Slow);
            }
            self.pace.clear();
            self.slow_bypass = true;
            self.good_since_slow = 0;
            self.counters.skipped_slow += 1;
            return Step::Bypass;
        }
        if self.slow_bypass {
            self.good_since_slow += 1;
            if self.good_since_slow < SLOW_REARM_FRAMES {
                self.counters.skipped_slow += 1;
                return Step::Bypass;
            }
            self.slow_bypass = false;
            self.good_since_slow = 0;
            // Mere-slow rearm: hold midpoints for warm-up without discarding MetalFX history.
            if !self.reset_next {
                self.since_reset = 0;
            }
        }
        let reset = std::mem::take(&mut self.reset_next);
        self.since_reset = if reset {
            1
        } else {
            self.since_reset.saturating_add(1)
        };
        let c = &mut self.counters;
        c.encodes += 1;
        let ready = if self.since_reset <= WARM_UP {
            c.warm_up += 1;
            None
        } else if paced.is_some_and(|interval| {
            // Real-game pace only; >1.5× paced turns one late real into two presents if queued.
            interval >= READY_MAX && gap > interval + interval / 2
        }) {
            c.skipped_cadence += 1;
            None
        } else {
            match self.pace.half_interval() {
                None => {
                    c.skipped_pace += 1;
                    None
                }
                // Cap deferred wait so a slow median cannot push the real picture past READY_MAX.
                Some(half) => {
                    c.ready += 1;
                    Some(half.min(READY_MAX))
                }
            }
        };
        Step::Encode {
            reset,
            delta: gap.min(STALL),
            ready,
        }
    }

    /// Fail-closed bypass when no real depth/motion inputs were captured for this frame
    /// (e.g. menu, loading screen, non-3D UI frame): drops history and clears stale pace gaps.
    pub fn bypass_no_inputs(&mut self, now: Instant) {
        if self.mode == Mode::Off {
            return;
        }
        self.counters.real += 1;
        self.counters.skipped_no_inputs += 1;
        let _ = self.pace.note(now);
        self.pace.clear();
        self.arm_reset(ResetReason::NoInputs);
    }

    /// Bypass while a CPU-decoded movie plane is active: keeps frame clock current, drops history,
    /// and clears stale pace gaps.
    pub fn bypass_movie(&mut self, now: Instant) {
        if self.mode == Mode::Off {
            return;
        }
        let _ = self.pace.note(now);
        self.pace.clear();
        self.arm_reset(ResetReason::Movie);
    }

    /// Fail-closed bypass when a put-off / held present skips encoding: drops history and pace so
    /// the next real frame cannot blend a stale pair across the hole.
    pub fn bypass_put_off(&mut self, now: Instant) {
        if self.mode == Mode::Off {
            return;
        }
        self.counters.real += 1;
        self.counters.skipped_put_off += 1;
        let _ = self.pace.note(now);
        self.pace.clear();
        self.arm_reset(ResetReason::PutOff);
    }

    /// Stale/duplicate capture seq between presented reals: drop history and pace without counting
    /// another real — the caller still feeds this frame through [`Self::real_frame`].
    pub fn note_capture_hole(&mut self) {
        if self.mode == Mode::Off {
            return;
        }
        self.counters.skipped_put_off += 1;
        self.pace.clear();
        self.arm_reset(ResetReason::CaptureHole);
    }

    /// Drop the history at the next frame (unspecified caller; prefer [`Self::arm_reset`]).
    pub fn reset(&mut self) {
        self.arm_reset(ResetReason::Caller);
    }

    /// Drop history at the next frame and count `reason` (even when already pending).
    pub fn arm_reset(&mut self, reason: ResetReason) {
        self.counters.note_reset_reason(reason);
        if !self.reset_next {
            self.counters.resets += 1;
        }
        self.reset_next = true;
    }

    /// The last two pictures were a hard cut (found by the GPU a frame late; that frame showed
    /// the real picture twice): drop the history at the next frame.
    pub fn cut(&mut self) {
        self.counters.cuts += 1;
        self.arm_reset(ResetReason::Cut);
    }

    /// A ready picture was put on screen.
    pub fn shown(&mut self) {
        self.counters.shown += 1;
    }

    /// A shown pair's real picture went to the drawable worker.
    pub fn deferred(&mut self) {
        self.counters.deferred += 1;
    }

    /// A ready picture was not shown: no second drawable.
    pub fn no_drawable(&mut self) {
        self.counters.skipped_no_drawable += 1;
    }

    /// The interpolator could not be made, or refused the frame.
    pub fn failed(&mut self) {
        self.counters.failed += 1;
    }
}

/// Latency bounds already enforced by [`Pace`] / [`PresentPair::no_drawable`] (no extra tripwire).
#[cfg(test)]
mod latency_bound_tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// A gap over [`STALL`] is returned but not kept, and prior gaps are dropped.
    #[test]
    fn a_pace_gap_over_stall_clears_history() {
        let mut pace = Pace::default();
        let t = Instant::now();
        pace.note(t);
        pace.note(t + ms(40));
        pace.note(t + ms(80));
        assert_eq!(pace.half_interval(), Some(ms(20)));
        let gap = pace.note(t + ms(80) + STALL + ms(1));
        assert!(gap.is_some_and(|g| g > STALL));
        assert_eq!(pace.half_interval(), None, "stall must drop kept gaps");
        // One good gap after the clear is not enough for a half-interval.
        pace.note(t + ms(80) + STALL + ms(1) + ms(40));
        assert_eq!(pace.half_interval(), None);
        pace.note(t + ms(80) + STALL + ms(1) + ms(80));
        assert_eq!(pace.half_interval(), Some(ms(20)));
    }

    /// Ready half-intervals cannot exceed [`STALL`] / 2: larger gaps never enter the pace window.
    #[test]
    fn half_interval_never_exceeds_half_stall() {
        let mut pace = Pace::default();
        let t = Instant::now();
        pace.note(t);
        // Four gaps at the stall ceiling.
        for i in 1..=4u32 {
            pace.note(t + STALL * i);
        }
        assert_eq!(pace.half_interval(), Some(STALL / 2));
        // A gap just over STALL clears; half-interval stays absent until two good gaps return.
        pace.note(t + STALL * 4 + STALL + ms(1));
        assert_eq!(pace.half_interval(), None);
    }

    /// Caller's fail-closed path when a pair cannot be staged: count and present the real one now.
    #[test]
    fn no_drawable_counts_the_present_at_once_path() {
        let mut pair = PresentPair::new(Mode::On);
        assert_eq!(pair.counters.skipped_no_drawable, 0);
        pair.no_drawable();
        pair.no_drawable();
        assert_eq!(pair.counters.skipped_no_drawable, 2);
        assert_eq!(pair.counters.deferred, 0, "no_drawable must not mark a defer");
        assert_eq!(pair.mode(), Mode::On);
    }

    /// Slow medians still encode, but the deferred real wait is capped at [`READY_MAX`].
    #[test]
    fn ready_present_offset_is_capped_at_ready_max() {
        // 56 ms gaps → uncapped half 28 ms; raise SLOW_FRAME so they stay eligible.
        let mut pair = PresentPair::with_slow_frame(Mode::On, ms(80));
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 56, 112, 168, 224] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        match pair.real_frame(t + ms(280), pic) {
            Step::Encode {
                ready: Some(wait), ..
            } => {
                assert_eq!(wait, READY_MAX, "56 ms gaps → half 28 ms must clamp to READY_MAX");
                assert!(wait < ms(28), "cap must cut the uncapped half");
            }
            other => panic!("expected capped ready encode, got {other:?}"),
        }
    }

    /// A stall bypasses (no midpoint); a put-off hole also bypasses and forces reset on recovery.
    #[test]
    fn stall_and_put_off_bypass_instead_of_blending_a_stale_pair() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        assert!(matches!(
            pair.real_frame(t + ms(120) + STALL + ms(1), pic),
            Step::Bypass
        ));
        assert_eq!(pair.counters.stalls, 1);

        let mut pair = PresentPair::new(Mode::On);
        for at in [0u64, 40, 80, 120] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        let ready_before = pair.counters.ready;
        pair.bypass_put_off(t + ms(140));
        assert_eq!(pair.counters.skipped_put_off, 1);
        assert_eq!(pair.counters.ready, ready_before, "put-off must not count a ready midpoint");
        match pair.real_frame(t + ms(180), pic) {
            Step::Encode {
                reset: true,
                ready: None,
                ..
            } => {}
            other => panic!("put-off recovery must reset and warm up, got {other:?}"),
        }
    }

    /// Camera cut drops history: next encode resets and is not ready.
    #[test]
    fn camera_cut_resets_history_before_the_next_encode() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        pair.cut();
        assert_eq!(pair.counters.cuts, 1);
        assert!(matches!(
            pair.real_frame(t + ms(160), pic),
            Step::Encode {
                reset: true,
                ready: None,
                ..
            }
        ));
    }

    /// A real gap more than 1.5× the paced interval skips the generated midpoint (no queue/defer).
    #[test]
    fn real_over_paced_interval_skips_generated_not_queued() {
        // Pace at 40 ms; raise SLOW_FRAME so a 70 ms hitch stays an Encode, not Bypass.
        // 70 > 40 + 20 → skip; 55 ms (=1.375×) and the slow_frame 42 ms warm-up must not.
        let mut pair = PresentPair::with_slow_frame(Mode::On, ms(80));
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120, 160] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        assert!(
            matches!(
                pair.real_frame(t + ms(200), pic),
                Step::Encode {
                    ready: Some(_),
                    ..
                }
            ),
            "steady 40 ms must still show a midpoint"
        );
        let ready_before = pair.counters.ready;
        assert!(
            matches!(
                pair.real_frame(t + ms(255), pic),
                Step::Encode {
                    ready: Some(_),
                    ..
                }
            ),
            "55 ms after 40 ms pace is within the 1.5× cadence bar"
        );
        match pair.real_frame(t + ms(255 + 70), pic) {
            Step::Encode {
                ready: None,
                reset: false,
                ..
            } => {}
            other => panic!("70 ms over 40 ms pace must skip generated, got {other:?}"),
        }
        assert_eq!(pair.counters.skipped_cadence, 1);
        assert_eq!(
            pair.counters.ready,
            ready_before + 1,
            "only the cadence hitch must omit a ready midpoint"
        );
    }

    /// Put-off and cut both bypass blending: history reset, no ready midpoint across the hole.
    #[test]
    fn put_off_and_cut_bypass_and_reset_history() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120, 160] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        pair.bypass_put_off(t + ms(180));
        assert_eq!(pair.counters.skipped_put_off, 1);
        assert!(matches!(
            pair.real_frame(t + ms(220), pic),
            Step::Encode {
                reset: true,
                ready: None,
                ..
            }
        ));
        for at in [260u64, 300, 340] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        pair.cut();
        assert_eq!(pair.counters.cuts, 1);
        assert!(matches!(
            pair.real_frame(t + ms(380), pic),
            Step::Encode {
                reset: true,
                ready: None,
                ..
            }
        ));
    }

    /// HUD / phone frames are not scene pairs: no-inputs and movie bypass never mark ready.
    #[test]
    fn hud_and_phone_frames_are_not_interpolated() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        pair.bypass_no_inputs(t);
        pair.bypass_movie(t + ms(40));
        assert_eq!(pair.counters.skipped_no_inputs, 1);
        assert_eq!(pair.counters.ready, 0);
        assert_eq!(pair.counters.shown, 0);
        assert_eq!(pair.counters.encodes, 0);
    }

    /// A capture-seq hole (untaken UpscalePass snapshot) resets without a ready midpoint on recovery.
    #[test]
    fn capture_hole_resets_and_skips_ready_on_recovery() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120, 160] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        let ready_before = pair.counters.ready;
        let real_before = pair.counters.real;
        pair.note_capture_hole();
        assert_eq!(pair.counters.skipped_put_off, 1);
        assert_eq!(pair.counters.real, real_before, "hole must not double-count the recovering real");
        assert_eq!(pair.counters.ready, ready_before);
        match pair.real_frame(t + ms(200), pic) {
            Step::Encode {
                reset: true,
                ready: None,
                ..
            } => {}
            other => panic!("capture hole recovery must reset and warm up, got {other:?}"),
        }
    }

    /// Native FPS is real presents / time; generated `shown` frames must not inflate it.
    #[test]
    fn native_fps_excludes_generated_frames() {
        assert_eq!(native_fps(64, 8.0), 8.0);
        assert_eq!(native_fps(0, 1.0), 0.0);
        assert_eq!(native_fps(10, 0.0), 0.0);
        // 64 real + 56 shown over 8 s → native stays 8.0, not 15.0 presented.
        let real = 64u64;
        let shown = 56u64;
        assert_eq!(native_fps(real, 8.0), 8.0);
        assert_ne!(
            native_fps(real, 8.0),
            native_fps(real + shown, 8.0),
            "folding shown into native_fps must fail this test"
        );
    }

    /// Steady unchanged picture/size/ownership: after warm-up, no further resets.
    #[test]
    fn steady_unchanged_inputs_produce_no_reset() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120, 160, 200, 240, 280] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        let resets_after_warm = pair.counters.resets;
        let reasons_after_warm = pair.counters.reset_picture;
        for at in [320u64, 360, 400, 440, 480, 520] {
            match pair.real_frame(t + ms(at), pic) {
                Step::Encode {
                    reset: false,
                    ready: Some(_),
                    ..
                } => {}
                other => panic!("steady frame must encode without reset, got {other:?}"),
            }
        }
        assert_eq!(
            pair.counters.resets, resets_after_warm,
            "unchanged inputs must not arm another reset"
        );
        assert_eq!(pair.counters.reset_picture, reasons_after_warm);
        assert_eq!(pair.counters.reset_capture_hole, 0);
        assert_eq!(pair.counters.reset_upscale, 0);
    }

    /// Mere slow hitch: bypass + skipped_slow only; history survives (not a reset reason).
    #[test]
    fn mere_slow_hitch_is_bypass_not_history_reset() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 33, 66, 108] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        let resets_before = pair.counters.resets;
        assert_eq!(pair.real_frame(t + ms(151), pic), Step::Bypass);
        assert_eq!(pair.real_frame(t + ms(187), pic), Step::Bypass);
        match pair.real_frame(t + ms(223), pic) {
            Step::Encode {
                reset: false,
                ready: None,
                ..
            } => {}
            other => panic!("mere slow rearm must keep history, got {other:?}"),
        }
        assert_eq!(pair.counters.skipped_slow, 2);
        assert_eq!(pair.counters.reset_slow, 0, "mere hitch must not count as a reset");
        assert_eq!(pair.counters.resets, resets_before);
        assert_eq!(pair.counters.stalls, 0);
    }

    /// Stall still drops history; movie / picture change still reset.
    #[test]
    fn stall_movie_and_picture_change_still_reset_history() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        let before = pair.counters.resets;
        assert_eq!(pair.real_frame(t + ms(120) + STALL + ms(1), pic), Step::Bypass);
        assert_eq!(pair.counters.stalls, 1);
        assert_eq!(pair.counters.reset_slow, 1);
        assert_eq!(pair.real_frame(t + ms(120) + STALL + ms(41), pic), Step::Bypass);
        match pair.real_frame(t + ms(120) + STALL + ms(81), pic) {
            Step::Encode {
                reset: true,
                ready: None,
                ..
            } => {}
            other => panic!("stall recovery must reset, got {other:?}"),
        }
        assert_eq!(pair.counters.resets, before + 1);

        pair.bypass_movie(t + ms(120) + STALL + ms(200));
        assert_eq!(pair.counters.reset_movie, 1);
        match pair.real_frame(t + ms(120) + STALL + ms(240), pic) {
            Step::Encode { reset: true, .. } => {}
            other => panic!("movie recovery must reset, got {other:?}"),
        }
        let small = Picture {
            size: [1280, 720],
            ..pic
        };
        let pic_before = pair.counters.reset_picture;
        assert_eq!(pair.real_frame(t + ms(120) + STALL + ms(280), small), Step::Keep);
        assert!(pair.counters.reset_picture > pic_before);
    }

    /// A real size/format change still drops history; reason counter is picture-only.
    #[test]
    fn genuine_picture_change_still_resets_with_picture_reason() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120, 160] {
            let _ = pair.real_frame(t + ms(at), pic);
        }
        let before = pair.counters.resets;
        let small = Picture {
            size: [1280, 720],
            ..pic
        };
        assert_eq!(pair.real_frame(t + ms(200), small), Step::Keep);
        assert_eq!(pair.counters.resets, before + 1);
        assert_eq!(pair.counters.reset_picture, before + 1);
        assert_eq!(pair.counters.reset_cut, 0);
        assert_eq!(pair.counters.reset_capture_hole, 0);
        assert!(matches!(
            pair.real_frame(t + ms(240), small),
            Step::Encode {
                reset: true,
                ready: None,
                ..
            }
        ));
    }

    /// Each reason counter increments only from its own arm_reset / cut / hole site.
    #[test]
    fn reset_reason_counters_are_site_specific() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        let _ = pair.real_frame(t, pic); // picture (first)
        pair.arm_reset(ResetReason::Upscale);
        pair.arm_reset(ResetReason::Upscale); // coalesced into one pending reset
        pair.cut();
        pair.note_capture_hole();
        assert_eq!(pair.counters.reset_picture, 1);
        assert_eq!(pair.counters.reset_upscale, 2);
        assert_eq!(pair.counters.reset_cut, 1);
        assert_eq!(pair.counters.reset_capture_hole, 1);
        assert_eq!(pair.counters.reset_slow, 0);
        assert_eq!(pair.counters.reset_failed, 0);
        // First picture armed resets; further arms coalesced so resets stays 1.
        assert_eq!(pair.counters.resets, 1);
        assert_eq!(
            pair.counters.reset_reasons_tag().as_deref(),
            Some("picture:1,capture_hole:1,cut:1,upscale:2")
        );
    }
}

/// Decision-table tests (homed here so mere-slow expectations stay with the pair logic).
#[cfg(test)]
mod decision_tests {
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
        for at in [0, 100, 160, 300, 400] {
            pace.note(t + ms(at));
        }
        assert_eq!(pace.half_interval(), Some(ms(50)));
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

    #[test]
    fn warm_without_a_pace_is_not_ready() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        feed(&mut pair, t, &[0, 40, 80, 120]);
        pair.pace.clear();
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

    /// Mere slow hitch bypasses without discarding history; stall still resets.
    #[test]
    fn slow_frame_over_42ms_bypasses_and_rearms_after_two_good_frames() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
        let t = Instant::now();
        let warm = feed(&mut pair, t, &[0, 33, 66, 108]);
        assert!(matches!(warm[3], Step::Encode { ready: Some(_), .. }));
        let resets_before = pair.counters.resets;

        assert_eq!(pair.real_frame(t + ms(151), PICTURE), Step::Bypass);
        assert_eq!(pair.real_frame(t + ms(187), PICTURE), Step::Bypass);
        assert_eq!(
            pair.real_frame(t + ms(223), PICTURE),
            Step::Encode {
                reset: false,
                delta: ms(36),
                ready: None
            }
        );
        assert_eq!(
            pair.real_frame(t + ms(259), PICTURE),
            Step::Encode {
                reset: false,
                delta: ms(36),
                ready: None
            }
        );
        assert_eq!(
            pair.real_frame(t + ms(295), PICTURE),
            Step::Encode {
                reset: false,
                delta: ms(36),
                ready: Some(ms(18))
            }
        );
        assert_eq!(pair.counters.skipped_slow, 2);
        assert_eq!(pair.counters.reset_slow, 0);
        assert_eq!(pair.counters.resets, resets_before);

        let mut tuned = PresentPair::with_slow_frame(Mode::On, Duration::from_millis(80));
        let tuned_warm = feed(&mut tuned, t, &[0, 55, 110, 190]);
        assert!(matches!(tuned_warm[3], Step::Encode { ready: Some(_), .. }));
        assert_eq!(tuned.real_frame(t + ms(271), PICTURE), Step::Bypass);
    }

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
        assert_eq!(pair.counters.reset_slow, 0);
    }

    #[test]
    fn a_long_stall_resets_and_is_not_halved() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        feed(&mut pair, t, &[0, 40, 80, 120]);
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
        assert_eq!(pair.counters.reset_slow, 1);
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
}
