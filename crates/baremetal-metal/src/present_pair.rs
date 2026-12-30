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
/// the midpoint. With `BAREMETAL_INTERP_RESET_FIX=1`, mere hitches keep MetalFX history and only
/// gaps over [`STALL`] reset; unset keeps today's always-reset path. Re-arms after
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
    /// frames to re-arm: do not emit an interpolated frame. History reset depends on
    /// `BAREMETAL_INTERP_RESET_FIX` (see [`SLOW_FRAME`]).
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
    /// Slow-path history drop: mere hitch (fix off) or gap over [`STALL`] (always).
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
    /// `BAREMETAL_INTERP_RESET_FIX`: keep history across mere slow hitches (stalls still reset).
    keep_history_on_mere_slow: bool,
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
            keep_history_on_mere_slow: baremetal_core::switches::INTERP_RESET_FIX.on(),
            counters: Counters::default(),
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Whether mere slow hitches keep MetalFX history (`BAREMETAL_INTERP_RESET_FIX`).
    pub fn keeps_history_on_mere_slow(&self) -> bool {
        self.keep_history_on_mere_slow
    }

    /// Tests pin the fix without mutating process environment.
    #[cfg(test)]
    pub fn set_interp_reset_fix_for_test(&mut self, on: bool) {
        self.keep_history_on_mere_slow = on;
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
            // Stall (pause/load) always drops history; a mere hitch only does when the fix is off.
            if gap > STALL {
                self.counters.stalls += 1;
                self.arm_reset(ResetReason::Slow);
            } else if !self.keep_history_on_mere_slow {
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
                if !self.keep_history_on_mere_slow {
                    self.arm_reset(ResetReason::Slow);
                }
                self.counters.skipped_slow += 1;
                return Step::Bypass;
            }
            self.slow_bypass = false;
            self.good_since_slow = 0;
            // Fix on: hold midpoints for warm-up without discarding MetalFX history.
            if self.keep_history_on_mere_slow && !self.reset_next {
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

    /// Fix on: mere hitch (>SLOW_FRAME, <=STALL) bypasses without bumping `resets` / `reset_slow`.
    #[test]
    fn interp_reset_mere_slow_hitch_keeps_history_when_fix_on() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
        pair.set_interp_reset_fix_for_test(true);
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
            other => panic!("mere slow rearm with fix on must keep history, got {other:?}"),
        }
        assert_eq!(pair.counters.skipped_slow, 2);
        assert_eq!(pair.counters.reset_slow, 0);
        assert_eq!(pair.counters.resets, resets_before);
        assert_eq!(pair.counters.stalls, 0);
        assert_eq!(pair.counters.cuts, 0);
    }

    /// Fix on: a genuine cut still arms a history reset (fail closed).
    #[test]
    fn interp_reset_genuine_cut_still_resets_when_fix_on() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
        pair.set_interp_reset_fix_for_test(true);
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
        let before = pair.counters.resets;
        pair.cut();
        assert_eq!(pair.counters.cuts, 1);
        assert_eq!(pair.counters.resets, before + 1);
        match pair.real_frame(t + ms(141), pic) {
            Step::Encode {
                reset: true,
                ready: None,
                ..
            } => {}
            other => panic!("cut with fix on must still reset, got {other:?}"),
        }
        assert_eq!(pair.counters.reset_cut, 1);
        // Stall (>STALL) also still resets under the fix.
        let after_cut = pair.counters.resets;
        assert_eq!(
            pair.real_frame(t + ms(141) + STALL + ms(1), pic),
            Step::Bypass
        );
        assert_eq!(pair.counters.stalls, 1);
        assert_eq!(pair.counters.reset_slow, 1);
        assert_eq!(pair.counters.resets, after_cut + 1);
    }

    /// Fix unset: mere hitch still arms reset (today's path, bit-for-bit).
    #[test]
    fn interp_reset_mere_slow_still_resets_when_fix_unset() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, SLOW_FRAME);
        pair.set_interp_reset_fix_for_test(false);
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
                reset: true,
                ready: None,
                ..
            } => {}
            other => panic!("mere slow rearm with fix off must reset, got {other:?}"),
        }
        assert_eq!(pair.counters.skipped_slow, 2);
        assert!(pair.counters.reset_slow >= 1);
        assert_eq!(pair.counters.resets, resets_before + 1);
        assert_eq!(pair.counters.cuts, 0);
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

#[cfg(test)]
#[path = "present_pair_tests.rs"]
mod tests;
