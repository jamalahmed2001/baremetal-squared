//! Input switches for play at a few frames a second, both off by default.
//! Ported from halfwave50/VIctory-macOS-halfwave50 (GPL-3.0), commits 52e0325
//! (`BAREMETAL_INPUT_LATCH`) and f01d73e (`BAREMETAL_STICK_DEADZONE`).
//!
//! `BAREMETAL_INPUT_LATCH=1`: the title takes a pad's current reading once a
//! frame. In the world that is seconds apart here, and a press and release
//! between two of them left no reading it saw (sprint and jump are tapped).
//! With the latch each button change the title has not seen yet waits for it:
//! a button that was up in the last reading handed out shows down in the next
//! one if it went down at any time since, and one that was down shows up if it
//! was let go at any time since (pressed again as well: down in the reading
//! after). Triggers show their highest value since the last reading; sticks
//! the latest value. Readings handed out within `LATCH_HOLD` of each other
//! agree. With no reading handed out for `LATCH_MAX` the latch lets go.
//!
//! `BAREMETAL_STICK_DEADZONE=<share>` (for example 0.15): host pad sticks within
//! that share of full travel of the centre read as centred, and the rest of
//! the travel is spread over 0 to 1 again (a round dead zone per stick). Host
//! values are raw: a stick at rest reads a few per cent off centre, more on a
//! worn pad, and every wobble of it was a new reading. The title has a dead
//! zone of its own; this one comes before it.

use super::{FALLBACK, PADS, PadState};

/// Devices with a latch: the host pads and the keyboard's stand-in pad.
const LATCHED: usize = FALLBACK + 1;
const _: () = assert!(FALLBACK == PADS);

/// Reads of one device this close together (µs) see the same buttons.
const LATCH_HOLD: u64 = 15_000;
/// With no reading handed out for this long (µs) the latch lets go, so that a
/// title that stops asking for a pad never finds a button stuck down.
const LATCH_MAX: u64 = 2_000_000;

#[derive(Clone, Copy, Debug, Default)]
struct Latch {
    /// Buttons the device's readings show.
    shown: u32,
    /// `shown` when the last reading was handed out: what the title saw.
    seen: u32,
    /// Since that hand-out: buttons down in some host sample, up in some,
    /// and down in a sample after one where they were up.
    down: u32,
    up: u32,
    again: u32,
    /// Pressed again after a release the title is about to see: shown down
    /// in the reading after that one.
    queued: u32,
    /// Trigger peaks since that hand-out, and what readings show.
    peak: [f32; 2],
    triggers: [f32; 2],
    /// While readings are held as handed out: since when (µs).
    holding: Option<u64>,
    /// The last hand-out (µs).
    handed: u64,
}

impl Latch {
    fn hand_out(&mut self, now: u64) {
        if self.holding.is_some() {
            return;
        }
        self.queued &= !self.shown;
        self.seen = self.shown;
        (self.down, self.up, self.again) = (0, 0, 0);
        self.peak = [0.0; 2];
        self.holding = Some(now);
        self.handed = now;
    }

    fn apply(&mut self, pad: PadState, now: u64, hold: u64) -> PadState {
        if self.holding.is_none() && now.saturating_sub(self.handed) >= LATCH_MAX {
            self.hand_out(now);
        }
        let host = pad.buttons;
        self.again |= self.up & host;
        self.down |= host;
        self.up |= !host;
        self.peak[0] = self.peak[0].max(pad.left_trigger);
        self.peak[1] = self.peak[1].max(pad.right_trigger);
        if self
            .holding
            .is_some_and(|at| now.saturating_sub(at) >= hold)
        {
            self.holding = None;
        }
        if self.holding.is_none() {
            let seen = self.seen;
            self.queued |= seen & self.up & self.again;
            self.shown = (seen & !self.up) | (!seen & (self.down | self.queued));
            self.triggers = self.peak;
        }
        PadState {
            buttons: self.shown,
            left_trigger: self.triggers[0],
            right_trigger: self.triggers[1],
            ..pad
        }
    }
}

/// The switches and what they keep; `Default` is all off.
#[derive(Debug, Default)]
pub(super) struct Slow {
    /// `Some(hold)` with the latch on.
    latch: Option<u64>,
    latches: [Latch; LATCHED],
    /// Share of stick travel read as centred; 0 is off.
    dead_zone: f32,
}

/// A round dead zone of `zone` on one stick.
fn dead_zone(x: f32, y: f32, zone: f32) -> (f32, f32) {
    let length = x.hypot(y);
    if length <= zone {
        return (0.0, 0.0);
    }
    let scale = ((length - zone) / (1.0 - zone)).min(1.0) / length;
    (x * scale, y * scale)
}

impl Slow {
    /// The switches from the environment, one log line for each one on.
    pub(super) fn from_env() -> Slow {
        let on = |switch: baremetal_core::switches::Switch| {
            switch.var().is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"))
        };
        let mut slow = Slow::default();
        if on(baremetal_core::switches::INPUT_LATCH) {
            tracing::info!(
                hold_ms = LATCH_HOLD / 1000,
                "input latch: presses and releases between two readings show in the next (BAREMETAL_INPUT_LATCH)"
            );
            slow.latch = Some(LATCH_HOLD);
        }
        let zone = baremetal_core::switches::STICK_DEADZONE.var().ok();
        match zone.as_deref().map(str::trim).filter(|z| !z.is_empty()) {
            None | Some("0") | Some("off") => {}
            Some(z) => match z.parse::<f32>() {
                Ok(share) if (0.0..0.9).contains(&share) => {
                    tracing::info!(share, "stick dead zone (BAREMETAL_STICK_DEADZONE)");
                    slow.dead_zone = share;
                }
                _ => tracing::warn!(
                    value = z,
                    "BAREMETAL_STICK_DEADZONE wants a share from 0 to 0.9"
                ),
            },
        }
        slow
    }

    /// Host pads' sticks through the dead zone.
    pub(super) fn dead_zones(&self, pads: &mut [Option<PadState>; PADS]) {
        for pad in pads.iter_mut().flatten() {
            *pad = self.dead_zone_pad(*pad);
        }
    }

    /// One pad's sticks through the dead zone (the macOS controller before it is merged with
    /// the keyboard's stand-in sticks, so drift at rest does not offset them).
    pub(super) fn dead_zone_pad(&self, mut pad: PadState) -> PadState {
        if self.dead_zone > 0.0 {
            (pad.left_x, pad.left_y) = dead_zone(pad.left_x, pad.left_y, self.dead_zone);
            (pad.right_x, pad.right_y) = dead_zone(pad.right_x, pad.right_y, self.dead_zone);
        }
        pad
    }

    /// Device `index`'s gamepad state as its next reading shows it.
    pub(super) fn latch(
        &mut self,
        index: usize,
        pad: Option<PadState>,
        now: u64,
    ) -> Option<PadState> {
        let (Some(hold), Some(latch)) = (self.latch, self.latches.get_mut(index)) else {
            return pad;
        };
        let Some(pad) = pad else {
            *latch = Latch {
                handed: now,
                ..Latch::default()
            };
            return None;
        };
        Some(latch.apply(pad, now, hold))
    }

    /// A reading of device `index` went to the title at `now`.
    pub(super) fn handed(&mut self, index: usize, now: u64) {
        if self.latch.is_some()
            && let Some(latch) = self.latches.get_mut(index)
        {
            latch.hand_out(now);
        }
    }
}

#[cfg(test)]
pub(super) fn dead_zone_for_tests(zone: f32) -> Slow {
    Slow {
        dead_zone: zone,
        ..Slow::default()
    }
}

#[cfg(test)]
pub(super) fn latch_for_tests(hold: u64) -> Slow {
    Slow {
        latch: Some(hold),
        ..Slow::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u32 = 4;

    fn pad(buttons: u32, left_trigger: f32) -> Option<PadState> {
        Some(PadState {
            buttons,
            left_trigger,
            left_x: 0.25,
            ..Default::default()
        })
    }

    fn buttons(slow: &mut Slow, host: u32, now: u64) -> u32 {
        slow.latch(0, pad(host, 0.0), now).unwrap().buttons
    }

    #[test]
    fn a_second_press_before_the_title_saw_the_release_comes_after_it() {
        let mut slow = latch_for_tests(0);
        assert_eq!(buttons(&mut slow, A, 10), A);
        slow.handed(0, 11);
        // Let go, pressed again, let go, all before the next reading.
        for (host, t) in [(0, 20), (A, 30), (0, 40)] {
            assert_eq!(buttons(&mut slow, host, t), 0);
        }
        slow.handed(0, 41);
        assert_eq!(buttons(&mut slow, 0, 50), A, "the second press");
        slow.handed(0, 51);
        assert_eq!(buttons(&mut slow, 0, 60), 0);
    }

    #[test]
    fn reads_close_together_agree() {
        let mut slow = latch_for_tests(LATCH_HOLD);
        assert_eq!(buttons(&mut slow, A, 10), A);
        slow.handed(0, 1_000);
        assert_eq!(buttons(&mut slow, 0, 9_000), A, "held as handed out");
        slow.handed(0, 9_500);
        assert_eq!(buttons(&mut slow, 0, 17_000), 0, "then the release");
    }

    #[test]
    fn a_latch_nobody_reads_lets_go() {
        let mut slow = latch_for_tests(0);
        assert_eq!(buttons(&mut slow, A, 10), A);
        assert_eq!(buttons(&mut slow, 0, 20), A);
        // Never handed out: shown as the host has it after `LATCH_MAX`.
        assert_eq!(buttons(&mut slow, 0, LATCH_MAX + 1), 0);
    }

    #[test]
    fn sticks_near_the_centre_read_centred() {
        let mut pads = [pad(0, 0.0), None, None, None];
        pads[0].as_mut().unwrap().right_y = -1.0;
        let slow = Slow {
            dead_zone: 0.25,
            ..Slow::default()
        };
        slow.dead_zones(&mut pads);
        let p = pads[0].unwrap();
        // 0.25 from centre is inside; full travel stays full.
        assert_eq!(
            (p.left_x, p.left_y, p.right_x, p.right_y),
            (0.0, 0.0, 0.0, -1.0)
        );
        let (x, y) = dead_zone(0.0, 0.625, 0.25);
        assert!(x == 0.0 && (y - 0.5).abs() < 1e-6);
        let (x, y) = dead_zone(0.8, 0.8, 0.25);
        assert!(
            (x - y).abs() < 1e-6 && (x.hypot(y) - 1.0).abs() < 1e-6,
            "direction kept"
        );
        // Off by default.
        let mut pads = [pad(0, 0.0), None, None, None];
        Slow::default().dead_zones(&mut pads);
        assert_eq!(pads[0].unwrap().left_x, 0.25);
    }

    #[test]
    fn triggers_keep_their_peak_and_sticks_their_latest() {
        let mut slow = latch_for_tests(0);
        slow.latch(1, pad(0, 0.75), 10);
        let shown = slow.latch(1, pad(0, 0.25), 20).unwrap();
        assert_eq!((shown.left_trigger, shown.left_x), (0.75, 0.25));
        slow.handed(1, 25);
        assert_eq!(slow.latch(1, pad(0, 0.25), 30).unwrap().left_trigger, 0.25);
        // A disconnect forgets the latch.
        slow.latch(1, pad(A, 0.0), 40);
        assert_eq!(slow.latch(1, None, 50), None);
        assert_eq!(slow.latch(1, pad(0, 0.0), 60).unwrap().buttons, 0);
    }
}
