//! Map relative window mouse input to the stand-in gamepad (#611).

use super::{LEFT_SHOULDER, MOUSE_LEFT, MOUSE_MIDDLE, MOUSE_RIGHT, PadState, RIGHT_SHOULDER, RIGHT_STICK};

#[derive(Default)]
pub(super) struct MouseLook {
    dx: f64,
    dy: f64,
    pressed: u32,
    wheel: u32,
    last_wheel: u32,
}

impl MouseLook {
    pub(super) const fn new() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            pressed: 0,
            wheel: 0,
            last_wheel: 0,
        }
    }

    pub(super) fn motion(&mut self, dx: f64, dy: f64) {
        if dx.is_finite() && dy.is_finite() {
            self.dx += dx;
            self.dy += dy;
        }
    }

    pub(super) fn press(&mut self, buttons: u32) {
        self.pressed |= buttons & (MOUSE_LEFT | MOUSE_RIGHT | MOUSE_MIDDLE);
    }

    pub(super) fn scroll(&mut self, dy: f64) {
        if dy > 0.0 {
            self.wheel |= LEFT_SHOULDER;
        } else if dy < 0.0 {
            self.wheel |= RIGHT_SHOULDER;
        }
    }

    /// Take one title sample. Keep a brief click even if it went up before the poll.
    pub(super) fn sample(&mut self, held: u32, sensitivity: f64) -> PadState {
        self.sample_with(held, sensitivity, super::pc_keymap_on())
    }

    pub(super) fn sample_with(&mut self, held: u32, sensitivity: f64, pc_keymap: bool) -> PadState {
        let dx = std::mem::take(&mut self.dx);
        let dy = std::mem::take(&mut self.dy);
        let buttons = held | std::mem::take(&mut self.pressed);
        // A repeat of the same shoulder needs a released reading between presses.
        let wheel = self.wheel & !self.last_wheel;
        self.wheel &= !wheel;
        self.last_wheel = wheel;
        let (left_trigger, right_trigger, extra_buttons) = if pc_keymap {
            (
                f32::from(u8::from(buttons & MOUSE_RIGHT != 0)),
                f32::from(u8::from(buttons & MOUSE_LEFT != 0)),
                if buttons & MOUSE_MIDDLE != 0 { RIGHT_STICK } else { 0 },
            )
        } else {
            (
                f32::from(u8::from(buttons & MOUSE_LEFT != 0)),
                f32::from(u8::from(buttons & MOUSE_RIGHT != 0)),
                0,
            )
        };
        PadState {
            buttons: wheel | extra_buttons,
            left_trigger,
            right_trigger,
            right_x: (dx * sensitivity).clamp(-1.0, 1.0) as f32,
            right_y: (-dy * sensitivity).clamp(-1.0, 1.0) as f32,
            ..PadState::default()
        }
    }

    /// Discard queued edges and motion when capture ends or a physical pad takes over.
    pub(super) fn clear(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_fractional_motion_and_centres_on_the_next_poll() {
        let mut mouse = MouseLook::new();
        mouse.motion(2.5, -4.25);
        mouse.motion(-0.5, 1.25);
        let pad = mouse.sample(0, 0.125);
        assert_eq!((pad.right_x, pad.right_y), (0.25, 0.375));
        assert_eq!(mouse.sample(0, 0.125), PadState::default());
    }

    #[test]
    fn clamps_after_accumulation_and_keeps_appkit_y_direction() {
        let mut mouse = MouseLook::new();
        mouse.motion(12.0, 3.0);
        mouse.motion(-9.0, 10.0);
        let pad = mouse.sample(0, 0.25);
        assert_eq!((pad.right_x, pad.right_y), (0.75, -1.0));
        mouse.motion(-10.0, -10.0);
        let pad = mouse.sample(0, 0.25);
        assert_eq!((pad.right_x, pad.right_y), (-1.0, 1.0));
    }

    #[test]
    fn latches_a_click_and_releases_between_scroll_pulses() {
        let mut mouse = MouseLook::new();
        mouse.press(MOUSE_LEFT);
        mouse.scroll(1.0);
        let pad = mouse.sample(MOUSE_RIGHT, 0.025);
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 1.0));
        assert_eq!(pad.buttons, LEFT_SHOULDER);

        mouse.scroll(1.0);
        let pad = mouse.sample(MOUSE_RIGHT, 0.025);
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 0.0));
        assert_eq!(pad.buttons, 0);
        assert_eq!(mouse.sample(0, 0.025).buttons, LEFT_SHOULDER);
        mouse.scroll(-1.0);
        assert_eq!(mouse.sample(0, 0.025).buttons, RIGHT_SHOULDER);
    }

    #[test]
    fn pc_keymap_maps_left_click_to_rt_right_click_to_lt_and_middle_to_r3() {
        let mut mouse = MouseLook::new();
        let pad_left = mouse.sample_with(MOUSE_LEFT, 0.025, true);
        assert_eq!((pad_left.left_trigger, pad_left.right_trigger, pad_left.buttons), (0.0, 1.0, 0));

        let pad_right = mouse.sample_with(MOUSE_RIGHT, 0.025, true);
        assert_eq!((pad_right.left_trigger, pad_right.right_trigger, pad_right.buttons), (1.0, 0.0, 0));

        mouse.press(MOUSE_MIDDLE);
        let pad_mid = mouse.sample_with(0, 0.025, true);
        assert_eq!(pad_mid.buttons, RIGHT_STICK);

        // Classic layout remains unchanged (Left -> LT, Right -> RT, Middle -> 0).
        let classic = mouse.sample_with(MOUSE_LEFT | MOUSE_MIDDLE, 0.025, false);
        assert_eq!((classic.left_trigger, classic.right_trigger, classic.buttons), (1.0, 0.0, 0));
    }
}
