//! Hint labels for the stand-in pad; no Scaleform rewrite in this tree.

/// A gamepad control that on-screen prompts can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadControl {
    Menu,
    View,
    A,
    B,
    X,
    Y,
    Up,
    Down,
    Left,
    Right,
    LeftShoulder,
    RightShoulder,
    LeftStick,
    RightStick,
    LeftTrigger,
    RightTrigger,
    LeftStickUp,
    LeftStickDown,
    LeftStickLeft,
    LeftStickRight,
    RightStickUp,
    RightStickDown,
    RightStickLeft,
    RightStickRight,
}

impl PadControl {
    /// Every control a hint table must name.
    pub const ALL: &'static [Self] = &[
        Self::Menu,
        Self::View,
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::Up,
        Self::Down,
        Self::Left,
        Self::Right,
        Self::LeftShoulder,
        Self::RightShoulder,
        Self::LeftStick,
        Self::RightStick,
        Self::LeftTrigger,
        Self::RightTrigger,
        Self::LeftStickUp,
        Self::LeftStickDown,
        Self::LeftStickLeft,
        Self::LeftStickRight,
        Self::RightStickUp,
        Self::RightStickDown,
        Self::RightStickLeft,
        Self::RightStickRight,
    ];
}

/// Mouse buttons as Windows virtual keys, for prompt labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
}

impl MouseButton {
    /// `0x01` LMB, `0x02` RMB, `0x04` MMB, `0x05` M4, `0x06` M5.
    pub const fn from_virtual_key(virtual_key: u8) -> Option<Self> {
        match virtual_key {
            0x01 => Some(Self::Left),
            0x02 => Some(Self::Right),
            0x04 => Some(Self::Middle),
            0x05 => Some(Self::Back),
            0x06 => Some(Self::Forward),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "LMB",
            Self::Right => "RMB",
            Self::Middle => "MMB",
            Self::Back => "M4",
            Self::Forward => "M5",
        }
    }
}

/// PC keymap: first key is the preferred hint (mouse ahead of keyboard backups).
const PC_PROMPT_KEYS: &[(PadControl, &[u8])] = &[
    (PadControl::Menu, &[0x1B, b'P']),
    (PadControl::View, &[b'V']),
    (PadControl::A, &[0xA0, 0x0D]),
    (PadControl::B, &[0xA2, b'R', 0x08]),
    (PadControl::X, &[0x20, b'X']),
    (PadControl::Y, &[b'F', b'Y']),
    (PadControl::Up, &[0x26]),
    (PadControl::Down, &[0x28]),
    (PadControl::Left, &[0x25]),
    (PadControl::Right, &[0x27]),
    (PadControl::LeftShoulder, &[0x09]),
    (PadControl::RightShoulder, &[b'Q', b'E']),
    (PadControl::LeftStick, &[b'G', 0xA4]),
    (PadControl::RightStick, &[0x04, b'H']),
    (PadControl::LeftTrigger, &[0x02, b'Z']),
    (PadControl::RightTrigger, &[0x01, b'C']),
    (PadControl::LeftStickUp, &[b'W']),
    (PadControl::LeftStickDown, &[b'S']),
    (PadControl::LeftStickLeft, &[b'A']),
    (PadControl::LeftStickRight, &[b'D']),
    (PadControl::RightStickUp, &[b'I']),
    (PadControl::RightStickDown, &[b'K']),
    (PadControl::RightStickLeft, &[b'J']),
    (PadControl::RightStickRight, &[b'L']),
];

/// Classic stand-in pad; classic mouse maps LMB→LT and RMB→RT.
const CLASSIC_PROMPT_KEYS: &[(PadControl, &[u8])] = &[
    (PadControl::Menu, &[0x09]),
    (PadControl::View, &[b'V']),
    (PadControl::A, &[0x0D, 0x20]),
    (PadControl::B, &[0x1B, 0x08]),
    (PadControl::X, &[b'X']),
    (PadControl::Y, &[b'Y']),
    (PadControl::Up, &[0x26]),
    (PadControl::Down, &[0x28]),
    (PadControl::Left, &[0x25]),
    (PadControl::Right, &[0x27]),
    (PadControl::LeftShoulder, &[b'Q']),
    (PadControl::RightShoulder, &[b'E']),
    (PadControl::LeftStick, &[b'F']),
    (PadControl::RightStick, &[b'H']),
    (PadControl::LeftTrigger, &[0x01, b'Z']),
    (PadControl::RightTrigger, &[0x02, b'C']),
    (PadControl::LeftStickUp, &[b'W']),
    (PadControl::LeftStickDown, &[b'S']),
    (PadControl::LeftStickLeft, &[b'A']),
    (PadControl::LeftStickRight, &[b'D']),
    (PadControl::RightStickUp, &[b'I']),
    (PadControl::RightStickDown, &[b'K']),
    (PadControl::RightStickLeft, &[b'J']),
    (PadControl::RightStickRight, &[b'L']),
];

/// Keys the prompts name for each control under the active keymap.
pub fn bound_prompt_keys(pc: bool) -> &'static [(PadControl, &'static [u8])] {
    if pc {
        PC_PROMPT_KEYS
    } else {
        CLASSIC_PROMPT_KEYS
    }
}

/// Virtual-key label for a hint; `None` when the key has no short name.
pub fn key_label(virtual_key: u8) -> Option<&'static str> {
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const DIGITS: &str = "0123456789";
    if let Some(button) = MouseButton::from_virtual_key(virtual_key) {
        return Some(button.label());
    }
    Some(match virtual_key {
        0x08 => "Bksp",
        0x09 => "Tab",
        0x0D => "Enter",
        0x10 | 0xA0 | 0xA1 => "Shift",
        0x11 | 0xA2 | 0xA3 => "Ctrl",
        0x12 | 0xA4 | 0xA5 => "Alt",
        0x1B => "Esc",
        0x20 => "Space",
        0x25 => "Left",
        0x26 => "Up",
        0x27 => "Right",
        0x28 => "Down",
        b'0'..=b'9' => {
            let at = usize::from(virtual_key - b'0');
            return DIGITS.get(at..=at);
        }
        b'A'..=b'Z' => {
            let at = usize::from(virtual_key - b'A');
            return LETTERS.get(at..=at);
        }
        _ => return None,
    })
}

/// Labels for `control` under the keymap, first binding first.
pub fn prompt_labels(control: PadControl, pc: bool) -> Option<Vec<&'static str>> {
    let keys = bound_prompt_keys(pc)
        .iter()
        .find(|(c, _)| *c == control)
        .map(|(_, keys)| *keys)?;
    keys.iter().copied().map(key_label).collect()
}

/// One-line PC hint matching the launcher echo (no Scaleform rewrite available).
pub fn pc_control_hint_line() -> &'static str {
    "WASD=Move | Mouse=Look | LMB=RT(Shoot/Gas) | RMB=LT(Aim/Brake) | Shift/Enter=A(Sprint/OK) | Space=X(Jump) | F=Y(Vehicle) | Ctrl/R/Bksp=B(Crouch/Reload/Back) | Tab=LB(Wheel) | Q/E=RB(Cover) | G/Alt=L3 | MMB/H=R3 | Esc/P=Pause"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pad_control_has_pc_and_classic_prompt_keys() {
        for &control in PadControl::ALL {
            assert!(
                PC_PROMPT_KEYS.iter().any(|(c, keys)| *c == control && !keys.is_empty()),
                "pc missing {control:?}"
            );
            assert!(
                CLASSIC_PROMPT_KEYS
                    .iter()
                    .any(|(c, keys)| *c == control && !keys.is_empty()),
                "classic missing {control:?}"
            );
        }
        assert_eq!(PC_PROMPT_KEYS.len(), PadControl::ALL.len());
        assert_eq!(CLASSIC_PROMPT_KEYS.len(), PadControl::ALL.len());
    }

    #[test]
    fn pc_prompt_keys_name_each_button() {
        let expect: &[(PadControl, &[&str])] = &[
            (PadControl::Menu, &["Esc", "P"]),
            (PadControl::View, &["V"]),
            (PadControl::A, &["Shift", "Enter"]),
            (PadControl::B, &["Ctrl", "R", "Bksp"]),
            (PadControl::X, &["Space", "X"]),
            (PadControl::Y, &["F", "Y"]),
            (PadControl::Up, &["Up"]),
            (PadControl::Down, &["Down"]),
            (PadControl::Left, &["Left"]),
            (PadControl::Right, &["Right"]),
            (PadControl::LeftShoulder, &["Tab"]),
            (PadControl::RightShoulder, &["Q", "E"]),
            (PadControl::LeftStick, &["G", "Alt"]),
            (PadControl::RightStick, &["MMB", "H"]),
            (PadControl::LeftTrigger, &["RMB", "Z"]),
            (PadControl::RightTrigger, &["LMB", "C"]),
            (PadControl::LeftStickUp, &["W"]),
            (PadControl::LeftStickDown, &["S"]),
            (PadControl::LeftStickLeft, &["A"]),
            (PadControl::LeftStickRight, &["D"]),
            (PadControl::RightStickUp, &["I"]),
            (PadControl::RightStickDown, &["K"]),
            (PadControl::RightStickLeft, &["J"]),
            (PadControl::RightStickRight, &["L"]),
        ];
        assert_eq!(expect.len(), PadControl::ALL.len());
        for &(control, labels) in expect {
            assert_eq!(prompt_labels(control, true).as_deref(), Some(labels), "{control:?}");
        }
    }

    #[test]
    fn classic_prompt_keys_name_each_button() {
        let expect: &[(PadControl, &[&str])] = &[
            (PadControl::Menu, &["Tab"]),
            (PadControl::View, &["V"]),
            (PadControl::A, &["Enter", "Space"]),
            (PadControl::B, &["Esc", "Bksp"]),
            (PadControl::X, &["X"]),
            (PadControl::Y, &["Y"]),
            (PadControl::Up, &["Up"]),
            (PadControl::Down, &["Down"]),
            (PadControl::Left, &["Left"]),
            (PadControl::Right, &["Right"]),
            (PadControl::LeftShoulder, &["Q"]),
            (PadControl::RightShoulder, &["E"]),
            (PadControl::LeftStick, &["F"]),
            (PadControl::RightStick, &["H"]),
            (PadControl::LeftTrigger, &["LMB", "Z"]),
            (PadControl::RightTrigger, &["RMB", "C"]),
            (PadControl::LeftStickUp, &["W"]),
            (PadControl::LeftStickDown, &["S"]),
            (PadControl::LeftStickLeft, &["A"]),
            (PadControl::LeftStickRight, &["D"]),
            (PadControl::RightStickUp, &["I"]),
            (PadControl::RightStickDown, &["K"]),
            (PadControl::RightStickLeft, &["J"]),
            (PadControl::RightStickRight, &["L"]),
        ];
        assert_eq!(expect.len(), PadControl::ALL.len());
        for &(control, labels) in expect {
            assert_eq!(prompt_labels(control, false).as_deref(), Some(labels), "{control:?}");
        }
    }

    #[test]
    fn mouse_buttons_map_from_virtual_keys() {
        assert_eq!(MouseButton::from_virtual_key(0x01), Some(MouseButton::Left));
        assert_eq!(MouseButton::from_virtual_key(0x02), Some(MouseButton::Right));
        assert_eq!(MouseButton::from_virtual_key(0x04), Some(MouseButton::Middle));
        assert_eq!(MouseButton::from_virtual_key(0x05), Some(MouseButton::Back));
        assert_eq!(MouseButton::from_virtual_key(0x06), Some(MouseButton::Forward));
        assert_eq!(MouseButton::from_virtual_key(0x03), None);
        assert_eq!(MouseButton::from_virtual_key(b'W'), None);
        assert_eq!(key_label(0x01), Some("LMB"));
        assert_eq!(key_label(0x02), Some("RMB"));
        assert_eq!(key_label(0x04), Some("MMB"));
    }

    #[test]
    fn pc_hint_line_matches_face_and_trigger_bindings() {
        let line = pc_control_hint_line();
        for fragment in [
            "WASD=Move",
            "Mouse=Look",
            "LMB=RT",
            "RMB=LT",
            "Shift/Enter=A",
            "Space=X",
            "F=Y",
            "Ctrl/R/Bksp=B",
            "Tab=LB",
            "Q/E=RB",
            "G/Alt=L3",
            "MMB/H=R3",
            "Esc/P=Pause",
        ] {
            assert!(line.contains(fragment), "missing {fragment} in {line}");
        }
        assert_eq!(prompt_labels(PadControl::RightTrigger, true).unwrap()[0], "LMB");
        assert_eq!(prompt_labels(PadControl::LeftTrigger, true).unwrap()[0], "RMB");
        assert_eq!(prompt_labels(PadControl::A, true).unwrap()[0], "Shift");
        assert_eq!(prompt_labels(PadControl::X, true).unwrap()[0], "Space");
    }

    #[test]
    fn swapping_a_pc_binding_fails_the_table() {
        // Guard: RT must stay LMB-first; a swap to RMB would break shoot hints.
        let rt = PC_PROMPT_KEYS
            .iter()
            .find(|(c, _)| *c == PadControl::RightTrigger)
            .unwrap()
            .1;
        assert_eq!(rt[0], 0x01);
        assert_ne!(rt[0], 0x02);
        let a = PC_PROMPT_KEYS
            .iter()
            .find(|(c, _)| *c == PadControl::A)
            .unwrap()
            .1;
        assert_eq!(a[0], 0xA0);
        assert_ne!(a[0], 0x20);
    }
}
