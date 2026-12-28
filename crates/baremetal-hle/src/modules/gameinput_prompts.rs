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

/// WinMac PC defaults (`prompt_keys` over `controls-defaults.txt`, mouse on).
const PC_PROMPT_KEYS: &[(PadControl, &[u8])] = &[
    (PadControl::Menu, &[0x1B, b'P']),
    (PadControl::View, &[b'M']),
    (PadControl::A, &[0x20, 0x0D]),
    (PadControl::B, &[0x08, 0xA2]),
    (PadControl::X, &[b'B']),
    (PadControl::Y, &[b'F']),
    (PadControl::Up, &[0x26]),
    (PadControl::Down, &[0x28]),
    (PadControl::Left, &[0x25]),
    (PadControl::Right, &[0x27, b'E']),
    (PadControl::LeftShoulder, &[0x09]),
    (PadControl::RightShoulder, &[b'Q', 0x06]),
    (PadControl::LeftStick, &[0xA0, b'X', 0x14]),
    (PadControl::RightStick, &[b'C', 0x04, b'X', 0x14]),
    (PadControl::LeftTrigger, &[0x02]),
    (PadControl::RightTrigger, &[0x01]),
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

/// Virtual-key label for a hint; glyphs match WinMac `prompts::key_label`.
pub fn key_label(virtual_key: u8) -> Option<&'static str> {
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const DIGITS: &str = "0123456789";
    if let Some(button) = MouseButton::from_virtual_key(virtual_key) {
        return Some(button.label());
    }
    Some(match virtual_key {
        0x08 => "\u{232B}",
        0x09 => "Tab",
        0x0D => "\u{21B5}",
        0x10 | 0xA0 | 0xA1 => "Shift",
        0x11 | 0xA2 | 0xA3 => "Ctrl",
        0x12 | 0xA4 | 0xA5 => "Alt",
        0x14 => "Caps",
        0x1B => "Esc",
        0x20 => "\u{2423}",
        0x25 => "\u{2190}",
        0x26 => "\u{2191}",
        0x27 => "\u{2192}",
        0x28 => "\u{2193}",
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

/// One-line PC hint matching the WinMac defaults (no Scaleform rewrite available).
pub fn pc_control_hint_line() -> &'static str {
    "WASD=Move | Mouse=Look | LMB=RT(Shoot/Gas) | RMB=LT(Aim/Brake) | Space/Enter=A(Sprint/OK) | B=X(Jump) | F=Y(Vehicle) | Bksp/Ctrl=B(Cancel/Reload) | Tab=LB(Wheel) | Q/M5=RB(Cover) | Shift=L3(Crouch) | C/MMB=R3(LookBehind) | X/Caps=Focus | E=D-PadRight(Interact) | Esc/P=Pause | M=View"
}

/// Whether the PC layout actually activates `control` when `vk` is held.
fn pc_layout_binds(control: PadControl, vk: u8) -> bool {
    use super::{
        A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PC_FALLBACK_BUTTONS, RIGHT,
        RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
    };
    let bit = match control {
        PadControl::Menu => Some(MENU),
        PadControl::View => Some(VIEW),
        PadControl::A => Some(A),
        PadControl::B => Some(B),
        PadControl::X => Some(X),
        PadControl::Y => Some(Y),
        PadControl::Up => Some(UP),
        PadControl::Down => Some(DOWN),
        PadControl::Left => Some(LEFT),
        PadControl::Right => Some(RIGHT),
        PadControl::LeftShoulder => Some(LEFT_SHOULDER),
        PadControl::RightShoulder => Some(RIGHT_SHOULDER),
        PadControl::LeftStick => Some(LEFT_STICK),
        PadControl::RightStick => Some(RIGHT_STICK),
        PadControl::LeftTrigger | PadControl::RightTrigger => None,
        PadControl::LeftStickUp
        | PadControl::LeftStickDown
        | PadControl::LeftStickLeft
        | PadControl::LeftStickRight
        | PadControl::RightStickUp
        | PadControl::RightStickDown
        | PadControl::RightStickLeft
        | PadControl::RightStickRight => None,
    };
    if let Some(bit) = bit {
        return PC_FALLBACK_BUTTONS
            .iter()
            .any(|&(bound, bits)| bound == vk && bits & bit != 0);
    }
    match control {
        PadControl::LeftTrigger => vk == 0x02,
        PadControl::RightTrigger => vk == 0x01,
        PadControl::LeftStickUp => vk == b'W',
        PadControl::LeftStickDown => vk == b'S',
        PadControl::LeftStickLeft => vk == b'A',
        PadControl::LeftStickRight => vk == b'D',
        PadControl::RightStickUp => vk == b'I',
        PadControl::RightStickDown => vk == b'K',
        PadControl::RightStickLeft => vk == b'J',
        PadControl::RightStickRight => vk == b'L',
        _ => false,
    }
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
    fn pc_prompt_keys_match_winmac_defaults() {
        let expect: &[(PadControl, &[&str])] = &[
            (PadControl::Menu, &["Esc", "P"]),
            (PadControl::View, &["M"]),
            (PadControl::A, &["\u{2423}", "\u{21B5}"]),
            (PadControl::B, &["\u{232B}", "Ctrl"]),
            (PadControl::X, &["B"]),
            (PadControl::Y, &["F"]),
            (PadControl::Up, &["\u{2191}"]),
            (PadControl::Down, &["\u{2193}"]),
            (PadControl::Left, &["\u{2190}"]),
            (PadControl::Right, &["\u{2192}", "E"]),
            (PadControl::LeftShoulder, &["Tab"]),
            (PadControl::RightShoulder, &["Q", "M5"]),
            (PadControl::LeftStick, &["Shift", "X", "Caps"]),
            (PadControl::RightStick, &["C", "MMB", "X", "Caps"]),
            (PadControl::LeftTrigger, &["RMB"]),
            (PadControl::RightTrigger, &["LMB"]),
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
            (PadControl::A, &["\u{21B5}", "\u{2423}"]),
            (PadControl::B, &["Esc", "\u{232B}"]),
            (PadControl::X, &["X"]),
            (PadControl::Y, &["Y"]),
            (PadControl::Up, &["\u{2191}"]),
            (PadControl::Down, &["\u{2193}"]),
            (PadControl::Left, &["\u{2190}"]),
            (PadControl::Right, &["\u{2192}"]),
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
        assert_eq!(key_label(0x0D), Some("\u{21B5}"));
        assert_eq!(key_label(0x08), Some("\u{232B}"));
        assert_eq!(key_label(0x20), Some("\u{2423}"));
    }

    #[test]
    fn pc_hint_line_matches_face_and_trigger_bindings() {
        let line = pc_control_hint_line();
        for fragment in [
            "WASD=Move",
            "Mouse=Look",
            "LMB=RT",
            "RMB=LT",
            "Space/Enter=A",
            "B=X",
            "F=Y",
            "Bksp/Ctrl=B",
            "Tab=LB",
            "Q/M5=RB",
            "Shift=L3",
            "C/MMB=R3",
            "Esc/P=Pause",
            "M=View",
        ] {
            assert!(line.contains(fragment), "missing {fragment} in {line}");
        }
        assert_eq!(prompt_labels(PadControl::RightTrigger, true).unwrap()[0], "LMB");
        assert_eq!(prompt_labels(PadControl::LeftTrigger, true).unwrap()[0], "RMB");
        assert_eq!(prompt_labels(PadControl::A, true).unwrap()[0], "\u{2423}");
        assert_eq!(prompt_labels(PadControl::X, true).unwrap()[0], "B");
    }

    /// Regression: every prompt-named key must be the binding in force for that action.
    #[test]
    fn prompt_named_keys_match_the_pc_layout_in_force() {
        for &control in PadControl::ALL {
            let keys = bound_prompt_keys(true)
                .iter()
                .find(|(c, _)| *c == control)
                .map(|(_, keys)| *keys)
                .expect("pc prompt row");
            for &vk in keys {
                assert!(
                    pc_layout_binds(control, vk),
                    "{control:?} prompt names vk={vk:#04x} ({:?}) but the PC layout does not bind it",
                    key_label(vk)
                );
            }
        }
        // Naming an unbound key for an action must fail this guard.
        assert!(!pc_layout_binds(PadControl::A, 0xA0), "Shift is crouch, not sprint");
        assert!(!pc_layout_binds(PadControl::X, 0x20), "Space is sprint, not jump");
        assert!(!pc_layout_binds(PadControl::View, b'V'), "View is M, not V");
        assert!(!pc_layout_binds(PadControl::RightTrigger, b'C'), "C is look-behind, not RT");
    }

    #[test]
    fn pc_table_matches_winmac_reference_actions() {
        // Reference: controls-defaults.txt + prompt_keys(..., mouse=true) first keys.
        let reference: &[(PadControl, &[u8])] = &[
            (PadControl::Menu, &[0x1B, b'P']),
            (PadControl::View, &[b'M']),
            (PadControl::A, &[0x20, 0x0D]),
            (PadControl::B, &[0x08, 0xA2]),
            (PadControl::X, &[b'B']),
            (PadControl::Y, &[b'F']),
            (PadControl::LeftShoulder, &[0x09]),
            (PadControl::RightShoulder, &[b'Q', 0x06]),
            (PadControl::LeftStick, &[0xA0, b'X', 0x14]),
            (PadControl::RightStick, &[b'C', 0x04, b'X', 0x14]),
            (PadControl::LeftTrigger, &[0x02]),
            (PadControl::RightTrigger, &[0x01]),
            (PadControl::Right, &[0x27, b'E']),
        ];
        for &(control, keys) in reference {
            let got = PC_PROMPT_KEYS
                .iter()
                .find(|(c, _)| *c == control)
                .map(|(_, k)| *k)
                .unwrap();
            assert_eq!(got, keys, "{control:?}");
        }
    }

    #[test]
    fn swapping_a_pc_binding_fails_the_table() {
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
        assert_eq!(a[0], 0x20);
        assert_ne!(a[0], 0xA0);
    }
}
