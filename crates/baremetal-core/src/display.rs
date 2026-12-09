//! The HDR the window's screen can show (#951). The window sets the screen's EDR headroom when it
//! opens. The system calls answer the title's HDR request from it, and the presenter tags its
//! layer with it. A headless run has no screen and keeps the fixed values of the Wine route.

use std::sync::atomic::{AtomicU32, Ordering};

/// The screen's EDR headroom as f32 bits; 0 while no window has said.
static HEADROOM: AtomicU32 = AtomicU32::new(0);

/// Luminance in nits, in the order of the title's `XDisplayHdrModeInfo`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrLuminance {
    pub min: f32,
    pub peak: f32,
    pub full_frame: f32,
}

/// The fixed values the native host reported before #951: right for a Liquid Retina XDR
/// panel. Used when no window has given a screen (headless runs).
pub const NO_SCREEN: HdrLuminance = HdrLuminance {
    min: 0.0,
    peak: 1600.0,
    full_frame: 1000.0,
};

/// Called by the window with its screen's `maximumPotentialExtendedDynamicRangeColorComponentValue`.
pub fn set_edr_headroom(headroom: f64) {
    let h = headroom as f32;
    HEADROOM.store(
        if h.is_finite() && h > 0.0 {
            h.to_bits()
        } else {
            0
        },
        Ordering::Relaxed,
    );
}

/// The headroom a window set, or None without one.
pub fn edr_headroom() -> Option<f32> {
    match HEADROOM.load(Ordering::Relaxed) {
        0 => None,
        bits => Some(f32::from_bits(bits)),
    }
}

/// What the title is told for a screen's headroom: None when the screen shows no HDR (headroom
/// 1.0 or less, an SDR display), [`NO_SCREEN`] without a screen.
///
/// Guess (#951): macOS gives a headroom, not nits. Peak is the headroom times 100 nits (an XDR
/// panel reports 16 and peaks at 1600), at most 10,000 (PQ's ceiling); full-frame is the peak up
/// to 1000 nits (an XDR panel's sustained level).
pub fn hdr_luminance(headroom: Option<f32>) -> Option<HdrLuminance> {
    let Some(h) = headroom else {
        return Some(NO_SCREEN);
    };
    if h <= 1.0 {
        return None;
    }
    let peak = (h * 100.0).min(10_000.0);
    Some(HdrLuminance {
        min: 0.0,
        peak,
        full_frame: peak.min(1000.0),
    })
}

/// The luminance for the screen the window set (see [`hdr_luminance`]).
pub fn screen_hdr() -> Option<HdrLuminance> {
    hdr_luminance(edr_headroom())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_sdr_screen_shows_no_hdr_and_no_screen_keeps_the_fixed_values() {
        assert_eq!(hdr_luminance(Some(1.0)), None);
        assert_eq!(hdr_luminance(Some(0.5)), None);
        assert_eq!(hdr_luminance(None), Some(NO_SCREEN));
    }

    #[test]
    fn an_xdr_panel_keeps_1600_and_1000_and_smaller_headroom_scales_down() {
        assert_eq!(hdr_luminance(Some(16.0)), Some(NO_SCREEN));
        let hdr400 = hdr_luminance(Some(4.0)).unwrap();
        assert_eq!((hdr400.peak, hdr400.full_frame), (400.0, 400.0));
        assert_eq!(hdr_luminance(Some(500.0)).unwrap().peak, 10_000.0);
    }

    #[test]
    fn a_junk_headroom_counts_as_no_screen() {
        set_edr_headroom(f64::NAN);
        assert_eq!(edr_headroom(), None);
        set_edr_headroom(-1.0);
        assert_eq!(edr_headroom(), None);
    }
}
