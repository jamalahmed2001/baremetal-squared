//! `BAREMETAL_MAX_FRAME_DELTA=<seconds>` (experimental, #153): the title's
//! per-frame simulation step clamp. The title steps its timers with at most
//! 1/15 s a frame, so below 15 fps the world runs slower than real time
//! (about half speed at 120 ms frames). The clamp's three loads (image
//! offsets, title 1.0.2.1) read one shared constant that other code reads
//! too; each load is pointed at another constant the title already holds,
//! one of [`VALUES`]. Lift input: each value is its own lift.
//! Each site is compared first and left alone, said so, if it differs, as in
//! [`crate::resolution`].

use crate::resolution::Site;

/// A step clamp the title holds as a constant: what to type, its value, and
/// where it is (image offset).
#[derive(Debug, PartialEq)]
pub struct Delta {
    pub name: &'static str,
    pub seconds: f32,
    pub at: usize,
}

/// The title's own clamp, 1/15 s.
pub const TITLES: Delta = Delta {
    name: "0.0667",
    seconds: 0.0667,
    at: 0x6159ec0,
};

/// The values the switch takes, each a constant of the title's.
pub static VALUES: [Delta; 5] = [
    Delta {
        name: "0.1",
        seconds: 0.1,
        at: 0x5fc7020,
    },
    Delta {
        name: "0.125",
        seconds: 0.125,
        at: 0x615a6b8,
    },
    Delta {
        name: "0.1333",
        seconds: 0.1333,
        at: 0x617a8e0,
    },
    Delta {
        name: "0.2",
        seconds: 0.2,
        at: 0x6159f8c,
    },
    Delta {
        name: "0.25",
        seconds: 0.25,
        at: 0x6159ca4,
    },
];

/// The clamp's loads of [`TITLES`]: the step function's (+0x2226040), an
/// inline clamp later in the timer update, and a per-frame update that
/// clamps the main timer's step again.
pub static SITES: [Site; 3] = [
    Site {
        at: 0x2226045,
        what: "frame delta clamp (timer step)",
        bytes: &[0xc5, 0xfa, 0x10, 0x1d, 0x73, 0x3e, 0xf3, 0x03],
    },
    Site {
        at: 0x2226833,
        what: "frame delta clamp (timer update)",
        bytes: &[0xc5, 0xfa, 0x10, 0x05, 0x85, 0x36, 0xf3, 0x03],
    },
    Site {
        at: 0x8df76,
        what: "frame delta clamp (per-frame update)",
        bytes: &[0xc5, 0xfa, 0x10, 0x05, 0x42, 0xbf, 0x0c, 0x06],
    },
];

/// `sites`, each retargeted to load from `to`, written together.
pub fn group(sites: &[&'static Site], to: usize) -> Vec<(&'static Site, Vec<u8>)> {
    sites.iter().map(|s| (*s, retarget_code(s, to))).collect()
}

/// `BAREMETAL_MAX_FRAME_DELTA`: the constant to load instead of the title's,
/// `None` if unset, the title's own, or not one of [`VALUES`] (said why).
pub fn asked_max_frame_delta() -> Option<&'static Delta> {
    let spec = baremetal_core::switches::MAX_FRAME_DELTA.var().ok()?;
    parse_max_frame_delta(&spec).unwrap_or_else(|| {
        eprintln!(
            "baremetal: BAREMETAL_MAX_FRAME_DELTA={spec}: expected 0.0667 (the title's), 0.1, 0.125, 0.1333, 0.2 or 0.25; left at the title's 1/15 s"
        );
        None
    })
}

/// What `spec` asks for: `Some(None)` the title's own clamp (unpatched),
/// `Some(Some(d))` one of [`VALUES`], `None` neither.
pub fn parse_max_frame_delta(spec: &str) -> Option<Option<&'static Delta>> {
    let s: f32 = spec.trim().parse().ok().filter(|s: &f32| s.is_finite())?;
    let near = |d: &Delta| (s - d.seconds).abs() < 0.0005;
    if near(&TITLES) {
        return Some(None);
    }
    VALUES.iter().find(|d| near(d)).map(Some)
}

/// What goes at `site`, a `vmovss xmm, [rip+disp32]` (8 bytes, the disp32
/// last), to load from `to` instead.
pub fn retarget_code(site: &Site, to: usize) -> Vec<u8> {
    let next = site.at + 8;
    let mut c = site.bytes[..4].to_vec();
    c.extend(((to as i64 - next as i64) as i32).to_le_bytes());
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_parse() {
        assert_eq!(parse_max_frame_delta("0.2"), Some(Some(&VALUES[3])));
        assert_eq!(parse_max_frame_delta(" 0.25 "), Some(Some(&VALUES[4])));
        assert_eq!(parse_max_frame_delta("0.1"), Some(Some(&VALUES[0])));
        assert_eq!(parse_max_frame_delta("0.125"), Some(Some(&VALUES[1])));
        assert_eq!(parse_max_frame_delta("0.13333"), Some(Some(&VALUES[2])));
        assert_eq!(parse_max_frame_delta("0.1333"), Some(Some(&VALUES[2])));
        assert_eq!(parse_max_frame_delta(".2"), Some(Some(&VALUES[3])));
        assert_eq!(parse_max_frame_delta("0.0667"), Some(None));
        assert_eq!(parse_max_frame_delta("0.06667"), Some(None));
        for other in [
            "", "0", "0.15", "0.3", "1", "-0.2", "abc", "0.2s", "NaN", "inf",
        ] {
            assert_eq!(parse_max_frame_delta(other), None, "{other}");
        }
    }

    /// disp32 = target - (site + 8), the first four bytes kept.
    #[test]
    fn the_disp32_is_from_the_instructions_end() {
        static FORWARD: Site = Site {
            at: 0x100,
            what: "synthetic",
            bytes: &[1, 2, 3, 4, 0, 0, 0, 0],
        };
        assert_eq!(retarget_code(&FORWARD, 0x200), [1, 2, 3, 4, 0xf8, 0, 0, 0]);
        assert_eq!(
            retarget_code(&FORWARD, 0x100),
            [1, 2, 3, 4, 0xf8, 0xff, 0xff, 0xff]
        );
        static FAR: Site = Site {
            at: 0x8000_0000,
            what: "synthetic",
            bytes: &[9, 9, 9, 9, 0, 0, 0, 0],
        };
        let c = retarget_code(&FAR, 0x10);
        assert_eq!(
            i64::from(i32::from_le_bytes(c[4..].try_into().unwrap())),
            0x10 - 0x8000_0008i64
        );
    }

    /// The three sites load the title's constant now (their disp32s point at it).
    #[test]
    fn the_sites_load_the_titles_clamp() {
        for site in &SITES {
            assert_eq!(site.bytes.len(), 8, "{}", site.what);
            let disp = i32::from_le_bytes(site.bytes[4..].try_into().unwrap());
            assert_eq!(site.at as i64 + 8 + i64::from(disp), TITLES.at as i64);
            assert_eq!(retarget_code(site, TITLES.at), site.bytes);
        }
    }

    /// A group whose bytes differ anywhere is left alone, all of it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_site_that_differs_is_left_alone() {
        use crate::resolution::{Patched, write_together};
        static A: Site = Site {
            at: 0x10,
            what: "a",
            bytes: &[0xaa, 0xbb, 0xcc, 0xdd, 0x10, 0, 0, 0],
        };
        static B: Site = Site {
            at: 0x30,
            what: "b",
            bytes: &[0xaa, 0xbb, 0xcc, 0xee, 0xf0, 0xff, 0xff, 0xff],
        };
        let mut image = [0u8; 0x40];
        image[0x10..0x18].copy_from_slice(A.bytes);
        image[0x30..0x38].copy_from_slice(B.bytes);
        image[0x33] = 0x00; // B differs
        let before = image;
        let group = group(&[&A, &B], 0x20);
        let parts: Vec<(&Site, &[u8])> = group.iter().map(|(s, c)| (*s, c.as_slice())).collect();
        let base = image.as_mut_ptr() as usize;
        // SAFETY: a writable byte array, with no executing code.
        unsafe {
            assert_eq!(write_together(base, image.len(), &parts), Patched::Differs);
            assert_eq!(image, before);
            image[0x33] = 0xee;
            assert_eq!(write_together(base, image.len(), &parts), Patched::Done);
        }
        assert_eq!(image[0x14..0x18], ((0x20 - 0x18) as i32).to_le_bytes());
        assert_eq!(image[0x34..0x38], ((0x20 - 0x38) as i32).to_le_bytes());
        assert_eq!(image[0x10..0x14], A.bytes[..4]);
    }
}
