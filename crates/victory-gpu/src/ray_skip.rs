//! `VICTORY_RAY_SKIP`: leave named ray passes out while the BVH builder is held
//! back. Unset/off = no change (unlike the macOS fork's activate+shadow default).
//! Attribution: pragyaangaur/VIctory-macOS `ray_skip.rs` / cool_fox `8cc31ab3`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The resolves of the reflection hits.
pub(crate) const RESOLVE: u8 = 1;
/// The screen probes' ray activation.
pub(crate) const ACTIVATE: u8 = 2;
/// The local lights' shadow rays.
pub(crate) const SHADOW: u8 = 4;
const PARTS: [u8; 3] = [RESOLVE, ACTIVATE, SHADOW];

const NAMES: [(u8, &[u8]); 4] = [
    (RESOLVE, b"CS_RaytracingResolve"),
    (ACTIVATE, b"CS_ScreenProbes_ActivateRays"),
    (SHADOW, b"CS_RaytraceShadows_Mixed"),
    (SHADOW, b"CS_TraceShadowRays"),
];

/// The parts `value` of `VICTORY_RAY_SKIP` turns on, and whether it was understood.
fn parts(value: Option<&str>) -> (u8, bool) {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return (0, true);
    }
    let mut parts = 0;
    for part in value.split(',').map(str::trim) {
        parts |= match part.to_ascii_lowercase().as_str() {
            "1" | "on" | "all" => RESOLVE | ACTIVATE,
            "resolve" => RESOLVE,
            "activate" => ACTIVATE,
            "shadow" => SHADOW,
            _ => return (0, false),
        };
    }
    (parts, true)
}

/// Unset / empty / `0` / `off` → nothing left out (our measured default).
fn effective(value: Option<&str>) -> (u8, bool) {
    parts(value)
}

/// The parts that are on, read once.
pub(crate) fn on() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_RAY_SKIP").ok();
        let (on, understood) = effective(value.as_deref());
        if !understood {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                "VICTORY_RAY_SKIP takes 0, 1, resolve, activate or shadow: nothing is left out"
            );
        }
        if on != 0 {
            if let Some(line) = start_line(on) {
                tracing::info!("{line}");
            }
        }
        on
    })
}

fn what(parts: u8) -> Option<String> {
    let what: Vec<&str> = PARTS
        .into_iter()
        .filter(|p| parts & p != 0)
        .map(|p| match p {
            RESOLVE => {
                "CS_RaytracingResolve (the shading of reflection hits, one program per material)"
            }
            ACTIVATE => "CS_ScreenProbes_ActivateRays (the screen probes' choice of rays)",
            _ => "CS_RaytraceShadows_Mixed and CS_TraceShadowRays (the local lights' shadow rays)",
        })
        .collect();
    if what.is_empty() {
        return None;
    }
    Some(what.join(" and "))
}

fn start_line(parts: u8) -> Option<String> {
    what(parts).map(|what| {
        format!(
            "VICTORY_RAY_SKIP: in frames where the BVH builder is held back, dispatches of {what} \
             are left out (their pipelines are still made)"
        )
    })
}

fn kind_of(container: &[u8]) -> u8 {
    NAMES
        .iter()
        .filter(|(_, name)| container.windows(name.len()).any(|w| w == *name))
        .fold(0, |kind, (k, _)| kind | k)
}

static PROGRAMS: Mutex<Option<HashMap<String, u8>>> = Mutex::new(None);
static KNOWN: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static LEFT_OUT: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn name(part: u8) -> &'static str {
    match part {
        ACTIVATE => "CS_ScreenProbes_ActivateRays",
        SHADOW => "CS_RaytraceShadows_Mixed or CS_TraceShadowRays",
        _ => "CS_RaytracingResolve",
    }
}

/// Remembers a compute container when a part that is on matches its name.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    let on = on();
    if on == 0 || stage != "compute" {
        return;
    }
    let kind = kind_of(container) & on;
    if kind == 0 {
        return;
    }
    for (i, part) in PARTS.into_iter().enumerate() {
        if kind & part != 0 && KNOWN[i].fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(
                hash,
                "the first program VICTORY_RAY_SKIP leaves out while the BVH builder is held back: {}",
                name(part)
            );
        }
    }
    PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(hash.to_owned(), kind);
}

/// Pipeline kind from stage hashes (0 while the switch is off).
pub(crate) fn kind<'a>(hashes: impl Iterator<Item = &'a str>) -> u8 {
    if on() == 0 {
        return 0;
    }
    let programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(programs) = programs.as_ref() else {
        return 0;
    };
    hashes
        .filter_map(|hash| {
            let key = hash.strip_prefix("compute ").unwrap_or(hash);
            programs.get(key)
        })
        .fold(0, |kind, k| kind | k)
}

/// Count a left-out dispatch.
pub(crate) fn left_out(kind: u8) {
    if let Some(i) = PARTS.iter().position(|p| kind & p != 0) {
        LEFT_OUT[i].fetch_add(1, Ordering::Relaxed);
    }
}

fn frame_line(left: [u64; 3], frames: f64, known: [u64; 3]) -> String {
    let [resolve, activate, shadow] = left.map(|n| n as f64 / frames.max(1.0));
    format!(
        "ray passes left out while the BVH builder is held back (VICTORY_RAY_SKIP): \
         {resolve:.1} CS_RaytracingResolve, {activate:.1} CS_ScreenProbes_ActivateRays and \
         {shadow:.1} shadow-ray dispatches/frame; programs known {}, {} and {}",
        known[0], known[1], known[2]
    )
}

/// With the frame line over `frames` frames. Nothing while the switch is off.
pub(crate) fn log(frames: f64) {
    if on() == 0 {
        return;
    }
    let left = LEFT_OUT.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let known = KNOWN.each_ref().map(|n| n.load(Ordering::Relaxed));
    tracing::info!("{}", frame_line(left, frames, known));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_its_parts() {
        assert_eq!(parts(None), (0, true));
        assert_eq!(parts(Some("")), (0, true));
        assert_eq!(parts(Some(" 0 ")), (0, true));
        assert_eq!(parts(Some("OFF")), (0, true));
        assert_eq!(parts(Some("1")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("all")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("resolve")), (RESOLVE, true));
        assert_eq!(parts(Some(" Activate ")), (ACTIVATE, true));
        assert_eq!(
            parts(Some("resolve, activate")),
            (RESOLVE | ACTIVATE, true)
        );
        assert_eq!(parts(Some("shadow")), (SHADOW, true));
        assert_eq!(
            parts(Some("1,shadow")),
            (RESOLVE | ACTIVATE | SHADOW, true)
        );
        assert_eq!(parts(Some("yes")), (0, false));
        assert_eq!(parts(Some("resolve,x")), (0, false));
    }

    /// Unset is off here (fork defaults to activate+shadow; we do not).
    #[test]
    fn unset_leaves_nothing_out() {
        assert_eq!(effective(None), (0, true));
        assert_eq!(effective(Some("")), (0, true));
        assert_eq!(effective(Some("   ")), (0, true));
        assert_eq!(effective(Some("0")), (0, true));
        assert_eq!(effective(Some(" off ")), (0, true));
        assert_eq!(effective(Some("activate")), (ACTIVATE, true));
        assert_eq!(effective(Some("activate,shadow")), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("resolve")), (RESOLVE, true));
        assert_eq!(effective(Some("yes")), (0, false));
    }

    #[test]
    fn programs_are_known_by_name() {
        let container = |name: &str| {
            let mut c = vec![0u8; 300];
            c.extend_from_slice(name.as_bytes());
            c.extend_from_slice(b"_Wrapped\0\x01\x02");
            c
        };
        assert_eq!(
            kind_of(&container("CS_RaytracingResolve_a56bfb9c")),
            RESOLVE
        );
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_ActivateRays_d60186e6")),
            ACTIVATE
        );
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_ActivateProbes_9083c094")),
            0
        );
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_TraceRays_RayBinning_BVH")),
            0
        );
        assert_eq!(kind_of(&container("CS_RaytraceVBuffer")), 0);
        assert_eq!(
            kind_of(&container("CS_RaytraceShadows_Mixed_22f3acbc")),
            SHADOW
        );
        assert_eq!(
            kind_of(&container("CS_TraceShadowRays_Checkerboard_c568be8a")),
            SHADOW
        );
        assert_eq!(kind_of(&container("CS_RTDistantShadowTrace32_Tiled")), 0);
        assert_eq!(kind_of(&container("CS_RaytracingResolv")), 0);
        assert_eq!(kind_of(b""), 0);
    }

    #[test]
    fn the_lines_say_what_is_left_out() {
        assert_eq!(start_line(0), None);
        let both = start_line(RESOLVE | ACTIVATE).unwrap();
        assert!(
            both.starts_with("VICTORY_RAY_SKIP: ")
                && both.contains("CS_RaytracingResolve")
                && both.contains("ActivateRays"),
            "{both}"
        );
        assert!(!start_line(RESOLVE).unwrap().contains("ActivateRays"));
        assert!(!start_line(ACTIVATE).unwrap().contains("RaytracingResolve"));
        let shadow = start_line(SHADOW).unwrap();
        assert!(
            shadow.contains("shadow rays") && !shadow.contains("Resolve"),
            "{shadow}"
        );
        let line = frame_line([3_160, 10, 25], 10.0, [278, 1, 2]);
        assert!(
            line.contains(
                " 316.0 CS_RaytracingResolve, 1.0 CS_ScreenProbes_ActivateRays and 2.5 shadow-ray dispatches/frame; programs known 278, 1 and 2"
            ),
            "{line}"
        );
    }
}
