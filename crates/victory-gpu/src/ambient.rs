//! `VICTORY_AMBIENT` / `=estimate` wiring: classify programs by name and announce.
//! Native Metal inject of the stand-in passes is not ported yet (fork: D3D12).
//! Attribution: pragyaangaur/VIctory-macOS ambient* (Belobug / avatarmanz).

use std::sync::Mutex;
use std::sync::OnceLock;

use crate::ambient_estimate_set as estimate;
use crate::ambient_set as set;

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Constant stand-in on (`=1` etc.), not the estimate.
pub(crate) fn constant_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = var("VICTORY_AMBIENT");
        let on = estimate::share(v.as_deref()).is_none() && set::is_on(v.as_deref());
        if on {
            let level = set::level(var("VICTORY_AMBIENT_LEVEL").as_deref());
            let shade = set::shade(var("VICTORY_AMBIENT_SHADE").as_deref());
            let keep = set::keep(var("VICTORY_AMBIENT_REFLECT").as_deref());
            let follow = set::follow(var("VICTORY_AMBIENT_SKY").as_deref());
            tracing::info!("{}", set::start_line(level, shade, keep, follow));
        }
        on
    })
}

/// Estimate share when `VICTORY_AMBIENT=estimate` or `estimate:<share>`.
pub(crate) fn estimate_share() -> Option<f32> {
    static SHARE: OnceLock<Option<f32>> = OnceLock::new();
    *SHARE.get_or_init(|| {
        let share = estimate::share(var("VICTORY_AMBIENT").as_deref());
        if let Some(share) = share {
            let shade = set::shade(var("VICTORY_AMBIENT_SHADE").as_deref());
            let most = estimate::left(var("VICTORY_AMBIENT_LEFT").as_deref());
            let air = estimate::air(var("VICTORY_AMBIENT_AIR").as_deref());
            let settle = estimate::settle(var("VICTORY_AMBIENT_SETTLE").as_deref());
            let held = set::keep(var("VICTORY_AMBIENT_REFLECT").as_deref());
            let mix = estimate::mix(var("VICTORY_AMBIENT_MIX").as_deref());
            let floor = estimate::floor(var("VICTORY_AMBIENT_FLOOR").as_deref());
            tracing::info!(
                "{}",
                estimate::start_line(share, shade, most, air, settle, held, mix, floor)
            );
        }
        share
    })
}

/// Either stand-in is asked for.
pub(crate) fn on() -> bool {
    constant_on() || estimate_share().is_some()
}

static FOLLOWED: Mutex<Vec<(String, u8)>> = Mutex::new(Vec::new());

/// Remember a container whose program the stand-in follows. Nothing while off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if !on() || (stage != "compute" && stage != "pixel") {
        return;
    }
    let role = set::role_of(container);
    let more = estimate::role_of(container);
    if role | more == 0 {
        return;
    }
    let name = if more != 0 {
        estimate::role_name(more)
    } else {
        set::role_name(role)
    };
    tracing::info!(hash, "a program the ambient light follows: it {name}");
    FOLLOWED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((hash.to_owned(), role | more));
}

/// Role bits for a pipeline's stage hashes (0 while off).
#[allow(dead_code)]
pub(crate) fn role<'a>(hashes: impl Iterator<Item = &'a str>) -> u8 {
    if !on() {
        return 0;
    }
    let followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
    if followed.is_empty() {
        return 0;
    }
    hashes
        .filter_map(|hash| {
            let key = hash
                .strip_prefix("compute ")
                .or_else(|| hash.strip_prefix("pixel "))
                .unwrap_or(hash);
            followed.iter().find(|(h, _)| h == key).map(|(_, r)| *r)
        })
        .fold(0, |role, r| role | r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_and_constant_are_distinct() {
        assert!(estimate::share(Some("estimate")).is_some());
        assert!(estimate::share(Some("estimate:0.5")).is_some());
        assert_eq!(estimate::share(Some("1")), None);
        assert!(set::is_on(Some("1")));
        assert!(!set::is_on(None));
    }
}
