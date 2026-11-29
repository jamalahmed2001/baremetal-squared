//! Named `VICTORY_SKIP_<effect>=1` dials that drop known expensive compute by shader hash.

use std::collections::HashSet;
use std::sync::OnceLock;

/// Fat lighting/filter/buffer compute CB (~59 ms); run-350 22-pipe list.
pub const FAT_CB: &[&str] = &[
    "08aeb5e5c0096fb6",
    "1a8df0d2a89d8502",
    "1bad0b2cd627a617",
    "2a9c3a0930911a90",
    "394ca16944415931",
    "39ef10815cb825a0",
    "53ec7735f2310af8",
    "6655a3522e84f9d2",
    "6962fe252045c29a",
    "6d057adb08fc61d0",
    "760dc51da81464a8",
    "7c216d5cb3638fb9",
    "8696430e9d7dface",
    "930673812f30c756",
    "934f625602a56350",
    "a58cc7eeb5ac532c",
    "a5c970cce63a623f",
    "aed4eaa06eb16007",
    "af1d4ced219adb29",
    "bb4bd8dabaeccc85",
    "c26c45cd5d7c0381",
    "d95f558b98c9a026",
];

/// Env name for [`FAT_CB`].
pub const FAT_CB_ENV: &str = "VICTORY_SKIP_FAT_CB";

/// Froxel / clustered volume buffer writes (~36 ms); `983e…` first-hash bucket + companions.
pub const FROXEL: &[&str] = &[
    "983e955837be6c7b",
    "c6f6953bcc9ee1e0",
    "9708d4b79d6c030e",
];

pub const FROXEL_ENV: &str = "VICTORY_SKIP_FROXEL";

/// Tiled/clustered lighting texture UAV write (~14 ms); `603fc8be…` first-hash bucket.
pub const CLUSTER_LIGHT: &[&str] = &["603fc8be4bf3c3ca"];

pub const CLUSTER_LIGHT_ENV: &str = "VICTORY_SKIP_CLUSTER_LIGHT";

/// Three 507×1 fat-CB hangers (~15 ms each offline with trip-count CBV); subset of [`FAT_CB`].
pub const HANGERS: &[&str] = &[
    "2a9c3a0930911a90",
    "53ec7735f2310af8",
    "6962fe252045c29a",
];

pub const HANGERS_ENV: &str = "VICTORY_SKIP_HANGERS";

/// Drop-counter label (`'static`) when `hash` is skipped by a dial or `VICTORY_SKIP_PIPELINES`.
pub(crate) fn skip_reason(hash: &str) -> Option<&'static str> {
    let hash = hash.to_ascii_lowercase();
    // FAT_CB subsumes HANGERS; check the whole CB first when both are on.
    if fat_cb_on() && FAT_CB.iter().any(|h| *h == hash) {
        return Some("VICTORY_SKIP_FAT_CB");
    }
    if hangers_on() && HANGERS.iter().any(|h| *h == hash) {
        return Some("VICTORY_SKIP_HANGERS");
    }
    if froxel_on() && FROXEL.iter().any(|h| *h == hash) {
        return Some("VICTORY_SKIP_FROXEL");
    }
    if cluster_light_on() && CLUSTER_LIGHT.iter().any(|h| *h == hash) {
        return Some("VICTORY_SKIP_CLUSTER_LIGHT");
    }
    if skip_pipelines().contains(&hash) {
        return Some("VICTORY_SKIP_PIPELINES");
    }
    None
}

/// `'static` label for a native pipeline skipped by a quality dial / skip list.
pub(crate) fn pipeline_skip_reason(pipeline: usize) -> Option<&'static str> {
    let Some((stages, _)) = crate::pipeline::native_stages(pipeline as crate::object::This) else {
        return None;
    };
    for (_, sh) in stages {
        if let Some(why) = skip_reason(&sh.hash) {
            return Some(why);
        }
    }
    None
}

pub(crate) fn dispatch_drop_why(why: &'static str) -> &'static str {
    match why {
        "VICTORY_SKIP_FAT_CB" => "a dispatch skipped by VICTORY_SKIP_FAT_CB",
        "VICTORY_SKIP_HANGERS" => "a dispatch skipped by VICTORY_SKIP_HANGERS",
        "VICTORY_SKIP_FROXEL" => "a dispatch skipped by VICTORY_SKIP_FROXEL",
        "VICTORY_SKIP_CLUSTER_LIGHT" => "a dispatch skipped by VICTORY_SKIP_CLUSTER_LIGHT",
        "VICTORY_SKIP_PIPELINES" => "a dispatch skipped by VICTORY_SKIP_PIPELINES",
        _ => "a dispatch skipped by a quality dial",
    }
}

pub(crate) fn draw_drop_why(why: &'static str) -> &'static str {
    match why {
        "VICTORY_SKIP_FAT_CB" => "a draw skipped by VICTORY_SKIP_FAT_CB",
        "VICTORY_SKIP_HANGERS" => "a draw skipped by VICTORY_SKIP_HANGERS",
        "VICTORY_SKIP_FROXEL" => "a draw skipped by VICTORY_SKIP_FROXEL",
        "VICTORY_SKIP_CLUSTER_LIGHT" => "a draw skipped by VICTORY_SKIP_CLUSTER_LIGHT",
        "VICTORY_SKIP_PIPELINES" => "a draw skipped by VICTORY_SKIP_PIPELINES",
        _ => "a draw skipped by a quality dial",
    }
}

fn fat_cb_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on(FAT_CB_ENV))
}

fn froxel_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on(FROXEL_ENV))
}

fn cluster_light_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on(CLUSTER_LIGHT_ENV))
}

fn hangers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on(HANGERS_ENV))
}

fn skip_pipelines() -> &'static HashSet<String> {
    static HASHES: OnceLock<HashSet<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        crate::pipeline::parse_skip_hashes(&std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default())
            .into_iter()
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fat_cb_has_twenty_two_distinct_hashes() {
        assert_eq!(FAT_CB.len(), 22);
        let mut set = HashSet::new();
        for h in FAT_CB {
            assert_eq!(h.len(), 16, "{h}");
            assert!(h.bytes().all(|b| b.is_ascii_hexdigit()), "{h}");
            assert!(set.insert(*h), "duplicate {h}");
        }
    }

    #[test]
    fn fat_cb_includes_first_hash_key_and_hangers() {
        assert!(FAT_CB.contains(&"08aeb5e5c0096fb6"));
        assert!(FAT_CB.contains(&"2a9c3a0930911a90"));
        assert!(FAT_CB.contains(&"53ec7735f2310af8"));
        assert!(FAT_CB.contains(&"6962fe252045c29a"));
        assert!(FAT_CB.contains(&"d95f558b98c9a026"));
        assert!(FAT_CB.contains(&"af1d4ced219adb29"));
    }

    #[test]
    fn skip_reason_off_by_default() {
        // Dial env unset in unit tests → only SKIP_PIPELINES could match, and it is unset.
        assert!(skip_reason("08aeb5e5c0096fb6").is_none());
        assert!(skip_reason("983e955837be6c7b").is_none());
        assert!(skip_reason("603fc8be4bf3c3ca").is_none());
        assert!(skip_reason("deadbeefdeadbeef").is_none());
    }

    #[test]
    fn froxel_hashes_are_distinct_16_digit() {
        assert_eq!(FROXEL.len(), 3);
        let mut set = HashSet::new();
        for h in FROXEL {
            assert_eq!(h.len(), 16, "{h}");
            assert!(h.bytes().all(|b| b.is_ascii_hexdigit()), "{h}");
            assert!(set.insert(*h), "duplicate {h}");
            assert!(!FAT_CB.contains(h), "froxel overlaps fat CB: {h}");
        }
    }

    #[test]
    fn cluster_light_is_one_hash_outside_fat_and_froxel() {
        assert_eq!(CLUSTER_LIGHT, &["603fc8be4bf3c3ca"]);
        assert!(!FAT_CB.contains(&CLUSTER_LIGHT[0]));
        assert!(!FROXEL.contains(&CLUSTER_LIGHT[0]));
    }

    #[test]
    fn hangers_are_three_subset_of_fat_cb() {
        assert_eq!(HANGERS.len(), 3);
        for h in HANGERS {
            assert!(FAT_CB.contains(h), "{h}");
        }
    }
}
