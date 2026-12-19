//! `BAREMETAL_RCP_FAST=1` (native Metal host, port of zverdvd `68f0d31ad`):
//! allow `fdiv arcp` for `v_rcp_f32` / `v_rcp_iflag_f32` on compute and pixel
//! shaders, excluding the programs whose register spills grow under `arcp`.

use std::sync::OnceLock;

use baremetal_shader::emit::Options;

/// Compute and pixel shaders whose compiled spill bytes grow under `arcp` on
/// Apple Silicon (346 sorted 16-hex BLAKE3 container prefixes, from zverdvd
/// `68f0d31ad`).
const RCP_EXACT: &str = include_str!("rcp_exact.txt");

/// Two shaders that spill less under `arcp` when MSC bounds checks are off,
/// and more when bounds checks are on (zverdvd `68f0d31ad`).
const RCP_EXACT_CHECKED: [&str; 2] = ["922e1d0ee1e19a85", "be6ce5d849d51127"];

/// Whether `BAREMETAL_RCP_FAST` enables fast reciprocals (`1` or `on`; off by default).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("BAREMETAL_RCP_FAST").ok().as_deref());
        if on {
            tracing::info!(
                "BAREMETAL_RCP_FAST=1: CS/PS v_rcp_f32 uses fdiv arcp (excluding spill-list hashes)"
            );
        }
        on
    })
}

fn parse_enabled(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// Whether `BAREMETAL_FAST_IR` strips compute bounds checks (`1` or `nobounds_compute`).
fn compute_bounds_stripped() -> bool {
    static STRIPPED: OnceLock<bool> = OnceLock::new();
    *STRIPPED.get_or_init(|| {
        matches!(
            std::env::var("BAREMETAL_FAST_IR").ok().as_deref().map(str::trim),
            Some("1" | "nobounds_compute")
        )
    })
}

/// Clears `options.rcp_fast` for `container` when its BLAKE3 prefix is on the
/// exact-reciprocal spill exclusion list. Part of `Options`, so the shader cache
/// keys on it and excluded shaders share the baseline cache entry.
pub(crate) fn configure(container: &[u8], mut options: Options) -> Options {
    if options.rcp_fast {
        let hash = blake3::hash(container).to_hex();
        if is_exact(&hash[..16], compute_bounds_stripped()) {
            options.rcp_fast = false;
        }
    }
    options
}

fn is_exact(hash: &str, bounds_stripped: bool) -> bool {
    static LIST: OnceLock<Vec<&'static str>> = OnceLock::new();
    LIST.get_or_init(|| RCP_EXACT.lines().collect())
        .binary_search(&hash)
        .is_ok()
        || (!bounds_stripped && RCP_EXACT_CHECKED.contains(&hash))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcp_exact_list_is_sorted_unique_and_valid_hex() {
        let list: Vec<&str> = RCP_EXACT.lines().collect();
        assert_eq!(list.len(), 346);
        assert!(list.windows(2).all(|w| w[0] < w[1]), "in order, each once");
        assert!(
            list.iter()
                .all(|h| h.len() == 16 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        );
        for h in RCP_EXACT_CHECKED {
            assert!(!list.contains(&h), "{h} should only be in RCP_EXACT_CHECKED");
            assert!(is_exact(h, false), "{h} stays exact when bounds checks are on");
            assert!(!is_exact(h, true), "{h} allows arcp when bounds checks are stripped");
        }
        assert!(is_exact("ab5455fc6abb804f", false));
        assert!(is_exact("ab5455fc6abb804f", true));
        assert!(!is_exact("8bbcbda6008eaa37", false));
        assert!(!is_exact("", false));
    }

    #[test]
    fn rcp_fast_switch_is_off_by_default() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2")] {
            assert!(!parse_enabled(off), "{off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("on")] {
            assert!(parse_enabled(on), "{on:?}");
        }
    }

    #[test]
    fn configure_keeps_rcp_fast_off_when_disabled_and_keys_options_apart() {
        let off = Options::default();
        assert!(!off.rcp_fast);
        let on = Options { rcp_fast: true, ..off };
        assert_ne!(format!("{off:?}"), format!("{on:?}"));
        assert!(!configure(b"synthetic", off).rcp_fast);
        assert!(configure(b"synthetic", on).rcp_fast);
    }
}
