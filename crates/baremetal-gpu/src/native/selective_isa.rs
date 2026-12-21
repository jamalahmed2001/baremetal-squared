//! `BAREMETAL_SELECTIVE_F16_W32` (opt-in, default off): enable `Options::native_f16`
//! (`#708`, 2x Apple9 FP16 ALU) and/or `Options::native_wave32` (`#942`, wave32 occupancy)
//! ONLY on proven-safe heavy `HwStage::Cs` compute/RTGI shaders without touching graphics,
//! shadow-tile, HiZ, exposure, or water-tile shaders or invalidating unrelated cache entries.

use std::sync::OnceLock;

use baremetal_shader::emit::Options;

/// Top-25 heavy non-shadow/non-water `HwStage::Cs` compute/RTGI shaders from `v618-pass-profile`
/// (16-hex lowercase BLAKE3 container prefixes, strictly sorted & unique).
/// Excludes graphics/mesh (`5ad3a82b1c3cc63a`, `b5c15e48df879c61`), HiZ init (`2dc602192abf6288`),
/// exposure (`00fae01469d3945d`), shadow-tile/bisect passes (`d3ff71633430b06d`, `708cbba88ee4354b`),
/// and water-tile lighting rewrites.
const ALLOWLIST: [&str; 25] = [
    "02824924f51520f7",
    "0afd56cb7938173d",
    "0da257436a71d69e",
    "175d28af874edbfc",
    "216c04a7da821cca",
    "28a43b3c03597db9",
    "49930a8c37b3b8c0",
    "4a0ab5a36d09c0e1",
    "52f01bcb9deb1536",
    "66c6a2333bf3d52d",
    "7b268cf3bf467ba0",
    "7da4ad2843656c6b",
    "867fcbb1884c521b",
    "98c79b3877402560",
    "9fd60ccbf38a23f2",
    "a396f7bae644d920",
    "b89b68fe8121eb48",
    "bbd74f9dd5a0efb1",
    "c53afb3b895e0746",
    "c77856cbc8c1e306",
    "d10bfea9be1ea48a",
    "e2a55bc9fd02a4ef",
    "f016b01dc08e831c",
    "f4a713865911c7ac",
    "ff48ee3a07a6a1c5",
];

#[derive(Clone, Debug, PartialEq, Eq)]
enum Policy {
    Off,
    Allowlist { f16: bool, w32: bool },
    Custom(Vec<(String, bool, bool)>),
}

fn parse_policy(value: Option<&str>) -> Policy {
    let Some(raw) = value.map(str::trim) else {
        return Policy::Off;
    };
    if raw.is_empty()
        || raw.eq_ignore_ascii_case("0")
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("false")
    {
        return Policy::Off;
    }
    if raw.eq_ignore_ascii_case("1")
        || raw.eq_ignore_ascii_case("on")
        || raw.eq_ignore_ascii_case("all")
    {
        return Policy::Allowlist { f16: true, w32: true };
    }
    if raw.eq_ignore_ascii_case("f16") {
        return Policy::Allowlist { f16: true, w32: false };
    }
    if raw.eq_ignore_ascii_case("w32") {
        return Policy::Allowlist { f16: false, w32: true };
    }
    let mut entries = Vec::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (f16, w32, hex) = if let Some(rest) = token.strip_prefix("f16:") {
            (true, false, rest.trim())
        } else if let Some(rest) = token.strip_prefix("w32:") {
            (false, true, rest.trim())
        } else if let Some(rest) = token
            .strip_prefix("both:")
            .or_else(|| token.strip_prefix("all:"))
        {
            (true, true, rest.trim())
        } else {
            (true, true, token)
        };
        if (8..=64).contains(&hex.len()) && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            entries.push((hex.to_ascii_lowercase(), f16, w32));
        }
    }
    if entries.is_empty() {
        Policy::Off
    } else {
        Policy::Custom(entries)
    }
}

fn env_policy() -> &'static Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let p = parse_policy(std::env::var("BAREMETAL_SELECTIVE_F16_W32").ok().as_deref());
        match &p {
            Policy::Off => {}
            Policy::Allowlist { f16, w32 } => {
                tracing::info!(
                    f16,
                    w32,
                    count = ALLOWLIST.len(),
                    "BAREMETAL_SELECTIVE_F16_W32: selective CS ISA allowlist active"
                );
            }
            Policy::Custom(entries) => {
                tracing::info!(
                    count = entries.len(),
                    "BAREMETAL_SELECTIVE_F16_W32: custom CS ISA hash list active"
                );
            }
        }
        p
    })
}

#[cfg(test)]
thread_local! {
    static TEST_POLICY: std::cell::RefCell<Option<Policy>> = const { std::cell::RefCell::new(None) };
}

/// Fail-closed stage gate: returns `true` only when `container` parses cleanly and every native
/// program inside it is `HwStage::Cs` (never `Ps`/`Vs`/`Ms`/`Gs`/`Hs`/`Ds`).
fn is_compute_container(container: &[u8]) -> bool {
    use baremetal_shader::{Container, FourCC, HwStage};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Some(part) = c.part(FourCC::DXIL).or_else(|| c.part(FourCC::ACCC)) else {
        return false;
    };
    let Ok(programs) = baremetal_shader::native_programs(part.data) else {
        return false;
    };
    !programs.is_empty() && programs.iter().all(|p| p.stage == HwStage::Cs)
}

fn match_policy(policy: &Policy, hash: &str) -> Option<(bool, bool)> {
    match policy {
        Policy::Off => None,
        Policy::Allowlist { f16, w32 } => {
            let prefix = hash.get(..16)?;
            ALLOWLIST.binary_search(&prefix).ok().map(|_| (*f16, *w32))
        }
        Policy::Custom(entries) => {
            let (mut f16, mut w32, mut hit) = (false, false, false);
            for (prefix, want_f16, want_w32) in entries {
                if hash.starts_with(prefix.as_str()) {
                    f16 |= *want_f16;
                    w32 |= *want_w32;
                    hit = true;
                }
            }
            hit.then_some((f16, w32))
        }
    }
}

fn configure_with(policy: &Policy, container: &[u8], mut options: Options) -> Options {
    if matches!(policy, Policy::Off) {
        return options;
    }
    let hash = blake3::hash(container).to_hex();
    let Some((want_f16, want_w32)) = match_policy(policy, hash.as_str()) else {
        return options;
    };
    if !is_compute_container(container) {
        return options;
    }
    if want_f16 {
        options.native_f16 = true;
    }
    if want_w32 {
        options.native_wave32 = true;
    }
    options
}

/// Applies selective per-shader `native_f16` / `native_wave32` overrides when
/// `BAREMETAL_SELECTIVE_F16_W32` is active and `container` is an allowlisted `HwStage::Cs` shader.
/// Runs inside `shaders::fenced_options` so prewarm, `cached_with`, and live translation share
/// the exact same cache key.
pub(crate) fn configure(container: &[u8], options: Options) -> Options {
    #[cfg(test)]
    if let Some(out) = TEST_POLICY.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|p| configure_with(p, container, options))
    }) {
        return out;
    }
    configure_with(env_policy(), container, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_is_sorted_unique_and_valid_hex() {
        assert_eq!(ALLOWLIST.len(), 25);
        assert!(
            ALLOWLIST.windows(2).all(|w| w[0] < w[1]),
            "ALLOWLIST must be strictly sorted and unique for binary_search"
        );
        assert!(ALLOWLIST.iter().all(|h| {
            h.len() == 16 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        }));
        // Explicitly excluded non-CS / HiZ / exposure / shadow-tile / water-tile hashes.
        for excluded in [
            "5ad3a82b1c3cc63a",
            "b5c15e48df879c61",
            "2dc602192abf6288",
            "00fae01469d3945d",
            "d3ff71633430b06d",
            "708cbba88ee4354b",
            "f5d10cde74333782",
            "24126c14dc7619b0",
            "7099a57fded14261",
        ] {
            assert!(
                ALLOWLIST.binary_search(&excluded).is_err(),
                "{excluded} must never appear in selective CS allowlist"
            );
        }
    }

    #[test]
    fn parse_policy_modes_and_custom_lists() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false")] {
            assert_eq!(parse_policy(off), Policy::Off);
        }
        for both in [Some("1"), Some("on"), Some("all"), Some(" 1 ")] {
            assert_eq!(parse_policy(both), Policy::Allowlist { f16: true, w32: true });
        }
        assert_eq!(parse_policy(Some("f16")), Policy::Allowlist { f16: true, w32: false });
        assert_eq!(parse_policy(Some("w32")), Policy::Allowlist { f16: false, w32: true });
        assert_eq!(
            parse_policy(Some("f16:52f01bcb9deb1536, w32:E2A55BC9FD02A4EF, c77856cbc8c1e306, bogus")),
            Policy::Custom(vec![
                ("52f01bcb9deb1536".into(), true, false),
                ("e2a55bc9fd02a4ef".into(), false, true),
                ("c77856cbc8c1e306".into(), true, true),
            ])
        );
        assert_eq!(parse_policy(Some("not-hex,123")), Policy::Off);
    }

    #[test]
    fn flag_off_returns_options_bit_exact_unchanged() {
        let base = Options::default();
        let got = configure_with(&Policy::Off, b"any bytes", base);
        assert_eq!(format!("{got:?}"), format!("{base:?}"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn configure_gates_on_stage_and_policy_and_isolates_cache_key() {
        let cs_a = crate::pipeline::test_compute_container(&[0xBF81_0000], &[], 5);
        let cs_b = crate::pipeline::test_compute_container(&[0xBF80_0000, 0xBF81_0000], &[], 5);
        let ps_bytes: Vec<u8> = [0xBF81_0000u32]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let mut ps_meta = [0u8; 0x10];
        ps_meta[12] = 0x40;
        let ps = baremetal_shader::emit::graphics::container(
            baremetal_shader::native::HwStage::Ps,
            &ps_bytes,
            &ps_meta,
        )
        .unwrap();

        assert!(is_compute_container(&cs_a));
        assert!(is_compute_container(&cs_b));
        assert!(!is_compute_container(&ps), "pixel container must fail CS stage gate");
        assert!(!is_compute_container(b"malformed"));

        let hash_cs_a = blake3::hash(&cs_a).to_hex()[..16].to_owned();
        let hash_ps = blake3::hash(&ps).to_hex()[..16].to_owned();
        let base = Options::default();

        // Allowlist matching: match_policy accepts built-in hashes for "1", "f16", "w32".
        assert_eq!(
            match_policy(&parse_policy(Some("1")), "52f01bcb9deb15360000"),
            Some((true, true))
        );
        assert_eq!(
            match_policy(&parse_policy(Some("f16")), "52f01bcb9deb15360000"),
            Some((true, false))
        );
        assert_eq!(
            match_policy(&parse_policy(Some("w32")), "52f01bcb9deb15360000"),
            Some((false, true))
        );
        assert_eq!(
            match_policy(&parse_policy(Some("1")), "deadbeefcafebabe0000"),
            None
        );

        // Custom policy targeting both `cs_a` and `ps`: ONLY `cs_a` changes; `ps` and `cs_b` stay untouched.
        let p_both = parse_policy(Some(&format!("{hash_cs_a},{hash_ps}")));
        let p_f16 = parse_policy(Some(&format!("f16:{hash_cs_a},f16:{hash_ps}")));
        let p_w32 = parse_policy(Some(&format!("w32:{hash_cs_a},w32:{hash_ps}")));

        let o_both = configure_with(&p_both, &cs_a, base);
        assert!(o_both.native_f16 && o_both.native_wave32);
        let o_f16 = configure_with(&p_f16, &cs_a, base);
        assert!(o_f16.native_f16 && !o_f16.native_wave32);
        let o_w32 = configure_with(&p_w32, &cs_a, base);
        assert!(!o_w32.native_f16 && o_w32.native_wave32);

        let o_cs_b = configure_with(&p_both, &cs_b, base);
        assert!(!o_cs_b.native_f16 && !o_cs_b.native_wave32, "non-matching CS must stay untouched");
        let o_ps = configure_with(&p_both, &ps, base);
        assert!(!o_ps.native_f16 && !o_ps.native_wave32, "PS must stay untouched even if hash listed");

        // Cache-key isolation via `shaders::cache_settings_key`: changes ONLY for allowlisted CS.
        let base_key_a = super::super::shaders::cache_settings_key(&cs_a, base);
        let base_key_b = super::super::shaders::cache_settings_key(&cs_b, base);
        let base_key_ps = super::super::shaders::cache_settings_key(&ps, base);

        struct ResetPolicy;
        impl Drop for ResetPolicy {
            fn drop(&mut self) {
                TEST_POLICY.with(|c| *c.borrow_mut() = None);
            }
        }
        let _reset = ResetPolicy;
        TEST_POLICY.with(|c| *c.borrow_mut() = Some(p_both));

        let opt_key_a = super::super::shaders::cache_settings_key(&cs_a, base);
        let opt_key_b = super::super::shaders::cache_settings_key(&cs_b, base);
        let opt_key_ps = super::super::shaders::cache_settings_key(&ps, base);

        assert_ne!(opt_key_a, base_key_a, "allowlisted CS must get an isolated cache key");
        assert!(opt_key_a.contains("native_f16: true") && opt_key_a.contains("native_wave32: true"));
        assert_eq!(opt_key_b, base_key_b, "non-allowlisted CS must keep exact baseline cache key");
        assert_eq!(opt_key_ps, base_key_ps, "PS must keep exact baseline cache key");
    }
}
