//! `BAREMETAL_SELECTIVE_F16_W32` (opt-in, default off): enable `Options::native_f16`
//! (`#708`, 2x Apple9 FP16 ALU) and/or `Options::native_wave32` (`#942`, wave32 occupancy)
//! ONLY on proven-safe heavy `HwStage::Cs` compute/RTGI shaders without touching graphics,
//! shadow-tile, HiZ, exposure, or water-tile shaders or invalidating unrelated cache entries.

use std::sync::OnceLock;

use baremetal_shader::emit::Options;

/// Top-56 heavy non-shadow/non-water/non-temporal `HwStage::Cs` compute/RTGI shaders from
/// `v618-pass-profile` plus non-TAAU-prepass multi-program CS passes from `v596c` (16-hex
/// lowercase BLAKE3 container prefixes, strictly sorted & unique).
/// Excludes `193dfd6c2b0480dd` (TAAU prepass) and every hash in [`EXCLUDED_SHADERS`].
const ALLOWLIST: [&str; 56] = [
    "02824924f51520f7",
    "02fe7665909d43cf",
    "0841e6b5c06550d4",
    "0afd56cb7938173d",
    "0da257436a71d69e",
    "12babc63d9d9a449",
    "15e5a72f41e40d8d",
    "16a864aae08c464f",
    "16b9fa9085d0f6d1",
    "175d28af874edbfc",
    "216c04a7da821cca",
    "28a43b3c03597db9",
    "2e847f25346f9f21",
    "2e8a00f5e1778b16",
    "34a09ef264ef0936",
    "4236662edf4c7077",
    "49930a8c37b3b8c0",
    "4a0ab5a36d09c0e1",
    "55eec812482f9bb9",
    "57360fb0f83eac9a",
    "59d5a7c9d0e8475c",
    "662cab560a8e3918",
    "66c6a2333bf3d52d",
    "7b268cf3bf467ba0",
    "7d6341512e0fdfac",
    "7da4ad2843656c6b",
    "82029f7e40b0b430",
    "822de016117fac5c",
    "828f77a3a9ad0bb8",
    "867fcbb1884c521b",
    "8bed0aea232f4c60",
    "9385b7af4b31e87a",
    "9396b661fed4cebf",
    "983e955837be6c7b",
    "98c79b3877402560",
    "9913c632be43a0a5",
    "9fd60ccbf38a23f2",
    "a396f7bae644d920",
    "ab7baeea6578c0e6",
    "ae0b58032b3f4d5f",
    "b3fbf9c626496faa",
    "b89b68fe8121eb48",
    "bbd74f9dd5a0efb1",
    "c53afb3b895e0746",
    "d10bfea9be1ea48a",
    "d6f095b4ef7d391c",
    "d9bc4b70b9ef2430",
    "dd76e4572b355511",
    "e2c2ef56f60de0d6",
    "e85d0ba6846a5b5e",
    "e88d6e8783d1d188",
    "e89ee888a2714590",
    "f016b01dc08e831c",
    "f4a713865911c7ac",
    "fb0a59be452071a7",
    "ff48ee3a07a6a1c5",
];

/// Safety denylist of 30 TAAU, motion-vector temporal reprojection, GI/contact-shadow, Wave64
/// lockstep lighting, HiZ/occlusion-cull, 80x45/160x90 shadow-tile, exposure, water-tile,
/// exact-RCP, irradiance-cache, ambient, and non-CS shaders that must never enter [`ALLOWLIST`]
/// (strictly sorted `u64` prefix).
const EXCLUDED_SHADERS: &[u64] = &[
    0x00fa_e014_69d3_945d,
    0x0af6_bb55_602a_bf70,
    0x2412_6c14_dc76_19b0,
    0x24da_8a76_ee9d_2bda,
    0x2843_d1ad_7bad_2a96,
    0x2dc6_0219_2abf_6288,
    0x34fb_51b8_a031_2e82,
    0x52f0_1bcb_9deb_1536,
    0x5463_00fd_7f19_7dfe,
    0x5833_c0c2_0c5b_ec9b,
    0x5ad3_a82b_1c3c_c63a,
    0x6556_06bd_e02c_fb00,
    0x6aa2_a48a_0edc_bc3a,
    0x6fad_2980_c277_4c90,
    0x708c_bba8_8ee4_354b,
    0x7099_a57f_ded1_4261,
    0x7642_806b_b14d_b28e,
    0x7df5_467e_5cf1_a7d5,
    0x922e_1d0e_e1e1_9a85,
    0xb47f_609d_97a8_c806,
    0xb5c1_5e48_df87_9c61,
    0xbbda_a979_5ee2_89a6,
    0xbe6c_e5d8_49d5_1127,
    0xc778_56cb_c8c1_e306,
    0xd3ff_7163_3430_b06d,
    0xe2a5_5bc9_fd02_a4ef,
    0xed24_3aef_3f38_2fa4,
    0xf444_73eb_e75e_0047,
    0xf5d1_0cde_7433_3782,
    0xfa22_9615_e5c0_5580,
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

fn is_excluded(hash: &str) -> bool {
    let Some(prefix) = hash.get(..16) else {
        return false;
    };
    let Ok(val) = u64::from_str_radix(prefix, 16) else {
        return false;
    };
    EXCLUDED_SHADERS.binary_search(&val).is_ok()
}

fn match_policy(policy: &Policy, hash: &str) -> Option<(bool, bool)> {
    match policy {
        Policy::Off => None,
        Policy::Allowlist { f16, w32 } => {
            if is_excluded(hash) {
                return None;
            }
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
        assert_eq!(ALLOWLIST.len(), 56);
        assert!(
            ALLOWLIST.windows(2).all(|w| w[0] < w[1]),
            "ALLOWLIST must be strictly sorted and unique for binary_search"
        );
        assert!(ALLOWLIST.iter().all(|h| {
            h.len() == 16 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        }));
        assert_eq!(EXCLUDED_SHADERS.len(), 30);
        assert!(
            EXCLUDED_SHADERS.windows(2).all(|w| w[0] < w[1]),
            "EXCLUDED_SHADERS must be strictly sorted and unique for binary_search"
        );
        for &h in &ALLOWLIST {
            let val = u64::from_str_radix(h, 16).expect("valid 16-hex prefix");
            assert!(
                EXCLUDED_SHADERS.binary_search(&val).is_err(),
                "{h} overlaps EXCLUDED_SHADERS"
            );
        }
        assert!(
            ALLOWLIST.binary_search(&"193dfd6c2b0480dd").is_err(),
            "TAAU prepass 193dfd6c2b0480dd must stay out of ALLOWLIST until FP16 precision is verified"
        );
        for temporal_or_shadow in [
            "0af6bb55602abf70",
            "52f01bcb9deb1536",
            "6aa2a48a0edcbc3a",
            "e2a55bc9fd02a4ef",
            "fa229615e5c05580",
        ] {
            assert!(
                ALLOWLIST.binary_search(&temporal_or_shadow).is_err(),
                "{temporal_or_shadow} must stay out of ALLOWLIST"
            );
            assert!(
                is_excluded(temporal_or_shadow),
                "{temporal_or_shadow} must be in EXCLUDED_SHADERS"
            );
            assert_eq!(
                match_policy(&parse_policy(Some("1")), temporal_or_shadow),
                None,
                "{temporal_or_shadow} must be rejected by Allowlist policy"
            );
        }
        for &excluded in EXCLUDED_SHADERS {
            let hex = format!("{excluded:016x}");
            assert!(
                ALLOWLIST.binary_search(&hex.as_str()).is_err(),
                "{hex} must never appear in selective CS allowlist"
            );
            assert!(is_excluded(&hex), "{hex} must be rejected by is_excluded");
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
            match_policy(&parse_policy(Some("1")), "02824924f51520f70000"),
            Some((true, true))
        );
        assert_eq!(
            match_policy(&parse_policy(Some("f16")), "02824924f51520f70000"),
            Some((true, false))
        );
        assert_eq!(
            match_policy(&parse_policy(Some("w32")), "02824924f51520f70000"),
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
