//! `BAREMETAL_SELECTIVE_F16_W32` (opt-in, default off): enable `Options::native_f16`
//! (`#708`, 2x Apple9 FP16 ALU) and/or `Options::native_wave32` (`#942`, wave32 occupancy)
//! selectively without touching `Vs`/`Ms`/`Gs` geometry stages, shadow-tile, HiZ, TAAU,
//! exposure, light-cluster, or water-tile shaders.
//!
//! Supported values:
//! - `0` / `off` / `false` / unset: off (bit-exact default).
//! - `1` / `on` / `all`: 56-shader heavy `HwStage::Cs` allowlist (`native_f16 + native_wave32`).
//! - `f16` / `w32`: same 56-shader CS allowlist with only `native_f16` or `native_wave32`.
//! - `denylist_cs`: all `HwStage::Cs` shaders outside [`EXCLUDED_SHADERS`] (`native_f16 + native_wave32`).
//! - `denylist_cs_w32`: all `HwStage::Cs` shaders outside [`EXCLUDED_SHADERS`] (`native_wave32` only,
//!   keeping shadow/water/sky/foliage compute math in FP32 while still gaining Apple9 wave32 occupancy).
//! - `denylist_cs_ps`: downgraded with a warning to `denylist_cs` (blanket PS `native_f16` flushes
//!   skin/SSS subnormals under `HOST_DAZ=1` causing chalky-white skin and invalidates linked PS caches);
//!   use `denylist_cs_ps_unsafe` only for explicit PS FP16 bisection.
//! - comma-separated hex prefixes (`[f16:|w32:|both:]<hex>`): custom CS-only override list.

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

/// Safety denylist of 33 TAAU (incl. `193dfd6c2b0480dd`), motion-vector temporal reprojection,
/// GI/contact-shadow, Wave64 lockstep lighting, HiZ/occlusion-cull, 80x45/160x90 shadow-tile,
/// targetless light-cluster PS (`4273011b11446435`, `5ad3a82b1c3cc63a`, `c3f65a5eb6b8cbb3`),
/// exposure, water-tile, exact-RCP, irradiance-cache, ambient, and sensitive shaders that must
/// never receive selective `native_f16`/`native_wave32` (strictly sorted `u64` prefix).
const EXCLUDED_SHADERS: &[u64] = &[
    0x00fa_e014_69d3_945d,
    0x0af6_bb55_602a_bf70,
    0x193d_fd6c_2b04_80dd,
    0x2412_6c14_dc76_19b0,
    0x24da_8a76_ee9d_2bda,
    0x2843_d1ad_7bad_2a96,
    0x2dc6_0219_2abf_6288,
    0x34fb_51b8_a031_2e82,
    0x4273_011b_1144_6435,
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
    0xc3f6_5a5e_b6b8_cbb3,
    0xc778_56cb_c8c1_e306,
    0xd3ff_7163_3430_b06d,
    0xe2a5_5bc9_fd02_a4ef,
    0xed24_3aef_3f38_2fa4,
    0xf444_73eb_e75e_0047,
    0xf5d1_0cde_7433_3782,
    0xfa22_9615_e5c0_5580,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerStage {
    Cs,
    Ps,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Policy {
    Off,
    Allowlist { f16: bool, w32: bool },
    Denylist { f16: bool, w32: bool, include_ps: bool, downgraded_ps: bool },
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
    if raw.eq_ignore_ascii_case("denylist_cs") {
        return Policy::Denylist { f16: true, w32: true, include_ps: false, downgraded_ps: false };
    }
    if raw.eq_ignore_ascii_case("denylist_cs_w32") {
        return Policy::Denylist { f16: false, w32: true, include_ps: false, downgraded_ps: false };
    }
    if raw.eq_ignore_ascii_case("denylist_cs_ps") {
        // Guardrail: blanket PS `native_f16` causes chalky-white skin under DAZ/SSS and misses
        // warm linked mesh+pixel caches; isolate PS and downgrade to CS-only unless explicitly unsafe.
        return Policy::Denylist { f16: true, w32: true, include_ps: false, downgraded_ps: true };
    }
    if raw.eq_ignore_ascii_case("denylist_cs_ps_unsafe") {
        return Policy::Denylist { f16: true, w32: true, include_ps: true, downgraded_ps: false };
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
            Policy::Denylist { f16, w32, include_ps, downgraded_ps } => {
                if *downgraded_ps {
                    tracing::warn!(
                        f16,
                        w32,
                        excluded = EXCLUDED_SHADERS.len(),
                        "BAREMETAL_SELECTIVE_F16_W32=denylist_cs_ps downgraded to CS-only (PS native_f16 causes chalky skin under HOST_DAZ; use denylist_cs_ps_unsafe only for bisection)"
                    );
                } else {
                    tracing::info!(
                        f16,
                        w32,
                        include_ps,
                        excluded = EXCLUDED_SHADERS.len(),
                        "BAREMETAL_SELECTIVE_F16_W32: denylist ISA mode active"
                    );
                }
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

/// Fail-closed stage classifier: returns `Some(Cs)` iff every native program in `container` is
/// `HwStage::Cs`, `Some(Ps)` iff every native program is `HwStage::Ps`, else `None` (never
/// matches `Vs`/`Ms`/`Gs`/`Hs`/`Ds` or mixed/malformed containers).
fn container_stage(container: &[u8]) -> Option<ContainerStage> {
    use baremetal_shader::{Container, FourCC, HwStage};
    let c = Container::parse(container).ok()?;
    let part = c.part(FourCC::DXIL).or_else(|| c.part(FourCC::ACCC))?;
    let programs = baremetal_shader::native_programs(part.data).ok()?;
    let first = programs.first()?.stage;
    if !programs.iter().all(|p| p.stage == first) {
        return None;
    }
    match first {
        HwStage::Cs => Some(ContainerStage::Cs),
        HwStage::Ps => Some(ContainerStage::Ps),
        _ => None,
    }
}

#[cfg(all(test, target_os = "macos"))]
fn is_compute_container(container: &[u8]) -> bool {
    container_stage(container) == Some(ContainerStage::Cs)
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

fn match_policy_for_stage(
    policy: &Policy,
    hash: &str,
    stage: ContainerStage,
) -> Option<(bool, bool)> {
    match policy {
        Policy::Off => None,
        Policy::Allowlist { f16, w32 } => {
            if stage != ContainerStage::Cs || is_excluded(hash) {
                return None;
            }
            let prefix = hash.get(..16)?;
            ALLOWLIST.binary_search(&prefix).ok().map(|_| (*f16, *w32))
        }
        Policy::Denylist { f16, w32, include_ps, .. } => {
            if is_excluded(hash) {
                return None;
            }
            match stage {
                ContainerStage::Cs => Some((*f16, *w32)),
                // Metal PS already runs at native SIMD width and `native_wave32` is CS-only.
                ContainerStage::Ps if *include_ps && *f16 => Some((true, false)),
                ContainerStage::Ps => None,
            }
        }
        Policy::Custom(entries) => {
            if stage != ContainerStage::Cs {
                return None;
            }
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

#[cfg(test)]
fn match_policy(policy: &Policy, hash: &str) -> Option<(bool, bool)> {
    match_policy_for_stage(policy, hash, ContainerStage::Cs)
}

fn configure_with(policy: &Policy, container: &[u8], mut options: Options) -> Options {
    if matches!(policy, Policy::Off) {
        return options;
    }
    let Some(stage) = container_stage(container) else {
        return options;
    };
    let hash = blake3::hash(container).to_hex();
    let Some((want_f16, want_w32)) = match_policy_for_stage(policy, hash.as_str(), stage) else {
        return options;
    };
    if want_f16 {
        options.native_f16 = true;
    }
    if want_w32 {
        options.native_wave32 = true;
    }
    options
}

/// Applies selective per-shader `native_f16` / `native_wave32` overrides when
/// `BAREMETAL_SELECTIVE_F16_W32` is active and `container` matches the active stage policy.
/// Runs inside `shaders::fenced_options` and `pipeline::linked_options` so prewarm,
/// `cached_with`, linked PS, and live translation share isolated cache keys while leaving
/// `Vs`/`Ms`/`Gs` untouched.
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
        assert_eq!(EXCLUDED_SHADERS.len(), 33);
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
        for protected in [
            "0af6bb55602abf70",
            "193dfd6c2b0480dd", // TAAU prepass
            "4273011b11446435", // targetless light-cluster PS
            "52f01bcb9deb1536",
            "5ad3a82b1c3cc63a", // targetless light-cluster PS
            "6aa2a48a0edcbc3a",
            "c3f65a5eb6b8cbb3", // targetless light-cluster PS
            "e2a55bc9fd02a4ef",
            "fa229615e5c05580",
        ] {
            assert!(
                ALLOWLIST.binary_search(&protected).is_err(),
                "{protected} must stay out of ALLOWLIST"
            );
            assert!(
                is_excluded(protected),
                "{protected} must be in EXCLUDED_SHADERS"
            );
            assert_eq!(
                match_policy(&parse_policy(Some("1")), protected),
                None,
                "{protected} must be rejected by Allowlist policy"
            );
            assert_eq!(
                match_policy_for_stage(&parse_policy(Some("denylist_cs")), protected, ContainerStage::Cs),
                None,
                "{protected} must be rejected by denylist_cs"
            );
            assert_eq!(
                match_policy_for_stage(&parse_policy(Some("denylist_cs_ps")), protected, ContainerStage::Cs),
                None,
                "{protected} must be rejected by denylist_cs_ps (CS)"
            );
            assert_eq!(
                match_policy_for_stage(&parse_policy(Some("denylist_cs_ps")), protected, ContainerStage::Ps),
                None,
                "{protected} must be rejected by denylist_cs_ps (PS)"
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
            parse_policy(Some("denylist_cs")),
            Policy::Denylist { f16: true, w32: true, include_ps: false, downgraded_ps: false }
        );
        assert_eq!(
            parse_policy(Some("denylist_cs_w32")),
            Policy::Denylist { f16: false, w32: true, include_ps: false, downgraded_ps: false }
        );
        assert_eq!(
            parse_policy(Some("DENYLIST_CS_PS")),
            Policy::Denylist { f16: true, w32: true, include_ps: false, downgraded_ps: true }
        );
        assert_eq!(
            parse_policy(Some("DENYLIST_CS_PS_UNSAFE")),
            Policy::Denylist { f16: true, w32: true, include_ps: true, downgraded_ps: false }
        );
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
        let gfx_bytes: Vec<u8> = [0xBF81_0000u32]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let mut gfx_meta = [0u8; 0x10];
        gfx_meta[12] = 0x40;
        let ps = baremetal_shader::emit::graphics::container(
            baremetal_shader::native::HwStage::Ps,
            &gfx_bytes,
            &gfx_meta,
        )
        .unwrap();
        let vs = baremetal_shader::emit::graphics::container(
            baremetal_shader::native::HwStage::Vs,
            &gfx_bytes,
            &gfx_meta,
        )
        .unwrap();

        assert!(is_compute_container(&cs_a));
        assert!(is_compute_container(&cs_b));
        assert!(!is_compute_container(&ps), "pixel container must fail CS stage gate");
        assert_eq!(container_stage(&ps), Some(ContainerStage::Ps));
        assert_eq!(container_stage(&vs), None, "vertex container must never match CS/PS");
        assert!(!is_compute_container(b"malformed"));

        let hash_cs_a = blake3::hash(&cs_a).to_hex()[..16].to_owned();
        let hash_ps = blake3::hash(&ps).to_hex()[..16].to_owned();
        let base = Options::default();

        // Allowlist matching ("1" mode stays bit-exact: 56-CS allowlist only, PS untouched).
        assert_eq!(
            match_policy(&parse_policy(Some("1")), "02824924f51520f70000"),
            Some((true, true))
        );
        assert_eq!(
            match_policy_for_stage(&parse_policy(Some("1")), "02824924f51520f70000", ContainerStage::Ps),
            None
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

        // `denylist_cs`: enables CS outside denylist, leaves PS & VS untouched.
        let p_deny_cs = parse_policy(Some("denylist_cs"));
        let o_dcs_cs = configure_with(&p_deny_cs, &cs_a, base);
        assert!(o_dcs_cs.native_f16 && o_dcs_cs.native_wave32);
        let o_dcs_ps = configure_with(&p_deny_cs, &ps, base);
        assert!(!o_dcs_ps.native_f16 && !o_dcs_ps.native_wave32, "denylist_cs must leave PS untouched");
        let o_dcs_vs = configure_with(&p_deny_cs, &vs, base);
        assert!(!o_dcs_vs.native_f16 && !o_dcs_vs.native_wave32, "denylist_cs must leave VS untouched");

        // `denylist_cs_w32`: enables w32-only on CS (FP32 preserved), leaves PS & VS untouched.
        let p_deny_cs_w32 = parse_policy(Some("denylist_cs_w32"));
        let o_w32_cs = configure_with(&p_deny_cs_w32, &cs_a, base);
        assert!(!o_w32_cs.native_f16 && o_w32_cs.native_wave32, "denylist_cs_w32 must keep CS FP32");
        let o_w32_ps = configure_with(&p_deny_cs_w32, &ps, base);
        assert!(!o_w32_ps.native_f16 && !o_w32_ps.native_wave32, "denylist_cs_w32 must leave PS untouched");

        // `denylist_cs_ps`: guardrail downgrades to CS-only so blanket PS FP16 never causes chalky skin.
        let p_deny_cs_ps_safe = parse_policy(Some("denylist_cs_ps"));
        let o_safe_cs = configure_with(&p_deny_cs_ps_safe, &cs_a, base);
        assert!(o_safe_cs.native_f16 && o_safe_cs.native_wave32);
        let o_safe_ps = configure_with(&p_deny_cs_ps_safe, &ps, base);
        assert!(
            !o_safe_ps.native_f16 && !o_safe_ps.native_wave32,
            "denylist_cs_ps must downgrade and keep PS FP32 untouched"
        );

        // `denylist_cs_ps_unsafe`: explicit bisection opt-in enables f16+w32 on CS, f16-only on PS, leaves VS untouched.
        let p_deny_cs_ps = parse_policy(Some("denylist_cs_ps_unsafe"));
        let o_dcsp_cs = configure_with(&p_deny_cs_ps, &cs_a, base);
        assert!(o_dcsp_cs.native_f16 && o_dcsp_cs.native_wave32);
        let o_dcsp_ps = configure_with(&p_deny_cs_ps, &ps, base);
        assert!(
            o_dcsp_ps.native_f16 && !o_dcsp_ps.native_wave32,
            "denylist_cs_ps_unsafe must enable native_f16 only (not native_wave32) on PS"
        );
        let o_dcsp_vs = configure_with(&p_deny_cs_ps, &vs, base);
        assert!(!o_dcsp_vs.native_f16 && !o_dcsp_vs.native_wave32, "denylist_cs_ps_unsafe must never touch VS");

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
        assert!(!o_ps.native_f16 && !o_ps.native_wave32, "Custom mode must leave PS untouched");

        // Cache-key isolation via `shaders::cache_settings_key`: changes ONLY for matched stage/policy.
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
        assert_eq!(opt_key_ps, base_key_ps, "PS must keep exact baseline cache key under custom CS policy");

        TEST_POLICY.with(|c| *c.borrow_mut() = Some(p_deny_cs_ps));
        let ps_key_deny = super::super::shaders::cache_settings_key(&ps, base);
        assert_ne!(ps_key_deny, base_key_ps, "denylist_cs_ps must isolate PS cache key");
        assert!(ps_key_deny.contains("native_f16: true") && ps_key_deny.contains("native_wave32: false"));

        // Linked mesh+pixel path: `denylist_cs_ps` enables `native_f16` on linked PS only,
        // keeps `mesh_options` untouched (`HwStage::Ms` never gets `native_f16`), and isolates
        // `linked_settings` cleanly from baseline while keeping depth-only (None) untouched.
        let (linked_ms_on, linked_ps_on) = crate::pipeline::linked_options(Some(&ps));
        assert!(
            !linked_ms_on.native_f16 && !linked_ms_on.native_wave32,
            "linked_options must keep mesh_options untouched under denylist_cs_ps"
        );
        assert!(
            linked_ps_on.native_f16 && !linked_ps_on.native_wave32,
            "linked_options must enable native_f16 (only) on linked PS under denylist_cs_ps"
        );
        let (linked_ms_depth, linked_ps_depth) = crate::pipeline::linked_options(None);
        assert_eq!(linked_ms_depth, linked_ps_depth);
        assert!(!linked_ms_depth.native_f16 && !linked_ms_depth.native_wave32);

        let linked_key_on = crate::pipeline::linked_settings(&linked_ms_on, &linked_ps_on, true);
        let linked_key_base = crate::pipeline::linked_settings(&linked_ms_on, &linked_ms_on, true);
        assert_ne!(linked_key_on, linked_key_base, "linked PS native_f16 must isolate linked cache key");
        assert!(linked_key_on.contains(";mesh="), "asymmetric mesh/pixel options must encode mesh options");

        // Under `denylist_cs`, linked PS stays identical to baseline (`mesh_options == pixel_options`).
        TEST_POLICY.with(|c| *c.borrow_mut() = Some(p_deny_cs));
        let (linked_ms_dcs, linked_ps_dcs) = crate::pipeline::linked_options(Some(&ps));
        assert_eq!(linked_ms_dcs, linked_ps_dcs);
        assert_eq!(
            crate::pipeline::linked_settings(&linked_ms_dcs, &linked_ps_dcs, true),
            linked_key_base,
            "denylist_cs must keep linked mesh+pixel cache key bit-identical to baseline"
        );
    }
}
