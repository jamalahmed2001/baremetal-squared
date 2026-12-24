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
//! - `denylist_cs+cs_f16_exclude:<hex>,...`: `denylist_cs` with the listed CS hex prefixes
//!   downgraded from `(f16=true, w32=true)` to `(f16=false, w32=true)` (all PS remain 100% FP32).
//! - `denylist_cs_w32`: all `HwStage::Cs` shaders outside [`EXCLUDED_SHADERS`] (`native_wave32` only,
//!   keeping shadow/water/sky/foliage compute math in FP32 while still gaining Apple9 wave32 occupancy).
//! - `denylist_cs_ps`: downgraded with a warning to `denylist_cs` (blanket PS `native_f16` flushes
//!   skin/SSS subnormals under `HOST_DAZ=1` causing chalky-white skin and invalidates linked PS caches);
//!   use `denylist_cs_ps_unsafe` only for explicit PS FP16 bisection.
//! - `denylist_cs_ps_safe`: `denylist_cs` on `HwStage::Cs` + `native_f16` on `HwStage::Ps` excluding
//!   both [`EXCLUDED_SHADERS`] and the curated [`PS_EXCLUDED_SHADERS`] skin/SSS/lighting/tonemap list.
//! - PS bisection selectors (CS stays on `denylist_cs`; composable with `+ps_exclude:<hex>,...`):
//!   - `denylist_cs_ps_range:<lo>..<hi>` (`0 <= lo < hi <= 100` uniform percentile buckets of PS hash).
//!   - `denylist_cs_ps_hex:<lo>..<hi>` (hex prefix range, e.g. `00..80`, `45..46`, `8..` for `[0x8000.., u64::MAX]`).
//!   - `ps_half:lo` / `ps_half:hi` (shorthand for `denylist_cs_ps_range:0..50` / `50..100`).
//!   - `ps_exclude:<hex>,<hex>` (`denylist_cs_ps_unsafe` minus the listed PS hex prefixes).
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

/// Safety denylist of 38 TAAU (incl. `193dfd6c2b0480dd`), motion-vector temporal reprojection
/// (incl. indirect RT/temporal siblings `67662685792cf604`, `caa50df725bcb2cb`, and their Wave64
/// record writer `eee76bf6265f33bb`), GI/contact-shadow, Wave64 lockstep lighting,
/// HiZ/occlusion-cull, 80x45/160x90 shadow-tile (incl. pass-mates `480754097ff9218f`,
/// `7cc5d7e661a1d86f`), targetless light-cluster PS (`4273011b11446435`, `5ad3a82b1c3cc63a`,
/// `c3f65a5eb6b8cbb3`), exposure, water-tile, exact-RCP, irradiance-cache, ambient, and sensitive
/// shaders that must never receive selective `native_f16`/`native_wave32` (strictly sorted `u64`
/// prefix).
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
    0x4807_5409_7ff9_218f,
    0x52f0_1bcb_9deb_1536,
    0x5463_00fd_7f19_7dfe,
    0x5833_c0c2_0c5b_ec9b,
    0x5ad3_a82b_1c3c_c63a,
    0x6556_06bd_e02c_fb00,
    0x6766_2685_792c_f604,
    0x6aa2_a48a_0edc_bc3a,
    0x6fad_2980_c277_4c90,
    0x708c_bba8_8ee4_354b,
    0x7099_a57f_ded1_4261,
    0x7642_806b_b14d_b28e,
    0x7cc5_d7e6_61a1_d86f,
    0x7df5_467e_5cf1_a7d5,
    0x922e_1d0e_e1e1_9a85,
    0xb47f_609d_97a8_c806,
    0xb5c1_5e48_df87_9c61,
    0xbbda_a979_5ee2_89a6,
    0xbe6c_e5d8_49d5_1127,
    0xc3f6_5a5e_b6b8_cbb3,
    0xc778_56cb_c8c1_e306,
    0xcaa5_0df7_25bc_b2cb,
    0xd3ff_7163_3430_b06d,
    0xe2a5_5bc9_fd02_a4ef,
    0xed24_3aef_3f38_2fa4,
    0xeee7_6bf6_265f_33bb,
    0xf444_73eb_e75e_0047,
    0xf5d1_0cde_7433_3782,
    0xfa22_9615_e5c0_5580,
];

/// Curated pixel-shader FP16 safety denylist (`denylist_cs_ps_safe`): character/ped skin & cloth
/// G-buffer material passes (`textures/bake.rs`), 1x/frame fullscreen deferred lighting/SSS/sky
/// passes, and HUD/compositor/tonemap passes whose FP16 subnormals flush under `HOST_DAZ=1`
/// (chalky-white skin on frame 4500 seaplane cockpit) or overflow HDR/UI precision.
/// Strictly sorted `u64` 16-hex BLAKE3 container prefixes, disjoint from [`EXCLUDED_SHADERS`].
const PS_EXCLUDED_SHADERS: &[u64] = &[
    0x08b1_3945_0415_cc8f, // 10.4 KB heavy material/character PS (~10x/frame)
    0x111c_1918_f261_46c4, // ped/character skin & cloth G-buffer material PS (`textures/bake.rs`)
    0x456f_02b5_2910_aabc, // 1x/frame fullscreen lighting/sky/SSS PS (`vertex e732a8b4bea4c0dd`)
    0x6318_f669_e4f1_7d65, // 1x/frame 6.3 KB fullscreen lighting/SSS/post PS (`vertex 7affbd5bbaa830f3`)
    0x87e1_b24c_2ba5_f304, // 1x/frame 21.6 KB fullscreen deferred lighting/SSS PS (`vertex dea09b0bb4ee04b3`)
    0xa30d_2697_f0a0_f0b7, // ped/character skin & cloth G-buffer material PS (`textures/bake.rs`)
    0xedc1_cad8_ffb7_9bc9, // HUD/compositor/tonemap UI PS (`vertex 58d926085fca4999`)
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerStage {
    Cs,
    Ps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PsRange {
    /// Every non-excluded PS hash.
    All,
    /// Uniform percentile buckets `[lo, hi)` over the 64-bit hash space (`0 <= lo < hi <= 100`).
    Percent(u8, u8),
    /// Inclusive 64-bit hash-prefix interval `[lo, hi_inclusive]` for sub-1% bisection.
    HexBounds { lo: u64, hi_inclusive: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PsPolicy {
    cs_f16: bool,
    use_ps_denylist: bool,
    range: PsRange,
    extra_exclude: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Policy {
    Off,
    Allowlist { f16: bool, w32: bool },
    Denylist { f16: bool, w32: bool, include_ps: bool, downgraded_ps: bool },
    /// CS uses `denylist_cs` (`f16+w32` outside `EXCLUDED_SHADERS`), downgrading listed CS hash
    /// prefixes to `(f16=false, w32=true)`; all PS remain untouched (100% FP32).
    DenylistCsF16Exclude(Vec<String>),
    /// CS uses `denylist_cs` (`f16+w32` outside `EXCLUDED_SHADERS`); PS uses `native_f16`
    /// gated by [`PsPolicy`] (safe denylist and/or binary-search bisection selector).
    DenylistPs(PsPolicy),
    Custom(Vec<(String, bool, bool)>),
}

fn parse_hex_prefix_list(raw: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if !(8..=64).contains(&tok.len()) || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        out.push(tok.to_ascii_lowercase());
    }
    (!out.is_empty()).then_some(out)
}

fn parse_hex_bound(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() || s.len() > 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let val = u64::from_str_radix(s, 16).ok()?;
    let shift = (16 - s.len()) * 4;
    Some(val << shift)
}

fn parse_ps_range_percent(spec: &str) -> Option<PsRange> {
    let (lo_s, hi_s) = spec.split_once("..")?;
    let lo: u8 = lo_s.trim().parse().ok()?;
    let hi: u8 = hi_s.trim().parse().ok()?;
    (lo < hi && hi <= 100).then_some(PsRange::Percent(lo, hi))
}

fn parse_ps_range_hex(spec: &str) -> Option<PsRange> {
    let (lo_s, hi_s) = spec.split_once("..")?;
    let lo = if lo_s.trim().is_empty() {
        0
    } else {
        parse_hex_bound(lo_s)?
    };
    let hi_inclusive = if hi_s.trim().is_empty() {
        u64::MAX
    } else {
        let hi_excl = parse_hex_bound(hi_s)?;
        hi_excl.checked_sub(1)?
    };
    (lo <= hi_inclusive).then_some(PsRange::HexBounds { lo, hi_inclusive })
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then(|| &s[prefix.len()..])
}

fn parse_ps_policy(raw: &str) -> Option<Policy> {
    let (base, extra_exclude) = if let Some((b, rest)) = raw.split_once('+') {
        let ex_raw = strip_prefix_ignore_ascii_case(rest.trim(), "ps_exclude:")?;
        (b.trim(), parse_hex_prefix_list(ex_raw)?)
    } else {
        (raw, Vec::new())
    };
    if base.eq_ignore_ascii_case("denylist_cs_w32_ps_safe") {
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: false,
            use_ps_denylist: true,
            range: PsRange::All,
            extra_exclude,
        }));
    }
    if base.eq_ignore_ascii_case("denylist_cs_ps_safe") {
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: true,
            use_ps_denylist: true,
            range: PsRange::All,
            extra_exclude,
        }));
    }
    if base.eq_ignore_ascii_case("denylist_cs_ps_unsafe") && !extra_exclude.is_empty() {
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: true,
            use_ps_denylist: false,
            range: PsRange::All,
            extra_exclude,
        }));
    }
    if let Some(spec) = strip_prefix_ignore_ascii_case(base, "denylist_cs_ps_range:") {
        let range = parse_ps_range_percent(spec)?;
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: true,
            use_ps_denylist: false,
            range,
            extra_exclude,
        }));
    }
    if let Some(spec) = strip_prefix_ignore_ascii_case(base, "denylist_cs_ps_hex:") {
        let range = parse_ps_range_hex(spec)?;
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: true,
            use_ps_denylist: false,
            range,
            extra_exclude,
        }));
    }
    if let Some(half) = strip_prefix_ignore_ascii_case(base, "ps_half:") {
        let range = if half.trim().eq_ignore_ascii_case("lo") {
            PsRange::Percent(0, 50)
        } else if half.trim().eq_ignore_ascii_case("hi") {
            PsRange::Percent(50, 100)
        } else {
            return None;
        };
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: true,
            use_ps_denylist: false,
            range,
            extra_exclude,
        }));
    }
    if extra_exclude.is_empty()
        && let Some(ex_raw) = strip_prefix_ignore_ascii_case(base, "ps_exclude:")
    {
        return Some(Policy::DenylistPs(PsPolicy {
            cs_f16: true,
            use_ps_denylist: false,
            range: PsRange::All,
            extra_exclude: parse_hex_prefix_list(ex_raw)?,
        }));
    }
    None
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
    if let Some((base, rest)) = raw.split_once('+')
        && base.trim().eq_ignore_ascii_case("denylist_cs")
    {
        return strip_prefix_ignore_ascii_case(rest.trim(), "cs_f16_exclude:")
            .and_then(parse_hex_prefix_list)
            .map_or(Policy::Off, Policy::DenylistCsF16Exclude);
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
    if let Some(p) = parse_ps_policy(raw) {
        return p;
    }
    // Fail closed on malformed PS selector syntax so a typo never falls through to Custom.
    if strip_prefix_ignore_ascii_case(raw, "denylist_cs_ps").is_some()
        || strip_prefix_ignore_ascii_case(raw, "denylist_cs_w32_ps").is_some()
        || strip_prefix_ignore_ascii_case(raw, "ps_half:").is_some()
        || strip_prefix_ignore_ascii_case(raw, "ps_exclude:").is_some()
    {
        return Policy::Off;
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
            Policy::DenylistCsF16Exclude(cs_f16_exclude) => {
                tracing::info!(
                    excluded = EXCLUDED_SHADERS.len(),
                    cs_f16_excluded = cs_f16_exclude.len(),
                    "BAREMETAL_SELECTIVE_F16_W32: denylist_cs+cs_f16_exclude ISA mode active"
                );
            }
            Policy::DenylistPs(ps) => {
                tracing::info!(
                    cs_f16 = ps.cs_f16,
                    use_ps_denylist = ps.use_ps_denylist,
                    range = ?ps.range,
                    excluded = EXCLUDED_SHADERS.len(),
                    ps_excluded = if ps.use_ps_denylist { PS_EXCLUDED_SHADERS.len() } else { 0 },
                    extra_ps_excluded = ps.extra_exclude.len(),
                    "BAREMETAL_SELECTIVE_F16_W32: selective CS+PS denylist/bisection ISA mode active"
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

fn parse_hash_prefix_u64(hash: &str) -> Option<u64> {
    let prefix = hash.get(..16)?;
    u64::from_str_radix(prefix, 16).ok()
}

fn is_excluded(hash: &str) -> bool {
    parse_hash_prefix_u64(hash).is_some_and(|val| EXCLUDED_SHADERS.binary_search(&val).is_ok())
}

fn is_ps_excluded(hash: &str) -> bool {
    parse_hash_prefix_u64(hash).is_some_and(|val| PS_EXCLUDED_SHADERS.binary_search(&val).is_ok())
}

fn hash_in_ps_range(hash: &str, range: PsRange) -> bool {
    match range {
        PsRange::All => true,
        PsRange::Percent(lo, hi) => {
            let Some(val) = parse_hash_prefix_u64(hash) else {
                return false;
            };
            let bucket = ((u128::from(val) * 100) >> 64) as u8;
            bucket >= lo && bucket < hi
        }
        PsRange::HexBounds { lo, hi_inclusive } => {
            parse_hash_prefix_u64(hash).is_some_and(|val| val >= lo && val <= hi_inclusive)
        }
    }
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
        Policy::DenylistCsF16Exclude(cs_f16_exclude) => {
            if is_excluded(hash) || stage != ContainerStage::Cs {
                return None;
            }
            let f16 = !cs_f16_exclude
                .iter()
                .any(|prefix| hash.starts_with(prefix.as_str()));
            Some((f16, true))
        }
        Policy::DenylistPs(ps) => {
            if is_excluded(hash) {
                return None;
            }
            match stage {
                ContainerStage::Cs => Some((ps.cs_f16, true)),
                ContainerStage::Ps => {
                    if ps.use_ps_denylist && is_ps_excluded(hash) {
                        return None;
                    }
                    if ps
                        .extra_exclude
                        .iter()
                        .any(|prefix| hash.starts_with(prefix.as_str()))
                    {
                        return None;
                    }
                    hash_in_ps_range(hash, ps.range).then_some((true, false))
                }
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
        assert_eq!(EXCLUDED_SHADERS.len(), 38);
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
            "480754097ff9218f", // shadow-tile/temporal pass-mate of 6aa2a48a + 708cbba8
            "52f01bcb9deb1536",
            "5ad3a82b1c3cc63a", // targetless light-cluster PS
            "67662685792cf604", // indirect RT/temporal-reproj sibling of 0af6bb55 + 52f01bcb
            "6aa2a48a0edcbc3a",
            "7cc5d7e661a1d86f", // shadow-tile/temporal pass-mate of 6aa2a48a + 708cbba8
            "c3f65a5eb6b8cbb3", // targetless light-cluster PS
            "caa50df725bcb2cb", // indirect RT/temporal-reproj sibling of 0af6bb55 + 52f01bcb
            "e2a55bc9fd02a4ef",
            "eee76bf6265f33bb", // Wave64 indirect-dispatch record writer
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

        // `denylist_cs_ps_safe`: enables f16+w32 on CS, f16-only on non-excluded PS, leaves VS untouched.
        let p_safe = parse_policy(Some("denylist_cs_ps_safe"));
        let o_sp_cs = configure_with(&p_safe, &cs_a, base);
        assert!(o_sp_cs.native_f16 && o_sp_cs.native_wave32);
        let o_sp_ps = configure_with(&p_safe, &ps, base);
        assert!(
            o_sp_ps.native_f16 && !o_sp_ps.native_wave32,
            "denylist_cs_ps_safe must enable native_f16 only on non-excluded PS"
        );
        let o_sp_vs = configure_with(&p_safe, &vs, base);
        assert!(!o_sp_vs.native_f16 && !o_sp_vs.native_wave32);

        // Composable `+ps_exclude:<hash_ps>` disables FP16 on that exact PS container while keeping CS active.
        let p_safe_ex = parse_policy(Some(&format!("denylist_cs_ps_safe+ps_exclude:{hash_ps}")));
        let o_ex_cs = configure_with(&p_safe_ex, &cs_a, base);
        assert!(o_ex_cs.native_f16 && o_ex_cs.native_wave32);
        let o_ex_ps = configure_with(&p_safe_ex, &ps, base);
        assert!(
            !o_ex_ps.native_f16 && !o_ex_ps.native_wave32,
            "+ps_exclude must exclude the named PS hash while leaving CS enabled"
        );
    }

    #[test]
    fn ps_excluded_denylist_is_sorted_unique_and_disjoint() {
        assert!(!PS_EXCLUDED_SHADERS.is_empty());
        assert!(
            PS_EXCLUDED_SHADERS.windows(2).all(|w| w[0] < w[1]),
            "PS_EXCLUDED_SHADERS must be strictly sorted and unique for binary_search"
        );
        let p_safe = parse_policy(Some("denylist_cs_ps_safe"));
        for &h in PS_EXCLUDED_SHADERS {
            assert!(
                EXCLUDED_SHADERS.binary_search(&h).is_err(),
                "{h:016x} must not duplicate EXCLUDED_SHADERS"
            );
            let hex = format!("{h:016x}");
            assert!(
                ALLOWLIST.binary_search(&hex.as_str()).is_err(),
                "{hex} must not appear in CS ALLOWLIST"
            );
            assert!(is_ps_excluded(&hex));
            assert_eq!(
                match_policy_for_stage(&p_safe, &hex, ContainerStage::Ps),
                None,
                "denylist_cs_ps_safe must exclude {hex} on PS"
            );
            assert_eq!(
                match_policy_for_stage(&p_safe, &hex, ContainerStage::Cs),
                Some((true, true)),
                "PS_EXCLUDED_SHADERS must only block PS, not CS"
            );
        }
        // Global EXCLUDED_SHADERS (e.g. targetless light-cluster PS) remain blocked on both stages.
        for global in ["4273011b11446435", "5ad3a82b1c3cc63a", "c3f65a5eb6b8cbb3", "193dfd6c2b0480dd"] {
            assert_eq!(match_policy_for_stage(&p_safe, global, ContainerStage::Ps), None);
            assert_eq!(match_policy_for_stage(&p_safe, global, ContainerStage::Cs), None);
        }
        // Non-excluded G-buffer/foliage PS (e.g. fef8be53b868d7db, 2d0cace65bc05bb2) receives PS FP16.
        for safe_ps in ["fef8be53b868d7db0000", "2d0cace65bc05bb20000", "62306a1922b106e80000"] {
            assert_eq!(
                match_policy_for_stage(&p_safe, safe_ps, ContainerStage::Ps),
                Some((true, false)),
                "denylist_cs_ps_safe must enable native_f16 (only) on safe PS {safe_ps}"
            );
        }
    }

    #[test]
    fn ps_bisection_selectors_partition_cleanly_and_fail_closed() {
        let lo = parse_policy(Some("denylist_cs_ps_range:0..50"));
        let hi = parse_policy(Some("denylist_cs_ps_range:50..100"));
        assert_eq!(parse_policy(Some("ps_half:lo")), lo);
        assert_eq!(parse_policy(Some("PS_HALF:HI")), hi);

        // Exact disjoint 100% partition across diverse hashes including boundary extremes.
        let samples = [
            "0000000000000000",
            "08b139450415cc8f",
            "2d0cace65bc05bb2",
            "456f02b52910aabc",
            "7fffffffffffffff",
            "8000000000000000",
            "87e1b24c2ba5f304",
            "fef8be53b868d7db",
            "ffffffffffffffff",
        ];
        let mut lo_hits = 0usize;
        let mut hi_hits = 0usize;
        for h in samples {
            let in_lo = match_policy_for_stage(&lo, h, ContainerStage::Ps).is_some();
            let in_hi = match_policy_for_stage(&hi, h, ContainerStage::Ps).is_some();
            assert_ne!(in_lo, in_hi, "0..50 and 50..100 must partition {h} disjointly");
            lo_hits += usize::from(in_lo);
            hi_hits += usize::from(in_hi);
            // CS stays enabled across both halves (outside EXCLUDED_SHADERS).
            assert_eq!(match_policy_for_stage(&lo, h, ContainerStage::Cs), Some((true, true)));
            assert_eq!(match_policy_for_stage(&hi, h, ContainerStage::Cs), Some((true, true)));
        }
        assert!(lo_hits > 0 && hi_hits > 0);

        // Hex prefix bisection down to sub-1% bucket / single shader hash.
        let hex_lo = parse_policy(Some("denylist_cs_ps_hex:00..80"));
        let hex_hi = parse_policy(Some("denylist_cs_ps_hex:80.."));
        for h in samples {
            let in_lo = match_policy_for_stage(&hex_lo, h, ContainerStage::Ps).is_some();
            let in_hi = match_policy_for_stage(&hex_hi, h, ContainerStage::Ps).is_some();
            assert_ne!(in_lo, in_hi, "hex 00..80 and 80.. must partition {h} disjointly");
        }
        let narrow = parse_policy(Some("denylist_cs_ps_hex:456f..4570"));
        assert_eq!(
            match_policy_for_stage(&narrow, "456f02b52910aabc", ContainerStage::Ps),
            Some((true, false))
        );
        assert_eq!(
            match_policy_for_stage(&narrow, "456effffffffffff", ContainerStage::Ps),
            None
        );
        assert_eq!(
            match_policy_for_stage(&narrow, "4570000000000000", ContainerStage::Ps),
            None
        );

        // Standalone `ps_exclude:` and composable `+ps_exclude:` on top of range/safe/unsafe.
        let ex_only = parse_policy(Some("ps_exclude:456f02b52910aabc, 87E1B24C2BA5F304"));
        assert_eq!(match_policy_for_stage(&ex_only, "456f02b52910aabc", ContainerStage::Ps), None);
        assert_eq!(match_policy_for_stage(&ex_only, "87e1b24c2ba5f304", ContainerStage::Ps), None);
        assert_eq!(
            match_policy_for_stage(&ex_only, "fef8be53b868d7db", ContainerStage::Ps),
            Some((true, false))
        );
        let range_ex = parse_policy(Some("denylist_cs_ps_range:0..50+ps_exclude:2d0cace65bc05bb2"));
        assert_eq!(match_policy_for_stage(&range_ex, "2d0cace65bc05bb2", ContainerStage::Ps), None);
        assert_eq!(
            match_policy_for_stage(&range_ex, "456f02b52910aabc", ContainerStage::Ps),
            Some((true, false))
        );

        // Fail-closed malformed syntax must never silently enable unsafe PS FP16 or Custom CS.
        for bad in [
            "denylist_cs_ps_range:50..50",
            "denylist_cs_ps_range:60..40",
            "denylist_cs_ps_range:0..101",
            "denylist_cs_ps_range:abc..def",
            "denylist_cs_ps_hex:80..40",
            "denylist_cs_ps_hex:00..00",
            "denylist_cs_ps_hex:zzzz..ffff",
            "ps_half:mid",
            "ps_exclude:",
            "ps_exclude:1234",
            "denylist_cs_ps_safe+bogus:456f02b52910aabc",
            "denylist_cs_ps_safe+ps_exclude:",
            "denylist_cs+cs_f16_exclude:",
            "denylist_cs+cs_f16_exclude:1234",
            "denylist_cs+bogus:02824924f51520f7",
        ] {
            assert_eq!(parse_policy(Some(bad)), Policy::Off, "malformed `{bad}` must fail closed");
        }
    }

    #[test]
    fn denylist_cs_f16_exclude_downgrades_listed_cs_only_and_keeps_ps_fp32() {
        let p = parse_policy(Some(
            "denylist_cs+cs_f16_exclude:02824924f51520f7, DEADBEEFCAFEBABE",
        ));
        assert_eq!(
            p,
            Policy::DenylistCsF16Exclude(vec![
                "02824924f51520f7".into(),
                "deadbeefcafebabe".into(),
            ])
        );
        // Listed CS hashes downgrade to (f16=false, w32=true).
        assert_eq!(
            match_policy_for_stage(&p, "02824924f51520f70000", ContainerStage::Cs),
            Some((false, true))
        );
        assert_eq!(
            match_policy_for_stage(&p, "deadbeefcafebabe1234", ContainerStage::Cs),
            Some((false, true))
        );
        // Unlisted CS hashes keep (f16=true, w32=true).
        assert_eq!(
            match_policy_for_stage(&p, "02fe7665909d43cf0000", ContainerStage::Cs),
            Some((true, true))
        );
        // Safety denylist CS hashes stay fully excluded.
        assert_eq!(
            match_policy_for_stage(&p, "193dfd6c2b0480dd0000", ContainerStage::Cs),
            None
        );
        // All PS hashes stay 100% FP32 (untouched).
        for ps_hash in [
            "02824924f51520f70000",
            "02fe7665909d43cf0000",
            "fef8be53b868d7db0000",
        ] {
            assert_eq!(
                match_policy_for_stage(&p, ps_hash, ContainerStage::Ps),
                None,
                "denylist_cs+cs_f16_exclude must keep PS 100% FP32"
            );
        }
        #[cfg(target_os = "macos")]
        {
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
            let hash_a = blake3::hash(&cs_a).to_hex()[..16].to_owned();
            let pol = parse_policy(Some(&format!("denylist_cs+cs_f16_exclude:{hash_a}")));
            let base = Options::default();
            let opt_a = configure_with(&pol, &cs_a, base);
            assert!(!opt_a.native_f16 && opt_a.native_wave32, "excluded CS must downgrade to w32-only");
            let opt_b = configure_with(&pol, &cs_b, base);
            assert!(opt_b.native_f16 && opt_b.native_wave32, "other CS must keep f16+w32");
            let opt_ps = configure_with(&pol, &ps, base);
            assert!(!opt_ps.native_f16 && !opt_ps.native_wave32, "PS must stay FP32");
        }
    }
}
