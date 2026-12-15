//! Records ambient work after the selected title passes, following Lakshan Sivakumar's
//! dispatch hooks in #246. Metal applies the stand-in before later passes read the result.

use super::glue::MetalList;
use super::list::ComputePso;
use baremetal_backend::resources::{AmbientConstants, AmbientStage};
use baremetal_metal::metal::Metal;
use std::sync::OnceLock;

type Entry = (usize, usize);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Table {
    Root(usize),
    Sgpr(u32),
}

#[derive(Clone, Debug, PartialEq)]
struct Binding {
    hash: String,
    table: Table,
    entry: usize,
}

impl Binding {
    fn parse(value: &str) -> Option<Self> {
        let (hash, place) = value.trim().split_once(':')?;
        if !valid_hash(hash) {
            return None;
        }
        let (table, entry) = place.split_once('.')?;
        let table = match table.strip_prefix('r') {
            Some(root) => Table::Root(root.parse().ok()?),
            None => Table::Sgpr(table.parse().ok()?),
        };
        Some(Self {
            hash: hash.to_ascii_lowercase(),
            table,
            entry: entry.parse().ok()?,
        })
    }
}

fn valid_hash(value: &str) -> bool {
    value.len() == 16 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

/// If `bytes` is a guessed graphics DXBC container whose `ACCC` `FSPG` part ends with an `RTS0`
/// root-signature trailer (`graphics::container_with_root`), reconstructs the pre-trailer
/// `container_with_inputs` bytes and returns the first 16 hex chars of their BLAKE3 digest.
/// This keeps `BAREMETAL_AMBIENT_SKY_PASS` hashes recorded before root-signature attachment
/// matching while still allowing explicit full-container hashes.
fn fspg_without_root_hash(bytes: &[u8]) -> Option<String> {
    use baremetal_shader::{Container, FourCC};

    if bytes.len() < 0x20 || &bytes[..4] != b"DXBC" {
        return None;
    }
    let container = Container::parse(bytes).ok()?;
    let part = container.part(FourCC::ACCC)?.data;
    if !part.starts_with(baremetal_shader::emit::graphics::MAGIC) || part.len() < 24 {
        return None;
    }
    let u32_le = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(part.get(at..at + 4)?.try_into().ok()?))
    };
    let code_len = u32_le(8)? as usize;
    let meta_len = u32_le(12)? as usize;
    let after_meta = 16usize.checked_add(code_len)?.checked_add(meta_len)?;
    let trailer_at = part.len().checked_sub(8)?;
    if part.get(trailer_at + 4..)? != b"RTS0" {
        return None;
    }
    let root_size = u32_le(trailer_at)? as usize;
    if trailer_at.checked_sub(root_size)? != after_meta.checked_add(8)? {
        return None;
    }
    let ps_input = u32_le(after_meta)?;
    let user_sgprs = u32_le(after_meta + 4)?;
    let stripped_len = if user_sgprs != 0 {
        after_meta + 8
    } else if ps_input != 0 {
        after_meta + 4
    } else {
        after_meta
    };
    let stripped_part = &part[..stripped_len];
    let parts: Vec<(FourCC, &[u8])> = container
        .parts
        .iter()
        .map(|p| {
            let data = if p.fourcc == FourCC::ACCC {
                stripped_part
            } else {
                p.data
            };
            (p.fourcc, data)
        })
        .collect();
    let rebuilt = baremetal_shader::dxbc::build(&parts);
    Some(blake3::hash(&rebuilt).to_hex()[..16].to_owned())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Role {
    Resolve,
    Reflection,
    Sky,
    Radiance,
    Air,
    Alpha(f32),
}

#[derive(Clone, Copy)]
pub struct Request {
    pub(super) stage: AmbientStage,
    pub(super) output: Option<Entry>,
    pub(super) depth: Option<Entry>,
    pub(super) constants: AmbientConstants,
}

struct Settings {
    level: f32,
    tint: [f32; 3],
    ground: [f32; 3],
    shade: [f32; 4],
    sky: [f32; 3],
    hold: f32,
    reflect_floor: f32,
    keep: bool,
    keep_cap: f32,
    estimate: bool,
    floor: f32,
    air: f32,
    resolve: Option<Binding>,
    reflect: Option<Binding>,
    radiance: Option<Binding>,
    air_pass: Option<Binding>,
    sky_hash: Option<String>,
}

const DEFAULT_TINT: [f32; 3] = [1.0, 0.98, 0.94];
const WARM_SKY_TINT: [f32; 3] = [1.0, 0.82, 0.55];
const WARM_GROUND_TINT: [f32; 3] = [0.55, 0.32, 0.18];

#[cfg(test)]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn nonnegative(value: &str) -> Option<f32> {
    value
        .trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v >= 0.0)
}

fn numbers<const N: usize>(value: Option<&str>, mut defaults: [f32; N]) -> [f32; N] {
    for (to, from) in defaults
        .iter_mut()
        .zip(value.unwrap_or_default().split(','))
    {
        if let Some(value) = nonnegative(from) {
            *to = value;
        }
    }
    defaults
}

impl Settings {
    fn read(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        // On by default while the ray-tracing structure builder is off: without it rooms render
        // near black and the exposure saturates. `BAREMETAL_AMBIENT=0` turns it off.
        // The registry's rule, as `shaders::builder_runs` reads it, so both agree on the builder (#22).
        let builder = get("BAREMETAL_BVH_BUILDER");
        let builder_on = baremetal_core::switches::BVH_BUILDER
            .on_for(builder.as_deref().map(std::ffi::OsStr::new));
        let mode = match get("BAREMETAL_AMBIENT") {
            Some(mode) => mode,
            None if builder_on => return None,
            None => "1".to_owned(),
        };
        let mode = mode.trim();
        if !matches!(mode, "1" | "estimate" | "estimate-warm" | "warm") {
            return None;
        }
        let warm = matches!(mode, "warm" | "estimate-warm");
        let is_estimate = matches!(mode, "estimate" | "estimate-warm");
        // Pass selectors for each console pipeline profile, measured in game
        // (docs/switches/BAREMETAL_AMBIENT.md). With `BAREMETAL_CONSOLE_PIPELINES=0` the
        // title uses its stream pipelines, whose passes are other containers. An explicit
        // switch replaces each one. The registry's rule for the switch decides, as it does for
        // the pipeline selector (`pipeline::console_pipelines`), so both pick the same profile.
        let console = get("BAREMETAL_CONSOLE_PIPELINES");
        let stream_gfx = !baremetal_core::switches::CONSOLE_PIPELINES
            .on_for(console.as_deref().map(std::ffi::OsStr::new));
        // When `BAREMETAL_CONSOLE_COMPUTE=1` overrides compute pipelines independently of
        // `BAREMETAL_CONSOLE_PIPELINES=0`, compute ambient passes match console hashes while
        // the pixel sky pass follows graphics pipelines.
        let stream_compute = match get("BAREMETAL_CONSOLE_COMPUTE").as_deref().map(str::trim) {
            Some("1" | "on" | "true") => false,
            Some("0" | "off" | "false") => true,
            _ => stream_gfx,
        };
        let pick_compute = |console: &str, streamed: &str| {
            Some(if stream_compute { streamed } else { console }.to_owned())
        };
        let pick_gfx = |console: &str, streamed: &str| {
            Some(if stream_gfx { streamed } else { console }.to_owned())
        };
        let default_selector = |key: &str| match (mode, key) {
            ("1" | "estimate" | "estimate-warm" | "warm", "BAREMETAL_AMBIENT_PASS") => {
                pick_compute("546300fd7f197dfe:5.22", "34fb51b8a0312e82:5.22")
            }
            ("1" | "estimate" | "estimate-warm" | "warm", "BAREMETAL_AMBIENT_REFLECT_PASS") => {
                pick_compute("2843d1ad7bad2a96:5.5", "6fad2980c2774c90:5.5")
            }
            ("estimate" | "estimate-warm", "BAREMETAL_AMBIENT_RADIANCE_PASS") if !stream_compute => {
                Some("bbdaa9795ee289a6:5.2".to_owned())
            }
            ("estimate" | "estimate-warm", "BAREMETAL_AMBIENT_AIR_PASS") if !stream_compute => {
                Some("7642806bb14db28e:5.4".to_owned())
            }
            ("1" | "estimate" | "estimate-warm" | "warm", "BAREMETAL_AMBIENT_SKY_PASS") => {
                pick_gfx("816c71f1835ba589", "a7cfe758751c20aa")
            }
            _ => None,
        };
        let get = |key: &str| get(key).or_else(|| default_selector(key));
        let scalar = |key: &str, fallback| {
            get(key)
                .as_deref()
                .and_then(nonnegative)
                .unwrap_or(fallback)
        };
        let selector = |key: &str| {
            let value = get(key)?;
            let selected = Binding::parse(&value);
            if selected.is_none() {
                tracing::warn!(
                    key,
                    "invalid ambient pass selector, expected a full hash and table entry"
                );
            }
            selected
        };
        let shade = numbers(
            get("BAREMETAL_AMBIENT_SHADE").as_deref(),
            if warm {
                [1.15, 0.65, 0.1, 0.45]
            } else {
                [1.0, 0.6, 0.1, 0.45]
            },
        );
        let sky = get("BAREMETAL_AMBIENT_SKY");
        // Warm defaults sky-follow off so golden tint drives the fill (sky mean reads cool).
        let sky = if sky.as_deref() == Some("off") {
            [0.0, 0.0, 1.0]
        } else {
            numbers(
                sky.as_deref(),
                if warm {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.36, 0.05, 0.4]
                },
            )
        };
        let (tint, ground) = if warm {
            (WARM_SKY_TINT, WARM_GROUND_TINT)
        } else {
            (DEFAULT_TINT, DEFAULT_TINT)
        };
        let hold = scalar("BAREMETAL_AMBIENT_REFLECT", 0.5);
        let sky_hash = get("BAREMETAL_AMBIENT_SKY_PASS").filter(|hash| valid_hash(hash));
        Some(Self {
            level: scalar("BAREMETAL_AMBIENT_LEVEL", 0.6),
            tint,
            ground,
            shade: [shade[0], shade[1], shade[2].max(0.001), shade[3].max(0.001)],
            sky,
            hold,
            reflect_floor: scalar("BAREMETAL_AMBIENT_REFLECT_FLOOR", 0.15).min(hold),
            keep: get("BAREMETAL_AMBIENT_KEEP").as_deref() == Some("1"),
            keep_cap: scalar("BAREMETAL_AMBIENT_KEEP_CAP", 0.0),
            estimate: is_estimate,
            floor: scalar("BAREMETAL_AMBIENT_FLOOR", 0.1),
            air: scalar("BAREMETAL_AMBIENT_AIR", 1.5),
            resolve: selector("BAREMETAL_AMBIENT_PASS"),
            reflect: selector("BAREMETAL_AMBIENT_REFLECT_PASS"),
            radiance: selector("BAREMETAL_AMBIENT_RADIANCE_PASS"),
            air_pass: selector("BAREMETAL_AMBIENT_AIR_PASS"),
            sky_hash,
        })
    }

    fn role(&self, stage: &str, bytes: &[u8], hash: &str) -> Option<Role> {
        let named = |name: &[u8]| bytes.windows(name.len()).any(|window| window == name);
        let matches = |binding: Option<&Binding>, name| {
            binding.map_or_else(|| named(name), |bind| bind.hash == hash)
        };
        match stage {
            "compute" if matches(self.resolve.as_ref(), b"CS_ScreenProbes_TemporalResolve") => {
                Some(Role::Resolve)
            }
            "compute" if self.hold > 0.0 && matches(self.reflect.as_ref(), b"CS_UpdateHistory") => {
                Some(Role::Reflection)
            }
            "compute"
                if self.estimate
                    && matches(self.radiance.as_ref(), b"CS_CacheScreenSpaceRadiance") =>
            {
                Some(Role::Radiance)
            }
            "compute"
                if self.estimate
                    && self.air > 0.0
                    && matches(
                        self.air_pass.as_ref(),
                        b"CS_AccumulateLocalLightInscatteringVolume",
                    ) =>
            {
                Some(Role::Air)
            }
            "pixel"
                if self.sky[0] > 0.0
                    && self.sky_hash.as_deref().map_or_else(
                        || named(b"ps_sky_paraboloid_reflection"),
                        |selected| {
                            selected.eq_ignore_ascii_case(hash)
                                || fspg_without_root_hash(bytes)
                                    .is_some_and(|stripped| selected.eq_ignore_ascii_case(&stripped))
                        },
                    ) =>
            {
                Some(Role::Sky)
            }
            _ => None,
        }
    }

    fn constants(&self, stage: AmbientStage) -> AmbientConstants {
        let [strength, radius, near, tan_y] = self.shade;
        let [gain, least, power] = self.sky;
        let [fr, fg, fb] = self.ground.map(|value| value * self.level * self.floor);
        if self.estimate {
            // Wire `BAREMETAL_AMBIENT_KEEP=1` + `BAREMETAL_AMBIENT_KEEP_CAP` into `Estimate::most`
            // (`words[6]`) so `raise_light` preserves real VRT1 HW-RTGI diffuse bounce up to the
            // cap instead of overwriting it with the flat estimate. In `estimate-warm` (`ground !=
            // tint`), also apply `self.level` (`words[0]`) so warm interior bounce tunes cleanly.
            let est_level = if self.ground != self.tint { self.level } else { 1.0 };
            let keep_most = if self.keep {
                if self.keep_cap > 0.0 { self.keep_cap } else { 3.0 }
            } else {
                0.0
            };
            let mut words = [0; 29];
            words[..7].copy_from_slice(
                &[est_level, strength, radius, near, tan_y, 0.04, keep_most].map(f32::to_bits),
            );
            words[10] = self.air.to_bits();
            words[15..26].copy_from_slice(
                &[
                    self.hold,
                    0.2,
                    1.2,
                    0.2,
                    2.5,
                    gain * self.floor,
                    least,
                    power,
                    fr,
                    fg,
                    fb,
                ]
                .map(f32::to_bits),
            );
            words[28] = self.reflect_floor.to_bits();
            AmbientConstants::Estimate(words)
        } else {
            let held = match stage {
                AmbientStage::Hold => self.hold,
                AmbientStage::Raise if self.keep => -(1.0 + self.keep_cap),
                _ => 0.0,
            };
            // Warm + sky-follow off: blend a little ground umber into the fill tint.
            let [tr, tg, tb] = if gain <= 0.0 && self.ground != self.tint {
                let sky = self.tint;
                let ground = self.ground;
                [
                    sky[0] * 0.78 + ground[0] * 0.22,
                    sky[1] * 0.78 + ground[1] * 0.22,
                    sky[2] * 0.78 + ground[2] * 0.22,
                ]
            } else {
                self.tint
            };
            let mut words = [0; 17];
            words[..13].copy_from_slice(
                &[
                    self.level,
                    tr,
                    tg,
                    tb,
                    strength,
                    radius,
                    near,
                    tan_y,
                    gain,
                    least,
                    held,
                    self.reflect_floor,
                    power,
                ]
                .map(f32::to_bits),
            );
            AmbientConstants::Constant(words)
        }
    }
}

fn settings() -> Option<&'static Settings> {
    static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
    SETTINGS
        .get_or_init(|| {
            let settings = Settings::read(|key| std::env::var(key).ok());
            if let Some(settings) = &settings {
                tracing::info!(
                    level = settings.level,
                    estimate = settings.estimate,
                    "native ambient enabled"
                );
            }
            settings
        })
        .as_ref()
}

pub(crate) fn on() -> bool {
    // Unit tests run without the stand-in unless one asks for it: it is on by default in the
    // environment, and it turns list-local fast recording off (#598).
    #[cfg(test)]
    if !TEST_ON.with(std::cell::Cell::get) {
        return false;
    }
    settings().is_some()
}

#[cfg(test)]
thread_local! {
    /// A test that exercises the stand-in through [`on`] sets this on its own thread.
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

const ALPHA_PROGRAM: &str = "0b922bb75dab88ed";

fn alpha_scale(value: Option<&str>) -> Option<f32> {
    let scale: f32 = value?.trim().parse().ok()?;
    (scale.is_finite() && scale >= 0.0 && scale != 1.0).then_some(scale)
}

pub(super) fn alpha_on() -> bool {
    alpha().is_some()
}

fn alpha() -> Option<f32> {
    static SCALE: OnceLock<Option<f32>> = OnceLock::new();
    *SCALE.get_or_init(|| {
        if super::shaders::builder_runs() {
            return None;
        }
        alpha_scale(baremetal_core::switches::ALPHA_LIGHT.var().ok().as_deref())
    })
}

pub(crate) fn role(stage: &str, bytes: &[u8], hash: &str) -> Option<Role> {
    if stage == "compute" && hash == ALPHA_PROGRAM && let Some(scale) = alpha() {
        return Some(Role::Alpha(scale));
    }
    settings()?.role(stage, bytes, hash)
}

pub(super) fn warn_missing(stage: AmbientStage) {
    static REPORTED: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<&str>>> =
        std::sync::LazyLock::new(Default::default);
    if REPORTED
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .insert(stage.label())
    {
        tracing::warn!(
            stage = stage.label(),
            "native ambient image missing from the bound descriptor table"
        );
    }
}

/// `BAREMETAL_AMBIENT_FAST`: ambient passes ride the lock-free list-local recording (default on; `0` turns it off).
pub(super) fn fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::AMBIENT_FAST.on())
}

pub(super) fn after(
    l: &mut MetalList,
    previous_len: usize,
    pso: Option<&ComputePso<Metal>>,
    empty_dispatch: bool,
) {
    let Some(role) = crate::pipeline::ambient_role(l.pipeline as crate::object::This) else {
        return;
    };
    if let Role::Alpha(scale) = role {
        if pso.is_some() && !empty_dispatch {
            l.list.ambient_after(
                Request {
                    stage: AmbientStage::Alpha,
                    // UAV range at dword 24 of root table 1, with eight dwords per descriptor.
                    output: Some((1, 3)),
                    depth: None,
                    constants: AmbientConstants::VolumeScale([scale.to_bits()]),
                },
                previous_len,
                false,
            );
        }
        return;
    }
    let Some(request) = request(role, pso) else { return };
    l.list.ambient_after(request, previous_len, empty_dispatch);
}

/// The ambient request for a recorded pass of `role`; `pso` is the compute pipeline (none for sky).
pub(super) fn request(role: Role, pso: Option<&ComputePso<Metal>>) -> Option<Request> {
    // Alpha requests are made in `after` only: the fast path leaves alpha-light passes to it.
    if matches!(role, Role::Alpha(_)) {
        return None;
    }
    let settings = settings()?;
    let (stage, override_binding, mut output, depth) = match role {
        Role::Resolve => (
            AmbientStage::Raise,
            settings.resolve.as_ref(),
            Some((1, 22)),
            Some((0, 58)),
        ),
        Role::Reflection => (
            AmbientStage::Hold,
            settings.reflect.as_ref(),
            Some((1, 5)),
            None,
        ),
        Role::Radiance => (
            AmbientStage::Keep,
            settings.radiance.as_ref(),
            Some((1, 2)),
            None,
        ),
        Role::Air => (
            AmbientStage::Air,
            settings.air_pass.as_ref(),
            Some((1, 4)),
            None,
        ),
        Role::Sky => (AmbientStage::Sky, None, None, None),
        Role::Alpha(_) => unreachable!(),
    };
    if stage.is_sky() != pso.is_none() {
        return None;
    }
    if let Some(binding) = override_binding {
        let slot = match binding.table {
            Table::Root(slot) => Some(slot),
            Table::Sgpr(sgpr) => pso.and_then(|pso| super::ic_trace::table_slot(pso, sgpr)),
        };
        let Some(slot) = slot else {
            warn_missing(stage);
            return None;
        };
        output = Some((slot, binding.entry));
    }
    Some(Request {
        stage,
        output,
        depth,
        constants: settings.constants(stage),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_scale_handles_clear_scale_and_disabled_values() {
        assert_eq!(alpha_scale(Some("0")), Some(0.0));
        assert_eq!(alpha_scale(Some("0.25")), Some(0.25));
        for value in [None, Some("1"), Some("off"), Some("-1"), Some("inf"), Some("nan")] {
            assert_eq!(alpha_scale(value), None);
        }
    }

    #[test]
    fn settings_default_on_without_the_builder() {
        let settings = Settings::read(|_| None).unwrap();
        assert_eq!(
            settings.role("compute", b"", "546300fd7f197dfe"),
            Some(Role::Resolve)
        );
        assert_eq!(settings.sky_hash.as_deref(), Some("816c71f1835ba589"));
        let off = |key: &str| (key == "BAREMETAL_AMBIENT").then(|| "0".to_owned());
        assert!(Settings::read(off).is_none());
        let builder = |key: &str| (key == "BAREMETAL_BVH_BUILDER").then(|| "1".to_owned());
        assert!(Settings::read(builder).is_none());
        let both = |key: &str| match key {
            "BAREMETAL_BVH_BUILDER" | "BAREMETAL_AMBIENT" => Some("1".to_owned()),
            _ => None,
        };
        assert!(Settings::read(both).is_some());
    }

    /// The stand-in steps aside whenever the builder runs: both read `BAREMETAL_BVH_BUILDER` under
    /// the registry's rule (#22), so `2` or `01` runs the builder and turns the default off too.
    #[test]
    fn settings_follow_the_builder_switch_rule() {
        for (value, runs) in [
            ("1", true),
            ("2", true),
            ("01", true),
            (" 1 ", true),
            ("0", false),
            ("", false),
            ("yes", false),
        ] {
            let builder = |key: &str| (key == "BAREMETAL_BVH_BUILDER").then(|| value.to_owned());
            assert_eq!(
                baremetal_core::switches::BVH_BUILDER.on_for(Some(std::ffi::OsStr::new(value))),
                runs,
                "{value:?}"
            );
            assert_eq!(Settings::read(builder).is_none(), runs, "{value:?}");
        }
    }

    #[test]
    fn settings_default_to_the_stream_profile_passes_without_console_pipelines() {
        let profile = |value: &'static str| {
            move |key: &str| (key == "BAREMETAL_CONSOLE_PIPELINES").then(|| value.to_owned())
        };
        let stream = Settings::read(profile("0")).unwrap();
        assert_eq!(
            stream.role("compute", b"", "34fb51b8a0312e82"),
            Some(Role::Resolve)
        );
        assert_eq!(stream.role("compute", b"", "546300fd7f197dfe"), None);
        assert_eq!(stream.sky_hash.as_deref(), Some("a7cfe758751c20aa"));
        let console = Settings::read(profile("1")).unwrap();
        assert_eq!(
            console.role("compute", b"", "546300fd7f197dfe"),
            Some(Role::Resolve)
        );
        assert_eq!(console.sky_hash.as_deref(), Some("816c71f1835ba589"));
        // The renderer keeps the console pipelines for anything but exactly "0", so the
        // ambient light keeps their passes too.
        let padded = Settings::read(profile(" 0 ")).unwrap();
        assert_eq!(padded.sky_hash.as_deref(), Some("816c71f1835ba589"));
        let explicit = Settings::read(|key| match key {
            "BAREMETAL_CONSOLE_PIPELINES" => Some("0".into()),
            "BAREMETAL_AMBIENT_PASS" => Some("546300fd7f197dfe:5.22".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            explicit.role("compute", b"", "546300fd7f197dfe"),
            Some(Role::Resolve)
        );
    }

    #[test]
    fn settings_reject_nonfinite_values() {
        let settings = Settings::read(|key| match key {
            "BAREMETAL_AMBIENT" => Some("1".into()),
            "BAREMETAL_AMBIENT_LEVEL" => Some("NaN".into()),
            "BAREMETAL_AMBIENT_REFLECT_FLOOR" => Some("9".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(settings.level, 0.6);
        assert_eq!(settings.reflect_floor, settings.hold);
        assert!(!settings.keep);
        assert!(!settings.estimate);
    }

    #[test]
    fn exact_selectors_take_precedence_over_names() {
        let settings = Settings::read(|key| match key {
            "BAREMETAL_AMBIENT" => Some("1".into()),
            "BAREMETAL_AMBIENT_PASS" => Some("0123456789abcdef:r1.22".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            settings.role("compute", b"", "0123456789abcdef"),
            Some(Role::Resolve)
        );
        assert_eq!(settings.role("pixel", b"", "0123456789abcdef"), None);
        assert_eq!(
            settings.role(
                "compute",
                b"CS_ScreenProbes_TemporalResolve",
                "0000000000000000"
            ),
            None
        );
        assert_eq!(
            settings.role("compute", b"CS_CacheScreenSpaceRadiance", ""),
            None
        );
    }

    #[test]
    fn settings_console_compute_override_uses_console_compute_and_stream_sky() {
        let s = Settings::read(|key| match key {
            "BAREMETAL_AMBIENT" => Some("1".into()),
            "BAREMETAL_CONSOLE_PIPELINES" => Some("0".into()),
            "BAREMETAL_CONSOLE_COMPUTE" => Some("1".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(s.resolve.as_ref().unwrap().hash, "546300fd7f197dfe");
        assert_eq!(s.reflect.as_ref().unwrap().hash, "2843d1ad7bad2a96");
        assert_eq!(s.sky_hash.as_deref(), Some("a7cfe758751c20aa"));
    }

    #[test]
    fn selectors_require_a_full_hash_and_keep_binding_kind() {
        assert!(Binding::parse("01:5.22").is_none());
        assert_eq!(
            Binding::parse("0123456789ABCDEF:5.22").unwrap().table,
            Table::Sgpr(5)
        );
        let expected = Binding {
            hash: "0123456789abcdef".into(),
            table: Table::Root(1),
            entry: 22,
        };
        assert_eq!(Binding::parse("0123456789ABCDEF:r1.22"), Some(expected));
    }

    #[test]
    fn fspg_with_rts0_trailer_matches_pre_trailer_sky_hash() {
        use baremetal_shader::HwStage;
        use baremetal_shader::emit::graphics::{container_with_inputs, container_with_root};

        // Minimal valid GFX10 pixel shader: v_mov_b32 v0, 1.0; exp mrt0 v0..v0 done vm; s_endpgm.
        let code: Vec<u8> = [0x7E00_02F2u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let meta = [0u8; 0x10];
        let root = b"RTS0-fake-root-signature-payload";

        for (ps_input, user_sgprs) in [
            (None, None),
            (Some(0x8080), None),
            (None, Some(13)),
            (Some(0x8080), Some(13)),
        ] {
            let without =
                container_with_inputs(HwStage::Ps, &code, &meta, ps_input, user_sgprs).unwrap();
            let with = container_with_root(
                HwStage::Ps,
                &code,
                &meta,
                ps_input,
                user_sgprs,
                Some(root),
            )
            .unwrap();
            let old_hash = blake3::hash(&without).to_hex()[..16].to_owned();
            let new_hash = blake3::hash(&with).to_hex()[..16].to_owned();
            assert_ne!(old_hash, new_hash);
            assert_eq!(fspg_without_root_hash(&without), None);
            assert_eq!(
                fspg_without_root_hash(&with).as_deref(),
                Some(old_hash.as_str()),
                "ps_input={ps_input:?}, user_sgprs={user_sgprs:?}"
            );

            // Configured with the pre-RTS0 hash: matches both old and new containers.
            let old_sel = Settings::read(|key| match key {
                "BAREMETAL_AMBIENT" => Some("1".into()),
                "BAREMETAL_AMBIENT_SKY_PASS" => Some(old_hash.clone()),
                _ => None,
            })
            .unwrap();
            assert_eq!(old_sel.role("pixel", &without, &old_hash), Some(Role::Sky));
            assert_eq!(old_sel.role("pixel", &with, &new_hash), Some(Role::Sky));

            // Configured with an explicit full-container hash: still matches directly.
            let new_sel = Settings::read(|key| match key {
                "BAREMETAL_AMBIENT" => Some("1".into()),
                "BAREMETAL_AMBIENT_SKY_PASS" => Some(new_hash.clone()),
                _ => None,
            })
            .unwrap();
            assert_eq!(new_sel.role("pixel", &with, &new_hash), Some(Role::Sky));

            // Unrelated hash still rejects the container.
            let other = Settings::read(|key| match key {
                "BAREMETAL_AMBIENT" => Some("1".into()),
                "BAREMETAL_AMBIENT_SKY_PASS" => Some("0000000000000000".into()),
                _ => None,
            })
            .unwrap();
            assert_eq!(other.role("pixel", &with, &new_hash), None);
        }
    }

    #[test]
    fn estimate_mode_populates_default_console_and_stream_selectors() {
        let console = Settings::read(|key| match key {
            "BAREMETAL_AMBIENT" => Some("estimate".into()),
            _ => None,
        })
        .unwrap();
        assert!(console.estimate);
        assert_eq!(
            console.resolve,
            Some(Binding {
                hash: "546300fd7f197dfe".into(),
                table: Table::Sgpr(5),
                entry: 22,
            })
        );
        assert_eq!(
            console.reflect,
            Some(Binding {
                hash: "2843d1ad7bad2a96".into(),
                table: Table::Sgpr(5),
                entry: 5,
            })
        );
        assert_eq!(
            console.radiance,
            Some(Binding {
                hash: "bbdaa9795ee289a6".into(),
                table: Table::Sgpr(5),
                entry: 2,
            })
        );
        assert_eq!(
            console.air_pass,
            Some(Binding {
                hash: "7642806bb14db28e".into(),
                table: Table::Sgpr(5),
                entry: 4,
            })
        );
        assert_eq!(console.sky_hash.as_deref(), Some("816c71f1835ba589"));
        assert_eq!(
            console.role("compute", b"", "546300fd7f197dfe"),
            Some(Role::Resolve)
        );
        assert_eq!(
            console.role("compute", b"", "2843d1ad7bad2a96"),
            Some(Role::Reflection)
        );
        assert_eq!(
            console.role("compute", b"", "bbdaa9795ee289a6"),
            Some(Role::Radiance)
        );
        assert_eq!(
            console.role("compute", b"", "7642806bb14db28e"),
            Some(Role::Air)
        );
        assert_eq!(
            console.role("pixel", b"", "816c71f1835ba589"),
            Some(Role::Sky)
        );

        let stream = Settings::read(|key| match key {
            "BAREMETAL_AMBIENT" => Some("estimate".into()),
            "BAREMETAL_CONSOLE_PIPELINES" => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            stream.role("compute", b"", "34fb51b8a0312e82"),
            Some(Role::Resolve)
        );
        assert_eq!(
            stream.role("compute", b"", "6fad2980c2774c90"),
            Some(Role::Reflection)
        );
        assert_eq!(stream.sky_hash.as_deref(), Some("a7cfe758751c20aa"));
        assert_eq!(
            stream.role("compute", b"CS_CacheScreenSpaceRadiance", "0000000000000000"),
            Some(Role::Radiance)
        );
        assert_eq!(
            stream.role(
                "compute",
                b"CS_AccumulateLocalLightInscatteringVolume",
                "0000000000000000"
            ),
            Some(Role::Air)
        );
    }

    #[test]
    fn settings_warm_mode_uses_golden_hemisphere_tints() {
        let warm = |key: &str| (key == "BAREMETAL_AMBIENT").then(|| "warm".to_owned());
        let settings = Settings::read(warm).unwrap();
        assert!(!settings.estimate);
        assert_eq!(settings.tint, WARM_SKY_TINT);
        assert_eq!(settings.ground, WARM_GROUND_TINT);
        let [sr, sg, sb] = settings.tint;
        assert!(sr > sg && sg > sb, "warm sky tint must be amber/gold (R > G > B)");
        let [gr, gg, gb] = settings.ground;
        assert!(gr > gg && gg > gb, "warm ground tint must stay warm-umber (R > G > B)");
        assert!(
            luma(settings.ground) < luma(settings.tint),
            "ground bounce must be darker than sky for indoor depth"
        );
        // Sky-follow off so the golden tint drives the constant fill.
        assert_eq!(settings.sky[0], 0.0);
        assert_eq!(
            settings.role("compute", b"", "546300fd7f197dfe"),
            Some(Role::Resolve)
        );
        assert_eq!(settings.sky_hash.as_deref(), Some("816c71f1835ba589"));
        let AmbientConstants::Constant(words) = settings.constants(AmbientStage::Raise) else {
            panic!("warm mode is constant ambient, not estimate");
        };
        let [tr, tg, tb] = [
            f32::from_bits(words[1]),
            f32::from_bits(words[2]),
            f32::from_bits(words[3]),
        ];
        assert!(tr > tg && tg > tb, "packed fill tint stays golden (R > G > B)");
        assert!(tr < sr, "fill blends a little ground umber into the sky tint");
        assert!(f32::from_bits(words[4]) > 1.0, "warm crease shading is slightly stronger");
    }

    #[test]
    fn settings_warm_keeps_mode_one_unchanged_and_rejects_unknown() {
        let mode_one = Settings::read(|key| (key == "BAREMETAL_AMBIENT").then(|| "1".to_owned())).unwrap();
        assert_eq!(mode_one.tint, DEFAULT_TINT);
        assert_eq!(mode_one.ground, DEFAULT_TINT);
        assert_eq!(mode_one.sky, [0.36, 0.05, 0.4]);
        assert_eq!(mode_one.shade[0], 1.0);
        let AmbientConstants::Constant(words) = mode_one.constants(AmbientStage::Raise) else {
            panic!("mode 1 is constant");
        };
        assert_eq!(
            [
                f32::from_bits(words[1]),
                f32::from_bits(words[2]),
                f32::from_bits(words[3])
            ],
            DEFAULT_TINT
        );
        let unknown = |key: &str| (key == "BAREMETAL_AMBIENT").then(|| "hot".to_owned());
        assert!(Settings::read(unknown).is_none());
        let off = |key: &str| (key == "BAREMETAL_AMBIENT").then(|| "0".to_owned());
        assert!(Settings::read(off).is_none());
    }

    #[test]
    fn settings_warm_honours_explicit_sky_follow_override() {
        let settings = Settings::read(|key| match key {
            "BAREMETAL_AMBIENT" => Some("warm".into()),
            "BAREMETAL_AMBIENT_SKY" => Some("0.4,0.05,0.35".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(settings.sky, [0.4, 0.05, 0.35]);
        assert_eq!(settings.tint, WARM_SKY_TINT);
        let AmbientConstants::Constant(words) = settings.constants(AmbientStage::Raise) else {
            panic!("warm mode is constant");
        };
        // Sky-follow on: packed tint is the pure upper hemisphere (no ground blend).
        assert_eq!(
            [
                f32::from_bits(words[1]),
                f32::from_bits(words[2]),
                f32::from_bits(words[3])
            ],
            WARM_SKY_TINT
        );
    }
}
