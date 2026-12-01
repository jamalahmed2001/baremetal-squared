//! Records ambient work after the selected title passes, following Lakshan Sivakumar's
//! dispatch hooks in #246. Metal applies the stand-in before later passes read the result.

use super::glue::MetalList;
use super::list::ComputePso;
use victory_backend::resources::{AmbientConstants, AmbientStage};
use victory_metal::metal::Metal;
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Role {
    Resolve,
    Reflection,
    Sky,
    Radiance,
    Air,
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
        // near black and the exposure saturates. `VICTORY_AMBIENT=0` turns it off.
        let builder_on = get("VICTORY_BVH_BUILDER").is_some_and(|value| value.trim() == "1");
        let mode = match get("VICTORY_AMBIENT") {
            Some(mode) => mode,
            None if builder_on => return None,
            None => "1".to_owned(),
        };
        if !matches!(mode.trim(), "1" | "estimate") {
            return None;
        }
        // Pass selectors for each console pipeline profile, measured in game
        // (docs/native-host.md, Ambient lighting). With `VICTORY_CONSOLE_PIPELINES=0` the
        // title uses its stream pipelines, whose passes are other containers. An explicit
        // switch replaces each one. The same rule as `pipeline::console_pipelines` decides
        // (exactly `"0"` selects stream), so both pick the same profile.
        let stream = get("VICTORY_CONSOLE_PIPELINES").as_deref() == Some("0");
        let pick = |console: &str, streamed: &str| {
            Some(if stream { streamed } else { console }.to_owned())
        };
        let default_selector = |key: &str| match (mode.trim(), key) {
            ("1", "VICTORY_AMBIENT_PASS") => {
                pick("546300fd7f197dfe:5.22", "34fb51b8a0312e82:5.22")
            }
            ("1", "VICTORY_AMBIENT_REFLECT_PASS") => {
                pick("2843d1ad7bad2a96:5.5", "6fad2980c2774c90:5.5")
            }
            ("1", "VICTORY_AMBIENT_SKY_PASS") => pick("816c71f1835ba589", "a7cfe758751c20aa"),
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
            get("VICTORY_AMBIENT_SHADE").as_deref(),
            [1.0, 0.6, 0.1, 0.45],
        );
        let sky = get("VICTORY_AMBIENT_SKY");
        let sky = if sky.as_deref() == Some("off") {
            [0.0, 0.0, 1.0]
        } else {
            numbers(sky.as_deref(), [0.36, 0.05, 0.4])
        };
        let hold = scalar("VICTORY_AMBIENT_REFLECT", 0.5);
        let sky_hash = get("VICTORY_AMBIENT_SKY_PASS").filter(|hash| valid_hash(hash));
        Some(Self {
            level: scalar("VICTORY_AMBIENT_LEVEL", 0.6),
            shade: [shade[0], shade[1], shade[2].max(0.001), shade[3].max(0.001)],
            sky,
            hold,
            reflect_floor: scalar("VICTORY_AMBIENT_REFLECT_FLOOR", 0.15).min(hold),
            keep: get("VICTORY_AMBIENT_KEEP").as_deref() == Some("1"),
            keep_cap: scalar("VICTORY_AMBIENT_KEEP_CAP", 0.0),
            estimate: mode.trim() == "estimate",
            floor: scalar("VICTORY_AMBIENT_FLOOR", 0.1),
            air: scalar("VICTORY_AMBIENT_AIR", 1.5),
            resolve: selector("VICTORY_AMBIENT_PASS"),
            reflect: selector("VICTORY_AMBIENT_REFLECT_PASS"),
            radiance: selector("VICTORY_AMBIENT_RADIANCE_PASS"),
            air_pass: selector("VICTORY_AMBIENT_AIR_PASS"),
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
                        |selected| selected.eq_ignore_ascii_case(hash),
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
        let [r, g, b] = [1.0, 0.98, 0.94].map(|value| value * self.level);
        if self.estimate {
            let mut words = [0; 29];
            words[..7].copy_from_slice(
                &[1.0, strength, radius, near, tan_y, 0.04, 0.0].map(f32::to_bits),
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
                    r * self.floor,
                    g * self.floor,
                    b * self.floor,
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
            let mut words = [0; 17];
            words[..13].copy_from_slice(
                &[
                    self.level,
                    1.0,
                    0.98,
                    0.94,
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
    settings().is_some()
}

pub(crate) fn role(stage: &str, bytes: &[u8], hash: &str) -> Option<Role> {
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


fn table_slot(pso: &ComputePso<Metal>, sgpr: u32) -> Option<usize> {
    let b = pso.binding.as_ref()?;
    b.user_data
        .iter()
        .find(|u| u.index == sgpr && u.root == victory_shader::RootType::Table)
        .map(|u| usize::from(u.slot))
}

pub(super) fn after(
    l: &mut MetalList,
    previous_len: usize,
    pso: Option<&ComputePso<Metal>>,
    empty_dispatch: bool,
) {
    let Some(settings) = settings() else { return };
    let Some(role) = crate::pipeline::ambient_role(l.pipeline as crate::object::This) else {
        return;
    };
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
    };
    if stage.is_sky() != pso.is_none() {
        return;
    }
    if let Some(binding) = override_binding {
        let slot = match binding.table {
            Table::Root(slot) => Some(slot),
            Table::Sgpr(sgpr) => pso.and_then(|pso| table_slot(pso, sgpr)),
        };
        let Some(slot) = slot else {
            return warn_missing(stage);
        };
        output = Some((slot, binding.entry));
    }
    l.list.ambient_after(
        Request {
            stage,
            output,
            depth,
            constants: settings.constants(stage),
        },
        previous_len,
        empty_dispatch,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_default_on_without_the_builder() {
        let settings = Settings::read(|_| None).unwrap();
        assert_eq!(
            settings.role("compute", b"", "546300fd7f197dfe"),
            Some(Role::Resolve)
        );
        assert_eq!(settings.sky_hash.as_deref(), Some("816c71f1835ba589"));
        let off = |key: &str| (key == "VICTORY_AMBIENT").then(|| "0".to_owned());
        assert!(Settings::read(off).is_none());
        let builder = |key: &str| (key == "VICTORY_BVH_BUILDER").then(|| "1".to_owned());
        assert!(Settings::read(builder).is_none());
        let both = |key: &str| match key {
            "VICTORY_BVH_BUILDER" | "VICTORY_AMBIENT" => Some("1".to_owned()),
            _ => None,
        };
        assert!(Settings::read(both).is_some());
    }

    #[test]
    fn settings_default_to_the_stream_profile_passes_without_console_pipelines() {
        let profile = |value: &'static str| {
            move |key: &str| (key == "VICTORY_CONSOLE_PIPELINES").then(|| value.to_owned())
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
            "VICTORY_CONSOLE_PIPELINES" => Some("0".into()),
            "VICTORY_AMBIENT_PASS" => Some("546300fd7f197dfe:5.22".into()),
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
            "VICTORY_AMBIENT" => Some("1".into()),
            "VICTORY_AMBIENT_LEVEL" => Some("NaN".into()),
            "VICTORY_AMBIENT_REFLECT_FLOOR" => Some("9".into()),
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
            "VICTORY_AMBIENT" => Some("1".into()),
            "VICTORY_AMBIENT_PASS" => Some("0123456789abcdef:r1.22".into()),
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
}
