//! `BAREMETAL_CUT_*`: skip shadow/small/ambient/hash cmds before prep/remirror (s337/s339).

use baremetal_backend::resources::{DrawCall, Format, Viewport};
use std::collections::HashSet;
use std::sync::OnceLock;

/// How `BAREMETAL_CUT_SHADOW` selects depth-only D16 work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShadowCut {
    Off,
    /// Cascades whose longest edge is at most [`FAR_CASCADE_MAX`].
    Far,
    /// Every depth-only D16 draw/clear.
    All,
}

/// Longest edge (texels) treated as a far cascade when `CUT_SHADOW=far`.
pub(super) const FAR_CASCADE_MAX: u32 = 1024;

/// Attachment facts used by the skip predicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttachShape {
    pub color_count: usize,
    pub depth: Option<(Format, u32, u32)>,
}

impl AttachShape {
    pub(super) fn depth_only_d16(self) -> Option<(u32, u32)> {
        if self.color_count != 0 {
            return None;
        }
        match self.depth {
            Some((Format::D16Unorm, w, h)) => Some((w, h)),
            _ => None,
        }
    }

    /// Main colour / G-buffer-like: several colour planes, or colour plus scene depth (D32).
    pub(super) fn main_colour_or_gbuffer(self) -> bool {
        if self.color_count >= 2 {
            return true;
        }
        self.color_count >= 1
            && matches!(
                self.depth.map(|(f, _, _)| f),
                Some(Format::D32Float | Format::D32FloatS8)
            )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CutKind {
    /// `BAREMETAL_CUT_ALL`: every draw/dispatch/copy/clear (ceiling probe).
    All,
    Shadow,
    Small,
    Ambient,
    Hash,
}

/// Parse `BAREMETAL_CUT_SHADOW`: unset/`0` off, `far` far cascades, anything else on (all).
pub(super) fn shadow_cut_from(raw: Option<&str>) -> ShadowCut {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => ShadowCut::Off,
        Some(v) if v.eq_ignore_ascii_case("far") => ShadowCut::Far,
        Some(_) => ShadowCut::All,
    }
}

pub(super) fn shadow_cut() -> ShadowCut {
    static V: OnceLock<ShadowCut> = OnceLock::new();
    *V.get_or_init(|| {
        shadow_cut_from(
            baremetal_core::switches::CUT_SHADOW
                .var()
                .ok()
                .as_deref(),
        )
    })
}

/// `BAREMETAL_CUT_SMALL_DRAWS=<N>`: skip draws under N indices/vertices (or viewport area).
pub(super) fn small_draws_threshold_from(raw: Option<&str>) -> Option<u32> {
    let v = raw?.trim();
    if v.is_empty() || v == "0" {
        return None;
    }
    v.parse().ok().filter(|&n| n > 0)
}

pub(super) fn small_draws_threshold() -> Option<u32> {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| {
        small_draws_threshold_from(
            baremetal_core::switches::CUT_SMALL_DRAWS
                .var()
                .ok()
                .as_deref(),
        )
    })
}

pub(super) fn cut_ambient_from(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1") | Some("on") | Some("true"))
}

pub(super) fn cut_ambient() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cut_ambient_from(baremetal_core::switches::CUT_AMBIENT.var().ok().as_deref()))
}

pub(super) fn cut_all_from(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1") | Some("on") | Some("true"))
}

/// `BAREMETAL_CUT_ALL` is set (window may still be closed; see [`cut_all`]).
pub(super) fn cut_all_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cut_all_from(baremetal_core::switches::CUT_ALL.var().ok().as_deref()))
}

pub(super) fn cut_all_from_frame(raw: Option<&str>) -> u64 {
    raw.map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

pub(super) fn cut_all_for_frames(raw: Option<&str>) -> Option<u64> {
    let v = raw?.trim();
    if v.is_empty() {
        return None;
    }
    v.parse().ok().filter(|&n| n > 0)
}

fn cut_all_window_bounds() -> (u64, Option<u64>) {
    static V: OnceLock<(u64, Option<u64>)> = OnceLock::new();
    *V.get_or_init(|| {
        (
            cut_all_from_frame(
                baremetal_core::switches::CUT_ALL_FROM
                    .var()
                    .ok()
                    .as_deref(),
            ),
            cut_all_for_frames(
                baremetal_core::switches::CUT_ALL_FOR
                    .var()
                    .ok()
                    .as_deref(),
            ),
        )
    })
}

/// Ceiling probe active for this world frame (`BAREMETAL_CUT_ALL` + FROM/FOR window).
pub(super) fn cut_all() -> bool {
    baremetal_core::cut_all_window::active()
}

/// Sync the CUT_ALL window to `frame`; on edge, CPU-complete in-flight fences (s341).
pub(super) fn sync_cut_all_window(frame: u64) {
    if !cut_all_enabled() {
        if baremetal_core::cut_all_window::set_active(false) {
            #[cfg(target_os = "macos")]
            {
                let n = baremetal_metal::gfx::complete_outstanding_flights();
                tracing::warn!(frame, cut_all = 0u8, flights = n, "BAREMETAL_CUT_ALL off");
            }
        }
        return;
    }
    let (from, for_frames) = cut_all_window_bounds();
    let want = baremetal_core::cut_all_window::active_at(true, from, for_frames, frame);
    if baremetal_core::cut_all_window::set_active(want) {
        #[cfg(target_os = "macos")]
        {
            let n = baremetal_metal::gfx::complete_outstanding_flights();
            tracing::warn!(
                frame,
                cut_all = u8::from(want),
                from,
                for_frames,
                flights = n,
                "BAREMETAL_CUT_ALL window"
            );
        }
    }
}

/// Extra mips added to every texture SRV minLOD when `BAREMETAL_CUT_LOD` is set.
pub(super) fn lod_bias_from(raw: Option<&str>) -> f32 {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return 0.0;
    };
    if v == "0" || v.eq_ignore_ascii_case("off") {
        return 0.0;
    }
    v.parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && *n > 0.0)
        .unwrap_or(0.0)
}

pub(super) fn lod_bias() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| lod_bias_from(baremetal_core::switches::CUT_LOD.var().ok().as_deref()))
}

/// 16-digit hex hashes from a comma list (and optional file).
pub(super) fn parse_hash_list(raw: &str) -> HashSet<String> {
    raw.split(|c| c == ',' || c == ';' || c == '\n' || c == ' ')
        .map(str::trim)
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .collect()
}

fn cut_hashes_load() -> HashSet<String> {
    let mut set = HashSet::new();
    if let Ok(v) = baremetal_core::switches::CUT_HASHES.var() {
        set.extend(parse_hash_list(&v));
    }
    if let Ok(path) = baremetal_core::switches::CUT_HASHES_FILE.var() {
        let path = path.trim();
        if !path.is_empty()
            && let Ok(text) = std::fs::read_to_string(path)
        {
            set.extend(parse_hash_list(&text));
        }
    }
    set
}

pub(super) fn cut_hashes() -> &'static HashSet<String> {
    static V: OnceLock<HashSet<String>> = OnceLock::new();
    V.get_or_init(cut_hashes_load)
}

/// Hashes named by `BAREMETAL_AMBIENT_*_PASS` defaults + env (console and stream).
fn ambient_hash_set() -> &'static HashSet<String> {
    static V: OnceLock<HashSet<String>> = OnceLock::new();
    V.get_or_init(|| {
        // Defaults from docs/switches/BAREMETAL_AMBIENT.md and ambient.rs (both profiles).
        let mut set = parse_hash_list(
            "546300fd7f197dfe,34fb51b8a0312e82,2843d1ad7bad2a96,6fad2980c2774c90,\
             816c71f1835ba589,a7cfe758751c20aa,0b922bb75dab88ed,\
             bbdaa9795ee289a6,7642806bb14db28e",
        );
        for key in [
            "BAREMETAL_AMBIENT_PASS",
            "BAREMETAL_AMBIENT_REFLECT_PASS",
            "BAREMETAL_AMBIENT_SKY_PASS",
            "BAREMETAL_AMBIENT_RADIANCE_PASS",
            "BAREMETAL_AMBIENT_AIR_PASS",
        ] {
            if let Ok(v) = std::env::var(key) {
                // `hash` or `hash:table.entry`
                let hash = v.split(':').next().unwrap_or("").trim();
                if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                    set.insert(hash.to_ascii_lowercase());
                }
            }
        }
        set
    })
}

pub(super) fn any_cut_on() -> bool {
    cut_all_enabled()
        || !matches!(shadow_cut(), ShadowCut::Off)
        || small_draws_threshold().is_some()
        || cut_ambient()
        || lod_bias() > 0.0
        || !cut_hashes().is_empty()
}

/// Whether a depth-only D16 target of size `w`×`h` is cut by `mode`.
pub(super) fn cut_shadow_extent(mode: ShadowCut, w: u32, h: u32) -> bool {
    match mode {
        ShadowCut::Off => false,
        ShadowCut::All => true,
        ShadowCut::Far => w.max(h) <= FAR_CASCADE_MAX,
    }
}

/// Per-instance mesh size and total shaded primitives for a direct draw.
pub(super) fn draw_sizes(call: &DrawCall) -> Option<(u32, u32)> {
    match *call {
        DrawCall::Arrays {
            vertex_count,
            instance_count,
            ..
        } => Some((
            vertex_count,
            vertex_count.saturating_mul(instance_count.max(1)),
        )),
        DrawCall::Indexed {
            index_count,
            instance_count,
            ..
        } => Some((
            index_count,
            index_count.saturating_mul(instance_count.max(1)),
        )),
        DrawCall::Mesh { groups } => {
            let n = groups[0].saturating_mul(groups[1]).saturating_mul(groups[2]);
            Some((n, n))
        }
        DrawCall::Rects | DrawCall::InstancedRect => None,
    }
}

fn viewport_area(viewport: Option<Viewport>) -> Option<u32> {
    let v = viewport?;
    if !(v.width.is_finite() && v.height.is_finite()) || v.width <= 0.0 || v.height <= 0.0 {
        return None;
    }
    Some((v.width * v.height) as u32)
}

/// Tiny mesh always cuts; tiny viewport alone keeps large G-buffer work (s339).
pub(super) fn cut_small_draw(
    threshold: u32,
    attach: AttachShape,
    call: &DrawCall,
    viewport: Option<Viewport>,
) -> bool {
    let Some((per_instance, total)) = draw_sizes(call) else {
        return false;
    };
    let mesh_tiny = per_instance < threshold || total < threshold;
    if mesh_tiny {
        return true;
    }
    let viewport_tiny = viewport_area(viewport).is_some_and(|a| a < threshold);
    if !viewport_tiny {
        return false;
    }
    // Keep large G-buffer / character work when only the viewport happened to be tiny.
    if attach.main_colour_or_gbuffer() && total >= threshold {
        return false;
    }
    true
}

pub(super) fn binding_is_ambient(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let set = ambient_hash_set();
    if set.iter().any(|h| lower.contains(h)) {
        return true;
    }
    // Also accept bare 16-hex tokens (prewarm / multi-stage names).
    lower
        .split(|c: char| !c.is_ascii_hexdigit())
        .any(|tok| tok.len() == 16 && set.contains(tok))
}

pub(super) fn binding_in_cut_hashes(name: &str) -> bool {
    let set = cut_hashes();
    if set.is_empty() {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    set.iter().any(|h| lower.contains(h))
        || lower
            .split(|c: char| !c.is_ascii_hexdigit())
            .any(|tok| tok.len() == 16 && set.contains(tok))
}

/// Why a command is dropped before prep, if at all.
pub(super) fn skip_reason(
    shadow: ShadowCut,
    small: Option<u32>,
    ambient: bool,
    is_ambient_cmd: bool,
    binding_name: Option<&str>,
    attach: Option<AttachShape>,
    call: Option<&DrawCall>,
    viewport: Option<Viewport>,
    is_clear: bool,
) -> Option<CutKind> {
    if cut_all() {
        return Some(CutKind::All);
    }
    if let Some(name) = binding_name
        && binding_in_cut_hashes(name)
    {
        return Some(CutKind::Hash);
    }
    if ambient && (is_ambient_cmd || binding_name.is_some_and(binding_is_ambient)) {
        return Some(CutKind::Ambient);
    }
    if let Some(shape) = attach
        && let Some((w, h)) = shape.depth_only_d16()
        && cut_shadow_extent(shadow, w, h)
        && (call.is_some() || is_clear)
    {
        return Some(CutKind::Shadow);
    }
    if let (Some(n), Some(shape), Some(call)) = (small, attach, call)
        && cut_small_draw(n, shape, call, viewport)
    {
        return Some(CutKind::Small);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::DrawCall;

    fn indexed(indices: u32, instances: u32) -> DrawCall {
        DrawCall::Indexed {
            index_count: indices,
            instance_count: instances,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
            wide: true,
        }
    }

    #[test]
    fn shadow_cut_parses_off_far_and_all() {
        assert_eq!(shadow_cut_from(None), ShadowCut::Off);
        assert_eq!(shadow_cut_from(Some("0")), ShadowCut::Off);
        assert_eq!(shadow_cut_from(Some("far")), ShadowCut::Far);
        assert_eq!(shadow_cut_from(Some("FAR")), ShadowCut::Far);
        assert_eq!(shadow_cut_from(Some("1")), ShadowCut::All);
        assert_eq!(shadow_cut_from(Some("all")), ShadowCut::All);
    }

    #[test]
    fn far_cascade_keeps_near_1536_and_cuts_768() {
        assert!(!cut_shadow_extent(ShadowCut::Far, 1536, 1536));
        assert!(cut_shadow_extent(ShadowCut::Far, 768, 768));
        assert!(cut_shadow_extent(ShadowCut::All, 1536, 1536));
        assert!(!cut_shadow_extent(ShadowCut::Off, 768, 768));
    }

    #[test]
    fn depth_only_d16_is_shadow_shape() {
        let shadow = AttachShape {
            color_count: 0,
            depth: Some((Format::D16Unorm, 768, 768)),
        };
        assert_eq!(shadow.depth_only_d16(), Some((768, 768)));
        let gbuffer = AttachShape {
            color_count: 3,
            depth: Some((Format::D32FloatS8, 1280, 720)),
        };
        assert!(gbuffer.main_colour_or_gbuffer());
        assert!(gbuffer.depth_only_d16().is_none());
    }

    #[test]
    fn small_draws_skip_decoration_including_instanced_gbuffer() {
        let gbuffer = AttachShape {
            color_count: 4,
            depth: Some((Format::D32FloatS8, 1280, 720)),
        };
        let deco = indexed(3, 1);
        assert!(cut_small_draw(64, gbuffer, &deco, None));
        let body = indexed(5000, 1);
        assert!(!cut_small_draw(64, gbuffer, &body, None));
        let instanced = indexed(3, 200);
        // Per-instance mesh under N → decoration even into G-buffer (s339: old keep hid these).
        assert!(cut_small_draw(64, gbuffer, &instanced, None));
        assert!(cut_small_draw(
            64,
            AttachShape {
                color_count: 1,
                depth: None
            },
            &instanced,
            None
        ));
    }

    #[test]
    fn small_draws_viewport_keep_only_for_large_gbuffer_mesh() {
        let gbuffer = AttachShape {
            color_count: 4,
            depth: Some((Format::D32FloatS8, 1280, 720)),
        };
        let body = indexed(5000, 1);
        let tiny = Viewport {
            x: 0.0,
            y: 0.0,
            width: 4.0,
            height: 4.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        // Large mesh + tiny viewport into G-buffer: keep.
        assert!(!cut_small_draw(64, gbuffer, &body, Some(tiny)));
        // Same viewport into a non-gbuffer target: cut.
        assert!(cut_small_draw(
            64,
            AttachShape {
                color_count: 1,
                depth: None
            },
            &body,
            Some(tiny)
        ));
    }

    #[test]
    fn small_draws_use_viewport_footprint() {
        let attach = AttachShape {
            color_count: 1,
            depth: None,
        };
        let call = indexed(200, 1);
        let tiny = Viewport {
            x: 0.0,
            y: 0.0,
            width: 4.0,
            height: 4.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert!(cut_small_draw(64, attach, &call, Some(tiny)));
    }

    #[test]
    fn ambient_hashes_match_known_passes_and_radiance() {
        assert!(binding_is_ambient("546300fd7f197dfe"));
        assert!(binding_is_ambient("cs:34fb51b8a0312e82"));
        assert!(binding_is_ambient("compute bbdaa9795ee289a6"));
        assert!(binding_is_ambient("compute 7642806bb14db28e"));
        assert!(!binding_is_ambient("deadbeefdeadbeef"));
    }

    #[test]
    fn parse_hash_list_filters_16_hex() {
        let s = parse_hash_list("546300fd7f197dfe, short, AABBCCDDEEFF0011\nnot-a-hash");
        assert!(s.contains("546300fd7f197dfe"));
        assert!(s.contains("aabbccddeeff0011"));
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn skip_reason_orders_hash_ambient_shadow_small() {
        let shadow_attach = AttachShape {
            color_count: 0,
            depth: Some((Format::D16Unorm, 768, 768)),
        };
        // Hash list empty in unit tests (env unset) — ambient still first among the rest.
        assert_eq!(
            skip_reason(
                ShadowCut::Far,
                Some(64),
                true,
                true,
                None,
                Some(shadow_attach),
                Some(&indexed(3, 1)),
                None,
                false,
            ),
            Some(CutKind::Ambient)
        );
        assert_eq!(
            skip_reason(
                ShadowCut::Far,
                Some(64),
                false,
                false,
                None,
                Some(shadow_attach),
                Some(&indexed(9000, 1)),
                None,
                false,
            ),
            Some(CutKind::Shadow)
        );
        assert_eq!(
            skip_reason(
                ShadowCut::Off,
                Some(64),
                false,
                false,
                None,
                Some(AttachShape {
                    color_count: 1,
                    depth: None,
                }),
                Some(&indexed(3, 1)),
                None,
                false,
            ),
            Some(CutKind::Small)
        );
        assert_eq!(
            skip_reason(
                ShadowCut::All,
                None,
                false,
                false,
                None,
                Some(shadow_attach),
                None,
                None,
                true,
            ),
            Some(CutKind::Shadow)
        );
    }

    #[test]
    fn lod_bias_parses_positive_mips() {
        assert_eq!(lod_bias_from(None), 0.0);
        assert_eq!(lod_bias_from(Some("0")), 0.0);
        assert_eq!(lod_bias_from(Some("2")), 2.0);
        assert_eq!(lod_bias_from(Some("-1")), 0.0);
    }

    #[test]
    fn small_threshold_parses() {
        assert_eq!(small_draws_threshold_from(None), None);
        assert_eq!(small_draws_threshold_from(Some("64")), Some(64));
        assert_eq!(small_draws_threshold_from(Some("0")), None);
    }

    #[test]
    fn cut_all_parses() {
        assert!(!cut_all_from(None));
        assert!(!cut_all_from(Some("0")));
        assert!(cut_all_from(Some("1")));
        assert!(cut_all_from(Some("on")));
        assert_eq!(cut_all_from_frame(None), 0);
        assert_eq!(cut_all_from_frame(Some("3500")), 3500);
        assert_eq!(cut_all_for_frames(None), None);
        assert_eq!(cut_all_for_frames(Some("0")), None);
        assert_eq!(cut_all_for_frames(Some("1500")), Some(1500));
        assert!(baremetal_core::cut_all_window::active_at(
            true,
            3500,
            Some(1500),
            4000
        ));
        assert!(!baremetal_core::cut_all_window::active_at(
            true,
            3500,
            Some(1500),
            5000
        ));
    }

    #[test]
    fn cut_all_skip_reason_overrides_other_predicates() {
        // Without CUT_ALL in-process, ambient still wins among ordinary predicates.
        assert_eq!(
            skip_reason(
                ShadowCut::All,
                Some(64),
                true,
                true,
                Some("546300fd7f197dfe"),
                Some(AttachShape {
                    color_count: 0,
                    depth: Some((Format::D16Unorm, 768, 768)),
                }),
                Some(&indexed(8, 1)),
                None,
                false,
            ),
            Some(CutKind::Ambient)
        );
    }
}
