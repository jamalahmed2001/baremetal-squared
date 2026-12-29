//! `BAREMETAL_TRACE_SLAB_FRAMES=<start>,<end>`: SLABDRAW/SLABPRESENT for PresentX indices in range.

use baremetal_backend::resources::{DrawState, Viewport};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Historic heap-unready sample colour from the magenta-terrain audit.
pub(crate) const HISTORIC_MAGENTA: [u8; 3] = [91, 1, 71];
/// `BAREMETAL_MAGENTA` clear colour.
pub(crate) const MAGIC_MAGENTA: [u8; 3] = [255, 0, 255];
/// Blank YCbCr movie planes convert to this green.
pub(crate) const BLANK_MOVIE_GREEN: [u8; 3] = [0, 193, 0];

/// Inclusive present-index window, or `None` when the switch is unset/invalid.
fn window() -> Option<(u64, u64)> {
    static W: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_SLAB_FRAMES").ok()?;
        parse_window(&v)
    })
}

/// `start,end` with `start <= end` and both ≥ 1. Empty / typo → `None` (fail closed: stay off).
pub(crate) fn parse_window(v: &str) -> Option<(u64, u64)> {
    let mut parts = v.split(',').map(str::trim).filter(|p| !p.is_empty());
    let start: u64 = parts.next()?.parse().ok()?;
    let end: u64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || start == 0 || end == 0 || start > end {
        return None;
    }
    Some((start, end))
}

pub(crate) fn in_window(frame: u64, start: u64, end: u64) -> bool {
    frame >= start && frame <= end
}

/// Whether the switch is set to a valid window (one load when off).
pub(crate) fn enabled() -> bool {
    window().is_some()
}

/// Present index of the frame currently being recorded (`queue::frames()` already presented).
pub(crate) fn recording_frame() -> u64 {
    crate::queue::frames().saturating_add(1)
}

/// Classify a solid RGB sample against the known slab / movie / debug colours.
pub(crate) fn classify_solid_rgb(rgb: [u8; 3]) -> &'static str {
    match rgb {
        HISTORIC_MAGENTA => "historic_magenta_heap_unready",
        MAGIC_MAGENTA => "magic_magenta_debug_clear",
        BLANK_MOVIE_GREEN => "blank_movie_ycbcr",
        [0, 0, 0] => "exact_black",
        _ => "other",
    }
}

/// Uniform exact-black right half supports absent RT / clear / zero sample, not heap magenta.
pub(crate) fn hypothesis_for_solid(rgb: [u8; 3]) -> &'static str {
    match classify_solid_rgb(rgb) {
        "historic_magenta_heap_unready" => "C_heap_texture_unready",
        "magic_magenta_debug_clear" => "debug_magenta_clear",
        "blank_movie_ycbcr" => "A_video_plane",
        "exact_black" => "C_absent_or_uncleared_surface",
        _ => "D_or_composite_unknown",
    }
}

fn format_viewport(v: Option<Viewport>) -> String {
    match v {
        Some(Viewport { x, y, width, height, .. }) => {
            format!("vp={x:.1},{y:.1},{width:.1}x{height:.1}")
        }
        None => "vp=none".into(),
    }
}

fn format_scissor(s: Option<[i32; 4]>) -> String {
    match s {
        Some([l, t, r, b]) => format!("sc={l},{t},{r},{b}"),
        None => "sc=none".into(),
    }
}

/// One line for a recorded graphics draw inside the window.
pub(crate) fn format_draw(
    frame: u64,
    state: &DrawState,
    color_targets: usize,
    has_depth: bool,
) -> String {
    format!(
        "SLABDRAW frame={frame} colors={color_targets} depth={} {} {}",
        has_depth as u8,
        format_viewport(state.viewport),
        format_scissor(state.scissor),
    )
}

static DRAWS: AtomicU64 = AtomicU64::new(0);
static NARROW: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);

/// Viewport/scissor that cannot cover a 1920-wide present (right-half black candidate).
pub(crate) fn covers_less_than_half_width(state: &DrawState, present_w: f32) -> bool {
    let half = present_w * 0.5;
    if let Some(v) = state.viewport {
        if v.width + v.x < half {
            return true;
        }
    }
    if let Some([_l, _t, r, _b]) = state.scissor {
        if (r as f32) < half {
            return true;
        }
    }
    false
}

/// Record a graphics draw when the next present is inside the window. Zero-cost when off.
pub(crate) fn note_draw(state: &DrawState, color_targets: usize, has_depth: bool) {
    let Some((start, end)) = window() else { return };
    let frame = recording_frame();
    if !in_window(frame, start, end) {
        return;
    }
    DRAWS.fetch_add(1, Ordering::Relaxed);
    if covers_less_than_half_width(state, 1920.0) {
        NARROW.fetch_add(1, Ordering::Relaxed);
    }
    let prev = LAST_FRAME.swap(frame, Ordering::Relaxed);
    if prev != frame {
        eprintln!(
            "SLABWINDOW frame={frame} window={start}..={end} (recording)"
        );
    }
    eprintln!("{}", format_draw(frame, state, color_targets, has_depth));
}

/// Present summary for a frame in the window (from the every-64 dropped-work path, or tests).
pub(crate) fn on_present(frame: u64, zero_texture_reads: u64, unimplemented_zero: u64) {
    let Some((start, end)) = window() else { return };
    if !in_window(frame, start, end) {
        return;
    }
    let draws = DRAWS.swap(0, Ordering::Relaxed);
    let narrow = NARROW.swap(0, Ordering::Relaxed);
    eprintln!(
        "SLABPRESENT frame={frame} draws={draws} narrow_vp_or_sc={narrow} \
         zero_texture_reads={zero_texture_reads} unimplemented_zero={unimplemented_zero}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::Viewport;

    #[test]
    fn slab_trace_parse_window_accepts_inclusive_range() {
        assert_eq!(parse_window("1595,1605"), Some((1595, 1605)));
        assert_eq!(parse_window("1600,1600"), Some((1600, 1600)));
        assert_eq!(parse_window(" 1 , 2 "), Some((1, 2)));
    }

    #[test]
    fn slab_trace_parse_window_fails_closed_on_typos() {
        assert_eq!(parse_window(""), None);
        assert_eq!(parse_window("1600"), None);
        assert_eq!(parse_window("0,10"), None);
        assert_eq!(parse_window("10,0"), None);
        assert_eq!(parse_window("20,10"), None);
        assert_eq!(parse_window("1,2,3"), None);
        assert_eq!(parse_window("a,b"), None);
        assert_eq!(parse_window("1600,"), None);
    }

    #[test]
    fn slab_trace_in_window_is_inclusive() {
        assert!(in_window(1600, 1595, 1605));
        assert!(in_window(1595, 1595, 1605));
        assert!(in_window(1605, 1595, 1605));
        assert!(!in_window(1594, 1595, 1605));
        assert!(!in_window(1606, 1595, 1605));
    }

    #[test]
    fn slab_trace_exact_black_ranks_hypothesis_c_not_video_or_magenta() {
        assert_eq!(classify_solid_rgb([0, 0, 0]), "exact_black");
        assert_eq!(
            hypothesis_for_solid([0, 0, 0]),
            "C_absent_or_uncleared_surface"
        );
        assert_eq!(
            hypothesis_for_solid(HISTORIC_MAGENTA),
            "C_heap_texture_unready"
        );
        assert_eq!(hypothesis_for_solid(BLANK_MOVIE_GREEN), "A_video_plane");
        assert_eq!(
            hypothesis_for_solid(MAGIC_MAGENTA),
            "debug_magenta_clear"
        );
        assert_ne!(hypothesis_for_solid([0, 0, 0]), "A_video_plane");
        assert_ne!(
            classify_solid_rgb([0, 0, 0]),
            "historic_magenta_heap_unready"
        );
    }

    #[test]
    fn slab_trace_format_draw_names_viewport_and_scissor() {
        let state = DrawState {
            viewport: Some(Viewport {
                x: 0.0,
                y: 0.0,
                width: 467.0,
                height: 1080.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }),
            scissor: Some([0, 0, 467, 1080]),
            stencil_ref: 0,
            quad_sample_mask: None,
            blend_factor: [1.0; 4],
        };
        let line = format_draw(1600, &state, 1, true);
        assert!(line.contains("SLABDRAW frame=1600"), "{line}");
        assert!(line.contains("vp=0.0,0.0,467.0x1080.0"), "{line}");
        assert!(line.contains("sc=0,0,467,1080"), "{line}");
        assert!(line.contains("colors=1"), "{line}");
        assert!(covers_less_than_half_width(&state, 1920.0));
        let wide = DrawState {
            viewport: Some(Viewport {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }),
            scissor: Some([0, 0, 1920, 1080]),
            ..state
        };
        assert!(!covers_less_than_half_width(&wide, 1920.0));
    }

    #[test]
    fn slab_trace_enabled_is_off_without_env() {
        // No test sets BAREMETAL_TRACE_SLAB_FRAMES; stay zero-cost / off.
        assert!(!enabled());
    }
}
