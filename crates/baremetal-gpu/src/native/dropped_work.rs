//! Work the host drops, or stands in for with zeros, that no other counter shows (#17). The
//! counters are always kept (one relaxed add where the work is skipped); the "dropped or zeroed
//! work so far" line that prints them, every 64 presents beside "native draws so far", is a
//! diagnostic under `BAREMETAL_TRACE_FRAME_TIME`, which the regression gate runs with.

use std::sync::atomic::AtomicU64;

/// `ClearDepthStencilView` calls with rectangles: the native host has no partial depth clear, so
/// they are dropped (`glue::clear_dsv`).
#[cfg(target_os = "macos")]
pub(crate) static DEPTH_RECT_CLEARS: AtomicU64 = AtomicU64::new(0);

/// Texture reads (`Job::read` in `textures/staging.rs`) that found a never-uploaded texture all
/// zeros and skipped its upload on the guess that fresh host textures start zeroed. Counts reads,
/// not textures: one texture can be read so several times, and a read whose job turns out stale
/// is counted too.
pub(crate) static ZERO_TEXTURE_READS: AtomicU64 = AtomicU64::new(0);

/// The counters above, with all the title's shader refusals (past `ShaderStats`' detail cap too)
/// and the calls to unimplemented imports that returned 0 (`--unimplemented zero`).
#[cfg(target_os = "macos")]
pub(crate) fn log(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !baremetal_core::switch_on!(baremetal_core::switches::TRACE_FRAME_TIME) {
        return;
    }
    let shaders_refused = super::glue::with_title(|t| t.shaders.refusals()).unwrap_or_default();
    let unimplemented_zero = baremetal_core::trace_counters::UNIMPLEMENTED_ZEROS.load(Relaxed);
    let zero_texture_reads = ZERO_TEXTURE_READS.load(Relaxed);
    tracing::info!(
        frame,
        depth_rect_clears = DEPTH_RECT_CLEARS.load(Relaxed),
        zero_texture_reads,
        shaders_refused,
        unimplemented_zero,
        "dropped or zeroed work so far"
    );
    super::slab_trace::on_present(frame, zero_texture_reads, unimplemented_zero);
}
