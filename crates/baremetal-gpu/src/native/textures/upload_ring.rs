//! Staged sampled-texture uploads through the Metal upload ring (#745).

use super::{Level, UNORDERED_ACCESS, upload_levels};
use baremetal_metal::gfx::Texture;
use baremetal_metal::{metal::Metal, texture_upload::TextureUpload};

/// `true` = handled under TITLE (no offlock PendingUpload). `false` = ring off, keep offlock.
pub(super) fn try_stage_under_title(
    metal: &Metal,
    texture: &Texture,
    gpu_written: bool,
    render_target: bool,
    flags: u32,
    levels: &[Level],
) -> bool {
    if !metal.texture_upload_ring_enabled() {
        return false;
    }
    if gpu_written || render_target || flags & UNORDERED_ACCESS != 0 {
        upload_levels(metal, texture, levels);
        return true;
    }

    let min_bytes = metal.texture_upload_ring_min_bytes();
    let mut uploads = Vec::new();
    let mut staged_bytes = 0u64;
    for level in levels {
        if level.texels.len() < min_bytes {
            upload_levels(metal, texture, std::slice::from_ref(level));
            continue;
        }
        staged_bytes += level.texels.len() as u64;
        uploads.push(TextureUpload {
            mip: level.mip,
            slice: level.slice,
            rows: level.rows.clone(),
            bytes: &level.texels,
            row_pitch: level.row,
            slice_pitch: level.slice_pitch,
        });
    }
    if uploads.is_empty() {
        return true;
    }
    if metal.stage_texture_upload(texture, &uploads) {
        baremetal_metal::frame_time::count(
            baremetal_metal::frame_time::Metric::TextureUploadBytes,
            staged_bytes,
        );
        return true;
    }
    for level in levels
        .iter()
        .filter(|level| level.texels.len() >= min_bytes)
    {
        upload_levels(metal, texture, std::slice::from_ref(level));
    }
    true
}
