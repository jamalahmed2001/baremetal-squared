//! Resolves the mip and layer range of a 2D unordered-access clear.

use std::rc::Rc;

use victory_backend::resources::{Format, GraphicsBackend, TextureDesc, ViewDesc};

use super::host::ClearTarget;

/// `VICTORY_UAV_CLEAR_REGIONS=0`: whole-level slice-zero UAV clears for render targets only.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UAV_CLEAR_REGIONS").as_deref() != Ok("0"))
}

pub(super) fn placed_texture(view: &crate::descriptor::View) -> Option<(u64, &[u32; 14])> {
    let crate::descriptor::View::Placed(true, resource, d) = view else {
        return None;
    };
    (resource[0] > 1).then(|| (u64::from(d[10]) | u64::from(d[11]) << 32, resource))
}

pub(super) fn target<B: GraphicsBackend>(
    backend: &B,
    texture: Rc<B::Texture>,
    desc: &TextureDesc,
    mip: usize,
    slices: Option<(u32, u32)>,
    attachable: bool,
) -> Option<ClearTarget<B>> {
    // A UAV-only texture is cleared by blitting from a scratch color attachment. Only
    // use scratch formats known to be renderable on Apple Silicon.
    if !attachable && !scratch_format(desc.format) {
        return None;
    }
    let (first, count) = slices.unwrap_or((0, u32::MAX));
    let first = first as usize;
    let available = desc.depth_or_layers.checked_sub(first)?;
    let count = if count == u32::MAX {
        available
    } else {
        count as usize
    };
    if mip >= desc.mips || count == 0 || count > available {
        return None;
    }
    let target = if (mip, first, count) == (0, 0, 1) {
        texture
    } else {
        let view = ViewDesc {
            format: desc.format,
            mips: (mip, 1),
            slices: (first, count),
            swizzle: ViewDesc::IDENTITY,
        };
        let made = if count == 1 {
            backend.create_texture_view(&texture, &view)
        } else {
            backend.create_layered_target_view(&texture, &view)
        };
        Rc::new(made.ok()?)
    };
    Some(if attachable {
        ClearTarget::Texture(target, Some(desc.format))
    } else {
        ClearTarget::StagedTexture(target, Some(desc.format))
    })
}

fn scratch_format(format: Format) -> bool {
    use Format::*;
    matches!(
        format,
        R8Unorm
            | R8Uint
            | R8Sint
            | R16Float
            | R16Uint
            | R16Sint
            | R32Float
            | R32Uint
            | R32Sint
            | Rgba8Unorm
            | Rgba8Uint
            | Rgba8Sint
            | Rgba16Float
            | Rgba16Uint
            | Rgba16Sint
            | Rgba32Float
            | Rgba32Uint
            | Rgba32Sint
    )
}
