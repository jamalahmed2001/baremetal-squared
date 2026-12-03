//! `BAREMETAL_TRANSIENT_TARGETS`: Memoryless attachments when DENY_SHADER, and Store DontCare
//! when later passes clear the same attachment (pass proof).

use super::*;
use objc2::rc::Retained;

/// Texture object identity for attachment matching within a submission.
pub(super) fn tex_key(t: &Texture) -> usize {
    Retained::as_ptr(&t.tex) as usize
}

/// Create as Memoryless when the title denied shader access (D3D12 DENY_SHADER_RESOURCE).
pub(crate) fn create_eligible(d: &TextureDesc) -> bool {
    d.render_target
        && d.deny_shader_resource
        && !d.unordered_access
        && matches!(d.dim, TexDim::D2 | TexDim::D2Array)
        && d.mips == 1
}

/// Whether a later pass in `rest` still needs this attachment's stored contents.
pub(super) fn store_needed_later(tex: usize, color_slot: Option<usize>, rest: &[Pass<'_, Metal>]) -> bool {
    for pass in rest {
        match pass {
            Pass::Render(rp) => {
                if let Some(slot) = color_slot {
                    if let Some(c) = rp.color.get(slot) {
                        if tex_key(c.texture) == tex && c.clear.is_none() {
                            return true;
                        }
                    }
                } else if let Some(d) = &rp.depth {
                    if tex_key(d.texture) == tex && d.clear.is_none() && d.clear_stencil.is_none() {
                        return true;
                    }
                }
            }
            Pass::Blit(ops) => {
                for op in ops {
                    if blit_reads_tex(op, tex) {
                        return true;
                    }
                }
            }
            Pass::ClearColorRects { target, .. } => {
                if tex_key(target) == tex {
                    return true;
                }
            }
            Pass::Ambient(_) | Pass::Upscale(_) | Pass::Compute(_) => {}
        }
    }
    false
}

fn blit_reads_tex(op: &BlitOp<'_, Metal>, tex: usize) -> bool {
    match op {
        BlitOp::CopyTexture { src, .. } | BlitOp::CopyTextureToBuffer { src, .. } => tex_key(src) == tex,
        BlitOp::CopyDepthPlane { texture, .. } => tex_key(texture) == tex,
        _ => false,
    }
}

/// Load/store for a Memoryless attachment: never Store, Clear when asked else DontCare.
pub(super) fn memoryless_actions(clear: bool) -> (MTLLoadAction, MTLStoreAction) {
    let load = if clear {
        MTLLoadAction::Clear
    } else {
        MTLLoadAction::DontCare
    };
    (load, MTLStoreAction::DontCare)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_eligible_needs_deny_shader_and_rt() {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 64, 64);
        assert!(!create_eligible(&d));
        d.render_target = true;
        assert!(!create_eligible(&d));
        d.deny_shader_resource = true;
        assert!(create_eligible(&d));
        d.unordered_access = true;
        assert!(!create_eligible(&d));
    }

    #[test]
    fn store_needed_when_next_pass_loads_same_color() {
        // Built with real Metal textures in render_target_tests; this covers the clear case with empty rest.
        assert!(!store_needed_later(1, Some(0), &[]));
    }
}
