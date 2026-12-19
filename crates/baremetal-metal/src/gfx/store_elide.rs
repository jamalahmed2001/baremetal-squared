//! Store DontCare when the next pass clears the same attachment (`BAREMETAL_METAL_STORE_ELIDE`).

use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct StoreElide {
    pub color: [bool; 8],
    pub depth: bool,
    pub stencil: bool,
}

/// For each render pass, which attachments may omit Store because the next pass clears them.
pub(super) fn plan(passes: &[Pass<'_, Metal>]) -> Vec<StoreElide> {
    let mut out = vec![StoreElide::default(); passes.len()];
    for (i, pass) in passes.iter().enumerate() {
        let Pass::Render(rp) = pass else { continue };
        let Some(Pass::Render(next)) = passes.get(i + 1) else { continue };
        for (slot, c) in rp.color.iter().enumerate().take(8) {
            if next
                .color
                .iter()
                .any(|n| n.clear.is_some() && attachment_key(n.texture) == attachment_key(c.texture))
            {
                out[i].color[slot] = true;
            }
        }
        if let Some(d) = &rp.depth {
            let key = attachment_key(d.texture);
            if let Some(n) = &next.depth
                && attachment_key(n.texture) == key
            {
                out[i].depth = n.clear.is_some();
                out[i].stencil = n.clear_stencil.is_some();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::{
        ColorTarget, Format, Pass, RenderPass, ResourceBackend as _, TextureDesc,
    };

    fn color_rt(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn pass_color<'a>(tex: &'a Texture, clear: Option<[f64; 4]>) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear,
            }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn store_elide_marks_attachment_cleared_by_the_next_pass() {
        let metal = Metal::new().expect("Metal device");
        let color = color_rt(&metal);
        let other = color_rt(&metal);
        let draw = pass_color(&color, None);
        let clear = pass_color(&color, Some([0.0; 4]));
        let unrelated = pass_color(&other, Some([1.0; 4]));
        let planned = plan(&[
            Pass::Render(draw),
            Pass::Render(clear),
            Pass::Render(unrelated),
        ]);
        assert!(planned[0].color[0], "next pass clears this colour");
        assert!(!planned[1].color[0], "next clear is a different target");
        assert!(!planned[2].color[0], "last pass has no follower");
    }
}
