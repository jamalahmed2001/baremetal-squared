//! Store DontCare when the next pass clears the same attachment (`BAREMETAL_METAL_STORE_ELIDE`).

use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct StoreElide {
    pub color: [bool; 8],
    pub depth: bool,
    pub stencil: bool,
}

/// Minimum `(width, height)` across all attachments of `rp` (the effective Metal render area).
#[cfg_attr(not(test), allow(dead_code))]
fn render_pass_min_area(rp: &RenderPass<'_, Metal>) -> (usize, usize) {
    let mut area = (usize::MAX, usize::MAX);
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.iter().map(|d| d.texture))
    {
        area = (area.0.min(t.tex.width()), area.1.min(t.tex.height()));
    }
    area
}

/// For each render pass, which attachments may omit Store because the next pass fully clears them.
pub(super) fn plan(passes: &[Pass<'_, Metal>]) -> Vec<StoreElide> {
    let mut out = vec![StoreElide::default(); passes.len()];
    for (i, pass) in passes.iter().enumerate() {
        let Pass::Render(rp) = pass else { continue };
        let Some(Pass::Render(next)) = passes.get(i + 1) else { continue };
        let next_area = render_pass_min_area(next);
        let fits_next = |t: &Texture| t.tex.width() == next_area.0 && t.tex.height() == next_area.1;
        // Fail closed if `rp.color` binds two slots sharing the same root texture.
        let mut dup_root = false;
        for a in 0..rp.color.len() {
            let ra = attachment_key(rp.color[a].texture).0;
            if rp
                .color
                .iter()
                .skip(a + 1)
                .any(|c| attachment_key(c.texture).0 == ra)
            {
                dup_root = true;
                break;
            }
        }
        if !dup_root {
            for (slot, c) in rp.color.iter().enumerate().take(8) {
                if next.color.iter().any(|n| {
                    n.clear.is_some()
                        && same_attachment_tex(n.texture, c.texture)
                        && fits_next(n.texture)
                }) {
                    out[i].color[slot] = true;
                }
            }
        }
        if let Some(d) = &rp.depth {
            if let Some(n) = &next.depth
                && same_attachment_tex(n.texture, d.texture)
                && fits_next(n.texture)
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

        // Clipped render area: if `next` co-binds a smaller attachment, Metal only clears `min_w x min_h`,
        // leaving the outer region of `large` live — must NOT mark `large` DontCare!
        let mut ld = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        ld.render_target = true;
        let large = metal.create_texture(&ld).unwrap();
        let draw_large = pass_color(&large, None);
        let clipped_clear = RenderPass {
            color: vec![
                ColorTarget { texture: &large, clear: Some([0.0; 4]) },
                ColorTarget { texture: &other, clear: Some([0.0; 4]) },
            ],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let clipped = plan(&[Pass::Render(draw_large), Pass::Render(clipped_clear)]);
        assert!(
            !clipped[0].color[0],
            "clipped clear (co-bound smaller 8x8 attachment) must not elide 16x16 store"
        );
    }
}
