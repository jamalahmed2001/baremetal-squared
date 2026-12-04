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
            if next.color.iter().any(|n| n.clear.is_some() && attachment_key(n.texture) == attachment_key(c.texture)) {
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
