//! Provably-dead TBDR `MTLStoreAction::DontCare` store elision (`BAREMETAL_CROSS_GAP_STORE_ELIDE` /
//! `BAREMETAL_ADJACENT_CLEAR_DONTCARE`).
//!
//! Single O(N) backward-liveness planner over one command-buffer slice: marks a render attachment's
//! store `DontCare` only when a later render pass in the same CB slice fully overwrites the exact
//! same `(attachment_key, target_layers)` subresource via full-extent `Clear` or D3D12
//! `DiscardResource` (`discard_color_mask` / `discard_depth`) with zero intervening texture reads,
//! blits, ambient/upscale passes, aliased buffer/heap accesses, or loads of that root texture.

use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StoreElide {
    pub color: [bool; 8],
    pub depth: bool,
    pub stencil: bool,
}

impl StoreElide {
    #[inline]
    pub(super) fn color_mask(self) -> u8 {
        let mut mask = 0u8;
        for (i, &kill) in self.color.iter().enumerate() {
            if kill {
                mask |= 1u8 << i;
            }
        }
        mask
    }
}

type AttId = (usize, u64, u64, u64, u64, u64, u64);

const LIVENESS_CAP: usize = 32;

/// Minimum `(width, height)` across all attachments of `rp` (effective Metal render area).
/// A `LoadAction::Clear` only clears the full texture when `t.width == area.0 && t.height == area.1`.
#[inline]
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

/// Strict fail-closed texture-read/write predicate: only DXIL-proven `buffer_only` dispatches/draws
/// with complete ranges and zero texture/typed-buffer access pass.
#[inline]
fn heap_access_may_read_or_touch_textures(access: &crate::backend::HeapAccess<'_>) -> bool {
    !access.buffer_only
        || access.writes_textures
        || access.unbounded_textures
        || access.unbounded_texture_writes()
        || access.reads_typed_buffers
        || !access.ranges_complete
}

/// True when `tex` may alias raw buffer or `MTLHeap` memory (cannot cross a `buffer_only` gap).
#[inline]
fn tex_may_alias_buffer_or_heap(tex: &Texture) -> bool {
    tex.tex.buffer().is_some() || MTLResource::heap(&*tex.tex).is_some()
}

/// O(N) backward liveness scan over `passes[start..end]` returning per-pass `StoreElide`.
pub(super) fn plan_slice(
    passes: &[Pass<'_, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    end: usize,
) -> Vec<StoreElide> {
    let n = end.saturating_sub(start);
    let mut out = vec![StoreElide::default(); n];
    if n == 0 {
        return out;
    }
    // `(att_id, target_layers, aliased_buffer_or_heap)`
    let mut killed_color: Vec<(AttId, usize, bool)> = Vec::with_capacity(8);
    let mut killed_depth: Vec<(AttId, usize, bool)> = Vec::with_capacity(4);
    let mut killed_stencil: Vec<(AttId, usize, bool)> = Vec::with_capacity(4);

    let clear_all = |cc: &mut Vec<(AttId, usize, bool)>,
                     cd: &mut Vec<(AttId, usize, bool)>,
                     cs: &mut Vec<(AttId, usize, bool)>| {
        cc.clear();
        cd.clear();
        cs.clear();
    };
    let drop_aliased = |cc: &mut Vec<(AttId, usize, bool)>,
                        cd: &mut Vec<(AttId, usize, bool)>,
                        cs: &mut Vec<(AttId, usize, bool)>| {
        cc.retain(|&(_, _, aliased)| !aliased);
        cd.retain(|&(_, _, aliased)| !aliased);
        cs.retain(|&(_, _, aliased)| !aliased);
    };
    let drop_root = |set: &mut Vec<(AttId, usize, bool)>, root: usize| {
        set.retain(|&(id, _, _)| id.0 != root);
    };
    let contains_exact = |set: &[(AttId, usize, bool)], id: AttId, layers: usize| {
        set.iter().any(|&(eid, el, _)| eid == id && el == layers)
    };
    let insert_exact =
        |set: &mut Vec<(AttId, usize, bool)>, id: AttId, layers: usize, aliased: bool| {
            // Evict any other view of the same root so partial/aliased views never collide.
            set.retain(|&(existing, _, _)| existing.0 != id.0);
            if set.len() >= LIVENESS_CAP {
                set.clear();
            }
            set.push((id, layers, aliased));
        };

    for local in (0..n).rev() {
        let idx = start + local;
        if matches!(ambient_passes.get(idx), Some(Some(_))) {
            clear_all(&mut killed_color, &mut killed_depth, &mut killed_stencil);
            continue;
        }
        match &passes[idx] {
            Pass::Ambient(_)
            | Pass::Upscale(_)
            | Pass::ClearColorRects { .. }
            | Pass::Blit(_) => {
                clear_all(&mut killed_color, &mut killed_depth, &mut killed_stencil);
            }
            Pass::Compute(dispatches) => {
                if dispatches
                    .iter()
                    .any(|d| heap_access_may_read_or_touch_textures(&d.heap_access))
                {
                    clear_all(&mut killed_color, &mut killed_depth, &mut killed_stencil);
                } else {
                    // Even a `buffer_only` compute pass can read buffer-backed or heap-placed textures.
                    drop_aliased(&mut killed_color, &mut killed_depth, &mut killed_stencil);
                }
            }
            Pass::Render(rp) => {
                // Step A (end of pass — StoreAction): match exact `(attachment_key, target_layers)`.
                // Fail closed if `rp.color` binds two slots sharing the same root texture.
                let mut dup_root = false;
                for i in 0..rp.color.len() {
                    let ri = attachment_key(rp.color[i].texture).0;
                    if rp
                        .color
                        .iter()
                        .skip(i + 1)
                        .any(|c| attachment_key(c.texture).0 == ri)
                    {
                        dup_root = true;
                        break;
                    }
                }
                let mut entry = StoreElide::default();
                if !dup_root {
                    for (i, c) in rp.color.iter().enumerate().take(8) {
                        if contains_exact(
                            &killed_color,
                            attachment_key(c.texture),
                            c.texture.target_layers,
                        ) {
                            entry.color[i] = true;
                        }
                    }
                }
                if let Some(d) = rp.depth.as_ref() {
                    let id = attachment_key(d.texture);
                    let layers = d.texture.target_layers;
                    entry.depth = contains_exact(&killed_depth, id, layers);
                    let has_stencil =
                        d.texture.tex.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8;
                    entry.stencil = has_stencil && contains_exact(&killed_stencil, id, layers);
                }
                out[local] = entry;

                // Step B (draws & Load actions inside pass): any texture read invalidates future kills.
                if rp
                    .draws
                    .iter()
                    .any(|d| heap_access_may_read_or_touch_textures(&d.heap_access))
                {
                    clear_all(&mut killed_color, &mut killed_depth, &mut killed_stencil);
                } else {
                    if !rp.draws.is_empty() {
                        drop_aliased(&mut killed_color, &mut killed_depth, &mut killed_stencil);
                    }
                    for (i, c) in rp.color.iter().enumerate() {
                        let discarded = i < 8 && (rp.discard_color_mask & (1u8 << i)) != 0;
                        if c.clear.is_none() && !discarded {
                            drop_root(&mut killed_color, attachment_key(c.texture).0);
                        }
                    }
                    if let Some(d) = rp.depth.as_ref() {
                        let root = attachment_key(d.texture).0;
                        if d.clear.is_none() && !rp.discard_depth {
                            drop_root(&mut killed_depth, root);
                        }
                        if d.clear_stencil.is_none()
                            && !rp.discard_depth
                            && d.texture.tex.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8
                        {
                            drop_root(&mut killed_stencil, root);
                        }
                    }
                }

                // Step C (Clear or DiscardResource load actions at start of pass): record only
                // full-extent overwrites (`t.width == min_w && t.height == min_h` — a smaller
                // co-bound attachment clips Metal's render area and leaves the outer region live).
                let area = render_pass_min_area(rp);
                let fits = |t: &Texture| t.tex.width() == area.0 && t.tex.height() == area.1;
                for (i, c) in rp.color.iter().enumerate() {
                    let discarded = i < 8 && (rp.discard_color_mask & (1u8 << i)) != 0;
                    if (c.clear.is_some() || discarded) && fits(c.texture) {
                        insert_exact(
                            &mut killed_color,
                            attachment_key(c.texture),
                            c.texture.target_layers,
                            tex_may_alias_buffer_or_heap(c.texture),
                        );
                    }
                }
                if let Some(d) = rp.depth.as_ref()
                    && fits(d.texture)
                {
                    let id = attachment_key(d.texture);
                    let layers = d.texture.target_layers;
                    let aliased = tex_may_alias_buffer_or_heap(d.texture);
                    if d.clear.is_some() || rp.discard_depth {
                        insert_exact(&mut killed_depth, id, layers, aliased);
                    }
                    if (d.clear_stencil.is_some() || rp.discard_depth)
                        && d.texture.tex.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8
                    {
                        insert_exact(&mut killed_stencil, id, layers, aliased);
                    }
                }
            }
        }
    }
    out
}

/// Whole-slice convenience wrapper used by serial submission and unit tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn plan(passes: &[Pass<'_, Metal>]) -> Vec<StoreElide> {
    plan_slice(passes, &[], 0, passes.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::{
        ColorTarget, DepthTarget, Format, Pass, RenderPass, ResourceBackend as _, TextureDesc,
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

    #[test]
    fn store_elide_kills_on_discard_resource_and_blocks_across_blit_or_load() {
        let metal = Metal::new().expect("Metal device");
        let color = color_rt(&metal);
        let mut dd = TextureDesc::d2(Format::D32FloatS8, 8, 8);
        dd.render_target = true;
        let depth = metal.create_texture(&dd).unwrap();

        let p0 = RenderPass {
            color: vec![ColorTarget { texture: &color, clear: None }],
            depth: Some(DepthTarget { texture: &depth, clear: None, clear_stencil: None }),
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        // Next pass discards color0 + depth/stencil without explicit Clear -> prior store is dead.
        let p1_discard = RenderPass {
            color: vec![ColorTarget { texture: &color, clear: None }],
            depth: Some(DepthTarget { texture: &depth, clear: None, clear_stencil: None }),
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 1,
            discard_depth: true,
        };
        let planned = plan(&[Pass::Render(p0), Pass::Render(p1_discard)]);
        assert_eq!(planned[0].color_mask(), 1);
        assert!(planned[0].depth);
        assert!(planned[0].stencil);

        // Intervening load without clear/discard keeps prior store live.
        let p0b = pass_color(&color, None);
        let p1_load = pass_color(&color, None);
        let p2_clear = pass_color(&color, Some([0.0; 4]));
        let loaded = plan(&[Pass::Render(p0b), Pass::Render(p1_load), Pass::Render(p2_clear)]);
        assert!(!loaded[0].color[0], "intervening load must keep p0 store live");
        assert!(loaded[1].color[0], "p2 clear kills p1 store");
    }
}
