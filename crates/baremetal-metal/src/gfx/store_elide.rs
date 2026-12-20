//! Forward-liveness Store DontCare (`BAREMETAL_SAFE_STORE_ELIDE`); never `BAREMETAL_METAL_STORE_ELIDE`.

use super::*;
use objc2_metal::{MTLResource, MTLTextureUsage};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct StoreElide {
    pub color: [bool; 8],
    pub depth: bool,
    pub stencil: bool,
}

impl StoreElide {
    #[inline]
    pub(super) fn color_mask(self) -> u8 {
        let mut mask = 0u8;
        for (i, &elide) in self.color.iter().enumerate() {
            if elide {
                mask |= 1 << i;
            }
        }
        mask
    }
}

/// Opt-in only (`BAREMETAL_SAFE_STORE_ELIDE=1`). Never reads `BAREMETAL_METAL_STORE_ELIDE`.
#[inline]
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_SAFE_STORE_ELIDE").as_deref() == Ok("1"))
}

/// Presentable / exported / buffer-UAV-aliased / heap-placed attachments must keep `Store`.
#[inline]
fn attachment_must_keep_store(tex: &Texture) -> bool {
    // Buffer-backed typed views alias UAVs over the same bytes.
    if tex.meta.is_buffer {
        return true;
    }
    // Heap-placed roots can alias other placed views of the same MTLHeap.
    if MTLResource::heap(&*tex.tex).is_some() {
        return true;
    }
    let usage = tex.tex.usage();
    // Non-RT textures (CPU staging / export / sample-only) must keep Store.
    if !usage.contains(MTLTextureUsage::RenderTarget) {
        return true;
    }
    // CAMetalLayer / drawable presentables are framebuffer-only.
    if tex.tex.isFramebufferOnly() {
        return true;
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttKind {
    Color,
    Depth,
    Stencil,
}

#[inline]
fn tex_root_key(tex: &Texture) -> usize {
    attachment_key(tex).0
}

#[inline]
fn heap_access_may_touch_textures(access: &crate::backend::HeapAccess<'_>) -> bool {
    access.writes_textures || access.unbounded_texture_writes() || !access.buffer_only
}

fn blit_touches_root(op: &BlitOp<'_, Metal>, root: usize) -> bool {
    match op {
        BlitOp::Copy { .. } | BlitOp::Fill { .. } => false,
        BlitOp::CopyTexture { src, dst, .. } => {
            tex_root_key(src) == root || tex_root_key(dst) == root
        }
        BlitOp::CopyBufferToTexture { dst, .. } => tex_root_key(dst) == root,
        BlitOp::CopyTextureToBuffer { src, .. } => tex_root_key(src) == root,
        BlitOp::CopyDepthPlane { texture, color, .. } => {
            tex_root_key(texture) == root || tex_root_key(color) == root
        }
    }
}

/// Forward-liveness scan over `passes[start..end]` (skipping already-executed `skipped` indices).
/// Returns `true` (`DontCare`) only if `tex` is proven dead before any potential read.
fn attachment_elidable(
    tex: &Texture,
    kind: AttKind,
    passes: &[Pass<'_, Metal>],
    start: usize,
    end: usize,
    skipped: &[usize],
) -> bool {
    if attachment_must_keep_store(tex) {
        return false;
    }
    let root = tex_root_key(tex);
    for (offset, pass) in passes[start..end].iter().enumerate() {
        let idx = start + offset;
        if !skipped.is_empty() && skipped.contains(&idx) {
            continue;
        }
        match pass {
            // Fail closed on ambient, upscale, and partial rect clears.
            Pass::Ambient(_) | Pass::Upscale(_) | Pass::ClearColorRects { .. } => return false,
            Pass::Blit(ops) => {
                if ops.iter().any(|op| blit_touches_root(op, root)) {
                    return false;
                }
            }
            Pass::Compute(dispatches) => {
                if dispatches
                    .iter()
                    .any(|d| heap_access_may_touch_textures(&d.heap_access))
                {
                    return false;
                }
            }
            Pass::Render(next) => {
                match kind {
                    AttKind::Color => {
                        if next
                            .depth
                            .as_ref()
                            .is_some_and(|nd| tex_root_key(nd.texture) == root)
                        {
                            return false;
                        }
                        let mut cleared = false;
                        for nc in &next.color {
                            if tex_root_key(nc.texture) == root {
                                if same_attachment_tex(nc.texture, tex) && nc.clear.is_some() {
                                    cleared = true;
                                } else {
                                    return false;
                                }
                            }
                        }
                        if cleared {
                            // LoadAction::Clear overwrites the full attachment before next.draws run.
                            return true;
                        }
                    }
                    AttKind::Depth | AttKind::Stencil => {
                        if next.color.iter().any(|nc| tex_root_key(nc.texture) == root) {
                            return false;
                        }
                        if let Some(nd) = &next.depth
                            && tex_root_key(nd.texture) == root
                        {
                            let has_clear = match kind {
                                AttKind::Depth => nd.clear.is_some(),
                                AttKind::Stencil => nd.clear_stencil.is_some(),
                                AttKind::Color => unreachable!(),
                            };
                            return same_attachment_tex(nd.texture, tex) && has_clear;
                        }
                    }
                }
                if next
                    .draws
                    .iter()
                    .any(|d| heap_access_may_touch_textures(&d.heap_access))
                {
                    return false;
                }
            }
        }
    }
    false
}

fn rp_root_aliased(rp: &RenderPass<'_, Metal>, root: usize, skip_color_slot: Option<usize>) -> bool {
    for (slot, c) in rp.color.iter().enumerate() {
        if skip_color_slot == Some(slot) {
            continue;
        }
        if tex_root_key(c.texture) == root {
            return true;
        }
    }
    if skip_color_slot.is_some()
        && rp
            .depth
            .as_ref()
            .is_some_and(|d| tex_root_key(d.texture) == root)
    {
        return true;
    }
    false
}

/// Forward-liveness store-elision decision for a single render pass `rp` given `passes[start..end]`.
pub(super) fn plan_pass_skipping(
    rp: &RenderPass<'_, Metal>,
    passes: &[Pass<'_, Metal>],
    start: usize,
    end: usize,
    skipped: &[usize],
) -> StoreElide {
    let mut out = StoreElide::default();
    if start >= end {
        return out;
    }
    for (slot, c) in rp.color.iter().enumerate().take(8) {
        let root = tex_root_key(c.texture);
        if rp_root_aliased(rp, root, Some(slot)) {
            continue;
        }
        out.color[slot] =
            attachment_elidable(c.texture, AttKind::Color, passes, start, end, skipped);
    }
    if let Some(d) = &rp.depth {
        let root = tex_root_key(d.texture);
        if !rp_root_aliased(rp, root, None) {
            out.depth =
                attachment_elidable(d.texture, AttKind::Depth, passes, start, end, skipped);
            out.stencil =
                attachment_elidable(d.texture, AttKind::Stencil, passes, start, end, skipped);
        }
    }
    out
}

/// Clear-only pass whose every cleared attachment is proven overwritten by a later full clear
/// before any potential read — the entire encoder is a no-op (fence order still preserved by caller).
pub(super) fn clear_only_pass_dead(
    rp: &RenderPass<'_, Metal>,
    passes: &[Pass<'_, Metal>],
    start: usize,
    end: usize,
    skipped: &[usize],
) -> bool {
    if start >= end {
        return false;
    }
    let mut any = false;
    for c in &rp.color {
        if c.clear.is_none() {
            continue;
        }
        any = true;
        if !attachment_elidable(c.texture, AttKind::Color, passes, start, end, skipped) {
            return false;
        }
    }
    if let Some(d) = &rp.depth {
        if d.clear.is_some() {
            any = true;
            if !attachment_elidable(d.texture, AttKind::Depth, passes, start, end, skipped) {
                return false;
            }
        }
        if d.clear_stencil.is_some() {
            any = true;
            if !attachment_elidable(d.texture, AttKind::Stencil, passes, start, end, skipped) {
                return false;
            }
        }
    }
    any
}

/// For each render pass in `passes`, which attachments may omit Store because a subsequent pass in
/// the chunk fully clears the exact same attachment before any possible read.
pub(super) fn plan(passes: &[Pass<'_, Metal>]) -> Vec<StoreElide> {
    let mut out = vec![StoreElide::default(); passes.len()];
    for (i, pass) in passes.iter().enumerate() {
        let Pass::Render(rp) = pass else { continue };
        out[i] = plan_pass_skipping(rp, passes, i + 1, passes.len(), &[]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::backend::{BarrierBefore, Dispatch, HeapAccess, Heaps, RootArgs};
    use baremetal_backend::resources::{
        BlitOp, ClearRect, ColorTarget, DepthTarget, Draw, DrawCall, DrawState, Format, Pass,
        RenderPass, ResourceBackend as _, TexDim, TextureDesc, Topology, ViewDesc,
    };
    use objc2_metal::MTLTextureUsage;

    fn color_rt(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn depth_stencil_rt(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32FloatS8, 8, 8);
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

    fn buffer_only_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            root_cbv_reads: &[],
        }
    }

    fn tex_access() -> HeapAccess<'static> {
        HeapAccess::default()
    }

    fn test_compute_pipe(m: &Metal) -> crate::metal::Pipeline {
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str("kernel void k() {}"),
                None,
            )
            .unwrap();
        let f = lib
            .newFunctionWithName(&objc2_foundation::NSString::from_str("k"))
            .unwrap();
        crate::metal::Pipeline(
            m.dev
                .newComputePipelineStateWithFunction_error(&f)
                .unwrap(),
            None,
            true,
            false,
            None,
        )
    }

    fn test_render_pipe(m: &Metal) -> RenderPipeline {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLPixelFormat, MTLRenderPipelineDescriptor};
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "vertex float4 v() { return float4(0); } fragment float4 f() { return float4(0); }",
                ),
                None,
            )
            .unwrap();
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&lib.newFunctionWithName(&NSString::from_str("v")).unwrap()));
        desc.setFragmentFunction(Some(&lib.newFunctionWithName(&NSString::from_str("f")).unwrap()));
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap(),
        )
    }

    fn make_dispatch<'a>(
        cs: &'a crate::metal::Pipeline,
        heap_access: HeapAccess<'a>,
    ) -> Dispatch<'a, Metal> {
        Dispatch {
            pipeline: cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access,
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }
    }

    fn make_draw<'a>(pipe: &'a RenderPipeline, heap_access: HeapAccess<'a>) -> Draw<'a, Metal> {
        Draw {
            pipeline: pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access,
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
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

    #[test]
    fn store_elide_elides_across_buffer_compute_and_disjoint_render() {
        let metal = Metal::new().expect("Metal device");
        let color = color_rt(&metal);
        let other = color_rt(&metal);
        let ds = depth_stencil_rt(&metal);
        let cs = test_compute_pipe(&metal);
        let rp_pipe = test_render_pipe(&metal);

        let buf_dispatch = make_dispatch(&cs, buffer_only_access());
        let write_pass = RenderPass {
            color: vec![ColorTarget {
                texture: &color,
                clear: None,
            }],
            depth: Some(DepthTarget {
                texture: &ds,
                clear: None,
                clear_stencil: None,
            }),
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let disjoint_render = RenderPass {
            color: vec![ColorTarget {
                texture: &other,
                clear: Some([0.5; 4]),
            }],
            depth: None,
            draws: vec![make_draw(&rp_pipe, buffer_only_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let final_clear = RenderPass {
            color: vec![ColorTarget {
                texture: &color,
                clear: Some([0.0; 4]),
            }],
            depth: Some(DepthTarget {
                texture: &ds,
                clear: Some(1.0),
                clear_stencil: None,
            }),
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };

        let passes = [
            Pass::Render(write_pass),
            Pass::Compute(std::slice::from_ref(&buf_dispatch)),
            Pass::Render(disjoint_render),
            Pass::Render(final_clear),
        ];
        let planned = plan(&passes);
        assert!(planned[0].color[0], "color cleared across buffer-only compute + disjoint render");
        assert!(planned[0].depth, "depth cleared across buffer-only compute + disjoint render");
        assert!(!planned[0].stencil, "stencil not cleared by final pass -> keep Store");
        assert_eq!(planned[0].color_mask(), 1);

        // Hoisted clear index in `skipped` must not trigger a false DontCare.
        let Pass::Render(ref rp0) = passes[0] else { unreachable!() };
        let skipped_res = plan_pass_skipping(rp0, &passes, 1, passes.len(), &[3]);
        assert!(!skipped_res.color[0] && !skipped_res.depth);
    }

    #[test]
    fn store_elide_keeps_store_on_texture_compute_blit_or_non_clear_render() {
        let metal = Metal::new().expect("Metal device");
        let color = color_rt(&metal);
        let other = color_rt(&metal);
        let cs = test_compute_pipe(&metal);
        let rp_pipe = test_render_pipe(&metal);

        // 1. Texture-capable compute blocks elision.
        let tex_dispatch = make_dispatch(&cs, tex_access());
        let planned = plan(&[
            Pass::Render(pass_color(&color, None)),
            Pass::Compute(std::slice::from_ref(&tex_dispatch)),
            Pass::Render(pass_color(&color, Some([0.0; 4]))),
        ]);
        assert!(!planned[0].color[0], "texture-capable compute must keep Store");

        // 2. Blit touching A's root texture blocks elision; blit on unrelated textures does not.
        let touching_blit = Pass::Blit(vec![BlitOp::CopyTexture {
            src: &color,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0; 3],
            size: [8, 8, 1],
            dst: &other,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0; 3],
        }]);
        let planned = plan(&[
            Pass::Render(pass_color(&color, None)),
            touching_blit,
            Pass::Render(pass_color(&color, Some([0.0; 4]))),
        ]);
        assert!(!planned[0].color[0], "blit reading color must keep Store");

        // 3. Non-clear render loading A blocks elision.
        let planned = plan(&[
            Pass::Render(pass_color(&color, None)),
            Pass::Render(pass_color(&color, None)),
            Pass::Render(pass_color(&color, Some([0.0; 4]))),
        ]);
        assert!(!planned[0].color[0], "non-clear render loading color must keep Store");
        assert!(planned[1].color[0], "second render is immediately followed by full clear");

        // 4. Disjoint render with texture-sampling draw blocks elision (fail closed).
        let sampling_disjoint = RenderPass {
            color: vec![ColorTarget {
                texture: &other,
                clear: Some([0.0; 4]),
            }],
            depth: None,
            draws: vec![make_draw(&rp_pipe, tex_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let planned = plan(&[
            Pass::Render(pass_color(&color, None)),
            Pass::Render(sampling_disjoint),
            Pass::Render(pass_color(&color, Some([0.0; 4]))),
        ]);
        assert!(!planned[0].color[0], "disjoint render that may sample textures must keep Store");

        // 5. Clearing only a single slice of an array root must NOT elide the root store.
        let mut arr_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        arr_desc.dim = TexDim::D2Array;
        arr_desc.depth_or_layers = 2;
        arr_desc.render_target = true;
        let arr_root = metal.create_texture(&arr_desc).unwrap();
        let slice0 = metal
            .create_texture_view(
                &arr_root,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let planned = plan(&[
            Pass::Render(pass_color(&arr_root, None)),
            Pass::Render(pass_color(&slice0, Some([0.0; 4]))),
        ]);
        assert!(!planned[0].color[0], "partial slice view clear must not elide full array root");
    }

    #[test]
    fn store_elide_keeps_store_on_partial_rect_clear() {
        let metal = Metal::new().expect("Metal device");
        let color = color_rt(&metal);
        let rects = [ClearRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }];
        let planned = plan(&[
            Pass::Render(pass_color(&color, None)),
            Pass::ClearColorRects {
                target: &color,
                color: [0.0; 4],
                rects: &rects,
            },
            Pass::Render(pass_color(&color, Some([0.0; 4]))),
        ]);
        assert!(!planned[0].color[0], "partial ClearColorRects must fail closed (keep Store)");
    }

    #[test]
    fn store_elide_keeps_store_on_buffer_backed_and_non_rt() {
        let metal = Metal::new().expect("Metal device");
        let (pool, base) = metal.host_buffer(16 * 16 * 4).unwrap();
        let buf_tex = metal
            .create_texture_over_memory(
                &pool,
                base,
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                16 * 4,
            )
            .expect("buffer-backed texture");
        assert!(buf_tex.meta.is_buffer);
        let planned = plan(&[
            Pass::Render(pass_color(&buf_tex, None)),
            Pass::Render(pass_color(&buf_tex, Some([0.0; 4]))),
        ]);
        assert!(
            !planned[0].color[0],
            "buffer-backed UAV-aliased target must keep Store"
        );

        let staging = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .expect("staging");
        assert!(!staging.tex.usage().contains(MTLTextureUsage::RenderTarget));
        let planned = plan(&[
            Pass::Render(pass_color(&staging, None)),
            Pass::Render(pass_color(&staging, Some([0.0; 4]))),
        ]);
        assert!(
            !planned[0].color[0],
            "non-RT shared/exported staging texture must keep Store"
        );
    }

    #[test]
    fn clear_only_pass_dead_across_buffer_compute() {
        let metal = Metal::new().expect("Metal device");
        let color = color_rt(&metal);
        let cs = test_compute_pipe(&metal);
        let buf_dispatch = make_dispatch(&cs, buffer_only_access());
        let clear0 = pass_color(&color, Some([1.0; 4]));
        let clear1 = pass_color(&color, Some([0.0; 4]));
        let passes = [
            Pass::Render(clear0),
            Pass::Compute(std::slice::from_ref(&buf_dispatch)),
            Pass::Render(clear1),
        ];
        let Pass::Render(ref c0) = passes[0] else {
            unreachable!()
        };
        assert!(
            clear_only_pass_dead(c0, &passes, 1, passes.len(), &[]),
            "orphan clear overwritten by later clear across buffer-only compute is dead"
        );
        let tex_dispatch = make_dispatch(&cs, tex_access());
        let blocked = [
            Pass::Render(pass_color(&color, Some([1.0; 4]))),
            Pass::Compute(std::slice::from_ref(&tex_dispatch)),
            Pass::Render(pass_color(&color, Some([0.0; 4]))),
        ];
        let Pass::Render(ref c_blocked) = blocked[0] else {
            unreachable!()
        };
        assert!(
            !clear_only_pass_dead(c_blocked, &blocked, 1, blocked.len(), &[]),
            "texture-capable compute between clears must keep the first clear"
        );
    }
}
