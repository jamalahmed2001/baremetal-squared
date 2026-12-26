//! Descriptor heaps, textures, samplers, render pipelines and passes on Metal, plus the one encoder
//! loop (`submit_passes`) that compute `submit` also goes through.
//!
//! Descriptor encoding is `metal_irconverter_runtime.h` re-implemented from its documented layout
//! (`IRDescriptorTableSetBuffer` / `SetTexture` / `SetSampler`, 24-byte entries), so no Apple header
//! is needed at build time.

use crate::backend::{ComputeBackend, HeapAccess, Heaps, RootArgs, STAGE_FIRST, STAGE_FRAGMENT};
use crate::frame_time::{self, Metric, Timer};
use crate::metal::{Buffer, Metal, Queue};
use crate::resources::*;

pub use crate::bvh_metal::{BvhMetalCache, Fallback as BvhMetalFallback};

pub(crate) mod ambient;
pub mod async_encode;
pub mod encode_worker;
pub(crate) mod metalfx_check;
pub mod metalfx_upscale;
mod buffer_batch;
mod compute_barriers;
pub use compute_barriers::track_compute_hazards;
pub(crate) mod compute_dependencies;
pub(crate) mod compute_hazards;
pub(crate) mod copy_back;
pub(crate) mod frame_pace;
pub(crate) use frame_pace::current_in_flight;
pub use frame_pace::{
    FRAME_BOUNDARY_PACE_TIMEOUT, FRAME_BOUNDARY_TARGET_FLIGHTS, PARALLEL_SPLIT_MAX_FLIGHTS,
    PRE_COMMIT_HIGH_WATER,
    pace_frame_flights, pace_submit_flights,
};
pub(crate) mod guest;
mod heap_batch;
pub use heap_batch::HeapWriteBatch;
mod parallel_submit;
mod store_elide;
use parallel_submit::{
    ComputeGateOp, collect_render_gate_records, encode_compute_dispatches_into,
    finish_gate_compute_fence, prepare_render_pass_desc,
};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::cell::{Cell, RefCell};
use baremetal_core::fast_hash::{HashMap as FastMap, HashSet as FastSet};
#[cfg(test)]
use std::collections::{HashMap, HashSet};
use std::ptr::NonNull;
use std::rc::Rc;

pub(crate) type Res = Retained<ProtocolObject<dyn MTLResource>>;
pub(crate) type TextureObject = Retained<ProtocolObject<dyn MTLTexture>>;

static ANY_HEAP_PLACED_BUFFER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) struct DenseAlloc {
    pub(crate) res: Res,
    pub(crate) alive: crate::metal::Alive,
    /// Cached `res.respondsToSelector(sel!(textureType))`: `true` for standalone or child
    /// `MTLTexture` allocations, `false` for `MTLBuffer` and buffer-backed textures.
    pub(crate) is_texture: bool,
    /// Cached `MTLResource::heap(&*res).is_some()`: `true` when this root allocation is placed
    /// on an `MTLHeap` (can alias other resources in physical GPU memory).
    pub(crate) is_heap_placed: bool,
}

impl DenseAlloc {
    #[inline]
    pub(crate) fn new(res: Res, alive: crate::metal::Alive, is_texture: bool) -> Self {
        let is_heap_placed = MTLResource::heap(&*res).is_some();
        if !is_texture && is_heap_placed {
            ANY_HEAP_PLACED_BUFFER.store(true, std::sync::atomic::Ordering::Release);
        }
        Self {
            res,
            alive,
            is_texture,
            is_heap_placed,
        }
    }

    #[inline]
    pub(crate) fn any_heap_placed_buffer_registered() -> bool {
        ANY_HEAP_PLACED_BUFFER.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl crate::dense::StickyAlive for DenseAlloc {
    #[inline]
    fn is_alive(&self) -> bool {
        self.alive.is_alive()
    }
}

impl crate::dense::ViewKey for TextureObject {
    #[inline]
    fn view_key(&self) -> usize {
        (ProtocolObject::from_ref(&**self) as *const ProtocolObject<dyn MTLTexture>).cast::<()>() as usize
    }
}
type HeapRef = (Res, Option<TextureObject>, crate::metal::Alive);
type TextureViewKey = (usize, usize, usize, usize, usize, usize, [u8; 4]);

const BUFFER_VIEWS: usize = 8192;
const TEXTURE_VIEWS: usize = 128;
const RETIRED_OBJECTS: usize = 4096;
/// Upper bound for deferring dead sticky-residency reclamation mid-frame before forcing a sweep.
const STICKY_DEFER_CAP: usize = 16384;
/// Periodic sticky-residency sweep cadence (~8 frames at ~64 CBs/frame).
const STICKY_SWEEP_INTERVAL: u32 = 8 * 64;
/// Sweep sticky-retired entries when global Metal residency exceeds 60% of `recommendedMaxWorkingSetSize`.
const STICKY_SWEEP_PCT: u64 = 60;
pub(crate) const GATE_RING_ALIGN: usize = 256;
const CLEAR_SCRATCH_CAP: usize = 64;
type RawRes = NonNull<ProtocolObject<dyn MTLResource>>;

/// Per-frame GPU-lifetime-safe ring-buffer suballocator for short-lived Metal buffers
/// (`gate_buffer` output slabs and `> 4 KiB` `encode_gates_into` record tables).
pub(crate) struct BufferRing {
    active: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
    used_this_submit: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    in_flight: std::collections::VecDeque<(u64, Retained<ProtocolObject<dyn MTLBuffer>>)>,
    ready: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    options: MTLResourceOptions,
    min_slab: usize,
    #[cfg(test)]
    allocated: usize,
}

impl BufferRing {
    pub(crate) fn new(options: MTLResourceOptions, min_slab: usize) -> Self {
        Self {
            active: None,
            used_this_submit: Vec::new(),
            in_flight: std::collections::VecDeque::new(),
            ready: Vec::new(),
            options,
            min_slab,
            #[cfg(test)]
            allocated: 0,
        }
    }

    fn reclaim_ready(&mut self) {
        while self.in_flight.front().is_some_and(|(mark, _)| work_done(*mark)) {
            if let Some((_, buf)) = self.in_flight.pop_front() {
                if self.ready.len() < 4 && buf.length() <= self.min_slab * 4 {
                    self.ready.push(buf);
                }
            }
        }
    }

    /// Stamps slabs filled during the current submission so they wait for GPU completion before reuse.
    pub(crate) fn retire_submitted(&mut self, mark: u64) {
        for buf in self.used_this_submit.drain(..) {
            self.in_flight.push_back((mark, buf));
        }
        self.reclaim_ready();
    }

    /// Suballocates `bytes` aligned to `align` (power of two) from the ring.
    pub(crate) fn alloc(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
        align: usize,
    ) -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, usize), String> {
        debug_assert!(align.is_power_of_two());
        let size = bytes.max(1).next_multiple_of(align);
        self.reclaim_ready();
        if let Some((buf, cursor)) = &mut self.active {
            let aligned = cursor.next_multiple_of(align);
            if aligned.saturating_add(size) <= buf.length() {
                *cursor = aligned + size;
                return Ok((buf.clone(), aligned));
            }
        }
        if let Some((old, _)) = self.active.take() {
            self.used_this_submit.push(old);
        }
        let slab = if let Some(idx) = self.ready.iter().position(|b| b.length() >= size) {
            self.ready.swap_remove(idx)
        } else {
            let len = size.max(self.min_slab).next_power_of_two();
            let buf = dev
                .newBufferWithLength_options(len, self.options)
                .ok_or_else(|| "no ring buffer for gated indirect records".to_string())?;
            #[cfg(test)]
            {
                self.allocated += 1;
            }
            buf
        };
        let ret = slab.clone();
        self.active = Some((slab, size));
        Ok((ret, 0))
    }
}

/// The stage bits [`use_heaps_encoder`] and [`emit_scoped_ranges`] pass a batch with.
const STAGE_BIT_VERTEX: u8 = 1;
const STAGE_BIT_MESH: u8 = 2;
const STAGE_BIT_FRAGMENT: u8 = 4;

fn render_stages(bits: u8) -> MTLRenderStages {
    let mut s = MTLRenderStages::empty();
    if bits & STAGE_BIT_VERTEX != 0 {
        s |= MTLRenderStages::Vertex;
    }
    if bits & STAGE_BIT_MESH != 0 {
        // A mesh pipeline may have an object stage, which reads the same heaps.
        s |= MTLRenderStages::Mesh | MTLRenderStages::Object;
    }
    if bits & STAGE_BIT_FRAGMENT != 0 {
        s |= MTLRenderStages::Fragment;
    }
    s
}

type MtlFence = Retained<ProtocolObject<dyn MTLFence>>;

/// Fences ordering the encoders of one command buffer when the queue's buffers are made resident
/// by a set instead of named: one fence chaining every encoder by default, or two waves when
/// `BAREMETAL_FENCE_ON_BARRIER=1` is set so passes with no title barrier between them can overlap.
pub(crate) struct Order<'a> {
    dev: &'a ProtocolObject<dyn MTLDevice>,
    single: Option<(MtlFence, Cell<bool>)>,
    fence_pool: Option<&'a RefCell<Vec<MtlFence>>>,
    pool_cursor: Cell<usize>,
    prev_wave: RefCell<Vec<MtlFence>>,
    curr_wave: RefCell<Vec<MtlFence>>,
    /// Wave-mode: `prev_wave` fences were published only by render encoders.
    prev_wave_render_only: Cell<bool>,
    /// Wave-mode current wave / single-fence last signal is render-only (empty starts true).
    curr_wave_render_only: Cell<bool>,
    /// Number of fence updates emitted by encoders on this `Order` instance.
    updates: Cell<u32>,
}

impl<'a> Order<'a> {
    fn new(dev: &'a ProtocolObject<dyn MTLDevice>, fence_on_barrier: bool) -> Self {
        Self {
            dev,
            single: (!fence_on_barrier).then(|| dev.newFence().map(|f| (f, Cell::new(false)))).flatten(),
            fence_pool: None,
            pool_cursor: Cell::new(0),
            prev_wave: RefCell::new(Vec::new()),
            curr_wave: RefCell::new(Vec::new()),
            prev_wave_render_only: Cell::new(false),
            curr_wave_render_only: Cell::new(true),
            updates: Cell::new(0),
        }
    }

    /// Persistent queue-wide fence (`BAREMETAL_QUEUE_FENCE_ORDER`): one `MTLFence` shared across CBs.
    /// Also used for main-thread guest encode before the async worker continues on the same `qf`.
    pub(super) fn with_persistent_fence(
        dev: &'a ProtocolObject<dyn MTLDevice>,
        fence: MtlFence,
        started: bool,
        prior_render_only: bool,
    ) -> Self {
        Self {
            dev,
            single: Some((fence, Cell::new(started))),
            fence_pool: None,
            pool_cursor: Cell::new(0),
            prev_wave: RefCell::new(Vec::new()),
            curr_wave: RefCell::new(Vec::new()),
            prev_wave_render_only: Cell::new(false),
            curr_wave_render_only: Cell::new(prior_render_only),
            updates: Cell::new(0),
        }
    }

    fn is_started(&self) -> bool {
        self.single.as_ref().is_some_and(|(_, s)| s.get())
    }

    pub(super) fn updates(&self) -> u32 {
        self.updates.get()
    }

    fn with_fence_pool(mut self, fence_pool: &'a RefCell<Vec<MtlFence>>) -> Self {
        self.fence_pool = Some(fence_pool);
        self
    }

    /// `BAREMETAL_CB_CARRY`: reuse an already-updated persistent queue fence (`fence_pool[0]`)
    /// from the prior command buffer that ended render-only so the first render encoder waits
    /// before fragment only (never sets `started = true` on a fresh un-updated `MTLFence`).
    fn carry_from_prior_render(&mut self) {
        if let Some(pool) = self.fence_pool
            && let Some(shared_fence) = pool.borrow().first().cloned()
            && self.single.is_some()
        {
            self.single = Some((shared_fence, Cell::new(true)));
            self.curr_wave_render_only.set(true);
        }
    }

    /// Whether this order's single fence was last updated by a render-only wave.
    fn ends_render_only(&self) -> bool {
        self.single
            .as_ref()
            .is_some_and(|(_, started)| started.get())
            && self.curr_wave_render_only.get()
    }

    /// Seeds this `Order` with an `MTLFence` already updated by an earlier encoder on the same
    /// command buffer (e.g. coordinator-encoded guest descriptor translation on chunk 0).
    fn with_pre_fence(mut self, pre_fence: Option<MtlFence>) -> Self {
        if let Some(f) = pre_fence {
            if self.single.is_some() {
                self.single = Some((f, Cell::new(true)));
                self.curr_wave_render_only.set(false);
            } else {
                self.prev_wave.borrow_mut().push(f);
                self.prev_wave_render_only.set(false);
            }
        }
        self
    }

    /// Takes the update from the guest encoder, including the wave fallback if allocation failed.
    fn take_guest_fence(self) -> Option<MtlFence> {
        self.single.and_then(|(f, started)| started.get().then_some(f))
            .or_else(|| self.prev_wave.into_inner().pop())
    }

    fn next_fence(&self) -> Option<MtlFence> {
        let Some(pool) = self.fence_pool else {
            return self.dev.newFence();
        };
        let idx = self.pool_cursor.get();
        let mut pool = pool.borrow_mut();
        if let Some(f) = pool.get(idx) {
            self.pool_cursor.set(idx + 1);
            return Some(f.clone());
        }
        let f = self.dev.newFence()?;
        pool.push(f.clone());
        self.pool_cursor.set(idx + 1);
        Some(f)
    }

    fn barrier(&self) -> bool {
        if self.single.is_some() {
            return false;
        }
        let mut curr = self.curr_wave.borrow_mut();
        if curr.is_empty() {
            return false;
        }
        let mut prev = self.prev_wave.borrow_mut();
        prev.clear();
        std::mem::swap(&mut *prev, &mut *curr);
        self.prev_wave_render_only.set(self.curr_wave_render_only.get());
        self.curr_wave_render_only.set(true);
        true
    }

    fn reset_piece(&self) {
        if let Some((_, started)) = &self.single {
            started.set(false);
        }
        self.prev_wave.borrow_mut().clear();
        self.curr_wave.borrow_mut().clear();
        self.prev_wave_render_only.set(false);
        self.curr_wave_render_only.set(true);
        self.pool_cursor.set(0);
    }

    fn mark_wave_non_render(&self) {
        self.curr_wave_render_only.set(false);
    }

    fn wait_compute(&self, e: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if let Some((f, started)) = &self.single {
            if started.get() {
                e.waitForFence(f);
            }
            return;
        }
        for f in self.prev_wave.borrow().iter() {
            e.waitForFence(f);
        }
    }

    fn update_compute(&self, e: &ProtocolObject<dyn MTLComputeCommandEncoder>) -> bool {
        self.mark_wave_non_render();
        if let Some((f, started)) = &self.single {
            e.updateFence(f);
            started.set(true);
            self.updates.set(self.updates.get().wrapping_add(1));
            return true;
        }
        if let Some(f) = self.next_fence() {
            e.updateFence(&f);
            self.curr_wave.borrow_mut().push(f);
            self.updates.set(self.updates.get().wrapping_add(1));
            return true;
        }
        false
    }

    fn wait_blit(&self, e: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
        if let Some((f, started)) = &self.single {
            if started.get() {
                e.waitForFence(f);
            }
            return;
        }
        for f in self.prev_wave.borrow().iter() {
            e.waitForFence(f);
        }
    }

    fn update_blit(&self, e: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
        self.mark_wave_non_render();
        if let Some((f, started)) = &self.single {
            e.updateFence(f);
            started.set(true);
            self.updates.set(self.updates.get().wrapping_add(1));
            return;
        }
        if let Some(f) = self.next_fence() {
            e.updateFence(&f);
            self.curr_wave.borrow_mut().push(f);
            self.updates.set(self.updates.get().wrapping_add(1));
        }
    }

    fn render_wait_stages(&self, allow_frag: bool) -> MTLRenderStages {
        let signal_render_only = if self.single.is_some() {
            self.curr_wave_render_only.get()
        } else {
            self.prev_wave_render_only.get()
        };
        rr_frag_wait_stages(rr_frag_wait_enabled(), signal_render_only, allow_frag)
    }

    fn wait_render(&self, e: &ProtocolObject<dyn MTLRenderCommandEncoder>, allow_frag: bool) {
        let stages = self.render_wait_stages(allow_frag);
        if let Some((f, started)) = &self.single {
            if started.get() {
                e.waitForFence_beforeStages(f, stages);
            }
            return;
        }
        for f in self.prev_wave.borrow().iter() {
            e.waitForFence_beforeStages(f, stages);
        }
    }

    fn update_render(&self, e: &ProtocolObject<dyn MTLRenderCommandEncoder>) {
        if let Some((f, started)) = &self.single {
            e.updateFence_afterStages(f, MTLRenderStages::Fragment);
            started.set(true);
            self.curr_wave_render_only.set(true);
            self.updates.set(self.updates.get().wrapping_add(1));
            return;
        }
        if let Some(f) = self.next_fence() {
            e.updateFence_afterStages(&f, MTLRenderStages::Fragment);
            self.curr_wave.borrow_mut().push(f);
            self.updates.set(self.updates.get().wrapping_add(1));
        }
    }
}

fn rr_frag_wait_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_RR_FRAG_WAIT").as_deref() == Ok("1"))
}

fn cb_carry_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_CB_CARRY").as_deref() == Ok("1"))
}

fn rr_frag_wait_stages(enabled: bool, signal_render_only: bool, allow_frag: bool) -> MTLRenderStages {
    if enabled && signal_render_only && allow_frag {
        MTLRenderStages::Fragment
    } else {
        MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh
    }
}

/// Identity of a render attachment subresource: root texture plus relative level/slice and view shape.
/// A root target and a view of its first level/slice share a key so `BAREMETAL_MERGE_SAME_TARGETS` can merge them.
#[inline]
pub(super) fn attachment_key(t: &Texture) -> (usize, u64, u64, u64, u64, u64, u64) {
    let root = if t.meta.parent_ptr != 0 {
        t.meta.parent_ptr
    } else if t.root_ptr != 0 {
        t.root_ptr
    } else {
        Retained::as_ptr(&t.tex) as usize
    };
    (
        root,
        t.meta.parent_level as u64,
        t.meta.parent_slice as u64,
        t.meta.mtl_format.0 as u64,
        t.meta.ty.0 as u64,
        t.meta.mip_levels as u64,
        t.meta.array_length as u64,
    )
}

/// Whether attaching `a` and attaching `b` write the same texels in the same format (#745 C1.2).
pub(super) fn same_attachment_tex(a: &Texture, b: &Texture) -> bool {
    a.target_layers == b.target_layers && attachment_key(a) == attachment_key(b)
}

fn draw_blocks_rr_frag_wait(d: &Draw<'_, Metal>, allow_hoisted_indirect: bool) -> bool {
    if !allow_hoisted_indirect && (d.indirect.is_some() || d.count.is_some()) {
        return true;
    }
    if d.indirect.is_none() && d.count.is_some() {
        return true;
    }
    if !d.resources.is_empty() {
        return true;
    }
    let access = &d.heap_access;
    if !access.ranges_complete || access.all_stages & STAGE_FIRST != 0 {
        return true;
    }
    access.ranges.iter().any(|r| !r.fragment && r.start < r.end)
}

fn render_allows_rr_frag_wait(rp: &RenderPass<'_, Metal>) -> bool {
    render_allows_rr_frag_wait_with_hoist(rp, false)
}

fn render_allows_rr_frag_wait_with_hoist(
    rp: &RenderPass<'_, Metal>,
    allow_hoisted_indirect: bool,
) -> bool {
    rp.draws
        .iter()
        .all(|d| !draw_blocks_rr_frag_wait(d, allow_hoisted_indirect))
}

#[cfg(test)]
mod cb_carry_tests {
    use super::*;

    /// `BAREMETAL_CB_CARRY` + `BAREMETAL_RR_FRAG_WAIT`: a carried render-only prior CB selects
    /// fragment-only wait stages on a single-fence `Order`; a non-render mark widens them again.
    #[test]
    fn cb_carry_render_only_stage_selection() {
        let all = MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh;
        assert_eq!(rr_frag_wait_stages(true, true, true), MTLRenderStages::Fragment);
        assert_eq!(rr_frag_wait_stages(true, false, true), all);
        assert_eq!(rr_frag_wait_stages(false, true, true), all);

        let metal = Metal::new().expect("Metal device");
        let queue = metal.create_queue().unwrap();
        assert!(!queue.last_enc_render());
        queue.set_last_enc_render(true);
        assert!(queue.last_enc_render());

        let mut order = Order::new(&metal.dev, false).with_fence_pool(&queue.4);
        assert!(order.single.is_some(), "single fence when fence_on_barrier is off");
        // Seed persistent pool[0] as a prior CB would have after updating it.
        if let Some((f, _)) = &order.single {
            queue.4.borrow_mut().push(f.clone());
        }
        order.carry_from_prior_render();
        assert!(order.ends_render_only());
        assert_eq!(
            rr_frag_wait_stages(true, order.curr_wave_render_only.get(), true),
            MTLRenderStages::Fragment,
        );
        assert_eq!(
            order.render_wait_stages(true),
            rr_frag_wait_stages(rr_frag_wait_enabled(), true, true),
        );

        order.mark_wave_non_render();
        assert!(!order.ends_render_only());
        assert_eq!(
            rr_frag_wait_stages(true, order.curr_wave_render_only.get(), true),
            all,
        );

        queue.clear_last_enc_render();
        assert!(!queue.last_enc_render());
        queue.set_last_enc_render(order.ends_render_only());
        assert!(!queue.last_enc_render());
    }

    #[test]
    fn draw_blocks_rr_frag_wait_fails_closed_on_incomplete_ranges() {
        let metal = Metal::new().expect("Metal device");
        let lib = metal
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(uint id [[vertex_id]]) { return float4(0,0,0,1); }\nfragment float4 f() { return float4(1); }",
                ),
                None,
            )
            .expect("msl lib");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&objc2_foundation::NSString::from_str("v")).as_deref());
        pd.setFragmentFunction(lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f")).as_deref());
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let rp = RenderPipeline::test_msl(
            metal
                .dev
                .newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("pso"),
        );
        let mk_draw = |ranges_complete| Draw {
            pipeline: &rp,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: crate::backend::HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &[],
                ranges_complete,
                ..Default::default()
            },
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        };
        assert!(
            !draw_blocks_rr_frag_wait(&mk_draw(true), false),
            "complete fragment-only draw may use fragment-only wait"
        );
        assert!(
            draw_blocks_rr_frag_wait(&mk_draw(false), false),
            "incomplete ranges must fail closed and block fragment-only wait"
        );
    }

    #[test]
    fn draw_blocks_rr_frag_wait_allows_only_hoisted_indirect_and_still_blocks_pre_frag_reads() {
        let metal = Metal::new().expect("Metal device");
        let lib = metal
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(uint id [[vertex_id]]) { return float4(0,0,0,1); }\nfragment float4 f() { return float4(1); }",
                ),
                None,
            )
            .expect("msl lib");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(
            lib.newFunctionWithName(&objc2_foundation::NSString::from_str("v"))
                .as_deref(),
        );
        pd.setFragmentFunction(
            lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f"))
                .as_deref(),
        );
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let rp = RenderPipeline::test_msl(
            metal
                .dev
                .newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("pso"),
        );
        let (buf, ptr) = metal.host_buffer(64).expect("host buffer");
        let frag_only_range = [crate::backend::HeapRange {
            start: 0,
            end: 4,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }];
        let vs_read_range = [crate::backend::HeapRange {
            start: 0,
            end: 4,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];

        let mk_base = || Draw {
            pipeline: &rp,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: crate::backend::HeapAccess {
                all_stages: 0,
                all_writes: false,
                heap_write_mask: 0,
                ranges: &frag_only_range,
                ranges_complete: true,
                ..Default::default()
            },
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: Some((&buf, ptr.cast_const())),
            count: None,
        };

        // 1. Indirect draw with clean VS/MS/OS bindings:
        //    - Non-hoisted (`allow_hoisted_indirect == false`): MUST block.
        //    - Hoisted (`allow_hoisted_indirect == true`): MUST allow.
        let clean_ind = mk_base();
        assert!(
            draw_blocks_rr_frag_wait(&clean_ind, false),
            "non-hoisted indirect draw must block rr_frag_wait"
        );
        assert!(
            !draw_blocks_rr_frag_wait(&clean_ind, true),
            "hoisted indirect draw with clean VS/MS/OS bindings may use rr_frag_wait"
        );

        // 2. Hoisted counted indirect draw: allowed when hoisted, blocked when non-hoisted.
        let mut counted_ind = mk_base();
        counted_ind.count = Some((&buf, ptr.cast_const(), 0));
        assert!(
            draw_blocks_rr_frag_wait(&counted_ind, false),
            "non-hoisted counted indirect draw must block rr_frag_wait"
        );
        assert!(
            !draw_blocks_rr_frag_wait(&counted_ind, true),
            "hoisted counted indirect draw with clean VS/MS/OS bindings may use rr_frag_wait"
        );

        // 3. Even when hoisted, VS/MS/OS heap ranges, STAGE_FIRST unbounded reads, incomplete
        //    ranges, or non-empty root resources MUST still fail closed and block!
        let mut with_vs_range = mk_base();
        with_vs_range.heap_access.ranges = &vs_read_range;
        assert!(
            draw_blocks_rr_frag_wait(&with_vs_range, true),
            "hoisted indirect draw with VS/MS/OS heap range must still block rr_frag_wait"
        );

        let mut with_stage_first = mk_base();
        with_stage_first.heap_access.all_stages = STAGE_FIRST;
        assert!(
            draw_blocks_rr_frag_wait(&with_stage_first, true),
            "hoisted indirect draw with STAGE_FIRST unbounded access must still block rr_frag_wait"
        );

        let mut incomplete = mk_base();
        incomplete.heap_access.ranges_complete = false;
        assert!(
            draw_blocks_rr_frag_wait(&incomplete, true),
            "hoisted indirect draw with incomplete ranges must still block rr_frag_wait"
        );

        let mut with_resources = mk_base();
        with_resources.resources.push(&buf);
        assert!(
            draw_blocks_rr_frag_wait(&with_resources, true),
            "hoisted indirect draw with root resources must still block rr_frag_wait"
        );
    }
}

#[cfg(test)]
mod alpha_to_coverage_tests {
    use super::*;

    fn mk_dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        let header_len = 32 + 4 * parts.len();
        let mut offsets = Vec::with_capacity(parts.len());
        let mut cur = header_len;
        for (_, data) in parts {
            offsets.push(cur as u32);
            cur += 8 + data.len();
        }
        out.extend_from_slice(&(cur as u32).to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for (fourcc, data) in parts {
            out.extend_from_slice(*fourcc);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    fn mk_osg1(system_values: &[u32]) -> Vec<u8> {
        let mut part = Vec::new();
        part.extend_from_slice(&(system_values.len() as u32).to_le_bytes());
        part.extend_from_slice(&8u32.to_le_bytes());
        for &sv in system_values {
            let mut row = [0u8; 32];
            row[12..16].copy_from_slice(&sv.to_le_bytes());
            part.extend_from_slice(&row);
        }
        part
    }

    #[test]
    fn effective_alpha_to_coverage_disables_on_sv_coverage_no_ps_or_no_color() {
        let clean_ps = mk_dxbc(&[(b"OSG1", &mk_osg1(&[0]))]);
        let cov_ps = mk_dxbc(&[(b"OSG1", &mk_osg1(&[0, 66]))]);
        let base = |ps, color: &'static [Format], a2c| RenderPipelineDesc {
            vs: &[],
            ps,
            vs_layout: None,
            ps_layout: None,
            mesh: None,
            attributes: &[],
            streams: &[],
            color,
            color_state: &[],
            depth: None,
            depth_test: None,
            stencil: None,
            cull: baremetal_backend::resources::Cull::None,
            dual_source: false,
            raster: baremetal_backend::resources::Raster {
                alpha_to_coverage: a2c,
                ..Default::default()
            },
        };
        static RGBA8: [Format; 1] = [Format::Rgba8Unorm];
        assert!(effective_alpha_to_coverage(&base(Some(&clean_ps), &RGBA8, true)));
        assert!(!effective_alpha_to_coverage(&base(Some(&clean_ps), &RGBA8, false)));
        assert!(
            !effective_alpha_to_coverage(&base(Some(&cov_ps), &RGBA8, true)),
            "D3D12 §17.18: PS writing SV_Coverage (oMask=66) disables alpha-to-coverage"
        );
        assert!(
            !effective_alpha_to_coverage(&base(None, &RGBA8, true)),
            "no pixel shader -> no SV_Target0.a -> disable alpha-to-coverage"
        );
        assert!(
            !effective_alpha_to_coverage(&base(Some(&clean_ps), &[], true)),
            "no color attachment 0 -> disable alpha-to-coverage"
        );
    }

    #[test]
    fn agx_sample_count_1_alpha_to_coverage_hardware_probe() {
        let Ok(m) = Metal::new() else { return };
        let src = r#"
#include <metal_stdlib>
using namespace metal;
vertex float4 v_full(uint id [[vertex_id]]) {
    float2 p = float2((id == 1) ? 3.0 : -1.0, (id == 2) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
fragment float4 f_alpha(constant float &a [[buffer(0)]]) {
    return float4(1.0, 1.0, 1.0, a);
}
struct MaskOut {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};
fragment MaskOut f_mask_and_alpha(constant float &a [[buffer(0)]]) {
    return MaskOut { float4(1.0, 1.0, 1.0, a), 1u };
}
"#;
        let lib = m
            .dev
            .newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(src), None)
            .expect("msl");
        let vf = lib.newFunctionWithName(&objc2_foundation::NSString::from_str("v_full")).unwrap();
        let fa = lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f_alpha")).unwrap();
        let fm = lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f_mask_and_alpha")).unwrap();

        let run = |ff: &ProtocolObject<dyn MTLFunction>, a2c: bool, alpha: f32| -> usize {
            let pd = MTLRenderPipelineDescriptor::new();
            pd.setVertexFunction(Some(&vf));
            pd.setFragmentFunction(Some(ff));
            unsafe {
                pd.colorAttachments()
                    .objectAtIndexedSubscript(0)
                    .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            }
            pd.setAlphaToCoverageEnabled(a2c);
            let pso = m.dev.newRenderPipelineStateWithDescriptor_error(&pd).unwrap();
            let tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
            let q = m.dev.newCommandQueue().unwrap();
            let cb = q.commandBuffer().unwrap();
            let rpd = MTLRenderPassDescriptor::new();
            unsafe {
                let ca = rpd.colorAttachments().objectAtIndexedSubscript(0);
                ca.setTexture(Some(&tex.tex));
                ca.setLoadAction(MTLLoadAction::Clear);
                ca.setStoreAction(MTLStoreAction::Store);
                ca.setClearColor(MTLClearColor { red: 0.0, green: 0.0, blue: 0.0, alpha: 0.0 });
            }
            let enc = cb.renderCommandEncoderWithDescriptor(&rpd).unwrap();
            enc.setRenderPipelineState(&pso);
            unsafe {
                enc.setFragmentBytes_length_atIndex(NonNull::from(&alpha).cast(), 4, 0);
                enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            let mut px = vec![0u8; 4 * 4 * 4];
            m.read_texture(&tex, 0, 0, &mut px, 16, 0);
            (0..16).filter(|&i| px[i * 4] > 0).count()
        };

        // Verify Apple Silicon AGX 1x A2C behavior: alpha<=0.5 is discarded and Metal ANDs A2C
        // with `[[sample_mask]]` (unlike D3D12 §17.18, which disables A2C when `SV_Coverage` is written).
        assert_eq!(run(&fa, true, 0.25), 0, "AGX 1x A2C discards alpha=0.25");
        assert_eq!(run(&fa, true, 0.75), 16, "AGX 1x A2C keeps alpha=0.75");
        let mask_with_a2c = run(&fm, true, 0.25);
        let mask_no_a2c = run(&fm, false, 0.25);
        assert_eq!(
            mask_with_a2c, 0,
            "control: leaving Metal A2C enabled with [[sample_mask]] kills pixels with alpha<=0.5"
        );
        assert_eq!(
            mask_no_a2c, 16,
            "with A2C disabled per D3D12 §17.18, sample_mask=1 keeps all 16 pixels"
        );
    }
}

type Ordering<'a> = Option<&'a Order<'a>>;

/// `IRDescriptorTableEntry`: `{ gpuVA, textureViewID, metadata }`.
const ENTRY: usize = 24;

/// `kIRDescriptorHeapBindPoint`, `kIRSamplerHeapBindPoint`, `kIRArgumentBufferBindPoint`,
/// `kIRArgumentBufferDrawArgumentsBindPoint`, `kIRArgumentBufferUniformsBindPoint`,
/// `kIRVertexBufferBindPoint`, `kIRStageInAttributeStartIndex` (`metal_irconverter_runtime.h`).
const HEAP_SLOT: [usize; 2] = [0, 1];
const ARGUMENT_BUFFER: usize = 2;
const DRAW_ARGUMENTS: usize = 4;
const UNIFORMS: usize = 5;
const VERTEX_BUFFERS: usize = 6;
const STAGE_IN_ATTRIBUTES: usize = 11;

pub struct Heap {
    buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    contents: NonNull<[u64; 3]>,
    gpu_address: u64,
    kind: HeapKind,
    pub(crate) count: usize,
    guest: guest::HeapState,
    trace_mirrors: bool,
    fast_buffers: bool,
    raw_buffers: RefCell<FastMap<usize, std::rc::Weak<HeapRef>>>,
    /// What each entry names: `(resident_allocation, optional_buffer_backed_texture_view)`.
    /// A buffer-backed `TypeTextureBuffer` shares its parent `MTLBuffer`'s backing allocation, so
    /// retaining it here keeps its `gpuResourceID` live without duplicating the pool's pages in
    /// `alloc_counts` / `MTLResidencySet` / per-encoder `useResource`.
    refs: RefCell<FastMap<usize, Rc<HeapRef>>>,
    /// Entries holding a typed buffer view.
    typed_views: Cell<usize>,
    /// The distinct allocations `refs` names, by raw `MTLResource` pointer, with how many entries
    /// name each: the desired membership of `set`, reconciled only at commit.
    /// Removed objects stay in `retired` until commit; without a set each is named once per encoder.
    alloc_counts: RefCell<FastMap<usize, (usize, Res)>>,
    /// Entries naming a texture shaders cannot write (no `ShaderWrite` usage): a bounded pass
    /// names those `Read` only ([`Heap::with_slices`], [`emit_scoped_ranges`]).
    read_only: RefCell<FastSet<usize>>,
    /// Without sets, cached contiguous read-only and writable allocation lists for unbounded
    /// passes, rebuilt when `slices_dirty`.
    alloc_slices: RefCell<(Vec<RawRes>, Vec<RawRes>)>,
    slices_dirty: Cell<bool>,
    /// Residency set holding the heap buffer and everything its entries name.
    set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// Committed allocations, excluding the heap buffer (which stays until Drop).
    in_set: RefCell<FastSet<usize>>,
    dirty: Cell<bool>,
    /// Overwritten or cleared typed views waiting to be handed to `keep_until_done` without
    /// triggering a full residency-set reconcile when membership did not change.
    views_dirty: Cell<bool>,
    /// The set asked to stay resident (`BAREMETAL_METAL_REQUEST_RESIDENCY`): it ends that when dropped.
    requested: bool,
    /// MTLResidencySet does not retain allocations, even while a removal awaits commit.
    retired: RefCell<FastMap<usize, Res>>,
    retired_views: RefCell<Vec<TextureObject>>,
    /// The same ownership as arrays (`crate::dense`), which replaces `refs`, `alloc_counts`,
    /// `in_set`, `retired`, `retired_views` and `raw_buffers` (they stay empty) unless
    /// `BAREMETAL_DENSE_ENTRIES=0` keeps the maps as the reference.
    dense: Option<RefCell<crate::dense::Dense<DenseAlloc, TextureObject>>>,
    /// Keep live textures resident lazily across ring-heap `1 -> 0 -> 1` overwrites.
    sticky: Cell<bool>,
    /// Cached `dense.sticky_retired()` so `use_heap_cb` avoids borrowing `dense` on hot paths.
    sticky_retired: Cell<usize>,
    /// Last `EVICTED_GEN` observed for sticky-retired dead-allocation reclamation.
    seen_evicted_gen: Cell<u64>,
    /// Dead sticky allocations were deferred while `async_encode` was busy; reclaim once idle.
    sticky_dead_deferred: Cell<bool>,
    /// Last `FRAME_EPOCH` in which dead sticky allocations were scanned for this heap.
    last_evict_frame: Cell<u64>,
    /// Uses remaining before checking `allocatedSize() > threshold` for periodic sticky sweep.
    sweep_countdown: Cell<u32>,
    /// Override threshold in bytes for periodic sweep (0 = 70% of `recommendedMaxWorkingSetSize`).
    sweep_threshold_bytes: Cell<u64>,
    /// Per-heap commits, including creation, for residency lifetime regression tests.
    set_commits: Cell<u64>,
    /// Weak reference to [`Metal::kept_until_done`] so dropping a heap while command buffers
    /// referencing its residency set are in flight defers teardown until `work_done`.
    kept: std::rc::Weak<RefCell<std::collections::VecDeque<KeptEntry>>>,
}

#[derive(Clone, Copy)]
pub(super) struct DenseMetrics {
    pub(super) retired_views: usize,
    pub(super) uncommitted_retired: usize,
    pub(super) total_retired: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StickyAction {
    None,
    EvictDead,
    SweepAll,
}

pub(crate) struct KeptEntry {
    mark: u64,
    resources: Vec<Res>,
    views: Vec<TextureObject>,
    heaps: Vec<RetiredHeap>,
}

pub(crate) type KeptQueue = Rc<RefCell<std::collections::VecDeque<KeptEntry>>>;

pub(crate) struct RetiredHeap {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    requested: bool,
    _buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    _dense: Option<crate::dense::Dense<DenseAlloc, TextureObject>>,
    _refs: FastMap<usize, Rc<HeapRef>>,
    _alloc_counts: FastMap<usize, (usize, Res)>,
    _retired: FastMap<usize, Res>,
    _retired_views: Vec<TextureObject>,
    _in_set: FastSet<usize>,
}

impl Drop for RetiredHeap {
    fn drop(&mut self) {
        // MTLResidencySet does not retain allocations: detach everything and commit before
        // `_buf` and allocations are dropped.
        let Some(_changes) = RESIDENCY.changes() else { return };
        if self.requested {
            crate::metal::residency_timed("end", Some(&self.set), || self.set.endResidency());
        }
        self.set.removeAllAllocations();
        let _commit = Timer::counted(Metric::SetCommit, Metric::SetCommits);
        crate::metal::residency_timed("heap_commit", Some(&self.set), || self.set.commit());
    }
}

/// Prepared Metal descriptor words and ownership, independent of any heap slot. Sampler IDs
/// remain owned by Metal's existing sampler cache for the device's lifetime.
#[derive(Clone)]
pub struct Descriptor {
    words: [u64; 3],
    keep: Option<Rc<HeapRef>>,
    kind: Metric,
    /// Whether shaders may write the entry it was captured from (a texture without `ShaderWrite`).
    can_write: bool,
}

impl Heap {
    #[inline]
    pub(crate) fn buf(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        self.buf.as_ref().expect("live heap")
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub(super) fn contents_ptr(&self) -> *mut [u64; 3] {
        self.contents.as_ptr()
    }

    #[inline]
    pub(super) fn capture_dense_metrics(
        &self,
        dense: &crate::dense::Dense<DenseAlloc, TextureObject>,
    ) -> DenseMetrics {
        self.typed_views.set(dense.typed());
        self.sticky_retired.set(dense.sticky_retired());
        DenseMetrics {
            retired_views: dense.retired_views(),
            uncommitted_retired: dense.uncommitted_retired(),
            total_retired: dense.retired(),
        }
    }

    #[inline]
    pub(super) fn needs_dense_flush(&self, metrics: DenseMetrics) -> bool {
        if self.set.is_none() {
            return false;
        }
        let alloc_retired = if self.sticky.get() {
            metrics.uncommitted_retired
        } else {
            metrics.total_retired
        };
        metrics.retired_views > RETIRED_OBJECTS || alloc_retired > RETIRED_OBJECTS
    }

    #[inline]
    pub(super) fn mark_dense_dirty(
        &self,
        change: crate::dense::Change,
        ro_changed: bool,
        metrics: DenseMetrics,
    ) {
        if ro_changed || change.added || change.retired {
            self.slices_dirty.set(true);
        }
        if self.set.is_some() {
            let membership_dirty = if self.sticky.get() {
                if change.retired && change.retired_dead {
                    self.sticky_dead_deferred.set(true);
                    let frame = crate::metal::frame_epoch();
                    let same_frame = frame != 0 && self.last_evict_frame.get() == frame;
                    if (async_encode::is_busy() || same_frame)
                        && metrics.total_retired <= STICKY_DEFER_CAP
                    {
                        change.needs_add || !change.was_committed
                    } else {
                        true
                    }
                } else {
                    change.needs_add || (change.retired && !change.was_committed)
                }
            } else {
                change.added || change.retired
            };
            if membership_dirty {
                self.dirty.set(true);
            }
            if metrics.retired_views > 0 {
                self.views_dirty.set(true);
            }
        }
    }

    /// Updates dirty flags after a dense write and flushes bounded retired views/allocations.
    /// Retired view flushes are decoupled from `commit_set()` so view churn never forces a
    /// mid-frame `MTLResidencySet::commit()`.
    pub(super) fn finish_dense_change(
        &self,
        metal: &Metal,
        change: crate::dense::Change,
        ro_changed: bool,
        metrics: DenseMetrics,
    ) {
        self.mark_dense_dirty(change, ro_changed, metrics);
        if self.set.is_some() {
            if metrics.retired_views > RETIRED_OBJECTS {
                self.flush_retired_views(metal);
            }
            let alloc_retired = if self.sticky.get() {
                metrics.uncommitted_retired
            } else {
                metrics.total_retired
            };
            if alloc_retired > RETIRED_OBJECTS {
                self.commit_set(metal);
            }
        }
    }

    pub fn capture_descriptor(&self, index: usize) -> Descriptor {
        let words = self.argument_words(index);
        let keep = match &self.dense {
            Some(dense) => dense
                .borrow()
                .get(index)
                .map(|(_, a, view)| Rc::new((a.res.clone(), view.cloned(), a.alive.clone()))),
            None => self.refs.borrow().get(&index).cloned(),
        };
        let kind = if self.kind == HeapKind::Sampler { Metric::MirrorSampler }
            else if words[0] != 0 && keep.as_ref().is_some_and(|r| r.1.is_some()) { Metric::MirrorTyped }
            else if words[1] != 0 { Metric::MirrorImage }
            else if words[2] == 0 { Metric::MirrorNull }
            else { Metric::MirrorBuffer };
        let can_write = match &self.dense {
            Some(dense) => !dense.borrow().is_read_only(index),
            None => !self.read_only.borrow().contains(&index),
        };
        Descriptor { words, keep, kind, can_write }
    }

    /// Reconcile desired membership with the last commit: one add or one remove per allocation
    /// per commit, submitted in batched `addAllocations:count:` / `removeAllocations:count:` calls.
    /// In sticky mode (`self.sticky == true`), still-live allocations stay resident across `1 -> 0`
    /// overwrites; only evicted/destroyed allocations are removed unless `eager` is true.
    fn commit_set(&self, metal: &Metal) -> bool {
        self.commit_set_mode(metal, !self.sticky.get(), false)
    }

    fn commit_set_evict_dead(&self, metal: &Metal) -> bool {
        self.commit_set_mode(metal, !self.sticky.get(), true)
    }

    pub(super) fn shallow_snapshot(&self) -> Self {
        Heap {
            buf: self.buf.clone(),
            contents: self.contents,
            gpu_address: self.gpu_address,
            kind: self.kind,
            count: self.count,
            guest: guest::HeapState::default(),
            trace_mirrors: false,
            fast_buffers: false,
            raw_buffers: RefCell::default(),
            refs: RefCell::default(),
            typed_views: Cell::new(0),
            alloc_counts: RefCell::default(),
            read_only: RefCell::default(),
            alloc_slices: RefCell::default(),
            slices_dirty: Cell::new(false),
            set: None,
            in_set: RefCell::default(),
            dirty: Cell::new(false),
            views_dirty: Cell::new(false),
            requested: false,
            retired: RefCell::default(),
            retired_views: RefCell::default(),
            dense: None,
            sticky: Cell::new(false),
            sticky_retired: Cell::new(0),
            seen_evicted_gen: Cell::new(0),
            sticky_dead_deferred: Cell::new(false),
            last_evict_frame: Cell::new(0),
            sweep_countdown: Cell::new(0),
            sweep_threshold_bytes: Cell::new(0),
            set_commits: Cell::new(0),
            kept: std::rc::Weak::new(),
        }
    }

    fn commit_set_eager(&self, metal: &Metal) -> bool {
        self.commit_set_mode(metal, true, false)
    }

    fn commit_set_mode(&self, metal: &Metal, eager: bool, force_evict_dead: bool) -> bool {
        let mut published = false;
        if let Some(set) = &self.set {
            let Some(_changes) = RESIDENCY.changes() else { return false };
            let counts = self.alloc_counts.borrow();
            let mut in_set = self.in_set.borrow_mut();
            let mut retired = self.retired.borrow_mut();
            let mut dense = self.dense.as_ref().map(|d| d.borrow_mut());
            let mut to_add: Vec<NonNull<ProtocolObject<dyn MTLAllocation>>> = Vec::new();
            let mut to_remove: Vec<NonNull<ProtocolObject<dyn MTLAllocation>>> = Vec::new();
            if self.set_commits.get() == 0 {
                to_add.push(NonNull::from(ProtocolObject::from_ref(&**self.buf())));
            }
            let evicted_epoch = crate::metal::evicted_gen();
            let frame = crate::metal::frame_epoch();
            let same_frame = frame != 0 && self.last_evict_frame.get() == frame;
            let need_dead_scan = force_evict_dead
                || self.sticky_dead_deferred.get()
                || self.seen_evicted_gen.get() != evicted_epoch;
            let defer_dead_removes = !eager
                && !force_evict_dead
                && self.sticky.get()
                && self.sticky_retired.get() <= STICKY_DEFER_CAP
                && self.set_commits.get() > 0
                && (async_encode::is_busy() || same_frame);
            let scan_sticky = need_dead_scan && !defer_dead_removes;
            {
                let mut add_res = |allocation: &Res| {
                    to_add.push(NonNull::from(ProtocolObject::from_ref(&**allocation)));
                };
                let mut remove_res = |allocation: &Res| {
                    to_remove.push(NonNull::from(ProtocolObject::from_ref(&**allocation)));
                };
                match &mut dense {
                    Some(dense) => {
                        if eager {
                            dense.reconcile(
                                |a| add_res(&a.res),
                                |a| remove_res(&a.res),
                            );
                        } else if !scan_sticky {
                            dense.reconcile_sticky(
                                |a| add_res(&a.res),
                                |a| remove_res(&a.res),
                                false,
                                |_, _| false,
                            );
                        } else {
                            dense.reconcile_sticky(
                                |a| add_res(&a.res),
                                |a| remove_res(&a.res),
                                true,
                                |_, a| !a.alive.is_alive(),
                            );
                        }
                    }
                    None => {
                        crate::residency::reconcile(&counts, &mut in_set, &retired, add_res, remove_res);
                    }
                }
            }
            let adds = to_add.len() as u64;
            let removes = to_remove.len() as u64;
            metal.count(|c| {
                c.set_adds += adds;
                c.set_removes += removes;
            });
            frame_time::count(Metric::SetAdds, adds);
            frame_time::count(Metric::SetRemoves, removes);
            if adds != 0 || removes != 0 {
                async_encode::drain();
                if let Some(ptr) = NonNull::new(to_add.as_mut_ptr()) {
                    // SAFETY: `to_add` holds live `MTLAllocation` pointers retained by `dense`/legacy maps.
                    unsafe { set.addAllocations_count(ptr, to_add.len()) };
                }
                if let Some(ptr) = NonNull::new(to_remove.as_mut_ptr()) {
                    // SAFETY: `to_remove` holds live retired `MTLAllocation` pointers still owned until `finish_commit`.
                    unsafe { set.removeAllocations_count(ptr, to_remove.len()) };
                }
                self.publish_set(set);
                published = true;
            }
            // With no difference there is nothing pending in Metal, so retirement is safe too.
            // Only here, after the set is published, do the removed allocations go.
            // They are kept until the work submitted before has finished: a command buffer in
            // flight may still read them through entries or table copies written before
            // (docs/hang-notes.md).
            let (mut gone, mut views) = match &mut dense {
                Some(dense) => {
                    let (gone, views) = dense.finish_commit();
                    self.sticky_retired.set(dense.sticky_retired());
                    (gone.into_iter().map(|a| a.res).collect(), views)
                }
                None => (Vec::new(), Vec::new()),
            };
            views.append(&mut self.retired_views.borrow_mut());
            gone.extend(retired.drain().map(|(_, r)| r));
            metal.keep_until_done(gone, views);
            self.dirty.set(false);
            self.views_dirty.set(false);
            if eager || scan_sticky {
                self.sticky_dead_deferred.set(false);
                self.seen_evicted_gen.set(evicted_epoch);
                self.last_evict_frame.set(frame);
            } else if need_dead_scan {
                self.sticky_dead_deferred.set(true);
            }
        }
        published
    }

    fn sticky_action(&self, metal: &Metal, set: &ProtocolObject<dyn MTLResidencySet>) -> StickyAction {
        self.sticky_action_with_global_bytes(metal, set, || metal.dev.currentAllocatedSize() as u64)
    }

    fn sticky_action_with_global_bytes(
        &self,
        metal: &Metal,
        set: &ProtocolObject<dyn MTLResidencySet>,
        global_allocated_bytes: impl FnOnce() -> u64,
    ) -> StickyAction {
        if !self.sticky.get() || self.sticky_retired.get() == 0 {
            self.sticky_dead_deferred.set(false);
            return StickyAction::None;
        }
        let busy = async_encode::is_busy();
        let countdown = self.sweep_countdown.get();
        if countdown <= 1 {
            if !busy {
                self.sweep_countdown.set(STICKY_SWEEP_INTERVAL);
                let threshold = match self.sweep_threshold_bytes.get() {
                    0 => metal.recommended_working_set().saturating_mul(STICKY_SWEEP_PCT) / 100,
                    custom => custom,
                };
                if global_allocated_bytes().max(set.allocatedSize()) > threshold {
                    return StickyAction::SweepAll;
                }
            }
        } else {
            self.sweep_countdown.set(countdown - 1);
        }
        let evicted_epoch = crate::metal::evicted_gen();
        if self.sticky_dead_deferred.get() || self.seen_evicted_gen.get() != evicted_epoch {
            let frame = crate::metal::frame_epoch();
            let same_frame = frame != 0 && self.last_evict_frame.get() == frame;
            if (busy || same_frame) && self.sticky_retired.get() <= STICKY_DEFER_CAP {
                // Defer dead-sticky removal until async_encode is idle at the next frame boundary
                // so mid-frame drops never stall on `async_encode::drain()` or scan sticky_ids 34x/frame.
                self.sticky_dead_deferred.set(true);
                return StickyAction::None;
            }
            if let Some(dense) = &self.dense
                && dense.borrow().has_sticky_matching(|_, a| !a.alive.is_alive())
            {
                return StickyAction::EvictDead;
            }
            self.sticky_dead_deferred.set(false);
            self.seen_evicted_gen.set(evicted_epoch);
            self.last_evict_frame.set(frame);
        }
        StickyAction::None
    }

    /// Move overwritten or cleared typed views to `keep_until_done` without reconciling the
    /// residency set or calling `requestResidency` when no allocation membership changed.
    fn flush_retired_views(&self, metal: &Metal) {
        if self.set.is_some() {
            let mut views = match &self.dense {
                Some(dense) => dense.borrow_mut().take_retired_views(),
                None => Vec::new(),
            };
            views.append(&mut self.retired_views.borrow_mut());
            if !views.is_empty() {
                metal.keep_until_done(Vec::new(), views);
            }
            self.views_dirty.set(false);
        }
    }

    fn publish_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        let _commit = Timer::counted(Metric::SetCommit, Metric::SetCommits);
        crate::metal::residency_timed("heap_commit", Some(set), || set.commit());
        self.set_commits.set(self.set_commits.get() + 1);
    }

    /// Entries that name an allocation.
    fn named_entries(&self) -> usize {
        match &self.dense {
            Some(dense) => dense.borrow().entries(),
            None => self.refs.borrow().len(),
        }
    }

    /// Distinct allocations the entries name.
    fn named_allocations(&self) -> usize {
        match &self.dense {
            Some(dense) => dense.borrow().live(),
            None => self.alloc_counts.borrow().len(),
        }
    }

    /// Each distinct allocation the entries name, with its raw pointer.
    fn each_allocation(&self, mut f: impl FnMut(usize, &Res)) {
        match &self.dense {
            Some(dense) => dense.borrow().counts().for_each(|(id, _, a)| f(id, &a.res)),
            None => self.alloc_counts.borrow().iter().for_each(|(&id, (_, r))| f(id, r)),
        }
    }

    /// Each entry that names an allocation, with the allocation's raw pointer.
    fn each_entry(&self, mut f: impl FnMut(usize, usize)) {
        match &self.dense {
            Some(dense) => dense.borrow().iter().for_each(|(index, id, ..)| f(index, id)),
            None => self.refs.borrow().iter().for_each(|(&index, r)| {
                f(index, (&*r.0 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize)
            }),
        }
    }

    /// After entry `index` was written: whether it now names something shaders cannot write, and
    /// whether the allocations the heap names changed, for [`Self::with_slices`].
    fn note_entry(&self, index: usize, read_only: bool, allocations_changed: bool) {
        if let Some(dense) = &self.dense {
            let changed = dense.borrow_mut().set_read_only(index, read_only);
            if changed || allocations_changed {
                self.slices_dirty.set(true);
            }
            return;
        }
        let mut ro = self.read_only.borrow_mut();
        let changed = if read_only { ro.insert(index) } else { !ro.is_empty() && ro.remove(&index) };
        if changed || allocations_changed {
            self.slices_dirty.set(true);
        }
    }

    /// Removed objects (allocations, views) still owned for the next commit.
    #[cfg(test)]
    fn pending_retired(&self) -> (usize, usize) {
        match &self.dense {
            Some(dense) => {
                let dense = dense.borrow();
                (dense.retired(), dense.retired_views())
            }
            None => (self.retired.borrow().len(), self.retired_views.borrow().len()),
        }
    }

    #[cfg(test)]
    fn allocation_counts(&self) -> HashMap<usize, usize> {
        match &self.dense {
            Some(dense) => dense.borrow().counts().map(|(id, n, _)| (id, n)).collect(),
            None => self.alloc_counts.borrow().iter().map(|(&id, (n, _))| (id, *n)).collect(),
        }
    }

    /// The allocations the set holds as of the last commit, without the heap buffer.
    #[cfg(test)]
    fn committed(&self) -> HashSet<usize> {
        match &self.dense {
            Some(dense) => dense.borrow().membership(),
            None => self.in_set.borrow().iter().copied().collect(),
        }
    }

    /// The allocation (raw pointer) and typed view entry `index` names.
    #[cfg(test)]
    fn entry(&self, index: usize) -> Option<(usize, Option<TextureObject>)> {
        match &self.dense {
            Some(dense) => dense.borrow().get(index).map(|(id, _, view)| (id, view.cloned())),
            None => self.refs.borrow().get(&index).map(|r| {
                ((&*r.0 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize, r.1.clone())
            }),
        }
    }
}

impl Heap {
    /// The allocations the heap names, split read-only and writable, for an unbounded pass.
    fn with_slices<R>(&self, f: impl FnOnce(&[RawRes], &[RawRes]) -> R) -> R {
        if self.slices_dirty.replace(false) {
            // An allocation is writable when any entry naming it is.
            let mut writable = FastSet::default();
            if let Some(dense) = &self.dense {
                let dense = dense.borrow();
                for (index, id, ..) in dense.iter() {
                    if !dense.is_read_only(index) {
                        writable.insert(id);
                    }
                }
            } else {
                let read_only = self.read_only.borrow();
                self.each_entry(|index, id| {
                    if !read_only.contains(&index) {
                        writable.insert(id);
                    }
                });
            }
            let mut slices = self.alloc_slices.borrow_mut();
            let (ro, rw) = &mut *slices;
            ro.clear();
            rw.clear();
            self.each_allocation(|id, r| {
                let ptr = NonNull::from(ProtocolObject::from_ref(&**r));
                if writable.contains(&id) { rw.push(ptr) } else { ro.push(ptr) }
            });
        }
        let slices = self.alloc_slices.borrow();
        f(&slices.0, &slices.1)
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        let Some(set) = self.set.take() else { return };
        let Some(buf) = self.buf.take() else { return };
        let retired = RetiredHeap {
            set,
            requested: self.requested,
            _buf: buf,
            _dense: self.dense.take().map(RefCell::into_inner),
            _refs: std::mem::take(self.refs.get_mut()),
            _alloc_counts: std::mem::take(self.alloc_counts.get_mut()),
            _retired: std::mem::take(self.retired.get_mut()),
            _retired_views: std::mem::take(self.retired_views.get_mut()),
            _in_set: std::mem::take(self.in_set.get_mut()),
        };
        let mark = work_mark();
        if !work_done(mark)
            && RESIDENCY.changes().is_some()
            && let Some(kept) = self.kept.upgrade()
        {
            let mut kept = kept.borrow_mut();
            match kept.back_mut() {
                Some(entry) if entry.mark == mark => entry.heaps.push(retired),
                _ => kept.push_back(KeptEntry {
                    mark,
                    resources: Vec::new(),
                    views: Vec::new(),
                    heaps: vec![retired],
                }),
            }
        }
    }
}

#[derive(Clone, Copy)]
struct TextureMeta {
    ty: MTLTextureType,
    mtl_format: MTLPixelFormat,
    width: usize,
    height: usize,
    depth: usize,
    slices: usize,
    array_length: usize,
    mip_levels: usize,
    sample_count: usize,
    is_buffer: bool,
    is_heap_placed: bool,
    has_parent: bool,
    parent_ptr: usize,
    parent_level: usize,
    parent_slice: usize,
}

impl TextureMeta {
    fn of(t: &ProtocolObject<dyn MTLTexture>) -> Self {
        let is_buffer = t.buffer().is_some();
        let is_heap_placed = MTLResource::heap(t).is_some();
        let (parent_ptr, parent_level, parent_slice) = match t.parentTexture() {
            Some(p) => (
                Retained::as_ptr(&p) as *const u8 as usize,
                t.parentRelativeLevel(),
                t.parentRelativeSlice(),
            ),
            None => (0, 0, 0),
        };
        let ty = t.textureType();
        let array_length = t.arrayLength();
        let slices = match ty {
            MTLTextureType::Type1DArray
            | MTLTextureType::Type2DArray
            | MTLTextureType::Type2DMultisampleArray => array_length,
            MTLTextureType::TypeCube => 6,
            MTLTextureType::TypeCubeArray => array_length * 6,
            _ => 1,
        };
        Self {
            ty,
            mtl_format: t.pixelFormat(),
            width: t.width(),
            height: t.height(),
            depth: t.depth(),
            slices,
            array_length,
            mip_levels: t.mipmapLevelCount(),
            sample_count: t.sampleCount(),
            is_buffer,
            is_heap_placed,
            has_parent: !is_buffer && parent_ptr != 0,
            parent_ptr,
            parent_level,
            parent_slice,
        }
    }
}

struct CachedTexView {
    tex: TextureObject,
    gpu_id: u64,
    can_write: bool,
    meta: TextureMeta,
}

pub struct Texture {
    tex: Retained<ProtocolObject<dyn MTLTexture>>,
    gpu_id: u64,
    root_ptr: usize,
    can_write: bool,
    /// What the pixels are as Metal reads them: sizes the CPU transfers' bounds check.
    format: Format,
    /// Cached immutable properties read from `tex` at creation to avoid ObjC calls on view hits.
    meta: TextureMeta,
    /// Liveness token for the root texture (or backing buffer) for sticky residency reclamation.
    alive: crate::metal::Alive,
    /// Number of addressed layers when this texture is used as a render attachment.
    target_layers: usize,
    /// Present reuses the display-value view instead of allocating an sRGB view each frame.
    present_view: std::cell::OnceCell<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// 2-generation hot/cold cache of format/type/mip/slice views (`(hot, cold)` rotating at `TEXTURE_VIEWS`).
    views: RefCell<(FastMap<TextureViewKey, CachedTexView>, FastMap<TextureViewKey, CachedTexView>)>,
}

impl Drop for Texture {
    fn drop(&mut self) {
        let self_ptr = Retained::as_ptr(&self.tex) as *const u8 as usize;
        if self.root_ptr != 0 && self.root_ptr == self_ptr {
            self.alive.mark_dead();
        }
    }
}

fn root_parent_texture(
    tex: &ProtocolObject<dyn MTLTexture>,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let mut parent = tex.parentTexture()?;
    while let Some(p) = parent.parentTexture() {
        parent = p;
    }
    Some(parent)
}

/// Thread-safe handle for off-lock `MTLTexture::replaceRegion` uploads.
#[derive(Clone)]
pub struct UploadTarget {
    tex: Retained<ProtocolObject<dyn MTLTexture>>,
    format: Format,
}

// SAFETY: `MTLTexture::replaceRegion` on separate textures from worker threads is thread-safe once
// callers guarantee distinct target textures and no concurrent GPU command buffer encodes against them.
unsafe impl Send for UploadTarget {}
unsafe impl Sync for UploadTarget {}

impl UploadTarget {
    pub fn ptr_id(&self) -> usize {
        Retained::as_ptr(&self.tex) as usize
    }

    pub fn upload_texture(
        &self,
        mip: usize,
        slice: usize,
        data: &[u8],
        row_pitch: usize,
        slice_pitch: usize,
    ) {
        upload_texture_raw(&self.tex, self.format, mip, slice, data, row_pitch, slice_pitch);
    }

    pub fn upload_texture_rows(
        &self,
        mip_slice: (usize, usize),
        rows: std::ops::Range<usize>,
        data: &[u8],
        row_pitch: usize,
    ) {
        upload_texture_rows_raw(&self.tex, self.format, mip_slice, rows, data, row_pitch);
    }
}

pub fn upload_target(t: &Texture) -> UploadTarget {
    UploadTarget { tex: t.tex.clone(), format: t.format }
}

/// Whether the transfer fits; else logs it (the backtrace once) and says to skip it.
#[allow(clippy::too_many_arguments)]
fn transfer_fits_raw(
    what: &str,
    tex: &ProtocolObject<dyn MTLTexture>,
    format: Format,
    mip: usize,
    dims: [usize; 3],
    row_pitch: usize,
    slice_pitch: usize,
    len: usize,
) -> bool {
    static FIRST: std::sync::Once = std::sync::Once::new();
    let Err((row, total)) = transfer_need(format, dims, row_pitch, slice_pitch, len) else {
        return true;
    };
    tracing::warn!(
        "{what} skipped: {:?} {:?} mip {mip} region {}x{}x{} row_pitch {row_pitch} slice_pitch {slice_pitch} buffer {len} bytes, needs row {row} total {total}",
        format, tex.pixelFormat(), dims[0], dims[1], dims[2]
    );
    FIRST.call_once(|| tracing::warn!("first refused transfer, called from:\n{}", std::backtrace::Backtrace::force_capture()));
    false
}

/// `BAREMETAL_PRIVATE_TARGETS=<width>`: allocate 2D colour render targets `>= width` as
/// `MTLStorageMode::Private` to enable Apple Silicon hardware lossless framebuffer compression.
fn private_targets_min_width() -> usize {
    static MIN_W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_W.get_or_init(|| {
        std::env::var("BAREMETAL_PRIVATE_TARGETS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

fn private_targets_hdr_only() -> bool {
    static HDR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HDR.get_or_init(|| std::env::var("BAREMETAL_PRIVATE_TARGETS_HDR").as_deref() == Ok("1"))
}

/// `BAREMETAL_PRIVATE_DEPTH=1`: also allocate `D32Float` / `D16Unorm` depth RTs as Private so
/// Apple9 can enable hardware lossless Hi-Z depth compression (default OFF).
fn private_depth_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_PRIVATE_DEPTH").as_deref() == Ok("1"))
}

/// `BAREMETAL_PRIVATE_UAVS=1`: also allocate concrete 2D/2DArray UAV textures as Private
/// (and omit `PixelFormatView` when `BAREMETAL_RT_NO_PFV=1`) for Apple9 lossless compression (default OFF).
fn private_uavs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_PRIVATE_UAVS").as_deref() == Ok("1"))
}

fn use_private_target(d: &TextureDesc, min_width: usize) -> bool {
    use_private_target_with_uavs(d, min_width, private_depth_enabled(), private_uavs_enabled())
}

fn use_private_target_inner(d: &TextureDesc, min_width: usize, private_depth: bool) -> bool {
    use_private_target_with_uavs(d, min_width, private_depth, false)
}

/// 2D UAV shapes copied back to title memory every frame by `BackMode::Water`
/// (`crates/baremetal-gpu/src/native/textures.rs`):
/// - `(256, 256, DXGI 41 = R32Float)` (height, 256 KiB)
/// - `(256, 256, DXGI 16 = Rg32Float)` (displacement, 512 KiB)
/// - `(64, 64, DXGI 16 = Rg32Float)` (reduced displacement, 32 KiB)
/// - `(128, 128, DXGI 36 = Rg16Uint)` (min/max, 64 KiB)
///
/// Kept `MTLStorageMode::Shared` so per-frame CPU copy-back reads via direct
/// `MTLTexture::getBytes` instead of allocating a staging buffer and blocking on
/// `cb.waitUntilCompleted()` on a sync blit queue under the global `TITLE` mutex.
fn is_water_copyback_uav(d: &TextureDesc) -> bool {
    d.unordered_access
        && d.dim == TexDim::D2
        && d.depth_or_layers.max(1) == 1
        && matches!(
            (d.width, d.height, d.format),
            (256, 256, Format::R32Float | Format::Rg32Float)
                | (64, 64, Format::Rg32Float)
                | (128, 128, Format::Rg16Uint)
        )
}

fn use_private_target_with_uavs(
    d: &TextureDesc,
    min_width: usize,
    private_depth: bool,
    private_uavs: bool,
) -> bool {
    if min_width == 0 || is_water_copyback_uav(d) {
        return false;
    }
    // Private D32/D16 → Apple9 Hi-Z; D32FloatS8 stays Shared (stencil plane / blit options).
    if private_depth
        && d.render_target
        && !d.unordered_access
        && d.width >= min_width
        && matches!(d.dim, TexDim::D2 | TexDim::D2Array)
        && matches!(d.format, Format::D32Float | Format::D16Unorm)
    {
        return true;
    }
    let colour_ok = d.render_target || (private_uavs && !d.render_target && d.unordered_access);
    colour_ok
        && d.width >= min_width
        && matches!(d.dim, TexDim::D2 | TexDim::D2Array)
        && !d.format.is_depth()
        && !is_depth(pixel_format(d.format))
        && d.format.block().0 == 1
        && (!private_targets_hdr_only()
            || matches!(
                pixel_format(d.format),
                MTLPixelFormat::RG11B10Float
                    | MTLPixelFormat::RGBA16Float
                    | MTLPixelFormat::RG16Float
                    | MTLPixelFormat::R16Float
                    | MTLPixelFormat::R32Float
                    | MTLPixelFormat::RG32Float
                    | MTLPixelFormat::RGBA32Float
            ))
}

#[cfg(test)]
mod private_target {
    use super::*;

    fn depth_rt(format: Format, width: usize) -> TextureDesc {
        TextureDesc {
            render_target: true,
            ..TextureDesc::d2(format, width, width)
        }
    }

    #[test]
    fn use_private_target_depth_opt_in() {
        let d32 = depth_rt(Format::D32Float, 256);
        let d16 = depth_rt(Format::D16Unorm, 256);
        assert!(!use_private_target_inner(&d32, 256, false));
        assert!(!use_private_target_inner(&d16, 256, false));
        assert!(use_private_target_inner(&d32, 256, true));
        assert!(use_private_target_inner(&d16, 256, true));
        assert!(!use_private_target_inner(&depth_rt(Format::D32FloatS8, 256), 256, true));
        let mut uav = depth_rt(Format::D32Float, 256);
        uav.unordered_access = true;
        assert!(!use_private_target_inner(&uav, 256, true));
        assert!(!use_private_target_inner(&d32, 0, true));
        assert!(!use_private_target_inner(&depth_rt(Format::D32Float, 128), 256, true));
    }

    #[test]
    fn use_private_uavs_opt_in() {
        let mut uav = TextureDesc::d2(Format::Rgba16Float, 256, 256);
        uav.unordered_access = true;
        assert!(!use_private_target_with_uavs(&uav, 256, false, false));
        assert!(!omits_pixel_format_view_with_uavs(&uav, 1, true, false));
        assert!(use_private_target_with_uavs(&uav, 256, false, true));
        assert!(omits_pixel_format_view_with_uavs(&uav, 1, true, true));

        let mut depth_uav = TextureDesc::d2(Format::D32Float, 256, 256);
        depth_uav.unordered_access = true;
        assert!(!use_private_target_with_uavs(&depth_uav, 256, true, true));
        assert!(!omits_pixel_format_view_with_uavs(&depth_uav, 1, true, true));

        let mut bc = TextureDesc::d2(Format::Bc1, 256, 256);
        bc.unordered_access = true;
        assert!(!use_private_target_with_uavs(&bc, 256, false, true));
        assert!(!omits_pixel_format_view_with_uavs(&bc, 1, true, true));
    }

    #[test]
    fn use_private_uavs_keeps_water_copyback_uavs_shared() {
        for (w, h, format) in [
            (256, 256, Format::R32Float),
            (256, 256, Format::Rg32Float),
            (64, 64, Format::Rg32Float),
            (128, 128, Format::Rg16Uint),
        ] {
            for render_target in [false, true] {
                let mut d = TextureDesc::d2(format, w, h);
                d.unordered_access = true;
                d.render_target = render_target;
                assert!(
                    !use_private_target_with_uavs(&d, 64, false, true),
                    "water UAV {w}x{h} {format:?} rt={render_target} must stay Shared"
                );
                assert!(
                    !omits_pixel_format_view_with_uavs(&d, 1, true, true),
                    "water UAV {w}x{h} {format:?} rt={render_target} must keep PixelFormatView"
                );
            }
        }

        // Non-UAV render targets of the same shape still use Private (and omit PFV for R32Float).
        let mut r32_rt = TextureDesc::d2(Format::R32Float, 256, 256);
        r32_rt.render_target = true;
        assert!(use_private_target_with_uavs(&r32_rt, 256, false, true));
        assert!(omits_pixel_format_view_with_uavs(&r32_rt, 1, true, true));

        let mut rg32_rt = TextureDesc::d2(Format::Rg32Float, 256, 256);
        rg32_rt.render_target = true;
        assert!(use_private_target_with_uavs(&rg32_rt, 256, false, true));

        // Other 256+ UAVs still use Private when BAREMETAL_PRIVATE_UAVS=1.
        for (dim, layers, w, h, format) in [
            (TexDim::D2, 1, 256, 256, Format::Rgba16Float),
            (TexDim::D2, 1, 512, 512, Format::R32Float),
            (TexDim::D2, 1, 512, 512, Format::Rg32Float),
            (TexDim::D2, 1, 256, 256, Format::Rgba8Unorm),
            (TexDim::D2Array, 2, 256, 256, Format::R32Float),
        ] {
            let mut uav = TextureDesc::d2(format, w, h);
            uav.dim = dim;
            uav.depth_or_layers = layers;
            uav.unordered_access = true;
            assert!(
                use_private_target_with_uavs(&uav, 256, false, true),
                "non-water UAV {dim:?}x{layers} {w}x{h} {format:?} should still use Private"
            );
        }
    }

    #[test]
    fn read_texture_completed_reads_shared_and_rejects_invalid() {
        let Ok(m) = Metal::new() else { return };
        let mut d = TextureDesc::d2(Format::R32Float, 4, 4);
        d.unordered_access = true;
        let tex = m.create_texture(&d).unwrap();
        assert_eq!(MTLResource::storageMode(&*tex.tex), MTLStorageMode::Shared);

        // Verify all-0xA5 and all-0x5A payloads read back directly without false refusal.
        for pattern in [0xA5u8, 0x5Au8, 0x3Cu8] {
            let src = vec![pattern; 4 * 4 * 4];
            m.upload_texture(&tex, 0, 0, &src, 4 * 4, 0);
            let mut out = vec![0u8; src.len()];
            assert!(m.read_texture_completed(&tex, 0, 0, &mut out, 4 * 4, 0));
            assert_eq!(out, src);
        }

        // Refused transfer (buffer too small) returns false without mutating out.
        let mut tiny = [0xEEu8; 4];
        assert!(!m.read_texture_completed(&tex, 0, 0, &mut tiny, 4 * 4, 0));
        assert_eq!(tiny, [0xEEu8; 4]);

        // Combined depth+stencil returns false (Metal getBytes yields no bytes).
        let mut ds = TextureDesc::d2(Format::D32FloatS8, 4, 4);
        ds.render_target = true;
        let ds_tex = m.create_texture(&ds).unwrap();
        let mut out = vec![0x77u8; 4 * 4 * 4];
        assert!(!m.read_texture_completed(&ds_tex, 0, 0, &mut out, 4 * 4, 0));
        assert!(out.iter().all(|&b| b == 0x77));
    }
}

enum StageDir<'a> {
    Upload(&'a [u8]),
    Read(&'a mut [u8]),
}

fn mtl_pixel_format_block_dim(fmt: MTLPixelFormat) -> usize {
    match fmt {
        MTLPixelFormat::BC1_RGBA
        | MTLPixelFormat::BC1_RGBA_sRGB
        | MTLPixelFormat::BC2_RGBA
        | MTLPixelFormat::BC2_RGBA_sRGB
        | MTLPixelFormat::BC3_RGBA
        | MTLPixelFormat::BC3_RGBA_sRGB
        | MTLPixelFormat::BC4_RUnorm
        | MTLPixelFormat::BC4_RSnorm
        | MTLPixelFormat::BC5_RGUnorm
        | MTLPixelFormat::BC5_RGSnorm
        | MTLPixelFormat::BC6H_RGBFloat
        | MTLPixelFormat::BC6H_RGBUfloat
        | MTLPixelFormat::BC7_RGBAUnorm
        | MTLPixelFormat::BC7_RGBAUnorm_sRGB => 4,
        _ => 1,
    }
}

fn stage_texture_transfer_bytes(fmt: MTLPixelFormat, h: usize, row_pitch: usize) -> usize {
    let block_dim = mtl_pixel_format_block_dim(fmt);
    let rows = if block_dim > 1 { h.div_ceil(block_dim) } else { h };
    row_pitch * rows
}

/// Blit-stages CPU upload/readback for `MTLStorageMode::Private` textures on a dedicated queue.
/// Returns `true` if the blit completed (or had 0 bytes to transfer).
fn stage_texture_raw(
    tex: &ProtocolObject<dyn MTLTexture>,
    (mip, slice): (usize, usize),
    origin: [usize; 2],
    [w, h]: [usize; 2],
    row_pitch: usize,
    dir: StageDir<'_>,
) -> bool {
    struct SyncQueue(Retained<ProtocolObject<dyn MTLCommandQueue>>);
    // SAFETY: MTLCommandQueue is thread-safe for commandBuffer() creation across threads.
    unsafe impl Send for SyncQueue {}
    unsafe impl Sync for SyncQueue {}
    static QUEUE: std::sync::OnceLock<Option<SyncQueue>> = std::sync::OnceLock::new();
    let dev = MTLResource::device(tex);
    let q_slot = QUEUE.get_or_init(|| dev.newCommandQueue().map(SyncQueue));
    let Some(SyncQueue(queue)) = q_slot else {
        tracing::warn!("private texture stage skipped: no command queue");
        return false;
    };
    let bytes = stage_texture_transfer_bytes(tex.pixelFormat(), h, row_pitch);
    if bytes == 0 {
        return true;
    }
    let buf = match &dir {
        StageDir::Upload(data) => {
            if data.len() >= bytes {
                let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast()) else {
                    return false;
                };
                // SAFETY: `data.len() >= bytes` verified above.
                unsafe {
                    dev.newBufferWithBytes_length_options(
                        ptr,
                        bytes,
                        MTLResourceOptions::StorageModeShared,
                    )
                }
            } else {
                let b = dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
                if let Some(ref b) = b {
                    let dst = b.contents().as_ptr().cast::<u8>();
                    // SAFETY: `b` holds `bytes` bytes and `data.len() < bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                        std::ptr::write_bytes(dst.add(data.len()), 0, bytes - data.len());
                    }
                }
                b
            }
        }
        StageDir::Read(_) => dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared),
    };
    let (Some(buf), Some(cb)) = (buf, queue.commandBuffer()) else {
        tracing::warn!(bytes, "private texture stage skipped: no staging buffer or CB");
        return false;
    };
    let Some(blit) = cb.blitCommandEncoder() else {
        tracing::warn!("private texture stage skipped: no blit encoder");
        return false;
    };
    let at = MTLOrigin { x: origin[0], y: origin[1], z: 0 };
    let region = MTLSize { width: w, height: h, depth: 1 };
    // SAFETY: validated region and pitches fit inside both buffer and texture mip.
    unsafe {
        match dir {
            StageDir::Upload(_) => blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &buf, 0, row_pitch, bytes, region, tex, slice, mip, at,
            ),
            StageDir::Read(_) => blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                tex, slice, mip, at, region, &buf, 0, row_pitch, bytes,
            ),
        }
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        tracing::warn!(status = ?cb.status(), "private texture stage failed");
        return false;
    }
    if let StageDir::Read(out) = dir {
        let n = bytes.min(out.len());
        // SAFETY: completed shared buffer of `bytes` bytes.
        let src = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), n) };
        out[..n].copy_from_slice(src);
    }
    true
}

fn read_texture_raw(
    t: &Texture,
    mip: usize,
    slice: usize,
    out: &mut [u8],
    row_pitch: usize,
    slice_pitch: usize,
) -> bool {
    if matches!(t.format, Format::D32FloatS8 | Format::X32Stencil8) {
        return false;
    }
    let (w, h, d) = (
        (t.tex.width() >> mip).max(1),
        (t.tex.height() >> mip).max(1),
        (t.tex.depth() >> mip).max(1),
    );
    if !transfer_fits("read_texture", t, mip, [w, h, d], row_pitch, slice_pitch, out.len()) {
        return false;
    }
    if MTLResource::storageMode(&*t.tex) == MTLStorageMode::Private {
        return stage_texture_raw(&t.tex, (mip, slice), [0, 0], [w, h], row_pitch, StageDir::Read(out));
    }
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: size([w, h, d]),
    };
    let is_1d = matches!(
        t.tex.textureType(),
        MTLTextureType::Type1D | MTLTextureType::Type1DArray
    );
    // SAFETY: `out` covers the region at the given pitches.
    unsafe {
        t.tex
            .getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                if is_1d { 0 } else { row_pitch },
                if is_1d { 0 } else { slice_pitch },
                region,
                mip,
                slice,
            )
    };
    true
}

fn upload_texture_raw(
    tex: &ProtocolObject<dyn MTLTexture>,
    format: Format,
    mip: usize,
    slice: usize,
    data: &[u8],
    row_pitch: usize,
    slice_pitch: usize,
) {
    let (w, h, d) = (
        (tex.width() >> mip).max(1),
        (tex.height() >> mip).max(1),
        (tex.depth() >> mip).max(1),
    );
    if !transfer_fits_raw("upload_texture", tex, format, mip, [w, h, d], row_pitch, slice_pitch, data.len()) {
        return;
    }
    if MTLResource::storageMode(tex) == MTLStorageMode::Private {
        stage_texture_raw(tex, (mip, slice), [0, 0], [w, h], row_pitch, StageDir::Upload(data));
        return;
    }
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: size([w, h, d]),
    };
    let is_1d = matches!(
        tex.textureType(),
        MTLTextureType::Type1D | MTLTextureType::Type1DArray
    );
    // SAFETY: `data` covers the region at the given pitches (callers size it by `Format::row_bytes`).
    unsafe {
        tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
            region,
            mip,
            slice,
            NonNull::new(data.as_ptr().cast_mut().cast()).unwrap(),
            if is_1d { 0 } else { row_pitch },
            if is_1d { 0 } else { slice_pitch },
        )
    };
}

fn upload_texture_rows_raw(
    tex: &ProtocolObject<dyn MTLTexture>,
    format: Format,
    (mip, slice): (usize, usize),
    rows: std::ops::Range<usize>,
    data: &[u8],
    row_pitch: usize,
) {
    let width = (tex.width() >> mip).max(1);
    let height = (tex.height() >> mip).max(1);
    let block = format.block().0;
    if rows.is_empty()
        || rows.end > height
        || !rows.start.is_multiple_of(block)
        || (rows.end != height && !rows.end.is_multiple_of(block))
        || !transfer_fits_raw("upload_texture_rows", tex, format, mip, [width, rows.len(), 1], row_pitch, data.len(), data.len())
    {
        return;
    }
    if MTLResource::storageMode(tex) == MTLStorageMode::Private {
        stage_texture_raw(tex, (mip, slice), [0, rows.start], [width, rows.len()], row_pitch, StageDir::Upload(data));
        return;
    }
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: rows.start, z: 0 },
        size: size([width, rows.len(), 1]),
    };
    // SAFETY: the validated pitches cover the region, including a final partial BC block.
    unsafe {
        tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
            region,
            mip,
            slice,
            NonNull::new(data.as_ptr().cast_mut().cast()).unwrap(),
            row_pitch,
            data.len(),
        )
    };
}

/// What a CPU transfer of a `w` x `h` x `d` mip needs of `format`: `(row bytes, total bytes)`, or the
/// reason the pitches or the `len` bytes cannot hold it. Metal asserts (and may write past the buffer)
/// when the row pitch is short, so a refused transfer is skipped.
fn transfer_need(format: Format, [w, h, d]: [usize; 3], row_pitch: usize, slice_pitch: usize, len: usize) -> Result<usize, (usize, usize)> {
    let row = format.row_bytes(w);
    let rows = h.div_ceil(format.block().0);
    let image = (rows - 1) * row_pitch + row;
    let total = if d > 1 { (d - 1) * slice_pitch + image } else { image };
    if row_pitch < row || (d > 1 && slice_pitch < image) || len < total {
        return Err((row, total));
    }
    Ok(total)
}

/// Whether the transfer fits; else logs it (the backtrace once) and says to skip it.
#[allow(clippy::too_many_arguments)]
fn transfer_fits(what: &str, t: &Texture, mip: usize, dims: [usize; 3], row_pitch: usize, slice_pitch: usize, len: usize) -> bool {
    transfer_fits_raw(what, &t.tex, t.format, mip, dims, row_pitch, slice_pitch, len)
}

impl Texture {
    /// Width and height of mip 0 of the host Metal texture.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.meta.width, self.meta.height)
    }

    #[cfg(test)]
    pub(crate) fn gpu_id_for_test(&self) -> u64 {
        self.gpu_id
    }

    #[cfg(test)]
    pub(crate) fn from_raw_for_test(
        tex: Retained<ProtocolObject<dyn MTLTexture>>,
        format: Format,
    ) -> Self {
        let gpu_id = resource_id(tex.gpuResourceID());
        let root_ptr = Retained::as_ptr(&tex) as *const u8 as usize;
        let meta = TextureMeta::of(&tex);
        Texture {
            tex,
            gpu_id,
            root_ptr,
            can_write: false,
            format,
            meta,
            alive: crate::metal::Alive::inert(),
            target_layers: 1,
            present_view: std::cell::OnceCell::new(),
            views: RefCell::default(),
        }
    }

    pub(super) fn shallow_snapshot(&self) -> Self {
        Texture {
            tex: self.tex.clone(),
            gpu_id: self.gpu_id,
            root_ptr: self.root_ptr,
            can_write: self.can_write,
            format: self.format,
            meta: self.meta,
            alive: crate::metal::Alive::inert(),
            target_layers: self.target_layers,
            present_view: std::cell::OnceCell::new(),
            views: RefCell::default(),
        }
    }

    /// The pixel format the host Metal texture was created with.
    pub fn format(&self) -> Format {
        self.format
    }

    /// The texture as the bytes it holds when it is sRGB (a view in the plain format), else itself.
    pub(crate) fn view_without_srgb(&self, _m: &Metal) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let plain = match self.tex.pixelFormat() {
            MTLPixelFormat::RGBA8Unorm_sRGB => MTLPixelFormat::RGBA8Unorm,
            MTLPixelFormat::BGRA8Unorm_sRGB => MTLPixelFormat::BGRA8Unorm,
            _ => return self.tex.clone(),
        };
        self.present_view.get_or_init(|| {
            if !self.tex.usage().contains(MTLTextureUsage::PixelFormatView) {
                return self.tex.clone();
            }
            self.tex.newTextureViewWithPixelFormat(plain).unwrap_or_else(|| self.tex.clone())
        }).clone()
    }
}

pub struct Sampler(Retained<ProtocolObject<dyn MTLSamplerState>>);

pub struct RenderPipeline {
    pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// None: both faces are culled, so its draws are not encoded.
    // shortcut: that also skips their vertex or mesh program, whose side effects (stores) a GPU
    // culling both faces would still run; rasterization-disabled pipelines would keep them.
    cull: Option<MTLCullMode>,
    raster: Raster,
    conservative: bool,
    /// Opt-in 1-pass conservative triangle dilation companion PSO (`BAREMETAL_CONSERVATIVE_RASTER=dilate`).
    pub(crate) conservative_dilate: Option<crate::conservative_dilate::ConservativeDilate>,
    /// The pipeline's target has a stencil plane (the pass attaches it too).
    stencil: bool,
    /// Made for no colour and no depth target ([`targetless_samples`]): its draws run in a pass
    /// without attachments, and in no other.
    targetless: bool,
    mesh: Option<MeshDispatch>,
    object_static: Option<StaticSamplers>,
    /// Each stage's static samplers, which the stage's argument buffer points at.
    vs_static: Option<StaticSamplers>,
    ps_static: Option<StaticSamplers>,
    /// Hardware RayQuery path (`BAREMETAL_HW_RT=1`).
    uses_hw_rt: bool,
    /// Byte offset of `USER_HW_RT_TLAS` in the root argument block.
    tlas_root_offset: Option<u32>,
}

impl RenderPipeline {
    pub(super) fn shallow_snapshot(&self) -> Self {
        RenderPipeline {
            pso: self.pso.clone(),
            depth: self.depth.clone(),
            cull: self.cull,
            raster: self.raster,
            conservative: self.conservative,
            conservative_dilate: self.conservative_dilate.clone(),
            stencil: self.stencil,
            targetless: self.targetless,
            mesh: self.mesh.clone(),
            object_static: self.object_static.clone(),
            vs_static: self.vs_static.clone(),
            ps_static: self.ps_static.clone(),
            uses_hw_rt: self.uses_hw_rt,
            tlas_root_offset: self.tlas_root_offset,
        }
    }
}

struct StaticSamplersInner {
    table: Retained<ProtocolObject<dyn MTLBuffer>>,
    gpu_address: u64,
    offset: usize,
    /// The table holds only their resource IDs.
    _samplers: Box<[Retained<ProtocolObject<dyn MTLSamplerState>>]>,
}

/// One shader stage's static samplers, as Apple's converter reads them: not built into the
/// shader, but one table of `IRDescriptorTableEntry` (sampler, 0, LOD bias), `s0` first, whose
/// address the stage's top-level argument buffer holds at `offset`, right after the root
/// parameters. Nothing wrote that address before: the shader read a sampler through whatever
/// bytes followed the parameters, which sampled zeros on M1 and M2 (Apple7, Apple8) GPUs and
/// left the window black at the title's present pass (Native-Baremetal-macOS #26).
#[derive(Clone)]
pub(crate) struct StaticSamplers(std::sync::Arc<StaticSamplersInner>);

/// Common root / static-sampler arg length: stay on a `[u8; 256]` stack when it fits.
const ROOT_ARGS_STACK: usize = 256;

fn with_patched_root_args<R>(
    root: &[u8],
    offset: usize,
    gpu_address: u64,
    f: impl FnOnce(&[u8]) -> R,
) -> R {
    let need = root.len().max(offset + 8);
    let addr = gpu_address.to_le_bytes();
    if need <= ROOT_ARGS_STACK {
        let mut buf = std::mem::MaybeUninit::<[u8; ROOT_ARGS_STACK]>::uninit();
        let ptr = buf.as_mut_ptr().cast::<u8>();
        // SAFETY: `need <= ROOT_ARGS_STACK`; we initialize `0..root.len()` from `root`,
        // zero `root.len()..need` when `need > root.len()`, and write `addr` at `offset..offset+8`.
        unsafe {
            if !root.is_empty() {
                std::ptr::copy_nonoverlapping(root.as_ptr(), ptr, root.len());
            }
            if need > root.len() {
                std::ptr::write_bytes(ptr.add(root.len()), 0, need - root.len());
            }
            std::ptr::copy_nonoverlapping(addr.as_ptr(), ptr.add(offset), 8);
            f(std::slice::from_raw_parts(ptr, need))
        }
    } else {
        let mut v = root.to_vec();
        if v.len() < offset + 8 {
            v.resize(offset + 8, 0);
        }
        v[offset..offset + 8].copy_from_slice(&addr);
        f(&v)
    }
}

fn with_root_mut_scratch<R>(src: &[u8], min_len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    let need = src.len().max(min_len);
    if need <= ROOT_ARGS_STACK {
        let mut buf = std::mem::MaybeUninit::<[u8; ROOT_ARGS_STACK]>::uninit();
        let ptr = buf.as_mut_ptr().cast::<u8>();
        // SAFETY: `need <= ROOT_ARGS_STACK`; `0..src.len()` copied from `src` and
        // `src.len()..need` zeroed so the whole slice `0..need` is initialized.
        unsafe {
            if !src.is_empty() {
                std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
            }
            if need > src.len() {
                std::ptr::write_bytes(ptr.add(src.len()), 0, need - src.len());
            }
            f(std::slice::from_raw_parts_mut(ptr, need))
        }
    } else {
        let mut v = src.to_vec();
        if v.len() < need {
            v.resize(need, 0);
        }
        f(&mut v)
    }
}

impl StaticSamplers {
    /// `root` with the cached table GPU address at `offset`; stack when `<= 256` bytes.
    fn with_args<R>(t: Option<&Self>, root: &[u8], f: impl FnOnce(&[u8]) -> R) -> R {
        match t {
            None => f(root),
            Some(t) => with_patched_root_args(root, t.0.offset, t.0.gpu_address, f),
        }
    }

    fn table(t: Option<&Self>) -> Option<&ProtocolObject<dyn MTLResource>> {
        t.map(|t| ProtocolObject::from_ref(&*t.0.table))
    }

    #[cfg(test)]
    fn shares_storage_with(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod static_samplers_with_args_tests {
    use super::{
        with_patched_root_args, with_root_mut_scratch, StaticSamplers, ROOT_ARGS_STACK,
    };

    fn ref_patched(root: &[u8], offset: usize, addr: u64) -> Vec<u8> {
        let mut v = root.to_vec();
        if v.len() < offset + 8 {
            v.resize(offset + 8, 0);
        }
        v[offset..offset + 8].copy_from_slice(&addr.to_le_bytes());
        v
    }

    #[test]
    fn with_args_stack_and_vec_paths_write_cached_gpu_address_le() {
        let addr = 0x1122_3344_5566_7788u64;
        let le = addr.to_le_bytes();

        with_patched_root_args(&[1, 2], 4, addr, |patched| {
            assert_eq!(
                patched,
                &[1, 2, 0, 0, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]
            );
        });
        StaticSamplers::with_args(None, &[9, 8, 7], |root| {
            assert_eq!(root, &[9, 8, 7], "None leaves root untouched");
        });

        let mut big = vec![0xABu8; ROOT_ARGS_STACK + 1];
        big[0] = 1;
        with_patched_root_args(&big, 0, addr, |patched| {
            assert_eq!(patched.len(), ROOT_ARGS_STACK + 1);
            assert_eq!(&patched[..8], &le);
            assert_eq!(patched[8], 0xAB);
        });

        let full = [0xCDu8; ROOT_ARGS_STACK];
        with_patched_root_args(&full, ROOT_ARGS_STACK - 8, addr, |patched| {
            assert_eq!(patched.len(), ROOT_ARGS_STACK);
            assert_eq!(&patched[ROOT_ARGS_STACK - 8..], &le);
            assert_eq!(patched[0], 0xCD);
        });
    }

    #[test]
    fn with_args_maybe_uninit_matches_reference_for_empty_sub256_exact256_and_overflow() {
        let addr = 0xDEAD_BEEF_CAFE_BABEu64;
        // 1. root.len() == 0 (offset == 0 and offset > 0)
        for offset in [0usize, 8, 32, ROOT_ARGS_STACK - 8, ROOT_ARGS_STACK] {
            let expected = ref_patched(&[], offset, addr);
            with_patched_root_args(&[], offset, addr, |got| {
                assert_eq!(got, expected.as_slice(), "empty root offset={offset}");
            });
        }
        // 2. root.len() < 256 (both inside root and extending past root)
        let small: Vec<u8> = (0u8..48).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
        for offset in [0usize, 16, 40, 44, 64, ROOT_ARGS_STACK - 8] {
            let expected = ref_patched(&small, offset, addr);
            with_patched_root_args(&small, offset, addr, |got| {
                assert_eq!(got, expected.as_slice(), "small root offset={offset}");
            });
        }
        // 3. root.len() == 256
        let exact: Vec<u8> = (0..ROOT_ARGS_STACK).map(|i| (i as u8) ^ 0x5A).collect();
        for offset in [0usize, 128, ROOT_ARGS_STACK - 8, ROOT_ARGS_STACK] {
            let expected = ref_patched(&exact, offset, addr);
            with_patched_root_args(&exact, offset, addr, |got| {
                assert_eq!(got, expected.as_slice(), "exact 256 root offset={offset}");
            });
        }
        // 4. root.len() > 256
        let over: Vec<u8> = (0..(ROOT_ARGS_STACK + 37)).map(|i| (i as u8).wrapping_mul(13)).collect();
        for offset in [0usize, 100, ROOT_ARGS_STACK, ROOT_ARGS_STACK + 40] {
            let expected = ref_patched(&over, offset, addr);
            with_patched_root_args(&over, offset, addr, |got| {
                assert_eq!(got, expected.as_slice(), "overflow root offset={offset}");
            });
        }
        // 5. with_root_mut_scratch parity across empty, sub-256, and overflow
        with_root_mut_scratch(&[], 16, |buf| {
            assert_eq!(buf, &[0u8; 16]);
        });
        with_root_mut_scratch(&small, 64, |buf| {
            assert_eq!(&buf[..48], small.as_slice());
            assert_eq!(&buf[48..64], &[0u8; 16]);
        });
        with_root_mut_scratch(&over, over.len() + 8, |buf| {
            assert_eq!(&buf[..over.len()], over.as_slice());
            assert_eq!(&buf[over.len()..], &[0u8; 8]);
        });
    }

    #[test]
    fn static_samplers_clone_shares_arc_storage_without_realloc() {
        use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLResourceOptions, MTLSamplerDescriptor};

        let Some(dev) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let table = dev
            .newBufferWithLength_options(48, MTLResourceOptions::StorageModeShared)
            .expect("table buf");
        let gpu_address = table.gpuAddress();
        let sd = MTLSamplerDescriptor::new();
        let s0 = dev.newSamplerStateWithDescriptor(&sd).expect("s0");
        let s1 = dev.newSamplerStateWithDescriptor(&sd).expect("s1");
        let original = StaticSamplers(std::sync::Arc::new(super::StaticSamplersInner {
            table,
            gpu_address,
            offset: 16,
            _samplers: vec![s0, s1].into_boxed_slice(),
        }));
        let cloned = original.clone();
        assert!(
            original.shares_storage_with(&cloned),
            "StaticSamplers::clone must share the underlying Arc (1 atomic inc, zero Vec/sampler retain)"
        );
        assert_eq!(
            StaticSamplers::table(Some(&original)).map(|r| r as *const _ as usize),
            StaticSamplers::table(Some(&cloned)).map(|r| r as *const _ as usize),
        );
        let mut a = Vec::new();
        let mut b = Vec::new();
        StaticSamplers::with_args(Some(&original), &[1, 2, 3, 4], |p| a.extend_from_slice(p));
        StaticSamplers::with_args(Some(&cloned), &[1, 2, 3, 4], |p| b.extend_from_slice(p));
        assert_eq!(a, b);
        assert_eq!(&a[16..24], &gpu_address.to_le_bytes());
    }
}

#[derive(Clone)]
pub(crate) struct MeshDispatch {
    threads: MTLSize,
    object_threads: MTLSize,
    object: bool,
    /// The further passes of a split mesh program (`MeshPipelineDesc::more`): a draw runs the
    /// pipeline's own state and then each of these, with the same arguments.
    more: Vec<RenderState>,
}

fn pixel_format(f: Format) -> MTLPixelFormat {
    match f {
        Format::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        Format::Rgba8UnormSrgb => MTLPixelFormat::RGBA8Unorm_sRGB,
        Format::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        Format::Bgra8UnormSrgb => MTLPixelFormat::BGRA8Unorm_sRGB,
        Format::Rgba16Float => MTLPixelFormat::RGBA16Float,
        Format::R32Float => MTLPixelFormat::R32Float,
        Format::D32Float => MTLPixelFormat::Depth32Float,
        Format::D32FloatS8 => MTLPixelFormat::Depth32Float_Stencil8,
        Format::Bc1 => MTLPixelFormat::BC1_RGBA,
        Format::Bc2 => MTLPixelFormat::BC2_RGBA,
        Format::Bc3 => MTLPixelFormat::BC3_RGBA,
        Format::Bc4 => MTLPixelFormat::BC4_RUnorm,
        Format::Bc5 => MTLPixelFormat::BC5_RGUnorm,
        // Metal's `RGBFloat` is the signed BC6H, `RGBUfloat` the unsigned one.
        Format::Bc6h => MTLPixelFormat::BC6H_RGBUfloat,
        Format::Bc6hSigned => MTLPixelFormat::BC6H_RGBFloat,
        Format::Bc7 => MTLPixelFormat::BC7_RGBAUnorm,
        Format::R8Unorm => MTLPixelFormat::R8Unorm,
        Format::A8Unorm => MTLPixelFormat::A8Unorm,
        Format::R16Unorm => MTLPixelFormat::R16Unorm,
        Format::Rgba32Float => MTLPixelFormat::RGBA32Float,
        Format::Rg32Float => MTLPixelFormat::RG32Float,
        Format::Rgb10a2Unorm => MTLPixelFormat::RGB10A2Unorm,
        Format::Rg11b10Float => MTLPixelFormat::RG11B10Float,
        Format::Rgba8Uint => MTLPixelFormat::RGBA8Uint,
        Format::Rg16Float => MTLPixelFormat::RG16Float,
        Format::Rg16Unorm => MTLPixelFormat::RG16Unorm,
        Format::R32Uint => MTLPixelFormat::R32Uint,
        Format::R8Uint => MTLPixelFormat::R8Uint,
        Format::Rgb9e5Float => MTLPixelFormat::RGB9E5Float,
        Format::Bc7Srgb => MTLPixelFormat::BC7_RGBAUnorm_sRGB,
        Format::Rgba32Uint => MTLPixelFormat::RGBA32Uint,
        Format::Rgba16Unorm => MTLPixelFormat::RGBA16Unorm,
        Format::Rgba16Snorm => MTLPixelFormat::RGBA16Snorm,
        Format::Rg32Uint => MTLPixelFormat::RG32Uint,
        Format::Rg16Uint => MTLPixelFormat::RG16Uint,
        Format::Rg8Unorm => MTLPixelFormat::RG8Unorm,
        Format::Rg8Uint => MTLPixelFormat::RG8Uint,
        Format::Rg8Snorm => MTLPixelFormat::RG8Snorm,
        Format::R16Float => MTLPixelFormat::R16Float,
        Format::R16Uint => MTLPixelFormat::R16Uint,
        Format::D16Unorm => MTLPixelFormat::Depth16Unorm,
        Format::Bc1Srgb => MTLPixelFormat::BC1_RGBA_sRGB,
        Format::Bc2Srgb => MTLPixelFormat::BC2_RGBA_sRGB,
        Format::Bc3Srgb => MTLPixelFormat::BC3_RGBA_sRGB,
        Format::Bgr5a1Unorm => MTLPixelFormat::BGR5A1Unorm,
        Format::Abgr4Unorm => MTLPixelFormat::ABGR4Unorm,
        Format::Rgba16Uint => MTLPixelFormat::RGBA16Uint,
        Format::Rgba8Snorm => MTLPixelFormat::RGBA8Snorm,
        Format::Rg16Snorm => MTLPixelFormat::RG16Snorm,
        Format::R16Snorm => MTLPixelFormat::R16Snorm,
        Format::R8Snorm => MTLPixelFormat::R8Snorm,
        Format::Rgb10a2Uint => MTLPixelFormat::RGB10A2Uint,
        Format::X32Stencil8 => MTLPixelFormat::X32_Stencil8,
        Format::Rgba32Sint => MTLPixelFormat::RGBA32Sint,
        Format::Rgba16Sint => MTLPixelFormat::RGBA16Sint,
        Format::Rg32Sint => MTLPixelFormat::RG32Sint,
        Format::Rgba8Sint => MTLPixelFormat::RGBA8Sint,
        Format::Rg16Sint => MTLPixelFormat::RG16Sint,
        Format::R32Sint => MTLPixelFormat::R32Sint,
        Format::Rg8Sint => MTLPixelFormat::RG8Sint,
        Format::R16Sint => MTLPixelFormat::R16Sint,
        Format::R8Sint => MTLPixelFormat::R8Sint,
        Format::Bc4Snorm => MTLPixelFormat::BC4_RSnorm,
        Format::Bc5Snorm => MTLPixelFormat::BC5_RGSnorm,
    }
}

/// Whether a texture of `from` may be viewed as `to`: uncompressed formats of one texel size, or
/// a block format and its sRGB or signed twin. Never wider than what Metal casts (it asserts on
/// the rest); a depth view of a colour texture is not one of them.
fn castable(from: Format, to: Format) -> bool {
    use Format::*;
    let twin = |f| match f {
        Bc1Srgb => Bc1,
        Bc2Srgb => Bc2,
        Bc3Srgb => Bc3,
        Bc7Srgb => Bc7,
        Bc6hSigned => Bc6h,
        f => f,
    };
    if matches!(to, D32Float | D32FloatS8 | D16Unorm) {
        return false;
    }
    if from != to && (from == A8Unorm || to == A8Unorm) {
        return false;
    }
    if from.block().0 == 1 { from.block() == to.block() } else { twin(from) == twin(to) }
}

fn tex_type(d: TexDim) -> MTLTextureType {
    match d {
        TexDim::D2 => MTLTextureType::Type2D,
        TexDim::D2Array => MTLTextureType::Type2DArray,
        TexDim::D3 => MTLTextureType::Type3D,
    }
}

fn mtl_texture_slices(t: &ProtocolObject<dyn MTLTexture>) -> usize {
    match t.textureType() {
        MTLTextureType::Type1DArray
        | MTLTextureType::Type2DArray
        | MTLTextureType::Type2DMultisampleArray => t.arrayLength(),
        MTLTextureType::TypeCube => 6,
        MTLTextureType::TypeCubeArray => t.arrayLength() * 6,
        _ => 1,
    }
}

fn compare(c: Compare) -> MTLCompareFunction {
    match c {
        Compare::Never => MTLCompareFunction::Never,
        Compare::Less => MTLCompareFunction::Less,
        Compare::Equal => MTLCompareFunction::Equal,
        Compare::LessEqual => MTLCompareFunction::LessEqual,
        Compare::Greater => MTLCompareFunction::Greater,
        Compare::NotEqual => MTLCompareFunction::NotEqual,
        Compare::GreaterEqual => MTLCompareFunction::GreaterEqual,
        Compare::Always => MTLCompareFunction::Always,
    }
}

fn blend_factor(f: BlendFactor) -> MTLBlendFactor {
    match f {
        BlendFactor::Zero => MTLBlendFactor::Zero,
        BlendFactor::One => MTLBlendFactor::One,
        BlendFactor::SrcColor => MTLBlendFactor::SourceColor,
        BlendFactor::InvSrcColor => MTLBlendFactor::OneMinusSourceColor,
        BlendFactor::SrcAlpha => MTLBlendFactor::SourceAlpha,
        BlendFactor::InvSrcAlpha => MTLBlendFactor::OneMinusSourceAlpha,
        BlendFactor::DestAlpha => MTLBlendFactor::DestinationAlpha,
        BlendFactor::InvDestAlpha => MTLBlendFactor::OneMinusDestinationAlpha,
        BlendFactor::DestColor => MTLBlendFactor::DestinationColor,
        BlendFactor::InvDestColor => MTLBlendFactor::OneMinusDestinationColor,
        BlendFactor::SrcAlphaSat => MTLBlendFactor::SourceAlphaSaturated,
        BlendFactor::Constant => MTLBlendFactor::BlendColor,
        BlendFactor::InvConstant => MTLBlendFactor::OneMinusBlendColor,
        BlendFactor::Src1Color => MTLBlendFactor::Source1Color,
        BlendFactor::InvSrc1Color => MTLBlendFactor::OneMinusSource1Color,
        BlendFactor::Src1Alpha => MTLBlendFactor::Source1Alpha,
        BlendFactor::InvSrc1Alpha => MTLBlendFactor::OneMinusSource1Alpha,
        BlendFactor::AlphaFactor => MTLBlendFactor::BlendAlpha,
        BlendFactor::InvAlphaFactor => MTLBlendFactor::OneMinusBlendAlpha,
    }
}

fn blend_op(o: BlendOp) -> MTLBlendOperation {
    match o {
        BlendOp::Add => MTLBlendOperation::Add,
        BlendOp::Subtract => MTLBlendOperation::Subtract,
        BlendOp::ReverseSubtract => MTLBlendOperation::ReverseSubtract,
        BlendOp::Min => MTLBlendOperation::Min,
        BlendOp::Max => MTLBlendOperation::Max,
    }
}

fn stencil_op(o: StencilOp) -> MTLStencilOperation {
    match o {
        StencilOp::Keep => MTLStencilOperation::Keep,
        StencilOp::Zero => MTLStencilOperation::Zero,
        StencilOp::Replace => MTLStencilOperation::Replace,
        StencilOp::IncrementClamp => MTLStencilOperation::IncrementClamp,
        StencilOp::DecrementClamp => MTLStencilOperation::DecrementClamp,
        StencilOp::Invert => MTLStencilOperation::Invert,
        StencilOp::IncrementWrap => MTLStencilOperation::IncrementWrap,
        StencilOp::DecrementWrap => MTLStencilOperation::DecrementWrap,
    }
}

fn stencil_face(f: &StencilFace, s: &StencilState) -> Retained<MTLStencilDescriptor> {
    let d = MTLStencilDescriptor::new();
    d.setStencilFailureOperation(stencil_op(f.fail));
    d.setDepthFailureOperation(stencil_op(f.depth_fail));
    d.setDepthStencilPassOperation(stencil_op(f.pass));
    d.setStencilCompareFunction(compare(f.compare));
    let (read, write) = if std::ptr::eq(f, &s.back) { s.back_masks } else { (s.read_mask, s.write_mask) };
    d.setReadMask(u32::from(read));
    d.setWriteMask(u32::from(write));
    d
}

pub(crate) type DepthState = Retained<ProtocolObject<dyn MTLDepthStencilState>>;

#[cfg(test)]
std::thread_local! {
    /// Tests: Metal makes no depth-stencil state on this thread (`new_depth_state`).
    static REFUSE_DEPTH_STATE: Cell<bool> = const { Cell::new(false) };
}

/// A depth-stencil state of `desc`, or `None` when Metal makes none (it may return nil; when
/// is not documented).
pub(crate) fn new_depth_state(dev: &ProtocolObject<dyn MTLDevice>, desc: &MTLDepthStencilDescriptor) -> Option<DepthState> {
    #[cfg(test)]
    if REFUSE_DEPTH_STATE.with(Cell::get) {
        return None;
    }
    dev.newDepthStencilStateWithDescriptor(desc)
}

fn address(a: Address) -> MTLSamplerAddressMode {
    match a {
        Address::Wrap => MTLSamplerAddressMode::Repeat,
        Address::Mirror => MTLSamplerAddressMode::MirrorRepeat,
        Address::Clamp => MTLSamplerAddressMode::ClampToEdge,
        Address::Border => MTLSamplerAddressMode::ClampToBorderColor,
        Address::MirrorOnce => MTLSamplerAddressMode::MirrorClampToEdge,
    }
}

fn filter(f: Filter) -> MTLSamplerMinMagFilter {
    match f {
        Filter::Nearest => MTLSamplerMinMagFilter::Nearest,
        Filter::Linear => MTLSamplerMinMagFilter::Linear,
    }
}

/// `BAREMETAL_MIN_ANISOTROPY`: optional minimum anisotropic filtering level (`2..=16`, default off)
/// applied only to non-comparison, non-reduction samplers that already requested anisotropic filtering
/// (`max_anisotropy > 1` / `D3D12_FILTER_ANISOTROPIC`), leaving `max_anisotropy == 1` trilinear
/// shadow/probe/atlas/LUT samplers untouched.
fn parse_min_anisotropy(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("") | Some("0") | Some("1") => 0,
        Some(other) => other
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 2)
            .map(|n| n.min(16))
            .unwrap_or(0),
    }
}

fn min_anisotropy() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        parse_min_anisotropy(std::env::var("BAREMETAL_MIN_ANISOTROPY").ok().as_deref())
    })
}

#[inline]
fn dynamic_af_eligible(d: &SamplerDesc) -> bool {
    d.compare.is_none()
        && d.reduction == SamplerReduction::WeightedAverage
        && d.max_anisotropy > 1
        && d.min == Filter::Linear
        && d.mag == Filter::Linear
        && d.mip == Filter::Linear
}

#[inline]
fn static_af_eligible(filter: u32) -> bool {
    let aniso = filter & 0x40 != 0;
    let no_cmp_or_red = (filter & 0x180) == 0;
    no_cmp_or_red && aniso
}

#[inline]
fn effective_anisotropy(requested: usize, eligible: bool, min_aniso: usize) -> usize {
    let base = requested.clamp(1, 16);
    if eligible && base > 1 && min_aniso >= 2 {
        base.max(min_aniso.min(16))
    } else {
        base
    }
}

fn dynamic_sampler_descriptor(d: &SamplerDesc) -> Retained<MTLSamplerDescriptor> {
    let sd = MTLSamplerDescriptor::new();
    sd.setMinFilter(filter(d.min));
    sd.setMagFilter(filter(d.mag));
    sd.setMipFilter(match d.mip {
        Filter::Nearest => MTLSamplerMipFilter::Nearest,
        Filter::Linear => MTLSamplerMipFilter::Linear,
    });
    sd.setSAddressMode(address(d.address[0]));
    sd.setTAddressMode(address(d.address[1]));
    sd.setRAddressMode(address(d.address[2]));
    sd.setBorderColor(match d.border_color {
        BorderColor::TransparentBlack => MTLSamplerBorderColor::TransparentBlack,
        BorderColor::OpaqueBlack => MTLSamplerBorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite => MTLSamplerBorderColor::OpaqueWhite,
    });
    sd.setMaxAnisotropy(effective_anisotropy(
        d.max_anisotropy,
        dynamic_af_eligible(d),
        min_anisotropy(),
    ));
    if let Some(c) = d.compare {
        sd.setCompareFunction(compare(c));
    }
    let lo = if d.lod_min.is_nan() { 0.0 } else { d.lod_min.max(0.0) };
    sd.setLodMinClamp(lo);
    sd.setLodMaxClamp(if d.lod_max.is_nan() { f32::MAX } else { d.lod_max.max(lo) });
    // Heap entries store resource IDs, which exist only for argument-buffer samplers.
    sd.setSupportArgumentBuffers(true);
    sd
}

fn set_sampler_reduction(sd: &MTLSamplerDescriptor, d: &SamplerDesc) {
    use objc2_foundation::NSObjectProtocol;
    let mode = match d.reduction {
        SamplerReduction::WeightedAverage => return,
        SamplerReduction::Minimum => MTLSamplerReductionMode::Minimum,
        SamplerReduction::Maximum => MTLSamplerReductionMode::Maximum,
    };
    // Metal ignores reduction unless all three filters are linear. Keep the title's
    // filter choices for mixed modes, which need a separate shader implementation.
    if d.min == Filter::Linear && d.mag == Filter::Linear && d.mip == Filter::Linear
        && sd.respondsToSelector(objc2::sel!(setReductionMode:))
    {
        sd.setReductionMode(mode);
    }
}

/// A sampler for a static sampler's `D3D12_STATIC_SAMPLER_DESC` words up to `MaxLOD` (filter,
/// address U, V, W, LOD bias, anisotropy, comparison, border, minimum and maximum LOD). The LOD
/// bias is the table entry's. Minimum and maximum filtering (filter bits 0x100) have no
/// equivalent here and filter normally.
fn static_sampler(
    dev: &ProtocolObject<dyn MTLDevice>,
    w: &[u32; 10],
) -> Result<Retained<ProtocolObject<dyn MTLSamplerState>>, String> {
    let [
        filter,
        u,
        v,
        ww,
        _,
        anisotropy,
        comparison,
        border,
        min_lod,
        max_lod,
    ] = *w;
    let aniso = filter & 0x40 != 0;
    let linear = |bit: u32| {
        if aniso || filter & bit != 0 {
            MTLSamplerMinMagFilter::Linear
        } else {
            MTLSamplerMinMagFilter::Nearest
        }
    };
    let mode = |m: u32| match m {
        1 => MTLSamplerAddressMode::Repeat,
        2 => MTLSamplerAddressMode::MirrorRepeat,
        4 => MTLSamplerAddressMode::ClampToBorderColor,
        5 => MTLSamplerAddressMode::MirrorClampToEdge,
        _ => MTLSamplerAddressMode::ClampToEdge,
    };
    let sd = MTLSamplerDescriptor::new();
    sd.setMinFilter(linear(0x10));
    sd.setMagFilter(linear(0x4));
    sd.setMipFilter(if aniso || filter & 1 != 0 {
        MTLSamplerMipFilter::Linear
    } else {
        MTLSamplerMipFilter::Nearest
    });
    sd.setSAddressMode(mode(u));
    sd.setTAddressMode(mode(v));
    sd.setRAddressMode(mode(ww));
    let req_aniso = if aniso { anisotropy as usize } else { 1 };
    sd.setMaxAnisotropy(effective_anisotropy(
        req_aniso,
        static_af_eligible(filter),
        min_anisotropy(),
    ));
    if filter & 0x80 != 0 {
        // `D3D12_COMPARISON_FUNC`, 1 (never) to 8 (always).
        let c = [
            Compare::Never,
            Compare::Less,
            Compare::Equal,
            Compare::LessEqual,
            Compare::Greater,
            Compare::NotEqual,
            Compare::GreaterEqual,
            Compare::Always,
        ];
        sd.setCompareFunction(compare(c[(comparison.clamp(1, 8) - 1) as usize]));
    }
    sd.setBorderColor(match border {
        1 => MTLSamplerBorderColor::OpaqueBlack,
        2 => MTLSamplerBorderColor::OpaqueWhite,
        _ => MTLSamplerBorderColor::TransparentBlack,
    });
    let (lo, hi) = (f32::from_bits(min_lod), f32::from_bits(max_lod));
    let lo = if lo.is_nan() { 0.0 } else { lo.max(0.0) };
    sd.setLodMinClamp(lo);
    sd.setLodMaxClamp(if hi.is_nan() { f32::MAX } else { hi.max(lo) });
    // The table holds the sampler's resource ID, which exists only for argument-buffer samplers.
    sd.setSupportArgumentBuffers(true);
    dev.newSamplerStateWithDescriptor(&sd)
        .ok_or_else(|| "newSamplerState failed for a static sampler".into())
}

fn vertex_format(f: VertexFormat) -> MTLVertexFormat {
    match f {
        VertexFormat::Float => MTLVertexFormat::Float,
        VertexFormat::Float2 => MTLVertexFormat::Float2,
        VertexFormat::Float3 => MTLVertexFormat::Float3,
        VertexFormat::Float4 => MTLVertexFormat::Float4,
        VertexFormat::Uint => MTLVertexFormat::UInt,
        VertexFormat::Uint2 => MTLVertexFormat::UInt2,
        VertexFormat::Uint3 => MTLVertexFormat::UInt3,
        VertexFormat::Uint4 => MTLVertexFormat::UInt4,
        VertexFormat::Sint => MTLVertexFormat::Int,
        VertexFormat::Sint2 => MTLVertexFormat::Int2,
        VertexFormat::Sint3 => MTLVertexFormat::Int3,
        VertexFormat::Sint4 => MTLVertexFormat::Int4,
        VertexFormat::Half => MTLVertexFormat::Half,
        VertexFormat::Half2 => MTLVertexFormat::Half2,
        VertexFormat::Half4 => MTLVertexFormat::Half4,
        VertexFormat::Unorm16 => MTLVertexFormat::UShortNormalized,
        VertexFormat::Unorm16x2 => MTLVertexFormat::UShort2Normalized,
        VertexFormat::Unorm16x4 => MTLVertexFormat::UShort4Normalized,
        VertexFormat::Snorm16 => MTLVertexFormat::ShortNormalized,
        VertexFormat::Snorm16x2 => MTLVertexFormat::Short2Normalized,
        VertexFormat::Snorm16x4 => MTLVertexFormat::Short4Normalized,
        VertexFormat::Uint16 => MTLVertexFormat::UShort,
        VertexFormat::Uint16x2 => MTLVertexFormat::UShort2,
        VertexFormat::Uint16x4 => MTLVertexFormat::UShort4,
        VertexFormat::Sint16 => MTLVertexFormat::Short,
        VertexFormat::Sint16x2 => MTLVertexFormat::Short2,
        VertexFormat::Sint16x4 => MTLVertexFormat::Short4,
        VertexFormat::Unorm8 => MTLVertexFormat::UCharNormalized,
        VertexFormat::Unorm8x2 => MTLVertexFormat::UChar2Normalized,
        VertexFormat::Unorm8x4 => MTLVertexFormat::UChar4Normalized,
        VertexFormat::Snorm8 => MTLVertexFormat::CharNormalized,
        VertexFormat::Snorm8x2 => MTLVertexFormat::Char2Normalized,
        VertexFormat::Snorm8x4 => MTLVertexFormat::Char4Normalized,
        VertexFormat::Uint8 => MTLVertexFormat::UChar,
        VertexFormat::Uint8x2 => MTLVertexFormat::UChar2,
        VertexFormat::Uint8x4 => MTLVertexFormat::UChar4,
        VertexFormat::Sint8 => MTLVertexFormat::Char,
        VertexFormat::Sint8x2 => MTLVertexFormat::Char2,
        VertexFormat::Sint8x4 => MTLVertexFormat::Char4,
        VertexFormat::Unorm1010102 => MTLVertexFormat::UInt1010102Normalized,
        VertexFormat::Snorm1010102 => MTLVertexFormat::Int1010102Normalized,
        VertexFormat::FloatRG11B10 => MTLVertexFormat::FloatRG11B10,
    }
}

/// `MTLResourceID` is a `#[repr(transparent)]` u64 whose field is crate-private in `objc2-metal`.
fn resource_id(id: MTLResourceID) -> u64 {
    // SAFETY: MTLResourceID is one u64 (`Encode`d as such).
    unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
}

fn origin(a: [usize; 3]) -> MTLOrigin {
    MTLOrigin {
        x: a[0],
        y: a[1],
        z: a[2],
    }
}

pub(crate) fn size(a: [usize; 3]) -> MTLSize {
    MTLSize {
        width: a[0],
        height: a[1],
        depth: a[2],
    }
}

/// Texture upload rounds the texture helpers run while the submit thread goes on
/// (`BAREMETAL_UPLOADS_ASYNC`): a command buffer waits, before its commit, for the rounds started
/// before its submission was handed over. Rounds end in the order they start.
pub mod upload_rounds {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex};

    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    static LOCK: Mutex<()> = Mutex::new(());
    static ENDED: Condvar = Condvar::new();

    /// A new round's number.
    pub fn start() -> u64 {
        STARTED.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The last round started.
    pub fn started() -> u64 {
        STARTED.load(Ordering::Acquire)
    }

    /// Round `round` (and every one before it) has ended.
    pub fn done(round: u64) {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        DONE.fetch_max(round, Ordering::AcqRel);
        ENDED.notify_all();
    }

    /// Waits until round `round` has ended (at once for 0).
    pub fn wait(round: u64) {
        if DONE.load(Ordering::Acquire) >= round {
            return;
        }
        let _t = crate::frame_time::Timer::new(crate::frame_time::Metric::UploadRoundWait);
        let mut g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        while DONE.load(Ordering::Acquire) < round {
            g = ENDED.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    #[test]
    fn a_wait_ends_with_its_round_not_a_later_one() {
        let (a, b) = (start(), start());
        assert_eq!(b, a + 1);
        let waiter = std::thread::spawn(move || wait(a));
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!waiter.is_finished(), "round {a} has not ended");
        done(a);
        waiter.join().unwrap();
        done(b);
        wait(b);
    }
}

/// The texture a read-only typed view at `offset` of a buffer of `buf_len` bytes shares with
/// the views near it (`BAREMETAL_TEXBUF_WINDOW=1`): `(start, skip, width)`, where `start` is the
/// view's window of 256 elements (a multiple of `align`), `skip` its first element in the
/// texture (at most 255, what the entry's metadata holds) and `width` a power of two of at least
/// a window that holds the whole view. `None` when no such texture fits (the view starts inside
/// an element, or the buffer ends first): the exact texture then. Ring-allocated views start
/// somewhere new every frame, so an exact texture each is ~2,300 new Metal objects a frame.
/// Guess (#23; docs/switches/BAREMETAL_TEXBUF_WINDOW.md): a typed load past the view's end but inside
/// the shared texture, and a `getDimensions` the translator kept, see the wider texture.
fn texbuf_window(offset: usize, elems: usize, elem_bytes: usize, align: usize, buf_len: usize) -> Option<(usize, usize, usize)> {
    let window = 256 * elem_bytes / align * align;
    if window == 0 {
        return None;
    }
    let start = offset / window * window;
    let skip_bytes = offset - start;
    if !skip_bytes.is_multiple_of(elem_bytes) {
        return None;
    }
    let skip = skip_bytes / elem_bytes;
    let need = skip + elems;
    let width = need
        .checked_next_power_of_two()
        .unwrap_or(1 << 26)
        .max(window / elem_bytes)
        .min(buf_len.saturating_sub(start) / elem_bytes)
        .min(1 << 26);
    (skip <= 255 && width >= need).then_some((start, skip, width))
}

/// Typed buffer views that start inside their texture buffer's alignment, by format, byte past
/// the aligned start and whether the entry took them (an element offset) or fell back to a raw
/// entry (offset not a multiple of the element, or more than 255 elements in). Logged at the
/// 1st, 2nd, 4th, ... and then every 4096th view of each, with the running count.
fn note_unaligned_typed_view(format: Format, offset: usize, align: usize, size: u32, fits: bool) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
    let past = offset % align;
    let bucket = ((format as usize).wrapping_mul(131) ^ past.wrapping_mul(17) ^ usize::from(fits)) & 255;
    let count = COUNTS[bucket].fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() || count.is_multiple_of(4096) {
        let offset = format!("{offset:#x}");
        if fits {
            tracing::info!(
                offset, align, past, ?format, size, count,
                "typed buffer view offset is not aligned for MTLTextureTypeTextureBuffer; aligned texture buffer and an element offset in the entry"
            );
        } else {
            tracing::warn!(
                offset, align, past, ?format, size, count,
                "typed buffer view offset is not aligned for MTLTextureTypeTextureBuffer; falling back to raw buffer entry (typed loads read 0, stores are lost)"
            );
        }
    }
    count
}

impl Metal {
    pub fn write_descriptor(&self, heap: &Heap, index: usize, entry: &Descriptor) {
        self.heap_entry_ref(heap, index, entry.words, entry.keep.as_ref(), entry.kind, entry.can_write);
    }

    /// Coherent resource slot buffer when pool residency sets and dense ownership are active.
    pub fn direct_pool_slots_ptr(&self, heap: &Heap) -> Option<(*mut [u64; 3], usize)> {
        (self.residency_sets && heap.kind == HeapKind::Resource && heap.set.is_some() && heap.dense.is_some())
            .then(|| (heap.contents_ptr(), heap.count))
    }

    pub fn clear_guest_active(&self, heap: &Heap, index: usize) {
        if heap.guest.has_active() { heap.guest.clear_active(index); }
    }

    /// Release dense/ref allocation ownership for entries that the GPU guest pass is about
    /// to overwrite, without zeroing argument words or touching `heap.guest.active`.
    pub fn release_entries(&self, heap: &Heap, indices: &[usize]) {
        if indices.is_empty() {
            return;
        }
        let Some(dense) = &heap.dense else {
            for &index in indices {
                self.clear_entry(heap, index);
            }
            return;
        };
        let mut dense = dense.borrow_mut();
        let mut agg = crate::dense::Change::default();
        let mut any_ro = false;
        for &index in indices {
            if dense.get(index).is_none() {
                continue;
            }
            any_ro |= dense.is_read_only(index);
            let change = dense.set_entry(index, None, || unreachable!("nothing is named"), None, false);
            agg.added |= change.added;
            agg.retired |= change.retired;
            agg.needs_add |= change.needs_add;
            agg.was_committed |= change.was_committed;
            agg.retired_dead |= change.retired_dead;
        }
        let metrics = heap.capture_dense_metrics(&dense);
        drop(dense);
        if !agg.added && !agg.retired && !any_ro && metrics.retired_views == 0 {
            return;
        }
        heap.finish_dense_change(self, agg, any_ro, metrics);
    }

    #[allow(clippy::too_many_arguments)]
    fn heap_entry(
        &self,
        heap: &Heap,
        index: usize,
        words: [u64; 3],
        keep: Option<Rc<HeapRef>>,
        kind: Metric,
        can_write: bool,
    ) {
        self.heap_entry_ref(heap, index, words, keep.as_ref(), kind, can_write);
    }

    #[allow(clippy::too_many_arguments)]
    fn heap_entry_ref(
        &self,
        heap: &Heap,
        index: usize,
        words: [u64; 3],
        keep: Option<&Rc<HeapRef>>,
        kind: Metric,
        can_write: bool,
    ) {
        assert!(index < heap.count, "descriptor index {index} out of {}", heap.count);
        if heap.guest.has_active() {
            heap.guest.clear_active(index);
        }
        // SAFETY: index is inside the coherent shared heap. The title must not change an entry
        // while the GPU reads it (D3D12 has the same rule).
        let slot_ptr = unsafe { heap.contents_ptr().add(index) };
        let allocation = |r: &Rc<HeapRef>| (&*r.0 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
        let new_id = keep.map(allocation);
        if let Some(dense) = &heap.dense {
            let mut dense = dense.borrow_mut();
            let read_only = keep.is_some() && !can_write;
            let new_view = keep.and_then(|r| r.1.as_ref());
            let new_view_key = new_view.map(crate::dense::ViewKey::view_key);
            let Some((change, ro_changed, view_changed)) = dense.write_entry_fused(
                index,
                new_id,
                new_view_key,
                // SAFETY: all three words belong to the checked slot inside coherent shared memory.
                || unsafe { slot_ptr.read() } == words,
                || {
                    // SAFETY: same live slot, with descriptor-write exclusion as above.
                    unsafe { slot_ptr.write(words); }
                    self.count(|c| c.entry_writes += 1);
                    if heap.trace_mirrors { frame_time::count(kind, 1); }
                },
                || {
                    let r = keep.expect("key present");
                    let is_texture = objc2_foundation::NSObjectProtocol::respondsToSelector(
                        &*r.0,
                        objc2::sel!(textureType),
                    );
                    DenseAlloc::new(r.0.clone(), r.2.clone(), is_texture)
                },
                || new_view.expect("view key present").clone(),
                read_only,
            ) else {
                if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
                return;
            };
            if !view_changed
                && !change.added
                && !change.retired
                && !change.needs_add
                && !change.was_committed
                && !change.retired_dead
            {
                heap.typed_views.set(dense.typed());
                drop(dense);
                if ro_changed { heap.slices_dirty.set(true); }
                return;
            }
            let metrics = heap.capture_dense_metrics(&dense);
            drop(dense);
            heap.finish_dense_change(self, change, ro_changed, metrics);
            return;
        }
        let mut refs = heap.refs.borrow_mut();
        let old = refs.get(&index);
        let old_id = old.map(allocation);
        let same_allocation = old_id == new_id;
        let same_view = match (old.and_then(|r| r.1.as_ref()), keep.and_then(|r| r.1.as_ref())) {
            (None, None) => true,
            (Some(a), Some(b)) => std::ptr::eq(&**a, &**b),
            _ => false,
        };
        // SAFETY: all three words belong to the checked slot inside coherent shared memory.
        if same_allocation && same_view && unsafe { slot_ptr.read() } == words {
            if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
            return;
        }
        // SAFETY: same live slot, with descriptor-write exclusion as above.
        unsafe { slot_ptr.write(words); }
        self.count(|c| c.entry_writes += 1);
        if heap.trace_mirrors { frame_time::count(kind, 1); }
        if same_allocation && same_view {
            drop(refs);
            heap.note_entry(index, new_id.is_some() && !can_write, false);
            return;
        }
        // Changing an offset, byte size, or texture-buffer view of the same allocation cannot
        // change residency. In particular raw -> typed -> raw never touches alloc_counts.
        let (added, retired) = if same_allocation { (false, None) } else {
            crate::residency::replace(&mut heap.alloc_counts.borrow_mut(), old_id,
                keep.map(|r| (new_id.expect("allocation"), &r.0)))
        };
        if let Some((id, _)) = &retired { heap.raw_buffers.borrow_mut().remove(id); }
        let added_typed = keep.is_some_and(|r| r.1.is_some());
        let old = match keep {
            Some(r) => refs.insert(index, Rc::clone(r)),
            None => refs.remove(&index),
        };
        drop(refs);
        heap.note_entry(index, new_id.is_some() && !can_write, added || retired.is_some());
        let removed_typed = old.as_ref().is_some_and(|r| r.1.is_some());
        if added_typed != removed_typed {
            let n = heap.typed_views.get();
            heap.typed_views.set(if added_typed { n + 1 } else { n - 1 });
        }
        if heap.set.is_some() {
            let retired_view = (!same_view || retired.is_some())
                .then(|| old.as_ref().and_then(|r| r.1.clone()))
                .flatten();
            if added || retired.is_some() {
                heap.dirty.set(true);
            }
            if retired_view.is_some() {
                heap.views_dirty.set(true);
            }
            if retired.is_some() || retired_view.is_some() {
                let mut retired_allocs = heap.retired.borrow_mut();
                if let Some((id, allocation)) = retired {
                    retired_allocs.insert(id, allocation);
                }
                let mut views = heap.retired_views.borrow_mut();
                if let Some(view) = retired_view {
                    views.push(view);
                }
                let allocs_full = retired_allocs.len() > RETIRED_OBJECTS;
                let views_full = views.len() > RETIRED_OBJECTS;
                drop(views);
                drop(retired_allocs);
                if views_full {
                    heap.flush_retired_views(self);
                }
                if allocs_full {
                    heap.commit_set(self);
                }
            }
        }
    }

    /// Descriptor heap; Resource heaps keep VRT1_RESERVED_SLOTS (4-deep × 9) extra slots at `count`.
    fn create_heap_as(&self, kind: HeapKind, count: usize, dense: bool) -> Result<Heap, String> {
        self.let_go_of_done();
        let slots = if kind == HeapKind::Resource {
            count
                .checked_add(crate::bvh_metal::VRT1_RESERVED_SLOTS)
                .ok_or("descriptor heap too large")?
        } else {
            count
        };
        let buf = self
            .dev
            .newBufferWithLength_options(
                slots * ENTRY,
                self.buffer_options(MTLResourceOptions::StorageModeShared),
            )
            .ok_or("descriptor heap allocation failed")?;
        let set = if self.residency_sets {
            let d = MTLResidencySetDescriptor::new();
            let s = self
                .dev
                .newResidencySetWithDescriptor_error(&d)
                .map_err(|e| e.localizedDescription().to_string())?;
            Some(track_residency_set(s))
        } else {
            None
        };
        let contents = buf.contents().cast::<[u64; 3]>();
        let gpu_address = buf.gpuAddress();
        let sticky = dense && set.is_some();
        let heap = Heap {
            dense: dense.then(|| RefCell::new(crate::dense::Dense::new(count, set.is_some()))),
            buf: Some(buf),
            contents,
            gpu_address,
            kind,
            count,
            guest: Default::default(),
            trace_mirrors: frame_time::enabled(),
            fast_buffers: std::env::var("BAREMETAL_BUFFER_FAST").as_deref() != Ok("0"),
            raw_buffers: RefCell::default(),
            refs: RefCell::default(),
            typed_views: Cell::new(0),
            alloc_counts: RefCell::default(),
            read_only: RefCell::default(),
            alloc_slices: RefCell::default(),
            slices_dirty: Cell::new(false),
            requested: set.is_some() && self.request_residency,
            set,
            in_set: RefCell::default(),
            dirty: Cell::new(false),
            views_dirty: Cell::new(false),
            retired: RefCell::default(),
            retired_views: RefCell::default(),
            sticky: Cell::new(sticky),
            sticky_retired: Cell::new(0),
            seen_evicted_gen: Cell::new(crate::metal::evicted_gen()),
            sticky_dead_deferred: Cell::new(false),
            last_evict_frame: Cell::new(0),
            sweep_countdown: Cell::new(STICKY_SWEEP_INTERVAL),
            sweep_threshold_bytes: Cell::new(0),
            set_commits: Cell::new(0),
            kept: Rc::downgrade(&self.kept_until_done),
        };
        heap.commit_set(self);
        if let Some(set) = &heap.set { self.request(set); }
        Ok(heap)
    }

    /// A command buffer of `queue`, with encoder execution status when tracing failures.
    fn new_command_buffer(&self, queue: &Queue) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        if self.trace_fails && self.encoder_status {
            let d = MTLCommandBufferDescriptor::new();
            d.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
            queue.0.commandBufferWithDescriptor(&d)
        } else {
            queue.0.commandBuffer()
        }
        .ok_or_else(|| "no command buffer".to_string())
    }

    /// The command buffer for the next piece of a split submission (`BAREMETAL_PASSES_PER_BUFFER`).
    /// A residency set keeps its allocations resident only for the command buffers it was given
    /// to, so every heap is attached again (`attached_heaps` is emptied): without that, pieces 2
    /// and later read heap entries with nothing keeping them resident, and the GPU faulted
    /// (`kIOGPUCommandBufferCallbackErrorPageFault`). The submission's waits are encoded again too,
    /// so no piece starts before what the submission waits for (values already reached cost
    /// nothing), and the piece waits for the one before it (`after`: the submission's piece event
    /// and the value that piece raises it to, by the GPU or, if the GPU fails it, by its recovery).
    fn next_piece(
        &self,
        queue: &Queue,
        waits: &[(&crate::metal::Fence, u64)],
        attached_heaps: &mut Vec<*const Heap>,
        after: Option<(&ProtocolObject<dyn MTLSharedEvent>, u64)>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        #[cfg(test)]
        if after.is_some_and(|(_, piece)| FAIL_AFTER_PIECE.with(|f| f.get()) == Some(piece)) {
            return Err("no command buffer (test)".to_string());
        }
        let cb = self.new_command_buffer(queue)?;
        attached_heaps.clear();
        for (f, v) in waits {
            if let Some((ev, raw)) = f.encode_wait(*v) {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), raw);
            }
        }
        if let Some((event, v)) = after {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(event), v);
        }
        Ok(cb)
    }

    /// With `BAREMETAL_METAL_REQUEST_RESIDENCY`, asks that a heap's set, as last committed, stay
    /// resident between the command buffers that use it. Without it the system may make the
    /// set's allocations non-resident whenever no command buffer in flight uses the set, and
    /// make them resident again for the next one: in a run on a 48 GB Mac the wired memory fell
    /// from about 22 GB to 6 GB and came back within 10 s in the world, then command buffers
    /// timed out (#79). Measured since (`BAREMETAL_TRACE_RESIDENCY`, docs/native-host.md): the
    /// wired memory falls only after the host has committed no command buffer for a few seconds,
    /// this request does not stop that, and making the set resident again cost 0.1 to 0.3 s: the
    /// fall follows a stall, it does not cause it.
    fn request(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        if self.request_residency {
            let Some(_changes) = RESIDENCY.changes() else { return };
            crate::metal::residency_timed("request", Some(set), || set.requestResidency());
            self.count(|c| c.requests += 1);
        }
    }

    /// A set covers all passes in the command buffer. Later uses can still commit new entries.
    fn use_heap_cb(
        &self,
        heap: &Heap,
        attached_heaps: &mut Vec<*const Heap>,
        attach: impl FnOnce(&ProtocolObject<dyn MTLResidencySet>),
    ) {
        let _heap_sets = Timer::new(Metric::HeapSets);
        if let Some(set) = &heap.set {
            let action = heap.sticky_action(self, set);
            if heap.dirty.get() || action != StickyAction::None {
                let published = match action {
                    StickyAction::SweepAll => heap.commit_set_eager(self),
                    StickyAction::EvictDead => heap.commit_set_evict_dead(self),
                    StickyAction::None => heap.commit_set(self),
                };
                if published {
                    self.request(set);
                    self.count(|c| {
                        c.heap_entries = c.heap_entries.max(heap.named_entries() as u64);
                        c.heap_allocations = c.heap_allocations.max(heap.named_allocations() as u64);
                        c.heap_set_bytes = c.heap_set_bytes.max(set.allocatedSize());
                    });
                } else {
                    self.count(|c| {
                        c.heap_entries = c.heap_entries.max(heap.named_entries() as u64);
                        c.heap_allocations = c.heap_allocations.max(heap.named_allocations() as u64);
                    });
                }
            } else if heap.views_dirty.get() {
                heap.flush_retired_views(self);
            }
            if !attached_heaps.contains(&std::ptr::from_ref(heap)) {
                attached_heaps.push(heap);
                attach(set);
            }
        }
    }

    /// Residency without sets: the heap buffer and the allocations the pass may reach, once per
    /// encoder (`cmds` says which entries each stage does; residency lasts the encoder). Naming
    /// every entry at every draw cost a `useResource` per entry per draw, and the title fills more
    /// entries as the world streams in, so frame time grew with play time.
    fn use_heaps_encoder<'a>(
        &self,
        cmds: impl Iterator<Item = (&'a Heaps<'a, Metal>, HeapAccess<'a>, u8)>,
        has_fragment: bool,
        mut use_batch: impl FnMut(&[RawRes], MTLResourceUsage, u8),
    ) {
        struct ResPlan<'a> {
            heap: &'a Heap,
            full_stages: u8,
            full_writes: bool,
            ranges: Vec<(usize, usize, bool, u8)>,
        }

        let mut samplers: Vec<(&'a Heap, u8)> = Vec::new();
        let mut resources: Vec<ResPlan<'a>> = Vec::new();
        for (heaps, access, first_bit) in cmds {
            if let Some(sh) = heaps.sampler
                && sh.set.is_none()
            {
                let st = if has_fragment {
                    first_bit | STAGE_BIT_FRAGMENT
                } else {
                    first_bit
                };
                match samplers
                    .iter_mut()
                    .find(|(h, _)| std::ptr::eq(*h, sh))
                {
                    Some((_, s)) => *s |= st,
                    None => samplers.push((sh, st)),
                }
            }
            if let Some(rh) = heaps.resource
                && rh.set.is_none()
            {
                let plan = match resources
                    .iter_mut()
                    .find(|p| std::ptr::eq(p.heap, rh))
                {
                    Some(p) => p,
                    None => {
                        resources.push(ResPlan {
                            heap: rh,
                            full_stages: 0,
                            full_writes: false,
                            ranges: Vec::new(),
                        });
                        resources.last_mut().unwrap()
                    }
                };
                if access.all_stages & STAGE_FIRST != 0 {
                    plan.full_stages |= first_bit;
                }
                if has_fragment && access.all_stages & STAGE_FRAGMENT != 0 {
                    plan.full_stages |= STAGE_BIT_FRAGMENT;
                }
                if access.all_stages != 0 {
                    plan.full_writes |= access.all_writes;
                }
                for r in access.ranges {
                    let start = r.start.min(rh.count);
                    let end = r.end.min(rh.count);
                    if start < end {
                        let st = if has_fragment && r.fragment {
                            STAGE_BIT_FRAGMENT
                        } else {
                            first_bit
                        };
                        plan.ranges.push((start, end, r.writes, st));
                    }
                }
            }
        }

        for (sh, st) in samplers {
            let buf_ptr = NonNull::from(ProtocolObject::from_ref(&**sh.buf()));
            use_batch(std::slice::from_ref(&buf_ptr), MTLResourceUsage::Read, st);
            self.count(|c| c.heap_resources += 1);
        }

        for mut plan in resources {
            if plan.full_stages == 0 && plan.ranges.is_empty() {
                continue;
            }
            let rh = plan.heap;
            let buf_stages = plan
                .ranges
                .iter()
                .fold(plan.full_stages, |acc, r| acc | r.3);
            // GPU entries borrow the reserved pair views' ownership, including in scoped passes.
            if let Some((start, end)) = rh.guest.pairs.get() {
                let writes = plan.full_writes || plan.ranges.iter().any(|r| r.2);
                plan.ranges.push((start, end, writes, buf_stages));
            }
            let buf_ptr = NonNull::from(ProtocolObject::from_ref(&**rh.buf()));
            let refs_len = rh.named_entries() as u64;
            let allocs_len = rh.named_allocations() as u64;

            if plan.full_stages != 0 {
                use_batch(
                    std::slice::from_ref(&buf_ptr),
                    MTLResourceUsage::Read,
                    buf_stages,
                );
                rh.with_slices(|ro, rw| {
                    if !ro.is_empty() {
                        use_batch(ro, MTLResourceUsage::Read, plan.full_stages);
                    }
                    if !rw.is_empty() {
                        let u = if plan.full_writes {
                            MTLResourceUsage::Read | MTLResourceUsage::Write
                        } else {
                            MTLResourceUsage::Read
                        };
                        use_batch(rw, u, plan.full_stages);
                    }
                });
                let overrides: Vec<_> = plan
                    .ranges
                    .into_iter()
                    .filter(|r| (r.3 & !plan.full_stages) != 0 || (r.2 && !plan.full_writes))
                    .collect();
                if !overrides.is_empty() {
                    emit_scoped_ranges(rh, overrides, None, &mut use_batch);
                }
                self.count(|c| {
                    c.heap_resources += 1 + allocs_len;
                    c.heap_entries = c.heap_entries.max(refs_len);
                    c.heap_allocations = c.heap_allocations.max(allocs_len);
                });
            } else {
                let distinct = emit_scoped_ranges(
                    rh,
                    plan.ranges,
                    Some((buf_ptr, false, buf_stages)),
                    &mut use_batch,
                );
                self.count(|c| {
                    c.heap_resources += 1 + distinct;
                    c.heap_entries = c.heap_entries.max(refs_len);
                    c.heap_allocations = c.heap_allocations.max(allocs_len);
                });
            }
        }
    }

    /// The static samplers of one stage's `layout`, if it declares any.
    pub(crate) fn static_samplers(
        &self,
        layout: Option<&baremetal_backend::backend::RootLayout>,
    ) -> Result<Option<StaticSamplers>, String> {
        let Some(l) = layout.filter(|l| !l.static_samplers.is_empty()) else {
            return Ok(None);
        };
        // The converter's layout names the table as a table resource with no register.
        // With no table in the layout there is nothing to fill: the pipeline is still made.
        let Some(offset) = self
            .msc()?
            .locations(l)
            .map_err(|e| e.to_string())?
            .iter()
            .find(|&&(kind, space, slot, ..)| kind == 0 && space == u32::MAX && slot == u32::MAX)
            .map(|&(.., offset, _)| offset as usize)
        else {
            return Ok(None);
        };
        let table = self
            .dev
            .newBufferWithLength_options(
                l.static_samplers.len() * ENTRY,
                self.buffer_options(MTLResourceOptions::StorageModeShared),
            )
            .ok_or("no static sampler table")?;
        let mut samplers = Vec::new();
        for (n, w) in l.static_samplers.iter().enumerate() {
            let s = static_sampler(&self.dev, w)?;
            let bias = f32::from_bits(w[4]);
            let bias = if bias.is_nan() {
                0.0
            } else {
                bias.clamp(-16.0, 15.99)
            };
            let entry = [resource_id(s.gpuResourceID()), 0, u64::from(bias.to_bits())];
            // SAFETY: entry `n` is inside the table, which no GPU work reads yet.
            unsafe {
                let p = table.contents().as_ptr().cast::<u64>().add(n * ENTRY / 8);
                entry
                    .iter()
                    .enumerate()
                    .for_each(|(i, w)| p.add(i).write(*w));
            }
            samplers.push(s);
        }
        let gpu_address = table.gpuAddress();
        Ok(Some(StaticSamplers(std::sync::Arc::new(
            StaticSamplersInner {
                table,
                gpu_address,
                offset,
                _samplers: samplers.into_boxed_slice(),
            },
        ))))
    }

    /// Reserved heap slot ← IR AS header entry; `USER_HW_RT_TLAS` ← that slot index.
    fn patch_hw_rt_ir_header(
        &self,
        resource_heap: Option<&Heap>,
        root_scratch: &mut [u8],
        tlas_root_offset: u32,
        header_va: u64,
    ) -> Option<u32> {
        let heap = resource_heap?;
        let slot = heap.count();
        let buf = heap.buf();
        if buf.length() < (slot + 1) * ENTRY {
            return None;
        }
        // SAFETY: reserved slot past game `count`; CPU-writable shared heap buffer.
        unsafe {
            let p = buf.contents().as_ptr().cast::<u64>().add(slot * (ENTRY / 8));
            p.write(header_va);
            p.add(1).write(0);
            p.add(2).write(0);
        }
        let offset = tlas_root_offset as usize;
        if root_scratch.len() < offset + 4 {
            return None;
        }
        let index = slot as u32;
        root_scratch[offset..offset + 4].copy_from_slice(&index.to_le_bytes());
        Some(index)
    }

    /// Reserved heap slots (ring partition `ring_idx`) ← nine VRT1 IR AS header entries; `USER_HW_RT_TLAS` ← base slot.
    fn patch_hw_rt_vrt1_headers(
        &self,
        resource_heap: Option<&Heap>,
        root_scratch: &mut [u8],
        tlas_root_offset: u32,
        ring_idx: usize,
        header_vas: &[u64; crate::bvh_metal::VRT1_HEADER_COUNT],
    ) -> Option<u32> {
        let heap = resource_heap?;
        let base_slot = heap.count()
            + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING)
                * crate::bvh_metal::VRT1_HEADER_COUNT;
        let buf = heap.buf();
        if buf.length() < (base_slot + header_vas.len()) * ENTRY {
            return None;
        }
        // SAFETY: reserved ring slots past game `count`; distinct per in-flight frame.
        unsafe {
            let base = buf.contents().as_ptr().cast::<u64>();
            for (i, &va) in header_vas.iter().enumerate() {
                let p = base.add((base_slot + i) * (ENTRY / 8));
                p.write(va);
                p.add(1).write(0);
                p.add(2).write(0);
            }
        }
        let offset = tlas_root_offset as usize;
        if root_scratch.len() < offset + 4 {
            return None;
        }
        let index = base_slot as u32;
        root_scratch[offset..offset + 4].copy_from_slice(&index.to_le_bytes());
        Some(index)
    }

    /// Writes the VRT1 IR AS header VAs into `heap`'s reserved ring slots (coordinator-only).
    pub(super) fn write_hw_rt_vrt1_heap_slots(
        &self,
        heap: &Heap,
        ring_idx: usize,
        header_vas: &[u64; crate::bvh_metal::VRT1_HEADER_COUNT],
    ) {
        let base_slot = heap.count()
            + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING)
                * crate::bvh_metal::VRT1_HEADER_COUNT;
        let buf = heap.buf();
        if buf.length() < (base_slot + header_vas.len()) * ENTRY {
            return;
        }
        // SAFETY: reserved ring slots past game `count`; distinct per in-flight frame.
        unsafe {
            let base = buf.contents().as_ptr().cast::<u64>();
            for (i, &va) in header_vas.iter().enumerate() {
                let p = base.add((base_slot + i) * (ENTRY / 8));
                p.write(va);
                p.add(1).write(0);
                p.add(2).write(0);
            }
        }
    }

    /// GPU-side wait for AS builds committed on `BvhMetalCache::build_queue` (zero CPU stall),
    /// plus attaching the dedicated RT `MTLResidencySet` to `cb` when residency sets are on.
    fn encode_hw_rt_build_wait(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        if let Some((event, val)) = self.hw_rt_sync_event()
            && val > 0
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), val);
        }
        let _ = self.hw_rt_use_residency_set(cb);
    }

    fn use_hw_rt_tlas_compute(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        resource_heap: Option<&Heap>,
        root_scratch: &mut [u8],
        tlas_root_offset: u32,
        held: &mut Held,
    ) {
        if self.residency_sets
            && let Some((headers, ring_idx, header_vas)) = self.hw_rt_vrt1_bind_headers_only()
        {
            let _ = self.patch_hw_rt_vrt1_headers(
                resource_heap,
                root_scratch,
                tlas_root_offset,
                ring_idx,
                &header_vas,
            );
            // `rt_residency_set` on the CB already covers headers, TLASes, and all BLAS children;
            // keep `headers` read-used once for safety in case `encode_hw_rt_build_wait` wasn't called.
            let r = ProtocolObject::from_ref(&*headers);
            if held.use_changed(r, MTLResourceUsage::Read.0, 0) {
                e.useResource_usage(r, MTLResourceUsage::Read);
            }
            return;
        }
        if let Some((tlases, children, headers, ring_idx, header_vas)) = self.hw_rt_vrt1_bind() {
            let _ = self.patch_hw_rt_vrt1_headers(
                resource_heap,
                root_scratch,
                tlas_root_offset,
                ring_idx,
                &header_vas,
            );
            e.useResource_usage(ProtocolObject::from_ref(&*headers), MTLResourceUsage::Read);
            for tlas in &tlases {
                e.useResource_usage(ProtocolObject::from_ref(&**tlas), MTLResourceUsage::Read);
            }
            for child in &children {
                e.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
            }
            return;
        }
        let Some((tlas, children, header, header_va)) = self.hw_rt_tlas_bind() else {
            return;
        };
        let _ = self.patch_hw_rt_ir_header(resource_heap, root_scratch, tlas_root_offset, header_va);
        e.useResource_usage(ProtocolObject::from_ref(&*header), MTLResourceUsage::Read);
        e.useResource_usage(ProtocolObject::from_ref(&*tlas), MTLResourceUsage::Read);
        for child in &children {
            e.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
        }
    }

    #[cfg(test)]
    fn bind_root_compute(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        root: &RootArgs,
        heaps: &Heaps<'_, Metal>,
        statics: Option<&StaticSamplers>,
        bound_heaps: &mut [Option<usize>; 2],
        bound_static: &mut Option<usize>,
        held: &mut Held,
    ) {
        bind_root_compute_into(
            e,
            root,
            heaps,
            statics,
            Some(self),
            None,
            false,
            None,
            bound_heaps,
            bound_static,
            held,
        );
    }
}

fn emit_scoped_ranges(
    rh: &Heap,
    mut ranges: Vec<(usize, usize, bool, u8)>,
    extra_first: Option<(RawRes, bool, u8)>,
    use_batch: &mut impl FnMut(&[RawRes], MTLResourceUsage, u8),
) -> u64 {
    ranges.sort_unstable_by_key(|r| (r.0, r.1));
    let mut merged: Vec<(usize, usize, bool, u8)> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if let Some(prev) = merged.last_mut() {
            if prev.0 == r.0 && prev.1 == r.1 {
                prev.2 |= r.2;
                prev.3 |= r.3;
                continue;
            }
            if prev.1 == r.0 && prev.2 == r.2 && prev.3 == r.3 {
                prev.1 = r.1;
                continue;
            }
        }
        merged.push(r);
    }
    let mut items: Vec<(usize, RawRes, bool, u8)> = Vec::new();
    if let Some(dense) = &rh.dense {
        let dense = dense.borrow();
        for &(start, end, writes, st) in &merged {
            for idx in start..end {
                if let Some((_, a, _)) = dense.get(idx) {
                    let raw = NonNull::from(ProtocolObject::from_ref(&*a.res));
                    items.push((raw.as_ptr() as usize, raw, writes && !dense.is_read_only(idx), st));
                }
            }
        }
    } else {
        let read_only = rh.read_only.borrow();
        let refs = rh.refs.borrow();
        for &(start, end, writes, st) in &merged {
            for idx in start..end {
                if let Some(r) = refs.get(&idx) {
                    let raw = NonNull::from(ProtocolObject::from_ref(&*r.0));
                    items.push((raw.as_ptr() as usize, raw, writes && !read_only.contains(&idx), st));
                }
            }
        }
    }
    items.sort_unstable_by_key(|x| x.0);
    items.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.2 |= b.2;
            a.3 |= b.3;
            true
        } else {
            false
        }
    });
    let distinct = items.len() as u64;
    if let Some((raw, w, st)) = extra_first {
        items.push((raw.as_ptr() as usize, raw, w, st));
    }
    items.sort_unstable_by_key(|x| (x.2, x.3));
    let mut batch: Vec<RawRes> = Vec::with_capacity(items.len());
    let mut i = 0;
    while i < items.len() {
        let (_, _, w, st) = items[i];
        batch.clear();
        while i < items.len() && items[i].2 == w && items[i].3 == st {
            batch.push(items[i].1);
            i += 1;
        }
        let usage = if w {
            MTLResourceUsage::Read | MTLResourceUsage::Write
        } else {
            MTLResourceUsage::Read
        };
        use_batch(&batch, usage, st);
    }
    distinct
}

/// `BAREMETAL_RT_NO_PFV=1` (default off): omit `PixelFormatView` on safe concrete RTs for TBDR compression.
fn rt_no_pfv_enabled() -> bool {
    baremetal_core::env_on!("BAREMETAL_RT_NO_PFV")
}

fn rt_no_pfv_safe_format(format: Format) -> bool {
    matches!(
        format,
        Format::Rgba16Float
            | Format::Rg11b10Float
            | Format::Rgb10a2Unorm
            | Format::Rg16Float
            | Format::R16Float
            | Format::R32Float
            | Format::D32Float
            | Format::D16Unorm
    )
}

fn omits_pixel_format_view(d: &TextureDesc, sample_count: usize, no_pfv: bool) -> bool {
    omits_pixel_format_view_with_uavs(d, sample_count, no_pfv, false)
}

fn omits_pixel_format_view_with_uavs(
    d: &TextureDesc,
    sample_count: usize,
    no_pfv: bool,
    private_uavs: bool,
) -> bool {
    if !no_pfv
        || is_water_copyback_uav(d)
        || d.dim != TexDim::D2
        || d.depth_or_layers.max(1) != 1
        || d.mips.max(1) != 1
        || sample_count.max(1) != 1
        || !rt_no_pfv_safe_format(d.format)
    {
        return false;
    }
    if d.render_target && !d.unordered_access {
        return true;
    }
    // Opt-in UAV path: concrete non-depth UAVs (RT or not) when PRIVATE_UAVS is on.
    private_uavs && d.unordered_access && !d.format.is_depth()
}

fn texture_usage_for(d: &TextureDesc, sample_count: usize, no_pfv: bool) -> MTLTextureUsage {
    texture_usage_for_with_uavs(d, sample_count, no_pfv, false)
}

fn texture_usage_for_with_uavs(
    d: &TextureDesc,
    sample_count: usize,
    no_pfv: bool,
    private_uavs: bool,
) -> MTLTextureUsage {
    let mut usage = MTLTextureUsage::ShaderRead;
    if !omits_pixel_format_view_with_uavs(d, sample_count, no_pfv, private_uavs) {
        usage |= MTLTextureUsage::PixelFormatView;
    }
    if d.unordered_access {
        usage |= MTLTextureUsage::ShaderWrite;
        if matches!(d.format, Format::R32Uint) {
            usage |= MTLTextureUsage::ShaderAtomic;
        }
    }
    if d.render_target {
        usage |= MTLTextureUsage::RenderTarget;
    }
    usage
}

impl ResourceBackend for Metal {
    type Texture = Texture;
    type Sampler = Sampler;

    fn create_heap(&self, kind: HeapKind, count: usize) -> Result<Heap, String> {
        self.create_heap_as(kind, count, baremetal_core::switch_on!(baremetal_core::switches::DENSE_ENTRIES))
    }

    #[inline]
    fn heap_address(&self, heap: &Heap, index: usize) -> u64 {
        heap.gpu_address + (index * ENTRY) as u64
    }

    fn write_buffer(
        &self,
        heap: &Heap,
        index: usize,
        buffer: &Buffer,
        title: *const u8,
        size: u32,
    ) {
        let words = self.buffer_words(buffer, title, size).expect("Metal buffers have entry words");
        self.write_buffer_words(heap, index, buffer, words, size);
    }

    fn buffer_words(&self, buffer: &Buffer, title: *const u8, size: u32) -> Option<[u64; 3]> {
        Some([self.gpu_address(buffer, title), 0, u64::from(size)])
    }

    fn write_buffer_words(&self, heap: &Heap, index: usize, buffer: &Buffer, words: [u64; 3], size: u32) {
        debug_assert_eq!(heap.kind, HeapKind::Resource);
        if heap.guest.has_active() {
            heap.guest.clear_active(index);
        }
        let kind = if size == 0 { Metric::MirrorNull } else { Metric::MirrorBuffer };
        let allocation: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*buffer.buf);
        let id = (allocation as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
        if let Some(dense) = heap.dense.as_ref().filter(|_| heap.fast_buffers) {
            assert!(index < heap.count);
            let dense = dense.borrow_mut();
            let same = dense.is_raw(index, id);
            // SAFETY: the slot is in bounds of coherent shared memory; the title excludes writes during use.
            let p = unsafe { heap.contents_ptr().add(index) };
            if same && unsafe { p.read() } == words {
                if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
            } else {
                // SAFETY: slot is in bounds and owned by this submit turn.
                unsafe { p.write(words); }
                self.count(|c| c.entry_writes += 1);
                if heap.trace_mirrors { frame_time::count(kind, 1); }
            }
            if same {
                // Same allocation and raw view: only the three entry words can change.
                if heap.trace_mirrors { frame_time::count(Metric::BufferFast, 1); }
                return;
            }
            self.bind_dense_buffer(heap, index, allocation, id, &buffer.alive, dense);
            return;
        }
        if heap.fast_buffers {
            assert!(index < heap.count);
            let refs = heap.refs.borrow();
            if let Some(old) = refs.get(&index)
                && old.1.is_none() && std::ptr::eq(&*old.0, allocation)
            {
                // Same allocation and raw view: only the three entry words can change. In
                // particular no retain/release, Rc allocation, reference-count update or
                // residency-set mutation is needed. commit_set still reconciles every change.
                // SAFETY: the slot is in bounds of coherent shared memory; the title excludes writes during use.
                let p = unsafe { heap.contents_ptr().add(index) };
                if unsafe { p.read() } == words {
                    if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
                } else {
                    // SAFETY: slot is in bounds and owned by this submit turn.
                    unsafe { p.write(words); }
                    self.count(|c| c.entry_writes += 1);
                    if heap.trace_mirrors { frame_time::count(kind, 1); }
                }
                if heap.trace_mirrors { frame_time::count(Metric::BufferFast, 1); }
                return;
            }
        }
        // Fresh ring slots can share the heap's existing ownership of the pool. Weak entries
        // neither prolong allocations nor evade the desired-count/retirement invariant.
        let keep = if heap.fast_buffers {
            let mut raw = heap.raw_buffers.borrow_mut();
            if let Some(keep) = raw.get(&id).and_then(std::rc::Weak::upgrade) {
                if heap.trace_mirrors { frame_time::count(Metric::BufferRetained, 1); }
                keep
            } else {
                let keep = Rc::new((allocation.retain(), None, buffer.alive.clone()));
                raw.insert(id, Rc::downgrade(&keep));
                keep
            }
        } else { Rc::new((allocation.retain(), None, buffer.alive.clone())) };
        // IRDescriptorTableSetBuffer(entry, gpu, metadata = size & 0xffffffff).
        self.heap_entry(heap, index, words, Some(keep), kind, true);
    }

    fn write_buffer_batch(&self, heap: &Heap, entries: &[BufferEntry<Rc<Buffer>>]) {
        self.write_raw_batch(heap, entries);
    }

    fn write_typed_buffer(
        &self,
        heap: &Heap,
        index: usize,
        buffer: &Buffer,
        title: *const u8,
        size: u32,
        format: Format,
        writable: bool,
    ) -> bool {
        debug_assert_eq!(heap.kind, HeapKind::Resource);
        let (bw, elem_bytes) = format.block();
        if bw != 1 || format.is_depth() || size == 0 {
            self.write_buffer(heap, index, buffer, title, size);
            return false;
        }
        let pf = pixel_format(format);
        let align = self.texbuf_alignment(pf, elem_bytes);
        let offset = title as usize - buffer.base as usize;
        let start = offset / align * align;
        let skip_bytes = offset - start;
        let skip = skip_bytes / elem_bytes;
        let elems = size as usize / elem_bytes;
        if elems == 0 {
            self.write_buffer(heap, index, buffer, title, size);
            return false;
        }
        if skip_bytes != 0 {
            let fits = skip_bytes.is_multiple_of(elem_bytes) && skip <= 255;
            note_unaligned_typed_view(format, offset, align, size, fits);
            if !fits {
                self.write_buffer(heap, index, buffer, title, size);
                return false;
            }
        }
        let max_elems = buffer.len.saturating_sub(start) / elem_bytes;
        let width = (elems + skip).min(max_elems).min(1 << 26);
        if width <= skip {
            self.write_buffer(heap, index, buffer, title, size);
            return false;
        }
        let (start, skip, width) = match self.texbuf_window && !writable {
            true => texbuf_window(offset, elems, elem_bytes, align, buffer.len).unwrap_or((start, skip, width)),
            false => (start, skip, width),
        };
        // Keyed by the texture's own start with a 2-generation hot/cold cache to avoid cliff clears.
        let key = (start, width, pf.0, writable);
        let mut views = buffer.views.borrow_mut();
        let (tex, tex_id) = if let Some((tex, id)) = views.0.get(&key) {
            frame_time::count(Metric::TexbufCached, 1);
            (tex.clone(), *id)
        } else if let Some(entry) = views.1.remove(&key) {
            frame_time::count(Metric::TexbufCached, 1);
            if views.0.len() >= BUFFER_VIEWS / 2 {
                views.1.clear();
                let (hot, cold) = &mut *views;
                std::mem::swap(hot, cold);
            }
            let out = (entry.0.clone(), entry.1);
            views.0.insert(key, entry);
            out
        } else {
            let _texbuf = Timer::new(Metric::Texbuf);
            thread_local! {
                static TEXBUF_DESC: RefCell<Option<(Retained<MTLTextureDescriptor>, bool)>> =
                    const { RefCell::new(None) };
            }
            let hazard_untracked = self.hazard_untracked;
            let Some(tex) = TEXBUF_DESC.with(|cell| {
                let mut guard = cell.borrow_mut();
                let (td, cached_untracked) = guard.get_or_insert_with(|| {
                    let td = MTLTextureDescriptor::new();
                    td.setTextureType(MTLTextureType::TypeTextureBuffer);
                    td.setStorageMode(MTLStorageMode::Shared);
                    if hazard_untracked {
                        td.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
                    }
                    (td, hazard_untracked)
                });
                if *cached_untracked != hazard_untracked {
                    td.setHazardTrackingMode(if hazard_untracked {
                        MTLHazardTrackingMode::Untracked
                    } else {
                        MTLHazardTrackingMode::Default
                    });
                    *cached_untracked = hazard_untracked;
                }
                td.setPixelFormat(pf);
                // SAFETY: `width` is in `1..=(1 << 26)` and fits inside `buffer.buf` from `start`.
                unsafe {
                    td.setWidth(width);
                }
                let mut usage = MTLTextureUsage::ShaderRead;
                if writable {
                    usage |= MTLTextureUsage::ShaderWrite;
                }
                td.setUsage(usage);
                buffer
                    .buf
                    .newTextureWithDescriptor_offset_bytesPerRow(td, start, width * elem_bytes)
            }) else {
                self.write_buffer(heap, index, buffer, title, size);
                return false;
            };
            let tex_id = resource_id(tex.gpuResourceID());
            frame_time::count(Metric::TexbufMade, 1);
            if views.0.len() >= BUFFER_VIEWS / 2 {
                views.1.clear();
                let (hot, cold) = &mut *views;
                std::mem::swap(hot, cold);
            }
            views.0.insert(key, (tex.clone(), tex_id));
            (tex, tex_id)
        };
        drop(views);
        let gpu = self.gpu_address(buffer, title);
        // IRDescriptorTableSetBufferView: the view's own address, the texture buffer, and
        // metadata = size | the view's element offset in the texture << 32.
        let metadata = u64::from(size) | (skip as u64) << 32;
        let words = [gpu, tex_id, metadata];
        if let Some(dense_cell) = &heap.dense {
            assert!(index < heap.count);
            if heap.guest.has_active() {
                heap.guest.clear_active(index);
            }
            let mut dense = dense_cell.borrow_mut();
            let alloc_ref = ProtocolObject::from_ref(&*buffer.buf);
            let id = (alloc_ref as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
            let same_entry = dense
                .get(index)
                .is_some_and(|(old_id, _, old_view)| {
                    old_id == id && old_view.is_some_and(|v| Retained::as_ptr(v) == Retained::as_ptr(&tex))
                });
            // SAFETY: index is inside the coherent shared heap.
            let slot_ptr = unsafe { heap.contents_ptr().add(index) };
            if same_entry && unsafe { slot_ptr.read() } == words {
                if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
                return true;
            }
            // SAFETY: same live slot in bounds.
            unsafe { slot_ptr.write(words); }
            self.count(|c| c.entry_writes += 1);
            if heap.trace_mirrors { frame_time::count(Metric::MirrorTyped, 1); }
            if same_entry {
                let changed = dense.set_read_only(index, false);
                drop(dense);
                if changed { heap.slices_dirty.set(true); }
                return true;
            }
            let was_ro = dense.is_read_only(index);
            let change = dense.set_entry(
                index,
                Some(id),
                || DenseAlloc::new(alloc_ref.retain(), buffer.alive.clone(), false),
                Some(tex),
                false,
            );
            let metrics = heap.capture_dense_metrics(&dense);
            drop(dense);
            heap.finish_dense_change(self, change, was_ro, metrics);
            return true;
        }
        let keep_buf: Res = ProtocolObject::from_ref(&*buffer.buf).retain();
        self.heap_entry(
            heap,
            index,
            words,
            Some(Rc::new((keep_buf, Some(tex), buffer.alive.clone()))),
            Metric::MirrorTyped,
            true,
        );
        true
    }

    fn write_texture(&self, heap: &Heap, index: usize, t: &Texture, min_lod: f32) {
        debug_assert_eq!(heap.kind, HeapKind::Resource);
        let words = [0, t.gpu_id, min_lod.to_bits() as u64];
        // Child views are registered once on `t.alive` inside `create_texture_view`.
        if let Some(dense_cell) = &heap.dense {
            assert!(index < heap.count, "descriptor index {index} out of {}", heap.count);
            if heap.guest.has_active() {
                heap.guest.clear_active(index);
            }
            // SAFETY: index is inside the coherent shared heap.
            let slot_ptr = unsafe { heap.contents_ptr().add(index) };
            let read_only = !t.can_write;
            let mut dense = dense_cell.borrow_mut();
            if !t.meta.is_buffer && t.root_ptr != 0 {
                // Standalone textures and child views carry cached `t.root_ptr` so `write_entry_fused`
                // avoids `root_parent_texture`, `retain`, and `t.tex.clone()` on Dense hits.
                let view_key = t.meta.has_parent.then(|| crate::dense::ViewKey::view_key(&t.tex));
                let Some((change, ro_changed, view_changed)) = dense.write_entry_fused(
                    index,
                    Some(t.root_ptr),
                    view_key,
                    // SAFETY: all three words belong to the checked slot inside coherent shared memory.
                    || unsafe { slot_ptr.read() } == words,
                    || {
                        // SAFETY: same live slot in bounds.
                        unsafe { slot_ptr.write(words); }
                        self.count(|c| c.entry_writes += 1);
                        if heap.trace_mirrors {
                            frame_time::count(Metric::MirrorImage, 1);
                        }
                    },
                    || {
                        let res = if t.meta.has_parent {
                            if let Some(parent) = root_parent_texture(&t.tex) {
                                debug_assert_eq!(
                                    Retained::as_ptr(&parent) as *const u8 as usize,
                                    t.root_ptr
                                );
                                ProtocolObject::from_retained(parent)
                            } else {
                                ProtocolObject::from_ref(&*t.tex).retain()
                            }
                        } else {
                            ProtocolObject::from_ref(&*t.tex).retain()
                        };
                        DenseAlloc::new(res, t.alive.clone(), true)
                    },
                    || t.tex.clone(),
                    read_only,
                ) else {
                    if heap.trace_mirrors {
                        frame_time::count(Metric::EntrySame, 1);
                    }
                    return;
                };
                if !view_changed
                    && !change.added
                    && !change.retired
                    && !change.needs_add
                    && !change.was_committed
                    && !change.retired_dead
                {
                    heap.typed_views.set(dense.typed());
                    drop(dense);
                    if ro_changed {
                        heap.slices_dirty.set(true);
                    }
                    return;
                }
                let metrics = heap.capture_dense_metrics(&dense);
                drop(dense);
                heap.finish_dense_change(self, change, ro_changed, metrics);
                return;
            }
            let has_view = t.meta.is_buffer || t.meta.has_parent;
            let tex_raw = (ProtocolObject::from_ref(&*t.tex) as *const ProtocolObject<dyn MTLTexture>)
                .cast::<()>() as usize;
            let same_ref = dense.get(index).is_some_and(|(old_id, _, old_view)| {
                if has_view {
                    old_view.is_some_and(|v| Retained::as_ptr(v) == Retained::as_ptr(&t.tex))
                } else {
                    old_view.is_none() && old_id == tex_raw
                }
            });
            if same_ref && unsafe { slot_ptr.read() } == words {
                if heap.trace_mirrors {
                    frame_time::count(Metric::EntrySame, 1);
                }
                return;
            }
            // SAFETY: same live slot in bounds.
            unsafe { slot_ptr.write(words); }
            self.count(|c| c.entry_writes += 1);
            if heap.trace_mirrors {
                frame_time::count(Metric::MirrorImage, 1);
            }
            if same_ref {
                let changed = dense.set_read_only(index, read_only);
                drop(dense);
                if changed {
                    heap.slices_dirty.set(true);
                }
                return;
            }
            // Buffer-backed textures track their backing MTLBuffer (#500); child texture views
            // track their root parent MTLTexture in `Dense.allocations` and hold the view in
            // `Slot.view` so parent residency covers child views without multiplying set entries.
            let (new_id, res_keep, view_keep, is_texture) = if let Some(b) = t.meta.is_buffer.then(|| t.tex.buffer()).flatten() {
                let r = ProtocolObject::from_retained(b);
                let id = (&*r as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
                (id, Some(r), Some(t.tex.clone()), false)
            } else if let Some(parent) = t.meta.has_parent.then(|| root_parent_texture(&t.tex)).flatten() {
                let r = ProtocolObject::from_retained(parent);
                let id = (&*r as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
                (id, Some(r), Some(t.tex.clone()), true)
            } else {
                let r = ProtocolObject::from_ref(&*t.tex).retain();
                let id = (&*r as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
                (id, Some(r), None, true)
            };
            let was_ro = dense.is_read_only(index);
            let change = dense.set_entry(
                index,
                Some(new_id),
                move || DenseAlloc::new(
                    res_keep.expect("populated above"),
                    t.alive.clone(),
                    is_texture,
                ),
                view_keep,
                read_only,
            );
            let metrics = heap.capture_dense_metrics(&dense);
            drop(dense);
            heap.finish_dense_change(self, change, was_ro != read_only, metrics);
            return;
        }
        // Buffer-backed textures retain their backing MTLBuffer (#500); child texture views
        // retain their root parent texture in residency and hold the child view alongside.
        let keep = if let Some(b) = t.meta.is_buffer.then(|| t.tex.buffer()).flatten() {
            (ProtocolObject::from_retained(b), Some(t.tex.clone()), t.alive.clone())
        } else if let Some(parent) = t.meta.has_parent.then(|| root_parent_texture(&t.tex)).flatten() {
            (ProtocolObject::from_retained(parent), Some(t.tex.clone()), t.alive.clone())
        } else {
            (ProtocolObject::from_ref(&*t.tex).retain(), None, t.alive.clone())
        };
        // IRDescriptorTableSetTexture(entry, tex, minLODClamp, metadata = 0).
        self.heap_entry(
            heap,
            index,
            words,
            Some(Rc::new(keep)),
            Metric::MirrorImage,
            t.can_write,
        );
    }

    fn write_sampler(&self, heap: &Heap, index: usize, s: &Sampler, lod_bias: f32) {
        debug_assert_eq!(heap.kind, HeapKind::Sampler);
        let id = resource_id(s.0.gpuResourceID());
        // IRDescriptorTableSetSampler(entry, sampler, lodBias): samplers need no residency.
        self.heap_entry(heap, index, [id, 0, lod_bias.to_bits() as u64], None, Metric::MirrorSampler, true);
    }

    fn clear_entry(&self, heap: &Heap, index: usize) {
        self.heap_entry(heap, index, [0; 3], None, Metric::MirrorNull, true);
    }

    fn flush_heap(&self, heap: &Heap) {
        if heap.dirty.get() || heap.sticky_retired.get() != 0 {
            heap.commit_set_eager(self);
        } else if heap.views_dirty.get() {
            heap.flush_retired_views(self);
        }
    }

    fn heap_typed_views(&self, heap: &Heap) -> usize {
        heap.typed_views.get()
    }

    fn heap_allocations(&self, heap: &Heap, last_used: &[u32]) -> Option<Vec<HeapAllocation>> {
        use objc2_foundation::NSObjectProtocol;
        heap.set.as_ref()?;
        // Each allocation's latest use over the entries naming it.
        let mut latest = std::collections::HashMap::<usize, u32>::new();
        heap.each_entry(|index, ptr| {
            let used = last_used.get(index).copied().unwrap_or(0);
            let e = latest.entry(ptr).or_insert(0);
            *e = (*e).max(used);
        });
        // A view's (or a texture over a buffer's) memory is its parent's: count the allocation under
        // it, once, with the latest use over every object made of it.
        let mut under = std::collections::HashMap::<usize, HeapAllocation>::new();
        heap.each_allocation(|id, r| {
            let used = latest.get(&id).copied().unwrap_or(0);
            let texture = r.respondsToSelector(objc2::sel!(textureType));
            let root: Res = if texture {
                // SAFETY: it answers `textureType`, so it is an MTLTexture.
                let mut t: Retained<ProtocolObject<dyn MTLTexture>> = unsafe { Retained::cast_unchecked(r.clone()) };
                while let Some(p) = t.parentTexture() {
                    t = p;
                }
                match t.buffer() {
                    Some(b) => ProtocolObject::from_retained(b),
                    None => ProtocolObject::from_retained(t),
                }
            } else {
                r.clone()
            };
            let rid = (&*root as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
            under
                .entry(rid)
                .and_modify(|a| a.latest = a.latest.max(used))
                .or_insert(HeapAllocation { id: rid, bytes: MTLResource::allocatedSize(&*root) as u64, latest: used, texture });
        });
        Some(under.into_values().collect())
    }

    fn texture_bytes(&self, t: &Texture) -> u64 {
        MTLResource::allocatedSize(&*t.tex) as u64
    }

    fn create_texture(&self, d: &TextureDesc) -> Result<Texture, String> {
        let mtl_format = pixel_format(d.format);
        let ty = tex_type(d.dim);
        let td = MTLTextureDescriptor::new();
        td.setTextureType(ty);
        td.setPixelFormat(mtl_format);
        // SAFETY: plain size properties of a fresh descriptor; Metal validates them at creation.
        unsafe {
            td.setWidth(d.width);
            td.setHeight(d.height);
            td.setDepth(if d.dim == TexDim::D3 {
                d.depth_or_layers
            } else {
                1
            });
            td.setArrayLength(if d.dim == TexDim::D2Array {
                d.depth_or_layers
            } else {
                1
            });
            td.setMipmapLevelCount(d.mips);
        }
        let usage =
            texture_usage_for_with_uavs(d, 1, rt_no_pfv_enabled(), private_uavs_enabled());
        td.setUsage(usage);
        td.setStorageMode(if use_private_target(d, private_targets_min_width()) {
            MTLStorageMode::Private
        } else {
            MTLStorageMode::Shared
        });
        self.apply_texture_hazard(&td);
        let tex = self
            .dev
            .newTextureWithDescriptor(&td)
            .ok_or("newTextureWithDescriptor failed")?;
        let gpu_id = resource_id(tex.gpuResourceID());
        let root_ptr = Retained::as_ptr(&tex) as *const u8 as usize;
        let can_write = usage.contains(MTLTextureUsage::ShaderWrite);
        let array_length = if d.dim == TexDim::D2Array { d.depth_or_layers } else { 1 };
        let depth = if d.dim == TexDim::D3 { d.depth_or_layers } else { 1 };
        let meta = TextureMeta {
            ty,
            mtl_format,
            width: d.width,
            height: d.height,
            depth,
            slices: array_length,
            array_length,
            mip_levels: d.mips,
            sample_count: 1,
            is_buffer: false,
            is_heap_placed: false,
            has_parent: false,
            parent_ptr: 0,
            parent_level: 0,
            parent_slice: 0,
        };
        Ok(Texture {
            tex,
            gpu_id,
            root_ptr,
            can_write,
            format: d.format,
            meta,
            alive: crate::metal::Alive::new(),
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
        })
    }

    fn create_texture_view(&self, t: &Texture, v: &ViewDesc) -> Result<Texture, String> {
        let src_ty = t.meta.ty;
        // A depth texture cannot be viewed as a color format (D3D's R32_FLOAT
        // over a depth buffer): it keeps its own, and shaders read it as the
        // float it holds.
        let source = t.meta.mtl_format;
        // A stencil view (DXGI 22, 47, the console's 120) of a depth-stencil texture reads its
        // stencil plane, which Metal shows through an `X32_Stencil8` view, in red; D3D and the
        // console put the stencil in green, so the view moves it there.
        let stencil = v.format == Format::X32Stencil8 && source == MTLPixelFormat::Depth32Float_Stencil8;
        let format = if stencil {
            MTLPixelFormat::X32_Stencil8
        } else if is_depth(source) {
            source
        } else {
            pixel_format(v.format)
        };
        let title_format = if is_depth(source) && !stencil { t.format } else { v.format };
        // Metal asserts on a format it cannot cast the texture to, too: a title view left in a
        // heap over a resource object the title has since made anew, with another format.
        if format != source && !stencil && !castable(t.format, v.format) {
            return Err(format!("a {:?} view of a {:?} texture", v.format, t.format));
        }
        // Metal asserts (it does not return nil) on a range past the texture, which a
        // title view asks for over a texture we made with fewer levels or layers (one
        // over title memory has one level): the range is cut to what is there.
        let fit = |(start, len): (usize, usize), count: usize| {
            (len > 0 && start < count).then(|| NSRange::new(start, len.min(count - start)))
        };
        let (Some(levels), Some(mut layers)) =
            (fit(v.mips, t.meta.mip_levels), fit(v.slices, t.meta.slices))
        else {
            return Err(format!(
                "view {:?} {:?} is past the texture",
                v.mips, v.slices
            ));
        };
        let ty = if t.meta.is_buffer {
            match v.dim {
                None | Some(ViewDim::D2) if src_ty == MTLTextureType::Type2D => src_ty,
                Some(dim) => {
                    return Err(format!("{dim:?} view over a buffer-backed {src_ty:?} texture"));
                }
                None => src_ty,
            }
        } else if src_ty == MTLTextureType::Type3D {
            match v.dim {
                None | Some(ViewDim::D3) => {
                    layers = NSRange::new(0, 1);
                    MTLTextureType::Type3D
                }
                Some(dim) => return Err(format!("{dim:?} view over a 3D texture")),
            }
        } else if t.meta.sample_count > 1 {
            match v.dim {
                None => src_ty,
                Some(ViewDim::D2) => {
                    layers.length = 1;
                    MTLTextureType::Type2DMultisample
                }
                Some(ViewDim::D2Array) => MTLTextureType::Type2DMultisampleArray,
                Some(dim) => return Err(format!("{dim:?} view over a multisampled texture")),
            }
        } else if matches!(
            src_ty,
            MTLTextureType::Type2D
                | MTLTextureType::Type2DArray
                | MTLTextureType::TypeCube
                | MTLTextureType::TypeCubeArray
        ) {
            match v.dim {
                Some(ViewDim::D2) => {
                    layers.length = 1;
                    MTLTextureType::Type2D
                }
                Some(ViewDim::D2Array) => MTLTextureType::Type2DArray,
                Some(ViewDim::Cube) => {
                    if t.meta.width != t.meta.height || layers.length < 6 {
                        return Err(format!(
                            "cube view over {}x{} ({} slices)",
                            t.meta.width,
                            t.meta.height,
                            layers.length
                        ));
                    }
                    layers.length = 6;
                    MTLTextureType::TypeCube
                }
                Some(ViewDim::CubeArray) => {
                    if t.meta.width != t.meta.height || layers.length < 6 {
                        return Err(format!(
                            "cube array view over {}x{} ({} slices)",
                            t.meta.width,
                            t.meta.height,
                            layers.length
                        ));
                    }
                    layers.length = (layers.length / 6) * 6;
                    MTLTextureType::TypeCubeArray
                }
                Some(ViewDim::D3) => return Err(format!("3D view over a {src_ty:?} texture")),
                None => {
                    if (src_ty == MTLTextureType::TypeCube && layers.length != 6)
                        || (src_ty == MTLTextureType::TypeCubeArray
                            && !layers.length.is_multiple_of(6))
                    {
                        MTLTextureType::Type2DArray
                    } else {
                        src_ty
                    }
                }
            }
        } else {
            src_ty
        };
        // D3D12 component mappings: a component, then zero and one. shortcut: depth textures keep
        // their reads unswizzled (the plane a mapping names is not modelled), if a title maps one.
        let channel = |c: u8| match c {
            0..=3 => MTLTextureSwizzle(MTLTextureSwizzle::Red.0 + c),
            4 => MTLTextureSwizzle::Zero,
            _ => MTLTextureSwizzle::One,
        };
        // The stencil (red in an `X32_Stencil8` view) goes to green, where D3D shows it.
        let swizzle = if stencil {
            [0, 0, 4, 5]
        } else if is_depth(source) {
            ViewDesc::IDENTITY
        } else {
            v.swizzle
        };
        let key = (format.0, ty.0, levels.location, levels.length, layers.location, layers.length, swizzle);
        let mut views = t.views.borrow_mut();
        if let Some(hit) = views.0.get(&key) {
            frame_time::count(Metric::ViewCached, 1);
            return Ok(Texture {
                tex: hit.tex.clone(),
                gpu_id: hit.gpu_id,
                root_ptr: t.root_ptr,
                can_write: hit.can_write,
                format: title_format,
                meta: hit.meta,
                alive: t.alive.clone(),
                target_layers: 1,
                present_view: Default::default(),
                views: Default::default(),
            });
        }
        if let Some(hit) = views.1.remove(&key) {
            frame_time::count(Metric::ViewCached, 1);
            let tex = hit.tex.clone();
            let gpu_id = hit.gpu_id;
            let can_write = hit.can_write;
            let meta = hit.meta;
            if views.0.len() >= TEXTURE_VIEWS {
                let (ref mut hot, ref mut cold) = *views;
                std::mem::swap(hot, cold);
                hot.clear();
            }
            views.0.insert(key, hit);
            return Ok(Texture {
                tex,
                gpu_id,
                root_ptr: t.root_ptr,
                can_write,
                format: title_format,
                meta,
                alive: t.alive.clone(),
                target_layers: 1,
                present_view: Default::default(),
                views: Default::default(),
            });
        }
        let has_pfv = t.tex.usage().contains(MTLTextureUsage::PixelFormatView);
        let cross_format = format != source || stencil;
        let cross_type = ty != src_ty;
        let swizzled = swizzle != ViewDesc::IDENTITY;
        if !has_pfv && (cross_format || cross_type || swizzled) {
            return Err(format!(
                "texture view needs PixelFormatView (format {:?}→{:?}, type {:?}→{:?})",
                t.format, title_format, src_ty, ty
            ));
        }
        // Same-format / same-type identity (full mip+slice range): reuse the parent without a view.
        if !has_pfv
            && !cross_format
            && !cross_type
            && !swizzled
            && levels.location == 0
            && levels.length == t.meta.mip_levels
            && layers.location == 0
            && layers.length == t.meta.slices
        {
            return Ok(Texture {
                tex: t.tex.clone(),
                gpu_id: t.gpu_id,
                root_ptr: t.root_ptr,
                can_write: t.can_write,
                format: title_format,
                meta: t.meta,
                alive: t.alive.clone(),
                target_layers: 1,
                present_view: Default::default(),
                views: Default::default(),
            });
        }
        // SAFETY: the ranges and reinterpreted texture type are validated against `t.tex`.
        let tex = unsafe {
            if swizzle == ViewDesc::IDENTITY {
                t.tex.newTextureViewWithPixelFormat_textureType_levels_slices(format, ty, levels, layers)
            } else {
                let [red, green, blue, alpha] = swizzle.map(channel);
                t.tex.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                    format,
                    ty,
                    levels,
                    layers,
                    MTLTextureSwizzleChannels { red, green, blue, alpha },
                )
            }
        }
        .ok_or("newTextureView refused (format not view-compatible)")?;
        frame_time::count(Metric::ViewMade, 1);
        let gpu_id = resource_id(tex.gpuResourceID());
        let can_write = tex.usage().contains(MTLTextureUsage::ShaderWrite);
        let (parent_ptr, parent_level, parent_slice) = match tex.parentTexture() {
            Some(p) => (
                Retained::as_ptr(&p) as *const u8 as usize,
                tex.parentRelativeLevel(),
                tex.parentRelativeSlice(),
            ),
            None => (0, 0, 0),
        };
        let has_parent = !t.meta.is_buffer && parent_ptr != 0;
        if has_parent {
            t.alive.register_child_view(&tex);
        }
        let array_length = tex.arrayLength();
        let slices = match ty {
            MTLTextureType::Type1DArray
            | MTLTextureType::Type2DArray
            | MTLTextureType::Type2DMultisampleArray => array_length,
            MTLTextureType::TypeCube => 6,
            MTLTextureType::TypeCubeArray => array_length * 6,
            _ => 1,
        };
        let meta = TextureMeta {
            ty,
            mtl_format: format,
            width: tex.width(),
            height: tex.height(),
            depth: tex.depth(),
            slices,
            array_length,
            mip_levels: levels.length,
            sample_count: t.meta.sample_count,
            is_buffer: t.meta.is_buffer,
            is_heap_placed: t.meta.is_heap_placed,
            has_parent,
            parent_ptr,
            parent_level,
            parent_slice,
        };
        if views.0.len() >= TEXTURE_VIEWS {
            let (ref mut hot, ref mut cold) = *views;
            std::mem::swap(hot, cold);
            hot.clear();
        }
        views.0.insert(key, CachedTexView { tex: tex.clone(), gpu_id, can_write, meta });
        Ok(Texture {
            tex,
            gpu_id,
            root_ptr: t.root_ptr,
            can_write,
            format: title_format,
            meta,
            alive: t.alive.clone(),
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
        })
    }

    fn is_texture_view_of(&self, view: &Texture, texture: &Texture) -> bool {
        view.tex.parentTexture().is_some_and(|parent| Retained::as_ptr(&parent) == Retained::as_ptr(&texture.tex))
    }

    fn create_layered_target_view(&self, t: &Texture, v: &ViewDesc) -> Result<Texture, String> {
        let mut view = self.create_texture_view(t, v)?;
        if view.meta.ty != MTLTextureType::Type2DArray || view.meta.slices != v.slices.1 {
            return Err("layered attachment does not cover the requested 2D array slices".into());
        }
        view.target_layers = v.slices.1;
        Ok(view)
    }

    fn create_texture_over_memory(
        &self,
        buffer: &Buffer,
        title: *const u8,
        d: &TextureDesc,
        row_pitch: usize,
    ) -> Result<Texture, String> {
        // SAFETY: plain sizes; Metal validates them at creation.
        let td = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                pixel_format(d.format),
                d.width,
                d.height,
                false,
            )
        };
        td.setStorageMode(MTLStorageMode::Shared);
        self.apply_texture_hazard(&td);
        // Buffer-backed textures never take RenderTarget; only gate PixelFormatView like create_texture.
        let mut usage = MTLTextureUsage::ShaderRead;
        if !omits_pixel_format_view(d, 1, rt_no_pfv_enabled()) {
            usage |= MTLTextureUsage::PixelFormatView;
        }
        if d.unordered_access {
            usage |= MTLTextureUsage::ShaderWrite;
        }
        td.setUsage(usage);
        let offset = title as usize - buffer.base as usize;
        let tex = buffer
            .buf
            .newTextureWithDescriptor_offset_bytesPerRow(&td, offset, row_pitch)
            .ok_or("buffer-backed texture refused (offset, pitch or format)")?;
        self.note_buffer_backed_2d_texture();
        let gpu_id = resource_id(tex.gpuResourceID());
        let can_write = d.unordered_access;
        let meta = TextureMeta::of(&tex);
        Ok(Texture {
            tex,
            gpu_id,
            root_ptr: 0,
            can_write,
            format: d.format,
            meta,
            alive: buffer.alive.clone(),
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
        })
    }

    fn linear_alignment(&self, f: Format) -> usize {
        self.dev
            .minimumLinearTextureAlignmentForPixelFormat(pixel_format(f))
    }

    fn upload_texture(
        &self,
        t: &Texture,
        mip: usize,
        slice: usize,
        data: &[u8],
        row_pitch: usize,
        slice_pitch: usize,
    ) {
        upload_texture_raw(&t.tex, t.format, mip, slice, data, row_pitch, slice_pitch);
    }

    const UPLOAD_TEXTURE_ROWS: bool = true;

    fn upload_texture_rows(
        &self, t: &Texture, (mip, slice): (usize, usize),
        rows: std::ops::Range<usize>, data: &[u8], row_pitch: usize,
    ) {
        upload_texture_rows_raw(&t.tex, t.format, (mip, slice), rows, data, row_pitch);
    }

    const DETILE_FROM_POOL: bool = true;

    fn detile_from_pool(
        &self,
        buf: &Buffer,
        title: *const u8,
        tex: &Texture,
        plan: &baremetal_backend::resources::DetilePlan,
    ) -> bool {
        (title as usize)
            .checked_sub(buf.base as usize)
            .is_some_and(|off| crate::detile::detile_from_pool_raw(&self.dev, &buf.buf, off, &tex.tex, plan))
    }

    fn read_texture(
        &self,
        t: &Texture,
        mip: usize,
        slice: usize,
        out: &mut [u8],
        row_pitch: usize,
        slice_pitch: usize,
    ) {
        async_encode::drain();
        let _ = read_texture_raw(t, mip, slice, out, row_pitch, slice_pitch);
    }

    fn read_texture_completed(
        &self,
        t: &Texture,
        mip: usize,
        slice: usize,
        out: &mut [u8],
        row_pitch: usize,
        slice_pitch: usize,
    ) -> bool {
        read_texture_raw(t, mip, slice, out, row_pitch, slice_pitch)
    }

    fn create_sampler(&self, d: &SamplerDesc) -> Result<Sampler, String> {
        if let Some((_, s)) = self.samplers.borrow().iter().find(|(k, _)| k == d) {
            return Ok(Sampler(s.clone()));
        }
        let sd = dynamic_sampler_descriptor(d);
        if baremetal_core::switch_on!(baremetal_core::switches::SAMPLER_REDUCTION)
            && d.reduction != SamplerReduction::WeightedAverage
            && self.dev.supportsFamily(MTLGPUFamily::Apple10)
        {
            set_sampler_reduction(&sd, d);
        }
        let s = self
            .dev
            .newSamplerStateWithDescriptor(&sd)
            .ok_or("newSamplerState failed")?;
        self.samplers.borrow_mut().push((*d, s.clone()));
        Ok(Sampler(s))
    }
}

/// Identity of all stages and state owned by an off-thread render compile.
fn render_key(d: &RenderPipelineDesc<'_>) -> [u8; 32] {
    let state = format!(
        "{} {:?}",
        d.vs.len(),
        (d.vs_layout, d.ps_layout, d.attributes, d.streams, d.color, d.depth, d.depth_test, d.cull, d.color_state, d.dual_source, d.stencil, d.raster)
    );
    let mut key = blake3::Hasher::new();
    key.update(d.vs).update(d.ps.unwrap_or_default()).update(state.as_bytes());
    if let Some(m) = &d.mesh {
        key.update(b"mesh").update(&m.mesh.len().to_le_bytes()).update(m.mesh);
        for pass in m.more {
            key.update(b"pass").update(&pass.len().to_le_bytes()).update(pass);
        }
        key.update(m.amplification.unwrap_or_default());
        key.update(format!("{:?} {:?} {:?}", m.layout, m.amplification.map(<[u8]>::len), m.amplification_layout).as_bytes());
    }
    *key.finalize().as_bytes()
}

/// What a compiler crash is remembered by: the stages' DXIL and the converter target their
/// libraries were made for (#766). Without a converter target the key is the DXIL's alone, as
/// before, so default runs keep what earlier runs remembered.
fn crash_key(d: &RenderPipelineDesc<'_>, target: Option<&str>) -> String {
    match (&d.mesh, target) {
        (Some(m), _) => mesh_crash_key(d, m, target),
        (None, Some(t)) => crate::disk::key(&[d.vs, d.ps.unwrap_or_default(), t.as_bytes()]),
        (None, None) => crate::disk::key(&[d.vs, d.ps.unwrap_or_default()]),
    }
}

/// [`crash_key`] of one mesh stage: each pass of a split mesh program is compiled, and
/// remembered, by itself.
fn mesh_crash_key(d: &RenderPipelineDesc<'_>, m: &MeshPipelineDesc<'_>, target: Option<&str>) -> String {
    match target {
        Some(t) => crate::disk::key(&[m.mesh, m.amplification.unwrap_or_default(), d.ps.unwrap_or_default(), t.as_bytes()]),
        None => crate::disk::key(&[m.mesh, m.amplification.unwrap_or_default(), d.ps.unwrap_or_default()]),
    }
}


/// Collects non-pool `MTLAllocation` pointers for `MTL4` sticky `extra_set` (plus rare one-off
/// uncached scratch in `transient_ptrs`) AND retains every allocation, view, pipeline, and
/// residency set until GPU completion (Metal 4 is non-retaining).
pub(crate) struct Mtl4TransientCollector {
    extra_allocs: Vec<crate::mtl4::ExtraAlloc>,
    transient_ptrs: Vec<NonNull<ProtocolObject<dyn MTLAllocation>>>,
    retained: Vec<Retained<AnyObject>>,
    seen_extra: FastSet<usize>,
    seen_transient: FastSet<usize>,
    seen_retained: FastSet<usize>,
}

impl Default for Mtl4TransientCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl Mtl4TransientCollector {
    pub(crate) fn new() -> Self {
        Self {
            extra_allocs: Vec::new(),
            transient_ptrs: Vec::new(),
            retained: Vec::new(),
            seen_extra: FastSet::default(),
            seen_transient: FastSet::default(),
            seen_retained: FastSet::default(),
        }
    }

    /// Clear reusable scratch containers ONLY AFTER `extra_allocs` has been committed to
    /// `Mtl4ExtraResidency`, `transient_ptrs` copied into `OpenBatch`, and `retained` moved out
    /// into `retain_drain_for_active_slot` (never drops retained handles early!).
    pub(crate) fn clear_scratch(&mut self) {
        debug_assert!(
            self.retained.is_empty(),
            "retained handles must be moved into retain_drain_for_active_slot before clearing scratch"
        );
        self.extra_allocs.clear();
        self.transient_ptrs.clear();
        self.seen_extra.clear();
        self.seen_transient.clear();
        self.seen_retained.clear();
    }

    #[cfg(test)]
    pub(crate) fn extra_allocs(&self) -> &[crate::mtl4::ExtraAlloc] {
        &self.extra_allocs
    }

    #[cfg(test)]
    pub(crate) fn extra_allocs_len(&self) -> usize {
        self.extra_allocs.len()
    }

    #[cfg(test)]
    pub(crate) fn retained_len(&self) -> usize {
        self.retained.len()
    }

    fn retain_obj<T: Message>(&mut self, obj: &Retained<T>) {
        let key = Retained::as_ptr(obj) as *const () as usize;
        if self.seen_retained.insert(key) {
            // SAFETY: every objc2 `Message` object is an `AnyObject`.
            self.retained.push(unsafe { Retained::cast_unchecked(obj.clone()) });
        }
    }

    fn push_alloc<T: Message>(
        &mut self,
        alloc: &ProtocolObject<dyn MTLAllocation>,
        obj: &Retained<T>,
        alive: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) {
        let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
        if self.seen_extra.insert(key) {
            // SAFETY: every objc2 `Message` object is an `AnyObject`.
            let any: Retained<AnyObject> = unsafe { Retained::cast_unchecked(obj.clone()) };
            self.extra_allocs.push((NonNull::from(alloc), any, alive));
        }
        self.retain_obj(obj);
    }

    fn push_transient_alloc<T: Message>(
        &mut self,
        alloc: &ProtocolObject<dyn MTLAllocation>,
        obj: &Retained<T>,
    ) {
        let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
        if self.seen_transient.insert(key) {
            self.transient_ptrs.push(NonNull::from(alloc));
        }
        self.retain_obj(obj);
    }

    fn push_buf(&mut self, b: &Buffer, extra_ids: &FastSet<usize>) {
        if !b.is_resident() {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*b.buf);
            let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
            if !extra_ids.contains(&key) {
                self.push_alloc(alloc, &b.buf, b.alive.live_flag());
            }
        }
    }

    pub(crate) fn push_tex(
        &mut self,
        t: &Texture,
        pool_set_ids: &FastSet<usize>,
        extra_ids: &FastSet<usize>,
    ) {
        let tex_ptr = Retained::as_ptr(&t.tex) as *const () as usize;
        if t.root_ptr != 0 && extra_ids.contains(&t.root_ptr) {
            // Root texture is already resident and retained in `extra_set`/`extra_retained`.
            // Only retain `t.tex` when it is a distinct child view (Metal 4 encoders do not retain views).
            if tex_ptr != t.root_ptr {
                self.retain_obj(&t.tex);
            }
            return;
        }
        if !extra_ids.contains(&tex_ptr) {
            self.retain_obj(&t.tex);
        }
        if t.meta.is_heap_placed
            && let Some(h) = MTLResource::heap(&*t.tex)
        {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*h);
            let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
            if !extra_ids.contains(&key) {
                self.push_alloc(alloc, &h, None);
            }
            return;
        }
        if t.meta.is_buffer {
            if let Some(b) = t.tex.buffer() {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*b);
                let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
                if !pool_set_ids.contains(&key) && !extra_ids.contains(&key) {
                    self.push_alloc(alloc, &b, None);
                }
            }
            return;
        }
        if !t.meta.has_parent {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*t.tex);
            let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
            if !extra_ids.contains(&key) {
                self.push_alloc(alloc, &t.tex, t.alive.live_flag());
            }
            return;
        }
        let mut root = t.tex.clone();
        while let Some(p) = root.parentTexture() {
            root = p;
        }
        let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*root);
        let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
        if !extra_ids.contains(&key) {
            self.push_alloc(alloc, &root, t.alive.live_flag());
        }
    }

    fn push_static_samplers(&mut self, ss: Option<&StaticSamplers>, extra_ids: &FastSet<usize>) {
        if let Some(table) = StaticSamplers::table(ss) {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(table);
            let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
            if !extra_ids.contains(&key) && self.seen_extra.insert(key) {
                let a: Retained<ProtocolObject<dyn MTLAllocation>> = alloc.retain();
                let ptr = NonNull::from(&*a);
                // SAFETY: `MTLAllocation` protocol object is an `AnyObject`.
                let any: Retained<AnyObject> = unsafe { Retained::cast_unchecked(a) };
                self.extra_allocs.push((ptr, any.clone(), None));
                if self.seen_retained.insert(key) {
                    self.retained.push(any);
                }
            }
        }
    }
}

/// `BAREMETAL_TBDR_LOAD_ELIDE=1` (default off): replace a color `Load` with a forwarded `Clear`
/// when an earlier clear in this submission is still proven to be the attachment's untouched contents.
fn mtl4_tbdr_load_elide_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_TBDR_LOAD_ELIDE").as_deref() == Ok("1"))
}

const MTL4_CLEARED_COLOR_CAP: usize = 16;

/// Fail-closed TBDR color clear tracker for Metal 4 (mirrors `parallel_submit::ClearedColorTracker`).
#[derive(Default)]
struct Mtl4ClearedColorTracker {
    /// `(tex_ptr, root_ptr, target_layers, clear_color)`.
    entries: Vec<(usize, usize, u32, [f64; 4])>,
}

impl Mtl4ClearedColorTracker {
    #[inline]
    fn tex_key(tex: &Texture) -> usize {
        Retained::as_ptr(&tex.tex) as *const () as usize
    }

    #[inline]
    fn root_key(tex: &Texture) -> usize {
        if tex.root_ptr != 0 {
            tex.root_ptr
        } else {
            Self::tex_key(tex)
        }
    }

    fn record_clear(&mut self, tex: &Texture, color: [f64; 4]) {
        self.invalidate_root(tex);
        if self.entries.len() >= MTL4_CLEARED_COLOR_CAP {
            self.entries.clear();
        }
        self.entries.push((
            Self::tex_key(tex),
            Self::root_key(tex),
            tex.target_layers as u32,
            color,
        ));
    }

    fn invalidate_root(&mut self, tex: &Texture) {
        let root = Self::root_key(tex);
        self.entries.retain(|(_, r, _, _)| *r != root);
    }

    fn clear_all(&mut self) {
        self.entries.clear();
    }

    fn lookup(&self, tex: &Texture) -> Option<[f64; 4]> {
        let key = Self::tex_key(tex);
        let layers = tex.target_layers as u32;
        self.entries
            .iter()
            .find(|(t, _, l, _)| *t == key && *l == layers)
            .map(|(_, _, _, c)| *c)
    }

    fn plan_elide_clears(
        &self,
        rp: &RenderPass<'_, Metal>,
        passes: &[Pass<'_, Metal>],
        folded_idxs: &[usize],
    ) -> [Option<[f64; 4]>; 8] {
        let mut elide = [None; 8];
        if rp.draws.is_empty() {
            return elide;
        }
        for (i, c) in rp.color.iter().enumerate().take(8) {
            if c.clear.is_some() {
                continue;
            }
            let p = Self::tex_key(c.texture);
            let covered_by_fold = folded_idxs.iter().any(|&ci| {
                matches!(&passes[ci], Pass::Render(clear) if clear.color.iter().any(|cc| cc.clear.is_some() && Self::tex_key(cc.texture) == p))
            });
            if covered_by_fold {
                continue;
            }
            if let Some(val) = self.lookup(c.texture) {
                elide[i] = Some(val);
            }
        }
        elide
    }

    fn after_render(
        &mut self,
        rp: &RenderPass<'_, Metal>,
        passes: &[Pass<'_, Metal>],
        folded_idxs: &[usize],
    ) {
        if rp.draws.is_empty() {
            for c in &rp.color {
                if let Some(val) = c.clear {
                    self.record_clear(c.texture, val);
                }
            }
            for &ci in folded_idxs {
                if let Pass::Render(clear) = &passes[ci] {
                    for c in &clear.color {
                        if let Some(val) = c.clear {
                            self.record_clear(c.texture, val);
                        }
                    }
                }
            }
            return;
        }
        if parallel_submit::render_pass_writes_uav(rp) {
            self.clear_all();
            return;
        }
        for c in &rp.color {
            self.invalidate_root(c.texture);
        }
        for &ci in folded_idxs {
            if let Pass::Render(clear) = &passes[ci] {
                for c in &clear.color {
                    self.invalidate_root(c.texture);
                }
            }
        }
    }
}

fn mtl4_compute_dispatches_may_write_textures(
    dispatches: &[crate::backend::Dispatch<'_, Metal>],
) -> bool {
    dispatches.iter().any(|d| {
        let a = &d.heap_access;
        a.writes_textures || a.unbounded_texture_writes() || (!a.buffer_only && !a.ranges_complete)
    })
}

/// Pack a validated `plan_coalesced_clear_only` run (`start..run_end`) into one synthetic
/// 0-draw multi-attachment `RenderPass` (never merges passes with draws).
fn pack_coalesced_clear_only_mtl4<'a>(
    passes: &'a [Pass<'a, Metal>],
    start: usize,
    run_end: usize,
) -> RenderPass<'a, Metal> {
    let mut colors: Vec<ColorTarget<'a, Metal>> = Vec::new();
    let mut depth: Option<DepthTarget<'a, Metal>> = None;
    for pass in &passes[start..run_end] {
        let Pass::Render(rp) = pass else { continue };
        for c in &rp.color {
            let Some(v) = c.clear else { continue };
            let ptr = Retained::as_ptr(&c.texture.tex) as *const () as usize;
            if let Some(slot) = colors
                .iter_mut()
                .find(|e| Retained::as_ptr(&e.texture.tex) as *const () as usize == ptr)
            {
                slot.clear = Some(v);
            } else {
                colors.push(ColorTarget {
                    texture: c.texture,
                    clear: Some(v),
                });
            }
        }
        if let Some(d) = &rp.depth {
            match depth.as_mut() {
                Some(have) => {
                    if d.clear.is_some() {
                        have.clear = d.clear;
                    }
                    if d.clear_stencil.is_some() {
                        have.clear_stencil = d.clear_stencil;
                    }
                }
                None => {
                    depth = Some(DepthTarget {
                        texture: d.texture,
                        clear: d.clear,
                        clear_stencil: d.clear_stencil,
                    });
                }
            }
        }
    }
    RenderPass {
        color: colors,
        depth,
        draws: Vec::new(),
        barrier_before: false,
        discard_color_mask: 0,
        discard_depth: false,
    }
}

/// True if the first active dispatch (or any skipped empty dispatch before it) carries `Aliasing`.
fn first_compute_needs_aliasing(dispatches: &[crate::backend::Dispatch<'_, Metal>]) -> bool {
    for d in dispatches {
        if d.barrier_before == crate::backend::BarrierBefore::Aliasing {
            return true;
        }
        if d.indirect.is_some() || !d.groups.contains(&0) {
            return false;
        }
    }
    false
}

/// Pure-Rust fail-closed attachment validator matching the two `Err` branches of
/// [`prepare_mtl4_render_pass_desc`] (zero ObjC calls, zero allocations) so invalid render
/// passes still fall back to Metal 3 on `TITLE` before async handoff.
fn validate_mtl4_render_pass_attachments(rp: &RenderPass<'_, Metal>) -> Result<(), &'static str> {
    let mut samples: Option<usize> = None;
    let mut max_layers: usize = 1;
    let mut min_layers: usize = usize::MAX;
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.as_ref().map(|d| d.texture))
    {
        let n = t.meta.sample_count;
        if let Some(want) = samples
            && want != n
        {
            return Err("prepare_render_pass_desc");
        }
        samples = Some(n);
        max_layers = max_layers.max(t.target_layers);
        min_layers = min_layers.min(t.target_layers);
    }
    if max_layers > 1 && min_layers != max_layers {
        return Err("prepare_render_pass_desc");
    }
    Ok(())
}

/// True when at least one draw in `rp` will actually be encoded by [`encode_render_draws_mtl4`]
/// (exact mirror of its static skip checks; fails closed on the `Rectangles` non-arrays error path).
fn mtl4_render_pass_has_effective_draw(rp: &RenderPass<'_, Metal>) -> bool {
    if rp.draws.is_empty() {
        return false;
    }
    let targetless = rp.color.is_empty() && rp.depth.is_none();
    let (tw, th) = if targetless {
        const LARGEST: f32 = 16384.0;
        let Some(extent) = rp
            .draws
            .iter()
            .filter(|d| d.pipeline.targetless)
            .filter_map(|d| d.state.viewport)
            .filter(|v| v.width > 0.0 && v.height > 0.0 && v.x >= 0.0 && v.y >= 0.0)
            .map(|v| ((v.x + v.width).min(LARGEST).ceil() as usize, (v.y + v.height).min(LARGEST).ceil() as usize))
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
        else {
            return false;
        };
        extent
    } else {
        rp.color
            .iter()
            .map(|c| c.texture)
            .chain(rp.depth.as_ref().map(|d| d.texture))
            .fold((usize::MAX, usize::MAX), |sz, t| (sz.0.min(t.meta.width), sz.1.min(t.meta.height)))
    };
    rp.draws.iter().any(|d| {
        let stage_ok = matches!(
            (d.pipeline.mesh.is_some(), d.call),
            (true, DrawCall::Mesh { .. })
                | (false, DrawCall::Arrays { .. } | DrawCall::Indexed { .. } | DrawCall::Rects | DrawCall::InstancedRect)
        );
        if !stage_ok || (d.indirect.is_none() && empty_draw(&d.call)) || d.pipeline.targetless != targetless {
            return false;
        }
        if d.topology == Topology::Rectangles && !matches!(d.call, DrawCall::Arrays { .. }) {
            return true;
        }
        if d.pipeline.cull.is_none()
            || d.state.viewport.is_some_and(|v| v.width <= 0.0 || v.height <= 0.0)
        {
            return false;
        }
        match d.state.scissor {
            Some(s) => {
                let [l, t, r, b] = clamped_scissor(s, (tw, th));
                r.saturating_sub(l) > 0 && b.saturating_sub(t) > 0
            }
            None => tw > 0 && th > 0,
        }
    })
}

/// Build all `PreparedRender` entries (`store_elide::plan`, `plan_dead_clear_only`, clear-folding,
/// `Mtl4ClearedColorTracker`, and `MTL4RenderPassDescriptor` creation) for `passes`.
/// Runs on the async `metal-async-encode` worker when `can_async` is true (keeping ~150 ObjC
/// descriptor allocations + `store_elide` texture queries completely off `TITLE`).
pub(super) fn build_mtl4_prepared_renders(
    dev: &ProtocolObject<dyn MTLDevice>,
    passes: &[Pass<'_, Metal>],
) -> Result<Vec<Option<PreparedRender>>, ()> {
    if !passes.iter().any(|p| matches!(p, Pass::Render(_))) {
        return Ok(Vec::new());
    }
    let allow_elide = parallel_submit::adjacent_clear_dontcare_enabled()
        || parallel_submit::cross_gap_store_elide_enabled();
    let elides = if allow_elide {
        store_elide::plan(passes)
    } else {
        Vec::new()
    };
    let dead_clear_only = parallel_submit::plan_dead_clear_only(passes, 0, passes.len());
    let fold_clears_on = parallel_submit::clear_fold_enabled();
    let mut folded_away: Vec<bool> = Vec::new();
    let mut folded_into: Vec<Vec<usize>> = Vec::new();
    if fold_clears_on {
        folded_away.resize(passes.len(), false);
        folded_into.resize_with(passes.len(), Vec::new);
        let mut pending_clears: Vec<usize> = Vec::new();
        for n in 0..passes.len() {
            if dead_clear_only.get(n).copied().unwrap_or(false) {
                continue;
            }
            if let Pass::Render(rp) = &passes[n] {
                if parallel_submit::is_clear_only_render(rp)
                    && let Some((fold_start, _)) =
                        parallel_submit::plan_multi_clear_fold(passes, n, passes.len())
                    && fold_start == n
                {
                    folded_away[n] = true;
                    pending_clears.push(n);
                    continue;
                }
                if !pending_clears.is_empty()
                    && !parallel_submit::is_noop_empty_render_pass(
                        rp.draws.len(),
                        rp.color.iter().any(|c| c.clear.is_some()),
                        rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
                        rp.depth
                            .as_ref()
                            .is_some_and(|d| d.clear_stencil.is_some()),
                        false,
                    )
                {
                    let mut taken = Vec::new();
                    pending_clears.retain(|&ci| {
                        if let Pass::Render(c) = &passes[ci]
                            && parallel_submit::clear_fold_compatible(c, rp)
                        {
                            taken.push(ci);
                            false
                        } else {
                            true
                        }
                    });
                    if !taken.is_empty() {
                        folded_into[n] = taken;
                    }
                }
            }
        }
        for ci in pending_clears {
            folded_away[ci] = false;
        }
    }

    let mut prepared_renders: Vec<Option<PreparedRender>> = Vec::with_capacity(passes.len());
    let tbdr_elide = mtl4_tbdr_load_elide_enabled();
    let mut cleared_colors = Mtl4ClearedColorTracker::default();
    let mut coalesced_skip: Vec<bool> = vec![false; passes.len()];
    for (pass_idx, pass) in passes.iter().enumerate() {
        match pass {
            Pass::Compute(dispatches) => {
                if tbdr_elide && mtl4_compute_dispatches_may_write_textures(dispatches) {
                    cleared_colors.clear_all();
                }
                prepared_renders.push(None);
            }
            Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Upscale(_) => {
                if tbdr_elide {
                    cleared_colors.clear_all();
                }
                prepared_renders.push(None);
            }
            Pass::Render(rp) => {
                if coalesced_skip[pass_idx] {
                    prepared_renders.push(None);
                    continue;
                }
                let folded_idxs = folded_into.get(pass_idx).map(Vec::as_slice).unwrap_or(&[]);
                let any_color_clear = rp.color.iter().any(|c| c.clear.is_some());
                let any_depth_clear = rp.depth.as_ref().is_some_and(|d| d.clear.is_some());
                let any_stencil_clear = rp.depth.as_ref().is_some_and(|d| d.clear_stencil.is_some());
                let is_noop = folded_idxs.is_empty()
                    && !any_color_clear
                    && !any_depth_clear
                    && !any_stencil_clear
                    && parallel_submit::is_noop_empty_render_pass(
                        usize::from(mtl4_render_pass_has_effective_draw(rp)),
                        false,
                        false,
                        false,
                        false,
                    );
                if is_noop
                    || dead_clear_only.get(pass_idx).copied().unwrap_or(false)
                    || folded_away.get(pass_idx).copied().unwrap_or(false)
                {
                    prepared_renders.push(None);
                    continue;
                }
                // Coalesce consecutive orphan same-geometry clear-only (0-draw) render passes
                // into ONE multi-attachment encoder (never merges passes with draws).
                if fold_clears_on
                    && folded_idxs.is_empty()
                    && parallel_submit::is_clear_only_render(rp)
                {
                    let mut coalesce_end = passes.len();
                    for k in (pass_idx + 1)..passes.len() {
                        if dead_clear_only.get(k).copied().unwrap_or(false)
                            || folded_away.get(k).copied().unwrap_or(false)
                        {
                            coalesce_end = k;
                            break;
                        }
                    }
                    if let Some(run_end) =
                        parallel_submit::plan_coalesced_clear_only(passes, pass_idx, coalesce_end)
                    {
                        let packed = pack_coalesced_clear_only_mtl4(passes, pass_idx, run_end);
                        match prepare_mtl4_render_pass_desc(
                            dev,
                            &packed,
                            store_elide::StoreElide::default(),
                            &[None; 8],
                        ) {
                            Ok(Some(prep)) => {
                                if tbdr_elide {
                                    for c in &packed.color {
                                        if let Some(val) = c.clear {
                                            cleared_colors.record_clear(c.texture, val);
                                        }
                                    }
                                }
                                for k in (pass_idx + 1)..run_end {
                                    coalesced_skip[k] = true;
                                }
                                prepared_renders.push(Some(prep));
                                continue;
                            }
                            Ok(None) => {
                                for k in (pass_idx + 1)..run_end {
                                    coalesced_skip[k] = true;
                                }
                                prepared_renders.push(None);
                                continue;
                            }
                            Err(_) => return Err(()),
                        }
                    }
                }
                let elide = elides.get(pass_idx).copied().unwrap_or_default();
                let elide_clears = if tbdr_elide {
                    cleared_colors.plan_elide_clears(rp, passes, folded_idxs)
                } else {
                    [None; 8]
                };
                match prepare_mtl4_render_pass_desc(dev, rp, elide, &elide_clears) {
                    Ok(Some(mut prep)) => {
                        for &ci in folded_idxs {
                            if let Pass::Render(clear) = &passes[ci] {
                                apply_folded_clear_mtl4(&mut prep, clear, rp);
                            }
                        }
                        if tbdr_elide {
                            cleared_colors.after_render(rp, passes, folded_idxs);
                        }
                        prepared_renders.push(Some(prep));
                    }
                    Ok(None) => prepared_renders.push(None),
                    Err(_) => return Err(()),
                }
            }
            _ => {
                prepared_renders.push(None);
            }
        }
    }
    Ok(prepared_renders)
}

/// Build a plain-Rust `PreparedRender` matching `prepare_render_pass_desc` + `store_elide` + `tbdr_load_elide`,
/// applied onto `Mtl4QueueInner`'s single pooled `MTL4RenderPassDescriptor` right before `open_render_encoder`.
fn prepare_mtl4_render_pass_desc(
    dev: &ProtocolObject<dyn MTLDevice>,
    rp: &RenderPass<'_, Metal>,
    elide: store_elide::StoreElide,
    elide_clears: &[Option<[f64; 4]>; 8],
) -> Result<Option<PreparedRender>, String> {
    let mut samples = None;
    let mut rt_size = (usize::MAX, usize::MAX);
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.as_ref().map(|d| d.texture))
    {
        let n = t.meta.sample_count;
        if let Some(want) = samples
            && want != n
        {
            return Err(format!(
                "render targets of different sample counts: {want} and {n}"
            ));
        }
        samples = Some(n);
        rt_size = (rt_size.0.min(t.meta.width), rt_size.1.min(t.meta.height));
    }
    let targetless = rp.color.is_empty() && rp.depth.is_none();
    let mut targetless_sample_count = 1usize;
    if targetless {
        const LARGEST: f32 = 16384.0;
        let extent = rp
            .draws
            .iter()
            .filter(|d| d.pipeline.targetless)
            .filter_map(|d| d.state.viewport)
            .filter(|v| v.width > 0.0 && v.height > 0.0 && v.x >= 0.0 && v.y >= 0.0)
            .map(|v| {
                (
                    (v.x + v.width).min(LARGEST).ceil() as usize,
                    (v.y + v.height).min(LARGEST).ceil() as usize,
                )
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
        let Some(extent) = extent else {
            return Ok(None);
        };
        rt_size = extent;
        targetless_sample_count = targetless_pass_sample_count(dev, rp, &[], rt_size);
    }
    let attachments = || {
        rp.color
            .iter()
            .map(|c| c.texture)
            .chain(rp.depth.iter().map(|d| d.texture))
    };
    let layers = attachments().map(|t| t.target_layers).max().unwrap_or(1);
    if layers > 1 && attachments().any(|t| t.target_layers != layers) {
        return Err("layered render attachments have different slice counts".into());
    }
    static DISCARD_DONTCARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let discard_on = *DISCARD_DONTCARE
        .get_or_init(|| std::env::var("BAREMETAL_DISCARD_DONTCARE").ok().as_deref() == Some("1"));
    let allow_elide = parallel_submit::adjacent_clear_dontcare_enabled()
        || parallel_submit::cross_gap_store_elide_enabled();
    let kill_color_mask = if allow_elide { elide.color_mask() } else { 0 };
    let mut colors: [Option<PreparedColorAttachment>; 8] = Default::default();
    let color_count = rp.color.len().min(8) as u8;
    for (i, c) in rp.color.iter().enumerate().take(8) {
        let store_action = if (kill_color_mask & (1u8 << i)) != 0 {
            MTLStoreAction::DontCare
        } else {
            MTLStoreAction::Store
        };
        let (load_action, clear_color) =
            match c.clear.or_else(|| elide_clears.get(i).copied().flatten()) {
                Some(v) => (
                    MTLLoadAction::Clear,
                    parallel_submit::clamp_clear_color(c.texture.meta.mtl_format, v),
                ),
                None if discard_on && (rp.discard_color_mask & (1u8 << i)) != 0 => (
                    MTLLoadAction::DontCare,
                    MTLClearColor {
                        red: 0.0,
                        green: 0.0,
                        blue: 0.0,
                        alpha: 0.0,
                    },
                ),
                None => (
                    MTLLoadAction::Load,
                    MTLClearColor {
                        red: 0.0,
                        green: 0.0,
                        blue: 0.0,
                        alpha: 0.0,
                    },
                ),
            };
        colors[i] = Some(PreparedColorAttachment {
            texture: SendRetained(c.texture.tex.clone()),
            load_action,
            clear_color,
            store_action,
        });
    }
    let mut depth = None;
    let mut stencil = None;
    if let Some(dp) = &rp.depth {
        let store_action = if allow_elide && elide.depth {
            MTLStoreAction::DontCare
        } else {
            MTLStoreAction::Store
        };
        let (load_action, clear_depth) = match dp.clear {
            Some(v) => (MTLLoadAction::Clear, v as f64),
            None if discard_on && rp.discard_depth => (MTLLoadAction::DontCare, 1.0),
            None => (MTLLoadAction::Load, 1.0),
        };
        depth = Some(PreparedDepthAttachment {
            texture: SendRetained(dp.texture.tex.clone()),
            load_action,
            clear_depth,
            store_action,
        });
        if dp.texture.meta.mtl_format == MTLPixelFormat::Depth32Float_Stencil8 {
            let store_action = if allow_elide && elide.stencil {
                MTLStoreAction::DontCare
            } else {
                MTLStoreAction::Store
            };
            let (load_action, clear_stencil) = match dp.clear_stencil {
                Some(v) => (MTLLoadAction::Clear, u32::from(v)),
                None if discard_on && rp.discard_depth => (MTLLoadAction::DontCare, 0),
                None => (MTLLoadAction::Load, 0),
            };
            stencil = Some(PreparedStencilAttachment {
                texture: SendRetained(dp.texture.tex.clone()),
                load_action,
                clear_stencil,
                store_action,
            });
        }
    }
    let targetless_1x = targetless && targetless_sample_count == 1;
    Ok(Some(PreparedRender {
        colors,
        color_count,
        depth,
        stencil,
        layers,
        default_raster_sample_count: targetless_sample_count,
        rt_size,
        targetless,
        targetless_1x,
    }))
}

fn apply_folded_clear_mtl4(
    prep: &mut PreparedRender,
    clear: &RenderPass<'_, Metal>,
    rp: &RenderPass<'_, Metal>,
) {
    for c in &clear.color {
        let Some(v) = c.clear else { continue };
        for (i, n) in rp.color.iter().enumerate().take(8) {
            if n.clear.is_none()
                && same_attachment_tex(n.texture, c.texture)
                && n.texture.target_layers == c.texture.target_layers
                && let Some(slot) = prep.colors[i].as_mut()
            {
                slot.load_action = MTLLoadAction::Clear;
                slot.clear_color = parallel_submit::clamp_clear_color(n.texture.meta.mtl_format, v);
            }
        }
    }
    if let (Some(cd), Some(nd)) = (&clear.depth, &rp.depth)
        && same_attachment_tex(cd.texture, nd.texture)
        && cd.texture.target_layers == nd.texture.target_layers
    {
        if let Some(v) = cd.clear
            && nd.clear.is_none()
            && let Some(da) = prep.depth.as_mut()
        {
            da.load_action = MTLLoadAction::Clear;
            da.clear_depth = f64::from(v);
        }
        if let Some(v) = cd.clear_stencil
            && nd.clear_stencil.is_none()
            && nd.texture.meta.mtl_format == MTLPixelFormat::Depth32Float_Stencil8
            && let Some(sa) = prep.stencil.as_mut()
        {
            sa.load_action = MTLLoadAction::Clear;
            sa.clear_stencil = u32::from(v);
        }
    }
}

#[inline]
fn pod_bytes<T>(v: &T) -> &[u8] {
    // SAFETY: POD uniform/draw-argument struct read as raw bytes for TLAB copy.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of_val(v)) }
}

fn conservative_repeat_mtl4(
    renc: *mut std::ffi::c_void,
    sent: &mut SentRender,
    base: MTLViewport,
    pipeline: &RenderPipeline,
    mut emit: impl FnMut(*mut std::ffi::c_void, &mut SentRender),
) {
    if !uses_conservative_emulation(pipeline)
        || !conservative_viewport_ok(base.width, base.height, conservative_max_dim())
    {
        return;
    }
    for &(dx, dy) in conservative_offsets() {
        let mut shifted = base;
        shifted.originX = base.originX + dx as f64;
        shifted.originY = base.originY + dy as f64;
        crate::mtl4::Mtl4Queue::renc_set_viewport(renc, shifted);
        sent.viewport = Some(shifted);
        emit(renc, sent);
    }
    crate::mtl4::Mtl4Queue::renc_set_viewport(renc, base);
    sent.viewport = Some(base);
}

/// Cap on hoisted indirect gate records across one Metal 4 consecutive `Pass::Render` run
/// (8192 × 40 B = 320 KiB, well inside TLAB).
const MTL4_RENDER_GATE_HOIST_MAX_RECORDS: usize = compute_hazards::GATE_HOIST_MAX_RECORDS;

/// Pre-encoded indirect gate slice for one `Pass::Render` inside an active Metal 4 hoisted run.
struct HoistedRenderGateSlice {
    gates: Vec<Option<usize>>,
    /// Base GPU address of this pass's `record_count` output slots (`0` when `record_count == 0`).
    out_gpu_slice: u64,
    record_count: usize,
    /// True ONLY for passes strictly after the hoist run's start (`pass_idx > run_start`) whose
    /// indirect args were encoded by `run_start`'s gate batch.
    from_prior_hoist: bool,
}

/// Exclusive end of a consecutive `Pass::Render` run starting at `start` that may share ONE
/// hoisted Metal 4 `gates_pso` compute encoder.
///
/// Stops:
/// - BEFORE any non-`Pass::Render` pass,
/// - BEFORE any `k > start` with `rp.barrier_before`,
/// - AFTER the first pass in the run where `parallel_submit::render_pass_writes_uav(rp)` is true
///   (that pass's own indirect args are still read before any render pass in the run executes,
///   while no later pass can hoist past its UAV write).
pub(crate) fn mtl4_render_gate_hoist_run_end(
    passes: &[Pass<'_, Metal>],
    start: usize,
) -> usize {
    if start >= passes.len() || !matches!(passes[start], Pass::Render(_)) {
        return start;
    }
    let mut end = start + 1;
    // Start pass may write a UAV: its own indirect args can still hoist into this batch because
    // no earlier pass in the run wrote a UAV, but nothing after it may hoist past it.
    if matches!(&passes[start], Pass::Render(rp) if parallel_submit::render_pass_writes_uav(rp)) {
        return end;
    }
    while end < passes.len() {
        match &passes[end] {
            Pass::Render(rp) => {
                if rp.barrier_before {
                    break;
                }
                end += 1;
                if parallel_submit::render_pass_writes_uav(rp) {
                    break;
                }
            }
            _ => break,
        }
    }
    end
}

#[cfg(test)]
static MTL4_DISJOINT_RENDER_DEFERS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn mtl4_disjoint_render_defers() -> u64 {
    MTL4_DISJOINT_RENDER_DEFERS.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn render_pass_has_attachments(rp: &RenderPass<'_, Metal>) -> bool {
    !rp.color.is_empty() || rp.depth.is_some()
}

fn render_pass_has_aliasable_attachment(rp: &RenderPass<'_, Metal>) -> bool {
    let aliasable = |t: &Texture| t.meta.is_buffer || t.meta.is_heap_placed;
    rp.color.iter().any(|c| aliasable(c.texture))
        || rp.depth.as_ref().is_some_and(|d| aliasable(d.texture))
}

fn render_pass_overlaps_roots(rp: &RenderPass<'_, Metal>, roots: &[usize]) -> bool {
    rp.color
        .iter()
        .any(|c| roots.contains(&attachment_key(c.texture).0))
        || rp
            .depth
            .as_ref()
            .is_some_and(|d| roots.contains(&attachment_key(d.texture).0))
}

fn record_render_pass_roots(rp: &RenderPass<'_, Metal>, roots: &mut Vec<usize>) {
    for c in &rp.color {
        let root = attachment_key(c.texture).0;
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    if let Some(d) = &rp.depth {
        let root = attachment_key(d.texture).0;
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_render_gates_mtl4(
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    batch: &mut crate::mtl4::OpenBatch,
    gates_pso: Option<&ProtocolObject<dyn MTLComputePipelineState>>,
    records: &[GateRecord<'_>],
    gate_table_bytes: &mut Vec<u8>,
    gate_records_count: &mut u64,
    gate_dispatches_count: &mut u64,
) -> Result<Option<u64>, ()> {
    if records.is_empty() {
        return Ok(None);
    }
    let pso = gates_pso.ok_or(())?;
    let (cenc, _) = ensure_compute_enc_mtl4(mtl4, batch, crate::mtl4::STAGE_DISPATCH, false)?;
    let out_gpu = encode_render_gates_mtl4(mtl4, cenc, pso, records, gate_table_bytes)?;
    batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
    batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
    batch.cb_last_stages |= crate::mtl4::STAGE_DISPATCH;
    *gate_records_count += records.len() as u64;
    *gate_dispatches_count += 1;
    Ok(Some(out_gpu))
}

fn encode_render_gates_mtl4(
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    cenc: *mut std::ffi::c_void,
    gates_pso: &ProtocolObject<dyn MTLComputePipelineState>,
    records: &[GateRecord<'_>],
    gate_table_bytes: &mut Vec<u8>,
) -> Result<u64, ()> {
    if records.iter().any(|r| r.words as usize * 8 > GATE_STRIDE) {
        return Err(());
    }
    gate_table_bytes.clear();
    gate_table_bytes.reserve(records.len() * GATE_STRIDE);
    for r in records {
        let counted = u32::from(r.count.is_some());
        let (cnt_buf, cnt_at, idx) = r.count.unwrap_or((r.record.0, r.record.1, 0));
        gate_table_bytes.extend(cnt_buf.gpu_address_at(cnt_at).to_le_bytes());
        gate_table_bytes.extend(r.record.0.gpu_address_at(r.record.1).to_le_bytes());
        for w in [idx, r.words, counted, r.kind, r.pipe, r.extra] {
            gate_table_bytes.extend(w.to_le_bytes());
        }
    }
    let tbl_gpu = mtl4.tlab_copy_or_overflow(gate_table_bytes).ok_or(())?;
    let out_bytes = records.len().checked_mul(GATE_STRIDE).ok_or(())?;
    let (out_gpu, _) = mtl4.tlab_alloc_or_overflow(out_bytes).ok_or(())?;
    let trace_words: [u32; 4] = [0, 0, records.len() as u32, 0];
    let trace_gpu = mtl4
        .tlab_copy_or_overflow(pod_bytes(&trace_words))
        .ok_or(())?;
    let args = mtl4.args_raw();
    crate::mtl4::Mtl4Queue::set_pipeline(cenc, gates_pso);
    crate::mtl4::Mtl4Queue::arg_set_address(args, tbl_gpu, 20);
    crate::mtl4::Mtl4Queue::arg_set_address(args, out_gpu, 22);
    crate::mtl4::Mtl4Queue::arg_set_address(args, trace_gpu, 24);
    crate::mtl4::Mtl4Queue::arg_set_address(args, out_gpu, 25);
    crate::mtl4::Mtl4Queue::set_argument_table(cenc, args);
    let width = records.len().min(64);
    crate::mtl4::Mtl4Queue::dispatch_direct(
        cenc,
        [records.len().div_ceil(width), 1, 1],
        [width, 1, 1],
    );
    Ok(out_gpu)
}

#[allow(clippy::too_many_arguments)]
fn encode_render_draws_mtl4(
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    renc: *mut std::ffi::c_void,
    draws: &[Draw<'_, Metal>],
    gates: &[Option<usize>],
    gated_gpu: Option<u64>,
    default_depth: &ProtocolObject<dyn MTLDepthStencilState>,
    rt_size: (usize, usize),
    targetless: bool,
    targetless_1x: bool,
    rt_ring_idx: Option<usize>,
) -> Result<usize, ()> {
    use crate::mtl4::{Mtl4Queue, StageArgCache};
    let vs_ms_args = mtl4.vs_ms_args_raw();
    let os_args = mtl4.os_args_raw();
    let fs_args = mtl4.fs_args_raw();
    let mesh_dilate_args = mtl4.mesh_dilate_args_raw();
    let mut sent = SentRender::default();
    let mut emitted_draws = 0usize;
    let mut counted_draws = 0u64;
    let mut fs_cache = StageArgCache::default();
    let mut vs_ms_cache = StageArgCache::default();
    let mut os_cache = StageArgCache::default();
    let mut fs_table_bound = false;
    let mut vs_table_bound = false;
    let mut os_table_bound = false;
    // 0 = unbound, 1 = vs_ms_args, 2 = mesh_dilate_args
    let mut mesh_table_bound = 0u8;
    let mut last_index_type: Option<u16> = None;
    let mut last_vs_draw_args: Option<u64> = None;
    let mut last_vb: [Option<u64>; 31] = [None; 31];

    for (k, d) in draws.iter().enumerate() {
        let stage_ok = matches!(
            (d.pipeline.mesh.is_some(), d.call),
            (true, DrawCall::Mesh { .. })
                | (
                    false,
                    DrawCall::Arrays { .. }
                        | DrawCall::Indexed { .. }
                        | DrawCall::Rects
                        | DrawCall::InstancedRect,
                )
        );
        if !stage_ok {
            continue;
        }
        if d.indirect.is_none() && empty_draw(&d.call) {
            continue;
        }
        if d.pipeline.targetless != targetless {
            continue;
        }
        if d.topology == Topology::Rectangles && !matches!(d.call, DrawCall::Arrays { .. }) {
            return Err(());
        }
        let Some(cull) = d.pipeline.cull else {
            continue;
        };
        let (tw, th) = rt_size;
        let viewport = match d.state.viewport {
            Some(v) if v.width <= 0.0 || v.height <= 0.0 => continue,
            Some(v) => MTLViewport {
                originX: v.x as f64,
                originY: v.y as f64,
                width: v.width as f64,
                height: v.height as f64,
                znear: v.min_depth as f64,
                zfar: v.max_depth as f64,
            },
            None => MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: tw as f64,
                height: th as f64,
                znear: 0.0,
                zfar: 1.0,
            },
        };
        let scissor = match d.state.scissor {
            Some([l, t, r, b]) => {
                let [l, t, r, b] = clamped_scissor([l, t, r, b], (tw, th));
                MTLScissorRect {
                    x: l,
                    y: t,
                    width: r.saturating_sub(l),
                    height: b.saturating_sub(t),
                }
            }
            None => MTLScissorRect {
                x: 0,
                y: 0,
                width: tw,
                height: th,
            },
        };
        if scissor.width == 0 || scissor.height == 0 {
            continue;
        }
        let gate_k = gates.get(k).copied().flatten();
        let dilate_res = plan_draw_dilate(d, viewport.width, viewport.height).and_then(|planned| {
            if matches!(
                planned.1,
                crate::conservative_dilate::DilateDrawDispatch::Indirect(_)
            ) && (gated_gpu.is_none() || gate_k.is_none())
            {
                Err(crate::conservative_dilate::DilateFallbackReason::Indirect)
            } else {
                Ok(planned)
            }
        });
        if targetless && conservative_dilate_enabled() && uses_conservative_emulation(d.pipeline) {
            match &dilate_res {
                Ok(_) => crate::conservative_dilate::record_targetless_dilate_hit(
                    viewport.width,
                    viewport.height,
                    if targetless_1x { 1 } else { 4 },
                ),
                Err(reason) => crate::conservative_dilate::record_targetless_dilate_fallback(
                    *reason,
                    viewport.width,
                    viewport.height,
                ),
            }
        }
        let dilate_plan = dilate_res.ok();
        let active_pso = match dilate_plan.as_ref() {
            Some((dilate, _, _)) => {
                if targetless_1x {
                    dilate.pso_1x.as_ref().unwrap_or(&dilate.pso)
                } else {
                    &dilate.pso
                }
            }
            None => &d.pipeline.pso,
        };
        if set_if_changed(
            &mut sent.pso,
            Retained::as_ptr(active_pso) as *const u8 as usize,
        ) {
            Mtl4Queue::renc_set_pipeline(renc, active_pso);
        }
        if set_if_changed(&mut sent.cull, cull) {
            Mtl4Queue::renc_set_cull_mode(renc, cull);
        }
        let r = &d.pipeline.raster;
        let winding = if r.front_ccw {
            MTLWinding::CounterClockwise
        } else {
            MTLWinding::Clockwise
        };
        if set_if_changed(&mut sent.winding, winding) {
            Mtl4Queue::renc_set_front_facing(renc, winding);
        }
        let fill = if r.wireframe {
            MTLTriangleFillMode::Lines
        } else {
            MTLTriangleFillMode::Fill
        };
        if set_if_changed(&mut sent.fill, fill) {
            Mtl4Queue::renc_set_triangle_fill_mode(renc, fill);
        }
        let clip = if r.depth_clip {
            MTLDepthClipMode::Clip
        } else {
            MTLDepthClipMode::Clamp
        };
        if set_if_changed(&mut sent.clip, clip) {
            Mtl4Queue::renc_set_depth_clip_mode(renc, clip);
        }
        let (bias, slope, clamp) = r.depth_bias;
        if set_if_changed(
            &mut sent.bias,
            [bias.to_bits(), slope.to_bits(), clamp.to_bits()],
        ) {
            Mtl4Queue::renc_set_depth_bias(renc, bias, slope, clamp);
        }
        let depth = match d.pipeline.depth.as_deref() {
            Some(depth) => Some(depth),
            None if sent.depth.is_some() => Some(default_depth),
            None => None,
        };
        if let Some(depth) = depth
            && set_if_changed(
                &mut sent.depth,
                std::ptr::from_ref(depth) as *const u8 as usize,
            )
        {
            Mtl4Queue::renc_set_depth_stencil_state(renc, Some(depth));
        }
        if d.pipeline.stencil && set_if_changed(&mut sent.stencil_ref, d.state.stencil_ref) {
            Mtl4Queue::renc_set_stencil_ref(renc, d.state.stencil_ref);
        }
        let blend = d.state.blend_factor;
        if set_if_changed(&mut sent.blend, blend.map(f32::to_bits)) {
            Mtl4Queue::renc_set_blend_color(renc, blend);
        }
        if set_if_changed(&mut sent.viewport, viewport) {
            Mtl4Queue::renc_set_viewport(renc, viewport);
        }
        if set_if_changed(&mut sent.scissor, scissor) {
            Mtl4Queue::renc_set_scissor(renc, scissor);
        }

        // Bind fragment root + heaps into `fs_args` (patching HW RT TLAS slot when needed).
        let res_heap_gpu = d.heaps.resource.map_or(0, |h| h.gpu_address);
        let smp_heap_gpu = d.heaps.sampler.map_or(0, |h| h.gpu_address);
        let fragment = d.fragment_root.as_ref().unwrap_or(&d.root);
        let hw_rt_off = d
            .pipeline
            .uses_hw_rt
            .then_some(d.pipeline.tlas_root_offset)
            .flatten();
        let fs_dirty = if let (Some(offset), Some(ring_idx)) = (hw_rt_off, rt_ring_idx) {
            StaticSamplers::with_args(d.pipeline.ps_static.as_ref(), &fragment.0, |frag| {
                with_root_mut_scratch(frag, offset as usize + 4, |scratch| {
                    if let Some(heap) = d.heaps.resource {
                        let base_slot = heap.count()
                            + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING)
                                * crate::bvh_metal::VRT1_HEADER_COUNT;
                        let off = offset as usize;
                        scratch[off..off + 4].copy_from_slice(&(base_slot as u32).to_le_bytes());
                    }
                    mtl4.bind_root_cached(
                        fs_args,
                        &mut fs_cache,
                        scratch,
                        res_heap_gpu,
                        smp_heap_gpu,
                    )
                })
            })
        } else {
            StaticSamplers::with_args(d.pipeline.ps_static.as_ref(), &fragment.0, |frag| {
                mtl4.bind_root_cached(fs_args, &mut fs_cache, frag, res_heap_gpu, smp_heap_gpu)
            })
        }
        .ok_or(())?;
        if fs_dirty || !fs_table_bound {
            Mtl4Queue::renc_set_argument_table(renc, fs_args, MTLRenderStages::Fragment);
            fs_table_bound = true;
        }

        // Conservative dilate path (object + mesh stages).
        if let Some((dilate, dispatch, _ib_buf)) = dilate_plan {
            let _os_dirty =
                StaticSamplers::with_args(d.pipeline.vs_static.as_ref(), &d.root.0, |root| {
                    mtl4.bind_root_cached(
                        os_args,
                        &mut os_cache,
                        root,
                        res_heap_gpu,
                        smp_heap_gpu,
                    )
                })
                .ok_or(())?;
            match dispatch {
                crate::conservative_dilate::DilateDrawDispatch::Direct(plan) => {
                    let mesh_u = crate::conservative_dilate::DilateUniforms::new(
                        viewport.width,
                        viewport.height,
                        plan.is_strip,
                        r.depth_clip,
                        cull,
                        r.front_ccw,
                        dilate.max_prims_per_mesh_tg,
                    );
                    let params_gpu = mtl4
                        .tlab_copy_or_overflow(pod_bytes(&plan.draw_params))
                        .ok_or(())?;
                    let info_gpu = mtl4
                        .tlab_copy_or_overflow(pod_bytes(&plan.draw_info))
                        .ok_or(())?;
                    let mesh_u_gpu = mtl4
                        .tlab_copy_or_overflow(pod_bytes(&mesh_u))
                        .ok_or(())?;
                    Mtl4Queue::arg_set_address(os_args, params_gpu, DRAW_ARGUMENTS);
                    Mtl4Queue::arg_set_address(os_args, info_gpu, UNIFORMS);
                    Mtl4Queue::arg_set_address(mesh_dilate_args, mesh_u_gpu, 0);
                    Mtl4Queue::renc_set_argument_table(renc, os_args, MTLRenderStages::Object);
                    os_table_bound = true;
                    Mtl4Queue::renc_set_argument_table(
                        renc,
                        mesh_dilate_args,
                        MTLRenderStages::Mesh,
                    );
                    mesh_table_bound = 2;
                    if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                        Mtl4Queue::barrier_stages(
                            renc,
                            crate::mtl4::STAGE_FRAGMENT,
                            crate::mtl4::STAGE_FRAGMENT,
                        );
                    }
                    emitted_draws += 1;
                    Mtl4Queue::renc_draw_mesh(
                        renc,
                        plan.object_threadgroups,
                        plan.object_threads,
                        plan.mesh_threads,
                    );
                }
                crate::conservative_dilate::DilateDrawDispatch::Indirect(plan) => {
                    let ind_gpu = match (gated_gpu, gate_k) {
                        (Some(base), Some(off)) => base + off as u64,
                        _ => return Err(()),
                    };
                    let mesh_u = crate::conservative_dilate::DilateUniforms::new(
                        viewport.width,
                        viewport.height,
                        false,
                        r.depth_clip,
                        cull,
                        r.front_ccw,
                        dilate.max_prims_per_mesh_tg,
                    );
                    let info_gpu = mtl4
                        .tlab_copy_or_overflow(pod_bytes(&plan.draw_info))
                        .ok_or(())?;
                    let mesh_u_gpu = mtl4
                        .tlab_copy_or_overflow(pod_bytes(&mesh_u))
                        .ok_or(())?;
                    Mtl4Queue::arg_set_address(
                        os_args,
                        ind_gpu + crate::conservative_dilate::INDIRECT_DILATE_DRAW_ARGS_OFFSET as u64,
                        DRAW_ARGUMENTS,
                    );
                    Mtl4Queue::arg_set_address(os_args, info_gpu, UNIFORMS);
                    Mtl4Queue::arg_set_address(mesh_dilate_args, mesh_u_gpu, 0);
                    Mtl4Queue::renc_set_argument_table(renc, os_args, MTLRenderStages::Object);
                    os_table_bound = true;
                    Mtl4Queue::renc_set_argument_table(
                        renc,
                        mesh_dilate_args,
                        MTLRenderStages::Mesh,
                    );
                    mesh_table_bound = 2;
                    if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                        Mtl4Queue::barrier_stages(
                            renc,
                            crate::mtl4::STAGE_FRAGMENT,
                            crate::mtl4::STAGE_FRAGMENT,
                        );
                    }
                    emitted_draws += 1;
                    Mtl4Queue::renc_draw_mesh_indirect(
                        renc,
                        ind_gpu,
                        plan.object_threads,
                        plan.mesh_threads,
                    );
                }
            }
            counted_draws += 1;
            continue;
        }

        // Mesh (+ optional Object) draw path.
        if let (DrawCall::Mesh { groups }, Some(m)) = (d.call, &d.pipeline.mesh) {
            let ms_dirty =
                StaticSamplers::with_args(d.pipeline.vs_static.as_ref(), &d.root.0, |root| {
                    mtl4.bind_root_cached(
                        vs_ms_args,
                        &mut vs_ms_cache,
                        root,
                        res_heap_gpu,
                        smp_heap_gpu,
                    )
                })
                .ok_or(())?;
            if ms_dirty || mesh_table_bound != 1 {
                Mtl4Queue::renc_set_argument_table(renc, vs_ms_args, MTLRenderStages::Mesh);
                mesh_table_bound = 1;
            }
            if m.object {
                let object = d.object_root.as_ref().unwrap_or(&d.root);
                let os_dirty = StaticSamplers::with_args(
                    d.pipeline.object_static.as_ref(),
                    &object.0,
                    |obj_root| {
                        mtl4.bind_root_cached(
                            os_args,
                            &mut os_cache,
                            obj_root,
                            res_heap_gpu,
                            smp_heap_gpu,
                        )
                    },
                )
                .ok_or(())?;
                if os_dirty || !os_table_bound {
                    Mtl4Queue::renc_set_argument_table(renc, os_args, MTLRenderStages::Object);
                    os_table_bound = true;
                }
            }
            let indirect_addr = d.indirect.map(|(ab, title)| match (gated_gpu, gate_k) {
                (Some(base), Some(off)) => base + off as u64,
                _ => ab.gpu_address_at(title),
            });
            let mut emit_mesh = |renc: *mut std::ffi::c_void,
                                 sent: &mut SentRender,
                                 reset_primary: bool| {
                if reset_primary {
                    Mtl4Queue::renc_set_pipeline(renc, &d.pipeline.pso);
                    sent.pso = Some(Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize);
                }
                for pass in std::iter::once(None).chain(m.more.iter().map(Some)) {
                    if let Some(state) = pass {
                        Mtl4Queue::renc_set_pipeline(renc, state);
                        sent.pso = None;
                    }
                    match indirect_addr {
                        Some(addr) => {
                            Mtl4Queue::renc_draw_mesh_indirect(renc, addr, m.object_threads, m.threads)
                        }
                        None => Mtl4Queue::renc_draw_mesh(
                            renc,
                            size3(groups),
                            m.object_threads,
                            m.threads,
                        ),
                    }
                    counted_draws += 1;
                }
            };
            if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                Mtl4Queue::barrier_stages(
                    renc,
                    crate::mtl4::STAGE_FRAGMENT,
                    crate::mtl4::STAGE_FRAGMENT,
                );
            }
            emitted_draws += 1;
            emit_mesh(renc, &mut sent, false);
            let reset = !m.more.is_empty();
            conservative_repeat_mtl4(renc, &mut sent, viewport, d.pipeline, |renc, sent| {
                emit_mesh(renc, sent, reset);
            });
            continue;
        }

        // Standard Vertex draw path.
        let mut vs_dirty =
            StaticSamplers::with_args(d.pipeline.vs_static.as_ref(), &d.root.0, |root| {
                mtl4.bind_root_cached(
                    vs_ms_args,
                    &mut vs_ms_cache,
                    root,
                    res_heap_gpu,
                    smp_heap_gpu,
                )
            })
            .ok_or(())?;
        for &(slot, b, title) in &d.vertex_buffers {
            let idx = VERTEX_BUFFERS + slot;
            if idx >= 31 {
                return Err(());
            }
            let vb_addr = b.gpu_address_at(title);
            if last_vb[idx] != Some(vb_addr) {
                Mtl4Queue::arg_set_address(vs_ms_args, vb_addr, idx);
                last_vb[idx] = Some(vb_addr);
                vs_dirty = true;
            }
        }
        let prim = match d.topology {
            Topology::Triangles | Topology::Rectangles => MTLPrimitiveType::Triangle,
            Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
            Topology::Lines => MTLPrimitiveType::Line,
            Topology::LineStrip => MTLPrimitiveType::LineStrip,
            Topology::Points => MTLPrimitiveType::Point,
        };
        if let Some((ab, title)) = d.indirect {
            let ind_gpu = match (gated_gpu, gate_k) {
                (Some(base), Some(off)) => base + off as u64,
                _ => ab.gpu_address_at(title),
            };
            if last_vs_draw_args != Some(ind_gpu) {
                Mtl4Queue::arg_set_address(vs_ms_args, ind_gpu, DRAW_ARGUMENTS);
                last_vs_draw_args = Some(ind_gpu);
                vs_dirty = true;
            }
            match (d.call, d.index_buffer) {
                (DrawCall::Mesh { .. }, _) => unreachable!("mesh handled above"),
                (DrawCall::Arrays { .. } | DrawCall::Rects | DrawCall::InstancedRect, _) => {
                    if last_index_type != Some(0) {
                        Mtl4Queue::arg_set_address(
                            vs_ms_args,
                            mtl4.index_type_gpu_address(0),
                            UNIFORMS,
                        );
                        last_index_type = Some(0);
                        vs_dirty = true;
                    }
                    if vs_dirty || !vs_table_bound {
                        Mtl4Queue::renc_set_argument_table(renc, vs_ms_args, MTLRenderStages::Vertex);
                        vs_table_bound = true;
                    }
                    let mut emit = |renc: *mut std::ffi::c_void| {
                        Mtl4Queue::renc_draw_primitives_indirect(renc, prim, ind_gpu);
                        counted_draws += 1;
                    };
                    if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                        Mtl4Queue::barrier_stages(
                            renc,
                            crate::mtl4::STAGE_FRAGMENT,
                            crate::mtl4::STAGE_FRAGMENT,
                        );
                    }
                    emitted_draws += 1;
                    emit(renc);
                    conservative_repeat_mtl4(renc, &mut sent, viewport, d.pipeline, |renc, _| {
                        emit(renc);
                    });
                }
                (DrawCall::Indexed { wide, .. }, Some((b, title))) => {
                    let width = if wide { 4usize } else { 2usize };
                    let off = title as usize - b.base as usize;
                    let ib_gpu = b.gpu_address_at(title);
                    if ib_gpu % width as u64 != 0 {
                        return Err(());
                    }
                    let ib_len = b.len.saturating_sub(off) & !(width - 1);
                    let index_type = if wide {
                        MTLIndexType::UInt32
                    } else {
                        MTLIndexType::UInt16
                    };
                    let it_code = if wide { 2u16 } else { 1u16 };
                    if last_index_type != Some(it_code) {
                        Mtl4Queue::arg_set_address(
                            vs_ms_args,
                            mtl4.index_type_gpu_address(it_code),
                            UNIFORMS,
                        );
                        last_index_type = Some(it_code);
                        vs_dirty = true;
                    }
                    if vs_dirty || !vs_table_bound {
                        Mtl4Queue::renc_set_argument_table(renc, vs_ms_args, MTLRenderStages::Vertex);
                        vs_table_bound = true;
                    }
                    let mut emit = |renc: *mut std::ffi::c_void| {
                        Mtl4Queue::renc_draw_indexed_indirect(
                            renc, prim, index_type, ib_gpu, ib_len, ind_gpu,
                        );
                        counted_draws += 1;
                    };
                    if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                        Mtl4Queue::barrier_stages(
                            renc,
                            crate::mtl4::STAGE_FRAGMENT,
                            crate::mtl4::STAGE_FRAGMENT,
                        );
                    }
                    emitted_draws += 1;
                    emit(renc);
                    conservative_repeat_mtl4(renc, &mut sent, viewport, d.pipeline, |renc, _| {
                        emit(renc);
                    });
                }
                (DrawCall::Indexed { .. }, None) => return Err(()),
            }
            continue;
        }

        // Direct Vertex draw.
        match d.call {
            DrawCall::Mesh { .. } => unreachable!("mesh handled above"),
            DrawCall::Rects | DrawCall::InstancedRect => {
                unreachable!("an indirect-only call, and so empty here")
            }
            DrawCall::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                let args = [vertex_count, instance_count, first_vertex, first_instance];
                let Some(args) = (if d.topology == Topology::Rectangles {
                    rectangle_arguments(args)
                } else {
                    Some(args)
                }) else {
                    continue;
                };
                let [vertex_count, instance_count, first_vertex, first_instance] = args;
                let min_v = match d.topology {
                    Topology::Triangles | Topology::TriangleStrip => 3,
                    Topology::Lines | Topology::LineStrip => 2,
                    Topology::Points | Topology::Rectangles => 1,
                };
                if vertex_count < min_v || instance_count == 0 {
                    continue;
                }
                let dp: [u32; 5] = [
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                    0,
                ];
                let dp_gpu = mtl4.tlab_copy_or_overflow(pod_bytes(&dp)).ok_or(())?;
                Mtl4Queue::arg_set_address(vs_ms_args, dp_gpu, DRAW_ARGUMENTS);
                last_vs_draw_args = Some(dp_gpu);
                vs_dirty = true;
                if last_index_type != Some(0) {
                    Mtl4Queue::arg_set_address(vs_ms_args, mtl4.index_type_gpu_address(0), UNIFORMS);
                    last_index_type = Some(0);
                }
                if vs_dirty || !vs_table_bound {
                    Mtl4Queue::renc_set_argument_table(renc, vs_ms_args, MTLRenderStages::Vertex);
                    vs_table_bound = true;
                }
                let mut emit = |renc: *mut std::ffi::c_void| {
                    Mtl4Queue::renc_draw_primitives(
                        renc,
                        prim,
                        first_vertex as usize,
                        vertex_count as usize,
                        instance_count as usize,
                        first_instance as usize,
                    );
                    counted_draws += 1;
                };
                if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                    Mtl4Queue::barrier_stages(
                        renc,
                        crate::mtl4::STAGE_FRAGMENT,
                        crate::mtl4::STAGE_FRAGMENT,
                    );
                }
                emitted_draws += 1;
                emit(renc);
                conservative_repeat_mtl4(renc, &mut sent, viewport, d.pipeline, |renc, _| {
                    emit(renc);
                });
            }
            DrawCall::Indexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
                wide,
            } => {
                let min_v = match d.topology {
                    Topology::Triangles | Topology::TriangleStrip => 3,
                    Topology::Lines | Topology::LineStrip => 2,
                    Topology::Points | Topology::Rectangles => 1,
                };
                if index_count < min_v || instance_count == 0 {
                    continue;
                }
                let Some((b, title)) = d.index_buffer else {
                    continue;
                };
                let width = if wide { 4usize } else { 2usize };
                let off = title as usize - b.base as usize + first_index as usize * width;
                let raw_ib_gpu = b.gpu_address_at(title) + (first_index as usize * width) as u64;
                let (ib_gpu, ib_len) = if raw_ib_gpu % width as u64 != 0 {
                    if b.buf.storageMode() != MTLStorageMode::Shared {
                        return Err(());
                    }
                    let need = (index_count as usize).checked_mul(width).ok_or(())?;
                    let avail = b.len.saturating_sub(off);
                    let copy_len = need.min(avail);
                    let (dst_gpu, dst_ptr) = mtl4.tlab_alloc_or_overflow(need).ok_or(())?;
                    // SAFETY: shared index buffer; copy `copy_len` bytes into 16B-aligned TLAB.
                    unsafe {
                        if copy_len > 0 {
                            let src_ptr = b.buf.contents().as_ptr().cast::<u8>().add(off);
                            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, copy_len);
                        }
                        if need > copy_len {
                            std::ptr::write_bytes(dst_ptr.add(copy_len), 0, need - copy_len);
                        }
                    }
                    (dst_gpu, need)
                } else {
                    (raw_ib_gpu, b.len.saturating_sub(off) & !(width - 1))
                };
                let dp: [u32; 5] = [
                    index_count,
                    instance_count,
                    off as u32,
                    base_vertex as u32,
                    first_instance,
                ];
                let dp_gpu = mtl4.tlab_copy_or_overflow(pod_bytes(&dp)).ok_or(())?;
                let index_type = if wide {
                    MTLIndexType::UInt32
                } else {
                    MTLIndexType::UInt16
                };
                let it_code = if wide { 2u16 } else { 1u16 };
                Mtl4Queue::arg_set_address(vs_ms_args, dp_gpu, DRAW_ARGUMENTS);
                last_vs_draw_args = Some(dp_gpu);
                vs_dirty = true;
                if last_index_type != Some(it_code) {
                    Mtl4Queue::arg_set_address(
                        vs_ms_args,
                        mtl4.index_type_gpu_address(it_code),
                        UNIFORMS,
                    );
                    last_index_type = Some(it_code);
                }
                if vs_dirty || !vs_table_bound {
                    Mtl4Queue::renc_set_argument_table(renc, vs_ms_args, MTLRenderStages::Vertex);
                    vs_table_bound = true;
                }
                let mut emit = |renc: *mut std::ffi::c_void| {
                    Mtl4Queue::renc_draw_indexed(
                        renc,
                        prim,
                        index_count as usize,
                        index_type,
                        ib_gpu,
                        ib_len,
                        instance_count as usize,
                        base_vertex as isize,
                        first_instance as usize,
                    );
                    counted_draws += 1;
                };
                if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                    Mtl4Queue::barrier_stages(
                        renc,
                        crate::mtl4::STAGE_FRAGMENT,
                        crate::mtl4::STAGE_FRAGMENT,
                    );
                }
                emitted_draws += 1;
                emit(renc);
                conservative_repeat_mtl4(renc, &mut sent, viewport, d.pipeline, |renc, _| {
                    emit(renc);
                });
            }
        }
    }
    if counted_draws > 0 {
        frame_time::count(Metric::Draws, counted_draws);
    }
    Ok(emitted_draws)
}

/// Wrapper marking an `objc2::rc::Retained<T>` `Send` for cross-thread handoff to the
/// single FIFO Metal encode worker (`metal-async-encode`).
pub(crate) struct SendRetained<T: ?Sized>(pub(crate) Retained<T>);

// SAFETY: Metal objects handed off to the single FIFO encode worker are thread-safe or exclusively owned.
unsafe impl<T: ?Sized> Send for SendRetained<T> {}

pub(super) struct PreparedClearRect {
    pub(super) scratch: SendRetained<ProtocolObject<dyn MTLTexture>>,
    pub(super) pf: MTLPixelFormat,
    pub(super) color: [f64; 4],
    pub(super) scratch_size: (usize, usize),
    pub(super) regions: Vec<([usize; 3], [usize; 3])>,
}

pub(super) struct Mtl4DedupTables<'a> {
    pub(super) buffers: &'a [Buffer],
    pub(super) textures: &'a [Texture],
    pub(super) compute_pipelines: &'a [crate::metal::Pipeline],
    pub(super) render_pipelines: &'a [RenderPipeline],
}

pub(crate) struct PreparedColorAttachment {
    pub(crate) texture: SendRetained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) load_action: MTLLoadAction,
    pub(crate) clear_color: MTLClearColor,
    pub(crate) store_action: MTLStoreAction,
}

pub(crate) struct PreparedDepthAttachment {
    pub(crate) texture: SendRetained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) load_action: MTLLoadAction,
    pub(crate) clear_depth: f64,
    pub(crate) store_action: MTLStoreAction,
}

pub(crate) struct PreparedStencilAttachment {
    pub(crate) texture: SendRetained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) load_action: MTLLoadAction,
    pub(crate) clear_stencil: u32,
    pub(crate) store_action: MTLStoreAction,
}

pub(crate) struct PreparedRender {
    pub(crate) colors: [Option<PreparedColorAttachment>; 8],
    pub(crate) color_count: u8,
    pub(crate) depth: Option<PreparedDepthAttachment>,
    pub(crate) stencil: Option<PreparedStencilAttachment>,
    pub(crate) layers: usize,
    pub(crate) default_raster_sample_count: usize,
    pub(crate) rt_size: (usize, usize),
    pub(crate) targetless: bool,
    pub(crate) targetless_1x: bool,
}

/// Flushes any open batched Metal 4 command buffer on `queue`, committing it to `queue.5`
/// and advancing `queue.2` / `queue.3`. Returns `true` if an open batch was flushed.
pub(crate) fn flush_mtl4_open_batch_on_queue(queue: &Queue) -> bool {
    let mut slot = queue.5.borrow_mut();
    let Some(mtl4) = slot.as_mut() else {
        return false;
    };
    let mut inner = mtl4.lock();
    if !inner.has_open_batch() {
        return false;
    }
    if let Some(batch) = inner.open_batch.as_mut()
        && batch.reserved_order_seq == 0
    {
        batch.reserved_order_seq = queue.next_event_seq();
        batch.m3_epoch = queue.m3_submit_epoch();
        queue.clear_last_enc_render();
    }
    let qid_serial = inner.open_batch.as_ref().map(|b| (b.queue_id, b.serial));
    let flushed = flush_mtl4_batch_commit_with_reason(&mut inner, crate::mtl4::FlushReason::SignalEvent)
        .unwrap_or(false);
    drop(inner);
    if let Some((qid, serial)) = qid_serial {
        crate::mtl4::unregister_open_batch_queue(qid, serial);
    }
    flushed
}

/// Fast Metal 4 ordering path for `hw_rt_order_after_queue`: attaches `(event, val)` onto
/// `queue`'s open `OpenBatch` without splitting the CB (flushed lazily only when `build_queue`
/// actually commits a CB waiting on `event`), or signals directly on `MTL4CommandQueue` with
/// zero CB allocation when no batch is open. Returns `None` to fall back to `Queue::signal_event_gpu`
/// for Metal 3 / QFO queues.
pub(crate) fn attach_or_signal_mtl4_event_on_queue(
    queue: &Queue,
    event: &ProtocolObject<dyn MTLSharedEvent>,
    val: u64,
) -> Option<crate::metal::SignalEventOutcome> {
    if !crate::mtl4::mtl4_enabled() || queue.5.borrow().is_none() || queue.fence_started() {
        return None;
    }
    let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
    if async_encode::has_worker_fence_state_for(queue_id) {
        return None;
    }
    let target = queue.3.get();
    {
        let slot = queue.5.borrow();
        let mtl4_q = slot.as_ref()?;
        let mtl4_owns_tip = target > 0
            && target == mtl4_q.queued_order_seq()
            && mtl4_q.queued_m3_epoch() == queue.m3_submit_epoch();
        if !mtl4_owns_tip {
            return None;
        }
        if queue.2.signaledValue() >= target {
            return Some(crate::metal::SignalEventOutcome::AlreadyIdle);
        }
    }
    if async_encode::mtl4_async_enabled() && async_encode::queued_for_queue(queue_id) > 0 {
        async_encode::drain();
    }
    async_encode::sync_queue_fence_state(queue);
    if queue.fence_started() {
        return None;
    }
    let slot = queue.5.borrow();
    let mtl4_q = slot.as_ref()?;
    let target = queue.3.get();
    let m3_epoch = queue.m3_submit_epoch();
    let mut inner = mtl4_q.lock();
    if let Some(ref mut batch) = inner.open_batch {
        if batch.reserved_order_seq == 0 {
            batch.reserved_order_seq = queue.next_event_seq();
            batch.m3_epoch = m3_epoch;
            queue.clear_last_enc_render();
        }
        batch.record_signal_pair(event.retain(), val);
        batch.last_append_at = std::time::Instant::now();
        let b_serial = batch.serial;
        let b_seq = batch.reserved_order_seq;
        let b_ep = batch.m3_epoch;
        let arc = mtl4_q.clone_inner_arc();
        drop(inner);
        mtl4_q.set_queued_order(b_seq, b_ep);
        crate::mtl4::register_open_batch_queue(queue_id, b_serial, &arc);
        return Some(crate::metal::SignalEventOutcome::Signaled);
    }
    let mtl4_owns_tip = target > 0
        && target == inner.last_order_seq()
        && inner.last_m3_epoch() == m3_epoch;
    if !mtl4_owns_tip {
        return None;
    }
    if queue.2.signaledValue() >= target {
        return Some(crate::metal::SignalEventOutcome::AlreadyIdle);
    }
    if RESIDENCY.changes().is_some() {
        inner.signal_event(event, val);
        inner.record_committed_event(&event.retain(), val);
    } else {
        raise_at_least(event, val);
    }
    Some(crate::metal::SignalEventOutcome::Signaled)
}

/// Flushes any open batched Metal 4 command buffer on `queue`, committing it to `queue.5`
/// and advancing `queue.2` / `queue.3`, and accounts every uncommitted CB into `metal.committed`.
pub(crate) fn flush_mtl4_open_batch_on_queue_counted(metal: &Metal, queue: &Queue) -> bool {
    flush_mtl4_open_batch_on_queue_counted_with_reason(
        metal,
        queue,
        crate::mtl4::FlushReason::Present,
    )
}

fn flush_mtl4_open_batch_on_queue_counted_with_reason(
    metal: &Metal,
    queue: &Queue,
    reason: crate::mtl4::FlushReason,
) -> bool {
    let mut slot = queue.5.borrow_mut();
    let Some(mtl4) = slot.as_mut() else {
        return false;
    };
    let mut inner = mtl4.lock();
    if inner.has_open_batch() {
        if let Some(batch) = inner.open_batch.as_mut()
            && batch.reserved_order_seq == 0
        {
            batch.reserved_order_seq = queue.next_event_seq();
            batch.m3_epoch = queue.m3_submit_epoch();
            queue.clear_last_enc_render();
        }
        let qid_serial = inner.open_batch.as_ref().map(|b| (b.queue_id, b.serial));
        let ok = flush_mtl4_batch_commit_with_reason(&mut inner, reason).unwrap_or(false);
        let n = inner.take_unaccounted_commits();
        drop(inner);
        if let Some((qid, serial)) = qid_serial {
            crate::mtl4::unregister_open_batch_queue(qid, serial);
        }
        metal.note_mtl4_committed_cbs(n);
        ok
    } else {
        let n = inner.take_unaccounted_commits();
        drop(inner);
        metal.note_mtl4_committed_cbs(n);
        false
    }
}

/// Flushes open batched Metal 4 command buffers on every OTHER queue (`qid != queue_id`),
/// returning the number of committed CBs (already drained from `unaccounted_commits`).
/// Never locks two queues simultaneously.
pub(crate) fn flush_other_mtl4_open_batches_by_id(except_queue_id: usize) -> usize {
    flush_other_mtl4_open_batches_by_id_with_reason(
        except_queue_id,
        crate::mtl4::FlushReason::CpuWait,
    )
}

pub(crate) fn flush_other_mtl4_open_batches_by_id_with_reason(
    except_queue_id: usize,
    reason: crate::mtl4::FlushReason,
) -> usize {
    flush_other_mtl4_open_batches_inner(except_queue_id, None, reason)
}

/// Flushes ONLY other queues whose `OpenBatch` holds a pending signal for at least one event in
/// `waits` (leaving unrelated queues' open batches coalesced). Never locks two queues at once.
pub(crate) fn flush_other_mtl4_open_batches_for_waits(
    except_queue_id: usize,
    waits: &[(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)],
) -> usize {
    if waits.is_empty() || !crate::mtl4::has_any_open_batch() {
        return 0;
    }
    flush_other_mtl4_open_batches_inner(
        except_queue_id,
        Some(waits),
        crate::mtl4::FlushReason::CrossQueue,
    )
}

#[allow(clippy::type_complexity)]
fn flush_other_mtl4_open_batches_inner(
    except_queue_id: usize,
    waits: Option<&[(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)]>,
    reason: crate::mtl4::FlushReason,
) -> usize {
    let others = crate::mtl4::snapshot_other_open_batch_queues(except_queue_id);
    let mut flushed = 0usize;
    for (qid, reg_serial, arc) in others {
        let mut inner = arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(batch_serial) = inner.open_batch.as_ref().map(|b| b.serial) else {
            flushed += inner.take_unaccounted_commits() as usize;
            drop(inner);
            crate::mtl4::unregister_open_batch_queue(qid, reg_serial);
            continue;
        };
        if waits.is_some_and(|w| !inner.open_batch_owes_any_wait(w)) {
            continue;
        }
        let _ = flush_mtl4_batch_commit_with_reason(&mut inner, reason);
        flushed += inner.take_unaccounted_commits() as usize;
        drop(inner);
        crate::mtl4::unregister_open_batch_queue(qid, batch_serial);
    }
    flushed
}

/// Flushes open batched Metal 4 command buffers on every queue other than `queue`.
pub(crate) fn flush_other_mtl4_open_batches(queue: &Queue) -> usize {
    let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
    flush_other_mtl4_open_batches_by_id_with_reason(queue_id, crate::mtl4::FlushReason::Present)
}

#[allow(clippy::type_complexity)]
pub(crate) fn flush_mtl4_batch_commit(
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
) -> Result<bool, SubmitFailure> {
    flush_mtl4_batch_commit_with_reason(mtl4, crate::mtl4::FlushReason::Present)
}

#[allow(clippy::type_complexity)]
pub(crate) fn flush_mtl4_batch_commit_with_reason(
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    reason: crate::mtl4::FlushReason,
) -> Result<bool, SubmitFailure> {
    let Some(mut batch) = mtl4.open_batch.take() else {
        return Ok(false);
    };
    let serial = batch.serial;
    let queue_id = batch.queue_id;
    let signal_pairs = batch.signal_pairs;
    let title_signals_count = batch.title_signals_count;
    let first_error = batch.first_error;
    let order_event = batch.order_event;
    let new_order_seq = batch.reserved_order_seq;
    let m3_epoch = batch.m3_epoch;
    if let Some(cenc) = batch.open_compute_enc.take() {
        mtl4.close_encoder(cenc);
    }

    let Some(_commit_gate) = RESIDENCY.changes() else {
        // stop_gpu: CB still open — free allocator slot before CPU-recovering owed fills + signals.
        mtl4.abort_cb(batch.mark);
        let mut events = Vec::with_capacity(signal_pairs.len() + usize::from(new_order_seq > 0));
        if new_order_seq > 0 {
            events.push((order_event, new_order_seq));
        }
        events.extend(signal_pairs);
        let owed = std::sync::Arc::new(Owed::from_fills(
            events,
            batch.owed_fills,
            title_signals_count,
        ));
        owed.recover();
        owed.completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed.pay_refund();
        }
        async_encode::note_committed_serial(batch.end_serial);
        drop(batch.serial_guard.take());
        drop(batch.guest_pending);
        return Ok(true);
    };

    // Ensure sticky queue-level residency for non-pool/non-heap allocations (0 commits in steady state).
    mtl4.ensure_extra_allocations_with_gate(&batch.extra_allocs, &_commit_gate);
    // Commit slot.transient_set ONLY when one-off scratch or overflow TLAB buffers were used.
    if !mtl4.prepare_transient_residency(&batch.transient_ptrs) {
        mtl4.abort_cb(batch.mark);
        if new_order_seq > 0 || !signal_pairs.is_empty() || !batch.owed_fills.is_empty() {
            let mut events =
                Vec::with_capacity(signal_pairs.len() + usize::from(new_order_seq > 0));
            if new_order_seq > 0 {
                events.push((order_event, new_order_seq));
            }
            events.extend(signal_pairs);
            let owed = std::sync::Arc::new(Owed::from_fills(
                events,
                batch.owed_fills,
                title_signals_count,
            ));
            owed.recover();
            owed.completed
                .store(true, std::sync::atomic::Ordering::SeqCst);
            if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                owed.pay_refund();
            }
        }
        async_encode::note_committed_serial(batch.end_serial);
        drop(batch.serial_guard.take());
        drop(batch.guest_pending);
        return Err(SubmitFailure::uncommitted(
            "metal4: prepare_transient_residency failed",
        ));
    }

    let prior_order_seq = batch.prior_order_seq;
    debug_assert!(new_order_seq > 0, "OpenBatch must reserve queue.3 order_seq before commit");
    let mut events = Vec::with_capacity(signal_pairs.len() + 1);
    events.push((order_event.clone(), new_order_seq));
    events.extend(signal_pairs.iter().map(|(ev, raw)| (ev.clone(), *raw)));

    let owed = std::sync::Arc::new(Owed::from_fills(
        events,
        batch.owed_fills,
        title_signals_count,
    ));
    {
        let mut flying = flights();
        flying.push_back(Flight {
            serial,
            queue: queue_id,
            since: std::time::Instant::now(),
            owed: owed.clone(),
        });
        update_min_in_flight(&flying, true);
    }
    async_encode::note_committed_serial(batch.end_serial);
    // Flight is now registered in `flights()`; release open-batch serial hold.
    drop(batch.serial_guard.take());

    let guest_mark = serial + 1;
    for job in &mut batch.guest_pending {
        job.stamp_mark(guest_mark);
    }
    let guest_owned = batch.guest_pending;

    let committed = frame_time::enabled().then(|| {
        std::sync::Arc::new(std::sync::OnceLock::<frame_time::GpuSubmission>::new())
    });
    let completed_commit = committed.clone();

    let _submitting = SubmittingGuard::enter();
    let commit = Timer::counted(Metric::Commit, Metric::Cbs);
    if let (Some(stamp), Some(started)) = (&committed, commit.started()) {
        let _ = stamp.set(frame_time::GpuSubmission::begin(started));
    }
    // Textures this submission reads may still be uploading on helper threads.
    upload_rounds::wait(upload_rounds::started());

    let trace_fails = batch.trace_fails;
    // Queue waits happen right before commit (zero orphaned waits on fallback).
    let mut any_wait_emitted = false;
    let mut emitted_waits: Vec<(SendRetained<ProtocolObject<dyn MTLSharedEvent>>, u64, u64, &'static str)> =
        Vec::new();
    for (ev, raw) in &batch.waits {
        let cur = ev.signaledValue();
        if *raw > 0 && cur < *raw {
            mtl4.wait_event(ev, *raw);
            mtl4.record_committed_event(ev, *raw);
            any_wait_emitted = true;
            if trace_fails {
                emitted_waits.push((SendRetained(ev.clone()), cur, *raw, "ext"));
            }
        }
    }
    if prior_order_seq > 0 && !batch.same_mtl4_prev {
        let cur = order_event.signaledValue();
        if cur < prior_order_seq {
            mtl4.wait_event(&order_event, prior_order_seq);
            any_wait_emitted = true;
            if trace_fails {
                emitted_waits.push((SendRetained(order_event.clone()), cur, prior_order_seq, "ord"));
            }
        }
    }

    // Defense-in-depth: if every pass in this CB was elided (`cb_last_stages == 0`) while a queue
    // wait was emitted, open+close one empty compute encoder so macOS 26 AGX never sees a
    // 0-encoder CB between `waitForEvent:` and `signalEvent:`.
    if batch.cb_last_stages == 0
        && any_wait_emitted
        && let Some(enc) = mtl4.open_compute_encoder()
    {
        mtl4.close_encoder(enc);
        batch.cb_last_stages = crate::mtl4::STAGE_DISPATCH;
    }

    let owed_done = owed.clone();
    let passes_encoded = batch.passes_encoded;
    let submits_coalesced = batch.submits_coalesced.max(1);
    let submit_t = std::time::Instant::now();
    mtl4.end_cb();
    mtl4.commit_with_feedback(move |failed, gpu_start, gpu_end| {
        if let Some(submission) = completed_commit.as_ref().and_then(|t| t.get()) {
            frame_time::completed(submission, gpu_start, gpu_end, 0.0, 0.0);
        }
        for mut job in guest_owned {
            if !failed {
                job.finish_feedback();
            }
        }
        let gpu_ms = if gpu_start > 0.0 && gpu_end >= gpu_start {
            (gpu_end - gpu_start) * 1000.0
        } else {
            0.0
        };
        let wall_ms = submit_t.elapsed().as_secs_f64() * 1000.0;
        if failed || (trace_fails && (gpu_ms > 500.0 || wall_ms > 500.0)) {
            let waits_desc: Vec<String> = emitted_waits
                .iter()
                .map(|(ev, at_commit, raw, tag)| {
                    let ptr = Retained::as_ptr(&ev.0) as *const u8 as usize;
                    format!("{tag}:{ptr:x}({at_commit}->{raw},now={})", ev.0.signaledValue())
                })
                .collect();
            tracing::warn!(
                serial,
                queue = format_args!("{queue_id:x}"),
                passes = passes_encoded,
                failed,
                gpu_ms = format_args!("{gpu_ms:.1}"),
                wall_ms = format_args!("{wall_ms:.1}"),
                waits = ?waits_desc,
                "metal4: command buffer {}",
                if failed { "failed" } else { "slow (>500ms)" }
            );
        }
        landed(serial, queue_id, failed);
        if failed {
            tracing::warn!(
                serial,
                "metal4: command buffer failed; recovering owed events and fills on CPU"
            );
            owed_done.recover();
        }
        owed_done
            .completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed_done.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed_done.pay_refund();
        }
        notify_completion();
    });
    // Emit queue order + title fence signals before allocator-reclaim completion mark.
    mtl4.signal_event(&order_event, new_order_seq);
    mtl4.set_last_order_seq(new_order_seq);
    mtl4.set_last_m3_epoch(m3_epoch);
    if batch.cb_last_stages != 0 {
        mtl4.set_last_queue_stages(batch.cb_last_stages, batch.cb_ended_render_only);
    }
    mtl4.set_last_pending_aliasing(batch.pending_aliasing);
    for (ev, raw) in &signal_pairs {
        mtl4.signal_event(ev, *raw);
        mtl4.record_committed_event(ev, *raw);
    }
    mtl4.signal_completion(batch.mark);
    mtl4.note_unaccounted_commit();
    drop(commit);
    crate::mtl4::note_mtl4_commit_count();
    crate::mtl4::note_mtl4_flush(reason, passes_encoded, submits_coalesced, trace_fails);
    match first_error {
        Some(e) => Err(SubmitFailure {
            committed: true,
            refused: Vec::new(),
            error: e,
        }),
        None => Ok(true),
    }
}

/// Ensures an `MTL4ComputeCommandEncoder` is open on `batch`, inserting an intra-encoder
/// stage barrier or cross-encoder queue barrier as needed. Returns `(enc, emitted_aliasing)`.
fn ensure_compute_enc_mtl4(
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    batch: &mut crate::mtl4::OpenBatch,
    before_stage: u64,
    needs_aliasing: bool,
) -> Result<(*mut std::ffi::c_void, bool), ()> {
    if let Some(enc) = batch.open_compute_enc {
        let mut emitted_aliasing = false;
        let want_alias = needs_aliasing || batch.pending_aliasing;
        if batch.enc_all_stages != 0 {
            if want_alias {
                crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                    enc,
                    batch.enc_all_stages,
                    before_stage,
                );
                batch.pending_aliasing = false;
                emitted_aliasing = true;
            } else {
                crate::mtl4::Mtl4Queue::barrier_stages(enc, batch.enc_all_stages, before_stage);
            }
        } else if want_alias {
            crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                enc,
                crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
                before_stage,
            );
            batch.unbarriered_render_roots.clear();
            batch.pending_aliasing = false;
            emitted_aliasing = true;
        }
        return Ok((enc, emitted_aliasing));
    }
    let enc = mtl4.open_compute_encoder().ok_or(())?;
    let mut emitted_aliasing = false;
    let want_alias = needs_aliasing || batch.pending_aliasing;
    batch.pending_aliasing = false;
    let queue_before = before_stage | crate::mtl4::STAGE_ALL_UNIFIED;
    if batch.pending_queue_stages != 0 {
        if want_alias {
            crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                enc,
                batch.pending_queue_stages,
                queue_before,
            );
            emitted_aliasing = true;
        } else {
            crate::mtl4::Mtl4Queue::barrier_after_queue(
                enc,
                batch.pending_queue_stages,
                queue_before,
            );
        }
        batch.unbarriered_render_roots.clear();
        batch.pending_queue_stages = 0;
        batch.pending_queue_render_only = false;
    } else if want_alias {
        crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
            enc,
            crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
            before_stage,
        );
        batch.unbarriered_render_roots.clear();
        emitted_aliasing = true;
    }
    batch.enc_last_stage = 0;
    batch.enc_all_stages = 0;
    batch.open_compute_enc = Some(enc);
    Ok((enc, emitted_aliasing))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineColorClearCheck {
    FlagOff,
    NotZeroDraw,
    DepthOrStencil,
    NoShaderWrite,
    UnsupportedFmtOrType,
    Eligible,
}

/// Classify a `Pass::Render` for opt-in Metal 4 inline compute color clearing
/// (`BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1`).
pub(crate) fn classify_inline_color_clear_mtl4(
    rp: &RenderPass<'_, Metal>,
) -> InlineColorClearCheck {
    if !crate::mtl4::mtl4_inline_color_clears_enabled() {
        return InlineColorClearCheck::FlagOff;
    }
    if !rp.draws.is_empty() {
        return InlineColorClearCheck::NotZeroDraw;
    }
    if rp.depth.is_some() {
        return InlineColorClearCheck::DepthOrStencil;
    }
    if rp.color.is_empty() || rp.color.len() > 8 {
        return InlineColorClearCheck::UnsupportedFmtOrType;
    }
    let mut any_no_write = false;
    let mut any_unsupported = false;
    for c in &rp.color {
        if !c.texture.can_write {
            any_no_write = true;
            continue;
        }
        let m = &c.texture.meta;
        let type_ok = match m.ty {
            MTLTextureType::Type2D => c.texture.target_layers <= 1,
            MTLTextureType::Type2DArray => {
                m.array_length > 0 && c.texture.target_layers.max(1) <= m.array_length
            }
            MTLTextureType::Type3D => {
                m.depth > 0 && c.texture.target_layers.max(1) <= m.depth
            }
            _ => false,
        };
        if c.clear.is_none()
            || c.texture.gpu_id == 0
            || m.sample_count != 1
            || !type_ok
            || m.width == 0
            || m.height == 0
            || crate::mtl4::inline_clear_value_kind(m.mtl_format).is_none()
        {
            any_unsupported = true;
        }
    }
    if any_no_write {
        InlineColorClearCheck::NoShaderWrite
    } else if any_unsupported {
        InlineColorClearCheck::UnsupportedFmtOrType
    } else {
        InlineColorClearCheck::Eligible
    }
}

/// True when `BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1` and `rp` is a 0-draw `can_write == true`
/// color-only clear pass eligible for inline Metal 4 compute clearing.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn can_inline_color_clear_mtl4(rp: &RenderPass<'_, Metal>) -> bool {
    classify_inline_color_clear_mtl4(rp) == InlineColorClearCheck::Eligible
}

/// True when `BAREMETAL_MTL4_INLINE_COLOR_CLEARS=1` and `target` can be cleared directly on
/// `MTL4ComputeCommandEncoder` by `Pass::ClearColorRects` (skipping the scratch RT + blit copy).
pub(crate) fn can_inline_clear_color_rects_mtl4(target: &Texture) -> bool {
    if !crate::mtl4::mtl4_inline_color_clears_enabled() {
        return false;
    }
    if !target.can_write || target.gpu_id == 0 || target.format.is_depth() {
        return false;
    }
    let m = &target.meta;
    if m.sample_count != 1 || m.width == 0 || m.height == 0 {
        return false;
    }
    let type_ok = match m.ty {
        MTLTextureType::Type2D => target.target_layers == 1,
        MTLTextureType::Type2DArray => {
            m.array_length > 0
                && target.target_layers >= 1
                && target.target_layers <= m.array_length
        }
        _ => false,
    };
    type_ok && crate::mtl4::inline_clear_value_kind(m.mtl_format).is_some()
}

#[inline]
fn inline_clear_root(tex: &Texture) -> usize {
    if tex.root_ptr != 0 {
        tex.root_ptr
    } else {
        Retained::as_ptr(&tex.tex) as *const () as usize
    }
}

/// Coalesces consecutive disjoint inline Metal 4 compute color clears (`Pass::Render` 0-draw and
/// `Pass::ClearColorRects`) inside ONE pre-barrier and ONE deferred post-barrier.
#[derive(Default)]
struct InlineClearBatchState {
    active: bool,
    roots: [usize; 32],
    root_len: usize,
    last_kernel: Option<crate::mtl4::InlineClearKernel>,
}

impl InlineClearBatchState {
    fn begin_pass(
        &mut self,
        mtl4: &mut crate::mtl4::Mtl4QueueInner,
        batch: &mut crate::mtl4::OpenBatch,
        barrier_before: bool,
    ) -> Result<*mut std::ffi::c_void, ()> {
        if self.active {
            let enc = batch.open_compute_enc.ok_or(())?;
            if barrier_before {
                crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                    enc,
                    crate::mtl4::STAGE_DISPATCH,
                    crate::mtl4::STAGE_DISPATCH,
                );
                #[cfg(test)]
                crate::mtl4::note_inline_clear_barrier_for_test(
                    crate::mtl4::InlineClearBarrierKind::Intra,
                );
                self.root_len = 0;
            }
            return Ok(enc);
        }
        let needs_pre_alias =
            batch.enc_all_stages != 0 || batch.pending_queue_stages != 0 || barrier_before;
        let (enc, emitted_pre) = ensure_compute_enc_mtl4(
            mtl4,
            batch,
            crate::mtl4::STAGE_DISPATCH,
            needs_pre_alias,
        )?;
        #[cfg(test)]
        if emitted_pre {
            crate::mtl4::note_inline_clear_barrier_for_test(
                crate::mtl4::InlineClearBarrierKind::Pre,
            );
        }
        #[cfg(not(test))]
        let _ = emitted_pre;
        self.active = true;
        self.root_len = 0;
        self.last_kernel = None;
        Ok(enc)
    }

    fn record_root(&mut self, enc: *mut std::ffi::c_void, root: usize) {
        if self.roots[..self.root_len].contains(&root) || self.root_len == self.roots.len() {
            crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                enc,
                crate::mtl4::STAGE_DISPATCH,
                crate::mtl4::STAGE_DISPATCH,
            );
            #[cfg(test)]
            crate::mtl4::note_inline_clear_barrier_for_test(
                crate::mtl4::InlineClearBarrierKind::Intra,
            );
            self.root_len = 0;
        }
        self.roots[self.root_len] = root;
        self.root_len += 1;
    }

    fn bind_kernel(
        &mut self,
        mtl4: &mut crate::mtl4::Mtl4QueueInner,
        batch: &mut crate::mtl4::OpenBatch,
        enc: *mut std::ffi::c_void,
        psos: &crate::mtl4::InlineClearPsos,
        kernel: crate::mtl4::InlineClearKernel,
    ) {
        let pso = psos.get(kernel);
        let pso_key = Retained::as_ptr(pso) as *const () as usize;
        if batch.seen_retained.insert(pso_key) {
            // SAFETY: `MTLComputePipelineState` protocol object is an `AnyObject`.
            let any: Retained<objc2::runtime::AnyObject> =
                unsafe { Retained::cast_unchecked(pso.clone()) };
            mtl4.retain_for_active_slot(any);
        }
        if self.last_kernel != Some(kernel) {
            crate::mtl4::Mtl4Queue::set_pipeline(enc, pso);
            self.last_kernel = Some(kernel);
            #[cfg(test)]
            crate::mtl4::note_inline_clear_barrier_for_test(
                crate::mtl4::InlineClearBarrierKind::PipelineSet,
            );
        }
    }

    #[inline]
    fn note_dispatched(batch: &mut crate::mtl4::OpenBatch) {
        batch.pending_queue_render_only = false;
        batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
        batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
        batch.cb_last_stages |= batch.enc_all_stages;
        batch.cb_ended_render_only = false;
        batch.unbarriered_render_roots.clear();
    }

    /// Flush the deferred post-barrier (`Device | ResourceAlias`) and set `batch.pending_aliasing`.
    /// Must run before ANY non-inline-clear pass and at the end of `input.passes`.
    fn flush(&mut self, batch: &mut crate::mtl4::OpenBatch) {
        if !self.active {
            return;
        }
        if let Some(enc) = batch.open_compute_enc {
            crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                enc,
                crate::mtl4::STAGE_DISPATCH,
                crate::mtl4::STAGE_DISPATCH,
            );
            #[cfg(test)]
            crate::mtl4::note_inline_clear_barrier_for_test(
                crate::mtl4::InlineClearBarrierKind::Post,
            );
        }
        batch.pending_aliasing = true;
        Self::note_dispatched(batch);
        self.active = false;
        self.root_len = 0;
        self.last_kernel = None;
    }
}

/// Encode an eligible 0-draw color-only clear pass on `MTL4ComputeCommandEncoder` without
/// opening a render encoder. Returns `Ok(Some(dispatched))` when inlined, `Ok(None)` if
/// pipeline compilation failed (caller falls back to the 0-draw render pass), or `Err(())`
/// on encoder/TLAB failure. Defers the post-barrier in `inline_batch` so consecutive disjoint
/// clears share one pre-barrier and one post-barrier.
fn encode_inline_color_clears_mtl4(
    dev: &ProtocolObject<dyn MTLDevice>,
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    batch: &mut crate::mtl4::OpenBatch,
    inline_batch: &mut InlineClearBatchState,
    args: *mut std::ffi::c_void,
    rp: &RenderPass<'_, Metal>,
    prep: &PreparedRender,
) -> Result<Option<u64>, ()> {
    if prep.rt_size.0 == 0 || prep.rt_size.1 == 0 {
        return Ok(None);
    }
    let psos_cell = mtl4.inline_clear_psos_cell();
    let psos = match psos_cell.get_or_init(|| crate::mtl4::InlineClearPsos::compile(dev)) {
        Ok(psos) => psos,
        Err(err) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(%err, "metal4: inline color clear PSO compile failed; falling back to render pass");
            });
            return Ok(None);
        }
    };

    let any_stored = rp.color.iter().enumerate().any(|(i, _)| {
        prep.colors[i].as_ref().is_some_and(|a| {
            a.load_action == MTLLoadAction::Clear && a.store_action == MTLStoreAction::Store
        })
    });
    if !any_stored {
        if rp.barrier_before {
            inline_batch.flush(batch);
        }
        return Ok(Some(0));
    }

    let enc = inline_batch.begin_pass(mtl4, batch, rp.barrier_before)?;
    let mut dispatched: u64 = 0;

    for (i, c) in rp.color.iter().enumerate() {
        let Some(att) = prep.colors[i].as_ref() else {
            continue;
        };
        if att.load_action != MTLLoadAction::Clear || att.store_action != MTLStoreAction::Store {
            continue;
        }
        let m = &c.texture.meta;
        let kind = crate::mtl4::inline_clear_value_kind(m.mtl_format).ok_or(())?;
        let kernel = crate::mtl4::InlineClearKernel::select(m.ty, kind).ok_or(())?;
        let root = inline_clear_root(c.texture);
        inline_batch.record_root(enc, root);
        inline_batch.bind_kernel(mtl4, batch, enc, psos, kernel);

        let width = prep.rt_size.0.min(m.width);
        let height = prep.rt_size.1.min(m.height);
        let layers = match m.ty {
            MTLTextureType::Type2DArray => prep.layers.max(1).min(m.array_length),
            MTLTextureType::Type3D => prep.layers.max(1).min(m.depth),
            _ => 1,
        };
        let clear_args = crate::mtl4::InlineClearArgs::from_clear_color(
            c.texture.gpu_id,
            0,
            0,
            width as u32,
            height as u32,
            layers as u32,
            kind,
            att.clear_color,
        );
        let args_gpu = mtl4
            .tlab_copy_or_overflow(pod_bytes(&clear_args))
            .ok_or(())?;
        crate::mtl4::Mtl4Queue::arg_set_address(args, args_gpu, 0);
        crate::mtl4::Mtl4Queue::set_argument_table(enc, args);
        crate::mtl4::Mtl4Queue::dispatch_direct(
            enc,
            [width.div_ceil(8), height.div_ceil(8), layers],
            [8, 8, 1],
        );
        dispatched += 1;
    }

    if dispatched > 0 {
        InlineClearBatchState::note_dispatched(batch);
    }
    Ok(Some(dispatched))
}

/// Encode an eligible `Pass::ClearColorRects` directly on `MTL4ComputeCommandEncoder` without
/// clearing `prep.scratch` via a render pass + copying via blit. Participates in `inline_batch`
/// so consecutive disjoint clears share one pre-barrier and one deferred post-barrier.
fn encode_inline_clear_color_rects_mtl4(
    dev: &ProtocolObject<dyn MTLDevice>,
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    batch: &mut crate::mtl4::OpenBatch,
    inline_batch: &mut InlineClearBatchState,
    args: *mut std::ffi::c_void,
    target: &Texture,
    prep: &PreparedClearRect,
) -> Result<Option<u64>, ()> {
    if prep.regions.is_empty() || target.target_layers == 0 {
        return Ok(Some(0));
    }
    let psos_cell = mtl4.inline_clear_psos_cell();
    let psos = match psos_cell.get_or_init(|| crate::mtl4::InlineClearPsos::compile(dev)) {
        Ok(psos) => psos,
        Err(err) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(%err, "metal4: inline color clear PSO compile failed; falling back to scratch clear");
            });
            return Ok(None);
        }
    };

    let m = &target.meta;
    let kind = crate::mtl4::inline_clear_value_kind(m.mtl_format).ok_or(())?;
    let kernel = crate::mtl4::InlineClearKernel::select(m.ty, kind).ok_or(())?;
    let enc = inline_batch.begin_pass(mtl4, batch, false)?;
    let root = inline_clear_root(target);
    inline_batch.record_root(enc, root);
    inline_batch.bind_kernel(mtl4, batch, enc, psos, kernel);

    let clamped = parallel_submit::clamp_clear_color(prep.pf, prep.color);
    let layers = if m.ty == MTLTextureType::Type2DArray {
        target.target_layers.max(1).min(m.array_length)
    } else {
        1
    };
    let mut dispatched: u64 = 0;
    for &(dst_origin, sz) in &prep.regions {
        if sz[0] == 0 || sz[1] == 0 {
            continue;
        }
        let clear_args = crate::mtl4::InlineClearArgs::from_clear_color(
            target.gpu_id,
            dst_origin[0] as u32,
            dst_origin[1] as u32,
            sz[0] as u32,
            sz[1] as u32,
            layers as u32,
            kind,
            clamped,
        );
        let args_gpu = mtl4
            .tlab_copy_or_overflow(pod_bytes(&clear_args))
            .ok_or(())?;
        crate::mtl4::Mtl4Queue::arg_set_address(args, args_gpu, 0);
        crate::mtl4::Mtl4Queue::set_argument_table(enc, args);
        crate::mtl4::Mtl4Queue::dispatch_direct(
            enc,
            [sz[0].div_ceil(8), sz[1].div_ceil(8), layers],
            [8, 8, 1],
        );
        dispatched += 1;
    }

    if dispatched > 0 {
        InlineClearBatchState::note_dispatched(batch);
    }
    #[cfg(test)]
    crate::mtl4::note_inline_clear_barrier_for_test(
        crate::mtl4::InlineClearBarrierKind::RectInlined,
    );
    Ok(Some(dispatched))
}

pub(super) struct Mtl4ExecContext<'a> {
    pub(super) dev: &'a ProtocolObject<dyn MTLDevice>,
    pub(super) default_depth: &'a ProtocolObject<dyn MTLDepthStencilState>,
    pub(super) gates_pso: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) guest_kernels: Option<[&'a ProtocolObject<dyn MTLComputePipelineState>; 3]>,
    pub(super) depth_scratch: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    pub(super) pool_set_ids: &'a FastSet<usize>,
    pub(super) heap_sets: &'a [Retained<ProtocolObject<dyn MTLResidencySet>>],
    pub(super) rt_set: Option<&'a Retained<ProtocolObject<dyn MTLResidencySet>>>,
    pub(super) rt_ring_idx: Option<usize>,
    pub(super) hazard_untracked: bool,
    pub(super) trace_fails: bool,
    pub(super) max_batch_passes: usize,
    pub(super) batch_enabled: bool,
    pub(super) render_on: bool,
    pub(super) gate_dispatches: &'a std::sync::atomic::AtomicU64,
    pub(super) interp_inputs:
        Option<&'a std::cell::RefCell<crate::present_interp::InterpInputsCapture>>,
    pub(super) interp_capture: bool,
    pub(super) mtl4_upscale: Option<&'a std::sync::Mutex<metalfx_upscale::Mtl4Upscale>>,
}

pub(super) struct Mtl4ExecInput<'p, 'r> {
    pub(super) queue_id: usize,
    pub(super) queue_ordered: bool,
    pub(super) mtl4_arc: &'p std::sync::Arc<std::sync::Mutex<crate::mtl4::Mtl4QueueInner>>,
    pub(super) order_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub(super) reserved_serial: Option<(u64, u64)>,
    pub(super) reserved_order: Option<(u64, u64)>,
    pub(super) m3_epoch: u64,
    pub(super) incoming_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    pub(super) signal_pairs: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    pub(super) sync_signals: Option<&'p [(&'r crate::metal::Fence, u64)]>,
    pub(super) title_signals_count: usize,
    pub(super) signal_error: Option<String>,
    pub(super) passes: &'p [Pass<'r, Metal>],
    pub(super) compute_plans: &'p [Option<compute_hazards::PlannedPass<'r, 'r>>],
    pub(super) barrier_needs_alias: Option<&'p [Option<Vec<bool>>]>,
    pub(super) dedup_tables: Option<Mtl4DedupTables<'p>>,
    pub(super) prepared_renders: &'p mut [Option<PreparedRender>],
    pub(super) prepared_clears: &'p mut [Option<PreparedClearRect>],
    pub(super) guest: Vec<guest::Pending>,
}

pub(super) enum Mtl4ExecOutcome {
    Done {
        order_seq: Option<u64>,
        m3_epoch: u64,
    },
    CommittedErr {
        error: SubmitFailure,
        order_seq: Option<u64>,
        m3_epoch: u64,
    },
    Fallback {
        guest: Vec<guest::Pending>,
        order_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        signal_pairs: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    },
}

/// Shared Phase 2 Metal 4 submission executor used by BOTH the sync `TITLE` path and the
/// dedicated FIFO `metal-async-encode` worker thread (zero duplicated encoding code).
pub(super) fn execute_mtl4_submission(
    ctx: &Mtl4ExecContext<'_>,
    input: Mtl4ExecInput<'_, '_>,
    sync_owner: Option<(&Metal, &Queue)>,
) -> Mtl4ExecOutcome {
    let _activity = crate::mtl4::Mtl4SubmitActivityGuard::enter();
    let mut incoming_waits = input.incoming_waits;
    // Drop already-landed waits FIRST (critical on the async worker path where earlier GPU work
    // may have completed while the job sat in the channel).
    incoming_waits.retain(|(ev, raw)| *raw > 0 && ev.signaledValue() < *raw);
    // Deadlock prevention: if any incoming wait is NOT already satisfied on THIS queue (landed,
    // committed earlier on this queue, or waited/self-signaled inside this queue's OpenBatch),
    // flush ONLY other queues whose OpenBatch carries a pending signal for those awaited events.
    if !incoming_waits.is_empty() {
        {
            let inner = input.mtl4_arc.lock().unwrap_or_else(|e| e.into_inner());
            incoming_waits.retain(|(ev, raw)| !inner.wait_satisfied_on_queue(ev, *raw));
        }
        if !incoming_waits.is_empty() {
            let other_flushed =
                flush_other_mtl4_open_batches_for_waits(input.queue_id, &incoming_waits);
            if other_flushed > 0
                && let Some((metal, _)) = sync_owner
            {
                metal.note_mtl4_committed_cbs(other_flushed as u64);
                metal.retire_gate_rings(work_mark());
            }
            incoming_waits.retain(|(ev, raw)| *raw > 0 && ev.signaledValue() < *raw);
        }
    }

    let mut mtl4 = input.mtl4_arc.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((metal, _)) = sync_owner {
        metal.note_mtl4_committed_cbs(mtl4.take_unaccounted_commits());
    }
    if !incoming_waits.is_empty() {
        incoming_waits.retain(|(ev, raw)| !mtl4.wait_satisfied_on_queue(ev, *raw));
    }

    // If an open batch currently holds only queued waits (0 passes, 0 signals, 0 fills), merge
    // any additional incoming waits directly into it rather than committing an empty dummy CB.
    if !incoming_waits.is_empty()
        && let Some(b) = mtl4.open_batch.as_mut()
        && b.is_wait_only()
    {
        for (ev, raw) in incoming_waits.drain(..) {
            b.record_wait(ev, raw);
        }
    }

    // Pre-encode Open-CB Batching flush triggers: flush only on an unsatisfied external wait
    // (same-queue committed/self-signaled/already-waited events stay in the same CB), pass cap, or TLAB.
    let pre_flush_info = mtl4.open_batch.as_ref().and_then(|b| {
        let reason = if !incoming_waits.is_empty() {
            Some(crate::mtl4::FlushReason::Wait)
        } else if b.passes_encoded > 0
            && b.passes_encoded.saturating_add(input.passes.len()) > ctx.max_batch_passes
        {
            Some(crate::mtl4::FlushReason::PassCap)
        } else if mtl4.slot_remaining_tlab() < crate::mtl4::OPEN_BATCH_MIN_TLAB_BYTES {
            Some(crate::mtl4::FlushReason::Tlab)
        } else {
            None
        };
        reason.map(|r| (b.queue_id, b.serial, r))
    });
    if let Some((qid, b_serial, reason)) = pre_flush_info {
        if let Some((metal, queue)) = sync_owner {
            if let Err(error) = metal.flush_mtl4_open_batch_locked(queue, &mut mtl4, reason) {
                return Mtl4ExecOutcome::CommittedErr {
                    error,
                    order_seq: Some(mtl4.last_order_seq()),
                    m3_epoch: mtl4.last_m3_epoch(),
                };
            }
        } else {
            let _ = flush_mtl4_batch_commit_with_reason(&mut mtl4, reason);
            crate::mtl4::unregister_open_batch_queue(qid, b_serial);
        }
    }

    let mut order_event_opt = Some(input.order_event);
    let appended_to_existing = mtl4.has_open_batch();
    if !appended_to_existing {
        let (prior_order_seq, reserved_order_seq, m3_epoch, fence_started) =
            if let Some((prior, seq)) = input.reserved_order {
                (prior, seq, input.m3_epoch, false)
            } else if let Some((_, queue)) = sync_owner {
                (
                    queue.3.get(),
                    0,
                    queue.m3_submit_epoch(),
                    queue.fence_started(),
                )
            } else {
                (0, 0, input.m3_epoch, false)
            };
        // Same-queue consecutive Metal 4 submissions order via `barrierAfterQueueStages`
        // instead of a shared-event `waitForEvent` stall on `queue.2`.
        let same_mtl4_prev = !fence_started
            && prior_order_seq > 0
            && prior_order_seq == mtl4.last_order_seq()
            && mtl4.last_m3_epoch() == m3_epoch;
        if !same_mtl4_prev && !input.queue_ordered && m3_epoch != mtl4.last_m3_epoch() {
            crate::mtl4::note_mtl4_fallback("unordered_m3_prior");
            return Mtl4ExecOutcome::Fallback {
                guest: input.guest,
                order_event: order_event_opt.take().expect("order_event"),
                signal_pairs: input.signal_pairs,
            };
        }
        let Some(mark) = mtl4.begin_cb() else {
            crate::mtl4::note_mtl4_fallback("begin_cb_ring_exhausted");
            return Mtl4ExecOutcome::Fallback {
                guest: input.guest,
                order_event: order_event_opt.take().expect("order_event"),
                signal_pairs: input.signal_pairs,
            };
        };
        let (serial, end_serial) = match input.reserved_serial {
            Some(pair) => pair,
            None => {
                let s = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (s, s + 1)
            }
        };
        register_mtl4_open_serial(serial);
        incoming_waits.retain(|(ev, raw)| !mtl4.committed_event_satisfied(ev, *raw));
        mtl4.open_batch = Some(crate::mtl4::OpenBatch::open(
            &mut mtl4,
            mark,
            serial,
            end_serial,
            input.queue_id,
            same_mtl4_prev,
            prior_order_seq,
            order_event_opt.take().expect("order_event"),
            reserved_order_seq,
            m3_epoch,
            incoming_waits,
            0,
            ctx.trace_fails,
        ));
    }

    // Collect non-pool allocations against shared `extra_ids` under the leaf lock,
    // reusing empty scratch containers from `mtl4.collector_scratch` (never drops retained handles early).
    let mut collector = std::mem::take(&mut mtl4.collector_scratch);
    collector.clear_scratch();
    let mut has_render = !input.prepared_renders.is_empty();
    if has_render
        || input.passes.iter().any(|p| {
            matches!(
                p,
                Pass::Render(_) | Pass::ClearColorRects { .. } | Pass::Upscale(_)
            )
        })
    {
        mtl4.note_seen_render();
    }
    mtl4.with_extra_ids(|extra_ids| {
        if !input.guest.is_empty()
            && let Some([k0, k1, k2]) = ctx.guest_kernels
        {
            collector.retain_obj(&k0.retain());
            collector.retain_obj(&k1.retain());
            collector.retain_obj(&k2.retain());
            for job in &input.guest {
                for buf in job.buffers() {
                    let retained: Retained<ProtocolObject<dyn MTLBuffer>> = buf.retain();
                    collector.push_alloc(ProtocolObject::from_ref(&*retained), &retained, None);
                }
            }
        }
        if let Some(tables) = input.dedup_tables {
            // Fast path for async `OwnedPassBundle`: iterate deduplicated tables (~50 unique
            // objects) instead of re-scanning thousands of draws & dispatches.
            for b in tables.buffers {
                collector.push_buf(b, extra_ids);
            }
            for t in tables.textures {
                collector.push_tex(t, ctx.pool_set_ids, extra_ids);
            }
            for p in tables.compute_pipelines {
                collector.retain_obj(&p.0);
                collector.push_static_samplers(p.1.as_ref(), extra_ids);
            }
            if !tables.render_pipelines.is_empty() {
                has_render = true;
                for p in tables.render_pipelines {
                    collector.retain_obj(&p.pso);
                    if let Some(ref m) = p.mesh {
                        for extra in &m.more {
                            collector.retain_obj(extra);
                        }
                    }
                    if let Some(ref dil) = p.conservative_dilate {
                        collector.retain_obj(&dil.pso);
                        if let Some(ref p1) = dil.pso_1x {
                            collector.retain_obj(p1);
                        }
                    }
                    if let Some(ref dss) = p.depth {
                        collector.retain_obj(dss);
                    }
                    collector.push_static_samplers(p.vs_static.as_ref(), extra_ids);
                    collector.push_static_samplers(p.ps_static.as_ref(), extra_ids);
                    collector.push_static_samplers(p.object_static.as_ref(), extra_ids);
                }
            }
            for prep in input.prepared_clears.iter().flatten() {
                let scratch_tex = &prep.scratch.0;
                let scratch_alloc: &ProtocolObject<dyn MTLAllocation> =
                    ProtocolObject::from_ref(&**scratch_tex);
                let scratch_key = scratch_alloc
                    as *const ProtocolObject<dyn MTLAllocation>
                    as *const () as usize;
                if !extra_ids.contains(&scratch_key) {
                    collector.push_alloc(scratch_alloc, scratch_tex, None);
                }
            }
        } else {
            for (pass_idx, pass) in input.passes.iter().enumerate() {
                match pass {
                    Pass::Compute(dispatches) => {
                        for d in *dispatches {
                            collector.retain_obj(&d.pipeline.0);
                            collector.push_static_samplers(d.pipeline.1.as_ref(), extra_ids);
                            for b in &d.resources {
                                collector.push_buf(b, extra_ids);
                            }
                            if let Some((b, _)) = d.indirect {
                                collector.push_buf(b, extra_ids);
                            }
                            if let Some((b, _, _)) = d.count {
                                collector.push_buf(b, extra_ids);
                            }
                        }
                    }
                    Pass::Blit(ops) => {
                        for op in ops {
                            match op {
                                BlitOp::CopyDepthPlane { texture, color, .. } => {
                                    collector.push_tex(texture, ctx.pool_set_ids, extra_ids);
                                    collector.push_tex(color, ctx.pool_set_ids, extra_ids);
                                }
                                BlitOp::Fill { dst, .. } => collector.push_buf(dst.0, extra_ids),
                                BlitOp::Copy { src, dst, .. } => {
                                    collector.push_buf(src.0, extra_ids);
                                    collector.push_buf(dst.0, extra_ids);
                                }
                                BlitOp::CopyTexture { src, dst, .. } => {
                                    collector.push_tex(src, ctx.pool_set_ids, extra_ids);
                                    collector.push_tex(dst, ctx.pool_set_ids, extra_ids);
                                }
                                BlitOp::CopyBufferToTexture { src, dst, .. } => {
                                    collector.push_buf(src.0, extra_ids);
                                    collector.push_tex(dst, ctx.pool_set_ids, extra_ids);
                                }
                                BlitOp::CopyTextureToBuffer { src, dst, .. } => {
                                    collector.push_tex(src, ctx.pool_set_ids, extra_ids);
                                    collector.push_buf(dst.0, extra_ids);
                                }
                            }
                        }
                    }
                    Pass::Render(rp) if ctx.render_on => {
                        if input
                            .prepared_renders
                            .get(pass_idx)
                            .is_none_or(Option::is_none)
                        {
                            continue;
                        }
                        has_render = true;
                        for c in &rp.color {
                            collector.push_tex(c.texture, ctx.pool_set_ids, extra_ids);
                        }
                        if let Some(dp) = &rp.depth {
                            collector.push_tex(dp.texture, ctx.pool_set_ids, extra_ids);
                        }
                        for d in &rp.draws {
                            collector.retain_obj(&d.pipeline.pso);
                            if let Some(ref m) = d.pipeline.mesh {
                                for extra in &m.more {
                                    collector.retain_obj(extra);
                                }
                            }
                            if let Some(ref dil) = d.pipeline.conservative_dilate {
                                collector.retain_obj(&dil.pso);
                                if let Some(ref p1) = dil.pso_1x {
                                    collector.retain_obj(p1);
                                }
                            }
                            if let Some(ref dss) = d.pipeline.depth {
                                collector.retain_obj(dss);
                            }
                            collector.push_static_samplers(d.pipeline.vs_static.as_ref(), extra_ids);
                            collector.push_static_samplers(d.pipeline.ps_static.as_ref(), extra_ids);
                            collector.push_static_samplers(
                                d.pipeline.object_static.as_ref(),
                                extra_ids,
                            );
                            for b in &d.resources {
                                collector.push_buf(b, extra_ids);
                            }
                            for &(_, b, _) in &d.vertex_buffers {
                                collector.push_buf(b, extra_ids);
                            }
                            if let Some((b, _)) = d.index_buffer {
                                collector.push_buf(b, extra_ids);
                            }
                            if let Some((b, _)) = d.indirect {
                                collector.push_buf(b, extra_ids);
                            }
                            if let Some((b, _, _)) = d.count {
                                collector.push_buf(b, extra_ids);
                            }
                        }
                    }
                    Pass::ClearColorRects { target, .. } if ctx.render_on => {
                        if let Some(Some(prep)) = input.prepared_clears.get(pass_idx) {
                            collector.push_tex(target, ctx.pool_set_ids, extra_ids);
                            let scratch_tex = &prep.scratch.0;
                            let scratch_alloc: &ProtocolObject<dyn MTLAllocation> =
                                ProtocolObject::from_ref(&**scratch_tex);
                            let scratch_key = scratch_alloc
                                as *const ProtocolObject<dyn MTLAllocation>
                                as *const () as usize;
                            if !extra_ids.contains(&scratch_key) {
                                collector.push_alloc(scratch_alloc, scratch_tex, None);
                            }
                        }
                    }
                    Pass::Upscale(up) if up.capture_only => {
                        collector.push_tex(&up.depth, ctx.pool_set_ids, extra_ids);
                        collector.push_tex(&up.motion, ctx.pool_set_ids, extra_ids);
                    }
                    Pass::Upscale(up) => {
                        collector.push_tex(&up.color, ctx.pool_set_ids, extra_ids);
                        collector.push_tex(&up.depth, ctx.pool_set_ids, extra_ids);
                        collector.push_tex(&up.motion, ctx.pool_set_ids, extra_ids);
                        collector.push_tex(&up.output, ctx.pool_set_ids, extra_ids);
                        if let Some(ref out2) = up.output2 {
                            collector.push_tex(out2, ctx.pool_set_ids, extra_ids);
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(buf) = ctx.depth_scratch {
            let retained = buf.retain();
            collector.push_transient_alloc(ProtocolObject::from_ref(&*retained), &retained);
        }
        if let Some(pso) = ctx.gates_pso {
            collector.retain_obj(&pso.retain());
        }
        if has_render {
            collector.retain_obj(&ctx.default_depth.retain());
        }
    });

    let mut batch = mtl4.open_batch.take().expect("open_batch initialized");
    if appended_to_existing {
        batch.unbarriered_render_roots.clear();
    }
    // Commit newly-seen sticky allocations eagerly (0 commits in steady state) so `extra_ids`
    // fast-path deduplicates subsequent submits inside the same OpenBatch.
    let had_new_extra = !collector.extra_allocs.is_empty();
    if had_new_extra {
        mtl4.ensure_extra_allocations(&collector.extra_allocs);
    }
    batch.add_transient_ptrs(&collector.transient_ptrs);
    if !collector.retained.is_empty() {
        if had_new_extra {
            mtl4.with_extra_ids(|extra_ids| {
                collector.retained.retain(|obj| {
                    let key = Retained::as_ptr(obj) as *const () as usize;
                    !extra_ids.contains(&key) && batch.seen_retained.insert(key)
                });
            });
        } else {
            // Steady state (`extra_allocs` empty): lock #1 already filtered `extra_ids`; skip lock #2.
            collector.retained.retain(|obj| {
                let key = Retained::as_ptr(obj) as *const () as usize;
                batch.seen_retained.insert(key)
            });
        }
        if !collector.retained.is_empty() {
            mtl4.retain_drain_for_active_slot(&mut collector.retained);
        }
    }
    // Scratch containers are now empty of retained handles (`retained` moved into the active slot
    // and `extra_allocs` copied into `Mtl4ExtraResidency`); recycle their heap capacity.
    collector.clear_scratch();
    mtl4.collector_scratch = collector;
    for set in ctx.heap_sets {
        mtl4.ensure_queue_residency_set(set);
    }
    if let Some(rt_set) = ctx.rt_set {
        mtl4.ensure_queue_residency_set(rt_set);
    }

    let mut compute_dispatches_count: u64 = 0;
    let mut compute_barriers_full_count: u64 = 0;
    let mut compute_barriers_buffers_count: u64 = 0;
    let mut gate_records_count: u64 = 0;
    let mut gate_dispatches_count: u64 = 0;
    let mut render_passes_count: u64 = 0;
    let mut clear_passes_count: u64 = 0;
    let mut had_any_compute = false;
    let mut gate_table_bytes: Vec<u8> = Vec::new();
    let mut hoisted_gate_slots: Vec<u32> = Vec::new();
    let mut hoisted_gate_addrs: Vec<u64> = Vec::new();
    let hoist_render_gates_on = crate::mtl4::mtl4_hoist_render_gates_enabled();
    let mut hoisted_render_run_end: usize = 0;
    let mut hoisted_render_slices: Vec<Option<HoistedRenderGateSlice>> = Vec::new();
    let mut hoisted_render_records: Vec<GateRecord<'_>> = Vec::new();
    let mut hoisted_render_pass_offsets: Vec<(usize, Vec<Option<usize>>, usize, usize)> = Vec::new();
    let args = mtl4.args_raw();
    let mut inline_clear_batch = InlineClearBatchState::default();

    let encode_ok = (|| -> Result<(), ()> {
        // Encode `guest::Pending` descriptor translation jobs directly on the open
        // `MTL4ComputeCommandEncoder` via `dispatch_threads` before `input.passes`.
        if !input.guest.is_empty() {
            let [translate, compare, translate_compact] = ctx.guest_kernels.ok_or(())?;
            let (enc, _) = ensure_compute_enc_mtl4(
                &mut mtl4,
                &mut batch,
                crate::mtl4::STAGE_DISPATCH,
                false,
            )?;
            let mut prev_heap: Option<usize> = None;
            for job in input.guest.iter() {
                let heap_ptr = job.heap_ptr();
                if prev_heap == Some(heap_ptr) {
                    crate::mtl4::Mtl4Queue::barrier_stages(
                        enc,
                        crate::mtl4::STAGE_DISPATCH,
                        crate::mtl4::STAGE_DISPATCH,
                    );
                }
                prev_heap = Some(heap_ptr);
                for (index, buf) in job.buffers().into_iter().enumerate() {
                    crate::mtl4::Mtl4Queue::arg_set_address(args, buf.gpuAddress(), index);
                }
                let params_gpu = mtl4
                    .tlab_copy_or_overflow(pod_bytes(job.params()))
                    .ok_or(())?;
                crate::mtl4::Mtl4Queue::arg_set_address(args, params_gpu, 7);
                let count = job.count();
                let dispatch_guest = |pipe: &ProtocolObject<dyn MTLComputePipelineState>| {
                    let tg = count.min(pipe.threadExecutionWidth()).max(1);
                    crate::mtl4::Mtl4Queue::set_pipeline(enc, pipe);
                    crate::mtl4::Mtl4Queue::set_argument_table(enc, args);
                    crate::mtl4::Mtl4Queue::dispatch_threads(enc, [count, 1, 1], [tg, 1, 1]);
                };
                dispatch_guest(if job.compact() {
                    translate_compact
                } else {
                    translate
                });
                if job.params().flags & 1 != 0 {
                    crate::mtl4::Mtl4Queue::barrier_stages(
                        enc,
                        crate::mtl4::STAGE_DISPATCH,
                        crate::mtl4::STAGE_DISPATCH,
                    );
                    dispatch_guest(compare);
                }
            }
            batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
            batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
            batch.cb_last_stages |= batch.enc_all_stages;
            batch.cb_ended_render_only = false;
        }

        for (pass_idx, pass) in input.passes.iter().enumerate() {
            match pass {
                Pass::Compute(dispatches) => {
                    inline_clear_batch.flush(&mut batch);
                    let planned = input
                        .compute_plans
                        .get(pass_idx)
                        .and_then(Option::as_ref)
                        .ok_or(())?;
                    let active = &planned.active;
                    if active.is_empty() {
                        if dispatches.iter().any(|d| d.barrier_before.is_set()) {
                            batch.unbarriered_render_roots.clear();
                            batch.pending_queue_render_only = false;
                        }
                        if dispatches
                            .iter()
                            .any(|d| d.barrier_before == crate::backend::BarrierBefore::Aliasing)
                        {
                            batch.pending_aliasing = true;
                        }
                        continue;
                    }
                    let needs_aliasing = first_compute_needs_aliasing(dispatches);
                    let (enc, emitted_first_aliasing) = ensure_compute_enc_mtl4(
                        &mut mtl4,
                        &mut batch,
                        crate::mtl4::STAGE_DISPATCH,
                        needs_aliasing,
                    )?;
                    if emitted_first_aliasing && needs_aliasing {
                        compute_barriers_full_count += 1;
                    }

                    let push_gate_record =
                        |out: &mut Vec<u8>,
                         bd: &crate::backend::Dispatch<'_, Metal>,
                         rec: (&crate::metal::Buffer, *const u8)| {
                            let counted = u32::from(bd.count.is_some());
                            let (cnt_buf, cnt_at, idx) = bd.count.unwrap_or((rec.0, rec.1, 0));
                            let pipe = Retained::as_ptr(&bd.pipeline.0) as *const u8 as usize as u32;
                            out.extend(cnt_buf.gpu_address_at(cnt_at).to_le_bytes());
                            out.extend(rec.0.gpu_address_at(rec.1).to_le_bytes());
                            for w in [idx, 3u32, counted, 2u32, pipe, 0u32] {
                                out.extend(w.to_le_bytes());
                            }
                        };

                    // Hoist all independent indirect `gates_pso` records into ONE pass-start
                    // dispatch + ONE barrier so independent waves avoid per-wave GPU stalls.
                    let hoisted_count = if crate::mtl4::mtl4_hoist_compute_gates_enabled() {
                        compute_hazards::hoist_independent_compute_gates(
                            active,
                            &mut hoisted_gate_slots,
                        )
                    } else {
                        hoisted_gate_slots.clear();
                        hoisted_gate_slots.resize(active.len(), u32::MAX);
                        0
                    };
                    hoisted_gate_addrs.clear();
                    hoisted_gate_addrs.resize(active.len(), 0);
                    if hoisted_count > 0 {
                        gate_table_bytes.clear();
                        for (idx, &(bd, _)) in active.iter().enumerate() {
                            if hoisted_gate_slots[idx] != u32::MAX
                                && let Some(rec) = bd.indirect
                            {
                                push_gate_record(&mut gate_table_bytes, bd, rec);
                            }
                        }
                        let pso = ctx.gates_pso.ok_or(())?;
                        let tbl_gpu = mtl4
                            .tlab_copy_or_overflow(&gate_table_bytes)
                            .ok_or(())?;
                        let out_bytes = hoisted_count.checked_mul(GATE_STRIDE).ok_or(())?;
                        let (out_gpu, _) = mtl4.tlab_alloc_or_overflow(out_bytes).ok_or(())?;
                        let trace_words: [u32; 4] = [0, 0, hoisted_count as u32, 0];
                        let trace_gpu = mtl4
                            .tlab_copy_or_overflow(pod_bytes(&trace_words))
                            .ok_or(())?;
                        crate::mtl4::Mtl4Queue::set_pipeline(enc, pso);
                        crate::mtl4::Mtl4Queue::arg_set_address(args, tbl_gpu, 20);
                        crate::mtl4::Mtl4Queue::arg_set_address(args, out_gpu, 22);
                        crate::mtl4::Mtl4Queue::arg_set_address(args, trace_gpu, 24);
                        crate::mtl4::Mtl4Queue::arg_set_address(args, out_gpu, 25);
                        crate::mtl4::Mtl4Queue::set_argument_table(enc, args);
                        let width = hoisted_count.min(64);
                        crate::mtl4::Mtl4Queue::dispatch_direct(
                            enc,
                            [hoisted_count.div_ceil(width), 1, 1],
                            [width, 1, 1],
                        );
                        crate::mtl4::Mtl4Queue::barrier_stages(
                            enc,
                            crate::mtl4::STAGE_DISPATCH,
                            crate::mtl4::STAGE_DISPATCH,
                        );
                        for (idx, &slot) in hoisted_gate_slots.iter().enumerate() {
                            if slot != u32::MAX {
                                hoisted_gate_addrs[idx] =
                                    out_gpu + (slot as usize * GATE_STRIDE) as u64;
                            }
                        }
                        gate_records_count += hoisted_count as u64;
                        gate_dispatches_count += 1;
                    }

                    let mut wave_end = 0usize;
                    let mut wave_gate_out_gpu: u64 = 0;
                    let mut wave_gate_idx = 0usize;
                    let mut last_pso: Option<usize> = None;
                    let mut compute_arg_cache = crate::mtl4::StageArgCache::default();
                    let mut compute_table_bound = false;
                    for (i, &(d, before)) in active.iter().enumerate() {
                        let planned_scope = planned.planned_scope[i];
                        if before.is_set()
                            && planned_scope != compute_hazards::PlannedScope::None
                            && !(i == 0 && emitted_first_aliasing)
                        {
                            if before == crate::backend::BarrierBefore::Aliasing {
                                if i == 0 {
                                    crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                                        enc,
                                        crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
                                        crate::mtl4::STAGE_DISPATCH,
                                    );
                                    batch.unbarriered_render_roots.clear();
                                } else {
                                    crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                                        enc,
                                        crate::mtl4::STAGE_DISPATCH,
                                        crate::mtl4::STAGE_DISPATCH,
                                    );
                                }
                                compute_barriers_full_count += 1;
                            } else if i > 0 {
                                // On Apple Silicon Metal 4, emit `Device | ResourceAlias`
                                // (`barrier_stages_aliasing`) on any barrier touching aliased
                                // `MTLHeap` allocations or unresolved non-`Buffers` scopes. Global
                                // guest `va_aliases` (`PoolTable::has_va_aliases` via `host.rs`) is
                                // not a Metal resource alias because aliased Xbox guest VAs resolve
                                // to the identical `pool.buf.gpuAddress() + offset`.
                                let needs_alias = input
                                    .barrier_needs_alias
                                    .and_then(|v| v.get(pass_idx))
                                    .and_then(Option::as_deref)
                                    .and_then(|flags| flags.get(i).copied())
                                    .or_else(|| {
                                        planned
                                            .barrier_needs_alias
                                            .as_deref()
                                            .and_then(|flags| flags.get(i).copied())
                                    })
                                    .unwrap_or_else(|| {
                                        compute_hazards::mtl4_barrier_needs_resource_alias(
                                            planned_scope,
                                            planned
                                                .resource_barriers
                                                .get(i)
                                                .and_then(Option::as_deref),
                                            false,
                                        )
                                    })
                                    || (crate::mtl4::mtl4_intra_aliasing_enabled()
                                        && !matches!(
                                            planned_scope,
                                            compute_hazards::PlannedScope::Buffers
                                                | compute_hazards::PlannedScope::ExecOnly
                                        ));
                                if needs_alias {
                                    crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                                        enc,
                                        crate::mtl4::STAGE_DISPATCH,
                                        crate::mtl4::STAGE_DISPATCH,
                                    );
                                    compute_barriers_full_count += 1;
                                } else if planned_scope == compute_hazards::PlannedScope::ExecOnly {
                                    crate::mtl4::Mtl4Queue::barrier_stages_exec(
                                        enc,
                                        crate::mtl4::STAGE_DISPATCH,
                                        crate::mtl4::STAGE_DISPATCH,
                                    );
                                    compute_barriers_buffers_count += 1;
                                } else {
                                    crate::mtl4::Mtl4Queue::barrier_stages(
                                        enc,
                                        crate::mtl4::STAGE_DISPATCH,
                                        crate::mtl4::STAGE_DISPATCH,
                                    );
                                    compute_barriers_buffers_count += 1;
                                }
                            }
                        }
                        if i >= wave_end {
                            let mut end = i + 1;
                            while end < active.len() && !active[end].1.is_set() {
                                end += 1;
                            }
                            gate_table_bytes.clear();
                            let mut n_recs = 0usize;
                            for (k, &(bd, _)) in active[i..end].iter().enumerate() {
                                if hoisted_gate_addrs[i + k] == 0
                                    && let Some(rec) = bd.indirect
                                {
                                    push_gate_record(&mut gate_table_bytes, bd, rec);
                                    n_recs += 1;
                                }
                            }
                            if n_recs > 0 {
                                let pso = ctx.gates_pso.ok_or(())?;
                                let tbl_gpu = mtl4
                                    .tlab_copy_or_overflow(&gate_table_bytes)
                                    .ok_or(())?;
                                let out_bytes = n_recs.checked_mul(GATE_STRIDE).ok_or(())?;
                                let (out_gpu, _) =
                                    mtl4.tlab_alloc_or_overflow(out_bytes).ok_or(())?;
                                let trace_words: [u32; 4] = [0, 0, n_recs as u32, 0];
                                let trace_gpu = mtl4
                                    .tlab_copy_or_overflow(pod_bytes(&trace_words))
                                    .ok_or(())?;
                                crate::mtl4::Mtl4Queue::set_pipeline(enc, pso);
                                last_pso = None;
                                crate::mtl4::Mtl4Queue::arg_set_address(args, tbl_gpu, 20);
                                crate::mtl4::Mtl4Queue::arg_set_address(args, out_gpu, 22);
                                crate::mtl4::Mtl4Queue::arg_set_address(args, trace_gpu, 24);
                                crate::mtl4::Mtl4Queue::arg_set_address(args, out_gpu, 25);
                                crate::mtl4::Mtl4Queue::set_argument_table(enc, args);
                                compute_table_bound = false;
                                let width = n_recs.min(64);
                                crate::mtl4::Mtl4Queue::dispatch_direct(
                                    enc,
                                    [n_recs.div_ceil(width), 1, 1],
                                    [width, 1, 1],
                                );
                                crate::mtl4::Mtl4Queue::barrier_stages(
                                    enc,
                                    crate::mtl4::STAGE_DISPATCH,
                                    crate::mtl4::STAGE_DISPATCH,
                                );
                                wave_gate_out_gpu = out_gpu;
                                wave_gate_idx = 0;
                                gate_records_count += n_recs as u64;
                                gate_dispatches_count += 1;
                            }
                            wave_end = end;
                        }
                        let pso_ptr = Retained::as_ptr(&d.pipeline.0) as *const () as usize;
                        if last_pso != Some(pso_ptr) {
                            crate::mtl4::Mtl4Queue::set_pipeline(enc, &d.pipeline.0);
                            last_pso = Some(pso_ptr);
                        }
                        let res_heap_gpu = d.heaps.resource.map_or(0, |h| h.gpu_address);
                        let smp_heap_gpu = d.heaps.sampler.map_or(0, |h| h.gpu_address);
                        let hw_rt_off = d.pipeline.3.then_some(d.pipeline.4).flatten();
                        let dirty = if let (Some(offset), Some(ring_idx)) =
                            (hw_rt_off, ctx.rt_ring_idx)
                        {
                            StaticSamplers::with_args(d.pipeline.1.as_ref(), &d.root.0, |root| {
                                with_root_mut_scratch(root, offset as usize + 4, |scratch| {
                                    if let Some(heap) = d.heaps.resource {
                                        let base_slot = heap.count()
                                            + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING)
                                                * crate::bvh_metal::VRT1_HEADER_COUNT;
                                        let off = offset as usize;
                                        scratch[off..off + 4]
                                            .copy_from_slice(&(base_slot as u32).to_le_bytes());
                                    }
                                    mtl4.bind_root_cached(
                                        args,
                                        &mut compute_arg_cache,
                                        scratch,
                                        res_heap_gpu,
                                        smp_heap_gpu,
                                    )
                                })
                            })
                        } else {
                            StaticSamplers::with_args(d.pipeline.1.as_ref(), &d.root.0, |root| {
                                mtl4.bind_root_cached(
                                    args,
                                    &mut compute_arg_cache,
                                    root,
                                    res_heap_gpu,
                                    smp_heap_gpu,
                                )
                            })
                        }
                        .ok_or(())?;
                        if dirty || !compute_table_bound {
                            crate::mtl4::Mtl4Queue::set_argument_table(enc, args);
                            compute_table_bound = true;
                        }
                        if d.indirect.is_some() {
                            let ind_gpu = if hoisted_gate_addrs[i] != 0 {
                                hoisted_gate_addrs[i]
                            } else {
                                let at = (wave_gate_idx * GATE_STRIDE) as u64;
                                wave_gate_idx += 1;
                                wave_gate_out_gpu + at
                            };
                            crate::mtl4::Mtl4Queue::dispatch_indirect(
                                enc,
                                ind_gpu,
                                d.threads_per_group,
                            );
                        } else {
                            crate::mtl4::Mtl4Queue::dispatch_direct(
                                enc,
                                d.groups,
                                d.threads_per_group,
                            );
                        }
                        compute_dispatches_count += 1;
                    }
                    had_any_compute = true;
                    batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
                    batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
                    batch.cb_last_stages |= batch.enc_all_stages;
                    batch.cb_ended_render_only = false;
                }
                Pass::Blit(ops) => {
                    inline_clear_batch.flush(&mut batch);
                    if copy_back::blit_ops_needing_encoder(ops) == 0 {
                        batch.unbarriered_render_roots.clear();
                        batch.pending_queue_render_only = false;
                        continue;
                    }
                    let needs_alias_before = ops.iter().any(|op| {
                        copy_back::blit_op_encodes_work(op)
                            && matches!(
                                op,
                                BlitOp::CopyTexture { .. }
                                    | BlitOp::CopyBufferToTexture { .. }
                                    | BlitOp::CopyTextureToBuffer { .. }
                                    | BlitOp::CopyDepthPlane { .. }
                                    | BlitOp::Copy { len: 4096.., .. }
                            )
                    });
                    let (enc, _) = ensure_compute_enc_mtl4(
                        &mut mtl4,
                        &mut batch,
                        crate::mtl4::STAGE_BLIT,
                        needs_alias_before,
                    )?;
                    let Some(had_any_op) = encode_blit_mtl4(
                        ctx.dev,
                        ctx.hazard_untracked,
                        &mut mtl4,
                        &mut batch,
                        enc,
                        ops,
                        ctx.depth_scratch,
                    ) else {
                        return Err(());
                    };
                    if had_any_op {
                        batch.enc_last_stage = crate::mtl4::STAGE_BLIT;
                        batch.enc_all_stages |= crate::mtl4::STAGE_BLIT;
                        batch.cb_last_stages |= batch.enc_all_stages;
                        batch.cb_ended_render_only = false;
                    }
                }
                Pass::Render(rp) if ctx.render_on => {
                    let Some(prep) = input.prepared_renders.get_mut(pass_idx).and_then(Option::take)
                    else {
                        inline_clear_batch.flush(&mut batch);
                        if rp.barrier_before {
                            batch.unbarriered_render_roots.clear();
                            batch.pending_queue_render_only = false;
                            batch.cb_ended_render_only = false;
                            if batch.open_compute_enc.is_none() && batch.pending_queue_stages == 0 {
                                batch.pending_queue_stages =
                                    crate::mtl4::STAGE_ALL_UNIFIED_RENDER;
                            }
                            if batch.cb_last_stages == 0 {
                                batch.cb_last_stages = crate::mtl4::STAGE_ALL_UNIFIED_RENDER;
                            }
                        }
                        continue;
                    };
                    if rp.draws.is_empty() {
                        if crate::mtl4::mtl4_inline_color_clears_enabled() {
                            match classify_inline_color_clear_mtl4(rp) {
                                InlineColorClearCheck::Eligible => {
                                    if let Some(dispatched) = encode_inline_color_clears_mtl4(
                                        ctx.dev,
                                        &mut mtl4,
                                        &mut batch,
                                        &mut inline_clear_batch,
                                        args,
                                        rp,
                                        &prep,
                                    )? {
                                        crate::mtl4::note_mtl4_inline_clear_outcome(
                                            crate::mtl4::InlineClearOutcome::Inlined,
                                        );
                                        compute_dispatches_count += dispatched;
                                        clear_passes_count += 1;
                                        continue;
                                    }
                                    crate::mtl4::note_mtl4_inline_clear_outcome(
                                        crate::mtl4::InlineClearOutcome::UnsupportedFmtOrType,
                                    );
                                }
                                InlineColorClearCheck::DepthOrStencil => {
                                    crate::mtl4::note_mtl4_inline_clear_outcome(
                                        crate::mtl4::InlineClearOutcome::DepthOrStencil,
                                    );
                                }
                                InlineColorClearCheck::NoShaderWrite => {
                                    crate::mtl4::note_mtl4_inline_clear_outcome(
                                        crate::mtl4::InlineClearOutcome::NoShaderWrite,
                                    );
                                }
                                InlineColorClearCheck::UnsupportedFmtOrType => {
                                    crate::mtl4::note_mtl4_inline_clear_outcome(
                                        crate::mtl4::InlineClearOutcome::UnsupportedFmtOrType,
                                    );
                                }
                                InlineColorClearCheck::FlagOff
                                | InlineColorClearCheck::NotZeroDraw => {}
                            }
                        }
                        inline_clear_batch.flush(&mut batch);
                        // Fast path for 0-draw (clear-only) render passes: skip gate hoisting/collection,
                        // UAV/indirect scans, and draw encoder setup while preserving exact barrier semantics.
                        if let Some(cenc) = batch.open_compute_enc.take() {
                            mtl4.close_encoder(cenc);
                            if batch.enc_all_stages != 0 {
                                batch.pending_queue_stages |= batch.enc_all_stages;
                                batch.pending_queue_render_only = false;
                            }
                            batch.enc_last_stage = 0;
                            batch.enc_all_stages = 0;
                        }
                        let renc = mtl4.open_pooled_render_encoder(&prep).ok_or(())?;
                        if batch.pending_queue_stages != 0 {
                            if batch.pending_aliasing {
                                crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                                    renc,
                                    batch.pending_queue_stages,
                                    crate::mtl4::STAGE_RENDER_ALL,
                                );
                            } else if batch.pending_queue_render_only && rr_frag_wait_enabled() {
                                crate::mtl4::Mtl4Queue::barrier_after_queue(
                                    renc,
                                    crate::mtl4::STAGE_FRAGMENT,
                                    crate::mtl4::STAGE_FRAGMENT,
                                );
                            } else {
                                crate::mtl4::Mtl4Queue::barrier_after_queue(
                                    renc,
                                    batch.pending_queue_stages,
                                    crate::mtl4::STAGE_RENDER_ALL,
                                );
                            }
                            batch.unbarriered_render_roots.clear();
                        } else if batch.pending_aliasing {
                            crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                                renc,
                                crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
                                crate::mtl4::STAGE_RENDER_ALL,
                            );
                            batch.unbarriered_render_roots.clear();
                        }
                        mtl4.close_encoder(renc);
                        // 0-draw render pass: never wipe prior `pending_queue_stages` or
                        // `pending_aliasing` so subsequent encoders still wait on earlier stages.
                        batch.pending_queue_stages |= crate::mtl4::STAGE_RENDER_ALL;
                        batch.pending_queue_render_only = false;
                        batch.cb_last_stages |= batch.pending_queue_stages;
                        batch.cb_ended_render_only = false;
                        render_passes_count += 1;
                        continue;
                    }
                    inline_clear_batch.flush(&mut batch);
                    let (gates, gated_gpu, allow_hoisted_indirect) = if hoist_render_gates_on {
                        if pass_idx >= hoisted_render_run_end {
                            let planned_end =
                                mtl4_render_gate_hoist_run_end(input.passes, pass_idx);
                            if hoisted_render_slices.len() < input.passes.len() {
                                hoisted_render_slices.resize_with(input.passes.len(), || None);
                            }
                            hoisted_render_records.clear();
                            hoisted_render_pass_offsets.clear();
                            let mut actual_end = pass_idx;
                            for k in pass_idx..planned_end {
                                let Pass::Render(rp_k) = &input.passes[k] else {
                                    break;
                                };
                                let rt_size_k = if k == pass_idx {
                                    Some(prep.rt_size)
                                } else {
                                    match input.prepared_renders.get(k).and_then(Option::as_ref) {
                                        Some(p) => Some(p.rt_size),
                                        None => {
                                            actual_end = k + 1;
                                            continue;
                                        }
                                    }
                                };
                                let (g_k, recs_k) = collect_render_gate_records(rp_k, rt_size_k);
                                let rec_count = recs_k.len();
                                if k > pass_idx
                                    && hoisted_render_records.len().saturating_add(rec_count)
                                        > MTL4_RENDER_GATE_HOIST_MAX_RECORDS
                                {
                                    break;
                                }
                                let rec_base = hoisted_render_records.len();
                                hoisted_render_records.extend(recs_k);
                                hoisted_render_pass_offsets.push((k, g_k, rec_base, rec_count));
                                actual_end = k + 1;
                            }
                            let batch_out_gpu = dispatch_render_gates_mtl4(
                                &mut mtl4,
                                &mut batch,
                                ctx.gates_pso,
                                &hoisted_render_records,
                                &mut gate_table_bytes,
                                &mut gate_records_count,
                                &mut gate_dispatches_count,
                            )?;
                            for (k, g_k, rec_base, rec_count) in
                                hoisted_render_pass_offsets.drain(..)
                            {
                                let slice_gpu = match batch_out_gpu {
                                    Some(base) if rec_count > 0 => {
                                        base + (rec_base * GATE_STRIDE) as u64
                                    }
                                    _ => 0,
                                };
                                hoisted_render_slices[k] = Some(HoistedRenderGateSlice {
                                    gates: g_k,
                                    out_gpu_slice: slice_gpu,
                                    record_count: rec_count,
                                    from_prior_hoist: batch_out_gpu.is_some()
                                        && rec_count > 0
                                        && k > pass_idx,
                                });
                            }
                            hoisted_render_run_end = actual_end;
                        }
                        if let Some(slice) = hoisted_render_slices
                            .get_mut(pass_idx)
                            .and_then(Option::take)
                        {
                            let g_gpu = (slice.record_count > 0).then_some(slice.out_gpu_slice);
                            (slice.gates, g_gpu, slice.from_prior_hoist)
                        } else {
                            let (gates, records) =
                                collect_render_gate_records(rp, Some(prep.rt_size));
                            let gated_gpu = dispatch_render_gates_mtl4(
                                &mut mtl4,
                                &mut batch,
                                ctx.gates_pso,
                                &records,
                                &mut gate_table_bytes,
                                &mut gate_records_count,
                                &mut gate_dispatches_count,
                            )?;
                            (gates, gated_gpu, false)
                        }
                    } else {
                        let (gates, records) = collect_render_gate_records(rp, Some(prep.rt_size));
                        let gated_gpu = dispatch_render_gates_mtl4(
                            &mut mtl4,
                            &mut batch,
                            ctx.gates_pso,
                            &records,
                            &mut gate_table_bytes,
                            &mut gate_records_count,
                            &mut gate_dispatches_count,
                        )?;
                        (gates, gated_gpu, false)
                    };
                    if let Some(cenc) = batch.open_compute_enc.take() {
                        mtl4.close_encoder(cenc);
                        if batch.enc_all_stages != 0 {
                            batch.pending_queue_stages |= batch.enc_all_stages;
                            batch.pending_queue_render_only = false;
                        }
                        batch.enc_last_stage = 0;
                        batch.enc_all_stages = 0;
                    }
                    let writes_uav = parallel_submit::render_pass_writes_uav(rp);
                    let has_aliasable_attachment = render_pass_has_aliasable_attachment(rp);
                    let has_indirect_draw = rp
                        .draws
                        .iter()
                        .any(|d| d.indirect.is_some() || d.count.is_some());
                    let can_defer_disjoint = batch.pending_queue_stages != 0
                        && crate::mtl4::mtl4_render_disjoint_defer_enabled()
                        && batch.pending_queue_render_only
                        && !batch.pending_aliasing
                        && !rp.barrier_before
                        && !writes_uav
                        && !has_aliasable_attachment
                        && !(allow_hoisted_indirect && gated_gpu.is_some())
                        && !has_indirect_draw
                        && render_pass_has_attachments(rp)
                        && !batch.unbarriered_render_roots.is_empty()
                        && !render_pass_overlaps_roots(rp, &batch.unbarriered_render_roots);
                    let renc = mtl4.open_pooled_render_encoder(&prep).ok_or(())?;
                    if can_defer_disjoint {
                        #[cfg(test)]
                        MTL4_DISJOINT_RENDER_DEFERS
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        record_render_pass_roots(rp, &mut batch.unbarriered_render_roots);
                    } else if batch.pending_queue_stages != 0 {
                        if batch.pending_aliasing {
                            crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                                renc,
                                batch.pending_queue_stages,
                                crate::mtl4::STAGE_RENDER_ALL,
                            );
                        } else if batch.pending_queue_render_only
                            && rr_frag_wait_enabled()
                            && render_allows_rr_frag_wait_with_hoist(rp, allow_hoisted_indirect)
                        {
                            if allow_hoisted_indirect && gated_gpu.is_some() {
                                crate::mtl4::Mtl4Queue::barrier_after_queue(
                                    renc,
                                    crate::mtl4::STAGE_DISPATCH,
                                    crate::mtl4::STAGE_RENDER_ALL,
                                );
                            }
                            crate::mtl4::Mtl4Queue::barrier_after_queue(
                                renc,
                                crate::mtl4::STAGE_FRAGMENT,
                                crate::mtl4::STAGE_FRAGMENT,
                            );
                        } else {
                            crate::mtl4::Mtl4Queue::barrier_after_queue(
                                renc,
                                batch.pending_queue_stages,
                                crate::mtl4::STAGE_RENDER_ALL,
                            );
                        }
                        batch.unbarriered_render_roots.clear();
                    } else if batch.pending_aliasing {
                        crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                            renc,
                            crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
                            crate::mtl4::STAGE_RENDER_ALL,
                        );
                        batch.unbarriered_render_roots.clear();
                    }
                    let emitted_draws = encode_render_draws_mtl4(
                        &mut mtl4,
                        renc,
                        &rp.draws,
                        &gates,
                        gated_gpu,
                        ctx.default_depth,
                        prep.rt_size,
                        prep.targetless,
                        prep.targetless_1x,
                        ctx.rt_ring_idx,
                    )?;
                    mtl4.close_encoder(renc);
                    if emitted_draws == 0 {
                        // 0-draw render pass: never wipe prior `pending_queue_stages` or
                        // `pending_aliasing` so subsequent encoders still wait on earlier stages.
                        batch.pending_queue_stages |= crate::mtl4::STAGE_RENDER_ALL;
                        batch.pending_queue_render_only = false;
                    } else if writes_uav {
                        batch.pending_aliasing = false;
                        batch.pending_queue_stages = crate::mtl4::STAGE_RENDER_ALL;
                        batch.pending_queue_render_only = false;
                    } else {
                        if !can_defer_disjoint && !has_aliasable_attachment {
                            record_render_pass_roots(rp, &mut batch.unbarriered_render_roots);
                        }
                        batch.pending_aliasing = false;
                        if can_defer_disjoint {
                            batch.pending_queue_stages |= crate::mtl4::STAGE_FRAGMENT;
                        } else {
                            batch.pending_queue_stages = crate::mtl4::STAGE_FRAGMENT;
                        }
                        batch.pending_queue_render_only = !has_aliasable_attachment;
                    }
                    batch.cb_last_stages |= batch.pending_queue_stages;
                    batch.cb_ended_render_only = batch.pending_queue_render_only;
                    render_passes_count += 1;
                }
                Pass::ClearColorRects { target, .. } if ctx.render_on => {
                    let Some(prep) = input.prepared_clears.get_mut(pass_idx).and_then(Option::take)
                    else {
                        inline_clear_batch.flush(&mut batch);
                        batch.unbarriered_render_roots.clear();
                        batch.pending_queue_render_only = false;
                        continue;
                    };
                    if can_inline_clear_color_rects_mtl4(target)
                        && let Some(dispatched) = encode_inline_clear_color_rects_mtl4(
                            ctx.dev,
                            &mut mtl4,
                            &mut batch,
                            &mut inline_clear_batch,
                            args,
                            target,
                            &prep,
                        )?
                    {
                        compute_dispatches_count += dispatched;
                        clear_passes_count += 1;
                        continue;
                    }
                    inline_clear_batch.flush(&mut batch);
                    if let Some(cenc) = batch.open_compute_enc.take() {
                        mtl4.close_encoder(cenc);
                        if batch.enc_all_stages != 0 {
                            batch.pending_queue_stages |= batch.enc_all_stages;
                            batch.pending_queue_render_only = false;
                        }
                        batch.enc_last_stage = 0;
                        batch.enc_all_stages = 0;
                    }
                    // 0-draw render pass clears `prep.scratch` with exact Metal format conversion,
                    // reusing `mtl4`'s single pooled `MTL4RenderPassDescriptor`.
                    let renc = mtl4
                        .open_pooled_clear_rect_encoder(
                            &prep.scratch.0,
                            prep.scratch_size,
                            parallel_submit::clamp_clear_color(prep.pf, prep.color),
                        )
                        .ok_or(())?;
                    if batch.pending_queue_stages != 0 {
                        if batch.pending_aliasing {
                            crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                                renc,
                                batch.pending_queue_stages,
                                crate::mtl4::STAGE_RENDER_ALL,
                            );
                        } else {
                            crate::mtl4::Mtl4Queue::barrier_after_queue(
                                renc,
                                batch.pending_queue_stages,
                                crate::mtl4::STAGE_RENDER_ALL,
                            );
                        }
                        batch.unbarriered_render_roots.clear();
                    } else if batch.pending_aliasing {
                        crate::mtl4::Mtl4Queue::barrier_after_queue_aliasing(
                            renc,
                            crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
                            crate::mtl4::STAGE_RENDER_ALL,
                        );
                        batch.unbarriered_render_roots.clear();
                    }
                    mtl4.close_encoder(renc);
                    // 0-draw render pass: never wipe prior `pending_queue_stages` or
                    // `pending_aliasing` (cleared by `ensure_compute_enc_mtl4` below).
                    batch.pending_queue_stages |= crate::mtl4::STAGE_RENDER_ALL;
                    batch.pending_queue_render_only = false;
                    batch.cb_last_stages |= crate::mtl4::STAGE_RENDER_ALL;

                    // Copy each clipped rect & layer from `prep.scratch` to `target` on compute/blit.
                    let (cenc, _) = ensure_compute_enc_mtl4(
                        &mut mtl4,
                        &mut batch,
                        crate::mtl4::STAGE_BLIT,
                        false,
                    )?;
                    // SAFETY: `cenc` is a live `MTL4ComputeCommandEncoder`.
                    let e = unsafe {
                        &*(cenc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>)
                    };
                    for &(dst_origin, sz) in &prep.regions {
                        for layer in 0..target.target_layers {
                            // SAFETY: `prep.regions` clipped to target dims; `prep.scratch` >= max rect.
                            unsafe {
                                e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                                    &prep.scratch.0,
                                    0,
                                    0,
                                    origin([0, 0, 0]),
                                    size(sz),
                                    &target.tex,
                                    layer,
                                    0,
                                    origin(dst_origin),
                                );
                            }
                        }
                    }
                    batch.enc_last_stage = crate::mtl4::STAGE_BLIT;
                    batch.enc_all_stages |= crate::mtl4::STAGE_BLIT;
                    batch.cb_last_stages |= batch.enc_all_stages;
                    batch.cb_ended_render_only = false;
                    batch.pending_aliasing = true;
                    clear_passes_count += 1;
                }
                Pass::Upscale(up) => {
                    inline_clear_batch.flush(&mut batch);
                    if ctx.interp_capture || up.capture_only {
                        let interp_inputs = ctx.interp_inputs.ok_or(())?;
                        let (cenc, _) = ensure_compute_enc_mtl4(
                            &mut mtl4,
                            &mut batch,
                            crate::mtl4::STAGE_BLIT,
                            false,
                        )?;
                        // SAFETY: `cenc` is a live `MTL4ComputeCommandEncoder`.
                        let e = unsafe {
                            &*(cenc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>)
                        };
                        let captured = interp_inputs.borrow_mut().capture_on_mtl4(
                            ctx.dev,
                            e,
                            &mtl4.completion_event,
                            batch.mark,
                            &up.depth.tex,
                            &up.motion.tex,
                            crate::present_interp::CaptureMeta {
                                depth_reversed: metalfx_upscale::TITLE_DEPTH_REVERSED,
                                motion_scale: metalfx_upscale::TITLE_MOTION_SCALE,
                                jitter: up.jitter,
                                reset: up.reset,
                            },
                        );
                        if let Some((depth_dst, motion_dst)) = captured {
                            let depth_ptr = NonNull::from(ProtocolObject::from_ref(&*depth_dst));
                            let motion_ptr = NonNull::from(ProtocolObject::from_ref(&*motion_dst));
                            // SAFETY: `MTLTexture` protocol object is an `AnyObject`.
                            let depth_any: Retained<AnyObject> =
                                unsafe { Retained::cast_unchecked(depth_dst) };
                            let motion_any: Retained<AnyObject> =
                                unsafe { Retained::cast_unchecked(motion_dst) };
                            batch.add_extra_alloc(depth_ptr, depth_any.clone(), None);
                            batch.add_extra_alloc(motion_ptr, motion_any.clone(), None);
                            mtl4.retain_for_active_slot(depth_any);
                            mtl4.retain_for_active_slot(motion_any);
                            batch.enc_last_stage = crate::mtl4::STAGE_BLIT;
                            batch.enc_all_stages |= crate::mtl4::STAGE_BLIT;
                            batch.cb_last_stages |= batch.enc_all_stages;
                            batch.cb_ended_render_only = false;
                        }
                    }
                    if up.capture_only {
                        continue;
                    }
                    if !up.replace {
                        return Err(());
                    }
                    let upscale_mutex = ctx.mtl4_upscale.ok_or(())?;
                    let mut upscale = upscale_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(error) = upscale.encode_mtl4(ctx.dev, &mut mtl4, &mut batch, up) {
                        tracing::warn!(%error, "metalfx-mtl4: encode failed inside MTL4 CB");
                        metalfx_upscale::stop();
                        if up.left_out {
                            metalfx_upscale::missed();
                        }
                        return Err(());
                    }
                }
                _ => {
                    inline_clear_batch.flush(&mut batch);
                    return Err(());
                }
            }
        }
        Ok(())
    })();
    inline_clear_batch.flush(&mut batch);

    if encode_ok.is_err() {
        if !appended_to_existing {
            let order_event = batch.order_event.clone();
            if let Some(cenc) = batch.open_compute_enc.take() {
                mtl4.close_encoder(cenc);
            }
            mtl4.abort_cb(batch.mark);
            drop(batch);
            crate::mtl4::note_mtl4_fallback("encode_error");
            return Mtl4ExecOutcome::Fallback {
                guest: input.guest,
                order_event,
                signal_pairs: input.signal_pairs,
            };
        }
        // Prior batched submits already succeeded into `batch`; flush them instead of aborting.
        let qid = batch.queue_id;
        let b_serial = batch.serial;
        mtl4.open_batch = Some(batch);
        if let Some((metal, queue)) = sync_owner {
            let _ = metal.flush_mtl4_open_batch_locked(
                queue,
                &mut mtl4,
                crate::mtl4::FlushReason::M3Fallback,
            );
        } else {
            let _ = flush_mtl4_batch_commit_with_reason(
                &mut mtl4,
                crate::mtl4::FlushReason::M3Fallback,
            );
            crate::mtl4::unregister_open_batch_queue(qid, b_serial);
        }
        crate::mtl4::note_mtl4_fallback("encode_error_append");
        return Mtl4ExecOutcome::Fallback {
            guest: input.guest,
            order_event: order_event_opt.take().expect("order_event"),
            signal_pairs: input.signal_pairs,
        };
    }

    // Accumulate CPU-recovery fills, take guest ownership, encode signals, and advance pass count.
    // Flush immediately ONLY for:
    // (a) MetalFX frame-interpolation depth/motion capture,
    // (b) shared-buffer `CopyTextureToBuffer` readbacks,
    // (c) shared `BlitOp::Fill` when `BAREMETAL_METAL4_BATCH_KEEP_FILLS=0`,
    // (d) texture / page-sized pool uploads (`CopyTexture`, `CopyBufferToTexture`,
    //     `BlitOp::Copy >= 4KB`) on a secondary / copy / compute-only queue (`!is_graphics_queue`)
    //     so streamed terrain & placed-texture bakes never sit uncommitted while the graphics queue
    //     renders from them.
    // On the primary graphics queue (`mtl4.has_seen_render()`), Metal 4's unified compute+blit
    // encoder keeps `CopyTexture`, `CopyBufferToTexture`, and `BlitOp::Copy` inside `OpenBatch`
    // with `batch.pending_aliasing = true` (`STAGE_BLIT -> STAGE_DISPATCH | STAGE_RENDER_ALL`
    // `Device | ResourceAlias` barrier), avoiding ~55k/run extra CB commits with full coherence.
    let keep_fills = ctx.batch_enabled && crate::mtl4::mtl4_batch_keep_fills_flag();
    let is_graphics_queue = mtl4.has_seen_render();
    let mut has_flush_blit = false;
    for pass in input.passes {
        match pass {
            Pass::Upscale(up) if ctx.interp_capture || up.capture_only => {
                // Flush immediately after capturing depth/motion inputs for MetalFX frame
                // interpolation so `present` never consumes uncommitted OpenBatch textures.
                has_flush_blit = true;
            }
            Pass::Blit(ops) => {
                for op in ops {
                    match op {
                        BlitOp::Fill { dst, len, value } => {
                            if !keep_fills
                                && *len > 0
                                && dst.0.buf.storageMode() == MTLStorageMode::Shared
                            {
                                has_flush_blit = true;
                            }
                            batch.owed_fills.push((
                                dst.0.buf.clone(),
                                dst.1 as usize - dst.0.base as usize,
                                *len,
                                *value,
                            ));
                        }
                        BlitOp::CopyTextureToBuffer { dst, .. }
                            if copy_back::blit_op_encodes_work(op)
                                && dst.0.buf.storageMode() == MTLStorageMode::Shared =>
                        {
                            has_flush_blit = true;
                        }
                        BlitOp::Copy { len, .. }
                            if !is_graphics_queue
                                && *len >= 4096
                                && copy_back::blit_op_encodes_work(op) =>
                        {
                            // Secondary/copy queue page-sized pool upload: commit immediately so
                            // write_watch and cross-queue terrain-atlas bakes never observe stale
                            // memory behind an uncommitted OpenBatch.
                            has_flush_blit = true;
                        }
                        BlitOp::CopyTexture { .. } | BlitOp::CopyBufferToTexture { .. }
                            if !is_graphics_queue && copy_back::blit_op_encodes_work(op) =>
                        {
                            has_flush_blit = true;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if !input.guest.is_empty() {
        batch.guest_pending.extend(input.guest);
    }
    if let Some((_, es)) = input.reserved_serial {
        batch.end_serial = batch.end_serial.max(es);
    }
    if let Some((_, order_seq)) = input.reserved_order {
        batch.reserved_order_seq = batch.reserved_order_seq.max(order_seq);
        batch.m3_epoch = input.m3_epoch;
    }
    if let Some(signals) = input.sync_signals {
        for (f, v) in signals {
            match f.encode_signal(ctx.dev, *v) {
                Ok(pairs) => {
                    for (ev, raw) in pairs {
                        batch.record_signal_pair(ev, raw);
                    }
                }
                Err(e) => {
                    batch.first_error.get_or_insert_with(|| e.to_string());
                }
            }
        }
    } else {
        for (ev, raw) in input.signal_pairs {
            batch.record_signal_pair(ev, raw);
        }
        if let Some(e) = input.signal_error {
            batch.first_error.get_or_insert(e);
        }
    }
    batch.title_signals_count = batch
        .title_signals_count
        .saturating_add(input.title_signals_count);
    batch.passes_encoded = batch.passes_encoded.saturating_add(input.passes.len());
    batch.submits_coalesced = batch.submits_coalesced.saturating_add(1);
    batch.last_append_at = std::time::Instant::now();

    if frame_time::enabled() {
        if had_any_compute {
            frame_time::count(Metric::PassesCompute, 1);
        }
        if render_passes_count > 0 {
            frame_time::count(Metric::PassesRender, render_passes_count);
        }
        if clear_passes_count > 0 {
            frame_time::count(Metric::PassesClear, clear_passes_count);
        }
        if compute_dispatches_count > 0 {
            frame_time::count(Metric::ComputeDispatches, compute_dispatches_count);
            frame_time::count(
                Metric::Dispatches,
                compute_dispatches_count + gate_dispatches_count,
            );
        }
        if compute_barriers_full_count > 0 {
            frame_time::count(Metric::ComputeBarriersFull, compute_barriers_full_count);
        }
        if compute_barriers_buffers_count > 0 {
            frame_time::count(
                Metric::ComputeBarriersBuffers,
                compute_barriers_buffers_count,
            );
        }
        if gate_records_count > 0 {
            frame_time::count(Metric::Gates, gate_records_count);
        }
    }
    if gate_dispatches_count > 0 {
        ctx.gate_dispatches
            .fetch_add(gate_dispatches_count, std::sync::atomic::Ordering::Relaxed);
    }

    // Flush immediately only when batching is disabled, a CPU-visible `WriteValue` fill or
    // shared texture readback was encoded, leaving QFO (`queue.fence_started()`), or a signal
    // error occurred. Same-queue title signals and buffer copies stay open inside `OpenBatch`
    // (auto-flushed by cross-queue waits, `wait`/`present`, `completed(&fence)` stale poll, and
    // the background watchdog).
    let fence_started = sync_owner.is_some_and(|(_, q)| q.fence_started());
    let flush_reason = if has_flush_blit {
        Some(crate::mtl4::FlushReason::FlushBlit)
    } else if !ctx.batch_enabled || fence_started || batch.first_error.is_some() {
        Some(crate::mtl4::FlushReason::M3Fallback)
    } else {
        None
    };
    if let Some(reason) = flush_reason {
        let qid = batch.queue_id;
        let b_serial = batch.serial;
        mtl4.open_batch = Some(batch);
        if let Some((metal, queue)) = sync_owner {
            let res = metal.flush_mtl4_open_batch_locked(queue, &mut mtl4, reason);
            let seq = mtl4.last_order_seq();
            let ep = mtl4.last_m3_epoch();
            match res {
                Ok(_) => Mtl4ExecOutcome::Done {
                    order_seq: Some(seq),
                    m3_epoch: ep,
                },
                Err(error) => Mtl4ExecOutcome::CommittedErr {
                    error,
                    order_seq: Some(seq),
                    m3_epoch: ep,
                },
            }
        } else {
            let res = flush_mtl4_batch_commit_with_reason(&mut mtl4, reason);
            let seq = mtl4.last_order_seq();
            let ep = mtl4.last_m3_epoch();
            drop(mtl4);
            crate::mtl4::unregister_open_batch_queue(qid, b_serial);
            match res {
                Ok(_) => Mtl4ExecOutcome::Done {
                    order_seq: Some(seq),
                    m3_epoch: ep,
                },
                Err(error) => Mtl4ExecOutcome::CommittedErr {
                    error,
                    order_seq: Some(seq),
                    m3_epoch: ep,
                },
            }
        }
    } else {
        if let Some((_, queue)) = sync_owner
            && batch.reserved_order_seq == 0
        {
            batch.reserved_order_seq = queue.next_event_seq();
            batch.m3_epoch = queue.m3_submit_epoch();
            queue.clear_last_enc_render();
        }
        let reserved_seq = batch.reserved_order_seq;
        let ep = batch.m3_epoch;
        let batch_serial = batch.serial;
        mtl4.open_batch = Some(batch);
        drop(mtl4);
        crate::mtl4::register_open_batch_queue(input.queue_id, batch_serial, input.mtl4_arc);
        Mtl4ExecOutcome::Done {
            order_seq: Some(reserved_seq),
            m3_epoch: ep,
        }
    }
}

impl Metal {
    /// Bridge a persistent Metal 3 QFO fence (`queue.fence_started()`) onto `queue.2` on
    /// `queue.0` before committing an MTL4 batch, then commit `mtl4.open_batch` with its
    /// accumulated signals.
    fn flush_mtl4_open_batch_locked(
        &self,
        queue: &Queue,
        mtl4: &mut crate::mtl4::Mtl4QueueInner,
        reason: crate::mtl4::FlushReason,
    ) -> Result<bool, SubmitFailure> {
        if !mtl4.has_open_batch() {
            return Ok(false);
        }
        if queue.fence_started() && RESIDENCY.changes().is_some() {
            let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
            let Some(qf) = queue.queue_fence(&self.dev) else {
                if let Some(mut batch) = mtl4.open_batch.take() {
                    if let Some(cenc) = batch.open_compute_enc.take() {
                        mtl4.close_encoder(cenc);
                    }
                    mtl4.abort_cb(batch.mark);
                    drop(batch);
                }
                return Err(SubmitFailure::uncommitted("metal4: missing QFO queue fence"));
            };
            let bridge_cb = match self.new_command_buffer(queue) {
                Ok(cb) => cb,
                Err(e) => {
                    if let Some(mut batch) = mtl4.open_batch.take() {
                        if let Some(cenc) = batch.open_compute_enc.take() {
                            mtl4.close_encoder(cenc);
                        }
                        mtl4.abort_cb(batch.mark);
                        drop(batch);
                    }
                    return Err(SubmitFailure::uncommitted(e));
                }
            };
            let pending = queue.pending_event_seq();
            if pending > 0 {
                bridge_cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), pending);
            }
            let Some(blit) = bridge_cb.blitCommandEncoder() else {
                if let Some(mut batch) = mtl4.open_batch.take() {
                    if let Some(cenc) = batch.open_compute_enc.take() {
                        mtl4.close_encoder(cenc);
                    }
                    mtl4.abort_cb(batch.mark);
                    drop(batch);
                }
                return Err(SubmitFailure::uncommitted("metal4: QFO bridge blit encoder failed"));
            };
            if pending > 0 {
                queue.mark_event_drained(pending);
            }
            blit.waitForFence(&qf);
            blit.endEncoding();
            let bridge_seq = queue.next_event_seq();
            bridge_cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*queue.2), bridge_seq);
            let bridge_serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let bridge_owed = std::sync::Arc::new(Owed::of(
                vec![(queue.2.clone(), bridge_seq)],
                &[],
                0,
            ));
            {
                let mut flying = flights();
                flying.push_back(Flight {
                    serial: bridge_serial,
                    queue: queue_id,
                    since: std::time::Instant::now(),
                    owed: bridge_owed.clone(),
                });
                update_min_in_flight(&flying, true);
            }
            let bridge_done = bridge_owed.clone();
            let bridge_block = block2::RcBlock::new(
                move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    // SAFETY: Metal passes the completed command buffer.
                    let done = unsafe { done.as_ref() };
                    let failed = crate::encode_parallel::cb_failed(done);
                    landed(bridge_serial, queue_id, failed);
                    if failed {
                        bridge_done.recover();
                    }
                    bridge_done
                        .completed
                        .store(true, std::sync::atomic::Ordering::SeqCst);
                    notify_completion();
                },
            );
            // SAFETY: block retained by Metal until completion.
            unsafe {
                bridge_cb.addCompletedHandler(&*bridge_block as *const _ as *mut _);
            }
            bridge_cb.commit();
            queue.bump_m3_submit_epoch();
            queue.set_fence_started(false);
            queue.clear_last_enc_render();
            if let Some(batch) = mtl4.open_batch.as_mut() {
                batch.prior_order_seq = bridge_seq;
                batch.same_mtl4_prev = false;
                batch.reserved_order_seq = 0;
            }
        }
        let qid_serial = if let Some(batch) = mtl4.open_batch.as_mut() {
            if batch.reserved_order_seq == 0 {
                batch.reserved_order_seq = queue.next_event_seq();
                batch.m3_epoch = queue.m3_submit_epoch();
                queue.clear_last_enc_render();
            }
            Some((batch.queue_id, batch.serial))
        } else {
            None
        };
        let res = flush_mtl4_batch_commit_with_reason(mtl4, reason);
        if let Some((qid, serial)) = qid_serial {
            crate::mtl4::unregister_open_batch_queue(qid, serial);
        }
        let n = mtl4.take_unaccounted_commits();
        if n > 0 {
            self.note_mtl4_committed_cbs(n);
            self.retire_gate_rings(work_mark());
        }
        res
    }

    /// Opt-in Metal 4 unified compute+blit (+render/clear/guest/capture when `BAREMETAL_METAL4_RENDER=1`)
    /// path with Open-CB Batching (`BAREMETAL_METAL4_BATCH`).
    /// Returns `None` to fall back cleanly to Metal 3 (fail-closed on any unsupported pass/op).
    fn try_submit_passes_mtl4(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: &mut Vec<guest::Pending>,
    ) -> Option<Result<(), SubmitFailure>> {
        if !crate::mtl4::mtl4_enabled() {
            return None;
        }
        let render_on = crate::mtl4::mtl4_render_enabled();
        if !self.residency_sets {
            crate::mtl4::note_mtl4_fallback("no_residency_sets");
            return None;
        }
        if self.pass_timing.is_some() || crate::pass_timing::asked() {
            crate::mtl4::note_mtl4_fallback("pass_timing");
            return None;
        }
        if self.gate_stats.is_some() || indirect_trace().is_some() {
            crate::mtl4::note_mtl4_fallback("gate_or_indirect_trace");
            return None;
        }

        // Item 2: Handle 0-pass wait/signal cleanly:
        // - When async MTL4 is enabled, enqueue onto the FIFO `metal-async-encode` worker with
        //   ZERO `async_encode::drain()` and ZERO `Mtl4QueueInner` lock on `TITLE` (standalone
        //   `Signal`s attach straight into an open `OpenBatch` without splitting the CB!).
        // - On the sync path, also attach standalone/self-satisfied signals into `OpenBatch` when
        //   open, or signal directly on `mtl4.queue` with ZERO CBs allocated when idle.
        if work.passes.is_empty() && guest.is_empty() {
            if work.waits.is_empty() && work.signals.is_empty() {
                return Some(Ok(()));
            }
            let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
            let can_async_zero = async_encode::mtl4_async_enabled()
                && !queue.fence_started()
                && !async_encode::has_worker_fence_state_for(queue_id);
            if can_async_zero {
                let mut mtl4_slot = queue.ensure_mtl4(self)?;
                let mtl4_q = mtl4_slot.as_mut()?;
                let prior_order_seq = queue.3.get();
                let m3_epoch = queue.m3_submit_epoch();
                let same_mtl4_prev = prior_order_seq > 0
                    && prior_order_seq == mtl4_q.queued_order_seq()
                    && mtl4_q.queued_m3_epoch() == m3_epoch;
                if !same_mtl4_prev && !queue.1.get() && m3_epoch != mtl4_q.queued_m3_epoch() {
                    crate::mtl4::note_mtl4_fallback("zero_pass_unordered_m3_prior");
                    return None;
                }
                // Collect waits strictly BEFORE signals (preserves same-fence rewind ordering).
                let mut incoming_waits: Vec<(
                    crate::encode_parallel::SendObj<dyn MTLSharedEvent>,
                    u64,
                )> = Vec::with_capacity(work.waits.len());
                for (f, v) in work.waits {
                    if let Some((ev, raw)) = f.encode_wait(*v)
                        && raw > 0
                        && ev.signaledValue() < raw
                    {
                        incoming_waits.push((crate::encode_parallel::SendObj(ev), raw));
                    }
                }
                let mut signal_pairs: Vec<(
                    crate::encode_parallel::SendObj<dyn MTLSharedEvent>,
                    u64,
                )> = Vec::with_capacity(work.signals.len());
                let mut signal_error: Option<String> = None;
                for (f, v) in work.signals {
                    match f.encode_signal(&self.dev, *v) {
                        Ok(pairs) => {
                            signal_pairs.extend(
                                pairs
                                    .into_iter()
                                    .map(|(ev, raw)| (crate::encode_parallel::SendObj(ev), raw)),
                            );
                        }
                        Err(e) => {
                            signal_error.get_or_insert_with(|| e.to_string());
                        }
                    }
                }
                let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                let end_serial = serial + 1;
                let order_seq = queue.next_event_seq();
                queue.clear_last_enc_render();
                mtl4_q.set_queued_order(order_seq, m3_epoch);
                let mtl4_inner = mtl4_q.clone_inner_arc();
                drop(mtl4_slot);

                let params = async_encode::Mtl4ZeroPassParams {
                    queue_id,
                    mtl4_inner,
                    order_event: crate::encode_parallel::SendObj(queue.2.clone()),
                    serial,
                    end_serial,
                    prior_order_seq,
                    order_seq,
                    m3_epoch,
                    incoming_waits,
                    signal_pairs,
                    title_signals_count: work.signals.len(),
                    signal_error: signal_error.clone(),
                    batch_enabled: crate::mtl4::mtl4_batch_enabled(),
                    trace_fails: self.trace_fails,
                };
                if let Err(e) = async_encode::enqueue_mtl4_zero_pass(params) {
                    return Some(Err(e));
                }
                return match signal_error {
                    Some(error) => Some(Err(SubmitFailure {
                        committed: true,
                        refused: Vec::new(),
                        error,
                    })),
                    None => Some(Ok(())),
                };
            }

            if async_encode::enabled() {
                async_encode::drain();
            }
            async_encode::sync_queue_fence_state(queue);
            if queue.fence_started() {
                crate::mtl4::note_mtl4_fallback("zero_pass_qfo_fence_started");
                return None;
            }
            // Collect unsatisfied waits strictly BEFORE `encode_signal` so a same-fence rewind
            // (`wait(5)` + `signal(1)`) resolves against the pre-rewind epoch instead of
            // self-deadlocking, AND so we can check if an open batch already satisfies them.
            let mut zero_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
                Vec::with_capacity(work.waits.len() + 1);
            for (f, v) in work.waits {
                if let Some((ev, raw)) = f.encode_wait(*v)
                    && raw > 0
                    && ev.signaledValue() < raw
                {
                    zero_waits.push((ev, raw));
                }
            }
            let batch_enabled = crate::mtl4::mtl4_batch_enabled();
            let mut mtl4_slot = queue.ensure_mtl4(self)?;
            let mtl4_q = mtl4_slot.as_mut()?;
            // Drop waits already satisfied on THIS queue before checking cross-queue open batches.
            if !zero_waits.is_empty() {
                {
                    let mtl4 = mtl4_q.lock();
                    zero_waits.retain(|(ev, raw)| !mtl4.wait_satisfied_on_queue(ev, *raw));
                }
                if !zero_waits.is_empty() {
                    let other = flush_other_mtl4_open_batches_for_waits(queue_id, &zero_waits);
                    if other > 0 {
                        self.note_mtl4_committed_cbs(other as u64);
                        self.retire_gate_rings(work_mark());
                    }
                    zero_waits.retain(|(ev, raw)| *raw > 0 && ev.signaledValue() < *raw);
                }
            }
            let mut mtl4 = mtl4_q.lock();
            self.note_mtl4_committed_cbs(mtl4.take_unaccounted_commits());
            if !zero_waits.is_empty() {
                zero_waits.retain(|(ev, raw)| !mtl4.wait_satisfied_on_queue(ev, *raw));
            }
            // If this queue holds an open batch that already satisfies every wait (or is wait-only
            // with no title signals), attach signals/waits directly without flushing the CB.
            if batch_enabled
                && mtl4.open_batch.as_ref().is_some_and(|b| {
                    zero_waits.is_empty() || (work.signals.is_empty() && b.is_wait_only())
                })
            {
                let mut first_error: Option<String> = None;
                let batch = mtl4.open_batch.as_mut().expect("open_batch checked");
                for (ev, raw) in zero_waits.drain(..) {
                    batch.record_wait(ev, raw);
                }
                for (f, v) in work.signals {
                    match f.encode_signal(&self.dev, *v) {
                        Ok(pairs) => {
                            for (ev, raw) in pairs {
                                batch.record_signal_pair(ev, raw);
                            }
                        }
                        Err(e) => {
                            first_error.get_or_insert_with(|| e.to_string());
                        }
                    }
                }
                batch.title_signals_count = batch
                    .title_signals_count
                    .saturating_add(work.signals.len());
                batch.submits_coalesced = batch.submits_coalesced.saturating_add(1);
                batch.last_append_at = std::time::Instant::now();
                if let Some(ref e) = first_error {
                    batch.first_error.get_or_insert_with(|| e.clone());
                    let res = self.flush_mtl4_open_batch_locked(
                        queue,
                        &mut mtl4,
                        crate::mtl4::FlushReason::ZeroPass,
                    );
                    let seq = mtl4.last_order_seq();
                    let ep = mtl4.last_m3_epoch();
                    drop(mtl4);
                    mtl4_q.set_queued_order(seq, ep);
                    return Some(res.map(|_| ()));
                }
                let seq = batch.reserved_order_seq;
                let ep = batch.m3_epoch;
                let b_serial = batch.serial;
                let inner_arc = mtl4_q.clone_inner_arc();
                drop(mtl4);
                if seq > 0 {
                    mtl4_q.set_queued_order(seq, ep);
                }
                crate::mtl4::register_open_batch_queue(queue_id, b_serial, &inner_arc);
                return Some(Ok(()));
            }
            if mtl4.has_open_batch() {
                match self.flush_mtl4_open_batch_locked(
                    queue,
                    &mut mtl4,
                    crate::mtl4::FlushReason::ZeroPass,
                ) {
                    Ok(_) => {}
                    Err(e) => return Some(Err(e)),
                }
            }
            let Some(_commit_gate) = RESIDENCY.changes() else {
                let mut events = Vec::with_capacity(work.signals.len());
                for (f, v) in work.signals {
                    if let Ok(pairs) = f.encode_signal(&self.dev, *v) {
                        events.extend(pairs);
                    }
                }
                let owed = std::sync::Arc::new(Owed::from_fills(
                    events,
                    Vec::new(),
                    work.signals.len(),
                ));
                owed.recover();
                owed.completed
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                    owed.pay_refund();
                }
                return Some(Ok(()));
            };
            let prior_order_seq = queue.3.get();
            let same_mtl4_prev = prior_order_seq > 0
                && prior_order_seq == mtl4.last_order_seq()
                && mtl4.last_m3_epoch() == queue.m3_submit_epoch();
            if !same_mtl4_prev
                && !queue.1.get()
                && queue.m3_submit_epoch() != mtl4.last_m3_epoch()
            {
                crate::mtl4::note_mtl4_fallback("zero_pass_unordered_m3_prior");
                return None;
            }
            zero_waits.retain(|(ev, raw)| !mtl4.committed_event_satisfied(ev, *raw));
            // Coalesce standalone Wait-only 0-pass submits into a fresh wait-only OpenBatch so
            // the immediately following `ExecuteCommandLists` merges into ONE CB (if flushed
            // empty later, `flush_mtl4_batch_commit_with_reason` still emits the 1-encoder guard).
            if batch_enabled
                && work.signals.is_empty()
                && !zero_waits.is_empty()
                && let Some(mark) = mtl4.begin_cb()
            {
                let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                let new_order_seq = queue.next_event_seq();
                let m3_epoch = queue.m3_submit_epoch();
                register_mtl4_open_serial(serial);
                mtl4.open_batch = Some(crate::mtl4::OpenBatch::open(
                    &mut mtl4,
                    mark,
                    serial,
                    serial + 1,
                    queue_id,
                    same_mtl4_prev,
                    prior_order_seq,
                    queue.2.clone(),
                    new_order_seq,
                    m3_epoch,
                    zero_waits,
                    1,
                    self.trace_fails,
                ));
                let inner_arc = mtl4_q.clone_inner_arc();
                drop(mtl4);
                mtl4_q.set_queued_order(new_order_seq, m3_epoch);
                queue.clear_last_enc_render();
                crate::mtl4::register_open_batch_queue(queue_id, serial, &inner_arc);
                return Some(Ok(()));
            }
            if prior_order_seq > 0 && !same_mtl4_prev && queue.2.signaledValue() < prior_order_seq {
                zero_waits.push((queue.2.clone(), prior_order_seq));
            }
            if !zero_waits.is_empty() {
                let Some(mark) = mtl4.begin_cb() else {
                    crate::mtl4::note_mtl4_fallback("zero_pass_begin_cb_exhausted");
                    return None;
                };
                if let Some(enc) = mtl4.open_compute_encoder() {
                    mtl4.close_encoder(enc);
                } else {
                    mtl4.abort_cb(mark);
                    crate::mtl4::note_mtl4_fallback("zero_pass_compute_enc");
                    return None;
                }
                let mut signal_pairs = Vec::with_capacity(work.signals.len());
                let mut first_error: Option<String> = None;
                for (f, v) in work.signals {
                    match f.encode_signal(&self.dev, *v) {
                        Ok(pairs) => signal_pairs.extend(pairs),
                        Err(e) => {
                            first_error.get_or_insert_with(|| e.to_string());
                        }
                    }
                }
                let new_order_seq = queue.next_event_seq();
                let m3_epoch = queue.m3_submit_epoch();
                let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
                let mut events = Vec::with_capacity(signal_pairs.len() + 1);
                events.push((queue.2.clone(), new_order_seq));
                events.extend(signal_pairs.iter().map(|(ev, raw)| (ev.clone(), *raw)));
                let owed = std::sync::Arc::new(Owed::from_fills(
                    events,
                    Vec::new(),
                    work.signals.len(),
                ));
                {
                    let mut flying = flights();
                    flying.push_back(Flight {
                        serial,
                        queue: queue_id,
                        since: std::time::Instant::now(),
                        owed: owed.clone(),
                    });
                    update_min_in_flight(&flying, true);
                }
                async_encode::note_committed_serial(serial + 1);
                let trace_fails = self.trace_fails;
                let mut emitted_waits: Vec<(SendRetained<ProtocolObject<dyn MTLSharedEvent>>, u64, u64)> =
                    Vec::new();
                for (ev, raw) in &zero_waits {
                    let cur = ev.signaledValue();
                    if *raw > 0 && cur < *raw {
                        mtl4.wait_event(ev, *raw);
                        mtl4.record_committed_event(ev, *raw);
                        if trace_fails {
                            emitted_waits.push((SendRetained(ev.clone()), cur, *raw));
                        }
                    }
                }
                let submit_t = std::time::Instant::now();
                let owed_done = owed.clone();
                mtl4.end_cb();
                mtl4.commit_with_feedback(move |failed, gpu_start, gpu_end| {
                    let gpu_ms = if gpu_start > 0.0 && gpu_end >= gpu_start {
                        (gpu_end - gpu_start) * 1000.0
                    } else {
                        0.0
                    };
                    let wall_ms = submit_t.elapsed().as_secs_f64() * 1000.0;
                    if failed || (trace_fails && (gpu_ms > 500.0 || wall_ms > 500.0)) {
                        let waits_desc: Vec<String> = emitted_waits
                            .iter()
                            .map(|(ev, at_commit, raw)| {
                                let ptr = Retained::as_ptr(&ev.0) as *const u8 as usize;
                                format!("z:{ptr:x}({at_commit}->{raw},now={})", ev.0.signaledValue())
                            })
                            .collect();
                        tracing::warn!(
                            serial,
                            queue = format_args!("{queue_id:x}"),
                            passes = 0usize,
                            failed,
                            gpu_ms = format_args!("{gpu_ms:.1}"),
                            wall_ms = format_args!("{wall_ms:.1}"),
                            waits = ?waits_desc,
                            "metal4: 0-pass command buffer {}",
                            if failed { "failed" } else { "slow (>500ms)" }
                        );
                    }
                    landed(serial, queue_id, failed);
                    if failed {
                        owed_done.recover();
                    }
                    owed_done
                        .completed
                        .store(true, std::sync::atomic::Ordering::SeqCst);
                    if owed_done.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                        owed_done.pay_refund();
                    }
                    notify_completion();
                });
                mtl4.signal_event(&queue.2, new_order_seq);
                for (ev, raw) in &signal_pairs {
                    mtl4.signal_event(ev, *raw);
                    mtl4.record_committed_event(ev, *raw);
                }
                mtl4.signal_completion(mark);
                mtl4.set_last_order_seq(new_order_seq);
                mtl4.set_last_m3_epoch(m3_epoch);
                mtl4.set_last_queue_stages(crate::mtl4::STAGE_DISPATCH, false);
                drop(mtl4);
                mtl4_q.set_queued_order(new_order_seq, m3_epoch);
                queue.clear_last_enc_render();
                self.note_mtl4_committed_cbs(1);
                crate::mtl4::note_mtl4_commit_count();
                return match first_error {
                    Some(e) => Some(Err(SubmitFailure {
                        committed: true,
                        refused: Vec::new(),
                        error: e,
                    })),
                    None => Some(Ok(())),
                };
            }
            let mut signal_pairs = Vec::with_capacity(work.signals.len());
            let mut first_error: Option<String> = None;
            for (f, v) in work.signals {
                match f.encode_signal(&self.dev, *v) {
                    Ok(pairs) => signal_pairs.extend(pairs),
                    Err(e) => {
                        first_error.get_or_insert_with(|| e.to_string());
                    }
                }
            }
            let new_order_seq = queue.next_event_seq();
            let m3_epoch = queue.m3_submit_epoch();
            mtl4.signal_event(&queue.2, new_order_seq);
            for (ev, raw) in &signal_pairs {
                mtl4.signal_event(ev, *raw);
                mtl4.record_committed_event(ev, *raw);
            }
            mtl4.set_last_order_seq(new_order_seq);
            mtl4.set_last_m3_epoch(m3_epoch);
            drop(mtl4);
            mtl4_q.set_queued_order(new_order_seq, m3_epoch);
            queue.clear_last_enc_render();
            return match first_error {
                Some(e) => Some(Err(SubmitFailure {
                    committed: true,
                    refused: Vec::new(),
                    error: e,
                })),
                None => Some(Ok(())),
            };
        }

        // Avoid cross-queue bounce for guest-only 0-pass submits when Metal 4 render is off or QFO is active.
        if work.passes.is_empty() && !guest.is_empty() && (!render_on || queue.fence_started()) {
            crate::mtl4::note_mtl4_fallback("guest_only_zero_pass");
            return None;
        }

        let guest_kernels = if !guest.is_empty() {
            match self.guest.kernels_for_mtl4(self) {
                Ok([a, b, c]) => Some([
                    crate::encode_parallel::SendObj(a.clone()),
                    crate::encode_parallel::SendObj(b.clone()),
                    crate::encode_parallel::SendObj(c.clone()),
                ]),
                Err(_) => {
                    crate::mtl4::note_mtl4_fallback("guest_kernels_compile_failed");
                    return None;
                }
            }
        } else {
            None
        };

        // Single fused read-only scan over `work.passes` on `TITLE` (ZERO `Mtl4QueueInner` mutex
        // locks!): validates pass kinds + render attachments + draw invariants, collects unique
        // descriptor heaps & HW-RT heaps (eliminating redundant full-frame scans in
        // `commit_heaps_and_collect_sets` and `write_hw_rt_vrt1_heap_slots`), prepares any native
        // `MTL4FXTemporalScaler` upscale pass, and lazily populates `prepared_clears` (without
        // allocating `MTL4RenderPassDescriptor` ObjC objects on `TITLE`).
        let mut has_compute = false;
        let mut has_indirect = false;
        let mut has_hw_rt = false;
        let mut has_render = false;
        let mut has_upscale_capture = false;
        let mut has_upscale_replace = false;
        let mut est_cmds: usize = 0;
        let mut max_depth_scratch: usize = 0;
        let mut prepared_clears: Vec<Option<PreparedClearRect>> = Vec::new();
        let mut unique_heaps: Vec<&Heap> = Vec::with_capacity(4);
        let mut hw_rt_heaps: Vec<&Heap> = Vec::new();
        let mut last_res_heap: *const Heap = std::ptr::null();
        let mut last_smp_heap: *const Heap = std::ptr::null();
        let mut mtl4_upscale_arc: Option<
            std::sync::Arc<std::sync::Mutex<metalfx_upscale::Mtl4Upscale>>,
        > = None;

        #[inline]
        fn record_unique_heap<'h>(heaps: &mut Vec<&'h Heap>, h: &'h Heap) {
            let p = h as *const Heap;
            if !heaps.iter().any(|&x| std::ptr::eq(x, p)) {
                heaps.push(h);
            }
        }

        for (pass_idx, pass) in work.passes.iter().enumerate() {
            match pass {
                Pass::Compute(dispatches) => {
                    has_compute = true;
                    est_cmds = est_cmds.saturating_add(dispatches.len());
                    for d in *dispatches {
                        if d.indirect.is_some() || d.count.is_some() {
                            has_indirect = true;
                        }
                        if let Some(h) = d.heaps.resource {
                            let p = h as *const Heap;
                            if p != last_res_heap {
                                last_res_heap = p;
                                record_unique_heap(&mut unique_heaps, h);
                            }
                            if d.pipeline.3 {
                                has_hw_rt = true;
                                record_unique_heap(&mut hw_rt_heaps, h);
                            }
                        } else if d.pipeline.3 {
                            has_hw_rt = true;
                        }
                        if let Some(h) = d.heaps.sampler {
                            let p = h as *const Heap;
                            if p != last_smp_heap {
                                last_smp_heap = p;
                                record_unique_heap(&mut unique_heaps, h);
                            }
                        }
                    }
                }
                Pass::Blit(ops) => {
                    est_cmds = est_cmds.saturating_add(ops.len());
                    for op in ops {
                        if let BlitOp::CopyDepthPlane {
                            size, row_pitch, ..
                        } = op
                            && copy_back::blit_op_encodes_work(op)
                        {
                            max_depth_scratch =
                                max_depth_scratch.max(row_pitch.saturating_mul(size[1]));
                        }
                    }
                }
                Pass::Render(rp) if render_on => {
                    has_render = true;
                    est_cmds = est_cmds.saturating_add(rp.draws.len());
                    if let Err(reason) = validate_mtl4_render_pass_attachments(rp) {
                        crate::mtl4::note_mtl4_fallback(reason);
                        return None;
                    }
                    for d in &rp.draws {
                        if d.topology == Topology::Rectangles
                            && !matches!(d.call, DrawCall::Arrays { .. })
                        {
                            crate::mtl4::note_mtl4_fallback("rectangles_non_arrays");
                            return None;
                        }
                        if d.indirect.is_some() || d.count.is_some() {
                            has_indirect = true;
                        }
                        if let Some(h) = d.heaps.resource {
                            let p = h as *const Heap;
                            if p != last_res_heap {
                                last_res_heap = p;
                                record_unique_heap(&mut unique_heaps, h);
                            }
                            if d.pipeline.uses_hw_rt {
                                has_hw_rt = true;
                                record_unique_heap(&mut hw_rt_heaps, h);
                            }
                        } else if d.pipeline.uses_hw_rt {
                            has_hw_rt = true;
                        }
                        if let Some(h) = d.heaps.sampler {
                            let p = h as *const Heap;
                            if p != last_smp_heap {
                                last_smp_heap = p;
                                record_unique_heap(&mut unique_heaps, h);
                            }
                        }
                        for &(slot, _, _) in &d.vertex_buffers {
                            if VERTEX_BUFFERS + slot >= 31 {
                                crate::mtl4::note_mtl4_fallback("vb_slot_overflow");
                                return None;
                            }
                        }
                        if let Some((b, title)) = d.index_buffer
                            && let DrawCall::Indexed {
                                wide, first_index, ..
                            } = d.call
                        {
                            let width = if wide { 4usize } else { 2usize };
                            let extra = if d.indirect.is_some() {
                                0
                            } else {
                                (first_index as usize).checked_mul(width)?
                            };
                            let ib_gpu = b.gpu_address_at(title).checked_add(extra as u64)?;
                            if ib_gpu % width as u64 != 0
                                && (d.indirect.is_some()
                                    || b.buf.storageMode() != MTLStorageMode::Shared)
                            {
                                crate::mtl4::note_mtl4_fallback("misaligned_ib_indirect");
                                return None;
                            }
                        }
                    }
                }
                Pass::Render(_) => {
                    crate::mtl4::note_mtl4_fallback("render_disabled");
                    return None;
                }
                Pass::ClearColorRects {
                    target,
                    color,
                    rects,
                } if render_on => {
                    let clip = |p, limit| usize::try_from(p).unwrap_or_default().min(limit);
                    let (width, height) = (target.meta.width, target.meta.height);
                    let regions: Vec<_> = rects
                        .iter()
                        .filter_map(|r| {
                            let (left, right) = (clip(r.left, width), clip(r.right, width));
                            let (top, bottom) = (clip(r.top, height), clip(r.bottom, height));
                            (left < right && top < bottom)
                                .then(|| ([left, top, 0], [right - left, bottom - top, 1]))
                        })
                        .collect();
                    if regions.is_empty() {
                        continue;
                    }
                    if !matches!(
                        target.meta.ty,
                        MTLTextureType::Type2D | MTLTextureType::Type2DArray
                    ) || target.meta.sample_count != 1
                        || target.format.is_depth()
                    {
                        crate::mtl4::note_mtl4_fallback("clear_color_rects_invalid_target");
                        return None;
                    }
                    let (max_w, max_h) = regions
                        .iter()
                        .fold((0, 0), |(w, h), (_, sz)| (w.max(sz[0]), h.max(sz[1])));
                    let pf = target.meta.mtl_format;
                    let scratch_w = max_w.next_power_of_two();
                    let scratch_h = max_h.next_power_of_two();
                    let cache_key = (pf.0, scratch_w, scratch_h);
                    let scratch_tex = {
                        let mut cache = self.clear_rect_scratch.borrow_mut();
                        if !cache.contains_key(&cache_key) {
                            let td = MTLTextureDescriptor::new();
                            td.setPixelFormat(pf);
                            td.setStorageMode(MTLStorageMode::Private);
                            self.apply_texture_hazard(&td);
                            td.setUsage(MTLTextureUsage::RenderTarget);
                            // SAFETY: nonzero power-of-two dimensions validated above.
                            unsafe {
                                td.setWidth(scratch_w);
                                td.setHeight(scratch_h);
                            }
                            let Some(tex) = self.dev.newTextureWithDescriptor(&td) else {
                                crate::mtl4::note_mtl4_fallback("clear_rect_scratch_alloc");
                                return None;
                            };
                            let scratch_root = Retained::as_ptr(&tex) as *const u8 as usize;
                            let scratch_meta = TextureMeta::of(&tex);
                            let made = Texture {
                                tex,
                                gpu_id: 0,
                                root_ptr: scratch_root,
                                can_write: false,
                                format: target.format,
                                meta: scratch_meta,
                                alive: crate::metal::Alive::inert(),
                                target_layers: 1,
                                present_view: Default::default(),
                                views: Default::default(),
                            };
                            if cache.len() >= CLEAR_SCRATCH_CAP {
                                cache.clear();
                            }
                            cache.insert(cache_key, made);
                        }
                        cache.get(&cache_key).expect("scratch cached").tex.clone()
                    };
                    if prepared_clears.len() <= pass_idx {
                        prepared_clears.resize_with(work.passes.len(), || None);
                    }
                    prepared_clears[pass_idx] = Some(PreparedClearRect {
                        scratch: SendRetained(scratch_tex),
                        pf,
                        color: *color,
                        scratch_size: (scratch_w, scratch_h),
                        regions,
                    });
                }
                Pass::ClearColorRects { .. } => {
                    crate::mtl4::note_mtl4_fallback("clear_color_rects_render_disabled");
                    return None;
                }
                Pass::Upscale(up) if up.capture_only => {
                    has_upscale_capture = true;
                }
                Pass::Upscale(up) => {
                    if !up.replace || metalfx_upscale::probe_crops_enabled() {
                        crate::mtl4::note_mtl4_fallback("upscale_metalfx_check_or_probe");
                        return None;
                    }
                    if !crate::mtl4::fx_temporal_supported(&self.dev) {
                        crate::mtl4::note_mtl4_fallback("upscale_metalfx_unsupported");
                        return None;
                    }
                    let Some(compiler) = self.mtl4.compiler(&self.dev) else {
                        crate::mtl4::note_mtl4_fallback("upscale_metalfx_no_compiler");
                        return None;
                    };
                    let upscale_arc = self.mtl4.upscale();
                    let prep_ok = {
                        let mut upscale = upscale_arc
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        upscale.prepare(&self.dev, &compiler, up)
                    };
                    if let Err(error) = prep_ok {
                        tracing::debug!(%error, "metalfx-mtl4: falling back to Metal 3 upscale");
                        crate::mtl4::note_mtl4_fallback("upscale_metalfx_prepare");
                        return None;
                    }
                    has_upscale_replace = true;
                    mtl4_upscale_arc = Some(upscale_arc);
                }
                Pass::Ambient(_) => {
                    crate::mtl4::note_mtl4_fallback("ambient_pass");
                    return None;
                }
            }
        }

        let depth_scratch = if max_depth_scratch > 0 {
            let Some(buf) = self.dev.newBufferWithLength_options(
                max_depth_scratch.max(256),
                self.buffer_options(MTLResourceOptions::StorageModePrivate),
            ) else {
                crate::mtl4::note_mtl4_fallback("depth_scratch_alloc");
                return None;
            };
            Some(buf)
        } else {
            None
        };

        let gates_pso = if has_indirect {
            match self.gate_kernel(&self.gates, "gates") {
                Ok(pso) => Some(crate::encode_parallel::SendObj(pso.retain())),
                Err(_) => {
                    crate::mtl4::note_mtl4_fallback("gates_pso");
                    return None;
                }
            }
        } else {
            None
        };

        // Commit all dirty heap residency sets UP FRONT from the deduplicated `unique_heaps`
        // collected during the single validation scan (no second 6,200-cmd scan of `work.passes`).
        let mut heap_sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>> =
            Vec::with_capacity(unique_heaps.len());
        let mut seen_heaps: Vec<*const Heap> = Vec::with_capacity(unique_heaps.len());
        for h in unique_heaps {
            let ptr = h as *const Heap;
            if !seen_heaps.contains(&ptr) {
                self.use_heap_cb(h, &mut seen_heaps, |set| heap_sets.push(set.retain()));
            }
        }

        let interp_capture = self.interp_capture.get();
        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        let can_async = async_encode::mtl4_async_enabled()
            && !has_upscale_capture
            && !(has_upscale_replace && interp_capture)
            && !queue.fence_started()
            && !async_encode::has_worker_fence_state_for(queue_id);

        if !can_async {
            // Drain async Metal 3/4 encode & sync QFO state BEFORE `hw_rt_vrt1_bind_headers_only`
            // / `hw_rt_residency_set` so `cache.flush_pending_builds()` never flushes `build_queue`
            // waiting on an undrained `pre_build_event`.
            if async_encode::enabled() {
                async_encode::drain();
            }
            async_encode::sync_queue_fence_state(queue);
            if work.passes.is_empty() && !guest.is_empty() && queue.fence_started() {
                crate::mtl4::note_mtl4_fallback("guest_only_zero_pass_qfo");
                return None;
            }
        }

        // Only require VRT1 bind when `BAREMETAL_HW_RT` is `vrt1`/`3` (and treat unbuilt headers as
        // no-op bind matching M3); never trap non-RT runs.
        let rt_bind = if has_hw_rt {
            static VRT1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let vrt1_on = *VRT1.get_or_init(|| {
                matches!(
                    std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
                    Some("vrt1") | Some("3")
                )
            });
            static LEGACY_RT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let legacy_on = *LEGACY_RT.get_or_init(|| {
                matches!(
                    std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
                    Some("1") | Some("2")
                )
            });
            if vrt1_on {
                match (self.hw_rt_vrt1_bind_headers_only(), self.hw_rt_residency_set()) {
                    (Some(bind), Some(rt_set)) => Some((bind, rt_set)),
                    (None, _) => None,
                    (Some(_), None) => {
                        crate::mtl4::note_mtl4_fallback("hw_rt_residency_set_none");
                        return None;
                    }
                }
            } else if legacy_on {
                crate::mtl4::note_mtl4_fallback("hw_rt_legacy_mode");
                return None;
            } else {
                None
            }
        } else {
            None
        };

        if let Some(((_, ring_idx, ref header_vas), _)) = rt_bind {
            for h in hw_rt_heaps {
                self.write_hw_rt_vrt1_heap_slots(h, ring_idx, header_vas);
            }
        }

        let hw_rt_wait = if rt_bind.is_some() {
            self.hw_rt_sync_event()
                .filter(|(ev, val)| *val > 0 && ev.signaledValue() < *val)
        } else {
            None
        };

        // Pre-compute compute hazard plans on `TITLE` only when `has_compute` is true (zero alloc
        // on render-only / blit-only submissions).
        let mut compute_plans: Vec<Option<compute_hazards::PlannedPass<'_, '_>>> = if has_compute {
            let mut plans = Vec::with_capacity(work.passes.len());
            for pass in work.passes {
                if let Pass::Compute(dispatches) = pass {
                    plans.push(Some(compute_hazards::plan_pass_mtl4(
                        self, dispatches, true, true,
                    )));
                } else {
                    plans.push(None);
                }
            }
            plans
        } else {
            Vec::new()
        };

        let batch_pass_cap = crate::mtl4::mtl4_batch_max_passes();
        let max_batch_passes = match self.passes_per_buffer {
            Some(p) if p > 0 => p.min(batch_pass_cap),
            _ => batch_pass_cap,
        };
        let batch_enabled = crate::mtl4::mtl4_batch_enabled();
        let rt_ring_idx = rt_bind.as_ref().map(|((_, idx, _), _)| *idx);
        let rt_set = rt_bind.map(|(_, set)| set);

        if can_async {
            let mut mtl4_slot = queue.ensure_mtl4(self)?;
            let mtl4_q = mtl4_slot.as_mut()?;
            // Check unordered M3 prior via TITLE-only fields (ZERO `Mtl4QueueInner` mutex lock!).
            let prior_order_seq = queue.3.get();
            let m3_epoch = queue.m3_submit_epoch();
            let same_mtl4_prev = prior_order_seq > 0
                && prior_order_seq == mtl4_q.queued_order_seq()
                && mtl4_q.queued_m3_epoch() == m3_epoch;
            if !same_mtl4_prev && !queue.1.get() && m3_epoch != mtl4_q.queued_m3_epoch() {
                crate::mtl4::note_mtl4_fallback("unordered_m3_prior");
                return None;
            }

            // Encode waits strictly BEFORE signals on `TITLE` in submission order.
            let mut incoming_waits: Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)> =
                Vec::with_capacity(work.waits.len() + usize::from(hw_rt_wait.is_some()));
            if let Some((ev, val)) = hw_rt_wait {
                incoming_waits.push((crate::encode_parallel::SendObj(ev), val));
            }
            for (f, v) in work.waits {
                if let Some((ev, raw)) = f.encode_wait(*v)
                    && raw > 0
                    && ev.signaledValue() < raw
                {
                    incoming_waits.push((crate::encode_parallel::SendObj(ev), raw));
                }
            }
            let mut signal_pairs: Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)> =
                Vec::with_capacity(work.signals.len());
            let mut signal_error: Option<String> = None;
            for (f, v) in work.signals {
                match f.encode_signal(&self.dev, *v) {
                    Ok(pairs) => {
                        signal_pairs.extend(
                            pairs
                                .into_iter()
                                .map(|(ev, raw)| (crate::encode_parallel::SendObj(ev), raw)),
                        );
                    }
                    Err(e) => {
                        signal_error.get_or_insert_with(|| e.to_string());
                    }
                }
            }

            let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            let end_serial = serial + 1;
            let order_seq = queue.next_event_seq();
            queue.clear_last_enc_render();
            mtl4_q.set_queued_order(order_seq, m3_epoch);
            let mtl4_inner = mtl4_q.clone_inner_arc();
            drop(mtl4_slot);

            let params = async_encode::Mtl4EnqueueParams {
                dev: crate::encode_parallel::SendObj(self.dev.clone()),
                default_depth: crate::encode_parallel::SendObj(self.default_depth.clone()),
                gates_pso,
                guest_kernels,
                depth_scratch: depth_scratch.map(crate::encode_parallel::SendObj),
                pool_set_ids: std::sync::Arc::clone(&*self.pool_set_ids.borrow()),
                heap_sets: heap_sets
                    .into_iter()
                    .map(crate::encode_parallel::SendObj)
                    .collect(),
                rt_set: rt_set.map(crate::encode_parallel::SendObj),
                rt_ring_idx,
                hazard_untracked: self.hazard_untracked,
                trace_fails: self.trace_fails,
                max_batch_passes,
                batch_enabled,
                render_on,
                gate_dispatches: std::sync::Arc::clone(&self.gate_dispatches),
                queue_id,
                queue_ordered: queue.1.get(),
                mtl4_inner,
                order_event: crate::encode_parallel::SendObj(queue.2.clone()),
                serial,
                end_serial,
                prior_order_seq,
                order_seq,
                m3_epoch,
                incoming_waits,
                signal_pairs,
                title_signals_count: work.signals.len(),
                signal_error: signal_error.clone(),
                has_render,
                prepared_clears,
                guest: std::mem::take(guest),
                mtl4_upscale: mtl4_upscale_arc,
                est_cmds,
            };
            if let Err(e) =
                async_encode::enqueue_mtl4_job(params, work.passes, &mut compute_plans)
            {
                return Some(Err(e));
            }
            return match signal_error {
                Some(error) => Some(Err(SubmitFailure {
                    committed: true,
                    refused: Vec::new(),
                    error,
                })),
                None => Some(Ok(())),
            };
        }

        // Sync fallback path (`BAREMETAL_METAL_ENCODE_WORKER=0`, `Upscale(capture_only)`,
        // `interp_capture`, or QFO).
        let mut prepared_renders = if has_render {
            match build_mtl4_prepared_renders(&self.dev, work.passes) {
                Ok(v) => v,
                Err(()) => {
                    crate::mtl4::note_mtl4_fallback("prepare_render_pass_desc");
                    return None;
                }
            }
        } else {
            Vec::new()
        };
        let mut incoming_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
            Vec::with_capacity(work.waits.len() + usize::from(hw_rt_wait.is_some()));
        if let Some((ev, val)) = hw_rt_wait {
            incoming_waits.push((ev, val));
        }
        for (f, v) in work.waits {
            if let Some((ev, raw)) = f.encode_wait(*v)
                && raw > 0
                && ev.signaledValue() < raw
            {
                incoming_waits.push((ev, raw));
            }
        }
        let mtl4_arc = {
            let mut mtl4_slot = queue.ensure_mtl4(self)?;
            mtl4_slot.as_mut()?.clone_inner_arc()
        };
        let pool_ids = self.pool_set_ids.borrow();
        let guest_kernel_refs = guest_kernels
            .as_ref()
            .map(|[a, b, c]| [&*a.0, &*b.0, &*c.0]);
        let ctx = Mtl4ExecContext {
            dev: &self.dev,
            default_depth: &self.default_depth,
            gates_pso: gates_pso.as_ref().map(|p| &*p.0),
            guest_kernels: guest_kernel_refs,
            depth_scratch: depth_scratch.as_deref(),
            pool_set_ids: &**pool_ids,
            heap_sets: &heap_sets,
            rt_set: rt_set.as_ref(),
            rt_ring_idx,
            hazard_untracked: self.hazard_untracked,
            trace_fails: self.trace_fails,
            max_batch_passes,
            batch_enabled,
            render_on,
            gate_dispatches: &self.gate_dispatches,
            interp_inputs: Some(&self.interp_inputs),
            interp_capture,
            mtl4_upscale: mtl4_upscale_arc.as_deref(),
        };
        let input = Mtl4ExecInput {
            queue_id,
            queue_ordered: queue.1.get(),
            mtl4_arc: &mtl4_arc,
            order_event: queue.2.clone(),
            reserved_serial: None,
            reserved_order: None,
            m3_epoch: queue.m3_submit_epoch(),
            incoming_waits,
            signal_pairs: Vec::new(),
            sync_signals: Some(work.signals),
            title_signals_count: work.signals.len(),
            signal_error: None,
            passes: work.passes,
            compute_plans: &compute_plans,
            barrier_needs_alias: None,
            dedup_tables: None,
            prepared_renders: &mut prepared_renders,
            prepared_clears: &mut prepared_clears,
            guest: std::mem::take(guest),
        };
        let outcome = execute_mtl4_submission(&ctx, input, Some((self, queue)));
        drop(pool_ids);
        match outcome {
            Mtl4ExecOutcome::Done {
                order_seq,
                m3_epoch,
            } => {
                if let Some(seq) = order_seq
                    && let Some(mtl4_q) = queue.5.borrow().as_ref()
                {
                    mtl4_q.set_queued_order(seq, m3_epoch);
                }
                Some(Ok(()))
            }
            Mtl4ExecOutcome::CommittedErr {
                error,
                order_seq,
                m3_epoch,
            } => {
                if let Some(seq) = order_seq
                    && let Some(mtl4_q) = queue.5.borrow().as_ref()
                {
                    mtl4_q.set_queued_order(seq, m3_epoch);
                }
                Some(Err(error))
            }
            Mtl4ExecOutcome::Fallback {
                guest: returned_guest,
                ..
            } => {
                *guest = returned_guest;
                None
            }
        }
    }
}

/// Encode all `BlitOp` variants on an open `MTL4ComputeCommandEncoder` (100% M3 parity).
/// Coalesces disjoint buffer Fill/Copy ops without redundant intra-blit barriers; inserts
/// `Blit -> Blit` barriers on overlapping ranges, texture blits, and scratch round-trips.
fn encode_blit_mtl4(
    dev: &ProtocolObject<dyn MTLDevice>,
    hazard_untracked: bool,
    mtl4: &mut crate::mtl4::Mtl4QueueInner,
    batch: &mut crate::mtl4::OpenBatch,
    enc: *mut std::ffi::c_void,
    ops: &[BlitOp<'_, Metal>],
    depth_scratch: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Option<bool> {
        let off = |b: &Buffer, p: *const u8| p as usize - b.base as usize;
        let overlaps = |spans: &[(u64, u64)], start: u64, end: u64| -> bool {
            spans.iter().any(|&(s, e)| start < e && s < end)
        };
        let tex_dims = |t: &ProtocolObject<dyn MTLTexture>, mip: usize| {
            [
                (t.width() >> mip).max(1),
                (t.height() >> mip).max(1),
                (t.depth() >> mip).max(1),
            ]
        };
        let fits_region = |t: &ProtocolObject<dyn MTLTexture>,
                           mip: usize,
                           slice: usize,
                           at: [usize; 3],
                           sz: [usize; 3]| {
            if sz.contains(&0) || mip >= t.mipmapLevelCount() || slice >= mtl_texture_slices(t) {
                return false;
            }
            let dims = tex_dims(t, mip);
            (0..3).all(|i| at[i].saturating_add(sz[i]) <= dims[i])
        };
        let fits_buffer_transfer = |what: &str,
                                    buf: (&Buffer, *const u8),
                                    t: &Texture,
                                    mip: usize,
                                    slice: usize,
                                    at: [usize; 3],
                                    sz: [usize; 3],
                                    row_pitch: usize,
                                    slice_pitch: usize,
                                    len: usize|
         -> Option<(usize, usize, usize)> {
            let plane = t.format == Format::D32FloatS8;
            let align = if plane { 4 } else { t.format.block().1 };
            let buf_off = off(buf.0, buf.1);
            let rows_fit = if plane {
                (sz[2] - 1) * slice_pitch + (sz[1] - 1) * row_pitch + sz[0] * 4 <= len
                    && row_pitch >= sz[0] * 4
            } else {
                transfer_fits(what, t, mip, sz, row_pitch, slice_pitch, len)
            };
            if (is_depth(t.tex.pixelFormat())
                && !matches!(
                    t.format,
                    Format::D32FloatS8 | Format::D32Float | Format::D16Unorm
                ))
                || !fits_region(&t.tex, mip, slice, at, sz)
                || buf_off % align != 0
                || row_pitch % align != 0
                || buf_off.saturating_add(len) > buf.0.buf.length()
                || !rows_fit
            {
                return None;
            }
            let is_1d = matches!(
                t.tex.textureType(),
                MTLTextureType::Type1D | MTLTextureType::Type1DArray
            );
            let row_bytes = if is_1d { 0 } else { row_pitch };
            let slice_bytes = if is_1d {
                0
            } else if sz[2] > 1 || t.tex.textureType() == MTLTextureType::Type3D {
                slice_pitch
            } else {
                0
            };
            (slice_bytes % align == 0).then_some((buf_off, row_bytes, slice_bytes))
        };

        // SAFETY: `enc` is a live `MTL4ComputeCommandEncoder`.
        let e = unsafe { &*(enc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>) };
        // Track 128-byte cache-line-aligned spans so concurrent MTL4 sub-word/sub-line fills
        // (e.g. `write_value` emitting adjacent 1-byte fills at `addr`, `addr+1`, `addr+2`) never
        // race on a GPU RMW cache line and clobber semaphore bytes back to a stale value.
        const BLIT_COHERENCE_ALIGN: u64 = 128;
        let line_span = |start: u64, end: u64| -> (u64, u64) {
            let s = start & !(BLIT_COHERENCE_ALIGN - 1);
            let e = end.saturating_add(BLIT_COHERENCE_ALIGN - 1) & !(BLIT_COHERENCE_ALIGN - 1);
            (s, e)
        };
        let mut blit_writes: Vec<(u64, u64)> = Vec::new();
        let mut blit_reads: Vec<(u64, u64)> = Vec::new();
        let mut had_any_op = false;
        let mut had_tex_op = false;
        for op in ops.iter().filter(|op| copy_back::blit_op_encodes_work(op)) {
            match op {
                BlitOp::Fill { dst, len, value } if *len > 0 => {
                    let dst_gpu = dst.0.gpu_address_at(dst.1);
                    let dst_end = dst_gpu.saturating_add(*len as u64);
                    let (dst_line_s, dst_line_e) = line_span(dst_gpu, dst_end);
                    let hazard = had_tex_op
                        || overlaps(&blit_writes, dst_line_s, dst_line_e)
                        || overlaps(&blit_reads, dst_line_s, dst_line_e);
                    if hazard {
                        crate::mtl4::Mtl4Queue::barrier_stages(
                            enc,
                            crate::mtl4::STAGE_BLIT,
                            crate::mtl4::STAGE_BLIT,
                        );
                        blit_writes.clear();
                        blit_reads.clear();
                        had_tex_op = false;
                    }
                    let o = off(dst.0, dst.1);
                    crate::mtl4::Mtl4Queue::fill_buffer(enc, &dst.0.buf, o, *len, *value);
                    blit_writes.push((dst_line_s, dst_line_e));
                    had_any_op = true;
                }
                BlitOp::Fill { .. } => {}
                BlitOp::Copy { src, dst, len } if *len > 0 => {
                    let src_gpu = src.0.gpu_address_at(src.1);
                    let src_end = src_gpu.saturating_add(*len as u64);
                    let dst_gpu = dst.0.gpu_address_at(dst.1);
                    let dst_end = dst_gpu.saturating_add(*len as u64);
                    let (src_line_s, src_line_e) = line_span(src_gpu, src_end);
                    let (dst_line_s, dst_line_e) = line_span(dst_gpu, dst_end);
                    let hazard = had_tex_op
                        || overlaps(&blit_writes, src_line_s, src_line_e)
                        || overlaps(&blit_writes, dst_line_s, dst_line_e)
                        || overlaps(&blit_reads, dst_line_s, dst_line_e);
                    if hazard {
                        if had_tex_op {
                            crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                                enc,
                                crate::mtl4::STAGE_BLIT,
                                crate::mtl4::STAGE_BLIT,
                            );
                        } else {
                            crate::mtl4::Mtl4Queue::barrier_stages(
                                enc,
                                crate::mtl4::STAGE_BLIT,
                                crate::mtl4::STAGE_BLIT,
                            );
                        }
                        blit_writes.clear();
                        blit_reads.clear();
                        had_tex_op = false;
                    }
                    crate::mtl4::Mtl4Queue::copy_buffer(
                        enc,
                        &src.0.buf,
                        off(src.0, src.1),
                        &dst.0.buf,
                        off(dst.0, dst.1),
                        *len,
                    );
                    blit_reads.push((src_line_s, src_line_e));
                    blit_writes.push((dst_line_s, dst_line_e));
                    had_any_op = true;
                    // Mark `pending_aliasing` on page-sized copies (>= 4KB) so any subsequent
                    // compute/render pass reading an aliased placed texture or pool view gets
                    // `Device | ResourceAlias` visibility, while tiny buffer copies keep fast
                    // Device-only barriers.
                    if *len >= 4096 {
                        batch.pending_aliasing = true;
                    }
                }
                BlitOp::Copy { .. } => {}
                BlitOp::CopyTexture {
                    src,
                    src_mip,
                    src_slice,
                    src_origin,
                    size: sz,
                    dst,
                    dst_mip,
                    dst_slice,
                    dst_origin,
                } => {
                    if sz.contains(&0) {
                        continue;
                    }
                    if !direct_copy(src.format, dst.format) {
                        let ((sw, sb), (dw, db)) = (src.format.block(), dst.format.block());
                        let bytes = |f: Format, b: usize| if f == Format::D32FloatS8 { 4 } else { b };
                        if bytes(src.format, sb) != bytes(dst.format, db)
                            || !fits_region(&src.tex, *src_mip, *src_slice, *src_origin, *sz)
                        {
                            continue;
                        }
                        let (row, rows) = (
                            sz[0].div_ceil(sw) * bytes(src.format, sb),
                            sz[1].div_ceil(sw),
                        );
                        let dims = tex_dims(&dst.tex, *dst_mip);
                        let d: [usize; 3] = std::array::from_fn(|i| match i {
                            2 => sz[2],
                            _ if dw > sw => (sz[i] * dw).min(dims[i].saturating_sub(dst_origin[i])),
                            _ if sw > dw => sz[i].div_ceil(sw),
                            _ => sz[i],
                        });
                        if !fits_region(&dst.tex, *dst_mip, *dst_slice, *dst_origin, d) {
                            continue;
                        }
                        let opts = if hazard_untracked {
                            MTLResourceOptions::StorageModePrivate
                                | MTLResourceOptions::HazardTrackingModeUntracked
                        } else {
                            MTLResourceOptions::StorageModePrivate
                        };
                        let Some(scratch) = dev
                            .newBufferWithLength_options((row * rows * sz[2]).max(16), opts)
                        else {
                            continue;
                        };
                        batch.add_transient_ptr(NonNull::from(ProtocolObject::from_ref(&*scratch)));
                        // SAFETY: `MTLBuffer` protocol object is an `AnyObject`.
                        mtl4.retain_for_active_slot(unsafe {
                            Retained::cast_unchecked(scratch.clone())
                        });
                        if had_any_op {
                            crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                                enc,
                                crate::mtl4::STAGE_BLIT,
                                crate::mtl4::STAGE_BLIT,
                            );
                            blit_writes.clear();
                            blit_reads.clear();
                        }
                        let pitch = if sz[2] > 1 { row * rows } else { 0 };
                        // SAFETY: regions validated above; scratch is resident and retained.
                        unsafe {
                            e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                                &src.tex,
                                *src_slice,
                                *src_mip,
                                origin(*src_origin),
                                size(*sz),
                                &scratch,
                                0,
                                row,
                                pitch,
                                depth_plane(src),
                            );
                        }
                        crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                            enc,
                            crate::mtl4::STAGE_BLIT,
                            crate::mtl4::STAGE_BLIT,
                        );
                        // SAFETY: regions validated above; aliasing barrier orders texture->buf before buf->texture.
                        unsafe {
                            e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                                &scratch,
                                0,
                                row,
                                pitch,
                                size(d),
                                &dst.tex,
                                *dst_slice,
                                *dst_mip,
                                origin(*dst_origin),
                                depth_plane(dst),
                            );
                        }
                        had_any_op = true;
                        had_tex_op = true;
                        batch.pending_aliasing = true;
                        continue;
                    }
                    if !fits_region(&src.tex, *src_mip, *src_slice, *src_origin, *sz)
                        || !fits_region(&dst.tex, *dst_mip, *dst_slice, *dst_origin, *sz)
                    {
                        continue;
                    }
                    let view = if src.tex.pixelFormat() == dst.tex.pixelFormat() {
                        None
                    } else if !is_depth(src.tex.pixelFormat())
                        && !is_depth(dst.tex.pixelFormat())
                        && castable(src.format, dst.format)
                        && src.tex.textureType() == dst.tex.textureType()
                        && src.tex.usage().contains(MTLTextureUsage::PixelFormatView)
                    {
                        let v = src.tex.newTextureViewWithPixelFormat(dst.tex.pixelFormat());
                        if let Some(ref view_obj) = v {
                            // SAFETY: `MTLTexture` view is an `AnyObject`; root texture is already resident.
                            mtl4.retain_for_active_slot(unsafe {
                                Retained::cast_unchecked(view_obj.clone())
                            });
                        }
                        v
                    } else {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| {
                            tracing::warn!(
                                src = ?src.format,
                                dst = ?dst.format,
                                "metal4: skipping incompatible CopyTexture formats"
                            );
                        });
                        continue;
                    };
                    if src.tex.pixelFormat() != dst.tex.pixelFormat() && view.is_none() {
                        continue;
                    }
                    if had_any_op {
                        crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                            enc,
                            crate::mtl4::STAGE_BLIT,
                            crate::mtl4::STAGE_BLIT,
                        );
                        blit_writes.clear();
                        blit_reads.clear();
                    }
                    let src_tex: &ProtocolObject<dyn MTLTexture> =
                        view.as_deref().unwrap_or(&*src.tex);
                    // SAFETY: regions validated above; matching pixel format (via castable view if needed).
                    unsafe {
                        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            src_tex,
                            *src_slice,
                            *src_mip,
                            origin(*src_origin),
                            size(*sz),
                            &dst.tex,
                            *dst_slice,
                            *dst_mip,
                            origin(*dst_origin),
                        );
                    }
                    had_any_op = true;
                    had_tex_op = true;
                    batch.pending_aliasing = true;
                }
                BlitOp::CopyDepthPlane {
                    texture,
                    color,
                    mip,
                    slice,
                    stencil,
                    to_texture,
                    size: sz,
                    row_pitch,
                } => {
                    let format = texture.tex.pixelFormat();
                    let (color_format, texel, options) = match (format, *stencil) {
                        (MTLPixelFormat::Depth32Float_Stencil8, true) => {
                            (MTLPixelFormat::R8Uint, 1, MTLBlitOption::StencilFromDepthStencil)
                        }
                        (MTLPixelFormat::Depth32Float_Stencil8, false) => {
                            (MTLPixelFormat::R32Float, 4, MTLBlitOption::DepthFromDepthStencil)
                        }
                        (MTLPixelFormat::Depth32Float, false) => {
                            (MTLPixelFormat::R32Float, 4, MTLBlitOption::None)
                        }
                        (MTLPixelFormat::Depth16Unorm, false) => {
                            (MTLPixelFormat::R16Unorm, 2, MTLBlitOption::None)
                        }
                        _ => continue,
                    };
                    let region = [sz[0], sz[1], 1];
                    if color.tex.pixelFormat() != color_format
                        || !fits_region(&texture.tex, *mip, *slice, [0; 3], region)
                        || !fits_region(&color.tex, *mip, *slice, [0; 3], region)
                        || *row_pitch < sz[0] * texel
                        || *row_pitch % texel != 0
                    {
                        continue;
                    }
                    let scratch = depth_scratch?;
                    if had_any_op {
                        crate::mtl4::Mtl4Queue::barrier_stages(
                            enc,
                            crate::mtl4::STAGE_BLIT,
                            crate::mtl4::STAGE_BLIT,
                        );
                        blit_writes.clear();
                        blit_reads.clear();
                    }
                    let bytes = row_pitch * sz[1];
                    let (src_t, src_options, dst_t, dst_options) = if *to_texture {
                        (&color.tex, MTLBlitOption::None, &texture.tex, options)
                    } else {
                        (&texture.tex, options, &color.tex, MTLBlitOption::None)
                    };
                    let whole = size(region);
                    // SAFETY: regions validated above; `scratch` is pre-collected and retained.
                    unsafe {
                        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                            src_t,
                            *slice,
                            *mip,
                            origin([0; 3]),
                            whole,
                            scratch,
                            0,
                            *row_pitch,
                            bytes,
                            src_options,
                        );
                    }
                    crate::mtl4::Mtl4Queue::barrier_stages(
                        enc,
                        crate::mtl4::STAGE_BLIT,
                        crate::mtl4::STAGE_BLIT,
                    );
                    // SAFETY: barrier orders texture->scratch before scratch->texture.
                    unsafe {
                        e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                            scratch,
                            0,
                            *row_pitch,
                            bytes,
                            whole,
                            dst_t,
                            *slice,
                            *mip,
                            origin([0; 3]),
                            dst_options,
                        );
                    }
                    had_any_op = true;
                    had_tex_op = true;
                    batch.pending_aliasing = true;
                }
                BlitOp::CopyBufferToTexture {
                    src,
                    len,
                    row_pitch,
                    slice_pitch,
                    size: sz,
                    dst,
                    dst_mip,
                    dst_slice,
                    dst_origin,
                } => {
                    let Some((src_off, row_bytes, slice_bytes)) = fits_buffer_transfer(
                        "copy_buffer_to_texture",
                        *src,
                        dst,
                        *dst_mip,
                        *dst_slice,
                        *dst_origin,
                        *sz,
                        *row_pitch,
                        *slice_pitch,
                        *len,
                    ) else {
                        continue;
                    };
                    if had_any_op {
                        crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                            enc,
                            crate::mtl4::STAGE_BLIT,
                            crate::mtl4::STAGE_BLIT,
                        );
                        blit_writes.clear();
                        blit_reads.clear();
                    }
                    // SAFETY: validated above; passes depth_plane option for M3 parity.
                    unsafe {
                        e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                            &src.0.buf,
                            src_off,
                            row_bytes,
                            slice_bytes,
                            size(*sz),
                            &dst.tex,
                            *dst_slice,
                            *dst_mip,
                            origin(*dst_origin),
                            depth_plane(dst),
                        );
                    }
                    had_any_op = true;
                    had_tex_op = true;
                    batch.pending_aliasing = true;
                }
                BlitOp::CopyTextureToBuffer {
                    src,
                    src_mip,
                    src_slice,
                    src_origin,
                    size: sz,
                    dst,
                    len,
                    row_pitch,
                    slice_pitch,
                } => {
                    let Some((dst_off, row_bytes, slice_bytes)) = fits_buffer_transfer(
                        "copy_texture_to_buffer",
                        *dst,
                        src,
                        *src_mip,
                        *src_slice,
                        *src_origin,
                        *sz,
                        *row_pitch,
                        *slice_pitch,
                        *len,
                    ) else {
                        continue;
                    };
                    if had_any_op {
                        crate::mtl4::Mtl4Queue::barrier_stages_aliasing(
                            enc,
                            crate::mtl4::STAGE_BLIT,
                            crate::mtl4::STAGE_BLIT,
                        );
                        blit_writes.clear();
                        blit_reads.clear();
                    }
                    // SAFETY: validated above; passes depth_plane option for M3 parity.
                    unsafe {
                        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                            &src.tex,
                            *src_slice,
                            *src_mip,
                            origin(*src_origin),
                            size(*sz),
                            &dst.0.buf,
                            dst_off,
                            row_bytes,
                            slice_bytes,
                            depth_plane(src),
                        );
                    }
                    had_any_op = true;
                    had_tex_op = true;
                    batch.pending_aliasing = true;
                }
            }
        }
        Some(had_any_op)
}

impl GraphicsBackend for Metal {
    type RenderPipeline = RenderPipeline;

    fn create_render_pipeline(&self, d: &RenderPipelineDesc<'_>) -> Result<RenderPipeline, String> {
        let compiled = self.compiler()?.render(d)?;
        self.finish_render(d, compiled)
    }

    /// As `create_compute_pipeline_within`: converted and compiled on a `pipeline-compile`
    /// thread, and picked up by the same call later when `wait` was not enough.
    fn create_render_pipeline_within(
        &self,
        d: &RenderPipelineDesc<'_>,
        wait: std::time::Duration,
    ) -> Result<Option<RenderPipeline>, String> {
        let key = render_key(d);
        let want_dilate = conservative_dilate_enabled();
        let made = crate::metal::within(&self.compiling_render, key, wait, d.mesh.is_some() || crate::metal::render_offlock(), || {
            let (compiler, owned) = (self.compiler()?, OwnedDesc::of(d));
            Ok(move || compiler.render_with_dilate(&owned.desc(), want_dilate))
        })?;
        made.map(|made| made.and_then(|compiled| self.finish_render(d, compiled))).transpose()
    }

    fn render_pipeline_targetless(&self, p: &RenderPipeline) -> bool {
        p.targetless
    }

    fn same_attachment(&self, a: &Texture, b: &Texture) -> bool {
        same_attachment_tex(a, b)
    }

    fn name_render_pipeline(&self, p: &RenderPipeline, name: &str) {
        if self.trace_fails || self.gate_stats.is_some() || self.pass_timing.is_some() {
            let key = Retained::as_ptr(&p.pso) as *const u8 as usize;
            self.pipe_names.borrow_mut().insert(key, name.to_string());
        }
    }

    fn submit_passes(&self, queue: &Queue, work: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
        let _activity = crate::mtl4::mtl4_enabled().then(crate::mtl4::Mtl4SubmitActivityGuard::enter);
        let track_rt_writes = self.bvh_metal.borrow().should_track_gpu_writes();
        let res = self.submit_passes_inner(queue, work);
        if res.is_ok() || res.as_ref().is_err_and(|e| e.committed) {
            queue.note_submitted();
        }
        if track_rt_writes && !work.passes.is_empty() {
            let submit_mark = SERIAL.load(std::sync::atomic::Ordering::Acquire);
            self.record_hw_rt_gpu_writes(work.passes, submit_mark);
        }
        res
    }
}

impl Metal {
    fn record_hw_rt_gpu_writes(&self, passes: &[Pass<'_, Self>], submit_mark: u64) {
        let mut spans: Vec<(u64, u64)> = Vec::new();
        let mut unbounded = false;
        for pass in passes {
            match pass {
                Pass::Blit(ops) => {
                    for op in ops {
                        match op {
                            BlitOp::Copy { dst, len, .. }
                            | BlitOp::Fill { dst, len, .. }
                            | BlitOp::CopyTextureToBuffer { dst, len, .. } => {
                                if *len > 0 {
                                    let start = self.gpu_address(dst.0, dst.1);
                                    spans.push((start, start.saturating_add(*len as u64)));
                                }
                            }
                            BlitOp::CopyTexture { .. }
                            | BlitOp::CopyBufferToTexture { .. }
                            | BlitOp::CopyDepthPlane { .. } => {}
                        }
                    }
                }
                Pass::Compute(dispatches) => {
                    for d in *dispatches {
                        if !compute_hazards::collect_dispatch_write_spans(d, &mut spans) {
                            unbounded = true;
                        }
                    }
                }
                Pass::Render(rp) => {
                    for d in &rp.draws {
                        if !compute_hazards::collect_draw_write_spans(d, &mut spans) {
                            unbounded = true;
                        }
                    }
                }
                Pass::Ambient(_) | Pass::Upscale(_) | Pass::ClearColorRects { .. } => {}
            }
        }
        if !spans.is_empty() || unbounded {
            let mut bvh = self.bvh_metal.borrow_mut();
            if !spans.is_empty() {
                bvh.record_gpu_write_spans(&spans, submit_mark);
            }
            if unbounded {
                bvh.record_gpu_write_unbounded(submit_mark);
            }
        }
    }

    fn submit_passes_inner(&self, queue: &Queue, work: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
        // First, so it drains last, after every local, on each return.
        let _pool = SubmitPool::push();
        let mut guest = self.guest.pending.take();
        self.let_go_of_done();
        self.log_gate_stats();
        if self.trace_fails {
            report_in_flight();
            self.trace_enc.borrow_mut().clear();
            self.trace_args.borrow_mut().clear();
        }
        // The piece event of a split submission (see below) is made before anything else: its
        // failure is then a submission that never committed with no queue or fence state touched
        // (the title queues a signal again; the host pays the fills). Made after the queue's order
        // value was raised, a failure lost that value, and every later command buffer of the
        // queue waited for it until `recover_lost` paid it 30 s later (#10).
        let per = self.passes_per_buffer(work.passes.len());
        let allow_guest = !guest.is_empty()
            && baremetal_core::switch_on!(baremetal_core::switches::PARALLEL_ENCODE_GUEST);
        if let Some(res) = self.try_submit_passes_mtl4(queue, work, &mut guest) {
            return res;
        }
        // Drain any queued async Metal 4 jobs and flush any open batched Metal 4 CB BEFORE
        // falling back to Metal 3 so GPU order holds.
        if crate::mtl4::mtl4_enabled() {
            async_encode::drain();
        }
        if flush_mtl4_open_batch_on_queue_counted_with_reason(
            self,
            queue,
            crate::mtl4::FlushReason::M3Fallback,
        ) {
            self.retire_gate_rings(work_mark());
        }
        if !work.waits.is_empty() {
            let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
            let other = flush_other_mtl4_open_batches_by_id_with_reason(
                queue_id,
                crate::mtl4::FlushReason::M3Fallback,
            );
            if other > 0 {
                self.note_mtl4_committed_cbs(other as u64);
                self.retire_gate_rings(work_mark());
            }
        }
        // Every remaining path submits via Metal 3 (async, parallel, or sync — including 0-pass
        // and elided no-op renders). Bump the M3 epoch so the next Metal 4 submit cannot treat
        // itself as `same_mtl4_prev` across intervening Metal 3 work.
        queue.bump_m3_submit_epoch();
        let has_side = !self.side_programs.is_empty()
            && per == 0
            && self.samples.borrow().is_none()
            && work
                .passes
                .iter()
                .any(|p| matches!(p, Pass::Compute(d) if self.side_program(d)));
        // `BAREMETAL_QUEUE_FENCE_ORDER` is handled inside async_encode (persistent queue fence).
        if !has_side {
            if let Some(res) = self.try_submit_passes_async(queue, work, &mut guest, per, allow_guest) {
                return res;
            }
        }
        async_encode::drain();
        async_encode::sync_queue_fence_state(queue);
        if !has_side {
            if let Some(res) = self.try_submit_passes_parallel(queue, work, &mut guest, per, allow_guest) {
                return res;
            }
        }
        let pieces = if per > 0 && work.passes.len() > per {
            #[cfg(test)]
            let event = if FAIL_PIECE_EVENT.with(|f| f.replace(false)) { None } else { self.dev.newSharedEvent() };
            #[cfg(not(test))]
            let event = self.dev.newSharedEvent();
            Some(track_event(event.ok_or_else(|| SubmitFailure::uncommitted("newSharedEvent failed"))?))
        } else {
            None
        };
        let _submitting = SubmittingGuard::enter();
        let mut cb = self.new_command_buffer(queue).map_err(SubmitFailure::uncommitted)?;
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut label = String::new();
        if self.trace_fails {
            label = format!(
                "q{:x} #{} t={:.3} waits={} signals={} passes={}",
                Retained::as_ptr(&queue.0) as *const u8 as usize,
                serial,
                crate::metal::since_start(),
                work.waits.len(),
                work.signals.len(),
                work.passes.len()
            );
            cb.setLabel(Some(&objc2_foundation::NSString::from_str(&label)));
        }
        for (f, v) in work.waits {
            if let Some((ev, raw)) = f.encode_wait(*v) {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), raw);
            }
        }
        // With residency sets the encoders do not name what they reach through a heap (nor, with
        // the pool's set on the queue, the title's buffers), so Metal cannot order them: this
        // command buffer starts after the previous one finished, and each encoder after the one
        // before. `BAREMETAL_QUEUE_FENCE_ORDER` replaces the cross-CB shared-event drain with one
        // persistent queue fence (fail closed: missing fence falls back to the event path).
        // `BAREMETAL_HAZARD_UNTRACKED` drops Metal's automatic waits, so the same Order fences
        // must stay even when residency is off.
        let fence_on_barrier = fence_on_barrier();
        if self.hazard_untracked && !queue.1.get() {
            queue.1.set(true);
        }
        let set_on_queue = queue.1.get();
        let ordered = set_on_queue;
        let want_fence_order = self.queue_fence_order
            && set_on_queue
            && !fence_on_barrier
            && pieces.is_none()
            && !work.passes.is_empty();
        let qf = want_fence_order.then(|| queue.queue_fence(&self.dev)).flatten();
        let fence_ordered = qf.is_some();
        let leave_fence = queue.fence_started() && !fence_ordered;
        let prior_render_only = queue.last_enc_render();
        let fence_was_started = queue.fence_started();
        let order = ordered.then(|| {
            if let Some(fence) = qf {
                Order::with_persistent_fence(&self.dev, fence, fence_was_started, false)
            } else {
                let mut o = Order::new(&self.dev, fence_on_barrier).with_fence_pool(&queue.4);
                if leave_fence {
                    if let Some(f) = queue.queue_fence(&self.dev) {
                        o = o.with_pre_fence(Some(f));
                    }
                } else if cb_carry_enabled() && rr_frag_wait_enabled() && prior_render_only {
                    o.carry_from_prior_render();
                }
                o
            }
        });
        if leave_fence {
            queue.set_fence_started(false);
            queue.clear_last_enc_render();
        }
        // An unordered queue's order event is raised only after held refused fills (below), which
        // its next command buffer must follow (#478); until then the count is 0, no wait.
        // Fence-ordered CBs drain a prior event once via `event_drained_seq` (keeping `.3` monotonic).
        if fence_ordered {
            let pending = queue.pending_event_seq();
            if pending > 0 {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), pending);
                queue.mark_event_drained(pending);
            }
        } else if queue.pending_event_seq() > 0 {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), queue.3.get());
        }
        // Empty leave-fence CB: wait qf after encodeWaitForEvent, before encodeSignalEvent.
        if work.passes.is_empty() && self.queue_fence_order && fence_was_started {
            if let Some(qf) = queue.queue_fence(&self.dev)
                && let Some(blit) = cb.blitCommandEncoder()
            {
                blit.waitForFence(&qf);
                blit.endEncoding();
            }
        }
        let order = order.as_ref();
        let fuse_guest = !guest.is_empty()
            && matches!(
                work.passes.first(),
                Some(Pass::Compute(dispatches))
                    if dispatches.iter().any(|d| d.indirect.is_some() || !d.groups.contains(&0))
            );
        let mut guest = if fuse_guest {
            guest
        } else {
            self.encode_guest(&cb, order, guest).map_err(SubmitFailure::uncommitted)?;
            Vec::new()
        };
        if ordered && !fence_ordered {
            queue.3.set(queue.3.get() + 1);
        }
        // A pass that cannot be encoded must not take the submission's fence signals and
        // bottom-of-pipe value writes with it: the title's compute queues wait for those writes,
        // and a lost one is `Unsignaled CrossQueueBarrier` (the title then dies). The failing pass
        // is dropped, the command buffer still commits, and the caller is told which passes were
        // dropped, so it can pay only their lost work.
        let mut refused: Vec<usize> = Vec::new();
        let mut first_error: Option<String> = None;
        let mut attached_heaps = Vec::new();
        // Fills of passes refused at encode time, re-encoded below as one blit pass of the same
        // command buffer (#80): on the console a refused pass's value write ran in the GPU's
        // order — after the submission's earlier passes, before its fence signals — and a queue
        // waiting on the fence or polling the memory value must see it there. Paying it on the
        // CPU at submit time instead lets a waiting queue go on before this command buffer's
        // earlier GPU passes have run; a re-encode refused for want of a blit encoder is held for
        // the completion handler (below, #478). Copies are not re-encoded (a copy may have partly
        // run, and its source may have changed since — see `Owed::of`).
        let mut refused_fills: Vec<BlitOp<'_, Metal>> = Vec::new();
        fn take_fills<'a>(ops: &[BlitOp<'a, Metal>]) -> Vec<BlitOp<'a, Metal>> {
            ops.iter()
                .filter_map(|op| match op {
                    BlitOp::Fill { dst, len, value } => Some(BlitOp::Fill { dst: *dst, len: *len, value: *value }),
                    _ => None,
                })
                .collect()
        }
        // A submission's passes can go in command buffers of at most `passes_per_buffer` passes
        // (`BAREMETAL_PASSES_PER_BUFFER` or `BAREMETAL_FRAME_OVERLAP`). macOS stops a command buffer that
        // runs too long on the GPU (`kIOGPUCommandBufferCallbackErrorTimeout`): a world
        // submission of 72 to 80 passes ran 6 to 21 s with the ray-traced passes on, while none of
        // its passes alone took more than 1.4 s. The earlier pieces are committed as they fill.
        // Each piece owes its own value writes, and raises the submission's piece event for the
        // next piece, which waits for it; the last piece owes the fence signals and the order
        // event. A piece the GPU fails pays its own share on the CPU, once ([`Owed`]), so the
        // later pieces still run and nothing is paid twice.
        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        // BAREMETAL_PASS_TIMING: the passes' samples (not for a submission split into pieces).
        let split_compute_timing = self.pass_timing.as_ref().is_some_and(|t| t.split_compute());
        *self.samples.borrow_mut() = match (&self.pass_timing, &pieces) {
            (Some(t), None) => {
                let slots = if split_compute_timing {
                    work.passes
                        .iter()
                        .map(|p| match p {
                            Pass::Compute(dispatches) => crate::pass_timing::contiguous_active_runs(
                                dispatches,
                                |d| d.indirect.is_some() || !d.groups.contains(&0),
                                |d| Retained::as_ptr(&d.pipeline.0) as *const u8 as usize,
                            )
                            .len()
                            .max(1),
                            Pass::Render(rp) => {
                                1 + usize::from(rp.draws.iter().any(|d| d.indirect.is_some()))
                            }
                            _ => 1,
                        })
                        .sum()
                } else {
                    work.passes.len()
                };
                t.samples(&self.dev, slots)
            }
            (Some(t), Some(_)) => {
                t.unsampled();
                None
            }
            (None, _) => None,
        };
        let mut first = 0;
        let mut wave = compute_barriers::WaveState::default();
        let mut inline_encoded_until = 0;
        // BAREMETAL_SIDE_QUEUE (#745 C5.1): not for a submission in pieces or a timed one.
        let side_on = !self.side_programs.is_empty() && pieces.is_none() && self.samples.borrow().is_none();
        let mut side_wait: Option<u64> = None;
        let mut side_moved = false;
        let serial_store_elide = if pieces.is_none()
            && (parallel_submit::cross_gap_store_elide_enabled()
                || parallel_submit::adjacent_clear_dontcare_enabled())
        {
            store_elide::plan(work.passes)
        } else {
            Vec::new()
        };
        let mut pending_barrier = false;
        for (n, pass) in work.passes.iter().enumerate() {
            let already_inlined = n < inline_encoded_until;
            let inherit_barrier = pending_barrier;
            let barrier_before_side = match pass {
                Pass::Compute(d) => {
                    d.first().is_some_and(|x| x.barrier_before.is_set()) || inherit_barrier
                }
                Pass::Render(rp) => rp.barrier_before || inherit_barrier || wave.has_render,
                Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => true,
            };
            if !already_inlined
                && barrier_before_side
                && let Some(value) = side_wait.take()
                && let Some(done) = self.side_done(queue)
            {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*done), value);
            }
            if !already_inlined && inherit_barrier {
                if let Some(o) = order {
                    let _ = o.barrier();
                }
                wave.has_render = false;
                wave.has_tex_compute_write = false;
            }
            compute_barriers::order_before_pass(order, pass, &mut wave);
            // A compute pass that the next pass does not wait for may run beside it on a second queue.
            let next_in_wave = || match work.passes.get(n + 1) {
                Some(Pass::Compute(d)) => !d.first().is_some_and(|x| x.barrier_before.is_set()),
                Some(Pass::Render(rp)) => !rp.barrier_before && !wave.has_render,
                _ => false,
            };
            let mut elided_noop_render = false;
            let encoded = if already_inlined {
                Ok(())
            } else {
                match pass {
                Pass::Compute(dispatches)
                    if side_on
                        && (n > 0 || guest.is_empty())
                        && next_in_wave()
                        && self.side_program(dispatches) =>
                {
                    pending_barrier = false;
                    let _encode = Timer::counted(Metric::EncCompute, Metric::PassesCompute);
                    match self.encode_on_side(queue, &cb, dispatches, set_on_queue) {
                        Some((value, encoded)) => {
                            side_wait = Some(value);
                            side_moved = true;
                            encoded
                        }
                        None => {
                            let pass_guest = if n == 0 { std::mem::take(&mut guest) } else { Vec::new() };
                            self.encode_compute(
                                &cb,
                                dispatches,
                                set_on_queue,
                                order,
                                &mut attached_heaps,
                                pass_guest,
                            )
                        }
                    }
                }
                Pass::Compute(dispatches) => {
                    pending_barrier = false;
                    let _encode = Timer::counted(Metric::EncCompute, Metric::PassesCompute);
                    let pass_guest = if n == 0 { std::mem::take(&mut guest) } else { Vec::new() };
                    let run = if self.inline_compute_fills && !split_compute_timing {
                        inline_fill_run_len(work.passes, n, per)
                    } else {
                        0
                    };
                    if run > 1 {
                        let result = self.encode_compute_inline_run(
                            &cb,
                            &work.passes[n..n + run],
                            set_on_queue,
                            order,
                            &mut attached_heaps,
                            pass_guest,
                        );
                        if result.is_ok() {
                            inline_encoded_until = n + run;
                        }
                        result
                    } else {
                        self.encode_compute(&cb, dispatches, set_on_queue, order, &mut attached_heaps, pass_guest)
                    }
                }
                Pass::Upscale(pass) => {
                    pending_barrier = false;
                    self.encode_upscale(&cb, pass, order);
                    Ok(())
                }
                Pass::Ambient(pass) => {
                    pending_barrier = false;
                    if let Err(error) = self.encode_ambient(&cb, pass, order) {
                        self.ambient.borrow_mut().note_refused(pass.stage, &error);
                    }
                    if let Some(order) = order {
                        order.barrier();
                    }
                    Ok(())
                }
                Pass::Render(rp) => {
                    let is_noop = parallel_submit::is_noop_empty_render_pass(
                        rp.draws.len(),
                        rp.color.iter().any(|c| c.clear.is_some()),
                        rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
                        rp.depth.as_ref().is_some_and(|d| d.clear_stencil.is_some()),
                        false,
                    );
                    let qfo_allows_elide = !(self.queue_fence_order && fence_was_started)
                        || order.is_some_and(|o| o.updates() > 0)
                        || parallel_submit::subsequent_pass_inherits_barrier(
                            work.passes,
                            n,
                            work.passes.len(),
                        );
                    if is_noop
                        && !rp.barrier_before
                        && self.samples.borrow().is_none()
                        && qfo_allows_elide
                    {
                        elided_noop_render = true;
                        Ok(())
                    } else if is_noop
                        && self.samples.borrow().is_none()
                        && pieces.is_none()
                        && qfo_allows_elide
                        && parallel_submit::should_elide_noop_barrier_render(
                            rp,
                            work.passes,
                            n,
                            work.passes.len(),
                        )
                    {
                        pending_barrier = true;
                        elided_noop_render = true;
                        Ok(())
                    } else {
                        pending_barrier = false;
                        let _encode = Timer::counted(Metric::EncRender, Metric::PassesRender);
                        let kill = serial_store_elide.get(n).copied().unwrap_or_default();
                        self.encode_render_with_elide(
                            &cb,
                            rp,
                            set_on_queue,
                            order,
                            &mut attached_heaps,
                            kill,
                        )
                    }
                }
                Pass::Blit(ops) => {
                    pending_barrier = false;
                    let _encode = Timer::counted(Metric::EncBlit, Metric::PassesBlit);
                    self.encode_blit(&cb, ops, order)
                }
                Pass::ClearColorRects { target, color, rects } => {
                    pending_barrier = false;
                    // Include the scratch render and copies here, without timing them twice.
                    let _encode = Timer::counted(Metric::EncRender, Metric::PassesClear);
                    self.encode_color_clear_rects(&cb, target, *color, rects, set_on_queue, order, &mut attached_heaps)
                }
                }
            };
            if encoded.is_ok() && matches!(pass, Pass::Render(_)) && !elided_noop_render {
                wave.has_render = true;
            }
            if matches!(pass, Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_)) {
                wave.has_render = false;
            }
            if let Err(e) = encoded {
                // A pass that cannot be encoded (a render target with no attachments, a piece
                // whose root arguments were never set) is dropped; the passes after it still run,
                // so one bad pass does not cost the frame's whole picture. Its fills are
                // re-encoded below, in the GPU's order (#80).
                if let Pass::Blit(ops) = pass {
                    refused_fills.extend(take_fills(ops));
                }
                refused.push(n);
                if first_error.is_none() {
                    first_error = Some(e);
                }
            }
            if let Some(event) = &pieces
                && (n + 1) % per == 0
                && n + 1 < work.passes.len()
            {
                let piece = ((n + 1) / per) as u64;
                // This piece's refused fills first, then its piece event (#80, GPU order); fills
                // Metal will not re-encode hold it for the piece's completion (#478).
                let held = !refused_fills.is_empty()
                    && self.encode_blit(&cb, &refused_fills, order).is_err();
                let owed = if held {
                    let owed = Owed::of(Vec::new(), &work.passes[first..=n], 0);
                    owed.attach_refund(
                        std::mem::take(&mut refused_fills),
                        vec![(event.clone(), piece)],
                    );
                    owed
                } else {
                    refused_fills.clear();
                    cb.encodeSignalEvent_value(ProtocolObject::from_ref(&**event), piece);
                    Owed::of(vec![(event.clone(), piece)], &work.passes[first..=n], 0)
                };
                // The trace names what this piece holds, not the whole submission.
                let tinfo = self.trace_fails.then(|| {
                    let enc = std::mem::take(&mut *self.trace_enc.borrow_mut()).join(" | ");
                    (format!("{label} piece {piece} | {enc}"), std::mem::take(&mut *self.trace_args.borrow_mut()))
                });
                let piece_owed = self.commit_piece(queue, &cb, owed, piece, tinfo);
                first = n + 1;
                cb = match self.next_piece(queue, work.waits, &mut attached_heaps, Some((&**event, piece))) {
                    Ok(cb) => {
                        if let Some(o) = order {
                            o.reset_piece();
                        }
                        wave = compute_barriers::WaveState::default();
                        cb
                    }
                    Err(e) => {
                        // The current piece never started: every pass from `first` on was lost,
                        // and the earlier pieces did commit. Their fills are paid once the last
                        // committed piece's passes have run on the GPU (#80): the console's
                        // order kept, where paying at submit time would let a waiter go on
                        // before those passes ran. They count as refused for the caller's log.
                        let mut lost: Vec<usize> = refused.iter().copied().collect();
                        lost.extend(first..work.passes.len());
                        let mut refund = std::mem::take(&mut refused_fills);
                        for n in &lost {
                            if let Pass::Blit(ops) = &work.passes[*n] {
                                refund.extend(take_fills(ops));
                            }
                        }
                        // So are what the last piece would have raised after its passes (#10):
                        // the queue's order event (the next command buffer of the queue waits
                        // for it) and the submission's fence signals. Lost, the queue waited 30 s
                        // for `recover_lost`, and a fence's waiters until the title's watchdog.
                        let mut events = Vec::with_capacity(work.signals.len() + 1);
                        if ordered {
                            events.push((queue.2.clone(), queue.3.get()));
                        }
                        let mut error = e;
                        for (f, v) in work.signals {
                            match f.encode_signal(&self.dev, *v) {
                                Ok(pairs) => events.extend(pairs),
                                Err(signal) => error = format!("{error}; a fence signal: {signal}"),
                            }
                        }
                        piece_owed.attach_refund(refund, events);
                        refused = lost;
                        return Err(SubmitFailure {
                            committed: true,
                            refused,
                            error,
                        });
                    }
                };
                if self.trace_fails {
                    let piece = format!("{label} piece {}", piece + 1);
                    cb.setLabel(Some(&objc2_foundation::NSString::from_str(&piece)));
                }
            }
        }
        // A pass still on the second queue ends with the submission: before its fills and signals.
        if let Some(value) = side_wait.take()
            && let Some(done) = self.side_done(queue)
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*done), value);
        }
        // The refused passes' fills, in the GPU's order: after the passes that ran (the order
        // fence above orders each encoder after the one before), before the queue's order event
        // and the fence signals, which a next command buffer may wait for alone (#478). If Metal
        // refuses the re-encode, fills and events are held for the completion handler (`Owed`'s
        // refund), none signalled on the GPU.
        let had_refused_fills = !refused_fills.is_empty();
        let held =
            had_refused_fills && self.encode_blit(&cb, &refused_fills, order).is_err();
        // Fence-ordered CBs skip the shared-event signal unless refused fills force a drain for
        // the next CB; leaving fence-order also signals so the next event-ordered CB is race-free.
        let signal_queue_event = if fence_ordered {
            had_refused_fills
        } else {
            ordered || held
        };
        if signal_queue_event && fence_ordered {
            let n = queue.3.get() + 1;
            queue.3.set(n);
        }
        if signal_queue_event && !held && (ordered || fence_ordered) {
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*queue.2), queue.3.get());
        }
        let mut events = Vec::with_capacity(work.signals.len() + 1);
        if signal_queue_event && (ordered || fence_ordered) {
            events.push((queue.2.clone(), queue.3.get()));
        } else if held && !ordered && !fence_ordered {
            // An unordered queue: its next command buffer waits for this order event, which the
            // handler raises after the fills (see the top, #478).
            let n = queue.3.get() + 1;
            queue.3.set(n);
            events.push((queue.2.clone(), n));
        }
        if fence_ordered && had_refused_fills {
            queue.set_fence_started(false);
            queue.clear_last_enc_render();
        }
        for (f, v) in work.signals {
            match f.encode_signal(&self.dev, *v) {
                Ok(pairs) => {
                    for (ev, raw) in pairs {
                        if !held {
                            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*ev), raw);
                        }
                        events.push((ev, raw));
                    }
                }
                Err(e) => {
                    // Only a fence the title rewinds or repeats needs a new event here
                    // (`Fence::encode_signal`). Its epoch is pushed only once that event exists,
                    // and the waiters it retires first are carried and paid by a later signal,
                    // so a retry finds nothing half done: the submission reports an error and
                    // the title queues its lone Signal again (`Title::pump` keeps it for retry).
                    // A copy-back fence signal lost this way is passed by the next one.
                    first_error.get_or_insert_with(|| e.to_string());
                }
            }
        }
        let owed = if held {
            // Only in the refund, so a failed command buffer's recovery writes the fills first;
            // the refund's payment logs the signals, the recovery's line none.
            let owed = Owed::of(Vec::new(), &work.passes[first..], 0);
            owed.attach_refund(std::mem::take(&mut refused_fills), events);
            owed
        } else {
            Owed::of(events, &work.passes[first..], work.signals.len())
        };
        let owed = std::sync::Arc::new(owed);
        let Some(commit_gate) = RESIDENCY.changes() else {
            // `stop_gpu` closed `RESIDENCY` before signaling `STOP_VALUE` on every tracked event
            // in `wake_and_drain`, so recovering `owed` on the CPU without committing leaves no
            // GPU waiter stranded.
            owed.recover();
            owed.completed.store(true, std::sync::atomic::Ordering::SeqCst);
            if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                owed.pay_refund();
            }
            return Ok(());
        };
        {
            let mut flying = flights();
            flying.push_back(Flight { serial, queue: queue_id, since: std::time::Instant::now(), owed: owed.clone() });
            update_min_in_flight(&flying, true);
        }
        // Diagnostics (`BAREMETAL_TRACE_INDIRECT_GPU`): the group counts of indirect dispatches as
        // the GPU left them, read when the command buffer completes, by pipeline name.
        let indirect_dispatches: Vec<(String, usize)> = match indirect_trace() {
            Some(filter) => {
                let names = self.pipe_names.borrow();
                work.passes
                    .iter()
                    .filter_map(|p| match p {
                        Pass::Compute(d) => Some(*d),
                        _ => None,
                    })
                    .flat_map(|d| d.iter())
                    .filter_map(|d| {
                        let (_, at) = d.indirect?;
                        let key = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
                        let name = names.get(&key).cloned().unwrap_or_else(|| format!("{key:#x}"));
                        IndirectTally::wants(filter, &name).then_some((name, at as usize))
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        // A command buffer the GPU fails is logged (the first few), not silently dropped.
        let trace = self.trace_fails;
        let tinfo = trace.then(|| (serial, label.clone(), self.trace_enc.borrow().join(" | ")));
        self.trace_commit(serial, queue_id, &label);
        if let Some((s, l, enc)) = &tinfo {
            IN_FLIGHT.lock().unwrap().insert(*s, (std::time::Instant::now(), format!("{l} | {enc}")));
            GATED.lock().unwrap().insert(*s, std::mem::take(&mut *self.trace_args.borrow_mut()));
        }
        // The handler is installed before commit, but latency must start at commit, not before
        // allocating/copying the block. This shared timestamp exists only with tracing enabled.
        let committed = frame_time::enabled().then(|| {
            std::sync::Arc::new(std::sync::OnceLock::<frame_time::GpuSubmission>::new())
        });
        let completed_commit = committed.clone();
        let timed = self
            .pass_timing
            .as_ref()
            .and_then(|t| self.samples.borrow_mut().take().map(|s| (t.sink(&self.dev), s)));
        // A failed command buffer may not have raised its second queue's `go`: the CPU does.
        let side_go = side_moved
            .then(|| self.sides.borrow().get(&queue_id).map(|s| (s.go.clone(), s.raised.get())))
            .flatten();
        let failed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            // SAFETY: Metal passes the command buffer that completed.
            let done = unsafe { done.as_ref() };
            if let Some(submission) = completed_commit.as_ref().and_then(|t| t.get()) {
                frame_time::completed(
                    submission,
                    done.GPUStartTime(),
                    done.GPUEndTime(),
                    done.kernelStartTime(),
                    done.kernelEndTime(),
                );
            }
            if let Some((sink, samples)) = &timed {
                match done.error() {
                    None => sink.add(samples, done.GPUEndTime() - done.GPUStartTime()),
                    Some(_) => sink.unsampled(),
                }
            }
            trace_done(serial, done);
            let failed_cb = crate::encode_parallel::cb_failed(done);
            landed(serial, queue_id, failed_cb);
            if let Some((s, l, enc)) = &tinfo {
                let started = IN_FLIGHT.lock().unwrap().remove(s).map(|(t, _)| t);
                gated_args(*s, true);
                if !failed_cb
                    && let Some(t) = started
                    && t.elapsed().as_secs_f64() > 1.0
                    && TRACE_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 100
                {
                    tracing::warn!(
                        "metal: slow command buffer {l} took {:.3}s (gpu {:.3}s, kernel {:.3}s) | {enc}",
                        t.elapsed().as_secs_f64(),
                        done.GPUEndTime() - done.GPUStartTime(),
                        done.kernelEndTime() - done.kernelStartTime()
                    );
                }
            }
            if !indirect_dispatches.is_empty() {
                static BY: std::sync::Mutex<Option<IndirectTally>> = std::sync::Mutex::new(None);
                let mut by = BY.lock().unwrap_or_else(|e| e.into_inner());
                let by = by.get_or_insert_with(|| IndirectTally::new(indirect_trace().cloned().unwrap_or_default()));
                for (name, at) in &indirect_dispatches {
                    // SAFETY: title memory the submission resolved; the record's first word only.
                    let x = u64::from(unsafe { (*at as *const u32).read_volatile() });
                    if let Some(line) = by.note(name, x) {
                        eprintln!("{line}");
                    }
                }
            }
            if failed_cb {
                if let Some(e) = done.error()
                    && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < if trace { 200 } else { 20 }
                {
                    if trace {
                        trace_failure(done, &e);
                    } else {
                        eprintln!("metal: command buffer failed: {e:?} ({})", e.localizedDescription());
                    }
                }
                owed.recover();
                if let Some((go, value)) = &side_go {
                    raise_at_least(go, *value);
                }
            }
            // Fills the GPU could not take, then the events behind them, failed or not (#478).
            owed.completed.store(true, std::sync::atomic::Ordering::SeqCst);
            if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                owed.pay_refund();
            }
            notify_completion();
        });
        // SAFETY: the block is retained by Metal until it has run.
        unsafe { cb.addCompletedHandler(&*failed as *const _ as *mut _) };
        let commit = Timer::counted(Metric::Commit, Metric::Cbs);
        if let (Some(stamp), Some(started)) = (&committed, commit.started()) {
            let _ = stamp.set(frame_time::GpuSubmission::begin(started));
        }
        // The textures this submission reads may still be uploading on the helpers.
        upload_rounds::wait(upload_rounds::started());
        if fence_ordered && !had_refused_fills {
            queue.set_fence_started(order.is_some_and(|o| o.is_started()));
            queue.set_last_enc_render(order.is_some_and(|o| o.ends_render_only()));
        } else if cb_carry_enabled() && !leave_fence {
            queue.set_last_enc_render(order.is_some_and(|o| o.ends_render_only()));
        }
        crate::metal::residency_timed("cb_commit", None, || cb.commit());
        drop(commit_gate);
        drop(commit);
        self.committed.set(self.committed.get() + 1);
        self.retire_gate_rings(work_mark());
        match first_error {
            Some(e) => Err(SubmitFailure {
                committed: true,
                refused,
                error: e,
            }),
            None => Ok(()),
        }
    }
}

impl RenderPipeline {
    #[cfg(test)]
    pub(crate) fn test_msl(pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>) -> Self {
        Self {
            pso,
            depth: None,
            cull: Some(MTLCullMode::None),
            raster: Raster::default(),
            conservative: false,
            conservative_dilate: None,
            stencil: false,
            targetless: false,
            mesh: None,
            object_static: None,
            vs_static: None,
            ps_static: None,
            uses_hw_rt: false,
            tlas_root_offset: None,
        }
    }

    /// A mesh pipeline's thread-group size (else `None`: a vertex pipeline).
    pub fn mesh_threads(&self) -> Option<[usize; 3]> {
        self.mesh.as_ref().map(|m| [m.threads.width, m.threads.height, m.threads.depth])
    }

    /// The passes a mesh draw of this pipeline runs: more than one for a split mesh program
    /// (`MeshPipelineDesc::more`); 0 for a vertex pipeline.
    pub fn mesh_passes(&self) -> usize {
        self.mesh.as_ref().map_or(0, |m| 1 + m.more.len())
    }
}

/// The raster sample count of a pipeline made for no target, and of the pass without attachments
/// its draws run in. The title draws such passes with conservative rasterization (light volumes
/// into a grid of screen tiles, 32 pixels a tile: a tile a volume touches anywhere takes the
/// light), which Metal does not have. Four sample positions a pixel stand in for it: the pixel
/// shader runs once for a pixel any of them covers.
// shortcut: a primitive that crosses a pixel between all four sample positions is missed, where
// conservative rasterization shades it; expand the primitives in a geometry step if a title's
// lights are seen to drop out at the edges of their volumes.
fn targetless_samples(dev: &ProtocolObject<dyn MTLDevice>) -> usize {
    if dev.supportsTextureSampleCount(4) { 4 } else { 1 }
}

/// Returns `true` when the DXBC pixel shader writes `SV_Coverage` (`D3D_NAME` = 66 in `OSG1`).
/// D3D12 §17.18 disables Alpha-to-Coverage whenever a pixel shader outputs `oMask`/`SV_Coverage`;
/// Metal instead ANDs `alphaCoverageMask` with `[[sample_mask]]`, so we must disable A2C in the
/// Metal pipeline descriptor when `OSG1` declares `SV_Coverage`.
fn ps_outputs_sv_coverage(ps_dxil: Option<&[u8]>) -> bool {
    const D3D_NAME_COVERAGE: u32 = 66;
    let Some(dxil) = ps_dxil else {
        return false;
    };
    let Some(osg1) = crate::msc::dxbc_part(dxil, b"OSG1") else {
        return false;
    };
    let (Some(count_bytes), Some(off_bytes)) = (osg1.get(..4), osg1.get(4..8)) else {
        return false;
    };
    let count = u32::from_le_bytes(count_bytes.try_into().unwrap()) as usize;
    let off = u32::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
    let Some(rows_end) = count.checked_mul(32).and_then(|n| off.checked_add(n)) else {
        return false;
    };
    if count > 256 || rows_end > osg1.len() {
        return false;
    }
    for i in 0..count {
        let row = &osg1[off + i * 32..off + (i + 1) * 32];
        let sv = u32::from_le_bytes(row[12..16].try_into().unwrap());
        if sv == D3D_NAME_COVERAGE {
            return true;
        }
    }
    false
}

/// D3D12-faithful `alphaToCoverageEnabled` for a Metal render/mesh pipeline descriptor:
/// disabled when there is no pixel shader, no color attachment 0, or the pixel shader writes
/// `SV_Coverage` (D3D12 §17.18).
pub(crate) fn effective_alpha_to_coverage(d: &RenderPipelineDesc<'_>) -> bool {
    d.raster.alpha_to_coverage
        && d.ps.is_some()
        && !d.color.is_empty()
        && !ps_outputs_sv_coverage(d.ps)
}
/// Formats, write masks and blending of the colour targets.
fn color_attachments(arr: &MTLRenderPipelineColorAttachmentDescriptorArray, d: &RenderPipelineDesc<'_>) {
    for (i, f) in d.color.iter().enumerate() {
        // SAFETY: colour attachment index below 8.
        let a = unsafe { arr.objectAtIndexedSubscript(i) };
        a.setPixelFormat(pixel_format(*f));
        let state = d.color_state.get(i).copied().unwrap_or_default();
        let mut mask = MTLColorWriteMask::empty();
        for (bit, channel) in [
            MTLColorWriteMask::Red,
            MTLColorWriteMask::Green,
            MTLColorWriteMask::Blue,
            MTLColorWriteMask::Alpha,
        ]
        .into_iter()
        .enumerate()
        {
            if state.write_mask >> bit & 1 != 0 {
                mask |= channel;
            }
        }
        a.setWriteMask(mask);
        if let Some(b) = state.blend.filter(|_| !f.is_integer()) {
            a.setBlendingEnabled(true);
            a.setSourceRGBBlendFactor(blend_factor(b.src));
            a.setDestinationRGBBlendFactor(blend_factor(b.dst));
            a.setRgbBlendOperation(blend_op(b.op));
            a.setSourceAlphaBlendFactor(blend_factor(b.src_alpha));
            a.setDestinationAlphaBlendFactor(blend_factor(b.dst_alpha));
            a.setAlphaBlendOperation(blend_op(b.op_alpha));
        }
    }
}

impl Metal {
    /// Debugging: level 0 of a depth texture's depth plane as the GPU has it now (32-bit floats,
    /// or 16-bit normalised values), read through a command buffer of its own that this waits
    /// for. The bytes a texel takes, or `None` if it was not read. A depth texture gives no bytes
    /// to `read_texture`.
    pub fn debug_read_depth(&self, t: &Texture, out: &mut [u8]) -> Option<usize> {
        let (texel, options) = match t.tex.pixelFormat() {
            MTLPixelFormat::Depth32Float_Stencil8 => (4, MTLBlitOption::DepthFromDepthStencil),
            MTLPixelFormat::Depth32Float => (4, MTLBlitOption::None),
            MTLPixelFormat::Depth16Unorm => (2, MTLBlitOption::None),
            _ => return None,
        };
        let (w, h) = (t.tex.width(), t.tex.height());
        let len = w * h * texel;
        if len == 0 || out.len() < len {
            return None;
        }
        let buf = self.dev.newBufferWithLength_options(len.next_multiple_of(4096), MTLResourceOptions::StorageModeShared)?;
        let queue = self.dev.newCommandQueue()?;
        crate::metal::queue_made();
        let cb = queue.commandBuffer()?;
        let e = cb.blitCommandEncoder()?;
        // SAFETY: the region is level 0 of the texture, and its rows fit the buffer.
        unsafe {
            e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                &t.tex,
                0,
                0,
                origin([0, 0, 0]),
                size([w, h, 1]),
                &buf,
                0,
                w * texel,
                len,
                options,
            )
        };
        e.endEncoding();
        let commit_gate = RESIDENCY.changes()?;
        cb.commit();
        drop(commit_gate);
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return None;
        }
        // SAFETY: the buffer holds `len` bytes the GPU has finished writing.
        out[..len].copy_from_slice(unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), len) });
        Some(texel)
    }
}

/// An autorelease pool for one [`GraphicsBackend::submit_passes`], drained when dropped. The
/// title's threads submit and have no pool of their own (only the pipeline-compile threads and the
/// window loop do), so the command buffers and encoders Metal hands back autoreleased stayed alive
/// until the thread exited: two objects or more per submission. A guard rather than
/// `autoreleasepool(|_| ..)` so the body keeps its early returns; nothing autoreleased escapes it
/// (the body holds what it keeps as `Retained`, and returns only Rust data). Not `Send`: a pool
/// is popped on the thread that pushed it.
pub(crate) struct SubmitPool(*mut std::ffi::c_void);

impl SubmitPool {
    pub(crate) fn push() -> SubmitPool {
        // SAFETY: popped once, by `drop`, on this thread (the guard is not `Send`), and pools
        // pushed inside it are popped first (they are scoped the same way).
        SubmitPool(unsafe { objc2::ffi::objc_autoreleasePoolPush() })
    }
}

impl Drop for SubmitPool {
    fn drop(&mut self) {
        // SAFETY: the token `push` returned, popped once.
        unsafe { objc2::ffi::objc_autoreleasePoolPop(self.0) }
    }
}

/// An encoder of a [`GraphicsBackend::submit_passes`] pass or of a present, ended when it is
/// dropped. Metal aborts the process when it releases an encoder that was never ended: at the
/// command buffer's next encoder, or when [`SubmitPool`] drains. A panic while an encoder was open
/// unwound to that abort, and the panic's own message was lost (#373); a present whose pipeline
/// failed returned to it (#477). With the guard, an early return or a panic ends the encoder on
/// the way out. End one with [`Encoding::end`], never `endEncoding()` through `Deref`: `drop` would
/// end it a second time.
pub(crate) struct Encoding<E: Message + MTLCommandEncoder>(Retained<E>);

impl<E: Message + MTLCommandEncoder> Encoding<E> {
    /// Guards a newly made encoder.
    pub(crate) fn new(e: Retained<E>) -> Self {
        Self(e)
    }

    /// Ends the encoder (in `drop`), before the command buffer's next encoder is made.
    pub(crate) fn end(self) {}
}

impl<E: Message + MTLCommandEncoder> std::ops::Deref for Encoding<E> {
    type Target = E;

    fn deref(&self) -> &E {
        &self.0
    }
}

impl<E: Message + MTLCommandEncoder> Drop for Encoding<E> {
    fn drop(&mut self) {
        self.0.endEncoding();
    }
}

impl Metal {
    /// Commits piece `piece` (from 1) of a submission, not its last ([`GraphicsBackend::submit_passes`]),
    /// with what it owes: its value writes and the piece event raised to `piece`, which the next
    /// piece waits for. One the GPU fails is logged as the last piece's failure is and pays that on
    /// the CPU, so the next piece runs. It is in flight as any command buffer is: one Metal never
    /// reports on is paid by [`recover_lost`].
    fn commit_piece(
        &self,
        queue: &Queue,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        owed: Owed,
        piece: u64,
        tinfo: Option<(String, Vec<(String, usize, usize)>)>,
    ) -> std::sync::Arc<Owed> {
        let owed = std::sync::Arc::new(owed);
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        // Tests: a piece the GPU drops, as one it fails (its passes and its event signal not run).
        #[cfg(test)]
        let dropped = DROP_PIECE.with(|d| d.get()) == Some(piece);
        #[cfg(not(test))]
        let dropped = {
            let _ = piece;
            false
        };
        let empty;
        let cb = if dropped {
            empty = self.new_command_buffer(queue).expect("a command buffer");
            &*empty
        } else {
            cb
        };
        let Some(commit_gate) = RESIDENCY.changes() else {
            // `stop_gpu` closed `RESIDENCY` before signaling `STOP_VALUE` on every tracked event
            // in `wake_and_drain`, so recovering `owed` on the CPU without committing leaves no
            // GPU waiter stranded.
            owed.recover();
            owed.completed.store(true, std::sync::atomic::Ordering::SeqCst);
            if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                owed.pay_refund();
            }
            return owed;
        };
        {
            let mut flying = flights();
            flying.push_back(Flight { serial, queue: queue_id, since: std::time::Instant::now(), owed: owed.clone() });
            update_min_in_flight(&flying, true);
        }
        self.trace_commit(serial, queue_id, &format!("piece {piece}"));
        let trace = self.trace_fails;
        let tinfo = tinfo.map(|(d, args)| {
            IN_FLIGHT.lock().unwrap().insert(serial, (std::time::Instant::now(), d.clone()));
            GATED.lock().unwrap().insert(serial, args);
            d
        });
        let committed = frame_time::enabled().then(|| {
            std::sync::Arc::new(std::sync::OnceLock::<frame_time::GpuSubmission>::new())
        });
        let completed_commit = committed.clone();
        let failed = {
            let owed = std::sync::Arc::clone(&owed);
            block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            // SAFETY: Metal passes the command buffer that completed.
            let done = unsafe { done.as_ref() };
            if let Some(submission) = completed_commit.as_ref().and_then(|t| t.get()) {
                frame_time::completed(
                    submission,
                    done.GPUStartTime(),
                    done.GPUEndTime(),
                    done.kernelStartTime(),
                    done.kernelEndTime(),
                );
            }
            trace_done(serial, done);
            let error = done.error();
            let failed_cb = dropped || crate::encode_parallel::cb_failed(done);
            landed(serial, queue_id, failed_cb);
            // A piece is traced as a whole command buffer is: slow ones, and what a failed one held
            // (a time-out carries no encoder states, so the label alone does not name the pass).
            if let Some(d) = &tinfo {
                let started = IN_FLIGHT.lock().unwrap().remove(&serial).map(|(t, _)| t);
                let secs = started.map_or(0.0, |t| t.elapsed().as_secs_f64());
                let args = gated_args(serial, true);
                if (error.is_some() || secs > 1.0)
                    && TRACE_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 100
                {
                    tracing::warn!(
                        "metal: {} piece {d} took {secs:.3}s (gpu {:.3}s, kernel {:.3}s){args}",
                        if error.is_some() { "failed" } else { "slow" },
                        done.GPUEndTime() - done.GPUStartTime(),
                        done.kernelEndTime() - done.kernelStartTime()
                    );
                }
            }
            if let Some(e) = &error
                && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < if trace { 200 } else { 20 }
            {
                if trace {
                    trace_failure(done, e);
                } else {
                    eprintln!("metal: command buffer failed: {e:?} ({})", e.localizedDescription());
                }
            }
            if failed_cb {
                owed.recover();
            }
            // The fills of passes a piece boundary stopped from encoding: paid once this
            // command buffer's passes have run (completion), failed or not (#80). The flag goes
            // up first, so an attach that races the completion sees it and pays at once.
            owed.completed.store(true, std::sync::atomic::Ordering::SeqCst);
            if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                owed.pay_refund();
            }
            notify_completion();
            })
        };
        // SAFETY: the block is retained by Metal until it has run.
        unsafe { cb.addCompletedHandler(&*failed as *const _ as *mut _) };
        let commit = Timer::counted(Metric::Commit, Metric::Cbs);
        if let (Some(stamp), Some(started)) = (&committed, commit.started()) {
            let _ = stamp.set(frame_time::GpuSubmission::begin(started));
        }
        // The textures this submission reads may still be uploading on the helpers.
        upload_rounds::wait(upload_rounds::started());
        crate::metal::residency_timed("cb_commit", None, || cb.commit());
        drop(commit_gate);
        drop(commit);
        self.committed.set(self.committed.get() + 1);
        self.retire_gate_rings(work_mark());
        owed
    }

    /// The pipeline of a compiled state `compiled`: what the passes set beside it.
    fn finish_render(&self, d: &RenderPipelineDesc<'_>, compiled: CompiledRender) -> Result<RenderPipeline, String> {
        let CompiledRender { pso, mesh, conservative_dilate } = compiled;
        let has_stencil = d.depth == Some(Format::D32FloatS8);
        let depth = if d.depth_test.is_some() || (d.stencil.is_some() && has_stencil) {
            let dd = MTLDepthStencilDescriptor::new();
            let (write, cmp) = d.depth_test.unwrap_or((false, Compare::Always));
            dd.setDepthCompareFunction(compare(cmp));
            dd.setDepthWriteEnabled(write);
            if let Some(s) = d.stencil.filter(|_| has_stencil) {
                dd.setFrontFaceStencil(Some(&stencil_face(&s.front, &s)));
                dd.setBackFaceStencil(Some(&stencil_face(&s.back, &s)));
            }
            Some(new_depth_state(&self.dev, &dd).ok_or("Metal made no depth-stencil state for the pipeline")?)
        } else {
            None
        };
        let cull = match d.cull {
            Cull::None => Some(MTLCullMode::None),
            Cull::Front => Some(MTLCullMode::Front),
            Cull::Back => Some(MTLCullMode::Back),
            // Metal has no mode for both: such a pipeline's draws are not encoded.
            Cull::All => None,
        };
        let vs_layout = d.mesh.as_ref().map_or(d.vs_layout, |m| m.layout);
        let uses_hw_rt = [vs_layout, d.ps_layout]
            .into_iter()
            .flatten()
            .any(|l| l.uses_hw_rt);
        let tlas_root_offset = [vs_layout, d.ps_layout]
            .into_iter()
            .flatten()
            .find_map(|l| l.tlas_root_offset);
        Ok(RenderPipeline {
            pso,
            depth,
            cull,
            raster: d.raster,
            conservative: d.raster.conservative,
            conservative_dilate,
            stencil: has_stencil,
            // (A mesh pipeline is not given the pass's sample count: it stays a pipeline with targets.)
            targetless: d.mesh.is_none() && d.color.is_empty() && d.depth.is_none(),
            mesh,
            vs_static: self.static_samplers(vs_layout)?,
            object_static: match d.mesh.as_ref().filter(|m| m.amplification.is_some()) {
                Some(m) => self.static_samplers(m.amplification_layout)?,
                None => None,
            },
            ps_static: if d.ps.is_some() {
                self.static_samplers(d.ps_layout)?
            } else {
                None
            },
            uses_hw_rt,
            tlas_root_offset,
        })
    }
}

pub(crate) type RenderState = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// Compiled output of [`crate::metal::Compiler::render`] (sent back from compile threads).
pub(crate) struct CompiledRender {
    pub(crate) pso: RenderState,
    pub(crate) mesh: Option<MeshDispatch>,
    pub(crate) conservative_dilate: Option<crate::conservative_dilate::ConservativeDilate>,
}

/// The mesh and object stages retained until their compile thread finishes.
struct OwnedMesh {
    mesh: Vec<u8>,
    more: Vec<Vec<u8>>,
    layout: Option<baremetal_backend::backend::RootLayout>,
    amplification: Option<Vec<u8>>,
    amplification_layout: Option<baremetal_backend::backend::RootLayout>,
}

impl OwnedMesh {
    fn of(d: &MeshPipelineDesc<'_>) -> Self {
        Self {
            mesh: d.mesh.to_vec(),
            more: d.more.to_vec(),
            layout: d.layout.cloned(),
            amplification: d.amplification.map(<[u8]>::to_vec),
            amplification_layout: d.amplification_layout.cloned(),
        }
    }

    fn desc(&self) -> MeshPipelineDesc<'_> {
        MeshPipelineDesc {
            mesh: &self.mesh,
            layout: self.layout.as_ref(),
            amplification: self.amplification.as_deref(),
            amplification_layout: self.amplification_layout.as_ref(),
            more: &self.more,
        }
    }
}

/// A `RenderPipelineDesc` that owns what it names, for the compile thread.
struct OwnedDesc {
    mesh: Option<OwnedMesh>,
    vs: Vec<u8>,
    ps: Option<Vec<u8>>,
    vs_layout: Option<baremetal_backend::backend::RootLayout>,
    ps_layout: Option<baremetal_backend::backend::RootLayout>,
    attributes: Vec<VertexAttr>,
    streams: Vec<VertexStream>,
    color: Vec<Format>,
    color_state: Vec<ColorState>,
    depth: Option<Format>,
    depth_test: Option<(bool, Compare)>,
    cull: Cull,
    dual_source: bool,
    stencil: Option<StencilState>,
    raster: Raster,
}

impl OwnedDesc {
    fn of(d: &RenderPipelineDesc<'_>) -> OwnedDesc {
        OwnedDesc {
            mesh: d.mesh.as_ref().map(OwnedMesh::of),
            vs: d.vs.to_vec(),
            ps: d.ps.map(<[u8]>::to_vec),
            vs_layout: d.vs_layout.cloned(),
            ps_layout: d.ps_layout.cloned(),
            attributes: d.attributes.to_vec(),
            streams: d.streams.to_vec(),
            color: d.color.to_vec(),
            color_state: d.color_state.to_vec(),
            depth: d.depth,
            depth_test: d.depth_test,
            cull: d.cull,
            dual_source: d.dual_source,
            stencil: d.stencil,
            raster: d.raster,
        }
    }

    fn desc(&self) -> RenderPipelineDesc<'_> {
        RenderPipelineDesc {
            mesh: self.mesh.as_ref().map(OwnedMesh::desc),
            vs: &self.vs,
            ps: self.ps.as_deref(),
            vs_layout: self.vs_layout.as_ref(),
            ps_layout: self.ps_layout.as_ref(),
            attributes: &self.attributes,
            streams: &self.streams,
            color: &self.color,
            color_state: &self.color_state,
            depth: self.depth,
            depth_test: self.depth_test,
            cull: self.cull,
            dual_source: self.dual_source,
            stencil: self.stencil,
            raster: self.raster,
        }
    }
}

enum RenderStages<'a, V> {
    Vertex(V),
    Mesh(MeshPipelineDesc<'a>),
}

fn select_render_stages<'a, V>(
    d: &RenderPipelineDesc<'a>,
    target: Option<&str>,
    crashed: impl Fn(&[u8]) -> bool,
    vertex_stage: impl FnOnce() -> Result<(i32, V), String>,
) -> Result<RenderStages<'a, V>, String> {
    let refusal = "Metal's compiler crashed on it on an earlier run";
    if d.mesh.is_none() && crashed(crash_key(d, target).as_bytes()) {
        return Err(refusal.into());
    }
    // A mesh producer can also arrive in the vertex slot when its source program exports
    // primitives. The converter reports the actual stage.
    let mesh = if let Some(mesh) = &d.mesh {
        MeshPipelineDesc { ..*mesh }
    } else {
        let (stage, vertex) = vertex_stage()?;
        if stage != crate::msc::STAGE_MESH {
            return Ok(RenderStages::Vertex(vertex));
        }
        MeshPipelineDesc {
            mesh: d.vs,
            layout: d.vs_layout,
            amplification: None,
            amplification_layout: None,
            more: &[],
        }
    };
    // Every pass records crashes separately. Check them all before preparing the first one.
    if std::iter::once(mesh.mesh)
        .chain(mesh.more.iter().map(Vec::as_slice))
        .any(|pass| crashed(mesh_crash_key(d, &MeshPipelineDesc { mesh: pass, ..mesh }, target).as_bytes()))
    {
        return Err(refusal.into());
    }
    Ok(RenderStages::Mesh(mesh))
}

/// The part of a render pipeline Metal compiles: all of it may run on another thread.
impl crate::metal::Compiler {
    /// The converted function of a stage and the converter's stage number (`IRShaderStage`).
    fn stage_function(
        &self,
        dxil: &[u8],
        layout: Option<&baremetal_backend::backend::RootLayout>,
        dual_source: bool,
    ) -> Result<(i32, Retained<ProtocolObject<dyn MTLFunction>>), String> {
        let (stage, lib) = self.msc.convert_with(dxil, None, layout, dual_source).map_err(|e| e.to_string())?;
        let l = crate::metal::load_library(&self.dev, &lib)?;
        let name = l
            .functionNames()
            .iter()
            .next()
            .ok_or("converted library is empty")?;
        Ok((stage, l.newFunctionWithName(&name).ok_or("no function")?))
    }

    fn mesh_function(&self, dxil: &[u8], layout: Option<&baremetal_backend::backend::RootLayout>, amplification: bool)
        -> Result<(Retained<ProtocolObject<dyn MTLFunction>>, crate::msc::MeshInfo), String>
    {
        let (lib, reflected) = self.msc.convert_mesh_with(dxil, layout, amplification).map_err(|e| e.to_string())?;
        let library = crate::metal::load_library(&self.dev, &lib)?;
        let name = objc2_foundation::NSString::from_str(&reflected.entry);
        let f = library.newFunctionWithName(&name).ok_or("reflected mesh entry point is missing")?;
        Ok((f, reflected.info))
    }

    /// Both described and guessed mesh stages use the reflected mesh path on this thread.
    pub(crate) fn render(&self, d: &RenderPipelineDesc<'_>) -> Result<CompiledRender, String> {
        self.render_with_dilate(d, conservative_dilate_enabled())
    }

    pub(crate) fn render_with_dilate(
        &self,
        d: &RenderPipelineDesc<'_>,
        want_dilate: bool,
    ) -> Result<CompiledRender, String> {
        let stages = select_render_stages(d, self.msc.target_key(), crate::disk::crashed, || self.stage_function(d.vs, d.vs_layout, false))?;
        let (pso, mesh, conservative_dilate) = match stages {
            RenderStages::Mesh(ms) => {
                let (pso, mut dispatch) = self.mesh_pipeline(d, &ms)?;
                // The further passes of a split mesh program: the same pipeline of another
                // mesh function. Any of them failing fails the pipeline: a share of the
                // primitives alone must never be drawn.
                for pass in ms.more {
                    let pass = MeshPipelineDesc { mesh: pass, more: &[], ..ms };
                    let (state, other) = self.mesh_pipeline(d, &pass)?;
                    if (other.threads, other.object_threads) != (dispatch.threads, dispatch.object_threads) {
                        return Err("the passes of a split mesh program differ in their thread groups".into());
                    }
                    dispatch.more.push(state);
                }
                (pso, Some(dispatch), None)
            }
            RenderStages::Vertex(vf) => {
                let ff = d.ps.map(|ps| self.stage_function(ps, d.ps_layout, d.needs_dual_source()).map(|f| f.1)).transpose()?;
                let pso = self.vertex_pipeline(d, &vf, ff.as_deref())?;
                let targetless = d.color.is_empty() && d.depth.is_none();
                let want = want_dilate
                    && (d.raster.conservative || (targetless && conservative_targetless()));
                let dilate = if want {
                    crate::conservative_dilate::try_compile_conservative_dilate(
                        &self.dev,
                        &self.msc,
                        d,
                        ff.as_deref(),
                        targetless_samples(&self.dev),
                        |pd| {
                            color_attachments(&pd.colorAttachments(), d);
                            if let Some(f) = d.depth {
                                pd.setDepthAttachmentPixelFormat(pixel_format(f));
                                if f == Format::D32FloatS8 {
                                    pd.setStencilAttachmentPixelFormat(pixel_format(f));
                                }
                            }
                        },
                    )
                } else {
                    None
                };
                (pso, None, dilate)
            }
        };
        Ok(CompiledRender { pso, mesh, conservative_dilate })
    }

    /// The render pipeline state of a vertex and fragment function, with the stage-in layout.
    fn vertex_pipeline(
        &self,
        d: &RenderPipelineDesc<'_>,
        vf: &ProtocolObject<dyn MTLFunction>,
        ff: Option<&ProtocolObject<dyn MTLFunction>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(vf));
        pd.setFragmentFunction(ff);
        // The converter's stage-in function takes its inputs at attribute indices from
        // `kIRStageInAttributeStartIndex`, in input-signature order; buffers from `kIRVertexBufferBindPoint`.
        let vd = MTLVertexDescriptor::new();
        // SAFETY: indices are below the attribute and buffer limits for sane layouts; plain sizes.
        unsafe {
            for (i, a) in d.attributes.iter().enumerate() {
                let at = vd
                    .attributes()
                    .objectAtIndexedSubscript(STAGE_IN_ATTRIBUTES + i);
                at.setFormat(vertex_format(a.format));
                at.setOffset(a.offset);
                at.setBufferIndex(VERTEX_BUFFERS + a.slot);
            }
            for s in d.streams {
                let l = vd
                    .layouts()
                    .objectAtIndexedSubscript(VERTEX_BUFFERS + s.slot);
                l.setStride(s.stride);
                l.setStepFunction(if s.constant {
                    l.setStepRate(0);
                    MTLVertexStepFunction::Constant
                } else if s.per_instance {
                    MTLVertexStepFunction::PerInstance
                } else {
                    MTLVertexStepFunction::PerVertex
                });
            }
        }
        pd.setVertexDescriptor(Some(&vd));
        color_attachments(&pd.colorAttachments(), d);
        if let Some(f) = d.depth {
            pd.setDepthAttachmentPixelFormat(pixel_format(f));
            if d.depth == Some(Format::D32FloatS8) {
                pd.setStencilAttachmentPixelFormat(pixel_format(f));
            }
        }
        if d.color.is_empty() && d.depth.is_none() {
            pd.setRasterSampleCount(targetless_samples(&self.dev));
        }
        pd.setAlphaToCoverageEnabled(effective_alpha_to_coverage(d));
        let crash_key = crash_key(d, self.msc.target_key());
        let pso = match &self.archive {
            Some(a) => a.render(&self.dev, &pd, &crash_key),
            None => crate::archive::compile_render(&self.dev, &pd, &crash_key, None),
        }?;
        crate::memory_trace::record(crate::memory_trace::Activity::Render);
        Ok(pso)
    }
}


/// What a submission owes the title once it completes: the order event, the title's fence signals
/// and its value writes (fills). A command buffer the GPU fails does none of them, so the queue and
/// every fence and barrier word waiting on it would hang; `recover` pays them from the CPU.
///
/// The fills retain their buffer wrappers so the pool keeps the title memory mapped.
pub(crate) struct Owed {
    recovery: std::sync::Once,
    events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    /// Buffer, offset, length, byte.
    #[allow(clippy::type_complexity)]
    fills: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, usize, u8)>,
    signals: usize,
    /// What is paid once the GPU has run this command buffer's passes, failed or not (#80, #10):
    /// the fills of later passes a piece boundary stopped from ever being encoded, then the
    /// events the submission's last piece would have raised (its fence signals and queue order
    /// event); or refused passes' fills Metal would not re-encode, then the events held behind
    /// them (#478). On the console they ran after this command buffer's passes; paying them in the
    /// completion handler keeps that order, where paying at submit time would let a waiter go on
    /// first. Attached after the commit (the failure is known when the next piece fails to
    /// start), hence the mutex; an attach after the completion pays what is there at once, which
    /// is that order kept.
    /// Serializes concurrent `pay_refund` callers so later attachments never signal events before
    /// an earlier attachment's fills finish landing. Taken before `refund`.
    paying: std::sync::Mutex<()>,
    refund: std::sync::Mutex<Refund>,
    has_refund: std::sync::atomic::AtomicBool,
    /// Set by the completion handler before it pays a refund: an attach past it pays at once.
    completed: std::sync::atomic::AtomicBool,
}

/// Takes `slot` and runs `pay` under `paying` so concurrent payers execute in attachment order,
/// returning the taken value after releasing `paying` so held resources drop outside the lock.
fn pay_slot_ordered<T: Default>(
    paying: &std::sync::Mutex<()>,
    slot: &std::sync::Mutex<T>,
    is_empty: impl Fn(&T) -> bool,
    pay: impl FnOnce(&T),
) -> Option<T> {
    if is_empty(&slot.lock().unwrap_or_else(|e| e.into_inner())) {
        return None;
    }
    let taken = {
        let _paying = paying.lock().unwrap_or_else(|e| e.into_inner());
        let taken = std::mem::take(&mut *slot.lock().unwrap_or_else(|e| e.into_inner()));
        if is_empty(&taken) {
            return None;
        }
        pay(&taken);
        taken
    };
    Some(taken)
}

/// Fills (buffer, offset, length, byte) and then events (raised, never lowered) an [`Owed`] pays
/// from its completion handler.
#[derive(Default)]
struct Refund {
    #[allow(clippy::type_complexity)]
    fills: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, usize, u8)>,
    events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
}

impl Owed {
    #[cfg(test)]
    pub(crate) fn new(queue: &Queue, work: &PassSubmission<'_, Metal>, set_on_queue: bool) -> Owed {
        let mut events = Vec::with_capacity(work.signals.len() + 1);
        if set_on_queue {
            events.push((queue.2.clone(), queue.3.get()));
        }
        events.extend(work.signals.iter().map(|(f, v)| (f.0.clone(), *v)));
        Owed::of(events, work.passes, work.signals.len())
    }

    /// What `passes` owe if they fail: their value writes, then `events` raised (`signals` of them
    /// the submission's fence signals, for the log).
    #[allow(clippy::type_complexity)]
    pub(crate) fn of(
        events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
        passes: &[Pass<'_, Metal>],
        signals: usize,
    ) -> Owed {
        let mut fills = Vec::new();
        for pass in passes {
            if let Pass::Blit(ops) = pass {
                for op in ops {
                    // shortcut: copies are not replayed (one may have partly run and its source
                    // may have changed since), when a title needs a failed copy's data upgrade
                    // to a replay that checks the source is unchanged.
                    if let BlitOp::Fill { dst, len, value } = op {
                        fills.push((dst.0.buf.clone(), dst.1 as usize - dst.0.base as usize, *len, *value));
                    }
                }
            }
        }
        Owed {
            recovery: std::sync::Once::new(),
            events,
            fills,
            signals,
            paying: std::sync::Mutex::new(()),
            refund: std::sync::Mutex::default(),
            has_refund: std::sync::atomic::AtomicBool::new(false),
            completed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn from_fills(
        events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
        fills: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, usize, u8)>,
        signals: usize,
    ) -> Owed {
        Owed {
            recovery: std::sync::Once::new(),
            events,
            fills,
            signals,
            paying: std::sync::Mutex::new(()),
            refund: std::sync::Mutex::default(),
            has_refund: std::sync::atomic::AtomicBool::new(false),
            completed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// What later passes owe if a piece boundary stopped them from ever being encoded: their
    /// fills, then `events` (the fence signals and order event the submission's last piece would
    /// have raised), paid once the GPU has run this command buffer ([`Self::pay_refund`]). A
    /// completion that already ran pays at once — its passes have run, so that is the order kept.
    #[allow(clippy::type_complexity)]
    pub(crate) fn attach_refund(
        &self,
        refund: Vec<BlitOp<'_, Metal>>,
        events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    ) {
        let fills = refund
            .iter()
            .filter_map(|op| match op {
                BlitOp::Fill { dst, len, value } => {
                    Some((dst.0.buf.clone(), dst.1 as usize - dst.0.base as usize, *len, *value))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if fills.is_empty() && events.is_empty() {
            return;
        }
        {
            // One lock for both: a payer takes the fills and the events together, so an event is
            // never raised before the fills attached with it are written.
            let mut r = self.refund.lock().unwrap_or_else(|e| e.into_inner());
            r.fills.extend(fills);
            r.events.extend(events);
        }
        self.has_refund.store(true, std::sync::atomic::Ordering::SeqCst);
        // The completion handler already ran (the command buffer was done before this call): its
        // passes have run, so paying at once is the console's order. Else the handler pays.
        if self.completed.load(std::sync::atomic::Ordering::SeqCst) {
            self.pay_refund();
        }
    }

    /// Writes each refunded fill, in order, then raises each refunded event (never lowers it).
    /// Called from the completion handler, so a waiter sees the writes and the signals only after
    /// this command buffer's passes have run — the order the console kept. Payment runs under
    /// `paying` so a racing attach cannot signal a later event while an earlier fill is landing,
    /// and retained buffers/events drop after releasing `paying`.
    fn pay_refund(&self) {
        let Some(refund) = pay_slot_ordered(
            &self.paying,
            &self.refund,
            |r| r.fills.is_empty() && r.events.is_empty(),
            |refund| {
                for (buf, off, len, value) in refund.fills.iter() {
                    // SAFETY: the range lies inside the wrapped title memory (the caller resolved it).
                    unsafe { std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>().add(*off), *value, *len) };
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                crate::encode_parallel::signal_events_cpu(&refund.events);
            },
        ) else {
            return;
        };
        let (fills_len, events_len) = (refund.fills.len(), refund.events.len());
        drop(refund);
        static WARNED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
            tracing::warn!(
                "metal: paid {fills_len} value writes and {events_len} signals the GPU could not take (a piece boundary or a refused re-encode), after its earlier passes",
            );
        }
    }

    /// Writes each fill, in order, then raises each event (never lowers it): a waiter that sees
    /// its fence reached reads the values the submission wrote before it. Then pays the refund
    /// (what later pieces that never started owe, [`Self::attach_refund`]) and counts the command
    /// buffer as done, so a later attach pays at once: a command buffer the GPU never reports on
    /// ([`recover_lost`]) or left at a stop has no completion handler to pay it (#10).
    pub(crate) fn recover(&self) {
        self.recovery.call_once(|| {
            static WARNED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            for (buf, off, len, value) in &self.fills {
                // SAFETY: the range lies inside the wrapped title memory (the caller resolved it).
                unsafe { std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>().add(*off), *value, *len) };
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            crate::encode_parallel::signal_events_cpu(&self.events);
            if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                tracing::warn!(
                    "metal: a command buffer failed, was lost or was left at a stop; paid {} fence signals and {} value writes on the CPU",
                    self.signals,
                    self.fills.len()
                );
            }
        });
        self.completed.store(true, std::sync::atomic::Ordering::SeqCst);
        if self.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            self.pay_refund();
        }
    }
}

// SAFETY: Metal allows the retained shared events and buffers to be used from either thread.
unsafe impl Send for Owed {}
// SAFETY: the fills and events are immutable lists. The Once lets only one recovery write the
// buffers and signal the events, even if the timeout and completion threads both call recover.
unsafe impl Sync for Owed {}

/// A command buffer committed and not yet reported on by Metal: its queue, when, what it owes.
struct Flight {
    serial: u64,
    queue: usize,
    since: std::time::Instant,
    owed: std::sync::Arc<Owed>,
}

/// Tests only. The list below is the process's, and a recovery with no age pays every command
/// buffer in it, other tests' too: their fences are signalled before their work has run. So the
/// test that recovers takes this for writing, and the tests that depend on when their own command
/// buffers complete take it for reading.
#[cfg(test)]
pub(crate) static FLIGHTS_IN_TESTS: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Held while lost/drained flights are paid on the CPU so concurrent callers pay in serial order.
/// Taken before [`FLIGHTS`]; nothing paid under it acquires [`FLIGHTS`].
static RECOVER_PAYING: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Lowest serial currently being paid under [`RECOVER_PAYING`] (`u64::MAX` when idle), so
/// [`work_done`] treats flights mid-recovery as still owed.
static RECOVER_PAYING_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Committed command buffers Metal has not reported on, oldest first, and per queue the newest
/// serial Metal failed and when.
static FLIGHTS: std::sync::Mutex<std::collections::VecDeque<Flight>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static FAILURES: std::sync::Mutex<Vec<(usize, u64, std::time::Instant)>> = std::sync::Mutex::new(Vec::new());
static MIN_IN_FLIGHT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GLOBAL_FLIGHTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUBMITTING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TRACE_MAPS_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct SubmittingGuard;
impl SubmittingGuard {
    fn enter() -> Self {
        SUBMITTING.fetch_add(1, std::sync::atomic::Ordering::Acquire);
        Self
    }
}
impl Drop for SubmittingGuard {
    fn drop(&mut self) {
        SUBMITTING.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

fn update_min_in_flight(flying: &std::collections::VecDeque<Flight>, include_current: bool) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    GLOBAL_FLIGHTS.store(flying.len() as u64, Release);
    frame_pace::GLOBAL_FRAME_PACER.note_in_flight(flying.len() as u64);
    let in_submit = SUBMITTING.load(Acquire);
    if in_submit <= usize::from(include_current) {
        let min_s = flying.front().map_or_else(|| SERIAL.load(Acquire), |f| f.serial);
        MIN_IN_FLIGHT.store(min_s, Release);
    }
}

fn flights() -> std::sync::MutexGuard<'static, std::collections::VecDeque<Flight>> {
    FLIGHTS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn queue_flights_in_flight(queue_id: usize) -> u64 {
    flights().iter().filter(|f| f.queue == queue_id).count() as u64
}

pub(crate) fn global_flights_in_flight() -> u64 {
    GLOBAL_FLIGHTS.load(std::sync::atomic::Ordering::Acquire)
}

impl Metal {
    /// Keeps `resources` and `views` that a heap let go until every command buffer made before
    /// now has finished ([`Self::let_go_of_done`]). Without that, a texture view or a span buffer
    /// reached only through a heap entry (and the residency set, which retains nothing) was freed
    /// while queued work could still read it: freeing such a texture in flight faults the GPU.
    pub(crate) fn keep_until_done(&self, resources: Vec<Res>, views: Vec<TextureObject>) {
        if resources.is_empty() && views.is_empty() {
            return;
        }
        let mark = work_mark();
        let mut kept = self.kept_until_done.borrow_mut();
        match kept.back_mut() {
            Some(entry) if entry.mark == mark => {
                entry.resources.extend(resources);
                entry.views.extend(views);
            }
            _ => kept.push_back(KeptEntry {
                mark,
                resources,
                views,
                heaps: Vec::new(),
            }),
        }
    }

    /// Lets go of what [`Self::keep_until_done`] and dropped heaps kept once the work made before
    /// them has finished.
    pub(crate) fn let_go_of_done(&self) {
        if self.kept_until_done.borrow().is_empty() {
            return;
        }
        let mut done = Vec::new();
        {
            let mut kept = self.kept_until_done.borrow_mut();
            // Marks only grow: the oldest goes first.
            while kept.front().is_some_and(|entry| work_done(entry.mark)) {
                if let Some(entry) = kept.pop_front() {
                    done.push(entry);
                }
            }
        }
        drop(done);
    }
}

/// The serial the next command buffer takes: every command buffer made before this call has a
/// smaller one (`ComputeBackend::work_mark`).
pub(crate) fn work_mark() -> u64 {
    SERIAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Minimum serial reserved by any currently-open batched Metal 4 CB (prevents premature
/// `work_done` retirement while an `OpenBatch` has not yet entered `flights()`).
static MTL4_OPEN_SERIALS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
static MTL4_OPEN_MIN_SERIAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

pub(crate) fn register_mtl4_open_serial(serial: u64) {
    let mut g = MTL4_OPEN_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
    g.push(serial);
    let min = g.iter().copied().min().unwrap_or(u64::MAX);
    MTL4_OPEN_MIN_SERIAL.store(min, std::sync::atomic::Ordering::Release);
}

pub(crate) fn unregister_mtl4_open_serial(serial: u64) {
    let mut g = MTL4_OPEN_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = g.iter().position(|&s| s == serial) {
        g.swap_remove(pos);
    }
    let min = g.iter().copied().min().unwrap_or(u64::MAX);
    MTL4_OPEN_MIN_SERIAL.store(min, std::sync::atomic::Ordering::Release);
}

/// Whether Metal has reported on every committed command buffer with a serial below `mark`
/// (completed, failed, or fully paid as lost). A command buffer is made and committed on the
/// thread that asks, so none below `mark` is still being encoded.
pub(crate) fn work_done(mark: u64) -> bool {
    // Check async queue strictly BEFORE `MTL4_OPEN_MIN_SERIAL` so a job transitioning from
    // worker channel (State 1) -> `OpenBatch` (State 2) cannot be missed between reads.
    if !async_encode::committed_past(mark) {
        return false;
    }
    if MTL4_OPEN_MIN_SERIAL.load(std::sync::atomic::Ordering::Acquire) < mark {
        return false;
    }
    if MIN_IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) >= mark {
        return RECOVER_PAYING_MIN.load(std::sync::atomic::Ordering::Acquire) >= mark;
    }
    let all_past = flights().iter().all(|f| f.serial >= mark);
    all_past && RECOVER_PAYING_MIN.load(std::sync::atomic::Ordering::Acquire) >= mark
}

/// The host may subscribe to command-buffer completion to drive fence publication.
static COMPLETION_WAKE: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

pub fn set_completion_wake(wake: fn()) {
    let _ = COMPLETION_WAKE.set(wake);
}

fn notify_completion() {
    if let Some(wake) = COMPLETION_WAKE.get() {
        wake();
    }
}

/// Metal reported on command buffer `serial` of `queue` (completed, or `failed`).
fn landed(serial: u64, queue: usize, failed: bool) {
    {
        let mut flying = flights();
        flying.retain(|f| f.serial != serial);
        update_min_in_flight(&flying, false);
    }
    if TRACE_MAPS_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        if let Some(pipes) = CB_PIPES.lock().unwrap_or_else(|e| e.into_inner()).remove(&serial)
            && failed
        {
            FAILED_PIPES.lock().unwrap_or_else(|e| e.into_inner()).push((serial, pipes));
        }
        if let Some(fills) = CB_FILLS.lock().unwrap_or_else(|e| e.into_inner()).remove(&serial)
            && failed
        {
            FAILED_FILLS.lock().unwrap_or_else(|e| e.into_inner()).push((serial, fills));
        }
    }
    if failed {
        let mut failures = FAILURES.lock().unwrap_or_else(|e| e.into_inner());
        match failures.iter_mut().find(|(q, ..)| *q == queue) {
            Some(f) if f.1 < serial => *f = (queue, serial, std::time::Instant::now()),
            Some(_) => {}
            None => failures.push((queue, serial, std::time::Instant::now())),
        }
    }
}

/// How long after Metal failed a command buffer the ones committed before it on its queue, and
/// still not reported on, count as lost; and how long any command buffer may go unreported.
const LOST_BEHIND_A_FAILURE: std::time::Duration = std::time::Duration::from_secs(5);
const LOST_ANYWAY: std::time::Duration = std::time::Duration::from_secs(30);

/// Pays what lost command buffers owe (fence signals, the order event, value writes) from the CPU
/// and returns how many were lost. The host calls it while work stays held.
///
/// Observed with memory running out (two games at once on a 48 GB Mac, 41 GB wired): Metal fails
/// some command buffers of a queue with `kIOGPUCommandBufferCallbackErrorTimeout` and never
/// reports on others committed before them, neither completed nor failed. Their value writes
/// never land, so every title queue stays held on its barrier word and the title spins for good.
///
/// Guess: a command buffer older than one Metal failed on the same queue and unreported 5 s
/// later, or unreported for 30 s, will never run. If one does run after all, its draws land late
/// and its signals and writes repeat what was paid. The console has no lost command buffers, so
/// this is our recovery, not console behaviour: the title goes on and the lost frames' draws are
/// missing.
pub fn recover_lost() -> usize {
    recover_lost_after(LOST_BEHIND_A_FAILURE, LOST_ANYWAY)
}

/// Drains every item matching `is_due` from `queue` and pays them in ascending serial order under
/// `paying`, while publishing the lowest serial still being paid into `paying_min` (`u64::MAX`
/// when idle). Returns the paid items so callers drop held resources after releasing `paying`.
fn settle_ordered<T>(
    paying: &std::sync::Mutex<()>,
    queue: &std::sync::Mutex<std::collections::VecDeque<T>>,
    paying_min: &std::sync::atomic::AtomicU64,
    serial_of: impl Fn(&T) -> u64,
    mut is_due: impl FnMut(&T) -> bool,
    mut on_drained: impl FnMut(&std::collections::VecDeque<T>),
    mut pay: impl FnMut(&T),
) -> Vec<T> {
    // Nothing of ours to pay: do not wait on another thread's payment.
    {
        let q = queue.lock().unwrap_or_else(|e| e.into_inner());
        if !q.iter().any(&mut is_due) {
            return Vec::new();
        }
    }
    struct ClearPaying<'a>(&'a std::sync::atomic::AtomicU64);
    impl Drop for ClearPaying<'_> {
        fn drop(&mut self) {
            self.0.store(u64::MAX, std::sync::atomic::Ordering::Release);
        }
    }
    let due = {
        let _paying = paying.lock().unwrap_or_else(|e| e.into_inner());
        let due = {
            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
            let (mut taken, kept): (Vec<T>, Vec<T>) = q.drain(..).partition(&mut is_due);
            *q = kept.into();
            taken.sort_unstable_by_key(&serial_of);
            if let Some(first) = taken.first() {
                paying_min.store(serial_of(first), std::sync::atomic::Ordering::Release);
            }
            on_drained(&q);
            taken
        };
        let _clear = ClearPaying(paying_min);
        for item in &due {
            pay(item);
        }
        due
    };
    due
}

fn recover_lost_after(behind_a_failure: std::time::Duration, anyway: std::time::Duration) -> usize {
    let failures = FAILURES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let is_lost = |f: &Flight| {
        f.since.elapsed() >= anyway
            || failures.iter().any(|(q, s, at)| *q == f.queue && f.serial < *s && at.elapsed() >= behind_a_failure)
    };
    let lost = settle_ordered(
        &RECOVER_PAYING,
        &FLIGHTS,
        &RECOVER_PAYING_MIN,
        |f| f.serial,
        is_lost,
        |flying| update_min_in_flight(flying, false),
        |f| f.owed.recover(),
    );
    if !lost.is_empty() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::error!(
                "metal: {} command buffers were never reported on by the GPU (the first unreported for {:.1}s); \
                 their fence signals and value writes are paid on the CPU and their draws are lost. \
                 This is what running out of memory looks like: close other apps, or other games. (First time; later ones are counted.)",
                lost.len(),
                lost[0].since.elapsed().as_secs_f64()
            );
        });
    }
    lost.len()
}

/// The process's shared events (queue order events, title fences, piece events), weakly, so a
/// stop can wake every command buffer waiting on one ([`stop_gpu`]).
struct TrackedEvents(Vec<objc2::rc::Weak<ProtocolObject<dyn MTLSharedEvent>>>);
// SAFETY: shared events may be used from any thread; the list is only touched under its lock.
unsafe impl Send for TrackedEvents {}
static EVENTS: std::sync::Mutex<TrackedEvents> = std::sync::Mutex::new(TrackedEvents(Vec::new()));

/// Remembers `event` for [`stop_gpu`] and returns it.
pub(crate) fn track_event(
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
    let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if events.0.len() % 1024 == 1023 {
        events.0.retain(|w| w.load().is_some());
    }
    events.0.push(objc2::rc::Weak::from_retained(&event));
    event
}

/// The second queue of one title queue (`BAREMETAL_SIDE_QUEUE`, #745 C5.1). The first queue's
/// command buffer raises `go` where a moved compute pass would have started; the second queue's
/// command buffer waits for it, runs the pass, and raises `done`, which the first waits for at the
/// next barrier. One per first queue: a second queue shared by two could hold one queue's pass
/// behind another's `go` while that queue waits for the first, through the title's fences.
pub(crate) struct Side {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    go: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// The last value given to `go` and `done` (they rise together, one per moved pass).
    raised: Cell<u64>,
    /// Whether the pool's residency set is on the second queue too.
    pool: Cell<bool>,
}

/// Raises `event` to at least `value` from the CPU: the GPU will not, because the command buffer
/// that should have failed.
fn raise_at_least(event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
    if event.signaledValue() < value {
        event.setSignaledValue(value);
    }
}

impl Metal {
    /// Whether every dispatch of `dispatches` runs a program `BAREMETAL_SIDE_QUEUE` names.
    fn side_program(&self, dispatches: &[crate::backend::Dispatch<'_, Metal>]) -> bool {
        if self.side_programs.is_empty() || dispatches.is_empty() {
            return false;
        }
        let names = self.pipe_names.borrow();
        dispatches.iter().all(|d| {
            let key = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
            names.get(&key).is_some_and(|name| {
                let name = name.to_ascii_lowercase();
                self.side_programs.iter().any(|h| name.contains(h.as_str()))
            })
        })
    }

    /// Encodes compute pass `dispatches` on the second queue of `queue` after `cb`'s work so far,
    /// and returns the `done` value `cb` must wait for before its next barrier; `None` (nothing
    /// encoded or committed anywhere) when the second queue cannot take it.
    fn encode_on_side(
        &self,
        queue: &Queue,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        dispatches: &[crate::backend::Dispatch<'_, Metal>],
        set_on_queue: bool,
    ) -> Option<(u64, Result<(), String>)> {
        let key = Retained::as_ptr(&queue.0) as *const u8 as usize;
        let mut sides = self.sides.borrow_mut();
        let side = match sides.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(Side {
                queue: self.dev.newCommandQueue()?,
                go: track_event(self.dev.newSharedEvent()?),
                done: track_event(self.dev.newSharedEvent()?),
                raised: Cell::new(0),
                pool: Cell::new(false),
            }),
        };
        // The pool's set is on the first queue (the encoders then name no title buffer): the
        // second needs it too.
        if set_on_queue && self.pool_sets && !side.pool.get() {
            let pool = self.pool_set.borrow();
            let set = pool.as_ref()?;
            side.queue.addResidencySet(set);
            side.pool.set(true);
        }
        let scb = side.queue.commandBuffer()?;
        let value = side.raised.get() + 1;
        cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*side.go), value);
        scb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*side.go), value);
        let mut heaps = Vec::new();
        let encoded = self.encode_compute(&scb, dispatches, set_on_queue, None, &mut heaps, Vec::new());
        // Raised even when the pass was refused: `go` is already encoded on the first queue.
        scb.encodeSignalEvent_value(ProtocolObject::from_ref(&*side.done), value);
        side.raised.set(value);
        let done = side.done.clone();
        let handler = block2::RcBlock::new(move |b: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes the command buffer that completed.
            let b = unsafe { b.as_ref() };
            if let Some(e) = b.error() {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    eprintln!(
                        "metal: second-queue command buffer failed: {e:?} ({})",
                        e.localizedDescription()
                    );
                }
                // The first queue waits for `done` at its next barrier.
                raise_at_least(&done, value);
            }
        });
        // SAFETY: the block is retained by Metal until it has run.
        unsafe { scb.addCompletedHandler(&*handler as *const _ as *mut _) };
        scb.commit();
        self.side_moves.set(self.side_moves.get() + 1);
        frame_time::count(Metric::SidePasses, 1);
        Some((value, encoded))
    }

    /// `queue`'s second queue's `done` event (`encode_on_side`).
    fn side_done(&self, queue: &Queue) -> Option<Retained<ProtocolObject<dyn MTLSharedEvent>>> {
        let key = Retained::as_ptr(&queue.0) as *const u8 as usize;
        self.sides.borrow().get(&key).map(|s| s.done.clone())
    }
}

/// A residency mutation holds a read guard through its commit. Terminal cleanup holds the
/// write guard while emptying sets, then forbids changes against their obsolete membership.
/// The title lock still serializes ordinary changes to a given heap or pool set.
pub(crate) struct ResidencyGate(std::sync::RwLock<bool>);
pub(crate) static RESIDENCY: ResidencyGate = ResidencyGate(std::sync::RwLock::new(true));

impl ResidencyGate {
    pub(crate) fn changes(&self) -> Option<std::sync::RwLockReadGuard<'_, bool>> {
        let guard = self.0.read().unwrap_or_else(|e| e.into_inner());
        (*guard).then_some(guard)
    }

    fn stop(&self) -> std::sync::RwLockWriteGuard<'_, bool> {
        let mut guard = self.0.write().unwrap_or_else(|e| e.into_inner());
        *guard = false;
        guard
    }

    #[cfg(test)]
    pub(crate) fn write_lock_for_test(&self) -> std::sync::RwLockWriteGuard<'_, bool> {
        self.0.write().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod residency_gate_tests {
    use super::ResidencyGate;
    use std::sync::{RwLock, mpsc};
    use std::time::Duration;

    #[test]
    fn shutdown_waits_for_the_pending_commit_and_rejects_later_changes() {
        let gate = ResidencyGate(RwLock::new(true));
        let pending = gate.changes().expect("a running set accepts changes");
        std::thread::scope(|scope| {
            let (started_tx, started_rx) = mpsc::channel();
            let (emptied_tx, emptied_rx) = mpsc::channel();
            let gate = &gate;
            scope.spawn(move || {
                started_tx.send(()).unwrap();
                let _stopped = gate.stop();
                emptied_tx.send(()).unwrap();
            });
            started_rx.recv().unwrap();
            assert_eq!(emptied_rx.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout));
            drop(pending);
            emptied_rx.recv_timeout(Duration::from_secs(5)).expect("cleanup follows the commit");
        });
        assert!(gate.changes().is_none(), "emptied sets cannot use their old membership again");
    }
}

#[cfg(test)]
mod ordered_payment_tests {
    use super::{pay_slot_ordered, settle_ordered};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    /// Many threads draining finished/lost serials at once pay every serial once, in strict
    /// ascending order, while `paying_min` keeps observers from treating a mid-payment serial as
    /// done, and a caller with nothing due returns without waiting on another thread's payment.
    #[test]
    fn what_finished_serials_owe_is_paid_in_order_by_many_threads() {
        const SERIALS: u64 = 1500;
        let paying = Mutex::new(());
        let queue: Mutex<VecDeque<u64>> = Mutex::new(VecDeque::new());
        let paying_min = AtomicU64::new(u64::MAX);
        let min_in_flight = AtomicU64::new(0);
        let done = AtomicU64::new(0);
        let paid: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let premature_done = AtomicU64::new(0);

        let is_work_done = |mark: u64| -> bool {
            if min_in_flight.load(Ordering::Acquire) >= mark {
                return paying_min.load(Ordering::Acquire) >= mark;
            }
            let all_past = queue.lock().unwrap().iter().all(|&s| s >= mark);
            all_past && paying_min.load(Ordering::Acquire) >= mark
        };

        let pay = |&serial: &u64| {
            if serial % 7 == 0 {
                std::thread::sleep(Duration::from_micros(40));
            } else if serial % 3 == 0 {
                std::thread::yield_now();
            }
            // While `serial` is still being paid, `mark = serial + 1` must NOT report done.
            if is_work_done(serial + 1) {
                premature_done.fetch_add(1, Ordering::Relaxed);
            }
            paid.lock().unwrap().push(serial);
        };

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    while paid.lock().unwrap().len() < SERIALS as usize {
                        let d = done.load(Ordering::Acquire);
                        let _ = settle_ordered(
                            &paying,
                            &queue,
                            &paying_min,
                            |&x| x,
                            |&x| x <= d,
                            |q| {
                                let next_min = q.front().copied().unwrap_or(d + 1);
                                min_in_flight.store(next_min, Ordering::Release);
                            },
                            pay,
                        );
                    }
                });
            }
            for serial in 1..=SERIALS {
                {
                    let mut q = queue.lock().unwrap();
                    q.push_back(serial);
                    let next_min = q.front().copied().unwrap_or(serial + 1);
                    min_in_flight.store(next_min, Ordering::Release);
                }
                done.store(serial, Ordering::Release);
                if serial % 11 == 0 {
                    std::thread::sleep(Duration::from_micros(30));
                }
            }
        });

        let paid = paid.into_inner().unwrap();
        let first_inversion = paid.windows(2).find(|w| w[0] >= w[1]);
        assert_eq!(
            (paid.len() as u64, first_inversion),
            (SERIALS, None),
            "later serial paid before earlier one"
        );
        assert_eq!(premature_done.load(Ordering::Relaxed), 0, "work_done passed an unpaid serial");
        assert_eq!(paying_min.load(Ordering::Acquire), u64::MAX);

        // Fast path: with nothing due, a caller returns immediately even while `paying` is held.
        let held = paying.lock().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                let res = settle_ordered(&paying, &queue, &paying_min, |&x| x, |_| true, |_| {}, |_| {});
                tx.send(res.len()).unwrap();
            });
            assert_eq!(rx.recv_timeout(Duration::from_millis(200)), Ok(0));
        });
        drop(held);
    }

    /// Concurrent `pay_slot_ordered` callers (as when `attach_refund` races a completion handler
    /// on the same `Owed`) execute payment in strict attachment order and drop resources outside
    /// the payment lock.
    #[test]
    fn pay_slot_ordered_serializes_racing_attachments_and_drops_outside_lock() {
        let paying = Mutex::new(());
        let slot: Mutex<Vec<u64>> = Mutex::new(vec![1]);
        let first_started = AtomicBool::new(false);
        let first_done = AtomicBool::new(false);
        let second_saw_first_incomplete = AtomicBool::new(false);
        let (release_first_tx, release_first_rx) = mpsc::channel();
        let paying_ref = &paying;
        let slot_ref = &slot;
        let started_ref = &first_started;
        let done_ref = &first_done;

        std::thread::scope(|s| {
            let t1 = s.spawn(move || {
                pay_slot_ordered(paying_ref, slot_ref, Vec::is_empty, |items| {
                    assert_eq!(items, &[1]);
                    started_ref.store(true, Ordering::Release);
                    release_first_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    done_ref.store(true, Ordering::Release);
                })
            });
            while !first_started.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            // Attach a second batch while the first is still paying, then race to pay it.
            slot.lock().unwrap().push(2);
            let t2 = s.spawn(|| {
                pay_slot_ordered(&paying, &slot, Vec::is_empty, |items| {
                    assert_eq!(items, &[2]);
                    if !first_done.load(Ordering::Acquire) {
                        second_saw_first_incomplete.store(true, Ordering::Relaxed);
                    }
                })
            });
            std::thread::sleep(Duration::from_millis(15));
            release_first_tx.send(()).unwrap();
            assert_eq!(t1.join().unwrap(), Some(vec![1]));
            assert_eq!(t2.join().unwrap(), Some(vec![2]));
        });
        assert!(!second_saw_first_incomplete.load(Ordering::Relaxed));

        // Returned items drop outside `paying`: taking `paying.try_lock()` inside Drop succeeds.
        let dropped_outside_lock = AtomicBool::new(false);
        struct DropCheck<'a>(&'a Mutex<()>, &'a AtomicBool);
        impl Drop for DropCheck<'_> {
            fn drop(&mut self) {
                self.1.store(self.0.try_lock().is_ok(), Ordering::Relaxed);
            }
        }
        let check_slot: Mutex<Option<DropCheck<'_>>> =
            Mutex::new(Some(DropCheck(&paying, &dropped_outside_lock)));
        let taken = pay_slot_ordered(&paying, &check_slot, Option::is_none, |_| {});
        assert!(taken.is_some());
        drop(taken);
        assert!(dropped_outside_lock.load(Ordering::Relaxed));
    }
}

/// The process's residency sets (each heap's and the pool's), weakly, so a stop can give back what
/// they hold before the process exits ([`stop_gpu`]).
pub(crate) struct TrackedSets(pub(crate) Vec<objc2::rc::Weak<ProtocolObject<dyn MTLResidencySet>>>);
// SAFETY: residency sets may be used from any thread; the list is only touched under its lock.
unsafe impl Send for TrackedSets {}
pub(crate) static SETS: std::sync::Mutex<TrackedSets> = std::sync::Mutex::new(TrackedSets(Vec::new()));

/// Remembers `set` for [`stop_gpu`] and returns it.
pub(crate) fn track_residency_set(
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
) -> Retained<ProtocolObject<dyn MTLResidencySet>> {
    let mut sets = SETS.lock().unwrap_or_else(|e| e.into_inner());
    if sets.0.len() % 256 == 255 {
        sets.0.retain(|w| w.load().is_some());
    }
    sets.0.push(objc2::rc::Weak::from_retained(&set));
    set
}

/// Empties and commits `sets`: what they held is no longer kept resident. Returns the bytes they
/// held.
fn release_sets(sets: &[Retained<ProtocolObject<dyn MTLResidencySet>>]) -> u64 {
    let mut bytes = 0;
    for set in sets {
        bytes += set.allocatedSize();
        set.removeAllAllocations();
        set.commit();
    }
    bytes
}

/// A value above any a command buffer waits for: an event raised to it lets every wait on it pass.
const STOP_VALUE: u64 = 1 << 62;

/// Stops the process's GPU work cleanly before it exits: raises every shared event a command
/// buffer may wait on ([`track_event`]), waits up to `wait` for the command buffers in flight to
/// complete, then, for those still in flight (running on the GPU: no event wakes them), up to
/// `longest` in all, and pays what the ones that did not complete still owe on the CPU. Returns
/// how many were in flight and how many of them did not complete.
///
/// Guess (#357): a process that exits while its command buffers still run on the GPU is what
/// leaves their memory allocated; one long pass ran 25 s and then completed (res5), so a bounded
/// longer wait lets most finish first. Paying their debts on the CPU does not stop the GPU.
///
/// A process killed while its command buffers sleep in the kernel on events it never signals can
/// leave the GPU memory they hold allocated after it exits: on macOS 26.5 an M5 Max kept about
/// 20 GB "in use" by the GPU driver, owned by no process, until a reboot (#357). Woken first, they
/// finish and the process exits with nothing pending.
pub fn stop_gpu(wait: std::time::Duration, longest: std::time::Duration) -> (usize, usize) {
    // Drain any queued off-lock Metal encode jobs before closing residency so enqueued CBs commit
    // or recover cleanly.
    async_encode::drain();
    if crate::mtl4::mtl4_enabled() {
        flush_other_mtl4_open_batches_by_id(0);
    }
    // Close the residency/commit gate first so no concurrent submit/present/detile thread can
    // commit a new command buffer during drain or after residency sets are emptied (#357).
    drop(RESIDENCY.stop());
    frame_pace::GLOBAL_FRAME_PACER.stop();
    let events: Vec<_> = EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .iter()
        .filter_map(objc2::rc::Weak::load)
        .collect();
    let drained = wake_and_drain(&events, wait, longest);
    // Flights left after the drain are not a reason to keep the sets: a hung GPU is exactly the
    // case that leaked ~20 GB until a reboot (#357). The gate above already stops new commits.
    if drained.1 > 0 {
        tracing::warn!(left = drained.1, "stop: emptying residency sets with GPU flights remaining");
    }
    // Then what the residency sets keep resident is given back before the process goes, not left
    // to the driver's teardown: a run that hung the GPU at world entry with ~16 GB in its heaps'
    // sets left 19.7 GB "in use" after it exited (#357). Process exit skips `Heap`'s `Drop`.
    let sets: Vec<_> = SETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .iter()
        .filter_map(objc2::rc::Weak::load)
        .collect();
    let bytes = release_sets(&sets);
    tracing::warn!(sets = sets.len(), mb = bytes >> 20, "stop: residency sets emptied");
    drained
}

/// [`stop_gpu`] for `events` (the tests wake only their own).
fn wake_and_drain(
    events: &[Retained<ProtocolObject<dyn MTLSharedEvent>>],
    wait: std::time::Duration,
    longest: std::time::Duration,
) -> (usize, usize) {
    let in_flight = flights().len();
    for e in events {
        if e.signaledValue() < STOP_VALUE {
            e.setSignaledValue(STOP_VALUE);
        }
    }
    let start = std::time::Instant::now();
    let drain_until = |deadline: std::time::Instant| {
        while !flights().is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    };
    drain_until(start + wait);
    if !flights().is_empty() && longest > wait {
        let still: Vec<String> = flights()
            .iter()
            .map(|f| format!("q{:x} #{} for {:.1}s", f.queue, f.serial, f.since.elapsed().as_secs_f64()))
            .collect();
        tracing::warn!(
            "stopping: {} command buffers still in flight {:.1}s after their events were raised (running on the GPU); waiting up to {:.0}s in all: {still:?}",
            still.len(),
            wait.as_secs_f64(),
            longest.as_secs_f64()
        );
        drain_until(start + longest);
    }
    let left = settle_ordered(
        &RECOVER_PAYING,
        &FLIGHTS,
        &RECOVER_PAYING_MIN,
        |f| f.serial,
        |_| true,
        |flying| update_min_in_flight(flying, false),
        |f| f.owed.recover(),
    );
    (in_flight, left.len())
}

/// `BAREMETAL_TRACE_COMMITS=1` (with `BAREMETAL_TRACE_GPU_FAILS` for the encoder names): a line for
/// each command buffer as it is committed (serial, queue, its encoders: pipelines by shader hash,
/// draw counts, dispatch sizes) and one as it completes, so a command buffer the GPU never
/// finishes is the one committed and never done (#79).
fn commits_traced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::env_on("BAREMETAL_TRACE_COMMITS"))
}

/// The completion line of [`commits_traced`].
fn trace_done(serial: u64, done: &ProtocolObject<dyn MTLCommandBuffer>) {
    if commits_traced() {
        tracing::info!(
            "cb done #{serial} t={:.3} gpu_ms={:.1} failed={}",
            crate::metal::since_start(),
            (done.GPUEndTime() - done.GPUStartTime()) * 1000.0,
            done.error().is_some()
        );
    }
}

static SERIAL: crate::encode_parallel::CachePaddedAtomicU64 =
    crate::encode_parallel::CachePaddedAtomicU64::new(0);

#[cfg(test)]
std::thread_local! {
    /// Tests: the piece of this thread's split submissions that the GPU drops, as one it fails.
    static DROP_PIECE: Cell<Option<u64>> = const { Cell::new(None) };
    /// Tests: the piece after this one (from 1) gets no command buffer, as when the queue has none.
    static FAIL_AFTER_PIECE: Cell<Option<u64>> = const { Cell::new(None) };
    /// Tests: this thread's next split submission gets no piece event.
    static FAIL_PIECE_EVENT: Cell<bool> = const { Cell::new(false) };
}
/// Tracing: command buffers committed and not yet completed, by serial: when, and what they carry.
static IN_FLIGHT: std::sync::Mutex<std::collections::BTreeMap<u64, (std::time::Instant, String)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Tracing: the gate buffers of a command buffer's indirect dispatches and draws (pipeline name or
/// the draw's place in its pass, contents address, words), by serial. The command buffer keeps
/// the buffers alive while it is in flight.
static GATED: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<(String, usize, usize)>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The group counts the GPU gave command buffer `serial`'s indirect dispatches, as its gates
/// wrote them (zeros for a gate that has not run); `forget` when the command buffer has landed.
fn gated_args(serial: u64, forget: bool) -> String {
    let mut gated = GATED.lock().unwrap();
    let args = if forget { gated.remove(&serial) } else { gated.get(&serial).cloned() };
    let mut out = String::new();
    for (name, at, words) in args.unwrap_or_default() {
        // SAFETY: a shared buffer of twice `words` words (what the gate ran, then what the record
        // asked for), alive while its command buffer is in flight; a landed one is read in its
        // completion handler, before Metal releases it.
        let w: Vec<u32> = (0..2 * words).map(|k| unsafe { (at as *const u32).add(k).read_unaligned() }).collect();
        let (ran, asked) = w.split_at(words);
        out.push_str(&format!(" | gpu read {name} {asked:?}"));
        // A record past what the gate runs, which ran nothing (not one its count buffer left
        // out, or a rectangle list's, rewritten): each pipeline's first few.
        let total = |n: &[u32]| n.iter().map(|g| u64::from(*g)).fold(1u128, |a, g| a * u128::from(g));
        let past = match words {
            3 => total(asked) > 1 << 22,
            _ => asked[1] > 1 << 20 || total(&asked[..2]) > 1 << 26,
        };
        if past && ran.iter().all(|x| *x == 0) {
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap();
            if seen.iter().filter(|n| **n == name).count() < 4 {
                seen.push(name.clone());
                tracing::warn!("metal: an indirect record past the most the gate runs ran nothing: {name} {asked:?}");
            }
        }
    }
    out
}
static REPORTED: std::sync::Mutex<std::collections::BTreeSet<u64>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());
/// Slow and in-flight lines printed so far (each capped at 100).
static TRACE_LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static FLIGHT_LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Logs each command buffer in flight for over 3 s, once (the locks are not held while logging),
/// and returns how many are in flight. Only `BAREMETAL_TRACE_GPU_FAILS=1` records them. Called at
/// each submission, and by the host when work stays held: nothing is submitted then, so a
/// command buffer the GPU never finishes would otherwise go unreported.
pub fn report_in_flight() -> usize {
    let (count, old): (usize, Vec<(u64, f64, String)>) = {
        let flying = IN_FLIGHT.lock().unwrap();
        let old = flying
            .iter()
            .filter(|(_, (t, _))| t.elapsed().as_secs_f64() > 3.0)
            .map(|(s, (t, d))| (*s, t.elapsed().as_secs_f64(), d.clone()))
            .collect();
        (flying.len(), old)
    };
    for (s, secs, d) in old {
        if REPORTED.lock().unwrap().insert(s)
            && FLIGHT_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 100
        {
            tracing::warn!("metal: command buffer in flight for {secs:.1}s: {d}{}", gated_args(s, false));
        }
    }
    count
}

/// One `tracing::warn!` line for a failed command buffer: its label and each encoder's state.
fn trace_failure(cb: &ProtocolObject<dyn MTLCommandBuffer>, e: &objc2_foundation::NSError) {
    let label = cb.label().map(|l| l.to_string()).unwrap_or_default();
    let mut encoders = String::new();
    // SAFETY: the key is a Metal constant; the value is an NSArray of encoder infos.
    let infos = e.userInfo().objectForKey(unsafe { MTLCommandBufferEncoderInfoErrorKey });
    if let Some(infos) = infos {
        // SAFETY: Metal documents the value as an array of `MTLCommandBufferEncoderInfo`.
        let infos: Retained<objc2_foundation::NSArray<ProtocolObject<dyn MTLCommandBufferEncoderInfo>>> =
            unsafe { Retained::cast_unchecked(infos) };
        for i in infos.iter() {
            let st = match i.errorState() {
                MTLCommandEncoderErrorState::Completed => "Completed",
                MTLCommandEncoderErrorState::Pending => "Pending",
                MTLCommandEncoderErrorState::Faulted => "Faulted",
                MTLCommandEncoderErrorState::Affected => "Affected",
                _ => "Unknown",
            };
            encoders.push_str(&format!(" | [{st}] {}", i.label()));
        }
    }
    tracing::warn!(
        "metal: command buffer failed: [{label}] now={:.3} ({}){encoders}",
        crate::metal::since_start(),
        e.localizedDescription()
    );
}

/// Caps an encoder label.
fn cap_label_str(mut s: String) -> String {
    if s.len() > 600 {
        let mut n = 600;
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        s.truncate(n);
    }
    s
}

#[cfg(test)]
std::thread_local! {
    /// Tests: which of this thread's next blit passes are refused, as when the command buffer
    /// gives no blit encoder: bit 0 the next, bit 1 the one after, and so on (a refused pass's
    /// fills re-encoded count as a blit pass).
    static REFUSE_BLITS: Cell<u64> = const { Cell::new(0) };
}

impl Metal {
    /// A pipeline's name (`name_pipeline`), or its address.
    fn pipe_name(&self, k: usize) -> String {
        self.pipe_names.borrow().get(&k).cloned().unwrap_or_else(|| format!("{k:#x}"))
    }

    /// The capped label for an encoder, kept for the command buffer's description.
    /// The command buffer's description keeps the whole label when `BAREMETAL_TRACE_COMMITS` logs it
    /// (a capped one hid the end of a 17-dispatch pass, #79).
    fn cap_label(&self, s: String) -> Retained<objc2_foundation::NSString> {
        let capped = cap_label_str(s.clone());
        let n = objc2_foundation::NSString::from_str(&capped);
        self.trace_enc.borrow_mut().push(if commits_traced() { s } else { capped });
        n
    }

    /// The commit line of [`commits_traced`]: this command buffer's encoders, which are then
    /// forgotten so the next piece lists only its own.
    fn trace_commit(&self, serial: u64, queue_id: usize, what: &str) {
        if self.gate_stats.is_some() {
            TRACE_MAPS_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
            let pipes = std::mem::take(&mut *self.cb_pipes.borrow_mut());
            CB_PIPES.lock().unwrap_or_else(|e| e.into_inner()).insert(serial, pipes);
            let fills = std::mem::take(&mut *self.cb_fills.borrow_mut());
            if !fills.is_empty() {
                CB_FILLS.lock().unwrap_or_else(|e| e.into_inner()).insert(serial, fills);
            }
        }
        if commits_traced() {
            let enc = std::mem::take(&mut *self.trace_enc.borrow_mut()).join(" | ");
            tracing::warn!("cb commit #{serial} q{queue_id:x} t={:.3} {what} | {enc}", crate::metal::since_start());
        }
    }

    fn encode_blit(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        ops: &[BlitOp<'_, Metal>],
        order: Ordering<'_>,
    ) -> Result<(), String> {
        let work = copy_back::blit_ops_needing_encoder(ops);
        if work == 0 {
            return Ok(());
        }
        #[cfg(test)]
        if REFUSE_BLITS.with(|r| r.replace(r.get() >> 1) & 1 != 0) {
            return Err("no blit encoder (test)".to_string());
        }
        #[cfg(test)]
        {
            let (c, b) = self.test_encode_counts.get();
            self.test_encode_counts.set((c, b + 1));
        }
        let timed = self.samples.borrow_mut().as_mut().and_then(|s| {
            s.blit(crate::pass_timing::key("blit", "ops", work, &[]))
        });
        encode_blit_core(
            &self.dev,
            cb,
            ops,
            order,
            timed.as_deref(),
            |s| self.buffer_options(s),
            |dst, o, len, value| {
                if self.gate_stats.is_some() {
                    let note = self
                        .fill_notes
                        .borrow_mut()
                        .remove(&(dst.1 as usize))
                        .unwrap_or_default();
                    self.cb_fills.borrow_mut().push(format!(
                        "[{note}; buffer {:#x} len {:#x} pool {} off {o:#x} n {len} value {value:#x}]",
                        dst.0.base as usize,
                        dst.0.buf.length(),
                        dst.0.pool,
                    ));
                }
            },
            |e| {
                if self.trace_fails {
                    let fills = ops
                        .iter()
                        .filter(|o| matches!(o, BlitOp::Fill { .. }))
                        .count();
                    e.setLabel(Some(
                        &self.cap_label(format!("blit: {} ops ({fills} fills)", ops.len())),
                    ));
                }
            },
        )
    }
}

fn encode_blit_core(
    dev: &ProtocolObject<dyn MTLDevice>,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ops: &[BlitOp<'_, Metal>],
    order: Ordering<'_>,
    timed: Option<&MTLBlitPassDescriptor>,
    buf_opts: impl Fn(MTLResourceOptions) -> MTLResourceOptions,
    mut on_fill: impl FnMut((&Buffer, *const u8), usize, usize, u8),
    on_label: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>),
) -> Result<(), String> {
    if copy_back::blit_ops_needing_encoder(ops) == 0 {
        return Ok(());
    }
    let depth_scratch = ops
        .iter()
        .filter(|op| copy_back::blit_op_encodes_work(op))
        .filter_map(|op| match op {
            BlitOp::CopyDepthPlane { size, row_pitch, .. } => {
                Some(row_pitch.saturating_mul(size[1]))
            }
            _ => None,
        })
        .max()
        .map(|len| {
            dev.newBufferWithLength_options(
                len.max(256),
                buf_opts(MTLResourceOptions::StorageModePrivate),
            )
            .ok_or("no scratch buffer for a depth twin copy")
        })
        .transpose()?;
    let e = Encoding(
        match timed {
            Some(d) => cb.blitCommandEncoderWithDescriptor(d),
            None => cb.blitCommandEncoder(),
        }
        .ok_or("no blit encoder")?,
    );
    if let Some(o) = order {
        o.barrier();
        o.wait_blit(&e);
    }
    let off = |b: &Buffer, p: *const u8| p as usize - b.base as usize;
    let tex_dims = |t: &ProtocolObject<dyn MTLTexture>, mip: usize| {
        [
            (t.width() >> mip).max(1),
            (t.height() >> mip).max(1),
            (t.depth() >> mip).max(1),
        ]
    };
    let tex_slices = |t: &ProtocolObject<dyn MTLTexture>| mtl_texture_slices(t);
    let fits_region = |t: &ProtocolObject<dyn MTLTexture>,
                       mip: usize,
                       slice: usize,
                       at: [usize; 3],
                       sz: [usize; 3]| {
        if sz.contains(&0) || mip >= t.mipmapLevelCount() || slice >= tex_slices(t) {
            return false;
        }
        let dims = tex_dims(t, mip);
        (0..3).all(|i| at[i].saturating_add(sz[i]) <= dims[i])
    };
    let fits_buffer_transfer = |what: &str,
                                buf: (&Buffer, *const u8),
                                t: &Texture,
                                mip: usize,
                                slice: usize,
                                at: [usize; 3],
                                sz: [usize; 3],
                                row_pitch: usize,
                                slice_pitch: usize,
                                len: usize|
     -> Option<(usize, usize, usize)> {
        let plane = t.format == Format::D32FloatS8;
        let align = if plane { 4 } else { t.format.block().1 };
        let buf_off = off(buf.0, buf.1);
        let rows_fit = if plane {
            (sz[2] - 1) * slice_pitch + (sz[1] - 1) * row_pitch + sz[0] * 4 <= len
                && row_pitch >= sz[0] * 4
        } else {
            transfer_fits(what, t, mip, sz, row_pitch, slice_pitch, len)
        };
        if (is_depth(t.tex.pixelFormat())
            && !matches!(
                t.format,
                Format::D32FloatS8 | Format::D32Float | Format::D16Unorm
            ))
            || !fits_region(&t.tex, mip, slice, at, sz)
            || buf_off % align != 0
            || row_pitch % align != 0
            || buf_off.saturating_add(len) > buf.0.buf.length()
            || !rows_fit
        {
            return None;
        }
        let is_1d = matches!(
            t.tex.textureType(),
            MTLTextureType::Type1D | MTLTextureType::Type1DArray
        );
        let row_bytes = if is_1d { 0 } else { row_pitch };
        let slice_bytes = if is_1d {
            0
        } else if sz[2] > 1 || t.tex.textureType() == MTLTextureType::Type3D {
            slice_pitch
        } else {
            0
        };
        (slice_bytes % align == 0).then_some((buf_off, row_bytes, slice_bytes))
    };
    for op in ops.iter().filter(|op| copy_back::blit_op_encodes_work(op)) {
        match op {
            BlitOp::Copy { src, dst, len } => {
                // SAFETY: both ranges lie inside live buffers (the caller resolved them).
                unsafe {
                    e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &src.0.buf,
                        off(src.0, src.1),
                        &dst.0.buf,
                        off(dst.0, dst.1),
                        *len,
                    )
                };
            }
            BlitOp::Fill { dst, len, value } => {
                let o = off(dst.0, dst.1);
                on_fill(*dst, o, *len, *value);
                e.fillBuffer_range_value(&dst.0.buf, NSRange::new(o, *len), *value);
            }
            BlitOp::CopyTexture {
                src,
                src_mip,
                src_slice,
                src_origin,
                size: sz,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
            } => {
                if !direct_copy(src.format, dst.format) {
                    let ((sw, sb), (dw, db)) = (src.format.block(), dst.format.block());
                    let bytes = |f: Format, b: usize| if f == Format::D32FloatS8 { 4 } else { b };
                    if bytes(src.format, sb) != bytes(dst.format, db)
                        || !fits_region(&src.tex, *src_mip, *src_slice, *src_origin, *sz)
                    {
                        continue;
                    }
                    let (row, rows) = (sz[0].div_ceil(sw) * bytes(src.format, sb), sz[1].div_ceil(sw));
                    let dims = tex_dims(&dst.tex, *dst_mip);
                    let d: [usize; 3] = std::array::from_fn(|i| match i {
                        2 => sz[2],
                        _ if dw > sw => (sz[i] * dw).min(dims[i].saturating_sub(dst_origin[i])),
                        _ if sw > dw => sz[i].div_ceil(sw),
                        _ => sz[i],
                    });
                    if !fits_region(&dst.tex, *dst_mip, *dst_slice, *dst_origin, d) {
                        continue;
                    }
                    let Some(scratch) = dev.newBufferWithLength_options(
                        (row * rows * sz[2]).max(16),
                        buf_opts(MTLResourceOptions::StorageModePrivate),
                    ) else {
                        continue;
                    };
                    let pitch = if sz[2] > 1 { row * rows } else { 0 };
                    // SAFETY: regions validated above.
                    unsafe {
                        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                            &src.tex, *src_slice, *src_mip, origin(*src_origin), size(*sz), &scratch, 0, row, pitch, depth_plane(src),
                        );
                        e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                            &scratch, 0, row, pitch, size(d), &dst.tex, *dst_slice, *dst_mip, origin(*dst_origin), depth_plane(dst),
                        );
                    }
                    continue;
                }
                if !fits_region(&src.tex, *src_mip, *src_slice, *src_origin, *sz)
                    || !fits_region(&dst.tex, *dst_mip, *dst_slice, *dst_origin, *sz)
                {
                    continue;
                }
                let view = if src.tex.pixelFormat() == dst.tex.pixelFormat() {
                    None
                } else if !is_depth(src.tex.pixelFormat())
                    && !is_depth(dst.tex.pixelFormat())
                    && castable(src.format, dst.format)
                    && src.tex.textureType() == dst.tex.textureType()
                    && src.tex.usage().contains(MTLTextureUsage::PixelFormatView)
                {
                    src.tex.newTextureViewWithPixelFormat(dst.tex.pixelFormat())
                } else {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            src = ?src.format,
                            dst = ?dst.format,
                            "metal: skipping incompatible CopyTexture formats"
                        );
                    });
                    continue;
                };
                if src.tex.pixelFormat() != dst.tex.pixelFormat() && view.is_none() {
                    continue;
                }
                let src_tex: &ProtocolObject<dyn MTLTexture> = view.as_deref().unwrap_or(&*src.tex);
                // SAFETY: validated above.
                unsafe {
                    e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        src_tex,
                        *src_slice,
                        *src_mip,
                        origin(*src_origin),
                        size(*sz),
                        &dst.tex,
                        *dst_slice,
                        *dst_mip,
                        origin(*dst_origin),
                    )
                };
            }
            BlitOp::CopyDepthPlane {
                texture,
                color,
                mip,
                slice,
                stencil,
                to_texture,
                size: sz,
                row_pitch,
            } => {
                let format = texture.tex.pixelFormat();
                let (color_format, texel, options) = match (format, *stencil) {
                    (MTLPixelFormat::Depth32Float_Stencil8, true) => {
                        (MTLPixelFormat::R8Uint, 1, MTLBlitOption::StencilFromDepthStencil)
                    }
                    (MTLPixelFormat::Depth32Float_Stencil8, false) => {
                        (MTLPixelFormat::R32Float, 4, MTLBlitOption::DepthFromDepthStencil)
                    }
                    (MTLPixelFormat::Depth32Float, false) => {
                        (MTLPixelFormat::R32Float, 4, MTLBlitOption::None)
                    }
                    (MTLPixelFormat::Depth16Unorm, false) => {
                        (MTLPixelFormat::R16Unorm, 2, MTLBlitOption::None)
                    }
                    _ => continue,
                };
                let region = [sz[0], sz[1], 1];
                if color.tex.pixelFormat() != color_format
                    || !fits_region(&texture.tex, *mip, *slice, [0; 3], region)
                    || !fits_region(&color.tex, *mip, *slice, [0; 3], region)
                    || *row_pitch < sz[0] * texel
                    || *row_pitch % texel != 0
                {
                    continue;
                }
                let scratch = depth_scratch
                    .as_ref()
                    .expect("scratch for non-empty depth copy");
                let bytes = row_pitch * sz[1];
                let (src, src_options, dst, dst_options) = if *to_texture {
                    (&color.tex, MTLBlitOption::None, &texture.tex, options)
                } else {
                    (&texture.tex, options, &color.tex, MTLBlitOption::None)
                };
                let whole = size(region);
                // SAFETY: validated above.
                unsafe {
                    e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        src, *slice, *mip, origin([0; 3]), whole, scratch, 0, *row_pitch, bytes, src_options,
                    );
                    e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        scratch, 0, *row_pitch, bytes, whole, dst, *slice, *mip, origin([0; 3]), dst_options,
                    );
                };
            }
            BlitOp::CopyBufferToTexture {
                src,
                len,
                row_pitch,
                slice_pitch,
                size: sz,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
            } => {
                let Some((src_off, row_bytes, slice_bytes)) = fits_buffer_transfer(
                    "copy_buffer_to_texture",
                    *src,
                    dst,
                    *dst_mip,
                    *dst_slice,
                    *dst_origin,
                    *sz,
                    *row_pitch,
                    *slice_pitch,
                    *len,
                ) else {
                    continue;
                };
                // SAFETY: validated above.
                unsafe {
                    e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        &src.0.buf,
                        src_off,
                        row_bytes,
                        slice_bytes,
                        size(*sz),
                        &dst.tex,
                        *dst_slice,
                        *dst_mip,
                        origin(*dst_origin),
                        depth_plane(dst),
                    )
                };
            }
            BlitOp::CopyTextureToBuffer {
                src,
                src_mip,
                src_slice,
                src_origin,
                size: sz,
                dst,
                len,
                row_pitch,
                slice_pitch,
            } => {
                let Some((dst_off, row_bytes, slice_bytes)) = fits_buffer_transfer(
                    "copy_texture_to_buffer",
                    *dst,
                    src,
                    *src_mip,
                    *src_slice,
                    *src_origin,
                    *sz,
                    *row_pitch,
                    *slice_pitch,
                    *len,
                ) else {
                    continue;
                };
                // SAFETY: validated above.
                unsafe {
                    e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        &src.tex,
                        *src_slice,
                        *src_mip,
                        origin(*src_origin),
                        size(*sz),
                        &dst.0.buf,
                        dst_off,
                        row_bytes,
                        slice_bytes,
                        depth_plane(src),
                    )
                };
            }
        }
    }
    if let Some(o) = order {
        o.update_blit(&e);
        o.barrier();
    }
    on_label(&e);
    e.end();
    Ok(())
}

impl Metal {
}

/// Words of the `BAREMETAL_TRACE_GATE` buffer: groups, pipeline and the three record words of the
/// largest dispatch record a gate let run, then the same of the largest it stopped.
pub(crate) const GATE_STATS_WORDS: usize = 10;

/// `BAREMETAL_TRACE_GATE=1`: the pipelines (low pointer bits) and group counts of the dispatches and
/// indirect dispatches (groups 0) of each command buffer in flight, by serial; a failed one's move
/// to [`FAILED_PIPES`] and are logged by name at the next submission.
static CB_PIPES: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<CbDispatch>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static FAILED_PIPES: std::sync::Mutex<Vec<(u64, Vec<CbDispatch>)>> = std::sync::Mutex::new(Vec::new());
/// `BAREMETAL_TRACE_GATE=1`: the fills of each command buffer in flight (what the host said they
/// write, and the buffer, offset and length encoded), by serial; a failed one's move to
/// [`FAILED_FILLS`] and are logged at the next submission.
static CB_FILLS: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<String>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static FAILED_FILLS: std::sync::Mutex<Vec<(u64, Vec<String>)>> = std::sync::Mutex::new(Vec::new());
/// A dispatch of [`CB_PIPES`]: the pipeline's low pointer bits and the group counts.
pub(crate) type CbDispatch = (u32, [u32; 3]);

impl Metal {
    /// `BAREMETAL_TRACE_GATE=1`: once a second, the largest dispatch record the gates let run and the
    /// largest they stopped since the last line (a dispatch or a mesh dispatch, by group count),
    /// with its pipeline; then both are cleared.
    fn log_gate_stats(&self) {
        let Some((stats, last)) = &self.gate_stats else { return };
        let failed = std::mem::take(&mut *FAILED_PIPES.lock().unwrap_or_else(|e| e.into_inner()));
        if !failed.is_empty() {
            let names = self.pipe_names.borrow();
            for (serial, pipes) in failed {
                let list: Vec<String> = pipes
                    .iter()
                    .map(|(id, g)| {
                        let n = names.iter().find(|(k, _)| **k as u32 == *id).map_or_else(|| format!("{id:#x}"), |(_, n)| n.clone());
                        format!("{n} {g:?}")
                    })
                    .collect();
                tracing::warn!("gate: failed command buffer #{serial} ran {} dispatches: {}", list.len(), list.join("; "));
            }
        }
        for (serial, fills) in std::mem::take(&mut *FAILED_FILLS.lock().unwrap_or_else(|e| e.into_inner())) {
            tracing::warn!("gate: failed command buffer #{serial} held {} fills: {}", fills.len(), fills.join(" "));
        }
        let now = crate::metal::since_start();
        if now - last.get() < 1.0 {
            return;
        }
        last.set(now);
        let p = stats.contents().as_ptr().cast::<u32>();
        // SAFETY: a shared buffer of `GATE_STATS_WORDS` words; the GPU's racing writes are atomic.
        let w: Vec<u32> = (0..GATE_STATS_WORDS).map(|k| unsafe { p.add(k).read_volatile() }).collect();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(p, 0, GATE_STATS_WORDS) };
        let names = self.pipe_names.borrow();
        let name = |id: u32| {
            names
                .iter()
                .find(|(k, _)| **k as u32 == id)
                .map_or_else(|| format!("{id:#x}"), |(_, n)| n.clone())
        };
        if w[0] != 0 || w[5] != 0 {
            tracing::info!(
                "gate: largest run {} groups {} {:?}; largest stopped {} groups {} {:?}",
                w[0],
                name(w[1]),
                &w[2..5],
                w[5],
                if w[5] != 0 { name(w[6]) } else { String::new() },
                &w[7..10]
            );
        }
    }
}

/// The blit option a copy between `t` and buffer rows takes: a depth and stencil texture's rows
/// are its depth plane.
fn depth_plane(t: &Texture) -> MTLBlitOption {
    if t.format == Format::D32FloatS8 { MTLBlitOption::DepthFromDepthStencil } else { MTLBlitOption::None }
}

/// Whether a texture copies into another with one texture-to-texture blit: the same format, or
/// two plain formats of one texel size (through a view).
pub fn direct_copy(a: Format, b: Format) -> bool {
    let plain = |f: Format| f.block().0 == 1 && !f.is_depth();
    a == b || (plain(a) && plain(b) && a.block() == b.block())
}

/// The same mapping as GATE: starts align to a rectangle boundary. The shader divides the
/// converted SV_VertexID by six; the converter subtracts the doubled start from Metal's ID,
/// preserving ordinary draws' relative IDs. Keep instance count/base in their original units.
fn rectangle_arguments([vertices, instances, first, instance]: [u32; 4]) -> Option<[u32; 4]> {
    let vertices = (vertices / 3).checked_mul(6)?;
    let start = first.checked_mul(2)?;
    start.checked_add(vertices)?;
    (first.is_multiple_of(3)).then_some([vertices, instances, start, instance])
}

/// Opt-in (`BAREMETAL_INLINE_COMPUTE_FILLS`): tiny fill-only blits between compute passes.
const INLINE_FILL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct InlineBytesArgs {
    uint64_t offset;
    uint len;
    uint pad;
    uchar bytes[64];
};
kernel void baremetal_inline_fill(
    device uchar* dst [[buffer(0)]],
    constant InlineBytesArgs& args [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < args.len) {
        dst[args.offset + tid] = args.bytes[tid];
    }
}
"#;

const INLINE_FILL_MAX_OPS: usize = 32;
const INLINE_FILL_MAX_LEN: usize = 64;
const INLINE_FILL_MAX_BYTES: usize = 256;

fn inline_fill_eligible(ops: &[BlitOp<'_, Metal>]) -> bool {
    if ops.is_empty() || ops.len() > INLINE_FILL_MAX_OPS {
        return false;
    }
    let mut total = 0usize;
    for op in ops {
        match op {
            BlitOp::Fill { len, .. } if *len == 0 => {}
            BlitOp::Fill { len, .. } if *len <= INLINE_FILL_MAX_LEN => {
                total = total.saturating_add(*len);
                if total > INLINE_FILL_MAX_BYTES {
                    return false;
                }
            }
            _ => return false,
        }
    }
    total > 0
}

/// How many passes from `start` form one compute encoder when inline fills are on.
fn inline_fill_run_len(passes: &[Pass<'_, Metal>], start: usize, per: usize) -> usize {
    let Some(Pass::Compute(_)) = passes.get(start) else {
        return 0;
    };
    let mut i = start + 1;
    let mut saw_fill = false;
    while i < passes.len() {
        if per != 0 && i / per != start / per {
            break;
        }
        match &passes[i] {
            Pass::Blit(ops) if inline_fill_eligible(ops) => {
                saw_fill = true;
                i += 1;
            }
            Pass::Compute(_) if saw_fill => i += 1,
            _ => break,
        }
    }
    if saw_fill { i - start } else { 0 }
}

/// `ExecuteIndirect` with a count buffer runs record `index` only while `index < count`, both read
/// on the GPU: this one-thread kernel copies the record's `words`, or zeros (no groups, no
/// vertices or instances), into a buffer of its own, which the indirect command then reads.
/// A rectangle list's record (`DrawCall::Rects`) becomes the four-vertex strip instances a direct
/// one draws: (4, vertices / 3, 0, first vertex / 3).
/// A dispatch's record, or a mesh dispatch's, runs nothing if it asks for more than 2^22 groups in
/// all: such a record is what its writer left unfinished in title memory, and Metal would run it
/// (510 x 1,182,027,346 x 1,314,076,063 groups in the title's world: that command buffer never
/// ended, and every one behind it on the queue timed out). A guard of ours, not a console rule:
/// the title's own records ask for far less (9,192 groups at most seen here), but for more than
/// D3D12's 65,535 in one dimension on larger targets, so the limit is on the product.
/// A draw's record draws nothing if it asks for more than 2^20 instances or 2^26 vertices in all,
/// for the same reason: one read as 3 vertices and 864,026,624 instances (stale float bits where
/// the count should be) kept the GPU at 100 % until the process was gone, and the driver then
/// kept the process's 19 GB. Guess: no draw of the title's comes near either limit.
/// Bound at 20 and up, apart from the converter's slots. `at`: the record's index, its words,
/// whether a count applies, 1 for a rectangle list's record, 5 for an indexed one of one
/// rectangle (`DrawCall::InstancedRect`: (4, instances, 0, first instance)), 2 for a dispatch's or a mesh
/// dispatch's (three words), 4 for a `DispatchMeshX` record (X only). After the words it runs, `out` holds the words the record asked for
/// (`BAREMETAL_TRACE_GPU_FAILS`).
const GATE: &str = r#"
#include <metal_stdlib>
using namespace metal;
static void gate_one(device const uint *count, device const uint *record, device uint *out,
                     uint4 at, uint4 trace, device atomic_uint *stats) {
    bool run = at.z == 0u || at.x < count[0];
    // Kind 4, the console's `DispatchMeshX` record: the group count X, then words that are not
    // counts (reserved, parent group and payload), so Y and Z are 1.
    uint r[5];
    for (uint w = 0; w < at.y; w++) {
        r[w] = at.w == 4u && w > 0u ? 1u : record[w];
    }
    // Kind 6, indirect `DispatchMesh`: some title indirect buffers write `(n, 0, 0)` expecting a
    // 1D mesh grid `(n, 1, 1)` when `n > 0`; promote without affecting compute `Dispatch` (kind 2).
    if (at.w == 6u && r[0] > 0u && r[1] == 0u && r[2] == 0u) {
        r[1] = 1u;
        r[2] = 1u;
    }
    if (at.w == 2u || at.w == 4u || at.w == 6u) {
        // Two steps: the product of three words does not fit 64 bits.
        ulong plane = ulong(r[0]) * r[1];
        run = run && plane <= 4194304ul && plane * r[2] <= 4194304ul;
        // `BAREMETAL_TRACE_GATE`: the largest record run (words 0-4: groups, pipeline, record) and
        // stopped (5-9), by groups capped at 2^32 - 1; racing writers may mix two records' words.
        if (trace.x != 0u && (at.z == 0u || at.x < count[0])) {
            ulong all = min(plane, 0xfffffffful) * r[2];
            uint groups = uint(min(all, 0xfffffffful));
            uint base = run ? 0u : 5u;
            if (atomic_fetch_max_explicit(&stats[base], groups, memory_order_relaxed) < groups) {
                atomic_store_explicit(&stats[base + 1u], trace.y, memory_order_relaxed);
                for (uint w = 0; w < 3u; w++) {
                    atomic_store_explicit(&stats[base + 2u + w], r[w], memory_order_relaxed);
                }
            }
        }
    } else if (at.w == 1u) {
        // A rectangle a vertex triple.
        run = run && r[0] <= (3u << 20);
    } else {
        run = run && r[1] <= (1u << 20) && ulong(r[0]) * r[1] <= (1ul << 26);
    }
    if (at.w == 7u) {
        // Indirect 1x conservative triangle-list dilation (`GATE_KIND_DILATE_INDIRECT`):
        //   out[0..3] (+0):  MTLDispatchThreadgroupsIndirectArguments [tg_x, tg_y, tg_z]
        //   out[3]    (+12): 0
        //   out[4..9] (+16): MTLDraw[Indexed]PrimitivesIndirectArguments for MSC object shader
        //   out[9]    (+36): 0
        uint max_prims = trace.z;
        uint prims = r[0] / 3u;
        bool active = run && max_prims > 0u && prims > 0u && r[1] > 0u;
        out[0] = active ? ((prims - 1u) / max_prims + 1u) : 0u;
        out[1] = active ? r[1] : 0u;
        out[2] = active ? 1u : 0u;
        out[3] = 0u;
        for (uint w = 0u; w < 5u; w++) {
            out[4u + w] = (active && w < at.y) ? r[w] : 0u;
        }
        out[9] = 0u;
        return;
    }
    for (uint w = 0; w < at.y; w++) {
        out[w] = run ? r[w] : 0u;
        out[at.y + w] = record[w];
    }
    if (at.w == 1u) {
        // shortcut: an instanced rectangle list draws nothing (the rectangle translation takes the
        // instance for the rectangle); draw its instances when a title is seen to use them.
        out[0] = 4u;
        out[1] = run && r[1] == 1u ? r[0] / 3u : 0u;
        out[2] = 0u;
        out[3] = run ? r[2] / 3u : 0u;
    } else if (at.w == 5u) {
        // An indexed record of one rectangle (indices 0, 1, 2, ...): its instances, one strip each.
        bool one = r[0] >= 3u && r[0] <= 5u && r[2] + r[3] == 0u;
        out[0] = 4u;
        out[1] = run && one ? r[1] : 0u;
        out[2] = 0u;
        out[3] = r[4];
    } else if (at.w == 3u) {
        ulong vertices = ulong(out[0] / 3) * 6;
        ulong first = ulong(out[2]) * 2;
        bool fits = vertices + first <= 0xfffffffful && out[2] % 3 == 0;
        out[0] = fits ? uint(vertices) : 0u;
        out[2] = fits ? uint(first) : 0u;
    }
}
kernel void gate(device const uint *count [[buffer(20)]],
                 device const uint *record [[buffer(21)]],
                 device uint *out [[buffer(22)]],
                 constant uint4 &at [[buffer(23)]],
                 constant uint4 &trace [[buffer(24)]],
                 device atomic_uint *stats [[buffer(25)]]) {
    gate_one(count, record, out, at, trace, stats);
}
// A pass's or barrier-free compute span's records at once, a thread each (`Metal::encode_gates_into`):
// the count word and the record by their GPU addresses, `at`, pipeline and extra scalar, 40 bytes;
// ten words out a record starting at `trace.w`; `trace.z` bounds the grid.
struct GateEntry { device const uint *count; device const uint *record; uint index, words, counted, kind, pipe, extra; };
kernel void gates(constant GateEntry *table [[buffer(20)]],
                  device uint *out [[buffer(22)]],
                  constant uint4 &trace [[buffer(24)]],
                  device atomic_uint *stats [[buffer(25)]],
                  uint3 at [[thread_position_in_grid]]) {
    if (at.x >= trace.z) { return; }
    GateEntry e = table[at.x];
    gate_one(e.count, e.record, out + (trace.w + at.x) * 10u, uint4(e.index, e.words, e.counted, e.kind),
             uint4(trace.x, e.pipe, e.extra, 0u), stats);
}
"#;

/// One indirect record of a render pass ([`Metal::encode_gates`]): its count word and index (if
/// counted), the record, its words, its kind, the trace's name for its pipeline, and an optional
/// per-kind scalar (`max_prims_per_obj_tg` for `GATE_KIND_DILATE_INDIRECT`, else 0).
pub(crate) struct GateRecord<'a> {
    pub(crate) count: Option<(&'a Buffer, *const u8, u32)>,
    pub(crate) record: (&'a Buffer, *const u8),
    pub(crate) words: u32,
    pub(crate) kind: u32,
    pub(crate) pipe: u32,
    pub(crate) extra: u32,
}

/// Bytes between two records' words in what [`Metal::encode_gates`] writes: the five words a
/// record runs at most, then as many for what it asked for.
pub(crate) const GATE_STRIDE: usize = 40;

/// Compiles the `GATE` MSL library once and builds both `"gate"` and `"gates"` compute
/// pipelines eagerly during `Metal::new()` (cached per `MTLDevice::registryID()`).
#[allow(clippy::type_complexity)]
pub(crate) fn precompile_gate(
    dev: &ProtocolObject<dyn MTLDevice>,
) -> (
    Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>,
    Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>,
) {
    type GatePair = (
        Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>,
        Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>,
    );
    static CACHE: std::sync::Mutex<Option<std::collections::HashMap<u64, crate::archive::Sendable<GatePair>>>> =
        std::sync::Mutex::new(None);
    let reg_id = dev.registryID();
    {
        let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(Default::default);
        if let Some(cached) = map.get(&reg_id) {
            return cached.0.clone();
        }
    }
    let build = |name: &str, lib: &Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>| {
        let lib = lib.as_ref().map_err(Clone::clone)?;
        let f = lib
            .newFunctionWithName(&objc2_foundation::NSString::from_str(name))
            .ok_or_else(|| format!("no {name} function"))?;
        dev.newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| e.localizedDescription().to_string())
    };
    let lib = dev
        .newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(GATE), None)
        .map_err(|e| e.localizedDescription().to_string());
    let pair = (build("gate", &lib), build("gates", &lib));
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .insert(reg_id, crate::archive::Sendable(pair.clone()));
    pair
}

impl Metal {
    fn retire_gate_rings(&self, mark: u64) {
        self.gate_ring.borrow_mut().retire_submitted(mark);
        self.gate_table_ring.borrow_mut().retire_submitted(mark);
    }

    fn gate_pipeline(&self) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        self.gate_kernel(&self.gate, "gate")
    }

    fn gate_kernel<'a>(
        &self,
        made: &'a std::cell::OnceCell<Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String>>,
        name: &str,
    ) -> Result<&'a ProtocolObject<dyn MTLComputePipelineState>, String> {
        made
            .get_or_init(|| {
                let lib = self
                    .dev
                    .newLibraryWithSource_options_error(
                        &objc2_foundation::NSString::from_str(GATE),
                        None,
                    )
                    .map_err(|e| e.localizedDescription().to_string())?;
                let f = lib
                    .newFunctionWithName(&objc2_foundation::NSString::from_str(name))
                    .ok_or("no gate function")?;
                self.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    fn inline_fill_pipeline(&self) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        self.inline_fill_pso
            .get_or_init(|| {
                let lib = self
                    .dev
                    .newLibraryWithSource_options_error(
                        &objc2_foundation::NSString::from_str(INLINE_FILL),
                        None,
                    )
                    .map_err(|e| e.localizedDescription().to_string())?;
                let f = lib
                    .newFunctionWithName(&objc2_foundation::NSString::from_str("baremetal_inline_fill"))
                    .ok_or("no inline fill function")?;
                self.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    /// Pack eligible fills into one or more 1..64-thread dispatches on an open compute encoder.
    fn encode_inline_fills(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ops: &[BlitOp<'_, Metal>],
    ) -> Result<(), String> {
        let pso = self.inline_fill_pipeline()?;
        let off = |b: &Buffer, p: *const u8| p as usize - b.base as usize;
        // Flush both Buffer and Texture L1 (`#211` typed buffers + textures) on entry/exit because
        // inline fills replace a separate Blit encoder whose MTLFence flushed both caches.
        let full_scope = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        e.memoryBarrierWithScope(full_scope);
        e.setComputePipelineState(pso);

        #[repr(C)]
        struct InlineBytesArgs {
            offset: u64,
            len: u32,
            pad: u32,
            bytes: [u8; 64],
        }

        let mut i = 0;
        let mut emitted = 0usize;
        while i < ops.len() {
            let BlitOp::Fill { dst, len, value } = &ops[i] else {
                i += 1;
                continue;
            };
            if *len == 0 {
                i += 1;
                continue;
            }
            if emitted > 0 {
                // Concurrent compute encoders do not order overlapping fills without a barrier.
                e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            if self.gate_stats.is_some() {
                let o = off(dst.0, dst.1);
                let note = self.fill_notes.borrow_mut().remove(&(dst.1 as usize)).unwrap_or_default();
                self.cb_fills.borrow_mut().push(format!(
                    "[{note}; inline buffer {:#x} len {:#x} pool {} off {o:#x} n {len} value {value:#x}]",
                    dst.0.base as usize,
                    dst.0.buf.length(),
                    dst.0.pool,
                ));
            }
            let mut args = InlineBytesArgs {
                offset: off(dst.0, dst.1) as u64,
                len: 0,
                pad: 0,
                bytes: [0; 64],
            };
            let mut packed = 0usize;
            let mut j = i;
            while j < ops.len() && packed < INLINE_FILL_MAX_LEN {
                let BlitOp::Fill { dst: d2, len: l2, value: v2 } = &ops[j] else {
                    break;
                };
                if *l2 == 0 {
                    j += 1;
                    continue;
                }
                if !std::ptr::eq(d2.0, dst.0) {
                    break;
                }
                let next_off = off(d2.0, d2.1);
                if next_off != args.offset as usize + packed || packed + *l2 > INLINE_FILL_MAX_LEN {
                    break;
                }
                args.bytes[packed..packed + *l2].fill(*v2);
                packed += *l2;
                j += 1;
            }
            args.len = packed as u32;
            // SAFETY: dst is a live title buffer; args bytes are copied before return.
            unsafe {
                e.setBuffer_offset_atIndex(Some(&dst.0.buf), 0, 0);
                e.setBytes_length_atIndex(
                    NonNull::new((&args as *const InlineBytesArgs).cast_mut().cast()).unwrap(),
                    std::mem::size_of::<InlineBytesArgs>(),
                    1,
                );
            }
            let threads = packed.max(1);
            e.dispatchThreadgroups_threadsPerThreadgroup(size([1, 1, 1]), size([threads, 1, 1]));
            emitted += 1;
            frame_time::count(Metric::Dispatches, 1);
            i = j.max(i + 1);
        }
        e.memoryBarrierWithScope(full_scope);
        Ok(())
    }

    /// Suballocates a slice for `records` gated indirect records (each [`GATE_STRIDE`] bytes)
    /// from the per-frame ring buffer instead of allocating a fresh `MTLBuffer` per pass.
    fn gate_buffer(&self, records: usize) -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, usize), String> {
        let bytes = records.checked_mul(GATE_STRIDE).ok_or("gate buffer overflow")?;
        self.gate_ring.borrow_mut().alloc(&self.dev, bytes, GATE_RING_ALIGN)
    }

    /// Encodes the gate of one counted (`count`: buffer, address, index), rectangle-list (`kind` 1)
    /// or dispatch or mesh dispatch (`kind` 2) record (`words` long at `record`) into `e`: its
    /// words go to `out` ([`Self::gate_buffer`]) at `out_at`, where the indirect command reads them.
    /// A compute pass's records are gated one by one, each just before its dispatch (an earlier
    /// dispatch of the pass may write a later one's record); a render pass's, all at once
    /// ([`Self::encode_gates`]).
    #[allow(clippy::too_many_arguments)]
    fn encode_gate(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        count: Option<(&Buffer, *const u8, u32)>,
        record: (&Buffer, *const u8),
        words: u32,
        kind: u32,
        set_on_queue: bool,
        pipe: u32,
        out: (&ProtocolObject<dyn MTLBuffer>, usize),
    ) -> Result<(), String> {
        crate::encode_parallel::encode_gate_core(
            self.gate_pipeline()?,
            self.gate_stats.as_ref().map(|(b, _)| &**b),
            e,
            count,
            record,
            words,
            kind,
            set_on_queue,
            pipe,
            out,
            || self.count(|c| c.use_resource += 1),
            || {
                self.gate_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            },
        )
    }

    fn encode_gates(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        records: &[GateRecord<'_>],
        set_on_queue: bool,
    ) -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, usize), String> {
        let (out, base_off) = self.gate_buffer(records.len())?;
        self.encode_gates_into(e, records, set_on_queue, (&out, base_off, 0), None, false)?;
        Ok((out, base_off))
    }

    fn encode_gates_into(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        records: &[GateRecord<'_>],
        set_on_queue: bool,
        out: (&ProtocolObject<dyn MTLBuffer>, usize, usize),
        pre_scope: Option<MTLBarrierScope>,
        post_barrier: bool,
    ) -> Result<(), String> {
        let mut table = self.gate_table_scratch.borrow_mut();
        let mut used = self.gate_used_scratch.borrow_mut();
        let mut ring = self.gate_table_ring.borrow_mut();
        crate::encode_parallel::encode_gates_core(
            &self.dev,
            self.gate_kernel(&self.gates, "gates")?,
            self.gate_stats.as_ref().map(|(b, _)| &**b),
            &mut table,
            &mut used,
            &mut ring,
            e,
            records,
            set_on_queue,
            encode_dedup(),
            out,
            pre_scope,
            post_barrier,
            || self.count(|c| c.use_resource += 1),
            || {
                self.gate_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            },
        )
    }

    /// Selects the `MTLBarrierScope` (and whether `Mode::Verify` would narrow it) for a single
    /// compute dispatch barrier, allowing buffer-only synthetic barriers to narrow to
    /// `MTLBarrierScope::Buffers` even in passes that also bind read-only textures.
    fn compute_barrier_scope(
        mode: compute_barriers::Mode,
        enabled: bool,
        pass_buffer_only: bool,
        barrier_before: bool,
        buffer_only_synthetic: bool,
    ) -> Option<(MTLBarrierScope, bool)> {
        if !enabled || !barrier_before {
            return None;
        }
        let narrow_buffers = pass_buffer_only || buffer_only_synthetic;
        match mode {
            compute_barriers::Mode::Off => {
                Some((MTLBarrierScope::Buffers | MTLBarrierScope::Textures, false))
            }
            compute_barriers::Mode::Narrow => Some((
                if narrow_buffers {
                    MTLBarrierScope::Buffers
                } else {
                    MTLBarrierScope::Buffers | MTLBarrierScope::Textures
                },
                false,
            )),
            compute_barriers::Mode::Verify => Some((
                MTLBarrierScope::Buffers | MTLBarrierScope::Textures,
                narrow_buffers,
            )),
        }
    }

    pub(crate) fn encode_compute(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        dispatches: &[crate::backend::Dispatch<'_, Metal>],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
        mut guest: Vec<guest::Pending>,
    ) -> Result<(), String> {
        if self.pass_timing.as_ref().is_some_and(|t| t.split_compute())
            && self.samples.borrow().is_some()
        {
            let runs = crate::pass_timing::contiguous_active_runs(
                dispatches,
                |d| d.indirect.is_some() || !d.groups.contains(&0),
                |d| Retained::as_ptr(&d.pipeline.0) as *const u8 as usize,
            );
            if runs.len() > 1 {
                for (idx, range) in runs.into_iter().enumerate() {
                    if idx > 0
                        && let Some(o) = order
                    {
                        o.barrier();
                    }
                    let run_guest = std::mem::take(&mut guest);
                    self.encode_compute_ex(
                        cb,
                        &dispatches[range],
                        set_on_queue,
                        order,
                        attached_heaps,
                        run_guest,
                        None,
                    )?;
                }
                return Ok(());
            }
        }
        self.encode_compute_ex(cb, dispatches, set_on_queue, order, attached_heaps, guest, None)
    }

    /// One compute encoder for `Compute` + eligible fill-only `Blit` + `Compute`… runs.
    fn encode_compute_inline_run(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        passes: &[Pass<'_, Metal>],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
        mut guest: Vec<guest::Pending>,
    ) -> Result<(), String> {
        let concurrent = concurrent_compute();
        let dispatch_type = if concurrent {
            MTLDispatchType::Concurrent
        } else {
            MTLDispatchType::Serial
        };
        for pass in passes {
            if let Pass::Compute(dispatches) = pass
                && dispatches.iter().any(|d| d.pipeline.3)
            {
                self.encode_hw_rt_build_wait(cb);
                break;
            }
        }
        let e = Encoding(
            cb.computeCommandEncoderWithDispatchType(dispatch_type)
                .ok_or("no compute encoder")?,
        );
        #[cfg(test)]
        {
            let (c, b) = self.test_encode_counts.get();
            self.test_encode_counts.set((c + 1, b));
        }
        if let Some(o) = order {
            o.wait_compute(&e);
        }
        for pass in passes {
            match pass {
                Pass::Compute(dispatches) => {
                    let g = std::mem::take(&mut guest);
                    self.encode_compute_ex(
                        cb,
                        dispatches,
                        set_on_queue,
                        order,
                        attached_heaps,
                        g,
                        Some(&e),
                    )?;
                }
                Pass::Blit(ops) => self.encode_inline_fills(&e, ops)?,
                _ => return Err("inline fill run met a non-compute/blit pass".into()),
            }
        }
        if let Some(o) = order {
            o.update_compute(&e);
        }
        if self.trace_fails {
            e.setLabel(Some(&self.cap_label(format!(
                "compute+inline_fills: {} passes",
                passes.len()
            ))));
        }
        e.end();
        Ok(())
    }

    /// `shared`: encode into an already-open compute encoder (inline-fill runs); skip open/wait/update/end.
    pub(crate) fn encode_compute_ex(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        dispatches: &[crate::backend::Dispatch<'_, Metal>],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
        guest: Vec<guest::Pending>,
        shared: Option<&ProtocolObject<dyn MTLComputeCommandEncoder>>,
    ) -> Result<(), String> {
        let batch_gates = compute_batch_gates();
        let concurrent = concurrent_compute();
        let buffer_barriers = compute_buffer_barriers(concurrent);
        let dispatch_type = if concurrent {
            MTLDispatchType::Concurrent
        } else {
            MTLDispatchType::Serial
        };
        let runs = |d: &crate::backend::Dispatch<'_, Metal>| {
            d.indirect.is_some() || !d.groups.contains(&0)
        };
        let barriers_enabled = batch_gates || concurrent;
        let mut planned =
            compute_hazards::plan_pass(self, dispatches, buffer_barriers, barriers_enabled);
        if planned.active.is_empty() {
            return Ok(());
        }
        use compute_barriers::{ComputeBarriers, Mode};
        let mode = narrow_barriers_mode();
        if !planned.title_dep_planned && barriers_enabled {
            compute_dependencies::plan(self, &mut planned.active);
        }
        let active = &planned.active;
        // Cross-queue: AS builds land on `build_queue`; wait before opening the HW-RT encoder.
        if shared.is_none() && active.iter().any(|(d, _)| d.pipeline.3) {
            self.encode_hw_rt_build_wait(cb);
        }
        let pass_buffer_only = barriers_enabled
            && !matches!(mode, Mode::Off)
            && active.iter().all(|(d, _)| !d.heap_access.writes_textures);
        let barriers = ComputeBarriers::new(mode, active, barriers_enabled);
        let timed = shared.is_none().then(|| self.samples.borrow_mut().as_mut().and_then(|s| {
            let ids = crate::pass_timing::tally(active.iter().map(|(d, _)| Retained::as_ptr(&d.pipeline.0) as *const u8 as usize));
            let pipes: Vec<_> = ids.into_iter().map(|(k, n)| (self.pipe_name(k), n)).collect();
            s.compute(crate::pass_timing::key("compute", "dispatches", active.len(), &pipes), dispatch_type)
        })).flatten();
        let owned = if shared.is_some() {
            None
        } else {
            let enc = Encoding(
                match &timed {
                    Some(d) => cb.computeCommandEncoderWithDescriptor(d),
                    None => cb.computeCommandEncoderWithDispatchType(dispatch_type),
                }
                .ok_or("no compute encoder")?,
            );
            #[cfg(test)]
            {
                let (c, b) = self.test_encode_counts.get();
                self.test_encode_counts.set((c + 1, b));
            }
            if let Some(o) = order {
                o.wait_compute(&enc);
            }
            Some(enc)
        };
        let e: &ProtocolObject<dyn MTLComputeCommandEncoder> =
            owned.as_deref().unwrap_or_else(|| shared.expect("shared or owned compute encoder"));
        if !guest.is_empty() {
            self.encode_guest_dispatches(cb, e, guest)?;
            e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        if !self.residency_sets {
            self.use_heaps_encoder(
                active
                    .iter()
                    .map(|(d, _)| (&d.heaps, d.heap_access, STAGE_BIT_VERTEX)),
                false,
                |slice, usage, _| {
                    if let Some(ptr) = NonNull::new(slice.as_ptr().cast_mut()) {
                        // SAFETY: `slice` holds live non-null `MTLResource` pointers retained by `Heap`.
                        unsafe { e.useResources_count_usage(ptr, slice.len(), usage) };
                    }
                },
            );
        }
        // Every indirect record goes through the gate: the count buffer's limit, and the most
        // groups a record may ask for. Their words share one ring-suballocated buffer slice.
        let records = active.iter().filter(|(d, _)| d.indirect.is_some()).count();
        let gate_out = if records > 0 { Some(self.gate_buffer(records)?) } else { None };
        encode_compute_dispatches_into(
            e,
            &planned,
            &barriers,
            mode,
            barriers_enabled,
            pass_buffer_only,
            compute_wave_narrow(),
            batch_gates,
            set_on_queue,
            encode_dedup(),
            Some(self),
            None,
            gate_out.as_ref().map(|(g, off)| (&**g, *off)),
            |op| match op {
                ComputeGateOp::Batch(recs, out) => {
                    self.encode_gates_into(e, recs, set_on_queue, out, None, true)
                }
                ComputeGateOp::Single(count, rec, pipe, out) => {
                    self.encode_gate(e, count, rec, 3, 2, set_on_queue, pipe, out)
                }
            },
            |heaps| {
                for h in [heaps.resource, heaps.sampler].into_iter().flatten() {
                    self.use_heap_cb(h, attached_heaps, |set| cb.useResidencySet(set));
                }
            },
            || self.count(|c| c.use_resource += 1),
            |pso_key, d, gated| {
                if let (true, Some((g, at))) = (self.trace_fails, gated) {
                    let name = self.pipe_names.borrow().get(&pso_key).cloned().unwrap_or_else(|| format!("{pso_key:#x}"));
                    self.trace_args.borrow_mut().push((name, g.contents().as_ptr() as usize + at, 3));
                }
                if self.gate_stats.is_some() {
                    self.cb_pipes.borrow_mut().push((pso_key as u32, if d.indirect.is_some() { [0; 3] } else { d.groups.map(|g| g as u32) }));
                }
            },
        )?;
        if shared.is_none() {
            if let Some(o) = order {
                o.update_compute(e);
            }
            if self.trace_fails {
                let names = self.pipe_names.borrow();
                let mut l = String::from("compute: ");
                for d in dispatches.iter().filter(|d| runs(d)) {
                    let k = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
                    match names.get(&k) {
                        Some(n) => l.push_str(n),
                        None => l.push_str(&format!("{k:#x}")),
                    }
                    match d.indirect {
                        // The record as title memory holds it now: what earlier command buffers
                        // left there, not what this one's earlier passes will write.
                        Some((_, title)) => {
                            // SAFETY: the caller resolved three words at `title` inside the live buffer.
                            let w: [u32; 3] = unsafe { title.cast::<[u32; 3]>().read_unaligned() };
                            l.push_str(&format!(" indirect{w:?}; "));
                        }
                        None => l.push_str(&format!(" {}x{}x{}; ", d.groups[0], d.groups[1], d.groups[2])),
                    }
                }
                e.setLabel(Some(&self.cap_label(l)));
            }
            drop(owned);
        }
        Ok(())
    }

    fn encode_color_clear_rects(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &Texture,
        color: [f64; 4],
        rects: &[ClearRect],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
    ) -> Result<(), String> {
        let clip = |p, limit| usize::try_from(p).unwrap_or_default().min(limit);
        let (width, height) = (target.tex.width(), target.tex.height());
        let regions: Vec<_> = rects
            .iter()
            .filter_map(|r| {
                let (left, right) = (clip(r.left, width), clip(r.right, width));
                let (top, bottom) = (clip(r.top, height), clip(r.bottom, height));
                (left < right && top < bottom).then(|| ([left, top, 0], [right - left, bottom - top, 1]))
            })
            .collect();
        if regions.is_empty() {
            return Ok(());
        }
        if !matches!(target.tex.textureType(), MTLTextureType::Type2D | MTLTextureType::Type2DArray)
            || target.tex.sampleCount() != 1
        {
            return Err("rectangular color clear requires a single-sampled 2D color target".into());
        }
        if target.format.is_depth() {
            return Err("rectangular color clear requires a color format".into());
        }

        // Use Metal's clear conversion in the view format, including sRGB and integer targets.
        // Cache private scratch textures by `(pixel_format, next_pow2(w), next_pow2(h))` so
        // repeated rectangular clears never allocate fresh MTLTextures per pass.
        let (max_width, max_height) = regions.iter().fold((0, 0), |(w, h), (_, size)| {
            (w.max(size[0]), h.max(size[1]))
        });
        let pf = target.meta.mtl_format;
        let scratch_w = max_width.next_power_of_two();
        let scratch_h = max_height.next_power_of_two();
        let cache_key = (pf.0, scratch_w, scratch_h);
        {
            let mut cache = self.clear_rect_scratch.borrow_mut();
            if !cache.contains_key(&cache_key) {
                let td = MTLTextureDescriptor::new();
                td.setPixelFormat(pf);
                td.setStorageMode(MTLStorageMode::Private);
                self.apply_texture_hazard(&td);
                td.setUsage(MTLTextureUsage::RenderTarget);
                // SAFETY: these nonzero power-of-two dimensions fit the selected view.
                unsafe {
                    td.setWidth(scratch_w);
                    td.setHeight(scratch_h);
                }
                let scratch_tex = self.dev.newTextureWithDescriptor(&td).ok_or("no rectangular clear texture")?;
                let scratch_root = Retained::as_ptr(&scratch_tex) as *const u8 as usize;
                let scratch_meta = TextureMeta::of(&scratch_tex);
                let made = Texture {
                    tex: scratch_tex,
                    gpu_id: 0,
                    root_ptr: scratch_root,
                    can_write: false,
                    format: target.format,
                    meta: scratch_meta,
                    alive: crate::metal::Alive::inert(),
                    target_layers: 1,
                    present_view: Default::default(),
                    views: Default::default(),
                };
                if cache.len() >= CLEAR_SCRATCH_CAP {
                    cache.clear();
                }
                cache.insert(cache_key, made);
            }
        }
        let cache = self.clear_rect_scratch.borrow();
        let scratch = cache.get(&cache_key).expect("scratch texture cached");
        self.encode_render(
            cb,
            &RenderPass {
                color: vec![ColorTarget { texture: scratch, clear: Some(color) }],
                depth: None,
                draws: vec![],
                barrier_before: true,
                discard_color_mask: 0,
                discard_depth: false,
            },
            set_on_queue,
            order,
            attached_heaps,
        )?;
        let copies: Vec<_> = regions
            .into_iter()
            .flat_map(|(dst_origin, size)| {
                (0..target.target_layers).map(move |layer| BlitOp::CopyTexture {
                    src: scratch,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0, 0, 0],
                    size,
                    dst: target,
                    dst_mip: 0,
                    dst_slice: layer,
                    dst_origin,
                })
            })
            .collect();
        self.encode_blit(cb, &copies, order)
    }

    #[allow(dead_code)]
    fn encode_render(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        rp: &RenderPass<'_, Metal>,
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
    ) -> Result<(), String> {
        self.encode_render_with_elide(
            cb,
            rp,
            set_on_queue,
            order,
            attached_heaps,
            store_elide::StoreElide::default(),
        )
    }

    fn encode_render_with_elide(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        rp: &RenderPass<'_, Metal>,
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
        elide: store_elide::StoreElide,
    ) -> Result<(), String> {
        if rp.draws.iter().any(|d| d.pipeline.uses_hw_rt) {
            self.encode_hw_rt_build_wait(cb);
        }
        let Some((desc, rt_size, targetless)) = prepare_render_pass_desc(&self.dev, rp, true)? else {
            return Ok(());
        };
        let kill_color_mask = elide.color_mask();
        if kill_color_mask != 0 || elide.depth || elide.stencil {
            parallel_submit::apply_adjacent_clear_dontcare_stores(
                &desc,
                rp,
                kill_color_mask,
                elide.depth,
                elide.stencil,
            );
        }
        let (gates, records) = collect_render_gate_records(rp, Some(rt_size));
        let (gated, gate_fence) = if records.is_empty() {
            (None, None)
        } else {
            let timed = self.samples.borrow_mut().as_mut().and_then(|s| {
                s.compute(
                    crate::pass_timing::key("gates", "records", records.len(), &[]),
                    MTLDispatchType::Serial,
                )
            });
            let c = Encoding(
                match &timed {
                    Some(d) => cb.computeCommandEncoderWithDescriptor(d),
                    None => cb.computeCommandEncoder(),
                }
                .ok_or("no compute encoder")?,
            );
            if let Some(o) = order {
                o.wait_compute(&c);
            }
            let (g, base_off) = self.encode_gates(&c, &records, set_on_queue)?;
            if self.trace_fails {
                let at = g.contents().as_ptr() as usize + base_off;
                let mut args = self.trace_args.borrow_mut();
                for (draw, r) in gates.iter().enumerate().filter_map(|(k, g)| g.map(|_| k)).zip(&records) {
                    if r.kind == crate::conservative_dilate::GATE_KIND_DILATE_INDIRECT {
                        continue;
                    }
                    let name = format!("{} {draw}", if r.kind == 2 || r.kind == 4 { "mesh draw" } else { "draw" });
                    args.push((name, at + gates[draw].unwrap_or(0), r.words as usize));
                }
            }
            let gf = finish_gate_compute_fence(&c, order);
            c.end();
            (Some((g, base_off)), gf)
        };
        if let Some(s) = self.samples.borrow_mut().as_mut() {
            let ids = crate::pass_timing::tally(rp.draws.iter().map(|d| Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize));
            let pipes: Vec<_> = ids.into_iter().map(|(k, n)| (self.pipe_name(k), n)).collect();
            s.render(&desc, crate::pass_timing::key("render", "draws", rp.draws.len(), &pipes));
        }
        let gated_ref = gated.as_ref().map(|(g, off)| (&**g, *off));
        if self.residency_sets
            && !self.trace_fails
            && self.pass_timing.is_none()
            && self.gate_stats.is_none()
            && rp.draws.len() >= crate::encode_parallel::parallel_render_min_draws()
        {
            return self.encode_render_parallel_on_coordinator(
                cb,
                rp,
                &desc,
                &gates,
                gated_ref,
                gate_fence.as_deref(),
                rt_size,
                targetless,
                set_on_queue,
                order,
                attached_heaps,
            );
        }
        let e = Encoding(cb.renderCommandEncoderWithDescriptor(&desc).ok_or_else(|| {
            render_encoder_error(rp)
        })?);
        if let Some(o) = order {
            o.wait_render(&e, render_allows_rr_frag_wait(rp));
        }
        if let Some(f) = &gate_fence {
            e.waitForFence_beforeStages(f, MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh);
        }
        // The draws that run, with the stage bit that reads their heaps before the pixel shader.
        let active_draw = |d: &Draw<'_, Metal>| {
            let first_bit = match (d.pipeline.mesh.is_some(), d.call) {
                (true, DrawCall::Mesh { .. }) => STAGE_BIT_MESH,
                (false, DrawCall::Arrays { .. } | DrawCall::Indexed { .. } | DrawCall::Rects | DrawCall::InstancedRect) => {
                    if d.pipeline.conservative_dilate.is_some() {
                        STAGE_BIT_VERTEX | STAGE_BIT_MESH
                    } else {
                        STAGE_BIT_VERTEX
                    }
                }
                _ => return None,
            };
            if d.pipeline.targetless != targetless || (d.indirect.is_none() && empty_draw(&d.call)) {
                return None;
            }
            if matches!(d.state.viewport, Some(v) if v.width <= 0.0 || v.height <= 0.0) {
                return None;
            }
            let (tw, th) = rt_size;
            if let Some([l, t, r, b]) = d.state.scissor {
                let [l, t, r, b] = clamped_scissor([l, t, r, b], rt_size);
                if r <= l || b <= t {
                    return None;
                }
            } else if tw == 0 || th == 0 {
                return None;
            }
            Some(first_bit)
        };
        if !self.residency_sets {
            self.use_heaps_encoder(
                rp.draws
                    .iter()
                    .filter_map(|d| active_draw(d).map(|fb| (&d.heaps, d.heap_access, fb))),
                true,
                |slice, usage, stage_bits| {
                    if let Some(ptr) = NonNull::new(slice.as_ptr().cast_mut()) {
                        let stages = render_stages(stage_bits);
                        // SAFETY: `slice` holds live non-null `MTLResource` pointers retained by `Heap`.
                        unsafe { e.useResources_count_usage_stages(ptr, slice.len(), usage, stages) };
                    }
                },
            );
        }
        let targetless_1x = targetless && desc.defaultRasterSampleCount() == 1;
        encode_render_draws_slice(
            &e,
            &rp.draws,
            &gates,
            gated_ref,
            &self.default_depth,
            rt_size,
            targetless,
            targetless_1x,
            set_on_queue,
            encode_dedup(),
            Some(self),
            |heaps| {
                for h in [heaps.resource, heaps.sampler].into_iter().flatten() {
                    self.use_heap_cb(h, attached_heaps, |set| cb.useResidencySet(set));
                }
            },
            || self.count(|c| c.use_resource += 1),
        )?;
        if let Some(o) = order {
            o.update_render(&e);
            if parallel_submit::render_pass_writes_uav(rp) {
                // UAV writes (e.g. vertex/indirect buffers) must block subsequent VS/OS/MS stages.
                o.mark_wave_non_render();
            }
        }
        if self.trace_fails {
            // Each distinct pipeline once, with its draw count: names the pass's shaders.
            let names = self.pipe_names.borrow();
            let mut seen: Vec<(usize, usize)> = Vec::new();
            for d in &rp.draws {
                let k = Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize;
                match seen.iter_mut().find(|(p, _)| *p == k) {
                    Some((_, n)) => *n += 1,
                    None => seen.push((k, 1)),
                }
            }
            let mut l = format!("render: {} draws", rp.draws.len());
            for (k, n) in seen {
                match names.get(&k) {
                    Some(name) => l.push_str(&format!("; {name} x{n}")),
                    None => l.push_str(&format!("; {k:#x} x{n}")),
                }
            }
            drop(names);
            e.setLabel(Some(&self.cap_label(l)));
        }
        e.end();
        Ok(())
    }
}

fn fence_on_barrier() -> bool {
    static FENCE_ON_BARRIER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FENCE_ON_BARRIER.get_or_init(|| {
        std::env::var("BAREMETAL_FENCE_ON_BARRIER").as_deref() == Ok("1")
            || baremetal_core::switches::HAZARD_UNTRACKED.on()
    })
}

/// Env-latched buffer options for workers that lack a `Metal` (matches `Metal::buffer_options`).
fn device_buffer_options(storage: MTLResourceOptions) -> MTLResourceOptions {
    if baremetal_core::switch_on!(baremetal_core::switches::HAZARD_UNTRACKED) {
        storage | MTLResourceOptions::HazardTrackingModeUntracked
    } else {
        storage
    }
}

fn compute_batch_gates() -> bool {
    static BATCH_GATES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BATCH_GATES.get_or_init(|| {
        std::env::var("BAREMETAL_COMPUTE_BATCH_GATES").as_deref() != Ok("0")
    })
}

fn concurrent_compute() -> bool {
    static CONCURRENT_COMPUTE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CONCURRENT_COMPUTE.get_or_init(|| {
        std::env::var("BAREMETAL_CONCURRENT_COMPUTE").as_deref() != Ok("0")
    })
}

fn compute_buffer_barriers(concurrent: bool) -> bool {
    static BUFFER_BARRIERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    concurrent
        && *BUFFER_BARRIERS.get_or_init(|| baremetal_core::switches::COMPUTE_BUFFER_BARRIERS.on())
}

fn narrow_barriers_mode() -> compute_barriers::Mode {
    use compute_barriers::Mode;
    static NARROW_BARRIERS: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *NARROW_BARRIERS.get_or_init(|| {
        match baremetal_core::switches::COMPUTE_NARROW_BARRIERS.value().as_str() {
            "1" => Mode::Narrow,
            "verify" => Mode::Verify,
            _ => Mode::Off,
        }
    })
}

fn compute_wave_narrow() -> bool {
    compute_barriers::wave_narrow_enabled()
}

fn render_encoder_error(rp: &RenderPass<'_, Metal>) -> String {
    let size = |t: &ProtocolObject<dyn MTLTexture>| {
        format!("{}x{} fmt {}", t.width(), t.height(), t.pixelFormat().0)
    };
    let color: Vec<String> = rp.color.iter().map(|c| size(&c.texture.tex)).collect();
    let depth = rp.depth.as_ref().map(|d| size(&d.texture.tex));
    format!(
        "no render encoder: {} colour {color:?}, depth {depth:?}, {} draws",
        rp.color.len(),
        rp.draws.len()
    )
}

fn bind_root_compute_into(
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    root: &RootArgs,
    heaps: &Heaps<'_, Metal>,
    statics: Option<&StaticSamplers>,
    metal: Option<&Metal>,
    rt_vrt1: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    uses_hw_rt: bool,
    tlas_root_offset: Option<u32>,
    bound_heaps: &mut [Option<usize>; 2],
    bound_static: &mut Option<usize>,
    held: &mut Held,
) {
    let hw_rt = uses_hw_rt.then_some(tlas_root_offset).flatten();
    if let (Some(offset), Some(metal)) = (hw_rt, metal) {
        // HW-RT always rebuilds bytes so the IR AS heap index lands before setBytes.
        StaticSamplers::with_args(statics, &root.0, |root| {
            with_root_mut_scratch(root, offset as usize + 4, |scratch| {
                metal.use_hw_rt_tlas_compute(e, heaps.resource, scratch, offset, held);
                if !scratch.is_empty() {
                    // SAFETY: setBytes copies `root` (at most 4 KiB) before returning.
                    unsafe {
                        e.setBytes_length_atIndex(
                            NonNull::new(scratch.as_ptr().cast_mut().cast()).unwrap(),
                            scratch.len(),
                            ARGUMENT_BUFFER,
                        )
                    };
                }
            });
        });
    } else if let (Some(offset), Some((headers, ring_idx))) = (hw_rt, rt_vrt1) {
        // Parallel worker path: coordinator already populated reserved heap slots & CB residency.
        StaticSamplers::with_args(statics, &root.0, |root| {
            with_root_mut_scratch(root, offset as usize + 4, |scratch| {
                if let Some(heap) = heaps.resource {
                    let base_slot = heap.count()
                        + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING)
                            * crate::bvh_metal::VRT1_HEADER_COUNT;
                    let off = offset as usize;
                    scratch[off..off + 4].copy_from_slice(&(base_slot as u32).to_le_bytes());
                }
                let h_res = ProtocolObject::from_ref(headers);
                if held.use_changed(h_res, MTLResourceUsage::Read.0, 0) {
                    e.useResource_usage(h_res, MTLResourceUsage::Read);
                }
                if !scratch.is_empty() {
                    // SAFETY: setBytes copies `root` (at most 4 KiB) before returning.
                    unsafe {
                        e.setBytes_length_atIndex(
                            NonNull::new(scratch.as_ptr().cast_mut().cast()).unwrap(),
                            scratch.len(),
                            ARGUMENT_BUFFER,
                        )
                    };
                }
            });
        });
    } else {
        StaticSamplers::with_args(statics, &root.0, |root| {
            if !root.is_empty() && held.args_changed(0, root) {
                // SAFETY: setBytes copies `root` (at most 4 KiB) before returning.
                unsafe {
                    e.setBytes_length_atIndex(
                        NonNull::new(root.as_ptr().cast_mut().cast()).unwrap(),
                        root.len(),
                        ARGUMENT_BUFFER,
                    )
                };
            }
        });
    }
    if let Some(t) = StaticSamplers::table(statics) {
        let need = if held.on {
            held.use_changed(t, MTLResourceUsage::Read.0, 0)
        } else {
            let key = t as *const ProtocolObject<dyn MTLResource> as usize;
            set_if_changed(bound_static, key)
        };
        if need {
            e.useResource_usage(t, MTLResourceUsage::Read);
        }
    }
    for (i, (h, slot)) in [
        (heaps.resource, HEAP_SLOT[0]),
        (heaps.sampler, HEAP_SLOT[1]),
    ]
    .into_iter()
    .enumerate()
    {
        if let Some(h) = h {
            let key = Retained::as_ptr(h.buf()) as *const u8 as usize;
            if bound_heaps[i] != Some(key) {
                // SAFETY: a live buffer at an in-range slot.
                unsafe { e.setBuffer_offset_atIndex(Some(h.buf()), 0, slot) };
                bound_heaps[i] = Some(key);
            }
        }
    }
}

fn bind_root_render_into(
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    d: &Draw<'_, Metal>,
    sent: &mut SentRender,
    metal: Option<&Metal>,
    dilate: bool,
) {
    let (root, heaps, pipeline) = (&d.root, &d.heaps, d.pipeline);
    let mesh = pipeline.mesh.as_ref();
    let fragment = d.fragment_root.as_ref().unwrap_or(root);
    let object = d.object_root.as_ref().unwrap_or(root);
    let (vs, ps, os) = (
        pipeline.vs_static.as_ref(),
        pipeline.ps_static.as_ref(),
        pipeline.object_static.as_ref(),
    );
    StaticSamplers::with_args(vs, &root.0, |root| {
        let arg_slot = if dilate {
            2
        } else {
            usize::from(mesh.is_some())
        };
        if !root.is_empty() && sent.held.args_changed(arg_slot, root) {
            let p = NonNull::new(root.as_ptr().cast_mut().cast()).unwrap();
            // SAFETY: setBytes copies the bytes before returning.
            unsafe {
                if dilate {
                    e.setObjectBytes_length_atIndex(p, root.len(), ARGUMENT_BUFFER);
                } else if mesh.is_some() {
                    e.setMeshBytes_length_atIndex(p, root.len(), ARGUMENT_BUFFER);
                } else {
                    e.setVertexBytes_length_atIndex(p, root.len(), ARGUMENT_BUFFER);
                }
            }
        }
    });
    if !dilate && mesh.is_some_and(|m| m.object) {
        StaticSamplers::with_args(os, &object.0, |object| {
            if !object.is_empty() && sent.held.args_changed(2, object) {
                // SAFETY: setBytes copies the bytes before returning.
                unsafe {
                    e.setObjectBytes_length_atIndex(
                        NonNull::new(object.as_ptr().cast_mut().cast()).unwrap(),
                        object.len(),
                        ARGUMENT_BUFFER,
                    );
                }
            }
        });
    }
    StaticSamplers::with_args(ps, &fragment.0, |fragment| {
        if !fragment.is_empty() && sent.held.args_changed(3, fragment) {
            let p = NonNull::new(fragment.as_ptr().cast_mut().cast()).unwrap();
            // SAFETY: setBytes copies the bytes before returning.
            unsafe { e.setFragmentBytes_length_atIndex(p, fragment.len(), ARGUMENT_BUFFER) };
        }
    });
    for (t, stage) in [
        (
            vs,
            if dilate {
                MTLRenderStages::Object
            } else if mesh.is_some() {
                MTLRenderStages::Mesh
            } else {
                MTLRenderStages::Vertex
            },
        ),
        (os, MTLRenderStages::Object),
        (ps, MTLRenderStages::Fragment),
    ] {
        if let Some(t) = StaticSamplers::table(t)
            && sent.held.use_changed(t, MTLResourceUsage::Read.0, stage.0)
        {
            e.useResource_usage_stages(t, MTLResourceUsage::Read, stage);
        }
    }
    // The stages a heap went to: vertex (0), mesh (1), mesh+object (2), or dilate object (3).
    let stages = if dilate {
        3
    } else {
        mesh.map_or(0, |m| 1 + u8::from(m.object))
    };
    for ((h, slot), bound) in [
        (heaps.resource, HEAP_SLOT[0]),
        (heaps.sampler, HEAP_SLOT[1]),
    ]
    .into_iter()
    .zip(&mut sent.bound_heaps)
    {
        if let Some(h) = h
            && set_if_changed(bound, (Retained::as_ptr(h.buf()) as *const u8 as usize, stages))
        {
            // SAFETY: a live buffer at an in-range slot.
            unsafe {
                if dilate {
                    e.setObjectBuffer_offset_atIndex(Some(h.buf()), 0, slot);
                } else if let Some(m) = mesh {
                    e.setMeshBuffer_offset_atIndex(Some(h.buf()), 0, slot);
                    if m.object {
                        e.setObjectBuffer_offset_atIndex(Some(h.buf()), 0, slot);
                    }
                } else {
                    e.setVertexBuffer_offset_atIndex(Some(h.buf()), 0, slot);
                }
                e.setFragmentBuffer_offset_atIndex(Some(h.buf()), 0, slot);
            }
        }
    }
    if pipeline.uses_hw_rt
        && let Some(offset) = pipeline.tlas_root_offset
        && let Some(metal) = metal
    {
        let stages = (if dilate { MTLRenderStages::Object } else { producer_stages(mesh) }) | MTLRenderStages::Fragment;
        let patch_min = offset as usize + 4;
        if metal.residency_sets
            && let Some((headers, ring_idx, header_vas)) = metal.hw_rt_vrt1_bind_headers_only()
        {
            with_root_mut_scratch(&fragment.0, patch_min, |scratch| {
                if metal
                    .patch_hw_rt_vrt1_headers(heaps.resource, scratch, offset, ring_idx, &header_vas)
                    .is_some()
                    && !scratch.is_empty()
                {
                    // SAFETY: setBytes copies before returning.
                    unsafe {
                        e.setFragmentBytes_length_atIndex(
                            NonNull::new(scratch.as_ptr().cast_mut().cast()).unwrap(),
                            scratch.len(),
                            ARGUMENT_BUFFER,
                        );
                    }
                }
            });
            // `rt_residency_set` on the CB already covers headers, TLASes, and all BLAS children;
            // keep `headers` read-used once for safety in case `encode_hw_rt_build_wait` wasn't called.
            let r = ProtocolObject::from_ref(&*headers);
            if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
            }
        } else if let Some((tlases, children, headers, ring_idx, header_vas)) = metal.hw_rt_vrt1_bind()
        {
            with_root_mut_scratch(&fragment.0, patch_min, |scratch| {
                if metal
                    .patch_hw_rt_vrt1_headers(heaps.resource, scratch, offset, ring_idx, &header_vas)
                    .is_some()
                    && !scratch.is_empty()
                {
                    // SAFETY: setBytes copies before returning.
                    unsafe {
                        e.setFragmentBytes_length_atIndex(
                            NonNull::new(scratch.as_ptr().cast_mut().cast()).unwrap(),
                            scratch.len(),
                            ARGUMENT_BUFFER,
                        );
                    }
                }
            });
            let r = ProtocolObject::from_ref(&*headers);
            if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
            }
            for tlas in &tlases {
                let r = ProtocolObject::from_ref(&**tlas);
                if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                    e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
                }
            }
            for child in &children {
                let r = ProtocolObject::from_ref(&**child);
                if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                    e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
                }
            }
        } else if let Some((tlas, children, header, header_va)) = metal.hw_rt_tlas_bind() {
            with_root_mut_scratch(&fragment.0, patch_min, |scratch| {
                if metal
                    .patch_hw_rt_ir_header(heaps.resource, scratch, offset, header_va)
                    .is_some()
                    && !scratch.is_empty()
                {
                    // SAFETY: setBytes copies before returning.
                    unsafe {
                        e.setFragmentBytes_length_atIndex(
                            NonNull::new(scratch.as_ptr().cast_mut().cast()).unwrap(),
                            scratch.len(),
                            ARGUMENT_BUFFER,
                        );
                    }
                }
            });
            let r = ProtocolObject::from_ref(&*header);
            if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
            }
            let r = ProtocolObject::from_ref(&*tlas);
            if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
            }
            for child in &children {
                let r = ProtocolObject::from_ref(&**child);
                if sent.held.use_changed(r, MTLResourceUsage::Read.0, stages.0) {
                    e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
                }
            }
        }
    }
}

/// One `useResources:count:usage:stages:` when N>1; `useResource_usage_stages` when N==1.
#[inline]
fn use_render_resources_batched(
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    scratch: &mut [NonNull<ProtocolObject<dyn MTLResource>>],
    usage: MTLResourceUsage,
    stages: MTLRenderStages,
) {
    match scratch.len() {
        0 => {}
        1 => {
            // SAFETY: scratch[0] is a live MTLResource retained by the draw buffers.
            e.useResource_usage_stages(unsafe { scratch[0].as_ref() }, usage, stages);
        }
        n => {
            if let Some(ptr) = NonNull::new(scratch.as_mut_ptr()) {
                // SAFETY: scratch holds live MTLResource pointers for this encoder call.
                unsafe { e.useResources_count_usage_stages(ptr, n, usage, stages) };
            }
        }
    }
}

#[cfg(test)]
mod use_render_resources_batched_tests {
    use super::*;
    use crate::backend::ComputeBackend;

    #[test]
    fn batched_use_resources_count_usage_stages_on_apple9_render() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) {
            return;
        }
        let (b0, _) = metal.host_buffer(64).unwrap();
        let (b1, _) = metal.host_buffer(64).unwrap();
        let (b2, _) = metal.host_buffer(64).unwrap();
        let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        let stages = MTLRenderStages::Vertex | MTLRenderStages::Fragment;
        let mut scratch = vec![
            NonNull::from(ProtocolObject::from_ref(&*b0.buf)),
            NonNull::from(ProtocolObject::from_ref(&*b1.buf)),
            NonNull::from(ProtocolObject::from_ref(&*b2.buf)),
        ];
        let color = metal
            .create_texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::Rgba8Unorm, 4, 4)
            })
            .unwrap();
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: color attachment 0 exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&color.tex));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::DontCare);
        let queue = metal.dev.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let e = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
        use_render_resources_batched(&e, &mut scratch, usage, stages);
        use_render_resources_batched(&e, &mut scratch[..1], MTLResourceUsage::Read, MTLRenderStages::Vertex);
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            cb.error()
        );
    }
}

/// Parsed `BAREMETAL_CONSERVATIVE_RASTER` setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConservativeMode {
    Off,
    /// `BAREMETAL_CONSERVATIVE_RASTER=diag`: 2 diagonal corners.
    Diag,
    /// `BAREMETAL_CONSERVATIVE_RASTER=2|3|4+`: multi-draw viewport-shift grid.
    Grid(u32),
    /// `BAREMETAL_CONSERVATIVE_RASTER=dilate`: 1-pass mesh triangle dilation, failing closed
    /// to 3×3 (`Grid(3)`) `conservative_repeat` for any unsupported pipeline or draw shape.
    Dilate,
}

fn parse_conservative_mode(raw: &str) -> ConservativeMode {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("dilate") {
        return ConservativeMode::Dilate;
    }
    if s.eq_ignore_ascii_case("diag") {
        return ConservativeMode::Diag;
    }
    match s.parse::<u32>().ok() {
        Some(2) => ConservativeMode::Grid(2),
        Some(3) => ConservativeMode::Grid(3),
        Some(4..) => ConservativeMode::Grid(5),
        _ => ConservativeMode::Off,
    }
}

#[cfg(test)]
std::thread_local! {
    static CONSERVATIVE_MODE_OVERRIDE: Cell<Option<ConservativeMode>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_conservative_mode_for_test(mode: Option<ConservativeMode>) {
    CONSERVATIVE_MODE_OVERRIDE.with(|m| m.set(mode));
}

fn conservative_mode() -> ConservativeMode {
    #[cfg(test)]
    if let Some(m) = CONSERVATIVE_MODE_OVERRIDE.with(Cell::get) {
        return m;
    }
    static MODE: std::sync::OnceLock<ConservativeMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("BAREMETAL_CONSERVATIVE_RASTER").unwrap_or_default();
        let mode = parse_conservative_mode(&raw);
        if mode == ConservativeMode::Dilate {
            tracing::info!(
                "BAREMETAL_CONSERVATIVE_RASTER=dilate: 1-pass conservative triangle dilation active (3x3 fallback)"
            );
        }
        mode
    })
}

pub(crate) fn conservative_dilate_enabled() -> bool {
    conservative_mode() == ConservativeMode::Dilate
}

/// `BAREMETAL_CONSERVATIVE_RASTER`: 0/1/unset off; `diag` = 2 diagonal corners (-0.5,-0.5) & (+0.5,+0.5);
/// 2 = 4 corners; 3 = 3×3 without centre; 4+ = 5×5 without centre; `dilate` = 1-pass dilation with
/// 3×3 (`Grid(3)`) fallback for unsupported pipelines/draws so fallback never misses center/edge-midpoint pixels.
fn conservative_offsets() -> &'static [(f32, f32)] {
    static DIAG: [(f32, f32); 2] = [(-0.5, -0.5), (0.5, 0.5)];
    static GRID2: std::sync::OnceLock<Vec<(f32, f32)>> = std::sync::OnceLock::new();
    static GRID3: std::sync::OnceLock<Vec<(f32, f32)>> = std::sync::OnceLock::new();
    static GRID5: std::sync::OnceLock<Vec<(f32, f32)>> = std::sync::OnceLock::new();
    match conservative_mode() {
        ConservativeMode::Off => &[],
        ConservativeMode::Diag => &DIAG,
        ConservativeMode::Grid(2) => GRID2.get_or_init(|| conservative_grid(2)),
        ConservativeMode::Grid(3) | ConservativeMode::Dilate => {
            GRID3.get_or_init(|| conservative_grid(3))
        }
        ConservativeMode::Grid(_) => GRID5.get_or_init(|| conservative_grid(5)),
    }
}

/// `n`×`n` samples over [-0.5, 0.5], excluding the origin (the primary draw).
fn conservative_grid(n: u32) -> Vec<(f32, f32)> {
    let steps: Vec<f32> = (0..n)
        .map(|i| {
            if n <= 1 {
                0.0
            } else {
                -0.5 + i as f32 / (n - 1) as f32
            }
        })
        .collect();
    let mut out = Vec::new();
    for &dy in &steps {
        for &dx in &steps {
            if dx != 0.0 || dy != 0.0 {
                out.push((dx, dy));
            }
        }
    }
    out
}

/// `BAREMETAL_CONSERVATIVE_TARGETLESS=1`: also treat targetless pipelines as conservative
/// (covers guessed pipelines that never saw ConservativeRaster).
fn conservative_targetless() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_CONSERVATIVE_TARGETLESS").as_deref() == Ok("1"))
}

fn conservative_max_dim() -> usize {
    static MAX_DIM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_DIM.get_or_init(|| {
        std::env::var("BAREMETAL_CONSERVATIVE_MAX_DIM")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

fn conservative_viewport_ok(width: f64, height: f64, max_dim: usize) -> bool {
    max_dim == 0 || (width <= max_dim as f64 && height <= max_dim as f64)
}

fn uses_conservative_emulation(pipeline: &RenderPipeline) -> bool {
    !conservative_offsets().is_empty()
        && (pipeline.conservative || (pipeline.targetless && conservative_targetless()))
}

/// Repeats `emit` at each conservative viewport offset, then restores `base`.
fn conservative_repeat(
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    sent: &mut SentRender,
    base: MTLViewport,
    pipeline: &RenderPipeline,
    mut emit: impl FnMut(&ProtocolObject<dyn MTLRenderCommandEncoder>, &mut SentRender),
) {
    if !uses_conservative_emulation(pipeline)
        || !conservative_viewport_ok(base.width, base.height, conservative_max_dim())
    {
        return;
    }
    for &(dx, dy) in conservative_offsets() {
        let mut shifted = base;
        shifted.originX = base.originX + dx as f64;
        shifted.originY = base.originY + dy as f64;
        e.setViewport(shifted);
        sent.viewport = Some(shifted);
        emit(e, sent);
    }
    e.setViewport(base);
    sent.viewport = Some(base);
}

type PlannedDilate<'a> = (
    &'a crate::conservative_dilate::ConservativeDilate,
    crate::conservative_dilate::DilateDrawDispatch,
    Option<&'a Buffer>,
);

pub(super) fn plan_draw_dilate_indirect<'a>(
    d: &'a Draw<'_, Metal>,
    vp_w: f64,
    vp_h: f64,
) -> Result<
    (
        &'a crate::conservative_dilate::ConservativeDilate,
        crate::conservative_dilate::DilateIndirectDispatch,
        Option<&'a Buffer>,
    ),
    crate::conservative_dilate::DilateFallbackReason,
> {
    use crate::conservative_dilate::DilateFallbackReason;
    let Some(dilate) = d.pipeline.conservative_dilate.as_ref() else {
        return Err(DilateFallbackReason::NoPipeline);
    };
    if !conservative_dilate_enabled() {
        return Err(DilateFallbackReason::NoPipeline);
    }
    if d.indirect.is_none() {
        return Err(DilateFallbackReason::Indirect);
    }
    if !conservative_viewport_ok(vp_w, vp_h, conservative_max_dim()) {
        return Err(DilateFallbackReason::ViewportDim);
    }
    let planned = match d.call {
        DrawCall::Arrays { .. } => crate::conservative_dilate::plan_indirect_dispatch(
            dilate.vertex_output_size,
            dilate.max_prims_per_mesh_tg,
            d.topology,
            false,
            false,
            0,
        )
        .map(|plan| (dilate, plan, None)),
        DrawCall::Indexed { wide, .. } => d.index_buffer.and_then(|(b, title)| {
            let ib_addr = b.buf.gpuAddress() + (title as u64 - b.base as u64);
            crate::conservative_dilate::plan_indirect_dispatch(
                dilate.vertex_output_size,
                dilate.max_prims_per_mesh_tg,
                d.topology,
                true,
                wide,
                ib_addr,
            )
            .map(|plan| (dilate, plan, Some(b)))
        }),
        _ => None,
    };
    planned.ok_or(DilateFallbackReason::IndexedStripOrUnsupported)
}

fn plan_draw_dilate<'a>(
    d: &'a Draw<'_, Metal>,
    vp_w: f64,
    vp_h: f64,
) -> Result<PlannedDilate<'a>, crate::conservative_dilate::DilateFallbackReason> {
    use crate::conservative_dilate::{DilateDrawDispatch, DilateFallbackReason};
    if d.indirect.is_some() {
        return plan_draw_dilate_indirect(d, vp_w, vp_h)
            .map(|(dilate, plan, ib)| (dilate, DilateDrawDispatch::Indirect(plan), ib));
    }
    let Some(dilate) = d.pipeline.conservative_dilate.as_ref() else {
        return Err(DilateFallbackReason::NoPipeline);
    };
    if !conservative_dilate_enabled() {
        return Err(DilateFallbackReason::NoPipeline);
    }
    if !conservative_viewport_ok(vp_w, vp_h, conservative_max_dim()) {
        return Err(DilateFallbackReason::ViewportDim);
    }
    let planned = match d.call {
        DrawCall::Arrays {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => crate::conservative_dilate::plan_dispatch(
            dilate.vertex_output_size,
            dilate.max_prims_per_mesh_tg,
            d.topology,
            false,
            false,
            0,
            vertex_count,
            instance_count,
            first_vertex,
            0,
            first_instance,
        )
        .map(|plan| (dilate, DilateDrawDispatch::Direct(plan), None)),
        DrawCall::Indexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
            wide,
        } => d.index_buffer.and_then(|(b, title)| {
            let ib_addr = b.buf.gpuAddress() + (title as u64 - b.base as u64);
            crate::conservative_dilate::plan_dispatch(
                dilate.vertex_output_size,
                dilate.max_prims_per_mesh_tg,
                d.topology,
                true,
                wide,
                ib_addr,
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            )
            .map(|plan| (dilate, DilateDrawDispatch::Direct(plan), Some(b)))
        }),
        _ => None,
    };
    planned.ok_or(DilateFallbackReason::IndexedStripOrUnsupported)
}

/// Computes `defaultRasterSampleCount` for a targetless render pass (+ any merged tail passes).
/// Uses the exact same active-draw and `plan_draw_dilate` predicate as `encode_render_draws_slice`
/// so `1` is returned iff every active draw binds a 1×-compiled `dilate.pso_1x`.
fn targetless_pass_sample_count(
    dev: &ProtocolObject<dyn MTLDevice>,
    rp: &RenderPass<'_, Metal>,
    merged_tail: &[&RenderPass<'_, Metal>],
    rt_size: (usize, usize),
) -> usize {
    let base = targetless_samples(dev);
    let dilate_on = conservative_dilate_enabled();
    let dilate_1x_on = crate::conservative_dilate::conservative_dilate_1x_enabled();
    if base <= 1 || !dilate_on || !dilate_1x_on {
        return base;
    }
    let mut checks = Vec::new();
    for pass in std::iter::once(rp).chain(merged_tail.iter().copied()) {
        for d in &pass.draws {
            let stage_ok = matches!(
                (d.pipeline.mesh.is_some(), d.call),
                (true, DrawCall::Mesh { .. })
                    | (
                        false,
                        DrawCall::Arrays { .. }
                            | DrawCall::Indexed { .. }
                            | DrawCall::Rects
                            | DrawCall::InstancedRect,
                    )
            );
            if !stage_ok
                || (d.indirect.is_none() && empty_draw(&d.call))
                || !d.pipeline.targetless
                || d.pipeline.cull.is_none()
            {
                continue;
            }
            let (vp_w, vp_h) = match d.state.viewport {
                Some(v) if v.width <= 0.0 || v.height <= 0.0 => continue,
                Some(v) => (v.width as f64, v.height as f64),
                None => (rt_size.0 as f64, rt_size.1 as f64),
            };
            if let Some([l, t, r, b]) = d.state.scissor {
                let [l, t, r, b] = clamped_scissor([l, t, r, b], rt_size);
                if r <= l || b <= t {
                    continue;
                }
            } else if rt_size.0 == 0 || rt_size.1 == 0 {
                continue;
            }
            let (has_dilate_pso_1x, reads_coverage) = d
                .pipeline
                .conservative_dilate
                .as_ref()
                .map_or((false, true), |dil| (dil.pso_1x.is_some(), dil.reads_coverage));
            let dilate_plan_ok = d.pipeline.mesh.is_none() && plan_draw_dilate(d, vp_w, vp_h).is_ok();
            checks.push(crate::conservative_dilate::TargetlessDrawDilateCheck {
                has_dilate_pso_1x,
                reads_coverage,
                dilate_plan_ok,
            });
        }
    }
    crate::conservative_dilate::dilate_1x_sample_count(base, dilate_on, dilate_1x_on, &checks)
}

/// Targetless render passes have no color/depth attachments and communicate exclusively via UAVs.
/// Metal TBDR provides no implicit Fragment->Fragment UAV visibility between consecutive draws in
/// the same render encoder, so emit a lightweight `Fragment -> Fragment` memory barrier before
/// every draw after the first.
#[inline]
pub(crate) const fn targetless_inter_draw_uav_barrier(
    is_targetless: bool,
    draw_idx: usize,
) -> bool {
    is_targetless && draw_idx > 0
}

#[inline]
pub(super) fn emit_targetless_uav_barrier(e: &ProtocolObject<dyn MTLRenderCommandEncoder>) {
    e.memoryBarrierWithScope_afterStages_beforeStages(
        MTLBarrierScope::Buffers | MTLBarrierScope::Textures,
        MTLRenderStages::Fragment,
        MTLRenderStages::Fragment,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_render_draws_slice(
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    draws: &[Draw<'_, Metal>],
    gates: &[Option<usize>],
    gated: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    default_depth: &ProtocolObject<dyn MTLDepthStencilState>,
    rt_size: (usize, usize),
    targetless: bool,
    targetless_1x: bool,
    set_on_queue: bool,
    dedup: bool,
    metal: Option<&Metal>,
    mut on_heaps: impl FnMut(&Heaps<'_, Metal>),
    mut on_use_resource: impl FnMut(),
) -> Result<(), String> {
    let mut names = |b: &Buffer| -> bool {
        let needed = !(set_on_queue && b.is_resident());
        if needed {
            on_use_resource();
        }
        needed
    };
    let mut sent = SentRender {
        held: Held::new(dedup),
        ..Default::default()
    };
    // Hoisted: one `useResources:count:usage:stages:` per draw when len > 1 (no per-draw alloc).
    let mut use_scratch: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = Vec::new();
    let mut emitted_draws = 0usize;
    for (k, d) in draws.iter().enumerate() {
        let first = match (d.pipeline.mesh.is_some(), d.call) {
            (true, DrawCall::Mesh { .. }) => MTLRenderStages::Mesh,
            (
                false,
                DrawCall::Arrays { .. }
                | DrawCall::Indexed { .. }
                | DrawCall::Rects
                | DrawCall::InstancedRect,
            ) => MTLRenderStages::Vertex,
            _ => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!("metal: a mesh draw of a vertex pipeline, or the reverse, is dropped")
                });
                continue;
            }
        };
        if d.indirect.is_none() && empty_draw(&d.call) {
            continue;
        }
        if d.pipeline.targetless != targetless {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                eprintln!(
                    "metal: a draw whose pipeline and pass disagree about having targets is dropped"
                )
            });
            continue;
        }
        if set_if_changed(&mut sent.heaps, heap_key(&d.heaps)) {
            on_heaps(&d.heaps);
        }
        if d.topology == Topology::Rectangles && !matches!(d.call, DrawCall::Arrays { .. }) {
            return Err("rectangle output expansion requires a non-indexed draw".into());
        }
        let Some(cull) = d.pipeline.cull else {
            continue;
        };
        let (tw, th) = rt_size;
        let viewport = match d.state.viewport {
            Some(v) if v.width <= 0.0 || v.height <= 0.0 => continue,
            Some(v) => MTLViewport {
                originX: v.x as f64,
                originY: v.y as f64,
                width: v.width as f64,
                height: v.height as f64,
                znear: v.min_depth as f64,
                zfar: v.max_depth as f64,
            },
            None => MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: tw as f64,
                height: th as f64,
                znear: 0.0,
                zfar: 1.0,
            },
        };
        let scissor = match d.state.scissor {
            Some([l, t, r, b]) => {
                let [l, t, r, b] = clamped_scissor([l, t, r, b], (tw, th));
                MTLScissorRect {
                    x: l,
                    y: t,
                    width: r.saturating_sub(l),
                    height: b.saturating_sub(t),
                }
            }
            None => MTLScissorRect {
                x: 0,
                y: 0,
                width: tw,
                height: th,
            },
        };
        if scissor.width == 0 || scissor.height == 0 {
            continue;
        }
        let gate_k = gates.get(k).copied().flatten();
        let dilate_res = plan_draw_dilate(d, viewport.width, viewport.height).and_then(|planned| {
            // Indirect dilate requires the pre-pass GATE record (`kind == GATE_KIND_DILATE_INDIRECT`).
            if matches!(planned.1, crate::conservative_dilate::DilateDrawDispatch::Indirect(_))
                && (gated.is_none() || gate_k.is_none())
            {
                Err(crate::conservative_dilate::DilateFallbackReason::Indirect)
            } else {
                Ok(planned)
            }
        });
        if targetless && conservative_dilate_enabled() && uses_conservative_emulation(d.pipeline) {
            match &dilate_res {
                Ok(_) => crate::conservative_dilate::record_targetless_dilate_hit(
                    viewport.width,
                    viewport.height,
                    if targetless_1x { 1 } else { 4 },
                ),
                Err(reason) => crate::conservative_dilate::record_targetless_dilate_fallback(
                    *reason,
                    viewport.width,
                    viewport.height,
                ),
            }
        }
        let dilate_plan = dilate_res.ok();
        let active_pso = match dilate_plan.as_ref() {
            Some((dilate, _, _)) => {
                if targetless_1x {
                    dilate.pso_1x.as_ref().unwrap_or(&dilate.pso)
                } else {
                    &dilate.pso
                }
            }
            None => &d.pipeline.pso,
        };
        if set_if_changed(&mut sent.pso, Retained::as_ptr(active_pso) as *const u8 as usize) {
            e.setRenderPipelineState(active_pso);
        }
        if set_if_changed(&mut sent.cull, cull) {
            e.setCullMode(cull);
        }
        let r = &d.pipeline.raster;
        let winding = if r.front_ccw {
            MTLWinding::CounterClockwise
        } else {
            MTLWinding::Clockwise
        };
        if set_if_changed(&mut sent.winding, winding) {
            e.setFrontFacingWinding(winding);
        }
        let fill = if r.wireframe {
            MTLTriangleFillMode::Lines
        } else {
            MTLTriangleFillMode::Fill
        };
        if set_if_changed(&mut sent.fill, fill) {
            e.setTriangleFillMode(fill);
        }
        let clip = if r.depth_clip {
            MTLDepthClipMode::Clip
        } else {
            MTLDepthClipMode::Clamp
        };
        if set_if_changed(&mut sent.clip, clip) {
            e.setDepthClipMode(clip);
        }
        let (bias, slope, clamp) = r.depth_bias;
        if set_if_changed(&mut sent.bias, [bias.to_bits(), slope.to_bits(), clamp.to_bits()]) {
            e.setDepthBias_slopeScale_clamp(bias, slope, clamp);
        }
        let depth = match d.pipeline.depth.as_deref() {
            Some(depth) => Some(depth),
            None if sent.depth.is_some() => Some(default_depth),
            None => None,
        };
        if let Some(depth) = depth
            && set_if_changed(&mut sent.depth, std::ptr::from_ref(depth) as *const u8 as usize)
        {
            e.setDepthStencilState(Some(depth));
        }
        if d.pipeline.stencil && set_if_changed(&mut sent.stencil_ref, d.state.stencil_ref) {
            e.setStencilReferenceValue(d.state.stencil_ref);
        }
        let blend = d.state.blend_factor;
        if set_if_changed(&mut sent.blend, blend.map(f32::to_bits)) {
            let [r, g, b, a] = blend;
            e.setBlendColorRed_green_blue_alpha(r, g, b, a);
        }
        if set_if_changed(&mut sent.viewport, viewport) {
            e.setViewport(viewport);
        }
        if set_if_changed(&mut sent.scissor, scissor) {
            e.setScissorRect(scissor);
        }
        bind_root_render_into(e, d, &mut sent, metal, dilate_plan.is_some());
        let producer = if dilate_plan.is_some() {
            MTLRenderStages::Object
        } else {
            producer_stages(d.pipeline.mesh.as_ref())
        };
        let res_stages = producer | MTLRenderStages::Fragment;
        let res_usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        use_scratch.clear();
        for b in d.resources.iter().filter(|b| names(b)) {
            let r = ProtocolObject::from_ref(&*b.buf);
            if sent.held.use_changed(r, res_usage.0, res_stages.0) {
                use_scratch.push(NonNull::from(r));
            }
        }
        use_render_resources_batched(e, &mut use_scratch, res_usage, res_stages);
        if let Some((dilate, dispatch, ib_buf)) = dilate_plan {
            if let Some(b) = ib_buf
                && names(b)
            {
                let res = ProtocolObject::from_ref(&*b.buf);
                if sent.held.use_changed(res, MTLResourceUsage::Read.0, MTLRenderStages::Object.0) {
                    e.useResource_usage_stages(res, MTLResourceUsage::Read, MTLRenderStages::Object);
                }
            }
            match dispatch {
                crate::conservative_dilate::DilateDrawDispatch::Direct(plan) => {
                    let mesh_u = crate::conservative_dilate::DilateUniforms::new(
                        viewport.width,
                        viewport.height,
                        plan.is_strip,
                        r.depth_clip,
                        cull,
                        r.front_ccw,
                        dilate.max_prims_per_mesh_tg,
                    );
                    // SAFETY: setObjectBytes/setMeshBytes copy the POD structs before returning.
                    unsafe {
                        e.setObjectBytes_length_atIndex(
                            NonNull::from(&plan.draw_params).cast(),
                            std::mem::size_of_val(&plan.draw_params),
                            DRAW_ARGUMENTS,
                        );
                        e.setObjectBytes_length_atIndex(
                            NonNull::from(&plan.draw_info).cast(),
                            std::mem::size_of_val(&plan.draw_info),
                            UNIFORMS,
                        );
                        e.setMeshBytes_length_atIndex(
                            NonNull::from(&mesh_u).cast(),
                            std::mem::size_of_val(&mesh_u),
                            0,
                        );
                    }
                    if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                        emit_targetless_uav_barrier(e);
                    }
                    emitted_draws += 1;
                    e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                        plan.object_threadgroups,
                        plan.object_threads,
                        plan.mesh_threads,
                    );
                }
                crate::conservative_dilate::DilateDrawDispatch::Indirect(plan) => {
                    let (args, at) = match (gated, gate_k) {
                        (Some((g, base_off)), Some(off)) => (g, base_off + off),
                        _ => unreachable!("indirect dilate gated check verified above"),
                    };
                    let mesh_u = crate::conservative_dilate::DilateUniforms::new(
                        viewport.width,
                        viewport.height,
                        false,
                        r.depth_clip,
                        cull,
                        r.front_ccw,
                        dilate.max_prims_per_mesh_tg,
                    );
                    // SAFETY: `args` is the live GATE output buffer (`at + 0` holds the 12-byte
                    // `MTLDispatchThreadgroupsIndirectArguments`, `at + 16` holds the 20-byte gated
                    // `MTLDraw[Indexed]PrimitivesIndirectArguments`); setObjectBytes/setMeshBytes copy PODs.
                    unsafe {
                        e.setObjectBuffer_offset_atIndex(
                            Some(args),
                            at + crate::conservative_dilate::INDIRECT_DILATE_DRAW_ARGS_OFFSET,
                            DRAW_ARGUMENTS,
                        );
                        e.setObjectBytes_length_atIndex(
                            NonNull::from(&plan.draw_info).cast(),
                            std::mem::size_of_val(&plan.draw_info),
                            UNIFORMS,
                        );
                        e.setMeshBytes_length_atIndex(
                            NonNull::from(&mesh_u).cast(),
                            std::mem::size_of_val(&mesh_u),
                            0,
                        );
                    }
                    if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                        emit_targetless_uav_barrier(e);
                    }
                    emitted_draws += 1;
                    // SAFETY: `args` at `at` holds the validated 12-byte indirect mesh threadgroup count.
                    unsafe {
                        e.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                            args,
                            at,
                            plan.object_threads,
                            plan.mesh_threads,
                        );
                    }
                }
            }
            frame_time::count(Metric::Draws, 1);
            continue;
        }
        if let (DrawCall::Mesh { groups }, Some(m)) = (d.call, &d.pipeline.mesh) {
            let indirect = d.indirect.map(|(ab, title)| {
                if names(ab) {
                    let r = ProtocolObject::from_ref(&*ab.buf);
                    if sent.held.use_changed(r, MTLResourceUsage::Read.0, producer.0) {
                        e.useResource_usage_stages(r, MTLResourceUsage::Read, producer);
                    }
                }
                match (gated, gate_k) {
                    (Some((g, base_off)), Some(at)) => (g, base_off + at),
                    _ => (&*ab.buf, title as usize - ab.base as usize),
                }
            });
            let emit_mesh = |e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
                             sent: &mut SentRender,
                             reset_primary: bool| {
                if reset_primary {
                    e.setRenderPipelineState(&d.pipeline.pso);
                    sent.pso = Some(Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize);
                }
                for pass in std::iter::once(None).chain(m.more.iter().map(Some)) {
                    if let Some(state) = pass {
                        e.setRenderPipelineState(state);
                        sent.pso = None;
                    }
                    match indirect {
                        // SAFETY: the caller resolved the complete 12-byte record in this live buffer.
                        Some((args, at)) => unsafe {
                            e.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                                args, at, m.object_threads, m.threads,
                            );
                        },
                        None => e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                            size3(groups),
                            m.object_threads,
                            m.threads,
                        ),
                    }
                    frame_time::count(Metric::Draws, 1);
                }
            };
            if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                emit_targetless_uav_barrier(e);
            }
            emitted_draws += 1;
            emit_mesh(e, &mut sent, false);
            let reset = !m.more.is_empty();
            conservative_repeat(e, &mut sent, viewport, d.pipeline, |e, sent| {
                emit_mesh(e, sent, reset)
            });
            continue;
        }
        use_scratch.clear();
        for &(slot, b, title) in &d.vertex_buffers {
            let off = title as usize - b.base as usize;
            if sent.vertex_changed(slot, (Retained::as_ptr(&b.buf) as *const u8 as usize, off)) {
                // SAFETY: the buffer is live and `off` is inside it.
                unsafe {
                    e.setVertexBuffer_offset_atIndex(Some(&b.buf), off, VERTEX_BUFFERS + slot)
                };
            }
            if names(b) {
                let r = ProtocolObject::from_ref(&*b.buf);
                if sent.held.use_changed(r, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0) {
                    use_scratch.push(NonNull::from(r));
                }
            }
        }
        use_render_resources_batched(
            e,
            &mut use_scratch,
            MTLResourceUsage::Read,
            MTLRenderStages::Vertex,
        );
        let prim = match d.topology {
            Topology::Triangles | Topology::Rectangles => MTLPrimitiveType::Triangle,
            Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
            Topology::Lines => MTLPrimitiveType::Line,
            Topology::LineStrip => MTLPrimitiveType::LineStrip,
            Topology::Points => MTLPrimitiveType::Point,
        };
        if let Some((ab, title)) = d.indirect {
            if names(ab) {
                let r = ProtocolObject::from_ref(&*ab.buf);
                if sent.held.use_changed(r, MTLResourceUsage::Read.0, first.0) {
                    e.useResource_usage_stages(r, MTLResourceUsage::Read, first);
                }
            }
            let (args, at) = match (gated, gate_k) {
                (Some((g, base_off)), Some(at)) => (g, base_off + at),
                _ => (&*ab.buf, title as usize - ab.base as usize),
            };
            // SAFETY: the record is inside the live buffer (the caller resolved it).
            unsafe { e.setVertexBuffer_offset_atIndex(Some(args), at, DRAW_ARGUMENTS) };
            let mut emit_indirect = |e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
                                 sent: &mut SentRender|
             -> Result<(), String> {
                match (d.call, d.index_buffer) {
                    (DrawCall::Mesh { .. }, _) => unreachable!("mesh handled above"),
                    (DrawCall::Arrays { .. } | DrawCall::Rects | DrawCall::InstancedRect, _) => {
                        set_index_type(e, sent, 0);
                        // SAFETY: as above.
                        unsafe {
                            e.drawPrimitives_indirectBuffer_indirectBufferOffset(prim, args, at)
                        };
                    }
                    (DrawCall::Indexed { wide, .. }, Some((b, title))) => {
                        set_index_type(e, sent, if wide { 2 } else { 1 });
                        if names(b) {
                            let r = ProtocolObject::from_ref(&*b.buf);
                            if sent.held.use_changed(
                                r,
                                MTLResourceUsage::Read.0,
                                MTLRenderStages::Vertex.0,
                            ) {
                                e.useResource_usage_stages(
                                    r,
                                    MTLResourceUsage::Read,
                                    MTLRenderStages::Vertex,
                                );
                            }
                        }
                        // SAFETY: both buffers are live; the record's start index counts from `title`.
                        unsafe {
                            e.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                                prim,
                                if wide { MTLIndexType::UInt32 } else { MTLIndexType::UInt16 },
                                &b.buf,
                                title as usize - b.base as usize,
                                args,
                                at,
                            )
                        };
                    }
                    (DrawCall::Indexed { .. }, None) => {
                        return Err("indexed draw without an index buffer".into());
                    }
                }
                frame_time::count(Metric::Draws, 1);
                Ok(())
            };
            if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                emit_targetless_uav_barrier(e);
            }
            emitted_draws += 1;
            emit_indirect(e, &mut sent)?;
            let mut err = None;
            conservative_repeat(e, &mut sent, viewport, d.pipeline, |e, sent| {
                if err.is_none() {
                    if let Err(e) = emit_indirect(e, sent) {
                        err = Some(e);
                    }
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            continue;
        }
        let mut dp = [0u32; 5];
        let ib: u16;
        match d.call {
            DrawCall::Mesh { .. } => unreachable!("mesh handled above"),
            DrawCall::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                let args = [vertex_count, instance_count, first_vertex, first_instance];
                let Some(args) = (if d.topology == Topology::Rectangles {
                    rectangle_arguments(args)
                } else {
                    Some(args)
                }) else {
                    continue;
                };
                let [vertex_count, instance_count, first_vertex, first_instance] = args;
                let min_v = match d.topology {
                    Topology::Triangles | Topology::TriangleStrip => 3,
                    Topology::Lines | Topology::LineStrip => 2,
                    Topology::Points | Topology::Rectangles => 1,
                };
                if vertex_count < min_v || instance_count == 0 {
                    continue;
                }
                dp[..4].copy_from_slice(&args);
                ib = 0;
                set_draw_bytes(e, &mut sent, &dp, ib);
                let emit_arrays = |e: &ProtocolObject<dyn MTLRenderCommandEncoder>| {
                    // SAFETY: arguments are plain counts.
                    unsafe {
                        e.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            prim,
                            first_vertex as usize,
                            vertex_count as usize,
                            instance_count as usize,
                            first_instance as usize,
                        )
                    };
                    frame_time::count(Metric::Draws, 1);
                };
                if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                    emit_targetless_uav_barrier(e);
                }
                emitted_draws += 1;
                emit_arrays(e);
                conservative_repeat(e, &mut sent, viewport, d.pipeline, |e, _| emit_arrays(e));
            }
            DrawCall::Rects | DrawCall::InstancedRect => {
                unreachable!("an indirect-only call, and so empty here")
            }
            DrawCall::Indexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
                wide,
            } => {
                let min_v = match d.topology {
                    Topology::Triangles | Topology::TriangleStrip => 3,
                    Topology::Lines | Topology::LineStrip => 2,
                    Topology::Points | Topology::Rectangles => 1,
                };
                if index_count < min_v || instance_count == 0 {
                    continue;
                }
                let Some((b, title)) = d.index_buffer else {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        eprintln!("metal: an indexed draw without an index buffer is dropped")
                    });
                    continue;
                };
                let width = if wide { 4 } else { 2 };
                let off = title as usize - b.base as usize + first_index as usize * width;
                dp = [
                    index_count,
                    instance_count,
                    off as u32,
                    base_vertex as u32,
                    first_instance,
                ];
                ib = if wide { 2 } else { 1 };
                set_draw_bytes(e, &mut sent, &dp, ib);
                if names(b) {
                    let r = ProtocolObject::from_ref(&*b.buf);
                    if sent
                        .held
                        .use_changed(r, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0)
                    {
                        e.useResource_usage_stages(
                            r,
                            MTLResourceUsage::Read,
                            MTLRenderStages::Vertex,
                        );
                    }
                }
                let emit_indexed = |e: &ProtocolObject<dyn MTLRenderCommandEncoder>| {
                    // SAFETY: the index buffer is live and holds `index_count` indices at `off`.
                    unsafe {
                        e.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            prim,
                            index_count as usize,
                            if wide { MTLIndexType::UInt32 } else { MTLIndexType::UInt16 },
                            &b.buf,
                            off,
                            instance_count as usize,
                            base_vertex as isize,
                            first_instance as usize,
                        )
                    };
                    frame_time::count(Metric::Draws, 1);
                };
                if targetless_inter_draw_uav_barrier(targetless, emitted_draws) {
                    emit_targetless_uav_barrier(e);
                }
                emitted_draws += 1;
                emit_indexed(e);
                conservative_repeat(e, &mut sent, viewport, d.pipeline, |e, _| emit_indexed(e));
            }
        }
    }
    Ok(())
}

fn producer_stages(mesh: Option<&MeshDispatch>) -> MTLRenderStages {
    match mesh {
        None => MTLRenderStages::Vertex,
        Some(m) if m.object => MTLRenderStages::Object | MTLRenderStages::Mesh,
        Some(_) => MTLRenderStages::Mesh,
    }
}

fn producer_stages_for_pipeline(pipeline: &RenderPipeline) -> MTLRenderStages {
    let base = producer_stages(pipeline.mesh.as_ref());
    if pipeline.conservative_dilate.is_some() {
        base | MTLRenderStages::Object
    } else {
        base
    }
}

fn size3(t: [u32; 3]) -> MTLSize {
    MTLSize { width: t[0] as usize, height: t[1] as usize, depth: t[2] as usize }
}

/// A scissor's edges `[left, top, right, bottom]` clamped to a `(width, height)` target:
/// columns to its width, rows to its height. The residency pass (`active_draw`) and the draw
/// loop both use it, so a draw the loop issues always has its heaps made resident (#225).
fn clamped_scissor([l, t, r, b]: [i32; 4], (tw, th): (usize, usize)) -> [usize; 4] {
    let (w, h) = (tw as i32, th as i32);
    [l.clamp(0, w) as usize, t.clamp(0, h) as usize, r.clamp(0, w) as usize, b.clamp(0, h) as usize]
}

/// Whether a direct draw has a zero vertex, index, instance or mesh-group count.
fn empty_draw(call: &DrawCall) -> bool {
    match *call {
        DrawCall::Arrays { vertex_count, instance_count, .. } => {
            vertex_count == 0 || instance_count == 0
        }
        DrawCall::Indexed { index_count, instance_count, .. } => {
            index_count == 0 || instance_count == 0
        }
        DrawCall::Mesh { groups } => groups.contains(&0),
        // Only an indirect call.
        DrawCall::Rects | DrawCall::InstancedRect => true,
    }
}

impl crate::metal::Compiler {
    /// The pipeline state and dispatch sizes of a mesh pipeline: a described mesh stage (with an
    /// optional amplification stage) or a guessed vertex program translated as a mesh shader.
    /// Every mesh pipeline uses upstream's archive and compile deadline.
    fn mesh_pipeline(
        &self,
        d: &RenderPipelineDesc<'_>,
        ms: &MeshPipelineDesc<'_>,
    ) -> Result<(Retained<ProtocolObject<dyn MTLRenderPipelineState>>, MeshDispatch), String> {
        // Debugging (`BAREMETAL_DEBUG_MESH_DEPTH_ONLY=1`): mesh pipelines with a pixel stage are
        // refused, so only depth-only mesh passes (shadows) draw, as before the mesh+pixel pairs
        // compiled. To tell whether the main view's draws are what empties the shadow maps.
        if d.ps.is_some() && std::env::var_os("BAREMETAL_DEBUG_MESH_DEPTH_ONLY").is_some() {
            return Err("debug: mesh pipelines with a pixel stage are off".into());
        }
        let has_stencil = d.depth == Some(Format::D32FloatS8);
        use baremetal_shader::emit::{metal_mesh_bytes, METAL_MESH_OUTPUT_BYTES};
        let bytes = metal_mesh_bytes(ms.mesh).ok_or("mesh output footprint is unknown")?;
        if bytes > METAL_MESH_OUTPUT_BYTES {
            return Err(format!("mesh outputs {bytes} exceed {METAL_MESH_OUTPUT_BYTES} bytes"));
        }
        let (mf, info) = self.mesh_function(ms.mesh, ms.layout, false)?;
        let pd = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: this is the reflected mesh entry point of a converted mesh library.
        unsafe { pd.setMeshFunction(Some(&mf)) };
        let count = |threads: [u32; 3]| -> Result<usize, String> {
            threads.into_iter().try_fold(1usize, |n, x| n.checked_mul(x as usize))
                .filter(|&n| n > 0 && n <= 1024).ok_or("invalid reflected mesh threadgroup size".into())
        };
        if info.max_vertices == 0 || info.max_vertices > 256 || info.max_primitives > 256 {
            return Err("invalid reflected mesh output counts".into());
        }
        pd.setMaxTotalThreadsPerMeshThreadgroup(count(info.threads)?);
        let mut dispatch = MeshDispatch { threads: size3(info.threads), object_threads: size3([1; 3]), object: false, more: Vec::new() };
        if let Some(dxil) = ms.amplification {
            let (af, ai) = self.mesh_function(dxil, ms.amplification_layout, true)?;
            // SAFETY: reflected amplification entry point (Metal object function).
            unsafe { pd.setObjectFunction(Some(&af)) };
            pd.setMaxTotalThreadsPerObjectThreadgroup(count(ai.threads)?);
            pd.setPayloadMemoryLength(ai.payload_bytes.max(info.payload_bytes) as usize);
            dispatch.object_threads = size3(ai.threads);
            dispatch.object = true;
        } else if info.payload_bytes != 0 {
            return Err("mesh payload without an amplification stage".into());
        }
        if let Some(ps) = d.ps {
            let pf = self.stage_function(ps, d.ps_layout, d.needs_dual_source())?.1;
            // SAFETY: converted fragment function.
            unsafe { pd.setFragmentFunction(Some(&pf)) };
        } else {
            // Metal requires a fragment function on every mesh pipeline, even
            // depth-only ones (D3D12 allows none): an empty one writes nothing.
            let lib = self
                .dev
                .newLibraryWithSource_options_error(
                    &objc2_foundation::NSString::from_str("fragment void baremetal_no_fragment() {}"),
                    None,
                )
                .map_err(|e| e.localizedDescription().to_string())?;
            let pf = lib
                .newFunctionWithName(&objc2_foundation::NSString::from_str("baremetal_no_fragment"))
                .ok_or("the empty fragment function did not compile")?;
            // SAFETY: a fragment function with no inputs or outputs.
            unsafe { pd.setFragmentFunction(Some(&pf)) };
        }
        color_attachments(&pd.colorAttachments(), d);
        if let Some(f) = d.depth {
            pd.setDepthAttachmentPixelFormat(pixel_format(f));
            if has_stencil { pd.setStencilAttachmentPixelFormat(pixel_format(f)); }
        }
        pd.setAlphaToCoverageEnabled(effective_alpha_to_coverage(d));
        // The mesh output footprint goes with a failure: it says how near Metal's limit the
        // programs are that its compiler fails on.
        let key = mesh_crash_key(d, ms, self.msc.target_key());
        let built = match &self.archive {
            Some(a) => a.mesh(&self.dev, &pd, &key),
            None => crate::archive::compile_mesh(&self.dev, &pd, &key, None),
        };
        // `BAREMETAL_DUMP_MESH_PAIRS=<dir>`: the converted libraries and the descriptor's
        // essentials of every mesh pipeline with a pixel stage and no amplification stage,
        // by outcome, so that a pair Metal's compiler fails on can be built outside the game.
        if let (Some(dir), Some(ps), None) = (std::env::var_os("BAREMETAL_DUMP_MESH_PAIRS"), d.ps, ms.amplification)
            && let (Ok((mesh_lib, stage)), Ok((_, pixel_lib))) = (
                self.msc.convert_mesh_with(ms.mesh, ms.layout, false),
                self.msc.convert_with(ps, None, d.ps_layout, d.needs_dual_source()),
            )
        {
            let id = &crate::disk::key(&[ms.mesh, ps])[..16];
            let name = format!("{}_{id}", if built.is_ok() { "ok" } else { "fail" });
            let dir = std::path::Path::new(&dir);
            let colors: Vec<String> = (0..d.color.len())
                // SAFETY: colour attachment index below 8.
                .map(|i| unsafe { pd.colorAttachments().objectAtIndexedSubscript(i) }.pixelFormat().0.to_string())
                .collect();
            let meta = format!(
                "entry {}\nthreads {}\ncolors {}\ndepth {}\nstencil {}\nbytes {bytes}\nvertices {}\nprimitives {}\nmesh_dxil {}\npixel_dxil {}\nresult {}\n",
                stage.entry,
                pd.maxTotalThreadsPerMeshThreadgroup(),
                colors.join(","),
                pd.depthAttachmentPixelFormat().0,
                pd.stencilAttachmentPixelFormat().0,
                info.max_vertices,
                info.max_primitives,
                ms.mesh.len(),
                ps.len(),
                built.as_ref().err().map_or("ok", String::as_str),
            );
            let _ = std::fs::write(dir.join(format!("{name}.mesh.metallib")), mesh_lib);
            let _ = std::fs::write(dir.join(format!("{name}.pixel.metallib")), pixel_lib);
            let _ = std::fs::write(dir.join(format!("{name}.mesh.dxil")), ms.mesh);
            let _ = std::fs::write(dir.join(format!("{name}.pixel.dxil")), ps);
            let _ = std::fs::write(dir.join(format!("{name}.txt")), meta);
        }
        let pso = built
            .map_err(|e| format!("{e} [mesh outputs {bytes} of {METAL_MESH_OUTPUT_BYTES} bytes, {} vertices, {} primitives, pixel stage {}]", info.max_vertices, info.max_primitives, d.ps.is_some()))?;
        crate::memory_trace::record(crate::memory_trace::Activity::Mesh);
        Ok((pso, dispatch))
    }
}

/// Whether `v` differs from what an encoder last got, recording it: the encoder keeps its state,
/// so the same value is not sent again.
fn set_if_changed<T: PartialEq + Copy>(last: &mut Option<T>, v: T) -> bool {
    if *last == Some(v) {
        return false;
    }
    *last = Some(v);
    true
}

/// Which heaps a draw or dispatch reads, as addresses (0: none).
fn heap_key(h: &Heaps<'_, Metal>) -> [usize; 2] {
    [h.resource, h.sampler].map(|h| h.map_or(0, |h| std::ptr::from_ref(h) as usize))
}

/// The state one render encoder was last given ([`set_if_changed`]); a new encoder starts empty.
#[derive(Default)]
struct SentRender {
    heaps: Option<[usize; 2]>,
    pso: Option<usize>,
    cull: Option<MTLCullMode>,
    winding: Option<MTLWinding>,
    fill: Option<MTLTriangleFillMode>,
    clip: Option<MTLDepthClipMode>,
    bias: Option<[u32; 3]>,
    depth: Option<usize>,
    stencil_ref: Option<u32>,
    blend: Option<[u32; 4]>,
    viewport: Option<MTLViewport>,
    scissor: Option<MTLScissorRect>,
    /// Per heap slot: the buffer and the stages it went to (`bind_root_render`).
    bound_heaps: [Option<(usize, u8)>; 2],
    /// `BAREMETAL_ENCODE_DEDUP`: the index-type word and, per slot, the vertex buffer last set.
    index_type: Option<u16>,
    vertex: [Option<(usize, usize)>; 16],
    held: Held,
}

impl SentRender {
    fn vertex_changed(&mut self, slot: usize, buffer: (usize, usize)) -> bool {
        !self.held.on || self.vertex.get_mut(slot).is_none_or(|last| set_if_changed(last, buffer))
    }
}

/// `BAREMETAL_ENCODE_DEDUP`: what one encoder holds of setBytes arguments (per stage: vertex, mesh,
/// object, fragment; compute uses 0) and `useResource` calls, which Metal keeps for the encoder.
#[derive(Default)]
struct Held {
    on: bool,
    args: [Option<Vec<u8>>; 4],
    used: baremetal_core::fast_hash::HashSet<(usize, usize, usize)>,
}

impl Held {
    fn new(on: bool) -> Self {
        Self { on, ..Self::default() }
    }

    /// Whether `bytes` differ from what `stage`'s argument slot holds, recording them.
    fn args_changed(&mut self, stage: usize, bytes: &[u8]) -> bool {
        if !self.on {
            return true;
        }
        let last = self.args[stage].get_or_insert_with(Vec::new);
        if last == bytes {
            return false;
        }
        last.clear();
        last.extend_from_slice(bytes);
        true
    }

    /// Whether the encoder has not yet been told to use `r` this way, recording it.
    fn use_changed(&mut self, r: &ProtocolObject<dyn MTLResource>, usage: usize, stages: usize) -> bool {
        !self.on || self.used.insert((std::ptr::from_ref(r) as *const u8 as usize, usage, stages))
    }
}

/// `BAREMETAL_ENCODE_DEDUP`.
fn encode_dedup() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::ENCODE_DEDUP)
}

fn set_draw_bytes(e: &ProtocolObject<dyn MTLRenderCommandEncoder>, sent: &mut SentRender, dp: &[u32; 5], index_type: u16) {
    // SAFETY: setVertexBytes copies the bytes before returning.
    unsafe {
        e.setVertexBytes_length_atIndex(
            NonNull::new(dp.as_ptr().cast_mut().cast()).unwrap(),
            20,
            DRAW_ARGUMENTS,
        );
    }
    set_index_type(e, sent, index_type);
}

/// The converter's index type word (0 = not indexed, else Metal's index type + 1).
fn set_index_type(e: &ProtocolObject<dyn MTLRenderCommandEncoder>, sent: &mut SentRender, index_type: u16) {
    if sent.held.on && !set_if_changed(&mut sent.index_type, index_type) {
        return;
    }
    // SAFETY: setVertexBytes copies the bytes before returning.
    unsafe {
        e.setVertexBytes_length_atIndex(
            NonNull::new((&raw const index_type).cast_mut().cast()).unwrap(),
            2,
            UNIFORMS,
        );
    }
}

/// Whether a pixel format is a depth or stencil one.
fn is_depth(f: MTLPixelFormat) -> bool {
    [
        MTLPixelFormat::Depth16Unorm,
        MTLPixelFormat::Depth32Float,
        MTLPixelFormat::Stencil8,
        MTLPixelFormat::Depth24Unorm_Stencil8,
        MTLPixelFormat::Depth32Float_Stencil8,
    ]
    .contains(&f)
}

#[cfg(test)]
mod conservative_tests {
    use super::{
        ConservativeMode, conservative_grid, conservative_offsets, emit_targetless_uav_barrier,
        parse_conservative_mode, set_conservative_mode_for_test, targetless_inter_draw_uav_barrier,
    };

    #[test]
    fn conservative_grid_covers_the_pixel_square() {
        assert!(conservative_grid(1).is_empty());
        let two = conservative_grid(2);
        assert_eq!(two.len(), 4);
        assert!(
            two.contains(&(-0.5, -0.5))
                && two.contains(&(0.5, -0.5))
                && two.contains(&(-0.5, 0.5))
                && two.contains(&(0.5, 0.5))
        );
        let three = conservative_grid(3);
        assert_eq!(three.len(), 8);
        assert!(
            three.contains(&(-0.5, -0.5))
                && three.contains(&(0.5, 0.5))
                && three.contains(&(0.0, 0.5))
        );
        assert!(!three.contains(&(0.0, 0.0)));
        let five = conservative_grid(5);
        assert_eq!(five.len(), 24);
        assert!(five.contains(&(-0.25, 0.25)));
    }

    #[test]
    fn conservative_mode_parses_dilate_and_uses_3x3_fallback_offsets() {
        assert_eq!(parse_conservative_mode(""), ConservativeMode::Off);
        assert_eq!(parse_conservative_mode("0"), ConservativeMode::Off);
        assert_eq!(parse_conservative_mode("1"), ConservativeMode::Off);
        assert_eq!(parse_conservative_mode("diag"), ConservativeMode::Diag);
        assert_eq!(parse_conservative_mode("2"), ConservativeMode::Grid(2));
        assert_eq!(parse_conservative_mode("dilate"), ConservativeMode::Dilate);
        assert_eq!(parse_conservative_mode("DILATE"), ConservativeMode::Dilate);

        set_conservative_mode_for_test(Some(ConservativeMode::Dilate));
        let fallback = conservative_offsets();
        set_conservative_mode_for_test(None);
        assert_eq!(
            fallback.len(),
            8,
            "dilate fallback must use 3x3 Grid(3) (8 offsets + center = 9-point coverage)"
        );
        assert!(
            fallback.contains(&(-0.5, -0.5))
                && fallback.contains(&(0.5, 0.5))
                && fallback.contains(&(0.0, 0.5))
                && fallback.contains(&(0.0, -0.5))
                && fallback.contains(&(0.5, 0.0))
                && fallback.contains(&(-0.5, 0.0)),
            "3x3 fallback must include both corners and edge midpoints: {fallback:?}"
        );
        assert!(!fallback.contains(&(0.0, 0.0)), "center (0, 0) is already covered by primary draw");
    }

    #[test]
    fn targetless_inter_draw_uav_barrier_gates_only_subsequent_targetless_draws() {
        use objc2_metal::{
            MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
            MTLDevice, MTLRenderPassDescriptor,
        };

        assert!(!targetless_inter_draw_uav_barrier(false, 0));
        assert!(!targetless_inter_draw_uav_barrier(false, 1));
        assert!(!targetless_inter_draw_uav_barrier(false, 4));
        assert!(!targetless_inter_draw_uav_barrier(true, 0));
        assert!(targetless_inter_draw_uav_barrier(true, 1));
        assert!(targetless_inter_draw_uav_barrier(true, 2));

        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.dev.newCommandQueue().expect("command queue");
        let cb = queue.commandBuffer().expect("command buffer");
        let desc = MTLRenderPassDescriptor::new();
        desc.setRenderTargetWidth(40);
        desc.setRenderTargetHeight(23);
        desc.setDefaultRasterSampleCount(1);
        let e = cb
            .renderCommandEncoderWithDescriptor(&desc)
            .expect("targetless render encoder");
        emit_targetless_uav_barrier(&e);
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "targetless Fragment->Fragment UAV barrier must encode and complete cleanly: {:?}",
            cb.error()
        );
    }

    #[test]
    fn stage_texture_bc_private_upload_and_readback_rows() {
        use super::{
            StageDir, mtl_pixel_format_block_dim, stage_texture_raw, stage_texture_transfer_bytes,
        };
        use objc2_metal::{
            MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
        };

        for bc in [
            MTLPixelFormat::BC1_RGBA,
            MTLPixelFormat::BC1_RGBA_sRGB,
            MTLPixelFormat::BC2_RGBA,
            MTLPixelFormat::BC2_RGBA_sRGB,
            MTLPixelFormat::BC3_RGBA,
            MTLPixelFormat::BC3_RGBA_sRGB,
            MTLPixelFormat::BC4_RUnorm,
            MTLPixelFormat::BC4_RSnorm,
            MTLPixelFormat::BC5_RGUnorm,
            MTLPixelFormat::BC5_RGSnorm,
            MTLPixelFormat::BC6H_RGBFloat,
            MTLPixelFormat::BC6H_RGBUfloat,
            MTLPixelFormat::BC7_RGBAUnorm,
            MTLPixelFormat::BC7_RGBAUnorm_sRGB,
        ] {
            assert_eq!(mtl_pixel_format_block_dim(bc), 4, "{bc:?} must have block_dim=4");
        }
        assert_eq!(mtl_pixel_format_block_dim(MTLPixelFormat::RGBA8Unorm), 1);
        assert_eq!(mtl_pixel_format_block_dim(MTLPixelFormat::R32Uint), 1);

        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };

        // 16x16 BC1 Private texture (4x4 blocks, 8 bytes/block -> row_pitch=32, rows=4, bytes=128).
        // Also test a 2x2 sub-block mip (rows = 2.div_ceil(4) = 1, bytes = 8).
        for (fmt, w, h, row_pitch, rows) in [
            (MTLPixelFormat::BC1_RGBA, 16usize, 16usize, 32usize, 4usize),
            (MTLPixelFormat::BC1_RGBA, 2usize, 2usize, 8usize, 1usize),
            (MTLPixelFormat::BC7_RGBAUnorm, 8usize, 8usize, 32usize, 2usize),
        ] {
            let desc = MTLTextureDescriptor::new();
            desc.setPixelFormat(fmt);
            // SAFETY: non-zero valid texture dimensions and mip count.
            unsafe {
                desc.setWidth(w);
                desc.setHeight(h);
                desc.setMipmapLevelCount(1);
            }
            desc.setStorageMode(MTLStorageMode::Private);
            desc.setUsage(MTLTextureUsage::ShaderRead);
            let tex = metal.dev.newTextureWithDescriptor(&desc).expect("private bc tex");

            let exact_bytes = row_pitch * rows;
            assert_eq!(
                stage_texture_transfer_bytes(fmt, h, row_pitch),
                exact_bytes,
                "stage_texture_transfer_bytes must use block rows (not texel height) for {fmt:?} {w}x{h}"
            );
            let upload: Vec<u8> = (0..exact_bytes)
                .map(|i| ((i * 37 + 11) & 0xff) as u8)
                .collect();
            assert!(
                stage_texture_raw(&tex, (0, 0), [0, 0], [w, h], row_pitch, StageDir::Upload(&upload)),
                "BC private upload failed for {fmt:?} {w}x{h}"
            );

            let mut readback = vec![0u8; exact_bytes];
            assert!(
                stage_texture_raw(
                    &tex,
                    (0, 0),
                    [0, 0],
                    [w, h],
                    row_pitch,
                    StageDir::Read(&mut readback),
                ),
                "BC private readback failed for {fmt:?} {w}x{h}"
            );
            assert_eq!(
                readback, upload,
                "BC private upload/readback mismatch for {fmt:?} {w}x{h}"
            );
        }
    }
}

#[cfg(test)]
mod scissor_tests {
    use super::clamped_scissor;

    #[test]
    fn a_scissor_on_a_tall_target_keeps_rows_below_its_width() {
        // Rows 5..7 of a 4x8 target: clamped to the width (4), both edges would be 4 and the
        // residency pass would skip a draw the loop still issues (#225).
        assert_eq!(clamped_scissor([0, 5, 4, 7], (4, 8)), [0, 5, 4, 7]);
        // Edges past the target clamp to its own sides.
        assert_eq!(clamped_scissor([-3, -1, 9, 20], (4, 8)), [0, 0, 4, 8]);
        assert_eq!(clamped_scissor([1, 2, 30, 3], (16, 4)), [1, 2, 16, 3]);
    }
}

#[cfg(test)]
mod compile_tests {
    use super::*;
    use baremetal_backend::backend::{RootLayout, RootParam};

    const CRASH_REFUSAL: &str = "Metal's compiler crashed on it on an earlier run";

    fn split_mesh_desc(more: &[Vec<u8>]) -> RenderPipelineDesc<'_> {
        RenderPipelineDesc {
            mesh: Some(MeshPipelineDesc {
                mesh: b"primary mesh",
                layout: None,
                amplification: Some(b"amplification"),
                amplification_layout: None,
                more,
            }),
            ps: Some(b"pixel"),
            ..Default::default()
        }
    }

    #[test]
    fn a_split_mesh_with_a_marked_later_pass_is_refused_before_compilation() {
        let dir = tempfile::tempdir().unwrap();
        let passes = [b"secondary mesh".to_vec()];
        let d = split_mesh_desc(&passes);
        let mesh = d.mesh.as_ref().unwrap();
        let later = MeshPipelineDesc { mesh: &passes[0], more: &[], ..*mesh };
        crate::disk::remember_crash_in(dir.path(), mesh_crash_key(&d, &later, None).as_bytes());

        let stages = select_render_stages::<()>(&d, None, |key| crate::disk::crashed_in(dir.path(), key), || {
            panic!("an explicit mesh needs no vertex stage identification")
        });
        assert_eq!(stages.err().as_deref(), Some(CRASH_REFUSAL));
    }

    #[test]
    fn a_guessed_mesh_is_refused_by_its_mesh_marker_after_stage_identification() {
        let dir = tempfile::tempdir().unwrap();
        let d = RenderPipelineDesc { vs: b"mesh in the vertex slot", ps: Some(b"pixel"), ..Default::default() };
        let mesh = MeshPipelineDesc {
            mesh: d.vs,
            layout: None,
            amplification: None,
            amplification_layout: None,
            more: &[],
        };
        let identified = std::cell::Cell::new(false);
        let key = mesh_crash_key(&d, &mesh, None);
        let crashed = |candidate: &[u8]| {
            if candidate == key.as_bytes() {
                assert!(identified.get(), "the mesh marker requires stage identification");
            }
            crate::disk::crashed_in(dir.path(), candidate)
        };
        let identify = || {
            identified.set(true);
            Ok((crate::msc::STAGE_MESH, ()))
        };

        assert!(matches!(select_render_stages(&d, None, crashed, identify), Ok(RenderStages::Mesh(_))));
        assert!(identified.replace(false));

        crate::disk::remember_crash_in(dir.path(), key.as_bytes());
        let stages = select_render_stages(&d, None, crashed, identify);
        assert!(identified.get());
        assert_eq!(stages.err().as_deref(), Some(CRASH_REFUSAL));
    }

    #[test]
    fn unmarked_split_mesh_passes_are_not_refused() {
        let dir = tempfile::tempdir().unwrap();
        let passes = [b"secondary mesh".to_vec()];
        let d = split_mesh_desc(&passes);
        let crashed = |key: &[u8]| crate::disk::crashed_in(dir.path(), key);
        let identify = || -> Result<(i32, ()), String> { panic!("an explicit mesh needs no vertex stage identification") };
        assert!(matches!(select_render_stages(&d, None, crashed, identify), Ok(RenderStages::Mesh(_))));

        let mesh = d.mesh.as_ref().unwrap();
        let later = MeshPipelineDesc { mesh: &passes[0], more: &[], ..*mesh };
        let later_key = mesh_crash_key(&d, &later, None);
        crate::disk::remember_crash_in(dir.path(), later_key.as_bytes());
        assert!(crashed(later_key.as_bytes()));

        let first_only = split_mesh_desc(&[]);
        assert!(matches!(select_render_stages(&first_only, None, crashed, identify), Ok(RenderStages::Mesh(_))));

        let other_passes = [b"different secondary mesh".to_vec()];
        let other = split_mesh_desc(&other_passes);
        assert!(matches!(select_render_stages(&other, None, crashed, identify), Ok(RenderStages::Mesh(_))));
    }

    #[test]
    fn ordinary_vertex_and_single_mesh_use_their_existing_markers() {
        let dir = tempfile::tempdir().unwrap();
        let d = split_mesh_desc(&[]);
        let vertex = RenderPipelineDesc { vs: d.mesh.as_ref().unwrap().mesh, ps: d.ps, ..Default::default() };
        let crashed = |key: &[u8]| crate::disk::crashed_in(dir.path(), key);
        let unexpected_stage = || -> Result<(i32, ()), String> { panic!("vertex stage identification must not run") };

        assert!(matches!(select_render_stages(&d, None, crashed, unexpected_stage), Ok(RenderStages::Mesh(_))));
        crate::disk::remember_crash_in(dir.path(), mesh_crash_key(&d, d.mesh.as_ref().unwrap(), None).as_bytes());
        assert_eq!(select_render_stages(&d, None, crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));

        assert!(matches!(select_render_stages(&vertex, None, crashed, || Ok((0, ()))), Ok(RenderStages::Vertex(()))));
        crate::disk::remember_crash_in(dir.path(), crash_key(&vertex, None).as_bytes());
        assert_eq!(select_render_stages(&vertex, None, crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));
    }

    /// A crash under one converter target must not refuse the same render or mesh stages under
    /// another, while a later run with the same target still uses the memo (#766).
    #[test]
    fn render_and_mesh_crash_memos_are_scoped_to_the_converter_target() {
        let dir = tempfile::tempdir().unwrap();
        let apple9 = Some("min-gpu-family 1009 macos 26.0.0");
        let apple10 = Some("min-gpu-family 1010 macos 26.0.0");
        let crashed = |key: &[u8]| crate::disk::crashed_in(dir.path(), key);
        let unexpected_stage = || -> Result<(i32, ()), String> { panic!("a memo refusal needs no stage identification") };

        let vertex = RenderPipelineDesc { vs: b"vertex", ps: Some(b"pixel"), ..Default::default() };
        assert_eq!(crash_key(&vertex, None), crate::disk::key(&[b"vertex", b"pixel"]));
        crate::disk::remember_crash_in(dir.path(), crash_key(&vertex, apple9).as_bytes());
        assert_eq!(select_render_stages(&vertex, apple9, crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));
        assert!(matches!(
            select_render_stages(&vertex, apple10, crashed, || Ok((0, ()))),
            Ok(RenderStages::Vertex(()))
        ));

        let mesh = split_mesh_desc(&[]);
        assert_eq!(crash_key(&mesh, None), crate::disk::key(&[b"primary mesh", b"amplification", b"pixel"]));
        crate::disk::remember_crash_in(dir.path(), crash_key(&mesh, apple9).as_bytes());
        assert_eq!(select_render_stages(&mesh, apple9, crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));
        assert!(matches!(
            select_render_stages(&mesh, apple10, crashed, unexpected_stage),
            Ok(RenderStages::Mesh(_))
        ));
    }

    #[test]
    fn pending_mesh_compile_owns_its_stages_and_layouts() {
        let (owned, key, crash) = {
            let mesh = vec![1, 2, 3];
            let object = vec![4, 5, 6];
            let pixel = vec![7, 8, 9];
            let mesh_layout = RootLayout { params: vec![RootParam::Srv { register: 3, space: 0 }], ..Default::default() };
            let object_layout = RootLayout { params: vec![RootParam::Uav { register: 4, space: 0 }], ..Default::default() };
            let d = RenderPipelineDesc {
                mesh: Some(MeshPipelineDesc {
                    mesh: &mesh,
                    layout: Some(&mesh_layout),
                    amplification: Some(&object),
                    amplification_layout: Some(&object_layout),
                    more: &[],
                }),
                ps: Some(&pixel),
                dual_source: true,
                ..Default::default()
            };
            (OwnedDesc::of(&d), render_key(&d), crash_key(&d, None))
        };
        let d = owned.desc();
        let m = d.mesh.as_ref().unwrap();
        assert_eq!(m.mesh, &[1, 2, 3]);
        assert_eq!(m.amplification, Some(&[4, 5, 6][..]));
        assert_eq!(m.layout.unwrap().params, [RootParam::Srv { register: 3, space: 0 }]);
        assert_eq!(m.amplification_layout.unwrap().params, [RootParam::Uav { register: 4, space: 0 }]);
        assert_eq!(d.ps, Some(&[7, 8, 9][..]));
        assert!(d.dual_source);
        assert_eq!(render_key(&d), key);
        assert_eq!(crash_key(&d, None), crash);
    }

    #[test]
    fn mesh_compile_identity_includes_object_stages_and_layouts() {
        let layout = RootLayout::default();
        let changed_layout = RootLayout { bounds_checked: true, ..Default::default() };
        let mut d = RenderPipelineDesc {
            mesh: Some(MeshPipelineDesc {
                mesh: &[1, 2],
                layout: Some(&layout),
                amplification: Some(&[3, 4]),
                amplification_layout: Some(&layout),
                more: &[],
            }),
            ..Default::default()
        };
        let (key, crash) = (render_key(&d), crash_key(&d, None));
        d.mesh.as_mut().unwrap().mesh = &[2, 1];
        assert_ne!(render_key(&d), key);
        assert_ne!(crash_key(&d, None), crash);
        d.mesh.as_mut().unwrap().mesh = &[1, 2];
        // A further pass is part of the pipeline; each pass is compiled, and a compiler crash
        // on it remembered, by itself.
        let passes = [vec![9u8]];
        d.mesh.as_mut().unwrap().more = &passes;
        assert_ne!(render_key(&d), key);
        assert_eq!(crash_key(&d, None), crash);
        assert_eq!(OwnedDesc::of(&d).desc().mesh.unwrap().more, &passes[..]);
        d.mesh.as_mut().unwrap().more = &[];
        d.mesh.as_mut().unwrap().amplification = Some(&[4, 3]);
        assert_ne!(render_key(&d), key);
        assert_ne!(crash_key(&d, None), crash);
        d.mesh.as_mut().unwrap().amplification = Some(&[3, 4]);
        d.mesh.as_mut().unwrap().layout = Some(&changed_layout);
        assert_ne!(render_key(&d), key);
        d.mesh.as_mut().unwrap().layout = Some(&layout);
        d.mesh.as_mut().unwrap().amplification_layout = Some(&changed_layout);
        assert_ne!(render_key(&d), key);
    }
}

#[cfg(test)]
mod transfer_tests {
    use super::*;

    #[test]
    fn transfers_are_checked_against_the_format() {
        // RGBA16Float 4x4: a row is 32 bytes.
        assert!(transfer_need(Format::Rgba16Float, [4, 4, 1], 16, 0, 1 << 20).is_err());
        assert_eq!(transfer_need(Format::Rgba16Float, [4, 4, 1], 32, 0, 128), Ok(128));
        // BC1 8x8: 2 block rows of 16 bytes; the last row needs no padding.
        assert_eq!(transfer_need(Format::Bc1, [8, 8, 1], 16, 0, 32), Ok(32));
        assert!(transfer_need(Format::Bc1, [8, 8, 1], 8, 0, 1 << 20).is_err());
        // Too short a buffer, and a 3D slice pitch below one image.
        assert!(transfer_need(Format::Rgba8Unorm, [4, 4, 1], 16, 0, 63).is_err());
        assert!(transfer_need(Format::Rgba8Unorm, [4, 4, 2], 16, 32, 1 << 20).is_err());
        assert_eq!(transfer_need(Format::Rgba8Unorm, [4, 4, 2], 16, 64, 128), Ok(128));
    }
}

#[cfg(test)]
mod render_target_tests {
    use super::*;
    use objc2_foundation::NSString;

    fn draw_green_triangles(metal: &Metal, target: &Texture, clear: Option<[f64; 4]>, viewports: &[Option<Viewport>]) {
        let pipeline = green_pipeline(metal, false, None);
        let draws: Vec<_> = viewports.iter().map(|&viewport| (&pipeline, DrawState { viewport, ..Default::default() })).collect();
        draw_triangles(metal, target, None, clear, &draws);
    }

    /// One green triangle over the whole viewport. With `depth_target` it is made for a
    /// `Depth32Float` attachment, and `compare` gives it a depth state of that comparison.
    fn green_pipeline(metal: &Metal, depth_target: bool, compare: Option<MTLCompareFunction>) -> RenderPipeline {
        let library = metal.dev.newLibraryWithSource_options_error(&NSString::from_str(r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 test_vertex(uint i [[vertex_id]]) {
                return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
            }
            fragment float4 test_fragment() { return float4(0.0, 1.0, 0.0, 1.0); }
        "#), None).expect("compile generated Metal shaders");
        let pipeline_desc = MTLRenderPipelineDescriptor::new();
        let vertex = library.newFunctionWithName(&NSString::from_str("test_vertex")).unwrap();
        let fragment = library.newFunctionWithName(&NSString::from_str("test_fragment")).unwrap();
        pipeline_desc.setVertexFunction(Some(&vertex));
        pipeline_desc.setFragmentFunction(Some(&fragment));
        // SAFETY: the descriptor has a color attachment at index 0.
        unsafe { pipeline_desc.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        if depth_target {
            pipeline_desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
        }
        let depth = compare.map(|c| {
            let d = MTLDepthStencilDescriptor::new();
            d.setDepthCompareFunction(c);
            metal.dev.newDepthStencilStateWithDescriptor(&d).unwrap()
        });
        RenderPipeline {
            pso: metal.dev.newRenderPipelineStateWithDescriptor_error(&pipeline_desc).unwrap(),
            depth,
            cull: Some(MTLCullMode::None),
            raster: Raster::default(),
            conservative: false,
            conservative_dilate: None,
            stencil: false,
            targetless: false,
            mesh: None,
            object_static: None,
            vs_static: None,
            ps_static: None,
            uses_hw_rt: false,
            tlas_root_offset: None,
        }
    }

    /// Draws one pass of `draws` (each a full-viewport triangle) into `target`, and `depth`
    /// cleared to 1.
    fn draw_triangles(metal: &Metal, target: &Texture, depth: Option<&Texture>, clear: Option<[f64; 4]>, draws: &[(&RenderPipeline, DrawState)]) {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let passes = [Pass::Render(RenderPass {
            color: vec![ColorTarget { texture: target, clear }],
            depth: depth.map(|texture| DepthTarget { texture, clear: Some(1.0), clear_stencil: None }),
            draws: draws.iter().map(|&(pipeline, state)| Draw {
                pipeline,
                topology: Topology::Triangles,
                state,
                root: RootArgs::default(),
                fragment_root: None,
                object_root: None,
                heaps: Heaps::default(),
                heap_access: Default::default(),
                resources: vec![],
                vertex_buffers: vec![],
                index_buffer: None,
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: None,
                count: None,
            }).collect(),
            barrier_before: true,
            discard_color_mask: 0,
            discard_depth: false,
        })];
        metal.submit_passes(&queue, &PassSubmission {
            passes: &passes,
            waits: &[],
            signals: &[(&fence, 1)],
        }).expect("draw green triangles");
        assert!(metal.wait(&fence, 1, 2000), "draw did not complete");
    }

    #[test]
    fn a_draw_into_a_narrowed_render_target_view_preserves_neighbors() {
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.dim = TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.mips = 2;
        desc.render_target = true;
        let texture = metal.create_texture(&desc).unwrap();
        let sentinel = |mip, slice| [17 + (mip * 40 + slice * 80) as u8, 31, 47, 255];
        for slice in 0..2 {
            for mip in 0..2 {
                let n = 8 >> mip;
                metal.upload_texture(&texture, mip, slice, &sentinel(mip, slice).repeat(n * n), n * 4, 0);
            }
        }
        let target = metal.create_texture_view(&texture, &ViewDesc {
            format: Format::Rgba8Unorm,
            dim: None,
            mips: (1, 1),
            slices: (1, 1),
            swizzle: ViewDesc::IDENTITY,
        }).expect("narrowed render target");
        assert_eq!((target.tex.width(), target.tex.height()), (4, 4));

        draw_green_triangles(&metal, &target, None, &[None]);
        for slice in 0..2 {
            for mip in 0..2 {
                let n = 8 >> mip;
                let mut data = vec![0; n * n * 4];
                metal.read_texture(&texture, mip, slice, &mut data, n * 4, 0);
                let expected = if (mip, slice) == (1, 1) { [0, 255, 0, 255] } else { sentinel(mip, slice) };
                assert!(data.as_chunks::<4>().0.iter().all(|p| *p == expected),
                        "mip {mip} slice {slice}: expected {expected:?}, got {:?}", &data[..4]);
            }
        }
    }

    /// #745 C1.2: two views of one target over the same level and slice are one attachment;
    /// a root and a view of its first level/slice match; another level, slice or texture does not.
    #[test]
    fn views_of_the_same_level_are_the_same_attachment() {
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.dim = TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.mips = 2;
        desc.render_target = true;
        let texture = metal.create_texture(&desc).unwrap();
        let other = metal.create_texture(&desc).unwrap();
        let view = |t: &Texture, mip, slice| {
            metal
                .create_texture_view(
                    t,
                    &ViewDesc {
                        format: Format::Rgba8Unorm,
                        dim: None,
                        mips: (mip, 1),
                        slices: (slice, 1),
                        swizzle: ViewDesc::IDENTITY,
                    },
                )
                .unwrap()
        };
        let (a, b) = (view(&texture, 0, 1), view(&texture, 0, 1));
        assert!(metal.same_attachment(&a, &b), "one level and slice through two views");
        assert!(metal.same_attachment(&a, &a));
        assert!(!metal.same_attachment(&a, &view(&texture, 1, 1)), "another level");
        assert!(!metal.same_attachment(&a, &view(&texture, 0, 0)), "another slice");
        assert!(!metal.same_attachment(&a, &view(&other, 0, 1)), "another texture");
        assert!(!metal.same_attachment(&texture, &other));
        assert!(same_attachment_tex(&a, &b));
        let mut plain = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        plain.render_target = true;
        let root = metal.create_texture(&plain).unwrap();
        let root_view = metal
            .create_texture_view(
                &root,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        assert!(metal.same_attachment(&root, &root_view), "root and view of mip0/slice0");
        assert!(
            !metal.same_attachment(&texture, &view(&texture, 0, 0)),
            "full array root vs one slice"
        );
    }

    #[test]
    fn min_anisotropy_parser_and_eligibility_rules() {
        assert_eq!(parse_min_anisotropy(None), 0);
        assert_eq!(parse_min_anisotropy(Some("")), 0);
        assert_eq!(parse_min_anisotropy(Some("0")), 0);
        assert_eq!(parse_min_anisotropy(Some("1")), 0);
        assert_eq!(parse_min_anisotropy(Some("8")), 8);
        assert_eq!(parse_min_anisotropy(Some("16")), 16);
        assert_eq!(parse_min_anisotropy(Some("32")), 16);
        assert_eq!(parse_min_anisotropy(Some("bad")), 0);
        // Non-anisotropic samplers (max_anisotropy == 1: LinearClamp shadow/probe/atlas/LUT) stay at 1.
        assert_eq!(effective_anisotropy(1, true, 16), 1);
        assert_eq!(effective_anisotropy(1, false, 16), 1);
        // Anisotropic samplers (max_anisotropy == 2/4/8) upgrade to min_aniso when eligible.
        assert_eq!(effective_anisotropy(2, true, 16), 16);
        assert_eq!(effective_anisotropy(4, true, 8), 8);
        assert_eq!(effective_anisotropy(8, true, 16), 16);
        assert_eq!(effective_anisotropy(16, true, 8), 16);
        assert_eq!(effective_anisotropy(4, false, 16), 4);
        assert_eq!(effective_anisotropy(4, true, 0), 4);

        // Dynamic sampler eligibility: LinearClamp (max_anisotropy == 1) is rejected; aniso > 1 accepted.
        let trilinear_data = SamplerDesc {
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Filter::Linear,
            address: [Address::Clamp; 3],
            max_anisotropy: 1,
            compare: None,
            reduction: SamplerReduction::WeightedAverage,
            lod_min: 0.0,
            lod_max: f32::MAX,
            border_color: BorderColor::TransparentBlack,
        };
        assert!(!dynamic_af_eligible(&trilinear_data));
        let aniso_2 = SamplerDesc { max_anisotropy: 2, ..trilinear_data };
        let aniso_4 = SamplerDesc { max_anisotropy: 4, ..trilinear_data };
        let aniso_8 = SamplerDesc { max_anisotropy: 8, ..trilinear_data };
        assert!(dynamic_af_eligible(&aniso_2));
        assert!(dynamic_af_eligible(&aniso_4));
        assert!(dynamic_af_eligible(&aniso_8));
        assert!(!dynamic_af_eligible(&SamplerDesc {
            compare: Some(Compare::LessEqual),
            ..aniso_4
        }));
        assert!(!dynamic_af_eligible(&SamplerDesc {
            reduction: SamplerReduction::Minimum,
            ..aniso_4
        }));

        // Static sampler eligibility: D3D12_FILTER_MIN_MAG_MIP_LINEAR (0x15) stays untouched;
        // D3D12_FILTER_ANISOTROPIC (0x55) is eligible; comparison (0xd5) / min (0x155) stay ineligible.
        assert!(!static_af_eligible(0x15));
        assert!(static_af_eligible(0x55));
        assert!(!static_af_eligible(0xd5));
        assert!(!static_af_eligible(0x155));
    }

    /// `BAREMETAL_HAZARD_UNTRACKED`: device buffers/textures are Untracked; flag-off keeps Tracked.
    #[test]
    fn hazard_untracked_opt_in_untracks_buffers_and_textures() {
        let off = Metal::new().expect("Metal device");
        assert!(!off.hazard_untracked);
        let heap = off.create_heap(HeapKind::Resource, 1).unwrap();
        assert_eq!(
            heap.buf.as_ref().unwrap().hazardTrackingMode(),
            MTLHazardTrackingMode::Tracked
        );
        let tex = off.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        assert_eq!(tex.tex.hazardTrackingMode(), MTLHazardTrackingMode::Tracked);
        let chained = Order::new(&off.dev, false);
        assert!(chained.single.is_some(), "flag-off keeps the single fence chain");

        let on = Metal::new().expect("Metal device").with_hazard_untracked(true);
        assert!(on.hazard_untracked);
        let heap = on.create_heap(HeapKind::Resource, 1).unwrap();
        assert_eq!(
            heap.buf.as_ref().unwrap().hazardTrackingMode(),
            MTLHazardTrackingMode::Untracked
        );
        let tex = on.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        assert_eq!(tex.tex.hazardTrackingMode(), MTLHazardTrackingMode::Untracked);
        let waves = Order::new(&on.dev, true);
        assert!(waves.single.is_none(), "hazard_untracked uses barrier-only fence waves");
    }

    /// Flag-off defaults for the three ported opt-in GPU switches stay bit-identical to HEAD.
    #[test]
    fn ported_gpu_perf_switches_default_off() {
        assert!(!baremetal_core::switches::HAZARD_UNTRACKED.on_for(None));
        assert!(!baremetal_core::switches::METAL_STORE_ELIDE.on_for(None));
        assert!(!baremetal_core::switches::METAL_FOLD_RENDER_CLEARS.on_for(None));
        assert!(!baremetal_core::switches::COMPUTE_DEPGRAPH.on_for(None));
        assert!(!baremetal_core::switches::COMPUTE_FUSION.on_for(None));
        assert!(baremetal_core::switches::HAZARD_UNTRACKED.on_for(Some(std::ffi::OsStr::new("1"))));
        assert!(baremetal_core::switches::METAL_STORE_ELIDE.on_for(Some(std::ffi::OsStr::new("1"))));
        assert!(baremetal_core::switches::COMPUTE_DEPGRAPH.on_for(Some(std::ffi::OsStr::new("1"))));
        assert!(baremetal_core::switches::COMPUTE_FUSION.on_for(Some(std::ffi::OsStr::new("1"))));
    }

    #[test]
    fn default_viewport_restores_the_full_target_in_the_same_pass() {
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        desc.render_target = true;
        let target = metal.create_texture(&desc).unwrap();
        let half = Viewport {
            x: 0.0,
            y: 0.0,
            width: 8.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        draw_green_triangles(&metal, &target, Some([0.0; 4]), &[Some(half), None]);

        let mut pixels = [0; 16 * 16 * 4];
        metal.read_texture(&target, 0, 0, &mut pixels, 16 * 4, 0);
        assert_eq!(pixels.as_chunks::<4>().0[8 * 16 + 12], [0, 255, 0, 255],
                   "the second draw must reach (12, 8) outside the first viewport");
    }

    /// Metal returning no depth-stencil state is an error of the pipeline that needs one, not a
    /// host panic (#501).
    #[test]
    fn a_refused_depth_state_fails_the_pipeline() {
        let metal = Metal::new().expect("Metal device");
        let pso = green_pipeline(&metal, true, None).pso;
        let desc = RenderPipelineDesc { depth: Some(Format::D32Float), depth_test: Some((true, Compare::Less)), ..Default::default() };
        REFUSE_DEPTH_STATE.with(|r| r.set(true));
        let made = metal.finish_render(
            &desc,
            CompiledRender { pso: pso.clone(), mesh: None, conservative_dilate: None },
        );
        REFUSE_DEPTH_STATE.with(|r| r.set(false));
        assert!(made.is_err(), "a pipeline without its depth state must not be made");
        assert!(
            metal
                .finish_render(&desc, CompiledRender { pso, mesh: None, conservative_dilate: None })
                .unwrap()
                .depth
                .is_some()
        );
    }

    /// The state bound when a draw without depth state follows one with is made with the device,
    /// not while encoding: a pass encodes even when Metal would make no more (#501).
    #[test]
    fn the_default_depth_state_is_not_made_while_encoding() {
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        desc.render_target = true;
        let target = metal.create_texture(&desc).unwrap();
        let mut desc = TextureDesc::d2(Format::D32Float, 16, 16);
        desc.render_target = true;
        let depth = metal.create_texture(&desc).unwrap();
        let plain = green_pipeline(&metal, true, None);
        let always = green_pipeline(&metal, true, Some(MTLCompareFunction::Always));
        REFUSE_DEPTH_STATE.with(|r| r.set(true));
        draw_triangles(&metal, &target, Some(&depth), Some([0.0; 4]), &[
            (&always, DrawState::default()),
            (&plain, DrawState::default()),
        ]);
        let again = Metal::new();
        REFUSE_DEPTH_STATE.with(|r| r.set(false));
        assert!(again.is_err(), "a device without a default depth state must not be made");
    }

    /// `BAREMETAL_ENCODE_DEDUP`: an identical bind is skipped, a changed one is sent, a new
    /// encoder (a fresh `SentRender`) binds again, and with the switch off everything is sent.
    #[test]
    fn encode_dedup_skips_what_the_encoder_already_holds() {
        let mut sent = SentRender { held: Held::new(true), ..Default::default() };
        assert!(sent.held.args_changed(0, &[1, 2, 3]));
        assert!(!sent.held.args_changed(0, &[1, 2, 3]));
        assert!(sent.held.args_changed(3, &[1, 2, 3]), "another stage's slot is its own");
        assert!(sent.held.args_changed(0, &[1, 2, 4]));
        assert!(sent.vertex_changed(1, (0x10, 0)));
        assert!(!sent.vertex_changed(1, (0x10, 0)));
        assert!(sent.vertex_changed(1, (0x10, 64)));
        assert!(sent.held.used.insert((1, 1, 1)) && !sent.held.used.insert((1, 1, 1)));
        let mut fresh = SentRender { held: Held::new(true), ..Default::default() };
        assert!(fresh.held.args_changed(0, &[1, 2, 4]) && fresh.vertex_changed(1, (0x10, 64)));
        let mut off = SentRender::default();
        assert!(off.held.args_changed(0, &[1]) && off.held.args_changed(0, &[1]));
        assert!(off.vertex_changed(1, (0x10, 0)) && off.vertex_changed(1, (0x10, 0)));
    }

    #[test]
    fn set_if_changed_sends_only_new_values() {
        let mut last = None;
        assert!(set_if_changed(&mut last, 3));
        assert!(!set_if_changed(&mut last, 3));
        assert!(set_if_changed(&mut last, 4));
        assert_eq!(last, Some(4));
    }

    #[test]
    fn each_draw_keeps_its_own_state_when_repeated_state_is_not_resent() {
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        desc.render_target = true;
        let target = metal.create_texture(&desc).unwrap();
        let mut desc = TextureDesc::d2(Format::D32Float, 16, 16);
        desc.render_target = true;
        let depth = metal.create_texture(&desc).unwrap();
        let plain = green_pipeline(&metal, true, None);
        let never = green_pipeline(&metal, true, Some(MTLCompareFunction::Never));
        let half = |x| Some(Viewport { x, y: 0.0, width: 8.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 });
        let top_left = DrawState { viewport: half(0.0), scissor: Some([0, 0, 16, 8]), ..Default::default() };
        let bottom_right = DrawState { viewport: half(8.0), scissor: Some([0, 8, 16, 16]), ..Default::default() };
        draw_triangles(&metal, &target, Some(&depth), Some([0.0; 4]), &[
            (&plain, top_left),
            // Another pipeline and depth state, the whole target: nothing passes `Never`.
            (&never, DrawState::default()),
            // Back to the default depth state, with another viewport and scissor; then the same.
            (&plain, bottom_right),
            (&plain, bottom_right),
        ]);

        let mut pixels = [0; 16 * 16 * 4];
        metal.read_texture(&target, 0, 0, &mut pixels, 16 * 4, 0);
        let px = pixels.as_chunks::<4>().0;
        for (x, y, green) in [(4, 4, true), (12, 4, false), (4, 12, false), (12, 12, true)] {
            let want = if green { [0, 255, 0, 255] } else { [0; 4] };
            assert_eq!(px[y * 16 + x], want, "pixel ({x}, {y})");
        }
    }
}

#[cfg(test)]
mod rt_no_pfv_tests {
    use super::*;

    fn rt(format: Format) -> TextureDesc {
        let mut d = TextureDesc::d2(format, 64, 64);
        d.render_target = true;
        d
    }

    fn make(m: &Metal, d: &TextureDesc, sample_count: usize, no_pfv: bool) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let td = MTLTextureDescriptor::new();
        td.setTextureType(tex_type(d.dim));
        td.setPixelFormat(pixel_format(d.format));
        unsafe {
            td.setWidth(d.width);
            td.setHeight(d.height);
            td.setDepth(1);
            td.setArrayLength(if d.dim == TexDim::D2Array { d.depth_or_layers } else { 1 });
            td.setMipmapLevelCount(d.mips);
            if sample_count > 1 {
                td.setTextureType(MTLTextureType::Type2DMultisample);
                td.setSampleCount(sample_count);
            }
        }
        td.setUsage(texture_usage_for(d, sample_count, no_pfv));
        td.setStorageMode(MTLStorageMode::Private);
        m.dev.newTextureWithDescriptor(&td).expect("test texture")
    }

    #[test]
    fn rt_no_pfv_omits_pixel_format_view_only_on_safe_concrete_rt_and_depth() {
        let m = Metal::new().expect("Metal device");
        let pfv = MTLTextureUsage::PixelFormatView;

        for format in [
            Format::Rgba16Float,
            Format::Rg11b10Float,
            Format::Rgb10a2Unorm,
            Format::Rg16Float,
            Format::R16Float,
            Format::R32Float,
            Format::D32Float,
            Format::D16Unorm,
        ] {
            let d = rt(format);
            assert!(texture_usage_for(&d, 1, false).contains(pfv), "{format:?}");
            assert!(!omits_pixel_format_view(&d, 1, false));
            assert!(omits_pixel_format_view(&d, 1, true), "{format:?}");
            let tex = make(&m, &d, 1, true);
            assert!(!tex.usage().contains(pfv), "{format:?} should omit PixelFormatView");
            let keep = make(&m, &d, 1, false);
            assert!(keep.usage().contains(pfv), "{format:?} default keeps PixelFormatView");
        }

        for format in [
            Format::Rgba8Unorm,
            Format::Bgra8Unorm,
            Format::Rgba8UnormSrgb,
            Format::Bgra8UnormSrgb,
            Format::D32FloatS8,
            Format::Rgb9e5Float,
            Format::R32Uint,
        ] {
            let d = rt(format);
            assert!(!omits_pixel_format_view(&d, 1, true), "{format:?}");
            let tex = make(&m, &d, 1, true);
            assert!(tex.usage().contains(pfv), "{format:?} must keep PixelFormatView");
        }
        assert!(!omits_pixel_format_view(&rt(Format::Bc1), 1, true));
        assert!(texture_usage_for(&rt(Format::Bc1), 1, true).contains(pfv));

        let mut uav = rt(Format::Rgba16Float);
        uav.unordered_access = true;
        assert!(!omits_pixel_format_view(&uav, 1, true));
        assert!(make(&m, &uav, 1, true).usage().contains(pfv));

        let safe = rt(Format::Rgba16Float);
        assert!(!omits_pixel_format_view(&safe, 4, true), "MSAA");
        assert!(make(&m, &safe, 4, true).usage().contains(pfv));

        let mut array = rt(Format::Rgba16Float);
        array.dim = TexDim::D2Array;
        array.depth_or_layers = 2;
        assert!(!omits_pixel_format_view(&array, 1, true));
        assert!(make(&m, &array, 1, true).usage().contains(pfv));

        let mut mips = rt(Format::Rgba16Float);
        mips.mips = 4;
        assert!(!omits_pixel_format_view(&mips, 1, true));
        assert!(make(&m, &mips, 1, true).usage().contains(pfv));
    }
}

#[cfg(test)]
mod inline_fill_tests {
    use super::*;
    use crate::backend::{BarrierBefore, ComputeBackend, Dispatch, RootArgs};
    use crate::mem::{Region, page_size};

    const AFFINE: &[u8] = include_bytes!("../tests/affine.dxil");
    const N: usize = 64;
    const DEADBEEF: u32 = 0xDEAD_BEEF;

    fn metal() -> Option<Metal> {
        let mut m = crate::msc::test_resource(Metal::new())?;
        m.inline_compute_fills = true;
        Some(m)
    }

    fn dispatch<'a>(
        m: &Metal,
        p: &'a crate::metal::Pipeline,
        buf: &'a Buffer,
        src: *const u8,
        dst: *const u8,
    ) -> Dispatch<'a, Metal> {
        Dispatch {
            pipeline: p,
            root: RootArgs::default()
                .constants(&[1u32, 0])
                .address(m.gpu_address(buf, src))
                .address(m.gpu_address(buf, dst)),
            resources: vec![buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }
    }

    #[test]
    fn inline_fill_eligibility_rejects_copies_and_oversized_fills() {
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        assert!(inline_fill_eligible(&[
            BlitOp::Fill { dst: (&buf, at(0)), len: 1, value: 0xEF },
            BlitOp::Fill { dst: (&buf, at(1)), len: 1, value: 0xBE },
            BlitOp::Fill { dst: (&buf, at(2)), len: 1, value: 0xAD },
            BlitOp::Fill { dst: (&buf, at(3)), len: 1, value: 0xDE },
        ]));
        assert!(!inline_fill_eligible(&[BlitOp::Fill {
            dst: (&buf, at(0)),
            len: 65,
            value: 1,
        }]));
        assert!(!inline_fill_eligible(&[BlitOp::Copy {
            src: (&buf, at(0)),
            dst: (&buf, at(8)),
            len: 4,
        }]));
        assert!(!inline_fill_eligible(&[]));
    }

    #[test]
    fn inline_fill_keeps_one_compute_encoder_for_compute_blit_compute() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = metal() else { return };
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(3 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize, o: usize| unsafe { region.ptr.add(i * part + o) as *const u8 };
        // SAFETY: region is live shared memory for the test.
        unsafe {
            std::ptr::write_bytes(region.ptr, 0, 3 * part);
            for i in 0..N {
                region.ptr.cast::<u32>().add(i).write_volatile(0x1111_1111);
            }
        }
        let marker = part;
        let bytes = DEADBEEF.to_le_bytes();
        let d0 = dispatch(&m, &p, &buf, at(0, 0), at(0, 0));
        let d1 = dispatch(&m, &p, &buf, at(1, 0), at(2, 0));
        let fills: Vec<_> = bytes
            .iter()
            .enumerate()
            .map(|(i, &value)| BlitOp::Fill {
                dst: (&buf, at(1, i)),
                len: 1,
                value,
            })
            .collect();
        let passes = [
            Pass::Compute(std::slice::from_ref(&d0)),
            Pass::Blit(fills),
            Pass::Compute(std::slice::from_ref(&d1)),
        ];
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        m.test_encode_counts.set((0, 0));
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&fence, 1, 5000));
        assert_eq!(m.test_encode_counts.get(), (1, 0), "one compute encoder, no blit");
        // SAFETY: GPU finished; marker and copy are inside the region.
        let got = unsafe { region.ptr.add(marker).cast::<u32>().read_volatile() };
        let copied = unsafe { region.ptr.add(2 * part).cast::<u32>().read_volatile() };
        assert_eq!(got, DEADBEEF, "inline fills wrote the marker");
        assert_eq!(copied, DEADBEEF, "second compute read the marker");
    }

    #[test]
    fn inline_fill_writes_noncontiguous_offsets_and_buffers() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = metal() else { return };
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let region = Region::new(2 * page_size(), None).unwrap();
        let buf_a = m.wrap_title_memory(region.ptr, page_size()).unwrap();
        let buf_b = m
            .wrap_title_memory(unsafe { region.ptr.add(page_size()) }, page_size())
            .unwrap();
        let at_a = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let at_b = |o: usize| unsafe { region.ptr.add(page_size() + o) as *const u8 };
        unsafe {
            std::ptr::write_bytes(region.ptr, 0, 2 * page_size());
        }
        let d0 = dispatch(&m, &p, &buf_a, at_a(0), at_a(0));
        let d1 = dispatch(&m, &p, &buf_a, at_a(0), at_a(0));
        let fills = vec![
            BlitOp::Fill { dst: (&buf_a, at_a(0)), len: 1, value: 0x11 },
            BlitOp::Fill { dst: (&buf_a, at_a(8)), len: 1, value: 0x22 },
            BlitOp::Fill { dst: (&buf_b, at_b(4)), len: 2, value: 0x33 },
        ];
        let passes = [
            Pass::Compute(std::slice::from_ref(&d0)),
            Pass::Blit(fills),
            Pass::Compute(std::slice::from_ref(&d1)),
        ];
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        m.test_encode_counts.set((0, 0));
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&fence, 1, 5000));
        assert_eq!(m.test_encode_counts.get().1, 0);
        unsafe {
            assert_eq!(region.ptr.read_volatile(), 0x11);
            assert_eq!(region.ptr.add(8).read_volatile(), 0x22);
            assert_eq!(region.ptr.add(page_size() + 4).read_volatile(), 0x33);
            assert_eq!(region.ptr.add(page_size() + 5).read_volatile(), 0x33);
        }
    }

    #[test]
    fn inline_fill_orders_overlapping_fills_on_concurrent_encoder() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = metal() else { return };
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        unsafe {
            std::ptr::write_bytes(region.ptr, 0, page_size());
        }
        let d0 = dispatch(&m, &p, &buf, at(256), at(512));
        let d1 = dispatch(&m, &p, &buf, at(0), at(1024));
        // Repeated overlapping fills to offset 0 (split into separate dispatches inside one
        // concurrent encoder because the second offset rewinds to 0): final bytes must equal 0x5A.
        let fills = vec![
            BlitOp::Fill { dst: (&buf, at(0)), len: 16, value: 0x11 },
            BlitOp::Fill { dst: (&buf, at(0)), len: 16, value: 0x22 },
            BlitOp::Fill { dst: (&buf, at(0)), len: 16, value: 0x33 },
            BlitOp::Fill { dst: (&buf, at(0)), len: 16, value: 0x5A },
        ];
        let passes = [
            Pass::Compute(std::slice::from_ref(&d0)),
            Pass::Blit(fills),
            Pass::Compute(std::slice::from_ref(&d1)),
        ];
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        m.test_encode_counts.set((0, 0));
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&fence, 1, 5000));
        assert_eq!(m.test_encode_counts.get().1, 0, "inline fills stayed inside compute encoder");
        for i in 0..16 {
            let got = unsafe { region.ptr.add(i).read_volatile() };
            assert_eq!(got, 0x5A, "byte {i} after ordered overlapping inline fills");
            let copied = unsafe { region.ptr.add(1024 + i).read_volatile() };
            assert_eq!(copied, 0x5A, "second compute saw final inline fill byte {i}");
        }
    }

    #[test]
    fn oversized_or_copy_blit_falls_back_to_blit_encoder() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = metal() else { return };
        let p = m.create_compute_pipeline(AFFINE).unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        unsafe {
            std::ptr::write_bytes(region.ptr, 0, page_size());
        }
        let d0 = dispatch(&m, &p, &buf, at(0), at(0));
        let d1 = dispatch(&m, &p, &buf, at(0), at(0));
        for (label, blits) in [
            (
                "copy",
                vec![BlitOp::Copy {
                    src: (&buf, at(0)),
                    dst: (&buf, at(64)),
                    len: 4,
                }],
            ),
            (
                "large fill",
                vec![BlitOp::Fill {
                    dst: (&buf, at(128)),
                    len: 65,
                    value: 0xAB,
                }],
            ),
        ] {
            let passes = [
                Pass::Compute(std::slice::from_ref(&d0)),
                Pass::Blit(blits),
                Pass::Compute(std::slice::from_ref(&d1)),
            ];
            let q = m.create_queue().unwrap();
            let fence = m.create_fence(0).unwrap();
            m.test_encode_counts.set((0, 0));
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
            assert!(m.wait(&fence, 1, 5000), "{label}");
            let (computes, blits) = m.test_encode_counts.get();
            assert!(computes >= 2, "{label}: expected separate compute encoders, got {computes}");
            assert_eq!(blits, 1, "{label}: expected a real blit encoder");
        }
        // SAFETY: GPU finished; fill range is inside the region.
        let filled = unsafe { std::slice::from_raw_parts(region.ptr.add(128), 65) };
        assert!(filled.iter().all(|&b| b == 0xAB));
    }
}

#[cfg(test)]
mod owed_tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::mem::{Region, page_size};

    /// `BAREMETAL_PASS_TIMING`: each pass of a submission is timed on the GPU and kept under its key;
    /// a pass that writes 64 MiB takes longer than ones of a few bytes.
    #[test]
    fn pass_timing_times_each_pass_and_ranks_the_long_one_first() {
        // Declared first, so dropped after the region: a recovery of every flight
        // (`a_lost_command_buffer_pays_what_it_owes`) must not pay these fills once it is unmapped.
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_pass_timing();
        let Some(timing) = &m.pass_timing else {
            eprintln!("no timestamp counters at stage boundaries; skipped");
            return;
        };
        const BIG: usize = 64 << 20;
        let region = Region::new(BIG + page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        let fill = |o: usize, len: usize| BlitOp::Fill { dst: (&buf, at(o)), len, value: 7 };
        let passes = [
            Pass::Blit(vec![fill(BIG, 8)]),
            Pass::Blit(vec![fill(0, BIG / 2), fill(BIG / 2, BIG / 2)]),
            Pass::Blit(vec![fill(BIG + 64, 8), fill(BIG + 128, 8), fill(BIG + 192, 8)]),
        ];
        let signals = [(&fence, 1)];
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }).unwrap();
        assert!(m.wait(&fence, 1, 5000));
        // The completed handler runs after the fence: wait for it.
        let start = std::time::Instant::now();
        let (keys, buffers) = loop {
            let (keys, buffers) = timing.snapshot();
            if buffers > 0 || start.elapsed().as_secs() > 5 {
                break (keys, buffers);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert_eq!(buffers, 1, "one command buffer counted");
        let ticks = |k: &str| keys.iter().find(|e| e.0 == k).map(|e| (e.1, e.2));
        let big = ticks("blit 2 ops").expect("the big pass is timed");
        let small = ticks("blit 1 ops").expect("the first pass is timed");
        let three = ticks("blit 3 ops").expect("the last pass is timed");
        assert_eq!((big.0, small.0, three.0), (1, 1, 1), "{keys:?}");
        // Not against the first pass: it also carries the command buffer's start on the GPU (0.5 to
        // 1.4 ms in loaded runs, more than the 64 MiB fill).
        assert!(big.1 > three.1, "64 MiB takes longer than the 24-byte pass: {keys:?}");
        // SAFETY: inside the region; the GPU is done with it.
        assert_eq!(unsafe { *region.ptr.add(BIG - 1) }, 7, "the passes still ran");
    }

    /// `BAREMETAL_PASS_TIMING=1` + `BAREMETAL_PASS_TIMING_SPLIT_COMPUTE=1`: splits a multi-program
    /// compute pass into one timed encoder per contiguous pipeline run so `pass timing by program:`
    /// reports exact individual GPU time per shader (`shared == 0`).
    #[test]
    fn pass_timing_split_compute_samples_each_program_run_individually() {
        use crate::backend::{BarrierBefore, Dispatch};
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = Metal::for_shader_test() else { return };
        let m = m.with_pass_timing_split_compute();
        let Some(timing) = &m.pass_timing else {
            eprintln!("no timestamp counters at stage boundaries; skipped");
            return;
        };
        const AFFINE: &[u8] = include_bytes!("../tests/affine.dxil");
        const N: usize = 4096;
        let p_a = m.create_compute_pipeline(AFFINE).unwrap();
        let p_b = m.create_compute_pipeline(AFFINE).unwrap();
        m.name_pipeline(&p_a, "prog_a");
        m.name_pipeline(&p_b, "prog_b");

        let part = (N * 4).next_multiple_of(page_size());
        let region = Region::new(2 * part, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let at = |i: usize| -> *mut u32 {
            // SAFETY: i < 2, inside the region.
            unsafe { region.ptr.add(i * part).cast() }
        };
        for j in 0..N {
            // SAFETY: GPU idle before submit.
            unsafe {
                at(0).add(j).write_volatile(j as u32);
                at(1).add(j).write_volatile(0);
            }
        }
        let gpu = |i: usize| m.gpu_address(&buf, at(i).cast());
        let mk = |pipe, mul: u32, add: u32| Dispatch {
            pipeline: pipe,
            root: RootArgs::default()
                .constants(&[mul, add])
                .address(gpu(0))
                .address(gpu(1)),
            resources: vec![&buf],
            heaps: Default::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        };
        // One multi-program compute pass: [A, A, B, A] -> 3 contiguous runs.
        let dispatches = [
            mk(&p_a, 1, 0),
            mk(&p_a, 2, 1),
            mk(&p_b, 3, 2),
            mk(&p_a, 4, 3),
        ];
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Compute(&dispatches)],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&fence, 1, 5000));
        let start = std::time::Instant::now();
        let (progs, shared, buffers) = loop {
            let snap = timing.program_snapshot();
            if snap.2 > 0 || start.elapsed().as_secs() > 5 {
                break snap;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert_eq!(buffers, 1);
        assert_eq!(shared, 0, "split compute runs must have 0 shared multi-program ticks");
        let a = progs.iter().find(|p| p.0 == "prog_a").expect("prog_a timed");
        let b = progs.iter().find(|p| p.0 == "prog_b").expect("prog_b timed");
        assert_eq!(a.1, 3, "prog_a ran 3 dispatches across 2 runs");
        assert_eq!(b.1, 1, "prog_b ran 1 dispatch");
        assert!(a.2 > 0.0 && b.2 > 0.0, "both programs recorded GPU ticks: {progs:?}");
        // SAFETY: GPU completed `fence = 1`.
        assert_eq!(unsafe { at(1).add(5).read_volatile() }, 4 * 5 + 3);
    }

    /// A submission of more passes than a command buffer takes goes in several, in order: every
    /// pass runs and the fence is signalled once the last has.
    #[test]
    fn a_long_submission_is_cut_into_command_buffers_of_at_most_n_passes() {
        // Declared first, so dropped after the region: a recovery of every flight
        // (`a_lost_command_buffer_pays_what_it_owes`) must not pay these fills once it is unmapped.
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_passes_per_buffer(8);
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        // Each pass fills its own 8 bytes; the last one also overwrites the first pass's.
        let mut passes: Vec<_> = (0..20u8)
            .map(|n| Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(usize::from(n) * 8)), len: 8, value: n + 1 }]))
            .collect();
        passes.push(Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(0)), len: 8, value: 0xEE }]));
        let signals = [(&fence, 1)];
        let before = m.command_buffers();
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }).unwrap();
        assert_eq!(m.command_buffers() - before, 3, "21 passes, 8 to a command buffer");
        assert!(m.wait(&fence, 1, 5000), "the last piece signals");
        // SAFETY: inside the region; the GPU is done with it.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 20 * 8) };
        assert_eq!(&bytes[..8], &[0xEE; 8], "the pieces ran in order");
        for n in 1..20 {
            assert_eq!(&bytes[n * 8..][..8], &[n as u8 + 1; 8], "pass {n}");
        }

        // 0: the whole submission in one command buffer.
        let m = m.with_passes_per_buffer(0);
        let before = m.command_buffers();
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&fence, 2)] }).unwrap();
        assert_eq!(m.command_buffers() - before, 1);
        assert!(m.wait(&fence, 2, 5000));
    }

    /// A piece of a split submission that cannot start (the queue gives no command buffer) loses
    /// its passes, but not what the submission's last piece would have raised after them (#10):
    /// once the last committed piece has run, the lost passes' fills are written, the fence is
    /// signalled and the queue's order event raised, so the queue's next command buffer runs at
    /// once instead of waiting for `recover_lost`.
    #[test]
    fn a_piece_that_cannot_start_still_raises_the_fence_and_order_event() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_passes_per_buffer(4);
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order event is in play
        let fence = m.create_fence(0).unwrap();
        // 12 passes, three pieces of 4: pass n fills its own 8 bytes with n + 1.
        let passes: Vec<_> = (0..12u8)
            .map(|n| Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(usize::from(n) * 8)), len: 8, value: n + 1 }]))
            .collect();
        FAIL_AFTER_PIECE.with(|f| f.set(Some(1)));
        let before = m.command_buffers();
        let signals = [(&fence, 1)];
        let failed = m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals });
        FAIL_AFTER_PIECE.with(|f| f.set(None));
        let failed = failed.unwrap_err();
        assert!(failed.committed);
        assert_eq!(failed.refused, (4..12).collect::<Vec<_>>());
        assert_eq!(m.command_buffers() - before, 1, "only the first piece committed");
        assert!(m.wait(&fence, 1, 5000), "the fence signal was lost with the piece that never started");
        // SAFETY: inside the region; the GPU is done with it, and the refund was paid before the
        // fence was raised.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 12 * 8) };
        for n in 0..12 {
            assert_eq!(&bytes[n * 8..][..8], &[n as u8 + 1; 8], "pass {n}");
        }
        assert_eq!(q.2.signaledValue(), q.3.get(), "the order event reached what the submission owes");
        // The queue's next command buffer waits for that order value: it runs at once.
        let started = std::time::Instant::now();
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &[], signals: &[(&fence, 2)] }).unwrap();
        assert!(m.wait(&fence, 2, 5000), "the next submission of the queue was held");
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }

    /// A split submission whose piece event cannot be made never commits and leaves the queue's
    /// order value as it was: the queue's next command buffer does not wait for a value nothing
    /// raises (#10).
    #[test]
    fn a_split_submission_without_its_piece_event_leaves_the_queue_order_untouched() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_passes_per_buffer(4);
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.set(true);
        let fence = m.create_fence(0).unwrap();
        let passes: Vec<_> = (0..8u8)
            .map(|n| Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(usize::from(n) * 8)), len: 8, value: n + 1 }]))
            .collect();
        let order = q.3.get();
        FAIL_PIECE_EVENT.with(|f| f.set(true));
        let failed = m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&fence, 1)] });
        let failed = failed.unwrap_err();
        assert!(!failed.committed);
        assert_eq!(q.3.get(), order, "the queue's order value moved for a submission that never committed");
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &[], signals: &[(&fence, 1)] }).unwrap();
        assert!(m.wait(&fence, 1, 5000), "the next submission of the queue was held");
    }

    /// A refused pass's fills are re-encoded in its command buffer (#80) before the queue's order
    /// event is raised (#478): the queue's next command buffer waits for nothing but that event,
    /// and an event signal covers only the work encoded before it. So once the order event has
    /// reached the submission's value, the whole fill has landed. With the event signalled before
    /// the fill, it was reached while the 64 MiB fill still ran.
    #[test]
    fn a_refused_pass_fills_land_before_the_queue_order_event() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        const BIG: usize = 64 << 20;
        let region = Region::new(BIG + page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order event is in play
        let fence = m.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&buf, region.ptr as *const u8),
            len: BIG,
            value: 7,
        }])];
        REFUSE_BLITS.with(|r| r.set(0b1));
        let failed = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        );
        REFUSE_BLITS.with(|r| r.set(0));
        let failed = failed.unwrap_err();
        assert!(failed.committed);
        assert_eq!(failed.refused, [0], "the blit pass was refused");
        // What the queue's next command buffer waits for: as soon as it is reached, the fill's
        // last word is read.
        let value = q.3.get();
        let start = std::time::Instant::now();
        while q.2.signaledValue() < value {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "the order event was never raised"
            );
            std::hint::spin_loop();
        }
        // SAFETY: inside the region; the GPU wrote it before raising the order event.
        let last = unsafe { region.ptr.add(BIG - 1).read_volatile() };
        assert_eq!(
            last, 7,
            "the order event was raised before the refused pass's fill landed"
        );
        assert!(m.wait(&fence, 1, 5000), "the fence signal still landed");
        // SAFETY: inside the region; the GPU is done with it.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, BIG) };
        assert!(
            bytes.iter().step_by(4096).all(|&b| b == 7),
            "the refused pass's fill was re-encoded"
        );
    }

    /// A refused pass's fills whose re-encode Metal refuses too (no blit encoder for the command
    /// buffer, again) are not lost: the queue's order event and the fence signals are held off the
    /// GPU, and the completion handler writes the fills on the CPU after the command buffer's
    /// passes have run, then raises them. Signalled on the GPU anyway, the fence and the order
    /// event were reached with the fill never written.
    #[test]
    fn a_refused_pass_fills_that_cannot_be_re_encoded_are_paid_before_the_signals() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let len = page_size();
        let region = Region::new(2 * len, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order event is in play
        let fence = m.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&buf, region.ptr as *const u8),
            len,
            value: 7,
        }])];
        REFUSE_BLITS.with(|r| r.set(0b11)); // the pass, then its fills' re-encode
        let failed = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        );
        REFUSE_BLITS.with(|r| r.set(0));
        let failed = failed.unwrap_err();
        assert!(failed.committed);
        assert_eq!(failed.refused, [0], "the blit pass was refused");
        let value = q.3.get();
        let start = std::time::Instant::now();
        while q.2.signaledValue() < value {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "the order event was never raised"
            );
            std::hint::spin_loop();
        }
        // SAFETY: inside the region; written before the order event was raised.
        let first = unsafe { region.ptr.read_volatile() };
        assert_eq!(
            first, 7,
            "the order event was raised with the refused pass's fill never written"
        );
        assert!(m.wait(&fence, 1, 5000), "the fence signal still landed");
        // SAFETY: inside the region; written before the fence was raised.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, len) };
        assert!(
            bytes.iter().all(|&b| b == 7),
            "the fence was raised with the refused pass's fill never written"
        );
    }

    /// The same at a piece boundary of a split submission: a refused pass's fills whose re-encode
    /// is refused hold the piece event, which releases the next piece; the piece's completion
    /// writes them, then raises it. Signalled on the GPU anyway, the next piece and the fence
    /// went on with the fill never written.
    #[test]
    fn a_piece_refused_fills_that_cannot_be_re_encoded_are_paid_before_the_piece_event() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_passes_per_buffer(1);
        let len = page_size();
        let region = Region::new(2 * len, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.set(true);
        let fence = m.create_fence(0).unwrap();
        let passes = [
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&buf, at(0)),
                len,
                value: 7,
            }]),
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&buf, at(len)),
                len,
                value: 9,
            }]),
        ];
        REFUSE_BLITS.with(|r| r.set(0b11)); // the first pass, then its fills' re-encode
        let failed = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        );
        REFUSE_BLITS.with(|r| r.set(0));
        let failed = failed.unwrap_err();
        assert!(failed.committed);
        assert_eq!(failed.refused, [0], "the first blit pass was refused");
        assert!(m.wait(&fence, 1, 5000), "the fence signal still landed");
        // SAFETY: inside the region; written before the fence was raised.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 2 * len) };
        assert!(
            bytes[..len].iter().all(|&b| b == 7),
            "the next piece went on with the refused pass's fill never written"
        );
        assert!(bytes[len..].iter().all(|&b| b == 9), "the next piece ran");
    }

    /// A refused pass's fills re-encoded after a kept blit pass land after it (the re-encode waits
    /// on the order fence): where both write, the refused pass's later value stays. A guard of the
    /// re-encode's path behind a kept pass: on an M-series GPU it also passed with that wait
    /// taken out (Metal kept the two blit encoders in order on its own).
    #[test]
    fn a_refused_pass_fills_land_after_a_kept_blit_pass_before_it() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        const BIG: usize = 64 << 20;
        let region = Region::new(BIG + page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.set(true);
        let fence = m.create_fence(0).unwrap();
        let passes = [
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&buf, at(0)),
                len: BIG,
                value: 5,
            }]),
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&buf, at(BIG - 4096)),
                len: 4096,
                value: 7,
            }]),
        ];
        REFUSE_BLITS.with(|r| r.set(0b10)); // the second pass only; its fills' re-encode is kept
        let failed = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            },
        );
        REFUSE_BLITS.with(|r| r.set(0));
        let failed = failed.unwrap_err();
        assert!(failed.committed);
        assert_eq!(failed.refused, [1], "the second blit pass was refused");
        assert!(m.wait(&fence, 1, 5000), "the fence signal landed");
        // SAFETY: inside the region; the GPU is done with it.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, BIG) };
        assert!(
            bytes[..BIG - 4096].iter().step_by(4096).all(|&b| b == 5),
            "the kept pass ran"
        );
        assert!(
            bytes[BIG - 4096..].iter().all(|&b| b == 7),
            "the re-encoded fill ran after the kept pass"
        );
    }

    /// On a queue the host does not order (no residency sets), held fills still come before the
    /// queue's next command buffer: Metal's hazard tracking orders it after the GPU work of the
    /// one that held them, not after that one's completion handler writes them, so it waits for
    /// the queue's order event, which the handler raises after the fills. Without that wait the
    /// next command buffer read the word before the fill, and the fill then overwrote the newer
    /// value it wrote. Held by the last command buffer, then at a piece boundary (the piece
    /// event, which the later pieces wait for).
    #[test]
    fn held_fills_land_before_the_next_command_buffer_of_an_unordered_queue() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        for split in [false, true] {
            let m = Metal::new()
                .unwrap()
                .with_passes_per_buffer(usize::from(split));
            const BIG: usize = 16 << 20;
            let region = Region::new(BIG + 3 * page_size(), None).unwrap();
            let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
            // SAFETY: inside the region.
            let at = |o: usize| unsafe { region.ptr.add(o) };
            let (word, copy, other) = (BIG, BIG + page_size(), BIG + 2 * page_size());
            let q = m.create_queue().unwrap();
            q.1.set(false); // no residency sets: only Metal's hazard tracking orders the queue
            let fill = |o: usize, len: usize, value: u8| BlitOp::Fill {
                dst: (&buf, at(o) as *const u8),
                len,
                value,
            };
            for round in 0..10 {
                // SAFETY: inside the region; the GPU is done with it.
                unsafe { std::ptr::write_bytes(region.ptr, 0, region.len) };
                let (a, b) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
                let held = [
                    Pass::Blit(vec![fill(0, BIG, 5)]),
                    Pass::Blit(vec![fill(word, 4096, 7)]),
                    Pass::Blit(vec![fill(other, 16, 1)]),
                ];
                // The second pass and its fills' re-encode are refused: in one command buffer
                // the re-encode comes after the third pass, in pieces before it.
                REFUSE_BLITS.with(|r| r.set(if split { 0b0110 } else { 0b1010 }));
                let failed = m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &held,
                        signals: &[(&a, 1)],
                    },
                );
                REFUSE_BLITS.with(|r| r.set(0));
                assert_eq!(
                    failed.unwrap_err().refused,
                    [1],
                    "split {split}: the second pass was refused"
                );
                // The queue's next command buffer reads the word, then writes a newer value.
                let next = [
                    Pass::Blit(vec![BlitOp::Copy {
                        src: (&buf, at(word) as *const u8),
                        dst: (&buf, at(copy) as *const u8),
                        len: 4096,
                    }]),
                    Pass::Blit(vec![fill(word, 4096, 9)]),
                ];
                m.submit_passes(
                    &q,
                    &PassSubmission {
                        waits: &[],
                        passes: &next,
                        signals: &[(&b, 1)],
                    },
                )
                .unwrap();
                assert!(
                    m.wait(&a, 1, 5000),
                    "split {split} round {round}: the held fence signal landed"
                );
                assert!(
                    m.wait(&b, 1, 5000),
                    "split {split} round {round}: the next submission ran"
                );
                // A late completion handler of the first command buffer would write the word now.
                std::thread::sleep(std::time::Duration::from_millis(20));
                // SAFETY: inside the region; the GPU is done with it.
                let (read, last) = unsafe { (at(copy).read_volatile(), at(word).read_volatile()) };
                assert_eq!(
                    read, 7,
                    "split {split} round {round}: the next command buffer read the word before the held fill"
                );
                assert_eq!(
                    last, 9,
                    "split {split} round {round}: the held fill overwrote the next command buffer's value"
                );
            }
        }
    }

    /// A piece of a split submission that the GPU fails (here one the test drops: its passes and
    /// its release of the next piece do not run, as when the GPU fails it) pays its own value
    /// writes on the CPU and lets the next piece go; the later pieces still run on the GPU, and the
    /// fence is signalled by the last one. Nothing is paid twice: a write made after the fence was
    /// reached stays.
    #[test]
    fn a_failed_earlier_piece_pays_its_own_writes_and_the_later_pieces_still_run() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_passes_per_buffer(4);
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order event is in play
        let fence = m.create_fence(0).unwrap();
        // 12 passes, three pieces of 4: pass n fills its own 8 bytes with n + 1.
        let passes: Vec<_> = (0..12u8)
            .map(|n| Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(usize::from(n) * 8)), len: 8, value: n + 1 }]))
            .collect();
        let check = |first: u8, signal: u64| {
            DROP_PIECE.with(|d| d.set(Some(1)));
            let before = m.command_buffers();
            let signals = [(&fence, signal)];
            m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }).unwrap();
            DROP_PIECE.with(|d| d.set(None));
            assert_eq!(m.command_buffers() - before, 3);
            assert!(m.wait(&fence, signal, 5000), "the later pieces did not run");
            // SAFETY: inside the region; the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 12 * 8) };
            for n in 0..12 {
                assert_eq!(&bytes[n * 8..][..8], &[n as u8 + first; 8], "pass {n}");
            }
        };
        check(1, 1);
        // The title writes over the first piece's words once it has seen the fence: a second
        // payment of the failed piece would undo that.
        // SAFETY: inside the region; the GPU is done with it.
        unsafe { std::ptr::write_bytes(region.ptr, 0xCD, 8) };
        let after = [(&fence, 2)];
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &[], signals: &after }).unwrap();
        assert!(m.wait(&fence, 2, 5000));
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 8) }, [0xCD; 8], "paid twice");
        assert_eq!(q.2.signaledValue(), 2, "the order event went past what the submissions owe");
        // Again from zeros: the failed piece's words come from the CPU, the rest from the GPU.
        // SAFETY: inside the region; the GPU is idle.
        unsafe { std::ptr::write_bytes(region.ptr, 0, 12 * 8) };
        check(1, 3);
    }

    #[test]
    fn a_failed_command_buffer_is_paid_on_the_cpu() {
        // Declared first, so dropped after the region: a recovery of every flight
        // (`a_lost_command_buffer_pays_what_it_owes`) must not pay these fills once it is unmapped.
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) };
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order event is in play
        let fence = m.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![
            BlitOp::Fill { dst: (&buf, at(64) as *const u8), len: 8, value: 0xAB },
            BlitOp::Copy { src: (&buf, at(0) as *const u8), dst: (&buf, at(256) as *const u8), len: 16 },
        ])];
        let (s5, s7, s9) = ([(&fence, 5)], [(&fence, 7)], [(&fence, 9)]);
        let sub = |signals| PassSubmission { waits: &[], passes: &passes, signals };
        // The recovery a submission signalling the fence to 7 would owe, built as `submit_passes` does.
        q.3.set(3);
        let owed = Owed::new(&q, &sub(&s7), true);
        owed.recover();
        // SAFETY: bounds as above.
        let bytes = unsafe { std::slice::from_raw_parts(at(60), 16) };
        assert_eq!(bytes, [0, 0, 0, 0, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0, 0, 0, 0]);
        // SAFETY: inside the region.
        assert_eq!(unsafe { *at(256) }, 0, "copies are not replayed");
        assert_eq!(m.completed(&fence), 7);
        assert_eq!(q.2.signaledValue(), 3);
        // An older submission failing later does not lower anything.
        Owed::new(&q, &sub(&s5), false).recover();
        assert_eq!(m.completed(&fence), 7);
        // A normal submission after it still completes: the queue is not stuck behind the order value.
        m.submit_passes(&q, &sub(&s9)).unwrap();
        assert!(m.wait(&fence, 9, 5000), "queue stuck after recovery");
    }

    #[test]
    fn repeated_recovery_preserves_the_waiters_write() {
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![BlitOp::Fill { dst: (&buf, region.ptr), len: 8, value: 0xAB }])];
        let signals = [(&fence, 7)];
        let owed = Owed::new(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }, false);
        let word = region.ptr.cast::<[u8; 8]>();

        owed.recover();
        assert_eq!(m.completed(&fence), 7);
        // SAFETY: these eight bytes are inside the live region. Only this thread accesses them.
        unsafe {
            assert_eq!(word.read(), [0xAB; 8]);
            word.write([0xCD; 8]);
        }
        owed.recover();
        // SAFETY: same region and exclusive access as above.
        assert_eq!(unsafe { word.read() }, [0xCD; 8]);
    }

    /// A command buffer Metal never reports on (here one waiting for an event nobody signals) is
    /// found once it is old enough, and what it owes is paid: the fill and the fence signal the
    /// title's queues wait for.
    #[test]
    fn a_lost_command_buffer_pays_what_it_owes() {
        let _alone = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let q = m.create_queue().unwrap();
        let (never, fence) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        let passes = [Pass::Blit(vec![BlitOp::Fill { dst: (&buf, region.ptr as *const u8), len: 8, value: 0x5A }])];
        let (waits, signals) = ([(&never, 1)], [(&fence, 3)]);
        m.submit_passes(&q, &PassSubmission { waits: &waits, passes: &passes, signals: &signals }).unwrap();
        // Not old enough by either rule: nothing is lost.
        let (long, zero) = (std::time::Duration::from_secs(3600), std::time::Duration::ZERO);
        assert_eq!(recover_lost_after(long, long), 0);
        assert_eq!(m.completed(&fence), 0);
        // Other tests' command buffers may be in flight too (those that do not mind): at least ours.
        assert!(recover_lost_after(long, zero) >= 1);
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 8) }, [0x5A; 8]);
        assert_eq!(m.completed(&fence), 3);
        // Let it finish: a late completion of a recovered command buffer changes nothing.
        never.0.setSignaledValue(1);
        let after = [(&fence, 4)];
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &[], signals: &after }).unwrap();
        assert!(m.wait(&fence, 4, 5000), "the queue runs on behind the recovered command buffer");
    }

    /// A stop wakes a command buffer asleep on an event nobody signals, as a title's queues are
    /// when the process is told to stop: it completes on the GPU (its fence is reached by the GPU,
    /// not paid), and nothing is left in flight.
    #[test]
    fn a_stop_wakes_command_buffers_waiting_on_events_nobody_signals() {
        let _alone = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let q = m.create_queue().unwrap();
        let (never, fence) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        let (waits, signals) = ([(&never, 1)], [(&fence, 3)]);
        m.submit_passes(&q, &PassSubmission { waits: &waits, passes: &[], signals: &signals }).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(m.completed(&fence), 0, "the command buffer sleeps on its wait");
        let (in_flight, left) =
            wake_and_drain(&[never.0.clone(), q.2.clone()], std::time::Duration::from_secs(5), std::time::Duration::from_secs(5));
        assert!(in_flight >= 1);
        assert_eq!(left, 0, "every command buffer completed on the GPU");
        assert_eq!(m.completed(&fence), 3);
        // The events a stop wakes are tracked as they are made, and let go with them.
        let tracked = |e: &Retained<ProtocolObject<dyn MTLSharedEvent>>| {
            EVENTS.lock().unwrap().0.iter().any(|w| w.load().is_some_and(|t| Retained::as_ptr(&t) == Retained::as_ptr(e)))
        };
        assert!(tracked(&never.0) && tracked(&q.2));
    }

    /// A command buffer the stop's raised events do not wake (here asleep on an event the stop
    /// does not know; in a game, one still running on the GPU) gets the longer wait: one that
    /// completes within it is not left behind, and one that never does is paid and left after
    /// `longest`, not before and not much after.
    #[test]
    fn a_stop_waits_longer_for_command_buffers_its_events_do_not_wake() {
        let _alone = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let ms = std::time::Duration::from_millis;
        let m = Metal::new().unwrap();
        let q = m.create_queue().unwrap();
        // Finishes 300 ms into the stop: past the first wait, within the longer one.
        let (late, fence) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        m.submit_passes(&q, &PassSubmission { waits: &[(&late, 1)], passes: &[], signals: &[(&fence, 2)] }).unwrap();
        let event = late.0.clone();
        struct Send<T>(T);
        // SAFETY: test only; Metal's shared events may be signalled from any thread.
        unsafe impl<T> std::marker::Send for Send<T> {}
        let event = Send(event);
        let finisher = std::thread::spawn(move || {
            let event = event;
            std::thread::sleep(ms(300));
            event.0.setSignaledValue(1);
        });
        let started = std::time::Instant::now();
        let (in_flight, left) = wake_and_drain(&[], ms(50), ms(3000));
        finisher.join().unwrap();
        assert!(in_flight >= 1);
        assert_eq!(left, 0, "it completed within the longer wait");
        assert_eq!(m.completed(&fence), 2, "on the GPU");
        assert!(started.elapsed() < ms(2500), "the stop goes on once nothing is in flight");
        // Never completes: left after the bound, its debt paid.
        let (never, owed) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        m.submit_passes(&q, &PassSubmission { waits: &[(&never, 1)], passes: &[], signals: &[(&owed, 4)] }).unwrap();
        let started = std::time::Instant::now();
        let (_, left) = wake_and_drain(&[], ms(50), ms(400));
        let took = started.elapsed();
        assert_eq!(left, 1);
        assert!(took >= ms(400) && took < ms(1500), "bounded: {took:?}");
        assert_eq!(m.completed(&owed), 4, "what it owed is paid on the CPU");
        never.0.setSignaledValue(1);
    }


    /// A stop empties the residency sets it tracks, so nothing it made stays resident.
    #[test]
    fn a_stop_empties_the_residency_sets() {
        use objc2_foundation::NSObjectProtocol;
        let m = Metal::new().unwrap();
        if !m.dev.respondsToSelector(objc2::sel!(newResidencySetWithDescriptor:error:)) {
            return;
        }
        let set = track_residency_set(m.dev.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()).unwrap());
        let buf = m.dev.newBufferWithLength_options(1 << 20, MTLResourceOptions::StorageModePrivate).unwrap();
        set.addAllocation(ProtocolObject::from_ref(&*buf));
        set.commit();
        assert_eq!(set.allocationCount(), 1);
        assert!(SETS.lock().unwrap().0.iter().any(|w| w.load().is_some_and(|t| Retained::as_ptr(&t) == Retained::as_ptr(&set))));
        assert!(release_sets(std::slice::from_ref(&set)) >= 1 << 20);
        assert_eq!(set.allocationCount(), 0);
    }

    /// Fills attached after a piece commit (a later `next_piece` failed: the piece boundary
    /// stopped those passes from being encoded) are paid once the piece's GPU passes have run:
    /// by the completion handler, or at once when it already ran (#80). Either way the waiter
    /// that released the piece saw the writes only after the GPU's earlier passes.
    /// A last committed piece the GPU never reports on (or one left at a stop) has no completion
    /// handler: its recovery pays what later pieces that never started owe, fills then signals,
    /// and an attach after it pays at once (#10).
    #[test]
    fn recovery_pays_the_refund_of_pieces_that_never_started() {
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        unsafe { std::ptr::write_bytes(region.ptr, 0xEE, 16) };
        let event = m.dev.newSharedEvent().unwrap();
        let owed = Owed::of(vec![], &[], 0);
        owed.attach_refund(vec![BlitOp::Fill { dst: (&buf, region.ptr as *const u8), len: 8, value: 0x11 }], vec![(event.clone(), 3)]);
        assert_eq!(event.signaledValue(), 0, "not paid while in flight");
        owed.recover();
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 8) }, [0x11; 8], "the refunded fill");
        assert_eq!(event.signaledValue(), 3, "the refunded signal");
        owed.attach_refund(vec![BlitOp::Fill { dst: (&buf, unsafe { region.ptr.add(8) } as *const u8), len: 8, value: 0x22 }], vec![(event.clone(), 4)]);
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr.add(8), 8) }, [0x22; 8], "paid at once after the recovery");
        assert_eq!(event.signaledValue(), 4);
    }

    #[test]
    fn fills_attached_after_a_piece_commit_are_paid_by_the_completion() {
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        unsafe { std::ptr::write_bytes(region.ptr, 0xEE, 16) };
        let owed = std::sync::Arc::new(Owed::of(vec![], &[], 0));

        // In flight: an attach is stored, not paid (the completion pays it in the GPU's order).
        owed.attach_refund(vec![BlitOp::Fill { dst: (&buf, region.ptr as *const u8), len: 8, value: 0x11 }], Vec::new());
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 16) }, [0xEE; 16], "not paid while in flight");

        // The completion handler: the flag goes up, then what is attached is paid.
        owed.completed.store(true, std::sync::atomic::Ordering::Release);
        owed.pay_refund();
        // SAFETY: inside the region; the GPU is done with it.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 16) };
        assert_eq!(&bytes[..8], &[0x11; 8], "paid by the completion");
        assert_eq!(&bytes[8..], &[0xEE; 8], "and only the attached range");

        // An attach that races a finished completion pays at once (the order is the same).
        owed.attach_refund(vec![BlitOp::Fill { dst: (&buf, unsafe { region.ptr.add(8) } as *const u8), len: 8, value: 0x22 }], Vec::new());
        // SAFETY: inside the region.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 16) };
        assert_eq!(&bytes[8..], &[0x22; 8], "paid at once past the completion");
        // Paid once only: a second payment writes nothing.
        // SAFETY: inside the region.
        unsafe { std::ptr::write_bytes(region.ptr, 0x44, 16) };
        owed.pay_refund();
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 16) }, [0x44; 16], "nothing paid twice");
    }

    /// The race the attach has with the completion handler: the attach stores its fills, the
    /// handler runs (flag up, pays them), the title writes a newer value, and only then does the
    /// attach see the flag and pay. The fills are paid once, by the handler; the newer value stays.
    #[test]
    fn a_completion_between_an_attach_and_its_flag_check_pays_the_fills_once() {
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let owed = Owed::of(vec![], &[], 0);
        // The attach's store (its first half).
        owed.refund.lock().unwrap().fills.push((buf.buf.clone(), 0, 8, 0x11));
        // The completion handler, in between.
        owed.completed.store(true, std::sync::atomic::Ordering::Release);
        owed.pay_refund();
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 8) }, [0x11; 8], "the handler paid");
        // The title writes a newer value; then the attach's second half sees the flag and pays.
        // SAFETY: inside the region.
        unsafe { std::ptr::write_bytes(region.ptr, 0x33, 8) };
        assert!(owed.completed.load(std::sync::atomic::Ordering::Acquire));
        owed.pay_refund();
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 8) }, [0x33; 8], "not paid again over it");
    }

    /// A real piece committed through `commit_piece`: Metal runs its completion handler (the
    /// block must reach Metal as a block and stay alive), which pays a fill attached after the
    /// commit, once.
    #[test]
    fn a_committed_piece_pays_its_attached_fills_from_the_completion_handler() {
        // Declared first, so dropped after the region: a recovery of every flight
        // (`a_lost_command_buffer_pays_what_it_owes`) must not pay these fills once it is unmapped.
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        unsafe { std::ptr::write_bytes(region.ptr, 0xEE, 16) };
        let q = m.create_queue().unwrap();
        let cb = m.new_command_buffer(&q).unwrap();
        let owed = m.commit_piece(&q, &cb, Owed::of(vec![], &[], 0), 1, None);
        owed.attach_refund(vec![BlitOp::Fill { dst: (&buf, region.ptr as *const u8), len: 8, value: 0x11 }], Vec::new());
        cb.waitUntilCompleted();
        // The handler raises the flag before it pays: wait for the bytes.
        let start = std::time::Instant::now();
        // SAFETY: inside the region; volatile, as the handler's thread writes it.
        while unsafe { region.ptr.read_volatile() } != 0x11 {
            assert!(start.elapsed() < std::time::Duration::from_secs(10), "the completion handler never paid");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        // SAFETY: inside the region; the GPU is done with it.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 16) };
        assert_eq!(&bytes[..8], &[0x11; 8], "paid");
        assert_eq!(&bytes[8..], &[0xEE; 8], "and only the attached range");
        // SAFETY: inside the region.
        unsafe { std::ptr::write_bytes(region.ptr, 0x33, 8) };
        owed.pay_refund();
        // SAFETY: inside the region.
        assert_eq!(unsafe { std::slice::from_raw_parts(region.ptr, 8) }, [0x33; 8], "paid once");
    }

    #[test]
    fn recovery_writes_the_fills_before_it_signals() {
        struct Send<T>(T);
        // SAFETY: test only; the recovery runs on one other thread while this one only reads.
        unsafe impl<T> std::marker::Send for Send<T> {}
        let m = Metal::new().unwrap();
        let len = 64 << 20;
        let region = Region::new(len, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![BlitOp::Fill { dst: (&buf, region.ptr as *const u8), len, value: 1 }])];
        let signals = [(&fence, 1)];
        let owed = Send(Owed::new(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }, false));
        let t = std::thread::spawn(move || {
            let owed = owed;
            owed.0.recover();
        });
        while fence.0.signaledValue() < 1 {
            std::hint::spin_loop();
        }
        // SAFETY: inside the region; read as the title would once the fence is reached.
        let last = unsafe { std::ptr::read_volatile(region.ptr.add(len - 1)) };
        t.join().unwrap();
        assert_eq!(last, 1, "the fence was reached before the fill it covers was written");
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::*;

    #[test]
    fn linear_sampler_reductions_use_distinct_metal_settings() {
        use objc2_foundation::NSObjectProtocol;
        let d = SamplerDesc {
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Filter::Linear,
            ..SamplerDesc::default()
        };
        let sd = dynamic_sampler_descriptor(&d);
        if !sd.respondsToSelector(objc2::sel!(setReductionMode:)) {
            return;
        }
        for (reduction, expected) in [
            (SamplerReduction::Minimum, MTLSamplerReductionMode::Minimum),
            (SamplerReduction::Maximum, MTLSamplerReductionMode::Maximum),
        ] {
            set_sampler_reduction(&sd, &SamplerDesc { reduction, ..d });
            assert_eq!(sd.reductionMode(), expected);
        }
    }

    #[test]
    fn linear_samplers_return_minimum_average_and_maximum_on_apple10() {
        use objc2_foundation::NSString;

        if !baremetal_core::switch_on!(baremetal_core::switches::SAMPLER_REDUCTION) {
            return;
        }
        let metal = Metal::new().expect("Metal device");
        if !metal.dev.supportsFamily(MTLGPUFamily::Apple10) {
            eprintln!("sampler reduction requires Apple10");
            return;
        }
        let source = metal.create_texture(&TextureDesc {
            mips: 2, ..TextureDesc::d2(Format::R32Float, 2, 2)
        }).unwrap();
        let data: Vec<_> = [0f32, 1., 2., 3.].into_iter().flat_map(f32::to_ne_bytes).collect();
        metal.upload_texture(&source, 0, 0, &data, 8, 0);
        metal.upload_texture(&source, 1, 0, &1.5f32.to_ne_bytes(), 4, 0);
        let output = metal.create_texture(&TextureDesc {
            unordered_access: true, ..TextureDesc::d2(Format::R32Float, 1, 1)
        }).unwrap();
        let source_code = NSString::from_str(r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void measure(texture2d<float> input [[texture(0)]],
                                texture2d<float, access::write> output [[texture(1)]],
                                sampler filter [[sampler(0)]]) {
                output.write(input.sample(filter, float2(0.5), level(0)), uint2(0));
            }
        "#);
        let lib = metal.dev.newLibraryWithSource_options_error(&source_code, None).unwrap();
        let function = lib.newFunctionWithName(&NSString::from_str("measure")).unwrap();
        let pipeline = metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap();
        let queue = metal.dev.newCommandQueue().unwrap();
        let desc = SamplerDesc {
            min: Filter::Linear, mag: Filter::Linear, mip: Filter::Linear,
            ..SamplerDesc::default()
        };
        for (reduction, expected) in [
            (SamplerReduction::Minimum, 0.0),
            (SamplerReduction::WeightedAverage, 1.5),
            (SamplerReduction::Maximum, 3.0),
        ] {
            let sampler = metal.create_sampler(&SamplerDesc { reduction, ..desc }).unwrap();
            let cb = queue.commandBuffer().unwrap();
            let encoder = cb.computeCommandEncoder().unwrap();
            encoder.setComputePipelineState(&pipeline);
            // SAFETY: these are the three bindings declared by measure.
            unsafe {
                encoder.setTexture_atIndex(Some(&source.tex), 0);
                encoder.setTexture_atIndex(Some(&output.tex), 1);
                encoder.setSamplerState_atIndex(Some(&sampler.0), 0);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, 1]));
            encoder.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            let mut result = [0; 4];
            metal.read_texture(&output, 0, 0, &mut result, 4, 0);
            assert_eq!(f32::from_ne_bytes(result), expected, "{reduction:?}");
        }
    }

    #[test]
    fn dynamic_samplers_apply_the_metal_border_descriptor() {
        for (color, expected) in [
            (BorderColor::TransparentBlack, MTLSamplerBorderColor::TransparentBlack),
            (BorderColor::OpaqueBlack, MTLSamplerBorderColor::OpaqueBlack),
            (BorderColor::OpaqueWhite, MTLSamplerBorderColor::OpaqueWhite),
        ] {
            let desc = dynamic_sampler_descriptor(&SamplerDesc {
                address: [Address::Border, Address::Clamp, Address::Mirror],
                border_color: color,
                ..SamplerDesc::default()
            });
            assert_eq!(desc.sAddressMode(), MTLSamplerAddressMode::ClampToBorderColor);
            assert_eq!(desc.tAddressMode(), MTLSamplerAddressMode::ClampToEdge);
            assert_eq!(desc.rAddressMode(), MTLSamplerAddressMode::MirrorRepeat);
            assert_eq!(desc.borderColor(), expected);
        }
    }

    #[test]
    fn dynamic_samplers_sample_their_border_color_and_keep_distinct_cache_keys() {
        use objc2_foundation::NSString;

        const GREEN: [u8; 4] = [0, 255, 0, 255];
        let metal = Metal::new().expect("Metal device");
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        metal.upload_texture(&source, 0, 0, &GREEN.repeat(4), 8, 0);
        let mut output_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 1);
        output_desc.render_target = true;
        let output = metal.create_texture(&output_desc).unwrap();

        let library = metal.dev.newLibraryWithSource_options_error(&NSString::from_str(r#"
            #include <metal_stdlib>
            using namespace metal;

            vertex float4 test_vertex(uint i [[vertex_id]]) {
                return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
            }
            fragment float4 test_fragment(
                float4 position [[position]],
                texture2d<float> tex [[texture(0)]],
                sampler s [[sampler(0)]]
            ) {
                const float2 uv[] = {
                    float2(-0.25, 0.25), float2(0.25, 0.25),
                    float2(1.25, 0.25), float2(0.25, -0.25),
                };
                return tex.sample(s, uv[uint(position.x)]);
            }
        "#), None).expect("compile generated Metal shader source");

        let desc = MTLRenderPipelineDescriptor::new();
        let vertex = library.newFunctionWithName(&NSString::from_str("test_vertex")).unwrap();
        let fragment = library.newFunctionWithName(&NSString::from_str("test_fragment")).unwrap();
        desc.setVertexFunction(Some(&vertex));
        desc.setFragmentFunction(Some(&fragment));
        // SAFETY: color attachment 0 exists.
        unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        let pipeline = metal.dev.newRenderPipelineStateWithDescriptor_error(&desc).unwrap();
        let queue = metal.dev.newCommandQueue().unwrap();

        let sample = |sampler: &ProtocolObject<dyn MTLSamplerState>| {
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: color attachment 0 exists.
            let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(&output.tex));
            a.setLoadAction(MTLLoadAction::Clear);
            a.setClearColor(MTLClearColor { red: 1.0, green: 0.0, blue: 1.0, alpha: 1.0 });
            a.setStoreAction(MTLStoreAction::Store);
            let cb = queue.commandBuffer().unwrap();
            let e = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
            e.setRenderPipelineState(&pipeline);
            // SAFETY: the generated fragment shader uses texture and sampler slot 0, and
            // the vertex shader draws a fullscreen triangle using vertex IDs 0 through 2.
            unsafe {
                e.setFragmentTexture_atIndex(Some(&source.tex), 0);
                e.setFragmentSamplerState_atIndex(Some(sampler), 0);
                e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            e.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());

            let mut bytes = [0; 16];
            metal.read_texture(&output, 0, 0, &mut bytes, 16, 0);
            *bytes.as_chunks::<4>().0.first_chunk::<4>().unwrap()
        };

        // Independently construct the edge sampler the old dynamic path used.
        let edge_desc = MTLSamplerDescriptor::new();
        edge_desc.setMinFilter(MTLSamplerMinMagFilter::Nearest);
        edge_desc.setMagFilter(MTLSamplerMinMagFilter::Nearest);
        edge_desc.setMipFilter(MTLSamplerMipFilter::Nearest);
        edge_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        edge_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        edge_desc.setRAddressMode(MTLSamplerAddressMode::ClampToEdge);
        edge_desc.setSupportArgumentBuffers(true);
        let legacy_edge = metal.dev.newSamplerStateWithDescriptor(&edge_desc).unwrap();
        assert_eq!(sample(&legacy_edge), [GREEN; 4]);

        let cases = [
            (Address::Border, BorderColor::OpaqueWhite, [255; 4]),
            (Address::Border, BorderColor::OpaqueBlack, [0, 0, 0, 255]),
            (Address::Border, BorderColor::TransparentBlack, [0; 4]),
            (Address::Clamp, BorderColor::TransparentBlack, GREEN),
        ];
        let cached_before = metal.samplers.borrow().len();
        let mut ids = std::collections::HashSet::new();
        for (mode, border_color, outside) in cases {
            let key = SamplerDesc {
                address: [mode, Address::Clamp, Address::Clamp],
                border_color,
                ..SamplerDesc::default()
            };
            let sampler = metal.create_sampler(&key).unwrap();
            let id = resource_id(sampler.0.gpuResourceID());
            assert!(ids.insert(id), "two distinct samplers shared an ID");
            let repeated = metal.create_sampler(&key).unwrap();
            assert_eq!(resource_id(repeated.0.gpuResourceID()), id, "repeat lookup changed cache identity");

            let pixels = sample(&sampler.0);
            assert_eq!(pixels, [outside, GREEN, outside, GREEN], "{mode:?}, {border_color:?}");
            println!("{mode:?} {border_color:?}: {pixels:?}");
        }
        assert_eq!(metal.samplers.borrow().len(), cached_before + cases.len());
    }

    #[test]
    fn a_sampler_in_a_heap_keeps_its_id() {
        let m = Metal::new().unwrap();
        let desc = |min_mag| SamplerDesc {
            min: min_mag,
            mag: min_mag,
            ..SamplerDesc::default()
        };
        let id = |s: &Sampler| resource_id(s.0.gpuResourceID());
        // The host drops its sampler once the ID is in the heap; a later one must not take that ID.
        let first = id(&m.create_sampler(&desc(Filter::Nearest)).unwrap());
        let second = id(&m.create_sampler(&desc(Filter::Linear)).unwrap());
        assert_ne!(first, second, "a freed sampler's ID was reused while a heap still names it");
        assert_eq!(id(&m.create_sampler(&desc(Filter::Nearest)).unwrap()), first, "samplers are shared by descriptor");
    }

    #[test]
    fn heap_samplers_keep_distinct_ids_for_independent_min_and_mag_filters() {
        use MTLSamplerMinMagFilter as MetalFilter;

        let m = Metal::new().unwrap();
        let nearest = SamplerDesc::default();
        let cases = [
            (nearest, (MetalFilter::Nearest, MetalFilter::Nearest)),
            (SamplerDesc { min: Filter::Linear, ..nearest }, (MetalFilter::Linear, MetalFilter::Nearest)),
            (SamplerDesc { mag: Filter::Linear, ..nearest }, (MetalFilter::Nearest, MetalFilter::Linear)),
        ];
        let id = |key: &SamplerDesc| resource_id(m.create_sampler(key).unwrap().0.gpuResourceID());
        // Like a heap entry, keep just the ID after creating each sampler.
        let mut ids = std::collections::HashSet::new();
        let first = id(&nearest);
        for (key, expected) in cases {
            let desc = dynamic_sampler_descriptor(&key);
            assert_eq!((desc.minFilter(), desc.magFilter()), expected);
            assert!(ids.insert(id(&key)), "distinct filter pairs shared a sampler ID");
        }
        assert_eq!(id(&nearest), first, "samplers are shared by descriptor");
    }
}

#[cfg(test)]
mod heap_set_tests {
    use super::*;

    /// Whether `gone` holds once the work made before has finished: other tests' command buffers
    /// may be in flight, so this waits for them (at most 10 s).
    fn let_go(m: &Metal, gone: impl Fn() -> bool) -> bool {
        let started = std::time::Instant::now();
        loop {
            m.let_go_of_done();
            if gone() {
                return true;
            }
            if started.elapsed() > std::time::Duration::from_secs(10) {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// A texture a heap let go is kept while a command buffer committed before is in flight (it
    /// may still read the texture through an entry or a table copy written before), and goes once
    /// Metal has reported on that command buffer.
    #[test]
    fn a_retired_texture_outlives_the_command_buffers_committed_before() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        if heap.set.is_none() { return }
        let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let weak = objc2::rc::Weak::from_retained(&texture.tex);
        m.write_texture(&heap, 0, &texture, 0.0);
        m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        // A command buffer that may read the entry is committed and not yet done.
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
        flights().push_back(Flight { serial, queue: 0, since: std::time::Instant::now(), owed });
        drop(texture);
        m.clear_entry(&heap, 0);
        m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        m.let_go_of_done();
        assert!(weak.load().is_some(), "kept while the command buffer committed before runs");
        landed(serial, 0, false);
        assert!(let_go(&m, || weak.load().is_none()), "let go once it is done");
    }

    #[test]
    fn raw_buffer_fast_path_matches_reference_ownership_and_residency() {
        let m = Metal::new().unwrap().with_heap_sets();
        let mut fast = m.create_heap(HeapKind::Resource, 8).unwrap();
        let mut slow = m.create_heap(HeapKind::Resource, 8).unwrap();
        fast.fast_buffers = true;
        slow.fast_buffers = false;
        let (a, pa) = m.host_buffer(65536).unwrap();
        let (b, pb) = m.host_buffer(65536).unwrap();
        for n in 0..512 {
            let (buffer, ptr) = if n % 31 == 0 { (&b, pb) } else { (&a, pa) };
            let index = n % 8;
            for heap in [&fast, &slow] {
                m.write_buffer(heap, index, buffer, ptr.wrapping_add(n * 16), 64);
                if n % 19 == 0 { m.clear_entry(heap, index); }
            }
            for index in 0..8 {
                assert_eq!(fast.capture_descriptor(index).words, slow.capture_descriptor(index).words);
            }
            assert_eq!(fast.allocation_counts(), slow.allocation_counts());
            if n % 17 == 0 {
                fast.commit_set(&m); slow.commit_set(&m);
                assert_eq!(fast.committed(), slow.committed());
                assert_eq!(fast.set_commits.get(), slow.set_commits.get());
            }
        }
        // Many raw entries share one wrapper, as well as the allocation counted above.
        m.write_buffer(&fast, 0, &a, pa, 64);
        m.write_buffer(&fast, 1, &a, pa.wrapping_add(64), 64);
        if fast.dense.is_none() { assert!(Rc::ptr_eq(&fast.refs.borrow()[&0], &fast.refs.borrow()[&1])); }
        let id = (&*a.buf as *const ProtocolObject<dyn MTLBuffer>).cast::<()>() as usize;
        assert_eq!((fast.entry(0).unwrap().0, fast.entry(1).unwrap().0), (id, id));
    }

    /// `BAREMETAL_DENSE_ENTRIES`: the slab against the reference maps, on real Metal objects and
    /// residency sets. Same entry words, counts, typed views and dirty state after every write;
    /// the same adds, removes, commits and committed membership at every commit.
    #[test]
    fn dense_ownership_matches_the_reference_maps_through_random_writes_and_commits() {
        let m = Metal::new().unwrap().with_heap_sets();
        const SLOTS: [usize; 8] = [0, 1, 2, 4094, 4095, 4096, 4097, 4999];
        let heaps = [m.create_heap_as(HeapKind::Resource, 5000, true).unwrap(), m.create_heap_as(HeapKind::Resource, 5000, false).unwrap()];
        assert!(heaps[0].dense.is_some() && heaps[1].dense.is_none());
        // Compare eager dense parity against the legacy non-sticky maps reference.
        heaps[0].sticky.set(false);
        let buffers: Vec<_> = (0..3).map(|_| m.host_buffer(65536).unwrap()).collect();
        let textures: Vec<_> = (0..3).map(|_| m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap()).collect();
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut removals = 0;
        for n in 0..12_000 {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            let slot = SLOTS[seed as usize % SLOTS.len()];
            let other = SLOTS[(seed >> 8) as usize % SLOTS.len()];
            let (buffer, ptr) = &buffers[(seed >> 16) as usize % buffers.len()];
            let at = ptr.wrapping_add(((seed >> 20) as usize % 64) * 256);
            let op = (seed >> 32) % 9;
            // A texture only the heaps keep alive: its removal is the last reference.
            let own = (op == 8).then(|| m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap());
            for heap in &heaps {
                match op {
                    0 | 1 => m.clear_entry(heap, slot),
                    2 | 3 => m.write_buffer(heap, slot, buffer, at, 64 + (seed >> 40) as u32 % 2 * 64),
                    4 => { m.write_typed_buffer(heap, slot, buffer, at, 1024, Format::Rgba32Uint, (seed >> 41) & 1 == 0); }
                    5 => m.write_texture(heap, slot, &textures[(seed >> 44) as usize % textures.len()], 0.0),
                    6 | 7 => m.write_descriptor(heap, slot, &heap.capture_descriptor(other)),
                    _ => m.write_texture(heap, slot, own.as_ref().unwrap(), 0.0),
                }
            }
            drop(own);
            let [dense, maps] = &heaps;
            for i in [slot, other] {
                assert_eq!(dense.capture_descriptor(i).words, maps.capture_descriptor(i).words);
                let (a, b) = (dense.entry(i), maps.entry(i));
                assert_eq!(a.as_ref().map(|e| e.0), b.as_ref().map(|e| e.0));
                match (a.and_then(|e| e.1), b.and_then(|e| e.1)) {
                    (None, None) => {}
                    (Some(a), Some(b)) => assert!(std::ptr::eq(&*a, &*b)),
                    _ => panic!("typed views differ at {i}"),
                }
            }
            assert_eq!(dense.allocation_counts(), maps.allocation_counts());
            assert_eq!((dense.named_entries(), dense.named_allocations()), (maps.named_entries(), maps.named_allocations()));
            assert_eq!(dense.typed_views.get(), maps.typed_views.get());
            assert_eq!(dense.dirty.get(), maps.dirty.get(), "write {n}");
            // Interned views only mark `views_dirty` when a view's last slot clears, whereas
            // the legacy reference map retires every overwritten slot's view clone.
            assert!(!dense.views_dirty.get() || maps.views_dirty.get(), "write {n}");
            assert_eq!(dense.set_commits.get(), maps.set_commits.get(), "write {n}");
            if n % 13 == 0 {
                let calls = heaps.each_ref().map(|heap| {
                    let before = set_calls(&m);
                    m.use_heap_cb(heap, &mut Vec::new(), |_| {});
                    let after = set_calls(&m);
                    assert_set_matches(heap);
                    (after.0 - before.0, after.1 - before.1)
                });
                assert_eq!(calls[0], calls[1], "write {n}");
                removals += calls[0].1;
                assert_eq!(dense.committed(), maps.committed());
                assert_eq!(dense.set_commits.get(), maps.set_commits.get());
            }
        }
        assert!(removals > 50, "the sequence must commit removals: {removals}");
    }

    /// Coordinator/GPU companion to residency::tests: the same transitions through actual
    /// descriptor snapshots, retained Metal objects, and MTLResidencySet membership.
    #[test]
    fn prepared_descriptors_preserve_words_and_random_residency() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 37).unwrap();
        // Exercise exact eager reconciliation across random descriptor snapshots.
        heap.sticky.set(false);
        let (a, pa) = m.host_buffer(65536).unwrap();
        let (b, pb) = m.host_buffer(65536).unwrap();
        let texture = m.create_texture(&TextureDesc { mips: 4, ..TextureDesc::d2(Format::Rgba8Unorm, 16, 16) }).unwrap();
        let view = m.create_texture_view(&texture, &ViewDesc { format: Format::Rgba8UnormSrgb, dim: None, mips: (1, 2), slices: (0, 1), swizzle: ViewDesc::IDENTITY }).unwrap();
        m.write_buffer(&heap, 0, &a, pa, 64);
        m.write_buffer(&heap, 1, &a, pa.wrapping_add(32), 256);
        m.write_buffer(&heap, 2, &b, pb, 128);
        m.write_typed_buffer(&heap, 3, &a, pa, 256, Format::R32Uint, true);
        m.write_texture(&heap, 4, &texture, 0.0);
        m.write_texture(&heap, 5, &view, 1.0);
        m.clear_entry(&heap, 6);
        let entries: Vec<_> = (0..7).map(|i| heap.capture_descriptor(i)).collect();
        let mut seed = 0x243f6a8885a308d3u64;
        for n in 0..5000 {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            let slot = seed as usize % heap.count;
            let entry = &entries[(seed >> 32) as usize % entries.len()];
            m.write_descriptor(&heap, slot, entry);
            assert_eq!(heap.capture_descriptor(slot).words, entry.words);
            let mut expected = HashMap::new();
            let mut typed = 0;
            for (id, view) in (0..heap.count).filter_map(|i| heap.entry(i)) {
                *expected.entry(id).or_insert(0) += 1;
                typed += usize::from(view.is_some());
            }
            assert_eq!(heap.allocation_counts(), expected);
            assert_eq!(heap.typed_views.get(), typed);
            if n % 17 == 0 {
                heap.commit_set(&m);
                assert_set_matches(&heap);
            }
        }
        heap.commit_set(&m);
        assert_set_matches(&heap);
        let samplers = m.create_heap(HeapKind::Sampler, 2).unwrap();
        let sampler = m.create_sampler(&SamplerDesc {
            mag: Filter::Linear,
            border_color: BorderColor::OpaqueWhite,
            ..SamplerDesc::default()
        }).unwrap();
        m.write_sampler(&samplers, 0, &sampler, 1.25);
        let entry = samplers.capture_descriptor(0);
        m.clear_entry(&samplers, 0);
        m.write_descriptor(&samplers, 1, &entry);
        assert_eq!(samplers.capture_descriptor(1).words, entry.words);
    }

    fn assert_set_matches(heap: &Heap) {
        let set = heap.set.as_ref().unwrap();
        let counts = heap.allocation_counts();
        assert_eq!(set.allocationCount(), counts.len() + 1, "includes the heap buffer");
        assert!(set.containsAllocation(ProtocolObject::from_ref(&**heap.buf())));
        assert_eq!(heap.committed(), counts.keys().copied().collect::<HashSet<_>>());
        heap.each_allocation(|_, allocation| {
            assert!(set.containsAllocation(ProtocolObject::from_ref(&**allocation)));
        });
        assert!(!heap.dirty.get());
        assert_eq!(heap.pending_retired(), (0, 0));
    }

    fn set_calls(m: &Metal) -> (u64, u64) {
        let counts = m.residency_counts();
        (counts.set_adds, counts.set_removes)
    }

    #[test]
    fn typed_buffer_views_are_reused_and_identical_entries_are_not_written() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 2).unwrap();
        let (buf, ptr) = m.host_buffer(65536).unwrap();
        m.write_typed_buffer(&heap, 0, &buf, ptr, 1024, Format::Rgba32Uint, true);
        let first = heap.entry(0).unwrap().1.expect("a texture-buffer view");
        let writes = m.residency_counts().entry_writes;
        m.write_typed_buffer(&heap, 0, &buf, ptr, 1024, Format::Rgba32Uint, true);
        assert_eq!(m.residency_counts().entry_writes, writes, "the second entry write is skipped");
        assert!(std::ptr::eq(&*first, &*heap.entry(0).unwrap().1.unwrap()));
        m.write_typed_buffer(&heap, 1, &buf, ptr, 1024, Format::Rgba32Uint, true);
        assert!(std::ptr::eq(&*first, &*heap.entry(1).unwrap().1.unwrap()), "shared across entries");

        // The fitted width is the same, but the descriptor's byte size is different.
        let writes = m.residency_counts().entry_writes;
        m.write_typed_buffer(&heap, 0, &buf, ptr, 1025, Format::Rgba32Uint, true);
        assert!(std::ptr::eq(&*first, &*heap.entry(0).unwrap().1.unwrap()));
        assert_eq!(m.residency_counts().entry_writes, writes + 1, "changed metadata is still written");
        m.write_typed_buffer(&heap, 0, &buf, ptr, 1024, Format::Rgba32Uint, false);
        assert!(!std::ptr::eq(&*first, &*heap.entry(0).unwrap().1.unwrap()), "writable usage is part of the key");
        m.write_typed_buffer(&heap, 0, &buf, ptr, 1024, Format::Rgba32Float, true);
        assert!(!std::ptr::eq(&*first, &*heap.entry(0).unwrap().1.unwrap()), "format is part of the key");
    }

    #[test]
    fn texture_views_are_cached_by_the_fitted_ranges() {
        let m = Metal::new().unwrap().with_heap_sets();
        let texture = m.create_texture(&TextureDesc {
            dim: TexDim::D2Array, depth_or_layers: 4, mips: 4,
            ..TextureDesc::d2(Format::Rgba8Unorm, 32, 32)
        }).unwrap();
        let all = ViewDesc { format: Format::Rgba8Unorm, dim: None, mips: (1, usize::MAX), slices: (1, usize::MAX), swizzle: ViewDesc::IDENTITY };
        let fitted = ViewDesc { mips: (1, 3), slices: (1, 3), ..all };
        let first = m.create_texture_view(&texture, &all).unwrap();
        let second = m.create_texture_view(&texture, &fitted).unwrap();
        assert!(std::ptr::eq(&*first.tex, &*second.tex));
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        m.write_texture(&heap, 0, &first, 0.0);
        let writes = m.residency_counts().entry_writes;
        m.write_texture(&heap, 0, &second, 0.0);
        assert_eq!(m.residency_counts().entry_writes, writes);
        for other in [
            ViewDesc { mips: (2, 2), ..fitted },
            ViewDesc { slices: (0, 3), ..fitted },
            ViewDesc { format: Format::Rgba8UnormSrgb, ..fitted },
        ] {
            let view = m.create_texture_view(&texture, &other).unwrap();
            assert!(!std::ptr::eq(&*first.tex, &*view.tex), "distinct views must stay distinct");
        }
    }

    #[test]
    fn replaced_allocations_live_until_the_next_heap_use_commits_their_removal() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        let Some(set) = &heap.set else { return };
        assert_set_matches(&heap);
        let heap_only = set.allocatedSize();
        let old = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 1024, 1024)).unwrap();
        let old_weak = objc2::rc::Weak::from_retained(&old.tex);
        m.write_texture(&heap, 0, &old, 0.0);
        let mut attached = Vec::new();
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_set_matches(&heap);
        let (bytes, commits) = (set.allocatedSize(), heap.set_commits.get());
        let (adds, removes) = set_calls(&m);
        let new = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16)).unwrap();
        m.write_texture(&heap, 0, &new, 0.0);
        drop(old);
        assert_eq!(heap.set_commits.get(), commits, "replacement must not commit");
        assert_eq!(set.allocatedSize(), bytes, "the set still reports the last commit");
        assert!(old_weak.load().is_some(), "the pending removal owns the last reference");
        assert_eq!(heap.pending_retired().0, 1);
        assert_eq!(set_calls(&m), (adds, removes), "entry edits issue no set calls");
        m.use_heap_cb(&heap, &mut attached, |_| panic!("already attached to this command buffer"));
        assert_eq!(heap.set_commits.get(), commits + 1);
        assert_eq!(set_calls(&m), (adds + 1, removes + 1), "one add and one remove in one commit");
        assert_set_matches(&heap);
        assert_eq!(heap.pending_retired().0, 0);
        assert!(let_go(&m, || old_weak.load().is_none()), "the committed removal releases the old texture once earlier work is done");
        // Metal reports sizes in its own granules: a 16x16 texture may add nothing it shows.
        assert!(set.allocatedSize() < bytes && set.allocatedSize() >= heap_only, "{} of {bytes}, heap {heap_only}", set.allocatedSize());
        assert_eq!(set.allocationCount(), 2);
    }

    #[test]
    fn an_allocation_removed_then_added_before_commit_stays_resident() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 2).unwrap();
        let Some(set) = &heap.set else { return };
        let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 128, 128)).unwrap();
        let mut attached = Vec::new();
        m.write_texture(&heap, 0, &texture, 0.0);
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_set_matches(&heap);
        let (bytes, commits) = (set.allocatedSize(), heap.set_commits.get());
        let calls = set_calls(&m);
        m.clear_entry(&heap, 0);
        m.write_texture(&heap, 1, &texture, 0.0);
        assert_eq!(heap.set_commits.get(), commits);
        assert_eq!(set_calls(&m), calls);
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*texture.tex)), "Metal membership was never changed");
        m.use_heap_cb(&heap, &mut attached, |_| panic!("already attached"));
        assert_eq!(heap.set_commits.get(), commits, "unchanged membership needs no commit");
        assert_eq!(set_calls(&m), calls);
        assert_set_matches(&heap);
        assert_eq!(set.allocationCount(), 2);
        assert_eq!(set.allocatedSize(), bytes);
        assert_eq!(heap.pending_retired().0, 0);
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*texture.tex)));
    }

    #[test]
    fn an_allocation_added_and_retired_before_commit_never_enters_the_set() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        let Some(set) = &heap.set else { return };
        assert_set_matches(&heap);
        let calls = set_calls(&m);
        let commits = heap.set_commits.get();
        let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let weak = objc2::rc::Weak::from_retained(&texture.tex);
        m.write_texture(&heap, 0, &texture, 0.0);
        assert!(!set.containsAllocation(ProtocolObject::from_ref(&*texture.tex)));
        m.clear_entry(&heap, 0);
        drop(texture);
        assert!(weak.load().is_some(), "retirement prevents address reuse");
        assert_eq!(set_calls(&m), calls);
        m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        assert_eq!(set_calls(&m), calls);
        assert_eq!(heap.set_commits.get(), commits);
        assert_set_matches(&heap);
        assert!(let_go(&m, || weak.load().is_none()), "a no-op reconciliation also releases retired objects");
    }

    #[test]
    fn alternating_entry_changes_issue_only_the_net_membership_change() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        heap.sticky.set(false);
        let Some(set) = &heap.set else { return };
        let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let mut attached = Vec::new();
        assert_set_matches(&heap);
        // Add-remove-add, then remove-add-remove, each spanning a single commit.
        for present in [true, false] {
            let (adds, removes) = set_calls(&m);
            let commits = heap.set_commits.get();
            for name in [present, !present, present] {
                if name {
                    m.write_texture(&heap, 0, &texture, 0.0);
                } else {
                    m.clear_entry(&heap, 0);
                }
                assert_eq!(set_calls(&m), (adds, removes));
                assert_eq!(heap.set_commits.get(), commits);
            }
            m.use_heap_cb(&heap, &mut attached, |_| {});
            assert_eq!(set_calls(&m), (adds + u64::from(present), removes + u64::from(!present)));
            assert_eq!(heap.set_commits.get(), commits + 1);
            assert_eq!(set.containsAllocation(ProtocolObject::from_ref(&*texture.tex)), present);
            assert_set_matches(&heap);
        }
    }

    #[test]
    fn a_retired_typed_entry_keeps_both_the_buffer_and_its_view_until_commit() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        if heap.set.is_none() { return }
        let (buffer, ptr) = m.host_buffer(65536).unwrap();
        let buffer_weak = objc2::rc::Weak::from_retained(&buffer.buf);
        m.write_typed_buffer(&heap, 0, &buffer, ptr, 1024, Format::Rgba32Uint, true);
        let view_weak = objc2::rc::Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
        let mut attached = Vec::new();
        m.use_heap_cb(&heap, &mut attached, |_| {});
        let commits = heap.set_commits.get();
        drop(buffer); // Its cache goes too, but the entry still owns both objects.
        m.clear_entry(&heap, 0);
        assert_eq!(heap.pending_retired(), (1, 1));
        assert_eq!(heap.set_commits.get(), commits);
        assert!(buffer_weak.load().is_some() && view_weak.load().is_some());
        m.use_heap_cb(&heap, &mut attached, |_| panic!("already attached"));
        assert_eq!(heap.set_commits.get(), commits + 1);
        assert_set_matches(&heap);
        assert!(let_go(&m, || buffer_weak.load().is_none() && view_weak.load().is_none()));
    }

    #[test]
    fn a_heap_without_command_buffers_bounds_pending_removals() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        let Some(set) = &heap.set else { return };
        let textures: Vec<_> = (0..RETIRED_OBJECTS + 2)
            .map(|_| m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap())
            .collect();
        m.write_texture(&heap, 0, &textures[0], 0.0);
        let commits = heap.set_commits.get();
        for texture in &textures[1..=RETIRED_OBJECTS] {
            m.write_texture(&heap, 0, texture, 0.0);
        }
        assert_eq!(heap.set_commits.get(), commits);
        assert_eq!(heap.pending_retired().0, RETIRED_OBJECTS);
        m.write_texture(&heap, 0, &textures[RETIRED_OBJECTS + 1], 0.0);
        assert_eq!(heap.set_commits.get(), commits + 1);
        assert_eq!(heap.pending_retired().0, 0);
        assert!(!heap.dirty.get());
        assert_eq!(set.allocationCount(), 2);
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*textures[RETIRED_OBJECTS + 1].tex)));
        assert_eq!(set_calls(&m), (2, 0), "only the heap buffer and final texture were added");
        assert_set_matches(&heap);
    }

    #[test]
    fn retired_views_also_force_reconciliation_at_the_bound() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        if heap.set.is_none() { return }
        let (buffer, ptr) = m.host_buffer((RETIRED_OBJECTS + 2) * 16).unwrap();
        let commits = heap.set_commits.get();
        let calls = set_calls(&m);
        // Repeatedly retiring the same cached view stays interned at 1 retired view.
        for _ in 0..4 {
            m.write_typed_buffer(&heap, 0, &buffer, ptr, 16, Format::Rgba32Uint, true);
            m.clear_entry(&heap, 0);
        }
        assert_eq!(heap.pending_retired(), (1, 1));
        for i in 1..RETIRED_OBJECTS {
            m.write_typed_buffer(&heap, 0, &buffer, ptr, ((i + 1) * 16) as u32, Format::Rgba32Uint, true);
            m.clear_entry(&heap, 0);
        }
        assert_eq!(heap.pending_retired(), (1, RETIRED_OBJECTS));
        assert!(heap.dirty.get());
        // Pushing one more distinct retired view flushes views directly without calling commit_set().
        m.write_typed_buffer(
            &heap,
            0,
            &buffer,
            ptr,
            ((RETIRED_OBJECTS + 1) * 16) as u32,
            Format::Rgba32Uint,
            true,
        );
        m.clear_entry(&heap, 0);
        assert_eq!(heap.pending_retired().1, 0, "retired views flushed at RETIRED_OBJECTS bound");
        assert!(heap.dirty.get(), "view flush stays decoupled from mid-frame commit_set");
        assert_eq!(heap.set_commits.get(), commits, "view flush performs no residency-set commit");
        assert_eq!(set_calls(&m), calls);
    }

    #[test]
    fn multiple_removals_commit_once_and_drop_detaches_before_releasing_objects() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let Some(set) = heap.set.clone() else { return };
        let mut weak = Vec::new();
        for i in 0..4 {
            let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
            weak.push(objc2::rc::Weak::from_retained(&texture.tex));
            m.write_texture(&heap, i, &texture, 0.0);
        }
        let mut attached = Vec::new();
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_set_matches(&heap);
        let commits = heap.set_commits.get();
        let (adds, removes) = set_calls(&m);
        for i in 0..3 {
            m.clear_entry(&heap, i);
        }
        assert_eq!(set_calls(&m), (adds, removes));
        assert!(weak.iter().all(|w| w.load().is_some()));
        m.use_heap_cb(&heap, &mut attached, |_| panic!("already attached"));
        assert_eq!(heap.set_commits.get(), commits + 1);
        assert_eq!(set_calls(&m), (adds, removes + 3));
        assert_set_matches(&heap);
        assert!(let_go(&m, || weak[..3].iter().all(|w| w.load().is_none())));

        // Drop with a committed retirement and a desired addition that Metal never saw.
        m.clear_entry(&heap, 3);
        let new = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let new_weak = objc2::rc::Weak::from_retained(&new.tex);
        m.write_texture(&heap, 0, &new, 0.0);
        drop(new);
        let calls = set_calls(&m);
        drop(heap);
        assert!(let_go(&m, || set.allocationCount() == 0 && weak[3].load().is_none() && new_weak.load().is_none()));
        assert_eq!(set_calls(&m), calls, "Drop uses removeAllAllocations without reconciliation");
    }

    #[test]
    fn without_sets_removed_objects_are_released_at_once() {
        let m = Metal::new().unwrap().with_residency_sets(false);
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let weak = objc2::rc::Weak::from_retained(&texture.tex);
        m.write_texture(&heap, 0, &texture, 0.0);
        drop(texture);
        assert!(weak.load().is_some());
        m.clear_entry(&heap, 0);
        assert!(weak.load().is_none());
        assert_eq!(heap.pending_retired(), (0, 0));
        assert!(heap.committed().is_empty());
        assert_eq!(set_calls(&m), (0, 0));
        assert_eq!(heap.set_commits.get(), 0);
    }

    #[test]
    fn title_aliases_and_stitched_spans_stay_off_pool_set() {
        let m = Metal::new().unwrap().with_residency_sets(true);
        let q = m.create_queue().unwrap();
        let layout = std::alloc::Layout::from_size_align(65536, 65536).unwrap();
        // SAFETY: non-zero 64 KiB page-aligned allocation; outlives `alias` and `span`.
        let mem = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!mem.is_null());
        let alias = m.wrap_title_alias(mem, layout.size()).unwrap();
        let (span, _) = m.wrap_title_span(layout.size(), &[(0, mem, layout.size())]).unwrap();
        assert!(!alias.pool, "title aliases must stay encoder-named");
        assert!(!span.pool, "stitched spans must stay encoder-named");
        m.make_resident(&q, &[&alias, &span]).unwrap();
        assert!(!alias.is_resident(), "title alias must never join pool_set");
        assert!(!span.is_resident(), "stitched span must never join pool_set");
        assert_eq!(m.residency_counts().added, 0);
        drop(span);
        drop(alias);
        // SAFETY: both Metal buffers have dropped and no command buffer used them.
        unsafe { std::alloc::dealloc(mem, layout) };
    }

    #[test]
    fn tracked_title_wrap_stays_off_pool_set_and_signals_deallocator_after_heap_and_gpu_finish() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_residency_sets(true);
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        if heap.set.is_none() { return }
        let q = m.create_queue().unwrap();
        let layout = std::alloc::Layout::from_size_align(65536, 65536).unwrap();
        // SAFETY: non-zero page-aligned size; freed only after `released` becomes true.
        let mem = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!mem.is_null());
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let buf = m.wrap_title_memory_tracked(mem, layout.size(), released.clone()).unwrap();
        assert!(!buf.pool, "tracked short-lived wraps must stay encoder-named");
        m.make_resident(&q, &[&buf]).unwrap();
        assert!(!buf.is_resident(), "tracked wrap must never join the queue pool set");
        m.write_typed_buffer(&heap, 0, &buf, mem, 1024, Format::Rgba32Uint, true);
        m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
        flights().push_back(Flight { serial, queue: 0, since: std::time::Instant::now(), owed });
        drop(buf);
        m.clear_entry(&heap, 0);
        m.flush_heap(&heap);
        m.reclaim_completed();
        assert!(
            !released.load(std::sync::atomic::Ordering::Acquire),
            "deallocator must not fire while the prior command buffer is still in flight"
        );
        landed(serial, 0, false);
        assert!(
            let_go(&m, || released.load(std::sync::atomic::Ordering::Acquire)),
            "deallocator must fire once the command buffer finishes and kept_until_done drains"
        );
        // SAFETY: Metal's no-copy deallocator has run; no GPU reference remains.
        unsafe { std::alloc::dealloc(mem, layout) };
    }

    #[test]
    fn each_command_buffer_attaches_each_heap_once_and_commits_later_changes() {
        let m = Metal::new().unwrap().with_heap_sets();
        let a = m.create_heap(HeapKind::Resource, 1).unwrap();
        let b = m.create_heap(HeapKind::Sampler, 1).unwrap();
        let Some(set_a) = &a.set else {
            eprintln!("skipped: no residency sets on this system");
            return;
        };
        let attaches = |heap: &Heap, attached_heaps: &mut Vec<*const Heap>| {
            let mut called = false;
            m.use_heap_cb(heap, attached_heaps, |_| called = true);
            assert_set_matches(heap);
            called
        };
        let mut first = Vec::new();
        assert!(attaches(&a, &mut first));
        assert!(attaches(&b, &mut first));

        // Metal reports allocatedSize at the last commit.
        let before = set_a.allocatedSize();
        let texture = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 128, 128)).unwrap();
        m.write_texture(&a, 0, &texture, 0.0);
        assert!(a.dirty.get());
        assert!(!attaches(&a, &mut first));
        assert!(!a.dirty.get());
        assert!(set_a.allocatedSize() > before);

        let mut second = Vec::new();
        assert!(attaches(&a, &mut second));
        assert!(!attaches(&a, &mut second));
    }

    /// Each piece of a split submission is a command buffer of its own, and a residency set keeps
    /// its allocations resident only for the command buffers it was given to: the next piece
    /// attaches every heap again.
    #[test]
    fn the_next_piece_of_a_split_submission_attaches_the_heaps_again() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        if heap.set.is_none() {
            eprintln!("skipped: no residency sets on this system");
            return;
        }
        let q = m.create_queue().unwrap();
        let attaches = |attached: &mut Vec<*const Heap>| {
            let mut called = false;
            m.use_heap_cb(&heap, attached, |_| called = true);
            called
        };
        let mut attached = Vec::new();
        assert!(attaches(&mut attached), "the first piece");
        assert!(!attaches(&mut attached), "once per command buffer");
        let _next = m.next_piece(&q, &[], &mut attached, None).unwrap();
        assert!(attaches(&mut attached), "the next piece is given the heap's set too");
    }

    /// With `BAREMETAL_METAL_REQUEST_RESIDENCY` a heap's set asks to stay resident when it is made
    /// and after each commit a use makes; without it, never.
    #[test]
    fn a_heaps_set_asks_to_stay_resident_only_when_switched_on() {
        for on in [false, true] {
            let m = Metal::new().unwrap().with_heap_sets().with_requested_residency(on);
            let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
            if heap.set.is_none() {
                eprintln!("skipped: no residency sets on this system");
                return;
            }
            let before = m.residency_counts().requests;
            let t = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
            m.write_texture(&heap, 0, &t, 0.0);
            let mut attached = Vec::new();
            m.use_heap_cb(&heap, &mut attached, |_| {});
            m.use_heap_cb(&heap, &mut attached, |_| {});
            let made = u64::from(on);
            assert_eq!(before, made, "on={on}: when the set is made");
            assert_eq!(m.residency_counts().requests, 2 * made, "on={on}: again after the one commit");
            drop(heap); // ends the residency it asked for
        }
    }

    /// A heap's residency set holds the heap buffer and each allocation its entries name, once,
    /// and lets an allocation go at the next command-buffer use after its last entry is
    /// overwritten: the set is what a command buffer that uses the heap keeps resident.
    #[test]
    fn a_heaps_set_follows_its_entries() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let Some(set) = &heap.set else {
            eprintln!("skipped: no residency sets on this system");
            return;
        };
        let held = || {
            // Match production use, including releasing objects retained for pending removals.
            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
            assert_set_matches(&heap);
            set.allocationCount()
        };
        let texture = || m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let (t1, t2) = (texture(), texture());
        m.write_texture(&heap, 0, &t1, 0.0);
        m.write_texture(&heap, 1, &t1, 0.0);
        assert_eq!(held(), 2, "the heap buffer and the texture two entries name");
        m.write_texture(&heap, 0, &t2, 0.0);
        assert_eq!(held(), 3);
        m.write_texture(&heap, 1, &t2, 0.0);
        // With sticky residency, still-live `t1` stays resident across overwrites until dropped or flushed.
        m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        assert_eq!(set.allocationCount(), 3, "live overwritten texture remains sticky-resident");
        drop(t1);
        assert_eq!(held(), 2, "destroying the first texture removes it on next heap use");
        m.clear_entry(&heap, 0);
        assert_eq!(held(), 2, "an entry still names the second texture");
        m.clear_entry(&heap, 1);
        drop(t2);
        assert_eq!(held(), 1, "cleared and destroyed entries let their texture go");
        // SAFETY: the heap buffer holds four entries of `ENTRY` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(heap.buf().contents().as_ptr().cast::<u8>(), 2 * ENTRY) };
        assert!(bytes.iter().all(|b| *b == 0), "a cleared entry reads as one never written");

        let heap_only = set.allocatedSize();
        let arena = crate::mem::Alias::new(65536).unwrap();
        let buf = baremetal_backend::backend::ComputeBackend::wrap_title_memory(
            &m,
            arena.primary,
            arena.len,
        )
        .unwrap();
        let entry_words = |i: usize| -> [u64; 3] {
            // SAFETY: the heap buffer holds four entries of `ENTRY` (24) bytes.
            unsafe {
                heap.buf()
                    .contents()
                    .as_ptr()
                    .cast::<[u64; 3]>()
                    .add(i)
                    .read_unaligned()
            }
        };
        assert!(m.write_typed_buffer(&heap, 0, &buf, arena.primary, 1024, Format::Rgba32Uint, true));
        assert_eq!(m.heap_typed_views(&heap), 1);
        assert_ne!(entry_words(0)[1], 0, "aligned typed buffer writes textureViewID");
        // SAFETY: `1024` and `4` are inside the 64 KiB `arena` allocation.
        let second = unsafe { arena.primary.add(1024) };
        let unaligned = unsafe { arena.primary.add(4) };
        assert!(m.write_typed_buffer(&heap, 1, &buf, second, 1024, Format::Rgba32Float, true));
        assert_eq!(m.heap_typed_views(&heap), 2);
        assert!(!m.write_typed_buffer(&heap, 2, &buf, unaligned, 1024, Format::Rgba32Float, true));
        assert_eq!(m.heap_typed_views(&heap), 2, "unaligned fallback holds no typed view");
        assert_ne!(entry_words(2)[0], 0, "unaligned fallback preserves gpuVA in word 0");
        assert_eq!(entry_words(2)[1], 0, "unaligned fallback leaves textureViewID null");
        assert_eq!(entry_words(2)[2], 1024);
        assert_eq!(held(), 2, "typed buffer views over one pool add only the pool allocation");
        assert_eq!(
            set.allocatedSize(),
            heap_only + arena.len as u64,
            "buffer-backed texture views do not multiply the pool's residency-set size"
        );
        m.write_buffer(&heap, 0, &buf, arena.primary, 1024);
        assert_eq!(m.heap_typed_views(&heap), 1, "overwriting with write_buffer drops the typed view");
        assert_eq!(entry_words(0)[1], 0, "write_buffer zeroes textureViewID");
        m.clear_entry(&heap, 0);
        m.clear_entry(&heap, 2);
        assert_eq!(held(), 2);
        assert_eq!(m.heap_typed_views(&heap), 1);
        m.clear_entry(&heap, 1);
        assert_eq!(m.heap_typed_views(&heap), 0, "clear_entry drops the last typed view");
        drop(buf);
        assert_eq!(held(), 1, "cleared and dropped typed buffer entries release the pool allocation");
    }

    #[test]
    fn overwritten_typed_view_outlives_in_flight_cb_while_pool_stays_in_heap() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        for dense in [true, false] {
            let m = Metal::new().unwrap().with_heap_sets();
            let heap = m.create_heap_as(HeapKind::Resource, 4, dense).unwrap();
            if heap.set.is_none() {
                return;
            }
            let (buf, ptr) = m.host_buffer((BUFFER_VIEWS + 2) * 16).unwrap();
            assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 16, Format::Rgba32Uint, true));
            let view_weak = objc2::rc::Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
            // Keep the same Buffer alive in slot 1 so overwriting slot 0 does not retire `buf`.
            m.write_buffer(&heap, 1, &buf, ptr, 16);
            // Overflow `buffer.views` (`BUFFER_VIEWS = 8192`) so slot 0 holds the last ref to `view_weak`.
            for k in 2..=BUFFER_VIEWS + 1 {
                assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
            }
            assert!(view_weak.load().is_some(), "dense={dense}: slot 0 owns the view after cache clear");

            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
            let commits_before = heap.set_commits.get();
            let requests_before = m.residency_counts().requests;
            let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
            flights().push_back(Flight { serial, queue: 0, since: std::time::Instant::now(), owed });

            // Overwrite slot 0 with a raw buffer entry while `buf` remains in slot 1: membership
            // does not change (`!dirty`), only `views_dirty` is set.
            m.write_buffer(&heap, 0, &buf, ptr, 16);
            assert!(!heap.dirty.get(), "dense={dense}: overwriting a typed view must not dirty residency membership");
            assert!(heap.views_dirty.get(), "dense={dense}: overwriting a typed view marks views_dirty");
            assert_eq!(heap.pending_retired().1, 1, "dense={dense}: replaced view waits for flush");
            assert!(view_weak.load().is_some(), "dense={dense}: view must survive before flush");

            // Flushing takes the views-only fast path: moves the view to `keep_until_done` with
            // zero residency reconcile, zero commits, and zero `requestResidency` calls.
            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
            assert!(!heap.views_dirty.get(), "dense={dense}: views_dirty cleared after flush");
            assert_eq!(heap.pending_retired(), (0, 0));
            assert_eq!(heap.set_commits.get(), commits_before, "dense={dense}: no set commit when only views retired");
            assert_eq!(m.residency_counts().requests, requests_before, "dense={dense}: views-only flush skips requestResidency");
            m.let_go_of_done();
            assert!(view_weak.load().is_some(), "dense={dense}: view must outlive in-flight CB");

            landed(serial, 0, false);
            assert!(let_go(&m, || view_weak.load().is_none()), "dense={dense}: view released once CB finishes");

            // Also verify replacing a typed view with another typed view and clearing a typed slot.
            assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 16, Format::Rgba32Uint, true));
            let view_a = objc2::rc::Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
            for k in 2..=BUFFER_VIEWS + 1 {
                assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
            }
            assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 32, Format::Rgba32Uint, true));
            let view_b = objc2::rc::Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
            for k in 3..=BUFFER_VIEWS + 2 {
                assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
            }
            assert!(view_a.load().is_some() && view_b.load().is_some());
            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});

            let serial2 = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let owed2 = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
            flights().push_back(Flight { serial: serial2, queue: 0, since: std::time::Instant::now(), owed: owed2 });

            let requests_before2 = m.residency_counts().requests;
            assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 48, Format::Rgba32Uint, true));
            assert!(!heap.dirty.get());
            assert!(heap.views_dirty.get());
            assert_eq!(heap.pending_retired().1, 1);
            m.clear_entry(&heap, 0);
            assert!(!heap.dirty.get());
            assert!(heap.views_dirty.get());
            assert_eq!(heap.pending_retired().1, 2);
            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
            assert!(!heap.views_dirty.get());
            assert_eq!(m.residency_counts().requests, requests_before2);
            m.let_go_of_done();
            assert!(view_b.load().is_some(), "dense={dense}: replaced typed view outlives in-flight CB");
            landed(serial2, 0, false);
            assert!(let_go(&m, || view_a.load().is_none() && view_b.load().is_none()));
        }
    }

    #[test]
    fn dropped_heap_keeps_residency_set_and_allocations_until_in_flight_cb_finishes() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 2).unwrap();
        let Some(set) = heap.set.clone() else { return };
        let heap_buf_weak = objc2::rc::Weak::from_retained(heap.buf());

        let tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let tex_weak = objc2::rc::Weak::from_retained(&tex.tex);
        m.write_texture(&heap, 0, &tex, 0.0);
        drop(tex);

        let (buf, ptr) = m.host_buffer(4096).unwrap();
        let buf_weak = objc2::rc::Weak::from_retained(&buf.buf);
        assert!(m.write_typed_buffer(&heap, 1, &buf, ptr, 64, Format::Rgba32Uint, true));
        let view_weak = objc2::rc::Weak::from_retained(&heap.entry(1).unwrap().1.unwrap());
        drop(buf);

        let q = m.create_queue().unwrap();
        let gate = m.create_fence(0).unwrap();
        let cb = m.new_command_buffer(&q).unwrap();
        let mut attached = Vec::new();
        m.use_heap_cb(&heap, &mut attached, |s| cb.useResidencySet(s));
        if let Some((ev, raw)) = gate.encode_wait(1) {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), raw);
        }
        let _owed = m.commit_piece(&q, &cb, Owed::of(Vec::new(), &[], 0), 1, None);
        assert_eq!(set.allocationCount(), 3);

        drop(heap);
        m.let_go_of_done();
        assert_eq!(set.allocationCount(), 3, "residency set stays populated while CB is in flight");
        assert!(heap_buf_weak.load().is_some(), "heap buffer stays alive while CB is in flight");
        assert!(tex_weak.load().is_some(), "heap texture stays alive while CB is in flight");
        assert!(buf_weak.load().is_some(), "heap buffer allocation stays alive while CB is in flight");
        assert!(view_weak.load().is_some(), "heap typed view stays alive while CB is in flight");

        m.signal(&gate, 1);
        cb.waitUntilCompleted();
        assert!(
            let_go(&m, || {
                set.allocationCount() == 0
                    && heap_buf_weak.load().is_none()
                    && tex_weak.load().is_none()
                    && buf_weak.load().is_none()
                    && view_weak.load().is_none()
            }),
            "residency set and heap allocations are torn down once CB finishes"
        );
    }

    #[test]
    fn dropping_metal_drains_kept_heaps_and_empties_residency_sets() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        // Case 1: Heap dropped while a CB is in flight, then Metal dropped before let_go_of_done.
        let m1 = Metal::new().unwrap().with_heap_sets();
        let heap1 = m1.create_heap(HeapKind::Resource, 1).unwrap();
        let Some(set1) = heap1.set.clone() else { return };
        let tex1 = m1.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let tex1_weak = objc2::rc::Weak::from_retained(&tex1.tex);
        m1.write_texture(&heap1, 0, &tex1, 0.0);
        drop(tex1);
        m1.use_heap_cb(&heap1, &mut Vec::new(), |_| {});

        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
        flights().push_back(Flight { serial, queue: 0, since: std::time::Instant::now(), owed });
        drop(heap1);
        assert_eq!(set1.allocationCount(), 2);
        drop(m1);
        landed(serial, 0, false);
        assert_eq!(set1.allocationCount(), 0, "dropping Metal drains kept heaps and empties residency sets");
        assert!(tex1_weak.load().is_none(), "dropping Metal releases kept heap allocations");

        // Case 2: Metal dropped before Heap is dropped.
        let m2 = Metal::new().unwrap().with_heap_sets();
        let heap2 = m2.create_heap(HeapKind::Resource, 1).unwrap();
        let Some(set2) = heap2.set.clone() else { return };
        let tex2 = m2.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let tex2_weak = objc2::rc::Weak::from_retained(&tex2.tex);
        m2.write_texture(&heap2, 0, &tex2, 0.0);
        drop(tex2);
        m2.use_heap_cb(&heap2, &mut Vec::new(), |_| {});
        drop(m2);
        assert_eq!(set2.allocationCount(), 2);
        drop(heap2);
        assert_eq!(set2.allocationCount(), 0, "dropping Heap after Metal still empties its residency set");
        assert!(tex2_weak.load().is_none(), "dropping Heap after Metal releases its allocations");
    }

    #[test]
    #[ignore = "benchmark: cargo test -p baremetal-metal typed_buffer_view_cost_benchmark -- --ignored --nocapture"]
    fn typed_buffer_view_cost_benchmark() {
        fn phys_footprint() -> usize {
            const TASK_VM_INFO: i32 = 22;
            unsafe extern "C" {
                fn mach_task_self() -> u32;
                fn task_info(task: u32, flavor: i32, info: *mut u64, count: *mut u32) -> i32;
            }
            let mut info = [0u64; 64];
            let mut count = 128u32;
            // SAFETY: local buffer of `count` 32-bit words for `TASK_VM_INFO`.
            let kr = unsafe { task_info(mach_task_self(), TASK_VM_INFO, info.as_mut_ptr(), &mut count) };
            if kr == 0 && count >= 38 { info[18] as usize } else { 0 }
        }

        let m = Metal::new().unwrap().with_heap_sets();
        for fmt in [
            Format::R8Unorm,
            Format::R16Float,
            Format::R32Uint,
            Format::Rg32Float,
            Format::Rgba16Uint,
            Format::Rgba32Uint,
            Format::Rgba32Float,
        ] {
            let pf = pixel_format(fmt);
            let align = m.dev.minimumTextureBufferAlignmentForPixelFormat(pf);
            println!("align {fmt:?} (MTLPixelFormat {:?}): {align} B", pf);
        }

        const TOTAL: usize = 40_000;
        let arena_len = TOTAL * 64;
        let arena = crate::mem::Alias::new(arena_len).unwrap();
        // Touch pages upfront so pool page faults do not pollute descriptor measurements.
        // SAFETY: `arena.primary` is a writable `arena_len` allocation.
        unsafe { std::ptr::write_bytes(arena.primary, 0, arena_len) };
        let buf = baremetal_backend::backend::ComputeBackend::wrap_title_memory(
            &m,
            arena.primary,
            arena.len,
        )
        .unwrap();
        let heap = m.create_heap(HeapKind::Resource, TOTAL).unwrap();
        heap.commit_set(&m);

        let fp0 = phys_footprint();
        let t0 = std::time::Instant::now();
        for i in 0..TOTAL {
            // SAFETY: `i * 64 < arena_len`.
            let ptr = unsafe { arena.primary.add(i * 64) };
            m.write_buffer(&heap, i, &buf, ptr, 64);
        }
        let raw_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let fp_raw = phys_footprint();
        println!(
            "40,000 write_buffer (lazy mirror): {raw_ms:.2} ms, phys_footprint delta = {:.2} KiB",
            (fp_raw as isize - fp0 as isize) as f64 / 1024.0
        );

        for count in [64usize, 512, 1_000, 10_000, 40_000] {
            for i in 0..count {
                // SAFETY: `i * 64 < arena_len`.
                let ptr = unsafe { arena.primary.add(i * 64) };
                m.write_buffer(&heap, i, &buf, ptr, 64);
            }
            let before = phys_footprint();
            let start = std::time::Instant::now();
            for i in 0..count {
                // SAFETY: `i * 64 < arena_len`.
                let ptr = unsafe { arena.primary.add(i * 64) };
                let fmt = match i % 3 {
                    0 => Format::Rgba32Float,
                    1 => Format::Rg32Float,
                    _ => Format::R32Uint,
                };
                m.write_typed_buffer(&heap, i, &buf, ptr, 64, fmt, true);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let after = phys_footprint();
            let set_bytes = heap.set.as_ref().map_or(0, |s| {
                s.commit();
                s.allocatedSize()
            });
            let delta_kib = (after as isize - before as isize) as f64 / 1024.0;
            println!(
                "materialize {count:>6} write_typed_buffer: {ms:>7.2} ms ({:.2} us/view), phys_footprint delta = {delta_kib:>8.1} KiB ({:.1} B/view), heap_set = {:.2} MiB",
                ms * 1000.0 / count as f64,
                (after as isize - before as isize) as f64 / count as f64,
                set_bytes as f64 / (1024.0 * 1024.0)
            );
            for i in 0..count {
                // SAFETY: `i * 64 < arena_len`.
                let ptr = unsafe { arena.primary.add(i * 64) };
                m.write_buffer(&heap, i, &buf, ptr, 64);
            }
        }
    }
}

#[cfg(test)]
mod heap_usage_tests {
    use super::*;

    #[test]
    fn heap_allocations_give_each_allocation_once_with_its_latest_use() {
        use objc2_foundation::NSObjectProtocol;
        let Some(mut m) = crate::msc::test_resource(Metal::new()) else { return };
        if !m.dev.respondsToSelector(objc2::sel!(newResidencySetWithDescriptor:error:)) {
            return;
        }
        m.residency_sets = true;
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        let tex = |w| m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, w)).unwrap();
        let (a, b, c) = (tex(64), tex(128), tex(256));
        m.write_texture(&heap, 0, &a, 0.0);
        m.write_texture(&heap, 1, &a, 0.0);
        m.write_texture(&heap, 2, &b, 0.0);
        m.write_texture(&heap, 3, &c, 0.0);
        // A view of `c` is `c`'s memory: one allocation, its latest use theirs.
        let view = m.create_texture_view(&c, &ViewDesc { format: Format::Rgba8Unorm, dim: None, mips: (0, 1), slices: (0, 1), swizzle: ViewDesc::IDENTITY }).unwrap();
        m.write_texture(&heap, 4, &view, 0.0);
        // `a` is named by entries last used at frames 10 and 50, `b` at 20, `c` never, its view at 5.
        let mut all = m.heap_allocations(&heap, &[10, 50, 20, 0, 5, 0, 0, 0]).unwrap();
        all.sort_by_key(|a| a.bytes);
        assert_eq!(all.iter().map(|a| a.latest).collect::<Vec<_>>(), [50, 20, 5], "{all:?}");
        assert!(all.iter().all(|a| a.texture && a.bytes > 0), "{all:?}");
        // Without a residency set nothing is kept resident by the heap.
        m.residency_sets = false;
        let plain = m.create_heap(HeapKind::Resource, 1).unwrap();
        assert_eq!(m.heap_allocations(&plain, &[0]), None);
    }

    #[test]
    fn texture_views_reinterpret_cube_and_array_dimensions_and_refuse_invalid_shapes() {
        let Some(m) = crate::msc::test_resource(Metal::new()) else { return };
        let mut cube_backing = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        cube_backing.dim = TexDim::D2Array;
        cube_backing.depth_or_layers = 12;
        cube_backing.mips = 2;
        let arr12 = m.create_texture(&cube_backing).unwrap();
        assert_eq!(arr12.tex.textureType(), MTLTextureType::Type2DArray);

        let cube = m
            .create_texture_view(
                &arr12,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::Cube),
                    mips: (0, 2),
                    slices: (0, 6),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("cube view over 6 faces");
        assert_eq!(cube.tex.textureType(), MTLTextureType::TypeCube);

        let cube_arr = m
            .create_texture_view(
                &arr12,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::CubeArray),
                    mips: (0, 2),
                    slices: (0, 12),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("cube-array view over 12 faces");
        assert_eq!(cube_arr.tex.textureType(), MTLTextureType::TypeCubeArray);
        assert_eq!(cube_arr.tex.arrayLength(), 2);

        let single_2d = m
            .create_texture_view(
                &arr12,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (1, 1),
                    slices: (3, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("2D view over a single array slice");
        assert_eq!(single_2d.tex.textureType(), MTLTextureType::Type2D);

        // Non-square or <6-slice textures refuse Cube/CubeArray views instead of tripping Metal's assertion.
        let mut rect_desc = cube_backing;
        rect_desc.height = 2;
        let rect = m.create_texture(&rect_desc).unwrap();
        assert!(
            m.create_texture_view(
                &rect,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::Cube),
                    mips: (0, 1),
                    slices: (0, 6),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .is_err()
        );
        assert!(
            m.create_texture_view(
                &arr12,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::Cube),
                    mips: (0, 1),
                    slices: (9, 6),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .is_err()
        );
        assert!(
            m.create_texture_view(
                &arr12,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D3),
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .is_err()
        );

        let mut d3_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d3_desc.dim = TexDim::D3;
        d3_desc.depth_or_layers = 4;
        d3_desc.mips = 2;
        let d3 = m.create_texture(&d3_desc).unwrap();
        let d3_mip1 = m
            .create_texture_view(
                &d3,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D3),
                    mips: (1, 1),
                    slices: (0, usize::MAX),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("3D mip slice view");
        assert_eq!(d3_mip1.tex.textureType(), MTLTextureType::Type3D);
        assert_eq!((d3_mip1.tex.width(), d3_mip1.tex.depth()), (2, 2));
        assert!(
            m.create_texture_view(
                &d3,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod typed_view_tests {
    use super::*;
    use crate::mem::{Region, page_size};

    /// The entry's three words (address, texture ID, size).
    fn words(heap: &Heap, index: usize) -> [u64; 3] {
        // SAFETY: `index` is inside the heap buffer; the GPU is idle.
        unsafe {
            let p = heap.buf().contents().as_ptr().cast::<u64>().add(index * ENTRY / 8);
            [p.read(), p.add(1).read(), p.add(2).read()]
        }
    }

    /// A typed view written again (the title copies the same record into its heaps, and the host
    /// mirrors it raw, then promotes it) names the texture already made for it: the same entry
    /// words a fresh one would have, but one texture. Another offset, width, format or
    /// writability is a texture of its own. Without the per-buffer cache (`buffer.views`) entries 0
    /// and 1 name two textures and this fails.
    #[test]
    fn a_typed_view_written_again_reuses_its_texture_and_others_get_their_own() {
        let m = Metal::new().unwrap();
        let region = Region::new(4 * page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        // SAFETY: inside the region.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        assert!(m.write_typed_buffer(&heap, 0, &buf, at(0), 4096, Format::R32Uint, false));
        assert!(m.write_typed_buffer(&heap, 1, &buf, at(0), 4096, Format::R32Uint, false));
        // Index 0 written again with the same view.
        assert!(m.write_typed_buffer(&heap, 0, &buf, at(0), 4096, Format::R32Uint, false));
        assert_eq!(words(&heap, 0), words(&heap, 1));
        assert_eq!(words(&heap, 0)[0], m.gpu_address(&buf, at(0)));
        assert_eq!(words(&heap, 0)[2], 4096);
        assert_eq!(heap.typed_views.get(), 2);

        let align = m.dev.minimumTextureBufferAlignmentForPixelFormat(pixel_format(Format::R32Uint)).max(4);
        assert!(m.write_typed_buffer(&heap, 2, &buf, at(align), 4096, Format::R32Uint, false));
        assert!(m.write_typed_buffer(&heap, 3, &buf, at(0), 2048, Format::R32Uint, false));
        assert!(m.write_typed_buffer(&heap, 4, &buf, at(0), 4096, Format::R32Float, false));
        assert!(m.write_typed_buffer(&heap, 5, &buf, at(0), 4096, Format::R32Uint, true));
        let ids: std::collections::HashSet<u64> = (0..6).map(|i| words(&heap, i)[1]).collect();
        assert_eq!(ids.len(), 5, "entries 0 and 1 share a texture, the others have their own");

        // A raw view replaces the entry as before (it no longer holds a typed view); the cache
        // keeps the texture, so promoting the entry again takes it.
        m.write_buffer(&heap, 1, &buf, at(0), 4096);
        assert_eq!(heap.typed_views.get(), 5);
        assert!(m.write_typed_buffer(&heap, 1, &buf, at(0), 4096, Format::R32Uint, false));
        assert_eq!(words(&heap, 0), words(&heap, 1));
        assert_eq!(heap.typed_views.get(), 6);
    }

    /// What a typed view costs made fresh and taken from the cache, after the raw views a
    /// remirror writes in between. `cargo test -p baremetal-metal --release --lib typed_view_cost
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn typed_view_cost() {
        let m = Metal::new().unwrap();
        let n = 10_000;
        let align = m.dev.minimumTextureBufferAlignmentForPixelFormat(pixel_format(Format::R32Uint)).max(4);
        let region = Region::new((n * align + 4096).next_multiple_of(page_size()), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, n).unwrap();
        // SAFETY: inside the region.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let t = std::time::Instant::now();
        for i in 0..n {
            m.write_typed_buffer(&heap, i, &buf, at(i * align), 4096, Format::R32Uint, false);
        }
        let fresh = t.elapsed();
        for i in 0..n {
            m.write_buffer(&heap, i, &buf, at(i * align), 4096);
        }
        let t = std::time::Instant::now();
        for i in 0..n {
            m.write_typed_buffer(&heap, i, &buf, at(i * align), 4096, Format::R32Uint, false);
        }
        let again = t.elapsed();
        eprintln!(
            "{n} typed views: first {:.2} us each, written again {:.2} us each",
            fresh.as_secs_f64() * 1e6 / n as f64,
            again.as_secs_f64() * 1e6 / n as f64
        );
    }
}

/// `BAREMETAL_TRACE_INDIRECT_GPU` (diagnostic, off unless set): `None` off; else the program hashes
/// it follows (8 to 16 hex digits each, matched in the pipeline's name, `compute <hash>`), or none
/// for every pipeline (`1`, or no hash in the value). Read once.
pub(crate) fn indirect_trace() -> Option<&'static Vec<String>> {
    static FILTER: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    FILTER.get_or_init(|| std::env::var("BAREMETAL_TRACE_INDIRECT_GPU").ok().filter(|v| !v.is_empty() && v != "0").map(|v| IndirectTally::filter_of(&v))).as_ref()
}

/// `BAREMETAL_TRACE_INDIRECT_GPU`'s count of indirect dispatches as the GPU left them (the record's
/// group count `x` read when the command buffer completes), by pipeline name: runs, runs with `x`
/// 0, the sum of `x`; for a filtered trace also the same since the last line and the largest `x`
/// there. Every pipeline is kept.
pub(crate) struct IndirectTally {
    filter: Vec<String>,
    by: Vec<TallyEntry>,
    runs: u64,
    since: Option<std::time::Instant>,
}

#[derive(Default)]
struct TallyEntry {
    name: String,
    runs: u64,
    zero: u64,
    groups: u64,
    window: [u64; 4],
}

impl IndirectTally {
    /// Runs between two lines: of all pipelines, or of the followed ones (a few a frame).
    const EVERY: u64 = 4096;
    const EVERY_FILTERED: u64 = 64;

    fn new(filter: Vec<String>) -> Self {
        Self { filter, by: Vec::new(), runs: 0, since: None }
    }

    fn filter_of(value: &str) -> Vec<String> {
        value
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .map(str::trim)
            .filter(|t| t.len() >= 8 && t.len() <= 16 && t.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase)
            .collect()
    }

    fn wants(filter: &[String], name: &str) -> bool {
        filter.is_empty() || filter.iter().any(|h| name.to_ascii_lowercase().contains(h.as_str()))
    }

    /// Counts one dispatch of `x` groups; the line to log when one is due.
    fn note(&mut self, name: &str, x: u64) -> Option<String> {
        if !Self::wants(&self.filter, name) {
            return None;
        }
        self.since.get_or_insert_with(std::time::Instant::now);
        let i = match self.by.iter().position(|e| e.name == name) {
            Some(i) => i,
            None => {
                self.by.push(TallyEntry { name: name.to_string(), ..TallyEntry::default() });
                self.by.len() - 1
            }
        };
        let e = &mut self.by[i];
        e.runs += 1;
        e.zero += u64::from(x == 0);
        e.groups += x;
        e.window[0] += 1;
        e.window[1] += u64::from(x == 0);
        e.window[2] += x;
        e.window[3] = e.window[3].max(x);
        self.runs += 1;
        let every = if self.filter.is_empty() { Self::EVERY } else { Self::EVERY_FILTERED };
        self.runs.is_multiple_of(every).then(|| self.line())
    }

    /// Every pipeline (unfiltered), or the followed ones with their window, which starts again.
    fn line(&mut self) -> String {
        if self.filter.is_empty() {
            let lines: Vec<String> = self.by.iter().map(|e| format!("{} runs {} zero {} groups {}", e.name, e.runs, e.zero, e.groups)).collect();
            return format!("BAREMETAL_TRACE_INDIRECT_GPU: indirect dispatches after the GPU: {}", lines.join(" | "));
        }
        let t = self.since.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let lines: Vec<String> = self
            .by
            .iter_mut()
            .map(|e| {
                let w = std::mem::take(&mut e.window);
                format!("{} runs {} zero {} groups {} (last: runs {} zero {} groups {} max {})", e.name, e.runs, e.zero, e.groups, w[0], w[1], w[2], w[3])
            })
            .collect();
        format!("BAREMETAL_TRACE_INDIRECT_GPU: followed indirect dispatches at {t:.1}s: {}", lines.join(" | "))
    }
}

#[cfg(test)]
mod indirect_tally_tests {
    use super::IndirectTally;

    /// A followed trace keeps only the hashes asked for, counts zero runs and groups, and logs every
    /// 64 runs with the window since the last line.
    #[test]
    fn a_followed_indirect_trace_counts_the_programs_it_names() {
        let filter = IndirectTally::filter_of("a53a7977, 0a5d4f90;short,zz5a51983c");
        assert_eq!(filter, ["a53a7977", "0a5d4f90"]);
        let mut t = IndirectTally::new(filter);
        assert!(t.note("compute 5a51983c7d66607b", 3).is_none(), "not followed");
        let mut line = None;
        for i in 0..64u64 {
            line = t.note(if i % 2 == 0 { "compute a53a7977fe762268" } else { "compute 0A5D4F90aaaa" }, i % 4);
        }
        let line = line.expect("a line at the 64th run");
        assert!(line.contains("compute a53a7977fe762268 runs 32 zero 16 groups 32 (last: runs 32 zero 16 groups 32 max 2)"), "{line}");
        assert!(line.contains("compute 0A5D4F90aaaa runs 32 zero 0 groups 64"), "{line}");
        assert!(!line.contains("5a51983c"));
        assert!(t.note("compute a53a7977fe762268", 0).is_none());
    }
}

#[cfg(test)]
mod unaligned_typed_view_tests {
    use super::*;
    use crate::mem::{Region, page_size};

    /// `BAREMETAL_TEXBUF_WINDOW`: read-only views that start in one window of 256 elements get
    /// the same texture (start and width), each with its own element offset (at most 255) and a
    /// width that holds all of it; a view that starts inside an element, or that the buffer's
    /// end cuts, gets none (the exact texture).
    #[test]
    fn views_in_one_window_share_a_texture_that_holds_each() {
        const MB: usize = 1 << 20;
        // R32Float ring views of 40-412 bytes, packed: one 1 KiB window, one texture.
        let a = texbuf_window(0xf9_9918, 204 / 4, 4, 16, 16 * MB).unwrap();
        let b = texbuf_window(0xf9_9b1c, 412 / 4, 4, 16, 16 * MB).unwrap();
        let c = texbuf_window(0xf9_9a28, 40 / 4, 4, 16, 16 * MB).unwrap();
        assert_eq!((a.0, a.2), (0xf9_9800, 256));
        assert_eq!((a.0, a.2), (c.0, c.2), "same window, same width");
        assert_eq!((a.1, c.1), (0x118 / 4, 0x228 / 4), "own element offsets");
        assert_eq!(b, (0xf9_9800, 0x31c / 4, 512), "a view past the window's end: a wider texture");
        for (offset, elems, elem) in [(0x1dd2usize, 32usize, 2usize), (0x1e88, 8, 8), (0x100c, 16, 4), (0x3ff0, 1000, 16)] {
            let (start, skip, width) = texbuf_window(offset, elems, elem, 16, 16 * MB).unwrap();
            assert!(start.is_multiple_of(16) && skip <= 255, "{offset:#x}");
            assert_eq!(start + skip * elem, offset, "{offset:#x}: the view's first element");
            assert!(width >= skip + elems && width.is_power_of_two(), "{offset:#x}: holds the view");
        }
        // Inside an element (an RGB32 view 12 bytes past a 16-byte unit), and a view the
        // buffer's end cuts: no shared texture.
        assert_eq!(texbuf_window(0x100c, 4, 12, 16, 16 * MB), None);
        assert_eq!(texbuf_window(16 * MB - 64, 32, 4, 16, 16 * MB), None);
    }

    /// With the switch, two read-only views in one window name the same texture with their
    /// own element offsets; writable views keep a texture each. Without it, each view has its own.
    #[test]
    fn read_only_views_in_one_window_share_one_texture_with_the_switch() {
        for window in [false, true] {
            let mut m = Metal::new().unwrap();
            m.texbuf_window = window;
            let region = Region::new(4 * page_size(), None).unwrap();
            let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
            let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
            // SAFETY: inside the region.
            let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
            let words = |i: usize| -> [u64; 3] {
                // SAFETY: `i` is inside the heap buffer; the GPU is idle.
                unsafe { heap.buf().contents().as_ptr().cast::<[u64; 3]>().add(i).read_unaligned() }
            };
            for (i, (offset, writable)) in [(0x1118usize, false), (0x1228, false), (0x1118, true), (0x1228, true)].into_iter().enumerate() {
                assert!(m.write_typed_buffer(&heap, i, &buf, at(offset), 64, Format::R32Float, writable));
            }
            let skip = |i: usize| words(i)[2] >> 32;
            assert_eq!(words(0)[1] == words(1)[1], window, "read-only views share a texture only with the switch");
            assert_ne!(words(2)[1], words(3)[1], "writable views never share");
            assert_eq!((skip(0), skip(1)), if window { (0x118 / 4, 0x228 / 4) } else { (2, 2) });
            assert_eq!(words(1)[0], m.gpu_address(&buf, at(0x1228)), "the view's own address");
        }
    }

    /// A typed view that starts inside a 16-byte unit gets a texture of its own (made from the
    /// multiple of the alignment below it) and its entry says how many elements in the view
    /// starts (metadata bits 32-39), not a raw entry with no texture. One that starts inside an
    /// element, or more than 255 elements in, still falls back to a raw entry.
    #[test]
    fn a_typed_view_inside_a_16_byte_unit_names_a_texture_and_its_element_offset() {
        let m = Metal::new().unwrap();
        let region = Region::new(4 * page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        // SAFETY: inside the region.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let words = |i: usize| -> [u64; 3] {
            // SAFETY: `i` is inside the heap buffer; the GPU is idle.
            unsafe { heap.buf().contents().as_ptr().cast::<[u64; 3]>().add(i).read_unaligned() }
        };
        for (i, (offset, format, skip)) in
            [(0x1dd2usize, Format::R16Uint, 1u64), (0x1e88, Format::Rg32Float, 1), (0x100c, Format::R32Uint, 3)]
                .into_iter()
                .enumerate()
        {
            assert!(m.write_typed_buffer(&heap, i, &buf, at(offset), 64, format, true), "{format:?}");
            let w = words(i);
            assert_eq!(w[0], m.gpu_address(&buf, at(offset)), "{format:?}: the view's own address");
            assert_ne!(w[1], 0, "{format:?}: a texture of its own");
            assert_eq!(w[2], 64 | skip << 32, "{format:?}: size and element offset");
        }
        // Inside an element: raw, no texture.
        assert!(!m.write_typed_buffer(&heap, 3, &buf, at(0x1002), 64, Format::R32Uint, false));
        assert_eq!(words(3)[1], 0);
        assert_eq!(words(3)[2], 64);
    }

    #[test]
    fn write_texture_dense_fast_path_skips_redundant_writes() {
        let m = Metal::new().unwrap();
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        let tex = m
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        m.write_texture(&heap, 0, &tex, 0.0);
        let dense = heap.dense.as_ref().expect("dense slab active by default");
        let after_first = m.counts.get();
        // Identical texture & min_lod hits EntrySame without bumping entry_writes or dirtying set.
        heap.dirty.set(false);
        m.write_texture(&heap, 0, &tex, 0.0);
        let after_same = m.counts.get();
        assert_eq!(after_same.entry_writes, after_first.entry_writes);
        assert!(!heap.dirty.get());
        // Different min_lod on the same texture updates the slot word without retiring the ref.
        m.write_texture(&heap, 0, &tex, 1.5);
        assert_eq!(m.counts.get().entry_writes, after_first.entry_writes + 1);
        assert_eq!(dense.borrow().retired(), 0);
        assert!(!heap.dirty.get());
    }

    #[test]
    fn write_texture_fused_root_ptr_matches_dense_for_standalone_child_and_buffer_textures() {
        let m = Metal::new().unwrap();
        let dense_heap = m.create_heap_as(HeapKind::Resource, 8, true).unwrap();
        let ref_heap = m.create_heap_as(HeapKind::Resource, 8, false).unwrap();

        let root = m
            .create_texture(&TextureDesc {
                dim: TexDim::D2Array,
                width: 16,
                height: 16,
                depth_or_layers: 2,
                mips: 2,
                format: Format::Rgba8Unorm,
                unordered_access: true,
                render_target: false,
            })
            .unwrap();
        assert_ne!(root.root_ptr, 0);
        let view = m
            .create_texture_view(
                &root,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (1, 1),
                    slices: (1, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        assert!(view.meta.has_parent);
        assert_eq!(view.root_ptr, root.root_ptr);
        // Child view must ALREADY be registered on `root.alive` at `create_texture_view` time
        // (before `write_texture` is ever called).
        let view_ptr = Retained::as_ptr(&view.tex) as *const u8 as usize;
        let mut saw_view = false;
        assert!(root.alive.for_each_tracked_child_view(|r| {
            if Retained::as_ptr(&r) as *const u8 as usize == view_ptr {
                saw_view = true;
            }
            true
        }));
        assert!(saw_view, "child view must be registered once at create_texture_view");

        // Buffer-backed texture (`root_ptr == 0`, `meta.is_buffer == true`).
        let (buf, ptr) = m.host_buffer(64 * 1024).unwrap();
        let buf_tex = m
            .create_texture_over_memory(
                &buf,
                ptr,
                &TextureDesc::d2(Format::Rgba8Unorm, 16, 16),
                256,
            )
            .unwrap();
        assert!(buf_tex.meta.is_buffer);
        assert_eq!(buf_tex.root_ptr, 0);

        // Write standalone, child view, second slot with same child view (Dense hit), and buffer-backed.
        for heap in [&dense_heap, &ref_heap] {
            m.write_texture(heap, 0, &root, 0.0);
            m.write_texture(heap, 1, &view, 0.0);
            m.write_texture(heap, 2, &view, 0.5);
            m.write_texture(heap, 3, &buf_tex, 0.0);
        }

        // Verify exact Dense allocation keys, `is_texture` flags, views, and parity with non-dense heap.
        let dense = dense_heap.dense.as_ref().unwrap().borrow();
        let buf_ptr = (ProtocolObject::from_ref(&*buf.buf) as *const ProtocolObject<dyn MTLResource>)
            .cast::<()>() as usize;
        // Slot 0: standalone root texture.
        let (k0, a0, v0) = dense.get(0).expect("slot 0");
        assert_eq!(k0, root.root_ptr);
        assert!(a0.is_texture);
        assert!(v0.is_none());
        // Slots 1 & 2: child view shares root parent allocation and attaches child view.
        for slot in [1, 2] {
            let (ks, alloc, vs) = dense.get(slot).expect("child view slot");
            assert_eq!(ks, root.root_ptr);
            assert!(alloc.is_texture);
            assert_eq!(
                vs.map(|v| Retained::as_ptr(v) as *const u8 as usize),
                Some(view_ptr)
            );
        }
        // Slot 3: buffer-backed texture tracks backing MTLBuffer (`is_texture == false`) + view.
        let (k3, a3, v3) = dense.get(3).expect("buffer-backed slot");
        assert_eq!(k3, buf_ptr);
        assert!(!a3.is_texture);
        assert_eq!(
            v3.map(|v| Retained::as_ptr(v) as *const u8 as usize),
            Some(Retained::as_ptr(&buf_tex.tex) as *const u8 as usize)
        );
        // Only 2 distinct live root allocations (root texture + backing buffer).
        assert_eq!(dense.live(), 2);
        drop(dense);

        // Exact slot-by-slot parity between dense and non-dense heaps.
        for slot in 0..4 {
            let (d_res, d_view) = dense_heap.entry(slot).expect("dense entry");
            let (r_res, r_view) = ref_heap.entry(slot).expect("ref entry");
            assert_eq!(d_res, r_res, "slot {slot} root resource must match");
            assert_eq!(
                d_view.as_ref().map(|v| Retained::as_ptr(v) as *const u8 as usize),
                r_view.as_ref().map(|v| Retained::as_ptr(v) as *const u8 as usize),
                "slot {slot} view must match"
            );
            assert_eq!(dense_heap.argument_words(slot), ref_heap.argument_words(slot));
        }

        // Idempotent child-view rewrite skips entry write cleanly.
        let writes_before = m.counts.get().entry_writes;
        m.write_texture(&dense_heap, 1, &view, 0.0);
        assert_eq!(m.counts.get().entry_writes, writes_before);
    }

    #[test]
    fn buffer_view_8192_cache_avoids_thrashing_past_1024_and_evicts_past_8192() {
        assert_eq!(BUFFER_VIEWS, 8192);
        let m = Metal::new().unwrap();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let (buf, ptr) = m.host_buffer((BUFFER_VIEWS + 16) * 16).unwrap();

        // Populate 2048 (>1024) distinct views: all must stay cached in `hot` with zero thrashing.
        assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 16, Format::Rgba32Uint, true));
        let first_ptr = Retained::as_ptr(&heap.entry(0).unwrap().1.unwrap()) as *const u8 as usize;
        for k in 2..=2048usize {
            assert!(m.write_typed_buffer(&heap, 1, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
        }
        assert_eq!(buf.views.borrow().0.len(), 2048);
        assert!(buf.views.borrow().1.is_empty());
        assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, 16, Format::Rgba32Uint, true));
        let hit_ptr = Retained::as_ptr(&heap.entry(2).unwrap().1.unwrap()) as *const u8 as usize;
        assert_eq!(hit_ptr, first_ptr, "view #1 must remain cached past 1024 entries");

        // Cross hot generation cap (`BUFFER_VIEWS / 2 = 4096`) -> view #1 moves to `cold`, then promotes on hit.
        for k in 2049..=(BUFFER_VIEWS / 2 + 2) {
            assert!(m.write_typed_buffer(&heap, 1, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
        }
        assert_eq!(buf.views.borrow().1.len(), BUFFER_VIEWS / 2);
        assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, 16, Format::Rgba32Uint, true));
        let promoted_ptr = Retained::as_ptr(&heap.entry(2).unwrap().1.unwrap()) as *const u8 as usize;
        assert_eq!(promoted_ptr, first_ptr, "cold hit must promote and reuse original MTLTexture");

        // Push another `BUFFER_VIEWS` distinct views so untouched entry `k=2` evicts from BOTH generations.
        let key_k2 = (0usize, 2usize, pixel_format(Format::Rgba32Uint).0, true);
        assert!(buf.views.borrow().0.contains_key(&key_k2) || buf.views.borrow().1.contains_key(&key_k2));
        for k in (BUFFER_VIEWS / 2 + 3)..=(BUFFER_VIEWS / 2 + 3 + BUFFER_VIEWS) {
            assert!(m.write_typed_buffer(&heap, 1, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
        }
        let views = buf.views.borrow();
        assert!(!views.0.contains_key(&key_k2) && !views.1.contains_key(&key_k2));
        assert!(views.0.len() + views.1.len() <= BUFFER_VIEWS);
        drop(views);

        // Reusable thread-local `MTLTextureDescriptor` respects `hazard_untracked` toggling per Metal instance.
        let m_tracked = Metal::new().unwrap().with_hazard_untracked(false);
        let m_untracked = Metal::new().unwrap().with_hazard_untracked(true);
        let h_tracked = m_tracked.create_heap(HeapKind::Resource, 2).unwrap();
        let h_untracked = m_untracked.create_heap(HeapKind::Resource, 2).unwrap();
        let (b_t, p_t) = m_tracked.host_buffer(4096).unwrap();
        let (b_u, p_u) = m_untracked.host_buffer(4096).unwrap();
        assert!(m_tracked.write_typed_buffer(&h_tracked, 0, &b_t, p_t, 64, Format::Rgba32Uint, false));
        assert!(m_untracked.write_typed_buffer(&h_untracked, 0, &b_u, p_u, 64, Format::Rgba32Uint, true));
        assert_eq!(
            h_untracked.entry(0).unwrap().1.unwrap().hazardTrackingMode(),
            MTLHazardTrackingMode::Untracked
        );
        assert!(m_tracked.write_typed_buffer(&h_tracked, 1, &b_t, p_t, 128, Format::Rgba32Uint, false));
        assert_ne!(
            h_tracked.entry(1).unwrap().1.unwrap().hazardTrackingMode(),
            MTLHazardTrackingMode::Untracked
        );
    }

    #[test]
    fn create_texture_view_2gen_cache_hits_and_rotates() {
        let m = Metal::new().unwrap();
        let tex = m
            .create_texture(&TextureDesc {
                dim: TexDim::D2Array,
                width: 8,
                height: 8,
                depth_or_layers: 260,
                mips: 1,
                format: Format::Rgba8Unorm,
                unordered_access: false,
                render_target: false,
            })
            .unwrap();
        let view_for = |slice: usize| ViewDesc {
            format: Format::Rgba8Unorm,
            dim: Some(ViewDim::D2),
            mips: (0, 1),
            slices: (slice, 1),
            swizzle: ViewDesc::IDENTITY,
        };
        let first = m.create_texture_view(&tex, &view_for(0)).unwrap();
        let again = m.create_texture_view(&tex, &view_for(0)).unwrap();
        assert_eq!(Retained::as_ptr(&first.tex), Retained::as_ptr(&again.tex));
        assert_eq!((first.gpu_id, first.can_write), (again.gpu_id, again.can_write));

        // Fill hot generation past TEXTURE_VIEWS so slice 0 moves to cold, then verify cold hit promotes it.
        for slice in 1..=(TEXTURE_VIEWS + 4) {
            let _ = m.create_texture_view(&tex, &view_for(slice)).unwrap();
        }
        assert_eq!(tex.views.borrow().1.len(), TEXTURE_VIEWS);
        let promoted = m.create_texture_view(&tex, &view_for(0)).unwrap();
        assert_eq!(Retained::as_ptr(&first.tex), Retained::as_ptr(&promoted.tex));
        assert!(tex.views.borrow().0.len() >= 5);
    }

    #[test]
    fn encode_dedup_covers_indirect_index_and_gate_use_changed() {
        let m = Metal::new().unwrap();
        let region1 = Region::new(page_size(), None).unwrap();
        let region2 = Region::new(page_size(), None).unwrap();
        let b1 = m.wrap_title_memory(region1.ptr, region1.len).unwrap();
        let b2 = m.wrap_title_memory(region2.ptr, region2.len).unwrap();
        let r1 = ProtocolObject::from_ref(&*b1.buf);
        let r2 = ProtocolObject::from_ref(&*b2.buf);
        let mut held = Held::new(true);
        let mut bound_static = None;
        let q = m.create_queue().unwrap();
        let cb = q.0.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        assert!(held.use_changed(r1, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0));
        assert!(!held.use_changed(r1, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0));
        assert!(held.use_changed(r2, MTLResourceUsage::Read.0, 0));
        assert!(!held.use_changed(r2, MTLResourceUsage::Read.0, 0));

        // Verify batched gate encoding dedups shared pool buffer resource uses without panicking.
        let p1 = b1.base as *const u8;
        let p2 = b2.base as *const u8;
        let gate_records = [
            GateRecord { count: Some((&b1, p1, 0)), record: (&b1, p1), words: 3, kind: 2, pipe: 1, extra: 0 },
            GateRecord { count: Some((&b1, p1, 1)), record: (&b2, p2), words: 3, kind: 2, pipe: 2, extra: 0 },
            GateRecord { count: None, record: (&b1, p1), words: 3, kind: 2, pipe: 3, extra: 0 },
        ];
        let (out, base_off) = m.gate_buffer(gate_records.len()).unwrap();
        m.encode_gates_into(&e, &gate_records, false, (&out, base_off, 0), None, true).unwrap();
        m.bind_root_compute(&e, &RootArgs::default(), &Heaps::default(), None, &mut [None, None], &mut bound_static, &mut held);
        e.endEncoding();
    }

    #[test]
    fn parent_texture_residency_dedup_tracks_root_parent_and_holds_child_views() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        let Some(set) = &heap.set else { return };
        let parent = m
            .create_texture(&TextureDesc {
                dim: TexDim::D2Array,
                width: 32,
                height: 32,
                depth_or_layers: 4,
                mips: 2,
                format: Format::Rgba8Unorm,
                unordered_access: false,
                render_target: false,
            })
            .unwrap();
        let parent_id = (ProtocolObject::from_ref(&*parent.tex) as *const ProtocolObject<dyn MTLTexture>)
            .cast::<()>() as usize;
        let views: Vec<_> = (0..4)
            .map(|slice| {
                m.create_texture_view(
                    &parent,
                    &ViewDesc {
                        format: Format::Rgba8UnormSrgb,
                        dim: Some(ViewDim::D2),
                        mips: (0, 1),
                        slices: (slice, 1),
                        swizzle: ViewDesc::IDENTITY,
                    },
                )
                .unwrap()
            })
            .collect();
        let adds_before = m.residency_counts().set_adds;
        for (slot, view) in views.iter().enumerate() {
            m.write_texture(&heap, slot, view, 0.0);
            let (tracked_id, held_view) = heap.entry(slot).expect("written child view slot");
            assert_eq!(tracked_id, parent_id, "child view tracks parent texture in Dense.allocations");
            let held_view = held_view.expect("child view held in Slot.view");
            assert_eq!(Retained::as_ptr(&held_view), Retained::as_ptr(&view.tex));
        }
        m.write_texture(&heap, 4, &parent, 0.0);
        let (tracked_id, held_view) = heap.entry(4).expect("root slot");
        assert_eq!(tracked_id, parent_id);
        assert!(held_view.is_none(), "root texture needs no Slot.view");

        m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        assert_eq!(set.allocationCount(), 2, "heap buffer + single root parent texture only");
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*parent.tex)));
        for view in &views {
            assert!(
                !set.containsAllocation(ProtocolObject::from_ref(&*view.tex)),
                "child texture views must not be added individually to MTLResidencySet"
            );
        }
        assert_eq!(
            m.residency_counts().set_adds,
            adds_before + 1,
            "four child views + root parent add only one allocation"
        );
    }

    #[test]
    fn sticky_residency_elides_ring_heap_commits_and_reclaims_on_eviction_or_sweep() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let Some(set) = &heap.set else { return };
        let t1 = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 64, 64)).unwrap();
        let t2 = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 64, 64)).unwrap();
        let t2_weak = objc2::rc::Weak::from_retained(&t2.tex);

        m.write_texture(&heap, 0, &t1, 0.0);
        m.write_texture(&heap, 1, &t2, 0.0);
        let mut attached = Vec::new();
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_eq!(set.allocationCount(), 3);
        let commits_steady = heap.set_commits.get();
        let removes_steady = m.residency_counts().set_removes;

        // Ring-heap overwrites drop t1 and t2 1 -> 0 -> 1 repeatedly while live: zero commits/removes!
        for _ in 0..8 {
            m.clear_entry(&heap, 0);
            m.clear_entry(&heap, 1);
            m.use_heap_cb(&heap, &mut attached, |_| {});
            m.write_texture(&heap, 2, &t1, 0.0);
            m.write_texture(&heap, 3, &t2, 0.0);
            m.use_heap_cb(&heap, &mut attached, |_| {});
            m.clear_entry(&heap, 2);
            m.clear_entry(&heap, 3);
            m.use_heap_cb(&heap, &mut attached, |_| {});
            m.write_texture(&heap, 0, &t1, 0.0);
            m.write_texture(&heap, 1, &t2, 0.0);
            m.use_heap_cb(&heap, &mut attached, |_| {});
        }
        assert_eq!(heap.set_commits.get(), commits_steady, "live ring overwrites must not commit");
        assert_eq!(m.residency_counts().set_removes, removes_steady, "live ring overwrites must not remove");

        // Explicitly destroy t2 after clearing its slot: reclaimed on next use_heap_cb while t1 stays!
        m.clear_entry(&heap, 1);
        drop(t2);
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_eq!(heap.set_commits.get(), commits_steady + 1);
        assert_eq!(m.residency_counts().set_removes, removes_steady + 1);
        assert_eq!(set.allocationCount(), 2);
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*t1.tex)));
        m.let_go_of_done();
        assert!(t2_weak.load().is_none(), "destroyed sticky allocation released after commit");

        // Clear still-live t1, then trigger periodic sweep with threshold below allocatedSize.
        m.clear_entry(&heap, 0);
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_eq!(set.allocationCount(), 2, "live t1 stays resident before periodic sweep");
        heap.sweep_threshold_bytes.set(1);
        heap.sweep_countdown.set(1);
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert_eq!(set.allocationCount(), 1, "periodic threshold sweep reclaims unused live texture");
    }

    #[test]
    fn sticky_action_triggers_sweep_all_on_global_bytes_above_70_pct() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let Some(set) = heap.set.as_ref() else { return };
        if !heap.sticky.get() {
            return;
        }
        let t1 = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16)).unwrap();
        let mut attached = Vec::new();
        m.write_texture(&heap, 0, &t1, 0.0);
        m.use_heap_cb(&heap, &mut attached, |_| {});
        m.clear_entry(&heap, 0);
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert!(heap.sticky_retired.get() > 0);

        let threshold = m.recommended_working_set().saturating_mul(STICKY_SWEEP_PCT) / 100;
        assert!(
            set.allocatedSize() < threshold,
            "single-heap set must sit below 70% threshold for this test"
        );
        heap.sweep_threshold_bytes.set(0);
        heap.sweep_countdown.set(1);
        assert_eq!(
            heap.sticky_action_with_global_bytes(&m, set, || threshold),
            StickyAction::None,
            "global bytes at or below 70% do not trigger SweepAll"
        );
        heap.sweep_countdown.set(1);
        assert_eq!(
            heap.sticky_action_with_global_bytes(&m, set, || threshold.saturating_add(1)),
            StickyAction::SweepAll,
            "global bytes above 70% trigger SweepAll even when single-heap set is below 70%"
        );
    }

    #[test]
    fn retired_view_flushes_never_trigger_mid_frame_commit_set() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        if heap.set.is_none() { return }
        let (buf, ptr) = m.host_buffer(65536).unwrap();
        let new_tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16)).unwrap();

        // Make heap.dirty == true with an uncommitted new texture in slot 1.
        m.write_texture(&heap, 1, &new_tex, 0.0);
        assert!(heap.dirty.get());
        let commits_before = heap.set_commits.get();

        // Exceed RETIRED_OBJECTS retired views in slot 0 while heap.dirty == true.
        for k in 0..=RETIRED_OBJECTS {
            let size = 64 + ((k % 4) as u32) * 16;
            assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, size, Format::Rgba32Uint, true));
        }
        assert_eq!(
            heap.set_commits.get(),
            commits_before,
            "RETIRED_OBJECTS view flush must NOT trigger mid-frame heap.commit_set()"
        );
        assert!(heap.dirty.get(), "pending residency commit remains deferred until use_heap_cb");
        assert!(heap.pending_retired().1 <= RETIRED_OBJECTS);
    }

    #[test]
    fn gate_pipelines_are_precompiled_in_metal_new() {
        let m = Metal::new().unwrap();
        assert!(m.gate.get().is_some_and(Result::is_ok), "gate pipeline precompiled in Metal::new");
        assert!(m.gates.get().is_some_and(Result::is_ok), "gates pipeline precompiled in Metal::new");
    }

    #[test]
    fn gate_ring_suballocates_and_reuses_slabs_without_per_pass_allocations() {
        let m = Metal::new().unwrap();
        let (b1, o1) = m.gate_buffer(16).unwrap();
        let (b2, o2) = m.gate_buffer(16).unwrap();
        assert_eq!(Retained::as_ptr(&b1), Retained::as_ptr(&b2), "suballocated from same ring slab");
        assert_eq!(o1, 0);
        assert!(o2 >= 16 * GATE_STRIDE && o2.is_multiple_of(GATE_RING_ALIGN));
        assert_eq!(m.gate_ring.borrow().allocated, 1);

        // Large (>4 KiB) gate record table (>102 records) suballocates from gate_table_ring.
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let p = buf.base as *const u8;
        let many: Vec<_> = (0..120)
            .map(|i| GateRecord { count: Some((&buf, p, i)), record: (&buf, p), words: 3, kind: 2, pipe: i, extra: 0 })
            .collect();
        let q = m.create_queue().unwrap();
        let cb = q.0.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        let (out1, off1) = m.encode_gates(&e, &many, false).unwrap();
        let (out2, off2) = m.encode_gates(&e, &many, false).unwrap();
        e.endEncoding();
        assert_eq!(Retained::as_ptr(&out1), Retained::as_ptr(&out2));
        assert_ne!(off1, off2);
        assert_eq!(m.gate_table_ring.borrow().allocated, 1, ">4 KiB gate tables share one ring slab");
    }

    #[test]
    fn color_clear_rects_caches_scratch_textures_by_format_and_pow2_dimensions() {
        let m = Metal::new().unwrap();
        let target = m
            .create_texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::Rgba8Unorm, 64, 64)
            })
            .unwrap();
        let q = m.create_queue().unwrap();
        let f = m.create_fence(0).unwrap();
        let rects1 = [ClearRect { left: 0, top: 0, right: 17, bottom: 19 }];
        let rects2 = [ClearRect { left: 20, top: 20, right: 49, bottom: 51 }];
        // First clear: 17x19 -> pow2 32x32. Second clear: 29x31 -> same pow2 32x32!
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::ClearColorRects { target: &target, color: [1.0, 0.0, 0.0, 1.0], rects: &rects1 },
                    Pass::ClearColorRects { target: &target, color: [0.0, 1.0, 0.0, 1.0], rects: &rects2 },
                ],
                signals: &[(&f, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&f, 1, 5000));
        assert_eq!(
            m.clear_rect_scratch.borrow().len(),
            1,
            "same format + pow2 bucket reuses one cached scratch texture"
        );
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.read_texture(&target, 0, 0, &mut pixels, 64 * 4, 0);
        // Pixel (5, 5) inside rects1 is red; pixel (25, 25) inside rects2 is green.
        let px = |x: usize, y: usize| &pixels[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
        assert_eq!(px(5, 5), &[255, 0, 0, 255]);
        assert_eq!(px(25, 25), &[0, 255, 0, 255]);
    }

    #[test]
    fn indirect_dispatch_mesh_promotes_zero_yz_without_affecting_compute_dispatch() {
        let m = Metal::new().unwrap();
        let (buf, ptr) = m.host_buffer(256).unwrap();
        let cases: &[[u32; 3]] = &[
            [12, 0, 0],        // 0: kind 6 -> [12, 1, 1]
            [0, 0, 0],         // 1: kind 6 -> [0, 0, 0]
            [12, 2, 3],        // 2: kind 6 -> [12, 2, 3]
            [5_000_000, 0, 0], // 3: kind 6 -> over limit [0, 0, 0]
            [12, 0, 0],        // 4: kind 2 (compute) -> stays [12, 0, 0]
            [12, 0, 2],        // 5: kind 6 -> partial zero stays [12, 0, 2]
        ];
        // SAFETY: `buf` is 256 bytes of shared memory; 6 * 12 = 72 bytes fit cleanly.
        unsafe {
            let dst = ptr.cast::<u32>();
            for (i, c) in cases.iter().enumerate() {
                dst.add(i * 4).copy_from_nonoverlapping(c.as_ptr(), 3);
            }
        }
        let rec = |i: usize, kind: u32| GateRecord {
            count: None,
            // SAFETY: `i * 16 < 256`.
            record: (&buf, unsafe { ptr.add(i * 16) }),
            words: 3,
            kind,
            pipe: i as u32,
            extra: 0,
        };
        let records = [
            rec(0, 6),
            rec(1, 6),
            rec(2, 6),
            rec(3, 6),
            rec(4, 2),
            rec(5, 6),
        ];
        let (readback, rb_ptr) = m.host_buffer(records.len() * GATE_STRIDE).unwrap();
        let q = m.create_queue().unwrap();
        let cb = q.0.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        let (out, off) = m.encode_gates(&e, &records, false).unwrap();
        e.endEncoding();
        let b = cb.blitCommandEncoder().unwrap();
        // SAFETY: `off + records.len() * GATE_STRIDE` fits inside `out` and `readback`.
        unsafe {
            b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &out,
                off,
                &readback.buf,
                0,
                records.len() * GATE_STRIDE,
            );
        }
        b.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let read_out = |i: usize| -> [u32; 3] {
            // SAFETY: `readback` holds `records.len() * GATE_STRIDE` bytes after completion.
            unsafe {
                let p = rb_ptr.add(i * GATE_STRIDE).cast::<u32>();
                [*p, *p.add(1), *p.add(2)]
            }
        };
        assert_eq!(read_out(0), [12, 1, 1], "indirect DispatchMesh (n, 0, 0) promotes to (n, 1, 1)");
        assert_eq!(read_out(1), [0, 0, 0], "indirect DispatchMesh (0, 0, 0) stays zero");
        assert_eq!(read_out(2), [12, 2, 3], "indirect DispatchMesh (n, y, z) unchanged");
        assert_eq!(read_out(3), [0, 0, 0], "over-limit indirect DispatchMesh still gated to zero");
        assert_eq!(read_out(4), [12, 0, 0], "compute Dispatch (n, 0, 0) must remain unchanged");
        assert_eq!(read_out(5), [12, 0, 2], "indirect DispatchMesh with nonzero z must not promote");
    }

    #[test]
    fn mtl4_elides_zero_effective_draw_non_clear_render_passes_and_keeps_clears() {
        use baremetal_backend::resources::{
            ColorTarget, DepthTarget, Draw, DrawCall, DrawState, Format, Pass, RenderPass,
            ResourceBackend, TextureDesc, Topology, Viewport,
        };

        let Some(m) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(uint id [[vertex_id]]) { return float4(0,0,0,1); }\nfragment float4 f() { return float4(1); }",
                ),
                None,
            )
            .expect("msl lib");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(
            lib.newFunctionWithName(&objc2_foundation::NSString::from_str("v"))
                .as_deref(),
        );
        pd.setFragmentFunction(
            lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f"))
                .as_deref(),
        );
        // SAFETY: attachment 0 is valid.
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pso_ok = RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("pso"),
        );
        let mut pso_no_cull = RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("pso2"),
        );
        pso_no_cull.cull = None;

        let mut cdesc = TextureDesc::d2(Format::Rgba8Unorm, 64, 64);
        cdesc.render_target = true;
        let color_tex = m.create_texture(&cdesc).unwrap();
        let mut ddesc = TextureDesc::d2(Format::D32Float, 64, 64);
        ddesc.render_target = true;
        let depth_tex = m.create_texture(&ddesc).unwrap();

        let mk_draw = |pipeline, call: DrawCall, state: DrawState| Draw {
            pipeline,
            topology: Topology::Triangles,
            state,
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: crate::backend::HeapAccess::default(),
            call,
            indirect: None,
            count: None,
        };
        let valid_call = DrawCall::Arrays {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        };
        let empty_call = DrawCall::Arrays {
            vertex_count: 0,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        };
        let zero_vp = DrawState {
            viewport: Some(Viewport {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }),
            ..DrawState::default()
        };
        let zero_scissor = DrawState {
            scissor: Some([100, 100, 120, 120]),
            ..DrawState::default()
        };

        let passes = [
            // 0: empty 0-draw, no clear -> elided (`None`).
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &color_tex, clear: None }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            // 1: non-empty `draws`, every draw statically skipped, no clear -> elided (`None`).
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &color_tex, clear: None }],
                depth: None,
                draws: vec![
                    mk_draw(&pso_ok, empty_call, DrawState::default()),
                    mk_draw(&pso_ok, valid_call, zero_vp),
                    mk_draw(&pso_ok, valid_call, zero_scissor),
                    mk_draw(&pso_no_cull, valid_call, DrawState::default()),
                ],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            // 2: 0-draw color Clear -> MUST KEEP (`Some`).
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &color_tex, clear: Some([1.0, 0.0, 0.0, 1.0]) }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            // 3: 0-draw depth Clear -> MUST KEEP (`Some`).
            Pass::Render(RenderPass {
                color: Vec::new(),
                depth: Some(DepthTarget {
                    texture: &depth_tex,
                    clear: Some(1.0),
                    clear_stencil: None,
                }),
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            // 4: 1 effective draw, no clear -> MUST KEEP (`Some`).
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &color_tex, clear: None }],
                depth: None,
                draws: vec![mk_draw(&pso_ok, valid_call, DrawState::default())],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
        ];

        let prepared = build_mtl4_prepared_renders(&m.dev, &passes).expect("build prepared renders");
        assert_eq!(prepared.len(), 5);
        assert!(prepared[0].is_none(), "0-draw non-clear render pass must be elided");
        assert!(prepared[1].is_none(), "render pass with only statically-skipped draws and no clear must be elided");
        assert!(prepared[2].is_some(), "0-draw color clear render pass must NEVER be elided");
        assert!(prepared[3].is_some(), "0-draw depth clear render pass must NEVER be elided");
        assert!(prepared[4].is_some(), "render pass with an effective draw must NEVER be elided");
    }

    #[test]
    fn texture_meta_and_attachment_key_match_direct_objc_properties() {
        use baremetal_backend::resources::{
            Format, ResourceBackend as _, TexDim, TextureDesc, ViewDesc,
        };

        let m = Metal::new().expect("Metal device");
        let assert_matches_objc = |label: &str, t: &Texture| {
            let (objc_root, objc_lvl, objc_slice) = match t.tex.parentTexture() {
                Some(p) => (
                    Retained::as_ptr(&p) as usize,
                    t.tex.parentRelativeLevel() as u64,
                    t.tex.parentRelativeSlice() as u64,
                ),
                None => (Retained::as_ptr(&t.tex) as usize, 0, 0),
            };
            let objc_key = (
                objc_root,
                objc_lvl,
                objc_slice,
                t.tex.pixelFormat().0 as u64,
                t.tex.textureType().0 as u64,
                t.tex.mipmapLevelCount() as u64,
                t.tex.arrayLength() as u64,
            );
            assert_eq!(
                attachment_key(t),
                objc_key,
                "{label}: 0-ObjC attachment_key must match direct ObjC query"
            );
            assert_eq!(t.meta.width, t.tex.width(), "{label}: width");
            assert_eq!(t.meta.height, t.tex.height(), "{label}: height");
            assert_eq!(t.meta.mtl_format, t.tex.pixelFormat(), "{label}: mtl_format");
            assert_eq!(t.meta.is_buffer, t.tex.buffer().is_some(), "{label}: is_buffer");
            assert_eq!(
                t.meta.is_heap_placed,
                MTLResource::heap(&*t.tex).is_some(),
                "{label}: is_heap_placed"
            );
            assert_eq!(t.meta.parent_level as u64, objc_lvl, "{label}: parent_level");
            assert_eq!(t.meta.parent_slice as u64, objc_slice, "{label}: parent_slice");
        };

        // 1. Standalone 2D texture + mip view.
        let mut d2 = TextureDesc::d2(Format::Rgba8Unorm, 32, 16);
        d2.mips = 3;
        d2.render_target = true;
        let t2 = m.create_texture(&d2).expect("2D tex");
        assert_matches_objc("standalone_2d", &t2);
        let t2_mip1 = m
            .create_texture_view(
                &t2,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (1, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("2D mip1 view");
        assert_matches_objc("standalone_2d_mip1_view", &t2_mip1);

        // 2. 2DArray texture + non-zero mip/slice view.
        let d2a = TextureDesc {
            dim: TexDim::D2Array,
            format: Format::Rgba8Unorm,
            width: 16,
            height: 16,
            depth_or_layers: 4,
            mips: 2,
            render_target: true,
            unordered_access: false,
        };
        let t2a = m.create_texture(&d2a).expect("2DArray tex");
        assert_matches_objc("standalone_2d_array", &t2a);
        let t2a_slice2 = m
            .create_texture_view(
                &t2a,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(baremetal_backend::resources::ViewDim::D2),
                    mips: (1, 1),
                    slices: (2, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .expect("2DArray mip1 slice2 view");
        assert_matches_objc("standalone_2d_array_mip1_slice2", &t2a_slice2);

        // 3. Buffer-backed textures (root_ptr == 0): must NOT collide with each other!
        let (buf, base_ptr) = m.host_buffer(64 * 1024).expect("host_buffer");
        let align = m.linear_alignment(Format::Rgba8Unorm).max(256);
        let row_pitch = (16 * 4usize).next_multiple_of(align);
        let mut bd = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        bd.render_target = true;
        let bt0 = m
            .create_texture_over_memory(&buf, base_ptr, &bd, row_pitch)
            .expect("buffer tex 0");
        let bt1 = m
            .create_texture_over_memory(&buf, unsafe { base_ptr.add(row_pitch * 16) }, &bd, row_pitch)
            .expect("buffer tex 1");
        assert_matches_objc("buffer_tex_0", &bt0);
        assert_matches_objc("buffer_tex_1", &bt1);
        assert!(bt0.meta.is_buffer);
        assert!(!bt0.meta.is_heap_placed);
        assert_ne!(
            attachment_key(&bt0).0,
            attachment_key(&bt1).0,
            "distinct buffer-backed textures must not collide on root_ptr == 0"
        );

        // 4. Heap-placed texture (`MTLHeap::newTextureWithDescriptor`).
        let hd = MTLHeapDescriptor::new();
        hd.setSize(4 * 1024 * 1024);
        hd.setStorageMode(MTLStorageMode::Private);
        hd.setType(MTLHeapType::Automatic);
        if let Some(heap) = m.dev.newHeapWithDescriptor(&hd) {
            let td = MTLTextureDescriptor::new();
            td.setTextureType(MTLTextureType::Type2D);
            td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            td.setStorageMode(MTLStorageMode::Private);
            td.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            // SAFETY: valid 16x16 texture dimensions.
            unsafe {
                td.setWidth(16);
                td.setHeight(16);
            }
            if let Some(placed) = heap.newTextureWithDescriptor(&td) {
                let ht = Texture::from_raw_for_test(placed, Format::Rgba8Unorm);
                assert!(ht.meta.is_heap_placed, "heap-placed texture must cache is_heap_placed=true");
                assert!(!ht.meta.is_buffer);
                assert_matches_objc("heap_placed_2d", &ht);
            }
        }
    }
}
