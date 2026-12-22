//! Reusable flat submission bump arena (`SubmitArena`) for `NativeHost::execute` (W3-01).
//!
//! Eliminates per-command `Prep` `Vec` allocations (`bufs`, `vertex`, `blit`), intermediate
//! `Vec<Vec<Dispatch>>` allocations, and per-submission `Pass`/`Draw`/`Dispatch`/`RootArgs`
//! heap churn by retaining high-water-mark slab capacities across submissions and resetting in
//! O(1) (`clear()`).

use std::alloc::Layout;
use std::mem::{ManuallyDrop, align_of, size_of};
use std::ptr::NonNull;
use std::rc::Rc;

use baremetal_backend::backend::{BarrierBefore, Dispatch, HeapRange, RootArgs};
use baremetal_backend::resources::{BlitOp, ColorTarget, Draw, GraphicsBackend, Pass};

use super::{Group, Prep, PrepSlot};

/// Upper bound on recycled per-command sub-vectors per pool so a pathological frame spike does
/// not pin unbounded memory forever while covering normal world frames without misses.
const MAX_POOL_VECS: usize = 8192;

/// Holds the raw heap allocation of an *empty* (`len == 0`) `Vec<T>` so a borrow-scoped
/// `Vec<T<'a>>` can safely reuse the same heap capacity across submissions without any `'a`
/// value ever outliving its borrow scope.
pub(super) struct ReusableVec {
    ptr: *mut u8,
    cap: usize,
    elem_size: usize,
    elem_align: usize,
    layout: Option<Layout>,
}

impl Default for ReusableVec {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
            elem_size: 0,
            elem_align: 0,
            layout: None,
        }
    }
}

impl ReusableVec {
    fn free_raw(&mut self) {
        if let Some(layout) = self.layout.take() {
            debug_assert!(!self.ptr.is_null() && self.cap > 0 && layout.size() > 0);
            // SAFETY: `self.ptr` and `layout` came from a `Vec<T>` allocated by the global
            // allocator with `len == 0` (all elements were dropped before `put_from`).
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
        self.ptr = std::ptr::null_mut();
        self.cap = 0;
        self.elem_size = 0;
        self.elem_align = 0;
    }

    pub(super) fn capacity(&self) -> usize {
        self.cap
    }

    /// Checks out the retained heap allocation as an empty `Vec<T>`, or returns `Vec::new()`
    /// if empty or layout-incompatible.
    pub(super) fn take_as<T>(&mut self) -> Vec<T> {
        if self.cap > 0
            && size_of::<T>() > 0
            && self.elem_size == size_of::<T>()
            && self.elem_align == align_of::<T>()
            && self.layout.is_some()
        {
            let ptr = self.ptr.cast::<T>();
            let cap = self.cap;
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
            self.elem_size = 0;
            self.elem_align = 0;
            self.layout = None;
            // SAFETY: `ptr` was originally obtained from a `Vec` with identical element size and
            // alignment, `len == 0`, and capacity `cap`, allocated via the global allocator.
            unsafe { Vec::from_raw_parts(ptr, 0, cap) }
        } else {
            Vec::new()
        }
    }

    /// Clears `v` (dropping every element immediately so no borrows survive) and retains its
    /// heap allocation for future reuse.
    pub(super) fn put_from<T>(&mut self, mut v: Vec<T>) {
        v.clear();
        let cap = v.capacity();
        if cap == 0 || size_of::<T>() == 0 {
            return;
        }
        let Ok(layout) = Layout::array::<T>(cap) else {
            return;
        };
        if layout.size() == 0 {
            return;
        }
        self.free_raw();
        let mut md = ManuallyDrop::new(v);
        let ptr = md.as_mut_ptr().cast::<u8>();
        debug_assert!(NonNull::new(ptr).is_some());
        self.ptr = ptr;
        self.cap = cap;
        self.elem_size = size_of::<T>();
        self.elem_align = align_of::<T>();
        self.layout = Some(layout);
    }
}

impl Drop for ReusableVec {
    fn drop(&mut self) {
        self.free_raw();
    }
}

/// Snapshot of slab and pool capacities before a submission, used to detect any steady-state growth.
pub(super) struct ArenaCaps {
    prep_bufs: usize,
    prep_vertex: usize,
    prep_blit: usize,
    preps: usize,
    prep_roots: usize,
    prep_ps_roots: usize,
    prep_uses: usize,
    slots: usize,
    heap_ranges: usize,
    cut: usize,
    cmd_barriers: usize,
    groups: usize,
    copy_passes: usize,
    compute_spans: usize,
    cmds: usize,
    dropped: usize,
    buffers: usize,
    dispatches: usize,
    passes: usize,
    gpu_waits: usize,
    root_pool_cap: usize,
    root_views_pool_cap: usize,
    buf_ref_pool_cap: usize,
    vertex_ref_pool_cap: usize,
    draw_vec_pool_cap: usize,
    color_vec_pool_cap: usize,
    blit_vec_pool_cap: usize,
}

/// Reusable lifetime-scoped slabs and sub-vector pools for `Pass`/`Dispatch`/`Draw` building.
/// Separated from [`PrepArena`] so Rust permits simultaneous `&PrepArena` and `&mut PassSlabs`
/// borrows during pass construction.
#[derive(Default)]
pub(super) struct PassSlabs {
    pub(super) cmds: ReusableVec,
    pub(super) dropped: ReusableVec,
    pub(super) buffers: ReusableVec,
    pub(super) dispatches: ReusableVec,
    pub(super) passes: ReusableVec,
    pub(super) gpu_waits: ReusableVec,
    root_pool: Vec<RootArgs>,
    root_views_pool: Vec<Vec<(usize, bool)>>,
    buf_ref_pool: Vec<ReusableVec>,
    vertex_ref_pool: Vec<ReusableVec>,
    draw_vec_pool: Vec<ReusableVec>,
    color_vec_pool: Vec<ReusableVec>,
    blit_vec_pool: Vec<ReusableVec>,
}

impl PassSlabs {
    pub(super) fn take_root(&mut self) -> RootArgs {
        if let Some(mut r) = self.root_pool.pop() {
            r.0.clear();
            r
        } else {
            // Pre-size to one cache line so small shaders (16-64 B root args) share a uniform
            // bucket and never trigger resize ping-pong when recycled across stages.
            RootArgs(Vec::with_capacity(64))
        }
    }

    pub(super) fn recycle_root(&mut self, mut r: RootArgs) {
        r.0.clear();
        if r.0.capacity() > 0 && self.root_pool.len() < MAX_POOL_VECS {
            self.root_pool.push(r);
        }
    }

    pub(super) fn take_root_views(&mut self) -> Vec<(usize, bool)> {
        if let Some(mut v) = self.root_views_pool.pop() {
            v.clear();
            v
        } else {
            Vec::new()
        }
    }

    pub(super) fn recycle_root_views(&mut self, mut v: Vec<(usize, bool)>) {
        v.clear();
        if v.capacity() > 0 && self.root_views_pool.len() < MAX_POOL_VECS {
            self.root_views_pool.push(v);
        }
    }

    pub(super) fn take_buf_refs<'a, B: GraphicsBackend>(&mut self) -> Vec<&'a B::Buffer> {
        if let Some(mut slot) = self.buf_ref_pool.pop() {
            slot.take_as()
        } else {
            Vec::new()
        }
    }

    pub(super) fn recycle_buf_refs<B: GraphicsBackend>(&mut self, v: Vec<&B::Buffer>) {
        if v.capacity() > 0 && self.buf_ref_pool.len() < MAX_POOL_VECS {
            let mut slot = ReusableVec::default();
            slot.put_from(v);
            self.buf_ref_pool.push(slot);
        }
    }

    pub(super) fn take_vertex_refs<'a, B: GraphicsBackend>(
        &mut self,
    ) -> Vec<(usize, &'a B::Buffer, *const u8)> {
        if let Some(mut slot) = self.vertex_ref_pool.pop() {
            slot.take_as()
        } else {
            Vec::new()
        }
    }

    pub(super) fn recycle_vertex_refs<B: GraphicsBackend>(
        &mut self,
        v: Vec<(usize, &B::Buffer, *const u8)>,
    ) {
        if v.capacity() > 0 && self.vertex_ref_pool.len() < MAX_POOL_VECS {
            let mut slot = ReusableVec::default();
            slot.put_from(v);
            self.vertex_ref_pool.push(slot);
        }
    }

    pub(super) fn take_draws<'a, B: GraphicsBackend>(&mut self) -> Vec<Draw<'a, B>> {
        if let Some(mut slot) = self.draw_vec_pool.pop() {
            slot.take_as()
        } else {
            Vec::new()
        }
    }

    pub(super) fn recycle_draws<B: GraphicsBackend>(&mut self, mut v: Vec<Draw<'_, B>>) {
        for draw in v.drain(..) {
            self.recycle_draw(draw);
        }
        if v.capacity() > 0 && self.draw_vec_pool.len() < MAX_POOL_VECS {
            let mut slot = ReusableVec::default();
            slot.put_from(v);
            self.draw_vec_pool.push(slot);
        }
    }

    pub(super) fn take_colors<'a, B: GraphicsBackend>(&mut self) -> Vec<ColorTarget<'a, B>> {
        if let Some(mut slot) = self.color_vec_pool.pop() {
            slot.take_as()
        } else {
            Vec::new()
        }
    }

    pub(super) fn recycle_colors<B: GraphicsBackend>(&mut self, v: Vec<ColorTarget<'_, B>>) {
        if v.capacity() > 0 && self.color_vec_pool.len() < MAX_POOL_VECS {
            let mut slot = ReusableVec::default();
            slot.put_from(v);
            self.color_vec_pool.push(slot);
        }
    }

    pub(super) fn take_blits<'a, B: GraphicsBackend>(&mut self) -> Vec<BlitOp<'a, B>> {
        if let Some(mut slot) = self.blit_vec_pool.pop() {
            slot.take_as()
        } else {
            Vec::new()
        }
    }

    pub(super) fn recycle_blits<B: GraphicsBackend>(&mut self, v: Vec<BlitOp<'_, B>>) {
        if v.capacity() > 0 && self.blit_vec_pool.len() < MAX_POOL_VECS {
            let mut slot = ReusableVec::default();
            slot.put_from(v);
            self.blit_vec_pool.push(slot);
        }
    }

    pub(super) fn recycle_draw<B: GraphicsBackend>(&mut self, draw: Draw<'_, B>) {
        self.recycle_root(draw.root);
        if let Some(frag) = draw.fragment_root {
            self.recycle_root(frag);
        }
        if let Some(obj) = draw.object_root {
            self.recycle_root(obj);
        }
        self.recycle_buf_refs::<B>(draw.resources);
        self.recycle_vertex_refs::<B>(draw.vertex_buffers);
    }

    pub(super) fn recycle_dispatch<B: GraphicsBackend>(&mut self, dispatch: Dispatch<'_, B>) {
        self.recycle_root(dispatch.root);
        self.recycle_buf_refs::<B>(dispatch.resources);
        if let Some(views) = dispatch.root_heap_views {
            self.recycle_root_views(views);
        }
    }

    pub(super) fn recycle_pass<B: GraphicsBackend>(&mut self, pass: Pass<'_, B>) {
        match pass {
            Pass::Render(render) => {
                self.recycle_colors::<B>(render.color);
                self.recycle_draws::<B>(render.draws);
            }
            Pass::Blit(ops) => {
                self.recycle_blits::<B>(ops);
            }
            Pass::Compute(_) | Pass::ClearColorRects { .. } => {}
            #[cfg(target_os = "macos")]
            Pass::Ambient(_) | Pass::Upscale(_) => {}
        }
    }

    pub(super) fn recycle_passes<B: GraphicsBackend>(&mut self, mut passes: Vec<Pass<'_, B>>) {
        for pass in passes.drain(..) {
            self.recycle_pass(pass);
        }
        self.passes.put_from(passes);
    }

    pub(super) fn recycle_dispatches<B: GraphicsBackend>(
        &mut self,
        mut dispatches: Vec<Dispatch<'_, B>>,
    ) {
        for dispatch in dispatches.drain(..) {
            self.recycle_dispatch(dispatch);
        }
        self.dispatches.put_from(dispatches);
    }
}

/// Owned flat bump slabs for `NativeHost::prep` and `NativeHost::execute`.
pub(super) struct PrepArena<B: GraphicsBackend> {
    pub(super) prep_bufs: Vec<Rc<B::Buffer>>,
    pub(super) prep_vertex: Vec<(usize, Rc<B::Buffer>, *const u8)>,
    pub(super) prep_blit: Vec<(Rc<B::Buffer>, *const u8)>,
    pub(super) preps: Vec<Prep<B>>,
    pub(super) prep_roots: Vec<RootArgs>,
    pub(super) prep_ps_roots: Vec<Option<RootArgs>>,
    pub(super) prep_uses: Vec<u32>,
    pub(super) slots: Vec<PrepSlot<B>>,
    pub(super) heap_ranges: Vec<HeapRange>,
    pub(super) root_cbv_reads: Vec<(u64, u64)>,
    pub(super) cut: Vec<bool>,
    pub(super) cmd_barriers: Vec<BarrierBefore>,
    pub(super) groups: Vec<Group>,
    pub(super) copy_passes: Vec<(usize, usize)>,
    pub(super) compute_spans: Vec<(usize, usize)>,
}

impl<B: GraphicsBackend> Default for PrepArena<B> {
    fn default() -> Self {
        Self {
            prep_bufs: Vec::new(),
            prep_vertex: Vec::new(),
            prep_blit: Vec::new(),
            preps: Vec::new(),
            prep_roots: Vec::new(),
            prep_ps_roots: Vec::new(),
            prep_uses: Vec::new(),
            slots: Vec::new(),
            heap_ranges: Vec::new(),
            root_cbv_reads: Vec::new(),
            cut: Vec::new(),
            cmd_barriers: Vec::new(),
            groups: Vec::new(),
            copy_passes: Vec::new(),
            compute_spans: Vec::new(),
        }
    }
}

impl<B: GraphicsBackend> PrepArena<B> {
    /// Truncates transient prep slabs back to their entry watermarks after a failed `prep()`.
    pub(super) fn rollback_prep(
        &mut self,
        bufs_start: usize,
        vertex_start: usize,
        blit_start: usize,
        range_start: usize,
        cbv_start: usize,
    ) {
        self.prep_bufs.truncate(bufs_start);
        self.prep_vertex.truncate(vertex_start);
        self.prep_blit.truncate(blit_start);
        self.heap_ranges.truncate(range_start);
        self.root_cbv_reads.truncate(cbv_start);
    }

    /// Resets every slab in O(1) while retaining high-water-mark heap capacity.
    pub(super) fn clear(&mut self, pass: &mut PassSlabs) {
        for r in self.prep_roots.drain(..) {
            pass.recycle_root(r);
        }
        for r in self.prep_ps_roots.drain(..).flatten() {
            pass.recycle_root(r);
        }
        self.prep_bufs.clear();
        self.prep_vertex.clear();
        self.prep_blit.clear();
        self.preps.clear();
        self.prep_uses.clear();
        self.slots.clear();
        self.heap_ranges.clear();
        self.root_cbv_reads.clear();
        self.cut.clear();
        self.cmd_barriers.clear();
        self.groups.clear();
        self.copy_passes.clear();
        self.compute_spans.clear();
    }
}

/// Max persistent worker slabs for parallel prep (`BAREMETAL_PARALLEL_PREP`).
/// Runtime active parts scale with `available_parallelism` (8 on ≥10-core Apple Silicon).
pub(super) const PARALLEL_PREP_WORKERS: usize = 8;

/// Flat buffers for one parallel-prep worker part. Cleared with `.clear()` retaining capacity.
#[derive(Default)]
pub(super) struct ParallelPrepWorkerSlab {
    pub(super) root_bytes: Vec<u8>,
    pub(super) ranges: Vec<HeapRange>,
    pub(super) cbv_reads: Vec<(u64, u64)>,
    pub(super) buf_keys: Vec<u64>,
}

impl ParallelPrepWorkerSlab {
    pub(super) fn clear(&mut self) {
        self.root_bytes.clear();
        self.ranges.clear();
        self.cbv_reads.clear();
        self.buf_keys.clear();
    }
}

/// Pure `Copy` POD describing one command's prep spans inside [`ParallelPrepScratch`].
/// `worker == u8::MAX` means fallback to serial [`super::host::NativeHost::prep_into`].
#[derive(Clone, Copy, Debug)]
pub(super) struct ParallelPrepPod {
    pub(super) worker: u8,
    pub(super) root_span: (u32, u32),
    pub(super) ps_root_span: (u32, u32),
    pub(super) ranges_span: (u32, u32),
    pub(super) cbv_span: (u32, u32),
    pub(super) keys_span: (u32, u32),
    pub(super) resolved_span: (u32, u32),
    pub(super) heap_all_stages: u8,
    pub(super) heap_all_writes: bool,
    pub(super) heap_ranges_complete: bool,
    pub(super) needs_heap: bool,
    pub(super) untracked_resources: bool,
    pub(super) untracked_writes: bool,
}

impl ParallelPrepPod {
    pub(super) fn serial() -> Self {
        Self {
            worker: u8::MAX,
            root_span: (0, 0),
            ps_root_span: (0, 0),
            ranges_span: (0, 0),
            cbv_span: (0, 0),
            keys_span: (0, 0),
            resolved_span: (0, 0),
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges_complete: true,
            needs_heap: false,
            untracked_resources: false,
            untracked_writes: false,
        }
    }

    #[inline]
    pub(super) fn is_parallel(self) -> bool {
        self.worker != u8::MAX
    }
}

/// Reusable flat-slab scratch for `BAREMETAL_PARALLEL_PREP` (stored on [`SubmitArena`]).
pub(super) struct ParallelPrepScratch<B: GraphicsBackend> {
    pub(super) candidates: Vec<*const ()>,
    pub(super) pods: Vec<ParallelPrepPod>,
    pub(super) workers: [ParallelPrepWorkerSlab; PARALLEL_PREP_WORKERS],
    pub(super) resolved_bufs: Vec<(Rc<B::Buffer>, u64)>,
    pub(super) fill_deps: super::table_clean::Dependencies,
}

impl<B: GraphicsBackend> Default for ParallelPrepScratch<B> {
    fn default() -> Self {
        Self {
            candidates: Vec::new(),
            pods: Vec::new(),
            workers: std::array::from_fn(|_| ParallelPrepWorkerSlab::default()),
            resolved_bufs: Vec::new(),
            fill_deps: super::table_clean::Dependencies {
                memory: 0,
                resources: 0,
                spans: 0,
            },
        }
    }
}

impl<B: GraphicsBackend> ParallelPrepScratch<B> {
    /// Clears lengths while retaining capacities. Drops resolved `Rc`s promptly.
    pub(super) fn clear(&mut self) {
        self.candidates.clear();
        self.pods.clear();
        for w in &mut self.workers {
            w.clear();
        }
        self.resolved_bufs.clear();
    }
}

/// Per-`NativeHost` flat submission bump arena.
pub(super) struct SubmitArena<B: GraphicsBackend> {
    pub(super) prep: PrepArena<B>,
    pub(super) pass: PassSlabs,
    pub(super) parallel_prep: ParallelPrepScratch<B>,
    pub(super) cmd_discards: Vec<(u8, bool)>,
    pub(super) discarded: Vec<Rc<B::Texture>>,
    /// Cumulative slab capacity growth + pool miss count (for steady-state zero-alloc tests).
    slab_allocs: u64,
}

impl<B: GraphicsBackend> Default for SubmitArena<B> {
    fn default() -> Self {
        Self {
            prep: PrepArena::default(),
            pass: PassSlabs::default(),
            parallel_prep: ParallelPrepScratch::default(),
            cmd_discards: Vec::new(),
            discarded: Vec::new(),
            slab_allocs: 0,
        }
    }
}

impl<B: GraphicsBackend> SubmitArena<B> {
    pub(super) fn clear(&mut self) {
        self.prep.clear(&mut self.pass);
        self.parallel_prep.clear();
        self.cmd_discards.clear();
        self.discarded.clear();
    }

    pub(super) fn slab_allocs(&self) -> u64 {
        self.slab_allocs
    }

    pub(super) fn snapshot_caps(&self) -> ArenaCaps {
        let pool_cap = |p: &[ReusableVec]| p.iter().map(ReusableVec::capacity).sum();
        ArenaCaps {
            prep_bufs: self.prep.prep_bufs.capacity(),
            prep_vertex: self.prep.prep_vertex.capacity(),
            prep_blit: self.prep.prep_blit.capacity(),
            preps: self.prep.preps.capacity(),
            prep_roots: self.prep.prep_roots.capacity(),
            prep_ps_roots: self.prep.prep_ps_roots.capacity(),
            prep_uses: self.prep.prep_uses.capacity(),
            slots: self.prep.slots.capacity(),
            heap_ranges: self.prep.heap_ranges.capacity(),
            cut: self.prep.cut.capacity(),
            cmd_barriers: self.prep.cmd_barriers.capacity(),
            groups: self.prep.groups.capacity(),
            copy_passes: self.prep.copy_passes.capacity(),
            compute_spans: self.prep.compute_spans.capacity(),
            cmds: self.pass.cmds.capacity(),
            dropped: self.pass.dropped.capacity(),
            buffers: self.pass.buffers.capacity(),
            dispatches: self.pass.dispatches.capacity(),
            passes: self.pass.passes.capacity(),
            gpu_waits: self.pass.gpu_waits.capacity(),
            root_pool_cap: self.pass.root_pool.iter().map(|r| r.0.capacity()).sum(),
            root_views_pool_cap: self.pass.root_views_pool.iter().map(Vec::capacity).sum(),
            buf_ref_pool_cap: pool_cap(&self.pass.buf_ref_pool),
            vertex_ref_pool_cap: pool_cap(&self.pass.vertex_ref_pool),
            draw_vec_pool_cap: pool_cap(&self.pass.draw_vec_pool),
            color_vec_pool_cap: pool_cap(&self.pass.color_vec_pool),
            blit_vec_pool_cap: pool_cap(&self.pass.blit_vec_pool),
        }
    }

    pub(super) fn record_growth(&mut self, before: &ArenaCaps) {
        let grew = |now: usize, prev: usize| u64::from(now > prev);
        let pool_cap = |p: &[ReusableVec]| p.iter().map(ReusableVec::capacity).sum();
        let root_pool_cap: usize = self.pass.root_pool.iter().map(|r| r.0.capacity()).sum();
        let root_views_pool_cap: usize = self.pass.root_views_pool.iter().map(Vec::capacity).sum();
        self.slab_allocs += grew(self.prep.prep_bufs.capacity(), before.prep_bufs)
            + grew(self.prep.prep_vertex.capacity(), before.prep_vertex)
            + grew(self.prep.prep_blit.capacity(), before.prep_blit)
            + grew(self.prep.preps.capacity(), before.preps)
            + grew(self.prep.prep_roots.capacity(), before.prep_roots)
            + grew(self.prep.prep_ps_roots.capacity(), before.prep_ps_roots)
            + grew(self.prep.prep_uses.capacity(), before.prep_uses)
            + grew(self.prep.slots.capacity(), before.slots)
            + grew(self.prep.heap_ranges.capacity(), before.heap_ranges)
            + grew(self.prep.cut.capacity(), before.cut)
            + grew(self.prep.cmd_barriers.capacity(), before.cmd_barriers)
            + grew(self.prep.groups.capacity(), before.groups)
            + grew(self.prep.copy_passes.capacity(), before.copy_passes)
            + grew(self.prep.compute_spans.capacity(), before.compute_spans)
            + grew(self.pass.cmds.capacity(), before.cmds)
            + grew(self.pass.dropped.capacity(), before.dropped)
            + grew(self.pass.buffers.capacity(), before.buffers)
            + grew(self.pass.dispatches.capacity(), before.dispatches)
            + grew(self.pass.passes.capacity(), before.passes)
            + grew(self.pass.gpu_waits.capacity(), before.gpu_waits)
            + grew(root_pool_cap, before.root_pool_cap)
            + grew(root_views_pool_cap, before.root_views_pool_cap)
            + grew(pool_cap(&self.pass.buf_ref_pool), before.buf_ref_pool_cap)
            + grew(pool_cap(&self.pass.vertex_ref_pool), before.vertex_ref_pool_cap)
            + grew(pool_cap(&self.pass.draw_vec_pool), before.draw_vec_pool_cap)
            + grew(pool_cap(&self.pass.color_vec_pool), before.color_vec_pool_cap)
            + grew(pool_cap(&self.pass.blit_vec_pool), before.blit_vec_pool_cap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;

    #[test]
    fn reusable_vec_preserves_allocation_across_lifetimes_and_drops_elements() {
        let mut slot = ReusableVec::default();
        let first_ptr: usize;
        let first_cap: usize;
        {
            let backing = [10u32, 20, 30, 40];
            let mut v: Vec<&u32> = slot.take_as();
            assert_eq!(v.capacity(), 0);
            for item in &backing {
                v.push(item);
            }
            first_ptr = v.as_ptr() as usize;
            first_cap = v.capacity();
            assert!(first_cap >= 4);
            slot.put_from(v);
        }
        assert_eq!(slot.capacity(), first_cap);
        {
            let other = [99u32, 100];
            let mut v: Vec<&u32> = slot.take_as();
            assert_eq!(v.len(), 0);
            assert_eq!(v.capacity(), first_cap);
            assert_eq!(v.as_ptr() as usize, first_ptr, "must reuse exact heap buffer");
            v.push(&other[0]);
            v.push(&other[1]);
            assert_eq!(*v[0], 99);
            assert_eq!(*v[1], 100);
            slot.put_from(v);
        }
        // Layout-mismatched checkout returns a fresh empty Vec without corrupting memory.
        let mismatched: Vec<[u64; 3]> = slot.take_as();
        assert_eq!(mismatched.capacity(), 0);
    }

    #[test]
    fn cmd_discards_and_discarded_retain_capacity_across_clear() {
        let mut arena = SubmitArena::<Recording>::default();
        arena.cmd_discards.extend([(1, true), (2, false), (3, true)]);
        arena.discarded.push(Rc::new(1usize));
        arena.discarded.push(Rc::new(2usize));
        let disc_cap = arena.cmd_discards.capacity();
        let discarded_cap = arena.discarded.capacity();
        assert!(disc_cap >= 3 && discarded_cap >= 2);
        arena.clear();
        assert!(arena.cmd_discards.is_empty());
        assert!(arena.discarded.is_empty());
        assert_eq!(arena.cmd_discards.capacity(), disc_cap);
        assert_eq!(arena.discarded.capacity(), discarded_cap);
    }

    #[test]
    fn submit_arena_steady_state_repeated_cycles_perform_zero_new_slab_allocations() {
        let mut arena = SubmitArena::<Recording>::default();
        let run_cycle = |arena: &mut SubmitArena<Recording>| {
            let before = arena.snapshot_caps();
            let mut cmds: Vec<&u32> = arena.pass.cmds.take_as();
            let items = [1u32, 2, 3, 4];
            for item in &items {
                cmds.push(item);
                let mut r = arena.pass.take_root();
                r.0.extend_from_slice(&item.to_le_bytes());
                arena.prep.prep_roots.push(r);
                arena.prep.cut.push(false);
                arena.prep.cmd_barriers.push(BarrierBefore::None);
                arena.prep.heap_ranges.push(HeapRange {
                    start: 0,
                    end: 1,
                    writes: false,
                    fragment: false,
                    pool_pairs: false,
                });
                let mut views = arena.pass.take_root_views();
                views.push((*item as usize, false));
                arena.pass.recycle_root_views(views);
            }
            let mut blits = arena.pass.take_blits::<Recording>();
            blits.reserve(2);
            arena.pass.recycle_blits::<Recording>(blits);
            arena.pass.cmds.put_from(cmds);
            arena.clear();
            arena.record_growth(&before);
        };

        // Cold cycle warms slabs and pools.
        run_cycle(&mut arena);
        let after_warm = arena.slab_allocs();
        assert!(after_warm > 0, "warm-up cycle must allocate initial slabs");

        // Steady-state repeated cycles must perform zero new slab allocations or pool misses.
        for _ in 0..16 {
            run_cycle(&mut arena);
        }
        assert_eq!(
            arena.slab_allocs(),
            after_warm,
            "steady-state arena reuse must incur zero new slab allocations"
        );
    }
}
