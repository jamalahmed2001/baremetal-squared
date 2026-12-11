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

pub(crate) mod ambient;
pub(crate) mod metalfx_check;
pub mod metalfx_upscale;
/// Live BVH → Metal AS cache (`BAREMETAL_BVH_METAL_AS`, #745 E3.1). See [`Metal::rebuild_bvh_snapshot`].
pub use crate::bvh_metal::{BvhMetalCache, Fallback as BvhMetalFallback};
mod buffer_batch;
mod completion;
pub(crate) mod encode_worker;
mod owned_packet;
mod pass_heaps;
mod ready_packet;
mod sealed_heap;
#[cfg(test)]
mod descriptor_twin;
use pass_heaps::{EncoderHeap, EncoderHeaps};
pub use owned_packet::OwnedPassPacket;
pub use pass_heaps::SealedHeaps;
pub use sealed_heap::SealedHeap;
mod clear_fold;
pub(crate) mod command_buffer_cuts;
pub(crate) mod desc_translate;
mod compute_barriers;
#[cfg(test)]
mod gate_barrier_tests;
mod root_replay;
mod store_elide;
use self::root_replay::RootReplay;
pub use compute_barriers::track_compute_hazards;
pub(crate) mod compute_dependencies;
mod compute_hazards;
pub(crate) mod guest;
pub(crate) mod merge_draws;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::cell::{Cell, RefCell};
use baremetal_core::fast_hash::{FxHashMap as FastMap, FxHashSet as FastSet};
#[cfg(test)]
use std::collections::{HashMap, HashSet};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock};

pub(crate) type Res = Retained<ProtocolObject<dyn MTLResource>>;
pub(crate) type TextureObject = Retained<ProtocolObject<dyn MTLTexture>>;
type HeapRef = (Res, Option<TextureObject>);
type TextureViewKey = (usize, usize, usize, usize, usize, usize, [u8; 4]);

// Count + virtual-byte caps: each MTLTextureBuffer still adds width*elem_bytes to
// currentAllocatedSize (aliases parent). Random eviction under 8192 let cold ring views pin ~80 GB.
const BUFFER_VIEWS: usize = 2048;
const BUFFER_VIEW_BYTES: usize = 128 << 20;
const TEXTURE_VIEWS: usize = 64;
const RETIRED_OBJECTS: usize = 512;
type RawRes = NonNull<ProtocolObject<dyn MTLResource>>;
type TexbufKey = (usize, usize, usize, bool);

/// LRU + byte-budget cache for [`Buffer::views`]. Evictions go through `keep_texbuf_until_done`.
#[derive(Default)]
pub(crate) struct TexbufViewCache {
    map: FastMap<TexbufKey, CachedTexbuf>,
    clock: u64,
    bytes: usize,
}

struct CachedTexbuf {
    tex: TextureObject,
    touch: u64,
    bytes: usize,
}

impl TexbufViewCache {
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn clear(&mut self) {
        self.map.clear();
        self.bytes = 0;
    }

    fn contains_exact(&self, key: &TexbufKey) -> bool {
        self.map.contains_key(key)
    }

    fn peek(&self, key: &TexbufKey) -> Option<TextureObject> {
        self.map.get(key).map(|e| e.tex.clone())
    }

    fn touch(&mut self, key: &TexbufKey) -> Option<TextureObject> {
        let entry = self.map.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        entry.touch = self.clock;
        Some(entry.tex.clone())
    }

    fn insert(&mut self, key: TexbufKey, tex: TextureObject, bytes: usize) -> Vec<TextureObject> {
        let mut evicted = Vec::new();
        if let Some(old) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.bytes);
            evicted.push(old.tex);
        }
        while !self.map.is_empty()
            && (self.map.len() >= BUFFER_VIEWS || self.bytes.saturating_add(bytes) > BUFFER_VIEW_BYTES)
        {
            let victim = self
                .map
                .iter()
                .min_by_key(|(_, v)| v.touch)
                .map(|(k, _)| *k);
            let Some(k) = victim else { break };
            if let Some(old) = self.map.remove(&k) {
                self.bytes = self.bytes.saturating_sub(old.bytes);
                evicted.push(old.tex);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.bytes = self.bytes.saturating_add(bytes);
        self.map.insert(
            key,
            CachedTexbuf {
                tex,
                touch: self.clock,
                bytes,
            },
        );
        evicted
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
    prev_wave: RefCell<Vec<MtlFence>>,
    curr_wave: RefCell<Vec<MtlFence>>,
    /// Wave-mode: `prev_wave` fences were published only by render encoders.
    prev_wave_render_only: Cell<bool>,
    /// Wave-mode current wave / single-fence last signal is render-only (empty starts true).
    curr_wave_render_only: Cell<bool>,
}

impl<'a> Order<'a> {
    fn new(dev: &'a ProtocolObject<dyn MTLDevice>, fence_on_barrier: bool) -> Self {
        Self {
            dev,
            single: (!fence_on_barrier).then(|| dev.newFence().map(|f| (f, Cell::new(false)))).flatten(),
            prev_wave: RefCell::new(Vec::new()),
            curr_wave: RefCell::new(Vec::new()),
            prev_wave_render_only: Cell::new(false),
            curr_wave_render_only: Cell::new(true),
        }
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
            return true;
        }
        if let Some(f) = self.dev.newFence() {
            e.updateFence(&f);
            self.curr_wave.borrow_mut().push(f);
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
            return;
        }
        if let Some(f) = self.dev.newFence() {
            e.updateFence(&f);
            self.curr_wave.borrow_mut().push(f);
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
            self.curr_wave_render_only.set(true); // single fence: next wait sees last signal type
            return;
        }
        // Wave mode: leave render_only as-is (cleared only by compute/blit in this wave).
        if let Some(f) = self.dev.newFence() {
            e.updateFence_afterStages(&f, MTLRenderStages::Fragment);
            self.curr_wave.borrow_mut().push(f);
        }
    }
}

fn rr_frag_wait_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_RR_FRAG_WAIT").as_deref() == Ok("1"))
}

fn rr_frag_wait_stages(enabled: bool, signal_render_only: bool, allow_frag: bool) -> MTLRenderStages {
    if enabled && signal_render_only && allow_frag {
        MTLRenderStages::Fragment
    } else {
        MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh
    }
}

fn draw_blocks_rr_frag_wait(d: &Draw<'_, Metal>) -> bool {
    if d.indirect.is_some() || d.count.is_some() || !d.resources.is_empty() {
        return true;
    }
    let access = &d.heap_access;
    if access.all_stages & STAGE_FIRST != 0 {
        return true;
    }
    access.ranges.iter().any(|r| !r.fragment && r.start < r.end)
}

fn render_allows_rr_frag_wait(rp: &RenderPass<'_, Metal>) -> bool {
    rp.draws.iter().all(|d| !draw_blocks_rr_frag_wait(d))
}

type Ordering<'a> = Option<&'a Order<'a>>;

/// A clear or copy reaches attachments outside the dispatch's shader bindings.
fn isolates_clear_blit_wave(pass: &Pass<'_, Metal>) -> bool {
    match pass {
        Pass::Blit(_) | Pass::ClearColorRects { .. } => true,
        Pass::Render(rp) => {
            rp.draws.is_empty()
                && (rp.color.iter().any(|target| target.clear.is_some())
                    || rp.depth.as_ref().is_some_and(|target| {
                        target.clear.is_some() || target.clear_stencil.is_some()
                    }))
        }
        Pass::Compute(_) | Pass::Ambient(_) | Pass::Upscale(_) => false,
    }
}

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

/// Compact bitset tracking descriptor indices naming read-only textures (replaces `FastSet<usize>`
/// to eliminate 40k+/frame hash operations on `Heap::note_entry`).
#[derive(Default)]
pub(super) struct ReadOnlySet {
    words: Vec<u64>,
    count: usize,
}

impl ReadOnlySet {
    fn with_capacity(slots: usize) -> Self {
        Self {
            words: vec![0; slots.div_ceil(64)],
            count: 0,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(super) fn contains(&self, index: &usize) -> bool {
        let i = *index;
        let w = i >> 6;
        self.count != 0 && w < self.words.len() && (self.words[w] & (1u64 << (i & 63))) != 0
    }

    #[inline]
    pub(super) fn insert(&mut self, index: usize) -> bool {
        let w = index >> 6;
        if w >= self.words.len() {
            self.words.resize(w + 1, 0);
        }
        let bit = 1u64 << (index & 63);
        let word = &mut self.words[w];
        if (*word & bit) != 0 {
            return false;
        }
        *word |= bit;
        self.count += 1;
        true
    }

    #[inline]
    pub(super) fn remove(&mut self, index: &usize) -> bool {
        if self.count == 0 {
            return false;
        }
        let i = *index;
        let w = i >> 6;
        if w >= self.words.len() {
            return false;
        }
        let bit = 1u64 << (i & 63);
        let word = &mut self.words[w];
        if (*word & bit) == 0 {
            return false;
        }
        *word &= !bit;
        self.count -= 1;
        true
    }
}

pub struct Heap {
    buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// Cached `buf.contents()` pointer (fixed for the heap's life; avoids 40k+/f ObjC sends).
    contents: *mut [u64; 3],
    /// Cached `buf.gpuAddress()` (fixed for the heap's life; avoids 15k+/f ObjC sends).
    gpu_address: u64,
    pub(crate) kind: HeapKind,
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
    read_only: RefCell<ReadOnlySet>,
    /// Without sets, cached contiguous read-only and writable allocation lists for unbounded
    /// passes, rebuilt when `slices_dirty`.
    alloc_slices: RefCell<(Vec<RawRes>, Vec<RawRes>)>,
    slices_dirty: Cell<bool>,
    /// Residency set holding the heap buffer and everything its entries name.
    set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// Serializes `Heap::commit_set` against background encode worker `useResidencySet`.
    pub(super) set_lock: std::sync::Arc<std::sync::Mutex<()>>,
    /// Committed allocations, excluding the heap buffer (which stays until Drop).
    in_set: RefCell<FastSet<usize>>,
    dirty: Cell<bool>,
    /// A live heap that entered the legacy encoder cannot become a sealed generation.
    published: Cell<bool>,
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
    dense: Option<RefCell<crate::dense::Dense<Res, TextureObject>>>,
    /// Per-heap commits, including creation, for residency lifetime regression tests.
    set_commits: Cell<u64>,
    /// Weak reference to [`Metal::kept_until_done`] so dropping a heap while command buffers
    /// referencing its residency set are in flight defers teardown until `work_done`.
    kept: std::rc::Weak<RefCell<std::collections::VecDeque<KeptEntry>>>,
}

pub(crate) struct KeptEntry {
    mark: u64,
    /// When set, also wait for [`encode_retire_idle`] so a packet sitting in the encode-worker
    /// channel before `ENQUEUED_SEQ` advances cannot race past texbuf-view retirement.
    require_encode_idle: bool,
    resources: Vec<Res>,
    views: Vec<TextureObject>,
    heaps: Vec<RetiredHeap>,
}

pub(crate) type KeptQueue = Rc<RefCell<std::collections::VecDeque<KeptEntry>>>;

pub(crate) struct RetiredHeap {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    requested: bool,
    _buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    _dense: Option<crate::dense::Dense<Res, TextureObject>>,
    _refs: FastMap<usize, Rc<HeapRef>>,
    _alloc_counts: FastMap<usize, (usize, Res)>,
    _retired: FastMap<usize, Res>,
    _retired_views: Vec<TextureObject>,
    _in_set: FastSet<usize>,
}

impl Drop for RetiredHeap {
    fn drop(&mut self) {
        retire_residency_set(&self.set, self.requested);
    }
}

/// Metal residency sets do not retain allocations. Detach them while their owners are still live.
fn retire_residency_set(set: &ProtocolObject<dyn MTLResidencySet>, requested: bool) {
    let Some(_changes) = RESIDENCY.changes() else { return };
    if requested {
        crate::metal::residency_timed("end", Some(set), || set.endResidency());
    }
    set.removeAllAllocations();
    let _commit = Timer::counted(Metric::SetCommit, Metric::SetCommits);
    crate::metal::residency_timed("heap_commit", Some(set), || set.commit());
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

impl Descriptor {
    pub fn words(&self) -> [u64; 3] {
        self.words
    }

    pub fn with_words(&self, words: [u64; 3]) -> Self {
        let kind = if self.keep.as_ref().is_some_and(|r| r.1.is_some()) {
            Metric::MirrorTyped
        } else if words[1] != 0 {
            Metric::MirrorImage
        } else if words[2] == 0 {
            Metric::MirrorNull
        } else {
            Metric::MirrorBuffer
        };
        Self { words, keep: self.keep.clone(), kind, can_write: self.can_write }
    }
}

impl Heap {
    #[inline]
    pub(crate) fn buf(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        self.buf.as_ref().expect("live heap")
    }

    #[inline]
    pub(super) fn contents_ptr(&self) -> *mut [u64; 3] {
        self.contents
    }

    pub fn capture_descriptor(&self, index: usize) -> Descriptor {
        let words = self.argument_words(index);
        let keep = match &self.dense {
            Some(dense) => dense.borrow().get(index).map(|(_, r, view)| Rc::new((r.clone(), view.cloned()))),
            None => self.refs.borrow().get(&index).cloned(),
        };
        let kind = if self.kind == HeapKind::Sampler { Metric::MirrorSampler }
            else if keep.as_ref().is_some_and(|r| r.1.is_some()) { Metric::MirrorTyped }
            else if words[1] != 0 { Metric::MirrorImage }
            else if words[2] == 0 { Metric::MirrorNull }
            else { Metric::MirrorBuffer };
        Descriptor { words, keep, kind, can_write: !self.read_only.borrow().contains(&index) }
    }

    /// Reconcile desired membership with the last commit: one add or one remove per allocation
    /// per commit. Deferred entry-level adds/removes preceded an IOGPUGroupMemory kernel panic.
    fn commit_set(&self, metal: &Metal) {
        if let Some(set) = &self.set {
            // Drain pending worker packets before mutating a live heap's residency set so no
            // uncommitted worker CB sees an allocation removed before its `useResidencySet`.
            let _ordered = encode_worker::ordered();
            let Some(_changes) = RESIDENCY.changes() else { return };
            let _set_guard = self.set_lock.lock().unwrap_or_else(|e| e.into_inner());
            let counts = self.alloc_counts.borrow();
            let mut in_set = self.in_set.borrow_mut();
            let mut retired = self.retired.borrow_mut();
            let mut dense = self.dense.as_ref().map(|d| d.borrow_mut());
            let (mut adds, mut removes) = (0, 0);
            if self.set_commits.get() == 0 {
                set.addAllocation(ProtocolObject::from_ref(&**self.buf()));
                adds += 1;
            }
            let add = |allocation: &Res| set.addAllocation(ProtocolObject::from_ref(&**allocation));
            let remove = |allocation: &Res| set.removeAllocation(ProtocolObject::from_ref(&**allocation));
            let (more_adds, more_removes) = match &mut dense {
                Some(dense) => dense.reconcile(add, remove),
                None => crate::residency::reconcile(&counts, &mut in_set, &retired, add, remove),
            };
            adds += more_adds;
            removes += more_removes;
            metal.count(|c| {
                c.set_adds += adds;
                c.set_removes += removes;
            });
            frame_time::count(Metric::SetAdds, adds);
            frame_time::count(Metric::SetRemoves, removes);
            if adds != 0 || removes != 0 {
                self.publish_set(set);
            }
            // With no difference there is nothing pending in Metal, so retirement is safe too.
            // Only here, after the set is published, do the removed allocations go.
            // They are kept until the work submitted before has finished: a command buffer in
            // flight may still read them through entries or table copies written before
            // (docs/hang-notes.md).
            let (mut gone, mut views) = match &mut dense {
                Some(dense) => dense.finish_commit(),
                None => (Vec::new(), Vec::new()),
            };
            views.append(&mut self.retired_views.borrow_mut());
            gone.extend(retired.drain().map(|(_, r)| r));
            metal.keep_until_done(gone, views);
            self.dirty.set(false);
            self.views_dirty.set(false);
        }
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
            Some(dense) => dense.borrow().counts().for_each(|(id, _, r)| f(id, r)),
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

    /// The allocation entry `index` names, if any.
    pub(crate) fn entry_resource(&self, index: usize) -> Option<RawRes> {
        match &self.dense {
            Some(dense) => dense.borrow().get(index).map(|(_, r, _)| NonNull::from(ProtocolObject::from_ref(&**r))),
            None => self.refs.borrow().get(&index).map(|r| NonNull::from(ProtocolObject::from_ref(&*r.0))),
        }
    }

    /// After entry `index` was written: whether it now names something shaders cannot write, and
    /// whether the allocations the heap names changed, for [`Self::with_slices`].
    fn note_entry(&self, index: usize, read_only: bool, allocations_changed: bool) {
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
            let read_only = self.read_only.borrow();
            let mut writable = FastSet::default();
            self.each_entry(|index, id| {
                if !read_only.contains(&index) {
                    writable.insert(id);
                }
            });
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
                    require_encode_idle: false,
                    resources: Vec::new(),
                    views: Vec::new(),
                    heaps: vec![retired],
                }),
            }
        }
    }
}

pub struct Texture {
    pub(crate) tex: Retained<ProtocolObject<dyn MTLTexture>>,
    /// Sampled textures may use the staged upload ring (#745).
    pub(crate) staged_upload: bool,
    /// What the pixels are as Metal reads them: sizes the CPU transfers' bounds check.
    pub(crate) format: Format,
    /// Number of addressed layers when this texture is used as a render attachment.
    target_layers: usize,
    /// Present reuses the display-value view instead of allocating an sRGB view each frame.
    present_view: std::cell::OnceCell<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// Fitted format/type/mip/slice views. A view retains the Metal parent; that parent does
    /// not retain the view. Heap entries retain views independently when this cache is cleared.
    views: RefCell<FastMap<TextureViewKey, TextureObject>>,
    /// `BAREMETAL_METAL_RT_LAZY_USAGE`: made without ShaderWrite / PixelFormatView; promote on need.
    lazy_usage: Cell<bool>,
    /// When set, recycle this MTLTexture into [`DEPTH_TWIN_POOL`] on drop (writable depth-twin plane).
    twin_pool: Option<TwinPoolKey>,
}

/// Pool key for writable depth-twin plane textures (`R16Unorm` / `R32Float` / `R8Uint`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct TwinPoolKey {
    format: Format,
    width: usize,
    height: usize,
    mips: usize,
    usage: MTLTextureUsage,
}

/// Retained twin-plane MTLTexture held in the process-wide pool.
struct PooledTwinTex(TextureObject);
// SAFETY: pooled textures are only created/destroyed under DEPTH_TWIN_POOL; Metal textures are
// safe to retain across threads when not encoded concurrently with their recycle path.
unsafe impl Send for PooledTwinTex {}
unsafe impl Sync for PooledTwinTex {}

/// Recycle freed writable depth-twin planes instead of reallocating every frame.
static DEPTH_TWIN_POOL: Mutex<Vec<(TwinPoolKey, PooledTwinTex)>> = Mutex::new(Vec::new());
const MAX_DEPTH_TWIN_POOL: usize = 64;

fn twin_plane_formats(format: Format) -> bool {
    matches!(format, Format::R16Unorm | Format::R32Float | Format::R8Uint)
}

/// `MTLTextureUsageShaderAtomic` for native integer UAV formats (Metal may still strip it on Shared).
fn shader_atomic_usage(format: Format) -> MTLTextureUsage {
    if matches!(
        format,
        Format::R32Uint | Format::R32Sint | Format::Rg32Uint | Format::Rg32Sint
    ) {
        MTLTextureUsage::ShaderAtomic
    } else {
        MTLTextureUsage::empty()
    }
}

fn twin_pool_key(d: &TextureDesc, usage: MTLTextureUsage) -> Option<TwinPoolKey> {
    if !(d.unordered_access && d.render_target && twin_plane_formats(d.format) && d.dim == TexDim::D2) {
        return None;
    }
    Some(TwinPoolKey {
        format: d.format,
        width: d.width,
        height: d.height,
        mips: d.mips,
        usage,
    })
}

fn take_pooled_twin(key: TwinPoolKey) -> Option<TextureObject> {
    let Ok(mut pool) = DEPTH_TWIN_POOL.lock() else {
        return None;
    };
    let pos = pool.iter().position(|(k, _)| *k == key)?;
    Some(pool.swap_remove(pos).1.0)
}

fn push_pooled_twin(key: TwinPoolKey, tex: TextureObject) {
    let Ok(mut pool) = DEPTH_TWIN_POOL.lock() else {
        return;
    };
    if pool.len() < MAX_DEPTH_TWIN_POOL {
        pool.push((key, PooledTwinTex(tex)));
    }
}

impl Drop for Texture {
    fn drop(&mut self) {
        let Some(key) = self.twin_pool.take() else {
            return;
        };
        self.views.borrow_mut().clear();
        let _ = self.present_view.take();
        // Clone keeps the MTLTexture alive in the pool after this Retained drops.
        push_pooled_twin(key, self.tex.clone());
    }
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

/// GPU gather of `Layout::runs` from tiled bytes into `tex` (BAREMETAL_GPU_DETILE). Sync one-shot
/// blit; false leaves the caller on CPU detile + replaceRegion.
fn gpu_detile_blit(
    dev: &ProtocolObject<dyn MTLDevice>,
    t: &Texture,
    mip: usize,
    slice: usize,
    tiled: *const u8,
    tiled_len: usize,
    runs: &[(usize, usize, usize)],
    row_pitch: usize,
    slice_pitch: usize,
    linear_len: usize,
) -> bool {
    objc2::rc::autoreleasepool(|_| {
        gpu_detile_blit_inner(dev, t, mip, slice, tiled, tiled_len, runs, row_pitch, slice_pitch, linear_len)
    })
}

fn gpu_detile_blit_inner(
    dev: &ProtocolObject<dyn MTLDevice>,
    t: &Texture,
    mip: usize,
    slice: usize,
    tiled: *const u8,
    tiled_len: usize,
    runs: &[(usize, usize, usize)],
    row_pitch: usize,
    slice_pitch: usize,
    linear_len: usize,
) -> bool {
    if tiled.is_null() || tiled_len == 0 || linear_len == 0 || runs.is_empty() || runs.len() > 16_384 {
        return false;
    }
    let (w, h, d) = (
        (t.tex.width() >> mip).max(1),
        (t.tex.height() >> mip).max(1),
        (t.tex.depth() >> mip).max(1),
    );
    if !transfer_fits_raw(
        "upload_texture_runs",
        &t.tex,
        t.format,
        mip,
        [w, h, d],
        row_pitch,
        slice_pitch,
        linear_len,
    ) {
        return false;
    }
    let Some(q) = dev.newCommandQueue() else {
        return false;
    };
    let Some(cb) = q.commandBuffer() else {
        return false;
    };
    let Some(e) = cb.blitCommandEncoder() else {
        return false;
    };
    let Some(ptr) = NonNull::new(tiled as *mut std::ffi::c_void) else {
        return false;
    };
    // SAFETY: caller keeps `tiled` live until waitUntilCompleted below.
    let Some(src) = (unsafe {
        dev.newBufferWithBytesNoCopy_length_options_deallocator(
            ptr,
            tiled_len,
            MTLResourceOptions::StorageModeShared,
            None,
        )
    }) else {
        return false;
    };
    let Some(linear) = dev
        .newBufferWithLength_options(linear_len.max(16), MTLResourceOptions::StorageModeShared)
    else {
        return false;
    };
    for &(t_off, l_off, n) in runs {
        if n == 0 || t_off.saturating_add(n) > tiled_len || l_off.saturating_add(n) > linear_len {
            e.endEncoding();
            return false;
        }
        // SAFETY: run offsets lie inside the wrapped tiled range and the linear buffer.
        unsafe {
            e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &src,
                t_off,
                &linear,
                l_off,
                n,
            );
        }
    }
    let bytes_per_image = if d > 1 { slice_pitch } else { 0 };
    unsafe {
        e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
            &linear,
            0,
            row_pitch,
            bytes_per_image,
            size([w, h, d]),
            &t.tex,
            slice,
            mip,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLBlitOption::None,
        );
    }
    e.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    true
}

/// Direction of a CPU staging copy to/from a private Metal texture (`BAREMETAL_PRIVATE_TARGETS`).
enum Stage<'a> {
    Upload(&'a [u8]),
    Read(&'a mut [u8]),
}

fn stage_texture_raw(
    tex: &ProtocolObject<dyn MTLTexture>,
    queue_opt: Option<&ProtocolObject<dyn MTLCommandQueue>>,
    (mip, slice): (usize, usize),
    origin: [usize; 2],
    [w, h]: [usize; 2],
    row_pitch: usize,
    stage: Stage<'_>,
) {
    objc2::rc::autoreleasepool(|_| {
        stage_texture_raw_inner(tex, queue_opt, (mip, slice), origin, [w, h], row_pitch, stage)
    })
}

fn stage_texture_raw_inner(
    tex: &ProtocolObject<dyn MTLTexture>,
    queue_opt: Option<&ProtocolObject<dyn MTLCommandQueue>>,
    (mip, slice): (usize, usize),
    origin: [usize; 2],
    [w, h]: [usize; 2],
    row_pitch: usize,
    stage: Stage<'_>,
) {
    let _stage = Timer::counted(Metric::PrivateStage, Metric::PrivateStages);
    let bytes = row_pitch * h;
    let dev = tex.device();
    let owned_queue = if queue_opt.is_none() { dev.newCommandQueue() } else { None };
    let Some(queue) = queue_opt.or(owned_queue.as_deref()) else {
        tracing::warn!("private texture copy skipped: no command queue");
        return;
    };
    let buf = match &stage {
        Stage::Upload(data) => {
            let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast()) else { return };
            // SAFETY: `data` holds at least `bytes` bytes (`transfer_fits_raw`); Metal copies them.
            unsafe { dev.newBufferWithBytes_length_options(ptr, bytes.min(data.len()), MTLResourceOptions::StorageModeShared) }
        }
        Stage::Read(_) => dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared),
    };
    let (Some(buf), Some(cb)) = (buf, queue.commandBuffer()) else {
        tracing::warn!(bytes, "private texture copy skipped: no staging buffer or command buffer");
        return;
    };
    let Some(blit) = cb.blitCommandEncoder() else {
        tracing::warn!("private texture copy skipped: no blit encoder");
        return;
    };
    let at = MTLOrigin { x: origin[0], y: origin[1], z: 0 };
    let region = MTLSize { width: w, height: h, depth: 1 };
    // SAFETY: `buf` holds `h` rows of `row_pitch` bytes validated by `transfer_fits_raw`.
    unsafe {
        match stage {
            Stage::Upload(_) => blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &buf, 0, row_pitch, bytes, region, tex, slice, mip, at,
            ),
            Stage::Read(_) => blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                tex, slice, mip, at, region, &buf, 0, row_pitch, bytes,
            ),
        }
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        tracing::warn!(status = ?cb.status(), "private texture copy failed");
        return;
    }
    if let Stage::Read(out) = stage {
        let n = bytes.min(out.len());
        // SAFETY: completed shared buffer of `bytes` bytes.
        let src = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), n) };
        out[..n].copy_from_slice(src);
    }
}

impl Metal {
    pub(crate) fn private_target(&self, d: &TextureDesc) -> bool {
        self.private_targets != 0
            && d.render_target
            && d.width >= self.private_targets
            && matches!(d.dim, TexDim::D2 | TexDim::D2Array)
            && !d.format.is_depth()
            && !is_depth(pixel_format(d.format))
            && d.format.block().0 == 1
    }

    fn stage_queue_ref(&self) -> Option<&ProtocolObject<dyn MTLCommandQueue>> {
        self.stage_queue.get_or_init(|| self.dev.newCommandQueue()).as_deref()
    }

    /// Promote a lazy colour RT to include `need` (ShaderWrite and/or PixelFormatView), blitting
    /// every level/slice so texels are preserved. No-op when the live texture already has `need`.
    pub(crate) fn ensure_texture_usage(&self, t: &Texture, need: MTLTextureUsage) -> Result<(), String> {
        if t.tex.usage().contains(need) {
            if need.intersects(MTLTextureUsage::ShaderWrite | MTLTextureUsage::PixelFormatView) {
                t.lazy_usage.set(false);
            }
            return Ok(());
        }
        if !t.lazy_usage.get() {
            return Err(format!(
                "texture usage {:?} missing and texture is not a lazy RT candidate",
                need
            ));
        }
        self.promote_lazy_texture(t, need)
    }

    fn promote_lazy_texture(&self, t: &Texture, need: MTLTextureUsage) -> Result<(), String> {
        let old = t.tex.clone();
        if old.sampleCount() != 1 || old.buffer().is_some() {
            return Err("lazy RT promotion refuses multisample or buffer-backed textures".into());
        }
        let td = MTLTextureDescriptor::new();
        td.setTextureType(old.textureType());
        td.setPixelFormat(old.pixelFormat());
        // SAFETY: sizes copied from a live texture Metal already accepted.
        unsafe {
            td.setWidth(old.width());
            td.setHeight(old.height());
            td.setDepth(old.depth());
            td.setArrayLength(old.arrayLength());
            td.setMipmapLevelCount(old.mipmapLevelCount());
        }
        td.setStorageMode(old.storageMode());
        let usage = old.usage()
            | need
            | MTLTextureUsage::ShaderRead
            | MTLTextureUsage::RenderTarget
            | MTLTextureUsage::ShaderWrite
            | MTLTextureUsage::PixelFormatView;
        td.setUsage(usage);
        self.apply_texture_hazard(&td);
        let new = self
            .dev
            .newTextureWithDescriptor(&td)
            .ok_or("lazy RT promotion: newTextureWithDescriptor failed")?;
        let q = self.dev.newCommandQueue().ok_or("lazy RT promotion: no command queue")?;
        let cb = q.commandBuffer().ok_or("lazy RT promotion: no command buffer")?;
        let blit = cb.blitCommandEncoder().ok_or("lazy RT promotion: no blit encoder")?;
        let levels = old.mipmapLevelCount();
        let slices = mtl_texture_slices(&old);
        // SAFETY: same shape; every level/slice exists on both textures.
        unsafe {
            for level in 0..levels {
                let w = (old.width() >> level).max(1);
                let h = (old.height() >> level).max(1);
                let d = if old.textureType() == MTLTextureType::Type3D {
                    (old.depth() >> level).max(1)
                } else {
                    1
                };
                for slice in 0..slices {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &old,
                        slice,
                        level,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: w, height: h, depth: d },
                        &new,
                        slice,
                        level,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                    );
                }
            }
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return Err(format!(
                "lazy RT promotion blit failed: status {:?}",
                cb.status()
            ));
        }
        // SAFETY: Metal encoding is single-threaded per Texture; `old` holds the prior object.
        unsafe {
            let slot = &t.tex as *const Retained<ProtocolObject<dyn MTLTexture>>
                as *mut Retained<ProtocolObject<dyn MTLTexture>>;
            drop(std::ptr::replace(slot, new));
        }
        t.lazy_usage.set(false);
        t.views.borrow_mut().clear();
        Ok(())
    }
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
    if tex.storageMode() == MTLStorageMode::Private {
        stage_texture_raw(tex, None, (mip, slice), [0, 0], [w, h], row_pitch, Stage::Upload(data));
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
    if tex.storageMode() == MTLStorageMode::Private {
        stage_texture_raw(tex, None, (mip, slice), [0, rows.start], [width, rows.len()], row_pitch, Stage::Upload(data));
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
pub(crate) fn transfer_need(format: Format, [w, h, d]: [usize; 3], row_pitch: usize, slice_pitch: usize, len: usize) -> Result<usize, (usize, usize)> {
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
        (self.tex.width(), self.tex.height())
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
    /// `BAREMETAL_MERGE_DRAWS`: optional merged-draw variant of a mesh pipeline (`OnceCell` so
    /// cached `Rc<RenderPipeline>` handles attach once and never re-translate; `Arc` so cloning
    /// into `OwnedPassPacket` is one refcount bump instead of recursive Box clones).
    merged: std::cell::OnceCell<Option<std::sync::Arc<merge_draws::MergedVariant>>>,
}

impl Clone for RenderPipeline {
    fn clone(&self) -> Self {
        Self {
            pso: self.pso.clone(),
            depth: self.depth.clone(),
            cull: self.cull,
            raster: self.raster,
            stencil: self.stencil,
            targetless: self.targetless,
            mesh: self.mesh.clone(),
            object_static: self.object_static.clone(),
            vs_static: self.vs_static.clone(),
            ps_static: self.ps_static.clone(),
            uses_hw_rt: self.uses_hw_rt,
            tlas_root_offset: self.tlas_root_offset,
            // Capture any attached merged-draw variant via cheap Arc::clone.
            merged: {
                let cell = std::cell::OnceCell::new();
                if let Some(merged) = self.merged.get() {
                    let _ = cell.set(merged.clone());
                }
                cell
            },
        }
    }
}

/// One shader stage's static samplers, as Apple's converter reads them: not built into the
/// shader, but one table of `IRDescriptorTableEntry` (sampler, 0, LOD bias), `s0` first, whose
/// address the stage's top-level argument buffer holds at `offset`, right after the root
/// parameters. Nothing wrote that address before: the shader read a sampler through whatever
/// bytes followed the parameters, which sampled zeros on M1 and M2 (Apple7, Apple8) GPUs and
/// left the window black at the title's present pass (Native-Baremetal-macOS #26).
#[derive(Clone)]
pub(crate) struct StaticSamplers {
    table: Retained<ProtocolObject<dyn MTLBuffer>>,
    gpu_address: [u8; 8],
    offset: usize,
    /// The table holds only their resource IDs.
    _samplers: Vec<Retained<ProtocolObject<dyn MTLSamplerState>>>,
}

fn patch_static_sampler_args<'a>(
    offset: usize,
    gpu_address: [u8; 8],
    root: &'a [u8],
    scratch: &'a mut Vec<u8>,
) -> &'a [u8] {
    scratch.clear();
    scratch.extend_from_slice(root);
    if scratch.len() < offset + 8 {
        scratch.resize(offset + 8, 0);
    }
    scratch[offset..offset + 8].copy_from_slice(&gpu_address);
    scratch.as_slice()
}

impl StaticSamplers {
    /// `root` with the table's address at its offset, reusing `scratch` when patched.
    fn args_into<'a>(t: Option<&Self>, root: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
        let Some(t) = t else {
            return root;
        };
        patch_static_sampler_args(t.offset, t.gpu_address, root, scratch)
    }

    fn table(t: Option<&Self>) -> Option<&ProtocolObject<dyn MTLResource>> {
        t.map(|t| ProtocolObject::from_ref(&*t.table))
    }
}

/// Reusable per-encoder scratch: root-argument bytes, residency dedup, and batched `useResources`.
#[derive(Default)]
pub(crate) struct EncoderScratch {
    used: UsedResources,
    res_batch: Vec<RawRes>,
    root_scratch: Vec<u8>,
}

impl EncoderScratch {
    fn clear(&mut self) {
        self.used.clear();
        self.res_batch.clear();
        self.root_scratch.clear();
    }
}

/// Opt-in `useResource` residency dedup (`BAREMETAL_METAL_USED_RES_DEDUP=1`). Default off so
/// encoder residency matches the proven-pristine path; `EncoderScratch` still reuses
/// `root_scratch` / `res_batch`.
fn used_resources_dedup() -> bool {
    baremetal_core::env_on!("BAREMETAL_METAL_USED_RES_DEDUP")
}

/// Resources already named with `useResource` on one encoder, keyed by pointer with OR-upgraded
/// `(usage, stages)` masks so a subset call is skipped and a superset upgrades.
#[derive(Default)]
struct UsedResources {
    seen: baremetal_core::fast_hash::HashMap<usize, (usize, usize)>,
}

impl UsedResources {
    fn clear(&mut self) {
        self.seen.clear();
    }

    /// Returns `Some((usage, stages))` when `ptr` has not yet been marked with at least those
    /// `usage` and `stages` bits in this encoder, updating the recorded mask.
    #[inline]
    fn need(&mut self, ptr: usize, usage: usize, stages: usize) -> Option<(usize, usize)> {
        let entry = self.seen.entry(ptr).or_insert((0, 0));
        if (entry.0 & usage) == usage && (entry.1 & stages) == stages {
            return None;
        }
        entry.0 |= usage;
        entry.1 |= stages;
        Some(*entry)
    }

    /// Whether to emit `useResource` for `ptr`. Always true unless
    /// `BAREMETAL_METAL_USED_RES_DEDUP=1` enables skipping via [`Self::need`].
    #[inline]
    fn request(&mut self, ptr: usize, usage: usize, stages: usize) -> bool {
        !used_resources_dedup() || self.need(ptr, usage, stages).is_some()
    }

    /// Record residency already issued (heap pre-seed) when dedup is on; no-op when off.
    #[inline]
    fn mark(&mut self, ptr: usize, usage: usize, stages: usize) {
        if used_resources_dedup() {
            let _ = self.need(ptr, usage, stages);
        }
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
    if from.block().0 == 1 { from.block() == to.block() } else { twin(from) == twin(to) }
}

fn tex_type(d: TexDim) -> MTLTextureType {
    match d {
        TexDim::D2 => MTLTextureType::Type2D,
        TexDim::D2Array => MTLTextureType::Type2DArray,
        TexDim::D3 => MTLTextureType::Type3D,
    }
}

pub(crate) fn mtl_texture_slices(t: &ProtocolObject<dyn MTLTexture>) -> usize {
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
    /// Tests: the next command-buffer allocation on this thread fails.
    pub(super) static REFUSE_COMMAND_BUFFER: Cell<bool> = const { Cell::new(false) };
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
    sd.setMaxAnisotropy(d.max_anisotropy.max(1));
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
    sd.setMaxAnisotropy(if aniso {
        anisotropy.clamp(1, 16) as usize
    } else {
        1
    });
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

fn size(a: [usize; 3]) -> MTLSize {
    MTLSize {
        width: a[0],
        height: a[1],
        depth: a[2],
    }
}

/// The texture a typed view at `offset` of a buffer of `buf_len` bytes shares with the views
/// near it (`BAREMETAL_TEXBUF_WINDOW`, default on): `(start, skip, width)`, where `start` is the
/// view's window of 256 elements (a multiple of `align`), `skip` its first element in the
/// texture (at most 255, what the entry's metadata holds) and `width` a power of two of at least
/// a window that holds the whole view. `None` when no such texture fits (the view starts inside
/// an element, or the buffer ends first): the exact texture then. Ring-allocated views start
/// somewhere new every frame, so an exact texture each is ~2,300 new Metal objects a frame
/// (read-only *and* writable/`UAV` — both use the same window; usage stays in the cache key).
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
    let width = need.next_power_of_two().max(window / elem_bytes).min(buf_len.saturating_sub(start) / elem_bytes).min(1 << 26);
    (skip <= 255 && width >= need).then_some((start, skip, width))
}

/// Typed buffer views that start inside their texture buffer's alignment, by format, byte past
/// the aligned start and whether the entry took them (an element offset) or fell back to a raw
/// entry (offset not a multiple of the element, or more than 255 elements in). Logged at the
/// 1st, 2nd, 4th, ... and then every 4096th view of each, with the running count.
fn note_unaligned_typed_view(format: Format, offset: usize, align: usize, size: u32, fits: bool) -> u64 {
    type Seen = std::collections::HashMap<(Format, usize, bool), u64>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let past = offset % align;
    let count = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let n = seen.get_or_insert_with(Default::default).entry((format, past, fits)).or_insert(0);
        *n += 1;
        *n
    };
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
        self.heap_entry(heap, index, entry.words, entry.keep.as_ref(), entry.kind, entry.can_write);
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
        let mut any_changed = false;
        let mut any_retired = false;
        for &index in indices {
            if dense.get(index).is_none() {
                continue;
            }
            let change = dense.set(index, None, || unreachable!("nothing is named"), None);
            any_changed |= change.added || change.retired;
            any_retired |= change.retired;
        }
        if !any_changed && dense.retired_views() == 0 {
            drop(dense);
            let mut ro = heap.read_only.borrow_mut();
            if !ro.is_empty() {
                let mut changed = false;
                for index in indices {
                    changed |= ro.remove(index);
                }
                if changed {
                    heap.slices_dirty.set(true);
                }
            }
            return;
        }
        heap.typed_views.set(dense.typed());
        let retired_views = dense.retired_views();
        let full = dense.retired() + retired_views > RETIRED_OBJECTS;
        drop(dense);
        let mut ro_changed = false;
        {
            let mut ro = heap.read_only.borrow_mut();
            if !ro.is_empty() {
                for index in indices {
                    ro_changed |= ro.remove(index);
                }
            }
        }
        if ro_changed || any_changed {
            heap.slices_dirty.set(true);
        }
        if heap.set.is_some() {
            if any_changed {
                heap.dirty.set(true);
            }
            if retired_views > 0 {
                heap.views_dirty.set(true);
            }
            if (any_retired || retired_views > 0) && full {
                if heap.dirty.get() {
                    heap.commit_set(self);
                } else {
                    heap.flush_retired_views(self);
                }
            }
        }
    }

    fn heap_entry(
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
        // SAFETY: index is inside the shared heap. The title must not change an entry while
        // the GPU reads it (D3D12 has the same rule).
        let p = unsafe { heap.contents.add(index) };
        let allocation = |r: &Rc<HeapRef>| (&*r.0 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
        let new_id = keep.map(allocation);
        if let Some(dense) = &heap.dense {
            let mut dense = dense.borrow_mut();
            let (old_id, old_view) = match dense.get(index) {
                Some((id, _, view)) => (Some(id), view),
                None => (None, None),
            };
            let same_view = match (old_view, keep.and_then(|r| r.1.as_ref())) {
                (None, None) => true,
                (Some(a), Some(b)) => std::ptr::eq(&**a, &**b),
                _ => false,
            };
            // SAFETY: all three words belong to the checked slot.
            if old_id == new_id && same_view && unsafe { p.read_volatile() } == words {
                if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
                return;
            }
            // SAFETY: same live slot, with descriptor-write exclusion as above.
            unsafe { p.write_volatile(words); }
            self.count(|c| c.entry_writes += 1);
            if heap.trace_mirrors { frame_time::count(kind, 1); }
            if old_id == new_id && same_view {
                drop(dense);
                heap.note_entry(index, keep.is_some() && !can_write, false);
                return;
            }
            // The slab takes its own reference only for an allocation the heap does not hold;
            // a changed offset, size or view of the same allocation changes no count.
            let change = match keep {
                Some(r) => dense.set(index, new_id, || r.0.clone(), r.1.clone()),
                None => dense.set(index, None, || unreachable!("nothing is named"), None),
            };
            heap.typed_views.set(dense.typed());
            let retired_views = dense.retired_views();
            let full = dense.retired() + retired_views > RETIRED_OBJECTS;
            drop(dense);
            heap.note_entry(index, keep.is_some() && !can_write, change.added || change.retired);
            if heap.set.is_some() {
                if change.added || change.retired {
                    heap.dirty.set(true);
                }
                if retired_views > 0 {
                    heap.views_dirty.set(true);
                }
                if (change.retired || retired_views > 0) && full {
                    if heap.dirty.get() {
                        heap.commit_set(self);
                    } else {
                        heap.flush_retired_views(self);
                    }
                }
            }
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
        // SAFETY: all three words belong to the checked slot.
        if same_allocation && same_view && unsafe { p.read_volatile() } == words {
            if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
            return;
        }
        // SAFETY: same live slot, with descriptor-write exclusion as above.
        unsafe { p.write_volatile(words); }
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
            Some(r) => refs.insert(index, r.clone()),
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
                let full = retired_allocs.len() + views.len() > RETIRED_OBJECTS;
                drop(views);
                drop(retired_allocs);
                if full {
                    if heap.dirty.get() {
                        heap.commit_set(self);
                    } else {
                        heap.flush_retired_views(self);
                    }
                }
            }
        }
    }

    /// Descriptor heap; Resource heaps keep VRT1_HEADER_COUNT extra slots at `count` for HW-RT IR AS entries.
    fn create_heap_as(&self, kind: HeapKind, count: usize, dense: bool) -> Result<Heap, String> {
        self.let_go_of_done();
        let slots = if kind == HeapKind::Resource {
            count
                .checked_add(crate::bvh_metal::VRT1_HEADER_COUNT)
                .ok_or("descriptor heap too large")?
        } else {
            count
        };
        let buf = self
            .dev
            .newBufferWithLength_options(slots * ENTRY, self.buffer_options(MTLResourceOptions::StorageModeShared))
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
        let contents = buf.contents().as_ptr().cast::<[u64; 3]>();
        let gpu_address = buf.gpuAddress();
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
            read_only: RefCell::new(ReadOnlySet::with_capacity(count)),
            alloc_slices: RefCell::default(),
            slices_dirty: Cell::new(false),
            requested: set.is_some() && self.request_residency,
            set,
            set_lock: std::sync::Arc::new(std::sync::Mutex::new(())),
            in_set: RefCell::default(),
            dirty: Cell::new(false),
            published: Cell::new(false),
            views_dirty: Cell::new(false),
            retired: RefCell::default(),
            retired_views: RefCell::default(),
            set_commits: Cell::new(0),
            kept: Rc::downgrade(&self.kept_until_done),
        };
        heap.commit_set(self);
        if let Some(set) = &heap.set { self.request(set); }
        Ok(heap)
    }

    /// A command buffer of `queue`, with encoder execution status when tracing failures.
    fn new_command_buffer(&self, queue: &Queue) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        #[cfg(test)]
        if REFUSE_COMMAND_BUFFER.with(|flag| flag.replace(false)) {
            return Err("no command buffer (test)".to_owned());
        }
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
        attached_heaps: &mut Vec<usize>,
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
        attached_heaps: &mut Vec<usize>,
        attach: impl FnOnce(&ProtocolObject<dyn MTLResidencySet>),
    ) {
        let _heap_sets = Timer::new(Metric::HeapSets);
        heap.published.set(true);
        if let Some(set) = &heap.set {
            if heap.dirty.get() {
                heap.commit_set(self);
                self.request(set);
                self.count(|c| {
                    c.heap_entries = c.heap_entries.max(heap.named_entries() as u64);
                    c.heap_allocations = c.heap_allocations.max(heap.named_allocations() as u64);
                    c.heap_set_bytes = c.heap_set_bytes.max(set.allocatedSize());
                });
            } else if heap.views_dirty.get() {
                heap.flush_retired_views(self);
            }
            let key = std::ptr::from_ref(heap) as usize;
            if !attached_heaps.contains(&key) {
                attached_heaps.push(key);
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
        cmds: impl Iterator<Item = (EncoderHeaps<'a>, HeapAccess<'a>, u8)>,
        has_fragment: bool,
        mut use_batch: impl FnMut(&[RawRes], MTLResourceUsage, u8),
    ) {
        struct ResPlan<'a> {
            heap: EncoderHeap<'a>,
            full_stages: u8,
            full_writes: bool,
            ranges: Vec<(usize, usize, bool, u8)>,
        }

        let mut samplers: Vec<(EncoderHeap<'a>, u8)> = Vec::new();
        let mut resources: Vec<ResPlan<'a>> = Vec::new();
        for (EncoderHeaps([resource, sampler]), access, first_bit) in cmds {
            if let Some(sh) = sampler
                && !sh.has_residency_set()
            {
                let st = if has_fragment {
                    first_bit | STAGE_BIT_FRAGMENT
                } else {
                    first_bit
                };
                match samplers
                    .iter_mut()
                    .find(|(h, _)| h.key() == sh.key())
                {
                    Some((_, s)) => *s |= st,
                    None => samplers.push((sh, st)),
                }
            }
            if let Some(rh) = resource
                && !rh.has_residency_set()
            {
                let plan = match resources
                    .iter_mut()
                    .find(|p| p.heap.key() == rh.key())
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
                    let start = r.start.min(rh.count());
                    let end = r.end.min(rh.count());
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
            let buf_ptr = NonNull::from(ProtocolObject::from_ref(&**sh.buffer()));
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
            if let EncoderHeap::Ordered(ordered) = rh
                && let Some((start, end)) = ordered.guest.pairs.get()
            {
                let writes = plan.full_writes || plan.ranges.iter().any(|r| r.2);
                plan.ranges.push((start, end, writes, buf_stages));
            }
            let buf_ptr = NonNull::from(ProtocolObject::from_ref(&**rh.buffer()));
            let (refs_len, allocs_len) = rh.named_resources();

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
                MTLResourceOptions::StorageModeShared,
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
        let gpu_address = table.gpuAddress().to_le_bytes();
        Ok(Some(StaticSamplers {
            table,
            gpu_address,
            offset,
            _samplers: samplers,
        }))
    }

    /// Reserved heap slot ← IR AS header entry; `USER_HW_RT_TLAS` ← that slot index.
    fn patch_hw_rt_ir_header(
        &self,
        resource_heap: Option<EncoderHeap<'_>>,
        root_scratch: &mut Vec<u8>,
        tlas_root_offset: u32,
        header_va: u64,
    ) -> Option<u32> {
        let heap = resource_heap?;
        let slot = heap.count();
        let buf = heap.buffer();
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
            root_scratch.resize(offset + 4, 0);
        }
        let index = slot as u32;
        root_scratch[offset..offset + 4].copy_from_slice(&index.to_le_bytes());
        Some(index)
    }

    /// Reserved heap slots ← nine VRT1 IR AS header entries (0=empty, 1..=8=live); `USER_HW_RT_TLAS` ← base slot.
    fn patch_hw_rt_vrt1_headers(
        &self,
        resource_heap: Option<EncoderHeap<'_>>,
        root_scratch: &mut Vec<u8>,
        tlas_root_offset: u32,
        header_vas: &[u64; crate::bvh_metal::VRT1_HEADER_COUNT],
    ) -> Option<u32> {
        let heap = resource_heap?;
        let base_slot = heap.count();
        let buf = heap.buffer();
        if buf.length() < (base_slot + header_vas.len()) * ENTRY {
            return None;
        }
        // SAFETY: reserved slots past game `count`; CPU-writable shared heap buffer.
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
            root_scratch.resize(offset + 4, 0);
        }
        let index = base_slot as u32;
        root_scratch[offset..offset + 4].copy_from_slice(&index.to_le_bytes());
        Some(index)
    }

    /// GPU-side wait for AS builds committed on `BvhMetalCache::build_queue` (zero CPU stall).
    fn encode_hw_rt_build_wait(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        if let Some((event, val)) = self.hw_rt_sync_event()
            && val > 0
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), val);
        }
    }

    fn use_hw_rt_tlas_compute(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        resource_heap: Option<EncoderHeap<'_>>,
        root_scratch: &mut Vec<u8>,
        tlas_root_offset: u32,
    ) {
        if let Some((tlases, children, headers, header_vas)) = self.hw_rt_vrt1_bind() {
            let _ = self.patch_hw_rt_vrt1_headers(
                resource_heap,
                root_scratch,
                tlas_root_offset,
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

    fn bind_root_compute<'a>(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        root: &'a RootArgs,
        heaps: EncoderHeaps<'_>,
        statics: Option<&StaticSamplers>,
        uses_hw_rt: bool,
        tlas_root_offset: Option<u32>,
        bound_heaps: &mut [Option<usize>; 2],
        used: &mut UsedResources,
        held: &mut Held,
        roots: &mut RootReplay<'a, 1>,
        root_scratch: &mut Vec<u8>,
    ) {
        let resource_heap = heaps.0[0];
        let hw_rt = uses_hw_rt.then_some(tlas_root_offset).flatten();
        // ROOT_REPLAY_CACHE (default off) owns the skip; else keep ENCODE_DEDUP/Held unchanged.
        // HW-RT always rebuilds bytes so the IR AS heap index lands before setBytes.
        if roots.active() && hw_rt.is_none() {
            roots.bind(0, &root.0, statics, root_scratch, |ptr, len| {
                // SAFETY: setBytes copies `root` (at most 4 KiB) before returning.
                unsafe { e.setBytes_length_atIndex(ptr, len, ARGUMENT_BUFFER) };
            });
        } else {
            let mut bytes = StaticSamplers::args_into(statics, &root.0, root_scratch).to_vec();
            if let Some(offset) = hw_rt {
                root_scratch.clear();
                root_scratch.extend_from_slice(&bytes);
                self.use_hw_rt_tlas_compute(e, resource_heap, root_scratch, offset);
                bytes.clear();
                bytes.extend_from_slice(root_scratch);
            }
            if !bytes.is_empty() && (hw_rt.is_some() || held.args_changed(0, &bytes)) {
                // SAFETY: setBytes copies `root` (at most 4 KiB) before returning.
                unsafe {
                    e.setBytes_length_atIndex(
                        NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                        bytes.len(),
                        ARGUMENT_BUFFER,
                    )
                };
            }
        }
        if let Some(t) = StaticSamplers::table(statics) {
            let key = t as *const ProtocolObject<dyn MTLResource> as usize;
            if used.request(key, MTLResourceUsage::Read.0, 0) {
                e.useResource_usage(t, MTLResourceUsage::Read);
            }
        }
        for (i, (h, slot)) in heaps.0.into_iter().zip(HEAP_SLOT).enumerate() {
            if let Some(h) = h {
                let key = Retained::as_ptr(h.buffer()) as usize;
                if bound_heaps[i] != Some(key) {
                    // SAFETY: a live buffer at an in-range slot.
                    unsafe { e.setBuffer_offset_atIndex(Some(h.buffer()), 0, slot) };
                    bound_heaps[i] = Some(key);
                }
            }
        }
    }

    fn bind_root_render<'a>(
        &self,
        e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        d: &'a Draw<'_, Metal>,
        heaps: EncoderHeaps<'_>,
        sent: &mut SentRender,
        used: &mut UsedResources,
        roots: Option<&mut RootReplay<'a, 4>>,
        root_scratch: &mut Vec<u8>,
    ) {
        let (root, pipeline) = (&d.root, d.pipeline);
        let mesh = pipeline.mesh.as_ref();
        let fragment = d.fragment_root.as_ref().unwrap_or(root);
        let object = d.object_root.as_ref().unwrap_or(root);
        let (vs, ps, os) = (pipeline.vs_static.as_ref(), pipeline.ps_static.as_ref(), pipeline.object_static.as_ref());
        match roots {
            Some(roots) if roots.active() => {
                // SAFETY: each setBytes copies the bytes before returning.
                if mesh.is_some() {
                    roots.bind(0, &root.0, vs, root_scratch, |ptr, len| unsafe {
                        e.setMeshBytes_length_atIndex(ptr, len, ARGUMENT_BUFFER)
                    });
                } else {
                    roots.bind(1, &root.0, vs, root_scratch, |ptr, len| unsafe {
                        e.setVertexBytes_length_atIndex(ptr, len, ARGUMENT_BUFFER)
                    });
                }
                if mesh.is_some_and(|m| m.object) {
                    roots.bind(2, &object.0, os, root_scratch, |ptr, len| unsafe {
                        e.setObjectBytes_length_atIndex(ptr, len, ARGUMENT_BUFFER)
                    });
                }
                roots.bind(3, &fragment.0, ps, root_scratch, |ptr, len| unsafe {
                    e.setFragmentBytes_length_atIndex(ptr, len, ARGUMENT_BUFFER)
                });
            }
            _ => {
                // SAFETY: setBytes copies the bytes before returning; scratch is reused after each copy.
                unsafe {
                    let root_bytes = StaticSamplers::args_into(vs, &root.0, root_scratch);
                    if !root_bytes.is_empty()
                        && sent.held.args_changed(if mesh.is_some() { 1 } else { 0 }, root_bytes)
                    {
                        let p = NonNull::new(root_bytes.as_ptr().cast_mut().cast()).unwrap();
                        if mesh.is_some() {
                            e.setMeshBytes_length_atIndex(p, root_bytes.len(), ARGUMENT_BUFFER);
                        } else {
                            e.setVertexBytes_length_atIndex(p, root_bytes.len(), ARGUMENT_BUFFER);
                        }
                    }
                    if mesh.is_some_and(|m| m.object) {
                        let object_bytes = StaticSamplers::args_into(os, &object.0, root_scratch);
                        if !object_bytes.is_empty() && sent.held.args_changed(2, object_bytes) {
                            e.setObjectBytes_length_atIndex(
                                NonNull::new(object_bytes.as_ptr().cast_mut().cast()).unwrap(),
                                object_bytes.len(),
                                ARGUMENT_BUFFER,
                            );
                        }
                    }
                    let fragment_bytes = StaticSamplers::args_into(ps, &fragment.0, root_scratch);
                    if !fragment_bytes.is_empty() && sent.held.args_changed(3, fragment_bytes) {
                        let p = NonNull::new(fragment_bytes.as_ptr().cast_mut().cast()).unwrap();
                        e.setFragmentBytes_length_atIndex(p, fragment_bytes.len(), ARGUMENT_BUFFER);
                    }
                }
            }
        }
        for (t, stage) in [
            (vs, if mesh.is_some() { MTLRenderStages::Mesh } else { MTLRenderStages::Vertex }),
            (os, MTLRenderStages::Object),
            (ps, MTLRenderStages::Fragment),
        ] {
            if let Some(t) = StaticSamplers::table(t) {
                let key = t as *const ProtocolObject<dyn MTLResource> as usize;
                if used.request(key, MTLResourceUsage::Read.0, stage.0) {
                    e.useResource_usage_stages(t, MTLResourceUsage::Read, stage);
                }
            }
        }
        // The stages a heap went to: vertex, mesh, or mesh and object.
        let stages = mesh.map_or(0, |m| 1 + u8::from(m.object));
        for ((h, slot), bound) in heaps.0.into_iter().zip(HEAP_SLOT).zip(&mut sent.bound_heaps) {
            if let Some(h) = h
                && set_if_changed(bound, (Retained::as_ptr(h.buffer()) as usize, stages))
            {
                // SAFETY: a live buffer at an in-range slot.
                unsafe {
                    if let Some(m) = mesh {
                        e.setMeshBuffer_offset_atIndex(Some(h.buffer()), 0, slot);
                        if m.object { e.setObjectBuffer_offset_atIndex(Some(h.buffer()), 0, slot); }
                    } else {
                        e.setVertexBuffer_offset_atIndex(Some(h.buffer()), 0, slot);
                    }
                    e.setFragmentBuffer_offset_atIndex(Some(h.buffer()), 0, slot);
                }
            }
        }
        if pipeline.uses_hw_rt
            && let Some(offset) = pipeline.tlas_root_offset
        {
            let stages = producer_stages(mesh) | MTLRenderStages::Fragment;
            if let Some((tlases, children, headers, header_vas)) = self.hw_rt_vrt1_bind() {
                root_scratch.clear();
                root_scratch.extend_from_slice(&fragment.0);
                if self
                    .patch_hw_rt_vrt1_headers(heaps.0[0], root_scratch, offset, &header_vas)
                    .is_some()
                    && !root_scratch.is_empty()
                {
                    // SAFETY: setBytes copies before returning.
                    unsafe {
                        e.setFragmentBytes_length_atIndex(
                            NonNull::new(root_scratch.as_ptr().cast_mut().cast()).unwrap(),
                            root_scratch.len(),
                            ARGUMENT_BUFFER,
                        );
                    }
                }
                e.useResource_usage_stages(
                    ProtocolObject::from_ref(&*headers),
                    MTLResourceUsage::Read,
                    stages,
                );
                for tlas in &tlases {
                    e.useResource_usage_stages(
                        ProtocolObject::from_ref(&**tlas),
                        MTLResourceUsage::Read,
                        stages,
                    );
                }
                for child in &children {
                    e.useResource_usage_stages(
                        ProtocolObject::from_ref(&**child),
                        MTLResourceUsage::Read,
                        stages,
                    );
                }
            } else if let Some((tlas, children, header, header_va)) = self.hw_rt_tlas_bind() {
                // Patch reserved IR AS entry + re-upload fragment roots with the heap index.
                root_scratch.clear();
                root_scratch.extend_from_slice(&fragment.0);
                if self
                    .patch_hw_rt_ir_header(heaps.0[0], root_scratch, offset, header_va)
                    .is_some()
                    && !root_scratch.is_empty()
                {
                    // SAFETY: setBytes copies before returning.
                    unsafe {
                        e.setFragmentBytes_length_atIndex(
                            NonNull::new(root_scratch.as_ptr().cast_mut().cast()).unwrap(),
                            root_scratch.len(),
                            ARGUMENT_BUFFER,
                        );
                    }
                }
                e.useResource_usage_stages(
                    ProtocolObject::from_ref(&*header),
                    MTLResourceUsage::Read,
                    stages,
                );
                e.useResource_usage_stages(
                    ProtocolObject::from_ref(&*tlas),
                    MTLResourceUsage::Read,
                    stages,
                );
                for child in &children {
                    e.useResource_usage_stages(
                        ProtocolObject::from_ref(&**child),
                        MTLResourceUsage::Read,
                        stages,
                    );
                }
            }
        }
    }
}

fn emit_scoped_ranges(
    rh: EncoderHeap<'_>,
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
    {
        let resources = rh.scoped_resources();
        for &(start, end, writes, st) in &merged {
            for idx in start..end {
                if let Some((raw, read_only)) = resources.entry(idx) {
                    items.push((raw.as_ptr() as usize, raw, writes && !read_only, st));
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

impl ResourceBackend for Metal {
    type Texture = Texture;
    type Sampler = Sampler;
    const TEXTURE_OVER_MEMORY: bool = true;

    fn create_heap(&self, kind: HeapKind, count: usize) -> Result<Heap, String> {
        self.create_heap_as(kind, count, baremetal_core::switch_on!(baremetal_core::switches::DENSE_ENTRIES))
    }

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
            // SAFETY: the slot is in bounds; the title excludes descriptor writes during use.
            let p = unsafe { heap.contents.add(index) };
            if same && unsafe { p.read_volatile() } == words {
                if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
            } else {
                unsafe { p.write_volatile(words); }
                self.count(|c| c.entry_writes += 1);
                if heap.trace_mirrors { frame_time::count(kind, 1); }
            }
            if same {
                // Same allocation and raw view: only the three entry words can change.
                if heap.trace_mirrors { frame_time::count(Metric::BufferFast, 1); }
                return;
            }
            self.bind_dense_buffer(heap, index, allocation, id, dense);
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
                // SAFETY: the slot is in bounds; the title excludes descriptor writes during use.
                let p = unsafe { heap.contents.add(index) };
                if unsafe { p.read_volatile() } == words {
                    if heap.trace_mirrors { frame_time::count(Metric::EntrySame, 1); }
                } else {
                    unsafe { p.write_volatile(words); }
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
                let keep = Rc::new((allocation.retain(), None));
                raw.insert(id, Rc::downgrade(&keep));
                keep
            }
        } else { Rc::new((allocation.retain(), None)) };
        // IRDescriptorTableSetBuffer(entry, gpu, metadata = size & 0xffffffff).
        self.heap_entry(heap, index, words, Some(&keep), kind, true);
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
        let align = self
            .dev
            .minimumTextureBufferAlignmentForPixelFormat(pf)
            .max(elem_bytes);
        let offset = title as usize - buffer.base as usize;
        // A texture buffer must start at a multiple of `align` (16 bytes here). A view that starts
        // inside a 16-byte unit gets one that starts at the multiple below, and the entry's
        // metadata says how many elements past its start the view begins
        // (`IRDescriptorTableSetBufferView`'s `textureViewOffsetInElements`, bits 32-39, at most
        // 255), which the converter adds to every typed index (when told to; see `Msc`). Before,
        // such views fell back to a raw entry, whose texture is the heap's empty one: typed loads
        // read 0 and typed stores went nowhere.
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
        let max_elems = buffer.buf.length().saturating_sub(start) / elem_bytes;
        let width = (elems + skip).min(max_elems).min(1 << 26);
        if width <= skip {
            self.write_buffer(heap, index, buffer, title, size);
            return false;
        }
        // Window RO and UAV typed views the same way. Writable used to skip this and remade a
        // unique MTLTextureBuffer per ring offset (~+75 MB/frame into currentAllocatedSize after
        // the RO-only fix). Usage stays in the key so ShaderRead and ShaderWrite never share.
        let (start, skip, width) = match self.texbuf_window {
            true => texbuf_window(offset, elems, elem_bytes, align, buffer.buf.length()).unwrap_or((start, skip, width)),
            false => (start, skip, width),
        };
        // Keyed by the texture's own start: views that share a unit and a width share a texture.
        let key = (start, width, pf.0 as usize, writable);
        let mut views = buffer.views.borrow_mut();
        let (tex, evicted) = if let Some(tex) = views.touch(&key) {
            frame_time::count(Metric::TexbufCached, 1);
            (tex, Vec::new())
        } else {
            let _texbuf = Timer::new(Metric::Texbuf);
            // Drain ObjC temps from descriptor + view creation; a long remirror thread has no pool.
            let Some(tex) = objc2::rc::autoreleasepool(|_| {
                let td = MTLTextureDescriptor::new();
                td.setTextureType(MTLTextureType::TypeTextureBuffer);
                td.setPixelFormat(pf);
                // SAFETY: `width` is in `1..=(1 << 26)` and fits inside `buffer.buf` from `start`.
                unsafe {
                    td.setWidth(width);
                }
                td.setStorageMode(MTLStorageMode::Shared);
                let mut usage = MTLTextureUsage::ShaderRead;
                if writable {
                    usage |= MTLTextureUsage::ShaderWrite;
                }
                td.setUsage(usage);
                buffer
                    .buf
                    .newTextureWithDescriptor_offset_bytesPerRow(&td, start, width * elem_bytes)
            }) else {
                self.write_buffer(heap, index, buffer, title, size);
                return false;
            };
            frame_time::count(Metric::TexbufMade, 1);
            // LRU + count/byte budget: never clear-all (that remade every hot key while
            // keep_until_done still held old views — RTGI metal_mb → 74.7 GB). Evicted views stay
            // alive until encode-worker packets and in-flight CBs finish.
            let view_bytes = width.saturating_mul(elem_bytes);
            let evicted = views.insert(key, tex.clone(), view_bytes);
            (tex, evicted)
        };
        drop(views);
        if !evicted.is_empty() {
            self.keep_texbuf_until_done(evicted);
        }
        let gpu = self.gpu_address(buffer, title);
        let tex_id = resource_id(tex.gpuResourceID());
        let keep_buf: Res = ProtocolObject::from_ref(&*buffer.buf).retain();
        // IRDescriptorTableSetBufferView: the view's own address, the texture buffer, and
        // metadata = size | the view's element offset in the texture << 32.
        let metadata = u64::from(size) | (skip as u64) << 32;
        let keep = Rc::new((keep_buf, Some(tex)));
        self.heap_entry(
            heap,
            index,
            [gpu, tex_id, metadata],
            Some(&keep),
            Metric::MirrorTyped,
            true,
        );
        true
    }

    fn write_texture(&self, heap: &Heap, index: usize, t: &Texture, min_lod: f32) {
        debug_assert_eq!(heap.kind, HeapKind::Resource);
        let id = resource_id(t.tex.gpuResourceID());
        let can_write = t.tex.usage().contains(MTLTextureUsage::ShaderWrite);
        let keep: Res = ProtocolObject::from_ref(&*t.tex).retain();
        let keep = Rc::new((keep, None));
        // IRDescriptorTableSetTexture(entry, tex, minLODClamp, metadata = 0).
        self.heap_entry(heap, index, [0, id, min_lod.to_bits() as u64], Some(&keep), Metric::MirrorImage, can_write);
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
        if heap.dirty.get() {
            heap.commit_set(self);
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
        let mut latest = baremetal_core::fast_hash::FxHashMap::<usize, u32>::default();
        heap.each_entry(|index, ptr| {
            let used = last_used.get(index).copied().unwrap_or(0);
            let e = latest.entry(ptr).or_insert(0);
            *e = (*e).max(used);
        });
        // A view's (or a texture over a buffer's) memory is its parent's: count the allocation under
        // it, once, with the latest use over every object made of it.
        let mut under = baremetal_core::fast_hash::FxHashMap::<usize, HeapAllocation>::default();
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
        // Same drain as create_heap: twin-pool churn and RT churn must not leave retired views
        // in kept_until_done across hundreds of frames (metal_mb → tens of GB).
        self.let_go_of_done();
        let private = self.private_target(d);
        let lazy = self.rt_lazy_usage
            && d.render_target
            && !d.unordered_access
            && !d.format.is_depth()
            && private;
        let omit_format_view = lazy
            || (self.minimal_tex_usage
                && d.render_target
                && !d.unordered_access
                && private
                && matches!(
                    d.format,
                    Format::R16Float
                        | Format::Rg16Float
                        | Format::Rgba16Float
                        | Format::R32Float
                        | Format::Rg32Float
                        | Format::Rgba32Float
                        | Format::Rg11b10Float
                        | Format::Rgb10a2Unorm
                        | Format::D32Float
                        | Format::D16Unorm
                ));
        let mut usage = MTLTextureUsage::ShaderRead;
        if !omit_format_view {
            usage |= MTLTextureUsage::PixelFormatView;
        }
        if d.unordered_access {
            usage |= MTLTextureUsage::ShaderWrite;
            // ShaderAtomic only on single-sample native integer UAV formats (#54).
            usage |= shader_atomic_usage(d.format);
        }
        if d.render_target {
            usage |= MTLTextureUsage::RenderTarget;
        }
        let twin_key = twin_pool_key(d, usage);
        if let Some(key) = twin_key
            && let Some(tex) = take_pooled_twin(key)
        {
            return Ok(Texture {
                tex,
                staged_upload: false,
                format: d.format,
                target_layers: 1,
                present_view: Default::default(),
                views: Default::default(),
                lazy_usage: Cell::new(false),
                twin_pool: Some(key),
            });
        }
        let td = MTLTextureDescriptor::new();
        // D16 depth-twin UAVs: Type2DArray so write_texture_2d_array is not silently dropped.
        let d16_twin_uav = d.unordered_access
            && matches!(d.format, Format::R16Unorm)
            && d.dim == TexDim::D2
            && d.depth_or_layers <= 1;
        td.setTextureType(if d16_twin_uav {
            MTLTextureType::Type2DArray
        } else {
            tex_type(d.dim)
        });
        td.setPixelFormat(pixel_format(d.format));
        // SAFETY: plain size properties of a fresh descriptor; Metal validates them at creation.
        unsafe {
            td.setWidth(d.width);
            td.setHeight(d.height);
            td.setDepth(if d.dim == TexDim::D3 {
                d.depth_or_layers
            } else {
                1
            });
            td.setArrayLength(if d16_twin_uav {
                1
            } else if d.dim == TexDim::D2Array {
                d.depth_or_layers
            } else {
                1
            });
            td.setMipmapLevelCount(d.mips);
        }
        // Lazy colour RTs stay without ShaderWrite so TBDR can keep lossless framebuffer compression.
        td.setUsage(usage);
        td.setStorageMode(if private {
            MTLStorageMode::Private
        } else {
            MTLStorageMode::Shared
        });
        self.apply_texture_hazard(&td);
        let tex = self
            .dev
            .newTextureWithDescriptor(&td)
            .ok_or("newTextureWithDescriptor failed")?;
        let staged_upload = !d.render_target && !d.unordered_access && !d.format.is_depth();
        Ok(Texture {
            tex,
            staged_upload,
            format: d.format,
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
            lazy_usage: Cell::new(lazy),
            twin_pool: twin_key,
        })
    }

    fn create_texture_view(&self, t: &Texture, v: &ViewDesc) -> Result<Texture, String> {
        let src_ty = t.tex.textureType();
        // A depth texture cannot be viewed as a color format (D3D's R32_FLOAT
        // over a depth buffer): it keeps its own, and shaders read it as the
        // float it holds.
        let source = t.tex.pixelFormat();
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
        if format != source && !t.tex.usage().contains(MTLTextureUsage::PixelFormatView) {
            if t.lazy_usage.get() {
                self.ensure_texture_usage(t, MTLTextureUsage::PixelFormatView)?;
            } else {
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(
                        source = ?t.format,
                        view = ?v.format,
                        "texture view needs PixelFormatView but the texture was created without it (BAREMETAL_MINIMAL_TEX_USAGE)"
                    );
                }
                return Err(format!(
                    "a {:?} view of a {:?} texture needs PixelFormatView",
                    v.format, t.format
                ));
            }
        }
        // Metal asserts (it does not return nil) on a range past the texture, which a
        // title view asks for over a texture we made with fewer levels or layers (one
        // over title memory has one level): the range is cut to what is there.
        let fit = |(start, len): (usize, usize), count: usize| {
            (len > 0 && start < count).then(|| NSRange::new(start, len.min(count - start)))
        };
        let slices = mtl_texture_slices(&t.tex);
        let (Some(levels), Some(mut layers)) =
            (fit(v.mips, t.tex.mipmapLevelCount()), fit(v.slices, slices))
        else {
            return Err(format!(
                "view {:?} {:?} is past the texture",
                v.mips, v.slices
            ));
        };
        let ty = if t.tex.buffer().is_some() {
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
        } else if t.tex.sampleCount() > 1 {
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
                    // D16 depth-twin UAVs stay Type2DArray so write_texture_2d_array is not dropped.
                    if matches!(v.format, Format::R16Unorm)
                        && t.tex.usage().contains(MTLTextureUsage::ShaderWrite)
                    {
                        MTLTextureType::Type2DArray
                    } else {
                        MTLTextureType::Type2D
                    }
                }
                Some(ViewDim::D2Array) => MTLTextureType::Type2DArray,
                Some(ViewDim::Cube) => {
                    if t.tex.width() != t.tex.height() || layers.length < 6 {
                        return Err(format!(
                            "cube view over {}x{} ({} slices)",
                            t.tex.width(),
                            t.tex.height(),
                            layers.length
                        ));
                    }
                    layers.length = 6;
                    MTLTextureType::TypeCube
                }
                Some(ViewDim::CubeArray) => {
                    if t.tex.width() != t.tex.height() || layers.length < 6 {
                        return Err(format!(
                            "cube array view over {}x{} ({} slices)",
                            t.tex.width(),
                            t.tex.height(),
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
        let tex = if let Some(tex) = views.get(&key) {
            frame_time::count(Metric::ViewCached, 1);
            tex.clone()
        } else {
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
            if views.len() >= TEXTURE_VIEWS {
                if let Some(old) = views.keys().next().copied() {
                    views.remove(&old);
                }
            }
            views.insert(key, tex.clone());
            tex
        };
        Ok(Texture {
            tex,
            staged_upload: false,
            format: title_format,
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
            lazy_usage: Cell::new(false),
            twin_pool: None,
        })
    }

    fn is_texture_view_of(&self, view: &Texture, texture: &Texture) -> bool {
        view.tex.parentTexture().is_some_and(|parent| Retained::as_ptr(&parent) == Retained::as_ptr(&texture.tex))
    }

    fn create_layered_target_view(&self, t: &Texture, v: &ViewDesc) -> Result<Texture, String> {
        let mut view = self.create_texture_view(t, v)?;
        if view.tex.textureType() != MTLTextureType::Type2DArray || view.tex.arrayLength() != v.slices.1 {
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
        let mut usage = MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView;
        if d.unordered_access {
            usage |= MTLTextureUsage::ShaderWrite;
        }
        td.setUsage(usage);
        let offset = title as usize - buffer.base as usize;
        let tex = objc2::rc::autoreleasepool(|_| {
            buffer
                .buf
                .newTextureWithDescriptor_offset_bytesPerRow(&td, offset, row_pitch)
        })
        .ok_or("buffer-backed texture refused (offset, pitch or format)")?;
        Ok(Texture {
            tex,
            staged_upload: false,
            format: d.format,
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
            lazy_usage: Cell::new(false),
            twin_pool: None,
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
        let _ordered = self.synchronize_texture_io(t);
        upload_texture_raw(&t.tex, t.format, mip, slice, data, row_pitch, slice_pitch);
    }

    fn upload_texture_runs(
        &self,
        t: &Texture,
        mip: usize,
        slice: usize,
        tiled: *const u8,
        tiled_len: usize,
        runs: &[(usize, usize, usize)],
        row_pitch: usize,
        slice_pitch: usize,
        linear_len: usize,
    ) -> bool {
        gpu_detile_blit(
            &self.dev,
            t,
            mip,
            slice,
            tiled,
            tiled_len,
            runs,
            row_pitch,
            slice_pitch,
            linear_len,
        )
    }

    const UPLOAD_TEXTURE_ROWS: bool = true;

    fn upload_texture_rows(
        &self, t: &Texture, (mip, slice): (usize, usize),
        rows: std::ops::Range<usize>, data: &[u8], row_pitch: usize,
    ) {
        let _ordered = self.synchronize_texture_io(t);
        upload_texture_rows_raw(&t.tex, t.format, (mip, slice), rows, data, row_pitch);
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
        let (w, h, d) = (
            (t.tex.width() >> mip).max(1),
            (t.tex.height() >> mip).max(1),
            (t.tex.depth() >> mip).max(1),
        );
        let _ordered = self.synchronize_texture_io(t);
        if !transfer_fits("read_texture", t, mip, [w, h, d], row_pitch, slice_pitch, out.len()) {
            return;
        }
        if t.tex.storageMode() == MTLStorageMode::Private {
            stage_texture_raw(&t.tex, self.stage_queue_ref(), (mip, slice), [0, 0], [w, h], row_pitch, Stage::Read(out));
            return;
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
fn crash_key<'a>(
    d: &RenderPipelineDesc<'_>,
    target_for: impl FnOnce(&[&[u8]]) -> Option<std::borrow::Cow<'a, str>>,
) -> String {
    if let Some(m) = &d.mesh {
        return mesh_crash_key(d, m, target_for);
    }
    let stages = [d.vs, d.ps.unwrap_or_default()];
    match target_for(&stages).as_deref() {
        Some(t) => crate::disk::key(&[stages[0], stages[1], t.as_bytes()]),
        None => crate::disk::key(&stages),
    }
}

/// [`crash_key`] of one mesh stage: each pass of a split mesh program is compiled, and
/// remembered, by itself.
fn mesh_crash_key<'a>(
    d: &RenderPipelineDesc<'_>,
    m: &MeshPipelineDesc<'_>,
    target_for: impl FnOnce(&[&[u8]]) -> Option<std::borrow::Cow<'a, str>>,
) -> String {
    let stages = [m.mesh, m.amplification.unwrap_or_default(), d.ps.unwrap_or_default()];
    match target_for(&stages).as_deref() {
        Some(t) => crate::disk::key(&[stages[0], stages[1], stages[2], t.as_bytes()]),
        None => crate::disk::key(&stages),
    }
}

/// Identity of a render attachment subresource: root texture plus relative level/slice and view shape.
/// A root target and a view of its first level/slice share a key so `BAREMETAL_MERGE_SAME_TARGETS` can merge them.
fn attachment_key(t: &Texture) -> (usize, u64, u64, u64, u64, u64, u64) {
    let (root, level, slice) = match t.tex.parentTexture() {
        Some(p) => (
            Retained::as_ptr(&p) as usize,
            t.tex.parentRelativeLevel() as u64,
            t.tex.parentRelativeSlice() as u64,
        ),
        None => (Retained::as_ptr(&t.tex) as usize, 0, 0),
    };
    (
        root,
        level,
        slice,
        t.tex.pixelFormat().0 as u64,
        t.tex.textureType().0 as u64,
        t.tex.mipmapLevelCount() as u64,
        t.tex.arrayLength() as u64,
    )
}

type AttachmentKey = (usize, u64, u64, u64, u64, u64, u64);

/// Attachment keys marked by `DiscardResource` for a DontCare load (`BAREMETAL_DISCARD_DONTCARE`).
#[derive(Default)]
pub(crate) struct DiscardedAttachments(FastSet<AttachmentKey>);

fn discard_dontcare_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| std::env::var("BAREMETAL_DISCARD_DONTCARE").as_deref() == Ok("1"));
    #[cfg(test)]
    let enabled = DISCARD_DONTCARE_TEST.with(|mode| mode.get()).unwrap_or(enabled);
    enabled
}

#[cfg(test)]
thread_local! {
    static DISCARD_DONTCARE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Load action for a colour/depth attachment: Clear, else DontCare when discarded, else Load.
pub(crate) fn discard_dontcare_load(clear: bool, discarded: bool) -> MTLLoadAction {
    if clear {
        MTLLoadAction::Clear
    } else if discarded {
        MTLLoadAction::DontCare
    } else {
        MTLLoadAction::Load
    }
}

impl GraphicsBackend for Metal {
    type RenderPipeline = RenderPipeline;

    fn create_render_pipeline(&self, d: &RenderPipelineDesc<'_>) -> Result<RenderPipeline, String> {
        let (pso, mesh) = self.compiler()?.render(d)?;
        self.finish_render(d, pso, mesh)
    }

    /// As `create_compute_pipeline_within`: converted and compiled on a `pipeline-compile`
    /// thread, and picked up by the same call later when `wait` was not enough.
    fn create_render_pipeline_within(
        &self,
        d: &RenderPipelineDesc<'_>,
        wait: std::time::Duration,
    ) -> Result<Option<RenderPipeline>, String> {
        let key = render_key(d);
        let made = crate::metal::within(&self.compiling_render, key, wait, d.mesh.is_some() || crate::metal::render_offlock(), || {
            let (compiler, owned) = (self.compiler()?, OwnedDesc::of(d));
            Ok(move || compiler.render(&owned.desc()))
        })?;
        made.map(|made| made.and_then(|(pso, mesh)| self.finish_render(d, pso, mesh))).transpose()
    }

    fn render_pipeline_targetless(&self, p: &RenderPipeline) -> bool {
        p.targetless
    }

    fn same_attachment(&self, a: &Texture, b: &Texture) -> bool {
        a.target_layers == b.target_layers && attachment_key(a) == attachment_key(b)
    }

    fn note_discarded_attachment(&self, tex: &Texture) {
        if !discard_dontcare_enabled() {
            return;
        }
        self.discarded_attachments.borrow_mut().0.insert(attachment_key(tex));
    }

    fn take_discarded_attachment(&self, tex: &Texture) -> bool {
        if !discard_dontcare_enabled() {
            return false;
        }
        self.discarded_attachments.borrow_mut().0.remove(&attachment_key(tex))
    }

    fn merged_render_pipeline_checked(&self, base: &RenderPipeline) -> bool {
        base.merged_checked()
    }

    fn attach_merged_render_pipeline(
        &self,
        base: &RenderPipeline,
        merged: Option<(RenderPipeline, baremetal_backend::backend::MergedDrawLayout)>,
    ) {
        base.set_merged_result(merged);
    }

    fn name_render_pipeline(&self, p: &RenderPipeline, name: &str) {
        if self.trace_fails || self.gate_stats.is_some() || self.pass_timing.is_some() {
            let key = Retained::as_ptr(&p.pso) as *const u8 as usize;
            self.pipe_names.borrow_mut().insert(key, name.to_string());
        }
    }

    fn submit_passes(&self, queue: &Queue, work: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
        self.submit_ordered(queue, work, ready_packet::ordered_reason(self))
    }

    fn prepares_ready_packets(&self) -> bool {
        ready_packet::preparation_enabled(self)
    }

    fn submit_ready_passes(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        needs_work_mark: bool,
    ) -> Result<(), SubmitFailure> {
        // Drain completed `kept_until_done` entries on the main thread's Metal instance even when
        // 100% of submissions go through the async encode worker (which has its own Metal instance).
        self.let_go_of_done();
        match ready_packet::admit(self, queue, work, needs_work_mark) {
            Ok(result) => result,
            Err(reason) => self.submit_ordered(queue, work, reason),
        }
    }

    fn submit_ordered_passes(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        reason: OrderedSubmit,
    ) -> Result<(), SubmitFailure> {
        use crate::encode_stats::Fallback;
        let reason = match reason {
            OrderedSubmit::MutableRootArgs => Fallback::MutableRootArgs,
        };
        self.submit_ordered(queue, work, reason)
    }
}

impl Metal {
    fn submit_ordered(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        reason: crate::encode_stats::Fallback,
    ) -> Result<(), SubmitFailure> {
        let _ordered = encode_worker::ordered();
        let _sample =
            crate::encode_stats::Sample::new(Some(reason), || crate::encode_stats::commands(work));
        // Ordered fallback: capture any staged uploads so they still prefix the consuming CB.
        let uploads = (!work.passes.is_empty())
            .then(|| self.capture_upload_prefix())
            .flatten();
        self.submit_passes_inner::<false>(queue, work, &[], None, Vec::new(), uploads)
    }

    /// Encode the ordered passes of a ready packet with its sealed descriptor generations.
    pub fn submit_sealed_passes(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        generations: &[&[SealedHeaps]],
    ) -> Result<(), SubmitFailure> {
        let _ordered = encode_worker::ordered();
        pass_heaps::validate_generations(work.passes, generations)?;
        let uploads = (!work.passes.is_empty())
            .then(|| self.capture_upload_prefix())
            .flatten();
        self.submit_passes_inner::<true>(queue, work, generations, None, Vec::new(), uploads)
    }

    fn submit_passes_inner<const SEALED: bool>(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        generations: &[&[SealedHeaps]],
        lease: Option<&std::sync::Arc<owned_packet::GpuLease>>,
        extra_guest: Vec<guest::Pending>,
        uploads: Option<crate::texture_upload::UploadPrefix>,
    ) -> Result<(), SubmitFailure> {
        // First, so it drains last, after every local, on each return.
        let _pool = SubmitPool::push();
        let mut guest = self.guest.pending.take();
        if !extra_guest.is_empty() {
            guest.extend(extra_guest);
        }
        self.let_go_of_done();
        if command_buffer_cuts::signal_after_completed(self, queue, work)? {
            return Ok(());
        }
        let signal_tail = queue.4.begin();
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
        let mut cuts = command_buffer_cuts::Cuts::new(work.passes, per);
        let pieces = if cuts.splits() {
            #[cfg(test)]
            let event = if FAIL_PIECE_EVENT.with(|f| f.replace(false)) { None } else { self.dev.newSharedEvent() };
            #[cfg(not(test))]
            let event = self.dev.newSharedEvent();
            Some(track_event(event.ok_or_else(|| SubmitFailure::uncommitted("newSharedEvent failed"))?))
        } else {
            None
        };
        let mut cb = self.new_command_buffer(queue).map_err(SubmitFailure::uncommitted)?;
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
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
        // before.
        static FENCE_ON_BARRIER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fence_on_barrier = self.hazard_untracked
            || *FENCE_ON_BARRIER.get_or_init(|| {
                std::env::var("BAREMETAL_FENCE_ON_BARRIER").as_deref() == Ok("1")
            });
        if self.hazard_untracked && !queue.1.load(std::sync::atomic::Ordering::Relaxed) {
            queue.1.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let set_on_queue = queue.1.load(std::sync::atomic::Ordering::Relaxed);
        let ordered = set_on_queue;
        let order = ordered.then(|| Order::new(&self.dev, fence_on_barrier));
        // An unordered queue's order event is raised only after held refused fills (below), which
        // its next command buffer must follow (#478); until then the count is 0, no wait.
        if queue.3.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), queue.3.load(std::sync::atomic::Ordering::Relaxed));
        }
        if let Some(uploads) = uploads {
            uploads.encode(&cb, queue, set_on_queue, !work.waits.is_empty());
        }
        let order = order.as_ref();
        let isolate_clear_blit = set_on_queue
            && fence_on_barrier
            && baremetal_core::switch_on!(baremetal_core::switches::FENCE_CLEAR_BLIT_WAVES);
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
        // Stage-2 title-heap descriptor translate: same CB, before draws/dispatches.
        self.encode_desc_translate(&cb).map_err(SubmitFailure::uncommitted)?;
        if ordered { queue.3.store(queue.3.load(std::sync::atomic::Ordering::Relaxed) + 1, std::sync::atomic::Ordering::Relaxed); }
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
        *self.samples.borrow_mut() = match (&self.pass_timing, &pieces) {
            (Some(t), None) => t.samples(&self.dev, work.passes.len()),
            (Some(t), Some(_)) => {
                t.unsampled();
                None
            }
            (None, _) => None,
        };
        let mut first = 0;
        let mut wave_has_render = false;
        // Fold within one command buffer only: with `BAREMETAL_PASSES_PER_BUFFER=N` a clear in
        // piece k and its draw in piece k+1 must stay separate (different CBs / owed fills).
        // Also safe with `fence_on_barrier` as long as folded passes have no intervening barrier.
        let fold_clears = self.fold_render_clears
            && (!fence_on_barrier || order.is_some())
            && order.is_none_or(|o| o.single.is_some() || fence_on_barrier);
        let store_elide = baremetal_core::switch_on!(baremetal_core::switches::METAL_STORE_ELIDE)
            .then(|| store_elide::plan(&work.passes));
        let mut first_unfolded_pass = 0;
        let mut inline_encoded_until = 0;
        let side_on = !self.side_programs.is_empty() && pieces.is_none() && self.samples.borrow().is_none();
        let mut side_wait: Option<u64> = None;
        let mut side_moved = false;
        for (n, pass) in work.passes.iter().enumerate() {
            if n < first_unfolded_pass {
                continue;
            }
            let already_inlined = n < inline_encoded_until;
            let isolated = !already_inlined && isolate_clear_blit && isolates_clear_blit_wave(pass);
            let barrier_before_side = isolated
                || match pass {
                    Pass::Compute(d) => d.first().is_some_and(|x| x.barrier_before.is_set()),
                    Pass::Render(rp) => rp.barrier_before || wave_has_render,
                    Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => {
                        true
                    }
                };
            if !already_inlined
                && barrier_before_side
                && let Some(value) = side_wait.take()
                && let Some(done) = self.side_done(queue)
            {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*done), value);
            }
            if already_inlined {
                // Encoded inside the prior compute+inline-fill run; still allow piece cuts below.
            } else if isolated {
                if let Some(order) = order {
                    order.barrier();
                    wave_has_render = false;
                }
            } else {
                compute_barriers::order_before_pass(order, pass, &mut wave_has_render);
            }
            let next_in_wave = || match work.passes.get(n + 1) {
                Some(Pass::Compute(d)) => !d.first().is_some_and(|x| x.barrier_before.is_set()),
                Some(Pass::Render(rp)) => !rp.barrier_before && !wave_has_render,
                _ => false,
            };
            let sealed = if SEALED { generations[n] } else { &[] };
            let encoded = if already_inlined {
                Ok(())
            } else {
                match pass {
                Pass::Compute(dispatches)
                    if side_on && n > 0 && next_in_wave() && self.side_program(dispatches) =>
                {
                    let _encode = Timer::counted(Metric::EncCompute, Metric::PassesCompute);
                    match self.encode_on_side(queue, &cb, dispatches, set_on_queue) {
                        Some((value, encoded)) => {
                            side_wait = Some(value);
                            side_moved = true;
                            encoded
                        }
                        None => self.encode_compute::<SEALED>(&cb, dispatches, sealed, set_on_queue, order, &mut attached_heaps, Vec::new()),
                    }
                }
                Pass::Compute(dispatches) => {
                    let _encode = Timer::counted(Metric::EncCompute, Metric::PassesCompute);
                    let pass_guest = if n == 0 { std::mem::take(&mut guest) } else { Vec::new() };
                    let run = if self.inline_compute_fills {
                        inline_fill_run_len(work.passes, n, per, side_on, |d| self.side_program(d))
                    } else {
                        0
                    };
                    if run > 1 {
                        let result = self.encode_compute_inline_run::<SEALED>(
                            &cb,
                            &work.passes[n..n + run],
                            if SEALED { &generations[n..n + run] } else { &[] },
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
                        self.encode_compute::<SEALED>(
                            &cb,
                            dispatches,
                            sealed,
                            set_on_queue,
                            order,
                            &mut attached_heaps,
                            pass_guest,
                        )
                    }
                }
                Pass::Upscale(pass) => {
                    self.encode_upscale(&cb, pass, order);
                    Ok(())
                }
                Pass::Ambient(pass) => {
                    if let Err(error) = self.encode_ambient(&cb, pass, order) {
                        self.ambient.borrow_mut().note_refused(pass.stage, &error);
                    }
                    if let Some(order) = order {
                        order.barrier();
                    }
                    Ok(())
                }
                Pass::Render(rp) => {
                    let _encode = Timer::counted(Metric::EncRender, Metric::PassesRender);
                    let elide_at = |i: usize| store_elide.as_ref().and_then(|p| p.get(i));
                    if fold_clears
                        && rp.draws.is_empty()
                        && let Some((offset, draw, loads)) = clear_fold::next_draw(&work.passes[n..])
                        && (per == 0 || n / per == (n + offset) / per)
                        && (!fence_on_barrier
                            || work.passes[n + 1..=n + offset]
                                .iter()
                                .all(|p| !matches!(p, Pass::Render(r) if r.barrier_before)))
                        && self
                            .encode_render::<SEALED>(
                                &cb,
                                draw,
                                if SEALED { generations[n + offset] } else { &[] },
                                set_on_queue,
                                order,
                                &mut attached_heaps,
                                Some(&loads),
                                elide_at(n + offset),
                            )
                            .is_ok()
                    {
                        first_unfolded_pass = n + offset + 1;
                        Ok(())
                    } else {
                        self.encode_render::<SEALED>(&cb, rp, sealed, set_on_queue, order, &mut attached_heaps, None, elide_at(n))
                    }
                }
                Pass::Blit(ops) => {
                    let _encode = Timer::counted(Metric::EncBlit, Metric::PassesBlit);
                    self.encode_blit(&cb, ops, order)
                }
                Pass::ClearColorRects { target, color, rects } => {
                    // Include the scratch render and copies here, without timing them twice.
                    let _encode = Timer::counted(Metric::EncRender, Metric::PassesClear);
                    self.encode_color_clear_rects(&cb, target, *color, rects, set_on_queue, order, &mut attached_heaps)
                }
                }
            };
            if encoded.is_ok() && matches!(pass, Pass::Render(_)) {
                wave_has_render = true;
            }
            if isolated && let Some(order) = order {
                order.barrier();
                wave_has_render = false;
            }
            if matches!(pass, Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_)) {
                wave_has_render = false;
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
                && let Some(piece) = cuts.after(n)
            {
                // This piece's refused fills first, then its piece event (#80, GPU order); fills
                // Metal will not re-encode hold it for the piece's completion (#478).
                let held = !refused_fills.is_empty()
                    && self.encode_blit(&cb, &refused_fills, order).is_err();
                let owed = if held {
                    let owed = std::sync::Arc::new(Owed::of(Vec::new(), &work.passes[first..=n], 0));
                    owed.attach_refund(
                        std::mem::take(&mut refused_fills),
                        vec![(event.clone(), piece)],
                    );
                    owed
                } else {
                    refused_fills.clear();
                    cb.encodeSignalEvent_value(ProtocolObject::from_ref(&**event), piece);
                    std::sync::Arc::new(Owed::of(vec![(event.clone(), piece)], &work.passes[first..=n], 0))
                };
                // The trace names what this piece holds, not the whole submission.
                let tinfo = self.trace_fails.then(|| {
                    let enc = std::mem::take(&mut *self.trace_enc.borrow_mut()).join(" | ");
                    (format!("{label} piece {piece} | {enc}"), std::mem::take(&mut *self.trace_args.borrow_mut()))
                });
                if let Some(lease) = lease {
                    lease.keep(&cb);
                }
                let piece_owed = self.commit_piece(queue, &cb, owed, piece, tinfo, !work.waits.is_empty());
                first = n + 1;
                cb = match self.next_piece(queue, work.waits, &mut attached_heaps, Some((&**event, piece))) {
                    Ok(cb) => {
                        if let Some(o) = order {
                            o.reset_piece();
                        }
                        wave_has_render = false;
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
                            events.push((queue.2.clone(), queue.3.load(std::sync::atomic::Ordering::Relaxed)));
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
        let held =
            !refused_fills.is_empty() && self.encode_blit(&cb, &refused_fills, order).is_err();
        if ordered && !held {
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*queue.2), queue.3.load(std::sync::atomic::Ordering::Relaxed));
        }
        let mut events = Vec::with_capacity(work.signals.len() + 1);
        if ordered {
            events.push((queue.2.clone(), queue.3.load(std::sync::atomic::Ordering::Relaxed)));
        } else if held {
            // An unordered queue: its next command buffer waits for this order event, which the
            // handler raises after the fills (see the top, #478).
            let n = queue.3.load(std::sync::atomic::Ordering::Relaxed) + 1;
            queue.3.store(n, std::sync::atomic::Ordering::Relaxed);
            events.push((queue.2.clone(), n));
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
            let owed = std::sync::Arc::new(Owed::of(Vec::new(), &work.passes[first..], 0));
            owed.attach_refund(std::mem::take(&mut refused_fills), events);
            owed
        } else {
            std::sync::Arc::new(Owed::of(events, &work.passes[first..], work.signals.len()))
        };
        flights().push_back(Flight { serial, explicit_wait: !work.waits.is_empty(), queue: queue_id, since: std::time::Instant::now(), owed: owed.clone() });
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
        let side_go = side_moved
            .then(|| self.sides.borrow().get(&queue_id).map(|s| (s.go.clone(), s.raised.get())))
            .flatten();
        let failed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // Metal's completion GCD thread has no pool; drain ObjC temps per callback.
            objc2::rc::autoreleasepool(|_| {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            // SAFETY: Metal passes the command buffer that completed.
            let done = unsafe { done.as_ref() };
            if done.error().is_none() {
                crate::frame_replay::note_cb_gpu_secs(done.GPUEndTime() - done.GPUStartTime());
            }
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
            if let Some((s, l, enc)) = &tinfo {
                let started = IN_FLIGHT.lock().unwrap().remove(s).map(|(t, _)| t);
                gated_args(*s, true);
                if done.error().is_none()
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
            pause_before_paying();
            let error = done.error();
            completion::reported(&owed, serial, queue_id, error.is_some());
            if let Some(e) = &error {
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < if trace { 200 } else { 20 } {
                    if trace {
                        trace_failure(done, e);
                    } else {
                        eprintln!("metal: command buffer failed: {e:?} ({})", e.localizedDescription());
                    }
                }
                if let Some((go, value)) = &side_go {
                    raise_at_least(go, *value);
                }
            }
            // Fills the GPU could not take, then the events behind them, failed or not (#478).
            // Done is published last: a waiter that sees it (`work_done`) may free or reuse the
            // title memory the writes above went to.
            completion::finish(&owed, serial, queue_id, error.is_some());
            if !held && done.status() == MTLCommandBufferStatus::Completed {
                command_buffer_cuts::Tail::complete(&signal_tail);
            }
            });
        });
        // SAFETY: the block is retained by Metal until it has run.
        unsafe { cb.addCompletedHandler(&*failed as *const _ as *mut _) };
        if let Some(lease) = lease {
            lease.keep(&cb);
        }
        frame_time::count(Metric::GraphicsCbs, 1);
        let commit = Timer::counted(Metric::Commit, Metric::Cbs);
        if let (Some(stamp), Some(started)) = (&committed, commit.started()) {
            let _ = stamp.set(frame_time::GpuSubmission::begin(started));
        }
        self.commit_aux_if_dirty();
        crate::metal::residency_timed("cb_commit", None, || cb.commit());
        drop(commit);
        self.committed.set(self.committed.get() + 1);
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
/// Whether a render pipeline is made for a pass without attachments. A mesh pipeline never is,
/// whether the mesh stage came in the mesh slot or was converted from the vertex slot (then
/// `RenderPipelineDesc::mesh` is `None`, so the resolved stage decides).
fn is_targetless(has_mesh_stage: bool, no_color: bool, no_depth: bool) -> bool {
    !has_mesh_stage && no_color && no_depth
}

fn targetless_samples(dev: &ProtocolObject<dyn MTLDevice>) -> usize {
    if dev.supportsTextureSampleCount(4) { 4 } else { 1 }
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
        cb.commit();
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
pub(super) struct SubmitPool(*mut std::ffi::c_void);

impl SubmitPool {
    pub(super) fn push() -> SubmitPool {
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
        owed: std::sync::Arc<Owed>,
        piece: u64,
        tinfo: Option<(String, Vec<(String, usize, usize)>)>,
        explicit_wait: bool,
    ) -> std::sync::Arc<Owed> {
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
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
        flights().push_back(Flight { serial, explicit_wait, queue: queue_id, since: std::time::Instant::now(), owed: owed.clone() });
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
            objc2::rc::autoreleasepool(|_| {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            // SAFETY: Metal passes the command buffer that completed.
            let done = unsafe { done.as_ref() };
            if done.error().is_none() {
                crate::frame_replay::note_cb_gpu_secs(done.GPUEndTime() - done.GPUStartTime());
            }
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
            pause_before_paying();
            completion::reported(&owed, serial, queue_id, dropped || error.is_some());
            // The fills of passes a piece boundary stopped from encoding: paid once this
            // command buffer's passes have run (completion), failed or not (#80). Done is
            // published last (see the whole-buffer handler).
            completion::finish(&owed, serial, queue_id, dropped || error.is_some());
            });
            })
        };
        // SAFETY: the block is retained by Metal until it has run.
        unsafe { cb.addCompletedHandler(&*failed as *const _ as *mut _) };
        frame_time::count(Metric::GraphicsCbs, 1);
        let commit = Timer::counted(Metric::Commit, Metric::Cbs);
        if let (Some(stamp), Some(started)) = (&committed, commit.started()) {
            let _ = stamp.set(frame_time::GpuSubmission::begin(started));
        }
        self.commit_aux_if_dirty();
        crate::metal::residency_timed("cb_commit", None, || cb.commit());
        drop(commit);
        self.committed.set(self.committed.get() + 1);
        owed
    }

    /// The pipeline of a compiled state `pso`: what the passes set beside it.
    fn finish_render(&self, d: &RenderPipelineDesc<'_>, pso: RenderState, mesh: Option<MeshDispatch>) -> Result<RenderPipeline, String> {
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
            stencil: has_stencil,
            // (A mesh pipeline is not given the pass's sample count: it stays a pipeline with targets.)
            targetless: is_targetless(mesh.is_some(), d.color.is_empty(), d.depth.is_none()),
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
            merged: std::cell::OnceCell::new(),
        })
    }
}

pub(crate) type RenderState = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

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

fn select_render_stages<'a, 't, V>(
    d: &RenderPipelineDesc<'a>,
    target_for: impl Fn(&[&[u8]]) -> Option<std::borrow::Cow<'t, str>>,
    crashed: impl Fn(&[u8]) -> bool,
    vertex_stage: impl FnOnce() -> Result<(i32, V), String>,
) -> Result<RenderStages<'a, V>, String> {
    let refusal = "Metal's compiler crashed on it on an earlier run";
    if d.mesh.is_none() && crashed(crash_key(d, &target_for).as_bytes()) {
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
        .any(|pass| crashed(mesh_crash_key(d, &MeshPipelineDesc { mesh: pass, ..mesh }, &target_for).as_bytes()))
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
    pub(crate) fn render(&self, d: &RenderPipelineDesc<'_>) -> Result<(RenderState, Option<MeshDispatch>), String> {
        let stages = select_render_stages(d, |stages| self.msc.pipeline_target_key(stages), crate::disk::crashed, || self.stage_function(d.vs, d.vs_layout, false))?;
        let (pso, mesh) = match stages {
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
                (pso, Some(dispatch))
            }
            RenderStages::Vertex(vf) => {
                let ff = d.ps.map(|ps| self.stage_function(ps, d.ps_layout, d.needs_dual_source()).map(|f| f.1)).transpose()?;
                (self.vertex_pipeline(d, &vf, ff.as_deref())?, None)
            }
        };
        Ok((pso, mesh))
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
        // The blend description's AlphaToCoverageEnable, carried by the backend's `Raster` (#397).
        pd.setAlphaToCoverageEnabled(d.raster.alpha_to_coverage);
        let crash_key = crash_key(d, |stages| self.msc.pipeline_target_key(stages));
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
    refund: std::sync::Mutex<Refund>,
    /// Set by the completion handler before it pays a refund: an attach past it pays at once.
    completed: std::sync::atomic::AtomicBool,
    /// Set when a completion-thread payment is queued so the lost-work watchdog leaves it alone.
    reported: std::sync::atomic::AtomicBool,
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
            events.push((queue.2.clone(), queue.3.load(std::sync::atomic::Ordering::Relaxed)));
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
            refund: std::sync::Mutex::default(),
            completed: std::sync::atomic::AtomicBool::new(false),
            reported: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// What later passes owe if a piece boundary stopped them from ever being encoded: their
    /// fills, then `events` (the fence signals and order event the submission's last piece would
    /// have raised), paid once the GPU has run this command buffer ([`Self::pay_refund`]). A
    /// completion that already ran pays at once — its passes have run, so that is the order kept.
    #[allow(clippy::type_complexity)]
    pub(crate) fn attach_refund(
        self: &std::sync::Arc<Self>,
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
        // The completion handler already ran (the command buffer was done before this call): its
        // passes have run, so paying at once is the console's order. Else the handler pays.
        if self.completed.load(std::sync::atomic::Ordering::Acquire) {
            if completion::worker().is_some() {
                let owed = self.clone();
                completion::dispatch(move || {
                    owed.pay_refund();
                    notify_completion();
                });
            } else {
                self.pay_refund();
            }
        }
    }

    /// Writes each refunded fill, in order, then raises each refunded event (never lowers it).
    /// Called from the completion handler, so a waiter sees the writes and the signals only after
    /// this command buffer's passes have run — the order the console kept. They are taken out
    /// under the lock, so the handler and a racing attach never both pay them (a second payment
    /// could overwrite a newer value the title wrote in between).
    fn pay_refund(&self) {
        let mut pending = self.refund.lock().unwrap_or_else(|e| e.into_inner());
        let refund = std::mem::take(&mut *pending);
        if refund.fills.is_empty() && refund.events.is_empty() {
            return;
        }
        for (buf, off, len, value) in refund.fills.iter() {
            // SAFETY: the range lies inside the wrapped title memory (the caller resolved it).
            unsafe { std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>().add(*off), *value, *len) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        for (e, v) in &refund.events {
            if e.signaledValue() < *v {
                e.setSignaledValue(*v);
            }
        }
        static WARNED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
            tracing::warn!(
                "metal: paid {} value writes and {} signals the GPU could not take (a piece boundary or a refused re-encode), after its earlier passes",
                refund.fills.len(),
                refund.events.len()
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
            for (e, v) in &self.events {
                if e.signaledValue() < *v {
                    e.setSignaledValue(*v);
                }
            }
            if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                tracing::warn!(
                    "metal: a command buffer failed, was lost or was left at a stop; paid {} fence signals and {} value writes on the CPU",
                    self.signals,
                    self.fills.len()
                );
            }
        });
        self.completed.store(true, std::sync::atomic::Ordering::Release);
        self.pay_refund();
    }
}

// SAFETY: Metal allows the retained shared events and buffers to be used from either thread.
unsafe impl Send for Owed {}
// SAFETY: the fills and events are immutable lists. The Once lets only one recovery write the
// buffers and signal the events, even if the timeout and completion threads both call recover.
unsafe impl Sync for Owed {}

/// A command buffer committed and not yet reported on by Metal: its queue, when, what it owes.
pub(crate) struct Flight {
    serial: u64,
    explicit_wait: bool,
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

/// Committed command buffers Metal has not reported on, oldest first, and per queue the newest
/// serial Metal failed and when.
static FLIGHTS: std::sync::Mutex<std::collections::VecDeque<Flight>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static FAILURES: std::sync::Mutex<Vec<(usize, u64, std::time::Instant)>> = std::sync::Mutex::new(Vec::new());
// Paying a lost buffer can release the queue without proving it stopped reading its heap.
static UNREPORTED_HEAP_READERS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LOST_TEXTURE_READERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Metal {
    /// Query only with submission serialized. Never infer GPU completion from CPU recovery.
    pub fn can_publish_raw_heap(&self) -> bool {
        use std::sync::atomic::Ordering;
        self.supports_raw_heap_generations()
            && flights().is_empty()
            && !UNREPORTED_HEAP_READERS.load(Ordering::Relaxed)
    }

    pub fn supports_raw_heap_generations(&self) -> bool {
        self.dev.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2
    }

    pub fn raw_heap_binding_matches(
        &self,
        heap: &Heap,
        index: usize,
        buffer: &Buffer,
        address: *const u8,
        size: u32,
    ) -> bool {
        let allocation: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*buffer.buf);
        heap.argument_words(index) == [self.gpu_address(buffer, address), 0, u64::from(size)]
            && heap.entry_resource(index).is_some_and(|res| std::ptr::eq(res.as_ptr(), allocation))
    }
}

pub(crate) fn can_prefix_texture_upload(ordered_queue: Option<usize>) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    let active = flights();
    !LOST_TEXTURE_READERS.load(Acquire)
        && active
            .iter()
            .all(|flight| Some(flight.queue) == ordered_queue && !flight.explicit_wait)
}

pub(crate) fn flights() -> std::sync::MutexGuard<'static, std::collections::VecDeque<Flight>> {
    FLIGHTS.lock().unwrap_or_else(|e| e.into_inner())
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
                require_encode_idle: false,
                resources,
                views,
                heaps: Vec::new(),
            }),
        }
    }

    /// Like [`Self::keep_until_done`], but also waits for the encode worker to finish every packet
    /// already reserved/queued. `work_mark()` alone can take the idle `SERIAL` path in the window
    /// after `try_send` and before `ENQUEUED_SEQ` stores — a queued packet could still name these
    /// MTLTextureBuffer views.
    pub(crate) fn keep_texbuf_until_done(&self, views: Vec<TextureObject>) {
        if views.is_empty() {
            return;
        }
        let mark = work_mark();
        let mut kept = self.kept_until_done.borrow_mut();
        match kept.back_mut() {
            Some(entry) if entry.mark == mark => {
                entry.require_encode_idle = true;
                entry.views.extend(views);
            }
            _ => kept.push_back(KeptEntry {
                mark,
                require_encode_idle: true,
                resources: Vec::new(),
                views,
                heaps: Vec::new(),
            }),
        }
    }

    /// Lets go of what [`Self::keep_until_done`] and dropped heaps kept once the work made before
    /// them has finished.
    pub(crate) fn let_go_of_done(&self) {
        let mut done = Vec::new();
        {
            let mut kept = self.kept_until_done.borrow_mut();
            // Marks only grow: the oldest goes first.
            while kept.front().is_some_and(|entry| {
                (!entry.require_encode_idle || encode_retire_idle()) && work_done(entry.mark)
            }) {
                if let Some(entry) = kept.pop_front() {
                    done.push(entry);
                }
            }
        }
        if completion::worker().is_some() {
            for entry in done {
                completion::retire(entry.resources, entry.views);
                drop(entry.heaps);
            }
        } else {
            drop(done);
        }
        crate::metal::drain_retired_queue_buffers();
    }
}

/// Encode-worker idle check for texbuf retirement. Tests can force busy via [`TEST_ENCODE_BUSY`].
fn encode_retire_idle() -> bool {
    #[cfg(test)]
    if TEST_ENCODE_BUSY.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    encode_worker::is_idle()
}

/// Test seam: pretend the encode worker still holds a reserved/queued packet.
#[cfg(test)]
pub(crate) static TEST_ENCODE_BUSY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The serial the next command buffer takes: every command buffer made before this call has a
/// smaller one (`ComputeBackend::work_mark`). When the background encode worker has packets
/// queued, pack the pending worker sequence in the upper 32 bits so `work_mark()` never stalls
/// the title lock waiting for CPU encoding while `work_done()` still waits for those packets' GPU
/// completion.
pub(crate) fn work_mark() -> u64 {
    let enq = encode_worker::enqueued_seq();
    // Must check `committed_seq()` BEFORE loading `SERIAL`: the worker increments `SERIAL` and
    // pushes its `Flight` before storing `COMMITTED_SEQ` with `Release`. Reading `SERIAL` first
    // let a concurrent commit make `committed_seq() == enq` while returning a stale `serial <= cb.serial`,
    // causing `work_done()` to retire live pools/tables/views while that CB was still in flight.
    if encode_worker::committed_seq() >= enq {
        SERIAL.load(std::sync::atomic::Ordering::Acquire)
    } else {
        let serial = SERIAL.load(std::sync::atomic::Ordering::Acquire);
        ((enq & 0xFFFF_FFFF) << 32) | (serial & 0xFFFF_FFFF)
    }
}

/// Whether Metal has reported on every committed command buffer with a serial below `mark`
/// (completed, failed, or paid as lost).
pub(crate) fn work_done(mark: u64) -> bool {
    let need_seq = mark >> 32;
    if need_seq != 0 {
        if encode_worker::committed_seq() < need_seq {
            return false;
        }
        let need_serial = (mark & 0xFFFF_FFFF).max(encode_worker::serial_after(need_seq));
        return flights().iter().all(|f| f.serial >= need_serial);
    }
    flights().iter().all(|f| f.serial >= mark)
}

/// Whether Metal has zero committed command buffers currently in flight across all queues and
/// the background encode worker has no pending packets.
pub(crate) fn all_work_done() -> bool {
    encode_worker::is_idle() && flights().is_empty()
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

/// Tests: how long a completion handler waits before it pays what its command buffer owes, so a
/// test can look at what a waiter sees in that window.
#[cfg(test)]
static PAUSE_BEFORE_PAYING_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn pause_before_paying() {
    #[cfg(test)]
    {
        let ms = PAUSE_BEFORE_PAYING_MS.load(std::sync::atomic::Ordering::Relaxed);
        if ms != 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
}

/// Metal reported on command buffer `serial` of `queue` (completed, or `failed`).
fn landed(serial: u64, queue: usize, failed: bool) {
    flights().retain(|f| f.serial != serial);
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

pub(crate) fn recover_lost_after(behind_a_failure: std::time::Duration, anyway: std::time::Duration) -> usize {
    let failures = FAILURES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let lost: Vec<Flight> = {
        let mut flying = flights();
        let is_lost = |f: &Flight| {
            !f.owed.reported.load(std::sync::atomic::Ordering::Acquire)
                && (f.since.elapsed() >= anyway
                    || failures.iter().any(|(q, s, at)| *q == f.queue && f.serial < *s && at.elapsed() >= behind_a_failure))
        };
        let (lost, kept): (Vec<Flight>, Vec<Flight>) = flying.drain(..).partition(is_lost);
        if !lost.is_empty() {
            LOST_TEXTURE_READERS.store(true, std::sync::atomic::Ordering::Release);
        }
        *flying = kept.into();
        if !lost.is_empty() {
            UNREPORTED_HEAP_READERS.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        lost
    };
    for f in &lost {
        f.owed.recover();
    }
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

pub(crate) struct Side {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    go: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    raised: Cell<u64>,
    pool: Cell<bool>,
}

fn raise_at_least(event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
    if event.signaledValue() < value {
        event.setSignaledValue(value);
    }
}

impl Metal {
    fn side_program(&self, dispatches: &[crate::backend::Dispatch<'_, Metal>]) -> bool {
        if self.side_programs.is_empty() || dispatches.is_empty() {
            return false;
        }
        if self.side_programs.iter().any(|h| h == "*") {
            return true;
        }
        let names = self.pipe_names.borrow();
        dispatches.iter().any(|d| {
            let key = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
            names.get(&key).is_some_and(|name| {
                let name = name.to_ascii_lowercase();
                self.side_programs.iter().any(|h| name.contains(h.as_str()))
            })
        })
    }

    fn side_done(&self, queue: &Queue) -> Option<Retained<ProtocolObject<dyn MTLSharedEvent>>> {
        let key = Retained::as_ptr(&queue.0) as *const u8 as usize;
        self.sides.borrow().get(&key).map(|s| s.done.clone())
    }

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
        if set_on_queue && self.pool_sets && !side.pool.get() {
            let pool = self.pool_set.borrow();
            let set = pool.as_ref()?;
            side.queue.addResidencySet(set);
            self.attach_aux_to_queue(&side.queue);
            side.pool.set(true);
        }
        let scb = side.queue.commandBuffer()?;
        let value = side.raised.get() + 1;
        cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*side.go), value);
        scb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*side.go), value);
        let mut heaps = Vec::new();
        let encoded = self.encode_compute::<false>(&scb, dispatches, &[], set_on_queue, None, &mut heaps, Vec::new());
        scb.encodeSignalEvent_value(ProtocolObject::from_ref(&*side.done), value);
        side.raised.set(value);
        let done = side.done.clone();
        let handler = block2::RcBlock::new(move |b: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes the command buffer that completed.
            let b = unsafe { b.as_ref() };
            if let Some(e) = b.error() {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    eprintln!("metal: second-queue command buffer failed: {e:?} ({})", e.localizedDescription());
                }
                raise_at_least(&done, value);
            }
        });
        // SAFETY: block retained by Metal until completion.
        unsafe { scb.addCompletedHandler(block2::RcBlock::as_ptr(&handler)) };
        self.commit_aux_if_dirty();
        scb.commit();
        self.side_moves.set(self.side_moves.get() + 1);
        frame_time::count(Metric::SidePasses, 1);
        Some((value, encoded))
    }
}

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
    let _ordered = encode_worker::ordered();
    let events: Vec<_> = EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .iter()
        .filter_map(objc2::rc::Weak::load)
        .collect();
    let drained = wake_and_drain(&events, wait, longest);
    completion::drain(wait);
    crate::metal::drain_retired_queue_buffers();
    // Then what the residency sets keep resident is given back before the process goes, not left
    // to the driver's teardown: a run that hung the GPU at world entry with ~16 GB in its heaps'
    // sets left 19.7 GB "in use" after it exited (#357). Process exit skips `Heap`'s `Drop`.
    let _stopped = RESIDENCY.stop();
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
    let left: Vec<Flight> = {
        let mut flying = flights();
        if !flying.is_empty() {
            UNREPORTED_HEAP_READERS.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        flying.drain(..).collect()
    };
    for f in &left {
        f.owed.recover();
    }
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

pub(crate) static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn rtgi_half_rate() -> u32 {
    static RATE: OnceLock<u32> = OnceLock::new();
    *RATE.get_or_init(|| match std::env::var("BAREMETAL_RTGI_HALF_RATE").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

static RTGI_HALF_RATE_FRAME: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_skip_rtgi_compute(rate: u32, frame: u64, uses_hw_rt: bool) -> bool {
    uses_hw_rt && rate > 0 && frame % u64::from(rate.saturating_add(1)) != 0
}

#[cfg(test)]
mod rtgi_half_rate_tests {
    use super::should_skip_rtgi_compute;

    #[test]
    fn rtgi_half_rate_default_runs_every_frame() {
        for frame in 0..8u64 {
            assert!(
                !should_skip_rtgi_compute(0, frame, true),
                "rate 0 must never skip HW-RT compute (frame {frame})"
            );
        }
    }

    #[test]
    fn rtgi_half_rate_one_skips_alternating_frames() {
        assert!(!should_skip_rtgi_compute(1, 0, true));
        assert!(should_skip_rtgi_compute(1, 1, true));
        assert!(!should_skip_rtgi_compute(1, 2, true));
        assert!(should_skip_rtgi_compute(1, 3, true));
        assert!(!should_skip_rtgi_compute(1, 1, false));
    }
}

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
        let nonzero = |op: &BlitOp<'_, Metal>| match op {
            BlitOp::Copy { len, .. } | BlitOp::Fill { len, .. } => *len > 0,
            BlitOp::CopyTexture { size, .. } => !size.contains(&0),
            BlitOp::CopyBufferToTexture { len, size, .. }
            | BlitOp::CopyTextureToBuffer { len, size, .. } => *len > 0 && !size.contains(&0),
            BlitOp::CopyDepthPlane { size, row_pitch, .. } => !size.contains(&0) && *row_pitch > 0,
        };
        if !ops.iter().any(nonzero) {
            return Ok(());
        }
        #[cfg(test)]
        if REFUSE_BLITS.with(|r| r.replace(r.get() >> 1) & 1 != 0) {
            return Err("no blit encoder (test)".to_string());
        }
        // Each plane's two copies run in order in this encoder. One buffer covers
        // every plane and mip in the pass. The command buffer retains it in flight.
        let depth_scratch = ops.iter().filter(|op| nonzero(op)).filter_map(|op| match op {
            BlitOp::CopyDepthPlane { size, row_pitch, .. } => Some(row_pitch.saturating_mul(size[1])),
            _ => None,
        }).max().map(|len| {
            self.dev.newBufferWithLength_options(len.max(256), MTLResourceOptions::StorageModePrivate)
                .ok_or("no scratch buffer for a depth twin copy")
        }).transpose()?;
        let timed = self.samples.borrow_mut().as_mut().and_then(|s| {
            let n = ops.iter().filter(|o| nonzero(o)).count();
            s.blit(crate::pass_timing::key("blit", "ops", n, &[]))
        });
        let e = Encoding(
            match &timed {
                Some(d) => cb.blitCommandEncoderWithDescriptor(d),
                None => cb.blitCommandEncoder(),
            }
            .ok_or("no blit encoder")?,
        );
        #[cfg(test)]
        {
            let (c, b) = self.test_encode_counts.get();
            self.test_encode_counts.set((c, b + 1));
        }
        if let Some(o) = order {
            o.barrier();
            o.wait_blit(&e);
        }
        let off = |b: &Buffer, p: *const u8| p as usize - b.base as usize;
        let tex_dims = |t: &ProtocolObject<dyn MTLTexture>, mip: usize| {
            [(t.width() >> mip).max(1), (t.height() >> mip).max(1), (t.depth() >> mip).max(1)]
        };
        let tex_slices = |t: &ProtocolObject<dyn MTLTexture>| {
            mtl_texture_slices(t)
        };
        let fits_region = |t: &ProtocolObject<dyn MTLTexture>, mip: usize, slice: usize, at: [usize; 3], sz: [usize; 3]| {
            if sz.contains(&0) || mip >= t.mipmapLevelCount() || slice >= tex_slices(t) {
                return false;
            }
            let dims = tex_dims(t, mip);
            (0..3).all(|i| at[i].saturating_add(sz[i]) <= dims[i])
        };
        let fits_buffer_transfer = |what: &str, buf: (&Buffer, *const u8), t: &Texture, mip: usize, slice: usize, at: [usize; 3], sz: [usize; 3], row_pitch: usize, slice_pitch: usize, len: usize| -> Option<(usize, usize, usize)> {
            // A depth and stencil texture's rows are its 4-byte depth plane (`DepthFromDepthStencil`).
            let plane = t.format == Format::D32FloatS8;
            let align = if plane { 4 } else { t.format.block().1 };
            let buf_off = off(buf.0, buf.1);
            let rows_fit = if plane {
                (sz[2] - 1) * slice_pitch + (sz[1] - 1) * row_pitch + sz[0] * 4 <= len && row_pitch >= sz[0] * 4
            } else {
                transfer_fits(what, t, mip, sz, row_pitch, slice_pitch, len)
            };
            if (is_depth(t.tex.pixelFormat()) && !matches!(t.format, Format::D32FloatS8 | Format::D32Float | Format::D16Unorm))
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
        for op in ops.iter().filter(|op| nonzero(op)) {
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
                    if self.gate_stats.is_some() {
                        let note = self.fill_notes.borrow_mut().remove(&(dst.1 as usize)).unwrap_or_default();
                        self.cb_fills.borrow_mut().push(format!(
                            "[{note}; buffer {:#x} len {:#x} pool {} off {o:#x} n {len} value {value:#x}]",
                            dst.0.base as usize,
                            dst.0.buf.length(),
                            dst.0.pool,
                        ));
                    }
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
                        // Block-compressed against plain texels of the block's size, or a depth
                        // plane against a plain 4-byte format: no view joins them, so rows go
                        // through a buffer of our own (the command buffer keeps it alive). `sz` is
                        // in source texels.
                        let ((sw, sb), (dw, db)) = (src.format.block(), dst.format.block());
                        let bytes = |f: Format, b: usize| if f == Format::D32FloatS8 { 4 } else { b };
                        if bytes(src.format, sb) != bytes(dst.format, db) || !fits_region(&src.tex, *src_mip, *src_slice, *src_origin, *sz) {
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
                        let Some(scratch) = self.dev.newBufferWithLength_options((row * rows * sz[2]).max(16), MTLResourceOptions::StorageModePrivate) else {
                            continue;
                        };
                        let pitch = if sz[2] > 1 { row * rows } else { 0 };
                        // SAFETY: the regions lie inside both subresources (checked above) and the
                        // buffer holds their rows.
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
                    // SAFETY: bounds, mip/slice ranges, and equal pixel formats are checked above.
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
                BlitOp::CopyDepthPlane { texture, color, mip, stencil, to_texture, size: sz, row_pitch } => {
                    let format = texture.tex.pixelFormat();
                    let (color_format, texel, options) = match (format, *stencil) {
                        (MTLPixelFormat::Depth32Float_Stencil8, true) =>
                            (MTLPixelFormat::R8Uint, 1, MTLBlitOption::StencilFromDepthStencil),
                        (MTLPixelFormat::Depth32Float_Stencil8, false) =>
                            (MTLPixelFormat::R32Float, 4, MTLBlitOption::DepthFromDepthStencil),
                        (MTLPixelFormat::Depth32Float, false) =>
                            (MTLPixelFormat::R32Float, 4, MTLBlitOption::None),
                        (MTLPixelFormat::Depth16Unorm, false) =>
                            (MTLPixelFormat::R16Unorm, 2, MTLBlitOption::None),
                        _ => continue,
                    };
                    let region = [sz[0], sz[1], 1];
                    if color.tex.pixelFormat() != color_format
                        || !fits_region(&texture.tex, *mip, 0, [0; 3], region)
                        || !fits_region(&color.tex, *mip, 0, [0; 3], region)
                        || *row_pitch < sz[0] * texel
                        || *row_pitch % texel != 0
                    {
                        continue;
                    }
                    let scratch = depth_scratch.as_ref().expect("scratch for non-empty depth copy");
                    let bytes = row_pitch * sz[1];
                    let (src, src_options, dst, dst_options) = if *to_texture {
                        (&color.tex, MTLBlitOption::None, &texture.tex, options)
                    } else {
                        (&texture.tex, options, &color.tex, MTLBlitOption::None)
                    };
                    let whole = size(region);
                    // SAFETY: both mip regions are in bounds, and scratch holds the packed plane.
                    unsafe {
                        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                            src, 0, *mip, origin([0; 3]), whole, scratch, 0, *row_pitch, bytes, src_options,
                        );
                        e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                            scratch, 0, *row_pitch, bytes, whole, dst, 0, *mip, origin([0; 3]), dst_options,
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
                    // SAFETY: buffer bounds, pitches, alignments, and texture region are validated above.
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
                    // SAFETY: buffer bounds, pitches, alignments, and texture region are validated above.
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
        if self.trace_fails {
            let fills = ops.iter().filter(|o| matches!(o, BlitOp::Fill { .. })).count();
            e.setLabel(Some(&self.cap_label(format!("blit: {} ops ({fills} fills)", ops.len()))));
        }
        e.end();
        Ok(())
    }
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

/// How many passes from `start` form one compute encoder when inline fills are on: at least one
/// eligible fill blit after a compute, optionally more compute+fill pairs. `0` = do not coalesce.
fn inline_fill_run_len(
    passes: &[Pass<'_, Metal>],
    start: usize,
    per: usize,
    side_on: bool,
    side_program: impl Fn(&[crate::backend::Dispatch<'_, Metal>]) -> bool,
) -> usize {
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
            Pass::Compute(d) if saw_fill => {
                let barrier = d.first().is_some_and(|x| x.barrier_before.is_set());
                if side_on && !barrier && side_program(d) {
                    break;
                }
                i += 1;
            }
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
    if (at.w == 2u || at.w == 4u) {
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
// the count word and the record by their GPU addresses, `at` and the trace's pipeline, 40 bytes;
// ten words out a record starting at `trace.w`; `trace.z` bounds the grid.
struct GateEntry { device const uint *count; device const uint *record; uint index, words, counted, kind, pipe, pad; };
kernel void gates(constant GateEntry *table [[buffer(20)]],
                  device uint *out [[buffer(22)]],
                  constant uint4 &trace [[buffer(24)]],
                  device atomic_uint *stats [[buffer(25)]],
                  uint3 at [[thread_position_in_grid]]) {
    if (at.x >= trace.z) { return; }
    GateEntry e = table[at.x];
    gate_one(e.count, e.record, out + (trace.w + at.x) * 10u, uint4(e.index, e.words, e.counted, e.kind),
             uint4(trace.x, e.pipe, 0u, 0u), stats);
}
"#;

/// One indirect record of a render pass ([`Metal::encode_gates`]): its count word and index (if
/// counted), the record, its words, its kind and the trace's name for its pipeline.
struct GateRecord<'a> {
    count: Option<(&'a Buffer, *const u8, u32)>,
    record: (&'a Buffer, *const u8),
    words: u32,
    kind: u32,
    pipe: u32,
}

/// Bytes between two records' words in what [`Metal::encode_gates`] writes: the five words a
/// record runs at most, then as many for what it asked for.
const GATE_STRIDE: usize = 40;

fn gate_output_barrier(
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    output: &ProtocolObject<dyn MTLBuffer>,
    scoped: bool,
) {
    if scoped {
        let resource = NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(output));
        // SAFETY: the encoder consumes one pointer to a live buffer from this array.
        unsafe { e.memoryBarrierWithResources_count(NonNull::from(&resource), 1) };
    } else {
        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }
}

impl Metal {
    fn scoped_gate_output_barrier(&self) -> bool {
        self.gate_stats.is_none()
            && baremetal_core::switch_on!(baremetal_core::switches::COMPUTE_GATE_OUTPUT_BARRIER)
    }

    fn gate_pipeline(&self) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        self.gate_kernel(&self.gate, "gate")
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
        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        e.setComputePipelineState(pso);

        #[repr(C)]
        struct InlineBytesArgs {
            offset: u64,
            len: u32,
            pad: u32,
            bytes: [u8; 64],
        }

        let mut i = 0;
        while i < ops.len() {
            let BlitOp::Fill { dst, len, value } = &ops[i] else {
                i += 1;
                continue;
            };
            if *len == 0 {
                i += 1;
                continue;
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
            frame_time::count(Metric::Dispatches, 1);
            i = j.max(i + 1);
        }
        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        Ok(())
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

    /// The buffer the gates of a pass write the words of its `records` records into, each at its
    /// multiple of [`GATE_STRIDE`]: the indirect commands read it instead of the records. Tracked
    /// by Metal (unlike the title's pools), so whatever reads it later in the command buffer
    /// waits for the write. One a pass: a buffer a record was most of a gate's encoding time.
    fn gate_buffer(&self, records: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        self.dev
            .newBufferWithLength_options(
                records * GATE_STRIDE,
                // Tracing reads the records the GPU used back (`GATED`).
                if self.trace_fails { MTLResourceOptions::StorageModeShared } else { MTLResourceOptions::StorageModePrivate },
            )
            .ok_or_else(|| "no buffer for gated indirect records".into())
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
        (record, title): (&Buffer, *const u8),
        words: u32,
        kind: u32,
        set_on_queue: bool,
        pipe: u32,
        (out, out_at): (&ProtocolObject<dyn MTLBuffer>, usize),
        used: &mut UsedResources,
    ) -> Result<(), String> {
        let _gate = Timer::counted(Metric::EncGate, Metric::Gates);
        if words as usize * 8 > GATE_STRIDE {
            return Err(format!("a gated record of {words} words: more than its place in the gates' buffer"));
        }
        let counted = u32::from(count.is_some());
        // Without a count, slot 20 is bound to the record (not read).
        let (count, at, index) = count.unwrap_or((record, title, 0));
        for b in [count, record] {
            if self.needs_use(b, set_on_queue) {
                let res = ProtocolObject::from_ref(&*b.buf);
                let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
                if used.request(ptr, MTLResourceUsage::Read.0, 0) {
                    self.count(|c| c.use_resource += 1);
                    e.useResource_usage(res, MTLResourceUsage::Read);
                }
            }
        }
        if let Some((stats, _)) = &self.gate_stats {
            let res = ProtocolObject::from_ref(&**stats);
            let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
            let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
            if used.request(ptr, usage.0, 0) {
                e.useResource_usage(res, usage);
            }
        }
        // What the work before wrote (the count, the record) is seen.
        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        e.setComputePipelineState(self.gate_pipeline()?);
        let args = [index, words, counted, kind];
        // SAFETY: both title ranges lie inside live buffers (the caller resolved them); the bytes
        // are copied before the call returns.
        unsafe {
            e.setBuffer_offset_atIndex(Some(&count.buf), at as usize - count.base as usize, 20);
            e.setBuffer_offset_atIndex(
                Some(&record.buf),
                title as usize - record.base as usize,
                21,
            );
            e.setBuffer_offset_atIndex(Some(out), out_at, 22);
            e.setBytes_length_atIndex(
                NonNull::new(args.as_ptr().cast_mut().cast()).unwrap(),
                16,
                23,
            );
            let trace = [u32::from(self.gate_stats.is_some()), pipe, 0, 0];
            e.setBytes_length_atIndex(NonNull::new(trace.as_ptr().cast_mut().cast()).unwrap(), 16, 24);
            // Without the trace the kernel never touches it: the gate's own buffer stands in.
            e.setBuffer_offset_atIndex(Some(self.gate_stats.as_ref().map_or(out, |(b, _)| &**b)), 0, 25);
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, 1]));
        frame_time::count(Metric::Dispatches, 1);
        self.gate_dispatches.set(self.gate_dispatches.get() + 1);
        gate_output_barrier(e, out, self.scoped_gate_output_barrier());
        Ok(())
    }

    /// [`Self::encode_gate`] for all the indirect records of a render pass at once: one dispatch of
    /// a thread a record and one buffer for them all, record `i`'s words at `i * GATE_STRIDE`. (A
    /// world frame gates about 4,700 records, nearly all of them mesh draws: a buffer and a
    /// dispatch each was over half of the frame's encoding time.) The kernel reaches the count
    /// words and the records by their GPU addresses, so the pass names their buffers and binds none.
    fn encode_gates(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        records: &[GateRecord<'_>],
        set_on_queue: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let out = self.gate_buffer(records.len())?;
        let mut used = UsedResources::default();
        self.encode_gates_into(e, records, set_on_queue, (&out, 0), Some(MTLBarrierScope::Buffers), &mut used)?;
        Ok(out)
    }

    fn encode_gates_into(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        records: &[GateRecord<'_>],
        set_on_queue: bool,
        (out, out_first): (&ProtocolObject<dyn MTLBuffer>, usize),
        pre_scope: Option<MTLBarrierScope>,
        used: &mut UsedResources,
    ) -> Result<(), String> {
        let _gate = Timer::new(Metric::EncGate);
        frame_time::count(Metric::Gates, records.len() as u64);
        if let Some(r) = records.iter().find(|r| r.words as usize * 8 > GATE_STRIDE) {
            return Err(format!("a gated record of {} words: more than its place in the gates' buffer", r.words));
        }
        let mut table: Vec<u8> = Vec::with_capacity(records.len() * GATE_STRIDE);
        let mut batch: Vec<RawRes> = Vec::new();
        for r in records {
            let counted = u32::from(r.count.is_some());
            // Without a count, the count's address is the record's (not read).
            let (count, at, index) = r.count.unwrap_or((r.record.0, r.record.1, 0));
            for b in [count, r.record.0] {
                if self.needs_use(b, set_on_queue) {
                    let res = ProtocolObject::from_ref(&*b.buf);
                    let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
                    if used.request(ptr, MTLResourceUsage::Read.0, 0) {
                        batch.push(NonNull::from(res));
                    }
                }
            }
            table.extend(self.gpu_address(count, at).to_le_bytes());
            table.extend(self.gpu_address(r.record.0, r.record.1).to_le_bytes());
            for word in [index, r.words, counted, r.kind, r.pipe, 0] {
                table.extend(word.to_le_bytes());
            }
        }
        if !batch.is_empty() {
            self.count(|c| c.use_resource += batch.len() as u64);
            // SAFETY: `batch` holds live `MTLResource` pointers from `records`.
            unsafe {
                e.useResources_count_usage(
                    NonNull::new(batch.as_ptr().cast_mut()).unwrap(),
                    batch.len(),
                    MTLResourceUsage::Read,
                );
            }
        }
        let table_buf = if table.len() > 4096 {
            // SAFETY: `table` is that long and is copied before the call returns.
            Some(
                unsafe {
                    self.dev.newBufferWithBytes_length_options(
                        NonNull::new(table.as_ptr().cast_mut().cast()).ok_or("no indirect records to gate")?,
                        table.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                }
                .ok_or("no buffer for a pass's gate table")?,
            )
        } else {
            None
        };
        if let Some((stats, _)) = &self.gate_stats {
            let res = ProtocolObject::from_ref(&**stats);
            let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
            let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
            if used.request(ptr, usage.0, 0) {
                e.useResource_usage(res, usage);
            }
        }
        if let Some(scope) = pre_scope {
            // What the work before wrote (the counts, the records, and any texture barrier) is seen.
            e.memoryBarrierWithScope(scope);
        }
        e.setComputePipelineState(self.gate_kernel(&self.gates, "gates")?);
        let trace = [u32::from(self.gate_stats.is_some()), 0, records.len() as u32, out_first as u32];
        // SAFETY: live buffers; inline bytes (<= 4 KiB) are copied before the call returns.
        unsafe {
            match &table_buf {
                Some(buf) => e.setBuffer_offset_atIndex(Some(buf), 0, 20),
                None => e.setBytes_length_atIndex(
                    NonNull::new(table.as_ptr().cast_mut().cast()).ok_or("no indirect records to gate")?,
                    table.len(),
                    20,
                ),
            }
            e.setBuffer_offset_atIndex(Some(out), 0, 22);
            e.setBytes_length_atIndex(NonNull::new(trace.as_ptr().cast_mut().cast()).unwrap(), 16, 24);
            // Without the trace the kernel never touches it: the gates' own buffer stands in.
            e.setBuffer_offset_atIndex(Some(self.gate_stats.as_ref().map_or(out, |(b, _)| &**b)), 0, 25);
        }
        let width = records.len().min(64);
        e.dispatchThreadgroups_threadsPerThreadgroup(size([records.len().div_ceil(width), 1, 1]), size([width, 1, 1]));
        frame_time::count(Metric::Dispatches, 1);
        self.gate_dispatches.set(self.gate_dispatches.get() + 1);
        // The compute gate only writes its private argument buffer. The input dependency
        // remains the full wave barrier before this batch. Render gates keep their scope.
        gate_output_barrier(e, out, pre_scope.is_none() && self.scoped_gate_output_barrier());
        Ok(())
    }

    /// Whether encoder `use` calls are needed for `b`: not when the queue has the pool residency set
    /// and the buffer is in it. Callers count `use_resource` when they actually emit the call.
    fn needs_use(&self, b: &Buffer, set_on_queue: bool) -> bool {
        !(set_on_queue && b.is_resident())
    }

    pub(crate) fn encode_compute<const SEALED: bool>(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        dispatches: &[crate::backend::Dispatch<'_, Metal>],
        sealed: &[SealedHeaps],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<usize>,
        guest: Vec<guest::Pending>,
    ) -> Result<(), String> {
        self.encode_compute_ex::<SEALED>(cb, dispatches, sealed, set_on_queue, order, attached_heaps, guest, None)
    }

    /// One compute encoder for `Compute` + eligible fill-only `Blit` + `Compute`… runs.
    fn encode_compute_inline_run<const SEALED: bool>(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        passes: &[Pass<'_, Metal>],
        generations: &[&[SealedHeaps]],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<usize>,
        mut guest: Vec<guest::Pending>,
    ) -> Result<(), String> {
        static CONCURRENT_COMPUTE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let concurrent = *CONCURRENT_COMPUTE.get_or_init(|| {
            std::env::var("BAREMETAL_CONCURRENT_COMPUTE").as_deref() != Ok("0")
        });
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
        for (i, pass) in passes.iter().enumerate() {
            match pass {
                Pass::Compute(dispatches) => {
                    let sealed = if SEALED {
                        generations.get(i).copied().unwrap_or(&[])
                    } else {
                        &[]
                    };
                    let g = std::mem::take(&mut guest);
                    self.encode_compute_ex::<SEALED>(
                        cb,
                        dispatches,
                        sealed,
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
    pub(crate) fn encode_compute_ex<const SEALED: bool>(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        dispatches: &[crate::backend::Dispatch<'_, Metal>],
        sealed: &[SealedHeaps],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<usize>,
        guest: Vec<guest::Pending>,
        shared: Option<&ProtocolObject<dyn MTLComputeCommandEncoder>>,
    ) -> Result<(), String> {
        static BATCH_GATES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static CONCURRENT_COMPUTE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static BUFFER_BARRIERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let batch_gates = *BATCH_GATES.get_or_init(|| {
            std::env::var("BAREMETAL_COMPUTE_BATCH_GATES").as_deref() != Ok("0")
        });
        let concurrent = *CONCURRENT_COMPUTE.get_or_init(|| {
            std::env::var("BAREMETAL_CONCURRENT_COMPUTE").as_deref() != Ok("0")
        });
        let buffer_barriers = concurrent && *BUFFER_BARRIERS.get_or_init(|| {
            baremetal_core::switches::COMPUTE_BUFFER_BARRIERS.on()
        });
        let dispatch_type = if concurrent {
            MTLDispatchType::Concurrent
        } else {
            MTLDispatchType::Serial
        };
        let runs = |d: &crate::backend::Dispatch<'_, Metal>| {
            d.indirect.is_some() || !d.groups.contains(&0)
        };
        let mut active = compute_hazards::plan(self, dispatches, buffer_barriers, batch_gates || concurrent);
        let hw_rt_half_rate = rtgi_half_rate();
        let rtgi_frame = if hw_rt_half_rate > 0 && active.iter().any(|(d, _)| d.pipeline.3) {
            RTGI_HALF_RATE_FRAME.fetch_add(1, AtomicOrdering::Relaxed)
        } else {
            RTGI_HALF_RATE_FRAME.load(AtomicOrdering::Relaxed)
        };
        if hw_rt_half_rate > 0 {
            active.retain(|(d, _)| !should_skip_rtgi_compute(hw_rt_half_rate, rtgi_frame, d.pipeline.3));
        }
        if active.is_empty() {
            return Ok(());
        }
        // Cross-queue: AS builds land on `build_queue`; wait before opening the RTGI encoder.
        if shared.is_none() && active.iter().any(|(d, _)| d.pipeline.3) {
            self.encode_hw_rt_build_wait(cb);
        }
        use compute_barriers::{ComputeBarriers, Mode};
        static NARROW_BARRIERS: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        let mode = *NARROW_BARRIERS.get_or_init(|| {
            match baremetal_core::switches::COMPUTE_NARROW_BARRIERS.var().as_deref() {
                Ok("1") => Mode::Narrow,
                Ok("verify") => Mode::Verify,
                _ => Mode::Off,
            }
        });
        if batch_gates || concurrent {
            compute_dependencies::plan::<SEALED>(self, &mut active, dispatches, sealed);
        }
        let barriers = ComputeBarriers::new(mode, &active, batch_gates || concurrent);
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
        let mut scratch = self.encoder_scratch.borrow_mut();
        scratch.clear();
        let EncoderScratch { used, res_batch, root_scratch } = &mut *scratch;
        self.use_heaps_encoder(
            active
                .iter()
                .map(|(d, _)| {
                    let index = if SEALED {
                        dispatches.iter().position(|x| std::ptr::eq(x, *d)).unwrap_or(0)
                    } else {
                        0
                    };
                    (EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, index), d.heap_access, STAGE_BIT_VERTEX)
                }),
            false,
            |slice, usage, _| {
                if let Some(ptr) = NonNull::new(slice.as_ptr().cast_mut()) {
                    // SAFETY: `slice` holds live non-null `MTLResource` pointers retained by `Heap`.
                    unsafe { e.useResources_count_usage(ptr, slice.len(), usage) };
                    for r in slice {
                        used.mark(r.as_ptr() as usize, usage.0, 0);
                    }
                }
            },
        );
        // Uncounted indirect compute dispatches can dispatch directly from the title buffer
        // without the gate compute shader or its buffer barrier (`BAREMETAL_DIRECT_INDIRECT_COMPUTE=1`).
        static DIRECT_INDIRECT_COMPUTE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let direct_indirect = *DIRECT_INDIRECT_COMPUTE.get_or_init(|| {
            baremetal_core::switches::DIRECT_INDIRECT_COMPUTE.on()
        });
        fn direct_indirect_arg<'a>(
            d: &crate::backend::Dispatch<'a, Metal>,
            enabled: bool,
        ) -> Option<(&'a Buffer, usize)> {
            if !enabled || d.count.is_some() {
                return None;
            }
            let (buf, ptr) = d.indirect?;
            let off = (ptr as usize).checked_sub(buf.base as usize)?;
            (off % 4 == 0 && off.checked_add(12).is_some_and(|end| end <= buf.buf.length()))
                .then_some((buf, off))
        }
        let direct_on = direct_indirect && self.gate_stats.is_none();
        // Every remaining indirect record goes through the gate: the count buffer's limit, and the
        // most groups a record may ask for. Their words share one buffer.
        let records = active
            .iter()
            .filter(|(d, _)| d.indirect.is_some() && direct_indirect_arg(d, direct_on).is_none())
            .count();
        let gate_out = if records > 0 { Some(self.gate_buffer(records)?) } else { None };
        let mut gates = 0usize;
        let mut wave_end = 0usize;
        let mut batch_records: Vec<GateRecord<'_>> = Vec::with_capacity(records.min(64));
        let mut bound_pso: Option<usize> = None;
        let mut bound_heaps: [Option<usize>; 2] = [None, None];
        let mut held = Held::new(encode_dedup());
        // The indirect gate changes the pipeline and slots 20–25, leaving the root at slot 2.
        let mut roots = RootReplay::new();
        let mut last_heaps = None;
        for (idx, &(d, before)) in active.iter().enumerate() {
            let barrier_before = before.is_set();
            barriers.encode(&e, barrier_before);
            let pso_key = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
            let direct = direct_indirect_arg(d, direct_on);
            if batch_gates && idx >= wave_end {
                let mut end = idx + 1;
                while end < active.len() && !active[end].1.is_set() {
                    end += 1;
                }
                if let Some(out) = &gate_out {
                    batch_records.clear();
                    for &(bd, _) in &active[idx..end] {
                        if let Some(record) = bd.indirect
                            && direct_indirect_arg(bd, direct_on).is_none()
                        {
                            let pipe = Retained::as_ptr(&bd.pipeline.0) as *const u8 as usize as u32;
                            batch_records.push(GateRecord { count: bd.count, record, words: 3, kind: 2, pipe });
                        }
                    }
                    if !batch_records.is_empty() {
                        self.encode_gates_into(&e, &batch_records, set_on_queue, (out, gates), None, used)?;
                        bound_pso = None;
                    }
                }
                wave_end = end;
            }
            let gated = if let Some((buf, off)) = direct {
                if self.needs_use(buf, set_on_queue) {
                    let r = ProtocolObject::from_ref(&*buf.buf);
                    let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                    if used.request(ptr, MTLResourceUsage::Read.0, 0) {
                        self.count(|c| c.use_resource += 1);
                        e.useResource_usage(r, MTLResourceUsage::Read);
                    }
                }
                Some((&*buf.buf, off))
            } else if batch_gates {
                match (d.indirect, &gate_out) {
                    (Some(_), Some(out)) => {
                        let at = gates * GATE_STRIDE;
                        gates += 1;
                        Some((&**out, at))
                    }
                    _ => None,
                }
            } else {
                match (d.indirect, &gate_out) {
                    (Some(record), Some(out)) => {
                        let at = gates * GATE_STRIDE;
                        gates += 1;
                        self.encode_gate(&e, d.count, record, 3, 2, set_on_queue, pso_key as u32, (out, at), used)?;
                        bound_pso = None;
                        Some((&**out, at))
                    }
                    _ => None,
                }
            };
            if let (true, Some((g, at))) = (self.trace_fails, &gated) {
                let name = self.pipe_names.borrow().get(&pso_key).cloned().unwrap_or_else(|| format!("{pso_key:#x}"));
                self.trace_args.borrow_mut().push((name, g.contents().as_ptr() as usize + at, 3));
            }
            if self.gate_stats.is_some() {
                self.cb_pipes.borrow_mut().push((pso_key as u32, if d.indirect.is_some() { [0; 3] } else { d.groups.map(|g| g as u32) }));
            }
            if bound_pso != Some(pso_key) {
                e.setComputePipelineState(&d.pipeline.0);
                bound_pso = Some(pso_key);
            }
            let command_index = if SEALED {
                dispatches.iter().position(|x| std::ptr::eq(x, d)).unwrap_or(0)
            } else {
                0
            };
            let heaps = EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, command_index);
            if set_if_changed(&mut last_heaps, heaps.key()) {
                self.keep_heaps_for_buffer(cb, heaps, attached_heaps)?;
            }
            self.bind_root_compute(
                &e,
                &d.root,
                heaps,
                d.pipeline.1.as_ref(),
                d.pipeline.3,
                d.pipeline.4,
                &mut bound_heaps,
                used,
                &mut held,
                &mut roots,
                root_scratch,
            );
            res_batch.clear();
            let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
            for b in d.resources.iter().filter(|b| self.needs_use(b, set_on_queue)) {
                let res = ProtocolObject::from_ref(&*b.buf);
                let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
                if used.request(ptr, usage.0, 0) {
                    res_batch.push(NonNull::from(res));
                }
            }
            if !res_batch.is_empty() {
                self.count(|c| c.use_resource += res_batch.len() as u64);
                // SAFETY: `res_batch` holds live `MTLResource` pointers retained by `d.resources`.
                unsafe {
                    e.useResources_count_usage(
                        NonNull::new(res_batch.as_ptr().cast_mut()).unwrap(),
                        res_batch.len(),
                        usage,
                    );
                }
            }
            match &gated {
                // SAFETY: the gate wrote three words there.
                Some((g, at)) => unsafe {
                    e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        g,
                        *at,
                        size(d.threads_per_group),
                    )
                },
                None => e.dispatchThreadgroups_threadsPerThreadgroup(size(d.groups), size(d.threads_per_group)),
            }
            barriers.note_dispatch(d.heap_access.writes_textures);
            barriers.record_dispatch(barrier_before);
        }
        if owned.is_some() {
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
        }
        drop(owned);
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
        attached_heaps: &mut Vec<usize>,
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
        // A retained command buffer keeps this private scratch alive until the blits finish.
        let (max_width, max_height) = regions.iter().fold((0, 0), |(w, h), (_, size)| {
            (w.max(size[0]), h.max(size[1]))
        });
        let td = MTLTextureDescriptor::new();
        td.setPixelFormat(target.tex.pixelFormat());
        td.setStorageMode(MTLStorageMode::Private);
        td.setUsage(MTLTextureUsage::RenderTarget);
        // SAFETY: these nonzero dimensions fit the selected view.
        unsafe {
            td.setWidth(max_width);
            td.setHeight(max_height);
        }
        let scratch = Texture {
            tex: self.dev.newTextureWithDescriptor(&td).ok_or("no rectangular clear texture")?,
            staged_upload: false,
            format: target.format,
            target_layers: 1,
            present_view: Default::default(),
            views: Default::default(),
            lazy_usage: Cell::new(false),
            twin_pool: None,
        };
        self.encode_render::<false>(
            cb,
            &RenderPass {
                color: vec![ColorTarget { texture: &scratch, clear: Some(color) }],
                depth: None,
                draws: vec![],
                barrier_before: true,
            },
            &[],
            set_on_queue,
            order,
            attached_heaps,
            None,
            None,
        )?;
        let scratch = &scratch;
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

    fn encode_render<const SEALED: bool>(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        rp: &RenderPass<'_, Metal>,
        sealed: &[SealedHeaps],
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<usize>,
        folded: Option<&clear_fold::ClearLoads>,
        elide: Option<&store_elide::StoreElide>,
    ) -> Result<(), String> {
        if rp.draws.iter().any(|d| d.pipeline.uses_hw_rt) {
            self.encode_hw_rt_build_wait(cb);
        }
        // Attachments must agree in sample count. Their sizes may differ (a 1920x1080 colour
        // target over a 3840x2160 depth target in the title's story load): the console draws into
        // the area all of them cover, and so does the pass, constrained to that intersection.
        let mut samples = None;
        let mut rt_size = (usize::MAX, usize::MAX);
        for t in rp
            .color
            .iter()
            .map(|c| &c.texture.tex)
            .chain(rp.depth.as_ref().map(|d| &d.texture.tex))
        {
            let n = t.sampleCount();
            if let Some(want) = samples
                && want != n
            {
                return Err(format!("render targets of different sample counts: {want} and {n}"));
            }
            samples = Some(n);
            rt_size = (rt_size.0.min(t.width()), rt_size.1.min(t.height()));
        }
        // The title drew with no render targets: its pixel shaders write through unordered access
        // views alone (the lighting's light masks are rasterized so). Metal runs such a pass
        // given its extent and sample count in place of attachments; the extent is what the
        // draws' viewports cover (D3D12 has no other bound either).
        let targetless = rp.color.is_empty() && rp.depth.is_none();
        if targetless {
            const LARGEST: f32 = 16384.0;
            let extent = rp
                .draws
                .iter()
                .filter(|d| d.pipeline.targetless)
                .filter_map(|d| d.state.viewport)
                .filter(|v| v.width > 0.0 && v.height > 0.0 && v.x >= 0.0 && v.y >= 0.0)
                .map(|v| ((v.x + v.width).min(LARGEST).ceil() as usize, (v.y + v.height).min(LARGEST).ceil() as usize))
                .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
            let Some(extent) = extent else {
                // No draw of a pipeline made for such a pass, or none with a viewport: nothing
                // says where to draw. Skipped rather than refused: the submission's rest runs.
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!("metal: a pass with no render targets and no viewport is skipped ({} draws)", rp.draws.len());
                });
                return Ok(());
            };
            rt_size = extent;
            // Said at each power of two: whether a title's passes of this kind run, and how big.
            static RAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                eprintln!(
                    "metal: passes without render targets so far: {n} (this one {}x{}, {} samples, {} draws)",
                    extent.0, extent.1, targetless_samples(&self.dev), rp.draws.len()
                );
            }
        }
        let desc = MTLRenderPassDescriptor::new();
        let attachments = || rp.color.iter().map(|c| c.texture).chain(rp.depth.iter().map(|d| d.texture));
        let layers = attachments().map(|t| t.target_layers).max().unwrap_or(1);
        if layers > 1 {
            if attachments().any(|t| t.target_layers != layers) {
                return Err("layered render attachments have different slice counts".into());
            }
            desc.setRenderTargetArrayLength(layers);
        }
        desc.setRenderTargetWidth(rt_size.0);
        desc.setRenderTargetHeight(rt_size.1);
        if targetless {
            desc.setDefaultRasterSampleCount(targetless_samples(&self.dev));
        }
        for (i, c) in rp.color.iter().enumerate() {
            // SAFETY: colour attachment index below 8.
            let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
            a.setTexture(Some(&c.texture.tex));
            let skip_store = elide.is_some_and(|e| e.color.get(i).copied().unwrap_or(false));
            a.setStoreAction(if skip_store { MTLStoreAction::DontCare } else { MTLStoreAction::Store });
            let clear = c.clear.or_else(|| folded.and_then(|loads| loads.color[i]));
            let discarded = clear.is_none() && self.take_discarded_attachment(c.texture);
            match clear {
                Some(v) => {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearColor(MTLClearColor {
                        red: v[0],
                        green: v[1],
                        blue: v[2],
                        alpha: v[3],
                    });
                }
                None => a.setLoadAction(discard_dontcare_load(false, discarded)),
            }
        }
        // Indirect draws are gated first, in a compute pass of their own: the count buffer's
        // limit, a rectangle list's record, and the most a record may ask for.
        // One buffer holds them all (`encode_gates`): `gates[k]` is where draw `k`'s words are.
        // `BAREMETAL_MERGE_DRAWS`: merged runs skip the gate (merge_runs reads their records) and
        // get one compute dispatch that builds the draw table and merged `{groups,1,1}` args.
        // Sealed packets carry cloned merged pipeline variants when present, so MERGE_DRAWS can
        // run on the encode worker the same way as the ordered path.
        let (merge_roles, merge_runs) = merge_draws::plan_pass(&rp.draws);
        let mut gates: Vec<Option<usize>> = Vec::with_capacity(rp.draws.len());
        let mut records = Vec::with_capacity(rp.draws.len());
        for (i, d) in rp.draws.iter().enumerate() {
            if matches!(merge_roles.get(i), Some(merge_draws::MergeRole::Head(_) | merge_draws::MergeRole::Member)) {
                gates.push(None);
                continue;
            }
            let words = match d.call {
                DrawCall::Indexed { .. } | DrawCall::InstancedRect => 5,
                DrawCall::Arrays { .. } | DrawCall::Rects => 4,
                DrawCall::Mesh { .. } => 3,
            };
            let kind = match d.call {
                DrawCall::Rects => 1,
                DrawCall::InstancedRect => 5,
                DrawCall::Mesh { groups: [0, 1, 1] } => 4,
                DrawCall::Mesh { .. } => 2,
                _ if d.topology == Topology::Rectangles => 3,
                _ => 0,
            };
            gates.push(d.indirect.map(|record| {
                let pipe = Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize as u32;
                records.push(GateRecord { count: d.count, record, words, kind, pipe });
                (records.len() - 1) * GATE_STRIDE
            }));
        }
        let (gated, merge_scratch, gate_fence) = if records.is_empty() && merge_runs.is_empty() {
            (None, None, None)
        } else {
            let c = Encoding(cb.computeCommandEncoder().ok_or("no compute encoder")?);
            if let Some(o) = order {
                o.wait_compute(&c);
            }
            let g = if records.is_empty() {
                None
            } else {
                let g = self.encode_gates(&c, &records, set_on_queue)?;
                if self.trace_fails {
                    let at = g.contents().as_ptr() as usize;
                    let mut args = self.trace_args.borrow_mut();
                    for (draw, r) in gates.iter().enumerate().filter_map(|(k, g)| g.map(|_| k)).zip(&records) {
                        let name = format!("{} {draw}", if r.kind == 2 || r.kind == 4 { "mesh draw" } else { "draw" });
                        args.push((name, at + gates[draw].unwrap_or(0), r.words as usize));
                    }
                }
                Some(g)
            };
            let merge_scratch = self.encode_merge_runs(&c, rp, &merge_runs, set_on_queue)?;
            let gf = match order {
                Some(o) if o.single.is_some() => {
                    o.update_compute(&c);
                    None
                }
                Some(_) => {
                    let gf = self.dev.newFence();
                    if let Some(f) = &gf {
                        c.updateFence(f);
                    }
                    gf
                }
                None => None,
            };
            c.end();
            (g, merge_scratch, gf)
        };
        if let Some(dp) = &rp.depth {
            let combined = dp.texture.tex.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8;
            let single_plane_clear = folded.is_none() && rp.draws.is_empty() && combined
                && (dp.clear.is_some() != dp.clear_stencil.is_some())
                && baremetal_core::switch_on!(baremetal_core::switches::DEPTH_CLEAR_SKIP_UNUSED_PLANE);
            let depth_clear = dp.clear.or_else(|| folded.and_then(|loads| loads.depth));
            let depth_discarded = !single_plane_clear
                && depth_clear.is_none()
                && self.take_discarded_attachment(dp.texture);
            let a = desc.depthAttachment();
            if single_plane_clear && dp.clear.is_none() {
                // Leave this plane unbound so its contents remain available to later passes.
                a.setLoadAction(MTLLoadAction::DontCare);
                a.setStoreAction(MTLStoreAction::DontCare);
            } else {
                a.setTexture(Some(&dp.texture.tex));
                a.setStoreAction(if elide.is_some_and(|e| e.depth) {
                    MTLStoreAction::DontCare
                } else {
                    MTLStoreAction::Store
                });
                match depth_clear {
                    Some(v) => {
                        a.setLoadAction(MTLLoadAction::Clear);
                        a.setClearDepth(v as f64);
                    }
                    None => a.setLoadAction(discard_dontcare_load(false, depth_discarded)),
                }
            }
            // A combined depth and stencil texture is attached as both.
            if combined {
                let a = desc.stencilAttachment();
                if single_plane_clear && dp.clear_stencil.is_none() {
                    a.setLoadAction(MTLLoadAction::DontCare);
                    a.setStoreAction(MTLStoreAction::DontCare);
                } else {
                    a.setTexture(Some(&dp.texture.tex));
                    a.setStoreAction(if elide.is_some_and(|e| e.stencil) {
                        MTLStoreAction::DontCare
                    } else {
                        MTLStoreAction::Store
                    });
                    let stencil_clear = dp.clear_stencil.or_else(|| folded.and_then(|loads| loads.stencil));
                    match stencil_clear {
                        Some(v) => {
                            a.setLoadAction(MTLLoadAction::Clear);
                            a.setClearStencil(u32::from(v));
                        }
                        None => a.setLoadAction(discard_dontcare_load(false, depth_discarded)),
                    }
                }
            }
        }
        if let Some(s) = self.samples.borrow_mut().as_mut() {
            let ids = crate::pass_timing::tally(rp.draws.iter().map(|d| Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize));
            let pipes: Vec<_> = ids.into_iter().map(|(k, n)| (self.pipe_name(k), n)).collect();
            s.render(&desc, crate::pass_timing::key("render", "draws", rp.draws.len(), &pipes));
        }
        let e = Encoding(cb.renderCommandEncoderWithDescriptor(&desc).ok_or_else(|| {
            // Metal refuses an encoder whose attachments disagree (size, sample count, format
            // kind); the caller's log then says which targets the pass named.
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
                (false, DrawCall::Arrays { .. } | DrawCall::Indexed { .. } | DrawCall::Rects | DrawCall::InstancedRect) => STAGE_BIT_VERTEX,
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
        // What this encoder was last given: Metal keeps it across draws and pipeline changes.
        let mut sent = SentRender { held: Held::new(encode_dedup()), ..Default::default() };
        let mut roots = RootReplay::new();
        let mut scratch = self.encoder_scratch.borrow_mut();
        scratch.clear();
        let EncoderScratch { used, res_batch, root_scratch } = &mut *scratch;
        self.use_heaps_encoder(
            rp.draws
                .iter()
                .enumerate()
                .filter_map(|(index, d)| active_draw(d).map(|fb| (EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, index), d.heap_access, fb))),
            true,
            |slice, usage, stage_bits| {
                if let Some(ptr) = NonNull::new(slice.as_ptr().cast_mut()) {
                    let stages = render_stages(stage_bits);
                    // SAFETY: `slice` holds live non-null `MTLResource` pointers retained by `Heap`.
                    unsafe { e.useResources_count_usage_stages(ptr, slice.len(), usage, stages) };
                    for r in slice {
                        used.mark(r.as_ptr() as usize, usage.0, stages.0);
                    }
                }
            },
        );
        for (k, d) in rp.draws.iter().enumerate() {
            if matches!(merge_roles.get(k), Some(merge_draws::MergeRole::Member)) {
                continue;
            }
            let merge_head = match merge_roles.get(k) {
                Some(merge_draws::MergeRole::Head(run)) => Some(*run),
                _ => None,
            };
            // The stage that reads the draw's buffers before the pixel shader.
            let first = match (d.pipeline.mesh.is_some(), d.call) {
                (true, DrawCall::Mesh { .. }) => MTLRenderStages::Mesh,
                (false, DrawCall::Arrays { .. } | DrawCall::Indexed { .. } | DrawCall::Rects | DrawCall::InstancedRect) => MTLRenderStages::Vertex,
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| eprintln!("metal: a mesh draw of a vertex pipeline, or the reverse, is dropped"));
                    continue;
                }
            };
            if d.indirect.is_none() && empty_draw(&d.call) {
                continue;
            }
            // A pipeline runs in the kind of pass it was made for: Metal faults a pipeline with
            // target formats in a pass without attachments, and the reverse.
            if d.pipeline.targetless != targetless {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("metal: a draw whose pipeline and pass disagree about having targets is dropped"));
                continue;
            }
            let heaps = EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, k);
            if set_if_changed(&mut sent.heaps, heaps.key()) {
                self.keep_heaps_for_buffer(cb, heaps, attached_heaps)?;
            }
            if d.topology == Topology::Rectangles && !matches!(d.call, DrawCall::Arrays { .. }) {
                return Err("rectangle output expansion requires a non-indexed draw".into());
            }
            let Some(cull) = d.pipeline.cull else {
                continue;
            };
            let draw_pipe = match merge_head.and_then(|r| d.pipeline.merged().map(|m| (r, m))) {
                Some((_, m)) => &*m.pipeline,
                None => d.pipeline,
            };
            if set_if_changed(&mut sent.pso, Retained::as_ptr(&draw_pipe.pso) as *const u8 as usize) {
                e.setRenderPipelineState(&draw_pipe.pso);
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
            // Metal validation forbids passing nil to `setDepthStencilState:`: bind a default
            // state object when returning from a depth/stencil pipeline to one without (made with
            // the device, so encoding allocates none).
            let depth = match d.pipeline.depth.as_deref() {
                Some(depth) => Some(depth),
                None if sent.depth.is_some() => Some(&*self.default_depth),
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
            // The target's size bounds the scissor (Metal refuses a rectangle outside it).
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
            if set_if_changed(&mut sent.viewport, viewport) {
                e.setViewport(viewport);
            }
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
                // Nothing of the target is inside the rectangle: nothing is drawn.
                continue;
            }
            if set_if_changed(&mut sent.scissor, scissor) {
                e.setScissorRect(scissor);
            }
            // Merged run: bind title roots with the draw-table GPU address patched in, then one
            // indirect mesh draw of the merged pipeline against merge_runs' argument record.
            if let (Some(run), Some((scratch, offs)), Some(variant)) =
                (merge_head, merge_scratch.as_ref(), d.pipeline.merged())
            {
                let &(table_off, args_off) = &offs[run];
                let table_gpu = scratch.gpuAddress() + table_off as u64;
                let mesh_bytes = merge_draws::with_draw_table(&d.root.0, variant.layout.mesh_table_at, table_gpu);
                let frag_src = d.fragment_root.as_ref().map(|r| r.0.as_slice()).unwrap_or(&d.root.0);
                let frag_bytes = merge_draws::with_draw_table(frag_src, variant.layout.fragment_table_at, table_gpu);
                let merged_root = RootArgs::from_bytes(mesh_bytes);
                let merged_frag = RootArgs::from_bytes(frag_bytes);
                let merged_draw = Draw {
                    pipeline: draw_pipe,
                    topology: d.topology,
                    state: d.state,
                    root: merged_root,
                    fragment_root: Some(merged_frag),
                    object_root: d.object_root.clone(),
                    heaps: Heaps {
                        resource: d.heaps.resource,
                        sampler: d.heaps.sampler,
                    },
                    heap_access: d.heap_access,
                    resources: d.resources.clone(),
                    vertex_buffers: d.vertex_buffers.clone(),
                    index_buffer: d.index_buffer,
                    call: d.call,
                    indirect: d.indirect,
                    count: d.count,
                };
                // MERGE_DRAWS temps write ARGUMENT_BUFFER outside pass-root borrows — drop cache.
                roots.invalidate_all();
                self.bind_root_render(&e, &merged_draw, EncoderHeaps::for_command::<SEALED>(&merged_draw.heaps, sealed, k), &mut sent, used, None, root_scratch);
                let producer = producer_stages(draw_pipe.mesh.as_ref());
                let r = ProtocolObject::from_ref(&**scratch);
                let stages = producer | MTLRenderStages::Fragment;
                let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                if used.request(ptr, MTLResourceUsage::Read.0, stages.0) {
                    self.count(|c| c.use_resource += 1);
                    e.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
                }
                let draw_usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
                res_batch.clear();
                for b in d.resources.iter().filter(|b| self.needs_use(b, set_on_queue)) {
                    let res = ProtocolObject::from_ref(&*b.buf);
                    let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
                    if used.request(ptr, draw_usage.0, stages.0) {
                        res_batch.push(NonNull::from(res));
                    }
                }
                if !res_batch.is_empty() {
                    self.count(|c| c.use_resource += res_batch.len() as u64);
                    // SAFETY: `res_batch` holds live `MTLResource` pointers retained by `d.resources`.
                    unsafe {
                        e.useResources_count_usage_stages(
                            NonNull::new(res_batch.as_ptr().cast_mut()).unwrap(),
                            res_batch.len(),
                            draw_usage,
                            stages,
                        );
                    }
                }
                let m = draw_pipe.mesh.as_ref().expect("merged mesh pipeline");
                // SAFETY: merge_runs wrote a live 12-byte {groups,1,1} record at args_off.
                unsafe {
                    e.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                        &**scratch, args_off, m.object_threads, m.threads);
                }
                frame_time::count(Metric::Draws, 1);
                continue;
            }
            self.bind_root_render(&e, d, heaps, &mut sent, used, Some(&mut roots), root_scratch);
            let producer = producer_stages(d.pipeline.mesh.as_ref());
            let draw_usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
            let draw_stages = producer | MTLRenderStages::Fragment;
            res_batch.clear();
            for b in d.resources.iter().filter(|b| self.needs_use(b, set_on_queue)) {
                let res = ProtocolObject::from_ref(&*b.buf);
                let ptr = (res as *const ProtocolObject<dyn MTLResource>) as usize;
                if used.request(ptr, draw_usage.0, draw_stages.0) {
                    res_batch.push(NonNull::from(res));
                }
            }
            if !res_batch.is_empty() {
                self.count(|c| c.use_resource += res_batch.len() as u64);
                // SAFETY: `res_batch` holds live `MTLResource` pointers retained by `d.resources`.
                unsafe {
                    e.useResources_count_usage_stages(
                        NonNull::new(res_batch.as_ptr().cast_mut()).unwrap(),
                        res_batch.len(),
                        draw_usage,
                        draw_stages,
                    );
                }
            }
            if let (DrawCall::Mesh { groups }, Some(m)) = (d.call, &d.pipeline.mesh) {
                // Native DX mesh/AS grids are supplied by these Metal commands. Runtime slots
                // 4/5 hold vertex draw / geometry-tessellation emulation parameters, not this
                // 12-byte dispatch grid. Root arguments for mesh/object/fragment stay at slot 2.
                let indirect = d.indirect.map(|(ab, title)| {
                    if self.needs_use(ab, set_on_queue) {
                        let r = ProtocolObject::from_ref(&*ab.buf);
                        let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                        if used.request(ptr, MTLResourceUsage::Read.0, producer.0) {
                            self.count(|c| c.use_resource += 1);
                            e.useResource_usage_stages(r, MTLResourceUsage::Read, producer);
                        }
                    }
                    match (&gated, gates[k]) {
                        (Some(g), Some(at)) => (&**g, at),
                        _ => (&*ab.buf, title as usize - ab.base as usize),
                    }
                });
                // A split mesh program draws once per pass, the further passes with their own
                // state and everything else as it is set: the same groups, arguments and targets.
                for pass in std::iter::once(None).chain(m.more.iter().map(Some)) {
                    if let Some(state) = pass {
                        e.setRenderPipelineState(state);
                        sent.pso = None;
                    }
                    match indirect {
                        // SAFETY: the caller resolved the complete 12-byte record in this live buffer.
                        Some((args, at)) => unsafe {
                            e.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                                args, at, m.object_threads, m.threads);
                        },
                        None => e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(size3(groups), m.object_threads, m.threads),
                    }
                    frame_time::count(Metric::Draws, 1);
                }
                continue;
            }
            for &(slot, b, title) in &d.vertex_buffers {
                let off = title as usize - b.base as usize;
                if sent.vertex_changed(slot, (Retained::as_ptr(&b.buf) as *const u8 as usize, off)) {
                    // SAFETY: the buffer is live and `off` is inside it.
                    unsafe {
                        e.setVertexBuffer_offset_atIndex(Some(&b.buf), off, VERTEX_BUFFERS + slot)
                    };
                }
                if self.needs_use(b, set_on_queue) {
                    let r = ProtocolObject::from_ref(&*b.buf);
                    let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                    if used.request(ptr, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0) {
                        self.count(|c| c.use_resource += 1);
                        e.useResource_usage_stages(r, MTLResourceUsage::Read, MTLRenderStages::Vertex);
                    }
                }
            }
            let prim = match d.topology {
                Topology::Triangles | Topology::Rectangles => MTLPrimitiveType::Triangle,
                Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
                Topology::Lines => MTLPrimitiveType::Line,
                Topology::LineStrip => MTLPrimitiveType::LineStrip,
                Topology::Points => MTLPrimitiveType::Point,
            };
            // What `IRRuntimeDrawPrimitives` / `IRRuntimeDrawIndexedPrimitives` do: draw arguments
            // (`IRRuntimeDrawParams`, 5 words) at slot 4 and the index type at slot 5 (0 = not indexed,
            // else Metal's index type + 1), then the draw itself.
            if let Some((ab, title)) = d.indirect {
                // What the converter runtime's indirect `IRRuntimeDraw(Indexed)Primitives` do: the
                // argument record itself is the shader's draw arguments (D3D12's records are
                // `IRRuntimeDraw(Indexed)Argument`s and Metal's indirect ones, word for word).
                if self.needs_use(ab, set_on_queue) {
                    let r = ProtocolObject::from_ref(&*ab.buf);
                    let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                    if used.request(ptr, MTLResourceUsage::Read.0, first.0) {
                        self.count(|c| c.use_resource += 1);
                        e.useResource_usage_stages(r, MTLResourceUsage::Read, first);
                    }
                }
                // A counted record is read from its gate's buffer.
                let (args, at) = match (&gated, gates[k]) {
                    (Some(g), Some(at)) => (&**g, at),
                    _ => (&*ab.buf, title as usize - ab.base as usize),
                };
                // SAFETY: the record is inside the live buffer (the caller resolved it).
                unsafe { e.setVertexBuffer_offset_atIndex(Some(args), at, DRAW_ARGUMENTS) };
                match (d.call, d.index_buffer) {
                    (DrawCall::Mesh { .. }, _) => unreachable!("mesh handled above"),
                    (DrawCall::Arrays { .. } | DrawCall::Rects | DrawCall::InstancedRect, _) => {
                        set_index_type(&e, &mut sent, 0);
                        // SAFETY: as above.
                        unsafe { e.drawPrimitives_indirectBuffer_indirectBufferOffset(prim, args, at) };
                    }
                    (DrawCall::Indexed { wide, .. }, Some((b, title))) => {
                        set_index_type(&e, &mut sent, if wide { 2 } else { 1 });
                        if self.needs_use(b, set_on_queue) {
                            let r = ProtocolObject::from_ref(&*b.buf);
                            let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                            if used.request(ptr, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0) {
                                self.count(|c| c.use_resource += 1);
                                e.useResource_usage_stages(r, MTLResourceUsage::Read, MTLRenderStages::Vertex);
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
                    let Some(args) = (if d.topology == Topology::Rectangles { rectangle_arguments(args) } else { Some(args) }) else {
                        continue;
                    };
                    let [vertex_count, instance_count, first_vertex, first_instance] = args;
                    if vertex_count == 0 { continue; }
                    dp[..4].copy_from_slice(&args);
                    ib = 0;
                    set_draw_bytes(&e, &mut sent, &dp, ib);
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
                }
                DrawCall::Rects | DrawCall::InstancedRect => unreachable!("an indirect-only call, and so empty here"),
                DrawCall::Indexed {
                    index_count,
                    instance_count,
                    first_index,
                    base_vertex,
                    first_instance,
                    wide,
                } => {
                    // A draw that names no index buffer is dropped, not the pass.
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
                    set_draw_bytes(&e, &mut sent, &dp, ib);
                    if self.needs_use(b, set_on_queue) {
                        let r = ProtocolObject::from_ref(&*b.buf);
                        let ptr = (r as *const ProtocolObject<dyn MTLResource>) as usize;
                        if used.request(ptr, MTLResourceUsage::Read.0, MTLRenderStages::Vertex.0) {
                            self.count(|c| c.use_resource += 1);
                            e.useResource_usage_stages(r, MTLResourceUsage::Read, MTLRenderStages::Vertex);
                        }
                    }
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
                }
            }
            frame_time::count(Metric::Draws, 1);
        }
        if let Some(o) = order {
            o.update_render(&e);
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

fn producer_stages(mesh: Option<&MeshDispatch>) -> MTLRenderStages {
    match mesh {
        None => MTLRenderStages::Vertex,
        Some(m) if m.object => MTLRenderStages::Object | MTLRenderStages::Mesh,
        Some(_) => MTLRenderStages::Mesh,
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
        // The blend description's AlphaToCoverageEnable, carried by the backend's `Raster` (#397).
        pd.setAlphaToCoverageEnabled(d.raster.alpha_to_coverage);
        // The mesh output footprint goes with a failure: it says how near Metal's limit the
        // programs are that its compiler fails on.
        let key = mesh_crash_key(d, ms, |stages| self.msc.pipeline_target_key(stages));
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
        crate::disk::remember_crash_in(dir.path(), mesh_crash_key(&d, &later, |_| None).as_bytes());

        let stages = select_render_stages::<()>(&d, |_| None, |key| crate::disk::crashed_in(dir.path(), key), || {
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
        let key = mesh_crash_key(&d, &mesh, |_| None);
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

        assert!(matches!(select_render_stages(&d, |_| None, crashed, identify), Ok(RenderStages::Mesh(_))));
        assert!(identified.replace(false));

        crate::disk::remember_crash_in(dir.path(), key.as_bytes());
        let stages = select_render_stages(&d, |_| None, crashed, identify);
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
        assert!(matches!(select_render_stages(&d, |_| None, crashed, identify), Ok(RenderStages::Mesh(_))));

        let mesh = d.mesh.as_ref().unwrap();
        let later = MeshPipelineDesc { mesh: &passes[0], more: &[], ..*mesh };
        let later_key = mesh_crash_key(&d, &later, |_| None);
        crate::disk::remember_crash_in(dir.path(), later_key.as_bytes());
        assert!(crashed(later_key.as_bytes()));

        let first_only = split_mesh_desc(&[]);
        assert!(matches!(select_render_stages(&first_only, |_| None, crashed, identify), Ok(RenderStages::Mesh(_))));

        let other_passes = [b"different secondary mesh".to_vec()];
        let other = split_mesh_desc(&other_passes);
        assert!(matches!(select_render_stages(&other, |_| None, crashed, identify), Ok(RenderStages::Mesh(_))));
    }

    #[test]
    fn ordinary_vertex_and_single_mesh_use_their_existing_markers() {
        let dir = tempfile::tempdir().unwrap();
        let d = split_mesh_desc(&[]);
        let vertex = RenderPipelineDesc { vs: d.mesh.as_ref().unwrap().mesh, ps: d.ps, ..Default::default() };
        let crashed = |key: &[u8]| crate::disk::crashed_in(dir.path(), key);
        let unexpected_stage = || -> Result<(i32, ()), String> { panic!("vertex stage identification must not run") };

        assert!(matches!(select_render_stages(&d, |_| None, crashed, unexpected_stage), Ok(RenderStages::Mesh(_))));
        crate::disk::remember_crash_in(dir.path(), mesh_crash_key(&d, d.mesh.as_ref().unwrap(), |_| None).as_bytes());
        assert_eq!(select_render_stages(&d, |_| None, crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));

        assert!(matches!(select_render_stages(&vertex, |_| None, crashed, || Ok((0, ()))), Ok(RenderStages::Vertex(()))));
        crate::disk::remember_crash_in(dir.path(), crash_key(&vertex, |_| None).as_bytes());
        assert_eq!(select_render_stages(&vertex, |_| None, crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));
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
        assert_eq!(crash_key(&vertex, |_| None), crate::disk::key(&[b"vertex", b"pixel"]));
        crate::disk::remember_crash_in(dir.path(), crash_key(&vertex, |_| apple9.map(Into::into)).as_bytes());
        assert_eq!(select_render_stages(&vertex, |_| apple9.map(Into::into), crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));
        assert!(matches!(
            select_render_stages(&vertex, |_| apple10.map(Into::into), crashed, || Ok((0, ()))),
            Ok(RenderStages::Vertex(()))
        ));

        let mesh = split_mesh_desc(&[]);
        assert_eq!(crash_key(&mesh, |_| None), crate::disk::key(&[b"primary mesh", b"amplification", b"pixel"]));
        crate::disk::remember_crash_in(dir.path(), crash_key(&mesh, |_| apple9.map(Into::into)).as_bytes());
        assert_eq!(select_render_stages(&mesh, |_| apple9.map(Into::into), crashed, unexpected_stage).err().as_deref(), Some(CRASH_REFUSAL));
        assert!(matches!(
            select_render_stages(&mesh, |_| apple10.map(Into::into), crashed, unexpected_stage),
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
            (OwnedDesc::of(&d), render_key(&d), crash_key(&d, |_| None))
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
        assert_eq!(crash_key(&d, |_| None), crash);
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
        let (key, crash) = (render_key(&d), crash_key(&d, |_| None));
        d.mesh.as_mut().unwrap().mesh = &[2, 1];
        assert_ne!(render_key(&d), key);
        assert_ne!(crash_key(&d, |_| None), crash);
        d.mesh.as_mut().unwrap().mesh = &[1, 2];
        // A further pass is part of the pipeline; each pass is compiled, and a compiler crash
        // on it remembered, by itself.
        let passes = [vec![9u8]];
        d.mesh.as_mut().unwrap().more = &passes;
        assert_ne!(render_key(&d), key);
        assert_eq!(crash_key(&d, |_| None), crash);
        assert_eq!(OwnedDesc::of(&d).desc().mesh.unwrap().more, &passes[..]);
        d.mesh.as_mut().unwrap().more = &[];
        d.mesh.as_mut().unwrap().amplification = Some(&[4, 3]);
        assert_ne!(render_key(&d), key);
        assert_ne!(crash_key(&d, |_| None), crash);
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
            stencil: false,
            targetless: false,
            mesh: None,
            object_static: None,
            vs_static: None,
            ps_static: None,
            uses_hw_rt: false,
            tlas_root_offset: None,
            merged: std::cell::OnceCell::new(),
        }
    }

    fn triangle_pass<'a>(target: &'a Texture, depth: Option<&'a Texture>, clear: Option<[f64; 4]>, draws: &[(&'a RenderPipeline, DrawState)]) -> RenderPass<'a, Metal> {
        RenderPass {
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
        }
    }

    /// Draws one pass of `draws` (each a full-viewport triangle) into `target`, and `depth`
    /// cleared to 1.
    fn draw_triangles(metal: &Metal, target: &Texture, depth: Option<&Texture>, clear: Option<[f64; 4]>, draws: &[(&RenderPipeline, DrawState)]) {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let passes = [Pass::Render(triangle_pass(target, depth, clear, draws))];
        metal.submit_passes(&queue, &PassSubmission {
            passes: &passes,
            waits: &[],
            signals: &[(&fence, 1)],
        }).expect("draw green triangles");
        assert!(metal.wait(&fence, 1, 2000), "draw did not complete");
    }

    #[test]
    fn folding_consecutive_render_clears_preserves_color_and_depth() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let mut metal = Metal::new().expect("Metal device").with_pass_timing();
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let pipeline = green_pipeline(&metal, true, Some(MTLCompareFunction::Less));
        let texture = |format| {
            let mut desc = TextureDesc::d2(format, 16, 16);
            desc.render_target = true;
            metal.create_texture(&desc).unwrap()
        };
        let color = texture(Format::Rgba8Unorm);
        let depth = texture(Format::D32Float);
        let mut seed = triangle_pass(&color, Some(&depth), Some([0.0, 0.0, 1.0, 1.0]), &[]);
        seed.depth.as_mut().unwrap().clear = Some(0.0);
        let first_color = triangle_pass(&color, None, Some([1.0, 1.0, 0.0, 1.0]), &[]);
        let mut clear_color = triangle_pass(&color, None, Some([1.0, 0.0, 0.0, 1.0]), &[]);
        clear_color.barrier_before = false;
        let mut clear_depth = triangle_pass(&color, Some(&depth), None, &[]);
        clear_depth.color.clear();
        clear_depth.barrier_before = false;
        let state = DrawState { scissor: Some([0, 0, 8, 16]), ..Default::default() };
        let mut draw = triangle_pass(&color, Some(&depth), None, &[(&pipeline, state)]);
        draw.depth.as_mut().unwrap().clear = None;
        assert!(clear_fold::loads([&clear_color, &clear_depth], &draw).is_none(), "honor a recorded barrier");
        draw.barrier_before = false;
        assert!(clear_fold::loads([&clear_color, &clear_depth], &draw).is_some());
        let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
        metal.write_texture(&heap, 0, &color, 0.0);
        let ranges = [crate::backend::HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }];
        draw.draws[0].heaps.resource = Some(&heap);
        draw.draws[0].heap_access = HeapAccess {
            all_stages: 0,
            all_writes: false,
            ranges: &ranges,
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures: true,
            has_root_buffers: true,
        };
        assert!(clear_fold::loads([&clear_color, &clear_depth], &draw).is_none(), "a shader can read the cleared attachment");
        draw.draws[0].heaps.resource = None;
        draw.draws[0].heap_access = HeapAccess::default();
        let passes = [
            Pass::Render(seed),
            Pass::Render(first_color),
            Pass::Render(clear_color),
            Pass::Render(clear_depth),
            Pass::Render(draw),
        ];
        assert!(clear_fold::next_draw(&passes).is_none(), "a barrier cuts the clear run");
        assert_eq!(clear_fold::next_draw(&passes[1..]).map(|(next, _, _)| next), Some(3));
        let mut images = [[0u8; 16 * 16 * 4]; 2];
        let mut clears_before_fold = 0u64;
        for (i, pixels) in images.iter_mut().enumerate() {
            metal.fold_render_clears = i > 0;
            let value = i as u64 + 1;
            metal.submit_passes(&queue, &PassSubmission {
                waits: &[], passes: &passes, signals: &[(&fence, value)],
            }).unwrap();
            assert!(metal.wait(&fence, value, 2000));
            if let Some(timing) = &metal.pass_timing {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                let keys = loop {
                    let (keys, buffers) = timing.snapshot();
                    if buffers == value {
                        break keys;
                    }
                    assert!(std::time::Instant::now() < deadline, "missing timestamps for submission {value}");
                    std::thread::sleep(std::time::Duration::from_millis(10));
                };
                let clears = keys.iter().find(|(key, _, _)| key == "render 0 draws").map(|(_, n, _)| *n).unwrap_or(0);
                if i == 0 {
                    assert!(clears >= 3, "unfolded clears sampled ({clears})");
                    clears_before_fold = clears;
                } else {
                    assert_eq!(clears, clears_before_fold + 1, "folded submission must add only its seed clear");
                }
            }
            metal.read_texture(&color, 0, 0, pixels, 16 * 4, 0);
        }
        assert_eq!(images[0], images[1]);
        for (i, pixel) in images[1].as_chunks::<4>().0.iter().enumerate() {
            let expected = if i % 16 < 8 { [0, 255, 0, 255] } else { [255, 0, 0, 255] };
            assert_eq!(*pixel, expected);
        }
    }

    #[test]
    fn folding_render_clears_works_inside_a_passes_per_buffer_piece() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let mut metal = Metal::new().expect("Metal device").with_pass_timing().with_passes_per_buffer(8);
        metal.fold_render_clears = true;
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let pipeline = green_pipeline(&metal, true, None);
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        desc.render_target = true;
        let color = metal.create_texture(&desc).unwrap();
        let mut clear = triangle_pass(&color, None, Some([1.0, 0.0, 0.0, 1.0]), &[]);
        clear.barrier_before = false;
        let mut draw = triangle_pass(&color, None, None, &[(&pipeline, DrawState::default())]);
        draw.barrier_before = false;
        let passes = [Pass::Render(clear), Pass::Render(draw)];
        assert_eq!(clear_fold::next_draw(&passes).map(|(n, _, _)| n), Some(1));
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 2000));
        if let Some(timing) = &metal.pass_timing {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let keys = loop {
                let (keys, buffers) = timing.snapshot();
                if buffers == 1 {
                    break keys;
                }
                assert!(std::time::Instant::now() < deadline, "missing timestamps");
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            let clear_only = keys.iter().find(|(key, _, _)| key == "render 0 draws").map(|(_, n, _)| *n).unwrap_or(0);
            assert_eq!(clear_only, 0, "clear must fold into the draw inside the piece");
        }
        let mut pixels = [0u8; 16 * 16 * 4];
        metal.read_texture(&color, 0, 0, &mut pixels, 16 * 4, 0);
        assert!(pixels.as_chunks::<4>().0.iter().any(|p| *p == [0, 255, 0, 255]));
    }

    #[test]
    fn store_elide_marks_attachment_cleared_by_the_next_pass() {
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let color = metal.create_texture(&desc).unwrap();
        let other = metal.create_texture(&desc).unwrap();
        let draw = triangle_pass(&color, None, None, &[]);
        let clear = triangle_pass(&color, None, Some([0.0; 4]), &[]);
        let unrelated = triangle_pass(&other, None, Some([1.0; 4]), &[]);
        let plan = store_elide::plan(&[
            Pass::Render(draw),
            Pass::Render(clear),
            Pass::Render(unrelated),
        ]);
        assert!(plan[0].color[0], "next pass clears this colour");
        assert!(!plan[1].color[0], "next clear is a different target");
        assert!(!plan[2].color[0], "last pass has no follower");
    }

    #[test]
    fn discard_dontcare_load_picks_dontcare_only_when_discarded_without_clear() {
        assert_eq!(discard_dontcare_load(true, true), MTLLoadAction::Clear);
        assert_eq!(discard_dontcare_load(true, false), MTLLoadAction::Clear);
        assert_eq!(discard_dontcare_load(false, true), MTLLoadAction::DontCare);
        assert_eq!(discard_dontcare_load(false, false), MTLLoadAction::Load);
    }

    #[test]
    fn discard_dontcare_marks_color_and_depth_until_taken() {
        DISCARD_DONTCARE_TEST.with(|mode| mode.set(Some(true)));
        let metal = Metal::new().expect("Metal device");
        let mut color_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        color_desc.render_target = true;
        let color = metal.create_texture(&color_desc).unwrap();
        let mut depth_desc = TextureDesc::d2(Format::D32Float, 4, 4);
        depth_desc.render_target = true;
        let depth = metal.create_texture(&depth_desc).unwrap();
        metal.note_discarded_attachment(&color);
        metal.note_discarded_attachment(&depth);
        assert!(metal.take_discarded_attachment(&color));
        assert!(!metal.take_discarded_attachment(&color), "mark is consumed");
        assert!(metal.take_discarded_attachment(&depth));
        assert!(!metal.take_discarded_attachment(&depth));
        DISCARD_DONTCARE_TEST.with(|mode| mode.set(None));
    }

    #[test]
    fn discard_dontcare_keeps_load_when_gate_is_off() {
        DISCARD_DONTCARE_TEST.with(|mode| mode.set(Some(false)));
        let metal = Metal::new().expect("Metal device");
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        desc.render_target = true;
        let color = metal.create_texture(&desc).unwrap();
        metal.note_discarded_attachment(&color);
        assert!(!metal.take_discarded_attachment(&color));
        assert_eq!(discard_dontcare_load(false, false), MTLLoadAction::Load);
        DISCARD_DONTCARE_TEST.with(|mode| mode.set(None));
    }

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
            metal.create_texture_view(t, &ViewDesc {
                format: Format::Rgba8Unorm,
                dim: None,
                mips: (mip, 1),
                slices: (slice, 1),
                swizzle: ViewDesc::IDENTITY,
            }).unwrap()
        };
        let (a, b) = (view(&texture, 0, 1), view(&texture, 0, 1));
        assert!(metal.same_attachment(&a, &b), "one level and slice through two views");
        assert!(metal.same_attachment(&a, &a));
        assert!(!metal.same_attachment(&a, &view(&texture, 1, 1)), "another level");
        assert!(!metal.same_attachment(&a, &view(&texture, 0, 0)), "another slice");
        assert!(!metal.same_attachment(&a, &view(&other, 0, 1)), "another texture");
        assert!(!metal.same_attachment(&texture, &other));
        let mut plain = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        plain.render_target = true;
        let root = metal.create_texture(&plain).unwrap();
        let root_view = metal.create_texture_view(&root, &ViewDesc {
            format: Format::Rgba8Unorm,
            dim: None,
            mips: (0, 1),
            slices: (0, 1),
            swizzle: ViewDesc::IDENTITY,
        }).unwrap();
        assert!(metal.same_attachment(&root, &root_view), "root and view of mip0/slice0");
        assert!(!metal.same_attachment(&texture, &view(&texture, 0, 0)), "full array root vs one slice");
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

    /// A mesh program converted from the vertex slot leaves `desc.mesh` empty, yet it is a mesh
    /// pipeline: it must not be counted as made for a pass without attachments (#528).
    #[test]
    fn a_mesh_stage_is_never_targetless() {
        assert!(is_targetless(false, true, true));
        assert!(!is_targetless(true, true, true), "a mesh stage, however it arrived, has targets");
        assert!(!is_targetless(false, false, true));
        assert!(!is_targetless(false, true, false));
    }

    /// Metal returning no depth-stencil state is an error of the pipeline that needs one, not a
    /// host panic (#501).
    #[test]
    fn a_refused_depth_state_fails_the_pipeline() {
        let metal = Metal::new().expect("Metal device");
        let pso = green_pipeline(&metal, true, None).pso;
        let desc = RenderPipelineDesc { depth: Some(Format::D32Float), depth_test: Some((true, Compare::Less)), ..Default::default() };
        REFUSE_DEPTH_STATE.with(|r| r.set(true));
        let made = metal.finish_render(&desc, pso.clone(), None);
        REFUSE_DEPTH_STATE.with(|r| r.set(false));
        assert!(made.is_err(), "a pipeline without its depth state must not be made");
        assert!(metal.finish_render(&desc, pso, None).unwrap().depth.is_some());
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

    #[test]
    fn used_resources_deduplicates_subset_and_upgrades_superset() {
        let mut used = UsedResources::default();
        let read = MTLResourceUsage::Read.0;
        let rw = (MTLResourceUsage::Read | MTLResourceUsage::Write).0;
        let vs = MTLRenderStages::Vertex.0;
        let fs = MTLRenderStages::Fragment.0;

        assert_eq!(used.need(0x1000, read, vs), Some((read, vs)));
        assert_eq!(used.need(0x1000, read, vs), None, "identical call is skipped");
        assert_eq!(used.need(0x1000, rw, vs), Some((rw, vs)), "write upgrades usage");
        assert_eq!(used.need(0x1000, read, vs), None, "subset usage is skipped");
        assert_eq!(used.need(0x1000, read, fs), Some((rw, vs | fs)), "new stage upgrades stages");
        assert_eq!(used.need(0x1000, rw, vs | fs), None, "covered union is skipped");
        assert_eq!(used.need(0x2000, rw, 0), Some((rw, 0)), "distinct resource is tracked independently");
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
mod rr_frag_wait_tests {
    use super::*;
    use crate::backend::{HeapAccess, HeapRange, STAGE_FIRST, STAGE_FRAGMENT};
    use objc2_foundation::NSString;

    fn vert_mesh_obj() -> MTLRenderStages {
        MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh
    }

    fn frag_only_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            has_root_buffers: false,
        }
    }

    fn stub_pipeline(metal: &Metal) -> RenderPipeline {
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 v(uint i [[vertex_id]]) {
                return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
            }
            fragment float4 f() { return float4(0.0, 1.0, 0.0, 1.0); }
        "#,
                ),
                None,
            )
            .expect("compile stub shaders");
        let desc = MTLRenderPipelineDescriptor::new();
        let vertex = library.newFunctionWithName(&NSString::from_str("v")).unwrap();
        let fragment = library.newFunctionWithName(&NSString::from_str("f")).unwrap();
        desc.setVertexFunction(Some(&vertex));
        desc.setFragmentFunction(Some(&fragment));
        // SAFETY: colour attachment 0 exists on a fresh descriptor.
        unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        RenderPipeline {
            pso: metal.dev.newRenderPipelineStateWithDescriptor_error(&desc).unwrap(),
            depth: None,
            cull: Some(MTLCullMode::None),
            raster: Raster::default(),
            stencil: false,
            targetless: false,
            mesh: None,
            object_static: None,
            vs_static: None,
            ps_static: None,
            uses_hw_rt: false,
            tlas_root_offset: None,
            merged: std::cell::OnceCell::new(),
        }
    }

    fn sample_draw<'a>(
        pipeline: &'a RenderPipeline,
        buf: Option<&'a Buffer>,
        access: HeapAccess<'a>,
        indirect: bool,
    ) -> Draw<'a, Metal> {
        Draw {
            pipeline,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access: access,
            resources: vec![],
            vertex_buffers: vec![],
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: indirect.then(|| (buf.expect("indirect needs a buffer"), std::ptr::null())),
            count: None,
        }
    }

    #[test]
    fn rr_frag_wait_render_after_render_fragment_only_reads_choose_fragment_when_enabled() {
        let m = Metal::new().unwrap();
        let pipe = stub_pipeline(&m);
        let d = sample_draw(&pipe, None, frag_only_access(), false);
        assert!(!draw_blocks_rr_frag_wait(&d));
        assert!(render_allows_rr_frag_wait(&RenderPass {
            color: vec![],
            depth: None,
            draws: vec![d],
            barrier_before: false,
        }));
        assert_eq!(rr_frag_wait_stages(true, true, true), MTLRenderStages::Fragment);
    }

    #[test]
    fn rr_frag_wait_render_after_compute_or_indirect_or_vertex_heap_stays_vertex_stages() {
        assert_eq!(
            rr_frag_wait_stages(true, false, true),
            vert_mesh_obj(),
            "render-after-compute/blit signal stays at vertex/object/mesh"
        );
        let m = Metal::new().unwrap();
        let pipe = stub_pipeline(&m);
        let region = crate::mem::Region::new(256, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let indirect = sample_draw(&pipe, Some(&buf), frag_only_access(), true);
        assert!(draw_blocks_rr_frag_wait(&indirect));
        assert_eq!(
            rr_frag_wait_stages(true, true, !draw_blocks_rr_frag_wait(&indirect)),
            vert_mesh_obj()
        );
        let vert_range = [HeapRange {
            start: 0,
            end: 4,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }];
        let vertex_heap = sample_draw(
            &pipe,
            None,
            HeapAccess {
                all_stages: 0,
                all_writes: false,
                ranges: &vert_range,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: false,
                has_root_buffers: false,
            },
            false,
        );
        assert!(draw_blocks_rr_frag_wait(&vertex_heap));
        let unbounded_first = sample_draw(
            &pipe,
            None,
            HeapAccess {
                all_stages: STAGE_FIRST | STAGE_FRAGMENT,
                all_writes: true,
                ranges: &[],
                ranges_complete: false,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                has_root_buffers: true,
            },
            false,
        );
        assert!(draw_blocks_rr_frag_wait(&unbounded_first));
    }

    #[test]
    fn rr_frag_wait_default_off_always_keeps_vertex_object_mesh() {
        assert_eq!(rr_frag_wait_stages(false, true, true), vert_mesh_obj());
        assert_eq!(rr_frag_wait_stages(false, false, false), vert_mesh_obj());
    }

    #[test]
    fn rr_frag_wait_barrier_tracks_prev_wave_render_only() {
        let m = Metal::new().unwrap();
        let order = Order::new(&m.dev, true);
        order.curr_wave.borrow_mut().push(m.dev.newFence().unwrap());
        assert!(order.curr_wave_render_only.get());
        assert!(order.barrier());
        assert!(order.prev_wave_render_only.get());
        assert!(order.curr_wave_render_only.get());

        order.curr_wave.borrow_mut().push(m.dev.newFence().unwrap());
        order.mark_wave_non_render();
        assert!(order.barrier());
        assert!(!order.prev_wave_render_only.get());
        assert_eq!(order.render_wait_stages(true), vert_mesh_obj());

        order.curr_wave.borrow_mut().push(m.dev.newFence().unwrap());
        assert!(order.barrier());
        assert!(order.prev_wave_render_only.get());
        let stages = order.render_wait_stages(true);
        if rr_frag_wait_enabled() {
            assert_eq!(stages, MTLRenderStages::Fragment);
        } else {
            assert_eq!(stages, vert_mesh_obj());
        }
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

    #[test]
    fn isolated_clears_publish_their_fences_to_the_next_wave() {
        let m = Metal::new().unwrap();
        let target = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let clear = Pass::Render(RenderPass {
            color: vec![ColorTarget { texture: &target, clear: Some([0.0; 4]) }],
            depth: None,
            draws: vec![],
            barrier_before: false,
        });
        assert!(isolates_clear_blit_wave(&clear));
        assert!(isolates_clear_blit_wave(&Pass::Blit(vec![])));
        assert!(!isolates_clear_blit_wave(&Pass::Compute(&[])));
        let order = Order::new(&m.dev, true);
        let fence = m.dev.newFence().unwrap();
        let ptr = Retained::as_ptr(&fence);
        order.curr_wave.borrow_mut().push(fence);
        order.barrier();
        assert!(order.prev_wave.borrow().iter().any(|f| Retained::as_ptr(f) == ptr));
        assert!(order.curr_wave.borrow().is_empty());
        assert!(order.prev_wave_render_only.get());
        assert!(order.curr_wave_render_only.get());
    }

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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed); // as with the pool's residency set: the order event is in play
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
        assert_eq!(q.2.signaledValue(), q.3.load(std::sync::atomic::Ordering::Relaxed), "the order event reached what the submission owes");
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed);
        let fence = m.create_fence(0).unwrap();
        let passes: Vec<_> = (0..8u8)
            .map(|n| Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(usize::from(n) * 8)), len: 8, value: n + 1 }]))
            .collect();
        let order = q.3.load(std::sync::atomic::Ordering::Relaxed);
        FAIL_PIECE_EVENT.with(|f| f.set(true));
        let failed = m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&fence, 1)] });
        let failed = failed.unwrap_err();
        assert!(!failed.committed);
        assert_eq!(q.3.load(std::sync::atomic::Ordering::Relaxed), order, "the queue's order value moved for a submission that never committed");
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed); // as with the pool's residency set: the order event is in play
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
        let value = q.3.load(std::sync::atomic::Ordering::Relaxed);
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed); // as with the pool's residency set: the order event is in play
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
        let value = q.3.load(std::sync::atomic::Ordering::Relaxed);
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed);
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed);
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
            q.1.store(false, std::sync::atomic::Ordering::Relaxed); // no residency sets: only Metal's hazard tracking orders the queue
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed); // as with the pool's residency set: the order event is in play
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

    /// A command buffer counts as done (`work_done`, which frees pool memory and spans) only once
    /// its completion handler has written what it owes into title memory. The handler is held
    /// before it pays; a dropped piece's fills must not be missing when `work_done` turns true.
    #[test]
    fn work_is_done_only_after_the_completion_handler_has_written_title_memory() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_passes_per_buffer(4);
        let region = Region::new(page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.store(true, std::sync::atomic::Ordering::Relaxed);
        let fence = m.create_fence(0).unwrap();
        let passes: Vec<_> = (0..8u8)
            .map(|n| Pass::Blit(vec![BlitOp::Fill { dst: (&buf, at(usize::from(n) * 8)), len: 8, value: n + 1 }]))
            .collect();
        PAUSE_BEFORE_PAYING_MS.store(150, std::sync::atomic::Ordering::Relaxed);
        DROP_PIECE.with(|d| d.set(Some(1)));
        let signals = [(&fence, 1)];
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }).unwrap();
        DROP_PIECE.with(|d| d.set(None));
        // The dropped piece's fills are paid on the CPU in its completion handler, which is held.
        // The later piece waits for the dropped one's release, so it stays in flight until then:
        // one flight left means the dropped piece has been reported done.
        let start = std::time::Instant::now();
        while flights().len() > 1 && start.elapsed().as_secs() < 5 {
            std::hint::spin_loop();
        }
        // SAFETY: inside the region.
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, 4 * 8) }.to_vec();
        PAUSE_BEFORE_PAYING_MS.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(m.wait(&fence, 1, 5000), "the later piece did not run");
        for n in 0..4 {
            assert_eq!(&bytes[n * 8..][..8], &[n as u8 + 1; 8], "pass {n} unwritten when the piece counted as done");
        }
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
        q.1.store(true, std::sync::atomic::Ordering::Relaxed); // as with the pool's residency set: the order event is in play
        let fence = m.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![
            BlitOp::Fill { dst: (&buf, at(64) as *const u8), len: 8, value: 0xAB },
            BlitOp::Copy { src: (&buf, at(0) as *const u8), dst: (&buf, at(256) as *const u8), len: 16 },
        ])];
        let (s5, s7, s9) = ([(&fence, 5)], [(&fence, 7)], [(&fence, 9)]);
        let sub = |signals| PassSubmission { waits: &[], passes: &passes, signals };
        // The recovery a submission signalling the fence to 7 would owe, built as `submit_passes` does.
        q.3.store(3, std::sync::atomic::Ordering::Relaxed);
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
        let owed = std::sync::Arc::new(Owed::of(vec![], &[], 0));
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
        let owed = m.commit_piece(&q, &cb, std::sync::Arc::new(Owed::of(vec![], &[], 0)), 1, None, false);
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
        flights().push_back(Flight { serial, explicit_wait: false, queue: 0, since: std::time::Instant::now(), owed });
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
            assert_eq!(dense.views_dirty.get(), maps.views_dirty.get(), "write {n}");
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
        let (buffer, ptr) = m.host_buffer(65536).unwrap();
        let commits = heap.set_commits.get();
        let calls = set_calls(&m);
        for _ in 0..RETIRED_OBJECTS - 1 {
            m.write_typed_buffer(&heap, 0, &buffer, ptr, 1024, Format::Rgba32Uint, true);
            m.clear_entry(&heap, 0);
        }
        assert_eq!(heap.pending_retired(), (1, RETIRED_OBJECTS - 1));
        assert!(heap.dirty.get());
        m.write_typed_buffer(&heap, 0, &buffer, ptr, 1024, Format::Rgba32Uint, true);
        m.clear_entry(&heap, 0);
        assert_set_matches(&heap);
        assert_eq!(heap.set_commits.get(), commits, "reconciliation has no net change");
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
    fn aux_residency_set_attaches_marks_host_buffers_and_drops_cleanly() {
        let m = Metal::new().unwrap().with_residency_sets(true).with_aux_residency(true);
        if !m.aux_residency {
            eprintln!("skipped: no residency sets on this system");
            return;
        }
        let q = m.create_queue().unwrap();
        let layout = std::alloc::Layout::from_size_align(65536, 65536).unwrap();
        // SAFETY: page-aligned title pool; freed after Metal wraps drop.
        let mem = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!mem.is_null());
        let pool = m.wrap_title_memory(mem, layout.size()).unwrap();
        let (host, _) = m.host_buffer(4096).unwrap();
        assert!(host.is_resident(), "stable host buffer joins aux_set");
        assert!(!host.pool);
        m.make_resident(&q, &[&pool]).unwrap();
        assert!(q.1.load(std::sync::atomic::Ordering::Relaxed), "pool+aux sets attach to the queue");
        assert!(m.aux_set.borrow().is_some());
        assert!(!m.needs_use(&host, true), "aux-resident host buffer skips useResource");
        let aux = m.aux_set.borrow().clone().unwrap();
        let before = aux.allocationCount();
        let weak = objc2::rc::Weak::from_retained(&host.buf);
        drop(host);
        assert!(
            aux.allocationCount() < before,
            "Buffer::drop removes the allocation from aux_set"
        );
        assert!(weak.load().is_none(), "host buffer must not leak after leaving aux_set");
        drop(pool);
        // SAFETY: no Metal buffer remains over the range.
        unsafe { std::alloc::dealloc(mem, layout) };
    }

    #[test]
    fn aux_residency_defers_drop_while_command_buffer_in_flight() {
        let _guard = FLIGHTS_IN_TESTS.write().unwrap();
        let m = Metal::new().unwrap().with_residency_sets(true).with_aux_residency(true);
        if !m.aux_residency {
            eprintln!("skipped: no residency sets on this system");
            return;
        }
        let (host, _) = m.host_buffer(4096).unwrap();
        let aux = m.aux_set.borrow().clone().unwrap();
        let before = aux.allocationCount();
        let weak = objc2::rc::Weak::from_retained(&host.buf);
        // Simulate an in-flight command buffer on any queue.
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        flights().push_back(Flight {
            serial,
            explicit_wait: false,
            queue: 0xdead,
            since: std::time::Instant::now(),
            owed: std::sync::Arc::new(Owed::of(Vec::new(), &[], 0)),
        });
        drop(host);
        assert_eq!(
            aux.allocationCount(),
            before,
            "mid-flight Buffer::drop must NOT remove from queue aux_set (avoids IOGPUMemory underflow)"
        );
        assert!(weak.load().is_some(), "MTLBuffer must stay retained while in-flight CBs exist");
        // Retire the simulated flight and drain.
        flights().retain(|f| f.serial != serial);
        m.let_go_of_done();
        assert!(aux.allocationCount() < before, "idle drain removes retired aux buffer");
        assert!(weak.load().is_none(), "retired aux MTLBuffer drops cleanly once GPU is idle");
    }

    #[test]
    fn minimal_tex_usage_omits_pixel_format_view_on_safe_private_rts_only() {
        let mut m = Metal::new().unwrap();
        m.minimal_tex_usage = true;
        m.private_targets = 1;
        let mut rgba16 = TextureDesc::d2(Format::Rgba16Float, 4, 4);
        rgba16.render_target = true;
        let t16 = m.create_texture(&rgba16).unwrap();
        assert_eq!(t16.tex.storageMode(), MTLStorageMode::Private);
        assert!(
            !t16.tex.usage().contains(MTLTextureUsage::PixelFormatView),
            "Rgba16Float private RT omits PixelFormatView for TBDR compression"
        );

        let mut rgba8 = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        rgba8.render_target = true;
        let t8 = m.create_texture(&rgba8).unwrap();
        assert!(
            t8.tex.usage().contains(MTLTextureUsage::PixelFormatView),
            "Rgba8Unorm keeps PixelFormatView for sRGB views"
        );

        let mut depth = TextureDesc::d2(Format::D32FloatS8, 4, 4);
        depth.render_target = true;
        let td = m.create_texture(&depth).unwrap();
        assert!(
            td.tex.usage().contains(MTLTextureUsage::PixelFormatView),
            "Depth32Float_Stencil8 keeps PixelFormatView for stencil views"
        );
    }

    /// `BAREMETAL_METAL_RT_LAZY_USAGE`: private colour RTs omit ShaderWrite/PixelFormatView; promoting
    /// for ShaderWrite keeps texels (TBDR lossless compression until the first write need).
    #[test]
    fn lazy_usage_omits_shader_write_and_promotes_preserving_pixels() {
        let mut m = Metal::new().unwrap();
        m.rt_lazy_usage = true;
        m.private_targets = 1;
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let t = m.create_texture(&desc).unwrap();
        assert_eq!(t.tex.storageMode(), MTLStorageMode::Private);
        assert!(t.lazy_usage.get(), "lazy colour RT is marked for promotion");
        assert!(
            !t.tex.usage().contains(MTLTextureUsage::ShaderWrite),
            "lazy RT omits ShaderWrite"
        );
        assert!(
            !t.tex.usage().contains(MTLTextureUsage::PixelFormatView),
            "lazy RT omits PixelFormatView"
        );

        // Seed one texel via a shared staging upload into the private texture.
        let mut pixels = vec![0u8; 8 * 8 * 4];
        pixels[0] = 0x11;
        pixels[1] = 0x22;
        pixels[2] = 0x33;
        pixels[3] = 0x44;
        m.upload_texture(&t, 0, 0, &pixels, 8 * 4, 8 * 8 * 4);

        m.ensure_texture_usage(&t, MTLTextureUsage::ShaderWrite).unwrap();
        assert!(!t.lazy_usage.get(), "promotion clears the lazy flag");
        assert!(
            t.tex.usage().contains(MTLTextureUsage::ShaderWrite),
            "promoted texture has ShaderWrite"
        );
        assert!(
            t.tex.usage().contains(MTLTextureUsage::PixelFormatView),
            "promoted texture has PixelFormatView"
        );

        let mut out = vec![0u8; 8 * 8 * 4];
        m.read_texture(&t, 0, 0, &mut out, 8 * 4, 8 * 8 * 4);
        assert_eq!(&out[..4], &[0x11, 0x22, 0x33, 0x44], "promotion preserves pixel contents");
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
        flights().push_back(Flight { serial, explicit_wait: false, queue: 0, since: std::time::Instant::now(), owed });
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
        let attaches = |heap: &Heap, attached_heaps: &mut Vec<usize>| {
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
        let attaches = |attached: &mut Vec<usize>| {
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
        assert_eq!(held(), 2, "the first texture went with its last entry");
        m.clear_entry(&heap, 0);
        assert_eq!(held(), 2, "an entry still names the second texture");
        m.clear_entry(&heap, 1);
        assert_eq!(held(), 1, "cleared entries let their texture go");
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
        assert_eq!(held(), 1, "cleared typed buffer entries release the pool allocation");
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
            // Pressure the per-buffer cache, then drop it so slot 0 is the sole owner of `view_weak`
            // (single-entry eviction may leave the original key cached).
            for k in 2..=BUFFER_VIEWS + 1 {
                assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
            }
            buf.views.borrow_mut().clear();
            assert!(view_weak.load().is_some(), "dense={dense}: slot 0 owns the view after cache drop");

            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});
            let commits_before = heap.set_commits.get();
            let requests_before = m.residency_counts().requests;
            let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
            flights().push_back(Flight { serial, explicit_wait: false, queue: 0, since: std::time::Instant::now(), owed });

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
            buf.views.borrow_mut().clear();
            assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 32, Format::Rgba32Uint, true));
            let view_b = objc2::rc::Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
            for k in 3..=BUFFER_VIEWS + 2 {
                assert!(m.write_typed_buffer(&heap, 2, &buf, ptr, (k * 16) as u32, Format::Rgba32Uint, true));
            }
            buf.views.borrow_mut().clear();
            assert!(view_a.load().is_some() && view_b.load().is_some());
            m.use_heap_cb(&heap, &mut Vec::new(), |_| {});

            let serial2 = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let owed2 = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
            flights().push_back(Flight { serial: serial2, explicit_wait: false, queue: 0, since: std::time::Instant::now(), owed: owed2 });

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
        let _owed = m.commit_piece(&q, &cb, std::sync::Arc::new(Owed::of(Vec::new(), &[], 0)), 1, None, false);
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
        flights().push_back(Flight { serial, explicit_wait: false, queue: 0, since: std::time::Instant::now(), owed });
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
    use crate::backend::ComputeBackend;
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

    /// 10_000 remirrors over a small key set (with cache pressure past `BUFFER_VIEWS`) must not grow
    /// `allocated_bytes` or live typed entries — the RTGI metal_mb explosion was unbounded growth here.
    #[test]
    fn repeated_typed_view_promotions_keep_allocated_bytes_flat() {
        let m = Metal::new().unwrap();
        let region = Region::new(4 * page_size(), None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        // SAFETY: inside the region.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };

        // Fill past the per-buffer cache cap with unique widths, then remirror a hot subset.
        for k in 1..=BUFFER_VIEWS + 64 {
            assert!(m.write_typed_buffer(
                &heap,
                0,
                &buf,
                at(0),
                (k * 16) as u32,
                Format::R32Uint,
                false
            ));
        }
        for slot in 0..4 {
            assert!(m.write_typed_buffer(&heap, slot, &buf, at(0), 16, Format::R32Uint, false));
        }
        m.let_go_of_done();
        let baseline = m.allocated_bytes();

        for n in 0..10_000 {
            let width = ((n % 128) + 1) * 16;
            assert!(m.write_typed_buffer(
                &heap,
                n % 4,
                &buf,
                at(0),
                width as u32,
                Format::R32Uint,
                false
            ));
            if n % 256 == 255 {
                m.let_go_of_done();
            }
        }
        m.let_go_of_done();

        let after = m.allocated_bytes();
        assert_eq!(heap.typed_views.get(), 4, "live typed views must stay at the four slots");
        assert!(
            buf.views.borrow().len() <= BUFFER_VIEWS,
            "per-buffer cache must stay capped"
        );
        // Allow a small driver accounting wobble; forbid GB-scale growth from duplicate views.
        let slack = 64 << 20;
        assert!(
            after <= baseline.saturating_add(slack),
            "allocated_bytes grew without bound: before={baseline} after={after} delta={}",
            after.saturating_sub(baseline)
        );
    }

    /// Ring-unique read-only offsets (RTGI warm path) over 500 frames must keep
    /// `currentAllocatedSize` flat once windowing + `let_go_of_done` are in play.
    #[test]
    fn ring_unique_typed_views_keep_current_allocated_size_flat() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let mut m = Metal::new().unwrap().with_heap_sets();
        m.texbuf_window = true;
        let ring = 4 * page_size();
        let region = Region::new(ring, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 32).unwrap();
        let align = m
            .dev
            .minimumTextureBufferAlignmentForPixelFormat(pixel_format(Format::R32Float))
            .max(4);
        // SAFETY: offsets stay inside `region`.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };

        let mut cursor = 0usize;
        let promote = |m: &Metal, heap: &Heap, buf: &Buffer, cursor: &mut usize, n: usize| {
            objc2::rc::autoreleasepool(|_| {
                for slot in 0..32 {
                    let offset = (*cursor + slot * align) % (ring - 256);
                    let offset = offset / align * align;
                    assert!(m.write_typed_buffer(
                        heap,
                        slot,
                        buf,
                        at(offset),
                        80,
                        Format::R32Float,
                        false
                    ));
                }
                *cursor = (*cursor + 32 * align + (n % 7) * align) % (ring - 256);
                m.use_heap_cb(heap, &mut Vec::new(), |_| {});
                m.flush_heap(heap);
                m.let_go_of_done();
            });
        };

        for n in 0..100 {
            promote(&m, &heap, &buf, &mut cursor, n);
        }
        let baseline = m.allocated_bytes();
        for n in 100..500 {
            promote(&m, &heap, &buf, &mut cursor, n);
        }
        let after = m.allocated_bytes();
        let delta = after.saturating_sub(baseline);
        let slack = 8 << 20;
        eprintln!(
            "ring_unique_typed_views: baseline={baseline} after={after} delta={delta} cache={}",
            buf.views.borrow().len()
        );
        assert!(
            delta < slack,
            "currentAllocatedSize climbed across ring remirrors: baseline={baseline} after={after} delta={delta} (limit {slack})"
        );
        assert!(
            buf.views.borrow().len() <= BUFFER_VIEWS,
            "per-buffer texbuf cache must stay capped"
        );
    }

    /// RO + UAV ring remirrors, depth-twin pool churn, and encode-worker-style autorelease
    /// packets over 300 frames must keep `currentAllocatedSize` strictly flat (delta < 8 MiB).
    /// Regresses the remaining +75 MB/frame climb after the RO-only TEXBUF_WINDOW fix.
    #[test]
    fn ring_ro_uav_twins_and_encode_packets_keep_allocated_size_flat() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let mut m = Metal::new().unwrap().with_heap_sets();
        m.texbuf_window = true;
        let ring = 4 * page_size();
        let region = Region::new(ring, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 64).unwrap();
        let align = m
            .dev
            .minimumTextureBufferAlignmentForPixelFormat(pixel_format(Format::R32Float))
            .max(4);
        // SAFETY: offsets stay inside `region`.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let twin_desc = TextureDesc {
            render_target: true,
            unordered_access: true,
            ..TextureDesc::d2(Format::R16Unorm, 64, 64)
        };

        let mut cursor = 0usize;
        let frame = |m: &Metal, heap: &Heap, buf: &Buffer, cursor: &mut usize, n: usize| {
            // Match encode_worker: every packet drains ObjC temps in its own pool.
            objc2::rc::autoreleasepool(|_| {
                for slot in 0..32 {
                    let offset = (*cursor + slot * align) % (ring - 256);
                    let offset = offset / align * align;
                    let writable = slot % 2 == 1;
                    assert!(m.write_typed_buffer(
                        heap,
                        slot,
                        buf,
                        at(offset),
                        80,
                        Format::R32Float,
                        writable
                    ));
                }
                *cursor = (*cursor + 32 * align + (n % 7) * align) % (ring - 256);
                // Twin-plane create/drop exercises DEPTH_TWIN_POOL + create_texture's let_go_of_done.
                let twin = m.create_texture(&twin_desc).unwrap();
                assert!(twin.twin_pool.is_some());
                drop(twin);
                m.use_heap_cb(heap, &mut Vec::new(), |_| {});
                m.flush_heap(heap);
                // Submit/present path drains kept_until_done every frame.
                m.let_go_of_done();
            });
        };

        for n in 0..60 {
            frame(&m, &heap, &buf, &mut cursor, n);
        }
        let baseline = m.allocated_bytes();
        for n in 60..360 {
            frame(&m, &heap, &buf, &mut cursor, n);
        }
        let after = m.allocated_bytes();
        let delta = after.saturating_sub(baseline);
        let slack = 8 << 20;
        eprintln!(
            "ring_ro_uav_twins_encode: baseline={baseline} after={after} delta={delta} cache={} cache_bytes={}",
            buf.views.borrow().len(),
            buf.views.borrow().bytes()
        );
        assert!(
            delta < slack,
            "currentAllocatedSize climbed across RO+UAV+twin frames: baseline={baseline} after={after} delta={delta} (limit {slack})"
        );
        assert!(
            buf.views.borrow().len() <= BUFFER_VIEWS,
            "per-buffer texbuf cache must stay capped"
        );
        assert!(
            buf.views.borrow().bytes() <= BUFFER_VIEW_BYTES,
            "per-buffer texbuf byte budget must hold"
        );
        assert!(
            DEPTH_TWIN_POOL.lock().map(|p| p.len()).unwrap_or(0) <= MAX_DEPTH_TWIN_POOL,
            "depth twin pool must stay capped"
        );
    }

    /// 300 frames × ~700 ring typed views/frame with varying RO/UAV widths (up to ~4 MiB) must keep
    /// `currentAllocatedSize` growth at zero after warmup and retain a hot LRU set.
    #[test]
    fn ring_ro_uav_lru_byte_budget_keeps_metal_mb_bounded() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let mut m = Metal::new().unwrap().with_heap_sets();
        m.texbuf_window = true;
        const RING: usize = 64 << 20;
        // Cold thrash stays in the low half; hot LRU keys live in a reserved high band.
        const HOT_BASE: usize = RING - (8 << 20);
        let region = Region::new(RING, None).unwrap();
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 64).unwrap();
        let pf = pixel_format(Format::R32Float);
        let align = m.dev.minimumTextureBufferAlignmentForPixelFormat(pf).max(4);
        let elem = 4usize;
        // SAFETY: offsets stay inside `region`.
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };

        let hot: [(usize, u32, bool); 8] = [
            (HOT_BASE, 256, false),
            (HOT_BASE + align * 16, 1024, true),
            (HOT_BASE + align * 64, 4096, false),
            (HOT_BASE + align * 128, 16 * 1024, true),
            (HOT_BASE + align * 256, 64 * 1024, false),
            (HOT_BASE + align * 512, 256 * 1024, true),
            (HOT_BASE + align * 1024, 1024 * 1024, false),
            (HOT_BASE + align * 2048, 4 * 1024 * 1024, true),
        ];
        for (i, &(off, size, writable)) in hot.iter().enumerate() {
            assert!(m.write_typed_buffer(&heap, i, &buf, at(off), size, Format::R32Float, writable));
        }
        let hot_keys: Vec<_> = hot
            .iter()
            .map(|&(off, size, writable)| {
                let elems = size as usize / elem;
                let (start, _, width) = texbuf_window(off, elems, elem, align, RING).unwrap_or_else(|| {
                    let start = off / align * align;
                    let skip = (off - start) / elem;
                    (start, skip, (elems + skip).next_power_of_two())
                });
                (start, width, pf.0 as usize, writable)
            })
            .collect();
        for key in &hot_keys {
            assert!(
                buf.views.borrow().contains_exact(key),
                "hot key must be cached before pressure: {key:?}"
            );
        }

        let mut cursor = 0usize;
        let cold_limit = HOT_BASE / 2;
        let frame = |m: &Metal, heap: &Heap, buf: &Buffer, cursor: &mut usize, n: usize| {
            objc2::rc::autoreleasepool(|_| {
                for slot in 0..700 {
                    let span = match slot % 5 {
                        0 => 256usize,
                        1 => 64 * 1024,
                        2 => 256 * 1024,
                        3 => 1024 * 1024,
                        _ => 4 * 1024 * 1024,
                    };
                    let offset = (*cursor + slot * align) % (cold_limit - span.max(256));
                    let offset = offset / align * align;
                    let writable = slot % 2 == 1;
                    assert!(m.write_typed_buffer(
                        heap,
                        slot % 64,
                        buf,
                        at(offset),
                        span as u32,
                        Format::R32Float,
                        writable
                    ));
                }
                // Re-touch the hot set every frame so true LRU keeps them.
                for (i, &(off, size, writable)) in hot.iter().enumerate() {
                    assert!(m.write_typed_buffer(
                        heap,
                        i,
                        buf,
                        at(off),
                        size,
                        Format::R32Float,
                        writable
                    ));
                }
                *cursor = (*cursor + 700 * align + (n % 11) * align) % (cold_limit / 2);
                m.use_heap_cb(heap, &mut Vec::new(), |_| {});
                m.flush_heap(heap);
                m.let_go_of_done();
            });
        };

        for n in 0..40 {
            frame(&m, &heap, &buf, &mut cursor, n);
        }
        let _ = objc2::rc::autoreleasepool(|_| m.dev.currentAllocatedSize());
        let baseline = m.allocated_bytes();
        for n in 40..340 {
            frame(&m, &heap, &buf, &mut cursor, n);
        }
        m.let_go_of_done();
        let after = m.allocated_bytes();
        let delta = after.saturating_sub(baseline);
        let cache = buf.views.borrow();
        eprintln!(
            "ring_ro_uav_lru_budget: baseline={baseline} after={after} delta={delta} cache={} cache_bytes={}",
            cache.len(),
            cache.bytes()
        );
        assert_eq!(
            delta, 0,
            "currentAllocatedSize climbed under ring LRU pressure: baseline={baseline} after={after} delta={delta}"
        );
        assert!(cache.len() <= BUFFER_VIEWS, "count cap");
        assert!(cache.bytes() <= BUFFER_VIEW_BYTES, "byte budget");
        for key in &hot_keys {
            assert!(
                cache.contains_exact(key),
                "hot view must survive LRU pressure (not random eviction): {key:?}"
            );
        }
    }

    /// Evicted texbuf views stay in `kept_until_done` until encode-worker idle *and* the retirement
    /// serial's in-flight CBs complete (not merely `current_completed + 1`).
    #[test]
    fn evicted_texbuf_view_waits_for_encode_idle_and_retirement_serial() {
        let _order = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let mut m = Metal::new().unwrap().with_heap_sets();
        // Deterministic keys: skip windowing so width == element count.
        m.texbuf_window = false;
        let (buf, ptr) = m.host_buffer((BUFFER_VIEWS + 4) * 16).unwrap();
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let pf = pixel_format(Format::Rgba32Uint).0 as usize;
        let victim_key = (0usize, 1usize, pf, true);

        assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 16, Format::Rgba32Uint, true));
        // Overwrite the heap slot so only the cache retains the victim texture.
        assert!(m.write_typed_buffer(&heap, 0, &buf, ptr, 32, Format::Rgba32Uint, true));
        let weak = {
            let tex = buf.views.borrow().peek(&victim_key).expect("victim still cached");
            objc2::rc::Weak::from_retained(&tex)
        };

        // In-flight CB committed before eviction; encode worker pretended busy.
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
        flights().push_back(Flight {
            serial,
            explicit_wait: false,
            queue: 0,
            since: std::time::Instant::now(),
            owed,
        });
        TEST_ENCODE_BUSY.store(true, std::sync::atomic::Ordering::Release);
        struct ClearBusy;
        impl Drop for ClearBusy {
            fn drop(&mut self) {
                TEST_ENCODE_BUSY.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _busy = ClearBusy;

        // Pressure past the count cap without re-touching the victim → LRU eviction.
        for k in 3..=BUFFER_VIEWS + 3 {
            assert!(m.write_typed_buffer(
                &heap,
                0,
                &buf,
                ptr,
                (k * 16) as u32,
                Format::Rgba32Uint,
                true
            ));
        }
        assert!(
            !buf.views.borrow().contains_exact(&victim_key),
            "victim must leave the live cache"
        );
        assert!(
            weak.load().is_some(),
            "evicted view must be held in kept_until_done"
        );
        assert!(
            m.kept_until_done
                .borrow()
                .iter()
                .any(|e| e.require_encode_idle && !e.views.is_empty()),
            "texbuf eviction must set require_encode_idle on its KeptEntry"
        );

        m.let_go_of_done();
        assert!(
            weak.load().is_some(),
            "must not retire while encode worker is still busy"
        );

        TEST_ENCODE_BUSY.store(false, std::sync::atomic::Ordering::Release);
        m.let_go_of_done();
        assert!(
            weak.load().is_some(),
            "must not retire while a pre-eviction CB is still in flight"
        );

        landed(serial, 0, false);
        let started = std::time::Instant::now();
        loop {
            m.let_go_of_done();
            if weak.load().is_none() {
                break;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(10),
                "evicted texbuf view must release after encode idle + retirement serial"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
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

    /// `BAREMETAL_TEXBUF_WINDOW`: views that start in one window of 256 elements get the same
    /// texture (start and width), each with its own element offset (at most 255) and a width that
    /// holds all of it; a view that starts inside an element, or that the buffer's end cuts, gets
    /// none (the exact texture).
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

    /// With the switch, two views in one window (RO *or* UAV) name the same texture with their
    /// own element offsets; RO and UAV of the same window stay distinct (usage is in the key).
    /// Without the switch, each view has its own texture.
    #[test]
    fn views_in_one_window_share_one_texture_with_the_switch() {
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
            assert_eq!(words(2)[1] == words(3)[1], window, "writable views share a texture only with the switch");
            assert_ne!(words(0)[1], words(2)[1], "RO and UAV keep distinct textures (usage in key)");
            assert_eq!((skip(0), skip(1)), if window { (0x118 / 4, 0x228 / 4) } else { (2, 2) });
            assert_eq!((skip(2), skip(3)), if window { (0x118 / 4, 0x228 / 4) } else { (2, 2) });
            assert_eq!(words(1)[0], m.gpu_address(&buf, at(0x1228)), "the view's own address");
        }
    }

    /// A typed view that starts inside a 16-byte unit gets a texture of its own (made from the
    /// multiple of the alignment below it) and its entry says how many elements in the view
    /// starts (metadata bits 32-39), not a raw entry with no texture. One that starts inside an
    /// element, or more than 255 elements in, still falls back to a raw entry.
    #[test]
    fn a_typed_view_inside_a_16_byte_unit_names_a_texture_and_its_element_offset() {
        // Windowing off: this asserts the align-unit skip path; windowed skips are covered above.
        let mut m = Metal::new().unwrap();
        m.texbuf_window = false;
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
    fn patch_static_sampler_args_reuses_scratch_and_extends_if_short() {
        let mut scratch = Vec::new();
        let addr = 0x1122_3344_5566_7788u64.to_le_bytes();
        let patched = patch_static_sampler_args(4, addr, &[1, 2], &mut scratch);
        assert_eq!(patched, &[1, 2, 0, 0, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]);
        let cap = scratch.capacity();
        let patched2 = patch_static_sampler_args(0, addr, &[9, 9, 9, 9, 9, 9, 9, 9], &mut scratch);
        assert_eq!(patched2, &addr);
        assert_eq!(scratch.capacity(), cap, "second patch reuses scratch without reallocation");
    }
}

#[cfg(test)]
mod depth_twin_pool_tests {
    use super::*;

    fn twin_desc(format: Format, w: usize, h: usize) -> TextureDesc {
        TextureDesc {
            render_target: true,
            unordered_access: true,
            ..TextureDesc::d2(format, w, h)
        }
    }

    #[test]
    fn writable_depth_twin_planes_recycle_through_the_pool() {
        let m = Metal::new().expect("Metal device");
        let desc = twin_desc(Format::R16Unorm, 64, 64);
        let first = m.create_texture(&desc).unwrap();
        assert!(first.twin_pool.is_some());
        assert_eq!(first.tex.textureType(), MTLTextureType::Type2DArray);
        assert_eq!(first.tex.arrayLength(), 1);
        let id = Retained::as_ptr(&first.tex) as usize;
        drop(first);
        let reused = m.create_texture(&desc).unwrap();
        assert_eq!(Retained::as_ptr(&reused.tex) as usize, id, "pooled twin plane reused");
        let other = twin_desc(Format::R32Float, 64, 64);
        let different = m.create_texture(&other).unwrap();
        assert_ne!(Retained::as_ptr(&different.tex) as usize, id, "different key allocates");
    }

    #[test]
    fn d16_twin_uav_view_stays_type_2d_array() {
        let m = Metal::new().expect("Metal device");
        let tex = m.create_texture(&twin_desc(Format::R16Unorm, 32, 32)).unwrap();
        let view = m
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::R16Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        assert_eq!(view.tex.textureType(), MTLTextureType::Type2DArray);
    }

    #[test]
    fn shader_atomic_usage_only_on_integer_uavs() {
        for format in [Format::R32Uint, Format::R32Sint, Format::Rg32Uint, Format::Rg32Sint] {
            assert_eq!(shader_atomic_usage(format), MTLTextureUsage::ShaderAtomic, "{format:?}");
        }
        for format in [Format::Rgba8Unorm, Format::R32Float, Format::R16Unorm, Format::Rgb9e5Float] {
            assert_eq!(shader_atomic_usage(format), MTLTextureUsage::empty(), "{format:?}");
        }
        // Metal may strip ShaderAtomic on Shared textures; non-integer UAVs must never request it.
        let m = Metal::new().expect("Metal device");
        for format in [Format::Rgba8Unorm, Format::R32Float] {
            let tex = m
                .create_texture(&TextureDesc {
                    unordered_access: true,
                    ..TextureDesc::d2(format, 8, 8)
                })
                .unwrap();
            assert!(!tex.tex.usage().contains(MTLTextureUsage::ShaderAtomic), "{format:?}");
        }
    }
}
