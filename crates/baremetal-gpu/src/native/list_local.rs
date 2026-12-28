//! List-local descriptor binds, resets, and cached pipeline lookups on macOS (#127).
//!
//! `Title` and `NativeList` hold non-atomic `Rc`s (`NativeHeap`, `ComputePso`, `RenderPipeline`,
//! `Binding`, `Texture`). To record `SetDescriptorHeaps`, `Set*RootDescriptorTable`, `Reset`, and
//! warm-cache draws/dispatches under a list's own mutex without taking `TITLE`:
//! - Published heaps and pipelines wrap their `Rc`s in `Arc<TitleOwned<T>>`: worker threads only
//!   clone/drop the outer `Arc`, and if the last `Arc` drops outside `TITLE`, `Drop` moves the
//!   inner `Rc` by value onto `RETIRED` without touching its refcount.
//! - `Reset` moves the old `TitleList` onto `RETIRED` by value (`std::mem::take`).
//! - Every `TITLE` acquisition drains `RETIRED`, and `with_list` / `submit` materialize pending
//!   list-local binds and commands under `TITLE` before `segments` snapshots the list.

use baremetal_core::fast_hash::{HashMap, HashSet};
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use baremetal_backend::resources::{DrawCall, DrawState, Format, GraphicsBackend, Topology};
use baremetal_metal::metal::Metal;

use super::pipeline_trace::{self, Skip, Work};
use super::glue::{self, MetalList, MetalTitle};
use super::list::{
    Binding, Cmd, ComputePso, NativeHeap, NativeList, Root, Targets, skip_direct_dispatch,
    skip_direct_draw,
};
use super::title::{why, MeshRefusal, Pipe, TargetFormats, Title};
use crate::object::This;

type MetalRenderPipeline = <Metal as GraphicsBackend>::RenderPipeline;

/// `BAREMETAL_LIST_BINDS_LOCAL`: on unless `0` (also off when `BAREMETAL_LIST_LOCAL=0`).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BAREMETAL_LIST_LOCAL").as_deref() != Ok("0")
            && std::env::var("BAREMETAL_LIST_BINDS_LOCAL").as_deref() != Ok("0")
    })
}

/// Off-lock closed-list binding footprint for `sync_named` / `to_cmd` (#1023). Off when `=0`.
fn binding_capture_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_SYNC_NAMED_CAPTURE").as_deref() != Ok("0"))
}

#[cfg(test)]
static RESOLVE_ROOTS_CALLS: AtomicU64 = AtomicU64::new(0);

/// Whether list-local recording may take `work` (`glue::FAST_*`). With
/// `BAREMETAL_TRACE_FRAME_TIME`, logs the switches that send recording through the locked path
/// each time that set changes, so a measured run says which path it measured (#16).
fn fast_allowed(work: u8) -> bool {
    static LAST: AtomicU16 = AtomicU16::new(0);
    if baremetal_metal::frame_time::enabled() {
        let mut on = 0u16;
        let mut blocked = false;
        for (i, c) in glue::FAST_RECORDING_OFF.iter().enumerate() {
            if (c.2)() {
                on |= 1 << i;
                blocked |= c.1 & work != 0;
            }
        }
        if let Some(switches) = locked_switches_change(&LAST, on) {
            tracing::info!(
                ?switches,
                "list-local recording: switches taking the locked path"
            );
        }
        return !blocked;
    }
    glue::fast_recording_allowed(work)
}

const _: () = assert!(glue::FAST_RECORDING_OFF.len() <= 16, "one bit per switch");

/// The names of the switches in `on` (bits of `glue::FAST_RECORDING_OFF`) if they are not those
/// last seen in `last`.
fn locked_switches_change(last: &AtomicU16, on: u16) -> Option<Vec<&'static str>> {
    if last.load(Ordering::Relaxed) == on {
        return None;
    }
    (last.swap(on, Ordering::Relaxed) != on).then(|| {
        let names = glue::FAST_RECORDING_OFF.iter().map(|c| c.0);
        names
            .enumerate()
            .filter(|c| on & 1 << c.0 != 0)
            .map(|c| c.1)
            .collect()
    })
}

/// Holds `Rc`-bearing objects moved off worker threads until the next `TITLE` holder drops them.
#[allow(dead_code)]
enum Retired {
    List(Box<MetalList>),
    Heap(Rc<NativeHeap<Metal>>),
    Compute(Rc<ComputePso<Metal>>),
    Render(Rc<MetalRenderPipeline>),
    Binding(Rc<Binding>),
    Root(Root<Metal>),
}

// SAFETY: `Retired` values are moved by value into `RETIRED` without cloning, dropping, or
// dereferencing their inner `Rc` or Objective-C objects, and are dropped exclusively while `TITLE`
// is held (`drain_retired`).
unsafe impl Send for Retired {}

static RETIRED: Mutex<Vec<Retired>> = Mutex::new(Vec::new());
static RETIRED_ANY: AtomicBool = AtomicBool::new(false);

fn retire(item: Retired) {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(item);
    RETIRED_ANY.store(true, Ordering::Release);
}

fn retire_heap(rc: Rc<NativeHeap<Metal>>) {
    retire(Retired::Heap(rc));
}
fn retire_compute(rc: Rc<ComputePso<Metal>>) {
    retire(Retired::Compute(rc));
}
fn retire_render(rc: Rc<MetalRenderPipeline>) {
    retire(Retired::Render(rc));
}
fn retire_binding(rc: Rc<Binding>) {
    retire(Retired::Binding(rc));
}

pub(super) fn retire_list(list: MetalList) {
    retire(Retired::List(Box::new(list)));
}

pub(super) fn retire_root(root: Root<Metal>) {
    retire(Retired::Root(root));
}

/// Drops all retired `Rc`-bearing objects. Caller MUST hold `TITLE`.
pub(super) fn drain_retired() {
    if !RETIRED_ANY.load(Ordering::Acquire) {
        return;
    }
    loop {
        let batch = {
            let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                RETIRED_ANY.store(false, Ordering::Release);
                break;
            }
            RETIRED_ANY.store(false, Ordering::Release);
            std::mem::take(&mut *q)
        };
        drop(batch);
    }
}

/// Wraps a `Title`-owned `Rc<T>` behind an atomic `Arc` so worker threads can retain and drop
/// references without touching `Rc`'s non-atomic count outside `TITLE`.
pub(crate) struct TitleOwned<T> {
    inner: Option<Rc<T>>,
    retire: fn(Rc<T>),
}

// SAFETY: `inner` is private and only accessed through `new`/`get`, which by convention on the
// native host are called only while holding `TITLE` (`PUBLISHED_*` never stores standalone test or
// `offline` `Title` instances). Outside `TITLE`, worker threads only clone/drop `Arc<TitleOwned<T>>`;
// `Drop` moves `Rc<T>` by value to `RETIRED` without touching `Rc`'s refcount or `T`.
unsafe impl<T> Send for TitleOwned<T> {}
// SAFETY: Shared references `&TitleOwned<T>` only expose `inner` when the caller follows the
// `TITLE`-held convention above. Bake preparation borrows immutable fields while retaining the
// surrounding Arc. It never touches an Rc count or a mutable field.
unsafe impl<T> Sync for TitleOwned<T> {}

impl<T> TitleOwned<T> {
    fn new<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        _locked: &Title<P>,
        rc: Rc<T>,
        retire: fn(Rc<T>),
    ) -> Arc<Self> {
        Arc::new(Self { inner: Some(rc), retire })
    }

    fn get<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        &self,
        _locked: &Title<P>,
    ) -> &Rc<T> {
        self.inner.as_ref().expect("live until Drop")
    }
}

impl<T> Drop for TitleOwned<T> {
    fn drop(&mut self) {
        if let Some(rc) = self.inner.take() {
            (self.retire)(rc);
        }
    }
}

struct PublishedHeap {
    meta: Arc<super::list::HeapMeta>,
    heap: Arc<TitleOwned<NativeHeap<Metal>>>,
}

static PUBLISHED_HEAPS: RwLock<Vec<PublishedHeap>> = RwLock::new(Vec::new());
/// Bumped under `PUBLISHED_HEAPS.write()` on every mutation so per-list caches validate in one load (#9).
static PUBLISHED_HEAPS_GEN: AtomicU64 = AtomicU64::new(1);

pub(super) fn publish_heap(
    t: &MetalTitle,
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: &Rc<NativeHeap<Metal>>,
) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.meta.start != start);
    let kind = if sampler {
        baremetal_backend::resources::HeapKind::Sampler
    } else {
        baremetal_backend::resources::HeapKind::Resource
    };
    let meta = if heap.meta.start == start
        && heap.meta.end == end
        && heap.meta.step == step
        && heap.meta.kind == kind
    {
        heap.meta.clone()
    } else {
        Arc::new(super::list::HeapMeta {
            kind,
            start,
            end,
            step,
            count: ((end.saturating_sub(start)) / step.max(1)) as usize,
        })
    };
    heaps.push(PublishedHeap {
        meta,
        heap: TitleOwned::new(t, heap.clone(), retire_heap),
    });
    PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn ensure_published_heap(t: &MetalTitle, heap: &Rc<NativeHeap<Metal>>) {
    let exists = PUBLISHED_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|h| h.meta.start == heap.start);
    if !exists {
        let sampler = heap.kind == baremetal_backend::resources::HeapKind::Sampler;
        let step = if sampler { 16 } else { 32 };
        publish_heap(t, heap.start, heap.start + step * heap.count as u64, step, sampler, heap);
    }
}

pub(super) fn forget_heap(start: u64) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.meta.start != start);
    PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
}

const MAX_COLOR_TARGETS: usize = 8;
const MAX_VERTEX_SLOTS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactTargets {
    len: u8,
    color: [Option<Format>; MAX_COLOR_TARGETS],
    depth: Option<Format>,
}

impl CompactTargets {
    fn from_formats(f: &TargetFormats) -> Option<Self> {
        if f.color.len() > MAX_COLOR_TARGETS {
            return None;
        }
        let mut color = [None; MAX_COLOR_TARGETS];
        for (i, &c) in f.color.iter().enumerate() {
            color[i] = Some(c);
        }
        Some(Self { len: f.color.len() as u8, color, depth: f.depth })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactStrides {
    len: u8,
    slots: [u32; MAX_VERTEX_SLOTS],
}

impl CompactStrides {
    fn from_slice(s: &[u32]) -> Option<Self> {
        if s.len() > MAX_VERTEX_SLOTS {
            return None;
        }
        let mut slots = [0u32; MAX_VERTEX_SLOTS];
        slots[..s.len()].copy_from_slice(s);
        Some(Self { len: s.len() as u8, slots })
    }

    fn matches(&self, s: &[u32]) -> bool {
        s.len() == self.len as usize && &self.slots[..s.len()] == s
    }
}

#[derive(Clone)]
enum PublishedPipe {
    Compute {
        pso: Arc<TitleOwned<ComputePso<Metal>>>,
        threads: [usize; 3],
    },
    Render {
        pso: Arc<TitleOwned<MetalRenderPipeline>>,
        binding: Option<Arc<TitleOwned<Binding>>>,
        is_mesh: bool,
        mesh_split: bool,
        rect_strip: bool,
    },
    Guess,
    MeshRefused(MeshRefusal),
    Skipped,
    Refused(&'static str),
}

#[derive(Default)]
struct PublishedPipes {
    pipes: HashMap<usize, PublishedPipe>,
    console_pipes: HashMap<(usize, CompactTargets), PublishedPipe>,
    rect_pipes: HashMap<(usize, CompactTargets, bool), PublishedPipe>,
    guessed_pipes: HashMap<(usize, CompactTargets, CompactStrides, bool, bool), PublishedPipe>,
    thread_pipes: HashMap<usize, PublishedPipe>,
}

static PUBLISHED_PIPES: RwLock<Option<PublishedPipes>> = RwLock::new(None);
/// Bumped under `PUBLISHED_PIPES.write()` on every mutation so per-list caches validate in one load (#9).
static PUBLISHED_PIPES_GEN: AtomicU64 = AtomicU64::new(1);

fn convert_pipe(t: &MetalTitle, p: &Pipe<Metal>) -> Option<PublishedPipe> {
    Some(match p {
        Pipe::Compute(pso) => PublishedPipe::Compute {
            threads: pso.threads,
            pso: TitleOwned::new(t, pso.clone(), retire_compute),
        },
        Pipe::Render(pso, binding) => {
            let meta = binding.as_ref().map(|b| b.shared_meta());
            let rect_strip = meta.as_ref().is_some_and(|m| m.rect_strip);
            PublishedPipe::Render {
                is_mesh: pso.mesh_threads().is_some(),
                mesh_split: pso.mesh_passes() > 1,
                pso: TitleOwned::new(t, pso.clone(), retire_render),
                binding: binding.as_ref().map(|b| TitleOwned::new(t, b.clone(), retire_binding)),
                rect_strip,
            }
        }
        Pipe::Guess(_) => PublishedPipe::Guess,
        Pipe::MeshRefused(r) => PublishedPipe::MeshRefused(*r),
        Pipe::Skipped => PublishedPipe::Skipped,
        Pipe::Refused(w) if !why::is_put_off(w) => PublishedPipe::Refused(w),
        Pipe::Refused(_) => return None,
    })
}

#[derive(Clone, Copy)]
struct TargetMeta {
    own_format: Format,
    dxgi_format: u32,
    dimension: baremetal_formats::texture::Dimension,
    depth_or_layers: u32,
    mips: usize,
    samples: u32,
}

impl TargetMeta {
    fn from_info(info: &super::textures::TextureInfo) -> Option<Self> {
        let desc = info.desc()?;
        Some(Self {
            own_format: desc.format,
            dxgi_format: info.format,
            dimension: info.dimension,
            depth_or_layers: info.depth_or_layers,
            mips: desc.mips,
            samples: info.layout.desc.samples,
        })
    }
}

const TARGET_META_CAP: usize = 65_536;
static PUBLISHED_TARGETS: RwLock<Option<HashMap<usize, Option<TargetMeta>>>> = RwLock::new(None);

pub(super) fn publish_target_meta(key: usize, info: &super::textures::TextureInfo) {
    let meta = TargetMeta::from_info(info);
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::default);
    if map.len() >= TARGET_META_CAP {
        map.clear();
    }
    map.insert(key, meta);
}

pub(super) fn forget_resource(key: usize) {
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.remove(&key);
    }
}

fn target_meta(resource: This) -> Option<TargetMeta> {
    if resource.is_null() {
        return None;
    }
    let key = resource as usize;
    {
        let guard = PUBLISHED_TARGETS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(&cached) = guard.as_ref().and_then(|m| m.get(&key)) {
            return cached;
        }
    }
    if !crate::resource::is_resource(resource) {
        return None;
    }
    let meta = crate::resource::texture_info(resource).and_then(|info| TargetMeta::from_info(&info));
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::default);
    if map.len() >= TARGET_META_CAP {
        map.clear();
    }
    map.insert(key, meta);
    meta
}

fn srgb_twin(f: Format) -> Option<Format> {
    Some(match f {
        Format::Rgba8Unorm => Format::Rgba8UnormSrgb,
        Format::Rgba8UnormSrgb => Format::Rgba8Unorm,
        Format::Bgra8Unorm => Format::Bgra8UnormSrgb,
        Format::Bgra8UnormSrgb => Format::Bgra8Unorm,
        _ => return None,
    })
}

fn rtv_format_for(record: crate::descriptor::RtvRecord) -> Option<Format> {
    let meta = target_meta(record.resource)?;
    record.native_rtv_subresource(meta.dimension, meta.depth_or_layers, meta.mips, meta.samples)?;
    let own = meta.own_format;
    let extended = baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS);
    let requested = crate::resource::pc_format(record.format());
    let twin = super::descriptors::format(requested).filter(|&f| {
        srgb_twin(own) == Some(f)
            || (extended
                && own != f
                && own.color_castable(f)
                && crate::resource::family(crate::resource::pc_format(meta.dxgi_format))
                    == crate::resource::family(requested))
    });
    Some(twin.unwrap_or(own))
}

fn dsv_format_for(record: crate::descriptor::RtvRecord, subresources: bool) -> Option<Format> {
    let meta = target_meta(record.resource)?;
    if !subresources {
        return Some(meta.own_format);
    }
    if !meta.own_format.is_depth()
        || (record.format() != 0
            && super::descriptors::format(record.format()) != Some(meta.own_format))
    {
        return None;
    }
    record.native_dsv_subresource(meta.dimension, meta.depth_or_layers, meta.mips, meta.samples)?;
    Some(meta.own_format)
}

pub(super) fn reset_all() {
    {
        let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.clear();
        PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
    }
    {
        let mut pipes = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
        *pipes = None;
        PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
    }
    {
        let mut targets = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
        *targets = None;
    }
}

pub(super) fn forget_pipeline(key: usize) {
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    let Some(p) = guard.as_mut() else { return };
    p.pipes.remove(&key);
    p.thread_pipes.remove(&key);
    p.console_pipes.retain(|k, _| k.0 != key);
    p.rect_pipes.retain(|k, _| k.0 != key);
    p.guessed_pipes.retain(|k, _| k.0 != key);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_direct_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).pipes.insert(key, entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_console_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    made: &Pipe<Metal>,
) {
    let (Some(ct), Some(entry)) = (CompactTargets::from_formats(targets), convert_pipe(t, made)) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).console_pipes.insert((key, ct), entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_rect_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    one: bool,
    made: &Pipe<Metal>,
) {
    let (Some(ct), Some(entry)) = (CompactTargets::from_formats(targets), convert_pipe(t, made)) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).rect_pipes.insert((key, ct, one), entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_guessed_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    strides: &[u32],
    rect: bool,
    one: bool,
    made: &Pipe<Metal>,
) {
    let (Some(ct), Some(cs), Some(entry)) = (
        CompactTargets::from_formats(targets),
        CompactStrides::from_slice(strides),
        convert_pipe(t, made),
    ) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).guessed_pipes.insert((key, ct, cs, rect, one), entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_thread_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).thread_pipes.insert(key, entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

const LIST_PIPE_CACHE_CAP: usize = 64;

#[derive(Clone, Copy)]
struct CachedHeapRange {
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    slot: u32,
}

#[derive(Clone, Copy)]
enum CachedCompute {
    Compute { slot: u32, threads: [usize; 3] },
    Refused(&'static str),
    Other,
}

#[derive(Clone, Copy)]
enum CachedGraphics {
    Render {
        slot: u32,
        is_mesh: bool,
        mesh_split: bool,
        rect_strip: bool,
        guessed: bool,
    },
    Skipped,
    Refused(&'static str),
    MeshRefused(MeshRefusal),
    Compute,
    Guess,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GraphicsLookupKey {
    pipeline: usize,
    targets: CompactTargets,
    strides_idx: u16,
    rect: bool,
    one: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
struct Span {
    start: u32,
    len: u16,
}

impl Span {
    fn range(self) -> Range<usize> {
        let s = self.start as usize;
        s..s + usize::from(self.len)
    }
}

#[derive(Clone, Copy)]
enum FastRootEntry {
    None,
    View(u64),
    Table(u32, usize),
    Constants(Span),
}

/// One root slot captured off `TITLE` (heap `Arc`s only; `Rc` clones wait for the locked path).
enum CapturedRoot<B: GraphicsBackend> {
    None,
    View(u64),
    Table(Arc<TitleOwned<NativeHeap<B>>>, usize),
    Constants(Arc<[u32]>),
}

/// Immutable bind footprint for one fast cmd: roots / heaps / vertex resolved without `TITLE`.
struct BindingSpan<B: GraphicsBackend> {
    roots: Arc<[CapturedRoot<B>]>,
    heaps: (Option<Arc<TitleOwned<NativeHeap<B>>>>, Option<Arc<TitleOwned<NativeHeap<B>>>>),
    vertex: Arc<[(usize, u64, u32)]>,
}

/// The interned compute pipeline slot and root-entry span an ambient pass after a dispatch reads.
type AmbientCompute = (u32, Span);

#[derive(Clone, Copy)]
struct RawTargets {
    color_len: u8,
    color: [Option<crate::descriptor::RtvRecord>; MAX_COLOR_TARGETS],
    depth: Option<crate::descriptor::RtvRecord>,
    subresources: bool,
    drop_depth: bool,
}

enum FastTargets<B: GraphicsBackend> {
    Resolved(Targets<B>),
    Pending(u32),
}

struct InlineVertexSlots {
    slots: [(u64, u32); MAX_VERTEX_SLOTS],
    mask: u32,
    synced_mask: u32,
    overflow: BTreeMap<usize, (u64, u32)>,
    synced_overflow: bool,
    epoch: u64,
    list_gen: u64,
    dirty_list: bool,
}

impl Default for InlineVertexSlots {
    fn default() -> Self {
        Self {
            slots: [(0, 0); MAX_VERTEX_SLOTS],
            mask: 0,
            synced_mask: 0,
            overflow: BTreeMap::new(),
            synced_overflow: false,
            epoch: 1,
            list_gen: 0,
            dirty_list: false,
        }
    }
}

impl InlineVertexSlots {
    fn is_empty(&self) -> bool {
        self.mask == 0 && self.overflow.is_empty()
    }

    fn set(&mut self, slot: usize, address: u64, size: u32) {
        if slot < MAX_VERTEX_SLOTS {
            let bit = 1u32 << slot;
            if address == 0 || size == 0 {
                if self.mask & bit != 0 {
                    self.mask &= !bit;
                    self.slots[slot] = (0, 0);
                    self.epoch += 1;
                    self.dirty_list = true;
                }
            } else if self.mask & bit == 0 || self.slots[slot] != (address, size) {
                self.mask |= bit;
                self.slots[slot] = (address, size);
                self.epoch += 1;
                self.dirty_list = true;
            }
            return;
        }
        let changed = if address == 0 || size == 0 {
            self.overflow.remove(&slot).is_some()
        } else {
            self.overflow.insert(slot, (address, size)) != Some((address, size))
        };
        if changed {
            self.epoch += 1;
            self.dirty_list = true;
        }
    }

    fn push_into(&self, out: &mut Vec<(usize, u64, u32)>) -> usize {
        let before = out.len();
        let mut bits = self.mask;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (addr, size) = self.slots[slot];
            out.push((slot, addr, size));
        }
        if !self.overflow.is_empty() {
            out.extend(self.overflow.iter().map(|(&slot, &(addr, size))| (slot, addr, size)));
        }
        out.len() - before
    }

    fn sync_to_list<B: GraphicsBackend>(&mut self, list: &mut super::list::NativeList<B>) {
        if !self.dirty_list {
            return;
        }
        let mut bits = self.mask | self.synced_mask;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if self.mask & (1u32 << slot) != 0 {
                let (addr, size) = self.slots[slot];
                list.set_vertex_buffer_sized(slot, addr, size);
            } else {
                list.set_vertex_buffer_sized(slot, 0, 0);
            }
        }
        self.synced_mask = self.mask;
        if self.synced_overflow || !self.overflow.is_empty() {
            let stale: Vec<usize> = list
                .vertex_state()
                .0
                .keys()
                .copied()
                .filter(|&slot| slot >= MAX_VERTEX_SLOTS && !self.overflow.contains_key(&slot))
                .collect();
            for slot in stale {
                list.set_vertex_buffer_sized(slot, 0, 0);
            }
            for (&slot, &(addr, size)) in &self.overflow {
                list.set_vertex_buffer_sized(slot, addr, size);
            }
            self.synced_overflow = !self.overflow.is_empty();
        }
        self.list_gen = list.vertex_state().1;
        self.dirty_list = false;
    }

    fn sync_from_list<B: GraphicsBackend>(&mut self, list: &super::list::NativeList<B>) {
        let (v_map, v_gen) = list.vertex_state();
        if v_gen == self.list_gen && !self.dirty_list {
            return;
        }
        self.mask = 0;
        self.slots = [(0, 0); MAX_VERTEX_SLOTS];
        self.overflow.clear();
        for (&slot, &(addr, size)) in v_map {
            if slot < MAX_VERTEX_SLOTS {
                self.mask |= 1u32 << slot;
                self.slots[slot] = (addr, size);
            } else {
                self.overflow.insert(slot, (addr, size));
            }
        }
        self.synced_mask = self.mask;
        self.synced_overflow = !self.overflow.is_empty();
        self.list_gen = v_gen;
        self.dirty_list = false;
        self.epoch += 1;
    }
}

enum FastCmd {
    Dispatch {
        pso: u32,
        roots: Span,
        heaps: (Option<u32>, Option<u32>),
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    Draw {
        pipe: u32,
        topology: Topology,
        roots: Span,
        heaps: (Option<u32>, Option<u32>),
        targets: u32,
        vertex: Span,
        index: Option<(u64, u32, bool)>,
        state: DrawState,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    ClearRtv {
        record: crate::descriptor::RtvRecord,
        color: [f32; 4],
        rects: Span,
    },
    ClearDsv {
        record: crate::descriptor::RtvRecord,
        flags: u32,
        depth: f32,
        stencil: u8,
        subresources: bool,
    },
    /// Ambient pass after the dispatch or draw recorded just before (`ambient::after`), decided
    /// at record time; the request is built under `TITLE` (it reads the pipeline's table slots).
    Ambient {
        role: super::ambient::Role,
        compute: Option<AmbientCompute>,
        targets: u32,
    },
}

type RenderPipeEntry<B> = (Arc<TitleOwned<<B as GraphicsBackend>::RenderPipeline>>, Option<Arc<TitleOwned<Binding>>>);

/// `(is_dispatch, heap_slot, indirect, roots)` — record-time + scan-time set-union key for heap draws.
type FastHeapCmdSig = (bool, u32, Option<u64>, Span);

pub(crate) struct FastState<B: GraphicsBackend> {
    heaps: Vec<Arc<TitleOwned<NativeHeap<B>>>>,
    heaps_gen: u64,
    heap_ranges: Vec<CachedHeapRange>,
    compute_pipes: Vec<Arc<TitleOwned<ComputePso<B>>>>,
    render_pipes: Vec<RenderPipeEntry<B>>,
    pipes_gen: u64,
    compute_cache: Vec<((usize, bool), CachedCompute)>,
    graphics_cache: Vec<(GraphicsLookupKey, CachedGraphics)>,
    graphics_strides: Vec<CompactStrides>,
    bound_heaps: Option<(Option<u32>, Option<u32>)>,
    compute_tables: Vec<Option<(u32, usize)>>,
    graphics_tables: Vec<Option<(u32, usize)>>,
    compute_tables_gen: u64,
    graphics_tables_gen: u64,
    root_entries: Vec<FastRootEntry>,
    root_words: Vec<u32>,
    vertex_entries: Vec<(usize, u64, u32)>,
    clear_rects: Vec<crate::list::Rect>,
    vertex_slots: InlineVertexSlots,
    last_compute_roots: Option<(u64, u64, Span)>,
    last_graphics_roots: Option<(u64, u64, Span)>,
    last_vertex: Option<(u64, Span)>,
    target_sets: Vec<FastTargets<B>>,
    raw_targets: Vec<RawTargets>,
    current_targets: u32,
    pending_targets: Option<u32>,
    targets_marked: bool,
    /// `(segment_index, insert_before_cmd_index, cmd)` in recording order.
    cmds: Vec<(usize, usize, FastCmd)>,
    /// Heap-reading draw indices into `cmds` (`BAREMETAL_TEXTURE_BAKE_RECORD`).
    bake_draws: Vec<usize>,
    /// Heap-reading draw+dispatch indices into `cmds` (command order); scan walks only these when recording.
    bake_cmds: Vec<usize>,
    /// First-seen [`FastHeapCmdSig`] indices into `cmds`, filled at record time (off `TITLE`) so
    /// submit-time `sync_named_list_scan` walks unique root bindings instead of every duplicate draw.
    bake_unique: Vec<usize>,
    bake_unique_seen: HashSet<FastHeapCmdSig>,
    /// Off-`TITLE` bind footprints parallel to `cmds`; locked path revalidates host epochs.
    binding_spans_buf: Vec<Option<BindingSpan<B>>>,
    /// Host epochs stamped on first locked publish (`None` until then).
    capture_epochs: Mutex<Option<super::host::BindingCaptureEpochs>>,
    /// The recording was moved to the submit thread (`BAREMETAL_SUBMIT_THREAD`); until `Reset`,
    /// another submission of the list takes the synchronous path.
    pub(super) taken: bool,
}

impl<B: GraphicsBackend> Default for FastState<B> {
    fn default() -> Self {
        Self {
            heaps: Vec::new(),
            heaps_gen: 0,
            heap_ranges: Vec::new(),
            compute_pipes: Vec::new(),
            render_pipes: Vec::new(),
            pipes_gen: 0,
            compute_cache: Vec::new(),
            graphics_cache: Vec::new(),
            graphics_strides: Vec::new(),
            bound_heaps: None,
            compute_tables: Vec::new(),
            graphics_tables: Vec::new(),
            compute_tables_gen: 1,
            graphics_tables_gen: 1,
            root_entries: Vec::new(),
            root_words: Vec::new(),
            vertex_entries: Vec::new(),
            clear_rects: Vec::new(),
            vertex_slots: InlineVertexSlots::default(),
            last_compute_roots: None,
            last_graphics_roots: None,
            last_vertex: None,
            target_sets: Vec::new(),
            raw_targets: Vec::new(),
            current_targets: u32::MAX,
            pending_targets: None,
            targets_marked: false,
            cmds: Vec::new(),
            bake_draws: Vec::new(),
            bake_cmds: Vec::new(),
            bake_unique: Vec::new(),
            bake_unique_seen: HashSet::default(),
            binding_spans_buf: Vec::new(),
            capture_epochs: Mutex::new(None),
            taken: false,
        }
    }
}

impl FastState<Metal> {
    fn note_bake_unique(&mut self, idx: usize, sig: FastHeapCmdSig) {
        if self.bake_unique_seen.insert(sig) {
            self.bake_unique.push(idx);
        }
    }

    fn push_cmd(&mut self, entry: (usize, usize, FastCmd)) {
        let (seg, pos, cmd) = entry;
        if super::textures::bake::record_sources() {
            let idx = self.cmds.len();
            match &cmd {
                FastCmd::Draw {
                    pipe,
                    roots,
                    heaps: (Some(h_slot), _),
                    indirect,
                    ..
                } if self
                    .render_pipes
                    .get(*pipe as usize)
                    .and_then(|e| e.1.as_ref())
                    .and_then(|b| b.inner.as_deref())
                    .is_some_and(super::textures::bake::is_heap_draw) =>
                {
                    self.bake_draws.push(idx);
                    self.bake_cmds.push(idx);
                    self.note_bake_unique(idx, (false, *h_slot, *indirect, *roots));
                }
                FastCmd::Dispatch {
                    pso,
                    roots,
                    heaps: (Some(h_slot), _),
                    indirect,
                    ..
                } if self
                    .compute_pipes
                    .get(*pso as usize)
                    .and_then(|p| p.inner.as_deref())
                    .and_then(|p| p.binding.as_ref())
                    .is_some_and(super::textures::bake::is_heap_draw) =>
                {
                    self.bake_cmds.push(idx);
                    self.note_bake_unique(idx, (true, *h_slot, *indirect, *roots));
                }
                _ => {}
            }
        }
        if binding_capture_enabled() {
            let span = Self::capture_span_for_cmd(self, &cmd);
            self.binding_spans_buf.push(span);
            *self.capture_epochs.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        self.cmds.push((seg, pos, cmd));
    }

    pub(super) fn bake_draw_count(&self) -> usize {
        self.bake_draws.len()
    }

    /// Counts fast commands routed to each segment `0..=done_len` (matches `build_segments`).
    pub(super) fn segment_cmd_counts(&self, done_len: usize) -> Vec<usize> {
        let mut counts = vec![0usize; done_len + 1];
        for (seg, _, _) in &self.cmds {
            counts[(*seg).min(done_len)] += 1;
        }
        counts
    }

    /// Visits fast bake draws/dispatches into per-segment `(draws, dispatches)` `ReadScan`s
    /// indexed by `seg.min(done_len)` (exact 1:1 parity with `build_segments`).
    pub(super) fn visit_bake_draws_per_segment(
        &self,
        done_len: usize,
        seg_scans: &mut [(super::textures::bake::ReadScan, super::textures::bake::ReadScan)],
        reads: &impl super::textures::bake::ReadViews,
    ) {
        use super::textures::bake::{HeapRead, ReadRoot};
        let heap = |index: u32| {
            let heap = self.heaps[index as usize].inner.as_deref().unwrap();
            (heap.kind == baremetal_backend::resources::HeapKind::Resource).then(|| HeapRead::new(heap))
        };
        let mut draw_indices = self.bake_draws.iter().copied().peekable();
        for (index, (seg, _, cmd)) in self.cmds.iter().enumerate() {
            let (draws, dispatches) = &mut seg_scans[(*seg).min(done_len)];
            let (scan, binding, roots, h) = match cmd {
                FastCmd::Draw { pipe, roots, heaps: (Some(h), _), .. }
                    if draw_indices.next_if_eq(&index).is_some() =>
                {
                    let Some(binding) = self.render_pipes.get(*pipe as usize).and_then(|e| e.1.as_ref()) else {
                        continue;
                    };
                    let Some(binding) = binding.inner.as_deref() else { continue };
                    (&mut *draws, binding, *roots, h)
                }
                FastCmd::Dispatch { pso, roots, heaps: (Some(h), _), .. } => {
                    let Some(binding) = self.compute_pipes.get(*pso as usize).and_then(|p| p.inner.as_deref()).and_then(|p| p.binding.as_ref()) else {
                        continue;
                    };
                    (&mut *dispatches, binding, *roots, h)
                }
                _ => continue,
            };
            let Some(h) = heap(*h) else { continue };
            let root_entries = &self.root_entries[roots.range()];
            let roots = root_entries.iter().enumerate().filter_map(|(slot, entry)| {
                let root = match entry {
                    FastRootEntry::None => return None,
                    FastRootEntry::View(a) => ReadRoot::View(*a),
                    FastRootEntry::Table(th, idx) => ReadRoot::Table(heap(*th)?, *idx),
                    FastRootEntry::Constants(w) => ReadRoot::Constants(&self.root_words[w.range()]),
                };
                Some((slot, root))
            });
            scan.visit(reads, binding, h, roots, |_, _| {}, false);
        }
    }

    #[allow(dead_code)]
    pub(super) fn visit_bake_draws(
        &self,
        draws: &mut super::textures::bake::ReadScan,
        dispatches: &mut super::textures::bake::ReadScan,
        reads: &impl super::textures::bake::ReadViews,
    ) {
        use super::textures::bake::{HeapRead, ReadRoot};
        let heap = |index: u32| {
            let heap = self.heaps[index as usize].inner.as_deref().unwrap();
            (heap.kind == baremetal_backend::resources::HeapKind::Resource).then(|| HeapRead::new(heap))
        };
        let mut draw_indices = self.bake_draws.iter().copied().peekable();
        for (index, (_, _, cmd)) in self.cmds.iter().enumerate() {
            let (scan, binding, roots, h) = match cmd {
                FastCmd::Draw { pipe, roots, heaps: (Some(h), _), .. }
                    if draw_indices.next_if_eq(&index).is_some() =>
                {
                    let Some(binding) = self.render_pipes.get(*pipe as usize).and_then(|e| e.1.as_ref()) else {
                        continue;
                    };
                    let Some(binding) = binding.inner.as_deref() else { continue };
                    (&mut *draws, binding, *roots, h)
                }
                FastCmd::Dispatch { pso, roots, heaps: (Some(h), _), .. } => {
                    let Some(binding) = self.compute_pipes.get(*pso as usize).and_then(|p| p.inner.as_deref()).and_then(|p| p.binding.as_ref()) else {
                        continue;
                    };
                    (&mut *dispatches, binding, *roots, h)
                }
                _ => continue,
            };
            let Some(h) = heap(*h) else { continue };
            let root_entries = &self.root_entries[roots.range()];
            let roots = root_entries.iter().enumerate().filter_map(|(slot, entry)| {
                let root = match entry {
                    FastRootEntry::None => return None,
                    FastRootEntry::View(a) => ReadRoot::View(*a),
                    FastRootEntry::Table(th, idx) => ReadRoot::Table(heap(*th)?, *idx),
                    FastRootEntry::Constants(w) => ReadRoot::Constants(&self.root_words[w.range()]),
                };
                Some((slot, root))
            });
            scan.visit(reads, binding, h, roots, |_, _| {}, false);
        }
    }
}

impl<B: GraphicsBackend> FastState<B> {
    pub(super) fn segment_has_cmds(&self, segment: usize) -> bool {
        self.cmds.iter().rev().take_while(|(s, _, _)| *s >= segment).any(|(s, _, _)| *s == segment)
    }

    fn intern_heap(&mut self, heap: Arc<TitleOwned<NativeHeap<B>>>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Arc::ptr_eq(h, &heap)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(heap);
        idx
    }

    fn intern_compute_pipe(&mut self, pso: Arc<TitleOwned<ComputePso<B>>>) -> u32 {
        if let Some(pos) = self.compute_pipes.iter().position(|p| Arc::ptr_eq(p, &pso)) {
            return pos as u32;
        }
        let idx = self.compute_pipes.len() as u32;
        self.compute_pipes.push(pso);
        idx
    }

    fn intern_render_pipe(
        &mut self,
        pso: Arc<TitleOwned<B::RenderPipeline>>,
        binding: Option<Arc<TitleOwned<Binding>>>,
    ) -> u32 {
        if let Some(pos) = self.render_pipes.iter().position(|(p, b)| {
            Arc::ptr_eq(p, &pso)
                && match (b, &binding) {
                    (Some(a), Some(c)) => Arc::ptr_eq(a, c),
                    (None, None) => true,
                    _ => false,
                }
        }) {
            return pos as u32;
        }
        let idx = self.render_pipes.len() as u32;
        self.render_pipes.push((pso, binding));
        idx
    }

    fn clear_pipe_caches(&mut self, epoch: u64) {
        self.compute_cache.clear();
        self.graphics_cache.clear();
        self.graphics_strides.clear();
        self.pipes_gen = epoch;
    }

    fn set_table(&mut self, compute: bool, slot: usize, val: Option<(u32, usize)>) {
        let (tables, epoch) = if compute {
            (&mut self.compute_tables, &mut self.compute_tables_gen)
        } else {
            (&mut self.graphics_tables, &mut self.graphics_tables_gen)
        };
        if val.is_none() && slot >= tables.len() {
            return;
        }
        if tables.len() <= slot {
            tables.resize(slot + 1, None);
        }
        if tables[slot] != val {
            tables[slot] = val;
            *epoch += 1;
        }
    }

    fn record_roots(&mut self, compute: bool, scalars: &[Option<Root<B>>], scalar_gen: u64) -> Span {
        let (tables_gen, cached) = if compute {
            (self.compute_tables_gen, self.last_compute_roots)
        } else {
            (self.graphics_tables_gen, self.last_graphics_roots)
        };
        if let Some((sg, tg, span)) = cached
            && sg == scalar_gen
            && tg == tables_gen
        {
            return span;
        }
        let tables = if compute { &self.compute_tables } else { &self.graphics_tables };
        let len = scalars.len().max(tables.len());
        let start = self.root_entries.len() as u32;
        self.root_entries.reserve(len);
        for slot in 0..len {
            if let Some(Some((h_slot, idx))) = tables.get(slot) {
                self.root_entries.push(FastRootEntry::Table(*h_slot, *idx));
                continue;
            }
            let entry = match scalars.get(slot).and_then(Option::as_ref) {
                None => FastRootEntry::None,
                Some(Root::View(a)) => FastRootEntry::View(*a),
                Some(Root::Constants(words)) => {
                    let w_start = self.root_words.len() as u32;
                    let w_len = words.len().min(usize::from(u16::MAX));
                    self.root_words.extend_from_slice(&words[..w_len]);
                    FastRootEntry::Constants(Span { start: w_start, len: w_len as u16 })
                }
                // Tables are dematerialized before an off-lock snapshot. One left here would
                // hold a heap `Rc` off the lock: leave it unset instead of panicking (#19).
                Some(Root::Table(..)) => {
                    debug_assert!(false, "a root table in an off-lock snapshot");
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a root table in an off-lock snapshot is left unset (first time)")
                    });
                    FastRootEntry::None
                }
            };
            self.root_entries.push(entry);
        }
        let span = Span { start, len: len.min(usize::from(u16::MAX)) as u16 };
        if compute {
            self.last_compute_roots = Some((scalar_gen, tables_gen, span));
        } else {
            self.last_graphics_roots = Some((scalar_gen, tables_gen, span));
        }
        span
    }

    fn record_vertex(&mut self, mesh: bool) -> Span {
        if mesh || self.vertex_slots.is_empty() {
            return Span::default();
        }
        let vertex_gen = self.vertex_slots.epoch;
        if let Some((vg, span)) = self.last_vertex
            && vg == vertex_gen
        {
            return span;
        }
        let start = self.vertex_entries.len() as u32;
        let count = self.vertex_slots.push_into(&mut self.vertex_entries);
        let span = Span { start, len: count.min(usize::from(u16::MAX)) as u16 };
        self.last_vertex = Some((vertex_gen, span));
        span
    }

    fn record_clear_rects(&mut self, rects: &[crate::list::Rect]) -> Span {
        if rects.is_empty() {
            return Span::default();
        }
        let start = self.clear_rects.len() as u32;
        let len = rects.len().min(usize::from(u16::MAX));
        self.clear_rects.extend_from_slice(&rects[..len]);
        Span { start, len: len as u16 }
    }

    fn clear_arenas(&mut self) {
        self.root_entries.clear();
        self.root_words.clear();
        self.vertex_entries.clear();
        self.clear_rects.clear();
        self.last_compute_roots = None;
        self.last_graphics_roots = None;
        self.last_vertex = None;
        self.bake_unique.clear();
        self.bake_unique_seen.clear();
        self.binding_spans_buf.clear();
        *self.capture_epochs.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

type ResolvedHeaps = (Option<Rc<NativeHeap<Metal>>>, Option<Rc<NativeHeap<Metal>>>);

impl FastState<Metal> {
    fn resolve_heap_slot(&mut self, handle: u64) -> Option<(u32, usize, bool)> {
        let epoch = PUBLISHED_HEAPS_GEN.load(Ordering::Acquire);
        if self.heaps_gen == epoch {
            for r in &self.heap_ranges {
                if (r.start..r.end).contains(&handle) {
                    return Some((r.slot, ((handle - r.start) / r.step) as usize, r.sampler));
                }
            }
        }
        let heaps = PUBLISHED_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let locked_gen = PUBLISHED_HEAPS_GEN.load(Ordering::Acquire);
        if self.heaps_gen != locked_gen {
            self.heap_ranges.clear();
            self.heaps_gen = locked_gen;
        }
        let found = heaps.iter().find(|h| (h.meta.start..h.meta.end).contains(&handle))?;
        let meta = found.meta.as_ref();
        let (start, end, step, sampler, heap) = (
            meta.start,
            meta.end,
            meta.step,
            meta.kind == baremetal_backend::resources::HeapKind::Sampler,
            found.heap.clone(),
        );
        drop(heaps);
        let slot = self.intern_heap(heap);
        if !self.heap_ranges.iter().any(|r| r.start == start) {
            self.heap_ranges.push(CachedHeapRange { start, end, step, sampler, slot });
        }
        Some((slot, ((handle - start) / step) as usize, sampler))
    }

    fn resolve_compute(&mut self, key: usize, thread_counted: bool) -> Option<CachedCompute> {
        let epoch = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen == epoch
            && let Some(pos) = self.compute_cache.iter().rposition(|(k, _)| *k == (key, thread_counted))
        {
            let entry = self.compute_cache[pos].1;
            let last = self.compute_cache.len() - 1;
            if pos != last {
                self.compute_cache.swap(pos, last);
            }
            return Some(entry);
        }
        let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
        let locked_gen = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen != locked_gen {
            self.clear_pipe_caches(locked_gen);
        }
        let p = guard.as_ref()?;
        let found = if thread_counted { p.thread_pipes.get(&key) } else { p.pipes.get(&key) }?;
        let cloned = found.clone();
        drop(guard);
        let cached = match cloned {
            PublishedPipe::Compute { pso, threads } => {
                let slot = self.intern_compute_pipe(pso);
                CachedCompute::Compute { slot, threads }
            }
            PublishedPipe::Refused(w) => CachedCompute::Refused(w),
            _ => CachedCompute::Other,
        };
        if self.compute_cache.len() >= LIST_PIPE_CACHE_CAP {
            self.compute_cache.remove(0);
        }
        self.compute_cache.push(((key, thread_counted), cached));
        Some(cached)
    }

    fn resolve_graphics(
        &mut self,
        pipeline: usize,
        targets: &TargetFormats,
        strides: &[u32],
        rect: bool,
        one: bool,
    ) -> Option<CachedGraphics> {
        let ct = CompactTargets::from_formats(targets)?;
        let epoch = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen == epoch {
            let mut hit_pos = None;
            for (pos, (k, _)) in self.graphics_cache.iter().enumerate().rev() {
                if k.pipeline == pipeline
                    && k.rect == rect
                    && k.one == one
                    && k.targets == ct
                    && (k.strides_idx == u16::MAX
                        || self.graphics_strides[k.strides_idx as usize].matches(strides))
                {
                    hit_pos = Some(pos);
                    break;
                }
            }
            if let Some(pos) = hit_pos {
                let entry = self.graphics_cache[pos].1;
                let last = self.graphics_cache.len() - 1;
                if pos != last {
                    self.graphics_cache.swap(pos, last);
                }
                return Some(entry);
            }
        }
        let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
        let locked_gen = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen != locked_gen {
            self.clear_pipe_caches(locked_gen);
        }
        let p = guard.as_ref()?;
        let base = if rect {
            p.rect_pipes.get(&(pipeline, ct, one))?
        } else {
            p.pipes.get(&pipeline).or_else(|| p.console_pipes.get(&(pipeline, ct)))?
        };
        let (found, guessed, cs_opt) = match base {
            PublishedPipe::Guess => {
                let cs = CompactStrides::from_slice(strides)?;
                let resolved = p.guessed_pipes.get(&(pipeline, ct, cs, rect, one))?.clone();
                (resolved, true, Some(cs))
            }
            other => (other.clone(), false, None),
        };
        drop(guard);
        let cached = match found {
            PublishedPipe::Render { pso, binding, is_mesh, mesh_split, rect_strip } => {
                let slot = self.intern_render_pipe(pso, binding);
                CachedGraphics::Render { slot, is_mesh, mesh_split, rect_strip, guessed }
            }
            PublishedPipe::Skipped => CachedGraphics::Skipped,
            PublishedPipe::Refused(w) => CachedGraphics::Refused(w),
            PublishedPipe::MeshRefused(r) => CachedGraphics::MeshRefused(r),
            PublishedPipe::Compute { .. } => CachedGraphics::Compute,
            PublishedPipe::Guess => CachedGraphics::Guess,
        };
        let strides_idx = match cs_opt {
            Some(cs) => {
                if let Some(pos) = self.graphics_strides.iter().position(|s| *s == cs) {
                    pos as u16
                } else if self.graphics_strides.len() < LIST_PIPE_CACHE_CAP {
                    let idx = self.graphics_strides.len() as u16;
                    self.graphics_strides.push(cs);
                    idx
                } else {
                    return Some(cached);
                }
            }
            None => u16::MAX,
        };
        if self.graphics_cache.len() >= LIST_PIPE_CACHE_CAP {
            self.graphics_cache.remove(0);
        }
        self.graphics_cache.push((
            GraphicsLookupKey { pipeline, targets: ct, strides_idx, rect, one },
            cached,
        ));
        Some(cached)
    }

    fn intern_heap_rc(&mut self, t: &MetalTitle, rc: Rc<NativeHeap<Metal>>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Rc::ptr_eq(h.get(t), &rc)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(TitleOwned::new(t, rc, retire_heap));
        idx
    }

    fn resolve_roots_span(&self, t: &MetalTitle, span: Span) -> Vec<Option<Root<Metal>>> {
        #[cfg(test)]
        RESOLVE_ROOTS_CALLS.fetch_add(1, Ordering::Relaxed);
        if span.len == 0 {
            return Vec::new();
        }
        let entries = &self.root_entries[span.range()];
        let mut out = Vec::with_capacity(entries.len());
        for &entry in entries {
            out.push(match entry {
                FastRootEntry::None => None,
                FastRootEntry::View(a) => Some(Root::View(a)),
                FastRootEntry::Table(h_slot, idx) => {
                    Some(Root::Table(self.heaps[h_slot as usize].get(t).clone(), idx))
                }
                FastRootEntry::Constants(w) => Some(Root::Constants(self.root_words[w.range()].to_vec())),
            });
        }
        out
    }

    fn resolve_vertex_span(&self, span: Span) -> Vec<(usize, u64, u32)> {
        if span.len == 0 {
            Vec::new()
        } else {
            self.vertex_entries[span.range()].to_vec()
        }
    }

    fn resolve_heaps(
        heaps: &[Arc<TitleOwned<NativeHeap<Metal>>>],
        t: &MetalTitle,
        pair: (Option<u32>, Option<u32>),
    ) -> ResolvedHeaps {
        (
            pair.0.map(|s| heaps[s as usize].get(t).clone()),
            pair.1.map(|s| heaps[s as usize].get(t).clone()),
        )
    }

    /// Capture one cmd's roots/heaps/vertex off `TITLE` (Arc clones only; no `Rc` / `get`).
    fn capture_span_for_cmd(fast: &FastState<Metal>, cmd: &FastCmd) -> Option<BindingSpan<Metal>> {
        let (roots, heaps, vertex) = match cmd {
            FastCmd::Dispatch { roots, heaps, .. } => (*roots, *heaps, Span::default()),
            FastCmd::Draw { roots, heaps, vertex, .. } => (*roots, *heaps, *vertex),
            FastCmd::Ambient {
                compute: Some((_, roots)),
                ..
            } => (*roots, (None, None), Span::default()),
            _ => return None,
        };
        let captured_roots: Arc<[CapturedRoot<Metal>]> = if roots.len == 0 {
            Arc::from([])
        } else {
            fast.root_entries[roots.range()]
                .iter()
                .map(|entry| match *entry {
                    FastRootEntry::None => CapturedRoot::None,
                    FastRootEntry::View(a) => CapturedRoot::View(a),
                    FastRootEntry::Table(h_slot, idx) => {
                        CapturedRoot::Table(fast.heaps[h_slot as usize].clone(), idx)
                    }
                    FastRootEntry::Constants(w) => {
                        CapturedRoot::Constants(Arc::from(&fast.root_words[w.range()]))
                    }
                })
                .collect()
        };
        Some(BindingSpan {
            roots: captured_roots,
            heaps: (
                heaps.0.map(|s| fast.heaps[s as usize].clone()),
                heaps.1.map(|s| fast.heaps[s as usize].clone()),
            ),
            vertex: if vertex.len == 0 {
                Arc::from([])
            } else {
                Arc::from(&fast.vertex_entries[vertex.range()])
            },
        })
    }

    /// When the off-lock footprint is complete and host epochs still match, skip arena re-walks.
    fn resolve_from_capture(
        &self,
        t: &MetalTitle,
        cmd_idx: usize,
    ) -> Option<(Vec<Option<Root<Metal>>>, ResolvedHeaps, Vec<(usize, u64, u32)>)> {
        if !binding_capture_enabled() {
            return None;
        }
        if self.binding_spans_buf.len() != self.cmds.len() {
            return None;
        }
        let span = self.binding_spans_buf.get(cmd_idx)?.as_ref()?;
        {
            let mut epochs = self.capture_epochs.lock().unwrap_or_else(|e| e.into_inner());
            match *epochs {
                None => {
                    let stamped = t.host.binding_capture_epochs();
                    t.host.publish_binding_capture();
                    *epochs = Some(stamped);
                }
                Some(stamped) if !t.host.binding_capture_valid(stamped) => return None,
                Some(_) => {}
            }
        }
        let roots = span
            .roots
            .iter()
            .map(|entry| match entry {
                CapturedRoot::None => None,
                CapturedRoot::View(a) => Some(Root::View(*a)),
                CapturedRoot::Table(heap, idx) => Some(Root::Table(heap.get(t).clone(), *idx)),
                CapturedRoot::Constants(words) => Some(Root::Constants(words.to_vec())),
            })
            .collect();
        let heaps = (
            span.heaps.0.as_ref().map(|h| h.get(t).clone()),
            span.heaps.1.as_ref().map(|h| h.get(t).clone()),
        );
        let vertex = span.vertex.as_ref().to_vec();
        Some((roots, heaps, vertex))
    }

    pub(super) fn has_cmd_at(&self, seg: usize, pos: usize) -> bool {
        self.cmds.last().is_some_and(|&(s, p, _)| s == seg && p == pos)
    }
}

fn resolve_raw_targets(
    t: &mut MetalTitle,
    raw: &RawTargets,
) -> Option<(Targets<Metal>, TargetFormats, Vec<usize>)> {
    let views = &raw.color[..usize::from(raw.color_len)];
    let depth_key = raw.depth.map(|r| r.resource as usize);
    let depth = if raw.subresources {
        raw.depth.and_then(|record| t.depth_target_of(record))
    } else {
        depth_key.and_then(|key| t.texture_of(key).zip(t.format_of(key)))
    };
    let made: Option<Vec<_>> = views.iter().map(|slot| slot.and_then(|r| t.target_of(r))).collect();
    let made = made.filter(|_| !raw.subresources || raw.depth.is_none() || depth.is_some())?;
    let keys = views.iter().flatten().map(|r| r.resource as usize).chain(depth_key).collect();
    let formats = TargetFormats {
        color: made.iter().map(|(_, format)| *format).collect(),
        depth: depth.as_ref().filter(|_| !raw.drop_depth).map(|(_, format)| *format),
    };
    let targets = Targets {
        color: made.into_iter().map(|(texture, _)| texture).collect(),
        depth: depth.filter(|_| !raw.drop_depth).map(|(texture, _)| texture),
    };
    Some((targets, formats, keys))
}

fn resolve_target_set<'a>(
    fast: &FastState<Metal>,
    t: &mut MetalTitle,
    cache: &'a mut [Option<Option<Targets<Metal>>>],
    index: u32,
) -> Option<&'a Targets<Metal>> {
    let idx = index as usize;
    if idx >= fast.target_sets.len() {
        return None;
    }
    if cache[idx].is_none() {
        let resolved = match &fast.target_sets[idx] {
            FastTargets::Resolved(targets) => Some(targets.clone()),
            FastTargets::Pending(raw_idx) => {
                resolve_raw_targets(t, &fast.raw_targets[*raw_idx as usize])
                    .map(|(targets, _, _)| targets)
            }
        };
        cache[idx] = Some(resolved);
    }
    cache[idx].as_ref().and_then(Option::as_ref)
}

impl FastCmd {
    fn to_cmd(
        &self,
        fast: &FastState<Metal>,
        t: &mut MetalTitle,
        targets_cache: &mut [Option<Option<Targets<Metal>>>],
        cmd_idx: usize,
    ) -> Option<Cmd<Metal>> {
        Some(match self {
            FastCmd::Dispatch {
                pso,
                roots,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => {
                let (root, resolved_heaps) = match fast.resolve_from_capture(t, cmd_idx) {
                    Some((root, heaps, _)) => (root, heaps),
                    None => (
                        fast.resolve_roots_span(t, *roots),
                        FastState::resolve_heaps(&fast.heaps, t, *heaps),
                    ),
                };
                Cmd::Dispatch {
                    pso: fast.compute_pipes[*pso as usize].get(t).clone(),
                    root,
                    heaps: resolved_heaps,
                    groups: *groups,
                    threads: *threads,
                    indirect: *indirect,
                    count: *count,
                    records: *records,
                }
            }
            FastCmd::Draw {
                pipe,
                topology,
                roots,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            } => {
                let resolved_targets = if *targets == u32::MAX {
                    Targets { color: Rc::from([]), depth: None }
                } else {
                    resolve_target_set(fast, t, targets_cache, *targets)?.clone()
                };
                let (root, resolved_heaps, resolved_vertex) = match fast.resolve_from_capture(t, cmd_idx) {
                    Some((root, heaps, vertex)) => (root, heaps, vertex),
                    None => (
                        fast.resolve_roots_span(t, *roots),
                        FastState::resolve_heaps(&fast.heaps, t, *heaps),
                        fast.resolve_vertex_span(*vertex),
                    ),
                };
                let (pso, binding) = &fast.render_pipes[*pipe as usize];
                Cmd::Draw {
                    pso: pso.get(t).clone(),
                    binding: binding.as_ref().map(|b| b.get(t).clone()),
                    topology: *topology,
                    root,
                    heaps: resolved_heaps,
                    targets: resolved_targets,
                    vertex: resolved_vertex,
                    index: *index,
                    state: *state,
                    call: *call,
                    indirect: *indirect,
                    count: *count,
                    records: *records,
                }
            }
            FastCmd::ClearRtv { record, color, rects } => {
                let (texture, _) = t.target_of(*record)?;
                let rects = if rects.len == 0 {
                    None
                } else {
                    Some(Arc::from(&fast.clear_rects[rects.range()]))
                };
                Cmd::Clear {
                    color: Some((texture, color.map(f64::from))),
                    depth: None,
                    rects,
                }
            }
            FastCmd::ClearDsv { record, flags, depth, stencil, subresources } => {
                let tex = if *subresources {
                    t.depth_target_of(*record).map(|(texture, _)| texture)
                } else {
                    t.texture_of(record.resource as usize)
                }?;
                let d = (*flags & 1 != 0).then_some(*depth);
                let s = (*flags & 2 != 0).then_some(*stencil);
                if d.is_none() && s.is_none() {
                    return None;
                }
                Cmd::Clear {
                    color: None,
                    depth: Some((tex, d, s)),
                    rects: None,
                }
            }
            FastCmd::Ambient { role, compute, targets } => {
                return ambient_cmd(fast, t, targets_cache, *role, *compute, *targets, cmd_idx);
            }
        })
    }
}

/// The `Cmd::Ambient` `ambient::after` would have appended after the recorded dispatch or draw.
fn ambient_cmd(
    fast: &FastState<Metal>,
    t: &mut MetalTitle,
    targets_cache: &mut [Option<Option<Targets<Metal>>>],
    role: super::ambient::Role,
    compute: Option<AmbientCompute>,
    targets: u32,
    cmd_idx: usize,
) -> Option<Cmd<Metal>> {
    let pso = compute.map(|c| fast.compute_pipes[c.0 as usize].get(t).clone());
    let request = super::ambient::request(role, pso.as_deref())?;
    if request.stage.is_sky() {
        let sky = resolve_target_set(fast, t, targets_cache, targets)?.color.first()?.clone();
        return Some(Cmd::Ambient { request, root: Vec::new(), sky: Some(sky) });
    }
    let (_, roots) = compute?;
    let root = match fast.resolve_from_capture(t, cmd_idx) {
        Some((root, _, _)) => root,
        None => fast.resolve_roots_span(t, roots),
    };
    Some(Cmd::Ambient { request, root, sky: None })
}

fn record_compute_roots(l: &mut MetalList) -> Span {
    let (scalars, epoch) = l.list.compute_roots();
    l.fast.record_roots(true, scalars, epoch)
}

fn record_draw_roots_and_vertex(l: &mut MetalList, mesh: bool) -> (Span, Span, Option<(u64, u32, bool)>, DrawState) {
    let (scalars, r_gen) = l.list.graphics_roots();
    let roots = l.fast.record_roots(false, scalars, r_gen);
    let vertex = l.fast.record_vertex(mesh);
    let (index, state) = l.list.draw_state(mesh);
    (roots, vertex, index, state)
}

pub(super) fn set_vertex_buffer(l: &mut MetalList, slot: usize, address: u64, size: u32) {
    l.fast.vertex_slots.set(slot, address, size);
}

fn ambient_compute(l: &mut MetalList, pso: u32) {
    if !super::ambient::on() {
        return;
    }
    let Some(role) = crate::pipeline::ambient_role(l.pipeline as This) else { return };
    let (seg, pos) = (l.done.len(), l.list.cmds_len());
    let roots = record_compute_roots(l);
    l.fast.push_cmd((seg, pos, FastCmd::Ambient { role, compute: Some((pso, roots)), targets: u32::MAX }));
}

fn ambient_sky(l: &mut MetalList) {
    if !super::ambient::on() {
        return;
    }
    let Some(role) = crate::pipeline::ambient_role(l.pipeline as This) else { return };
    let (seg, pos) = (l.done.len(), l.list.cmds_len());
    l.fast.push_cmd((seg, pos, FastCmd::Ambient { role, compute: None, targets: l.fast.current_targets }));
}

/// Builds submission segments directly from `l` under `TITLE` without mutating `l` or double-cloning.
pub(super) fn build_segments(
    t: &mut MetalTitle,
    l: &MetalList,
) -> Vec<(super::list::NativeList<Metal>, Vec<super::title::Wait>)> {
    if l.fast.cmds.is_empty() {
        return l.segments(t);
    }
    let mut targets_cache = vec![None; l.fast.target_sets.len()];
    // Common case: pure fast-recorded list with no prior segments or locked commands to merge.
    if l.done.is_empty() && l.list.cmds_len() == 0 {
        let mut cmds = Vec::with_capacity(l.fast.cmds.len());
        for (idx, (_, _, fcmd)) in l.fast.cmds.iter().enumerate() {
            if let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut targets_cache, idx) {
                cmds.push(cmd);
            }
        }
        return vec![(l.list.with_cmds_and_notes(cmds), l.waits_slice().to_vec())];
    }
    let done_len = l.done.len();
    let fast = &l.fast.cmds;
    if fast.windows(2).all(|w| w[0].0 <= w[1].0) {
        let mut out = Vec::with_capacity(done_len + 1);
        let mut ins = Vec::new();
        let mut cursor = 0usize;
        for (seg_idx, (seg_list, waits)) in l.done.iter().enumerate() {
            ins.clear();
            while cursor < fast.len() && fast[cursor].0 == seg_idx {
                if let Some(cmd) = fast[cursor].2.to_cmd(&l.fast, t, &mut targets_cache, cursor) {
                    ins.push((fast[cursor].1, cmd));
                }
                cursor += 1;
            }
            let mut snap = seg_list.snapshot();
            if !ins.is_empty() {
                snap.merge_cmds(std::mem::take(&mut ins));
            }
            out.push((snap, waits.clone()));
        }
        ins.clear();
        while cursor < fast.len() {
            if let Some(cmd) = fast[cursor].2.to_cmd(&l.fast, t, &mut targets_cache, cursor) {
                ins.push((fast[cursor].1, cmd));
            }
            cursor += 1;
        }
        let mut cur_snap = l.list.snapshot();
        if !ins.is_empty() {
            cur_snap.merge_cmds(ins);
        }
        out.push((cur_snap, l.waits_slice().to_vec()));
        return out;
    }
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for (idx, (seg, pos, fcmd)) in fast.iter().enumerate() {
        if let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut targets_cache, idx) {
            by_seg[(*seg).min(done_len)].push((*pos, cmd));
        }
    }
    let current_ins = by_seg.pop().unwrap_or_default();
    let mut out = Vec::with_capacity(done_len + 1);
    for ((seg_list, waits), ins) in l.done.iter().zip(by_seg) {
        let mut snap = seg_list.snapshot();
        if !ins.is_empty() {
            snap.merge_cmds(ins);
        }
        out.push((snap, waits.clone()));
    }
    let mut cur_snap = l.list.snapshot();
    if !current_ins.is_empty() {
        cur_snap.merge_cmds(current_ins);
    }
    out.push((cur_snap, l.waits_slice().to_vec()));
    out
}

/// Scans `lists` and any held segments for texture names without cloning/merging `NativeList` segments.
pub(super) fn scan_names_for_lists(t: &MetalTitle, lists: &glue::Lists) -> baremetal_core::fast_hash::HashSet<usize> {
    let mut tables = Vec::new();
    let mut last_heap: (*const (), bool) = (std::ptr::null(), false);
    let push_heap_table = |tables: &mut Vec<(u64, usize, usize, bool)>,
                           last_heap: &mut (*const (), bool),
                           h: &Rc<NativeHeap<Metal>>,
                           slot: usize,
                           at: usize,
                           binding: Option<&Binding>| {
        if h.kind == baremetal_backend::resources::HeapKind::Resource {
            let span = super::host::NativeHost::table_span(h, slot, at, binding);
            if !span.is_empty() {
                let ptr = Rc::as_ptr(h).cast::<()>();
                let readable = if ptr == last_heap.0 {
                    last_heap.1
                } else {
                    let r = t.host.records_readable_heap(h);
                    *last_heap = (ptr, r);
                    r
                };
                let entry = (h.start, span.start, span.end, readable);
                if tables.last() != Some(&entry) {
                    tables.push(entry);
                }
            }
        }
    };
    let push_list_cmds = |tables: &mut Vec<(u64, usize, usize, bool)>,
                          last_heap: &mut (*const (), bool),
                          list: &super::list::NativeList<Metal>| {
        for cmd in &list.cmds {
            let (root, binding) = match cmd {
                Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                Cmd::Draw { root, binding, .. } => (root, binding.as_deref()),
                _ => continue,
            };
            for (slot, r) in root.iter().enumerate() {
                if let Some(Root::Table(h, at)) = r {
                    push_heap_table(tables, last_heap, h, slot, *at, binding);
                }
            }
        }
    };
    lists.each(|l| {
        for (seg_list, _) in &l.done {
            push_list_cmds(&mut tables, &mut last_heap, seg_list);
        }
        push_list_cmds(&mut tables, &mut last_heap, &l.list);
        for (_, _, fcmd) in &l.fast.cmds {
            let (roots, binding) = match fcmd {
                FastCmd::Draw { pipe, roots, .. } => {
                    (*roots, l.fast.render_pipes[*pipe as usize].1.as_ref().map(|b| &**b.get(t)))
                }
                FastCmd::Dispatch { pso, roots, .. } => {
                    (*roots, l.fast.compute_pipes[*pso as usize].get(t).binding.as_ref())
                }
                _ => continue,
            };
            for (slot, &entry) in l.fast.root_entries[roots.range()].iter().enumerate() {
                if let FastRootEntry::Table(th_slot, at) = entry {
                    let h = l.fast.heaps[th_slot as usize].get(t);
                    push_heap_table(&mut tables, &mut last_heap, h, slot, at, binding);
                }
            }
        }
    });
    for list in t.held.segments() {
        push_list_cmds(&mut tables, &mut last_heap, list);
    }
    t.host.resources_named_from_tables(tables)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BakeOnceFinger {
    frame: u64,
    give_ups: u64,
    resources_epoch: u64,
    mem_gen: u64,
    object_epoch: u64,
    held_len: u64,
}

fn parse_bake_once_a_frame(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        Some("1") => 1,
        Some("2") | Some("frame") => 2,
        Some("3") | Some("smart") => 3,
        _ => 0,
    }
}

fn bake_once_smart_should_skip(
    last: &BakeOnceFinger,
    current: &BakeOnceFinger,
    has_unbaked: bool,
) -> bool {
    current.frame != 0 && !has_unbaked && last == current
}

/// Scans `lists` and any held segments for heap-reading draws and dispatches without materialising or cloning
/// `NativeList` segments when `names_wanted()` is false (#230, #268, #1008).
pub(super) fn keep_heap_draw_sources_for_lists(t: &mut MetalTitle, lists: &glue::Lists) {
    if !super::textures::switch::on(super::textures::switch::BAKE_SOURCES) {
        return;
    }
    let bake_once = {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            parse_bake_once_a_frame(std::env::var("BAREMETAL_BAKE_ONCE_A_FRAME").ok().as_deref())
        })
    };
    let mut skip_held = false;
    if bake_once == 3 {
        static LAST: std::sync::Mutex<BakeOnceFinger> = std::sync::Mutex::new(BakeOnceFinger {
            frame: u64::MAX,
            give_ups: u64::MAX,
            resources_epoch: u64::MAX,
            mem_gen: u64::MAX,
            object_epoch: u64::MAX,
            held_len: u64::MAX,
        });
        let current = BakeOnceFinger {
            frame: crate::frame::current(),
            give_ups: t.host.texture_give_ups(),
            resources_epoch: t.host.resources_epoch(),
            mem_gen: t.host.memory().generation(),
            object_epoch: crate::resource::object_epoch(),
            held_len: t.held.segments().count() as u64,
        };
        let has_unbaked = t.has_unbaked_textures();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if bake_once_smart_should_skip(&last, &current, has_unbaked) {
            return;
        }
        *last = current;
    } else if bake_once != 0 {
        static LAST: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((u64::MAX, u64::MAX));
        let frame = crate::frame::current();
        let give_ups = t.host.texture_give_ups();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if frame != 0 && last.0 == frame && last.1 == give_ups {
            if bake_once >= 2 {
                return;
            }
            skip_held = true;
        } else {
            *last = (frame, give_ups);
        }
    }
    use super::textures::bake::{FastMode, HeapDrawScan, scan_fast_mode};
    let fast_mode = scan_fast_mode();
    let mut scan = t.take_bake_scan_scratch(fast_mode == FastMode::On);
    {
        let _list_scan = baremetal_metal::frame_time::Timer::new(
            baremetal_metal::frame_time::Metric::SyncNamedListScan,
        );
        let mut fast_verify = (fast_mode == FastMode::Verify)
            .then(|| HeapDrawScan::new_fast(t.host.memory(), true));
        scan_heap_draw_sources(t, lists, &mut scan, fast_verify.as_mut());
        if let Some(fs) = fast_verify {
            let legacy_res = scan.found_sorted_by_work();
            let fast_res = fs.found_sorted_by_work();
            if legacy_res != fast_res {
                let mut scan2 = HeapDrawScan::new_fast(t.host.memory(), false);
                scan_heap_draw_sources(t, lists, &mut scan2, None);
                if scan2.found_sorted_by_work() == legacy_res {
                    baremetal_metal::frame_time::count(
                        baremetal_metal::frame_time::Metric::BakeScanFastMismatch,
                        1,
                    );
                    tracing::warn!(
                        legacy_draws = legacy_res[0].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        fast_draws = fast_res[0].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        legacy_dispatches = legacy_res[1].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        fast_dispatches = fast_res[1].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        "BAREMETAL_BAKE_SCAN_FAST=verify: fast list scan disagreed with legacy scan"
                    );
                } else {
                    tracing::debug!("BAREMETAL_BAKE_SCAN_FAST=verify: transient concurrent mutation during list scan");
                }
            }
        }
    }
    if !skip_held && should_scan_held(t) {
        t.scan_held(&mut scan);
    }
    t.finish_heap_draw_scan(scan);
    rest_textures_for_lists(t, lists);
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeldSkipFinger {
    frame: u64,
    resources_epoch: u64,
    mem_gen: u64,
    held_count: u64,
    held_ptrs_hash: u64,
    textures_epoch: u64,
}

#[cfg(test)]
pub(in crate::native) static KEEP_HELD_SCAN_RUNS: AtomicU64 = AtomicU64::new(0);

fn should_scan_held(t: &MetalTitle) -> bool {
    use super::textures::bake::held_reval_once_a_frame;
    if t.held.is_empty() {
        return false;
    }
    if held_reval_once_a_frame() {
        static LAST: Mutex<HeldSkipFinger> = Mutex::new(HeldSkipFinger {
            frame: u64::MAX,
            resources_epoch: u64::MAX,
            mem_gen: u64::MAX,
            held_count: u64::MAX,
            held_ptrs_hash: u64::MAX,
            textures_epoch: u64::MAX,
        });
        let mut held_count = 0u64;
        let mut held_ptrs_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for seg in t.held.segments() {
            held_count += 1;
            held_ptrs_hash ^= Rc::as_ptr(seg) as u64;
            held_ptrs_hash = held_ptrs_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let current = HeldSkipFinger {
            frame: crate::frame::current(),
            resources_epoch: t.host.resources_epoch(),
            mem_gen: t.host.memory().generation(),
            held_count,
            held_ptrs_hash,
            textures_epoch: t.held_textures_epoch(),
        };
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if current.frame != 0 && *last == current {
            return false;
        }
        *last = current;
    }
    #[cfg(test)]
    KEEP_HELD_SCAN_RUNS.fetch_add(1, Ordering::Relaxed);
    true
}

/// Held-segment bake scan + finish (used when lists were already handled off-lock by packet_prep).
pub(in crate::native) fn keep_held_draw_sources(t: &mut MetalTitle) {
    use super::textures::bake::{FastMode, scan_fast_mode};
    if !should_scan_held(t) {
        return;
    }
    let fast_mode = scan_fast_mode();
    let mut scan = t.take_bake_scan_scratch(fast_mode == FastMode::On);
    t.scan_held(&mut scan);
    t.finish_heap_draw_scan(scan);
}

/// Shown / held / shared for rest: fail closed treats missing texture as held.
fn texture_use_flags(t: &MetalTitle, key: usize) -> (bool, bool, bool) {
    let shown = t.host.texture_in_use(key);
    let held = match t.textures.get(&key) {
        Some(tr) => Rc::strong_count(&tr.texture) > 2,
        None => true,
    };
    let shared = t.shared_by_view.contains_key(&key)
        || t.shared_by_view.values().any(|&obj| obj == key)
        || t.shared.get(&key).is_some_and(|v| !v.is_empty())
        || t.copies_of.contains_key(&key);
    (shown, held, shared)
}

/// Rest idle listed textures (eighth of the list); wake any a heap entry shows again; late look for often-written.
pub(in crate::native) fn rest_textures_for_lists(t: &mut MetalTitle, lists: &glue::Lists) {
    let named = scan_names_for_lists(t, lists);
    let often = super::host::table_clean::REST_OFTEN;
    {
        let mut rest = t.host.texture_rest();
        for &key in &named {
            let uploads = t.textures.get(&key).map(|tr| tr.uploads).unwrap_or(0);
            rest.list(key, uploads);
            if t.host.texture_in_use(key) {
                let _ = rest.wake_shown(key);
            }
        }
        rest.consider_rest_eighth(|key| texture_use_flags(t, key));
    }
    for &key in &named {
        if t.textures.get(&key).is_some_and(|tr| tr.uploads >= often) {
            t.host.rest_late_look(key);
        }
    }
    let (rested, woken, late) = {
        let r = t.host.texture_rest();
        (r.texture_rested, r.texture_woken, r.texture_woken_late)
    };
    if rested != 0 || woken != 0 || late != 0 {
        tracing::debug!(
            texture_rested = rested,
            texture_woken = woken,
            texture_woken_late = late,
            "texture rest"
        );
    }
}

#[inline]
fn fast_heap_cmd_sig(
    t: &MetalTitle,
    fast: &FastState<Metal>,
    index: usize,
    recorded: bool,
) -> Option<FastHeapCmdSig> {
    use super::textures::bake::is_heap_draw;
    let (_, _, fcmd) = fast.cmds.get(index)?;
    match fcmd {
        FastCmd::Draw {
            pipe,
            roots,
            heaps: (Some(h_slot), _),
            indirect,
            ..
        } => {
            let b = fast.render_pipes.get(*pipe as usize)?.1.as_ref()?;
            if !recorded && !is_heap_draw(b.get(t)) {
                return None;
            }
            Some((false, *h_slot, *indirect, *roots))
        }
        FastCmd::Dispatch {
            pso,
            roots,
            heaps: (Some(h_slot), _),
            indirect,
            ..
        } => {
            let b = fast.compute_pipes.get(*pso as usize)?.get(t).binding.as_ref()?;
            if !recorded && !is_heap_draw(b) {
                return None;
            }
            Some((true, *h_slot, *indirect, *roots))
        }
        _ => None,
    }
}

#[inline]
fn fast_heap_sig_mru_hit(mru: &[Option<FastHeapCmdSig>; 8], sig: FastHeapCmdSig) -> bool {
    mru.iter().any(|e| *e == Some(sig))
}

#[inline]
fn fast_heap_sig_mru_note(mru: &mut [Option<FastHeapCmdSig>; 8], cursor: &mut u8, sig: FastHeapCmdSig) {
    if fast_heap_sig_mru_hit(mru, sig) {
        return;
    }
    let i = (*cursor as usize) & 7;
    mru[i] = Some(sig);
    *cursor = cursor.wrapping_add(1);
}

fn scan_one_fast_cmd<'a>(
    t: &MetalTitle,
    fast: &'a FastState<Metal>,
    index: usize,
    recorded: bool,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
    fast_verify: &mut Option<&mut super::textures::bake::HeapDrawScan<Metal>>,
    root_refs: &mut Vec<(usize, super::textures::bake::RootRef<'a, Metal>)>,
) {
    use super::textures::bake::{RootRef, is_heap_draw};
    let Some((_, _, fcmd)) = fast.cmds.get(index) else { return };
    let (b, roots, h_slot, indirect, dispatch) = match fcmd {
        FastCmd::Draw {
            pipe,
            roots,
            heaps: (Some(h_slot), _),
            indirect,
            ..
        } => {
            let Some(b_arc) = &fast.render_pipes[*pipe as usize].1 else { return };
            (&**b_arc.get(t), *roots, h_slot, indirect, false)
        }
        FastCmd::Dispatch { pso, roots, heaps: (Some(h_slot), _), indirect, .. } => {
            let Some(b) = &fast.compute_pipes[*pso as usize].get(t).binding else { return };
            (b, *roots, h_slot, indirect, true)
        }
        _ => return,
    };
    if !recorded && !is_heap_draw(b) {
        return;
    }
    let heap = fast.heaps[*h_slot as usize].get(t);
    root_refs.clear();
    for (slot, &entry) in fast.root_entries[roots.range()].iter().enumerate() {
        match entry {
            FastRootEntry::None => {}
            FastRootEntry::View(a) => root_refs.push((slot, RootRef::View(a))),
            FastRootEntry::Table(th_slot, idx) => {
                let th = fast.heaps[th_slot as usize].get(t);
                root_refs.push((slot, RootRef::Table(th, idx)));
            }
            FastRootEntry::Constants(w) => {
                root_refs.push((slot, RootRef::Constants(&fast.root_words[w.range()])));
            }
        }
    }
    let roots = root_refs.iter().copied();
    if dispatch {
        scan.visit_dispatch(t, b, heap, roots.clone(), *indirect);
        if let Some(fs) = fast_verify.as_mut() {
            fs.visit_dispatch(t, b, heap, roots, *indirect);
        }
    } else {
        scan.visit_draw(t, b, heap, roots.clone(), *indirect);
        if let Some(fs) = fast_verify.as_mut() {
            fs.visit_draw(t, b, heap, roots, *indirect);
        }
    }
}

fn scan_fast_list_slice(
    t: &MetalTitle,
    fast: &FastState<Metal>,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
    start: usize,
    end: usize,
    recorded: bool,
    mut fast_verify: Option<&mut super::textures::bake::HeapDrawScan<Metal>>,
) {
    use super::textures::bake::RootRef;
    let mut root_refs: Vec<(usize, RootRef<'_, Metal>)> = Vec::with_capacity(16);
    // Record-time `bake_unique` is already set-unioned; skip MRU/HashSet when walking it.
    let pre_unique = recorded && !fast.bake_unique.is_empty() && fast_verify.is_none();
    let dedup_sigs = fast_verify.is_none() && !pre_unique;
    let mut sig_mru: [Option<FastHeapCmdSig>; 8] = [None; 8];
    let mut sig_mru_cursor: u8 = 0;
    let slice_len = end.saturating_sub(start);
    let mut seen_sigs: Option<HashSet<FastHeapCmdSig>> =
        (dedup_sigs && slice_len >= 16).then(HashSet::default);
    if recorded {
        let indices = if pre_unique {
            fast.bake_unique.get(start..end).unwrap_or(&[])
        } else {
            fast.bake_cmds.get(start..end).unwrap_or(&[])
        };
        for &index in indices {
            if dedup_sigs {
                if let Some(sig) = fast_heap_cmd_sig(t, fast, index, true) {
                    if fast_heap_sig_mru_hit(&sig_mru, sig) {
                        continue;
                    }
                    if let Some(seen) = seen_sigs.as_mut() {
                        if !seen.insert(sig) {
                            continue;
                        }
                    }
                    fast_heap_sig_mru_note(&mut sig_mru, &mut sig_mru_cursor, sig);
                }
            }
            scan_one_fast_cmd(t, fast, index, true, scan, &mut fast_verify, &mut root_refs);
        }
    } else {
        for index in start..end.min(fast.cmds.len()) {
            if dedup_sigs {
                if let Some(sig) = fast_heap_cmd_sig(t, fast, index, false) {
                    if fast_heap_sig_mru_hit(&sig_mru, sig) {
                        continue;
                    }
                    if let Some(seen) = seen_sigs.as_mut() {
                        if !seen.insert(sig) {
                            continue;
                        }
                    }
                    fast_heap_sig_mru_note(&mut sig_mru, &mut sig_mru_cursor, sig);
                }
            }
            scan_one_fast_cmd(t, fast, index, false, scan, &mut fast_verify, &mut root_refs);
        }
    }
}

fn fast_recorded_scan_len(fast: &FastState<Metal>) -> usize {
    if !fast.bake_unique.is_empty() {
        fast.bake_unique.len()
    } else {
        fast.bake_cmds.len()
    }
}

fn scan_one_fast_list(
    t: &MetalTitle,
    fast: &FastState<Metal>,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
    fast_verify: Option<&mut super::textures::bake::HeapDrawScan<Metal>>,
) {
    let recorded = super::textures::bake::record_sources() && fast_verify.is_none();
    if recorded {
        scan_fast_list_slice(t, fast, scan, 0, fast_recorded_scan_len(fast), true, None);
    } else {
        scan_fast_list_slice(t, fast, scan, 0, fast.cmds.len(), false, fast_verify);
    }
}

fn scan_one_metal_list(
    t: &MetalTitle,
    l: &MetalList,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
    mut fast_verify: Option<&mut super::textures::bake::HeapDrawScan<Metal>>,
) {
    for (seg_list, _) in &l.done {
        scan.visit_native_list(t, seg_list);
        if let Some(fs) = fast_verify.as_mut() {
            fs.visit_native_list(t, seg_list);
        }
    }
    scan.visit_native_list(t, &l.list);
    if let Some(fs) = fast_verify.as_mut() {
        fs.visit_native_list(t, &l.list);
    }
    scan_one_fast_list(t, &l.fast, scan, fast_verify);
}

fn warm_list_readable(t: &MetalTitle, l: &MetalList, cache: &mut baremetal_core::fast_hash::HashMap<u64, bool>) {
    let mut last_heap_start: u64 = u64::MAX;
    let mut note = |heap: &Rc<NativeHeap<Metal>>| {
        if heap.start == last_heap_start {
            return;
        }
        last_heap_start = heap.start;
        cache
            .entry(heap.start)
            .or_insert_with(|| t.host.records_readable_heap(heap));
    };
    for (seg_list, _) in &l.done {
        warm_native_list_readable(seg_list, &mut note);
    }
    warm_native_list_readable(&l.list, &mut note);
    for h in &l.fast.heaps {
        note(h.get(t));
    }
}

#[inline]
fn warm_native_list_readable(
    list: &NativeList<Metal>,
    note: &mut impl FnMut(&Rc<NativeHeap<Metal>>),
) {
    let warm_cmd = |cmd: &Cmd<Metal>, note: &mut dyn FnMut(&Rc<NativeHeap<Metal>>)| match cmd {
        Cmd::Draw {
            heaps: (Some(h), _),
            root,
            ..
        }
        | Cmd::Dispatch {
            heaps: (Some(h), _),
            root,
            ..
        } => {
            note(h);
            for r in root.iter().flatten() {
                if let Root::Table(th, _) = r {
                    note(th);
                }
            }
        }
        _ => {}
    };
    if list.heap_draw_cmds_synced == list.cmds.len() {
        for ci in &list.heap_draw_cmds {
            if let Some(cmd) = list.cmds.get(*ci as usize) {
                warm_cmd(cmd, note);
            }
        }
    } else {
        for cmd in &list.cmds {
            warm_cmd(cmd, note);
        }
    }
}

fn native_list_scan_cmd_count(list: &NativeList<Metal>) -> usize {
    if list.heap_draw_cmds_synced == list.cmds.len() {
        list.heap_draw_cmds.len()
    } else {
        list.cmds.len()
    }
}

fn metal_list_cmd_count(l: &MetalList) -> usize {
    // Prefer heap-draw indices when synced so tiny bindless submits skip worker wakeup.
    let fast_n = if super::textures::bake::record_sources() {
        fast_recorded_scan_len(&l.fast)
    } else {
        l.fast.cmds.len()
    };
    let mut n = native_list_scan_cmd_count(&l.list) + fast_n;
    for (seg, _) in &l.done {
        n += native_list_scan_cmd_count(seg);
    }
    n
}

fn push_native_scan_chunks(
    list: &NativeList<Metal>,
    chunk_size: usize,
    work_items: &mut Vec<ScanChunk>,
) {
    if list.heap_draw_cmds_synced == list.cmds.len() {
        let n = list.heap_draw_cmds.len();
        if n == 0 {
            return;
        }
        let mut start = 0;
        while start < n {
            let end = (start + chunk_size).min(n);
            work_items.push(ScanChunk::NativeSlice {
                list: list as *const NativeList<Metal>,
                start,
                end,
            });
            start = end;
        }
    } else if !list.cmds.is_empty() {
        work_items.push(ScanChunk::NativeWhole(list as *const NativeList<Metal>));
    }
}

fn push_metal_list_scan_chunks(l: &MetalList, chunk_size: usize, work_items: &mut Vec<ScanChunk>) {
    for (seg, _) in &l.done {
        push_native_scan_chunks(seg, chunk_size, work_items);
    }
    push_native_scan_chunks(&l.list, chunk_size, work_items);
    if super::textures::bake::record_sources() {
        let n = fast_recorded_scan_len(&l.fast);
        if n == 0 {
            return;
        }
        let mut start = 0;
        while start < n {
            let end = (start + chunk_size).min(n);
            work_items.push(ScanChunk::FastSlice {
                fast: &l.fast as *const FastState<Metal>,
                start,
                end,
            });
            start = end;
        }
    } else if !l.fast.cmds.is_empty() {
        work_items.push(ScanChunk::FastWhole(&l.fast as *const FastState<Metal>));
    }
}

/// Parallel scan work unit: synced native slice, whole unsynced native list, or fast recording.
enum ScanChunk {
    NativeSlice {
        list: *const NativeList<Metal>,
        start: usize,
        end: usize,
    },
    NativeWhole(*const NativeList<Metal>),
    FastWhole(*const FastState<Metal>),
    FastSlice {
        fast: *const FastState<Metal>,
        start: usize,
        end: usize,
    },
}
// SAFETY: chunks are claimed once; pointees stay live until helpers::run joins (Owned refs /
// Live MutexGuards held across the parallel section).
unsafe impl Sync for ScanChunk {}

pub(super) fn scan_heap_draw_sources(
    t: &mut MetalTitle,
    lists: &glue::Lists,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
    mut fast_verify: Option<&mut super::textures::bake::HeapDrawScan<Metal>>,
) {
    #[cfg(target_os = "macos")]
    {
        use super::textures::bake::parallel_sync_named_enabled;
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Mutex as StdMutex, MutexGuard};

        let parallel = fast_verify.is_none() && parallel_sync_named_enabled();
        if parallel {
            // Lock Live lists once up-front (list order, under TITLE) so workers only read
            // `*const` with zero lock contention during the scan.
            let mut live_guards: Vec<MutexGuard<'_, MetalList>> = Vec::new();
            match lists {
                glue::Lists::Owned(_) => {}
                glue::Lists::Live(live) => {
                    live_guards.reserve(live.iter().filter(|l| !l.is_null()).count());
                    for &raw in live.iter().filter(|l| !l.is_null()) {
                        live_guards.push(
                            crate::list::native(raw)
                                .lock()
                                .unwrap_or_else(|e| e.into_inner()),
                        );
                    }
                }
            }

            t.host.begin_mirror_scope();
            // Reuse the main scan's readable map (capacity retained across submits, matching bake.rs).
            if scan.readable_cache.capacity() < 8 {
                scan.readable_cache = baremetal_core::fast_hash::HashMap::with_capacity_and_hasher(
                    8,
                    Default::default(),
                );
            } else {
                scan.readable_cache.clear();
            }
            let mut total_cmds = 0usize;
            match lists {
                glue::Lists::Owned(owned) => {
                    for &l in *owned {
                        total_cmds += metal_list_cmd_count(l);
                        warm_list_readable(t, l, &mut scan.readable_cache);
                    }
                }
                glue::Lists::Live(_) => {
                    for l in &live_guards {
                        total_cmds += metal_list_cmd_count(l);
                        warm_list_readable(t, l, &mut scan.readable_cache);
                    }
                }
            }
            // Tiny submits: serial path avoids waking helpers for a handful of commands.
            // Medium lists (≥48) join the 6-way batch; chunk size aims for ~SLOTS slices.
            const PARALLEL_MIN_CMDS: usize = 24;
            if total_cmds >= PARALLEL_MIN_CMDS {
                use std::cell::UnsafeCell;
                use super::textures::bake::SharedTableScanDedup;
                thread_local! {
                    static WORK_ITEMS: std::cell::RefCell<Vec<ScanChunk>> =
                        const { std::cell::RefCell::new(Vec::new()) };
                }

                const SLOTS: usize = 6;
                let chunk_size = total_cmds.div_ceil(SLOTS).clamp(8, 128);
                let need_cap = total_cmds.div_ceil(chunk_size).saturating_add(4);
                let mut work_items = WORK_ITEMS.with(|c| std::mem::take(&mut *c.borrow_mut()));
                work_items.clear();
                if work_items.capacity() < need_cap {
                    work_items.reserve(need_cap - work_items.capacity());
                }
                match lists {
                    glue::Lists::Owned(owned) => {
                        for &l in *owned {
                            push_metal_list_scan_chunks(l, chunk_size, &mut work_items);
                        }
                    }
                    glue::Lists::Live(_) => {
                        for l in &live_guards {
                            push_metal_list_scan_chunks(l, chunk_size, &mut work_items);
                        }
                    }
                }

                let resources_lock = StdMutex::new(());
                // One claim map for all workers: duplicate table spans scanned once per submit.
                let shared_tables = t.take_shared_table_dedup();
                let fast = scan.fast;
                let memory = t.host.memory();
                let mut workers = t.take_bake_scan_workers(fast);
                let readable_ptr = &scan.readable_cache as *const _;
                let lock_ptr = &resources_lock as *const StdMutex<()>;
                let tables_ptr = &shared_tables as *const SharedTableScanDedup;
                for w in workers.iter_mut() {
                    w.prepare_worker_reuse(memory.clone(), fast, readable_ptr, lock_ptr, tables_ptr);
                }
                let outs: [UnsafeCell<super::textures::bake::HeapDrawScan<Metal>>; SLOTS] =
                    (*workers).map(UnsafeCell::new);
                struct Outs(*const [UnsafeCell<super::textures::bake::HeapDrawScan<Metal>>; SLOTS]);
                // SAFETY: each slot claimed once; pointee lives until after join + merge.
                unsafe impl Sync for Outs {}
                struct Ctx {
                    title: *const MetalTitle,
                    work: *const [ScanChunk],
                }
                // SAFETY: TITLE is held; work/lists immutable for the duration of helpers::run.
                unsafe impl Sync for Ctx {}
                let outs_ptr = Outs(&outs);
                let ctx = Ctx {
                    title: t as *const MetalTitle,
                    work: work_items.as_slice() as *const [ScanChunk],
                };
                let next_item = AtomicUsize::new(0);
                let next_slot = AtomicUsize::new(0);
                let work = || {
                    let slot = next_slot.fetch_add(1, Ordering::Relaxed);
                    if slot >= SLOTS {
                        return;
                    }
                    let (outs_ref, ctx_ref) = (&outs_ptr, &ctx);
                    // SAFETY: slot claimed once; outs/ctx live until join.
                    let (local, title, items) = unsafe {
                        (
                            &mut *(*outs_ref.0)[slot].get(),
                            &*ctx_ref.title,
                            &*ctx_ref.work,
                        )
                    };
                    loop {
                        let i = next_item.fetch_add(1, Ordering::Relaxed);
                        let Some(chunk) = items.get(i) else { break };
                        match *chunk {
                            ScanChunk::NativeSlice { list, start, end } => {
                                // SAFETY: list outlives helpers::run (Owned / Live guards).
                                let list = unsafe { &*list };
                                local.visit_native_list_cmd_indices(
                                    title,
                                    list,
                                    &list.heap_draw_cmds[start..end],
                                );
                            }
                            ScanChunk::NativeWhole(list) => {
                                // SAFETY: list outlives helpers::run (Owned / Live guards).
                                local.visit_native_list(title, unsafe { &*list });
                            }
                            ScanChunk::FastWhole(fast) => {
                                // SAFETY: fast outlives helpers::run (Owned / Live guards).
                                scan_one_fast_list(title, unsafe { &*fast }, local, None);
                            }
                            ScanChunk::FastSlice { fast, start, end } => {
                                // SAFETY: fast outlives helpers::run (Owned / Live guards).
                                scan_fast_list_slice(
                                    title,
                                    unsafe { &*fast },
                                    local,
                                    start,
                                    end,
                                    true,
                                    None,
                                );
                            }
                        }
                    }
                };
                // Prefer kept helpers; if busy, drain the 6 slots on this thread.
                if !super::textures::helpers::run(&work) {
                    for _ in 0..SLOTS {
                        work();
                    }
                }
                let mut reused = outs.map(|cell| cell.into_inner());
                for w in reused.iter_mut() {
                    scan.merge_from(w);
                }
                t.put_bake_scan_workers(Box::new(reused));
                // Return after put_bake_scan_workers cleared worker raw pointers into these.
                t.put_shared_table_dedup(shared_tables);
                drop(resources_lock);
                // Clear chunk pointers before returning scratch to TLS and dropping Live guards;
                // both outlive helpers::run + merge.
                work_items.clear();
                WORK_ITEMS.with(|c| *c.borrow_mut() = work_items);
                drop(live_guards);
                return;
            }
            drop(live_guards);
        }
    }

    lists.each(|l| scan_one_metal_list(t, l, scan, fast_verify.as_deref_mut()));
}

/// Records the current render targets into `l.fast` under `TITLE` (`OMSetRenderTargets`).
pub(super) fn sync_targets(l: &mut MetalList) {
    l.fast.targets_marked = false;
    l.fast.pending_targets = None;
    if !enabled() {
        return;
    }
    let cur = l.list.current_targets();
    if cur.color.is_empty() && cur.depth.is_none() {
        l.fast.current_targets = u32::MAX;
    } else if l.fast.target_sets.last().is_none_or(|prev| match prev {
        FastTargets::Resolved(prev) => !prev.same(cur),
        FastTargets::Pending(_) => true,
    }) {
        l.fast.target_sets.push(FastTargets::Resolved(l.list.clone_targets()));
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    } else {
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    }
}

/// Attempts `OMSetRenderTargets` without `TITLE`, recording raw RTV/DSV descriptor records locally
/// for resolution at submission/materialization time while computing target formats lock-free.
pub(super) fn try_targets(this: This, color: &[u64], depth: u64) -> bool {
    if !enabled() || color.len() > MAX_COLOR_TARGETS {
        return false;
    }
    let mut views = [None; MAX_COLOR_TARGETS];
    for (dst, &h) in views.iter_mut().zip(color.iter()) {
        *dst = crate::descriptor::rtv_record(h);
    }
    let depth_view = crate::descriptor::dsv_record(depth);
    let subresources = baremetal_core::switch_on!(baremetal_core::switches::DSV_SUBRESOURCES);
    let drop_depth = std::env::var_os("BAREMETAL_DEBUG_NO_DEPTH_ATTACH")
        .is_some_and(|v| !v.is_empty() && v != "0");

    let mut color_formats = Vec::with_capacity(color.len());
    for slot in &views[..color.len()] {
        let Some(fmt) = slot.and_then(rtv_format_for) else {
            return false;
        };
        color_formats.push(fmt);
    }
    let depth_fmt = depth_view.and_then(|record| dsv_format_for(record, subresources));
    if depth_view.is_some() && depth_fmt.is_none() {
        return false;
    }

    glue::with_plain_list_inner(this, |l| {
        l.fast.targets_marked = false;
        l.targets_ready = true;
        l.targets = TargetFormats {
            color: color_formats,
            depth: depth_fmt.filter(|_| !drop_depth),
        };
        l.target_keys.clear();
        for slot in views[..color.len()].iter().flatten() {
            l.target_keys.push(slot.resource as usize);
        }
        if let Some(d) = depth_view {
            l.target_keys.push(d.resource as usize);
        }
        let raw = RawTargets {
            color_len: color.len() as u8,
            color: views,
            depth: depth_view,
            subresources,
            drop_depth,
        };
        let raw_idx = l.fast.raw_targets.len() as u32;
        l.fast.raw_targets.push(raw);
        if color.is_empty() && (depth_view.is_none() || drop_depth) {
            l.fast.current_targets = u32::MAX;
        } else {
            l.fast.target_sets.push(FastTargets::Pending(raw_idx));
            l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
        }
        l.fast.pending_targets = Some(raw_idx);
    });
    true
}

/// Attempts `ClearRenderTargetView` without `TITLE`, recording the raw RTV descriptor locally.
pub(super) fn try_clear_rtv(
    this: This,
    handle: u64,
    color: [f32; 4],
    rects: &[crate::list::Rect],
) -> bool {
    if !enabled() || super::pass_on() || glue::tracing_targets() {
        return false;
    }
    let Some(record) = crate::descriptor::rtv_record(handle) else {
        return true;
    };
    if rtv_format_for(record).is_none() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let seg = l.done.len();
        let pos = l.list.cmds_len();
        let rects = l.fast.record_clear_rects(rects);
        l.fast.cmds.push((seg, pos, FastCmd::ClearRtv { record, color, rects }));
    });
    glue::mark_targets_drawn(&[record.resource as usize]);
    true
}

/// Attempts `ClearDepthStencilView` without `TITLE`, recording the raw DSV descriptor locally.
pub(super) fn try_clear_dsv(
    this: This,
    record: crate::descriptor::RtvRecord,
    flags: u32,
    depth: f32,
    stencil: u8,
    subresources: bool,
) -> bool {
    if !enabled() || super::pass_on() || glue::tracing_targets() {
        return false;
    }
    if dsv_format_for(record, subresources).is_none() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let seg = l.done.len();
        let pos = l.list.cmds_len();
        l.fast.cmds.push((seg, pos, FastCmd::ClearDsv { record, flags, depth, stencil, subresources }));
    });
    glue::mark_targets_drawn(&[record.resource as usize]);
    true
}

/// Materializes pending list-local binds and commands into `l.done` and `l.list` under `TITLE`.
pub(super) fn materialize(t: &mut MetalTitle, l: &mut MetalList) {
    if let Some(raw_idx) = l.fast.pending_targets.take() {
        match resolve_raw_targets(t, &l.fast.raw_targets[raw_idx as usize]) {
            Some((targets, formats, keys)) => {
                l.targets_ready = true;
                l.targets = formats;
                l.target_keys = keys;
                l.list.set_render_targets(&targets.color, targets.depth.as_ref());
            }
            None => {
                l.targets_ready = false;
                l.targets = TargetFormats::default();
                l.target_keys.clear();
                l.list.set_render_targets(&[], None);
                glue::warn_once("a render target the host cannot make; the passes that use it are refused");
            }
        }
    }
    l.fast.vertex_slots.sync_to_list(&mut l.list);
    if let Some(pair) = l.fast.bound_heaps {
        let (res, samp) = FastState::resolve_heaps(&l.fast.heaps, t, pair);
        l.list.set_heaps(res.as_ref(), samp.as_ref());
    }
    for (slot, entry) in l.fast.compute_tables.iter().enumerate() {
        if let Some((h_slot, idx)) = *entry {
            let heap = l.fast.heaps[h_slot as usize].get(t).clone();
            l.list.set_compute_root_table(slot, &heap, idx);
        }
    }
    for (slot, entry) in l.fast.graphics_tables.iter().enumerate() {
        if let Some((h_slot, idx)) = *entry {
            let heap = l.fast.heaps[h_slot as usize].clone();
            l.list.set_graphics_root_table(slot, heap.get(t), idx);
        }
    }
    if l.fast.cmds.is_empty() {
        return;
    }
    l.fast.bake_draws.clear();
    l.fast.bake_cmds.clear();
    l.fast.bake_unique.clear();
    l.fast.bake_unique_seen.clear();
    #[derive(Default)]
    struct MaterializeScratch {
        targets_cache: Vec<Option<Option<Targets<Metal>>>>,
        by_seg: Vec<Vec<(usize, Cmd<Metal>)>>,
        merge_buf: Vec<Cmd<Metal>>,
    }
    thread_local! {
        static MATERIALIZE_SCRATCH: std::cell::RefCell<MaterializeScratch> =
            std::cell::RefCell::new(MaterializeScratch::default());
    }
    MATERIALIZE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.targets_cache.clear();
        scratch.targets_cache.resize(l.fast.target_sets.len(), None);
        let done_len = l.done.len();
        let cur_len = l.list.cmds_len();
        let append_only = l
            .fast
            .cmds
            .iter()
            .all(|(seg, pos, _)| *seg >= done_len && *pos >= cur_len);
        if append_only {
            // Fast path: every pending command appends directly to the current segment tail,
            // eliminating intermediate `by_seg` allocations and `merge_cmds` copies.
            l.list.cmds.reserve(l.fast.cmds.len());
            for (idx, (_, _, fcmd)) in l.fast.cmds.iter().enumerate() {
                if let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut scratch.targets_cache, idx) {
                    l.list.push_materialized(cmd);
                }
            }
        } else {
            let need_segs = done_len + 1;
            if scratch.by_seg.len() < need_segs {
                scratch.by_seg.resize_with(need_segs, Vec::new);
            }
            for seg_vec in &mut scratch.by_seg[..need_segs] {
                seg_vec.clear();
            }
            for (idx, &(seg, pos, ref fcmd)) in l.fast.cmds.iter().enumerate() {
                let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut scratch.targets_cache, idx) else {
                    continue;
                };
                let target_seg = seg.min(done_len);
                scratch.by_seg[target_seg].push((pos, cmd));
            }
            for (seg_idx, (seg_list, _)) in l.done.iter_mut().enumerate() {
                let MaterializeScratch { by_seg, merge_buf, .. } = &mut *scratch;
                seg_list.merge_cmds_with_scratch(&mut by_seg[seg_idx], merge_buf);
            }
            let MaterializeScratch { by_seg, merge_buf, .. } = &mut *scratch;
            l.list.merge_cmds_with_scratch(&mut by_seg[done_len], merge_buf);
        }
        // Drop all `Rc`-bearing elements before returning so zero `Rc`s remain in TLS outside `TITLE`.
        scratch.targets_cache.clear();
        scratch.merge_buf.clear();
        for seg_vec in &mut scratch.by_seg {
            seg_vec.clear();
        }
    });
    l.fast.cmds.clear();
    l.fast.clear_arenas();
}

/// Moves `Rc<NativeHeap>` binds out of `l.list.state` back into `l.fast` and snapshots render
/// targets before `TITLE` is released, keeping `l.list.state` 100% free of heap `Rc`s outside `TITLE`.
pub(super) fn dematerialize_state(t: &MetalTitle, l: &mut MetalList) {
    if !enabled() {
        return;
    }
    l.fast.vertex_slots.sync_from_list(&l.list);
    let (res, samp) = l.list.take_heaps();
    let r_slot = res.map(|rc| l.fast.intern_heap_rc(t, rc));
    let s_slot = samp.map(|rc| l.fast.intern_heap_rc(t, rc));
    l.fast.bound_heaps = Some((r_slot, s_slot));
    l.fast.compute_tables.clear();
    l.fast.compute_tables_gen += 1;
    for (slot, rc, idx) in l.list.take_all_root_tables(true) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(true, slot, Some((h_slot, idx)));
    }
    l.fast.graphics_tables.clear();
    l.fast.graphics_tables_gen += 1;
    for (slot, rc, idx) in l.list.take_all_root_tables(false) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(false, slot, Some((h_slot, idx)));
    }
    sync_targets(l);
}

pub(super) fn set_root_constants(l: &mut MetalList, compute: bool, slot: usize, offset: usize, words: &[u32]) {
    if let Some(old) = l.list.take_root_table(compute, slot) {
        retire_root(old);
    }
    l.fast.set_table(compute, slot, None);
    l.list.set_root_constants_at(compute, slot, offset, words);
}

pub(super) fn set_root_view(l: &mut MetalList, compute: bool, slot: usize, address: u64) {
    if let Some(old) = l.list.take_root_table(compute, slot) {
        retire_root(old);
    }
    l.fast.set_table(compute, slot, None);
    if compute {
        l.list.set_compute_root_view(slot, address);
    } else {
        l.list.set_graphics_root_view(slot, address);
    }
}

/// Attempts `Set*RootDescriptorTable` without `TITLE`. Returns `true` if handled (either bound or
/// ignored because no heap spans `handle`), `false` only when a newly created heap must be
/// realized for the first time under `TITLE`.
pub(super) fn try_root_table(this: This, compute: bool, slot: u32, handle: u64) -> bool {
    if !enabled() {
        return false;
    }
    let Some(bound) = glue::with_plain_list_inner(this, |l| {
        let Some((h_slot, index, _)) = l.fast.resolve_heap_slot(handle) else {
            return false;
        };
        if let Some(old) = l.list.take_root_table(compute, slot as usize) {
            retire_root(old);
        }
        l.fast.set_table(compute, slot as usize, Some((h_slot, index)));
        true
    }) else {
        return true;
    };
    bound || !glue::heap_defined(handle)
}

/// Attempts `SetDescriptorHeaps` without `TITLE`. Returns `false` only if one of `heaps` is a newly
/// created heap not yet realized under `TITLE`.
pub(super) fn try_set_heaps(this: This, heaps: &[This]) -> bool {
    if !enabled() {
        return false;
    }
    let mut spans = Vec::with_capacity(heaps.len());
    for &h in heaps {
        if let Some((start, sampler, _)) = crate::descriptor::span(h) {
            spans.push((start, sampler));
        }
    }
    glue::with_plain_list_inner(this, |l| {
        let (mut v_slot, mut s_slot) = (None, None);
        for &(start, sampler) in &spans {
            let Some((h_slot, _, is_sampler)) = l.fast.resolve_heap_slot(start) else {
                if glue::heap_defined(start) {
                    return false;
                }
                continue;
            };
            if sampler || is_sampler {
                s_slot = Some(h_slot);
            } else {
                v_slot = Some(h_slot);
            }
        }
        let (old_r, old_s) = l.list.take_heaps();
        if let Some(rc) = old_r {
            retire_heap(rc);
        }
        if let Some(rc) = old_s {
            retire_heap(rc);
        }
        l.fast.bound_heaps = Some((v_slot, s_slot));
        true
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch(this: This, x: u32, y: u32, z: u32) -> bool {
    if !fast_allowed(glue::FAST_DISPATCH) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skipped_pipeline(l.pipeline) {
            glue::dropped("a dispatch skipped by BAREMETAL_SKIP_PIPELINES");
            return true;
        }
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        if super::metalfx::takes_lock(l) {
            return false;
        }
        let Some(hit) = l.fast.resolve_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            CachedCompute::Compute { slot: pso, .. } => {
                let groups = [x as usize, y as usize, z as usize];
                let skip = skip_direct_dispatch(groups);
                if !skip {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let roots = record_compute_roots(l);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.push_cmd((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            roots,
                            heaps,
                            groups,
                            threads: [u32::MAX; 3],
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                if !skip || groups.contains(&0) {
                    ambient_compute(l, pso);
                }
                true
            }
            CachedCompute::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), 1);
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            CachedCompute::Other => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_threads(this: This, threads: [u32; 3]) -> bool {
    if !fast_allowed(glue::FAST_THREADS) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skipped_pipeline(l.pipeline) {
            glue::dropped("a dispatch skipped by BAREMETAL_SKIP_PIPELINES");
            return true;
        }
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = l.fast.resolve_compute(l.pipeline, true) else {
            return false;
        };
        match hit {
            CachedCompute::Compute { slot: pso, threads: per } => {
                let groups = std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d]));
                let skip = skip_direct_dispatch(groups);
                if !skip {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let roots = record_compute_roots(l);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.push_cmd((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            roots,
                            heaps,
                            groups,
                            threads,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                if !skip || groups.contains(&0) {
                    ambient_compute(l, pso);
                }
                true
            }
            CachedCompute::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), 1);
                glue::dropped_for("a dispatch of thread counts without a host compute pipeline", w);
                true
            }
            CachedCompute::Other => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_mesh(
    this: This,
    groups: [u32; 3],
    record: Option<u64>,
    count: Option<u64>,
    (stride, n): (u32, u32),
) -> bool {
    if !fast_allowed(glue::FAST_MESH) {
        return false;
    }
    let records = u64::from(n);
    glue::with_plain_list_inner(this, |l| {
        if glue::skipped_pipeline(l.pipeline) {
            glue::dropped("a draw skipped by BAREMETAL_SKIP_PIPELINES");
            return true;
        }
        if !l.targets_ready {
            for _ in 0..n {
                glue::refuse_mesh(MeshRefusal::NoPipeline, record.is_some());
            }
            return true;
        }
        let Some(hit) = l.fast.resolve_graphics(l.pipeline, &l.targets, &l.strides, false, false) else {
            return false;
        };
        let failure = match hit {
            CachedGraphics::Render { slot: pipe, is_mesh: true, mesh_split, .. } => {
                let call = DrawCall::Mesh { groups };
                if record.is_some() || !skip_direct_draw(&call) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, true);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.push_cmd((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pipe,
                            topology: Topology::Triangles,
                            roots,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: record,
                            count: count.map(|c| (c, 0)),
                            records: (stride, n),
                        },
                    ));
                }
                glue::ENCODED.fetch_add(records, Ordering::Relaxed);
                glue::MESH_COUNTS[0].fetch_add(records, Ordering::Relaxed);
                glue::MESH_SPLIT_DRAWN.fetch_add(u64::from(mesh_split) * records, Ordering::Relaxed);
                if !l.fast.targets_marked {
                    glue::mark_targets_drawn(&l.target_keys);
                    l.fast.targets_marked = true;
                }
                return true;
            }
            CachedGraphics::MeshRefused(r) => {
                pipeline_trace::record(Work::Mesh, Skip::Refused, n);
                r
            }
            CachedGraphics::Refused(reason) => {
                pipeline_trace::record(Work::Mesh, Skip::from_reason(reason), n);
                MeshRefusal::NoPipeline
            }
            CachedGraphics::Skipped => {
                glue::warn_once("a mesh dispatch whose guessed 0x1c8 stage registers are undecoded");
                MeshRefusal::NoPipeline
            }
            CachedGraphics::Render { is_mesh: false, .. } | CachedGraphics::Compute => {
                MeshRefusal::NoPipeline
            }
            CachedGraphics::Guess => return false,
        };
        for _ in 0..n {
            glue::refuse_mesh(failure, record.is_some());
        }
        true
    })
    .unwrap_or(true)
}

#[derive(Clone, Copy)]
struct ResolvedDraw {
    pipe: u32,
    topology: Topology,
    strip: bool,
}

enum FastGraphics {
    Ready(ResolvedDraw),
    Dropped,
    Miss,
}

fn resolve_fast_graphics(l: &mut MetalList, one: bool, records: u32) -> FastGraphics {
    if glue::skipped_pipeline(l.pipeline) {
        glue::dropped("a draw skipped by BAREMETAL_SKIP_PIPELINES");
        return FastGraphics::Dropped;
    }
    if !l.targets_ready {
        glue::dropped("a draw of a pass whose render targets the host cannot make");
        return FastGraphics::Dropped;
    }
    let rect = l.topology == 17;
    let Some(hit) = l.fast.resolve_graphics(l.pipeline, &l.targets, &l.strides, rect, one) else {
        return FastGraphics::Miss;
    };
    let (pipe, is_mesh, rect_strip, guessed) = match hit {
        CachedGraphics::Render { slot, is_mesh, rect_strip, guessed, .. } => {
            (slot, is_mesh, rect_strip, guessed)
        }
        CachedGraphics::Skipped => {
            glue::warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            return FastGraphics::Dropped;
        }
        CachedGraphics::Refused(w) => {
            pipeline_trace::record(Work::Draw, Skip::from_reason(w), records);
            glue::dropped_for("a draw without a host render pipeline", w);
            return FastGraphics::Dropped;
        }
        CachedGraphics::MeshRefused(_) => {
            pipeline_trace::record(Work::Draw, Skip::Refused, records);
            glue::dropped_for("a draw without a host render pipeline", "a mesh pipeline the host refused");
            return FastGraphics::Dropped;
        }
        CachedGraphics::Compute => {
            glue::dropped_for("a draw without a host render pipeline", "a compute pipeline");
            return FastGraphics::Dropped;
        }
        CachedGraphics::Guess => return FastGraphics::Miss,
    };
    if is_mesh {
        glue::dropped("a draw of a mesh pipeline");
        return FastGraphics::Dropped;
    }
    let strip = if guessed { rect } else { rect && rect_strip };
    let topology = if strip {
        Topology::TriangleStrip
    } else if rect {
        Topology::Rectangles
    } else if let Some(top) = super::state::topology(l.topology) {
        top
    } else {
        return FastGraphics::Miss;
    };
    FastGraphics::Ready(ResolvedDraw { pipe, topology, strip })
}

pub(super) fn try_draw_instanced(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) -> bool {
    if !fast_allowed(glue::FAST_DRAW) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| match resolve_fast_graphics(l, false, 1) {
        FastGraphics::Miss => false,
        FastGraphics::Dropped => true,
        FastGraphics::Ready(r) => {
            let (v, inst, fv, fi) = if r.strip {
                (4, vertices / 3, 0, first / 3)
            } else {
                (vertices, instances, first, first_instance)
            };
            let call = DrawCall::Arrays {
                vertex_count: v,
                instance_count: inst,
                first_vertex: fv,
                first_instance: fi,
            };
            if !skip_direct_draw(&call) {
                let seg = l.done.len();
                let pos = l.list.cmds_len();
                let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                l.fast.push_cmd((
                    seg,
                    pos,
                    FastCmd::Draw {
                        pipe: r.pipe,
                        topology: r.topology,
                        roots,
                        heaps,
                        targets: l.fast.current_targets,
                        vertex,
                        index,
                        state,
                        call,
                        indirect: None,
                        count: None,
                        records: (0, 1),
                    },
                ));
                ambient_sky(l);
            }
            glue::ENCODED.fetch_add(1, Ordering::Relaxed);
            if !l.fast.targets_marked {
                glue::mark_targets_drawn(&l.target_keys);
                l.fast.targets_marked = true;
            }
            true
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) -> bool {
    if !fast_allowed(glue::FAST_DRAW) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one, 1) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if one && r.strip && (3..=5).contains(&indices) && i64::from(first) + i64::from(base) == 0 {
                    let call = DrawCall::Arrays {
                        vertex_count: 4,
                        instance_count: instances,
                        first_vertex: 0,
                        first_instance,
                    };
                    if !skip_direct_draw(&call) {
                        let seg = l.done.len();
                        let pos = l.list.cmds_len();
                        let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                        let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                        l.fast.push_cmd((
                            seg,
                            pos,
                            FastCmd::Draw {
                                pipe: r.pipe,
                                topology: r.topology,
                                roots,
                                heaps,
                                targets: l.fast.current_targets,
                                vertex,
                                index,
                                state,
                                call,
                                indirect: None,
                                count: None,
                                records: (0, 1),
                            },
                        ));
                        ambient_sky(l);
                    }
                    glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                    if !l.fast.targets_marked {
                        glue::mark_targets_drawn(&l.target_keys);
                        l.fast.targets_marked = true;
                    }
                    return true;
                }
                if r.strip || l.topology == 17 {
                    return false;
                }
                let Some((_, _, wide)) = l.list.index_buffer() else {
                    return false;
                };
                let call = DrawCall::Indexed {
                    index_count: indices,
                    instance_count: instances,
                    first_index: first,
                    base_vertex: base,
                    first_instance,
                    wide,
                };
                if !skip_direct_draw(&call) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.push_cmd((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pipe: r.pipe,
                            topology: r.topology,
                            roots,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                    ambient_sky(l);
                }
                glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                if !l.fast.targets_marked {
                    glue::mark_targets_drawn(&l.target_keys);
                    l.fast.targets_marked = true;
                }
                true
            }
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_indirect_dispatch(
    this: This,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    if !fast_allowed(glue::FAST_INDIRECT_DISPATCH) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skipped_pipeline(l.pipeline) {
            glue::dropped("a dispatch skipped by BAREMETAL_SKIP_PIPELINES");
            return true;
        }
        if glue::skip_builder_dispatches(l.pipeline, max) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = l.fast.resolve_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            CachedCompute::Compute { slot: pso, .. } => {
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let roots = record_compute_roots(l);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.push_cmd((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            roots,
                            heaps,
                            groups: [0; 3],
                            threads: [u32::MAX; 3],
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                    ambient_compute(l, pso);
                }
                true
            }
            CachedCompute::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), max);
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            CachedCompute::Other => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_indirect_draw(
    this: This,
    indexed: bool,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    if !fast_allowed(glue::FAST_INDIRECT_DRAW) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = indexed && l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one, max) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if (r.strip || l.topology == 17) && indexed && !(r.strip && one) {
                    return false;
                }
                let call = if r.strip && one {
                    DrawCall::InstancedRect
                } else if r.strip {
                    DrawCall::Rects
                } else if indexed {
                    let Some((_, _, wide)) = l.list.index_buffer() else {
                        return false;
                    };
                    DrawCall::Indexed {
                        index_count: 0,
                        instance_count: 0,
                        first_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                        wide,
                    }
                } else {
                    DrawCall::Arrays {
                        vertex_count: 0,
                        instance_count: 0,
                        first_vertex: 0,
                        first_instance: 0,
                    }
                };
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.push_cmd((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pipe: r.pipe,
                            topology: r.topology,
                            roots,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                    glue::ENCODED.fetch_add(u64::from(max), Ordering::Relaxed);
                    if !l.fast.targets_marked {
                        glue::mark_targets_drawn(&l.target_keys);
                        l.fast.targets_marked = true;
                    }
                }
                true
            }
        }
    })
    .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::list::{capped, Capped};
    use crate::native::title::Wait;
    use crate::object::slot;
    use baremetal_formats::texture::Swizzle;
    use baremetal_shader::native::HwStage;
    use std::sync::mpsc;
    use std::time::Duration;

    const VS_POINT: &[u32] = &[
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        0xF800_08CF, 0x0504_0302, // exp pos0 v2, v3, v4, v5 done
        0xBF81_0000, // s_endpgm
    ];

    const PS_SOLID: &[u32] = &[
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];

    fn translate(stage: HwStage, words: &[u32]) -> baremetal_shader::emit::HostShader {
        let mut meta = [0u8; 0x10];
        meta[12] = 0x40;
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &meta).unwrap();
        crate::native::shaders::translate(&c).unwrap()
    }

    /// Runs `f` on a worker thread while another thread holds `TITLE`. Reports completion over a
    /// channel with `recv_timeout` and releases `TITLE` before panicking so a lock-taking
    /// regression fails promptly rather than hanging the test binary.
    fn run_while_title_held<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = glue::lock_for_test();
            ready_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        ready_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("holder acquired TITLE");

        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let _ = done_tx.send(res);
        });
        let outcome = done_rx.recv_timeout(Duration::from_secs(5));
        let _ = release_tx.send(());
        holder.join().expect("TITLE holder exited cleanly");
        let res = match outcome {
            Ok(res) => res,
            Err(err) => {
                let _ = worker.join();
                panic!("worker blocked on TITLE while it was held ({err})");
            }
        };
        worker.join().expect("worker thread joined");
        match res {
            Ok(val) => val,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    fn install_recording_pipelines() -> (usize, usize) {
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local test compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");
        glue::with_title(|t| publish_thread_pipe(t, pso_key, &t.pipelines[&pso_key]))
            .expect("publish thread-counted compute pipeline for recording");

        let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
        let gfx_state = crate::native::state::Graphics::guess_base()
            .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let gfx_pso = match glue::with_title(|t| t.render_pipe(&vs, Some(&ps), &gfx_state, "list_local draw")).unwrap() {
            Pipe::Render(pso, _) => pso,
            other => panic!("expected render pipeline, got {}", match other {
                Pipe::Refused(w) => w,
                _ => "non-render",
            }),
        };
        let gfx_key = 0xDEAD_BEEF_1270usize;
        glue::install_test_render_pipeline(gfx_key, gfx_pso);

        (pso_key, gfx_key)
    }

    /// One line each time the set of switches that send recording through the locked path changes,
    /// none while it stays the same (#16): a trace window opening at frame N is named.
    #[test]
    fn a_new_set_of_locked_switches_is_logged_once() {
        let (last, name) = (AtomicU16::new(0), |i: usize| glue::FAST_RECORDING_OFF[i].0);
        assert_eq!(locked_switches_change(&last, 0), None);
        let at = |part| (0..16).find(|&i| name(i).contains(part)).unwrap();
        let (p, a) = (at("TRACE_PASSES"), at("AMBIENT (without"));
        let (passes, ambient) = (1 << p, 1 << a);
        assert_eq!(locked_switches_change(&last, ambient), Some(vec![name(a)]));
        assert_eq!(locked_switches_change(&last, ambient), None);
        let both = locked_switches_change(&last, ambient | passes).expect("the window opened");
        assert_eq!(both, [name(p), name(a)]);
        assert_eq!(locked_switches_change(&last, ambient | passes), None);
        assert_eq!(locked_switches_change(&last, ambient), Some(vec![name(a)]));
    }

    #[test]
    fn fast_path_drops_oversized_direct_dispatches_and_draws() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let (compute, graphics) = install_recording_pipelines();
        let list = crate::list::new_for_native_test();
        let before = capped();

        glue::set_pipeline(list, compute as This);
        assert!(try_dispatch(list, u32::MAX, 1, 1));
        assert!(try_dispatch_threads(list, [u32::MAX, 1, 1]));
        assert!(try_dispatch(list, 4, 1, 1));
        assert!(try_dispatch_threads(list, [65, 1, 1]));

        glue::set_pipeline(list, graphics as This);
        glue::topology(list, 4);
        glue::index_buffer(list, Some((0x6000, 64, false)));
        assert!(try_draw_instanced(list, 3, u32::MAX, 0, 0));
        assert!(try_draw_indexed(list, u32::MAX, 1, 0, 0, 0));
        assert!(try_draw_instanced(list, 3, 1, 0, 0));
        assert!(try_draw_indexed(list, 3, 1, 0, 0, 0));

        let after = capped();
        let commands = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let segments = build_segments(t, l);
                assert_eq!(segments.len(), 1);
                segments[0].0.cmds.iter().map(|cmd| match cmd {
                    Cmd::Dispatch { groups: [4, 1, 1], indirect: None, .. } => "dispatch",
                    Cmd::Dispatch { threads: [65, 1, 1], groups: [2, 1, 1], indirect: None, .. } => "thread-counted dispatch",
                    Cmd::Draw { call: DrawCall::Arrays { vertex_count: 3, instance_count: 1, .. }, indirect: None, .. } => "array draw",
                    Cmd::Draw { call: DrawCall::Indexed { index_count: 3, instance_count: 1, .. }, indirect: None, .. } => "indexed draw",
                    _ => "unexpected",
                }).collect::<Vec<_>>()
            })
        })
        .flatten()
        .expect("submission segments");
        glue::pipeline_released(compute as This);
        glue::pipeline_released(graphics as This);
        crate::list::free_for_native_test(list);

        assert_eq!(after[Capped::Dispatch as usize] - before[Capped::Dispatch as usize], 2);
        assert_eq!(after[Capped::Draw as usize] - before[Capped::Draw as usize], 2);
        assert_eq!(commands, ["dispatch", "thread-counted dispatch", "array draw", "indexed draw"]);
    }

    #[test]
    fn root_table_reset_and_interleaved_commands_record_while_title_is_held() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let srv_heap = crate::descriptor::test_heap(false, 16);
        let samp_heap = crate::descriptor::test_heap(true, 8);
        let srv_start = slot::<extern "system" fn(This) -> u64>(srv_heap, 0x48)(srv_heap);
        let samp_start = slot::<extern "system" fn(This) -> u64>(samp_heap, 0x48)(samp_heap);
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, srv_start)).flatten().is_some(),
            "shader-visible view heap realized and published"
        );
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, samp_start)).flatten().is_some(),
            "shader-visible sampler heap realized and published"
        );

        let (pso_key, gfx_key) = install_recording_pipelines();

        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        let rt_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv_handle);

        let list_a = crate::list::new_for_native_test();
        let list_b = crate::list::new_for_native_test();

        // Bind render targets via `OMSetRenderTargets` before locking `TITLE`, and populate
        // `list_b` so `reset_list(list_b)` retires an `Rc`-bearing list while `TITLE` is held.
        glue::targets(list_a, &[rtv_handle], 0);
        glue::root_table(list_b, true, 0, srv_start + 64);
        glue::with_list(list_b, |_, _| {});

        let addr_a = list_a as usize;
        let addr_b = list_b as usize;
        let srv_addr = srv_heap as usize;
        let samp_addr = samp_heap as usize;
        run_while_title_held(move || {
            let la = addr_a as This;
            let lb = addr_b as This;
            let heaps = [srv_addr as This, samp_addr as This];
            glue::set_heaps(la, &heaps);
            glue::set_pipeline(la, pso_key as This);
            glue::copy_memory(la, 0x2000, 0x1000, 64);
            glue::root_table(la, true, 0, srv_start + 32 * 3);
            glue::root_table(la, true, 1, srv_start + 32 * 5);
            // Overwriting slot 1 with constants must clear the pending table without `TITLE`.
            glue::root_constants(la, true, 1, 0, &[0xdead_beef]);
            glue::dispatch(la, 4, 1, 1);
            glue::wait_value(
                la,
                Wait { address: 0x3000, bytes: 4, comparison: 3, reference: 1, mask: u64::MAX },
            );
            assert!(glue::execute_indirect(
                la,
                crate::signature::Command::Dispatch,
                12,
                2,
                0x5000,
                None,
            ));
            glue::set_pipeline(la, gfx_key as This);
            glue::topology(la, 4);
            glue::index_buffer(la, Some((0x6000, 64, false)));
            glue::root_table(la, false, 0, srv_start + 32 * 2);
            glue::draw(la, 3, 1, 0, 0);
            assert!(glue::execute_indirect(
                la,
                crate::signature::Command::DrawIndexed,
                20,
                2,
                0x7000,
                None,
            ));
            glue::copy_memory(la, 0x4000, 0x3000, 32);
            glue::reset_list(lb);
        });

        // Verify `build_segments` (used by `submit`) before `with_list` mutates `list_a`, then
        // verify `with_list` materialization as well.
        let built_kinds = glue::with_title(|t| {
            glue::with_plain_list_inner(list_a, |l| {
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 2);
                let kind_of = |c: &Cmd<Metal>| match c {
                    Cmd::Copy { .. } => "copy",
                    Cmd::Dispatch { indirect: None, groups: [4, 1, 1], root, heaps, .. } => {
                        assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 3))));
                        assert_eq!(heaps.0.as_ref().map(|h| h.start), Some(srv_start));
                        assert_eq!(heaps.1.as_ref().map(|h| h.start), Some(samp_start));
                        "dispatch"
                    }
                    Cmd::Dispatch { indirect: Some(0x5000), records: (12, 2), .. } => "indirect-dispatch",
                    Cmd::Draw { indirect: None, targets, root, heaps, call: DrawCall::Arrays { vertex_count: 3, .. }, .. } => {
                        assert_eq!(targets.color.len(), 1, "draw inherited OMSetRenderTargets RTV");
                        assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 2))));
                        assert_eq!(heaps.0.as_ref().map(|h| h.start), Some(srv_start));
                        assert_eq!(heaps.1.as_ref().map(|h| h.start), Some(samp_start));
                        "draw"
                    }
                    Cmd::Draw { indirect: Some(0x7000), targets, records: (20, 2), call: DrawCall::Indexed { .. }, .. } => {
                        assert_eq!(targets.color.len(), 1, "indirect draw inherited RTV");
                        "indirect-draw"
                    }
                    _ => "other",
                };
                let k0: Vec<_> = segs[0].0.cmds.iter().map(kind_of).collect();
                let k1: Vec<_> = segs[1].0.cmds.iter().map(kind_of).collect();
                (k0, k1)
            })
        })
        .flatten()
        .expect("build_segments inspected");
        assert_eq!(built_kinds.0, vec!["copy", "dispatch"]);
        assert_eq!(built_kinds.1, vec!["indirect-dispatch", "draw", "indirect-draw", "copy"]);

        let (cuts, slot0_idx, slot1_const, gfx0_idx, bound_res) = glue::with_list(list_a, |_, l| {
            let slot0 = match l.list.compute_args().first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, srv_start);
                    Some(*idx)
                }
                _ => None,
            };
            let slot1 = match l.list.compute_args().get(1).and_then(|r| r.as_ref()) {
                Some(Root::Constants(words)) => Some(words.clone()),
                _ => None,
            };
            let gfx0 = match l.list.graphics_args().0.first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, srv_start);
                    Some(*idx)
                }
                _ => None,
            };
            (l.cuts, slot0, slot1, gfx0, l.list.resource_heap().map(|h| h.start))
        })
        .expect("materialized list_a");

        assert_eq!(cuts, 1, "wait after fast dispatch cut segment 0");
        assert_eq!(slot0_idx, Some(3), "compute root table resolved to entry 3");
        assert_eq!(slot1_const, Some(vec![0xdead_beef]), "constants overwrote slot 1 table");
        assert_eq!(gfx0_idx, Some(2), "graphics root table resolved to entry 2");
        assert_eq!(bound_res, Some(srv_start), "try_set_heaps bound resource heap");

        let b_empty = glue::with_list(list_b, |_, l| l.list.is_empty() && l.cuts == 0).unwrap();
        assert!(b_empty, "list_b was reset while TITLE was held");

        glue::pipeline_released(pso_key as This);
        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list_a);
        crate::list::free_for_native_test(list_b);
        slot::<extern "system" fn(This) -> u32>(rt, 0x10)(rt);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
        slot::<extern "system" fn(This) -> u32>(samp_heap, 0x10)(samp_heap);
        slot::<extern "system" fn(This) -> u32>(srv_heap, 0x10)(srv_heap);
    }

    #[test]
    fn dematerialize_state_clears_stale_fast_heaps_when_slow_path_binds_none() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let srv_heap = crate::descriptor::test_heap(false, 8);
        let srv_start = slot::<extern "system" fn(This) -> u64>(srv_heap, 0x48)(srv_heap);
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, srv_start)).flatten().is_some(),
            "realized view heap"
        );
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local stale heap compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline");

        let list = crate::list::new_for_native_test();
        glue::set_heaps(list, &[srv_heap]);
        // Simulate a slow `set_heaps` path binding `(None, None)` (e.g. `heap_of` failing for all
        // passed heaps); `dematerialize_state` must overwrite `fast.bound_heaps` with `(None, None)`.
        glue::with_list(list, |_, l| {
            l.list.set_heaps(None, None);
        });

        let list_addr = list as usize;
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::dispatch(l, 2, 1, 1);
        });

        let (cmd_heaps_none, state_heap_none) = glue::with_list(list, |t, l| {
            let segs = l.segments(t);
            let cmd_none = match segs[0].0.cmds.first() {
                Some(Cmd::Dispatch { heaps, .. }) => heaps.0.is_none() && heaps.1.is_none(),
                _ => false,
            };
            (cmd_none, l.list.resource_heap().is_none())
        })
        .expect("inspected list");
        assert!(cmd_heaps_none, "fast dispatch must not inherit stale bound_heaps after slow (None, None)");
        assert!(state_heap_none, "materialized state must keep (None, None) heaps");

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(srv_heap, 0x10)(srv_heap);
    }

    #[test]
    fn fast_table_bind_and_warm_dispatch_race_heap_and_pipeline_release() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local race compute");
        let pso_key = pso_obj as usize;
        let heap_mem = vec![0u8; 32 * 8];
        let heap_start = heap_mem.as_ptr() as u64;

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_worker = stop.clone();

        let (worker_tx, worker_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let mut iters = 0usize;
            while !stop_worker.load(Ordering::Relaxed) {
                glue::set_pipeline(l, pso_key as This);
                glue::root_table(l, true, 0, heap_start + 32);
                glue::dispatch(l, 1, 1, 1);
                glue::reset_list(l);
                iters += 1;
                std::thread::yield_now();
            }
            let _ = worker_tx.send(iters);
        });

        for _ in 0..24 {
            glue::heap_created(heap_start, false, 8, true);
            let _ = glue::with_title(|t| glue::realize_heap_for_test(t, heap_start));
            glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
                .expect("install compute pipeline");
            std::thread::yield_now();
            glue::heap_released(heap_start);
            glue::pipeline_released(pso_key as This);
        }

        stop.store(true, Ordering::Relaxed);
        let iters = worker_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("race worker finished without deadlocking");
        worker.join().expect("race worker joined cleanly");
        assert!(iters > 0);

        // Drain any remaining retired `Rc`s under `TITLE`.
        glue::with_title(|_| {});
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn warm_fast_path_dispatches_preserve_intervening_barriers() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local barrier compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        // Recording while `TITLE` is held guarantees `D1`, `D2`, and `D3` take `list_local`'s
        // warm fast path (`l.fast.cmds`), while `glue::barrier` appends to `l.list.cmds`.
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::dispatch(l, 1, 1, 1);
            glue::barrier(l);
            glue::barrier(l); // back-to-back with no intervening command: deduped
            glue::dispatch(l, 2, 1, 1);
            glue::barrier(l); // separated from the previous barrier by D2 in `l.fast.cmds`
            glue::dispatch(l, 3, 1, 1);
        });

        let (fast_len, built_seq) = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let fast_len = l.fast.cmds.len();
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let seq: Vec<&'static str> = segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Dispatch { groups: [1, 1, 1], .. } => "d1",
                        Cmd::Dispatch { groups: [2, 1, 1], .. } => "d2",
                        Cmd::Dispatch { groups: [3, 1, 1], .. } => "d3",
                        Cmd::Barrier | Cmd::BufferBarrier => "barrier",
                        _ => "other",
                    })
                    .collect();
                (fast_len, seq)
            })
        })
        .flatten()
        .expect("inspected fast list");
        assert_eq!(fast_len, 3, "all three dispatches queued on the warm fast path");
        assert_eq!(built_seq, vec!["d1", "barrier", "d2", "barrier", "d3"]);

        let materialized_seq = glue::with_list(list, |_, l| {
            l.list
                .cmds
                .iter()
                .map(|c| match c {
                    Cmd::Dispatch { groups: [1, 1, 1], .. } => "d1",
                    Cmd::Dispatch { groups: [2, 1, 1], .. } => "d2",
                    Cmd::Dispatch { groups: [3, 1, 1], .. } => "d3",
                    Cmd::Barrier | Cmd::BufferBarrier => "barrier",
                    _ => "other",
                })
                .collect::<Vec<_>>()
        })
        .expect("materialized list");
        assert_eq!(materialized_seq, vec!["d1", "barrier", "d2", "barrier", "d3"]);

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn per_list_pipe_cache_interns_once_and_invalidates_on_forget() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local per-list pipe cache");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        // First dispatch populates the per-list cache; subsequent dispatches must hit it without
        // taking PUBLISHED_PIPES.read() or cloning the pipeline Arc.
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            assert!(try_dispatch(l, 1, 1, 1));
        });

        let (pipes_after_first, strong_after_first) = glue::with_plain_list_inner(list, |l| {
            (l.fast.compute_pipes.len(), Arc::strong_count(&l.fast.compute_pipes[0]))
        })
        .expect("inspect list after first dispatch");
        assert_eq!(pipes_after_first, 1);

        // Hold PUBLISHED_PIPES write lock on this thread while a worker records 4 more dispatches:
        // a hit on the per-list cache succeeds without ever touching PUBLISHED_PIPES.
        let write_guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let ok = (0..4).all(|i| try_dispatch(l, i + 2, 1, 1));
            let _ = tx.send(ok);
        });
        let ok = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("per-list pipe cache must not block on PUBLISHED_PIPES");
        drop(write_guard);
        worker.join().expect("worker joined");
        assert!(ok);

        let (cmds_len, pipes_after_more, strong_after_more) = glue::with_plain_list_inner(list, |l| {
            (
                l.fast.cmds.len(),
                l.fast.compute_pipes.len(),
                Arc::strong_count(&l.fast.compute_pipes[0]),
            )
        })
        .expect("inspect list after cached dispatches");
        assert_eq!(cmds_len, 5);
        assert_eq!(pipes_after_more, 1);
        assert_eq!(strong_after_more, strong_after_first, "no Arc clones per dispatch");

        // Forgetting the pipeline must invalidate the per-list cache so a further dispatch misses.
        forget_pipeline(pso_key);
        let after_forget = try_dispatch(list, 9, 1, 1);
        assert!(!after_forget, "forgotten pipeline must miss per-list cache");

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn per_list_heap_cache_hits_without_global_lock_and_invalidates_on_forget() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let base = 0x5500_0000_0000u64;
        let heap_rc = glue::with_title(|t| {
            let heap = t
                .host
                .heap(baremetal_backend::resources::HeapKind::Resource, base, 16)
                .expect("create heap");
            publish_heap(t, base, base + 16 * 32, 32, false, &heap);
            heap
        })
        .expect("title active");

        // First root-table bind populates `l.fast.heap_ranges`.
        assert!(try_root_table(list, true, 0, base + 32 * 2));
        let (heaps_len, ranges_len, strong_first) = glue::with_plain_list_inner(list, |l| {
            (l.fast.heaps.len(), l.fast.heap_ranges.len(), Arc::strong_count(&l.fast.heaps[0]))
        })
        .expect("inspect heap cache");
        assert_eq!((heaps_len, ranges_len), (1, 1));

        // Hold PUBLISHED_HEAPS write lock while worker binds another slot from the same heap.
        let write_guard = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let ok = try_root_table(l, true, 1, base + 32 * 5);
            let _ = tx.send(ok);
        });
        let ok = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("per-list heap cache must not block on PUBLISHED_HEAPS");
        drop(write_guard);
        worker.join().expect("worker joined");
        assert!(ok);

        let (tables, strong_after) = glue::with_plain_list_inner(list, |l| {
            (l.fast.compute_tables.clone(), Arc::strong_count(&l.fast.heaps[0]))
        })
        .expect("inspect bound tables");
        assert_eq!(tables, vec![Some((0, 2)), Some((0, 5))]);
        assert_eq!(strong_after, strong_first, "no Arc clone/drop on heap cache hit");

        // Forgetting the heap must invalidate `heap_ranges` so lookup misses.
        forget_heap(base);
        let resolved_after = glue::with_plain_list_inner(list, |l| l.fast.resolve_heap_slot(base + 32))
            .expect("inspect list");
        assert!(resolved_after.is_none(), "forgotten heap must not hit per-list range cache");

        glue::with_title(|_| drop(heap_rc));
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn flat_root_arena_reuses_unchanged_spans_and_preserves_prior_mutations() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local flat root arena");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let base = 0x5600_0000_0000u64;
        let heap_rc = glue::with_title(|t| {
            let heap = t
                .host
                .heap(baremetal_backend::resources::HeapKind::Resource, base, 16)
                .expect("create heap");
            publish_heap(t, base, base + 16 * 32, 32, false, &heap);
            heap
        })
        .expect("title active");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::with_plain_list_inner(l, |ml| {
                set_root_constants(ml, true, 0, 0, &[10, 20]);
                set_root_view(ml, true, 1, 0x1000);
            });
            assert!(try_root_table(l, true, 2, base + 32 * 3));
            // Dispatches 1 & 2 share identical roots -> must reuse the same Span in the arena.
            assert!(try_dispatch(l, 1, 1, 1));
            assert!(try_dispatch(l, 2, 1, 1));
            // Mutate constant word in-place -> dispatch 3 must record a fresh Span without
            // altering dispatches 1 & 2.
            glue::with_plain_list_inner(l, |ml| {
                set_root_constants(ml, true, 0, 1, &[99]);
            });
            assert!(try_dispatch(l, 3, 1, 1));
            // Mutate table slot -> dispatch 4 must record a fresh Span with new table index.
            assert!(try_root_table(l, true, 2, base + 32 * 7));
            assert!(try_dispatch(l, 4, 1, 1));
        });

        let (entries_len, spans, built) = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let spans: Vec<Span> = l
                    .fast
                    .cmds
                    .iter()
                    .map(|(_, _, c)| match c {
                        FastCmd::Dispatch { roots, .. } => *roots,
                        _ => panic!("expected dispatch"),
                    })
                    .collect();
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let summaries: Vec<(Vec<u32>, u64, usize)> = segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Dispatch { root, .. } => {
                            let words = match root[0].as_ref() {
                                Some(Root::Constants(w)) => w.clone(),
                                _ => panic!("expected constants"),
                            };
                            let view = match root[1].as_ref() {
                                Some(Root::View(a)) => *a,
                                _ => panic!("expected view"),
                            };
                            let idx = match root[2].as_ref() {
                                Some(Root::Table(_, i)) => *i,
                                _ => panic!("expected table"),
                            };
                            (words, view, idx)
                        }
                        _ => panic!("expected dispatch"),
                    })
                    .collect();
                (l.fast.root_entries.len(), spans, summaries)
            })
        })
        .flatten()
        .expect("inspected built segments");

        // 4 dispatches, 3 distinct root states (3 slots each -> 9 entries, not 12).
        assert_eq!(spans[0], spans[1], "identical consecutive dispatches reuse Span");
        assert_ne!(spans[1], spans[2], "in-place constant update allocates fresh Span");
        assert_ne!(spans[2], spans[3], "table update allocates fresh Span");
        assert_eq!(entries_len, 9);
        assert_eq!(
            built,
            vec![
                (vec![10, 20], 0x1000, 3),
                (vec![10, 20], 0x1000, 3),
                (vec![10, 99], 0x1000, 3),
                (vec![10, 99], 0x1000, 7),
            ]
        );

        // Verify `materialize` produces identical commands and clears the arenas.
        let (mat_count, arena_after) = glue::with_list(list, |_, l| {
            (l.list.cmds.len(), (l.fast.root_entries.len(), l.fast.root_words.len()))
        })
        .expect("materialized list");
        assert_eq!(mat_count, 4);
        assert_eq!(arena_after, (0, 0));

        forget_heap(base);
        glue::pipeline_released(pso_key as This);
        glue::with_title(|_| drop(heap_rc));
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn targets_clears_and_draw_record_while_title_is_held() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let (_, gfx_key) = install_recording_pipelines();

        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        let dsv_heap = crate::descriptor::test_heap(false, 4);
        let dsv_handle = slot::<extern "system" fn(This) -> u64>(dsv_heap, 0x48)(dsv_heap);

        let rt_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        let ds_mem = vec![0u8; 64 * 1024];
        let ds = crate::resource::test_texture_at(
            ds_mem.as_ptr() as u64,
            (16, 16),
            1,
            20,
            Swizzle::LINEAR.0,
            1,
        );
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv_handle);
        crate::descriptor::create_dsv(std::ptr::null(), ds, std::ptr::null(), dsv_handle);

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let rect = crate::list::Rect { left: 1, top: 2, right: 8, bottom: 10 };

        run_while_title_held(move || {
            let l = list_addr as This;
            glue::targets(l, &[rtv_handle], dsv_handle);
            glue::clear_rtv(l, rtv_handle, [0.25, 0.5, 0.75, 1.0], &[]);
            glue::clear_rtv(l, rtv_handle, [1.0, 0.0, 0.0, 1.0], &[rect]);
            glue::clear_dsv(l, dsv_handle, 3, 0.5, 7, 0);
            glue::set_pipeline(l, gfx_key as This);
            glue::topology(l, 4);
            glue::draw(l, 3, 1, 0, 0);
        });

        let built = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let (expected_rt, _) = t.target_of(crate::descriptor::rtv_record(rtv_handle).unwrap()).unwrap();
                let (expected_ds, _) = t.depth_target_of(crate::descriptor::dsv_record(dsv_handle).unwrap()).unwrap();
                segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Clear { color: Some((tex, col)), depth: None, rects: None } => {
                            assert!(Rc::ptr_eq(tex, &expected_rt));
                            assert_eq!(*col, [0.25, 0.5, 0.75, 1.0]);
                            "clear-rtv"
                        }
                        Cmd::Clear { color: Some((tex, _)), depth: None, rects: Some(rs) } => {
                            assert!(Rc::ptr_eq(tex, &expected_rt));
                            assert_eq!(rs.len(), 1);
                            assert_eq!(
                                (rs[0].left, rs[0].top, rs[0].right, rs[0].bottom),
                                (rect.left, rect.top, rect.right, rect.bottom)
                            );
                            "clear-rtv-rect"
                        }
                        Cmd::Clear { color: None, depth: Some((tex, Some(d), Some(7))), rects: None } => {
                            assert!(Rc::ptr_eq(tex, &expected_ds));
                            assert_eq!(*d, 0.5);
                            "clear-dsv"
                        }
                        Cmd::Draw { targets, .. } => {
                            assert_eq!(targets.color.len(), 1);
                            assert!(Rc::ptr_eq(&targets.color[0], &expected_rt));
                            assert!(targets.depth.as_ref().is_some_and(|d| Rc::ptr_eq(d, &expected_ds)));
                            "draw"
                        }
                        _ => "other",
                    })
                    .collect::<Vec<_>>()
            })
        })
        .flatten()
        .expect("built segments");
        assert_eq!(built, vec!["clear-rtv", "clear-rtv-rect", "clear-dsv", "draw"]);

        let (ready, color_len, has_depth, cmds_len, clear_rects_after) = glue::with_list(list, |_, l| {
            (
                l.targets_ready,
                l.list.color_targets().len(),
                l.list.depth_target().is_some(),
                l.list.cmds.len(),
                l.fast.clear_rects.len(),
            )
        })
        .expect("materialized list");
        assert!(ready);
        assert_eq!((color_len, has_depth, cmds_len, clear_rects_after), (1, true, 4, 0));

        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(ds, 0x10)(ds);
        slot::<extern "system" fn(This) -> u32>(rt, 0x10)(rt);
        slot::<extern "system" fn(This) -> u32>(dsv_heap, 0x10)(dsv_heap);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
    }

    #[test]
    fn inline_vertex_slots_record_dedup_and_sync_to_list() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let mut fast = FastState::<Metal>::default();
        fast.vertex_slots.set(0, 0x1000, 64);
        fast.vertex_slots.set(3, 0x3000, 128);
        fast.vertex_slots.set(34, 0x9000, 256);

        let span1 = fast.record_vertex(false);
        let span2 = fast.record_vertex(false);
        assert_eq!(span1, span2, "unchanged vertex slots reuse arena span");
        assert_eq!(
            fast.resolve_vertex_span(span1),
            vec![(0, 0x1000, 64), (3, 0x3000, 128), (34, 0x9000, 256)]
        );

        fast.vertex_slots.set(3, 0, 0);
        let span3 = fast.record_vertex(false);
        assert_ne!(span1, span3);
        assert_eq!(
            fast.resolve_vertex_span(span3),
            vec![(0, 0x1000, 64), (34, 0x9000, 256)]
        );

        let mut list = crate::native::list::NativeList::<Metal>::default();
        fast.vertex_slots.sync_to_list(&mut list);
        assert_eq!(list.vertex_buffer_address(0), Some(0x1000));
        assert_eq!(list.vertex_buffer_address(3), None);
        assert_eq!(list.vertex_buffer_address(34), Some(0x9000));
    }

    #[test]
    fn build_segments_shares_target_slice_across_draws() {
        if glue::with_title(|_| ()).is_none() || !super::enabled() {
            return;
        }
        let (pso_key, gfx_key) = install_recording_pipelines();
        let rt_mem = vec![0u8; 64 * 1024];
        let color_res = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (64, 64),
            1,
            28,
            baremetal_formats::texture::Swizzle::LINEAR.0,
            1,
        );
        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        crate::descriptor::create_rtv(std::ptr::null(), color_res, std::ptr::null(), rtv_handle);

        let list = crate::list::new_for_native_test();
        glue::targets(list, &[rtv_handle], 0);
        glue::set_pipeline(list, gfx_key as This);
        glue::topology(list, 4);
        glue::draw(list, 3, 1, 0, 0);
        glue::draw(list, 3, 1, 3, 0);

        let shared = glue::with_title(|t| {
            let native = crate::list::native(list);
            let l = native.lock().unwrap();
            let segs = build_segments(t, &l);
            let mut target_slices = Vec::new();
            for (seg, _) in &segs {
                for cmd in &seg.cmds {
                    if let Cmd::Draw { targets, .. } = cmd {
                        target_slices.push(targets.color.clone());
                    }
                }
            }
            assert_eq!(target_slices.len(), 2);
            Rc::ptr_eq(&target_slices[0], &target_slices[1])
        })
        .unwrap();
        assert!(shared, "consecutive draws sharing a target set must share Targets::color Rc");

        glue::pipeline_released(pso_key as This);
        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(color_res, 0x10)(color_res);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
    }

    fn finger(
        frame: u64,
        give_ups: u64,
        resources_epoch: u64,
        mem_gen: u64,
        object_epoch: u64,
        held_len: u64,
    ) -> BakeOnceFinger {
        BakeOnceFinger {
            frame,
            give_ups,
            resources_epoch,
            mem_gen,
            object_epoch,
            held_len,
        }
    }

    #[test]
    fn bake_once_a_frame_parses_modes() {
        assert_eq!(parse_bake_once_a_frame(None), 0);
        assert_eq!(parse_bake_once_a_frame(Some("")), 0);
        assert_eq!(parse_bake_once_a_frame(Some("0")), 0);
        assert_eq!(parse_bake_once_a_frame(Some("1")), 1);
        assert_eq!(parse_bake_once_a_frame(Some("2")), 2);
        assert_eq!(parse_bake_once_a_frame(Some("frame")), 2);
        assert_eq!(parse_bake_once_a_frame(Some("3")), 3);
        assert_eq!(parse_bake_once_a_frame(Some("smart")), 3);
        assert_eq!(parse_bake_once_a_frame(Some(" smart ")), 3);
    }

    #[test]
    fn bake_once_smart_skips_when_fingerprint_unchanged_and_no_unbaked() {
        let last = finger(10, 1, 2, 3, 4, 5);
        let current = last;
        assert!(bake_once_smart_should_skip(&last, &current, false));
    }

    #[test]
    fn bake_once_smart_must_not_skip_when_any_fingerprint_or_unbaked_changes() {
        let base = finger(10, 1, 2, 3, 4, 5);
        assert!(
            !bake_once_smart_should_skip(&base, &base, true),
            "has_unbaked must fail closed"
        );
        assert!(
            !bake_once_smart_should_skip(&base, &finger(0, 1, 2, 3, 4, 5), false),
            "frame 0 never skips"
        );
        assert!(!bake_once_smart_should_skip(
            &base,
            &finger(11, 1, 2, 3, 4, 5),
            false
        ));
        assert!(!bake_once_smart_should_skip(
            &base,
            &finger(10, 9, 2, 3, 4, 5),
            false
        ));
        assert!(!bake_once_smart_should_skip(
            &base,
            &finger(10, 1, 9, 3, 4, 5),
            false
        ));
        assert!(!bake_once_smart_should_skip(
            &base,
            &finger(10, 1, 2, 9, 4, 5),
            false
        ));
        assert!(!bake_once_smart_should_skip(
            &base,
            &finger(10, 1, 2, 3, 9, 5),
            false
        ));
        assert!(!bake_once_smart_should_skip(
            &base,
            &finger(10, 1, 2, 3, 4, 9),
            false
        ));
    }

    /// Parallel `scan_heap_draw_sources` (4 lists, ≥24 cmds) must match serial and leave no stale
    /// worker entries across consecutive submits that reuse the Title worker pool.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_scan_heap_draw_sources_matches_serial_across_worker_reuse() {
        use crate::native::textures::bake::{HeapDrawScan, parallel_sync_named_enabled};
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        if !parallel_sync_named_enabled() {
            return;
        }

        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let made = t
                .host
                .compute_pipeline(&dxil, [64, 1, 1])
                .expect("compute pipeline");
            let pso = Rc::new(ComputePso {
                binding: Some(Binding {
                    name: "parallel_scan_reuse".into(),
                    heap: true,
                    ..Default::default()
                }),
                ..Rc::into_inner(made).expect("unique compute pso")
            });

            let make_hot = |index: u32| {
                let mut ml = MetalList::default();
                ml.list.set_heaps(Some(&heap), None);
                ml.list.set_compute_pipeline(&pso);
                ml.list.set_compute_root_constants(0, &[index, 0x7fff_ffff]);
                ml.list.dispatch(1, 1, 1).expect("dispatch");
                // Direct push desyncs the watermark so cmd count includes barriers (≥48 across 4 lists).
                for _ in 0..12 {
                    ml.list.cmds.push(Cmd::Barrier);
                }
                ml
            };
            let make_cold = || {
                let mut ml = MetalList::default();
                for _ in 0..12 {
                    ml.list.cmds.push(Cmd::Barrier);
                }
                ml
            };

            let hot: [MetalList; 4] = [
                make_hot(11),
                make_hot(22),
                make_hot(33),
                make_hot(44),
            ];
            let hot_refs: [&MetalList; 4] = [&hot[0], &hot[1], &hot[2], &hot[3]];
            let hot_lists = glue::Lists::Owned(&hot_refs);

            let mut serial = HeapDrawScan::new_fast(t.host.memory(), true);
            for l in &hot_refs {
                scan_one_metal_list(t, l, &mut serial, None);
            }
            let expected = serial.found_sorted_by_work();
            assert!(
                !expected[1].is_empty(),
                "fixture must find dispatch heap indices"
            );

            // Main-thread worker-pool merge (no helpers): proves prepare/merge leave no stale state.
            {
                use crate::native::textures::bake::SharedTableScanDedup;
                let memory = t.host.memory();
                let mut readable = baremetal_core::fast_hash::HashMap::default();
                for l in &hot_refs {
                    warm_list_readable(t, l, &mut readable);
                }
                let lock = std::sync::Mutex::new(());
                let shared_tables = SharedTableScanDedup::default();
                let mut workers = t.take_bake_scan_workers(true);
                for (i, w) in workers[..hot_refs.len()].iter_mut().enumerate() {
                    w.prepare_worker_reuse(
                        memory.clone(),
                        true,
                        &readable as *const _,
                        &lock as *const _,
                        &shared_tables as *const _,
                    );
                    scan_one_metal_list(t, hot_refs[i], w, None);
                }
                let mut merged = HeapDrawScan::new_fast(memory.clone(), true);
                for w in workers[..hot_refs.len()].iter_mut() {
                    merged.merge_from(w);
                }
                assert_eq!(
                    merged.found_sorted_by_work(),
                    expected,
                    "main-thread worker merge must match serial"
                );
                // Second reuse pass with cold lists must clear prior finds.
                let cold_local: [MetalList; 4] = std::array::from_fn(|_| make_cold());
                let shared_cold = SharedTableScanDedup::default();
                for (i, w) in workers[..cold_local.len()].iter_mut().enumerate() {
                    w.prepare_worker_reuse(
                        memory.clone(),
                        true,
                        &readable as *const _,
                        &lock as *const _,
                        &shared_cold as *const _,
                    );
                    scan_one_metal_list(t, &cold_local[i], w, None);
                }
                let mut cold_merged = HeapDrawScan::new_fast(memory, true);
                for w in workers[..cold_local.len()].iter_mut() {
                    cold_merged.merge_from(w);
                }
                assert_eq!(
                    cold_merged.found_sorted_by_work(),
                    [Vec::new(), Vec::new()],
                    "prepare_worker_reuse must drop prior submit finds"
                );
                t.put_bake_scan_workers(workers);
            }

            for _ in 0..3 {
                let mut parallel = HeapDrawScan::new_fast(t.host.memory(), true);
                scan_heap_draw_sources(t, &hot_lists, &mut parallel, None);
                assert_eq!(
                    parallel.found_sorted_by_work(),
                    expected,
                    "parallel must match serial (worker reuse)"
                );
            }
            assert!(
                t.bake_scan_workers.is_some(),
                "worker pool must stay on Title after parallel scans"
            );

            let cold: [MetalList; 4] = std::array::from_fn(|_| make_cold());
            let cold_refs: [&MetalList; 4] = [&cold[0], &cold[1], &cold[2], &cold[3]];
            let cold_lists = glue::Lists::Owned(&cold_refs);
            let mut after = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_heap_draw_sources(t, &cold_lists, &mut after, None);
            assert_eq!(
                after.found_sorted_by_work(),
                [Vec::new(), Vec::new()],
                "reused workers must not leak prior submit finds"
            );

            let mut again = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_heap_draw_sources(t, &hot_lists, &mut again, None);
            assert_eq!(again.found_sorted_by_work(), expected);

            drop(views);
        })
        .expect("title");
    }

    /// Medium synced list (48..96 heap draws) must join the 6-way batch and match serial.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_scan_medium_list_matches_serial() {
        use crate::native::textures::bake::{HeapDrawScan, parallel_sync_named_enabled};
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        if !parallel_sync_named_enabled() {
            return;
        }

        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let bindless = Rc::new(ComputePso {
                binding: Some(Binding {
                    name: "medium_bindless".into(),
                    heap: true,
                    ..Default::default()
                }),
                ..Rc::into_inner(
                    t.host
                        .compute_pipeline(&dxil, [64, 1, 1])
                        .expect("compute pipeline"),
                )
                .expect("unique compute pso")
            });

            let mut ml = MetalList::default();
            ml.list.set_heaps(Some(&heap), None);
            for i in 0u32..64 {
                ml.list.set_compute_pipeline(&bindless);
                ml.list.set_compute_root_constants(0, &[i % 64, 0x7fff_ffff]);
                ml.list.dispatch(1, 1, 1).expect("dispatch");
            }
            assert_eq!(ml.list.heap_draw_cmds_synced, ml.list.cmds.len());
            let n = ml.list.heap_draw_cmds.len();
            assert!(
                (48..96).contains(&n),
                "fixture needs medium synced heap draws in 48..96, got {n}"
            );
            assert_eq!(metal_list_cmd_count(&ml), n);

            let refs: [&MetalList; 1] = [&ml];
            let lists = glue::Lists::Owned(&refs);

            let mut serial = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_one_metal_list(t, &ml, &mut serial, None);
            let expected = serial.found_sorted_by_work();
            let expected_counts = serial.visit_draw_counts();
            assert!(
                !expected[1].is_empty(),
                "fixture must find dispatch heap indices"
            );

            for _ in 0..3 {
                let mut parallel = HeapDrawScan::new_fast(t.host.memory(), true);
                scan_heap_draw_sources(t, &lists, &mut parallel, None);
                assert_eq!(
                    parallel.found_sorted_by_work(),
                    expected,
                    "medium-list chunked parallel must match serial finds"
                );
                assert_eq!(
                    parallel.visit_draw_counts(),
                    expected_counts,
                    "medium-list chunked parallel must match serial draw visit counts"
                );
            }

            drop(views);
        })
        .expect("title");
    }

    /// One large synced list (≥96 heap draws) must chunk across bake_scan_workers and match serial.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_scan_single_large_list_matches_serial() {
        use crate::native::textures::bake::{HeapDrawScan, parallel_sync_named_enabled};
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        if !parallel_sync_named_enabled() {
            return;
        }

        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let bindless = Rc::new(ComputePso {
                binding: Some(Binding {
                    name: "single_large_bindless".into(),
                    heap: true,
                    ..Default::default()
                }),
                ..Rc::into_inner(
                    t.host
                        .compute_pipeline(&dxil, [64, 1, 1])
                        .expect("compute pipeline"),
                )
                .expect("unique compute pso")
            });
            let plain = Rc::new(ComputePso {
                binding: Some(Binding {
                    name: "single_large_plain".into(),
                    heap: false,
                    ..Default::default()
                }),
                ..Rc::into_inner(
                    t.host
                        .compute_pipeline(&dxil, [64, 1, 1])
                        .expect("compute pipeline"),
                )
                .expect("unique compute pso")
            });

            let mut ml = MetalList::default();
            ml.list.set_heaps(Some(&heap), None);
            for i in 0u32..256 {
                if i % 2 == 0 {
                    ml.list.set_compute_pipeline(&bindless);
                    ml.list.set_compute_root_constants(0, &[i % 64, 0x7fff_ffff]);
                } else {
                    ml.list.set_compute_pipeline(&plain);
                    ml.list.set_compute_root_constants(0, &[0, 0]);
                }
                ml.list.dispatch(1, 1, 1).expect("dispatch");
            }
            assert_eq!(ml.list.heap_draw_cmds_synced, ml.list.cmds.len());
            assert!(
                ml.list.heap_draw_cmds.len() >= 96,
                "fixture needs ≥96 synced heap draws, got {}",
                ml.list.heap_draw_cmds.len()
            );
            assert_eq!(metal_list_cmd_count(&ml), ml.list.heap_draw_cmds.len());

            let refs: [&MetalList; 1] = [&ml];
            let lists = glue::Lists::Owned(&refs);

            let mut serial = HeapDrawScan::new_fast(t.host.memory(), true);
            // Force the serial path: parallel_sync_named is on, so call scan_one directly.
            scan_one_metal_list(t, &ml, &mut serial, None);
            let expected = serial.found_sorted_by_work();
            assert!(
                !expected[1].is_empty(),
                "fixture must find dispatch heap indices"
            );

            for _ in 0..3 {
                let mut parallel = HeapDrawScan::new_fast(t.host.memory(), true);
                scan_heap_draw_sources(t, &lists, &mut parallel, None);
                assert_eq!(
                    parallel.found_sorted_by_work(),
                    expected,
                    "single-list chunked parallel must match serial finds"
                );
            }

            drop(views);
        })
        .expect("title");
    }

    /// Recorded `bake_cmds` scan must match a full `cmds` walk; `warm_list_readable` notes every fast heap.
    #[cfg(target_os = "macos")]
    #[test]
    fn fast_bake_cmds_scan_matches_full_and_warms_heaps() {
        use crate::native::textures::bake::HeapDrawScan;
        use baremetal_backend::resources::{DrawCall, DrawState, HeapKind};

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };

        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc.clone(), retire_heap);

            let make_compute = |name: &str, heap_reads: bool| {
                Rc::new(ComputePso {
                    binding: Some(Binding {
                        name: name.into(),
                        heap: heap_reads,
                        ..Default::default()
                    }),
                    ..Rc::into_inner(
                        t.host
                            .compute_pipeline(&dxil, [64, 1, 1])
                            .expect("compute pipeline"),
                    )
                    .expect("unique compute pso")
                })
            };
            let heap_dispatch = TitleOwned::new(t, make_compute("bake_cmds_heap_dispatch", true), retire_compute);
            let plain_dispatch = TitleOwned::new(t, make_compute("bake_cmds_plain_dispatch", false), retire_compute);

            let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
            let gfx_state = crate::native::state::Graphics::guess_base()
                .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
            let gfx_pso = match t.render_pipe(&vs, Some(&ps), &gfx_state, "bake_cmds draw") {
                Pipe::Render(pso, _) => pso,
                Pipe::Refused(w) => panic!("expected render pipeline, got refused: {w}"),
                _ => panic!("expected render pipeline"),
            };
            let heap_draw_binding = TitleOwned::new(
                t,
                Rc::new(Binding {
                    name: "bake_cmds_heap_draw".into(),
                    heap: true,
                    ..Default::default()
                }),
                retire_binding,
            );
            let plain_draw_binding = TitleOwned::new(
                t,
                Rc::new(Binding {
                    name: "bake_cmds_plain_draw".into(),
                    heap: false,
                    ..Default::default()
                }),
                retire_binding,
            );
            let gfx_owned = TitleOwned::new(t, gfx_pso, retire_render);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.compute_pipes.push(heap_dispatch);
            fast.compute_pipes.push(plain_dispatch);
            fast.render_pipes.push((gfx_owned.clone(), Some(heap_draw_binding)));
            fast.render_pipes.push((gfx_owned, Some(plain_draw_binding)));

            let empty = Span::default();
            let heaps = (Some(0u32), None);
            let dispatch = |pso: u32| FastCmd::Dispatch {
                pso,
                roots: empty,
                heaps,
                groups: [1, 1, 1],
                threads: [u32::MAX; 3],
                indirect: None,
                count: None,
                records: (0, 1),
            };
            let draw = |pipe: u32| FastCmd::Draw {
                pipe,
                topology: Topology::Triangles,
                roots: empty,
                heaps,
                targets: u32::MAX,
                vertex: empty,
                index: None,
                state: DrawState::default(),
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: None,
                count: None,
                records: (0, 1),
            };

            // Mixed: heap dispatch, plain dispatch, heap draw, plain draw, heap dispatch.
            fast.cmds = vec![
                (0, 0, dispatch(0)),
                (0, 0, dispatch(1)),
                (0, 0, draw(0)),
                (0, 0, draw(1)),
                (0, 0, dispatch(0)),
            ];
            fast.bake_draws = vec![2];
            fast.bake_cmds = vec![0, 2, 4];

            let mut recorded = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(t, &fast, &mut recorded, 0, fast.bake_cmds.len(), true, None);
            let mut full = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(t, &fast, &mut full, 0, fast.cmds.len(), false, None);
            assert_eq!(
                recorded.found_sorted_by_work(),
                full.found_sorted_by_work(),
                "recorded bake_cmds scan must match full cmds scan"
            );
            assert_eq!(
                recorded.visit_draw_counts(),
                full.visit_draw_counts(),
                "recorded bake_cmds visit counts must match full cmds scan"
            );
            assert_eq!(
                recorded.visit_draw_counts(),
                (1, 1),
                "4-entry FastHeapCmdSig ring deduplicates the repeated identical dispatch"
            );

            // Chunked recorded slices must produce identical texture findings.
            let mut chunked = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(t, &fast, &mut chunked, 0, 1, true, None);
            scan_fast_list_slice(t, &fast, &mut chunked, 1, 3, true, None);
            assert_eq!(chunked.found_sorted_by_work(), recorded.found_sorted_by_work());

            let mut ml = MetalList::default();
            ml.fast = fast;
            let mut readable = baremetal_core::fast_hash::HashMap::default();
            warm_list_readable(t, &ml, &mut readable);
            assert_eq!(ml.fast.heaps.len(), 1);
            for h in &ml.fast.heaps {
                assert!(
                    readable.contains_key(&h.get(t).start),
                    "warm_list_readable must note every FastState heap"
                );
            }

            drop(views);
        })
        .expect("title");
    }

    /// Consecutive identical `(is_dispatch, heap, indirect, roots)` cmds must yield the same
    /// `found_sorted_by_work` as visiting every duplicate (set-union scan).
    #[cfg(target_os = "macos")]
    #[test]
    fn consecutive_identical_fast_roots_match_full_found_sorted() {
        use crate::native::textures::bake::HeapDrawScan;
        use baremetal_backend::resources::{DrawCall, DrawState, HeapKind};

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };

        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc, retire_heap);

            let heap_dispatch = TitleOwned::new(
                t,
                Rc::new(ComputePso {
                    binding: Some(Binding {
                        name: "dup_heap_dispatch".into(),
                        heap: true,
                        ..Default::default()
                    }),
                    ..Rc::into_inner(
                        t.host
                            .compute_pipeline(&dxil, [64, 1, 1])
                            .expect("compute pipeline"),
                    )
                    .expect("unique compute pso")
                }),
                retire_compute,
            );
            let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
            let gfx_state = crate::native::state::Graphics::guess_base()
                .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
            let gfx_pso = match t.render_pipe(&vs, Some(&ps), &gfx_state, "dup draw") {
                Pipe::Render(pso, _) => pso,
                Pipe::Refused(w) => panic!("expected render pipeline, got refused: {w}"),
                _ => panic!("expected render pipeline"),
            };
            let heap_draw_binding = TitleOwned::new(
                t,
                Rc::new(Binding {
                    name: "dup_heap_draw".into(),
                    heap: true,
                    ..Default::default()
                }),
                retire_binding,
            );
            let gfx_owned = TitleOwned::new(t, gfx_pso, retire_render);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.compute_pipes.push(heap_dispatch);
            fast.render_pipes.push((gfx_owned, Some(heap_draw_binding)));
            // Root constants carry texture indices 11 and 22 (heap count 64).
            fast.root_words.extend_from_slice(&[11u32, 22]);
            fast.root_entries
                .push(FastRootEntry::Constants(Span { start: 0, len: 2 }));
            let roots = Span { start: 0, len: 1 };
            let heaps = (Some(0u32), None);
            let dispatch = || FastCmd::Dispatch {
                pso: 0,
                roots,
                heaps,
                groups: [1, 1, 1],
                threads: [u32::MAX; 3],
                indirect: None,
                count: None,
                records: (0, 1),
            };
            let draw = || FastCmd::Draw {
                pipe: 0,
                topology: Topology::Triangles,
                roots,
                heaps,
                targets: u32::MAX,
                vertex: Span::default(),
                index: None,
                state: DrawState::default(),
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: None,
                count: None,
                records: (0, 1),
            };

            // Eight identical draws then eight identical dispatches (same Span / heap / indirect).
            fast.cmds = (0..8)
                .map(|i| (0, i, draw()))
                .chain((0..8).map(|i| (0, 8 + i, dispatch())))
                .collect();
            fast.bake_draws = (0..8).collect();
            fast.bake_cmds = (0..16).collect();
            // Record-time unique set (what push_cmd would have built): one draw + one dispatch.
            fast.bake_unique = vec![0, 8];
            fast.bake_unique_seen.insert((false, 0, None, roots));
            fast.bake_unique_seen.insert((true, 0, None, roots));

            let mut via_unique = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(t, &fast, &mut via_unique, 0, fast_recorded_scan_len(&fast), true, None);

            let mut deduped = HeapDrawScan::new_fast(t.host.memory(), true);
            // Force bake_cmds path (clear unique) to compare against in-scan HashSet dedup.
            fast.bake_unique.clear();
            fast.bake_unique_seen.clear();
            scan_fast_list_slice(t, &fast, &mut deduped, 0, fast.bake_cmds.len(), true, None);
            assert_eq!(
                via_unique.found_sorted_by_work(),
                deduped.found_sorted_by_work(),
                "record-time bake_unique must match submit-time bake_cmds set-union"
            );
            // Restore unique for any later assertions that prefer the fast path.
            fast.bake_unique = vec![0, 8];
            fast.bake_unique_seen.insert((false, 0, None, roots));
            fast.bake_unique_seen.insert((true, 0, None, roots));

            // `fast_verify: Some` disables consecutive skip so every duplicate is visited.
            let mut every = HeapDrawScan::new_fast(t.host.memory(), true);
            let mut verify_sink = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(
                t,
                &fast,
                &mut every,
                0,
                fast.bake_cmds.len(),
                true,
                Some(&mut verify_sink),
            );

            assert_eq!(
                deduped.found_sorted_by_work(),
                every.found_sorted_by_work(),
                "consecutive-root skip must keep the same texture indices as scanning every duplicate"
            );
            let found = deduped.found_sorted_by_work();
            let draw_ix: Vec<usize> = found[0].iter().flat_map(|(_, ix)| ix.iter().copied()).collect();
            let disp_ix: Vec<usize> = found[1].iter().flat_map(|(_, ix)| ix.iter().copied()).collect();
            assert!(
                draw_ix.contains(&11) && draw_ix.contains(&22),
                "draws must find constant indices: {draw_ix:?}"
            );
            assert_eq!(draw_ix, disp_ix, "same roots → same indices for draws and dispatches");
            assert_eq!(
                deduped.visit_draw_counts(),
                (1, 1),
                "consecutive skip must visit one draw + one dispatch"
            );
            assert_eq!(
                every.visit_draw_counts(),
                (8, 8),
                "verify path must visit every duplicate"
            );

            drop(views);
        })
        .expect("title");
    }

    /// Alternating A/B/A/B root spans must skip via the 4-entry FastHeapCmdSig MRU (not only A/A).
    #[cfg(target_os = "macos")]
    #[test]
    fn alternating_ab_ab_fast_roots_match_full_found_sorted() {
        use crate::native::textures::bake::HeapDrawScan;
        use baremetal_backend::resources::{DrawCall, DrawState, HeapKind};

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc, retire_heap);

            let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
            let gfx_state = crate::native::state::Graphics::guess_base()
                .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
            let gfx_pso = match t.render_pipe(&vs, Some(&ps), &gfx_state, "alt draw") {
                Pipe::Render(pso, _) => pso,
                Pipe::Refused(w) => panic!("expected render pipeline, got refused: {w}"),
                _ => panic!("expected render pipeline"),
            };
            let heap_draw_binding = TitleOwned::new(
                t,
                Rc::new(Binding {
                    name: "alt_heap_draw".into(),
                    heap: true,
                    ..Default::default()
                }),
                retire_binding,
            );
            let gfx_owned = TitleOwned::new(t, gfx_pso, retire_render);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.render_pipes.push((gfx_owned, Some(heap_draw_binding)));
            // Two distinct constant-root spans: A = [11,22], B = [33,44].
            fast.root_words.extend_from_slice(&[11u32, 22, 33, 44]);
            fast.root_entries
                .push(FastRootEntry::Constants(Span { start: 0, len: 2 }));
            fast.root_entries
                .push(FastRootEntry::Constants(Span { start: 2, len: 2 }));
            let roots_a = Span { start: 0, len: 1 };
            let roots_b = Span { start: 1, len: 1 };
            let heaps = (Some(0u32), None);
            let draw = |roots: Span| FastCmd::Draw {
                pipe: 0,
                topology: Topology::Triangles,
                roots,
                heaps,
                targets: u32::MAX,
                vertex: Span::default(),
                index: None,
                state: DrawState::default(),
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: None,
                count: None,
                records: (0, 1),
            };

            // A/B/A/B/A/B/A/B — consecutive-only dedup would visit all 8; 4-entry MRU visits 2.
            fast.cmds = (0..8)
                .map(|i| (0, i, draw(if i % 2 == 0 { roots_a } else { roots_b })))
                .collect();
            fast.bake_draws = (0..8).collect();
            fast.bake_cmds = (0..8).collect();

            let mut deduped = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(t, &fast, &mut deduped, 0, fast.bake_cmds.len(), true, None);

            let mut every = HeapDrawScan::new_fast(t.host.memory(), true);
            let mut verify_sink = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(
                t,
                &fast,
                &mut every,
                0,
                fast.bake_cmds.len(),
                true,
                Some(&mut verify_sink),
            );

            assert_eq!(
                deduped.found_sorted_by_work(),
                every.found_sorted_by_work(),
                "A/B/A/B MRU skip must keep the same texture indices as scanning every draw"
            );
            let found = deduped.found_sorted_by_work();
            let draw_ix: Vec<usize> = found[0].iter().flat_map(|(_, ix)| ix.iter().copied()).collect();
            assert!(
                draw_ix.contains(&11)
                    && draw_ix.contains(&22)
                    && draw_ix.contains(&33)
                    && draw_ix.contains(&44),
                "both A and B root constants must be found: {draw_ix:?}"
            );
            assert_eq!(
                deduped.visit_draw_counts(),
                (2, 0),
                "4-entry MRU must visit one A + one B draw"
            );
            assert_eq!(
                every.visit_draw_counts(),
                (8, 0),
                "verify path must visit every alternating draw"
            );

            drop(views);
        })
        .expect("title");
    }

    /// 8-entry MRU skips nearby repeats; with slice ≥16 a HashSet skips repeats after >8
    /// distinct intervening sigs. `fast_verify: Some` visits every cmd (no dedup).
    #[cfg(target_os = "macos")]
    #[test]
    fn fast_heap_cmd_sig_mru8_and_seen_set_dedup() {
        use crate::native::textures::bake::HeapDrawScan;
        use baremetal_backend::resources::{DrawCall, DrawState, HeapKind};

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc, retire_heap);

            let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
            let gfx_state = crate::native::state::Graphics::guess_base()
                .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
            let gfx_pso = match t.render_pipe(&vs, Some(&ps), &gfx_state, "mru8 seen") {
                Pipe::Render(pso, _) => pso,
                Pipe::Refused(w) => panic!("expected render pipeline, got refused: {w}"),
                _ => panic!("expected render pipeline"),
            };
            let heap_draw_binding = TitleOwned::new(
                t,
                Rc::new(Binding {
                    name: "mru8_seen_heap_draw".into(),
                    heap: true,
                    ..Default::default()
                }),
                retire_binding,
            );
            let gfx_owned = TitleOwned::new(t, gfx_pso, retire_render);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.render_pipes.push((gfx_owned, Some(heap_draw_binding)));
            // Nine distinct constant-root spans (sig 0..8); each pair is a unique texture index pair.
            for i in 0u32..9 {
                fast.root_words.extend_from_slice(&[100 + i, 200 + i]);
                fast.root_entries
                    .push(FastRootEntry::Constants(Span { start: i * 2, len: 2 }));
            }
            let heaps = (Some(0u32), None);
            let draw = |roots: Span| FastCmd::Draw {
                pipe: 0,
                topology: Topology::Triangles,
                roots,
                heaps,
                targets: u32::MAX,
                vertex: Span::default(),
                index: None,
                state: DrawState::default(),
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: None,
                count: None,
                records: (0, 1),
            };
            let root = |i: u32| Span { start: i, len: 1 };

            // 16 cmds: visit 0..8, then repeat 0 (past 8-entry MRU → HashSet), then 0/1/0/1 (MRU).
            let order: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 1, 0, 1, 0, 1];
            fast.cmds = order
                .iter()
                .enumerate()
                .map(|(i, &r)| (0, i, draw(root(r))))
                .collect();
            fast.bake_draws = (0..16).collect();
            fast.bake_cmds = (0..16).collect();

            let mut deduped = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(t, &fast, &mut deduped, 0, fast.bake_cmds.len(), true, None);

            let mut every = HeapDrawScan::new_fast(t.host.memory(), true);
            let mut verify_sink = HeapDrawScan::new_fast(t.host.memory(), true);
            scan_fast_list_slice(
                t,
                &fast,
                &mut every,
                0,
                fast.bake_cmds.len(),
                true,
                Some(&mut verify_sink),
            );

            assert_eq!(
                deduped.found_sorted_by_work(),
                every.found_sorted_by_work(),
                "MRU+HashSet dedup must keep the same texture indices as scanning every draw"
            );
            assert_eq!(
                deduped.visit_draw_counts(),
                (9, 0),
                "9 unique sigs: first 0..8 visited once; later 0/1 repeats skipped"
            );
            assert_eq!(
                every.visit_draw_counts(),
                (16, 0),
                "verify path must visit every draw (no FastHeapCmdSig dedup)"
            );

            drop(views);
        })
        .expect("title");
    }

    /// Merging `lists` + `held` into a single `HeapDrawScan` take/finish produces bit-identical
    /// ensured indices and `held_scanned` cache state vs scanning and finishing them separately.
    #[cfg(target_os = "macos")]
    #[test]
    fn merged_single_scan_matches_separate_list_and_held_scans() {
        use crate::hold::Item;
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");

        glue::with_title(|t| {
            let prev_held = std::mem::take(&mut t.held);
            let prev_scanned = std::mem::take(&mut t.held_scanned);

            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let bindless = Rc::new(ComputePso {
                binding: Some(Binding {
                    name: "merged_single_scan".into(),
                    heap: true,
                    ..Default::default()
                }),
                ..Rc::into_inner(
                    t.host
                        .compute_pipeline(&dxil, [64, 1, 1])
                        .expect("compute pipeline"),
                )
                .expect("unique compute pso")
            });

            // Submitted list names slots 11 and 22.
            let mut ml = MetalList::default();
            ml.list.set_heaps(Some(&heap), None);
            ml.list.set_compute_pipeline(&bindless);
            ml.list.set_compute_root_constants(0, &[11, 22]);
            ml.list.dispatch(1, 1, 1).expect("list dispatch");
            let refs: [&MetalList; 1] = [&ml];
            let lists = glue::Lists::Owned(&refs);

            // Held segment names overlapping slot 22 and distinct slot 33.
            let mut held_list = NativeList::default();
            held_list.set_heaps(Some(&heap), None);
            held_list.set_compute_pipeline(&bindless);
            held_list.set_compute_root_constants(0, &[22, 33]);
            held_list.dispatch(1, 1, 1).expect("held dispatch");
            let held_rc = Rc::new(held_list);
            let held_key = Rc::as_ptr(&held_rc) as usize;
            t.held.push(0x5CA1, Item::Segment(Rc::clone(&held_rc), Vec::new()));

            let held_cache_summary = |t: &MetalTitle| -> (Vec<usize>, u64) {
                let e = t.held_scanned.get(&held_key).expect("held segment cached");
                let mut ix: Vec<usize> = e
                    .2
                    .iter()
                    .flat_map(|(_, indices, ..)| indices.iter().copied())
                    .collect();
                ix.sort_unstable();
                ix.dedup();
                (ix, e.3)
            };

            // 1) Reference: two separate scan take/finish passes (lists, then held).
            let mut scan_lists = t.take_bake_scan_scratch(true);
            scan_heap_draw_sources(t, &lists, &mut scan_lists, None);
            let found_lists = scan_lists.found_sorted_by_work();
            t.finish_heap_draw_scan(scan_lists);

            let mut scan_held_only = t.take_bake_scan_scratch(true);
            t.scan_held(&mut scan_held_only);
            let found_held = scan_held_only.found_sorted_by_work();
            t.finish_heap_draw_scan(scan_held_only);

            let sep_held_state = held_cache_summary(t);
            assert_eq!(sep_held_state.0, vec![22, 33]);
            let mut expected_union: Vec<usize> = found_lists[1]
                .iter()
                .chain(found_held[1].iter())
                .flat_map(|(_, ix)| ix.iter().copied())
                .collect();
            expected_union.sort_unstable();
            expected_union.dedup();
            assert_eq!(expected_union, vec![11, 22, 33]);

            // 2) Merged single scan: one take -> lists -> held -> one finish.
            t.held_scanned.clear();
            let mut merged = t.take_bake_scan_scratch(true);
            scan_heap_draw_sources(t, &lists, &mut merged, None);
            t.scan_held(&mut merged);
            let found_merged = merged.found_sorted_by_work();
            t.finish_heap_draw_scan(merged);

            let mut merged_union: Vec<usize> = found_merged[1]
                .iter()
                .flat_map(|(_, ix)| ix.iter().copied())
                .collect();
            merged_union.sort_unstable();
            merged_union.dedup();
            assert_eq!(
                merged_union, expected_union,
                "merged single scan must find the exact deduplicated union of list and held slots"
            );
            assert_eq!(
                held_cache_summary(t),
                sep_held_state,
                "merged single scan must leave identical held_scanned cache state"
            );

            // 3) End-to-end `keep_heap_draw_sources_for_lists` uses the merged path and caches held.
            t.held_scanned.clear();
            // Advance `resources_epoch` with zero leftover state so `HeldSkipFinger` is strictly fresh.
            t.host.register_buffer(0xDEAD_5CA1, 0x1000, 64);
            t.host.release_resource(0xDEAD_5CA1);
            let runs_before = KEEP_HELD_SCAN_RUNS.load(Ordering::Relaxed);
            keep_heap_draw_sources_for_lists(t, &lists);
            assert_eq!(
                KEEP_HELD_SCAN_RUNS.load(Ordering::Relaxed).saturating_sub(runs_before),
                1,
                "keep_heap_draw_sources_for_lists must run held scan inside the merged pass"
            );
            assert_eq!(held_cache_summary(t), sep_held_state);
            assert!(
                t.bake_scan_scratch.is_some(),
                "merged pass must restore bake_scan_scratch once cleanly"
            );

            t.held = prev_held;
            t.held_scanned = prev_scanned;
            drop((held_rc, views));
        })
        .expect("title");
    }

    #[test]
    fn should_scan_held_detects_same_count_segment_swap_aba() {
        use crate::hold::Item;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        if crate::frame::current() == 0 {
            let mut token = 0u64;
            let _ = crate::frame::wait(
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                2, // TOKEN_ON_TIMEOUT
                &mut token,
            );
        }
        assert_ne!(crate::frame::current(), 0);

        glue::with_title(|t| {
            let prev_held = std::mem::take(&mut t.held);
            let seg_a = Rc::new(NativeList::default());
            let seg_b = Rc::new(NativeList::default());
            assert_ne!(Rc::as_ptr(&seg_a), Rc::as_ptr(&seg_b));

            t.held.push(1, Item::Segment(seg_a.clone(), Vec::new()));
            assert!(should_scan_held(t), "first scan of [seg_a] must run");
            if crate::native::textures::bake::held_reval_once_a_frame() {
                assert!(!should_scan_held(t), "unchanged [seg_a] in same frame skips");
            }

            // Swap [seg_a] -> [seg_b] keeping `held_count == 1` and all other epochs identical.
            t.held = Default::default();
            t.held.push(1, Item::Segment(seg_b.clone(), Vec::new()));
            assert!(
                should_scan_held(t),
                "same-count segment swap [seg_a] -> [seg_b] must defeat HeldSkipFinger ABA"
            );
            if crate::native::textures::bake::held_reval_once_a_frame() {
                assert!(!should_scan_held(t), "settled [seg_b] in same frame skips");
            }

            t.held = prev_held;
            drop((seg_a, seg_b));
        })
        .expect("title");
    }

    /// Off-lock footprint whose host epochs still match must skip `resolve_roots_span` under TITLE.
    #[cfg(target_os = "macos")]
    #[test]
    fn binding_capture_hit_skips_locked_roots_resolve() {
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        if !binding_capture_enabled() {
            return;
        }

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc.clone(), retire_heap);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.root_entries.push(FastRootEntry::Table(0, 3));
            fast.root_entries.push(FastRootEntry::View(0x1000));
            let roots = Span { start: 0, len: 2 };
            let heaps = (Some(0u32), None);
            let cmd = FastCmd::Dispatch {
                pso: 0,
                roots,
                heaps,
                groups: [1, 1, 1],
                threads: [u32::MAX; 3],
                indirect: None,
                count: None,
                records: (0, 1),
            };
            let span = FastState::capture_span_for_cmd(&fast, &cmd);
            assert!(span.is_some(), "dispatch with heaps/roots must capture");
            fast.binding_spans_buf.push(span);
            fast.cmds.push((0, 0, cmd));

            let before = RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed);
            let captured = fast
                .resolve_from_capture(t, 0)
                .expect("fresh capture must hit");
            assert_eq!(
                RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed),
                before,
                "capture hit must not re-walk roots under the lock"
            );
            let locked_roots = fast.resolve_roots_span(t, roots);
            let locked_heaps = FastState::resolve_heaps(&fast.heaps, t, heaps);
            assert_eq!(
                RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed),
                before + 1,
                "locked resolve_roots_span must remain the counted path"
            );
            assert_eq!(captured.0.len(), locked_roots.len());
            assert!(matches!(captured.0[0], Some(Root::Table(_, 3))));
            assert!(matches!(captured.0[1], Some(Root::View(0x1000))));
            assert!(Rc::ptr_eq(
                captured.1.0.as_ref().unwrap(),
                locked_heaps.0.as_ref().unwrap()
            ));
            drop(views);
        })
        .expect("title");
    }

    /// Stamped epochs that moved must fail closed back to today's locked resolve.
    #[cfg(target_os = "macos")]
    #[test]
    fn binding_capture_stale_epoch_falls_back_to_locked_resolve() {
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        if !binding_capture_enabled() {
            return;
        }

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc, retire_heap);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.root_entries.push(FastRootEntry::Table(0, 1));
            let roots = Span { start: 0, len: 1 };
            let heaps = (Some(0u32), None);
            let cmd = FastCmd::Dispatch {
                pso: 0,
                roots,
                heaps,
                groups: [1, 1, 1],
                threads: [u32::MAX; 3],
                indirect: None,
                count: None,
                records: (0, 1),
            };
            fast.binding_spans_buf
                .push(FastState::capture_span_for_cmd(&fast, &cmd));
            fast.cmds.push((0, 0, cmd));

            let cur = t.host.binding_capture_epochs();
            *fast.capture_epochs.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(crate::native::host::BindingCaptureEpochs {
                    map: cur.map,
                    heap: cur.heap,
                    write: cur.write.wrapping_add(1),
                });
            let before = RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed);
            assert!(
                fast.resolve_from_capture(t, 0).is_none(),
                "write epoch move must fail closed"
            );
            let _ = fast.resolve_roots_span(t, roots);
            assert_eq!(
                RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed),
                before + 1,
                "fallback must use locked resolve_roots_span"
            );
            drop(views);
        })
        .expect("title");
    }

    /// No footprint (switch-off / incomplete capture) keeps today's resolve_roots_span sequence.
    #[cfg(target_os = "macos")]
    #[test]
    fn binding_capture_absent_uses_locked_resolve_sequence() {
        use baremetal_backend::resources::HeapKind;

        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };

        glue::with_title(|t| {
            let views = vec![0u32; 64 * 8];
            let at = views.as_ptr() as u64;
            let heap_rc = t.host.heap(HeapKind::Resource, at, 64).expect("test heap");
            let heap = TitleOwned::new(t, heap_rc, retire_heap);

            let mut fast = FastState::<Metal>::default();
            fast.heaps.push(heap);
            fast.root_entries.push(FastRootEntry::View(0xABC));
            let roots = Span { start: 0, len: 1 };
            let heaps = (Some(0u32), None);
            let cmd = FastCmd::Dispatch {
                pso: 0,
                roots,
                heaps,
                groups: [1, 1, 1],
                threads: [u32::MAX; 3],
                indirect: None,
                count: None,
                records: (0, 1),
            };
            // Incomplete footprint: cmds without parallel spans → locked path.
            fast.cmds.push((0, 0, cmd));
            assert!(fast.binding_spans_buf.is_empty());

            let before = RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed);
            assert!(fast.resolve_from_capture(t, 0).is_none());
            let locked = fast.resolve_roots_span(t, roots);
            assert_eq!(RESOLVE_ROOTS_CALLS.load(Ordering::Relaxed), before + 1);
            assert!(matches!(locked.as_slice(), [Some(Root::View(0xABC))]));
            drop(views);
        })
        .expect("title");
    }
}
