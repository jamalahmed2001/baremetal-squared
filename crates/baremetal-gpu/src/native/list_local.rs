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

use baremetal_core::fast_hash::HashMap;
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use baremetal_backend::resources::{DrawCall, DrawState, Format, GraphicsBackend, Topology};
use baremetal_metal::metal::Metal;

use super::pipeline_trace::{self, Skip, Work};
use super::glue::{self, MetalList, MetalTitle};
use super::list::{
    Binding, Cmd, ComputePso, NativeHeap, Root, Targets, rect_strip_repeats, skip_direct_dispatch, skip_direct_draw,
};
use super::recorded_root::{Input as RootInput, Layout as RootLayout, RecordedArgs};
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

fn retire(item: Retired) {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(item);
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
    loop {
        let batch = {
            let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                break;
            }
            std::mem::take(&mut *q)
        };
        drop(batch);
    }
}

/// Wraps a `Title`-owned `Rc<T>` behind an atomic `Arc` so worker threads can retain and drop
/// references without touching `Rc`'s non-atomic count outside `TITLE`.
pub(crate) struct TitleOwned<T, Metadata = ()> {
    metadata: Metadata,
    inner: Option<Rc<T>>,
    retire: fn(Rc<T>),
}

// SAFETY: `inner` is private and only accessed through `new`/`get`, which by convention on the
// native host are called only while holding `TITLE` (`PUBLISHED_*` never stores standalone test or
// `offline` `Title` instances). Outside `TITLE`, worker threads only clone/drop `Arc<TitleOwned<T>>`;
// `Drop` moves `Rc<T>` by value to `RETIRED` without touching `Rc`'s refcount or `T`.
unsafe impl<T, Metadata: Send> Send for TitleOwned<T, Metadata> {}
// SAFETY: Shared references `&TitleOwned<T>` only expose `inner` when the caller follows the
// `TITLE`-held convention above. Bake preparation borrows immutable fields while retaining the
// surrounding Arc. It never touches an Rc count or a mutable field.
unsafe impl<T, Metadata: Sync> Sync for TitleOwned<T, Metadata> {}

impl<T, Metadata> TitleOwned<T, Metadata> {
    fn new<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        _locked: &Title<P>,
        rc: Rc<T>,
        retire: fn(Rc<T>),
        metadata: Metadata,
    ) -> Arc<Self> {
        Arc::new(Self { inner: Some(rc), retire, metadata })
    }

    fn get<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        &self,
        _locked: &Title<P>,
    ) -> &Rc<T> {
        self.inner.as_ref().expect("live until Drop")
    }
}

impl<T, Metadata> Drop for TitleOwned<T, Metadata> {
    fn drop(&mut self) {
        if let Some(rc) = self.inner.take() {
            (self.retire)(rc);
        }
    }
}

type HeapHandle<B> = Arc<TitleOwned<NativeHeap<B>, u64>>;
type ComputeHandle<B> = Arc<TitleOwned<ComputePso<B>, Option<RootLayout>>>;
type BindingHandle = Arc<TitleOwned<Binding, Option<RootLayout>>>;

struct PublishedHeap {
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: HeapHandle<Metal>,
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
    heaps.retain(|h| h.start != start);
    heaps.push(PublishedHeap {
        start,
        end,
        step,
        sampler,
        heap: TitleOwned::new(
            t, heap.clone(), retire_heap, super::recorded_root::table_step(heap.kind),
        ),
    });
    PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn ensure_published_heap(t: &MetalTitle, heap: &Rc<NativeHeap<Metal>>) {
    let exists = PUBLISHED_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|h| h.start == heap.start);
    if !exists {
        let sampler = heap.kind == baremetal_backend::resources::HeapKind::Sampler;
        let step = if sampler { 16 } else { 32 };
        publish_heap(t, heap.start, heap.start + step * heap.count as u64, step, sampler, heap);
    }
}

pub(super) fn forget_heap(start: u64) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.start != start);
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
        pso: ComputeHandle<Metal>,
        threads: [usize; 3],
    },
    Render {
        pso: Arc<TitleOwned<MetalRenderPipeline>>,
        binding: Option<BindingHandle>,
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
            pso: TitleOwned::new(
                t, pso.clone(), retire_compute, pso.binding.as_ref().and_then(RootLayout::publish),
            ),
        },
        Pipe::Render(pso, binding) => {
            let rect_strip = binding.as_ref().is_some_and(|b| b.rect_strip);
            PublishedPipe::Render {
                is_mesh: pso.mesh_threads().is_some(),
                mesh_split: pso.mesh_passes() > 1,
                pso: TitleOwned::new(t, pso.clone(), retire_render, ()),
                binding: binding.as_ref().map(|b| {
                    TitleOwned::new(t, b.clone(), retire_binding, RootLayout::publish(b))
                }),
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

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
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

/// The interned compute pipeline slot and root-entry span an ambient pass after a dispatch reads.
type AmbientCompute = (u32, Span);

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
    /// Ambient pass after the dispatch or draw recorded just before (`ambient::after`), decided
    /// at record time; the request is built under `TITLE` (it reads the pipeline's table slots).
    Ambient {
        role: super::ambient::Role,
        compute: Option<AmbientCompute>,
        targets: u32,
    },
}

type RenderPipeEntry<B> = (Arc<TitleOwned<<B as GraphicsBackend>::RenderPipeline>>, Option<Arc<TitleOwned<Binding, Option<RootLayout>>>>);

struct FastRecording {
    segment: usize,
    position: usize,
    cmd: FastCmd,
    args: Option<Arc<RecordedArgs>>,
}

pub(crate) struct FastState<B: GraphicsBackend> {
    heaps: Vec<HeapHandle<B>>,
    heaps_gen: u64,
    heap_ranges: Vec<CachedHeapRange>,
    compute_pipes: Vec<ComputeHandle<B>>,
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
    last_compute_roots: Option<(u64, u64, Span)>,
    last_graphics_roots: Option<(u64, u64, Span)>,
    last_vertex: Option<(u64, Span)>,
    target_sets: Vec<Targets<B>>,
    current_targets: u32,
    /// Pending commands in recording order.
    cmds: Vec<FastRecording>,
    bake_draws: Vec<usize>,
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
            last_compute_roots: None,
            last_graphics_roots: None,
            last_vertex: None,
            target_sets: Vec::new(),
            current_targets: u32::MAX,
            cmds: Vec::new(),
            bake_draws: Vec::new(),
            taken: false,
        }
    }
}

impl FastState<Metal> {
    fn root_input<'a>(&'a self, entry: &'a FastRootEntry) -> Option<RootInput<'a>> {
        match entry {
            FastRootEntry::None => None,
            FastRootEntry::View(_) => Some(RootInput::View),
            FastRootEntry::Table(h, at) => {
                Some(RootInput::Table((*at as u64 * self.heaps[*h as usize].metadata) as u32))
            }
            FastRootEntry::Constants(span) => {
                Some(RootInput::Constants(&self.root_words[span.range()]))
            }
        }
    }

    fn push_cmd(&mut self, entry: (usize, usize, FastCmd)) {
        let (seg, pos, cmd) = entry;
        if super::textures::bake::record_sources()
            && let FastCmd::Draw { pipe, heaps: (Some(_), _), .. } = &cmd
            && self
                .render_pipes
                .get(*pipe as usize)
                .and_then(|e| e.1.as_ref())
                .and_then(|b| b.inner.as_deref())
                .is_some_and(super::textures::bake::is_heap_draw)
        {
            self.bake_draws.push(self.cmds.len());
        }
        let args = match &cmd {
            FastCmd::Dispatch { pso, roots, threads, .. } => {
                let layout = self.compute_pipes.get(*pso as usize).and_then(|p| p.metadata.as_ref());
                let roots = *roots;
                layout.and_then(|layout| {
                    layout.capture(
                        |slot| {
                            self.root_entries
                                .get(roots.range())
                                .and_then(|entries| entries.get(usize::from(slot)))
                                .and_then(|e| self.root_input(e))
                        },
                        *threads,
                        None,
                    )
                })
            }
            FastCmd::Draw { pipe, roots, state, .. } => {
                let layout = self
                    .render_pipes
                    .get(*pipe as usize)
                    .and_then(|e| e.1.as_ref())
                    .and_then(|b| b.metadata.as_ref());
                let roots = *roots;
                layout.and_then(|layout| {
                    layout.capture(
                        |slot| {
                            self.root_entries
                                .get(roots.range())
                                .and_then(|entries| entries.get(usize::from(slot)))
                                .and_then(|e| self.root_input(e))
                        },
                        [u32::MAX; 3],
                        state.quad_sample_mask,
                    )
                })
            }
            FastCmd::Ambient { .. } => None,
        };
        self.cmds.push(FastRecording { segment: seg, position: pos, cmd, args });
    }

    pub(super) fn bake_draw_count(&self) -> usize {
        self.bake_draws.len()
    }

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
        for (index, record) in self.cmds.iter().enumerate() {
            let (scan, binding, roots, h) = match &record.cmd {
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
    pub(super) fn has_packet_commands(&self) -> bool {
        !self.cmds.is_empty()
    }

    pub(super) fn segment_has_cmds(&self, segment: usize) -> bool {
        self.cmds.iter().rev().take_while(|r| r.segment >= segment).any(|r| r.segment == segment)
    }

    fn intern_heap(&mut self, heap: HeapHandle<B>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Arc::ptr_eq(h, &heap)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(heap);
        idx
    }

    fn intern_compute_pipe(&mut self, pso: ComputeHandle<B>) -> u32 {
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
        binding: Option<Arc<TitleOwned<Binding, Option<RootLayout>>>>,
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

    fn record_vertex(&mut self, mesh: bool, vertex: &BTreeMap<usize, (u64, u32)>, vertex_gen: u64) -> Span {
        if mesh || vertex.is_empty() {
            return Span::default();
        }
        if let Some((vg, span)) = self.last_vertex
            && vg == vertex_gen
        {
            return span;
        }
        let start = self.vertex_entries.len() as u32;
        self.vertex_entries.extend(vertex.iter().map(|(&slot, &(addr, size))| (slot, addr, size)));
        let span = Span { start, len: vertex.len().min(usize::from(u16::MAX)) as u16 };
        self.last_vertex = Some((vertex_gen, span));
        span
    }

    fn clear_arenas(&mut self) {
        self.root_entries.clear();
        self.root_words.clear();
        self.vertex_entries.clear();
        self.last_compute_roots = None;
        self.last_graphics_roots = None;
        self.last_vertex = None;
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
        let found = heaps.iter().find(|h| (h.start..h.end).contains(&handle))?;
        let (start, end, step, sampler, heap) =
            (found.start, found.end, found.step, found.sampler, found.heap.clone());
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
        let step = super::recorded_root::table_step(rc.kind);
        self.heaps.push(TitleOwned::new(t, rc, retire_heap, step));
        idx
    }

    fn resolve_roots_span(&self, t: &MetalTitle, span: Span) -> Vec<Option<Root<Metal>>> {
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
        heaps: &[HeapHandle<Metal>],
        t: &MetalTitle,
        pair: (Option<u32>, Option<u32>),
    ) -> ResolvedHeaps {
        (
            pair.0.map(|s| heaps[s as usize].get(t).clone()),
            pair.1.map(|s| heaps[s as usize].get(t).clone()),
        )
    }

    pub(super) fn has_cmd_at(&self, seg: usize, pos: usize) -> bool {
        self.cmds.last().is_some_and(|r| r.segment == seg && r.position == pos)
    }
}

impl FastCmd {
    fn to_cmd(
        &self,
        fast: &FastState<Metal>,
        t: &MetalTitle,
        recorded: Option<Arc<RecordedArgs>>,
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
            } => Cmd::Dispatch {
                pso: fast.compute_pipes[*pso as usize].get(t).clone(),
                recorded,
                root: fast.resolve_roots_span(t, *roots),
                heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                groups: *groups,
                threads: *threads,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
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
                let (pso, binding) = &fast.render_pipes[*pipe as usize];
                Cmd::Draw {
                    pso: pso.get(t).clone(),
                    binding: binding.as_ref().map(|b| b.get(t).clone()),
                    topology: *topology,
                    recorded,
                    root: fast.resolve_roots_span(t, *roots),
                    heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                    targets: if *targets == u32::MAX {
                        Targets { color: Vec::new(), depth: None }
                    } else {
                        fast.target_sets[*targets as usize].clone()
                    },
                    vertex: fast.resolve_vertex_span(*vertex),
                    index: *index,
                    state: *state,
                    call: *call,
                    indirect: *indirect,
                    count: *count,
                    records: *records,
                }
            }
            FastCmd::Ambient { role, compute, targets } => {
                return ambient_cmd(fast, t, *role, *compute, *targets);
            }
        })
    }
}

/// The `Cmd::Ambient` `ambient::after` would have appended after the recorded dispatch or draw.
fn ambient_cmd(
    fast: &FastState<Metal>,
    t: &MetalTitle,
    role: super::ambient::Role,
    compute: Option<AmbientCompute>,
    targets: u32,
) -> Option<Cmd<Metal>> {
    let pso = compute.map(|c| fast.compute_pipes[c.0 as usize].get(t).clone());
    let request = super::ambient::request(role, pso.as_deref())?;
    if request.stage.is_sky() {
        let sky = fast.target_sets.get(targets as usize)?.color.first()?.clone();
        return Some(Cmd::Ambient { request, root: Vec::new(), sky: Some(sky) });
    }
    let (_, roots) = compute?;
    let root = fast.resolve_roots_span(t, roots);
    Some(Cmd::Ambient { request, root, sky: None })
}

fn record_compute_roots(l: &mut MetalList) -> Span {
    let (scalars, epoch) = l.list.compute_roots();
    l.fast.record_roots(true, scalars, epoch)
}

fn record_draw_roots_and_vertex(l: &mut MetalList, mesh: bool) -> (Span, Span, Option<(u64, u32, bool)>, DrawState) {
    let (scalars, r_gen) = l.list.graphics_roots();
    let roots = l.fast.record_roots(false, scalars, r_gen);
    let (v_map, v_gen) = l.list.vertex_state();
    let vertex = l.fast.record_vertex(mesh, v_map, v_gen);
    let (index, state) = l.list.draw_state(mesh);
    (roots, vertex, index, state)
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
    t: &MetalTitle,
    l: &MetalList,
) -> Vec<(super::list::NativeList<Metal>, Vec<super::title::Wait>)> {
    if l.fast.cmds.is_empty() {
        return l.segments(t);
    }
    // Common case: pure fast-recorded list with no prior segments or locked commands to merge.
    if l.done.is_empty() && l.list.cmds_len() == 0 {
        let mut cmds = Vec::with_capacity(l.fast.cmds.len());
        for record in &l.fast.cmds {
            if let Some(cmd) = record.cmd.to_cmd(&l.fast, t, record.args.clone()) {
                cmds.push(cmd);
            }
        }
        return vec![(l.list.with_cmds_and_notes(cmds), l.waits_slice().to_vec())];
    }
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for record in &l.fast.cmds {
        if let Some(cmd) = record.cmd.to_cmd(&l.fast, t, record.args.clone()) {
            by_seg[record.segment.min(done_len)].push((record.position, cmd));
        }
    }
    let current_ins = by_seg.pop().unwrap_or_default();
    let mut out = Vec::with_capacity(done_len + 1);
    for ((seg_list, waits), ins) in l.done.iter().zip(by_seg) {
        let mut snap = seg_list.snapshot();
        snap.merge_cmds(ins);
        out.push((snap, waits.clone()));
    }
    let mut cur_snap = l.list.snapshot();
    cur_snap.merge_cmds(current_ins);
    out.push((cur_snap, l.waits_slice().to_vec()));
    out
}

/// Scans `lists` and any held segments for texture names without cloning/merging `NativeList` segments.
pub(super) fn scan_names_for_lists(
    t: &MetalTitle,
    lists: &glue::Lists,
) -> baremetal_core::fast_hash::FxHashSet<usize> {
    // Dedup (heap, at, end) across draws before reading records; readable flag kept from first insert.
    // Reuse table/seen capacity across submissions (under TITLE; one submitter at a time).
    thread_local! {
        static TABLES: std::cell::RefCell<Vec<(u64, usize, usize, bool)>> =
            std::cell::RefCell::new(Vec::new());
        static SEEN: std::cell::RefCell<baremetal_core::fast_hash::FxHashSet<(u64, usize, usize)>> =
            std::cell::RefCell::new(baremetal_core::fast_hash::FxHashSet::default());
    }
    TABLES.with(|tables_cell| {
        SEEN.with(|seen_cell| {
            let mut tables = tables_cell.borrow_mut();
            let mut seen = seen_cell.borrow_mut();
            tables.clear();
            seen.clear();
            let push_heap_table = |tables: &mut Vec<(u64, usize, usize, bool)>,
                                   seen: &mut baremetal_core::fast_hash::FxHashSet<(u64, usize, usize)>,
                                   h: &Rc<NativeHeap<Metal>>,
                                   slot: usize,
                                   at: usize,
                                   binding: Option<&Binding>| {
                if h.kind == baremetal_backend::resources::HeapKind::Resource {
                    let span = super::host::NativeHost::table_span(h, slot, at, binding);
                    if !span.is_empty() && seen.insert((h.start, span.start, span.end)) {
                        tables.push((h.start, span.start, span.end, t.host.records_readable_heap(h)));
                    }
                }
            };
            let push_list_cmds = |tables: &mut Vec<(u64, usize, usize, bool)>,
                                  seen: &mut baremetal_core::fast_hash::FxHashSet<(u64, usize, usize)>,
                                  list: &super::list::NativeList<Metal>| {
                for cmd in &list.cmds {
                    let (root, binding) = match cmd {
                        Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                        Cmd::Draw { root, binding, .. } => (root, binding.as_deref()),
                        _ => continue,
                    };
                    for (slot, r) in root.iter().enumerate() {
                        if let Some(Root::Table(h, at)) = r {
                            push_heap_table(tables, seen, h, slot, *at, binding);
                        }
                    }
                }
            };
            lists.each(|l| {
                for (seg_list, _) in &l.done {
                    push_list_cmds(&mut tables, &mut seen, seg_list);
                }
                push_list_cmds(&mut tables, &mut seen, &l.list);
                for record in &l.fast.cmds {
                    let (roots, binding) = match &record.cmd {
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
                            push_heap_table(&mut tables, &mut seen, h, slot, at, binding);
                        }
                    }
                }
            });
            for list in t.held.segments() {
                push_list_cmds(&mut tables, &mut seen, list);
            }
            let owned = std::mem::take(&mut *tables);
            t.host.resources_named_from_tables(owned)
        })
    })
}

/// Scans `lists` and any held segments for heap-reading draws and dispatches without materialising or cloning
/// `NativeList` segments when `names_wanted()` is false (#230, #268).
pub(super) fn keep_heap_draw_sources_for_lists(t: &mut MetalTitle, lists: &glue::Lists) {
    if !super::textures::switch::on(super::textures::switch::BAKE_SOURCES) {
        return;
    }
    let bake_once = super::textures::bake::bake_once_a_frame();
    let mut skip_held = false;
    if bake_once != 0 {
        static LAST: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((u64::MAX, u64::MAX));
        let frame = crate::frame::current();
        let give_ups = t.host.texture_give_ups();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let same_window = if bake_once == 4 && frame > 200 {
            last.1 == give_ups && frame.saturating_sub(last.0) < 4
        } else {
            frame != 0 && last.0 == frame && last.1 == give_ups
        };
        if same_window {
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
            .then(|| HeapDrawScan::new_fast_with_maps(t.host.memory(), true, std::rc::Rc::from([])));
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
    if !skip_held {
        t.scan_held(&mut scan);
    }
    t.finish_heap_draw_scan(scan);
}

pub(super) fn scan_heap_draw_sources(
    t: &MetalTitle,
    lists: &glue::Lists,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
    mut fast_verify: Option<&mut super::textures::bake::HeapDrawScan<Metal>>,
) {
    use super::textures::bake::{RootRef, is_heap_draw};
    lists.each(|l| {
        let mut root_refs: Vec<(usize, RootRef<'_, Metal>)> = Vec::new();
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
        let mut recorded_draws = l.fast.bake_draws.iter().copied().peekable();
        let recorded = super::textures::bake::record_sources();
        for (index, record) in l.fast.cmds.iter().enumerate() {
            let (b, roots, h_slot, indirect, dispatch) = match &record.cmd {
                FastCmd::Draw {
                    pipe,
                    roots,
                    heaps: (Some(h_slot), _),
                    indirect,
                    ..
                } => {
                    if recorded && recorded_draws.next_if_eq(&index).is_none() {
                        continue;
                    }
                    let Some(b_arc) = &l.fast.render_pipes[*pipe as usize].1 else { continue };
                    (&**b_arc.get(t), *roots, h_slot, indirect, false)
                }
                FastCmd::Dispatch { pso, roots, heaps: (Some(h_slot), _), indirect, .. } => {
                    let Some(b) = &l.fast.compute_pipes[*pso as usize].get(t).binding else { continue };
                    (b, *roots, h_slot, indirect, true)
                }
                _ => continue,
            };
            if (!recorded || dispatch) && !is_heap_draw(b) {
                continue;
            }
            let heap = l.fast.heaps[*h_slot as usize].get(t);
            root_refs.clear();
            for (slot, &entry) in l.fast.root_entries[roots.range()].iter().enumerate() {
                match entry {
                    FastRootEntry::None => {}
                    FastRootEntry::View(a) => root_refs.push((slot, RootRef::View(a))),
                    FastRootEntry::Table(th_slot, idx) => {
                        let th = l.fast.heaps[th_slot as usize].get(t);
                        root_refs.push((slot, RootRef::Table(th, idx)));
                    }
                    FastRootEntry::Constants(w) => {
                        root_refs.push((slot, RootRef::Constants(&l.fast.root_words[w.range()])));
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
    });
}

/// Records the current render targets into `l.fast` under `TITLE` (`OMSetRenderTargets`).
pub(super) fn sync_targets(l: &mut MetalList) {
    if !enabled() {
        return;
    }
    let cur = l.list.current_targets();
    if cur.color.is_empty() && cur.depth.is_none() {
        l.fast.current_targets = u32::MAX;
    } else if l.fast.target_sets.last().is_none_or(|prev| !prev.same(cur)) {
        l.fast.target_sets.push(l.list.clone_targets());
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    } else {
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    }
}

/// Materializes pending list-local binds and commands into `l.done` and `l.list` under `TITLE`.
pub(super) fn materialize(t: &MetalTitle, l: &mut MetalList) {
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
    let pending = std::mem::take(&mut l.fast.cmds);
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for FastRecording { segment, position, cmd, args } in pending {
        let Some(cmd) = cmd.to_cmd(&l.fast, t, args) else { continue };
        let target_seg = segment.min(done_len);
        by_seg[target_seg].push((position, cmd));
    }
    l.fast.clear_arenas();
    let current = by_seg.pop().unwrap_or_default();
    for ((seg_list, _), ins) in l.done.iter_mut().zip(by_seg) {
        seg_list.merge_cmds(ins);
    }
    l.list.merge_cmds(current);
}

/// Moves `Rc<NativeHeap>` binds out of `l.list.state` back into `l.fast` and snapshots render
/// targets before `TITLE` is released, keeping `l.list.state` 100% free of heap `Rc`s outside `TITLE`.
pub(super) fn dematerialize_state(t: &MetalTitle, l: &mut MetalList) {
    if !enabled() {
        return;
    }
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
                glue::mark_targets_drawn(&l.target_keys);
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
            // A rectangle strip is drawn once for each of the caller's instances (#528).
            let (v, inst, fv, fi, repeats) = if r.strip {
                (4, vertices / 3, 0, first / 3, rect_strip_repeats(vertices / 3, instances))
            } else {
                (vertices, instances, first, first_instance, 1)
            };
            let call = DrawCall::Arrays {
                vertex_count: v,
                instance_count: inst,
                first_vertex: fv,
                first_instance: fi,
            };
            for _ in 0..repeats {
                if skip_direct_draw(&call) {
                    break;
                }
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
            glue::mark_targets_drawn(&l.target_keys);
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
                    glue::mark_targets_drawn(&l.target_keys);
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
                glue::mark_targets_drawn(&l.target_keys);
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
                    glue::mark_targets_drawn(&l.target_keys);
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

    /// A rectangle-list draw with instances records one strip draw for each, from its first
    /// rectangle (#528); one instance records the one draw it always did.
    #[test]
    fn fast_path_records_a_rectangle_strip_draw_for_each_instance() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let (_, graphics) = install_recording_pipelines();
        let pso = glue::with_title(|t| match t.pipelines.get(&graphics) {
            Some(Pipe::Render(pso, _)) => pso.clone(),
            _ => panic!("the installed render pipeline"),
        })
        .unwrap();
        let strip = Pipe::Render(pso, Some(Rc::new(Binding { rect_strip: true, ..Binding::default() })));
        glue::with_title(|t| publish_rect_pipe(t, graphics, &TargetFormats::default(), false, &strip));
        let list = crate::list::new_for_native_test();
        glue::set_pipeline(list, graphics as This);
        glue::topology(list, 17);
        // Two rectangles from rectangle 1 (vertex 3), three instances; then the one-instance draw.
        assert!(try_draw_instanced(list, 6, 3, 3, 5));
        assert!(try_draw_instanced(list, 3, 1, 0, 0));
        let calls = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let segments = build_segments(t, l);
                segments[0].0.cmds.iter().map(|cmd| match cmd {
                    Cmd::Draw { call: DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance }, .. } => {
                        (*vertex_count, *instance_count, *first_vertex, *first_instance)
                    }
                    _ => panic!("expected an array draw"),
                }).collect::<Vec<_>>()
            })
        })
        .flatten()
        .expect("submission segments");
        glue::pipeline_released(graphics as This);
        crate::list::free_for_native_test(list);
        assert_eq!(calls, [(4, 2, 0, 1), (4, 2, 0, 1), (4, 2, 0, 1), (4, 1, 0, 0)]);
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
                        Cmd::Barrier => "barrier",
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
                    Cmd::Barrier => "barrier",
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
                    .map(|r| match &r.cmd {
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
}
