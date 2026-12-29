//! The native host: what `host.rs` is for D3D12, over any [`GraphicsBackend`].
//!
//! One thread drives it (backends hold Objective-C objects). Queues, fences, pipelines, descriptor
//! heaps and textures are made here; title lists are [`NativeList`]s; [`NativeHost::execute`] turns
//! lists into passes and submits them without waiting. Title memory is wrapped lazily, one buffer
//! per pool (see [`super::memory`]); nothing is copied to or from it.

use super::addr::{self, Mapping, Pages, Pairs};
use super::descriptors::{Decoded, Res, decode, typed_buffer};
#[cfg(target_os = "macos")]
type BakeBuffers = std::sync::Arc<HashMap<usize, Res<()>>>;
use super::list::{
    Binding, Cmd, ComputePso, NativeHeap, NativeList, Root, StageHeapAccess, StageHeapElem, Targets, TitleView,
};
use super::memory::PoolTable;
use super::prep_error::{Cause, PrepError};
use super::prep_slot::{IndirectRecord, PrepSlot};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use baremetal_backend::backend::{
    BarrierBefore, Dispatch, HeapAccess, HeapRange, Heaps, RootArgs, STAGE_FIRST, STAGE_FRAGMENT,
};
use baremetal_backend::resources::*;
use baremetal_core::fast_hash::{HashMap as CacheMap, HashSet as CacheSet};

/// What a table entry names, for `BAREMETAL_TRACE_IC` ([`NativeHost::entry_view`]).
#[derive(Clone, Debug)]
pub enum EntryView {
    /// A buffer view: its first element's title address, its bytes, the bytes of an element and
    /// its typed format (none for raw and structured views).
    Buffer { addr: u64, size: u32, element: u32, format: Option<Format> },
    /// A texture view of this resource.
    Image(usize),
}
use super::twin::{self, Twin};
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{self, Metric, Timer};

/// A twin copy to run before a command: the twin, whether into the depth texture, and the side
/// that was newer before it ([`NativeHost::twin_copies_before`]).
type TwinCopy<B> = (Rc<Twin<B>>, bool, u8);

#[cfg(test)]
thread_local! {
    /// Signature walks to compare or build direct title wraps, for tests.
    pub(crate) static SIGNATURES: Cell<u64> = const { Cell::new(0) };
    /// Views [`NativeHost::follow_title_pages`] tested, for tests.
    pub(crate) static FOLLOW_VISITS: Cell<u64> = const { Cell::new(0) };
    /// Entries [`NativeHost::follow_title_pages`] mirrored again, for tests.
    pub(crate) static FOLLOW_MIRRORED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    /// Pair lookups [`NativeHost::root_view`] made, for tests.
    pub(crate) static ROOT_VIEWS: Cell<u64> = const { Cell::new(0) };
}

/// Buffers over ranges of the title's own addresses, by `(start, end)`: the signature of the
/// mappings they were made over, the pool-table generation last verified against, when they were
/// last used, and the buffer.
type TitleAliases<Buf> = RefCell<CacheMap<(u64, u64), (u64, u64, u64, Rc<Buf>)>>;

/// Count of live or pending tracked no-copy `own_buffer` wraps across hosts: lets `Memory::drop`
/// skip locking `TITLE` when no host-memory buffer has been wrapped for the GPU.
static OWN_WRAPS_LIVE: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "macos")]
pub(crate) fn has_live_own_wraps() -> bool {
    OWN_WRAPS_LIVE.load(Ordering::Acquire) != 0
}

/// RAII balance token for [`OWN_WRAPS_LIVE`].
struct OwnWrapGuard;

impl OwnWrapGuard {
    fn new() -> Self {
        OWN_WRAPS_LIVE.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for OwnWrapGuard {
    fn drop(&mut self) {
        OWN_WRAPS_LIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A tracked no-copy wrap of a host-memory buffer (`own_buffer`).
struct OwnWrap<Buf> {
    buf: Rc<Buf>,
    /// Flips to `true` once the backend and all command buffers, views, and heaps have dropped `buf`.
    released: Arc<AtomicBool>,
    guard: OwnWrapGuard,
}

/// A registered host-memory buffer (`register_own_buffer`): its exclusive end and lazy wrap.
struct OwnBuffer<Buf> {
    stop: u64,
    wrap: Option<OwnWrap<Buf>>,
}

/// A released host-memory buffer wrap whose backing pages must stay mapped until the backend sets
/// `released` and all work submitted before `mark` has finished.
struct PendingOwnWrap {
    #[cfg(target_os = "macos")]
    start: u64,
    #[cfg(target_os = "macos")]
    stop: u64,
    released: Arc<AtomicBool>,
    mark: Option<u64>,
    _guard: OwnWrapGuard,
}

/// A dropping host-memory allocation held until every overlapping no-copy wrap has finished.
#[cfg(target_os = "macos")]
struct HeldMemory {
    memory: crate::resource::RawMemory,
    waits: Vec<(Arc<AtomicBool>, Option<u64>)>,
}

#[cfg(target_os = "macos")]
impl HeldMemory {
    fn is_ready<B: DescriptorBackend>(&self, backend: &B) -> bool {
        self.waits
            .iter()
            .all(|(rel, mark)| rel.load(Ordering::Acquire) && pool_may_go(*mark, |m| backend.work_done(m)))
    }
}

/// Deferred host-memory allocations held as the last field of [`NativeHost`] so every buffer,
/// cache, heap, and `kept_until_done` queue drops before this [`Drop`] runs.
#[cfg(target_os = "macos")]
#[derive(Default)]
struct HeldMemories(Vec<HeldMemory>);

#[cfg(target_os = "macos")]
impl Drop for HeldMemories {
    fn drop(&mut self) {
        for entry in self.0.drain(..) {
            if entry.waits.iter().all(|(rel, _)| rel.load(Ordering::Acquire)) {
                drop(entry.memory);
            } else {
                tracing::warn!(
                    at = format_args!("{:#x}", entry.memory.address()),
                    len = entry.memory.len(),
                    "native host dropped while GPU still holds a no-copy buffer wrap; keeping pages mapped"
                );
                std::mem::forget(entry.memory);
            }
        }
    }
}

/// Buffers in the host's own memory by `(start, key)`: their end and their wrap once made.
type OwnBuffers<Buf> = RefCell<std::collections::BTreeMap<(u64, usize), OwnBuffer<Buf>>>;

type DepthTextures<T> = RefCell<CacheMap<usize, (Rc<T>, TextureDesc)>>;
/// A pool mapping resolved, its buffer, and the mapping's signature if asked for.
pub(super) type PoolWay<Buf> = (Mapping, Rc<Buf>, usize, usize, Option<u64>);
/// Pool mappings resolved last, most recent first, for one pool-table generation: a buffer view
/// that fits one of them needs no search and no buffer lookup.
struct PoolHits<Buf> {
    generation: u64,
    /// Each with the signature of its mapping ([`super::memory::PoolTable::signature`]), which
    /// is that of every view the mapping holds; `None` if not asked for.
    hits: [Option<PoolWay<Buf>>; POOL_WAYS],
}
const POOL_WAYS: usize = 4;
impl<Buf> Default for PoolHits<Buf> {
    fn default() -> Self {
        Self { generation: u64::MAX, hits: Default::default() }
    }
}
type PoolHit<Buf> = RefCell<PoolHits<Buf>>;

/// `BAREMETAL_ARGS_MEMO`: what root views resolved to, kept across unrelated pool-table updates
/// via range-scoped invalidation (#179) and cleared when pair slots change or pools are released.
struct ArgsMemo<B: DescriptorBackend> {
    memory: u64,
    pairs: u64,
    /// Root view address: its pool buffer and GPU address.
    bufs: CacheMap<u64, (Rc<B::Buffer>, u64)>,
    /// Root view address and heap size: the pair and offset the shader is given.
    views: CacheMap<(u64, usize), (u32, u32)>,
}

/// Per-`execute()` stack cache: memory/view-address/VIEW_STRIDES/sampler/locks GPU args (hit ≡ recompute).
pub(super) struct SubArgCache<B: DescriptorBackend> {
    /// `(heap, table_gen, pair_epoch, table_buf, gpu_addr)`; table_gen includes pool_chunks gen.
    mem: Option<(*const NativeHeap<B>, u64, u64, Rc<B::Buffer>, u64)>,
    /// Last `write_pairs`: `(heap, pair_epoch, want)` with `want = keys.len() + 1`.
    pairs_done: Option<(*const NativeHeap<B>, u64, usize)>,
    view_addr: Option<(*const NativeHeap<B>, Rc<B::Buffer>, u64)>,
    view_strides: Option<(*const NativeHeap<B>, Rc<B::Buffer>, u64)>,
    /// Cached companion sampler-words table (`null()` for empty fallback table).
    pub(super) sampler_words: Option<(*const NativeHeap<B>, Rc<B::Buffer>, u64)>,
    /// Cached atomic lock-words table (`(buf, gpu_addr)`).
    locks: Option<(Rc<B::Buffer>, u64)>,
    /// Last `(memory_gen, pair_epoch)` already revalidated in `self.args_memo` during this execute.
    args_memo_validated: Option<(u64, u64)>,
    /// 4-entry MRU for `args_memo.bufs` keys in `prep_commit_parallel`: `(mem_gen, addr, buf)`.
    #[cfg(target_os = "macos")]
    memo_buf_mru: [Option<(u64, u64, Rc<B::Buffer>)>; 4],
    /// Next write slot in [`Self::memo_buf_mru`] (mod 4).
    #[cfg(target_os = "macos")]
    memo_buf_mru_cursor: u8,
    /// 8-entry MRU for single-pool linear VB/IB mapping runs (matches `SpanMru` without RefCell):
    /// `(mem_gen, spans_replaced, va_start, va_end, buf, ptr_base)`.
    run_mru: [Option<(u64, u64, u64, u64, Rc<B::Buffer>, usize)>; 8],
    /// Next write slot in [`Self::run_mru`] (mod 8).
    run_mru_cursor: u8,
    /// Most-recently-hit slot in [`Self::run_mru`] (checked first for consecutive same-pool draws).
    run_mru_last: u8,
    /// 8-entry ring for non-linear / alias / own-buffer VB/IB spans.
    /// Valid while `(memory.generation, spans_replaced)` match: `(g, replaced, addr, size, buf, ptr)`.
    span_mru: [Option<(u64, u64, u64, u32, Rc<B::Buffer>, *const u8)>; 8],
    /// Next write slot in [`Self::span_mru`] (mod 8).
    span_mru_cursor: u8,
}

impl<B: DescriptorBackend> Default for SubArgCache<B> {
    fn default() -> Self {
        Self {
            mem: None,
            pairs_done: None,
            view_addr: None,
            view_strides: None,
            sampler_words: None,
            locks: None,
            args_memo_validated: None,
            #[cfg(target_os = "macos")]
            memo_buf_mru: std::array::from_fn(|_| None),
            #[cfg(target_os = "macos")]
            memo_buf_mru_cursor: 0,
            run_mru: std::array::from_fn(|_| None),
            run_mru_cursor: 0,
            run_mru_last: 0,
            span_mru: std::array::from_fn(|_| None),
            span_mru_cursor: 0,
        }
    }
}
impl<B: DescriptorBackend> ArgsMemo<B> {
    const MAX_ENTRIES: usize = 4096;

    fn clear(&mut self) {
        self.memory = u64::MAX;
        self.pairs = 0;
        self.bufs.clear();
        self.views.clear();
    }

    #[inline(always)]
    fn revalidate(&mut self, memory: &PoolTable, mem_gen: u64, pair_epoch: u64) {
        if self.memory == mem_gen && self.pairs == pair_epoch {
            return;
        }
        self.revalidate_slow(memory, mem_gen, pair_epoch);
    }

    #[cold]
    fn revalidate_slow(&mut self, memory: &PoolTable, mem_gen: u64, pair_epoch: u64) {
        if self.pairs != pair_epoch || self.memory == u64::MAX || mem_gen == u64::MAX {
            self.memory = mem_gen;
            self.pairs = pair_epoch;
            self.bufs.clear();
            self.views.clear();
            return;
        }
        match memory.changed_since(self.memory) {
            Some(ranges) => {
                if !ranges.is_empty() {
                    let touched = |a: u64| {
                        ranges.iter().any(|&(lo, hi)| a >= lo as u64 && a < hi as u64)
                    };
                    self.bufs.retain(|&a, _| !touched(a));
                    self.views.retain(|&(a, _), _| !touched(a));
                }
            }
            None => {
                self.bufs.clear();
                self.views.clear();
            }
        }
        self.memory = mem_gen;
        self.pairs = pair_epoch;
    }
}

/// `BAREMETAL_ENTRY_CACHE`: off; `1` (answer a buffer view again from what was kept); `verify`
/// (resolve as ever, compare with what was kept and count differences).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryMode { Off, On, Verify }

/// A quick buffer view's resolution: what [`NativeHost::resolve_pool_followed`] and the backend's
/// entry words made of its range at one pool-table generation.
struct EntryHit<Buf> {
    addr: u64,
    size: u32,
    key: Option<usize>,
    constant: bool,
    table_words: Option<([u32; 8], u32)>,
    resources_epoch: u64,
    /// Weak: the cache never keeps a pool buffer alive.
    buf: std::rc::Weak<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    words: [u64; 3],
}

/// Resolutions by view ticket (index, generation). All are valid for `generation` only: the
/// signatures, mappings and buffers they came from change with the pool table's generation.
/// `min_va`/`max_va` form a monotonic 64 KiB page-aligned bounding hull covering every live entry
/// (expanded on insert, reset to `(u64::MAX, 0)` only when cleared/empty — never shrunk on partial
/// retain) so `refresh_spans` skips linear `map.retain(...)` walks on disjoint selective remaps.
struct EntryCache<Buf> {
    generation: u64,
    freed_views: u64,
    map: CacheMap<u64, EntryHit<Buf>>,
    min_va: u64,
    max_va: u64,
    #[cfg(test)]
    retain_walks: u64,
}
impl<Buf> Default for EntryCache<Buf> {
    fn default() -> Self {
        Self {
            generation: u64::MAX,
            freed_views: 0,
            map: CacheMap::default(),
            min_va: u64::MAX,
            max_va: 0,
            #[cfg(test)]
            retain_walks: 0,
        }
    }
}
impl<Buf> EntryCache<Buf> {
    #[inline]
    fn page_bounds(addr: u64, size: u32) -> (u64, u64) {
        const PAGE: u64 = 1 << 16;
        let a = addr & !(PAGE - 1);
        let b = addr.saturating_add(u64::from(size)).saturating_add(PAGE - 1) & !(PAGE - 1);
        (a, b)
    }

    #[inline]
    fn reset_hull(&mut self) {
        self.min_va = u64::MAX;
        self.max_va = 0;
    }

    #[inline]
    fn clear(&mut self) {
        self.map.clear();
        self.reset_hull();
    }

    #[inline]
    fn insert(&mut self, ticket: u64, hit: EntryHit<Buf>) {
        if self.map.is_empty() {
            self.reset_hull();
        }
        let (a, b) = Self::page_bounds(hit.addr, hit.size);
        self.min_va = self.min_va.min(a);
        self.max_va = self.max_va.max(b);
        self.map.insert(ticket, hit);
    }

    #[inline]
    fn is_disjoint(&self, c_min: u64, c_max: u64) -> bool {
        self.min_va > self.max_va || c_max <= self.min_va || c_min >= self.max_va
    }

    #[inline]
    fn classify_quick(&self, record: [u8; 12], deps: table_clean::Dependencies, freed_views: u64) -> Option<Quick> {
        if self.generation != deps.memory || self.freed_views != freed_views { return None; }
        let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
        let h = self.map.get(&ticket)?;
        ((h.key.is_none() || h.resources_epoch == deps.resources) && h.buf.strong_count() > 0)
            .then_some(Quick::Buffer { addr: h.addr, size: h.size, key: h.key, constant: h.constant, words: h.table_words })
    }
}
/// Resolutions kept at most; a full cache starts over.
const ENTRY_CACHE_LIMIT: usize = 1 << 18;

/// What a table scan found a record to be before mirroring it, decoded under one lock of the
/// view table for the whole table ([`NativeHost::classify`]).
#[derive(Clone, Copy, Debug)]
enum Quick {
    /// A kind only the general path writes (images, samplers, null and typed buffer views).
    General,
    /// Content-addressed mirror-cache hit (`mirror_cache`), carrying its index into `quick_cached`
    /// so `quick_run_prefix` replays it without a second `mirror_cache.get` lookup.
    Cached(u32),
    /// No view, or one that decodes to nothing now: the entry keeps what it shows.
    Nothing { kind: Nothing, words: Option<([u32; 8], u32)> },
    /// Verify a foreign slot that could reuse an earlier clear, then run the legacy mirror.
    VerifyForeign,
    /// A plain buffer view (constant buffer or raw / structured view that needs no typed view):
    /// its title range, the resource its stamp follows, and its address and stride words.
    Buffer { addr: u64, size: u32, key: Option<usize>, constant: bool, words: Option<([u32; 8], u32)> },
}

/// Why a record decodes to nothing (the kinds of `miss_unknown` before the third pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Nothing {
    /// Twelve zero bytes over an entry that was mirrored: the title cleared the record.
    Empty,
    /// Bytes that are not a view record.
    Foreign,
    /// A record of a view whose resource the title released since.
    DeadView,
    /// A view of a resource object the host has not registered (not realized yet, or gone).
    Unregistered,
    /// A view the host does not decode (a plain sampler description, an unknown dimension).
    Unknown,
}
type ResolvedBuffer<B> = (Rc<B>, *const u8);
/// A [`ResolvedBuffer`] with the signature of the title's mappings under it, if followed.
type FollowedBuffer<B> = (Rc<B>, *const u8, Option<u64>);
struct ResolvedView<B> {
    buf: Rc<B>,
    ptr: *const u8,
    span: Option<SpanRef>,
    own: Option<usize>,
}
#[cfg(target_os = "macos")]
type TwinPlane<T> = (usize, usize, Rc<T>, [usize; 3]);
#[cfg(target_os = "macos")]
type TwinDepth<T> = (usize, Rc<T>, Rc<T>, [usize; 3]);

#[path = "descriptor_batch.rs"]
mod descriptor_batch;
#[path = "mirror_cache.rs"]
mod mirror_cache;
#[path = "arena.rs"]
mod arena;
#[path = "note_written.rs"]
mod note_written;
#[path = "quick_run.rs"]
mod quick_run;
#[path = "span_pruning.rs"]
pub(super) mod span_pruning;
#[path = "table_clean.rs"]
pub(super) mod table_clean;

/// `BAREMETAL_HISTORY_COVER`: never clear a covered copy while a live table names it as UAV or
/// history SRV (default ON). `=0` keeps today's covered-clear behaviour.
pub(super) mod history_cover {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static PREVENTED: AtomicU64 = AtomicU64::new(0);
    static LOGGED: AtomicBool = AtomicBool::new(false);

    #[cfg(test)]
    thread_local! {
        static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    pub fn on() -> bool {
        #[cfg(test)]
        if let Some(v) = FORCED.with(|f| f.get()) {
            return v;
        }
        // Production default ON; tests default OFF so covered_clear_* suites keep today's path.
        if cfg!(test) {
            match std::env::var("BAREMETAL_HISTORY_COVER") {
                Ok(v) => v != "0",
                Err(_) => false,
            }
        } else {
            static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENV.get_or_init(|| baremetal_core::env_flag("BAREMETAL_HISTORY_COVER", true))
        }
    }

    #[cfg(test)]
    pub fn force(on: bool) -> ForceGuard {
        ForceGuard(FORCED.with(|f| f.replace(Some(on))))
    }

    #[cfg(test)]
    pub struct ForceGuard(Option<bool>);

    #[cfg(test)]
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }

    pub fn prevented() -> u64 {
        PREVENTED.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn reset_counts() {
        PREVENTED.store(0, Ordering::Relaxed);
        LOGGED.store(false, Ordering::Relaxed);
    }

    pub fn note_prevented() {
        PREVENTED.fetch_add(1, Ordering::Relaxed);
        if LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        tracing::warn!(
            clears_prevented = PREVENTED.load(Ordering::Relaxed),
            "covered_history"
        );
    }
}

#[path = "view_scan.rs"]
mod view_scan;
pub use mirror_cache::{DescriptorBackend, DirectHeapWriter, GuestFeedback, GuestJob, HeapWriteSink};
#[path = "direct_vsharp.rs"]
mod direct_vsharp;
#[path = "guest_check.rs"]
mod guest_check;
#[path = "guest_descriptors.rs"]
mod guest_descriptors;
pub(super) use guest_descriptors::GuestHeap;
use guest_descriptors::{GuestClaim, Slot as GuestSlot};
use super::command_verify::PrepMode;

/// Candidate slot emitted by `FilterCtx` workers during parallel `classify_changes_tiled_guest_with`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct ParallelHit<E> {
    index: usize,
    head: [u8; 16],
    tail: [u8; 16],
    flags: u8,
    pre_cached: Option<*const Rc<mirror_cache::CachedMirror<E>>>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const PARALLEL_HIT_GUEST: u8 = 1 << 0;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const PARALLEL_HIT_CHUNK_GUEST: u8 = 1 << 1;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const PARALLEL_HIT_CHECK_OK: u8 = 1 << 2;

/// Accumulates title/list barrier markers between kept commands in `NativeHost::execute`.
///
/// Tracks `NonComputeBarrier` (enhanced barriers whose ordering entries never connect compute to
/// compute) separately from compute-ordering `kind`, so mid-compute dispatches inside one
/// `Group::Compute` never pick up spurious `BarrierBefore::Title` while downstream render, clear,
/// blit, and cross-pass compute boundaries still receive `barrier_before = true`.
struct PendingBarrierState {
    kind: BarrierBefore,
    non_compute: bool,
    targets: [(u64, u64); 16],
    target_count: usize,
    targets_exact: bool,
}

impl PendingBarrierState {
    fn new() -> Self {
        Self {
            kind: BarrierBefore::None,
            non_compute: false,
            targets: [(0, 0); 16],
            target_count: 0,
            targets_exact: true,
        }
    }

    fn note_kind(&mut self, kind: BarrierBefore) {
        self.kind = self.kind.max(kind);
        if kind.is_set() {
            self.targets_exact = false;
            self.target_count = 0;
        }
    }

    fn note_targeted_buffers(&mut self, intervals: &[(u64, u64)]) {
        if intervals.is_empty() {
            self.note_kind(BarrierBefore::TitleBuffers);
            return;
        }
        if self.kind > BarrierBefore::TitleBuffers {
            return;
        }
        if self.kind == BarrierBefore::TitleBuffers && !self.targets_exact {
            return;
        }
        if self.target_count + intervals.len() <= self.targets.len() {
            for &iv in intervals {
                self.targets[self.target_count] = iv;
                self.target_count += 1;
            }
            self.kind = BarrierBefore::TitleBuffers;
            self.targets_exact = true;
        } else {
            self.note_kind(BarrierBefore::TitleBuffers);
        }
    }

    fn note_non_compute(&mut self) {
        self.non_compute = true;
    }

    /// Consumes pending barriers for the next kept command.
    ///
    /// When `mid_compute` is `true` (a `Cmd::Dispatch` continuing the same `Group::Compute` as the
    /// preceding kept command), `non_compute` is NOT applied and stays pending for the next
    /// non-compute pass (`Render`/`Clear`/`Blit`).
    fn take_for_cmd(&mut self, mid_compute: bool) -> (BarrierBefore, Option<([(u64, u64); 16], usize)>) {
        let mut kind = std::mem::take(&mut self.kind);
        if !mid_compute && std::mem::take(&mut self.non_compute) {
            kind = kind.max(BarrierBefore::Title);
        }
        let targets = (kind == BarrierBefore::TitleBuffers
            && self.targets_exact
            && self.target_count > 0)
            .then_some((self.targets, self.target_count));
        self.target_count = 0;
        self.targets_exact = true;
        (kind, targets)
    }
}

pub struct NativeHost<B: DescriptorBackend> {
    #[cfg(target_os = "macos")]
    texture_gpu_writes: RefCell<super::textures::write_watch::GpuWrites>,
    pub backend: B,
    cache_mirrors: bool,
    keep_placed_srv: bool,
    span_prune: bool,
    fast_buffers: bool,
    /// Heap buffer views one pool run holds are followed when the title's pages under them
    /// change ([`Self::follow_title_pages`]), unless `BAREMETAL_FOLLOW_POOL_VIEWS=0`.
    follow_pool_views: bool,
    /// [`Self::follow_title_pages`] walks only the views over the ranges the pool table changed,
    /// unless `BAREMETAL_FOLLOW_CHANGED=0` (every view).
    follow_changed: bool,
    dense_entries: bool,
    /// Read descriptor records with plain loads where the heap's memory is known readable
    /// (`BAREMETAL_RECORD_LOADS=0`, or `BAREMETAL_DENSE_ENTRIES=0`: always through the kernel).
    record_loads: bool,
    /// Counts submission preparations: what a title-placed heap's readability is asked once for.
    prep_scope: Cell<u64>,
    /// Scratch of [`Self::remirror_tables`]: each record of the table being scanned and its kind.
    quick: RefCell<Vec<(usize, [u8; 12], Quick)>>,
    /// Side table of `Rc<CachedMirror>` captured during `classify_changes` for `Quick::Cached(u32)`.
    quick_cached: RefCell<Vec<Rc<mirror_cache::CachedMirror<B::Descriptor>>>>,
    /// Reusable `quick_run::Views` scratch across `remirror_tables` calls.
    quick_views: RefCell<quick_run::Views>,
    /// Reused scratch for [`Self::batch_tables_guest`] (take/replace across submissions).
    batch_guest_scratch: RefCell<descriptor_batch::BatchGuestScratch>,
    /// Recycled [`descriptor_batch::Check`] across submissions (retains HashMap capacity).
    batch_check_scratch: RefCell<descriptor_batch::Check>,
    /// Main-thread heap GPU lookup table for parallel prep (cleared each fill).
    #[cfg(target_os = "macos")]
    parallel_prep_heap_gpus: RefCell<Vec<(*const (), u64, u64, u64, u64)>>,
    /// Main-thread `pairs_warmed` scratch for [`Self::parallel_prep_heap_gpus`].
    #[cfg(target_os = "macos")]
    parallel_prep_pairs_warmed: RefCell<Vec<*const ()>>,
    /// Per-worker root/ps argument byte scratch reused across parallel prep fills.
    #[cfg(target_os = "macos")]
    parallel_prep_arg_scratch: RefCell<[[Vec<u8>; 2]; arena::PARALLEL_PREP_WORKERS]>,
    /// `BAREMETAL_ENTRY_CACHE`: what [`Self::mirror_quick`] keeps of a buffer view's resolution.
    entry_cache: RefCell<EntryCache<B::Buffer>>,
    entry_mode: Cell<EntryMode>,
    /// Buffer views answered from `entry_cache`, and verified answers that differed.
    entry_hits: Cell<u64>,
    entry_missed: Cell<u64>,
    /// Entries [`Self::mirror_quick`] wrote or settled, for tests.
    #[cfg(test)]
    quick_mirrored: Cell<u64>,
    #[cfg(test)]
    count_quick_calls: Cell<u64>,
    #[cfg(test)]
    batch_scanned_slots: Cell<u64>,
    #[cfg(test)]
    page_watch_skipped_slots: Cell<u64>,
    quick_buffer_cleanup: mirror_cache::PrepMode,
    quick_run: quick_run::Switch,
    remirror_fast: quick_run::Switch,
    pool_map_signature: mirror_cache::PrepMode,
    descriptor_batch: descriptor_batch::Mode,
    guest_mode: PrepMode,
    guest_stale: RefCell<Vec<usize>>,
    guest_clear: RefCell<Vec<usize>>,
    #[cfg(target_os = "macos")]
    direct_typed_cache: RefCell<guest_descriptors::DirectTypedCache<B::Descriptor>>,
    /// Content-addressed typed-buffer descriptor cache for `materialize_typed_drained` keyed by
    /// `(addr, size, format, writable)` so fresh dynamic `VIEWS` tickets replay via `HeapWriteBatch`.
    typed_content_cache: RefCell<TypedContentCache<B::Descriptor>>,
    direct_pool_mru: RefCell<direct_vsharp::DirectPoolMru>,
    table_clean: bool,
    /// `BAREMETAL_TABLE_CLEAN_RANGES`: a table overlapping clean entries reads only the rest.
    table_ranges: bool,
    /// `BAREMETAL_HEAP_WRITE_WATCH` (default ON; `0` disables): per-16 KiB-page write-watch.
    pub(super) heap_write_watch: bool,
    clean_tables: table_clean::CleanTables,
    note_written_memo: super::command_verify::PrepMode,
    note_written_fast: super::command_verify::PrepMode,
    note_written_epoch: Cell<u64>,
    note_written_scratch: RefCell<Vec<usize>>,
    /// `BAREMETAL_MARKS=1|verify`: Marks active, full scan still runs; verify compares them.
    marks_shadow: bool,
    /// `BAREMETAL_MARKS=active`: skip the full scan only after N agreeing verifies (fail closed).
    marks_active: bool,
    marks: RefCell<Option<Box<note_written::ViewHeapMarks>>>,
    marks_skip: RefCell<note_written::MarksSkipState>,
    memory_table_fast: super::command_verify::PrepMode,
    pub(super) memory_table_scratch: RefCell<Vec<u32>>,
    typed_indices_scratch: RefCell<Vec<usize>>,
    #[allow(clippy::type_complexity)]
    typed_decoded_scratch: RefCell<Vec<(usize, [u8; 12], Option<(u64, u32, Format, bool)>)>>,
    submit_arena: RefCell<arena::SubmitArena<B>>,
    title_barrier_targets: RefCell<baremetal_backend::backend::TitleBarrierTargets>,
    /// Reused worker outputs for parallel `classify_changes_tiled_guest_with` (no per-submit Vec allocs).
    #[cfg(target_os = "macos")]
    parallel_classify_out:
        RefCell<Option<[Vec<ParallelHit<B::Descriptor>>; arena::PARALLEL_PREP_WORKERS]>>,
    /// Reused span partitions for parallel remirror classify.
    #[cfg(target_os = "macos")]
    parallel_classify_parts:
        RefCell<Option<[Vec<std::ops::Range<usize>>; arena::PARALLEL_PREP_WORKERS]>>,
    /// Reused contiguous range runs coalesced from large `ordered_slice` spans in `remirror_tables`.
    #[cfg(target_os = "macos")]
    ordered_ranges_scratch: RefCell<Vec<std::ops::Range<usize>>>,
    twin_fast: super::command_verify::PrepMode,
    last_pool: PoolHit<B::Buffer>,
    span_mru: RefCell<super::span_mru::SpanMru<B::Buffer>>,
    /// Root::View MRU: `(gen, spans_replaced, base, run_len, buf, base_ptr)` — range hit, no PoolTable lock.
    root_view_mru: RefCell<[Option<(u64, u64, u64, u64, Rc<B::Buffer>, *const u8)>; 4]>,
    root_view_mru_cursor: Cell<u8>,
    release_generation: Cell<u64>,
    /// `BAREMETAL_ARGS_MEMO`: root views' buffers and pairs, kept while the pool table and the pair slots are as they were.
    args_memo: RefCell<ArgsMemo<B>>,
    args_memo_on: bool,
    mirror_cache_limit: usize,
    // Diagnostic history holds keys/reasons only, never allocations. Absent with tracing off.
    mirror_misses: RefCell<HashMap<[u8; 12], mirror_cache::Miss>>,
    /// Negative cache of foreign/empty records so repeat non-view misses skip Quick staging.
    foreign_miss: RefCell<ForeignMissCache>,
    #[cfg(target_os = "macos")]
    cache_working: RefCell<(u64, baremetal_core::fast_hash::HashSet<[u8; 12]>)>,
    mirror_cache: RefCell<mirror_cache::MirrorCacheMap<B::Descriptor>>,
    mirror_cache_index: RefCell<mirror_cache::MirrorCacheIndex>,
    #[cfg(target_os = "macos")]
    trace_mirrors: bool,
    pub(super) memory: Arc<PoolTable>,
    /// A buffer over each pool, made the first time the GPU needs it.
    buffers: RefCell<CacheMap<usize, Rc<B::Buffer>>>,
    pub(super) pool_chunks: super::pool_chunks::PoolChunks<B::Buffer>,
    /// Buffers over the title's own addresses, by page-aligned range ([`Self::title_alias`]).
    aliases: TitleAliases<B::Buffer>,
    /// New small and large wraps since the alias cache was last trimmed.
    new_aliases: Cell<[usize; 2]>,
    /// The pool table's mappings as [`Self::mapping_list`] last read them, and their generation.
    maps: RefCell<Option<(u64, Rc<[Mapping]>)>>,
    /// Pools released whose buffers went, not yet taken by [`Self::released_pools`].
    released: RefCell<Vec<usize>>,
    /// Released pools whose buffers and memory are kept until the work submitted before the host
    /// heard of the release has finished ([`Self::let_go_of_pools`]).
    held_pools: RefCell<std::collections::VecDeque<HeldPools<B::Buffer>>>,
    /// The pool-table generation [`Self::follow_title_pages`] last looked at.
    followed: Cell<u64>,
    /// Cached once at construction: any draw/dispatch prep trace switch is on.
    any_trace_on: bool,
    /// `(memory.generation, spans_made)` when [`Self::refresh_spans`] last ran.
    last_refresh_spans: Cell<(u64, u64)>,
    /// [`Self::own_made`] when [`Self::refresh_spans`] last ran (null-view retries).
    last_refresh_own: Cell<u64>,
    /// [`Self::spans_made`] when [`Self::prune_idle_spans`] last ran while pruning was enabled.
    last_prune_spans_made: Cell<u64>,
    resources: RefCell<CacheMap<usize, Res<Rc<B::Texture>>>>,
    /// Buffers in the host's own memory (committed, or placed in a heap), which no pool holds
    /// ([`Self::own_buffer`]).
    own: OwnBuffers<B::Buffer>,
    /// Released `own_buffer` wraps still waiting for the backend and in-flight GPU work to let go.
    pending_own: RefCell<Vec<PendingOwnWrap>>,
    /// Buffers registered in the host's own memory so far ([`Self::register_own_buffer`]), and
    /// that count when [`Self::refresh_spans`] last tried the null-view entries again.
    own_made: Cell<u64>,
    own_seen: Cell<u64>,
    /// Counts changes to [`Self::resources`], so unrealized table entries retry once registered.
    resources_epoch: std::cell::Cell<u64>,
    /// Monotonic counter bumped only when an image slot's mirror stamp is written, cleared, or
    /// invalidated (never on buffer-only mirrors), so `ensure_sources_fast_on` keeps O(1) hits.
    image_mirrored_ver: Cell<u64>,
    #[cfg(target_os = "macos")]
    bake_buffers: RefCell<Option<(u64, BakeBuffers)>>,
    /// Each live resource key's last change, from `resources_epoch`. Absent keys have version 0;
    /// a re-registration always gets a fresh nonzero version, even at the same title address.
    resource_versions: RefCell<CacheMap<usize, u64>>,
    /// Textures made without their top levels (`BAREMETAL_TEXTURE_DROP_TOP_MIP`): key to
    /// (levels dropped, levels the host texture has).
    dropped: RefCell<CacheMap<usize, (usize, usize)>>,
    heaps: RefCell<Vec<Rc<NativeHeap<B>>>>,
    pub(super) contract: RefCell<Contract<B>>,
    /// Buffers over title ranges that no single run of one pool shows ([`Self::span`]), by their
    /// 64 KiB aligned start and length.
    spans: RefCell<HashMap<(usize, usize), Span<B>>>,
    /// Span buffers whose range the title has mapped differently since, with the submission
    /// count they were replaced at and the backend's work mark then. The heap entries that showed
    /// one are written again at the next submission ([`Self::refresh_spans`]); the buffer is kept
    /// until the work submitted before it was replaced has finished (where the backend cannot tell,
    /// for [`SPAN_GRACE`] submissions more).
    retired_spans: RefCell<std::collections::VecDeque<RetiredSpan<B::Buffer>>>,
    /// The pool-table generation [`Self::refresh_spans`] last ran for.
    span_generation: std::cell::Cell<u64>,
    /// Floor for mem-dep stamps (`CachedMirror.memory` / `Span.generation` / `MirrorStamp.memory`):
    /// `validated >= floor && validated <= live gen` ⇒ still current. Raised on real remap / purge only.
    mem_dep_floor: std::cell::Cell<u64>,
    /// Span buffers made so far (each gets the next number as its version).
    spans_made: std::cell::Cell<u64>,
    /// Times an existing `(start, size)` span was replaced (layout remap). Fresh creations do not
    /// bump this: parallel_prep resolved buffers stay valid for brand-new keys.
    spans_replaced: std::cell::Cell<u64>,
    /// [`Self::spans_replaced`] when [`Self::refresh_spans`] last looked through the entries that show
    /// a span.
    spans_looked: std::cell::Cell<u64>,
    /// Reused by [`Self::refresh_spans`] for stale span keys (avoids per-submit `Vec` alloc).
    stale_spans_scratch: RefCell<Vec<(usize, usize)>>,
    /// Reused by [`Self::refresh_spans`] for the heap list clone.
    refresh_heaps_scratch: RefCell<Vec<Rc<NativeHeap<B>>>>,
    /// Reused by [`Self::select_changed_offlock_into`] across table scans (avoids per-table allocs).
    #[cfg(target_os = "macos")]
    offlock_select_scratch: RefCell<OfflockSelectScratch>,
    /// Calls of [`Self::execute`] so far.
    pub(super) submissions: std::cell::Cell<u64>,
    /// Draws and dispatches dropped because they read a root parameter the title never set.
    unset_roots: std::cell::Cell<u64>,
    /// Draws and clears dropped because none of their targets has a host texture.
    no_targets: std::cell::Cell<u64>,
    /// Commands dropped because they name title memory outside every mapped pool.
    unmapped: std::cell::Cell<u64>,
    /// With `BAREMETAL_TRACE_TARGETS`: those commands by kind and error text (at most 512 kinds).
    unmapped_kinds: RefCell<HashMap<String, u64>>,
    /// Heap entries cleared because the texture they showed was released.
    cleared: std::cell::Cell<u64>,
    /// Commands dropped because the host could not prepare them for another reason.
    failed: std::cell::Cell<u64>,
    /// Passes handed to the backend.
    passes: std::cell::Cell<u64>,
    /// The value writes of submissions that never committed and waited for a fence value not yet
    /// reached, oldest first ([`Self::pay_held_fills`]).
    held_fills: RefCell<std::collections::VecDeque<HeldFills<B>>>,
    /// Buffer heap entries promoted lazily to `texture_buffer` views so far.
    typed_views: std::cell::Cell<u64>,
    /// With texture copy-back on: the keys dispatches had bound for unordered access, not yet
    /// taken by [`Self::take_written`].
    written: RefCell<Option<CacheSet<usize>>>,
    /// The same keys always, for the title side to stop filling them from title memory
    /// ([`Self::take_gpu_written`]).
    gpu_written: RefCell<CacheSet<usize>>,
    /// Sticky GPU-written keys for remirror-history bypass: survives [`Self::take_gpu_written`].
    /// Cleared on release ([`Self::forget_marks`]). Title clears `Tracked.gpu_written` only on
    /// Unmap after a barrier-owned Map (`Title::cpu_wrote_texture`, `unmapped == true`).
    gpu_written_sticky: RefCell<CacheSet<usize>>,
    /// Textures given up under the texture budget (`Title::keep_to_budget`) and not made again.
    evicted: RefCell<CacheSet<usize>>,
    /// Mirrored `Title::budget.limit` for [`Self::any_evicted`] (#1008).
    budget_limit: Cell<u64>,
    /// Set on re-placing an evicted key; cleared in `realize_names` (#1008).
    evicted_placed_again: Cell<bool>,
    #[cfg(target_os = "macos")]
    texture_give_ups: std::cell::Cell<u64>,
    /// Covered placed copies stay null until the title places them again. Unlike budget
    /// evictions, merely reading or copying an old descriptor cannot revive them.
    covered: RefCell<CacheSet<usize>>,
    /// Evicted textures an entry's record named since the last [`Self::take_wanted`].
    wanted: RefCell<Vec<usize>>,
    /// Shown heap textures a sample-ready check queued for the pre-commit upload round.
    sample_uploads: RefCell<Vec<usize>>,
    /// Textures a heap entry showed through an unordered access view: what a shader may write,
    /// so the host texture may hold what title memory does not and is never given up.
    unordered: RefCell<CacheSet<usize>>,
    /// The depth textures among the title's, by key, as their descriptions say
    /// ([`Self::register_depth`]).
    depths: DepthTextures<B::Texture>,
    /// Their writable twins ([`super::twin`]), each made at the first unordered access view of
    /// its texture; `None` where the host could make none.
    twins: RefCell<CacheMap<usize, Option<Rc<Twin<B>>>>>,
    twins_version: Cell<u64>,
    /// Depth keys whose colour SRVs were mirrored before their writable twin existed and must be
    /// re-mirrored once the current mirror or clear lookup releases `resources` (#230).
    twin_remirror: RefCell<Vec<usize>>,
    /// Copies between a depth texture and its twin so far, either way.
    twin_copies: std::cell::Cell<u64>,
    /// The colour textures that can be render pass attachments ([`Self::register_attachable`]):
    /// what an unordered access clear can clear.
    clearable: RefCell<CacheSet<usize>>,
    /// Host-memory allocations whose `Memory::drop` arrived while overlapping `own_buffer` wraps
    /// were still live in Metal. Declared last so all host-held buffers, caches, and heaps drop
    /// before [`HeldMemories::drop`] frees any backing memory.
    #[cfg(target_os = "macos")]
    held_memory: RefCell<HeldMemories>,
}

/// Warns that a dropped command was a fill: a bottom-of-pipe value write, which another queue's
/// list (or this queue's next segment) may wait for with no other way to go on.
fn lost_fill<B: GraphicsBackend>(c: &Cmd<B>, why: &dyn std::fmt::Display) {
    // Once per page: a title writes the same unmapped words every frame.
    static PAGES: std::sync::Mutex<std::collections::BTreeSet<u64>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    if let Cmd::Fill { dst, len, value } = c {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        if pages.len() < 50 && pages.insert(dst >> 12) {
            tracing::warn!("native host drops a value write: byte {value:#x} x{len} at {dst:#x}: {why}");
        }
    }
}

/// The host's side of the pool-offset contract ([`super::addr`]).
/// A buffer over a title range whose 64 KiB pages come from several pools, or from places of one
/// pool that are not next to each other: an alias of those pages side by side
/// (`ComputeBackend::wrap_title_span`).
struct Span<B: GraphicsBackend> {
    buf: Rc<B::Buffer>,
    /// Where the alias is mapped: title address `start + n` is `base + n`.
    base: *mut u8,
    /// What the range showed when the alias was made (`PoolTable::covering`).
    layout: Vec<(usize, usize, usize, usize)>,
    /// The pool-table generation the layout was last checked in.
    generation: u64,
    /// Which buffer this is of those made for the range: a heap entry written for another one
    /// shows a buffer since replaced.
    version: u64,
    used: u64,
}

/// How many submissions a replaced span buffer outlives the rewrite of the heap entries that
/// showed it, on a backend that cannot tell when submitted work has finished
/// (`ComputeBackend::work_mark` is `None`). Where it can (Metal), the buffer is kept until the
/// work submitted before it was replaced has finished, however many submissions that takes: a
/// count let a buffer go (and its alias be unmapped) while command buffers that read it were
/// still queued behind held work, and the GPU then faulted on the unmapped pages (docs/hang-notes.md).
const SPAN_GRACE: u64 = 64;

/// Released pools ([`NativeHost::held_pools`]): the pool-table generation of the release, the
/// backend's work mark (updated after dirty heaps are flushed once `follow_title_pages` has
/// rewritten or cleared stale heap entries), whether dirty heaps were flushed for this batch,
/// the buffers (pool buffers and invalidated title aliases) kept alive, and the released pool ids.
struct HeldPools<Buf> {
    release_gen: u64,
    mark: Option<u64>,
    flushed: bool,
    buffers: Vec<Rc<Buf>>,
    ids: Vec<usize>,
}

/// Whether released pools held with work mark `mark` may go: once the work before the mark has
/// finished (`done`); at once on a backend that cannot tell (`None`), as before.
fn pool_may_go(mark: Option<u64>, done: impl FnOnce(u64) -> bool) -> bool {
    mark.is_none_or(done)
}

/// A replaced span buffer ([`NativeHost::retired_spans`]): the submission count when it was
/// replaced, the backend's work mark then, and the buffer.
type RetiredSpan<Buf> = (u64, Option<u64>, Rc<Buf>);

/// Whether a replaced span buffer retired at submission `at` with work mark `mark` may go at
/// submission `now`: once the work before `mark` has finished (`done`), or without a mark after
/// [`SPAN_GRACE`] submissions.
pub(super) fn span_may_go(at: u64, mark: Option<u64>, now: u64, done: impl FnOnce(u64) -> bool) -> bool {
    match mark {
        Some(mark) => done(mark),
        None => at + SPAN_GRACE <= now,
    }
}

/// The most heap entries with a view of unmapped memory that are tried again when the pool table
/// changes ([`NativeHost::refresh_spans`]).
const UNMAPPED_ENTRIES: usize = 4096;

#[cfg(test)]
thread_local! {
    /// Heap entries [`NativeHost::refresh_spans`] mirrored again on this thread (tests: what a
    /// look costs).
    pub(crate) static SPAN_REFRESH_TRIED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Looks of [`NativeHost::refresh_spans`] through the entries that show a span.
    pub(crate) static SPANNED_LOOKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A span's key (64 KiB aligned start and length) and the version of its buffer.
pub(super) type SpanRef = ((usize, usize), u64);

/// The longest title range one span buffer covers.
const SPAN_LIMIT: usize = 1 << 30;
const IDLE_SPANS: usize = 64;

/// Map / heap-pair / write epochs that stamp a closed-list binding footprint captured off `TITLE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BindingCaptureEpochs {
    pub map: u64,
    pub heap: u64,
    pub write: u64,
}

pub(super) struct Contract<B: GraphicsBackend> {
    pub(super) pairs: Pairs,
    /// The memory the null view (pair 0) has, with size 0.
    null: Option<Rc<Pages<B>>>,
    /// The lock words of 64-bit image atomics under locks ([`NativeHost::lock_words`]).
    locks: Option<Rc<Pages<B>>>,
    /// Shared zeroed 32 KiB fallback sampler-words table when a shader reads `t3, space 2`
    /// without a bound sampler heap.
    pub(super) sampler_words: Option<Rc<Pages<B>>>,
    /// A resource heap of the host's own, for shaders that need the pairs and the title bound none.
    heap: Option<Rc<NativeHeap<B>>>,
}

impl<B: GraphicsBackend> Default for Contract<B> {
    fn default() -> Self {
        Contract {
            pairs: Pairs::default(),
            null: None,
            locks: None,
            sampler_words: None,
            heap: None,
        }
    }
}

/// The fills of a submission that never committed, held on the CPU until every fence it waited
/// for reaches its value (#484).
struct HeldFills<B: GraphicsBackend> {
    waits: Vec<(Rc<B::Fence>, u64)>,
    /// Title address, length and byte value of each fill, in queue order. The address is
    /// resolved again when the fill is paid: the title may have unmapped it meanwhile.
    fills: Vec<(u64, usize, u8)>,
}

/// What one command resolved to: title addresses are made into buffers here, kept alive until the
/// submission has been handed over.
pub(super) struct Prep<B: GraphicsBackend> {
    pub(super) root: RootArgs,
    /// The pixel stage's own arguments.
    ps_root: Option<RootArgs>,
    /// Contiguous `[start, end)` range inside `PrepArena::prep_bufs`.
    bufs: (usize, usize),
    /// Contiguous `[start, end)` range inside `PrepArena::prep_vertex`.
    vertex: (usize, usize),
    index: Option<(Rc<B::Buffer>, *const u8)>,
    /// Contiguous `[start, end)` range inside `PrepArena::prep_blit`.
    blit: (usize, usize),
    /// The `ExecuteIndirect` argument record.
    indirect: Option<(Rc<B::Buffer>, *const u8)>,
    /// Its count buffer word and the record's index.
    count: Option<(Rc<B::Buffer>, *const u8, u32)>,
    /// The resource heap the work needs in place of the one the title bound (none bound).
    heap: Option<Rc<NativeHeap<B>>>,
    /// Unbounded stage bits (`STAGE_FIRST`, `STAGE_FRAGMENT`), whether any unbounded stage may
    /// write to the resource heap, and `[start, end)` into `execute`'s shared `HeapRange` buffer.
    heap_all_stages: u8,
    heap_all_writes: bool,
    heap_ranges: (usize, usize),
    heap_ranges_complete: bool,
    /// Whether `bufs` contains any writable or untracked root buffer (excluding read-only host
    /// tables and root CBVs recorded in `root_cbv_reads`).
    untracked_resources: bool,
    /// Whether `bufs` contains any writable untracked root buffer (root `View::Uav`, lock words,
    /// or unknown root views without a binding — excluding read-only root `View::Srv`).
    untracked_writes: bool,
    /// Contiguous `[start, end)` range inside `PrepArena::root_cbv_reads`.
    root_cbv_reads: (usize, usize),
}

pub(super) struct TableSlot<B: GraphicsBackend> {
    pub(super) pages: Rc<Pages<B>>,
    pub(super) submitted_at: u64,
    pub(super) work_mark: Option<u64>,
    /// Dirty dword runs accumulated since this slot was last synced, or `None` when a full write
    /// is required (fresh allocation or `full_rebuild`).
    pub(super) pending_runs: Option<Vec<std::ops::Range<usize>>>,
}

/// Per-heap incremental 32 KiB L2 page-table cache paired with a persistent reusable GPU buffer
/// ring (triple-buffered, up to 4 slots) so streaming remaps patch only dirty 32 KiB L2 blocks.
pub(super) struct HeapPageTable<B: GraphicsBackend> {
    cache: addr::PageTableCache,
    pub(super) ring: Vec<TableSlot<B>>,
    pub(super) current: Option<usize>,
}

impl<B: GraphicsBackend> Default for HeapPageTable<B> {
    fn default() -> Self {
        Self {
            cache: addr::PageTableCache::new(),
            ring: Vec::new(),
            current: None,
        }
    }
}

impl<B: GraphicsBackend> HeapPageTable<B> {
    fn coalesce_runs(runs: &mut Vec<std::ops::Range<usize>>) {
        if runs.len() <= 1 {
            return;
        }
        runs.sort_unstable_by_key(|r| (r.start, r.end));
        let mut write = 0usize;
        for read in 0..runs.len() {
            let r = runs[read].clone();
            if write > 0 && r.start <= runs[write - 1].end {
                runs[write - 1].end = runs[write - 1].end.max(r.end);
            } else {
                runs[write] = r;
                write += 1;
            }
        }
        runs.truncate(write);
    }
}

fn push_stage_heap_ranges<B: GraphicsBackend>(
    stage: &StageHeapAccess,
    fragment: bool,
    root: &[Option<Root<B>>],
    fallback_heap: Option<&Rc<NativeHeap<B>>>,
    p: &mut Prep<B>,
    ranges_from: usize,
    ranges: &mut Vec<HeapRange>,
) {
    let bound_heap_info = p
        .heap
        .as_ref()
        .or(fallback_heap)
        .map(|bh| (bh.count, bh.pairs.get().1));
    push_stage_heap_ranges_with(stage, fragment, root, bound_heap_info, p, ranges_from, ranges);
}

/// Like [`push_stage_heap_ranges`], but takes heap `(count, pairs)` as POD so parallel prep workers
/// never touch `Rc<NativeHeap<_>>`.
fn push_stage_heap_ranges_with<B: GraphicsBackend>(
    stage: &StageHeapAccess,
    fragment: bool,
    root: &[Option<Root<B>>],
    bound_heap_info: Option<(usize, usize)>,
    p: &mut Prep<B>,
    ranges_from: usize,
    ranges: &mut Vec<HeapRange>,
) {
    let drop_bounded_reads =
        stage.unbounded && stage.unbounded_textures && stage.unbounded_buffers;
    if stage.unbounded {
        p.heap_all_stages |= if fragment { STAGE_FRAGMENT } else { STAGE_FIRST };
        p.heap_all_writes |= stage.unbounded_writes;
        if stage.unbounded_writes && stage.unbounded_textures && stage.unbounded_buffers {
            return;
        }
    }
    let max_idx = baremetal_shader::emit::HEAP_VIEWS as usize - 1;
    let mut push = |start: usize, end: usize, writes: bool, pool_pairs: bool| {
        if start >= end || (drop_bounded_reads && !writes) {
            return;
        }
        if ranges.len() > ranges_from
            && let Some(last) = ranges.last_mut()
            && last.end == start
            && last.writes == writes
            && last.fragment == fragment
            && last.pool_pairs == pool_pairs
        {
            last.end = end;
        } else {
            ranges.push(HeapRange {
                start,
                end,
                writes,
                fragment,
                pool_pairs,
            });
        }
    };
    let mut pairs_fallback: Option<bool> = None;
    for &elem in &stage.bounded {
        match elem {
            StageHeapElem::Table { slot, offset, writes } => {
                if let Some(Some(Root::Table(h, at))) = root.get(usize::from(slot))
                    && h.kind == HeapKind::Resource
                {
                    let idx = *at + offset as usize;
                    p.heap_ranges_complete &= idx <= max_idx;
                    let idx = idx.min(max_idx);
                    push(idx, idx + 1, writes, false);
                } else {
                    p.heap_ranges_complete = false;
                }
            }
            StageHeapElem::Pairs { writes } => {
                if let Some((_, pairs)) = bound_heap_info {
                    p.heap_ranges_complete &= pairs > 0;
                } else {
                    p.heap_ranges_complete = false;
                }
                pairs_fallback = Some(pairs_fallback.unwrap_or(false) || writes);
            }
            StageHeapElem::RootPair { dword, writes } => {
                // Resolve exact single pool-pair slot filled into user-data `dword` instead of
                // emitting the conservative whole-pool `pool_pairs: true` span.
                let stage_root = if fragment { p.ps_root.as_ref() } else { Some(&p.root) };
                let resolved = stage_root
                    .and_then(|r| r.0.get(dword as usize * 4..dword as usize * 4 + 4))
                    .and_then(|b| b.try_into().ok())
                    .map(|b| u32::from_le_bytes(b) as usize);
                let mut pushed = false;
                if let (Some(idx), Some((count, pairs))) = (resolved, bound_heap_info) {
                    if pairs > 0 && idx >= count && idx < count + 2 * pairs {
                        push(idx, idx + 1, writes, false);
                        pushed = true;
                    }
                }
                if !pushed {
                    p.heap_ranges_complete = false;
                    pairs_fallback = Some(pairs_fallback.unwrap_or(false) || writes);
                }
            }
            StageHeapElem::Fixed { index, writes } => {
                let idx = (index as usize).min(max_idx);
                p.heap_ranges_complete &= idx == index as usize;
                push(idx, idx + 1, writes, false);
            }
            StageHeapElem::RootConstant { slot, dword, byte_shift, offset, writes } => {
                if let Some(Some(Root::Constants(words))) = root.get(usize::from(slot))
                    && let Some(&raw) = words.get(usize::from(dword))
                    && let Some(sum) = raw.checked_add(offset)
                {
                    let idx = (if byte_shift { sum >> 5 } else { sum }) as usize;
                    if idx <= max_idx {
                        push(idx, idx + 1, writes, false);
                    } else {
                        p.heap_ranges_complete = false;
                    }
                } else {
                    p.heap_ranges_complete = false;
                }
            }
        }
    }
    if let (Some(writes), Some((count, pairs))) = (pairs_fallback, bound_heap_info) {
        push(count, count + 2 * pairs, writes, true);
    }
}

/// The bytes of an `ExecuteIndirect` argument record of `cmd`'s kind.
fn indirect_size<B: GraphicsBackend>(cmd: &Cmd<B>) -> u64 {
    match cmd {
        Cmd::Draw { call: DrawCall::Indexed { .. } | DrawCall::InstancedRect, .. } => 20,
        Cmd::Draw { call: DrawCall::Arrays { .. } | DrawCall::Rects, .. } => 16,
        _ => 12,
    }
}

enum Group {
    #[cfg(target_os = "macos")]
    Ambient(usize),
    #[cfg(target_os = "macos")]
    Upscale(usize),
    Compute(usize, usize),
    Blit(usize, usize),
    Render(usize, usize),
    Clear(usize),
}

type HeapPair<B> = (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>);

fn heaps<B: GraphicsBackend>(h: &HeapPair<B>) -> Heaps<'_, B> {
    Heaps {
        resource: h.0.as_ref().map(|h| &h.heap),
        sampler: h.1.as_ref().map(|h| &h.heap),
    }
}

/// The title's record in descriptor slot `handle` (tag, view index, generation).
pub(crate) fn record_at(handle: u64) -> [u8; 12] {
    record_read(handle).0
}

/// [`record_at`], and whether the record could be read (zeros when not).
fn record_read(handle: u64) -> ([u8; 12], bool) {
    let mut r = [0u8; 12];
    let read = super::safe_read(handle as *const u8, &mut r);
    (r, read)
}

/// [`record_at`] with a plain load, for a slot of a heap whose memory is known readable
/// ([`NativeHost::records_readable`]).
///
/// # Safety
/// `handle..handle + 12` is mapped readable. The title may store to it meanwhile, as it may
/// between any two reads of the kernel path.
#[inline(always)]
pub(crate) unsafe fn read_volatile_16(ptr: *const u8) -> [u8; 16] {
    if (ptr as usize) & 7 == 0 {
        let p = ptr.cast::<u64>();
        // SAFETY: caller guarantees `ptr..ptr+16` is valid; aligned to 8 bytes.
        let lo = unsafe { p.read_volatile() };
        // SAFETY: same 16-byte range, 8-byte aligned.
        let hi = unsafe { p.add(1).read_volatile() };
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_ne_bytes());
        out[8..].copy_from_slice(&hi.to_ne_bytes());
        out
    } else {
        // SAFETY: caller guarantees `ptr..ptr+16` is valid.
        unsafe { ptr.cast::<[u8; 16]>().read_volatile() }
    }
}

#[inline(always)]
pub(crate) unsafe fn record_loaded(handle: u64) -> [u8; 12] {
    let ptr = handle as *const u8;
    // SAFETY: the caller's. Volatile: the bytes are the title's, never assumed unchanged.
    if (handle as usize) & 7 == 0 {
        let lo = unsafe { ptr.cast::<u64>().read_volatile() };
        let hi = unsafe { ptr.add(8).cast::<u32>().read_volatile() };
        let mut out = [0u8; 12];
        out[..8].copy_from_slice(&lo.to_ne_bytes());
        out[8..].copy_from_slice(&hi.to_ne_bytes());
        out
    } else if (handle as usize) & 3 == 0 {
        let p = ptr.cast::<u32>();
        let w0 = unsafe { p.read_volatile() };
        let w1 = unsafe { p.add(1).read_volatile() };
        let w2 = unsafe { p.add(2).read_volatile() };
        let mut out = [0u8; 12];
        out[..4].copy_from_slice(&w0.to_ne_bytes());
        out[4..8].copy_from_slice(&w1.to_ne_bytes());
        out[8..].copy_from_slice(&w2.to_ne_bytes());
        out
    } else {
        unsafe { (handle as *const [u8; 12]).read_volatile() }
    }
}

#[cfg(target_os = "macos")]
impl<B: PresentBackend + DescriptorBackend> super::title::Title<B> {
    pub(super) fn mirror_heap_contents(&mut self, heap: &NativeHeap<B>, _unordered_now_bytes: u64) {
        use crate::descriptor::CreatedRealize;
        let step = NativeHost::<B>::step(heap.kind);
        let is_resource = heap.kind == HeapKind::Resource;
        let readable = self.host.records_readable(heap);
        for index in 0..heap.count {
            let handle = heap.start + index as u64 * step;
            if !matches!(self.host.mirror(handle), Ok(false)) || !is_resource {
                continue;
            }
            let record = if readable {
                // SAFETY: the heap's whole range is readable, and `index` is inside it.
                unsafe { record_loaded(handle) }
            } else {
                record_at(handle)
            };
            if &record[..4] != b"vVIE" {
                continue;
            }
            let realize = {
                let views = crate::descriptor::view_records();
                views.get(record).ok().map(crate::descriptor::view_realize)
            };
            let realized = match realize {
                Some(CreatedRealize::Object(key)) => {
                    (self.pending.contains_key(&key)
                        || ((self.textures.contains_key(&key) || self.copies_of.contains_key(&key))
                            && self.host.texture_at(key).is_none()))
                        && self.realize(key)
                }
                Some(CreatedRealize::Placed(address, res)) if address != 0 => {
                    let key = super::textures::placed_key(address, &res);
                    self.make_for_heap_read(key, Some((address, res)));
                    self.host.texture_at(key).is_some()
                }
                _ => false,
            };
            if realized {
                let _ = self.host.mirror(handle);
            }
        }
    }
}

/// Record as `(lo u64, hi u32)` for two-word compares (not byte-by-byte).
#[inline(always)]
pub(crate) fn record_words(r: &[u8; 12]) -> (u64, u32) {
    (
        u64::from_ne_bytes(r[..8].try_into().expect("8 bytes")),
        u32::from_ne_bytes(r[8..].try_into().expect("4 bytes")),
    )
}

/// Whether two records are the same bytes: two integer compares, not a call.
#[inline(always)]
pub(crate) fn same_record(a: &[u8; 12], b: &[u8; 12]) -> bool {
    record_words(a) == record_words(b)
}

/// First 12 bytes of a 16-byte heap header as a record (u64 + u32, no byte loop).
#[inline(always)]
fn record_from_head16(head: &[u8; 16]) -> [u8; 12] {
    let lo = u64::from_ne_bytes(head[0..8].try_into().expect("8 bytes"));
    let hi = u32::from_ne_bytes(head[8..12].try_into().expect("4 bytes"));
    let mut out = [0u8; 12];
    out[..8].copy_from_slice(&lo.to_ne_bytes());
    out[8..].copy_from_slice(&hi.to_ne_bytes());
    out
}

/// Zero record via two-word compare.
#[inline(always)]
pub(super) fn record_is_zero(record: &[u8; 12]) -> bool {
    record_words(record) == (0, 0)
}

/// `VIEW_TAG` dword of a record (LE).
#[inline(always)]
pub(super) fn record_tag(record: &[u8; 12]) -> u32 {
    u32::from_le_bytes(record[0..4].try_into().expect("4 bytes"))
}

/// Direct-guest header: `VIEW_TAG` + nonzero checksum dword.
#[inline(always)]
fn head_is_direct_guest(head: &[u8; 16], view_tag: u32) -> bool {
    u32::from_le_bytes(head[0..4].try_into().expect("4 bytes")) == view_tag
        && u32::from_le_bytes(head[12..16].try_into().expect("4 bytes")) != 0
}

/// Intrusive freelist slot in a descriptor heap: the title writes the next free index
/// (`< heap_count`) or end-of-list sentinel (`u32::MAX`) into dword 0 of unused slots.
/// Because `VIEW_TAG` (`0x4549_5656`) is never a valid slot index, these slots never carry a
/// live view record and need no Metal descriptor update or `pending_mirror` entry once no live
/// stamp exists at the slot.
#[inline(always)]
pub(super) fn is_freelist_slot(record: &[u8; 12], heap_count: usize) -> bool {
    let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
    tag == u32::MAX || (tag as usize) < heap_count
}

/// `BAREMETAL_CLEARED_ZERO_SKIP` (on unless `0`): skip remirroring already-cleared foreign/empty slots.
#[inline]
fn cleared_zero_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_CLEARED_ZERO_SKIP").as_deref() != Ok("0"))
}

/// Sentinel `(memory, epoch)` stored in `pending_mirror` for permanently undecodable `VIEW_TAG`
/// records (`RecordError::Stale` / `RecordError::Foreign`) so dead view tickets skip without
/// re-probing `VIEWS`, while live unrealized/evicted `VIEW_TAG` records keep real `(memory, epoch)`
/// and retry as soon as `resources_epoch` or `memory` advances.
pub(super) const PENDING_PERMANENT: u64 = u64::MAX;

#[inline]
pub(super) fn pending_state_for_nothing(
    record: [u8; 12],
    kind: Nothing,
    memory: u64,
    epoch: u64,
) -> ([u8; 12], u64, u64) {
    if record_tag(&record) == baremetal_backend::guest_descriptor::VIEW_TAG
        && matches!(kind, Nothing::DeadView | Nothing::Foreign)
    {
        (record, PENDING_PERMANENT, PENDING_PERMANENT)
    } else {
        (record, memory, epoch)
    }
}

#[inline]
pub(super) fn pending_state_after_false(
    record: [u8; 12],
    memory: u64,
    epoch: u64,
) -> ([u8; 12], u64, u64) {
    if record_tag(&record) == baremetal_backend::guest_descriptor::VIEW_TAG
        && !guest_descriptors::direct_record(&record)
        && crate::descriptor::view_records().get(record).is_err()
    {
        (record, PENDING_PERMANENT, PENDING_PERMANENT)
    } else {
        (record, memory, epoch)
    }
}

/// Pending foreign/empty (or permanently undecodable dead `VIEW_TAG` marked with
/// `PENDING_PERMANENT`) with no stamp/aux: remirror cannot produce a descriptor.
/// Live `VIEW_TAG` records whose resource was unrealized or evicted keep real `(memory, epoch)`
/// and MUST NOT take this skip so they retry once `resources_epoch` or `memory` advances.
#[inline]
fn skip_pending_non_view(
    record: &[u8; 12],
    has_stamp: bool,
    pending: &super::entries::Entries<([u8; 12], u64, u64)>,
    index: usize,
    slot_has_views: bool,
) -> bool {
    if has_stamp || slot_has_views || guest_descriptors::direct_record(record) {
        return false;
    }
    let non_view = record_tag(record) != baremetal_backend::guest_descriptor::VIEW_TAG;
    pending.get(&index).is_some_and(|&(prev, pmem, pepoch)| {
        same_record(&prev, record)
            && (non_view || (pmem == PENDING_PERMANENT && pepoch == PENDING_PERMANENT))
    })
}

/// Cleared-zero fast path for non-view foreign/empty (no stamp, no aux, not direct guest).
#[inline]
fn cleared_zero_non_view_skip(
    record: &[u8; 12],
    has_stamp: bool,
    direct_guest: bool,
    cleared_guest: bool,
    is_cleared_zero: bool,
    slot_has_views: bool,
) -> bool {
    if has_stamp || direct_guest || cleared_guest || slot_has_views || !is_cleared_zero {
        return false;
    }
    record_tag(record) != baremetal_backend::guest_descriptor::VIEW_TAG
}

/// Whether an `Ok(false)` mirror result can drop `pending_mirror` instead of inserting `(record, gen, epoch)`:
/// zeros, intrusive freelist slots, and cleared-zero non-view foreign records already skip in O(1).
#[inline]
pub(super) fn should_skip_pending_mirror<B: GraphicsBackend>(
    heap: &NativeHeap<B>,
    index: usize,
    record: &[u8; 12],
) -> bool {
    record_is_zero(record)
        || is_freelist_slot(record, heap.count)
        || (cleared_zero_skip_enabled()
            && record_tag(record) != baremetal_backend::guest_descriptor::VIEW_TAG
            && !guest_descriptors::direct_record(record)
            && heap.is_cleared_zero(index)
            && !heap.slot_has_views(index)
            && !heap.mirrored.borrow().contains_key(&index))
}

#[cfg(target_os = "macos")]
const SKIP_FLAG_FOREIGN: u8 = 1;
#[cfg(target_os = "macos")]
const SKIP_FLAG_CLEARED_ZERO: u8 = 2;

#[cfg(target_os = "macos")]
#[derive(Default)]
struct OfflockSelectScratch {
    indices: Vec<usize>,
    records: Vec<[u8; 12]>,
    guest_present: Vec<bool>,
    stamps: Vec<Option<super::offlock_prep::StampSnap>>,
    /// Per-slot bitmask: `SKIP_FLAG_FOREIGN` (bit 0) and `SKIP_FLAG_CLEARED_ZERO` (bit 1).
    skip_flags: Vec<u8>,
    pending: Vec<(usize, [u8; 12], u64, u64)>,
    versions: baremetal_core::fast_hash::HashMap<usize, u64>,
    changed: Vec<usize>,
}

/// Open-addressed negative cache of foreign/empty 12-byte keys (no HashMap; `VIEW_TAG` and direct
/// guest records never stored). Because a non-`VIEW_TAG`, non-direct-guest record is never looked
/// up in `self.resources`, entries remain valid across `resources_epoch` bumps.
#[derive(Clone, Copy, Debug, Default)]
struct ForeignMissSlot {
    lo: u64,
    hi: u32,
    stamp: u32,
}

#[derive(Clone, Debug)]
struct ForeignMissCache {
    stamp: u32,
    slots: Box<[ForeignMissSlot]>,
}

const FOREIGN_MISS_SLOTS: usize = 65536;

impl Default for ForeignMissCache {
    fn default() -> Self {
        Self {
            stamp: 1,
            slots: vec![ForeignMissSlot::default(); FOREIGN_MISS_SLOTS].into_boxed_slice(),
        }
    }
}

impl ForeignMissCache {
    #[inline]
    fn is_cacheable(record: &[u8; 12]) -> bool {
        let tag = record_tag(record);
        tag != baremetal_backend::guest_descriptor::VIEW_TAG
            && !guest_descriptors::direct_record(record)
    }

    #[inline]
    fn pack(record: &[u8; 12]) -> (u64, u32) {
        let lo = u64::from_ne_bytes([
            record[0], record[1], record[2], record[3], record[4], record[5], record[6], record[7],
        ]);
        let hi = u32::from_ne_bytes([record[8], record[9], record[10], record[11]]);
        (lo, hi)
    }

    #[inline]
    fn slot_index(lo: u64, hi: u32) -> usize {
        let mut h = lo.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (hi as u64).wrapping_mul(0xc2b2_ae3d);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        (h as usize) & (FOREIGN_MISS_SLOTS - 1)
    }

    #[inline]
    fn contains(&self, record: &[u8; 12]) -> bool {
        if !Self::is_cacheable(record) {
            return false;
        }
        let (lo, hi) = Self::pack(record);
        let stamp = self.stamp;
        let mut i = Self::slot_index(lo, hi);
        for _ in 0..8 {
            let s = self.slots[i];
            if s.stamp != stamp {
                return false;
            }
            if s.lo == lo && s.hi == hi {
                return true;
            }
            i = (i + 1) & (FOREIGN_MISS_SLOTS - 1);
        }
        false
    }

    #[inline]
    fn insert(&mut self, record: &[u8; 12]) {
        if !Self::is_cacheable(record) {
            return;
        }
        let (lo, hi) = Self::pack(record);
        let stamp = self.stamp;
        let mut i = Self::slot_index(lo, hi);
        for _ in 0..8 {
            let s = self.slots[i];
            if s.stamp != stamp || (s.lo == lo && s.hi == hi) {
                self.slots[i] = ForeignMissSlot { lo, hi, stamp };
                return;
            }
            i = (i + 1) & (FOREIGN_MISS_SLOTS - 1);
        }
        self.slots[Self::slot_index(lo, hi)] = ForeignMissSlot { lo, hi, stamp };
    }
}

/// Content-addressed 2-generation (hot/cold) cache of materialized `texture_buffer` descriptors
/// keyed by `(addr, size, format, writable)` so fresh dynamic `VIEWS` tickets over the same pool
/// buffer replay via `HeapWriteBatch::write_descriptor` without re-calling `write_typed_buffer`.
pub(super) struct TypedContentCache<D> {
    floor: u64,
    spans_replaced: u64,
    own_made: u64,
    hot: CacheMap<(u64, u32, Format, bool), (Rc<D>, bool)>,
    cold: CacheMap<(u64, u32, Format, bool), (Rc<D>, bool)>,
}

impl<D> Default for TypedContentCache<D> {
    fn default() -> Self {
        Self {
            floor: 0,
            spans_replaced: 0,
            own_made: 0,
            hot: CacheMap::default(),
            cold: CacheMap::default(),
        }
    }
}

impl<D> TypedContentCache<D> {
    pub(super) const LIMIT: usize = 4096;

    pub(super) fn clear(&mut self) {
        self.hot.clear();
        self.cold.clear();
    }

    pub(super) fn evict_overlapping(&mut self, touched: impl Fn(&(u64, u64)) -> bool) {
        if !self.hot.is_empty() {
            self.hot
                .retain(|&(addr, size, _, _), _| size != 0 && !touched(&(addr, u64::from(size))));
        }
        if !self.cold.is_empty() {
            self.cold
                .retain(|&(addr, size, _, _), _| size != 0 && !touched(&(addr, u64::from(size))));
        }
    }

    #[inline]
    fn sync(&mut self, floor: u64, spans_replaced: u64, own_made: u64) {
        if self.floor < floor
            || self.spans_replaced != spans_replaced
            || self.own_made != own_made
        {
            self.hot.clear();
            self.cold.clear();
            self.floor = floor;
            self.spans_replaced = spans_replaced;
            self.own_made = own_made;
        }
    }

    #[inline]
    fn rotate_if_full(&mut self) {
        if self.hot.len() >= Self::LIMIT {
            self.cold.clear();
            std::mem::swap(&mut self.hot, &mut self.cold);
        }
    }

    #[inline]
    pub(super) fn get(
        &mut self,
        key: (u64, u32, Format, bool),
        floor: u64,
        spans_replaced: u64,
        own_made: u64,
    ) -> Option<(&Rc<D>, bool)> {
        self.sync(floor, spans_replaced, own_made);
        if self.hot.len() < Self::LIMIT {
            return match self.hot.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let (d, t) = e.into_mut();
                    Some((&*d, *t))
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    if self.cold.is_empty() {
                        return None;
                    }
                    let val = self.cold.remove(&key)?;
                    let (d, t) = e.insert(val);
                    Some((&*d, *t))
                }
            };
        }
        if !self.hot.contains_key(&key) {
            if self.cold.is_empty() {
                return None;
            }
            let val = self.cold.remove(&key)?;
            self.rotate_if_full();
            self.hot.insert(key, val);
        }
        self.hot.get(&key).map(|(d, t)| (d, *t))
    }

    pub(super) fn insert(
        &mut self,
        key: (u64, u32, Format, bool),
        floor: u64,
        spans_replaced: u64,
        own_made: u64,
        value: (Rc<D>, bool),
    ) {
        self.sync(floor, spans_replaced, own_made);
        if !self.cold.is_empty() {
            self.cold.remove(&key);
        }
        if !self.hot.contains_key(&key) {
            self.rotate_if_full();
        }
        self.hot.insert(key, value);
    }
}

#[cfg(target_os = "macos")]
fn parallel_remirror_config() -> (bool, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static MIN_SLOTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let parallel_on = *ON.get_or_init(|| std::env::var("BAREMETAL_PARALLEL_REMIRROR").as_deref() != Ok("0"));
    let min_slots = *MIN_SLOTS.get_or_init(|| {
        std::env::var("BAREMETAL_PARALLEL_REMIRROR_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512)
    });
    (parallel_on, min_slots)
}

/// `BAREMETAL_PARALLEL_PREP`: off (default); `1` fast path; `verify` double-runs serial and logs diffs.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParallelPrepMode {
    Off,
    On,
    Verify,
}

#[cfg(target_os = "macos")]
fn parallel_prep_mode() -> ParallelPrepMode {
    static MODE: std::sync::OnceLock<ParallelPrepMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("BAREMETAL_PARALLEL_PREP").as_deref() {
        Ok("1") => ParallelPrepMode::On,
        Ok("verify") => ParallelPrepMode::Verify,
        _ => ParallelPrepMode::Off,
    })
}

#[cfg(target_os = "macos")]
fn parallel_prep_enabled() -> bool {
    matches!(
        parallel_prep_mode(),
        ParallelPrepMode::On | ParallelPrepMode::Verify
    )
}

#[cfg(target_os = "macos")]
fn parallel_prep_verify() -> bool {
    parallel_prep_mode() == ParallelPrepMode::Verify
}

/// Snapshot of prep fields compared under `BAREMETAL_PARALLEL_PREP=verify`.
#[cfg(target_os = "macos")]
#[derive(Clone, PartialEq, Eq)]
struct ParallelPrepVerifySnap {
    root: Vec<u8>,
    ps_root: Option<Vec<u8>>,
    buf_ptrs: Vec<usize>,
    vertex: Vec<(usize, usize, usize)>,
    index: Option<(usize, usize)>,
    indirect: Option<(usize, usize)>,
    count: Option<(usize, usize, u32)>,
    heap_ptr: Option<usize>,
    heap_ranges: Vec<HeapRange>,
    heap_all_stages: u8,
    heap_all_writes: bool,
    untracked_resources: bool,
    untracked_writes: bool,
    root_cbv_reads: Vec<(u64, u64)>,
}

/// Eligible draw/dispatch floor before waking parallel-prep workers (40–100 cmd executes need this < 48).
#[cfg(target_os = "macos")]
const PARALLEL_PREP_MIN_ELIGIBLE: usize = 12;

#[cfg(target_os = "macos")]
#[inline]
const fn parallel_prep_min_eligible() -> usize {
    PARALLEL_PREP_MIN_ELIGIBLE
}

#[cfg(target_os = "macos")]
const PARALLEL_PREP_PARTS: usize = arena::PARALLEL_PREP_WORKERS;

/// How many of the [`PARALLEL_PREP_PARTS`] slabs to wake (8 on ≥10-core hosts; fewer on small machines).
#[cfg(target_os = "macos")]
#[inline]
fn parallel_prep_active_parts() -> usize {
    static PARTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        if cores >= 10 {
            PARALLEL_PREP_PARTS
        } else {
            cores.saturating_sub(2).clamp(2, 6).min(PARALLEL_PREP_PARTS)
        }
    })
}

/// Sentinel `buf_keys` entry for `VIEW_STRIDES` (resolved on the main thread).
#[cfg(target_os = "macos")]
const PARALLEL_PREP_STRIDES_KEY: u64 = u64::MAX;

/// Cap on cleared spare arenas kept after [`drain_offlock_arenas`] (submit-thread TLS).
#[cfg(target_os = "macos")]
const OFFLOCK_ARENA_SPARES: usize = 4;

#[cfg(target_os = "macos")]
struct OfflockArenaPool {
    retired: Vec<arena::SubmitArena<baremetal_metal::metal::Metal>>,
    spares: Vec<arena::SubmitArena<baremetal_metal::metal::Metal>>,
}

#[cfg(target_os = "macos")]
impl OfflockArenaPool {
    const fn new() -> Self {
        Self {
            retired: Vec::new(),
            spares: Vec::new(),
        }
    }
}

#[cfg(target_os = "macos")]
thread_local! {
    static OFFLOCK_ARENAS: RefCell<OfflockArenaPool> =
        const { RefCell::new(OfflockArenaPool::new()) };
}

/// Clear retired arenas off `TITLE` and park up to [`OFFLOCK_ARENA_SPARES`] for reuse.
#[cfg(target_os = "macos")]
pub(super) fn drain_offlock_arenas() {
    OFFLOCK_ARENAS.with(|pool| {
        let mut pool = pool.borrow_mut();
        let retired = std::mem::take(&mut pool.retired);
        for mut arena in retired {
            arena.clear();
            if pool.spares.len() < OFFLOCK_ARENA_SPARES {
                pool.spares.push(arena);
            }
        }
    });
}

/// On the submit thread, park `arena` for offlock clear and return a spare. Else `Err(arena)`.
#[cfg(target_os = "macos")]
fn try_retire_submit_arena_offlock<B: DescriptorBackend>(
    arena: arena::SubmitArena<B>,
) -> Result<arena::SubmitArena<B>, arena::SubmitArena<B>> {
    if !super::glue::submit_thread_offlock_arena() {
        return Err(arena);
    }
    // SAFETY: submit thread only hosts `NativeHost<Metal>`; `SubmitArena` layout matches.
    let used: arena::SubmitArena<baremetal_metal::metal::Metal> = unsafe {
        let mut md = std::mem::ManuallyDrop::new(arena);
        std::ptr::read(std::ptr::from_mut(&mut *md) as *mut arena::SubmitArena<B>
            as *mut arena::SubmitArena<baremetal_metal::metal::Metal>)
    };
    let spare_m = OFFLOCK_ARENAS.with(|pool| {
        let mut pool = pool.borrow_mut();
        pool.retired.push(used);
        pool.spares.pop().unwrap_or_default()
    });
    let spare: arena::SubmitArena<B> = unsafe {
        let mut md = std::mem::ManuallyDrop::new(spare_m);
        std::ptr::read(std::ptr::from_mut(&mut *md)
            as *mut arena::SubmitArena<baremetal_metal::metal::Metal>
            as *mut arena::SubmitArena<B>)
    };
    Ok(spare)
}

#[cfg(target_os = "macos")]
fn partition_remirror_spans_into<const PARTS: usize>(
    out: &mut [Vec<std::ops::Range<usize>>; PARTS],
    spans: &[std::ops::Range<usize>],
    total_slots: usize,
) {
    for v in out.iter_mut() {
        v.clear();
    }
    if total_slots == 0 || spans.is_empty() {
        return;
    }
    let step = total_slots.div_ceil(PARTS).max(1);
    let mut span_i = 0usize;
    let mut off = 0usize;
    let mut virt = 0usize;
    for p in 0..PARTS {
        let target = ((p + 1) * step).min(total_slots);
        while virt < target && span_i < spans.len() {
            let sp = &spans[span_i];
            let len = sp.end - sp.start;
            if off >= len {
                span_i += 1;
                off = 0;
                continue;
            }
            let take = (len - off).min(target - virt);
            let a = sp.start + off;
            let b = a + take;
            match out[p].last_mut() {
                Some(last) if last.end == a => last.end = b,
                _ => out[p].push(a..b),
            }
            off += take;
            virt += take;
            if off >= len {
                span_i += 1;
                off = 0;
            }
        }
    }
}

/// Coalesces a non-decreasing `ordered_slice` into deduplicated contiguous `Range<usize>` runs
/// preserving exact slot membership and ascending order. Returns `false` if unsorted (fail-closed).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn ordered_slice_to_ranges(slice: &[usize], out: &mut Vec<std::ops::Range<usize>>) -> bool {
    out.clear();
    let mut prev: Option<usize> = None;
    for &idx in slice {
        match prev {
            None => {
                out.push(idx..idx + 1);
                prev = Some(idx);
            }
            Some(p) if idx < p => {
                out.clear();
                return false;
            }
            Some(p) if idx == p => {}
            Some(p) if idx == p + 1 => {
                if let Some(last) = out.last_mut() {
                    last.end = idx + 1;
                }
                prev = Some(idx);
            }
            Some(_) => {
                out.push(idx..idx + 1);
                prev = Some(idx);
            }
        }
    }
    true
}

/// Pushes `b` into `out` unless its pointer was already collected for this submission's
/// `make_resident` call. Zero-alloc linear check for `<= 32` unique buffers; lazy `CacheSet` above.
#[inline]
fn push_unique_resident_buf<'a, Buf>(
    b: &'a Buf,
    out: &mut Vec<&'a Buf>,
    last: &mut *const Buf,
    overflow: &mut Option<CacheSet<usize>>,
) {
    let p = std::ptr::from_ref(b);
    if p == *last {
        return;
    }
    *last = p;
    if let Some(seen) = overflow.as_mut() {
        if seen.insert(p as usize) {
            out.push(b);
        }
        return;
    }
    if out.iter().any(|&existing| std::ptr::from_ref(existing) == p) {
        return;
    }
    if out.len() >= 32 {
        let mut seen = CacheSet::default();
        seen.reserve(out.len() + 8);
        for &existing in out.iter() {
            seen.insert(std::ptr::from_ref(existing) as usize);
        }
        seen.insert(p as usize);
        *overflow = Some(seen);
    }
    out.push(b);
}

/// Packed bitflags for [`MirrorStamp`]; bit 0 is always 1 so `NonZeroU8` gives `Option<MirrorStamp>`
/// a zero-byte niche (`size_of::<Option<MirrorStamp>>() == 48` vs 88 previously).
const STAMP_PRESENT: u8 = 1 << 0;
const STAMP_FIXED_NULL: u8 = 1 << 1;
const STAMP_MEMORY_INDEPENDENT: u8 = 1 << 2;
pub(super) const STAMP_QUICK_BUFFER: u8 = 1 << 3;
const STAMP_KIND_MASK: u8 = 0b11 << 4;
const STAMP_KIND_NONE: u8 = 0 << 4;
const STAMP_KIND_DIRECT_POOL: u8 = 1 << 4;
const STAMP_KIND_RESOURCE: u8 = 2 << 4;
const STAMP_KIND_RESOURCE_INDEPENDENT: u8 = 3 << 4;
pub(super) const STAMP_NO_TITLE: u8 = 1 << 6;
pub(super) const STAMP_NO_IMAGE: u8 = 1 << 7;

/// Atomically updatable stamp epoch so parallel remirror workers can revalidate in place.
#[repr(transparent)]
pub(super) struct StampEpoch(std::sync::atomic::AtomicU64);

impl StampEpoch {
    #[inline(always)]
    pub(super) const fn new(v: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(v))
    }

    #[inline(always)]
    pub(super) fn get(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline(always)]
    pub(super) fn set(&self, v: u64) {
        self.0.store(v, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Clone for StampEpoch {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

impl PartialEq for StampEpoch {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

impl Eq for StampEpoch {}

impl std::fmt::Debug for StampEpoch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StampEpoch").field(&self.get()).finish()
    }
}

/// Descriptor bytes alone do not identify a GPU view: streaming can remap the
/// same title address to another pool slice without changing the descriptor.
#[derive(Clone, Debug, Eq)]
pub struct MirrorStamp {
    memory: u64,
    /// Global epoch when the dependency was last checked, so the usual table scan needs no
    /// descriptor decode or resource-version lookup. Pending mirrors always use this epoch.
    epoch: StampEpoch,
    /// Mutually exclusive payload selected by `flags & STAMP_KIND_MASK`:
    /// - `STAMP_KIND_DIRECT_POOL`: 16-byte direct-pool tail written into coherent slot storage.
    /// - `STAMP_KIND_RESOURCE`: `[key as u64, version]` of the single resource this view names.
    payload: [u64; 2],
    record: [u8; 12],
    flags: std::num::NonZeroU8,
}

impl PartialEq for MirrorStamp {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        const HINT_MASK: u8 = !(STAMP_NO_TITLE | STAMP_NO_IMAGE);
        self.memory == other.memory
            && self.epoch == other.epoch
            && self.payload == other.payload
            && self.record == other.record
            && (self.flags.get() & HINT_MASK) == (other.flags.get() & HINT_MASK)
    }
}

const _: () = assert!(std::mem::size_of::<Option<MirrorStamp>>() == 48);

impl MirrorStamp {
    #[inline]
    pub(super) fn new(
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        fixed_null: bool,
        memory_independent: bool,
        quick_buffer: bool,
        resources: Option<(usize, u64)>,
    ) -> Self {
        let mut f = STAMP_PRESENT;
        if fixed_null { f |= STAMP_FIXED_NULL; }
        if memory_independent { f |= STAMP_MEMORY_INDEPENDENT; }
        if quick_buffer { f |= STAMP_QUICK_BUFFER; }
        let payload = match resources {
            Some((k, v)) => {
                f |= STAMP_KIND_RESOURCE;
                [k as u64, v]
            }
            None if quick_buffer => {
                f |= STAMP_KIND_RESOURCE_INDEPENDENT;
                [0, 0]
            }
            None => {
                f |= STAMP_KIND_NONE;
                [0, 0]
            }
        };
        Self {
            memory,
            epoch: StampEpoch::new(epoch),
            payload,
            record,
            // SAFETY: `STAMP_PRESENT` is non-zero.
            flags: unsafe { std::num::NonZeroU8::new_unchecked(f) },
        }
    }

    #[inline]
    pub(super) fn new_direct_pool(
        record: [u8; 12],
        tail: [u8; 16],
        memory: u64,
        epoch: u64,
        fixed_null: bool,
    ) -> Self {
        let mut f = STAMP_PRESENT | STAMP_QUICK_BUFFER | STAMP_KIND_DIRECT_POOL | STAMP_NO_IMAGE;
        if fixed_null { f |= STAMP_FIXED_NULL | STAMP_NO_TITLE; }
        let lo = u64::from_ne_bytes([
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
        ]);
        let hi = u64::from_ne_bytes([
            tail[8], tail[9], tail[10], tail[11], tail[12], tail[13], tail[14], tail[15],
        ]);
        Self {
            memory,
            epoch: StampEpoch::new(epoch),
            payload: [lo, hi],
            record,
            // SAFETY: `STAMP_PRESENT` is non-zero.
            flags: unsafe { std::num::NonZeroU8::new_unchecked(f) },
        }
    }

    #[inline(always)]
    pub(super) fn fixed_null(&self) -> bool {
        self.flags.get() & STAMP_FIXED_NULL != 0
    }

    #[inline(always)]
    pub(super) fn set_fixed_null(&mut self, on: bool) {
        let f = if on { self.flags.get() | STAMP_FIXED_NULL } else { self.flags.get() & !STAMP_FIXED_NULL };
        // SAFETY: `STAMP_PRESENT` remains set.
        self.flags = unsafe { std::num::NonZeroU8::new_unchecked(f) };
    }

    #[inline(always)]
    pub(super) fn memory_independent(&self) -> bool {
        self.flags.get() & STAMP_MEMORY_INDEPENDENT != 0
    }

    #[inline(always)]
    pub(super) fn set_memory_independent(&mut self) {
        // SAFETY: `STAMP_PRESENT` remains set.
        self.flags = unsafe { std::num::NonZeroU8::new_unchecked(self.flags.get() | STAMP_MEMORY_INDEPENDENT) };
    }

    #[inline(always)]
    pub(super) fn quick_buffer(&self) -> bool {
        self.flags.get() & STAMP_QUICK_BUFFER != 0
    }

    #[inline(always)]
    pub(super) fn flags_u8(&self) -> u8 {
        self.flags.get()
    }

    #[inline(always)]
    pub(super) fn with_extra_flags(mut self, extra: u8) -> Self {
        // SAFETY: `STAMP_PRESENT` remains set.
        self.flags = unsafe { std::num::NonZeroU8::new_unchecked(self.flags.get() | extra) };
        self
    }

    #[inline(always)]
    pub(super) fn no_title(flags: u8) -> bool {
        flags & STAMP_NO_TITLE != 0
    }

    #[inline(always)]
    pub(super) fn no_image(flags: u8) -> bool {
        flags & STAMP_NO_IMAGE != 0
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn without_quick_buffer(&self) -> Self {
        let mut s = self.clone();
        // SAFETY: `STAMP_PRESENT` remains set.
        s.flags = unsafe { std::num::NonZeroU8::new_unchecked(s.flags.get() & !STAMP_QUICK_BUFFER) };
        s
    }

    #[inline(always)]
    pub(super) fn is_direct_pool(&self) -> bool {
        (self.flags.get() & STAMP_KIND_MASK) == STAMP_KIND_DIRECT_POOL
    }

    #[inline(always)]
    pub(super) fn resource_independent(&self) -> bool {
        (self.flags.get() & STAMP_KIND_MASK) == STAMP_KIND_RESOURCE_INDEPENDENT
    }

    #[inline(always)]
    pub(super) fn set_resource_independent(&mut self) {
        let f = (self.flags.get() & !STAMP_KIND_MASK) | STAMP_KIND_RESOURCE_INDEPENDENT;
        // SAFETY: `STAMP_PRESENT` remains set.
        self.flags = unsafe { std::num::NonZeroU8::new_unchecked(f) };
    }

    #[inline(always)]
    pub(super) fn direct_pool_eq(&self, tail: [u8; 16]) -> bool {
        if !self.is_direct_pool() {
            return false;
        }
        let lo = u64::from_ne_bytes([
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
        ]);
        let hi = u64::from_ne_bytes([
            tail[8], tail[9], tail[10], tail[11], tail[12], tail[13], tail[14], tail[15],
        ]);
        self.payload == [lo, hi]
    }

    #[inline(always)]
    pub(super) fn resources(&self) -> Option<(usize, u64)> {
        if (self.flags.get() & STAMP_KIND_MASK) == STAMP_KIND_RESOURCE {
            Some((self.payload[0] as usize, self.payload[1]))
        } else {
            None
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(crate) fn carries(&self, record: &[u8; 12], key: usize, version: u64) -> bool {
        same_record(&self.record, record) && self.resources() == Some((key, version))
    }
}

impl Nothing {
    fn of(e: crate::descriptor::RecordError) -> Self {
        use crate::descriptor::RecordError;
        match e {
            RecordError::Empty => Nothing::Empty,
            RecordError::Foreign => Nothing::Foreign,
            RecordError::Stale => Nothing::DeadView,
        }
    }

    /// Why `view`, which `decode` made nothing of, did not decode.
    fn undecoded<T>(view: &crate::descriptor::View, resources: &CacheMap<usize, Res<T>>) -> Self {
        use crate::descriptor::View;
        match view {
            View::Shader(r, _) | View::Unordered(r, ..) if !resources.contains_key(r) => Nothing::Unregistered,
            _ => Nothing::Unknown,
        }
    }

    #[cfg(target_os = "macos")]
    fn metric(self) -> Metric {
        match self {
            Nothing::Empty => Metric::MissEmpty,
            Nothing::Foreign => Metric::MissForeign,
            Nothing::DeadView => Metric::MissDeadView,
            Nothing::Unregistered => Metric::MissUnregistered,
            Nothing::Unknown => Metric::MissUnknown,
        }
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn enable_descriptor_batch_for_test(&mut self) {
        self.descriptor_batch = descriptor_batch::Mode::On;
    }

    pub fn new(backend: B) -> Self {
        Self::with_memory(backend, Arc::new(PoolTable::default()))
    }

    /// A host over a pool table the pool observer already feeds.
    pub fn with_memory(backend: B, memory: Arc<PoolTable>) -> Self {
        let pool_chunks = super::pool_chunks::PoolChunks::from_env();
        let pairs_limit = if pool_chunks.enabled() { addr::CHUNKED_PAIRS } else { addr::PAIRS };
        let marks_mode = note_written::marks_mode_from_value(
            std::env::var("BAREMETAL_MARKS").ok().as_deref(),
        );
        NativeHost {
            backend,
            keep_placed_srv: baremetal_core::switches::TEXTURE_KEEP_PLACED_SRV.on(),
            span_prune: baremetal_core::switches::SPAN_PRUNE.on(),
            cache_mirrors: std::env::var_os("BAREMETAL_MIRROR_CACHE").is_none_or(|v| v != "0"),
            mirror_cache: RefCell::default(),
            mirror_cache_index: RefCell::default(),
            mirror_cache_limit: std::env::var("BAREMETAL_MIRROR_CACHE_LIMIT").ok().and_then(|n| n.parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(mirror_cache::CACHE_LIMIT),
            mirror_misses: RefCell::default(),
            foreign_miss: RefCell::default(),
            #[cfg(target_os = "macos")]
            cache_working: RefCell::default(),
            dense_entries: std::env::var("BAREMETAL_DENSE_ENTRIES").as_deref() != Ok("0"),
            record_loads: std::env::var("BAREMETAL_RECORD_LOADS").as_deref() != Ok("0"),
            prep_scope: Cell::new(0),
            quick: RefCell::default(),
            quick_cached: RefCell::default(),
            quick_views: RefCell::new(quick_run::Views::new()),
            batch_guest_scratch: RefCell::default(),
            batch_check_scratch: RefCell::default(),
            #[cfg(target_os = "macos")]
            parallel_prep_heap_gpus: RefCell::default(),
            #[cfg(target_os = "macos")]
            parallel_prep_pairs_warmed: RefCell::default(),
            #[cfg(target_os = "macos")]
            parallel_prep_arg_scratch: RefCell::new(std::array::from_fn(|_| [Vec::new(), Vec::new()])),
            entry_cache: RefCell::default(),
            entry_mode: Cell::new(match baremetal_core::switches::ENTRY_CACHE.value().as_str() {
                "1" => EntryMode::On,
                "verify" => EntryMode::Verify,
                _ => EntryMode::Off,
            }),
            entry_hits: Cell::new(0),
            entry_missed: Cell::new(0),
            #[cfg(test)]
            quick_mirrored: Cell::new(0),
            #[cfg(test)]
            count_quick_calls: Cell::new(0),
            #[cfg(test)]
            batch_scanned_slots: Cell::new(0),
            #[cfg(test)]
            page_watch_skipped_slots: Cell::new(0),
            quick_buffer_cleanup: mirror_cache::PrepMode::read(&baremetal_core::switches::QUICK_BUFFER_CLEANUP),
            quick_run: quick_run::Switch::new(mirror_cache::PrepMode::read(&baremetal_core::switches::QUICK_RUN)),
            remirror_fast: quick_run::Switch::new(mirror_cache::PrepMode::read(&baremetal_core::switches::REMIRROR_FAST)),
            pool_map_signature: mirror_cache::PrepMode::read(&baremetal_core::switches::POOL_MAP_SIGNATURE),
            fast_buffers: std::env::var("BAREMETAL_BUFFER_FAST").as_deref() != Ok("0"),
            follow_pool_views: std::env::var("BAREMETAL_FOLLOW_POOL_VIEWS").as_deref() != Ok("0"),
            follow_changed: std::env::var("BAREMETAL_FOLLOW_CHANGED").as_deref() != Ok("0"),
            descriptor_batch: descriptor_batch::Mode::from_switch(),
            #[cfg(target_os = "macos")]
            guest_mode: crate::descriptor::guest_mode(),
            #[cfg(not(target_os = "macos"))]
            guest_mode: PrepMode::Off,
            guest_stale: RefCell::default(),
            guest_clear: RefCell::default(),
            #[cfg(target_os = "macos")]
            direct_typed_cache: RefCell::default(),
            typed_content_cache: RefCell::default(),
            direct_pool_mru: RefCell::default(),
            table_clean: std::env::var("BAREMETAL_TABLE_CLEAN").as_deref() != Ok("0"),
            table_ranges: std::env::var("BAREMETAL_TABLE_CLEAN_RANGES").as_deref() != Ok("0"),
            heap_write_watch: std::env::var("BAREMETAL_HEAP_WRITE_WATCH").as_deref() == Ok("1"),
            clean_tables: Default::default(),
            note_written_memo: super::command_verify::PrepMode::read(&baremetal_core::switches::NOTE_WRITTEN_MEMO),
            note_written_fast: super::command_verify::PrepMode::read(&baremetal_core::switches::NOTE_WRITTEN_FAST),
            note_written_epoch: Cell::new(1),
            note_written_scratch: RefCell::default(),
            marks_shadow: marks_mode == note_written::MarksMode::Shadow,
            marks_active: marks_mode == note_written::MarksMode::Active,
            marks: RefCell::new(None),
            marks_skip: RefCell::new(note_written::MarksSkipState::default()),
            memory_table_fast: super::command_verify::PrepMode::read(&baremetal_core::switches::MEMORY_TABLE_FAST),
            memory_table_scratch: RefCell::default(),
            typed_indices_scratch: RefCell::default(),
            typed_decoded_scratch: RefCell::default(),
            submit_arena: RefCell::default(),
            title_barrier_targets: RefCell::default(),
            #[cfg(target_os = "macos")]
            parallel_classify_out: RefCell::new(None),
            #[cfg(target_os = "macos")]
            parallel_classify_parts: RefCell::new(None),
            #[cfg(target_os = "macos")]
            ordered_ranges_scratch: RefCell::new(Vec::new()),
            twin_fast: super::command_verify::PrepMode::read(&baremetal_core::switches::TWIN_FAST),
            last_pool: RefCell::default(),
            span_mru: RefCell::default(),
            root_view_mru: RefCell::new([None, None, None, None]),
            root_view_mru_cursor: Cell::new(0),
            release_generation: Cell::new(u64::MAX),
            args_memo: RefCell::new(ArgsMemo { memory: u64::MAX, pairs: 0, bufs: Default::default(), views: Default::default() }),
            args_memo_on: baremetal_core::switches::ARGS_MEMO.on(),
            #[cfg(target_os = "macos")]
            trace_mirrors: frame_time::enabled(),
            memory,
            buffers: RefCell::default(),
            pool_chunks,
            aliases: RefCell::default(),
            new_aliases: Cell::default(),
            released: RefCell::default(),
            held_pools: RefCell::default(),
            followed: Cell::new(0),
            any_trace_on: super::descriptor_trace::on()
                || env_set!("BAREMETAL_TRACE_TARGETS")
                || std::env::var_os("BAREMETAL_TRACE_ROOT_SPAN").is_some()
                || std::env::var_os("BAREMETAL_TRACE_CONTENT").is_some(),
            last_refresh_spans: Cell::new((u64::MAX, u64::MAX)),
            last_refresh_own: Cell::new(u64::MAX),
            last_prune_spans_made: Cell::new(u64::MAX),
            maps: RefCell::default(),
            resources: RefCell::default(),
            own: RefCell::default(),
            pending_own: RefCell::default(),
            own_made: Cell::new(0),
            own_seen: Cell::new(0),
            resources_epoch: std::cell::Cell::new(0),
            image_mirrored_ver: Cell::new(0),
            #[cfg(target_os = "macos")]
            bake_buffers: RefCell::default(),
            resource_versions: RefCell::default(),
            dropped: RefCell::default(),
            heaps: RefCell::default(),
            contract: RefCell::new(Contract { pairs: Pairs::with_limit(pairs_limit), ..Contract::default() }),
            spans: RefCell::default(),
            retired_spans: RefCell::default(),
            // Not a generation the table has: the first submission checks.
            span_generation: std::cell::Cell::new(u64::MAX),
            mem_dep_floor: std::cell::Cell::new(0),
            spans_made: std::cell::Cell::new(0),
            spans_replaced: std::cell::Cell::new(0),
            spans_looked: std::cell::Cell::new(0),
            stale_spans_scratch: RefCell::default(),
            refresh_heaps_scratch: RefCell::default(),
            #[cfg(target_os = "macos")]
            offlock_select_scratch: RefCell::default(),
            submissions: std::cell::Cell::new(0),
            unset_roots: std::cell::Cell::new(0),
            no_targets: std::cell::Cell::new(0),
            unmapped: std::cell::Cell::new(0),
            unmapped_kinds: RefCell::default(),
            cleared: std::cell::Cell::new(0),
            failed: std::cell::Cell::new(0),
            passes: std::cell::Cell::new(0),
            held_fills: RefCell::default(),
            typed_views: std::cell::Cell::new(0),
            written: Default::default(),
            gpu_written: Default::default(),
            gpu_written_sticky: Default::default(),
            evicted: Default::default(),
            budget_limit: Cell::new(0),
            evicted_placed_again: Cell::new(false),
            #[cfg(target_os = "macos")]
            texture_give_ups: Default::default(),
            covered: Default::default(),
            wanted: Default::default(),
            sample_uploads: Default::default(),
            unordered: Default::default(),
            depths: RefCell::default(),
            twins: RefCell::default(),
            twins_version: Cell::new(0),
            twin_remirror: RefCell::default(),
            twin_copies: std::cell::Cell::new(0),
            clearable: RefCell::default(),
            #[cfg(target_os = "macos")]
            held_memory: RefCell::default(),
            #[cfg(target_os = "macos")]
            texture_gpu_writes: RefCell::default(),
        }
    }

    /// Texture `key` was made a render target: an unordered access clear of it is a render
    /// pass's load action ([`Self::unordered_clear_target`]).
    pub fn register_attachable(&self, key: usize) {
        self.clearable.borrow_mut().insert(key);
    }

    /// Copies between a depth texture and its writable twin so far ([`super::twin`]).
    pub fn twin_copies(&self) -> u64 {
        self.twin_copies.get()
    }

    /// Texture `key`, registered as `texture`, is a depth texture as `desc` says: an unordered
    /// access view of it shows a plane of a writable twin instead ([`super::twin`]).
    pub fn register_depth(&self, key: usize, texture: &Rc<B::Texture>, desc: &TextureDesc) {
        if super::twin::plane_formats(desc.format).is_some() {
            if self.twins.borrow_mut().remove(&key).is_some() {
                self.twins_version.set(self.twins_version.get().wrapping_add(1));
            }
            self.depths.borrow_mut().insert(key, (texture.clone(), *desc));
            self.resources_changed(key);
        }
    }

    /// Plane `plane` of the twin of depth texture `key`, if it has one (tests read it back).
    #[cfg(test)]
    #[cfg(target_os = "macos")]
    pub(crate) fn twin_plane_of(&self, key: usize, plane: usize) -> Option<Rc<B::Texture>> {
        Some(self.twins.borrow().get(&key)?.as_ref()?.planes.get(plane)?.texture.clone())
    }

    /// What an unordered access clear of `view` clears: the level of a texture the view names
    /// (the plane of its twin, for a depth texture), as an attachment, with its host format when
    /// known and a description for traces; or a buffer view's range. A texture the host has not
    /// realized gives `None`.
    #[cfg(target_os = "macos")]
    pub(crate) fn unordered_clear_target(&self, view: &crate::descriptor::View) -> Option<(ClearTarget<B>, String, (u32, u32))> {
        let resources = self.resources.borrow();
        match decode(view, &resources)? {
            Decoded::Buffer { addr, size, .. } => Some((ClearTarget::Buffer(addr, size as usize), "buffer".into(), (size, 0))),
            Decoded::Image { resource, mips, slices, .. } => {
                let Some(Res::Texture(texture)) = resources.get(&resource) else { return None };
                let texture = texture.clone();
                let regions = baremetal_core::switch_on!(baremetal_core::switches::UAV_CLEAR_REGIONS);
                let info = texture_info_of(resource).or_else(|| {
                    let (address, desc) = regions.then(|| super::uav_clear_regions::placed_texture(view)).flatten()?;
                    crate::resource::placed_info(address, desc)
                });
                let (format, size) = info.as_ref().map_or((0, (0, 0)), |i| (i.format, (i.width, i.height)));
                if let Some((plane, _)) = self.twin_plane(resource, &texture, view) {
                    return Some((ClearTarget::Texture(plane.clone(), self.twin_clear_format(resource, &plane, view)), format!("depth twin of format {format}"), size));
                }
                if self.depths.borrow().contains_key(&resource) {
                    return None;
                }
                let attachable = self.clearable.borrow().contains(&resource);
                let mip = mips.map_or(0, |m| m.0 as usize);
                if regions
                    && let Some(desc) = info.and_then(|i| i.desc())
                    && desc.dim != TexDim::D3
                {
                    let target = super::uav_clear_regions::target(&self.backend, texture, &desc, mip, slices, attachable)?;
                    return Some((target, format!("texture of format {format} level {mip}"), size));
                }
                if !attachable {
                    return None;
                }
                let own = info_format(resource);
                let target = if mip == 0 {
                    texture
                } else {
                    Rc::new(self.backend.create_texture_view(&texture, &ViewDesc { format: own?, dim: None, mips: (mip, 1), slices: (0, usize::MAX), swizzle: ViewDesc::IDENTITY }).ok()?)
                };
                Some((ClearTarget::Texture(target, own), format!("texture of format {format} level {mip}"), size))
            }
            Decoded::Sampler { .. } => None,
        }
    }

    /// The format an unordered access clear of `view` writes to twin `plane` of depth texture
    /// `resource` in: the plane's own (`twin::plane_formats`), whatever the view's, as the plane
    /// is a texture of that format; but R16_UNORM for a 16-bit unorm view of a float plane (the
    /// console's 16-bit depth held as host float depth), so a uint clear's 16 bits are its value.
    #[cfg(target_os = "macos")]
    fn twin_clear_format(&self, resource: usize, plane: &Rc<B::Texture>, view: &crate::descriptor::View) -> Option<Format> {
        use crate::descriptor::View;
        let desc = self.depths.borrow().get(&resource)?.1;
        let twins = self.twins.borrow();
        let i = twins.get(&resource)?.as_ref()?.planes.iter().position(|p| Rc::ptr_eq(&p.texture, plane))?;
        let physical = twin::plane_formats(desc.format)?.get(i)?.0;
        let requested = match view {
            View::Unordered(_, _, Some(d)) => super::descriptors::format(d[0]),
            View::Placed(_, _, d) => super::descriptors::format(d[0]),
            _ => None,
        };
        Some(match (physical, requested) {
            (Format::R32Float, Some(Format::R16Unorm)) => Format::R16Unorm,
            _ => physical,
        })
    }

    /// The title texture the table bound at root `slot` shows at `entry` (debugging).
    #[cfg(target_os = "macos")]
    pub(crate) fn table_texture(&self, root: &[Option<Root<B>>], slot: usize, entry: usize) -> Option<usize> {
        let Some(Some(Root::Table(h, at))) = root.get(slot) else { return None };
        if h.kind != HeapKind::Resource || at + entry >= h.count {
            return None;
        }
        match self.entry_view_of(h, at + entry)? {
            crate::descriptor::View::Shader(r, Some(d)) | crate::descriptor::View::Unordered(r, _, Some(d)) if d[1] != 1 => Some(r),
            _ => None,
        }
    }

    /// Resolves the exact bound image at submission, including trimmed mips and typed views.
    #[cfg(target_os = "macos")]
    fn ambient_image(
        &self, root: &[Option<Root<B>>], (slot, entry): (usize, usize), write: bool,
    ) -> Option<Rc<B::Texture>> {
        use crate::descriptor::View;
        let Some(Some(Root::Table(heap, start))) = root.get(slot) else { return None };
        let index = start.checked_add(entry)?;
        if heap.kind != HeapKind::Resource || index >= heap.count {
            return None;
        }
        let view = self.entry_view_of(heap, index)?;
        match &view {
            View::Unordered(..) | View::Placed(true, ..) if write => {}
            View::Shader(..) | View::Placed(false, ..) if !write => {}
            _ => return None,
        }
        let resources = self.resources.borrow();
        let Decoded::Image { resource, mips, slices, dim, format, swizzle, .. } = decode(&view, &resources)? else {
            return None;
        };
        let Res::Texture(texture) = resources.get(&resource)? else { return None };
        if let Some((plane, format)) = self.twin_plane(resource, texture, &view) {
            let desc = twin::plane_view(format, mips, swizzle);
            return self.backend.create_texture_view(&plane, &desc).ok().map(Rc::new);
        }
        let (Some(format), Some((first, count))) = (format.or_else(|| info_format(resource)), mips) else {
            return Some(texture.clone());
        };
        // The resolve can bind the stencil plane of a packed depth-stencil resource.
        // Ambient shading reads the depth plane of that same resource and subresource.
        let format = if !write && format == Format::X32Stencil8 {
            Format::D32FloatS8
        } else {
            format
        };
        let (dropped, host_mips) = self.dropped.borrow().get(&resource).copied().unwrap_or((0, 0));
        let desc = ViewDesc {
            format,
            dim,
            mips: super::textures::host_mip_range(first as usize, count as usize, dropped, host_mips),
            slices: slices.map_or((0, usize::MAX), |(a, b)| (a as usize, b as usize)),
            swizzle,
        };
        self.backend.create_texture_view(texture, &desc).ok().map(Rc::new)
    }

    /// Every twin plane there is: its depth texture's key, the plane's index, its texture, and
    /// the texture's width, height and bytes a texel (for traces).
    #[cfg(target_os = "macos")]
    pub(crate) fn twin_planes(&self) -> Vec<TwinPlane<B::Texture>> {
        let depths = self.depths.borrow();
        let mut out = Vec::new();
        for (key, twin) in self.twins.borrow().iter() {
            let (Some(twin), Some((_, desc))) = (twin, depths.get(key)) else { continue };
            let formats = twin::plane_formats(desc.format).unwrap_or(&[]);
            for (i, p) in twin.planes.iter().enumerate() {
                out.push((*key, i, p.texture.clone(), [desc.width, desc.height, formats.get(i).map_or(0, |f| f.1)]));
            }
        }
        out
    }

    /// Every twin's depth texture with its key, the twin's depth plane, and the width, height
    /// and bytes a texel of that plane (for traces).
    #[cfg(target_os = "macos")]
    pub(crate) fn twin_depths(&self) -> Vec<TwinDepth<B::Texture>> {
        let depths = self.depths.borrow();
        let mut out = Vec::new();
        for (key, twin) in self.twins.borrow().iter() {
            let (Some(twin), Some((_, desc))) = (twin, depths.get(key)) else { continue };
            let bytes = twin::plane_formats(desc.format).and_then(|f| f.first()).map_or(0, |f| f.1);
            if let Some(p) = twin.planes.first() {
                out.push((*key, twin.depth.clone(), p.texture.clone(), [desc.width, desc.height, bytes]));
            }
        }
        out
    }

    /// A view of a depth plane: unordered views create a writable twin, and later colour
    /// reads share it. All resource keys backed by one host texture share one plane-aware twin.
    /// Depth-format reads stay on the depth texture. `BAREMETAL_DEPTH_TWINS=0` disables twins.
    fn twin_plane(&self, resource: usize, depth: &Rc<B::Texture>, view: &crate::descriptor::View) -> Option<(Rc<B::Texture>, Format)> {
        use crate::descriptor::View;
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("BAREMETAL_DEPTH_TWINS").is_none_or(|v| v != "0")) {
            return None;
        }
        let (unordered, d): (bool, &[u32]) = match view {
            View::Unordered(_, _, Some(d)) => (true, d),
            View::Shader(_, Some(d)) => (false, d),
            View::Placed(unordered, _, d) => (*unordered, d),
            _ => return None,
        };
        // 2D (4) or 2D array (5) views; an array view's plane comes after its slice range.
        let (mip, plane) = match (d.get(1), unordered) {
            (Some(4), true) => (d[2], d[3]),
            (Some(4), false) => (d[4], d[6]),
            (Some(5), true) => (*d.get(2)?, *d.get(5)?),
            (Some(5), false) => (*d.get(4)?, *d.get(8)?),
            _ => return None,
        };
        if mip != 0 && (unordered || !twin::preserve_view()) {
            return None;
        }
        // Only these view formats can show a plane (the match below), and a view in a depth
        // format still registers its texture as before; checked first, so a colour texture's
        // view (most of a frame's image entries) does not read the title's resource description,
        // which costs tens of microseconds, at every mirror (derz92, on pull request 437).
        let requested = super::descriptors::format(d[0])?;
        if !(requested.is_depth()
            || matches!(
                requested,
                Format::R32Float | Format::R32Uint | Format::R16Unorm | Format::R16Uint | Format::R8Uint
            ))
        {
            return None;
        }
        if !self.depths.borrow().contains_key(&resource) {
            let desc = texture_info_of(resource)?.desc()?;
            self.register_depth(resource, depth, &desc);
        }
        let desc = self.depths.borrow().get(&resource)?.1;
        let physical = twin::plane_formats(desc.format)?.get(plane as usize)?.0;
        let format = match (physical, requested) {
            (Format::R32Float, Format::R32Float | Format::R32Uint)
            | (Format::R16Unorm, Format::R16Unorm | Format::R16Uint)
            | (Format::R8Uint, Format::R8Uint) => requested,
            // The console's 16-bit depth with stencil is held as host float depth.
            (Format::R32Float, Format::R16Unorm) => Format::R32Float,
            _ => return None,
        };
        let known = self.twins.borrow().values().flatten().find(|t| Rc::ptr_eq(&t.depth, depth)).cloned();
        let twin = if let Some(twin) = known {
            twin
        } else {
            if !unordered || self.twins.borrow().contains_key(&resource) {
                return None;
            }
            let made = match Twin::new(&self.backend, depth, &desc) {
                Ok(t) => {
                    tracing::info!(format = ?desc.format, width = desc.width, height = desc.height, planes = t.planes.len(), mips = desc.mips, layers = desc.depth_or_layers, "a writable twin for a depth texture");
                    Rc::new(t)
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?desc, "no writable twin for a depth texture: its unordered writes are lost");
                    self.twins.borrow_mut().insert(resource, None);
                    return None;
                }
            };
            // Colour reads mirrored before the first UAV must now follow the twin too,
            // including resource aliases that share this host texture and bindless SRVs
            // outside any bound table (#230).
            for (&key, res) in self.resources.borrow().iter() {
                if matches!(res, Res::Texture(t) if Rc::ptr_eq(t, depth)) {
                    self.resources_changed(key);
                    self.twin_remirror.borrow_mut().push(key);
                }
            }
            made
        };
        let texture = twin.planes.get(plane as usize)?.texture.clone();
        self.twins.borrow_mut().insert(resource, Some(twin));
        self.twins_version.set(self.twins_version.get().wrapping_add(1));
        Some((texture, format))
    }

    fn flush_twin_remirror(&self) {
        if self.twin_remirror.borrow().is_empty() {
            return;
        }
        let keys = std::mem::take(&mut *self.twin_remirror.borrow_mut());
        for key in keys {
            if matches!(self.resources.borrow().get(&key), Some(Res::Texture(_))) {
                self.remirror_shown(key);
            }
        }
    }

    /// Draws and clears dropped so far because none of their targets has a host texture.
    pub fn no_targets(&self) -> u64 {
        self.no_targets.get()
    }

    /// Draws and dispatches dropped so far because they read a root parameter never set.
    pub fn unset_roots(&self) -> u64 {
        self.unset_roots.get()
    }

    /// Commands dropped so far because they name title memory outside every mapped pool.
    pub fn unmapped(&self) -> u64 {
        self.unmapped.get()
    }

    /// With `BAREMETAL_TRACE_TARGETS=1`: the `n` kinds of commands dropped most often at unmapped
    /// title memory so far (kind and error text, with their counts), and how many kinds there are.
    pub fn unmapped_kinds(&self, n: usize) -> (usize, Vec<(u64, String)>) {
        let kinds = self.unmapped_kinds.borrow();
        let mut top: Vec<(u64, String)> = kinds.iter().map(|(k, &c)| (c, k.clone())).collect();
        top.sort_unstable_by(|a, b| b.cmp(a));
        top.truncate(n);
        (kinds.len(), top)
    }

    /// Commands dropped so far because the host could not prepare them (not an unset root
    /// parameter, not unmapped memory).
    pub fn failed(&self) -> u64 {
        self.failed.get()
    }

    /// Passes handed to the backend so far (compute, render and blit; a clear is a render pass).
    pub fn passes(&self) -> u64 {
        self.passes.get()
    }

    /// Buffer heap entries promoted lazily to `texture_buffer` views so far.
    pub fn typed_views(&self) -> u64 {
        self.typed_views.get()
    }

    /// Resource heaps the title made (the host's own contract heap apart).
    pub fn resource_heaps(&self) -> usize {
        self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource).count()
    }

    /// Buffer heap entries across all resource heaps that currently hold a live `texture_buffer`
    /// view (overwriting an entry with `write_buffer` / `write_texture` or `clear_entry` drops it).
    pub fn live_typed_views(&self) -> usize {
        self.heaps
            .borrow()
            .iter()
            .map(|h| self.backend.heap_typed_views(&h.heap))
            .sum()
    }

    /// The table the pool observer keeps current; register it as (or call it from) the observer.
    pub fn memory(&self) -> Arc<PoolTable> {
        self.memory.clone()
    }

    /// The buffer and pool-mapping address of `[addr, addr + len)` of title memory.
    /// Outside every pool, a buffer in the host's own memory that holds the whole range.
    pub fn resolve(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        crate::native::freed::check(addr, len, "resolve");
        self.forget_released();
        match self.memory.resolve(addr, len) {
            Some((pool, ptr)) => Ok((self.pool_buf_at(pool.id, pool.base, pool.len, ptr, len)?, ptr)),
            None => self.own_buffer(addr, len)
                .map_or_else(|| self.span(addr, len).map(|(buf, ptr, _)| (buf, ptr)), Ok),
        }
    }

    /// Translate a guest buffer barrier interval `[guest_start, guest_end)` into the backend's
    /// GPU virtual address space (`MTLBuffer.gpuAddress()`), matching `compute_hazards::Wave`.
    /// Fails closed (`None`) on unmapped, empty, straddling, or zero-GPU-VA ranges so callers
    /// degrade safely to wildcard `BarrierBefore::TitleBuffers`.
    fn resolve_barrier_target_gpu_interval(
        &self,
        guest_start: u64,
        guest_end: u64,
    ) -> Option<(u64, u64)> {
        let len = guest_end.checked_sub(guest_start)?;
        if len == 0 {
            return None;
        }
        let (buf, ptr) = if self.fast_buffers
            && let Ok(Some(hit)) = self.resolve_pool_cached(guest_start, len)
        {
            hit
        } else if let Some((pool, ptr)) = self.memory.resolve(guest_start, len) {
            let buf = self
                .pool_buf_at(pool.id, pool.base, pool.len, ptr, len)
                .ok()?;
            (buf, ptr)
        } else if let Some(hit) = self.own_buffer(guest_start, len) {
            hit
        } else {
            return None;
        };
        let gpu_start = self.backend.gpu_address(&buf, ptr);
        if gpu_start == 0 {
            return None;
        }
        let gpu_end = gpu_start.checked_add(len)?;
        Some((gpu_start, gpu_end))
    }

    /// [`Self::resolve`] for a heap entry: also the span the view is shown through, if it is
    /// (its key and the buffer's version), for [`Self::refresh_spans`], and the host-memory buffer
    /// key if it resolved through [`Self::own_buffer`].
    fn resolve_view(&self, addr: u64, len: u64) -> Result<ResolvedView<B::Buffer>, PrepError> {
        self.forget_released();
        if self.fast_buffers && let Some((buf, ptr)) = self.resolve_pool_cached(addr, len)? {
            return Ok(ResolvedView { buf, ptr, span: None, own: None });
        }
        match self.memory.resolve(addr, len) {
            Some((pool, ptr)) => Ok(ResolvedView {
                buf: self.pool_buf_at(pool.id, pool.base, pool.len, ptr, len)?,
                ptr,
                span: None,
                own: None,
            }),
            None => match self.own_buffer_key(addr, len) {
                Some((buf, ptr, key)) => Ok(ResolvedView { buf, ptr, span: None, own: Some(key) }),
                None => self.span(addr, len).map(|(buf, ptr, at)| ResolvedView {
                    buf,
                    ptr,
                    span: Some(at),
                    own: None,
                }),
            },
        }
    }

    /// The usual buffer view fits one mapping. Reuse its pool wrap without a mutex or hash
    /// lookup; otherwise binary-search the existing immutable, generation-tagged snapshot.
    fn resolve_pool_cached(&self, addr: u64, len: u64) -> Result<Option<ResolvedBuffer<B::Buffer>>, String> {
        Ok(self.resolve_pool_followed(addr, len)?.map(|(buf, ptr, _)| (buf, ptr)))
    }

    /// [`Self::resolve_pool_cached`], with the signature of the title's mappings under the view
    /// ([`Self::alias_signature`]) for [`Self::follow_title_pages`]: the one mapping's, kept with
    /// the mapping, where the view's pages are all in it (one walk of the pool table a mapping
    /// and pool-table generation, not one a view). `None` with `BAREMETAL_FOLLOW_POOL_VIEWS=0`.
    fn resolve_pool_followed(&self, addr: u64, len: u64) -> Result<Option<FollowedBuffer<B::Buffer>>, String> {
        let Some(end) = addr.checked_add(len.max(1)) else { return Ok(None) };
        let generation = self.memory.generation();
        let fits = |m: &Mapping| m.at <= addr && end <= m.at.saturating_add(m.len);
        // The signature of a view `m` holds: `m`'s own where the view's pages are all in `m`.
        let signature = |m: &Mapping, of_mapping: Option<u64>| {
            if !self.follow_pool_views { return None; }
            match Self::alias_range(addr, len) {
                Some((base, end)) if m.at <= base && end <= m.at.saturating_add(m.len) => of_mapping,
                _ => self.alias_signature(addr, len),
            }
        };
        // The reference remembers one mapping; a ring heap's views alternate over a few pools.
        let ways = if self.dense_entries { POOL_WAYS } else { 1 };
        let mut matched_way: Option<(usize, Mapping, Option<u64>)> = None;
        {
            let mut last = self.last_pool.borrow_mut();
            if last.generation == generation {
                for i in 0..ways {
                    if let Some((m, buf, buf_start, buf_end, sig)) = &last.hits[i]
                        && fits(m)
                    {
                        let ptr_u = m.base + m.offset as usize + (addr - m.at) as usize;
                        let need_end = ptr_u.saturating_add(len.max(1) as usize);
                        if ptr_u >= *buf_start && need_end <= *buf_end {
                            let found = (buf.clone(), ptr_u as *const u8, signature(m, *sig));
                            if i != 0 { last.hits.swap(0, i); }
                            #[cfg(target_os = "macos")]
                            if self.trace_mirrors { frame_time::count(Metric::PoolLast, 1); }
                            return Ok(Some(found));
                        }
                        if self.pool_chunks.enabled() {
                            matched_way = Some((i, *m, *sig));
                            break;
                        }
                    }
                }
            }
        }
        if let Some((way, m, of_mapping)) = matched_way {
            let off = (m.offset + (addr - m.at)) as usize;
            let (buf, buf_start, buf_end) = self.pool_buffer_span(m.pool, m.base, m.pool_len as usize, off, len as usize)?;
            let mut last = self.last_pool.borrow_mut();
            if last.generation == generation {
                last.hits[way] = Some((m, buf.clone(), buf_start, buf_end, of_mapping));
                if way != 0 { last.hits.swap(0, way); }
            }
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::PoolLast, 1); }
            return Ok(Some((buf, (m.base + off) as *const u8, signature(&m, of_mapping))));
        }
        // One lookup in the pool table, not a snapshot of all of it (`mapping_list`): streaming
        // changes the table between draws, and a snapshot made again per change cost about a
        // fifth of the remirror time in the world (#537). `generation` was read before the
        // lookup, so a change after it only makes the hit below stale, never wrong.
        let Some(m) = self.memory.mapping_at(addr) else { return Ok(None) };
        if !fits(&m) { return Ok(None); } // multi-mapping runs/spans use the established resolver
        let off = (m.offset + (addr - m.at)) as usize;
        let (buf, buf_start, buf_end) = self.pool_buffer_span(m.pool, m.base, m.pool_len as usize, off, len as usize)?;
        let ptr = (m.base + off) as *const u8;
        let of_mapping = self.pool_mapping_signature(&m, generation);
        let mut last = self.last_pool.borrow_mut();
        if last.generation != generation {
            *last = PoolHits { generation, hits: Default::default() };
        }
        super::pool_chunks::PoolChunks::record_pool_hit(&mut last.hits, ways, (m, buf.clone(), buf_start, buf_end, of_mapping));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::PoolSearch, 1); }
        Ok(Some((buf, ptr, signature(&m, of_mapping))))
    }

    /// Marks a memory-dependent slot stamp stale (`memory = u64::MAX`) while preserving
    /// `is_direct_pool()` so `follow_title_pages()` and remirror paths both re-mirror it even
    /// when `mem_dep_floor` stays put across selective `pool_changed` remaps.
    #[inline]
    fn invalidate_mem_stamp(mirrored: &mut super::entries::Entries<MirrorStamp>, index: usize) -> bool {
        if let Some(stamp) = mirrored.get(&index)
            && !stamp.fixed_null()
            && !stamp.memory_independent()
            && stamp.memory != u64::MAX
        {
            let had_resource = stamp.resources().is_some();
            let mut stale = stamp.clone();
            stale.memory = u64::MAX;
            mirrored.insert(index, stale);
            return had_resource;
        }
        false
    }

    /// Brings what heap entries show of title memory up to the pool table, once per change of it
    /// (every submission starts here; nothing changed is one comparison). A heap entry is written
    /// when the title writes its record or a bound table is checked, but a shader also loads
    /// entries no table binds (the culling shaders' scene buffer), and the title maps pages into
    /// such a view's range long after it wrote the record. So when the table changed:
    /// - each span's layout is compared with the range as it is mapped now, and the entries that
    ///   show a span whose layout changed, or a buffer since replaced, are mirrored again (which
    ///   makes the span again, [`Self::span`]);
    /// - entries left with the null view because their memory was not mapped are tried again;
    /// - a span no entry was written for again is dropped, and replaced buffers past
    ///   [`SPAN_GRACE`] are let go.
    fn refresh_spans(&self) {
        let generation = self.memory.generation();
        let made = self.spans_made.get();
        let own = self.own_made.get();
        let now = self.submissions.get();
        let retired_ready = self
            .retired_spans
            .borrow()
            .front()
            .is_some_and(|&(at, mark, _)| span_may_go(at, mark, now, |m| self.backend.work_done(m)));
        let needs_prune = self.span_prune
            && self.last_prune_spans_made.get() != made
            && self.spans.borrow().len() > IDLE_SPANS;
        if self.last_refresh_spans.get() == (generation, made)
            && self.last_refresh_own.get() == own
            && !retired_ready
            && !needs_prune
        {
            return;
        }
        #[cfg(target_os = "macos")]
        let _refresh = Timer::new(Metric::RefreshSpans);
        self.last_refresh_spans.set((generation, made));
        self.last_refresh_own.set(own);
        {
            let mut retired = self.retired_spans.borrow_mut();
            // Marks only grow, so the oldest goes first.
            while retired.front().is_some_and(|&(at, mark, _)| span_may_go(at, mark, now, |m| self.backend.work_done(m))) {
                retired.pop_front();
            }
            // What the count alone would have let go here while work that may read it is queued.
            if let Some(&(at, Some(_), _)) = retired.front()
                && at + SPAN_GRACE <= now
            {
                static LATE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let n = LATE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    tracing::info!(
                        submissions = now - at,
                        kept = retired.len(),
                        times = n,
                        "a replaced span buffer outlives the 64-submission count: work submitted before it has not finished"
                    );
                }
            }
        }
        let since = self.span_generation.replace(generation);
        // Only `spans_made` (or prune) moved: no pool remap — unless own buffers appeared.
        if since == generation && self.own_seen.get() == own {
            if needs_prune {
                let pruned = self.prune_idle_spans(now);
                self.last_prune_spans_made.set(made);
                if pruned > 0 {
                    self.forget_stale_spans();
                }
            }
            return;
        }
        let pool_changed = (since < generation)
            .then(|| self.memory.changed_since(since))
            .flatten();
        let own = self.own_made.get();
        let own_same = self.own_seen.replace(own) == own;
        // Empty change log: nothing remapped — skip covering() scans and unmapped retries.
        let no_remap = own_same && matches!(&pool_changed, Some(c) if c.is_empty());
        enum PoolChanged<'a> {
            All,
            Empty,
            Ranges(&'a [(usize, usize)], u64, u64),
        }
        let pool_state = if no_remap {
            PoolChanged::Empty
        } else {
            match pool_changed.as_deref() {
                None => PoolChanged::All,
                Some([]) => PoolChanged::Empty,
                Some(c) => PoolChanged::Ranges(c, c[0].0 as u64, c[c.len() - 1].1 as u64),
            }
        };
        let pool_touched = |&(addr, len): &(u64, u64)| -> bool {
            match pool_state {
                PoolChanged::Empty => false,
                PoolChanged::All => true,
                PoolChanged::Ranges(c, c_min, c_max) => {
                    const PAGE: u64 = 1 << 16;
                    let a = addr & !(PAGE - 1);
                    let b = addr.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1);
                    if b <= c_min || a >= c_max {
                        return false;
                    }
                    if c.len() == 1 {
                        return true;
                    }
                    let a_usize = a as usize;
                    let i = c.partition_point(|&(_, end)| end <= a_usize);
                    c.get(i).is_some_and(|&(start, _)| (start as u64) < b)
                }
            }
        };
        let mut stale = std::mem::take(&mut *self.stale_spans_scratch.borrow_mut());
        stale.clear();
        // `no_remap`: generation-only bump — leave floor + validation stamps alone (O(1)) and
        // carry forward `entry_cache`, `last_pool`, and `direct_pool_mru` so generation-only pool
        // creates don't wipe cached buffers, pool hits, or VA->GPU deltas.
        if no_remap {
            let floor = self.mem_dep_floor.get();
            let freed_views = crate::descriptor::freed_views();
            let mut ec = self.entry_cache.borrow_mut();
            if ec.generation >= floor && ec.generation < generation && ec.freed_views == freed_views {
                ec.generation = generation;
            }
            drop(ec);
            let mut lp = self.last_pool.borrow_mut();
            if lp.generation == since {
                lp.generation = generation;
            }
            drop(lp);
            self.direct_pool_mru.borrow_mut().carry_forward(since, generation);
        } else {
            // Selective `pool_changed` with `follow_pool_views`: evict only overlapping mem_dep
            // cache entries and mark only overlapping title_view stamps stale, leaving
            // `mem_dep_floor` and surviving `c.memory` untouched.
            let selective = own_same && pool_changed.is_some() && self.follow_pool_views;
            self.revalidate_memory_cache(generation, own_same, !selective, pool_touched);
            for (&k, s) in self.spans.borrow_mut().iter_mut() {
                if s.generation != generation {
                    if !pool_touched(&(k.0 as u64, k.1 as u64))
                        || self.memory.covering(k.0, k.0 + k.1) == s.layout
                    {
                        s.generation = generation;
                    } else {
                        stale.push(k);
                    }
                }
            }
            // Selective pool_changed remaps do not raise `mem_dep_floor`: `follow_title_pages()`
            // runs right after `refresh_spans()` in `execute()` and selectively invalidates +
            // re-mirrors only `TitleViews` whose backing pages actually moved (avoiding a duplicate
            // `views.near_overlapping` scan and 64 KiB over-invalidation here).
            if selective {
                let freed_views = crate::descriptor::freed_views();
                let mut ec = self.entry_cache.borrow_mut();
                if ec.generation == since
                    && ec.freed_views == freed_views
                    && ec.map.len() <= 16_384
                {
                    if ec.map.is_empty() {
                        ec.reset_hull();
                    } else {
                        let disjoint = match pool_state {
                            PoolChanged::Empty => true,
                            PoolChanged::Ranges(_, c_min, c_max) => ec.is_disjoint(c_min, c_max),
                            PoolChanged::All => false,
                        };
                        if !disjoint {
                            #[cfg(test)]
                            {
                                ec.retain_walks += 1;
                            }
                            ec.map.retain(|_, h| !pool_touched(&(h.addr, u64::from(h.size))));
                            if ec.map.is_empty() {
                                ec.reset_hull();
                            }
                        }
                    }
                    ec.generation = generation;
                }
                drop(ec);
                let mut lp = self.last_pool.borrow_mut();
                if lp.generation == since {
                    for hit in &mut lp.hits {
                        if let Some((m, ..)) = hit.as_ref()
                            && pool_touched(&(m.at, m.len))
                        {
                            *hit = None;
                        }
                    }
                    lp.generation = generation;
                }
                drop(lp);
                self.direct_pool_mru
                    .borrow_mut()
                    .revalidate_selective(since, generation, pool_touched);
                #[cfg(target_os = "macos")]
                self.direct_typed_cache
                    .borrow_mut()
                    .evict_overlapping(pool_touched);
                self.typed_content_cache
                    .borrow_mut()
                    .evict_overlapping(pool_touched);
                for heap in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
                    let mut g = heap.guest.borrow_mut();
                    if g.has_promoted() {
                        g.evict_promoted_overlapping(pool_touched);
                    }
                }
            } else {
                self.mem_dep_floor.set(generation);
                self.direct_pool_mru.borrow_mut().clear();
                #[cfg(target_os = "macos")]
                self.direct_typed_cache.borrow_mut().clear();
                self.typed_content_cache.borrow_mut().clear();
                for heap in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
                    let mut g = heap.guest.borrow_mut();
                    if g.has_promoted() {
                        g.clear_promoted();
                    }
                }
            }
        }
        // Null-view retries only where mappings over the range changed (or own buffers appeared).
        let touched = |range: &(u64, u64)| !own_same || pool_touched(range);
        let replaced = self.spans_replaced.get();
        let look = !stale.is_empty() || self.spans_looked.replace(replaced) != replaced;
        let versions: CacheMap<(usize, usize), u64> = if look {
            self.spans
                .borrow()
                .iter()
                .filter(|(_, s)| stale.is_empty() || s.generation == generation)
                .map(|(&k, s)| (k, s.version))
                .collect()
        } else {
            CacheMap::default()
        };
        #[cfg(test)]
        if look { SPANNED_LOOKS.with(|n| n.set(n.get() + 1)); }
        // Skip heap clone when neither spanned looks nor unmapped retries can fire.
        let need_heaps = look
            || (!no_remap
                && self
                    .heaps
                    .borrow()
                    .iter()
                    .any(|h| h.kind == HeapKind::Resource && !h.unmapped.borrow().is_empty()));
        let mut again = 0usize;
        if need_heaps {
            let mut heaps = std::mem::take(&mut *self.refresh_heaps_scratch.borrow_mut());
            heaps.clear();
            heaps.extend(self.heaps.borrow().iter().cloned());
            let mut entries: Vec<usize> = Vec::new();
            for heap in heaps.iter().filter(|h| h.kind == HeapKind::Resource) {
                entries.clear();
                if look {
                    heap.spanned.borrow_mut().collect_stale(&versions, &mut entries);
                }
                if !no_remap {
                    let unmapped = heap.unmapped.borrow();
                    if !unmapped.is_empty() {
                        entries.extend(unmapped.iter().filter(|(_, r)| touched(r)).map(|(&i, _)| i));
                    }
                }
                #[cfg(test)]
                SPAN_REFRESH_TRIED.with(|n| n.set(n.get() + entries.len() as u64));
                if entries.is_empty() {
                    continue;
                }
                if entries.len() > 1 {
                    entries.sort_unstable();
                    entries.dedup();
                }
                let step = Self::step(heap.kind);
                for &index in &entries {
                    again += 1;
                    if Self::invalidate_mem_stamp(&mut heap.mirrored.borrow_mut(), index) {
                        self.bump_image_mirrored_ver();
                    }
                    if let Err(e) = self.mirror(heap.start + index as u64 * step) {
                        tracing::debug!(error = %e, index, "a heap entry was not mirrored when title memory changed");
                    }
                }
            }
            heaps.clear();
            *self.refresh_heaps_scratch.borrow_mut() = heaps;
        }
        let mut spans = self.spans.borrow_mut();
        let mut dropped = 0usize;
        let same_gen = self.memory.generation() == generation;
        for k in &stale {
            if spans.get(k).is_some_and(|s| {
                s.generation < generation
                    && (same_gen || self.memory.covering(k.0, k.0 + k.1) != s.layout)
            }) && let Some(old) = spans.remove(k)
            {
                dropped += 1;
                self.retired_spans.borrow_mut().push_back((now, self.backend.work_mark(), old.buf));
            }
        }
        if !stale.is_empty() {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                tracing::info!(
                    remapped = stale.len(),
                    entries = again,
                    dropped,
                    spans = spans.len(),
                    kept = self.retired_spans.borrow().len(),
                    times = n,
                    "title ranges shown through buffers of their own were mapped differently: their heap entries are written again"
                );
            }
        }
        drop(spans);
        stale.clear();
        *self.stale_spans_scratch.borrow_mut() = stale;
        let made_now = self.spans_made.get();
        let pruned = if self.span_prune
            && self.last_prune_spans_made.get() != made_now
            && self.spans.borrow().len() > IDLE_SPANS
        {
            let n = self.prune_idle_spans(now);
            self.last_prune_spans_made.set(made_now);
            n
        } else {
            0
        };
        if dropped > 0 || pruned > 0 {
            self.forget_stale_spans();
        }
    }

    /// The buffer and address of `[addr, addr + len)` where no single run of one pool shows it:
    /// a title maps 64 KiB physical pages into its reservations in any order and makes buffer
    /// views across them (the scene buffer its culling shaders take from the resource heap is
    /// one view of 174 MiB over a whole arena). The range's pages, as they are mapped now, are
    /// shown side by side in an alias of their own, which one buffer wraps; pages the title has
    /// not mapped read as zeros. The alias is made again when the title maps the range
    /// differently. `addr` itself must be mapped: a view of nothing stays unmapped.
    ///
    /// A buffer whose range was remapped is replaced here; the heap entries that still show the
    /// old one are found and written again by [`Self::refresh_spans`] before the next submission.
    /// Also returns the span's key and the buffer's version.
    fn span(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8, SpanRef), PrepError> {
        const PAGE: usize = 1 << 16;
        let unmapped = || PrepError::not_mapped(addr, len);
        let (Ok(a), Ok(n)) = (usize::try_from(addr), usize::try_from(len.max(1))) else {
            return Err(unmapped());
        };
        let Some(last) = a.checked_add(n).and_then(|e| e.checked_add(PAGE - 1)) else {
            return Err(unmapped());
        };
        let generation = self.memory.generation();
        let mut spans = self.spans.borrow_mut();
        // A span made for a longer view (the arena's) serves the views inside it.
        let holder = spans
            .iter()
            .find(|(k, _)| k.0 <= a && a + n <= k.0 + k.1)
            .map(|(&k, _)| k);
        let (start, size) = holder.unwrap_or((a & !(PAGE - 1), (last & !(PAGE - 1)) - (a & !(PAGE - 1))));
        if size > SPAN_LIMIT {
            return Err(unmapped());
        }
        if let Some(s) = spans.get_mut(&(start, size))
            && self.mem_dep_current(s.generation, generation)
        {
            s.used = self.submissions.get();
            return Ok((s.buf.clone(), s.base.wrapping_add(a - start).cast_const(), ((start, size), s.version)));
        }
        let layout = self.memory.covering(start, start + size);
        // Spans implement the pool-offset contract's whole 64 KiB title pages. A smaller
        // mapping is not one of those pages: heap views may still use a direct title wrap,
        // but a gap in that wrap must leave the whole view null, not become a partial span.
        // Pool bases need only be host-page aligned; their absolute addresses are not title VAs.
        if layout.iter().any(|&(at, n, ..)| !(at - start).is_multiple_of(PAGE) || !n.is_multiple_of(PAGE)) {
            return Err(unmapped());
        }
        if !layout.iter().any(|&(at, n, ..)| at <= a && a < at + n) {
            return Err(unmapped());
        }
        if let Some(s) = spans.get_mut(&(start, size))
            && s.layout == layout
        {
            s.generation = generation;
            s.used = self.submissions.get();
            return Ok((s.buf.clone(), s.base.wrapping_add(a - start).cast_const(), ((start, size), s.version)));
        }
        let pieces: Vec<(usize, *mut u8, usize)> =
            layout.iter().map(|&(at, n, _, from)| (at - start, from as *mut u8, n)).collect();
        // A backend without such buffers leaves the range as unreachable as it was (the command
        // is dropped and counted with the unmapped ones).
        let (buf, base) = self.backend.wrap_title_span(size, &pieces).map_err(|e| {
            tracing::debug!(error = %e, "no buffer over a title range of several pool runs");
            unmapped()
        })?;
        let buf = Rc::new(buf);
        let mapped: usize = layout.iter().map(|p| p.1).sum();
        let mut pools: Vec<usize> = layout.iter().map(|p| p.2).collect();
        pools.sort_unstable();
        pools.dedup();
        let made = self.spans_made.get() + 1;
        self.spans_made.set(made);
        if made <= 64 || made.is_power_of_two() {
            tracing::info!(
                start = format!("{start:#x}"),
                size = format!("{size:#x}"),
                mapped = format!("{mapped:#x}"),
                pieces = pieces.len(),
                pools = pools.len(),
                made,
                "a title range over several pool runs is shown through a buffer of its own"
            );
        }
        if let Some(old) = spans.insert((start, size), Span { buf: buf.clone(), base, layout, generation, version: made, used: self.submissions.get() }) {
            self.spans_replaced.set(self.spans_replaced.get() + 1);
            self.retired_spans.borrow_mut().push_back((self.submissions.get(), self.backend.work_mark(), old.buf));
        }
        Ok((buf, base.wrapping_add(a - start).cast_const(), ((start, size), made)))
    }



    /// As [`Self::resolve`], falling back to [`Self::title_alias`] when `[addr, addr + len)` is
    /// mapped without gaps across non-adjacent pool pages or multiple pools.
    pub fn resolve_or_alias(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        let len_eff = len.max(1);
        crate::native::freed::check(addr, len_eff, "resolve");
        let generation = self.memory.generation();
        if self.release_generation.get() == generation
            && let Some(hit) = self.span_mru.borrow().lookup(addr, len_eff, generation)
        {
            return Ok(hit);
        }
        let (buf, ptr) = self.resolve(addr, len).or_else(|e| {
            self.title_alias(addr, len)
                .map(|(b, p, _)| (b, p))
                .ok_or(e)
        })?;
        if let Some(m) = self.memory.mapping_at(addr)
            && addr.checked_add(len_eff).is_some_and(|end| end <= m.at.saturating_add(m.len))
        {
            let offset_in_run = (addr - m.at) as usize;
            let ptr_base = (ptr as usize).wrapping_sub(offset_in_run);
            self.span_mru.borrow_mut().insert(
                m.at,
                m.at.saturating_add(m.len),
                ptr_base,
                buf.clone(),
                self.memory.generation(),
            );
        }
        Ok((buf, ptr))
    }

    /// Pays on the CPU the value writes of lists that will never reach the GPU (their queue has
    /// no backend queue): as for a submission that never committed ([`Self::execute`]), no GPU
    /// work of theirs is in flight, and a waiter on one has no other way to go on (#80, #532).
    pub fn pay_fills_on_cpu(&self, lists: &[&NativeList<B>]) -> usize {
        let mut paid = 0usize;
        let trailing = super::value_writes::materialize_value_writes(lists);
        for c in lists.iter().flat_map(|l| &l.cmds).chain(&trailing) {
            let Cmd::Fill { dst, len, value } = c else { continue };
            match self.resolve_or_alias(*dst, *len as u64) {
                Ok((_, ptr)) => {
                    // SAFETY: the range lies inside a mapped pool's title memory: it resolved.
                    unsafe { std::ptr::write_bytes(ptr.cast_mut(), *value, *len) };
                    #[cfg(target_os = "macos")]
                    super::note_texture_write(*dst as usize, *len);
                    paid += 1;
                }
                Err(e) => lost_fill(c, &e),
            }
        }
        if paid > 0 {
            std::sync::atomic::fence(Ordering::Release);
        }
        paid
    }

    /// Resolves the mapped prefix of `[addr, addr + len)` for a hardware vertex or index buffer
    /// view: uses the pool buffer directly when all mapped pages of the view follow linearly in one
    /// pool, wraps the title's own virtual pages via [`Self::title_alias`] when the mapped prefix
    /// spans descending or scattered pool pages (even if a reserved buffer's `SizeInBytes` extends
    /// past its mapped tail), and falls back to [`Self::own_buffer`] outside every pool.
    /// Generation-stamped MRU front-end for [`Self::resolve_span`] on hot VB/IB lookups.
    fn resolve_span_fast(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        let len = len.max(1);
        crate::native::freed::check(addr, len, "resolve");
        let generation = self.memory.generation();
        if self.release_generation.get() == generation
            && let Some(hit) = self.span_mru.borrow().lookup(addr, len, generation)
        {
            return Ok(hit);
        }
        let (buf, ptr) = self.resolve_span(addr, len)?;
        if let Some(m) = self.memory.mapping_at(addr)
            && addr.checked_add(len).is_some_and(|end| end <= m.at.saturating_add(m.len))
        {
            let offset_in_run = (addr - m.at) as usize;
            let ptr_base = (ptr as usize).wrapping_sub(offset_in_run);
            self.span_mru.borrow_mut().insert(
                m.at,
                m.at.saturating_add(m.len),
                ptr_base,
                buf.clone(),
                self.memory.generation(),
            );
        }
        Ok((buf, ptr))
    }

    /// SubArgCache front-end over [`Self::resolve_span_fast`] for VB/IB `(addr, size)`: checks the
    /// 8-entry single-pool linear run MRU first (starting at `run_mru_last` so consecutive draws in
    /// the same geometry pool hit in 1 check with zero `RefCell` borrows or evictions), then the
    /// 8-entry exact-span ring for alias/own buffers.
    #[inline]
    fn resolve_span_cached(
        &self,
        address: u64,
        size: u32,
        cache: &mut Option<&mut SubArgCache<B>>,
    ) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        let mem_gen = self.memory.generation();
        let replaced = self.spans_replaced.get();
        self.resolve_span_cached_at(address, size, mem_gen, replaced, cache)
    }

    #[inline]
    fn resolve_span_cached_at(
        &self,
        address: u64,
        size: u32,
        mem_gen: u64,
        replaced: u64,
        cache: &mut Option<&mut SubArgCache<B>>,
    ) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        let len_eff = u64::from(size).max(1);
        let rel_ok = self.release_generation.get() == mem_gen;
        if let Some(c) = cache.as_deref_mut() {
            if rel_ok && let Some(end) = address.checked_add(len_eff) {
                let last = (c.run_mru_last as usize) & 7;
                if let Some((g, r, va_start, va_end, buf, ptr_base)) = &c.run_mru[last]
                    && *g == mem_gen
                    && *r == replaced
                    && address >= *va_start
                    && end <= *va_end
                {
                    crate::native::freed::check(address, len_eff, "resolve");
                    let ptr = ptr_base.wrapping_add((address - *va_start) as usize) as *const u8;
                    return Ok((buf.clone(), ptr));
                }
                for (idx, e) in c.run_mru.iter().enumerate() {
                    if idx == last {
                        continue;
                    }
                    if let Some((g, r, va_start, va_end, buf, ptr_base)) = e
                        && *g == mem_gen
                        && *r == replaced
                        && address >= *va_start
                        && end <= *va_end
                    {
                        crate::native::freed::check(address, len_eff, "resolve");
                        let ptr = ptr_base.wrapping_add((address - *va_start) as usize) as *const u8;
                        let out = buf.clone();
                        c.run_mru_last = idx as u8;
                        return Ok((out, ptr));
                    }
                }
            }
            for e in &c.span_mru {
                if let Some((g, r, a, s, buf, ptr)) = e
                    && *g == mem_gen
                    && *r == replaced
                    && *a == address
                    && *s == size
                {
                    return Ok((buf.clone(), *ptr));
                }
            }
        }
        let (buf, ptr) = self.resolve_span_fast(address, u64::from(size))?;
        if let Some(c) = cache.as_deref_mut() {
            let post_gen = self.memory.generation();
            let post_replaced = self.spans_replaced.get();
            if self.release_generation.get() == post_gen
                && let Some(m) = self.memory.mapping_at(address)
                && address
                    .checked_add(len_eff)
                    .is_some_and(|end| end <= m.at.saturating_add(m.len))
            {
                let va_start = m.at;
                let va_end = m.at.saturating_add(m.len);
                let ptr_base = (ptr as usize).wrapping_sub((address - va_start) as usize);
                if let Some(pos) = c.run_mru.iter().position(|e| {
                    e.as_ref().is_some_and(|(g, r, s, e_end, _, _)| {
                        *g == post_gen && *r == post_replaced && *s == va_start && *e_end == va_end
                    })
                }) {
                    c.run_mru[pos] =
                        Some((post_gen, post_replaced, va_start, va_end, buf.clone(), ptr_base));
                    c.run_mru_last = pos as u8;
                } else {
                    let i = (c.run_mru_cursor as usize) & 7;
                    c.run_mru[i] =
                        Some((post_gen, post_replaced, va_start, va_end, buf.clone(), ptr_base));
                    c.run_mru_cursor = c.run_mru_cursor.wrapping_add(1);
                    c.run_mru_last = i as u8;
                }
            } else {
                let i = (c.span_mru_cursor as usize) & 7;
                c.span_mru[i] = Some((post_gen, post_replaced, address, size, buf.clone(), ptr));
                c.span_mru_cursor = c.span_mru_cursor.wrapping_add(1);
            }
        }
        Ok((buf, ptr))
    }

    /// `Root::View` resolve via 4-entry MRU `(gen, spans_replaced, base, run_len, buf, base_ptr)`.
    #[inline]
    fn resolve_root_view(&self, addr: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        const LEN: u64 = 1;
        let mem_gen = self.memory.generation();
        let replaced = self.spans_replaced.get();
        {
            let mru = self.root_view_mru.borrow();
            for e in mru.iter() {
                if let Some((g, sr, base, run_len, buf, base_ptr)) = e
                    && *g == mem_gen
                    && *sr == replaced
                    && addr >= *base
                    && addr
                        .checked_add(LEN)
                        .is_some_and(|end| end <= base.saturating_add(*run_len))
                {
                    let ptr =
                        (*base_ptr as usize).wrapping_add((addr - *base) as usize) as *const u8;
                    return Ok((buf.clone(), ptr));
                }
            }
        }
        let (buf, ptr) = self.resolve(addr, LEN)?;
        let mem_gen = self.memory.generation();
        let replaced = self.spans_replaced.get();
        if let Some(m) = self.memory.mapping_at(addr) {
            let run_end = m.at.saturating_add(m.len);
            if addr.checked_add(LEN).is_some_and(|end| end <= run_end) {
                let offset_in_run = (addr - m.at) as usize;
                let ptr_base = (ptr as usize).wrapping_sub(offset_in_run) as *const u8;
                let mut mru = self.root_view_mru.borrow_mut();
                let i = (self.root_view_mru_cursor.get() as usize) & 3;
                mru[i] = Some((mem_gen, replaced, m.at, m.len, buf.clone(), ptr_base));
                self.root_view_mru_cursor
                    .set(self.root_view_mru_cursor.get().wrapping_add(1));
            }
        }
        Ok((buf, ptr))
    }

    /// Parallel-prep fill deps went stale (memory / resources / span *replacement*).
    /// `fill_deps.spans` holds [`Self::spans_replaced`] (not `spans_made`).
    #[inline]
    fn parallel_fill_stale(&self, deps: &table_clean::Dependencies) -> bool {
        self.memory.generation() != deps.memory
            || self.resources_epoch.get() != deps.resources
            || self.spans_replaced.get() != deps.spans
    }

    /// VS/main or PS uses TypedBuffer; `None` binding means no typed materialize.
    #[inline]
    fn binding_reads_typed(binding: Option<&Binding>) -> bool {
        binding.is_some_and(|b| b.typed_buffers || b.ps.as_ref().is_some_and(|p| p.typed_buffers))
    }

    /// Typed shaders with a Resource table (or `heap_typed_buffers` on the bound heap).
    #[inline]
    fn typed_materialize_live(
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        heap: Option<&Rc<NativeHeap<B>>>,
    ) -> bool {
        if !Self::binding_reads_typed(binding) {
            return false;
        }
        let heap_typed = binding.is_some_and(|b| {
            b.heap_typed_buffers || b.ps.as_ref().is_some_and(|p| p.heap_typed_buffers)
        });
        if heap_typed && heap.is_some() {
            return true;
        }
        root.iter()
            .any(|r| matches!(r, Some(Root::Table(h, _)) if h.kind == HeapKind::Resource))
    }

    /// Single-pass gate: true only when typed pending / guests / heap-explicit work exists
    /// in a bound table span (or heap-explicit when the shader indexes the resource heap).
    #[inline]
    fn needs_typed_materialize(
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        heap: Option<&Rc<NativeHeap<B>>>,
    ) -> bool {
        if !Self::binding_reads_typed(binding) {
            return false;
        }
        if super::descriptors::tracing_formats() {
            return Self::typed_materialize_live(root, binding, heap);
        }
        if binding.is_some_and(|b| {
            b.heap_typed_buffers || b.ps.as_ref().is_some_and(|p| p.heap_typed_buffers)
        }) && heap.is_some_and(|h| h.typed_pending.borrow().has_explicit())
        {
            return true;
        }
        let masks = binding.and_then(|b| match &b.ps {
            Some(p) => super::list::combine_typed_buf_masks(b.typed_buf_masks, p.typed_buf_masks),
            None => b.typed_buf_masks,
        });
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let slot_mask = match masks {
                Some(m) => match m.get(slot).copied() {
                    Some(sm) if sm != 0 => Some(sm),
                    _ => continue,
                },
                None => None,
            };
            let check = table_check_count(slot, binding, Self::TABLE_CHECK);
            let end = (*at + check).min(h.count);
            if *at >= end {
                continue;
            }
            {
                let p = h.typed_pending.borrow();
                let any_pending = match slot_mask {
                    Some(sm) => p.has_any_in_mask(*at, end, sm),
                    None => p.has_any_in_range(*at..end),
                };
                if any_pending {
                    return true;
                }
            }
            #[cfg(target_os = "macos")]
            {
                let g = h.guest.borrow();
                let any_guest = match slot_mask {
                    Some(sm) => g.has_typed_candidates_in_mask(*at, end, sm),
                    None => g.has_typed_candidates_in_range(*at, end),
                };
                if any_guest {
                    return true;
                }
            }
        }
        false
    }

    pub fn resolve_span(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        let len = len.max(1);
        crate::native::freed::check(addr, len, "resolve");
        self.forget_released();
        match self.memory.resolve_prefix(addr, len) {
            Some(super::memory::ResolvedPrefix::Linear(pool, ptr)) => {
                Ok((self.pool_buf_at(pool.id, pool.base, pool.len, ptr, len)?, ptr))
            }
            Some(super::memory::ResolvedPrefix::Scattered(covered)) => {
                if let Some((buf, ptr, _)) = self.title_alias(addr, covered) {
                    Ok((buf, ptr))
                } else {
                    self.resolve(addr, 1)
                }
            }
            None => self
                .own_buffer(addr, len)
                .or_else(|| self.own_buffer(addr, 1))
                .ok_or_else(|| PrepError::not_mapped(addr, len)),
        }
    }

    /// The wrap of the host-memory buffer ([`Self::register_own_buffer`]) holding all of
    /// `[addr, addr + len)`, made at first use and dropped when the buffer is released. It is kept
    /// out of the pool table, so the page table, the view pairs, the pool generation and the
    /// texture placement that walk it never take host memory for title memory.
    // shortcut: only the buffer starting nearest below `addr` is tried, so of buffers placed
    // over one another in a heap an outer one is missed (the command stays refused); look
    // further back if a title roots views in such a buffer.
    fn own_buffer(&self, addr: u64, len: u64) -> Option<(Rc<B::Buffer>, *const u8)> {
        self.own_buffer_key(addr, len).map(|(buf, ptr, _)| (buf, ptr))
    }

    fn own_buffer_key(&self, addr: u64, len: u64) -> Option<(Rc<B::Buffer>, *const u8, usize)> {
        let end = addr.checked_add(len.max(1))?;
        let mut own = self.own.borrow_mut();
        let (&(start, key), entry) = own.range_mut(..=(addr, usize::MAX)).next_back()?;
        if end > entry.stop {
            return None;
        }
        if entry.wrap.is_none() {
            let (base, top) = Self::alias_range(start, entry.stop - start)?;
            let released = Arc::new(AtomicBool::new(false));
            let buf = Rc::new(
                self.backend
                    .wrap_title_memory_tracked(base as *mut u8, (top - base) as usize, released.clone())
                    .ok()?,
            );
            entry.wrap = Some(OwnWrap { buf, released, guard: OwnWrapGuard::new() });
        }
        Some((entry.wrap.as_ref()?.buf.clone(), addr as *const u8, key))
    }

    /// Whether a host-memory buffer holds `addr`: [`Self::own_buffer`]'s lookup without making
    /// or caching its wrap (`BAREMETAL_TRACE_SILENT` only asks).
    fn has_own_buffer(&self, addr: u64) -> bool {
        self.own.borrow().range(..=(addr, usize::MAX)).next_back().is_some_and(|(_, entry)| addr < entry.stop)
    }

    /// Drops what the host keeps of pools released since the last call: their buffers, invalidated
    /// title aliases, cached descriptors, and reserved pair slots (free for other pools from now
    /// on). [`Self::released_pools`] lists them.
    fn forget_released(&self) {
        let generation = self.memory.generation();
        let prev_gen = self.release_generation.get();
        if self.release_generation.replace(generation) == generation { return; }
        // Cached maps may still list the released pools' guest VAs (PoolTable already dropped them).
        let cached_maps = self.maps.borrow().as_ref().map(|(_, m)| Rc::clone(m));
        let gone = self.memory.take_released();
        if gone.is_empty() {
            return;
        }
        // Fail closed when no VA range can be resolved: a wrongly-dropped BLAS is an RT artifact.
        let ranges = cached_maps
            .as_deref()
            .and_then(|maps| {
                super::hw_rt_feed::released_pool_va_ranges_from_maps(&gone, maps)
            })
            .or_else(|| {
                // changed_since includes remaps; keep only ranges no longer mapped.
                self.memory.changed_since(prev_gen).and_then(|chs| {
                    let (_, maps) = self.memory.mappings();
                    super::hw_rt_feed::unmapped_parts_of_changed(
                        &chs,
                        maps.iter().map(|&(at, len, _, _)| (at, len)),
                    )
                })
            });
        if let Some(ranges) = ranges.filter(|r| !r.is_empty()) {
            self.backend.release_hw_rt_as_for_ranges(&ranges);
        }
        // Purge cached descriptor snapshots from earlier pool-table generations now so
        // `mirror_cache` cannot pin a released pool's or stale alias's buffer across unmap.
        self.purge_memory_cache(generation);
        self.span_mru.borrow_mut().clear();
        *self.root_view_mru.borrow_mut() = [None, None, None, None];
        let mut kept = Vec::new();
        // A wrap over pages of a released pool no longer matches the mappings there: later
        // mirrors make new ones, while removed wraps stay in `held_pools` until GPU work finishes.
        // The others stay, so a heap entry mirrored again reuses its wrap (dropping them all made
        // a new 174 MB wrap at each release, while the old ones stayed alive in the heap entries
        // and in-flight work: Metal's count rose by gigabytes).
        {
            let mut aliases = self.aliases.borrow_mut();
            let mut stale = Vec::new();
            for (&(base, end), (sig, g, _, _)) in aliases.iter_mut() {
                if self.memory.signature(base, end - base) == Some(*sig) {
                    *g = generation;
                } else {
                    stale.push((base, end));
                }
            }
            for key in stale {
                if let Some((_, _, _, buf)) = aliases.remove(&key) {
                    kept.push(buf);
                }
            }
        }
        *self.last_pool.borrow_mut() = Default::default();
        // Its buffers must not outlive the release (as `last_pool`'s).
        self.args_memo.borrow_mut().clear();
        let mut freed_pairs = Vec::new();
        let contract_heap = {
            let mut buffers = self.buffers.borrow_mut();
            let mut c = self.contract.borrow_mut();
            for &id in &gone {
                kept.extend(buffers.remove(&id));
                self.pool_chunks.release_pool(id, &mut kept);
                freed_pairs.extend(c.pairs.release(id));
            }
            c.pairs.hold(&freed_pairs, self.backend.work_mark());
            c.heap.clone()
        };
        // Immediately overwrite released pair slots with the null view on every heap that already
        // wrote pairs, so an idle heap (or one whose next shader lacks `memory`/`root_views`) does
        // not retain the released pool's buffer in its residency set across `let_go_of_pool`.
        if !freed_pairs.is_empty()
            && let Ok(null) = self.null_view()
        {
            let clear_pairs = |heap: &NativeHeap<B>| {
                let have = heap.pairs.get().1;
                if have == 0 {
                    return;
                }
                for &n in &freed_pairs {
                    if (n as usize) < have {
                        let index = addr::pair_index(heap.count as u32, n) as usize;
                        for i in [index, index + 1] {
                            self.backend.write_buffer(&heap.heap, i, &null.buf, null.ptr().cast_const(), 0);
                        }
                    }
                }
            };
            for heap in self.heaps.borrow().iter() {
                clear_pairs(heap);
            }
            if let Some(heap) = &contract_heap {
                clear_pairs(heap);
            }
        }
        self.held_pools.borrow_mut().push_back(HeldPools {
            release_gen: generation,
            mark: self.backend.work_mark(),
            flushed: false,
            buffers: kept,
            ids: gone.clone(),
        });
        self.released.borrow_mut().extend(gone);
        self.let_go_of_pools();
    }

    /// Lets go of released pools once heap entries have followed the release, dirty heap sets have
    /// been reconciled into the backend's completion queue, and the work submitted before then has
    /// finished: their buffers (and invalidated aliases), and the pools' own mappings
    /// (`memory::let_go_of_pool`, which unmaps them). A buffer over a pool is reached by heap
    /// entries and the residency set, which retain nothing, so unmapping a pool while a heap or
    /// queued command buffer still references it faults the GPU ("MMU interrupt", docs/hang-notes.md).
    fn let_go_of_pools(&self) {
        let has_heaps = !self.heaps.borrow().is_empty();
        let followed = self.followed.get();
        let mut flushed_now = false;
        loop {
            let gone = {
                let mut held = self.held_pools.borrow_mut();
                let Some(front) = held.front_mut() else { break };
                if has_heaps && followed < front.release_gen {
                    break;
                }
                if !front.flushed {
                    if !flushed_now {
                        for heap in self.heaps.borrow().iter() {
                            self.backend.flush_heap(&heap.heap);
                        }
                        if let Some(heap) = &self.contract.borrow().heap {
                            self.backend.flush_heap(&heap.heap);
                        }
                        flushed_now = true;
                    }
                    front.mark = self.backend.work_mark();
                    front.flushed = true;
                }
                if pool_may_go(front.mark, |m| self.backend.work_done(m)) {
                    held.pop_front()
                } else {
                    None
                }
            };
            let Some(batch) = gone else { break };
            self.backend.reclaim_completed();
            drop(batch.buffers);
            for id in batch.ids {
                super::memory::let_go_of_pool(id);
            }
        }
    }

    /// Pools released since the last call (for what the title side keeps of them).
    pub(crate) fn released_pools(&self) -> Vec<usize> {
        self.forget_released();
        std::mem::take(&mut self.released.borrow_mut())
    }

    /// A buffer over the title's own addresses `[addr, addr + len)`, for a buffer view whose range
    /// is not one linear run of a pool but which the title maps without a gap: title memory is
    /// mapped at its own addresses in this process, so the view wraps those (whole 16 KiB host
    /// pages, the alignment the no-copy wrap needs, also under Rosetta's 4 KiB pages; the title's
    /// own pages are 64 KiB). The G-buffer's culling programs read
    /// their instances through a heap view of 174 MB whose pages the title mapped from scattered
    /// pool pages (#258); the null view gave them zeros. A wrap is reused while the mappings under
    /// it are the same ([`PoolTable::signature`]), made again when they change; every wrap a heap
    /// entry shows is kept, plus up to 1024 small wraps (`< 16 MiB`, e.g. multi-page vertex/index
    /// buffers) and 64 large wraps (`>= 16 MiB`), and those over a released pool's pages are
    /// dropped. A range with a gap stays the null view. A wrap keeps
    /// the physical pages it was made over, so the heap entries that show one are mirrored again
    /// when the title's mappings under them change ([`Self::follow_title_pages`]).
    // shortcut: a range partly unmapped is the null view as a whole (zeros), where a reserved
    // resource reads zeros only at its unmapped tiles (D3D12 tier 2); give such a range a wrap of
    // its own with zero pages in the holes if a title reads a view it maps sparsely.
    fn title_alias(&self, addr: u64, len: u64) -> Option<(Rc<B::Buffer>, *const u8, u64)> {
        const LARGE_BYTES: u64 = 16 << 20;
        static USE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (base, end) = Self::alias_range(addr, len)?;
        let generation = self.memory.generation();
        let now = USE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut aliases = self.aliases.borrow_mut();
            if let Some((sig, g, used, b)) = aliases.get_mut(&(base, end))
                && *g == generation
            {
                *used = now;
                return Some((b.clone(), addr as *const u8, *sig));
            }
        }
        let Some(sig) = self.alias_signature(base, end - base) else {
            // A real gap: the title maps nothing at part of the view. It stays the null view.
            static GAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if GAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                tracing::info!(addr = format!("{addr:#x}"), len, "a buffer view over title memory with a gap stays the null view");
            }
            return None;
        };
        {
            let mut aliases = self.aliases.borrow_mut();
            if let Some((s, g, used, b)) = aliases.get_mut(&(base, end))
                && *s == sig
            {
                *g = generation;
                *used = now;
                return Some((b.clone(), addr as *const u8, sig));
            }
        }
        // What a large wrap costs (#267 review): the process footprint and Metal's own count.
        #[cfg(target_os = "macos")]
        let footprint = baremetal_platform::mem::footprint;
        #[cfg(not(target_os = "macos"))]
        let footprint = || 0usize;
        let measure = || (footprint(), self.backend.allocated_bytes());
        let before = (len >= LARGE_BYTES).then(measure);
        let buf = Rc::new(self.backend.wrap_title_alias(base as *mut u8, (end - base) as usize).ok()?);
        if let Some(before) = before {
            static BIG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                let after = measure();
                tracing::info!(addr = format!("{addr:#x}"), len, signature = format!("{sig:#x}"), footprint_before = before.0, footprint_after = after.0, metal_before = before.1, metal_after = after.1, "a large buffer view wraps the title's own pages");
            }
        }
        let large = end - base >= LARGE_BYTES;
        self.prune_aliases(large);
        self.aliases.borrow_mut().insert((base, end), (sig, generation, now, buf.clone()));
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(addr = format!("{addr:#x}"), len, "a buffer view not linear in its pool reads the title's own mapping (first time)");
        });
        Some((buf, addr as *const u8, sig))
    }

    fn prune_aliases(&self, large: bool) {
        const LIMITS: [usize; 2] = [1024, 64];
        const LARGE_BYTES: u64 = 16 << 20;
        const BATCH: [usize; 2] = [128, 4];
        let mut new = self.new_aliases.get();
        new[usize::from(large)] += 1;
        if new[0] < BATCH[0] && new[1] < BATCH[1] {
            self.new_aliases.set(new);
            return;
        }
        self.new_aliases.set([0; 2]);
        let mut aliases = self.aliases.borrow_mut();
        let mut counts = [0usize; 2];
        for &(base, end) in aliases.keys() {
            counts[usize::from(end - base >= LARGE_BYTES)] += 1;
        }
        if counts[0] < LIMITS[0] && counts[1] < LIMITS[1] {
            return;
        }
        // Keep any wrap already named by a descriptor so other descriptors can reuse it.
        let mut shown = std::collections::HashSet::new();
        for heap in self.heaps.borrow().iter() {
            shown.extend(heap.title_views.borrow().values().filter_map(|&(addr, len, sig)| {
                Some((Self::alias_range(addr, len)?, sig?))
            }));
        }
        let mut unused = [Vec::new(), Vec::new()];
        for (&range, &(sig, _, used, _)) in aliases.iter() {
            if !shown.contains(&(range, sig)) {
                unused[usize::from(range.1 - range.0 >= LARGE_BYTES)].push((used, range));
            }
        }
        for (class, unused) in unused.iter_mut().enumerate() {
            unused.sort_unstable();
            let excess = counts[class].saturating_sub(LIMITS[class] - 1);
            for (_, range) in unused.iter().take(excess) {
                aliases.remove(range);
            }
        }
    }

    /// The whole 16 KiB host pages a wrap of `[addr, addr + len)` covers (the alignment the
    /// no-copy wrap needs, also under Rosetta's 4 KiB pages), as `(start, end)`.
    fn alias_range(addr: u64, len: u64) -> Option<(u64, u64)> {
        const PAGE: u64 = 1 << 14;
        if addr == 0 || len == 0 {
            return None;
        }
        let end = addr.checked_add(len)?.checked_add(PAGE - 1)? & !(PAGE - 1);
        Some((addr & !(PAGE - 1), end))
    }

    /// The signature of the title's mappings under a wrap of `[addr, addr + len)`; `None` where
    /// part of it is not mapped.
    fn alias_signature(&self, addr: u64, len: u64) -> Option<u64> {
        let (base, end) = Self::alias_range(addr, len)?;
        #[cfg(test)]
        SIGNATURES.with(|n| n.set(n.get() + 1));
        self.memory.signature(base, end - base)
    }

    /// Mirrors again, once per pool-table change and before the work that reads them, the heap
    /// buffer views over title memory whose pages changed since they were written: a view one
    /// pool run holds or a wrap whose mappings the title changed or removed, and a null view whose
    /// gap the title has mapped since. A shader can load such an entry from the heap itself (the
    /// G-buffer culling programs' 174 MB view, #258), so no bound table brings it back to
    /// [`Self::remirror_tables`], and the title writes the entry once, early, while it keeps
    /// mapping pages into the range. Costs one comparison while the pool table is unchanged.
    fn follow_title_pages(&self) {
        let generation = self.memory.generation();
        let since = self.followed.replace(generation);
        if since == generation {
            return;
        }
        // BAREMETAL_FOLLOW_CHANGED (on by default; `=0` walks every view as before): only the
        // views over ranges whose mappings changed since the last look are walked (the pool
        // table's change log, `PoolTable::changed_since`); every view when the log does not reach
        // back that far. Measured before: this look ran about 5 times a world frame over ~800,000
        // views, the bulk of ~65 ms a frame of submission bookkeeping under the lock. The views
        // are found through the heap's address index (`TitleViews::near`), not by walking all.
        let changed = if self.follow_changed { self.memory.changed_since(since) } else { None };
        let touches = |range: (u64, u64)| match &changed {
            None => true,
            Some(c) => {
                let (a, b) = (range.0 as usize, range.1 as usize);
                // The first change ending after `a`; it touches when it starts before `b`.
                let i = c.partition_point(|&(_, end)| end <= a);
                c.get(i).is_some_and(|&(start, _)| start < b)
            }
        };
        if changed.as_ref().is_some_and(|c| c.is_empty()) {
            return;
        }
        if !self.heaps.borrow().iter().any(|h| !h.title_views.borrow().is_empty()) {
            return;
        }
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        // The 1st, 10th, 100th... look: the large views followed and their signatures now.
        static LOOKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let looks = LOOKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if matches!(looks, 1 | 10 | 100 | 1_000 | 10_000 | 100_000 | 1_000_000) {
            let large: Vec<String> = heaps
                .iter()
                .flat_map(|h| h.title_views.borrow().iter().filter(|v| v.1.1 >= 16 << 20).map(|(i, &(a, l, _))| format!("{i}: {a:#x}+{l:#x} {:?}", self.alias_signature(a, l).map(|s| format!("{s:#x}")))).collect::<Vec<_>>())
                .collect();
            tracing::info!(looks, generation, ?large, "following the title's pages under heap buffer views");
        }
        // The title copies one view into many entries (54 of the 174 MiB one in a world run): each
        // range's walk is made once a look (about 3 ms a look before, the pool table locked).
        let mut walked: CacheMap<(u64, u64), Option<u64>> = CacheMap::default();
        let mut visited = 0u64;
        for heap in heaps {
            let mut views = heap.title_views.borrow_mut();
            if views.is_empty() {
                continue;
            }
            let mirrored = heap.mirrored.borrow();
            let mut check = |index: usize, &(addr, len, was): &TitleView| {
                visited += 1;
                let now = match Self::alias_range(addr, len) {
                    Some(range) if !touches(range) => return None,
                    Some(range) => *walked.entry(range).or_insert_with(|| self.alias_signature(addr, len)),
                    None => None,
                };
                let direct = mirrored.get(&index).is_some_and(|s| s.is_direct_pool());
                (direct || now != was).then_some((index, addr, len, was, now))
            };
            let moved: Vec<_> = match &changed {
                Some(c) => views.near_overlapping(c).into_iter().filter_map(|i| check(i, views.get(&i)?)).collect(),
                None => views.iter().filter_map(|(i, v)| check(i, v)).collect(),
            };
            drop((views, mirrored));
            for (index, addr, len, was, now) in moved {
                #[cfg(test)]
                FOLLOW_MIRRORED.with(|m| m.borrow_mut().push(index));
                heap.invalidate_page_watch_slot(index);
                if Self::invalidate_mem_stamp(&mut heap.mirrored.borrow_mut(), index) {
                    self.bump_image_mirrored_ver();
                }
                let handle = heap.start + index as u64 * Self::step(heap.kind);
                let result = self.mirror(handle);
                if let Ok(false) = result {
                    // The old buffer view's title mappings changed or disappeared and the slot's
                    // record is no longer a valid view (e.g. zeroed or overwritten with foreign
                    // bytes): clear the stale backend entry so a released pool or alias buffer is
                    // not left retained in the heap or its residency set.
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    heap.shows(index, None);
                    self.backend.clear_entry(&heap.heap, index);
                    heap.title_views.borrow_mut().remove(&index);
                }
                // Large views apart, so the few that matter are not lost among small ones.
                static LARGE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                static SMALL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let logged = if len >= 16 << 20 { &LARGE } else { &SMALL };
                if logged.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    let sig = |s: Option<u64>| s.map(|s| format!("{s:#x}"));
                    tracing::info!(index, addr = format!("{addr:#x}"), len, was = ?sig(was), now = ?sig(now), ?result, "a heap buffer view's title pages changed: mirrored again");
                }
            }
        }
        #[cfg(test)]
        FOLLOW_VISITS.with(|n| n.set(n.get() + visited));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::FollowVisited, visited); }
        let _ = visited;
    }

    /// What the host keeps besides texture copies, for `BAREMETAL_TRACE_MEMORY`: buffers over pools
    /// (they wrap title memory: no memory of their own), span buffers and wraps of the title's
    /// own pages (aliases of title pages: no memory of their own either), the host's own buffers
    /// (committed and heap-placed resources: memory of their own), released pools still held for
    /// work in flight, depth textures and twins, and Metal's whole count.
    pub(crate) fn buffer_breakdown(&self) -> String {
        let mib = |b: u64| b >> 20;
        let pools = self.buffers.borrow().len();
        let chunk_summary = self.pool_chunks.summary();
        let tables = self.memory.mappings().1;
        let mut pool_lens: HashMap<usize, usize> = HashMap::new();
        for (_, _, p, _) in &tables {
            pool_lens.insert(p.id, p.len);
        }
        let pool_bytes: u64 = pool_lens.values().map(|&l| l as u64).sum();
        let spans = self.spans.borrow();
        let span_bytes: u64 = spans.keys().map(|&(_, size)| size as u64).sum();
        let retired = self.retired_spans.borrow().len();
        let aliases = self.aliases.borrow();
        let alias_bytes: u64 = aliases.keys().map(|&(b, e)| e - b).sum();
        let own = self.own.borrow();
        let own_bytes: u64 = own.iter().map(|(&(start, _), entry)| entry.stop - start).sum();
        let own_wrapped = own.values().filter(|entry| entry.wrap.is_some()).count();
        let held = self.held_pools.borrow();
        let held_pools: usize = held.iter().map(|b| b.ids.len()).sum();
        let depths = self.depths.borrow();
        let depth_bytes: u64 = depths.values().map(|(t, _)| self.backend.texture_bytes(t)).sum();
        let twins = self.twins.borrow();
        let twin_bytes: u64 = twins.values().flatten().map(|t| self.backend.texture_bytes(&t.depth)).sum();
        format!(
            "metal allocated {} MiB; title pools mapped {} ({} MiB), wrapped {pools}{chunk_summary}; span buffers {} ({} MiB of title pages), replaced and kept {retired}; wraps of title pages {} ({} MiB); host buffers {} ({} MiB, {own_wrapped} wrapped); released pools held for work in flight {held_pools} in {} batches; depth textures {} ({} MiB), twins {} ({} MiB)",
            mib(self.backend.allocated_bytes()),
            pool_lens.len(), mib(pool_bytes),
            spans.len(), mib(span_bytes),
            aliases.len(), mib(alias_bytes),
            own.len(), mib(own_bytes),
            held.len(),
            depths.len(), mib(depth_bytes),
            twins.values().flatten().count(), mib(twin_bytes),
        )
    }

    /// Where title range `[addr, addr + len)` lies now, for diagnostics: its pool and offset, the
    /// span buffer that shows it, or neither.
    fn describe_title(&self, addr: u64, len: usize) -> String {
        if let Some((pool, ptr)) = self.memory.resolve(addr, len as u64) {
            return format!("title {addr:#x}+{len} pool {} (len {:#x}) off {:#x}", pool.id, pool.len, ptr as usize - pool.base);
        }
        let a = addr as usize;
        let spans = self.spans.borrow();
        if let Some((&(start, size), s)) = spans.iter().find(|&(&(start, size), _)| a >= start && a + len <= start + size) {
            return format!("title {addr:#x}+{len} span {start:#x}+{size:#x} v{} off {:#x}", s.version, a - start);
        }
        format!("title {addr:#x}+{len} own or unknown memory")
    }

    /// The buffer over pool `id`, made the first time the GPU needs it.
    pub(super) fn pool_buffer(&self, id: usize, base: usize, len: usize) -> Result<Rc<B::Buffer>, String> {
        let mut buffers = self.buffers.borrow_mut();
        Ok(match buffers.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => e
                .insert(Rc::new(self.backend.wrap_title_memory(base as *mut u8, len)?))
                .clone(),
        })
    }

    pub fn compute_pipeline(
        &self,
        dxil: &[u8],
        threads: [usize; 3],
    ) -> Result<Rc<ComputePso<B>>, String> {
        Ok(Rc::new(ComputePso {
            pso: self.backend.create_compute_pipeline(dxil)?,
            threads,
            binding: None,
        }))
    }

    pub fn render_pipeline(
        &self,
        desc: &RenderPipelineDesc<'_>,
    ) -> Result<Rc<B::RenderPipeline>, String> {
        self.backend.create_render_pipeline(desc).map(Rc::new)
    }

    pub fn texture(&self, desc: &TextureDesc) -> Result<Rc<B::Texture>, String> {
        self.backend.create_texture(desc).map(Rc::new)
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn twin_of(&self, depth: &Rc<B::Texture>) -> Option<Rc<B::Texture>> {
        self.twins.borrow().values().flatten().find(|t| Rc::ptr_eq(&t.depth, depth))
            .and_then(|t| t.planes.first()).map(|p| p.texture.clone())
    }

    #[cfg(all(test, target_os = "macos"))]
    fn twin_test_use(&self, compute: bool, depth: &Rc<B::Texture>) -> Option<(Rc<Twin<B>>, bool)> {
        let twin = self.twins.borrow().values().flatten().find(|t| Rc::ptr_eq(&t.depth, depth)).cloned()?;
        let side = if compute { twin::TWIN } else { twin::DEPTH };
        let copy = twin.need(side);
        twin.newer.set(side);
        copy.map(|to_depth| (twin, to_depth))
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn twin_copies_for_test(&self, compute: bool, depth: &Rc<B::Texture>) -> Vec<bool> {
        self.twin_test_use(compute, depth).into_iter().map(|(_, to_depth)| to_depth).collect()
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn run_twin_copies_for_test(&self, compute: bool, depth: &Rc<B::Texture>) -> usize {
        let Some((twin, to_depth)) = self.twin_test_use(compute, depth) else { return 0 };
        let q = self.backend.create_queue().unwrap();
        let f = self.backend.create_fence(0).unwrap();
        let passes = [Pass::Blit(twin.copy(to_depth))];
        self.backend.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&f, 1)] }).unwrap();
        assert!(self.backend.wait(&f, 1, 10_000), "GPU did not finish");
        1
    }

    /// Names a buffer resource object `key` (what `CreateShaderResourceView` is passed) at title memory.
    pub fn register_buffer(&self, key: usize, addr: u64, len: u64) {
        self.resources
            .borrow_mut()
            .insert(key, Res::Buffer(addr, len));
        self.resources_changed(key);
    }

    /// Besides [`Self::register_buffer`]: the buffer's memory is the host's own, not a pool's, and
    /// root views, copies and buffer views into it reach it ([`Self::resolve`]) until it is released.
    pub fn register_own_buffer(&self, key: usize, addr: u64, len: u64) {
        self.register_buffer(key, addr, len);
        let old = self.own.borrow_mut().insert(
            (addr, key),
            OwnBuffer { stop: addr.saturating_add(len), wrap: None },
        );
        if let Some(OwnBuffer { stop, wrap: Some(OwnWrap { buf, released, guard }) }) = old {
            #[cfg(not(target_os = "macos"))]
            let _ = stop;
            drop(buf);
            self.pending_own.borrow_mut().push(PendingOwnWrap {
                #[cfg(target_os = "macos")]
                start: addr,
                #[cfg(target_os = "macos")]
                stop,
                released,
                mark: self.backend.work_mark(),
                _guard: guard,
            });
        }
        self.own_made.set(self.own_made.get() + 1);
    }

    /// Records that texture `key` was made without its top `dropped` levels, `host_mips` left,
    /// so views of it map the title's levels onto the host's.
    pub fn set_dropped_levels(&self, key: usize, dropped: usize, host_mips: usize) {
        let mut map = self.dropped.borrow_mut();
        let next = (dropped != 0).then_some((dropped, host_mips));
        if map.get(&key).copied() == next { return; }
        if dropped == 0 {
            map.remove(&key);
        } else {
            map.insert(key, (dropped, host_mips));
        }
        drop(map);
        self.resources_changed(key);
    }

    /// Top title levels left off `key`'s host texture (0: it has them all).
    pub fn dropped_count(&self, key: usize) -> usize {
        self.dropped.borrow().get(&key).map_or(0, |&(d, _)| d)
    }

    /// `key`'s host level 0 for a readback, the title's level 0 being `w` x `h`: the title level it
    /// holds ([`Self::dropped_count`]) and that level's size. Reading the title's size from a
    /// texture made without its top level filled only a quarter of the image.
    ///
    /// This and [`Self::host_level`] are the only places a readback maps the title's levels to
    /// the host texture's. Pass the title's size (`Title::title_desc`), never a host size: halving
    /// a host size again read a quarter of the level.
    pub(crate) fn top_level(&self, key: usize, w: usize, h: usize) -> (usize, usize, usize) {
        let top = self.dropped_count(key);
        (top, (w >> top).max(1), (h >> top).max(1))
    }

    /// The host level of `key` that holds title level `mip`: `mip` less [`Self::dropped_count`],
    /// `None` for a level the host texture lacks. Read by the title's index, a texture made without
    /// its top level gave the next smaller level, and past its last level Metal asserted
    /// ("Specified mipmap level OOB").
    #[cfg(target_os = "macos")]
    pub(crate) fn host_level(&self, key: usize, mip: usize) -> Option<usize> {
        mip.checked_sub(self.dropped_count(key))
    }

    /// Writes again every heap entry that shows texture `key`, and every entry cleared when the
    /// texture last at that key was given up, from the record the title has there now. Entries
    /// are otherwise written only when the title writes their record or a bound table spans
    /// them, while shaders also take views from the heap at indices they compute: without this
    /// such an entry goes on showing the host texture `key` had before it was registered again
    /// (or nothing, once cleared) for as long as the title leaves the record alone. Returns how
    /// many entries were written.
    pub(crate) fn remirror_shown(&self, key: usize) -> usize {
        let mut handles = Vec::new();
        for heap in self.heaps.borrow().iter() {
            let step = Self::step(heap.kind);
            let mut indices = heap.entries_of(key);
            indices.extend(heap.take_gone(key));
            indices.sort_unstable();
            indices.dedup();
            if !indices.is_empty() {
                self.bump_image_mirrored_ver();
            }
            for index in indices {
                // A cleared entry's stamp may be the one a covered key was given.
                heap.mirrored.borrow_mut().remove(&index);
                heap.pending_mirror.borrow_mut().remove(&index);
                heap.invalidate_page_watch_slot(index);
                handles.push(heap.start + index as u64 * step);
            }
        }
        handles.iter().filter(|&&h| self.mirror(h).is_ok_and(|done| done)).count()
    }

    /// The texture the title's record in entry `index` of `heap` names for sampling: its key,
    /// and for a texture the title placed itself the address and description. `None` for any
    /// other record (a buffer, an unordered access view, nothing).
    #[cfg(target_os = "macos")]
    pub(crate) fn entry_texture(&self, heap: &NativeHeap<B>, index: usize) -> Option<(usize, Option<(u64, [u32; 14])>)> {
        let record = self.entry_record(heap, index);
        if &record[..4] != b"vVIE" {
            return None;
        }
        // Read in place (#13): the view table's lock is dropped before the resource is asked.
        let shown = view_scan::shown(&crate::descriptor::view_records(), record)?;
        Self::shown_texture(shown)
    }

    /// Writes entry `index` of `heap` again from the title's record there, whatever was mirrored
    /// before (`bake.rs`: a texture made again for it). Whether it now shows something.
    #[cfg(target_os = "macos")]
    pub(crate) fn mirror_index(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        heap.mirrored.borrow_mut().remove(&index);
        heap.pending_mirror.borrow_mut().remove(&index);
        heap.invalidate_page_watch_slot(index);
        self.bump_image_mirrored_ver();
        self.mirror(heap.start + index as u64 * Self::step(heap.kind)).is_ok_and(|done| done)
    }

    /// The title's 12-byte record in entry `index` of `heap` (`[0; 12]` when unreadable or Past
    /// the heap), and for `BAREMETAL_TRACE_HEAP_DRAWS` how its mirror stands against `key`.
    #[cfg(target_os = "macos")]
    pub(crate) fn entry_mirror_status(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        key: Option<usize>,
    ) -> ([u8; 12], &'static str) {
        if index >= heap.count {
            return ([0; 12], "out");
        }
        let rec = self.entry_record(heap, index);
        let status = match heap.mirrored.borrow().get(&index) {
            None if heap.pending_mirror.borrow().contains_key(&index) => "mir=pending",
            None => "mir=none",
            Some(st) if st.record != rec => "mir=rec_stale",
            Some(st)
                if key.is_some_and(|k| {
                    st.resources().is_some_and(|(rk, rv)| rk != k || rv != self.resource_version(k))
                }) =>
            {
                "mir=ver_stale"
            }
            Some(_) => "mir=ok",
        };
        (rec, status)
    }

    /// Whether the mirror of entry `index` of `heap` was made from `record` and texture `key` at `version`.
    #[cfg(target_os = "macos")]
    pub(crate) fn mirror_carries(&self, heap: &NativeHeap<B>, index: usize, record: &[u8; 12], key: usize, version: u64) -> bool {
        heap.mirrored.borrow().get(&index).is_some_and(|st| st.record == *record && st.resources() == Some((key, version)))
    }

    /// The title's 12-byte record in entry `index` of `heap` (`[0; 12]` when unreadable or past
    /// the heap): what [`Self::entry_mirror_status`] reads, without looking up the mirror.
    #[cfg(target_os = "macos")]
    /// Folds the records of entries `at..end` with `f`, each read as [`Self::entry_record`] reads
    /// it, but with the choice between plain loads and kernel reads made once for the range.
    pub(crate) fn fold_entry_records<T>(&self, heap: &NativeHeap<B>, at: usize, end: usize, init: T, mut f: impl FnMut(T, &[u8; 12]) -> T) -> T {
        let step = Self::step(heap.kind);
        let readable = self.records_readable(heap);
        let mut acc = init;
        for index in at..end {
            let record = if index >= heap.count {
                [0; 12]
            } else {
                let handle = heap.start + index as u64 * step;
                // SAFETY: the heap's whole range is readable when `readable`, and `index` is inside it.
                if readable { unsafe { record_loaded(handle) } } else { record_at(handle) }
            };
            acc = f(acc, &record);
        }
        acc
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn entry_record(&self, heap: &NativeHeap<B>, index: usize) -> [u8; 12] {
        if index >= heap.count {
            return [0; 12];
        }
        let handle = heap.start + index as u64 * Self::step(heap.kind);
        if self.records_readable(heap) {
            // SAFETY: the heap's whole range is readable, and `index` is inside it.
            unsafe { record_loaded(handle) }
        } else {
            record_at(handle)
        }
    }

    /// Reads the full 32-byte resource slot at `index` with an Acquire fence between header and V#
    /// payload for lock-free direct-guest slots (`descriptor::is_direct_guest_record`).
    #[cfg(target_os = "macos")]
    fn read_direct_guest_slot(&self, heap: &NativeHeap<B>, index: usize) -> Option<[u8; 32]> {
        if heap.kind != HeapKind::Resource || heap.start == 0 || index >= heap.count {
            return None;
        }
        let ptr = (heap.start + index as u64 * 32) as *const u8;
        if self.records_readable(heap) {
            // SAFETY: `records_readable` verified the live heap and `index < heap.count`.
            let head = unsafe { read_volatile_16(ptr) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            // SAFETY: bytes 16..32 lie in the same live 32-byte resource slot.
            let tail = unsafe { read_volatile_16(ptr.add(16)) };
            let mut slot = [0u8; 32];
            slot[..16].copy_from_slice(&head);
            slot[16..].copy_from_slice(&tail);
            Some(slot)
        } else {
            let mut slot = [0u8; 32];
            super::safe_read(ptr, &mut slot).then_some(slot)
        }
    }

    /// The view in entry `index` of `heap`, its record read as [`Self::entry_record`] reads it:
    /// none past the heap's end or where the title's memory cannot be read (#19).
    pub(crate) fn entry_view_of(
        &self, heap: &NativeHeap<B>, index: usize,
    ) -> Option<crate::descriptor::View> {
        let rec = self.entry_record(heap, index);
        #[cfg(target_os = "macos")]
        if crate::descriptor::is_direct_guest_record(&rec) {
            return crate::descriptor::direct_guest_view(&self.read_direct_guest_slot(heap, index)?);
        }
        crate::descriptor::view_record(rec)
    }

    /// Title address and byte length of a buffer view in entry `index` of `heap`.
    #[cfg(target_os = "macos")]
    pub(crate) fn entry_buffer(&self, heap: &NativeHeap<B>, index: usize) -> Option<(u64, u32)> {
        let rec = self.entry_record(heap, index);
        if &rec[..4] != b"vVIE" {
            return None;
        }
        if crate::descriptor::is_direct_guest_record(&rec) {
            let slot = self.read_direct_guest_slot(heap, index)?;
            let view = crate::descriptor::direct_guest_view(&slot)?;
            return self.view_buffer(&view);
        }
        self.view_buffer(crate::descriptor::view_records().get(rec).ok()?)
    }

    /// Title address and byte length of the buffer `view` shows ([`Self::entry_buffer`] for a
    /// view already decoded from the entry's record).
    #[cfg(target_os = "macos")]
    pub(crate) fn view_buffer(&self, view: &crate::descriptor::View) -> Option<(u64, u32)> {
        Self::view_buffer_with_resources(view, &self.resources.borrow())
    }

    #[cfg(target_os = "macos")]
    pub(in crate::native) fn resources_borrow(&self) -> std::cell::Ref<'_, CacheMap<usize, Res<Rc<B::Texture>>>> {
        self.resources.borrow()
    }

    #[cfg(target_os = "macos")]
    pub(in crate::native) fn view_buffer_with_resources(
        view: &crate::descriptor::View,
        resources: &CacheMap<usize, Res<Rc<B::Texture>>>,
    ) -> Option<(u64, u32)> {
        match decode(view, resources)? {
            Decoded::Buffer { addr, size } if addr != 0 && size != 0 => Some((addr, size)),
            _ => None,
        }
    }

    pub fn register_texture(&self, key: usize, texture: &Rc<B::Texture>) {
        self.evicted.borrow_mut().remove(&key);
        self.resources
            .borrow_mut()
            .insert(key, Res::Texture(texture.clone()));
        self.resources_changed(key);
        // A new texture at this key: the old one's twin goes ([`Self::register_depth`] follows
        // for a depth texture).
        self.depths.borrow_mut().remove(&key);
        if self.twins.borrow_mut().remove(&key).is_some() {
            self.twins_version.set(self.twins_version.get().wrapping_add(1));
        }
        self.twin_remirror.borrow_mut().retain(|&k| k != key);
        self.clearable.borrow_mut().remove(&key);
        // The entries cleared when the texture last at this address was released are checked
        // again: the record the title writes for the new one may equal the old one's. Leave
        // `gone` intact until `remirror_shown` runs after depth/mip metadata are set (#230).
        for heap in self.heaps.borrow().iter() {
            let gone = heap.gone_of(key);
            if !gone.is_empty() {
                self.bump_image_mirrored_ver();
            }
            for index in gone {
                heap.mirrored.borrow_mut().remove(&index);
                heap.pending_mirror.borrow_mut().remove(&index);
                heap.invalidate_page_watch_slot(index);
            }
        }
    }

    /// A shader-visible heap over the title's descriptor memory at `start` (zeroed memory the title
    /// writes views into; 32 bytes an entry, 16 for samplers).
    pub fn heap(
        &self,
        kind: HeapKind,
        start: u64,
        count: usize,
    ) -> Result<Rc<NativeHeap<B>>, String> {
        // A resource heap is longer than the title made it by the entries that hold the pool-offset
        // contract's view pairs.
        let entries = if kind == HeapKind::Resource {
            if !addr::fits(count) {
                tracing::warn!(
                    count,
                    "a resource heap too long for title memory views: shaders that find memory by address will not run with it"
                );
            }
            Self::resource_entries(count)
        } else {
            count
        };
        let heap = Rc::new(NativeHeap {
            heap: self.backend.create_heap(kind, entries)?,
            kind,
            start,
            count,
            meta: Arc::new(super::list::HeapMeta::new(kind, start, count)),
            pairs: Default::default(),
            guest: Default::default(),
            table: Default::default(),
            page_table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            sampler_words: Default::default(),
            mirrored: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            pending_mirror: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            title_views: RefCell::new(super::list::TitleViews::new(count, self.dense_entries)),
            images: RefCell::new(super::list::Shown::new(count, self.dense_entries)),
            own_buffers: RefCell::new(super::list::OwnShown::new(count, false)),
            spanned: RefCell::new(super::list::SpannedEntries::new(count, false)),
            unmapped: Default::default(),
            twin_uavs: RefCell::new(super::entries::Entries::new(count, false)),
            twin_srvs: RefCell::new(super::entries::Entries::new(count, false)),
            depth_srvs: RefCell::new(super::entries::Entries::new(count, false)),
            twin_index: Default::default(),
            slot_has_views: RefCell::new(vec![0; count.div_ceil(64)]),
            // Fresh Metal heaps are zeroed, so every slot starts known-cleared.
            cleared_zero: RefCell::new(vec![u64::MAX; count.div_ceil(64)]),
            side_table_nonzero: RefCell::new(vec![0; count.div_ceil(64)]),
            page_watch: Default::default(),
            used: Default::default(),
            typed_pending: RefCell::new(super::list::PendingTyped::new(
                self.descriptor_batch != descriptor_batch::Mode::Off,
            )),
            records: Cell::new(super::list::Records::Title(None)),
            unread: Default::default(),
        });
        self.heaps.borrow_mut().push(heap.clone());
        // BEGIN marks-revival install hook
        if kind == HeapKind::Resource {
            let heap_len = count as u64 * Self::step(kind);
            let _ = note_written::install_view_heap(start, heap_len);
        }
        // END marks-revival install hook
        Ok(heap)
    }

    /// The entries of a resource heap of `count` title entries: the title's, the view pairs of
    /// the pool-offset contract, and then up to the translator's clamp of heap indices
    /// (`HEAP_VIEWS`: a translated shader reads no entry past it, and reads the host's null
    /// buffer views just below it, see [`Self::write_null_buffers`]). A heap too long for the
    /// pairs ([`addr::fits`]) stays as long as it is.
    ///
    /// shortcut: every such heap is `HEAP_VIEWS` long (48 MiB of Metal entries, and its stride
    /// table 8 MiB, both resident from its first dispatch) because a translated shader's clamp
    /// and its null view index are constants, not the heap's length: sizing heap and table to
    /// `count` needs the shader to read a per-heap bound (a root constant, say) instead.
    fn resource_entries(count: usize) -> usize {
        let entries = count + addr::active_reserved();
        if addr::fits(count) {
            entries.max(baremetal_shader::emit::HEAP_VIEWS as usize)
        } else {
            entries
        }
    }

    /// Writes the null raw buffer views a translated shader reads in place of a heap entry that
    /// holds no buffer view (`baremetal_shader::emit`, "Buffer views at computed heap indices"):
    /// the shader view at `NULL_BUFFER_VIEW` and the unordered one just below it. Written with
    /// the heap's view-stride table ([`Self::view_strides`]), which is what sends a shader there.
    fn write_null_buffers(&self, heap: &NativeHeap<B>) -> Result<(), String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for the null buffer views",
                heap.count
            ));
        }
        let null = self.null_view()?;
        let at = baremetal_shader::emit::NULL_BUFFER_VIEW as usize;
        for index in [at - 1, at] {
            self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
        }
        Ok(())
    }

    /// Each heap's descriptor records, `[start, end)` in the title's memory (its own view, which
    /// the device's view calls and the title's stores write).
    #[cfg(target_os = "macos")]
    pub(crate) fn heap_ranges(&self) -> Vec<(usize, usize)> {
        self.heaps
            .borrow()
            .iter()
            .map(|h| {
                let end = h.start + h.count as u64 * Self::step(h.kind);
                (h.start as usize, end as usize)
            })
            .collect()
    }

    /// The heap `handle` (a descriptor's address, a root table's) lies in, and the entry's index.
    pub fn heap_at(&self, handle: u64) -> Option<(Rc<NativeHeap<B>>, usize)> {
        self.heaps.borrow().iter().find_map(|h| {
            let index = (handle.checked_sub(h.start)? / Self::step(h.kind)) as usize;
            (index < h.count).then(|| (h.clone(), index))
        })
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::type_complexity)]
    pub(super) fn heap_at_readable(&self, handle: u64) -> Option<(Rc<NativeHeap<B>>, usize, bool, u64, u64)> {
        self.heaps.borrow().iter().find_map(|h| {
            let step = Self::step(h.kind);
            let index = (handle.checked_sub(h.start)? / step) as usize;
            (index < h.count).then(|| {
                let end = h.start + h.count as u64 * step;
                let readable = self.records_readable(h);
                (h.clone(), index, readable, end, step)
            })
        })
    }

    /// The record the entry at `handle` was last mirrored from, if it was.
    #[cfg(target_os = "macos")]
    pub(crate) fn mirrored_record(&self, handle: u64) -> Option<[u8; 12]> {
        let (heap, index) = self.heap_at(handle)?;
        heap.mirrored.borrow().get(&index).map(|stamp| stamp.record)
    }

    /// The title released the heap whose descriptors start at `start`.
    pub fn drop_heap(&self, start: u64) {
        self.clean_tables.invalidate(start, 0, usize::MAX);
        // Lists recorded earlier may still bind it: its memory is the title's to free now.
        self.heaps.borrow_mut().retain(|h| {
            if h.start == start {
                h.records.set(super::list::Records::Released);
                h.page_watch.borrow_mut().disarm();
            }
            h.start != start
        });
    }

    /// The title released resource object `key`: later views naming it decode to nothing.
    pub fn forget_resource(&self, key: usize) {
        self.forget_cached_resource(key);
        self.forget_marks(key);
        self.resources.borrow_mut().remove(&key);
        self.resources_changed(key);
        self.depths.borrow_mut().remove(&key);
        if self.twins.borrow_mut().remove(&key).is_some() {
            self.twins_version.set(self.twins_version.get().wrapping_add(1));
        }
        self.clearable.borrow_mut().remove(&key);
    }

    fn resources_changed(&self, key: usize) {
        let epoch = self.resources_epoch.get().checked_add(1).expect("resource version overflow");
        self.resources_epoch.set(epoch);
        let mut versions = self.resource_versions.borrow_mut();
        let resources = self.resources.borrow();
        #[cfg(target_os = "macos")]
        if let Some((version, buffers)) = self.bake_buffers.borrow_mut().as_mut() {
            if let Some(Res::Buffer(addr, len)) = resources.get(&key) {
                std::sync::Arc::make_mut(buffers).insert(key, Res::Buffer(*addr, *len));
                *version = epoch;
            } else if buffers.contains_key(&key) {
                std::sync::Arc::make_mut(buffers).remove(&key);
                *version = epoch;
            }
        }
        if resources.contains_key(&key) {
            versions.insert(key, epoch);
        } else {
            versions.remove(&key);
        }
        drop(resources);
        drop(versions);
        // Exact per-slot `HeapPageWatch` invalidation for every descriptor heap slot referencing
        // this texture so unrelated `resources_epoch` bumps need not wipe all image pages.
        for heap in self.heaps.borrow().iter() {
            for index in heap.entries_of(key) {
                heap.invalidate_page_watch_slot(index);
            }
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn bake_buffer_snapshot(&self) -> (u64, BakeBuffers) {
        self.bake_buffers
            .borrow_mut()
            .get_or_insert_with(|| {
                let buffers = self
                    .resources
                    .borrow()
                    .iter()
                    .filter_map(|(&key, value)| match value {
                        Res::Buffer(addr, len) => Some((key, Res::Buffer(*addr, *len))),
                        Res::Texture(_) => None,
                    })
                    .collect();
                (self.resources_epoch.get(), std::sync::Arc::new(buffers))
            })
            .clone()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn bake_buffer_epoch(&self) -> Option<u64> {
        self.bake_buffers.borrow().as_ref().map(|(epoch, _)| *epoch)
    }

    pub(crate) fn resource_version(&self, key: usize) -> u64 {
        self.resource_versions.borrow().get(&key).copied().unwrap_or(0)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn resource_versions_borrow(&self) -> std::cell::Ref<'_, CacheMap<usize, u64>> {
        self.resource_versions.borrow()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn resources_epoch(&self) -> u64 {
        self.resources_epoch.get()
    }

    /// Map / heap-pair / write epochs that stamp an off-lock binding footprint (`list_local`).
    #[cfg(target_os = "macos")]
    #[inline]
    pub(crate) fn binding_capture_epochs(&self) -> BindingCaptureEpochs {
        BindingCaptureEpochs {
            map: self.memory.generation(),
            heap: self.contract.borrow().pairs.epoch,
            write: self.resources_epoch.get(),
        }
    }

    /// Fail-closed: the footprint is usable only while all three epochs still match.
    #[cfg(target_os = "macos")]
    #[inline]
    pub(crate) fn binding_capture_valid(&self, stamped: BindingCaptureEpochs) -> bool {
        stamped == self.binding_capture_epochs()
    }

    /// Make off-lock footprint stores visible to `TITLE` (pairs with ARM `dmb ishst`).
    #[cfg(target_os = "macos")]
    #[inline]
    pub(crate) fn publish_binding_capture(&self) {
        std::sync::atomic::fence(Ordering::Release);
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(crate) fn image_mirrored_version(&self) -> u64 {
        self.image_mirrored_ver.get()
    }

    #[inline]
    pub(super) fn bump_image_mirrored_ver(&self) {
        self.image_mirrored_ver
            .set(self.image_mirrored_ver.get().wrapping_add(1));
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn guest_descriptors_on(&self) -> bool {
        self.guest_mode != PrepMode::Off
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn set_guest_mode_on_for_tests(&mut self) {
        self.guest_mode = PrepMode::On;
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn records_readable_heap(&self, heap: &NativeHeap<B>) -> bool {
        self.records_readable(heap)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn step_bytes(kind: HeapKind) -> u64 {
        Self::step(kind)
    }

    /// Only decode dependencies when actually mirroring, never on an unchanged table scan.
    fn stamp_of(&self, record: [u8; 12], memory: u64, epoch: u64, view: &crate::descriptor::View) -> MirrorStamp {
        use crate::descriptor::View;
        let key = match view {
            View::Shader(r, _) | View::Unordered(r, 0, _) => Some(*r),
            View::Placed(_, res, d) if res[0] > 1 => {
                let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                Some(super::textures::placed_key(address, res))
            }
            // A UAV counter is a second resource: descriptor::forget of either invalidates
            // the record. Address-only views and samplers have no single resource key.
            _ => None,
        };
        MirrorStamp::new(
            record,
            memory,
            epoch,
            false,
            false,
            false,
            key.map(|key| (key, self.resource_version(key))),
        )
    }

    /// Fast path shared by device writes and table checks. Keep the pool generation for every
    /// kind except fixed null buffers, including placed images: glue resolves their backing
    /// memory through the pool table.
    fn mirror_current(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        // A direct record's generation hashes its payload. Only a full V# match can reuse it.
        #[cfg(target_os = "macos")]
        if crate::descriptor::is_direct_guest_record(&record) {
            return false;
        }
        let mirrored = heap.mirrored.borrow();
        let Some(stamp) = mirrored.get(&index) else { return false };
        if stamp.record != record {
            return false;
        }
        self.stamp_current(stamp, memory, epoch)
    }

    fn stamp_current(&self, stamp: &MirrorStamp, memory: u64, epoch: u64) -> bool {
        if stamp.fixed_null() {
            return true;
        }
        if !stamp.memory_independent() && !self.mem_dep_current(stamp.memory, memory) {
            return false;
        }
        if stamp.is_direct_pool() { return true; }
        self.stamp_resources_current(stamp, epoch)
    }

    #[inline(always)]
    fn stamp_current_with_versions<'a>(
        &'a self,
        stamp: &MirrorStamp,
        memory: u64,
        epoch: u64,
        versions: &mut Option<std::cell::Ref<'a, CacheMap<usize, u64>>>,
    ) -> bool {
        if stamp.fixed_null() {
            return true;
        }
        if !stamp.memory_independent() && !self.mem_dep_current(stamp.memory, memory) {
            return false;
        }
        if stamp.is_direct_pool() {
            return true;
        }
        self.stamp_resources_current_with_versions(stamp, epoch, versions)
    }

    /// Whether a mem-dep validation stamp is still current under [`Self::mem_dep_floor`].
    /// Only generations already inspected by `refresh_spans()` (`<= span_generation`) are proven
    /// remap-free across `[mem_dep_floor ..= span_generation]`; an uninspected `current` fails
    /// closed unless `validated == current`.
    #[inline(always)]
    fn mem_dep_current(&self, validated: u64, current: u64) -> bool {
        if validated == current {
            return true;
        }
        let span_gen = self.span_generation.get();
        span_gen != u64::MAX
            && current <= span_gen
            && validated >= self.mem_dep_floor.get()
            && validated <= current
    }

    /// Effective floor for floor-aware caches (`GuestHeap::promoted_slots`, `DirectTypedCache`):
    /// returns `mem_dep_floor` once `refresh_spans()` has inspected `memory`, or fails closed to
    /// `memory` when `memory` has not been inspected yet.
    #[inline(always)]
    pub(super) fn mem_dep_effective_floor(&self, memory: u64) -> u64 {
        let span_gen = self.span_generation.get();
        if span_gen != u64::MAX && memory <= span_gen {
            self.mem_dep_floor.get()
        } else {
            memory
        }
    }

    /// Validation for `mirror_cache` entries: checks `memory_independent`, `fixed_null`, or
    /// revalidated `c.memory` against [`Self::mem_dep_floor`], plus resource version / epoch.
    #[inline(always)]
    fn cached_entry_current(
        &self,
        c: &mirror_cache::CachedMirror<B::Descriptor>,
        memory: u64,
        epoch: u64,
    ) -> bool {
        if c.stamp.fixed_null() {
            return true;
        }
        if !c.stamp.memory_independent() && !self.mem_dep_current(c.memory.get(), memory) {
            return false;
        }
        self.stamp_resources_current(&c.stamp, epoch)
    }

    #[inline(always)]
    fn cached_entry_current_with_versions<'a>(
        &'a self,
        c: &mirror_cache::CachedMirror<B::Descriptor>,
        memory: u64,
        epoch: u64,
        versions: &mut Option<std::cell::Ref<'a, CacheMap<usize, u64>>>,
    ) -> bool {
        if c.stamp.fixed_null() {
            return true;
        }
        if !c.stamp.memory_independent() && !self.mem_dep_current(c.memory.get(), memory) {
            return false;
        }
        self.stamp_resources_current_with_versions(&c.stamp, epoch, versions)
    }

    #[inline]
    fn stamp_resources_current(&self, stamp: &MirrorStamp, epoch: u64) -> bool {
        if stamp.resource_independent() || stamp.epoch.get() == epoch {
            return true;
        }
        if let Some((key, version)) = stamp.resources()
            && self.resource_version(key) == version
        {
            stamp.epoch.set(epoch);
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::StampRevalidated, 1); }
            return true;
        }
        false
    }

    #[inline(always)]
    fn stamp_resources_current_with_versions<'a>(
        &'a self,
        stamp: &MirrorStamp,
        epoch: u64,
        versions: &mut Option<std::cell::Ref<'a, CacheMap<usize, u64>>>,
    ) -> bool {
        if stamp.resource_independent() || stamp.epoch.get() == epoch {
            return true;
        }
        if let Some((key, version)) = stamp.resources() {
            let rv = versions.get_or_insert_with(|| self.resource_versions.borrow());
            if rv.get(&key).copied().unwrap_or(0) == version {
                stamp.epoch.set(epoch);
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::StampRevalidated, 1);
                }
                return true;
            }
        }
        false
    }

    /// The title released texture `key` for good (its object's last reference, or the pool it was
    /// placed in). Clears retained heap views, but keeps
    /// their old stamps until a record rewrite or registration names the replacement.
    /// Left as they were, they kept the host texture alive and resident until the title happened
    /// to write another view there, so the memory the GPU holds wired grew with play time.
    /// A cleared entry is written again when the title writes another record there, or makes a
    /// texture at this address again ([`Self::register_texture`]). Its old record is not: it may
    /// name the next object at this address, of a format the view cannot be made over.
    pub fn release_resource(&self, key: usize) {
        self.release_resource_inner(key, false);
    }

    /// Zeroes `heap`'s companion side tables (`addresses`, `strides`, `sampler_words`) at `index`
    /// only when `side_table_nonzero[index]` is set, clearing the bit.
    fn zero_side_tables_if_nonzero(heap: &NativeHeap<B>, index: usize) {
        if !heap.take_side_table_nonzero(index) {
            return;
        }
        if let Some(pages) = heap.addresses.borrow().as_ref() {
            pages.write_at(8 * index, &[0; 8]);
        }
        if let Some(pages) = heap.strides.borrow().as_ref() {
            Self::write_stride_words(pages, index, 0, 0);
        }
        if heap.kind == HeapKind::Sampler
            && let Some(pages) = heap.sampler_words.borrow().as_ref()
        {
            pages.write_at(4 * index, &[0; 4]);
        }
    }

    /// Eviction can revive an unchanged record; final release waits for a replacement.
    fn release_resource_inner(&self, key: usize, remirror: bool) {
        self.forget_cached_resource(key);
        self.forget_marks(key);
        let removed = self.resources.borrow_mut().remove(&key);
        if removed.is_some() {
            self.resources_changed(key);
        }
        let retired_own = if let Some(Res::Buffer(addr, _)) = removed {
            self.own
                .borrow_mut()
                .remove(&(addr, key))
                .and_then(|entry| entry.wrap.map(|wrap| (addr, entry.stop, wrap)))
        } else {
            None
        };
        let texture = matches!(removed, Some(Res::Texture(_)));
        let buffer = matches!(removed, Some(Res::Buffer(..)));
        self.depths.borrow_mut().remove(&key);
        if self.twins.borrow_mut().remove(&key).is_some() {
            self.twins_version.set(self.twins_version.get().wrapping_add(1));
        }
        self.twin_remirror.borrow_mut().retain(|&k| k != key);
        self.clearable.borrow_mut().remove(&key);
        if buffer {
            self.typed_content_cache.borrow_mut().clear();
            for heap in self.heaps.borrow().iter() {
                let entries = heap.take_own_entries(key);
                if entries.is_empty() {
                    continue;
                }
                for index in entries {
                    if heap
                        .mirrored
                        .borrow_mut()
                        .remove(&index)
                        .is_some_and(|st| st.resources().is_some())
                    {
                        self.bump_image_mirrored_ver();
                    }
                    heap.pending_mirror.borrow_mut().remove(&index);
                    heap.title_views.borrow_mut().remove(&index);
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    Self::forget_views(heap, index);
                    self.clean_tables.invalidate(heap.start, index, index + 1);
                    heap.invalidate_page_watch_slot(index);
                    self.backend.clear_entry(&heap.heap, index);
                    Self::zero_side_tables_if_nonzero(heap, index);
                    heap.set_cleared_zero(index);
                    self.cleared.set(self.cleared.get() + 1);
                }
                // Reconcile the cleared slots into the backend's completion queue now so an idle
                // heap cannot pin the buffer's backing memory after GPU work finishes.
                self.backend.flush_heap(&heap.heap);
            }
            if let Some((start, stop, wrap)) = retired_own {
                #[cfg(not(target_os = "macos"))]
                let _ = (start, stop);
                let OwnWrap { buf, released, guard } = wrap;
                drop(buf);
                self.pending_own.borrow_mut().push(PendingOwnWrap {
                    #[cfg(target_os = "macos")]
                    start,
                    #[cfg(target_os = "macos")]
                    stop,
                    released,
                    mark: self.backend.work_mark(),
                    _guard: guard,
                });
                self.refresh_pending_own();
            }
            return;
        }
        if !texture {
            return;
        }
        for heap in self.heaps.borrow().iter() {
            let entries = heap.take_entries(key);
            if entries.is_empty() {
                continue;
            }
            self.bump_image_mirrored_ver();
            for index in entries {
                if remirror {
                    heap.mirrored.borrow_mut().remove(&index);
                    heap.pending_mirror.borrow_mut().remove(&index);
                    heap.title_views.borrow_mut().remove(&index);
                    Self::forget_views(heap, index);
                    self.clean_tables.invalidate(heap.start, index, index + 1);
                    heap.invalidate_page_watch_slot(index);
                }
                heap.typed_pending.borrow_mut().set(index, false, false);
                self.backend.clear_entry(&heap.heap, index);
                if remirror {
                    Self::zero_side_tables_if_nonzero(heap, index);
                    heap.set_cleared_zero(index);
                }
                self.cleared.set(self.cleared.get() + 1);
            }
            if remirror {
                // An idle heap may never be bound again. Reconcile before releasing the texture
                // so the backend can retire its allocations behind the in-flight work (#1095).
                self.backend.flush_heap(&heap.heap);
            }
        }
    }

    /// Reclaims backend objects whose GPU work has completed and prunes released `own_buffer`
    /// wraps once both their work mark has landed and the backend has dropped the buffer.
    fn refresh_pending_own(&self) {
        #[cfg(target_os = "macos")]
        let any_held = !self.held_memory.borrow().0.is_empty();
        #[cfg(not(target_os = "macos"))]
        let any_held = false;
        if self.pending_own.borrow().is_empty() && !any_held {
            return;
        }
        self.backend.reclaim_completed();
        let need_flush = self.pending_own.borrow().iter().any(|w| {
            !w.released.load(Ordering::Acquire)
                && pool_may_go(w.mark, |m| self.backend.work_done(m))
        });
        if need_flush {
            for heap in self.heaps.borrow().iter() {
                self.backend.flush_heap(&heap.heap);
            }
            self.backend.reclaim_completed();
        }
        self.pending_own.borrow_mut().retain(|w| {
            !w.released.load(Ordering::Acquire)
                || !pool_may_go(w.mark, |m| self.backend.work_done(m))
        });
    }

    /// Keeps `raw` alive until every overlapping `own_buffer` wrap has been released by the
    /// backend and its submitted GPU work has finished; returns `Some(raw)` immediately if no
    /// wrap overlaps it (the caller drops `raw` outside any host lock).
    #[cfg(target_os = "macos")]
    pub(crate) fn defer_or_return_memory(
        &self,
        raw: crate::resource::RawMemory,
    ) -> Option<crate::resource::RawMemory> {
        self.refresh_pending_own();
        let mem_start = raw.address();
        let mem_end = mem_start.saturating_add(raw.len());
        let mut waits = Vec::new();
        for (&(start, _), entry) in self.own.borrow().iter() {
            if mem_start < entry.stop
                && start < mem_end
                && let Some(wrap) = &entry.wrap
            {
                waits.push((wrap.released.clone(), None));
            }
        }
        for w in self.pending_own.borrow().iter() {
            if mem_start < w.stop && w.start < mem_end {
                waits.push((w.released.clone(), w.mark));
            }
        }
        if waits.is_empty() {
            return Some(raw);
        }
        let entry = HeldMemory { memory: raw, waits };
        if entry.is_ready(&self.backend) {
            return Some(entry.memory);
        }
        self.held_memory.borrow_mut().0.push(entry);
        None
    }

    /// Returns deferred host-memory allocations whose overlapping no-copy wraps have all been
    /// released by the backend and whose GPU work has finished. Callers drop the returned
    /// allocations on a title thread outside `TITLE`.
    #[cfg(target_os = "macos")]
    pub(crate) fn take_ready_memory(&self) -> Vec<crate::resource::RawMemory> {
        self.refresh_pending_own();
        let mut held = self.held_memory.borrow_mut();
        if held.0.is_empty() {
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut keep = Vec::with_capacity(held.0.len());
        for entry in held.0.drain(..) {
            if entry.is_ready(&self.backend) {
                ready.push(entry.memory);
            } else {
                keep.push(entry);
            }
        }
        held.0 = keep;
        ready
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn has_ready_memory_for_test(&self) -> bool {
        self.refresh_pending_own();
        self.held_memory.borrow().0.iter().any(|e| e.is_ready(&self.backend))
    }

    /// What the host noted of texture `key`, which is gone for good (the next object at its
    /// address starts afresh).
    fn forget_marks(&self, key: usize) {
        self.evicted.borrow_mut().remove(&key);
        self.covered.borrow_mut().remove(&key);
        self.unordered.borrow_mut().remove(&key);
        self.gpu_written_sticky.borrow_mut().remove(&key);
        self.gpu_written.borrow_mut().remove(&key);
    }

    /// Gives up the host texture of `key` under the texture budget: as [`Self::release_resource`]
    /// but cleared entries lose their stamps too, so an unchanged record asks for the texture
    /// again ([`Self::take_wanted`]). Backend clears retire their allocations through the heap's
    /// existing residency reconciliation; they do not edit a residency set directly.
    pub(crate) fn evict_texture(&self, key: usize) {
        self.release_resource_inner(key, true);
        self.evicted.borrow_mut().insert(key);
        #[cfg(target_os = "macos")]
        self.texture_give_ups.set(self.texture_give_ups.get().wrapping_add(1));
    }

    /// A later placement owns this copy's memory. Keep its records null, including copies of
    /// them into other entries, until an explicit title placement authorizes another copy.
    ///
    /// With [`history_cover`] (default ON): refuse while a live table still names `key` as a UAV
    /// or history SRV — clearing that side nulls TAA / RTGI temporal history.
    pub(crate) fn cover_texture(&self, key: usize) {
        if history_cover::on() && self.texture_in_use(key) {
            history_cover::note_prevented();
            return;
        }
        self.release_resource_inner(key, true);
        self.covered.borrow_mut().insert(key);
        #[cfg(target_os = "macos")]
        self.texture_give_ups.set(self.texture_give_ups.get().wrapping_add(1));
    }

    /// Whether heap entry `index` shows a history / GPU-written texture (remirror budget bypass).
    fn slot_is_history(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        let Some(key) = heap.shows_at(index) else {
            return false;
        };
        self.unordered.borrow().contains(&key)
            || self.gpu_written.borrow().contains(&key)
            || self.gpu_written_sticky.borrow().contains(&key)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn texture_give_ups(&self) -> u64 {
        self.texture_give_ups.get()
    }

    pub(crate) fn is_covered(&self, key: usize) -> bool {
        self.covered.borrow().contains(&key)
    }

    pub(crate) fn placed_again(&self, key: usize) {
        self.covered.borrow_mut().remove(&key);
    }

    /// Whether `key` was given up under the texture budget and not made again since.
    pub(crate) fn is_evicted(&self, key: usize) -> bool {
        self.evicted.borrow().contains(&key)
    }

    /// The evicted textures entries named since the last call (`Title` makes them again).
    pub(crate) fn take_wanted(&self) -> Vec<usize> {
        std::mem::take(&mut self.wanted.borrow_mut())
    }

    /// Queue texture `key` for the sample-ready upload round flushed before commit.
    pub(crate) fn queue_sample_upload(&self, key: usize) {
        let mut q = self.sample_uploads.borrow_mut();
        if !q.contains(&key) {
            q.push(key);
        }
    }

    /// Keys [`Self::queue_sample_upload`] collected since the last take.
    pub(crate) fn take_sample_uploads(&self) -> Vec<usize> {
        std::mem::take(&mut self.sample_uploads.borrow_mut())
    }

    /// Consult [`NativeHeap::sample_entry_ready`] and force a mirror or queue an upload.
    #[cfg(target_os = "macos")]
    pub(crate) fn ensure_sample_entry_ready(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        live_pool_gen: u64,
        stage: &'static str,
    ) {
        if !super::textures::sample_ready::on() {
            return;
        }
        match heap.sample_entry_ready(index, live_pool_gen) {
            Ok(()) => {}
            Err(super::textures::SampleContentStage::Alias) => {
                self.mirror_index(heap, index);
                super::textures::sample_ready::note_forced_mirror(index, live_pool_gen, stage);
            }
            Err(super::textures::SampleContentStage::Upload) => {
                if let Some(key) = heap.shows_at(index) {
                    self.queue_sample_upload(key);
                }
                self.mirror_index(heap, index);
                super::textures::sample_ready::note_upload_attached(index, live_pool_gen, stage);
            }
            Err(super::textures::SampleContentStage::Dependency) => {}
        }
    }

    /// Sample-ready check for pending / shown entries in `at..end` (mirrored shown included so
    /// Title's mip-content follow-up can run on the same set).
    #[cfg(target_os = "macos")]
    pub(crate) fn ensure_sample_ready_span(
        &self,
        heap: &NativeHeap<B>,
        at: usize,
        end: usize,
        live_pool_gen: u64,
        stage: &'static str,
    ) {
        if !super::textures::sample_ready::on() {
            return;
        }
        let mut indices = Vec::new();
        heap.pending_mirror
            .borrow()
            .for_each_in(at..end, |i, _| indices.push(i));
        for (i, _) in heap.shown_entries() {
            if i >= at && i < end {
                indices.push(i);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        for index in indices {
            self.ensure_sample_entry_ready(heap, index, live_pool_gen, stage);
        }
    }

    /// Upload textures queued by sample-ready checks into a round the commit waits on.
    #[cfg(target_os = "macos")]
    fn flush_sample_uploads(&self) {
        let keys = self.take_sample_uploads();
        if keys.is_empty() {
            return;
        }
        let round = baremetal_metal::gfx::upload_rounds::start();
        for key in keys {
            let Some(info) = texture_info_of(key) else {
                continue;
            };
            let resources = self.resources.borrow();
            let Some(Res::Texture(tex)) = resources.get(&key) else {
                continue;
            };
            let tiled = super::textures::read_memory(info.memory, info.size.min(1 << 26));
            let _ = super::textures::upload(&self.backend, tex, &info, &tiled);
        }
        baremetal_metal::gfx::upload_rounds::done(round);
    }

    /// Whether an entry ever showed texture `key` for unordered access.
    pub(crate) fn ever_unordered(&self, key: usize) -> bool {
        self.unordered.borrow().contains(&key)
    }

    /// Whether a heap entry shows texture `key` (shaders index heaps themselves, so a texture an
    /// entry shows counts as used), or ever showed it for unordered access.
    pub(crate) fn texture_in_use(&self, key: usize) -> bool {
        self.unordered.borrow().contains(&key) || self.heaps.borrow().iter().any(|h| h.shows_texture(key))
    }

    /// For `BAREMETAL_TRACE_STALE`: how many heap entries show a texture, and of those the ones
    /// written for another version of their key than the one registered now (the key was
    /// forgotten, or its texture made again, and nothing wrote the entry since: it still shows
    /// the old host texture), counted by key and the version their stamp names.
    pub(crate) fn stale_entries(&self) -> (usize, HashMap<(usize, u64), u32>) {
        let (mut shown, mut stale) = (0, HashMap::new());
        for heap in self.heaps.borrow().iter() {
            let mirrored = heap.mirrored.borrow();
            for (index, key) in heap.shown_entries() {
                shown += 1;
                let version = match mirrored.get(&index).and_then(|s| s.resources()) {
                    Some((k, v)) if k == key => v,
                    _ => continue,
                };
                if self.resource_version(key) != version {
                    *stale.entry((key, version)).or_default() += 1;
                }
            }
        }
        (shown, stale)
    }

    /// The version of `key`'s registration (0: not registered), which entry stamps name.
    pub(crate) fn version_of(&self, key: usize) -> u64 {
        self.resource_version(key)
    }

    /// Heap entries cleared so far because the texture they showed was released.
    pub fn cleared(&self) -> u64 {
        self.cleared.get()
    }

    /// What the descriptor heaps keep resident, each allocation counted once over all of them,
    /// split by whether a bound table named it within the last `idle_frames` frames
    /// (`BAREMETAL_TRACE_HEAP_SET`): `[all, idle, never]`, each `(textures, texture bytes, buffers,
    /// buffer bytes)`.
    /// shortcut: entries a shader reaches by indexing the heap itself are never "named" here, so
    /// `idle` and `never` are upper bounds.
    pub fn heap_set_report(&self, idle_frames: u32) -> Option<[(usize, u64, usize, u64); 3]> {
        let now = (crate::frame::current() as u32).saturating_add(1);
        let before = now.saturating_sub(idle_frames).max(1);
        let mut merged = std::collections::HashMap::<usize, HeapAllocation>::new();
        let mut any = false;
        for h in self.heaps.borrow().iter() {
            let Some(all) = self.backend.heap_allocations(&h.heap, &h.used.borrow()) else { continue };
            any = true;
            for a in all {
                merged.entry(a.id).and_modify(|m| m.latest = m.latest.max(a.latest)).or_insert(a);
            }
        }
        any.then(|| {
            let mut r = [(0, 0, 0, 0); 3];
            for a in merged.values() {
                let kinds = [true, a.latest != 0 && a.latest < before, a.latest == 0];
                for (k, hit) in kinds.into_iter().enumerate() {
                    if hit {
                        let e = &mut r[k];
                        if a.texture {
                            e.0 += 1;
                            e.1 += a.bytes;
                        } else {
                            e.2 += 1;
                            e.3 += a.bytes;
                        }
                    }
                }
            }
            r
        })
    }

    /// Whether resource object `key` is registered (as a buffer or a texture).
    pub fn knows(&self, key: usize) -> bool {
        self.resources.borrow().contains_key(&key)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn texture_at(&self, key: usize) -> Option<Rc<B::Texture>> {
        match self.resources.borrow().get(&key) {
            Some(Res::Texture(t)) => Some(t.clone()),
            _ => None,
        }
    }

    fn step(kind: HeapKind) -> u64 {
        u64::from(crate::descriptor::increment(u32::from(kind == HeapKind::Sampler)).unwrap_or(32))
    }

    /// The title wrote a view at descriptor `handle` (the call `descriptor::mirror` makes on
    /// D3D12): decode its record and write the backend's entry, or reuse an already current
    /// entry; returns whether either succeeded. A buffer view of memory in no pool gets the
    /// null view (no bytes) and the error:
    /// left as it was, the entry would still show the buffer an earlier view named there, which
    /// the title may have given to something else since, and the shader would read and write it.
    /// The entry is not marked mirrored, so the real view is written once the memory is mapped.
    /// Undecodable records and image or sampler views the host cannot make still leave the entry
    /// as it was: a buffer in a texture or sampler entry is not something to hand the GPU.
    pub fn mirror(&self, handle: u64) -> Result<bool, String> {
        self.mirror_expected(handle, None)
    }

    /// [`Self::mirror`], skipping the slot if `expected` is `Some` and the slot's current 12-byte
    /// record no longer matches it (a deferred write superseded before drain).
    pub(crate) fn mirror_expected(&self, handle: u64, expected: Option<[u8; 12]>) -> Result<bool, String> {
        #[cfg(target_os = "macos")]
        let _mirror = self.trace_mirrors.then(|| Timer::counted(Metric::Mirror, Metric::Mirrors));
        let Some((heap, index)) = self.heap_at(handle) else { return Ok(false) };
        self.clean_tables.invalidate(heap.start, index, index + 1);
        // Capture before resolving; a concurrent mapping change cannot certify old memory.
        let readable = self.records_readable(&heap);
        let record = if readable {
            // SAFETY: the heap's whole range is readable, and `index` is inside it.
            unsafe { record_loaded(handle) }
        } else {
            #[cfg(target_os = "macos")]
            let _read = self.trace_mirrors.then(|| Timer::counted(Metric::SafeRead, Metric::SafeReads));
            record_at(handle)
        };
        if expected.is_some_and(|want| !same_record(&record, &want)) {
            return Ok(false);
        }
        heap.invalidate_page_watch_slot(index);
        let guest_slot = if self.guest_heap(&heap) && index < heap.count {
            let ptr = (heap.start + index as u64 * 32) as *const u8;
            if readable {
                // SAFETY: caller verified heap readability and `index < heap.count`.
                let head = unsafe { read_volatile_16(ptr) };
                (head[..4] == baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes()
                    && head[12..16] != [0; 4])
                    .then(|| {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                        // SAFETY: `index < heap.count` guarantees bytes 16..32 are live.
                        let tail = unsafe { read_volatile_16(ptr.add(16)) };
                        let mut slot = [0u8; 32];
                        slot[..16].copy_from_slice(&head);
                        slot[16..].copy_from_slice(&tail);
                        slot
                    })
            } else {
                self.guest_slot(&heap, index, false)
            }
        } else {
            None
        };
        #[cfg(target_os = "macos")]
        if self.guest_heap(&heap) && guest_descriptors::unpublished_direct(record, guest_slot.as_ref()) {
            return Ok(true);
        }
        if self.guest_claim_or_clear(&heap, index, record, guest_slot) {
            self.forget_guest_stamp(&heap, index);
            return Ok(true);
        }
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        #[cfg(target_os = "macos")]
        let direct_guest = crate::descriptor::is_direct_guest_record(&record);
        #[cfg(not(target_os = "macos"))]
        let direct_guest = false;
        if !direct_guest {
            if self.mirror_current(&heap, index, record, memory, epoch) {
                #[cfg(target_os = "macos")]
                if self.trace_mirrors { frame_time::count(Metric::MirrorSame, 1); }
                return Ok(true);
            }
            let has_stamp = heap.mirrored.borrow().contains_key(&index);
            if !has_stamp {
                if record == [0; 12] || is_freelist_slot(&record, heap.count) {
                    return Ok(false);
                }
                if record_tag(&record) != baremetal_backend::guest_descriptor::VIEW_TAG
                    && !heap.slot_has_views(index)
                    && ((cleared_zero_skip_enabled() && heap.is_cleared_zero(index))
                        || self.foreign_miss_hit(&record))
                {
                    return Ok(false);
                }
            }
        }
        if self.quick_mirrors(&heap) {
            let quick = {
                let resources = self.resources.borrow();
                if direct_guest {
                    #[cfg(target_os = "macos")]
                    {
                        let view = guest_slot
                            .as_ref()
                            .and_then(crate::descriptor::direct_guest_view)
                            .or_else(|| {
                                self.read_direct_guest_slot(&heap, index)
                                    .and_then(|s| crate::descriptor::direct_guest_view(&s))
                            });
                        view.as_ref().map_or(Quick::General, |v| Self::classify(Ok(v), &resources))
                    }
                    #[cfg(not(target_os = "macos"))]
                    unreachable!()
                } else {
                    // The view table's lock is held for the decode alone, never across a write.
                    let views = crate::descriptor::view_records();
                    Self::classify(views.get(record), &resources)
                }
            };
            if let Some(done) = self.mirror_quick(&heap, index, record, quick, memory, epoch) {
                return done;
            }
        }
        self.mirror_record(&heap, index, record, memory, epoch)
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::type_complexity)]
    pub(super) fn mirror_expected_batch(
        &self,
        ops: &[(Rc<NativeHeap<B>>, usize, u64, bool, [u8; 12])],
    ) -> Vec<(u64, String)> {
        let mut failed = Vec::new();
        if ops.is_empty() {
            return failed;
        }
        let _mirror = self.trace_mirrors.then(|| {
            frame_time::count(Metric::Mirrors, ops.len() as u64);
            Timer::new(Metric::Mirror)
        });
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();
        // Reuse remirror scratch so steady-state drain allocates no Vecs.
        let mut quick = self.quick.take();
        let mut cached_hits = self.quick_cached.take();
        let mut views_scratch = self.quick_views.replace(quick_run::Views::new());
        let mut run_start = 0;
        while run_start < ops.len() {
            let heap = &ops[run_start].0;
            let mut run_end = run_start + 1;
            while run_end < ops.len() && Rc::ptr_eq(heap, &ops[run_end].0) {
                run_end += 1;
            }
            let guest_heap = self.guest_heap(heap);
            let mut guest_state = guest_heap.then(|| heap.guest.borrow_mut());
            if let Some(guest_state) = guest_state.as_deref_mut() {
                guest_state.sync_promoted_memory(self.mem_dep_effective_floor(memory));
            }
            let mut direct_batch_init = false;
            let mut direct_batch = None;
            let mut stale = std::mem::take(&mut *self.guest_stale.borrow_mut());
            stale.clear();
            let mut to_clear = std::mem::take(&mut *self.guest_clear.borrow_mut());
            to_clear.clear();
            quick.clear();
            let mut local_mirror_same = 0u64;
            {
                let mirrored = heap.mirrored.borrow();
                let pending = guest_heap.then(|| heap.pending_mirror.borrow());
                let has_pending = pending.as_ref().is_some_and(|p| !p.is_empty());
                let slot_views = heap.slot_has_views.borrow();
                let cleared_zero = heap.cleared_zero.borrow();
                let foreign_miss = self.foreign_miss.borrow();
                let mut resource_versions = None;
                let cz_skip = cleared_zero_skip_enabled();
                const HEAD_CHUNK: usize = 64;
                let mut heads = [std::mem::MaybeUninit::<[u8; 16]>::uninit(); HEAD_CHUNK];
                for chunk in ops[run_start..run_end].chunks(HEAD_CHUNK) {
                    let mut any_guest = false;
                    let mut match_mask = 0u64;
                    let mut guest_mask = 0u64;
                    if guest_heap {
                        for (ci, (_, index, handle, readable, want)) in chunk.iter().enumerate() {
                            if *readable && *index < heap.count {
                                // SAFETY: `*readable` covers the live heap and `*index < heap.count`.
                                let head = unsafe { read_volatile_16(*handle as *const u8) };
                                let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
                                if same_record(&record, want) {
                                    // SAFETY: `ci < chunk.len() <= HEAD_CHUNK`.
                                    unsafe {
                                        heads.get_unchecked_mut(ci).write(head);
                                    }
                                    match_mask |= 1u64 << ci;
                                    if head[..4] == view_tag && head[12..16] != [0; 4] {
                                        guest_mask |= 1u64 << ci;
                                        any_guest = true;
                                    }
                                }
                            }
                        }
                        if any_guest {
                            // One Acquire fence per chunk orders all Pass-1 `head` loads before
                            // all Pass-2 `tail` loads across direct-guest slots in `chunk`.
                            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                        }
                    }
                    for (ci, (_, index, handle, readable, want)) in chunk.iter().enumerate() {
                        self.clean_tables.invalidate(heap.start, *index, *index + 1);
                        let (record, guest) = if *readable {
                            if guest_heap && *index < heap.count {
                                if (match_mask & (1u64 << ci)) == 0 {
                                    continue;
                                }
                                // SAFETY: `match_mask` bit `ci` was set right after writing `heads[ci]`.
                                let head = unsafe { heads.get_unchecked(ci).assume_init() };
                                let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
                                let slot = ((guest_mask & (1u64 << ci)) != 0).then(|| {
                                    // SAFETY: `*index < heap.count` guarantees bytes 16..32 are live,
                                    // and the hoisted chunk-level Acquire fence ordered `head` before `tail`.
                                    let tail = unsafe { read_volatile_16((*handle as *const u8).add(16)) };
                                    let mut slot = [0u8; 32];
                                    slot[..16].copy_from_slice(&head);
                                    slot[16..].copy_from_slice(&tail);
                                    slot
                                });
                                (record, slot)
                            } else {
                                // SAFETY: `*readable` covers the heap and `*handle` is inside it.
                                let record = unsafe { record_loaded(*handle) };
                                if !same_record(&record, want) {
                                    continue;
                                }
                                (record, None)
                            }
                        } else {
                            let record = {
                                let _read = self
                                    .trace_mirrors
                                    .then(|| Timer::counted(Metric::SafeRead, Metric::SafeReads));
                                record_at(*handle)
                            };
                            if !same_record(&record, want) {
                                continue;
                            }
                            let slot = if guest_heap {
                                self.guest_slot(heap, *index, false)
                            } else {
                                None
                            };
                            (record, slot)
                        };
                    heap.invalidate_page_watch_slot(*index);
                    let mut cleared_guest = false;
                    let prev_stamp = mirrored.get(index);
                    if let Some(guest_state) = guest_state.as_deref_mut() {
                        if guest_descriptors::unpublished_direct(record, guest.as_ref()) {
                            continue;
                        }
                        let claim = match guest {
                            Some(slot) => {
                                if !direct_batch_init {
                                    direct_batch_init = true;
                                    direct_batch = self.direct_pool_slots(heap).map(|(p, c)| {
                                        direct_vsharp::DirectVsharpBatch::new(self, heap, p, c)
                                    });
                                }
                                match direct_batch.as_mut() {
                                    Some(b) => match b.claim_loaded_slot(
                                        self,
                                        heap,
                                        *index,
                                        slot,
                                        prev_stamp,
                                        has_pending
                                            && pending
                                                .as_ref()
                                                .is_some_and(|p| p.contains_key(index)),
                                        guest_state,
                                        memory,
                                        epoch,
                                    ) {
                                        Some(c) => c,
                                        None => continue,
                                    },
                                    None => guest_state.claim_slot(*index, slot, self.guest_mode),
                                }
                            }
                            None => {
                                if guest_state.has_active_or_fallback() || guest_state.has_promoted()
                                {
                                    let tag = u32::from_le_bytes([
                                        record[0], record[1], record[2], record[3],
                                    ]);
                                    guest_state.claim_non_guest(*index, tag, self.guest_mode)
                                } else {
                                    GuestClaim::Cpu
                                }
                            }
                        };
                        match claim {
                            GuestClaim::Guest => {
                                if prev_stamp.is_some() {
                                    guest_state.mark_dirty(*index);
                                    stale.push(*index);
                                } else if has_pending
                                    && pending.as_ref().is_some_and(|p| p.contains_key(index))
                                {
                                    stale.push(*index);
                                }
                                continue;
                            }
                            GuestClaim::TypedPromoted => continue,
                            GuestClaim::ClearAndCpu => {
                                to_clear.push(*index);
                                cleared_guest = true;
                            }
                            GuestClaim::Cpu => {}
                        }
                    }
                    let direct_guest = crate::descriptor::is_direct_guest_record(&record);
                    let (current, has_stamp) = match prev_stamp {
                        Some(stamp) => (
                            !direct_guest
                                && stamp.record == record
                                && self.stamp_current_with_versions(
                                    stamp,
                                    memory,
                                    epoch,
                                    &mut resource_versions,
                                ),
                            true,
                        ),
                        None => (false, false),
                    };
                    let skip = if current {
                        true
                    } else if !has_stamp && !direct_guest {
                        if record == [0; 12] || is_freelist_slot(&record, heap.count) {
                            true
                        } else if record[..4] != view_tag {
                            let slot_has_views = slot_views
                                .get(*index >> 6)
                                .is_some_and(|w| w & (1u64 << (*index & 63)) != 0);
                            if slot_has_views {
                                false
                            } else if cleared_guest {
                                // `clear_guest_entry` below clears backend, side tables & cleared_zero.
                                true
                            } else {
                                let is_cz = cz_skip
                                    && cleared_zero
                                        .get(*index >> 6)
                                        .is_some_and(|w| w & (1u64 << (*index & 63)) != 0);
                                is_cz || foreign_miss.contains(&record)
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if skip {
                        if self.trace_mirrors {
                            local_mirror_same += 1;
                        }
                        continue;
                    }
                    // Placeholder kind; classified under one resources/cache borrow below.
                    quick.push((*index, record, Quick::General));
                    }
                }
            }
            if local_mirror_same != 0 {
                frame_time::count(Metric::MirrorSame, local_mirror_same);
            }
            drop(guest_state);
            if let Some(batch) = direct_batch {
                batch.finish(self, heap);
            }
            for &index in &to_clear {
                self.clear_guest_entry(heap, index);
            }
            self.forget_guest_stamps(heap, &stale);
            stale.clear();
            to_clear.clear();
            *self.guest_stale.borrow_mut() = stale;
            *self.guest_clear.borrow_mut() = to_clear;

            if quick.is_empty() {
                run_start = run_end;
                continue;
            }

            let step = Self::step(heap.kind);
            let can_quick = self.quick_mirrors(heap);
            if can_quick {
                cached_hits.clear();
                views_scratch.clear();
                let need_saved = heap.addresses.borrow().is_some() || heap.strides.borrow().is_some();
                {
                    let resources = self.resources.borrow();
                    let mirror_cache = self.cache_mirrors.then(|| self.mirror_cache.borrow());
                    let spans = self.cache_mirrors.then(|| self.spans.borrow());
                    let images = self.keep_placed_srv.then(|| heap.images.borrow());
                    let mirrored = heap.mirrored.borrow();
                    let mut views = None;
                    for (index, record, kind) in &mut quick {
                        *kind = if *record == [0; 12] {
                            Quick::Nothing {
                                kind: Nothing::Empty,
                                words: Some(([0; 8], 0)),
                            }
                        } else if record[..4] != view_tag {
                            Quick::Nothing {
                                kind: Nothing::Foreign,
                                words: Some(([0; 8], 0)),
                            }
                        } else if crate::descriptor::is_direct_guest_record(record) {
                            let view = self
                                .read_direct_guest_slot(heap, *index)
                                .and_then(|s| crate::descriptor::direct_guest_view(&s));
                            view.as_ref()
                                .map_or(Quick::General, |v| Self::classify(Ok(v), &resources))
                        } else if let Some(cache) = mirror_cache.as_deref()
                            && let Some(c) = cache.get(record)
                            && c.kind == heap.kind
                            && self.cached_entry_current(c, memory, epoch)
                            && c.span.is_none_or(|(key, ver)| {
                                spans
                                    .as_deref()
                                    .is_some_and(|s| s.get(&key).is_some_and(|sp| sp.version == ver))
                            })
                            && (!self.keep_placed_srv
                                || mirrored
                                    .get(index)
                                    .is_some_and(|s| same_record(&s.record, record))
                                || images
                                    .as_deref()
                                    .is_none_or(|im| im.of.get(index).is_none()))
                        {
                            c.observed_frame.set(cache.touch());
                            let hit_idx = cached_hits.len() as u32;
                            cached_hits.push(Rc::clone(c));
                            Quick::Cached(hit_idx)
                        } else {
                            let views = views.get_or_insert_with(crate::descriptor::view_records);
                            let view = views.get(*record);
                            let classified = Self::classify(view, &resources);
                            if need_saved
                                && let Quick::Nothing { words: None, .. } = classified
                                && let Ok(v) = view
                            {
                                views_scratch.push((*index, v.clone()));
                            }
                            classified
                        };
                    }
                }

                let fast = mirror_cache::PrepMode::Off;
                let mut cursor = 0;
                while cursor < quick.len() {
                    let (index, record, kind) = quick[cursor];
                    // `run_quick_batch` records pending for Foreign/Empty; `mirror_quick` /
                    // `mirror_record` do not. Batch consecutive non-view Foreign/Empty runs with
                    // hoisted borrows (bit-exact with single-slot `mirror_quick`, no pending write).
                    let is_zero_nothing = |r: [u8; 12], k: Quick| {
                        r[..4] != view_tag
                            && matches!(
                                k,
                                Quick::Nothing {
                                    kind: Nothing::Empty | Nothing::Foreign,
                                    words: Some(w),
                                } if w == ([0; 8], 0)
                            )
                    };
                    if is_zero_nothing(record, kind) {
                        let mut run_end_n = cursor + 1;
                        while run_end_n < quick.len() {
                            let (_, r, k) = quick[run_end_n];
                            if is_zero_nothing(r, k) {
                                run_end_n += 1;
                            } else {
                                break;
                            }
                        }
                        self.mirror_nothing_drain_run(heap, &quick[cursor..run_end_n]);
                        cursor = run_end_n;
                        continue;
                    }
                    if matches!(kind, Quick::Nothing { .. }) {
                        let res = if let Some(done) =
                            self.mirror_quick(heap, index, record, kind, memory, epoch)
                        {
                            done
                        } else {
                            self.mirror_record(heap, index, record, memory, epoch)
                        };
                        if let Err(e) = res {
                            failed.push((heap.start + index as u64 * step, e));
                        }
                        cursor += 1;
                        continue;
                    }
                    if matches!(kind, Quick::General | Quick::VerifyForeign) {
                        if let Err(e) = self.mirror_record(heap, index, record, memory, epoch) {
                            failed.push((heap.start + index as u64 * step, e));
                        }
                        cursor += 1;
                        continue;
                    }
                    let mut run_end_q = cursor + 1;
                    while run_end_q < quick.len()
                        && matches!(
                            quick[run_end_q].2,
                            Quick::Cached(_) | Quick::Buffer { .. }
                        )
                    {
                        run_end_q += 1;
                    }
                    let mut at = cursor;
                    while at < run_end_q {
                        let done = self.run_quick_batch(
                            heap,
                            &quick[at..run_end_q],
                            &cached_hits,
                            &views_scratch,
                            (memory, epoch),
                            fast,
                        );
                        at += done;
                        if at < run_end_q {
                            let (index, record, _) = quick[at];
                            if let Err(e) = self.mirror_record(heap, index, record, memory, epoch)
                            {
                                failed.push((heap.start + index as u64 * step, e));
                            }
                            at += 1;
                        }
                    }
                    cursor = run_end_q;
                }
            } else {
                for &(index, record, _) in &quick {
                    if let Err(e) = self.mirror_record(heap, index, record, memory, epoch) {
                        failed.push((heap.start + index as u64 * step, e));
                    }
                }
            }
            run_start = run_end;
        }
        quick.clear();
        cached_hits.clear();
        views_scratch.clear();
        self.quick.replace(quick);
        self.quick_cached.replace(cached_hits);
        self.quick_views.replace(views_scratch);
        failed
    }

    /// Batched `mirror_quick` for consecutive non-view `Quick::Nothing` (`Empty` / `Foreign`,
    /// zero side-table words) entries during deferred drain: hoists heap/cache borrows and
    /// frame-time counts while preserving exact no-`pending_mirror` semantics.
    #[cfg(target_os = "macos")]
    fn mirror_nothing_drain_run(&self, heap: &NativeHeap<B>, entries: &[(usize, [u8; 12], Quick)]) {
        let mut mirrored = heap.mirrored.borrow_mut();
        let images = heap.images.borrow();
        let mut slot_views = heap.slot_has_views.borrow_mut();
        let mut cleared_zero = heap.cleared_zero.borrow_mut();
        let mut side_nonzero = heap.side_table_nonzero.borrow_mut();
        let addresses = heap.addresses.borrow();
        let strides = heap.strides.borrow();
        let cz_skip = cleared_zero_skip_enabled();
        let mut foreign_miss = None;
        let mut had_image = false;
        let mut miss_foreign = 0u64;
        let mut miss_empty = 0u64;
        for &(index, record, kind) in entries {
            let old_stamp = mirrored.remove(&index);
            let prev_res = old_stamp
                .as_ref()
                .is_some_and(|st| st.resources().is_some());
            had_image |= prev_res || images.of.get(&index).is_some();
            let mut slot_has_views = false;
            if let Some(word) = slot_views.get_mut(index >> 6) {
                let mask = 1u64 << (index & 63);
                if (*word & mask) != 0 {
                    *word &= !mask;
                    slot_has_views = true;
                    Self::forget_views_aux(heap, index);
                }
            }
            let word_idx = index >> 6;
            let bit = 1u64 << (index & 63);
            let already_zeroed = cleared_zero
                .get(word_idx)
                .is_some_and(|&word| (word & bit) != 0);
            // Skip redundant GPU-shared volatile zero writes when cleanly `cleared_zero` OR when
            // `side_table_nonzero` proves the side tables are already zero at `index`.
            if !(old_stamp.is_none() && already_zeroed && !slot_has_views)
                && side_nonzero
                    .get(word_idx)
                    .is_some_and(|&word| (word & bit) != 0)
            {
                side_nonzero[word_idx] &= !bit;
                if let Some(pages) = addresses.as_deref() {
                    pages.write_at(8 * index, &[0; 8]);
                }
                if let Some(pages) = strides.as_deref() {
                    Self::write_stride_words(pages, index, 0, 0);
                }
            }
            if !already_zeroed {
                if word_idx >= cleared_zero.len() {
                    cleared_zero.resize(word_idx + 1, 0);
                }
                cleared_zero[word_idx] |= bit;
            }
            if matches!(kind, Quick::Nothing { kind: Nothing::Foreign, .. }) {
                // `will_set_cz` is always true here (Empty/Foreign + `slot_views` cleared above):
                // match `quick_run.rs` by skipping `ForeignMissCache::insert` when `cz_skip` is on.
                if !cz_skip && ForeignMissCache::is_cacheable(&record) {
                    foreign_miss
                        .get_or_insert_with(|| self.foreign_miss.borrow_mut())
                        .insert(&record);
                }
                miss_foreign += 1;
            } else {
                miss_empty += 1;
            }
        }
        drop((
            mirrored,
            images,
            slot_views,
            cleared_zero,
            side_nonzero,
            addresses,
            strides,
            foreign_miss,
        ));
        if had_image {
            self.bump_image_mirrored_ver();
        }
        let total = miss_foreign + miss_empty;
        #[cfg(test)]
        if total != 0 {
            self.quick_mirrored.set(self.quick_mirrored.get() + total);
        }
        if self.trace_mirrors && total != 0 {
            let reason = if !self.cache_mirrors {
                mirror_cache::Miss::Disabled
            } else {
                mirror_cache::Miss::Uncacheable
            };
            frame_time::count(reason.metric(), total);
            if miss_foreign != 0 {
                frame_time::count(Metric::MissForeign, miss_foreign);
            }
            if miss_empty != 0 {
                frame_time::count(Metric::MissEmpty, miss_empty);
            }
            frame_time::count(Metric::MirrorQuick, total);
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn slot_matches(&self, handle: u64, want: [u8; 12]) -> bool {
        let record = if let Some((heap, _)) = self.heap_at(handle)
            && self.records_readable(&heap)
        {
            // SAFETY: the heap's whole range is readable, and `handle` is inside it.
            unsafe { record_loaded(handle) }
        } else {
            record_at(handle)
        };
        same_record(&record, &want)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn begin_mirror_scope(&self) {
        self.prep_scope.set(self.prep_scope.get() + 1);
    }

    /// What the host noted of entry `index` beyond its backend entry, which a new record there
    /// replaces: the first step of every mirror, quick or general.
    fn forget_entry(&self, heap: &NativeHeap<B>, index: usize) {
        let had_image = heap
            .mirrored
            .borrow_mut()
            .remove(&index)
            .is_some_and(|st| st.resources().is_some())
            || heap.shows_at(index).is_some();
        if had_image {
            self.bump_image_mirrored_ver();
        }
        Self::forget_views(heap, index);
    }

    /// [`Self::forget_entry`] without the stamp.
    fn forget_views(heap: &NativeHeap<B>, index: usize) {
        {
            let mut bits = heap.slot_has_views.borrow_mut();
            let word_idx = index >> 6;
            let Some(word) = bits.get_mut(word_idx) else {
                return;
            };
            let mask = 1u64 << (index & 63);
            if (*word & mask) == 0 {
                return;
            }
            *word &= !mask;
        }
        Self::forget_views_aux(heap, index);
    }

    fn forget_views_aux(heap: &NativeHeap<B>, index: usize) {
        {
            let mut spanned = heap.spanned.borrow_mut();
            if !spanned.is_empty() { spanned.remove(&index); }
        }
        {
            let mut unmapped = heap.unmapped.borrow_mut();
            if !unmapped.is_empty() { unmapped.remove(&index); }
        }
        heap.shows_own(index, None);
        {
            let mut uavs = heap.twin_uavs.borrow_mut();
            if !uavs.is_empty() { uavs.remove(&index); }
        }
        {
            let mut srvs = heap.twin_srvs.borrow_mut();
            if !srvs.is_empty() { srvs.remove(&index); }
        }
        {
            let mut depth = heap.depth_srvs.borrow_mut();
            if !depth.is_empty() { depth.remove(&index); }
        }
    }

    /// Whether `heap`'s descriptor records can be read with plain loads now: memory the heap
    /// object owns while the title holds the heap, or title memory the kernel reported readable
    /// over the heap's whole range in this preparation scope (one query a heap and scope instead
    /// of a kernel read a table). Otherwise records are read through the kernel, which cannot
    /// fault.
    fn records_readable(&self, heap: &NativeHeap<B>) -> bool {
        use super::list::Records;
        if !self.record_loads || !self.dense_entries { return false; }
        let scope = self.prep_scope.get();
        match heap.records.get() {
            Records::Owned => true,
            Records::Released => false,
            Records::Title(Some((asked, readable))) if asked == scope => readable,
            Records::Title(_) => {
                let readable = super::readable(heap.start, heap.count as u64 * Self::step(heap.kind));
                heap.records.set(Records::Title(Some((scope, readable))));
                #[cfg(target_os = "macos")]
                if self.trace_mirrors { frame_time::count(Metric::RegionQueries, 1); }
                readable
            }
        }
    }

    /// Whether entries of `heap` may take [`Self::mirror_quick`].
    fn quick_mirrors(&self, heap: &NativeHeap<B>) -> bool {
        self.dense_entries && self.fast_buffers && heap.kind == HeapKind::Resource
    }

    /// What a record is, from its view (`Err`: none) and the registered resources, with the
    /// address and stride words the heap's tables take where they follow from those alone
    /// (as [`Self::address_words`] and [`Self::stride_word`] give them). It writes nothing,
    /// takes no lock and reads no title object, so a table's records are classified together
    /// under one lock of the view table.
    fn classify(
        view: Result<&crate::descriptor::View, crate::descriptor::RecordError>,
        resources: &CacheMap<usize, Res<Rc<B::Texture>>>,
    ) -> Quick {
        let view = match view {
            Ok(view) => view,
            Err(e) => return Quick::Nothing { kind: Nothing::of(e), words: Some(([0; 8], 0)) },
        };
        match decode(view, resources) {
            // Its address words may be a texture's, read from the title's object: left to
            // `mirror_quick`, outside the lock.
            None => Quick::Nothing { kind: Nothing::undecoded(view, resources), words: None },
            Some(Decoded::Buffer { addr, size })
                if addr != 0
                    && typed_buffer(view, resources).is_none()
                    && !matches!(view, crate::descriptor::View::Unordered(_, c, _) if *c != 0) =>
            {
                let words = Some((super::descriptors::buffer_words(view, |r| super::descriptors::registered_buffer(resources, r)).map_or([0; 8], |w| [w[0], w[1], w[2], w[3], 0, 0, 0, 0]), super::descriptors::stride_word(view, resources)));
                use crate::descriptor::View;
                // As `stamp_of`: a view of a buffer object follows that object's version.
                let key = match view {
                    View::Shader(r, _) | View::Unordered(r, 0, _) => Some(*r),
                    _ => None,
                };
                let constant = words.is_some_and(|(address, _)| {
                    address[3] == baremetal_backend::guest_descriptor::CONSTANT_DWORD3
                });
                Quick::Buffer { addr, size, key, constant, words }
            }
            Some(_) => Quick::General,
        }
    }

    /// Indices into `indices`/`records` that need remirror (order preserved). Locked stamp/pending
    /// compare for `BAREMETAL_OFFLOCK_PREP=check`.
    #[cfg(target_os = "macos")]
    fn select_changed_indices_serial(
        &self,
        heap: &NativeHeap<B>,
        indices: &[usize],
        records: &[[u8; 12]],
        guest_present: &[bool],
        dependencies: table_clean::Dependencies,
    ) -> Vec<usize> {
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let guest_heap = self.guest_heap(heap);
        let guest_state = guest_heap.then(|| heap.guest.borrow());
        let foreign_miss = self.foreign_miss.borrow();
        let cz_skip = cleared_zero_skip_enabled();
        let mut out = Vec::new();
        for (i, (&index, record)) in indices.iter().zip(records.iter()).enumerate() {
            let current = match mirrored.get(&index) {
                Some(stamp) => {
                    same_record(&stamp.record, record)
                        && self.stamp_current(stamp, dependencies.memory, dependencies.resources)
                }
                None => {
                    let can_skip = !guest_present[i]
                        && !heap.slot_has_views(index)
                        && guest_state
                            .as_deref()
                            .is_none_or(|g| !g.has_any_at(index));
                    same_record(record, &[0; 12])
                        || (can_skip
                            && (is_freelist_slot(record, heap.count)
                                || (cz_skip
                                    && heap.is_cleared_zero(index)
                                    && ForeignMissCache::is_cacheable(record))
                                || foreign_miss.contains(record)))
                }
            };
            if !current
                && pending.get(&index)
                    != Some(&(*record, dependencies.memory, dependencies.resources))
            {
                out.push(i);
            }
        }
        out
    }

    /// Snapshot stamps under TITLE, release TITLE for volatile heap reads + pure select using
    /// recycled `scratch` buffers, optionally check vs locked.
    #[cfg(target_os = "macos")]
    fn select_changed_offlock_into(
        &self,
        heap: &NativeHeap<B>,
        scratch: &mut OfflockSelectScratch,
        volatile_read: Option<(u64, usize, bool)>,
        dependencies: table_clean::Dependencies,
    ) {
        use super::offlock_prep::{StampSnap, select_changed_with_foreign_into};
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "BAREMETAL_OFFLOCK_PREP={}: remirror stamp-select with TITLE released (s334)",
                if super::offlock_prep::checking() { "check" } else { "1" }
            );
        });
        let memory = dependencies.memory;
        let epoch = dependencies.resources;
        let n = scratch.indices.len();
        let monotonic = scratch.indices.windows(2).all(|w| w[0] < w[1]);
        let guest_heap = self.guest_heap(heap);
        let cz_skip = cleared_zero_skip_enabled();
        scratch.stamps.clear();
        scratch.skip_flags.clear();
        scratch.versions.clear();
        scratch.stamps.reserve(n);
        scratch.skip_flags.reserve(n);
        {
            let mirrored = heap.mirrored.borrow();
            let slot_views = heap.slot_has_views.borrow();
            let cleared_zero = heap.cleared_zero.borrow();
            let guest_state = guest_heap.then(|| heap.guest.borrow());
            let mut cur = monotonic.then(|| mirrored.cursor());
            let check_preloaded = volatile_read.is_none();
            for (i, &index) in scratch.indices.iter().enumerate() {
                let stamp = match cur.as_mut() {
                    Some(c) => c.get(index),
                    None => mirrored.get(&index),
                };
                if let Some(s) = stamp {
                    let mem_current =
                        s.memory_independent() || self.mem_dep_current(s.memory, memory);
                    let snap = StampSnap {
                        record: s.record,
                        memory: if mem_current { memory } else { memory.wrapping_add(1) },
                        fixed_null: s.fixed_null(),
                        direct_pool: s.is_direct_pool() || s.resource_independent(),
                        resources: s.resources(),
                        epoch: s.epoch.get(),
                    };
                    // Populate `versions` in the same pass under TITLE (zero lookups when epoch matches).
                    if !snap.fixed_null
                        && !snap.direct_pool
                        && snap.memory == memory
                        && snap.epoch != epoch
                        && (!check_preloaded || scratch.records.get(i) == Some(&snap.record))
                        && let Some((key, _)) = snap.resources
                    {
                        scratch
                            .versions
                            .entry(key)
                            .or_insert_with(|| self.resource_version(key));
                    }
                    scratch.stamps.push(Some(snap));
                    scratch.skip_flags.push(0);
                } else {
                    let has_views = slot_views
                        .get(index >> 6)
                        .is_some_and(|w| w & (1u64 << (index & 63)) != 0);
                    let eligible = !has_views
                        && guest_state
                            .as_deref()
                            .is_none_or(|g| !g.has_any_at(index));
                    let mut flags = 0u8;
                    if eligible {
                        flags |= SKIP_FLAG_FOREIGN;
                        if cz_skip
                            && cleared_zero
                                .get(index >> 6)
                                .is_some_and(|w| w & (1u64 << (index & 63)) != 0)
                        {
                            flags |= SKIP_FLAG_CLEARED_ZERO;
                        }
                    }
                    scratch.stamps.push(None);
                    scratch.skip_flags.push(flags);
                }
            }
        }
        scratch.pending.clear();
        {
            let p = heap.pending_mirror.borrow();
            if !p.is_empty() {
                for &index in &scratch.indices {
                    if let Some(&(rec, mem, res)) = p.get(&index) {
                        scratch.pending.push((index, rec, mem, res));
                    }
                }
            }
        }
        let heap_count = heap.count;
        {
            let foreign_miss = self.foreign_miss.borrow();
            super::glue::with_title_unlocked(|| {
                if let Some((heap_start, heap_step, read_guest)) = volatile_read {
                    scratch.records.clear();
                    scratch.guest_present.clear();
                    scratch.records.reserve(n);
                    scratch.guest_present.reserve(n);
                    let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();
                    for &index in &scratch.indices {
                        if read_guest {
                            let ptr = (heap_start + index as u64 * 32) as *const u8;
                            // SAFETY: caller verified `records_readable(heap)` and `index < heap.count`;
                            // `PREP_GATE` holds off heap release while `TITLE` is unlocked.
                            let head = unsafe { read_volatile_16(ptr) };
                            let rec = record_from_head16(&head);
                            let is_guest = head[..4] == view_tag && head[12..16] != [0; 4];
                            scratch.records.push(rec);
                            scratch.guest_present.push(is_guest);
                        } else {
                            let handle = heap_start + index as u64 * heap_step as u64;
                            scratch.records.push(record_at(handle));
                            scratch.guest_present.push(false);
                        }
                    }
                }
                let guest_present = &scratch.guest_present;
                let skip_flags = &scratch.skip_flags;
                select_changed_with_foreign_into(
                    &scratch.indices,
                    &scratch.records,
                    &scratch.stamps,
                    &scratch.pending,
                    memory,
                    epoch,
                    &scratch.versions,
                    false,
                    |i, record| {
                        let flags = skip_flags[i];
                        !guest_present[i]
                            && (flags & SKIP_FLAG_FOREIGN) != 0
                            && (is_freelist_slot(record, heap_count)
                                || ((flags & SKIP_FLAG_CLEARED_ZERO) != 0
                                    && ForeignMissCache::is_cacheable(record))
                                || foreign_miss.contains(record))
                    },
                    &mut scratch.changed,
                );
            });
        }
        if super::offlock_prep::unlock_checking() {
            let serial = self.select_changed_indices_serial(
                heap,
                &scratch.indices,
                &scratch.records,
                &scratch.guest_present,
                dependencies,
            );
            if !super::offlock_prep::check_sets_equal(&scratch.changed, &serial) {
                tracing::warn!(
                    offlock = scratch.changed.len(),
                    serial = serial.len(),
                    "BAREMETAL_OFFLOCK_PREP=check: remirror select mismatch; using locked select"
                );
                scratch.changed = serial;
            }
        }
    }

    /// Snapshot stamps under TITLE, release TITLE for pure select, optionally check vs locked.
    #[cfg(all(test, target_os = "macos"))]
    fn select_changed_offlock(
        &self,
        heap: &NativeHeap<B>,
        indices: &[usize],
        records: &[[u8; 12]],
        guest_present: &[bool],
        dependencies: table_clean::Dependencies,
    ) -> Option<Vec<usize>> {
        let mut scratch = self.offlock_select_scratch.take();
        scratch.indices.clear();
        scratch.indices.extend_from_slice(indices);
        scratch.records.clear();
        scratch.records.extend_from_slice(records);
        scratch.guest_present.clear();
        scratch.guest_present.extend_from_slice(guest_present);
        self.select_changed_offlock_into(heap, &mut scratch, None, dependencies);
        let out = scratch.changed.clone();
        self.offlock_select_scratch.replace(scratch);
        Some(out)
    }

    /// Shared with the ordered path. Stamps, pending attempts, and view records use the
    /// same comparison and classification in both modes.
    #[allow(clippy::too_many_arguments)]
    fn classify_changes(
        &self,
        heap: &NativeHeap<B>,
        indices: impl IntoIterator<Item = usize>,
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        mut cached_hits: Option<&mut Vec<Rc<mirror_cache::CachedMirror<B::Descriptor>>>>,
        mut saved: Option<&mut quick_run::Views>,
        record_of: impl Fn(usize) -> ([u8; 12], bool, Option<GuestSlot>),
    ) {
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let resources = self.resources.borrow();
        let mirror_cache = self.cache_mirrors.then(|| self.mirror_cache.borrow());
        let entry_cache = (self.entry_mode.get() == EntryMode::On).then(|| self.entry_cache.borrow());
        let freed_views = crate::descriptor::freed_views();
        let spans = self.cache_mirrors.then(|| self.spans.borrow());
        let mut resource_versions = None;
        let images = self.keep_placed_srv.then(|| heap.images.borrow());
        let mut images_cur = images.as_deref().map(|im| im.of.cursor());
        let guest_heap = self.guest_heap(heap);
        let mut guest_state = guest_heap.then(|| heap.guest.borrow_mut());
        if let Some(guest_state) = guest_state.as_deref_mut() {
            guest_state.sync_promoted_memory(self.mem_dep_effective_floor(dependencies.memory));
        }
        let mut views = None;
        let mut stamps = mirrored.cursor();
        let mut stale = std::mem::take(&mut *self.guest_stale.borrow_mut());
        stale.clear();
        let mut to_clear = std::mem::take(&mut *self.guest_clear.borrow_mut());
        to_clear.clear();
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();
        let has_pending = !pending.is_empty();
        let slot_views = heap.slot_has_views.borrow();
        let cleared_zero = heap.cleared_zero.borrow();
        let foreign_miss = self.foreign_miss.borrow();
        let cz_skip = cleared_zero_skip_enabled();
        for index in indices {
            let (record, _, guest) = record_of(index);
            #[cfg(target_os = "macos")]
            if guest_heap && guest_descriptors::unpublished_direct(record, guest.as_ref()) {
                continue;
            }
            let mut cleared_guest = false;
            if let Some(guest_state) = guest_state.as_deref_mut() {
                let claim = match guest {
                    Some(slot) => guest_state.claim_slot(index, slot, self.guest_mode),
                    None if guest_state.has_active_or_fallback() => {
                        let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                        guest_state.claim_non_guest(index, tag, self.guest_mode)
                    }
                    None => GuestClaim::Cpu,
                };
                match claim {
                    GuestClaim::Guest => {
                        if stamps.get(index).is_some() {
                            guest_state.mark_dirty(index);
                            stale.push(index);
                        } else if has_pending && pending.get(&index).is_some() {
                            stale.push(index);
                        }
                        continue;
                    }
                    GuestClaim::TypedPromoted => continue,
                    GuestClaim::ClearAndCpu => {
                        to_clear.push(index);
                        cleared_guest = true;
                    }
                    GuestClaim::Cpu => {}
                }
            }
            #[cfg(target_os = "macos")]
            let direct_guest = crate::descriptor::is_direct_guest_record(&record);
            #[cfg(not(target_os = "macos"))]
            let direct_guest = false;
            let has_stamp = stamps.get(index);
            if !direct_guest {
                match has_stamp {
                    Some(stamp)
                        if same_record(&stamp.record, &record)
                            && self.stamp_current_with_versions(
                                stamp,
                                dependencies.memory,
                                dependencies.resources,
                                &mut resource_versions,
                            ) =>
                    {
                        continue;
                    }
                    None if same_record(&record, &[0; 12])
                        || is_freelist_slot(&record, heap.count) =>
                    {
                        continue;
                    }
                    _ => {}
                }
            }
            let non_view = record[..4] != view_tag;
            let slot_has_views = slot_views
                .get(index >> 6)
                .is_some_and(|w| w & (1u64 << (index & 63)) != 0);
            if has_stamp.is_none() && !direct_guest && !slot_has_views {
                if cleared_guest
                    && non_view
                    && (!has_pending || !pending.contains_key(&index))
                {
                    // `clear_guest_entry` below clears backend, side tables & cleared_zero.
                    continue;
                }
                if !cleared_guest {
                    if cz_skip {
                        let is_cz = cleared_zero
                            .get(index >> 6)
                            .is_some_and(|w| w & (1u64 << (index & 63)) != 0);
                        if cleared_zero_non_view_skip(
                            &record,
                            false,
                            false,
                            false,
                            is_cz,
                            false,
                        ) {
                            continue;
                        }
                    }
                    if non_view && foreign_miss.contains(&record) {
                        continue;
                    }
                }
            }
            // Foreign/empty non-view pending: skip without Quick::General. Direct guest: never.
            let already_pending = if !has_pending || direct_guest || cleared_guest {
                false
            } else if skip_pending_non_view(
                &record,
                has_stamp.is_some(),
                &pending,
                index,
                slot_has_views,
            ) {
                true
            } else {
                pending.get(&index)
                    == Some(&(record, dependencies.memory, dependencies.resources))
            };
            if !already_pending {
                let kind = if record == [0; 12] {
                    Quick::Nothing {
                        kind: Nothing::Empty,
                        words: Some(([0; 8], 0)),
                    }
                } else if non_view {
                    Quick::Nothing {
                        kind: Nothing::Foreign,
                        words: Some(([0; 8], 0)),
                    }
                } else if direct_guest {
                    #[cfg(target_os = "macos")]
                    {
                        let view = guest
                            .as_ref()
                            .and_then(crate::descriptor::direct_guest_view)
                            .or_else(|| {
                                self.read_direct_guest_slot(heap, index)
                                    .and_then(|s| crate::descriptor::direct_guest_view(&s))
                            });
                        view.as_ref().map_or(Quick::General, |v| Self::classify(Ok(v), &resources))
                    }
                    #[cfg(not(target_os = "macos"))]
                    unreachable!()
                } else {
                    if let Some(hits) = cached_hits.as_deref_mut()
                        && let Some(cache) = mirror_cache.as_deref()
                        && let Some(c) = cache.get(&record)
                        && c.kind == heap.kind
                        && self.cached_entry_current_with_versions(
                            c,
                            dependencies.memory,
                            dependencies.resources,
                            &mut resource_versions,
                        )
                        && c.span.is_none_or(|(key, ver)| {
                            spans
                                .as_deref()
                                .is_some_and(|s| s.get(&key).is_some_and(|sp| sp.version == ver))
                        })
                        && (!self.keep_placed_srv
                            || has_stamp.is_some_and(|s| same_record(&s.record, &record))
                            || images_cur
                                .as_mut()
                                .is_none_or(|cur| cur.get(index).is_none()))
                    {
                        c.observed_frame.set(cache.touch());
                        let hit_idx = hits.len() as u32;
                        hits.push(Rc::clone(c));
                        Quick::Cached(hit_idx)
                    } else if let Some(hit) = entry_cache.as_deref().and_then(|ec| ec.classify_quick(record, dependencies, freed_views)) {
                        hit
                    } else {
                        let views = views.get_or_insert_with(crate::descriptor::view_records);
                        let view = views.get(record);
                        let kind = Self::classify(view, &resources);
                        if let Quick::Nothing { words: None, .. } = kind
                            && let (Some(saved), Ok(view)) = (saved.as_deref_mut(), view)
                        {
                            saved.push((index, view.clone()));
                        }
                        kind
                    }
                };
                quick.push((index, record, kind));
            }
        }
        drop((mirrored, pending, views, guest_state, slot_views, cleared_zero, foreign_miss, resource_versions));
        for &index in &to_clear {
            self.clear_guest_entry(heap, index);
        }
        self.forget_guest_stamps(heap, &stale);
        stale.clear();
        to_clear.clear();
        *self.guest_stale.borrow_mut() = stale;
        *self.guest_clear.borrow_mut() = to_clear;
    }

    /// 512-slot (16 KiB L1D-resident) 2-pass tiled version of [`Self::classify_changes`] for
    /// contiguous readable resource-heap spans (`loads == true`):
    /// - Pass 1 loads 16-byte headers across the tile into L1D, OR-accumulating whether any slot
    ///   carries a direct-guest checksum (`tag == VIEW_TAG && check != 0`).
    /// - Emits at most ONE ARM64 `fence(Ordering::Acquire)` per 512-slot tile (instead of one per
    ///   slot), then Pass 2 loads payload halves from L1D only for guest slots.
    #[allow(clippy::too_many_arguments)]
    fn classify_changes_tiled_guest(
        &self,
        heap: &NativeHeap<B>,
        at: usize,
        end: usize,
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        cached_hits: &mut Vec<Rc<mirror_cache::CachedMirror<B::Descriptor>>>,
        saved: Option<&mut quick_run::Views>,
        fast: mirror_cache::PrepMode,
    ) {
        let end = end.min(heap.count);
        if at >= end {
            return;
        }
        let one = [at..end];
        match (end - at <= 64, fast) {
            (true, mirror_cache::PrepMode::Off) => {
                self.classify_changes_tiled_guest_with::<64, 1, 0>(heap, &one, dependencies, quick, cached_hits, saved);
            }
            (true, mirror_cache::PrepMode::On) => {
                self.classify_changes_tiled_guest_with::<64, 1, 1>(heap, &one, dependencies, quick, cached_hits, saved);
            }
            (true, mirror_cache::PrepMode::Verify) => {
                self.classify_changes_tiled_guest_with::<64, 1, 2>(heap, &one, dependencies, quick, cached_hits, saved);
            }
            (false, mirror_cache::PrepMode::Off) => {
                self.classify_changes_tiled_guest_with::<512, 8, 0>(heap, &one, dependencies, quick, cached_hits, saved);
            }
            (false, mirror_cache::PrepMode::On) => {
                self.classify_changes_tiled_guest_with::<512, 8, 1>(heap, &one, dependencies, quick, cached_hits, saved);
            }
            (false, mirror_cache::PrepMode::Verify) => {
                self.classify_changes_tiled_guest_with::<512, 8, 2>(heap, &one, dependencies, quick, cached_hits, saved);
            }
        }
    }

    /// One classify over many sorted non-overlapping spans; parallel when total ≥ min (any span count).
    #[allow(clippy::too_many_arguments)]
    fn classify_spans_guest(
        &self,
        heap: &NativeHeap<B>,
        spans: &[std::ops::Range<usize>],
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        cached_hits: &mut Vec<Rc<mirror_cache::CachedMirror<B::Descriptor>>>,
        saved: Option<&mut quick_run::Views>,
        fast: mirror_cache::PrepMode,
    ) {
        // After `union`: one span — clamp on the stack (no `Vec`).
        if spans.len() == 1 {
            let end = spans[0].end.min(heap.count);
            if spans[0].start >= end {
                return;
            }
            let one = [spans[0].start..end];
            let total_slots = end - spans[0].start;
            #[cfg(target_os = "macos")]
            {
                let (parallel_on, min_slots) = parallel_remirror_config();
                if parallel_on && total_slots >= min_slots {
                    match fast {
                        mirror_cache::PrepMode::Off => {
                            self.classify_changes_tiled_guest_with::<512, 8, 0>(
                                heap, &one, dependencies, quick, cached_hits, saved,
                            );
                        }
                        mirror_cache::PrepMode::On => {
                            self.classify_changes_tiled_guest_with::<512, 8, 1>(
                                heap, &one, dependencies, quick, cached_hits, saved,
                            );
                        }
                        mirror_cache::PrepMode::Verify => {
                            self.classify_changes_tiled_guest_with::<512, 8, 2>(
                                heap, &one, dependencies, quick, cached_hits, saved,
                            );
                        }
                    }
                    return;
                }
            }
            self.classify_changes_tiled_guest(
                heap,
                one[0].start,
                one[0].end,
                dependencies,
                quick,
                cached_hits,
                saved,
                fast,
            );
            return;
        }

        // batch_tables_guest pre-clamps; reuse `spans` when already in-bounds.
        let already_clamped = spans
            .iter()
            .all(|s| s.end <= heap.count && s.start < s.end);
        let mut clamped_owned: Vec<std::ops::Range<usize>> = Vec::new();
        let (clamped, total_slots): (&[std::ops::Range<usize>], usize) = if already_clamped {
            (
                spans,
                spans.iter().map(|s| s.end - s.start).sum(),
            )
        } else {
            let mut total_slots = 0usize;
            clamped_owned.reserve(spans.len());
            for span in spans {
                let end = span.end.min(heap.count);
                if span.start < end {
                    total_slots += end - span.start;
                    clamped_owned.push(span.start..end);
                }
            }
            (clamped_owned.as_slice(), total_slots)
        };
        if clamped.is_empty() {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            let (parallel_on, min_slots) = parallel_remirror_config();
            if parallel_on && total_slots >= min_slots {
                match fast {
                    mirror_cache::PrepMode::Off => {
                        self.classify_changes_tiled_guest_with::<512, 8, 0>(
                            heap, clamped, dependencies, quick, cached_hits, saved,
                        );
                    }
                    mirror_cache::PrepMode::On => {
                        self.classify_changes_tiled_guest_with::<512, 8, 1>(
                            heap, clamped, dependencies, quick, cached_hits, saved,
                        );
                    }
                    mirror_cache::PrepMode::Verify => {
                        self.classify_changes_tiled_guest_with::<512, 8, 2>(
                            heap, clamped, dependencies, quick, cached_hits, saved,
                        );
                    }
                }
                return;
            }
        }
        let max_span = clamped.iter().map(|s| s.end - s.start).max().unwrap_or(0);
        match (max_span <= 64, fast) {
            (true, mirror_cache::PrepMode::Off) => {
                self.classify_changes_tiled_guest_with::<64, 1, 0>(
                    heap, clamped, dependencies, quick, cached_hits, saved,
                );
            }
            (true, mirror_cache::PrepMode::On) => {
                self.classify_changes_tiled_guest_with::<64, 1, 1>(
                    heap, clamped, dependencies, quick, cached_hits, saved,
                );
            }
            (true, mirror_cache::PrepMode::Verify) => {
                self.classify_changes_tiled_guest_with::<64, 1, 2>(
                    heap, clamped, dependencies, quick, cached_hits, saved,
                );
            }
            (false, mirror_cache::PrepMode::Off) => {
                self.classify_changes_tiled_guest_with::<512, 8, 0>(
                    heap, clamped, dependencies, quick, cached_hits, saved,
                );
            }
            (false, mirror_cache::PrepMode::On) => {
                self.classify_changes_tiled_guest_with::<512, 8, 1>(
                    heap, clamped, dependencies, quick, cached_hits, saved,
                );
            }
            (false, mirror_cache::PrepMode::Verify) => {
                self.classify_changes_tiled_guest_with::<512, 8, 2>(
                    heap, clamped, dependencies, quick, cached_hits, saved,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_changes_tiled_guest_with<const TILE_SLOTS: usize, const BIT_WORDS: usize, const FAST: u8>(
        &self,
        heap: &NativeHeap<B>,
        slot_spans: &[std::ops::Range<usize>],
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        cached_hits: &mut Vec<Rc<mirror_cache::CachedMirror<B::Descriptor>>>,
        mut saved: Option<&mut quick_run::Views>,
    ) {
        if slot_spans.is_empty() {
            return;
        }
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let mut resources = None;
        let mut mirror_cache = None;
        let mut entry_cache = None;
        let mut spans = None;
        let mut resource_versions = None;
        let images = self.keep_placed_srv.then(|| heap.images.borrow());
        let mut images_cur = images.as_deref().map(|im| im.of.cursor());
        let freed_views = crate::descriptor::freed_views();
        let mut guest_state = heap.guest.borrow_mut();
        guest_state.sync_promoted_memory(self.mem_dep_effective_floor(dependencies.memory));
        let mut batch_ready = FAST != 1;
        let mut direct_batch = (FAST != 1)
            .then(|| self.direct_pool_slots(heap).map(|(p, c)| direct_vsharp::DirectVsharpBatch::new(self, heap, p, c)))
            .flatten();
        let mut views = None;
        let mut stamps = mirrored.cursor();
        let (mut stale, mut to_clear): (Option<Vec<usize>>, Option<Vec<usize>>) = (None, None);
        let push_lazy = |slot: &mut Option<Vec<usize>>, cell: &RefCell<Vec<usize>>, idx: usize| {
            slot.get_or_insert_with(|| { let mut v = std::mem::take(&mut *cell.borrow_mut()); v.clear(); v }).push(idx);
        };
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
        let has_pending = !pending.is_empty();
        let slot_views = heap.slot_has_views.borrow();
        let foreign_miss = self.foreign_miss.borrow();
        let cz_skip = cleared_zero_skip_enabled();
        type PreCached<E> = Option<*const Rc<mirror_cache::CachedMirror<E>>>;
        #[cfg(target_os = "macos")]
        let parallel_hits = {
            let total_slots: usize = slot_spans.iter().map(|r| r.end.saturating_sub(r.start)).sum();
            let (parallel_on, min_slots) = parallel_remirror_config();
            if TILE_SLOTS == 512 && parallel_on && total_slots >= min_slots {
                const PARTS: usize = arena::PARALLEL_PREP_WORKERS;
                let cleared_zero = heap.cleared_zero.borrow();
                // Keep these borrows alive through process_slot so workers can return Rc pointers.
                resource_versions = Some(self.resource_versions.borrow());
                if self.cache_mirrors {
                    mirror_cache = Some(self.mirror_cache.borrow());
                    spans = Some(self.spans.borrow());
                }
                // Erase `B` so this nested struct does not capture the outer generic (E0401).
                struct FilterCtx {
                    mirrored: *const super::entries::Entries<MirrorStamp>,
                    pending: *const super::entries::Entries<([u8; 12], u64, u64)>,
                    slot_views: *const [u64],
                    cleared_zero: *const [u64],
                    foreign_miss: *const ForeignMissCache,
                    guest: *const guest_descriptors::GuestHeap,
                    mirror_cache: *const (),
                    spans: *const (),
                    resource_versions: *const CacheMap<usize, u64>,
                    images_of: *const super::entries::Entries<usize>,
                    heap_start: u64,
                    heap_count: usize,
                    has_pending: bool,
                    cz_skip: bool,
                    cache_mirrors: bool,
                    keep_placed_srv: bool,
                    heap_kind: HeapKind,
                    deps: table_clean::Dependencies,
                    mem_dep_floor: u64,
                    span_gen: u64,
                    view_tag: u32,
                }
                // SAFETY: workers only perform immutable reads on the ctx targets and volatile heap
                // reads while joined inside `textures::helpers::run`. No `Rc::clone` on workers.
                unsafe impl Sync for FilterCtx {}

                let ctx = FilterCtx {
                    mirrored: &*mirrored,
                    pending: &*pending,
                    slot_views: &slot_views[..],
                    cleared_zero: &cleared_zero[..],
                    foreign_miss: &*foreign_miss,
                    guest: &*guest_state,
                    mirror_cache: mirror_cache
                        .as_deref()
                        .map(|m| m as *const _ as *const ())
                        .unwrap_or(std::ptr::null()),
                    spans: spans
                        .as_deref()
                        .map(|s| s as *const _ as *const ())
                        .unwrap_or(std::ptr::null()),
                    resource_versions: resource_versions
                        .as_deref()
                        .map(|v| v as *const _)
                        .unwrap_or(std::ptr::null()),
                    images_of: images
                        .as_ref()
                        .map(|im| &im.of as *const _)
                        .unwrap_or(std::ptr::null()),
                    heap_start: heap.start,
                    heap_count: heap.count,
                    has_pending,
                    cz_skip,
                    cache_mirrors: self.cache_mirrors,
                    keep_placed_srv: self.keep_placed_srv,
                    heap_kind: heap.kind,
                    deps: dependencies,
                    mem_dep_floor: self.mem_dep_effective_floor(dependencies.memory),
                    span_gen: self.span_generation.get(),
                    view_tag,
                };
                let mut part_ranges = self
                    .parallel_classify_parts
                    .borrow_mut()
                    .take()
                    .unwrap_or_else(|| std::array::from_fn(|_| Vec::new()));
                partition_remirror_spans_into::<PARTS>(&mut part_ranges, slot_spans, total_slots);
                let mut reused = self
                    .parallel_classify_out
                    .borrow_mut()
                    .take()
                    .unwrap_or_else(|| std::array::from_fn(|_| Vec::new()));
                for v in &mut reused {
                    v.clear();
                }
                let out: [std::cell::UnsafeCell<Vec<ParallelHit<B::Descriptor>>>; PARTS] =
                    reused.map(std::cell::UnsafeCell::new);
                struct OutPtr<E>(*const [std::cell::UnsafeCell<Vec<ParallelHit<E>>>; PARTS]);
                // SAFETY: each part index is claimed once; pointee lives until join.
                unsafe impl<E> Sync for OutPtr<E> {}
                let out_ptr = OutPtr(&out);
                let any_guest_flag = std::sync::atomic::AtomicBool::new(false);
                let revalidated_total = std::sync::atomic::AtomicU64::new(0);
                let next_part = std::sync::atomic::AtomicUsize::new(0);
                let hits = {
                let ctx_ref = &ctx;
                let out_ref = &out_ptr;
                let parts_ref = &part_ranges;
                let work = || {
                    let ctx = ctx_ref;
                    let out_ptr = out_ref;
                    let part_ranges = parts_ref;
                    loop {
                        let p = next_part.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if p >= PARTS {
                            break;
                        }
                        if part_ranges[p].is_empty() {
                            continue;
                        }
                        // SAFETY: each `p` is claimed at most once; `ctx` targets stay immutable until join.
                        let (mirrored_ref, pending_ref, sv_ref, cz_ref, guest_ref, dst) = unsafe {
                            (
                                &*ctx.mirrored,
                                &*ctx.pending,
                                &*ctx.slot_views,
                                &*ctx.cleared_zero,
                                &*ctx.guest,
                                &mut *(*out_ptr.0)[p].get(),
                            )
                        };
                    let mut cur = mirrored_ref.cursor();
                    let mut local_any_guest = false;
                    let mut local_revalidated = 0u64;
                    let mut guest_fenced = false;
                    for range in &part_ranges[p] {
                        let s = range.start;
                        let e = range.end;
                        if s >= e {
                            continue;
                        }
                        let chunk_has_guest = guest_ref.has_any_in_range(s, e);
                        for index in s..e {
                        let ptr = (ctx.heap_start + index as u64 * 32) as *const u8;
                        // SAFETY: caller verified `records_readable(heap)` and `e <= heap.count`.
                        let head = unsafe { read_volatile_16(ptr) };
                        let is_guest = head_is_direct_guest(&head, ctx.view_tag);
                        if is_guest {
                            // Acquire once/part before guest tails; skip unchanged direct_pool on workers.
                            if !guest_fenced {
                                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                                guest_fenced = true;
                            }
                            let prev = cur.get(index);
                            let tail_ptr = (ctx.heap_start + index as u64 * 32 + 16) as *const u8;
                            // SAFETY: `index < heap.count`; Acquire fence above ordered the tail.
                            let tail = unsafe { read_volatile_16(tail_ptr) };
                            let Some(check_ok) = direct_vsharp::direct_guest_tile_classify(
                                head,
                                tail,
                                prev,
                                ctx.mem_dep_floor,
                                ctx.deps.memory,
                            ) else {
                                continue;
                            };
                            local_any_guest = true;
                            let mut flags = PARALLEL_HIT_GUEST;
                            if chunk_has_guest {
                                flags |= PARALLEL_HIT_CHUNK_GUEST;
                            }
                            if check_ok {
                                flags |= PARALLEL_HIT_CHECK_OK;
                            }
                            dst.push(ParallelHit {
                                index,
                                head,
                                tail,
                                flags,
                                pre_cached: None,
                            });
                            continue;
                        }
                        let record = record_from_head16(&head);
                        if u32::from_le_bytes(head[12..16].try_into().expect("4 bytes")) == 0
                            && crate::descriptor::is_direct_guest_record(&record)
                        {
                            continue;
                        }
                        if chunk_has_guest && guest_ref.has_any_at(index) {
                            dst.push(ParallelHit {
                                index,
                                head,
                                tail: [0; 16],
                                flags: PARALLEL_HIT_CHUNK_GUEST,
                                pre_cached: None,
                            });
                            continue;
                        }
                        let has_stamp = cur.get(index);
                        let mem_ok = |validated: u64| {
                            validated == ctx.deps.memory
                                || (ctx.span_gen != u64::MAX
                                    && ctx.deps.memory <= ctx.span_gen
                                    && validated >= ctx.mem_dep_floor
                                    && validated <= ctx.deps.memory)
                        };
                        // Fast path (95%+ of 500k+ heap slots): skip unchanged stamped records and
                        // unstamped zero/freelist slots BEFORE loading `slot_has_views`/`cleared_zero`
                        // bitmaps or probing `foreign_miss`.
                        match has_stamp {
                            Some(stamp) => {
                                if same_record(&stamp.record, &record) {
                                    let mem_current =
                                        stamp.memory_independent() || mem_ok(stamp.memory);
                                    if stamp.fixed_null()
                                        || (mem_current
                                            && (stamp.is_direct_pool()
                                                || stamp.resource_independent()
                                                || stamp.epoch.get() == ctx.deps.resources))
                                    {
                                        continue;
                                    }
                                    if mem_current
                                        && !stamp.is_direct_pool()
                                        && !ctx.resource_versions.is_null()
                                        && let Some((key, version)) = stamp.resources()
                                        && unsafe { &*ctx.resource_versions }
                                            .get(&key)
                                            .copied()
                                            .unwrap_or(0)
                                            == version
                                    {
                                        // Slot index ownership is exclusive per part; StampEpoch is AtomicU64.
                                        stamp.epoch.set(ctx.deps.resources);
                                        local_revalidated += 1;
                                        continue;
                                    }
                                }
                            }
                            None => {
                                if record_is_zero(&record)
                                    || is_freelist_slot(&record, ctx.heap_count)
                                {
                                    continue;
                                }
                            }
                        }
                        let non_view = record_tag(&record) != ctx.view_tag;
                        let slot_has_views = sv_ref
                            .get(index >> 6)
                            .is_some_and(|w| w & (1u64 << (index & 63)) != 0);
                        if has_stamp.is_none() && non_view && !slot_has_views {
                            if ctx.cz_skip {
                                let is_cz = cz_ref
                                    .get(index >> 6)
                                    .is_some_and(|w| w & (1u64 << (index & 63)) != 0);
                                if cleared_zero_non_view_skip(
                                    &record,
                                    false,
                                    false,
                                    false,
                                    is_cz,
                                    false,
                                ) {
                                    continue;
                                }
                            }
                            if unsafe { &*ctx.foreign_miss }.contains(&record) {
                                continue;
                            }
                        }
                        let already_pending = if !ctx.has_pending {
                            false
                        } else if has_stamp.is_none() {
                            if FAST != 2 {
                                pending_ref.get(&index).is_some_and(|&(prev, pmem, pepoch)| {
                                    if same_record(&prev, &record) {
                                        non_view
                                            || (pmem == PENDING_PERMANENT
                                                && pepoch == PENDING_PERMANENT)
                                            || (pmem == ctx.deps.memory
                                                && pepoch == ctx.deps.resources)
                                    } else {
                                        record_tag(&prev) != ctx.view_tag
                                            && non_view
                                            && !slot_has_views
                                    }
                                })
                            } else {
                                false
                            }
                        } else {
                            pending_ref.get(&index)
                                == Some(&(record, ctx.deps.memory, ctx.deps.resources))
                        };
                        if !already_pending {
                            let pre_cached = if ctx.cache_mirrors
                                && !non_view
                                && !ctx.mirror_cache.is_null()
                            {
                                // SAFETY: borrows stay live until after join + process_slot.
                                let cache = unsafe {
                                    &*ctx.mirror_cache.cast::<mirror_cache::MirrorCacheMap<B::Descriptor>>()
                                };
                                let versions = unsafe { &*ctx.resource_versions };
                                let span_map = unsafe {
                                    &*ctx.spans.cast::<HashMap<(usize, usize), Span<B>>>()
                                };
                                match cache.get(&record) {
                                    Some(c)
                                        if c.kind == ctx.heap_kind
                                            && (c.stamp.fixed_null()
                                                || ((c.stamp.memory_independent()
                                                    || mem_ok(c.memory.get()))
                                                    && (c.stamp.resource_independent()
                                                        || c.stamp.epoch.get() == ctx.deps.resources
                                                        || c.stamp.resources().is_some_and(
                                                            |(key, version)| {
                                                                let ok = versions
                                                                    .get(&key)
                                                                    .copied()
                                                                    .unwrap_or(0)
                                                                    == version;
                                                                if ok {
                                                                    // AtomicU64 store deduplicates repeated HashMap
                                                                    // probes when many slots share one cached SRV.
                                                                    c.stamp.epoch.set(ctx.deps.resources);
                                                                }
                                                                ok
                                                            },
                                                        ))))
                                            && c.span.is_none_or(|(key, ver)| {
                                                span_map
                                                    .get(&key)
                                                    .is_some_and(|sp| sp.version == ver)
                                            })
                                            && (!ctx.keep_placed_srv
                                                || has_stamp
                                                    .is_some_and(|s| same_record(&s.record, &record))
                                                || ctx.images_of.is_null()
                                                || unsafe { &*ctx.images_of }.get(&index).is_none()) =>
                                    {
                                        Some(c as *const _)
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            dst.push(ParallelHit {
                                index,
                                head,
                                tail: [0; 16],
                                flags: 0,
                                pre_cached,
                            });
                        }
                        }
                    }
                    if local_revalidated != 0 {
                        revalidated_total.fetch_add(local_revalidated, std::sync::atomic::Ordering::Relaxed);
                    }
                    if local_any_guest {
                        any_guest_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    }
                };
                // Under `BAREMETAL_OFFLOCK_PREP=1` / `BAREMETAL_TITLE_SPLIT=1`, release `TITLE`
                // under `PREP_GATE` around large parallel scans (>= 512 slots) while the 6
                // persistent workers read volatile heap records, revalidate stamps atomically, and
                // pre-resolve `mirror_cache` hits. Smaller spans skip the lock/gate bounce.
                let ran_parallel = if super::offlock_prep::should_unlock_parallel_remirror(
                    super::offlock_prep::unlock_enabled(),
                    total_slots,
                ) {
                    super::glue::with_title_unlocked(|| super::textures::helpers::run(&work))
                } else {
                    super::textures::helpers::run(&work)
                };
                if ran_parallel {
                    if any_guest_flag.load(std::sync::atomic::Ordering::Relaxed) {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    }
                    if self.trace_mirrors {
                        let rev = revalidated_total.load(std::sync::atomic::Ordering::Relaxed);
                        if rev > 0 {
                            frame_time::count(Metric::StampRevalidated, rev);
                        }
                    }
                    Some(out.map(std::cell::UnsafeCell::into_inner))
                } else {
                    // Put cleared scratch back even when workers did not run.
                    let mut back = out.map(std::cell::UnsafeCell::into_inner);
                    for v in &mut back {
                        v.clear();
                    }
                    *self.parallel_classify_out.borrow_mut() = Some(back);
                    None
                }
                };
                for v in &mut part_ranges {
                    v.clear();
                }
                *self.parallel_classify_parts.borrow_mut() = Some(part_ranges);
                hits
            } else {
                None
            }
        };
        #[cfg(not(target_os = "macos"))]
        let parallel_hits: Option<[Vec<ParallelHit<B::Descriptor>>; arena::PARALLEL_PREP_WORKERS]> =
            None;

        // Stack-backed guest-presence flags per span (zero heap alloc for <= 16 spans).
        let mut span_guest_inline = [false; 16];
        let mut span_guest_overflow: Vec<bool> = Vec::new();
        if parallel_hits.is_none() {
            if slot_spans.len() <= span_guest_inline.len() {
                for (dst, s) in span_guest_inline.iter_mut().zip(slot_spans.iter()) {
                    *dst = guest_state.has_any_in_range(s.start, s.end);
                }
            } else {
                span_guest_overflow = slot_spans
                    .iter()
                    .map(|s| guest_state.has_any_in_range(s.start, s.end))
                    .collect();
            }
        }
        // Lazy `cleared_zero` borrow for serial non-guest slots; dropped before
        // `direct_batch.finish()` (which mutates `cleared_zero` after the loop).
        let mut cleared_zero_ref: Option<std::cell::Ref<'_, Vec<u64>>> = None;
        let serial_mem_floor = self.mem_dep_effective_floor(dependencies.memory);
        let serial_span_gen = self.span_generation.get();
        let serial_mem_ok = |validated: u64| {
            validated == dependencies.memory
                || (serial_span_gen != u64::MAX
                    && dependencies.memory <= serial_span_gen
                    && validated >= serial_mem_floor
                    && validated <= dependencies.memory)
        };
        #[derive(Clone, Copy)]
        enum SlotOrigin {
            Serial,
            ParallelGuest { tail: [u8; 16], check_ok: bool },
            ParallelFiltered,
        }
        let mut process_slot =
            |index: usize,
             head: [u8; 16],
             is_guest: bool,
             tile_has_guest: bool,
             pre_cached: PreCached<B::Descriptor>,
             origin: SlotOrigin,
             quick: &mut Vec<(usize, [u8; 12], Quick)>,
             cached_hits: &mut Vec<Rc<mirror_cache::CachedMirror<B::Descriptor>>>| {
            let record = record_from_head16(&head);
            if matches!(origin, SlotOrigin::ParallelFiltered) {
                // `FilterCtx` already proved `!is_guest`, `!chunk_has_guest`, `!direct_guest`,
                // `!cleared_zero`, `!foreign_miss`, `!current`, `!already_pending`, and missed
                // `mirror_cache` (`pre_cached == None`): skip straight to entry_cache / classify.
                let kind = if self.entry_mode.get() == EntryMode::On
                    && let Some(hit) = entry_cache
                        .get_or_insert_with(|| self.entry_cache.borrow())
                        .classify_quick(record, dependencies, freed_views)
                {
                    hit
                } else {
                    let views = views.get_or_insert_with(crate::descriptor::view_records);
                    let view = views.get(record);
                    let res = resources.get_or_insert_with(|| self.resources.borrow());
                    let kind = Self::classify(view, res);
                    if let Quick::Nothing { words: None, .. } = kind
                        && let (Some(saved), Ok(view)) = (saved.as_deref_mut(), view)
                    {
                        saved.push((index, view.clone()));
                    }
                    kind
                };
                quick.push((index, record, kind));
                return;
            }
            let non_view = record_tag(&record) != view_tag;
            #[cfg(target_os = "macos")]
            let direct_guest = !non_view && crate::descriptor::is_direct_guest_record(&record);
            #[cfg(not(target_os = "macos"))]
            let direct_guest = false;
            #[cfg(target_os = "macos")]
            if direct_guest && u32::from_le_bytes(head[12..16].try_into().expect("4 bytes")) == 0 {
                return;
            }
            let mut cleared_guest = false;
            let mut guest_tail: Option<[u8; 16]> = None;
            let claim = if is_guest {
                if FAST == 1 && !batch_ready {
                    batch_ready = true;
                    direct_batch = self.direct_pool_slots(heap).map(|(p, c)| direct_vsharp::DirectVsharpBatch::new(self, heap, p, c));
                }
                match origin {
                    SlotOrigin::ParallelGuest { tail, check_ok } => {
                        if let Some(b) = direct_batch.as_mut() {
                            let Some((c, t)) = b.claim_known_tail(
                                self, heap, index, head, tail, check_ok, stamps.get(index),
                                has_pending && pending.contains_key(&index), &mut guest_state, dependencies,
                            ) else { return };
                            guest_tail = t;
                            c
                        } else {
                            guest_tail = Some(tail);
                            if check_ok {
                                guest_state.claim_verified_slot_parts(index, head, tail, self.guest_mode)
                            } else {
                                guest_state.deactivate(index);
                                GuestClaim::Cpu
                            }
                        }
                    }
                    _ => {
                        let tail_ptr = (heap.start + index as u64 * 32 + 16) as *const u8;
                        if let Some(b) = direct_batch.as_mut() {
                            let Some((c, tail)) = b.claim_tile_slot(
                                self, heap, index, head, tail_ptr, stamps.get(index),
                                has_pending && pending.contains_key(&index), &mut guest_state, dependencies,
                            ) else { return };
                            guest_tail = tail;
                            c
                        } else {
                            // SAFETY: `index < heap.count` and tile Acquire fence already ran.
                            let tail = unsafe { read_volatile_16(tail_ptr) };
                            if guest_descriptors::direct_record(&record)
                                && head[12..16] != baremetal_backend::guest_descriptor::slot_check(&head[4..12], &tail).to_le_bytes()
                            {
                                return;
                            }
                            guest_tail = Some(tail);
                            guest_state.claim_slot_parts(index, head, tail, self.guest_mode)
                        }
                    }
                }
            } else if tile_has_guest && guest_state.has_any_at(index) {
                let tag = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                guest_state.claim_non_guest(index, tag, self.guest_mode)
            } else {
                GuestClaim::Cpu
            };
            match claim {
                GuestClaim::Guest => {
                    if stamps.get(index).is_some() {
                        guest_state.mark_dirty(index);
                        push_lazy(&mut stale, &self.guest_stale, index);
                    } else if has_pending && pending.get(&index).is_some() {
                        push_lazy(&mut stale, &self.guest_stale, index);
                    }
                    return;
                }
                GuestClaim::TypedPromoted => return,
                GuestClaim::ClearAndCpu => {
                    push_lazy(&mut to_clear, &self.guest_clear, index);
                    cleared_guest = true;
                }
                GuestClaim::Cpu => {}
            }
            let has_stamp = stamps.get(index);
            if !direct_guest {
                match has_stamp {
                    Some(stamp) if same_record(&stamp.record, &record) => {
                        let mem_current =
                            stamp.memory_independent() || serial_mem_ok(stamp.memory);
                        if stamp.fixed_null()
                            || (mem_current
                                && (stamp.is_direct_pool()
                                    || stamp.resource_independent()
                                    || stamp.epoch.get() == dependencies.resources))
                        {
                            return;
                        }
                        if mem_current
                            && !stamp.is_direct_pool()
                            && self.stamp_resources_current_with_versions(
                                stamp,
                                dependencies.resources,
                                &mut resource_versions,
                            )
                        {
                            return;
                        }
                    }
                    None if record_is_zero(&record)
                        || is_freelist_slot(&record, heap.count) =>
                    {
                        return;
                    }
                    _ => {}
                }
            }
            let slot_has_views = slot_views
                .get(index >> 6)
                .is_some_and(|word| word & (1u64 << (index & 63)) != 0);
            if has_stamp.is_none() && !direct_guest && !slot_has_views {
                if cleared_guest
                    && non_view
                    && (!has_pending || !pending.contains_key(&index))
                {
                    // `clear_guest_entry` below clears backend, side tables & cleared_zero.
                    return;
                }
                if !cleared_guest {
                    if cz_skip && non_view {
                        let cz = cleared_zero_ref.get_or_insert_with(|| heap.cleared_zero.borrow());
                        let is_cz = cz
                            .get(index >> 6)
                            .is_some_and(|word| word & (1u64 << (index & 63)) != 0);
                        if cleared_zero_non_view_skip(
                            &record,
                            false,
                            false,
                            false,
                            is_cz,
                            false,
                        ) {
                            return;
                        }
                    }
                    if non_view && foreign_miss.contains(&record) {
                        return;
                    }
                }
            }
            let mut verify_foreign = false;
            let already_pending = if !has_pending || direct_guest || cleared_guest {
                false
            } else if FAST == 0
                && skip_pending_non_view(
                    &record,
                    has_stamp.is_some(),
                    &pending,
                    index,
                    slot_has_views,
                )
            {
                true
            } else if has_stamp.is_none() {
                pending.get(&index).is_some_and(|&(prev, pmem, pepoch)| {
                    if same_record(&prev, &record) {
                        return non_view
                            || (pmem == PENDING_PERMANENT && pepoch == PENDING_PERMANENT)
                            || (pmem == dependencies.memory && pepoch == dependencies.resources);
                    }
                    let reuse = record_tag(&prev) != view_tag && non_view && !slot_has_views;
                    verify_foreign = reuse && FAST == 2;
                    reuse && FAST != 2
                })
            } else {
                pending.get(&index)
                    == Some(&(record, dependencies.memory, dependencies.resources))
            };
            if !already_pending {
                let kind = if FAST == 2 && verify_foreign {
                    Quick::VerifyForeign
                } else if record_is_zero(&record) {
                    Quick::Nothing {
                        kind: Nothing::Empty,
                        words: Some(([0; 8], 0)),
                    }
                } else if non_view {
                    Quick::Nothing {
                        kind: Nothing::Foreign,
                        words: Some(([0; 8], 0)),
                    }
                } else if direct_guest {
                    #[cfg(target_os = "macos")]
                    {
                        let slot = guest_tail.map(|tail| {
                            let mut s = [0u8; 32];
                            s[..16].copy_from_slice(&head);
                            s[16..].copy_from_slice(&tail);
                            s
                        });
                        let view = slot
                            .as_ref()
                            .and_then(crate::descriptor::direct_guest_view)
                            .or_else(|| {
                                self.read_direct_guest_slot(heap, index)
                                    .and_then(|s| crate::descriptor::direct_guest_view(&s))
                            });
                        let res = resources.get_or_insert_with(|| self.resources.borrow());
                        view.as_ref().map_or(Quick::General, |v| Self::classify(Ok(v), res))
                    }
                    #[cfg(not(target_os = "macos"))]
                    unreachable!()
                } else if let Some(rc_ptr) = pre_cached {
                    // SAFETY: `rc_ptr` addresses an `Rc` inside `mirror_cache`, still borrowed.
                    let c = unsafe { &*rc_ptr };
                    if !c.stamp.fixed_null()
                        && !c.stamp.resource_independent()
                        && c.stamp.epoch.get() != dependencies.resources
                    {
                        c.stamp.epoch.set(dependencies.resources);
                    }
                    if let Some(mc) = mirror_cache.as_deref() {
                        c.observed_frame.set(mc.touch());
                    }
                    let hit_idx = cached_hits.len() as u32;
                    cached_hits.push(Rc::clone(c));
                    Quick::Cached(hit_idx)
                } else if self.cache_mirrors
                    && let Some(mc) = Some(mirror_cache.get_or_insert_with(|| self.mirror_cache.borrow()))
                    && let Some(c) = mc.get(&record)
                    && c.kind == heap.kind
                    && self.cached_entry_current_with_versions(
                        c,
                        dependencies.memory,
                        dependencies.resources,
                        &mut resource_versions,
                    )
                    && c.span.is_none_or(|(key, ver)| {
                        spans
                            .get_or_insert_with(|| self.spans.borrow())
                            .get(&key)
                            .is_some_and(|sp| sp.version == ver)
                    })
                    && (!self.keep_placed_srv
                        || has_stamp.is_some_and(|s| same_record(&s.record, &record))
                        || images_cur
                            .as_mut()
                            .is_none_or(|cur| cur.get(index).is_none()))
                {
                    c.observed_frame.set(mc.touch());
                    let hit_idx = cached_hits.len() as u32;
                    cached_hits.push(Rc::clone(c));
                    Quick::Cached(hit_idx)
                } else if self.entry_mode.get() == EntryMode::On
                    && let Some(hit) = entry_cache
                        .get_or_insert_with(|| self.entry_cache.borrow())
                        .classify_quick(record, dependencies, freed_views)
                {
                    hit
                } else {
                    let views = views.get_or_insert_with(crate::descriptor::view_records);
                    let view = views.get(record);
                    let res = resources.get_or_insert_with(|| self.resources.borrow());
                    let kind = Self::classify(view, res);
                    if let Quick::Nothing { words: None, .. } = kind
                        && let (Some(saved), Ok(view)) = (saved.as_deref_mut(), view)
                    {
                        saved.push((index, view.clone()));
                    }
                    kind
                };
                quick.push((index, record, kind));
            }
        };

        if let Some(mut chunks) = parallel_hits {
            let total_hits: usize = chunks.iter().map(Vec::len).sum();
            quick.reserve(total_hits);
            let parallel_mc = self.cache_mirrors.then(|| self.mirror_cache.borrow());
            for chunk in &chunks {
                for hit in chunk {
                    let index = hit.index;
                    let head = hit.head;
                    let is_guest = (hit.flags & PARALLEL_HIT_GUEST) != 0;
                    let chunk_has_guest = (hit.flags & PARALLEL_HIT_CHUNK_GUEST) != 0;
                    let pre_cached = hit.pre_cached;
                    // Worker already filtered these; bypass process_slot re-checks.
                    if !is_guest && !chunk_has_guest {
                        if let Some(rc_ptr) = pre_cached {
                            // SAFETY: `rc_ptr` addresses an `Rc` inside `mirror_cache`, still borrowed through join.
                            let c = unsafe { &*rc_ptr };
                            if !c.stamp.fixed_null()
                                && !c.stamp.resource_independent()
                                && c.stamp.epoch.get() != dependencies.resources
                            {
                                c.stamp.epoch.set(dependencies.resources);
                            }
                            if let Some(mc) = parallel_mc.as_deref() {
                                c.observed_frame.set(mc.touch());
                            }
                            let hit_idx = cached_hits.len() as u32;
                            cached_hits.push(Rc::clone(c));
                            quick.push((index, record_from_head16(&head), Quick::Cached(hit_idx)));
                            continue;
                        } else if FAST != 2 {
                            let record = record_from_head16(&head);
                            #[cfg(target_os = "macos")]
                            let direct_guest = crate::descriptor::is_direct_guest_record(&record);
                            #[cfg(not(target_os = "macos"))]
                            let direct_guest = false;
                            if record_tag(&record) != view_tag && !direct_guest {
                                let kind = if record_is_zero(&record) {
                                    Quick::Nothing {
                                        kind: Nothing::Empty,
                                        words: Some(([0; 8], 0)),
                                    }
                                } else {
                                    Quick::Nothing {
                                        kind: Nothing::Foreign,
                                        words: Some(([0; 8], 0)),
                                    }
                                };
                                quick.push((index, record, kind));
                                continue;
                            }
                            if !direct_guest {
                                process_slot(
                                    index,
                                    head,
                                    false,
                                    false,
                                    None,
                                    SlotOrigin::ParallelFiltered,
                                    quick,
                                    cached_hits,
                                );
                                continue;
                            }
                        }
                    }
                    let origin = if is_guest {
                        SlotOrigin::ParallelGuest {
                            tail: hit.tail,
                            check_ok: (hit.flags & PARALLEL_HIT_CHECK_OK) != 0,
                        }
                    } else {
                        SlotOrigin::Serial
                    };
                    process_slot(
                        index,
                        head,
                        is_guest,
                        chunk_has_guest,
                        pre_cached,
                        origin,
                        quick,
                        cached_hits,
                    );
                }
            }
            #[cfg(target_os = "macos")]
            {
                for v in &mut chunks {
                    v.clear();
                }
                *self.parallel_classify_out.borrow_mut() = Some(chunks);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = chunks;
            }
        } else {
            let span_guest_flags: &[bool] = if slot_spans.len() <= span_guest_inline.len() {
                &span_guest_inline[..slot_spans.len()]
            } else {
                &span_guest_overflow
            };
            let mut heads = [const { std::mem::MaybeUninit::<[u8; 16]>::uninit() }; TILE_SLOTS];
            let mut guest_bits = [0u64; BIT_WORDS];
            for (si, span) in slot_spans.iter().enumerate() {
                let (at, end) = (span.start, span.end);
                if at >= end {
                    continue;
                }
                let span_has_guest = span_guest_flags.get(si).copied().unwrap_or(false);
                let mut cursor = at;
                while cursor < end {
                    let tile_len = (end - cursor).min(TILE_SLOTS);
                    let tile_base = heap.start + cursor as u64 * 32;
                    let bit_words = (tile_len + 63) >> 6;
                    guest_bits[..bit_words].fill(0);
                    // Pass 1: read 16-byte headers across the tile into L1D without per-slot fences.
                    let mut any_guest = false;
                    for i in 0..tile_len {
                        let ptr = (tile_base + i as u64 * 32) as *const u8;
                        // SAFETY: caller verified `records_readable(heap)` and `cursor + tile_len <= heap.count`.
                        let head = unsafe { read_volatile_16(ptr) };
                        // SAFETY: `i < tile_len <= TILE_SLOTS`.
                        unsafe { heads.get_unchecked_mut(i).write(head); }
                        if head_is_direct_guest(&head, view_tag) {
                            // SAFETY: `(i >> 6) < bit_words <= TILE_SLOTS / 64`.
                            unsafe { *guest_bits.get_unchecked_mut(i >> 6) |= 1u64 << (i & 63); }
                            any_guest = true;
                        }
                    }
                    // ONE Acquire barrier for the entire 512-slot tile when any slot is a direct-guest slot!
                    if any_guest {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    }
                    // Pass 2: process each slot from L1D headers (and L1D payload tail only for guest slots).
                    let tile_has_guest = span_has_guest;
                    for i in 0..tile_len {
                        let index = cursor + i;
                        // SAFETY: Pass 1 initialized `heads[0..tile_len]`.
                        let head = unsafe { heads.get_unchecked(i).assume_init() };
                        let is_guest = any_guest
                            // SAFETY: `(i >> 6) < bit_words <= TILE_SLOTS / 64`.
                            && unsafe { (*guest_bits.get_unchecked(i >> 6) & (1u64 << (i & 63))) != 0 };
                        process_slot(
                            index,
                            head,
                            is_guest,
                            tile_has_guest,
                            None,
                            SlotOrigin::Serial,
                            quick,
                            cached_hits,
                        );
                    }
                    cursor += tile_len;
                }
            }
        }
        drop(process_slot);
        drop((slot_views, cleared_zero_ref, foreign_miss, mirrored, pending, views, guest_state, resource_versions));
        if let Some(batch) = direct_batch { batch.finish(self, heap); }
        if let Some(mut to_clear) = to_clear {
            for &index in &to_clear { self.clear_guest_entry(heap, index); }
            to_clear.clear();
            *self.guest_clear.borrow_mut() = to_clear;
        }
        if let Some(mut stale) = stale {
            self.forget_guest_stamps(heap, &stale);
            stale.clear();
            *self.guest_stale.borrow_mut() = stale;
        }
    }

    /// [`Self::mirror_record`] for the two kinds a ring heap's fresh entries mostly are, with
    /// nothing decoded twice, hashed or allocated: a plain buffer view that one pool mapping
    /// holds, and a record that is no view. The same state as the general path leaves; `None`
    /// when that path must run (a buffer no single mapping holds: spans, wraps, unmapped memory;
    /// a record with a cached snapshot).
    fn mirror_quick(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], quick: Quick, memory: u64, epoch: u64) -> Option<Result<bool, String>> {
        self.mirror_quick_with(heap, index, quick, (record, memory, epoch), |entry| {
            self.backend.write_buffer(&heap.heap, entry.index, &entry.buffer, entry.address, entry.size);
            heap.clear_cleared_zero(entry.index);
        })
    }

    fn mirror_quick_with(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        quick: Quick,
        (record, memory, epoch): ([u8; 12], u64, u64),
        write: impl FnOnce(BufferEntry<Rc<B::Buffer>>),
    ) -> Option<Result<bool, String>> {
        // The heap's address and stride tables, if made, as the general path writes them.
        let tables = |words: Option<([u32; 8], u32)>| {
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            if addresses.is_none() && strides.is_none() { return; }
            let (address, stride) = words.unwrap_or_else(|| {
                // Read in place (#13): neither takes a lock of the view table.
                let views = crate::descriptor::view_records();
                let view = views.get(record).ok();
                (self.address_words(view), self.stride_word(view))
            });
            let nz = address != [0; 8] || stride != 0;
            if nz || heap.take_side_table_nonzero(index) {
                if nz {
                    heap.set_side_table_nonzero(index);
                }
                if let Some(pages) = &*addresses { pages.write_at(8 * index, &address); }
                // No texture view takes this path: no minimum LOD clamp.
                if let Some(pages) = &*strides { Self::write_stride_words(pages, index, stride, 0); }
            }
        };
        match quick {
            Quick::General | Quick::Cached(_) | Quick::VerifyForeign => None,
            Quick::Nothing { kind, words } => {
                // A snapshot of the record replays in the general path (a view whose resource
                // the title is still releasing).
                if record[..4] == baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes()
                    && self.cache_mirrors
                    && self.mirror_cache.borrow().contains_key(&record)
                {
                    return None;
                }
                let had_stamp = heap.mirrored.borrow().contains_key(&index);
                self.forget_entry(heap, index);
                if had_stamp {
                    heap.title_views.borrow_mut().remove(&index);
                }
                tables(words);
                if matches!(kind, Nothing::Empty | Nothing::Foreign) && !heap.slot_has_views(index) {
                    heap.set_cleared_zero(index);
                } else {
                    heap.clear_cleared_zero(index);
                }
                self.count_quick(record, Some(kind), false);
                Some(Ok(false))
            }
            Quick::Buffer { addr, size, key, constant, words } => {
                self.forget_released();
                let hits_before = self.entry_hits.get();
                let (buf, ptr, sig, entry) = self.resolve_entry(record, addr, size, key, constant, words, epoch)?;
                let entry_hit = self.entry_hits.get() != hits_before;
                let skip_cleanup = self.skip_quick_buffer_cleanup(heap, index);
                // The stamp is replaced below: nothing between here and there can fail.
                if !skip_cleanup { Self::forget_views(heap, index); }
                tables(words);
                // Followed as the general path follows a view one pool run holds.
                match sig {
                    Some(sig) => drop(heap.title_views.borrow_mut().insert(index, (addr, u64::from(size), Some(sig)))),
                    None => drop(heap.title_views.borrow_mut().remove(&index)),
                }
                match entry {
                    Some(entry) => self.backend.write_buffer_words(&heap.heap, index, &buf, entry, size),
                    None => write(BufferEntry { index, buffer: buf, address: ptr, size }),
                }
                heap.clear_cleared_zero(index);
                if !skip_cleanup {
                    let had_image = heap.shows_at(index).is_some()
                        || heap
                            .mirrored
                            .borrow()
                            .get(&index)
                            .is_some_and(|st| st.resources().is_some());
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    heap.shows(index, None);
                    if had_image {
                        self.bump_image_mirrored_ver();
                    }
                }
                heap.mark_mirrored(index, self.quick_stamp(record, memory, epoch, key));
                if !entry_hit {
                    self.count_quick(record, None, constant);
                } else {
                    #[cfg(test)]
                    self.quick_mirrored.set(self.quick_mirrored.get() + 1);
                    #[cfg(target_os = "macos")]
                    if self.trace_mirrors {
                        frame_time::count(Metric::MirrorQuick, 1);
                    }
                }
                Some(Ok(true))
            }
        }
    }

    /// [`Self::resolve_pool_followed`] for a quick buffer view, with the entry words the backend
    /// makes of it (`None` when the cache is off or the backend has none). The result is a pure
    /// function of the range and the pool-table generation, so it is kept by view ticket and
    /// checked against the range; the generation is read before any resolution, so a change
    /// during one leaves the result under a generation that is dropped at the next look.
    /// Everything else a mirror does to the entry (side tables, stamp, residency) still runs.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn resolve_entry(
        &self,
        record: [u8; 12],
        addr: u64,
        size: u32,
        key: Option<usize>,
        constant: bool,
        table_words: Option<([u32; 8], u32)>,
        resources_epoch: u64,
    ) -> Option<(Rc<B::Buffer>, *const u8, Option<u64>, Option<[u64; 3]>)> {
        let mode = self.entry_mode.get();
        let len = u64::from(size);
        if mode == EntryMode::Off {
            let (buf, ptr, sig) = self.resolve_pool_followed(addr, len).ok().flatten()?;
            return Some((buf, ptr, sig, None));
        }
        let generation = self.memory.generation();
        let freed_views = crate::descriptor::freed_views();
        let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
        let kept = {
            let mut cache = self.entry_cache.borrow_mut();
            if cache.generation != generation || cache.freed_views != freed_views || cache.map.len() >= ENTRY_CACHE_LIMIT {
                cache.clear();
                cache.generation = generation;
                cache.freed_views = freed_views;
            }
            cache.map.get(&ticket).filter(|h| h.addr == addr && h.size == size).and_then(|h| Some((h.buf.upgrade()?, h.ptr, h.sig, h.words)))
        };
        if let Some((buf, ptr, sig, words)) = kept {
            self.entry_hits.set(self.entry_hits.get() + 1);
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::EntryCacheHits, 1); }
            if mode == EntryMode::On { return Some((buf, ptr, sig, Some(words))); }
            let fresh = self.resolve_pool_followed(addr, len).ok().flatten();
            let same = fresh.as_ref().is_some_and(|(b, p, s)| {
                Rc::ptr_eq(b, &buf) && *p == ptr && *s == sig && self.backend.buffer_words(b, *p, size) == Some(words)
            });
            if !same {
                let n = self.entry_missed.get() + 1;
                self.entry_missed.set(n);
                #[cfg(target_os = "macos")]
                frame_time::count(Metric::EntryCacheMissed, 1);
                if n <= 64 || n.is_power_of_two() {
                    tracing::warn!(missed = n, addr = format!("{addr:#x}"), size, "BAREMETAL_ENTRY_CACHE: a kept buffer view differs from a new resolution");
                }
            }
            let (buf, ptr, sig) = fresh?;
            return Some((buf, ptr, sig, None));
        }
        let (buf, ptr, sig) = self.resolve_pool_followed(addr, len).ok().flatten()?;
        let words = self.backend.buffer_words(&buf, ptr, size);
        if let Some(words) = words {
            self.entry_cache.borrow_mut().insert(
                ticket,
                EntryHit { addr, size, key, constant, table_words, resources_epoch, buf: Rc::downgrade(&buf), ptr, sig, words },
            );
        }
        // Verify mode writes as the cache-off path does.
        Some((buf, ptr, sig, if mode == EntryMode::On { words } else { None }))
    }

    /// The decode-cache miss counters of one quick mirror, as the general path counts them.
    fn count_quick(&self, record: [u8; 12], nothing: Option<Nothing>, constant: bool) {
        #[cfg(test)]
        {
            self.quick_mirrored.set(self.quick_mirrored.get() + 1);
            self.count_quick_calls.set(self.count_quick_calls.get() + 1);
        }
        // Only cache non-empty foreign records: `[0; 12]` is always skipped by `record_is_zero`
        // before `ForeignMissCache` is ever consulted, so skipping it avoids RefCell churn and
        // table pollution.
        if matches!(nothing, Some(Nothing::Foreign)) && ForeignMissCache::is_cacheable(&record) {
            self.note_foreign_miss(&record);
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            use mirror_cache::Miss;
            let reason = if !self.cache_mirrors { Miss::Disabled } else if matches!(nothing, Some(Nothing::Foreign | Nothing::Empty)) {
                Miss::Uncacheable
            } else {
                match self.mirror_misses.borrow().get(&record) {
                    None | Some(Miss::Cold) => Miss::Uncacheable,
                    Some(reason) => *reason,
                }
            };
            frame_time::count(reason.metric(), 1);
            frame_time::count(match nothing {
                Some(nothing) => nothing.metric(),
                None if constant => Metric::MissConstant,
                None => Metric::MissBuffer,
            }, 1);
            frame_time::count(Metric::MirrorQuick, 1);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (record, nothing, constant);
    }

    #[inline]
    fn foreign_miss_hit(&self, record: &[u8; 12]) -> bool {
        self.foreign_miss.borrow().contains(record)
    }

    #[inline]
    fn note_foreign_miss(&self, record: &[u8; 12]) {
        self.foreign_miss.borrow_mut().insert(record);
    }

    /// Keeps only a compatible, still-live SRV. Nulls, writes and incompatible views follow
    /// ordinary invalidation. Leave both the descriptor and its side tables intact for the retry.
    fn defer_placed_srv(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12]) -> bool {
        use crate::descriptor::View;
        let Some(old) = heap.shown(index) else { return false };
        let mirrored = heap.mirrored.borrow();
        let Some(stamp) = mirrored.get(&index) else { return false };
        if stamp.resources() != Some((old, self.resource_version(old))) || !self.knows(old) {
            return false;
        }
        let views = crate::descriptor::view_records();
        let (Ok(View::Placed(false, old_res, old_desc)), Ok(View::Placed(false, res, desc))) =
            (views.get(stamp.record), views.get(record))
        else { return false };
        // The placed key also ignores resource-description padding.
        if res[0] <= 1 || res[0] != old_res[0] || res[2..13] != old_res[2..13] || desc[..10] != old_desc[..10] {
            return false;
        }
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        let replacement = super::textures::placed_key(address, res);
        if !self.is_evicted(replacement) || self.is_covered(replacement) {
            return false;
        }
        self.wanted.borrow_mut().push(replacement);
        true
    }

    /// Both callers have already checked the slot's stamp; table scans also supply its bytes.
    fn mirror_record(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> Result<bool, String> {
        self.mirror_record_typed(heap, index, record, memory, epoch, false)
    }

    fn mirror_record_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64, promote_typed: bool) -> Result<bool, String> {
        if self.keep_placed_srv && self.defer_placed_srv(heap, index, record) {
            return Ok(false);
        }
        #[cfg(target_os = "macos")]
        let direct_guest = crate::descriptor::is_direct_guest_record(&record);
        #[cfg(target_os = "macos")]
        let direct_view = if direct_guest {
            let Some(view) = self.read_direct_guest_slot(heap, index)
                .filter(|slot| slot[..12] == record)
                .as_ref().and_then(crate::descriptor::direct_guest_view)
            else { return Ok(true); };
            Some(view)
        } else { None };
        self.forget_entry(heap, index);
        #[cfg(not(target_os = "macos"))]
        let direct_guest = false;
        let miss = if direct_guest {
            mirror_cache::Miss::Uncacheable
        } else {
            match self.cached_mirror(heap, index, record, memory, epoch, promote_typed) {
                Ok(()) => {
                    heap.clear_cleared_zero(index);
                    return Ok(true);
                }
                Err(reason) => reason,
            }
        };
        let (view, nothing) = if direct_guest {
            #[cfg(target_os = "macos")]
            { (direct_view, Nothing::Unknown) }
            #[cfg(not(target_os = "macos"))]
            unreachable!()
        } else {
            match crate::descriptor::view_records().get(record) {
                Ok(view) => (Some(view.clone()), Nothing::Unknown),
                Err(e) => (None, Nothing::of(e)),
            }
        };
        if heap.kind == HeapKind::Resource {
            let addresses = heap.addresses.borrow();
            let strides = heap.strides.borrow();
            if addresses.is_some() || strides.is_some() {
                let addr_words = if addresses.is_some() {
                    self.address_words(view.as_ref())
                } else {
                    [0; 8]
                };
                let (stride_w, image_w) = if strides.is_some() {
                    (
                        self.stride_word(view.as_ref()),
                        view.as_ref().map_or(0, |v| self.image_word(v)),
                    )
                } else {
                    (0, 0)
                };
                let nz = addr_words != [0; 8] || stride_w != 0 || image_w != 0;
                if nz || heap.take_side_table_nonzero(index) {
                    if nz {
                        heap.set_side_table_nonzero(index);
                    }
                    if let Some(pages) = addresses.as_deref() {
                        pages.write_at(8 * index, &addr_words);
                    }
                    if let Some(pages) = strides.as_deref() {
                        Self::write_stride_words(pages, index, stride_w, image_w);
                    }
                }
            }
        }
        if heap.kind == HeapKind::Sampler
            && let Some(sampler_words) = &*heap.sampler_words.borrow()
        {
            let words = Self::sampler_word_entry(view.as_ref());
            let nz = words != [0; 4];
            if nz || heap.take_side_table_nonzero(index) {
                if nz {
                    heap.set_side_table_nonzero(index);
                }
                sampler_words.write_at(4 * index, &words);
            }
        }
        let Some(view) = view else {
            if matches!(nothing, Nothing::Empty | Nothing::Foreign) {
                self.note_foreign_miss(&record);
                if !heap.slot_has_views(index) {
                    heap.set_cleared_zero(index);
                } else {
                    heap.clear_cleared_zero(index);
                }
            } else {
                heap.clear_cleared_zero(index);
            }
            let _miss = self.miss_counter(miss, None, None, nothing);
            return Ok(false);
        };
        heap.clear_cleared_zero(index);
        let mut stamp = self.stamp_of(record, memory, epoch, &view);
        let resources = self.resources.borrow();
        let decoded = decode(&view, &resources);
        let nothing = Nothing::undecoded(&view, &resources);
        // Plain buffer views are just a pool lookup and entry words. Only views that may
        // need an expensive texture-buffer promotion retain decoded backend snapshots.
        let mut cacheable = !direct_guest
            && (!self.fast_buffers
                || !matches!(&decoded, Some(Decoded::Buffer { addr, .. }) if *addr != 0)
                || typed_buffer(&view, &resources).is_some());
        let miss = self.miss_counter(miss, decoded.as_ref(), Some(&view), nothing);
        let Some(decoded) = decoded else { return Ok(false); };
        if !matches!(decoded, Decoded::Buffer { .. }) {
            heap.title_views.borrow_mut().remove(&index);
        }
        match decoded {
            // A buffer view of address 0 (what D3D12 writes for a null view): the null view, and
            // mirrored like any other entry, whatever its size. Nothing is ever mapped at 0 here
            // (title addresses are this process's, and `apps/baremetal/build.rs` keeps page 0 as
            // `__PAGEZERO`), and no buffer object is at 0 (a resource at address 0 is refused), so
            // neither a pool nor a wrap of the title's pages can ever hold it. Taken for memory in
            // no pool, it was tried again after every change to the pool table, which world
            // streaming makes all the time. Not a view whose title pages are followed either.
            Decoded::Buffer { addr: 0, .. } => {
                stamp.set_fixed_null(matches!(view, crate::descriptor::View::Constant(..) | crate::descriptor::View::Placed(..)));
                if stamp.resources().is_none()
                    && !matches!(view, crate::descriptor::View::Unordered(_, c, _) if c != 0)
                {
                    stamp.set_resource_independent();
                }
                heap.title_views.borrow_mut().remove(&index);
                let null = self.null_view()?;
                self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
                // No typed view over the null view: one pending from the entry's last record goes.
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
                heap.clear_cleared_zero(index);
            }
            Decoded::Buffer { addr, size } => {
                // Resolve through pool pointers (including stitched spans) first, as on the
                // pre-merge host: a title VA in the pool table need not be mapped in this
                // process. Only a range the span contract cannot serve tries a direct wrap.
                // Keep the wrap's own signature instead of walking again to infer its origin.
                let alias = || self.title_alias(addr, u64::from(size)).map(|(b, p, sig)| (b, p, None, None, Some(sig)));
                let found = self.resolve_view(addr, u64::from(size)).map(|v| (v.buf, v.ptr, v.span, v.own, None));
                let (buf, ptr, own_key) = match found.map_or_else(|e| alias().ok_or(e), Ok) {
                    Ok((buf, ptr, span, own_key, wrapped)) => {
                        if own_key.is_some() {
                            // Short-lived host-memory wraps must never be retained in `mirror_cache`.
                            cacheable = false;
                        } else {
                            // Address-only views (`Constant` and `Placed` buffer) over pool/title memory
                            // never consult `self.resources`; keep their stamps & cache entries across
                            // unrelated texture streaming `resources_epoch` bumps.
                            if matches!(view, crate::descriptor::View::Constant(..))
                                || matches!(view, crate::descriptor::View::Placed(_, res, _) if res[0] == 1)
                            {
                                stamp.set_resource_independent();
                            }
                            // Cross-mapping views benefit from caching their expensive validation.
                            cacheable |= !direct_guest && (span.is_some() || wrapped.is_some());
                        }
                        if let Some(span) = span {
                            heap.spanned.borrow_mut().insert(index, span);
                            heap.mark_slot_has_view(index);
                        }
                        // A view one pool run holds is followed as a wrap is: the title maps
                        // other pool pages under the same addresses (memory it frees and takes
                        // again) and writes the same record, so nothing else mirrors it again
                        // where no bound table shows it. Memory outside the pool table (the
                        // host's own) has no signature; a span is followed by `refresh_spans`.
                        let sig = wrapped.or_else(|| {
                            (span.is_none() && own_key.is_none() && self.follow_pool_views)
                                .then(|| self.alias_signature(addr, u64::from(size)))
                                .flatten()
                                // A remap since this mirror began can be in the signature and not
                                // in the entry (#46): one no mapping gives makes following mirror
                                // the entry again once that remap is looked at.
                                .map(|s| if self.memory.generation() == memory { s } else { !s })
                        });
                        if let Some(sig) = sig {
                            heap.title_views.borrow_mut().insert(index, (addr, u64::from(size), Some(sig)));
                        } else {
                            heap.title_views.borrow_mut().remove(&index);
                        }
                        (buf, ptr, own_key)
                    }
                    Err(e) => {
                        // Tried again when the title maps memory (a null record is not a view).
                        let mut unmapped = heap.unmapped.borrow_mut();
                        let mut marked_unmapped = false;
                        if addr != 0 && size != 0 && unmapped.len() < UNMAPPED_ENTRIES {
                            unmapped.insert(index, (addr, u64::from(size)));
                            marked_unmapped = true;
                        }
                        drop(unmapped);
                        if marked_unmapped {
                            heap.mark_slot_has_view(index);
                        }
                        // Tried again once the pages under it change: a gap the title maps
                        // later, say ([`Self::follow_title_pages`]).
                        if addr != 0 && size != 0 {
                            let sig = self.alias_signature(addr, u64::from(size));
                            heap.title_views.borrow_mut().insert(index, (addr, u64::from(size), sig));
                        }
                        let null = self.null_view()?;
                        self.backend.write_buffer(
                            &heap.heap,
                            index,
                            &null.buf,
                            null.ptr().cast_const(),
                            0,
                        );
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        // The null view has replaced whatever the cached record used to show.
                        if heap
                            .mirrored
                            .borrow_mut()
                            .remove(&index)
                            .is_some_and(|st| st.resources().is_some())
                        {
                            self.bump_image_mirrored_ver();
                        }
                        heap.pending_mirror.borrow_mut().insert(
                            index,
                            (
                                stamp.record,
                                stamp.memory,
                                stamp.epoch.get(),
                            ),
                        );
                        heap.shows(index, None);
                        heap.clear_cleared_zero(index);
                        return Err(e.into());
                    }
                };
                self.backend
                    .write_buffer(&heap.heap, index, &buf, ptr, size);
                heap.clear_cleared_zero(index);
                let typed_info = typed_buffer(&view, &resources);
                if super::descriptors::tracing_formats() {
                    super::descriptors::note_untyped(heap.start, index, &view, typed_info.is_some());
                }
                match typed_info {
                    Some((fmt, writable, is_explicit)) => {
                        heap.typed_pending.borrow_mut().set_with_meta(
                            index,
                            record,
                            (addr, size, fmt, writable),
                            is_explicit,
                        );
                    }
                    None => {
                        heap.typed_pending.borrow_mut().set(index, false, false);
                    }
                }
                heap.shows(index, None);
                heap.shows_own(index, own_key);
            }
            Decoded::Image {
                resource,
                dim,
                mips,
                slices,
                format,
                min_lod,
                swizzle,
            } => {
                let Some(Res::Texture(tex)) = resources.get(&resource) else {
                    if self.is_covered(resource) {
                        stamp.set_memory_independent();
                        self.backend.clear_entry(&heap.heap, index);
                        heap.shows(index, None);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        heap.pending_mirror.borrow_mut().remove(&index);
                        heap.mirrored.borrow_mut().insert(index, stamp);
                        heap.clear_cleared_zero(index);
                        self.bump_image_mirrored_ver();
                        return Ok(true);
                    }
                    // An evicted texture: made again at the next submission, which writes this
                    // entry then (registering bumps the epoch its retry waits for). Until then the
                    // entry shows nothing rather than what it showed before.
                    if self.evicted.borrow().contains(&resource) {
                        self.wanted.borrow_mut().push(resource);
                        self.backend.clear_entry(&heap.heap, index);
                        heap.shows(index, None);
                        heap.clear_cleared_zero(index);
                        self.bump_image_mirrored_ver();
                    }
                    // A view of no resource (D3D12's null descriptor): reads 0 and sizes 0, as the
                    // zeroed entry does, not as the view shown there before.
                    if resource == 0 {
                        stamp.set_memory_independent();
                        self.backend.clear_entry(&heap.heap, index);
                        heap.shows(index, None);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        heap.pending_mirror.borrow_mut().remove(&index);
                        heap.mirrored.borrow_mut().insert(index, stamp);
                        heap.clear_cleared_zero(index);
                        self.bump_image_mirrored_ver();
                        return Ok(true);
                    }
                    return Ok(false);
                };
                stamp.set_memory_independent();
                // A depth texture: an unordered access view shows a plane of its writable twin
                // (in the plane's own format, whatever the view's), any other view the texture.
                let plane = self.twin_plane(resource, tex, &view);
                if plane.is_some() {
                    let uses = if matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)) { &heap.twin_uavs } else { &heap.twin_srvs };
                    uses.borrow_mut().insert(index, resource);
                    heap.mark_slot_has_view(index);
                } else if self.depths.borrow().contains_key(&resource) {
                    heap.depth_srvs.borrow_mut().insert(index, resource);
                    heap.mark_slot_has_view(index);
                }
                if matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)) {
                    self.unordered.borrow_mut().insert(resource);
                }
                let format = format.or_else(|| info_format(resource));
                // A view with an explicit dimension, slice range or component mapping but no mip
                // range is the whole texture with that override.
                let mips = mips.or((dim.is_some() || slices.is_some() || swizzle != ViewDesc::IDENTITY).then_some((0, u32::MAX)));
                match (mips, format) {
                    _ if plane.is_some() => {
                        let (texture, format) = plane.as_ref().expect("a plane");
                        let v = self.backend.create_texture_view(texture, &twin::plane_view(*format, mips, swizzle))?;
                        self.backend.write_texture(&heap.heap, index, &v, if twin::preserve_view() { min_lod } else { 0.0 });
                    }
                    (Some((first, count)), Some(format)) if count > 0 => {
                        let (dropped, host_mips) = self.dropped.borrow().get(&resource).copied().unwrap_or((0, 0));
                        let mips = super::textures::host_mip_range(first as usize, count as usize, dropped, host_mips);
                        let v = self.backend.create_texture_view(
                            tex,
                            &ViewDesc {
                                format,
                                dim,
                                mips,
                                slices: slices.map_or((0, usize::MAX), |(first, count)| {
                                    (first as usize, count as usize)
                                }),
                                swizzle,
                            },
                        )?;
                        let min_lod = super::descriptors::host_min_lod(min_lod, first, dropped);
                        self.backend.write_texture(&heap.heap, index, &v, min_lod);
                    }
                    _ => self.backend.write_texture(&heap.heap, index, tex, min_lod),
                }
                heap.clear_cleared_zero(index);
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, Some(resource));
                self.bump_image_mirrored_ver();
            }
            Decoded::Sampler { desc, lod_bias } => {
                stamp.set_memory_independent();
                stamp.set_resource_independent();
                let s = self.backend.create_sampler(&desc)?;
                self.backend.write_sampler(&heap.heap, index, &s, lod_bias);
                heap.clear_cleared_zero(index);
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
            }
        }
        if cacheable { self.cache_mirror(heap, index, &Rc::new(stamp.clone()), &view); }
        else if self.cache_mirrors && miss.reason.get() == mirror_cache::Miss::Cold {
            miss.reason.set(mirror_cache::Miss::Uncacheable);
        }
        heap.mark_mirrored(index, stamp);
        Ok(true)
    }

    /// Minimum entries of each bound table checked at submission when a shader has no
    /// metadata for that table (or declares fewer entries).
    const TABLE_CHECK: usize = 16;

    /// Turns the collection of GPU-written texture keys on or off.
    pub(super) fn collect_written(&self, on: bool) {
        *self.written.borrow_mut() = on.then(Default::default);
    }

    pub(super) fn collecting_written(&self) -> bool {
        self.written.borrow().is_some()
    }

    /// The keys collected since the last call.
    pub(super) fn take_written(&self) -> Vec<usize> {
        self.note_written_epoch.set(self.note_written_epoch.get().wrapping_add(1).max(1));
        self.written.borrow_mut().as_mut().map_or_else(Vec::new, |w| w.drain().collect())
    }

    /// The textures dispatches prepared since the last call bound for unordered access, copy-back
    /// or not ([`Self::note_written`]).
    #[cfg(target_os = "macos")]
    pub(super) fn take_gpu_written(&self) -> Vec<usize> {
        self.note_written_epoch.set(self.note_written_epoch.get().wrapping_add(1).max(1));
        self.gpu_written.borrow_mut().drain().collect()
    }

    /// Notes `key` as a prepared dispatch's [`Self::note_written`] does.
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn note_written_key_for_test(&self, key: usize) {
        self.gpu_written.borrow_mut().insert(key);
        self.gpu_written_sticky.borrow_mut().insert(key);
    }

    /// Notes the textures the tables `root` binds hold unordered access views of: what a prepared
    /// dispatch may write. More than it does write (the shader may not use every entry).
    ///
    /// shortcut: a shader that indexes the descriptor heap itself, and pixel shader writes, are
    /// not seen; add them when a title texture needs it.
    fn note_written(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        let uav_slots = note_written::uav_table_slot_mask(binding);
        if uav_slots == Some(0) {
            return;
        }
        let mut written = std::mem::take(&mut *self.note_written_scratch.borrow_mut());
        written.clear();
        for (slot, r) in root.iter().enumerate() {
            if let Some(mask) = uav_slots
                && (slot >= 16 || mask & (1u16 << slot) == 0)
            {
                continue;
            }
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            // `BAREMETAL_UAV_DECLARED_ONLY=1`: only the entries the shader's metadata declares for
            // this table, so a neighbour it never names keeps taking the title's uploads.
            let declared = super::textures::uav_declared_only()
                .then(|| table_declared_count(slot, binding))
                .flatten();
            let span = match declared {
                Some(n) => *at..(*at + n).min(h.count),
                None => Self::table_span(h, slot, *at, binding),
            };
            self.append_table_written_for_note(h, span, &mut written);
        }
        if !written.is_empty() {
            if let Some(back) = self.written.borrow_mut().as_mut() {
                back.extend(written.iter().copied());
            }
            self.gpu_written.borrow_mut().extend(written.iter().copied());
            // Sticky for remirror bypass across take_gpu_written; Title keeps Tracked.gpu_written
            // until Unmap after barrier-owned Map (cpu_wrote_texture, unmapped == true).
            self.gpu_written_sticky.borrow_mut().extend(written.iter().copied());
            written.clear();
        }
        *self.note_written_scratch.borrow_mut() = written;
    }

    /// Install Marks the store stub wrote (shadow-verify / tests; scan stays on).
    pub(super) fn set_view_heap_marks(&self, marks: note_written::ViewHeapMarks) {
        *self.marks.borrow_mut() = Some(Box::new(marks));
    }

    /// Store+mark stub entry: record one view-heap store into Marks (allocation-free).
    pub(super) fn note_view_heap_store(
        &self,
        heap_first_byte: u64,
        heap_len_bytes: u64,
        dest: u64,
    ) -> bool {
        let mut slot = self.marks.borrow_mut();
        let marks = slot.get_or_insert_with(|| {
            Box::new(note_written::ViewHeapMarks::new(heap_first_byte, heap_len_bytes))
        });
        note_written::note_store(marks, heap_first_byte, heap_len_bytes, dest)
    }

    /// Marks active + full scan still running: compare; on mismatch keep the scan's answer.
    pub(super) fn shadow_verify_marks_slots(
        &self,
        heap_first: u64,
        heap_len: u64,
        span: std::ops::Range<usize>,
        scan_dirty: &[u32],
    ) -> Result<note_written::MarksVerifyReport, String> {
        let marks_guard = self.marks.borrow();
        let Some(marks) = marks_guard.as_deref() else {
            return Err("MARKS SHADOW-VERIFY: no Marks; full scan kept".into());
        };
        let Some(marks) = note_written::decode_for_heap(marks, heap_first, heap_len) else {
            return Err("MARKS SHADOW-VERIFY: Marks undecodable for heap; full scan kept".into());
        };
        // Consume Marks for the scanned span (same slots a write-driven path would visit).
        let _consumed = note_written::consume_dirty_slots(marks, heap_first, heap_len, span);
        match note_written::shadow_verify_gate(marks, scan_dirty) {
            Ok(r) => Ok(r),
            Err(msg) => {
                let report = note_written::verify_marks(marks, scan_dirty);
                note_written::report_marks_mismatch(heap_first, report.missed, report.invented);
                Err(msg)
            }
        }
    }

    fn shadow_verify_marks_after_scan(
        &self,
        heap: &NativeHeap<B>,
        span: std::ops::Range<usize>,
        scan_dirty: &[u32],
    ) {
        if !self.marks_shadow || self.marks.borrow().is_none() {
            return;
        }
        let heap_len = heap.count as u64 * Self::step(heap.kind);
        if let Err(msg) = self.shadow_verify_marks_slots(heap.start, heap_len, span, scan_dirty) {
            tracing::error!(heap = heap.start, "{msg}");
        }
    }

    /// Active-mode verify after a full scan: update skip streak / cool-off; clear span bits.
    fn shadow_verify_marks_after_scan_active(
        &self,
        heap: &NativeHeap<B>,
        span: std::ops::Range<usize>,
        scan_dirty: &[u32],
    ) {
        if !self.marks_active || self.marks.borrow().is_none() {
            return;
        }
        let heap_len = heap.count as u64 * Self::step(heap.kind);
        let result = self.shadow_verify_marks_slots(heap.start, heap_len, span.clone(), scan_dirty);
        if let Some(marks) = self.marks.borrow_mut().as_deref_mut() {
            note_written::clear_span_bits(marks, span);
        }
        match result {
            Ok(_) => self.marks_skip.borrow_mut().on_agree(),
            Err(msg) => {
                tracing::error!(heap = heap.start, "{msg}");
                self.marks_skip.borrow_mut().on_mismatch();
            }
        }
    }

    /// Marks dirty slots for `span` (clears those bits). `None` → missing/undecodable (keep scan).
    fn take_marks_dirty_slots(
        &self,
        heap: &NativeHeap<B>,
        span: std::ops::Range<usize>,
    ) -> Option<Vec<usize>> {
        let heap_len = heap.count as u64 * Self::step(heap.kind);
        let mut slot = self.marks.borrow_mut();
        let marks = slot.as_deref_mut()?;
        note_written::take_dirty_slots(marks, heap.start, heap_len, span)
    }

    /// The entries of the table bound at root `slot` from entry `at` that a submission checks
    /// ([`Self::remirror_tables`]): as many as the shader's table ranges reach, at least
    /// [`Self::TABLE_CHECK`], within the heap.
    pub(crate) fn table_span(h: &NativeHeap<B>, slot: usize, at: usize, binding: Option<&Binding>) -> std::ops::Range<usize> {
        at..(at + table_check_count(slot, binding, Self::TABLE_CHECK)).min(h.count)
    }

    /// The title's records of entries `span` of `h`: the whole span in one read (a system call),
    /// entry by entry only if part of it cannot be read. Never plain loads: an unreadable record
    /// reads as zeros.
    fn table_records(h: &NativeHeap<B>, span: std::ops::Range<usize>) -> Vec<[u8; 12]> {
        let step = Self::step(h.kind) as usize;
        let mut bytes = vec![0u8; span.len() * step];
        if super::safe_read((h.start + (span.start * step) as u64) as *const u8, &mut bytes) {
            bytes.chunks(step).map(|r| r[..12].try_into().expect("12 bytes")).collect()
        } else {
            span.map(|index| record_at(h.start + (index * step) as u64)).collect()
        }
    }

    /// The resources the records of the tables `lists`' draws and dispatches bind name now: the
    /// entries [`Self::remirror_tables`] mirrors when the lists are encoded, so a texture named
    /// there must be made before (the texture budget).
    pub(crate) fn resources_named<'a>(
        &self,
        lists: impl Iterator<Item = &'a NativeList<B>>,
    ) -> CacheSet<usize>
    where
        B: 'a,
    {
        let mut tables = Vec::new();
        for cmd in lists.flat_map(|l| &l.cmds) {
            let (root, binding) = match cmd {
                Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                Cmd::Draw { root, binding, .. } => (root, binding.as_deref()),
                _ => continue,
            };
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(h, at)) = r else { continue };
                if h.kind == HeapKind::Resource {
                    let span = Self::table_span(h, slot, *at, binding);
                    if !span.is_empty() {
                        tables.push((h.start, span.start, span.end, self.records_readable(h)));
                    }
                }
            }
        }
        self.resources_named_from_tables(tables)
    }

    pub(crate) fn resources_named_from_tables(
        &self,
        mut tables: Vec<(u64, usize, usize, bool)>,
    ) -> CacheSet<usize> {
        use crate::descriptor::View;
        #[cfg(target_os = "macos")]
        let fast_mode = super::textures::bake::scan_fast_mode();
        #[cfg(not(target_os = "macos"))]
        let fast_mode_on = false;
        #[cfg(target_os = "macos")]
        let fast_mode_on = fast_mode == super::textures::bake::FastMode::On;
        #[cfg(target_os = "macos")]
        let guest_on = self.guest_descriptors_on();
        #[cfg(not(target_os = "macos"))]
        let guest_on = false;

        tables.sort_unstable();
        tables.dedup();
        let mut named = CacheSet::default();
        let mut records = Vec::new();
        let mut vvie_records: Vec<[u8; 12]> = Vec::new();
        let mut views = None;
        let resources = self.resources.borrow();
        let step = Self::step(HeapKind::Resource) as usize;
        let add_view = |v: &View, out: &mut CacheSet<usize>| match v {
            View::Shader(r, _) | View::Unordered(r, ..) => {
                if !matches!(resources.get(r), Some(Res::Buffer(..))) {
                    out.insert(*r);
                }
            }
            View::Placed(_, res, d) if res[0] > 1 => {
                out.insert(super::textures::placed_key(
                    u64::from(d[10]) | u64::from(d[11]) << 32,
                    res,
                ));
            }
            _ => {}
        };
        // 2-pass 512-slot tiled scan over readable resource heap memory: at most ONE Acquire
        // fence per 512 slots instead of one per direct-guest slot, and zero VIEWS lock during scan.
        fn scan_readable_chunk(
            heap: u64,
            step: usize,
            start: usize,
            end: usize,
            guest_on: bool,
            out: &mut Vec<[u8; 12]>,
        ) {
            const TILE: usize = 512;
            let mut heads =
                [const { std::mem::MaybeUninit::<(usize, [u8; 16])>::uninit() }; TILE];
            let mut cursor = start;
            while cursor < end {
                let tile_end = (cursor + TILE).min(end);
                let mut n = 0usize;
                let mut any_guest = false;
                for index in cursor..tile_end {
                    let handle = heap + (index * step) as u64;
                    // SAFETY: `readable` came from `records_readable` over the whole heap (32B resource slot).
                    let head = unsafe { read_volatile_16(handle as *const u8) };
                    if &head[..4] != b"vVIE" {
                        continue;
                    }
                    if guest_on && head[12..16] != [0; 4] {
                        any_guest = true;
                    }
                    // SAFETY: `n < tile_end - cursor <= TILE`.
                    unsafe { heads.get_unchecked_mut(n).write((index, head)) };
                    n += 1;
                }
                if n != 0 {
                    if any_guest {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    }
                    for i in 0..n {
                        // SAFETY: Pass 1 initialized `heads[0..n]`.
                        let (index, head) = unsafe { heads.get_unchecked(i).assume_init() };
                        if guest_on {
                            let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
                            if check != 0 {
                                let handle = heap + (index * step) as u64;
                                // SAFETY: bytes `16..32` belong to the same 32-byte slot in the resource heap.
                                let v = unsafe { read_volatile_16((handle + 16) as *const u8) };
                                if check == baremetal_backend::guest_descriptor::slot_check(&head[4..12], &v) {
                                    continue;
                                }
                            }
                        }
                        out.push(record_from_head16(&head));
                    }
                }
                cursor = tile_end;
            }
        }
        let mut scan = |heap: u64, start: usize, end: usize, readable: bool| {
            if fast_mode_on && readable {
                #[cfg(target_os = "macos")]
                if end.saturating_sub(start) >= 1024 {
                    const PARTS: usize = arena::PARALLEL_PREP_WORKERS;
                    let total = end - start;
                    let part_len = total.div_ceil(PARTS);
                    let outs: [std::cell::UnsafeCell<Vec<[u8; 12]>>; PARTS] =
                        std::array::from_fn(|_| std::cell::UnsafeCell::new(Vec::new()));
                    struct OutPtr(*const [std::cell::UnsafeCell<Vec<[u8; 12]>>; PARTS]);
                    // SAFETY: each part index is claimed at most once; pointee lives until join.
                    unsafe impl Sync for OutPtr {}
                    let out_ptr = OutPtr(&outs);
                    let out_ref = &out_ptr;
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let work = || {
                        let out_ptr = out_ref;
                        loop {
                            let p = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if p >= PARTS {
                                break;
                            }
                            let s = start + p * part_len;
                            if s >= end {
                                break;
                            }
                            let e = (s + part_len).min(end);
                            // SAFETY: part `p` claimed once.
                            let dst = unsafe { &mut *(*out_ptr.0)[p].get() };
                            scan_readable_chunk(heap, step, s, e, guest_on, dst);
                        }
                    };
                    if !super::textures::helpers::run(&work) {
                        work();
                    }
                    for cell in outs {
                        vvie_records.extend(cell.into_inner());
                    }
                    return true;
                }
                scan_readable_chunk(heap, step, start, end, guest_on, &mut vvie_records);
                return true;
            }
            records.resize((end - start) * step, 0);
            if !super::safe_read((heap + (start * step) as u64) as *const u8, &mut records) {
                return false;
            }
            for record in records.chunks_exact(step).filter(|r| r[..12] != [0; 12]) {
                let record: [u8; 12] = record[..12].try_into().expect("12 bytes");
                let views = views.get_or_insert_with(crate::descriptor::view_records);
                if let Ok(v) = views.get(record) {
                    add_view(v, &mut named);
                }
            }
            true
        };
        let mut first = 0;
        while let Some(&(heap, start, mut end, mut readable)) = tables.get(first) {
            let mut next = first + 1;
            // Overlapping tables across shaders may have different lengths but name the same
            // entries. Read their union once, falling back to each table if a page is unmapped.
            while let Some(&(next_heap, next_start, next_end, next_readable)) = tables.get(next) {
                if next_heap != heap || next_start > end {
                    break;
                }
                end = end.max(next_end);
                readable &= next_readable;
                next += 1;
            }
            if !scan(heap, start, end, readable) && next - first > 1 {
                for &(heap, start, end, readable) in &tables[first..next] {
                    scan(heap, start, end, readable);
                }
            }
            first = next;
        }
        if !vvie_records.is_empty() {
            vvie_records.sort_unstable();
            vvie_records.dedup();
            let views = views.get_or_insert_with(crate::descriptor::view_records);
            for record in vvie_records {
                if let Ok(v) = views.get(record) {
                    add_view(v, &mut named);
                }
            }
        }
        named
    }

    /// Whether any texture is given up under the texture budget and not made again.
    /// Content state, placement lifecycle and residency state are three separate machines;
    /// bailing out of a clear optimisation must touch content state ONLY and never residency (#1008).
    pub(crate) fn any_evicted(&self) -> bool {
        !self.evicted.borrow().is_empty()
            && (self.budget_limit.get() > 0 || self.evicted_placed_again.get())
    }

    pub(crate) fn set_budget_limit(&self, limit: u64) {
        self.budget_limit.set(limit);
    }

    pub(crate) fn note_evicted_placed_again(&self) {
        self.evicted_placed_again.set(true);
    }

    pub(crate) fn clear_evicted_placed_again(&self) {
        self.evicted_placed_again.set(false);
    }

    /// Mirrors again entries whose record, mapping or resource identity changed since
    /// they were last mirrored. The title copies records into its shader-visible heaps with plain
    /// stores (the content draws' constant buffers, from frame ~700), which no device call reports,
    /// so their host entries stayed empty and the shaders read zeros.
    fn remirror_tables(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        self.remirror_tables_with_batch(root, binding, None);
    }

    fn remirror_tables_with_batch(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        mut batch: Option<&mut descriptor_batch::Check>,
    ) {
        if !root.iter().any(|r| matches!(r, Some(Root::Table(..)))) {
            return;
        }
        // Inclusive of mirror() calls; report separately so they are not added twice to mirror.
        #[cfg(target_os = "macos")]
        let _remirror = Timer::counted(Metric::Remirror, Metric::Remirrors);
        if self.memory.generation() > self.span_generation.get() {
            self.refresh_spans();
            if self.followed.get() != self.memory.generation() {
                self.follow_title_pages();
            }
        }
        let pool_gen = self.memory.generation();
        // `BAREMETAL_TRACE_DESCRIPTORS`: each entry mirrored again counted by why (#15).
        let trace = super::descriptor_trace::on();
        let heap_trace = heap_set_trace().is_some();
        let program = binding.map_or("no binding", |b| &*b.name);
        let promote_typed = binding
            .is_some_and(|b| b.typed_buffers || b.ps.as_ref().is_some_and(|p| p.typed_buffers));
        let typed_masks = binding.and_then(|b| match &b.ps {
            Some(ps) => super::list::combine_typed_buf_masks(b.typed_buf_masks, ps.typed_buf_masks),
            None => b.typed_buf_masks,
        });
        let mut views: Option<quick_run::Views> = None;
        let mut mirrored_any = false;
        let mut past: Vec<usize> = Vec::new();
        // `spans` = spans_replaced (remap gen); fresh spans_made must not force clean-table rescans.
        let mut dependencies = table_clean::Dependencies {
            memory: pool_gen,
            resources: self.resources_epoch.get(),
            spans: self.spans_replaced.get(),
        };
        let start_deps = dependencies;
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if mirrored_any {
                dependencies.resources = self.resources_epoch.get();
                dependencies.spans = self.spans_replaced.get();
            }
            let slot_promote = if !promote_typed {
                quick_run::TypedPromote::None
            } else if let Some(m) = typed_masks {
                match m.get(slot).copied().unwrap_or(0) {
                    0 => quick_run::TypedPromote::None,
                    bits => quick_run::TypedPromote::Mask(*at, bits),
                }
            } else {
                quick_run::TypedPromote::All
            };
            let mut checked = 0;
            let mut causes = super::descriptor_trace::Causes::default();
            let step = Self::step(h.kind) as usize;
            let end = Self::table_span(h, slot, *at, binding).end;
            // The trace (#15): how far the shaders can read this table when they are all known,
            // what the draw needs of it (as far as they read, even past what is checked), and the
            // attempts past that bound.
            let reach = if trace {
                super::descriptor_trace::known_reach(h.kind == HeapKind::Resource, binding, slot)
            } else {
                None
            };
            let past_from = reach.map(|n| at.saturating_add(n).min(end));
            if trace {
                past.clear();
                let needed_end = reach.map_or(end, |n| at.saturating_add(n).min(h.count));
                super::descriptor_trace::needed(h.start, (*at, needed_end));
            }
            if heap_trace {
                let frame = (crate::frame::current() as u32).saturating_add(1);
                let mut used = h.used.borrow_mut();
                if used.len() < end {
                    used.resize(h.count.max(end), 0);
                }
                used[*at..end].fill(frame);
            }
            let table = (h.start, Rc::as_ptr(h).cast(), *at, end);
            let start_spans_replaced = self.spans_replaced.get();
            let live = !matches!(h.records.get(), super::list::Records::Released);
            // Before clean/quick skips: force not-ready sampled binds in this table span.
            #[cfg(target_os = "macos")]
            self.ensure_sample_ready_span(h, *at, end, pool_gen, "table");
            let mru_hit = batch.as_ref().is_some_and(|b| b.is_mru_clean(table, dependencies));
            if live && (mru_hit || self.clean_tables.is_clean(table, dependencies)) {
                if !mru_hit && let Some(b) = batch.as_mut() {
                    b.note_clean(table, dependencies);
                }
                if self.clean_tables.remirror_budget.enabled() {
                    self.clean_tables
                        .remirror_budget
                        .note_skipped_clean(end.saturating_sub(*at) as u64);
                }
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                super::descriptor_trace::clean(h.start, slot, (*at, end));
                continue;
            }
            let mut gaps = self.clean_tables.gaps(table, dependencies);
            if !live {
                gaps.clear();
                gaps.push((*at, end));
            }
            // Off: whole-table read. With remirror budget keep ranges so a capped prefix can resume.
            if !self.table_ranges && !gaps.is_empty() && !self.clean_tables.remirror_budget.enabled() {
                gaps.clear();
                gaps.push((*at, end));
            }
            if gaps.is_empty() {
                self.clean_tables.recycle(gaps);
                if let Some(b) = batch.as_mut() {
                    b.note_clean(table, dependencies);
                }
                if self.clean_tables.remirror_budget.enabled() {
                    self.clean_tables
                        .remirror_budget
                        .note_skipped_clean(end.saturating_sub(*at) as u64);
                }
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                super::descriptor_trace::clean(h.start, slot, (*at, end));
                continue;
            }
            // Class B: draw-ramp multiplies remirror calls; cap dirty entries per frame, resume later.
            // History / gpu_written slots bypass the cap when BAREMETAL_REMIRROR_HISTORY is on.
            let mut budget_capped = false;
            if self.clean_tables.remirror_budget.enabled() {
                self.clean_tables
                    .remirror_budget
                    .sync_frame(crate::frame::current());
                let bypass = table_clean::remirror_history::on();
                let mut kept: Vec<(usize, usize)> = Vec::new();
                let mut budget_dead = false;
                for &(a, b) in &gaps {
                    let mut cur = a;
                    while cur < b {
                        let hist = bypass && self.slot_is_history(h, cur);
                        let mut end = cur + 1;
                        while end < b && (bypass && self.slot_is_history(h, end)) == hist {
                            end += 1;
                        }
                        if hist {
                            let n = (end - cur) as u64;
                            kept.push((cur, end));
                            self.clean_tables.remirror_budget.note_history_bypass(n);
                        } else if !budget_dead {
                            let want = (end - cur) as u32;
                            let got = self.clean_tables.remirror_budget.take(want);
                            if got > 0 {
                                kept.push((cur, cur + got as usize));
                            }
                            if got < want {
                                budget_dead = true;
                                budget_capped = true;
                            }
                        } else {
                            budget_capped = true;
                        }
                        cur = end;
                    }
                }
                self.clean_tables.recycle(gaps);
                gaps = kept;
                if gaps.is_empty() {
                    continue;
                }
            }
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::TableScan, 1); }
            let mut failed_slots: Vec<usize> = Vec::new();
            let mut whole_all = !budget_capped;
            let mut reads_failed = 0;
            let mut budget_processed: Vec<(usize, usize)> = Vec::new();
            let guest_heap = self.guest_heap(h);
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                let scanned: usize = gaps.iter().map(|g| g.1 - g.0).sum();
                frame_time::count(Metric::TableEntriesScanned, scanned as u64);
                frame_time::count(Metric::TableEntriesSkipped, (end - *at - scanned) as u64);
            }
            // Plain loads where the heap's memory is known readable; otherwise the whole span in
            // one read (a system call each), entry by entry only if part of it cannot be read.
            let loads = self.records_readable(h);
            // Each part of the table not known clean is read on its own.
            let mut span = Vec::new();
            for &(gap_at, gap_end) in &gaps {
            let (at, end) = (&gap_at, gap_end);
            let whole = loads || {
                span.clear();
                span.resize(end.saturating_sub(*at) * step, 0u8);
                #[cfg(target_os = "macos")]
                let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                super::safe_read((h.start + (*at * step) as u64) as *const u8, &mut span)
            };
            #[cfg(target_os = "macos")]
            if loads && self.trace_mirrors { frame_time::count(Metric::RecordLoads, 1); }
            let record_of = |index| self.scan_record(h, index, loads, (whole && !loads).then(|| {
                let offset = (index - *at) * step;
                &span[offset..offset + step]
            }), guest_heap);
            // One entry that needs it, mirrored: the quick path if it was classified for it.
            let mut mirror_entry = |index: usize, record: [u8; 12], read: bool, kind: Quick, res_gen: u64| {
                let handle = h.start + (index * step) as u64;
                // Asked before the mirror below replaces the stamp or the pending attempt.
                if trace {
                    causes.add(self.remirror_cause(h, index, read.then_some(record), pool_gen, res_gen));
                    if past_from.is_some_and(|from| index >= from) {
                        past.push(index);
                    }
                }
                if super::silent::on() {
                    super::silent::used("table-view", program, slot as u32);
                }
                let quick_done = self.mirror_quick(h, index, record, kind, pool_gen, res_gen);
                #[cfg(target_os = "macos")]
                if quick_done.is_some() && self.trace_mirrors { frame_time::count(Metric::Mirrors, 1); }
                // shortcut: views of resources the host has not realized yet are not made here
                // (`glue::mirror` does that for device writes); such an entry stays as it was.
                let result = if let Some(done) = quick_done {
                    done
                } else if self.cache_mirrors {
                    #[cfg(target_os = "macos")]
                    let _mirror = self.trace_mirrors.then(|| Timer::counted(Metric::Mirror, Metric::Mirrors));
                    self.mirror_record_typed(h, index, record, pool_gen, res_gen, slot_promote.wants(index))
                } else {
                    self.mirror(handle)
                };
                match result {
                    Ok(true) => {
                        mirrored_any = true;
                        if trace { causes.made += 1; }
                    }
                    Ok(false) => {
                        if trace { causes.put_off += 1; }
                        if should_skip_pending_mirror(h, index, &record) {
                            h.pending_mirror.borrow_mut().remove(&index);
                        } else {
                            h.pending_mirror
                                .borrow_mut()
                                .insert(index, pending_state_after_false(record, pool_gen, res_gen));
                        }
                    }
                    Err(e) => {
                        if trace { causes.failed += 1; }
                        failed_slots.push(index);
                        tracing::debug!(error = %e, handle = format!("{handle:#x}"), "a table entry was not mirrored at submission");
                        // The entry keeps its old view for this submission (`BAREMETAL_TRACE_SILENT`).
                        if super::silent::on() {
                            super::silent::note("table-view", program, slot as u32, handle, "entry");
                        }
                    }
                }
                // Only mirror() records success. In particular a null view
                // after an unmapped-buffer failure must be retried once mapped.
                // The trace: what this attempt left holds the zeros of a failed read.
                if trace && !read {
                    super::descriptor_trace::attempted_unread(&h.unread, index, Self::trace_reference(h, index));
                }
            };
            // Every record of the table checked and, if changed, classified in one pass: the
            // stamps, the pending retries and the resources borrowed once, and one lock of the
            // view table, released before anything is written. Only the changed entries are
            // kept, each with the bytes read: the bytes classified are the bytes mirrored and
            // stamped. What the pass decided holds while the resource epoch is the one it was
            // decided under (a UAV mirrored here can create a twin and invalidate later SRVs of
            // the table): from the first entry after a change, the exact loop below takes over.
            let mut exact_from = *at;
            if whole && self.quick_mirrors(h) {
                let mut quick = self.quick.take();
                quick.clear();
                let mut cached_hits = self.quick_cached.take();
                cached_hits.clear();
                let classified = self.resources_epoch.get();
                let mode = self.quick_run.mode(trace);
                let fast = if self.remirror_fast.is_off() || mode != mirror_cache::PrepMode::On {
                    mirror_cache::PrepMode::Off
                } else {
                    self.remirror_fast.mode(trace)
                };
                let need_saved = mode != mirror_cache::PrepMode::Off
                    && (h.addresses.borrow().is_some() || h.strides.borrow().is_some());
                let saved = if need_saved {
                    let v = views.get_or_insert_with(|| self.quick_views.replace(quick_run::Views::new()));
                    v.clear();
                    Some(v)
                } else {
                    None
                };
                let ordered_slice = batch.as_ref().and_then(|b| {
                    self.clean_tables
                        .ordered_slots(table, dependencies)
                        .map(|ord| {
                            let all = b.ordered_slots(table.1, ord);
                            let lo = all.partition_point(|&i| i < *at);
                            let hi = all.partition_point(|&i| i < end);
                            &all[lo..hi]
                        })
                });
                let slots_to_scan = ordered_slice.map_or(end.saturating_sub(*at), <[usize]>::len);
                #[cfg(target_os = "macos")]
                let offlock_prep = super::offlock_prep::should_use_offlock_select(
                    super::offlock_prep::unlock_enabled(),
                    super::offlock_prep::unlock_checking(),
                    slots_to_scan,
                );
                #[cfg(not(target_os = "macos"))]
                let offlock_prep = {
                    let _ = slots_to_scan;
                    false
                };
                #[cfg(target_os = "macos")]
                let use_parallel_tiled_guest = super::offlock_prep::prefer_parallel_tiled_guest(
                    super::offlock_prep::unlock_checking(),
                    loads,
                    guest_heap,
                    end <= h.count,
                    ordered_slice.is_some(),
                );
                #[cfg(not(target_os = "macos"))]
                let use_parallel_tiled_guest =
                    loads && guest_heap && end <= h.count && ordered_slice.is_none();
                #[cfg(target_os = "macos")]
                let use_parallel_ordered_guest = ordered_slice.is_some_and(|s| {
                    parallel_remirror_config().0
                        && super::offlock_prep::prefer_parallel_ordered_guest(
                            super::offlock_prep::unlock_checking(),
                            loads,
                            guest_heap,
                            end <= h.count,
                            s.len(),
                        )
                });
                #[cfg(not(target_os = "macos"))]
                let use_parallel_ordered_guest = false;
                let marks_choice = note_written::marks_submission(
                    if self.marks_active {
                        note_written::MarksMode::Active
                    } else if self.marks_shadow {
                        note_written::MarksMode::Shadow
                    } else {
                        note_written::MarksMode::Off
                    },
                    &self.marks_skip.borrow(),
                );
                let marks_dirty = if marks_choice == note_written::MarksSubmission::MarksSkip {
                    match self.take_marks_dirty_slots(h, *at..end) {
                        Some(dirty) => Some(dirty),
                        None => {
                            note_written::report_marks_skip_fallback(
                                h.start,
                                "marks missing or undecodable",
                            );
                            self.marks_skip.borrow_mut().on_mismatch();
                            None
                        }
                    }
                } else {
                    None
                };
                let used_marks_skip = marks_dirty.is_some();
                if let Some(dirty) = marks_dirty {
                    if !dirty.is_empty() {
                        self.classify_changes(
                            h,
                            dirty,
                            dependencies,
                            &mut quick,
                            Some(&mut cached_hits),
                            saved,
                            &record_of,
                        );
                    }
                } else if use_parallel_tiled_guest {
                    // Restores 6-thread `classify_changes_tiled_guest` + worker `pre_cached`
                    // `mirror_cache` lookups even when `OFFLOCK_PREP=1` / `TITLE_SPLIT=1` is on
                    // (`classify_changes_tiled_guest_with` unlocks TITLE under `PREP_GATE`).
                    self.classify_changes_tiled_guest(h, *at, end, dependencies, &mut quick, &mut cached_hits, saved, fast);
                } else if use_parallel_ordered_guest
                    && let Some(slice) = ordered_slice
                {
                    #[cfg(target_os = "macos")]
                    {
                        // Coalesce sorted `ordered_slice` (>= 256 slots) into contiguous runs and
                        // route through 6-thread `classify_spans_guest` (which also releases TITLE
                        // under `PREP_GATE` for >= 512 slots while preserving exact slot order).
                        let mut ranges = self.ordered_ranges_scratch.borrow_mut();
                        if ordered_slice_to_ranges(slice, &mut ranges) {
                            let spans = std::mem::take(&mut *ranges);
                            drop(ranges);
                            self.classify_spans_guest(
                                h,
                                &spans,
                                dependencies,
                                &mut quick,
                                &mut cached_hits,
                                saved,
                                fast,
                            );
                            let mut back = spans;
                            back.clear();
                            *self.ordered_ranges_scratch.borrow_mut() = back;
                        } else {
                            drop(ranges);
                            self.classify_changes(
                                h,
                                slice.iter().copied(),
                                dependencies,
                                &mut quick,
                                Some(&mut cached_hits),
                                saved,
                                record_of,
                            );
                        }
                    }
                } else if offlock_prep {
                    #[cfg(target_os = "macos")]
                    {
                        // s334: recycle scratch Vecs and read volatile heap records + select with
                        // TITLE released (`PREP_GATE` guarantees heap liveness while unlocked).
                        let mut scratch = self.offlock_select_scratch.take();
                        scratch.indices.clear();
                        if let Some(slice) = ordered_slice {
                            scratch.indices.extend_from_slice(slice);
                        } else {
                            scratch.indices.extend(*at..end);
                        }
                        let offlock_volatile =
                            loads && scratch.indices.iter().all(|&i| i < h.count);
                        if !offlock_volatile {
                            scratch.records.clear();
                            scratch.guest_present.clear();
                            for &i in &scratch.indices {
                                let (rec, _, guest) = record_of(i);
                                scratch.records.push(rec);
                                scratch.guest_present.push(guest.is_some());
                            }
                        }
                        self.select_changed_offlock_into(
                            h,
                            &mut scratch,
                            offlock_volatile.then_some((h.start, step, guest_heap)),
                            dependencies,
                        );
                        let hit_indices = scratch.changed.iter().map(|&i| scratch.indices[i]);
                        self.classify_changes(
                            h,
                            hit_indices,
                            dependencies,
                            &mut quick,
                            Some(&mut cached_hits),
                            saved,
                            record_of,
                        );
                        self.offlock_select_scratch.replace(scratch);
                    }
                } else if let Some(slice) = ordered_slice {
                    if !slice.is_empty() {
                        self.classify_changes(h, slice.iter().copied(), dependencies, &mut quick, Some(&mut cached_hits), saved, record_of);
                    }
                } else {
                    self.classify_changes(h, *at..end, dependencies, &mut quick, Some(&mut cached_hits), saved, record_of);
                }
                if self.marks_shadow {
                    let scan_dirty: Vec<u32> = quick.iter().map(|(i, _, _)| *i as u32).collect();
                    self.shadow_verify_marks_after_scan(h, *at..end, &scan_dirty);
                } else if self.marks_active && !used_marks_skip {
                    let scan_dirty: Vec<u32> = quick.iter().map(|(i, _, _)| *i as u32).collect();
                    self.shadow_verify_marks_after_scan_active(h, *at..end, &scan_dirty);
                }
                exact_from = if quick.is_empty() {
                    end
                } else {
                    static EMPTY_VIEWS: quick_run::Views = quick_run::Views::new();
                    let views_ref = views.as_ref().unwrap_or(&EMPTY_VIEWS);
                    self.run_quick(h, &quick, &cached_hits, views_ref, (pool_gen, classified), (mode, fast), slot_promote, |(index, record, kind)| {
                        mirror_entry(index, record, true, kind, classified);
                    }).unwrap_or(end)
                };
                checked += (exact_from - *at) as u64;
                cached_hits.clear();
                self.quick_cached.replace(cached_hits);
                self.quick.replace(quick);
            }
            for index in exact_from..end {
                let (record, read, guest) = record_of(index);
                checked += 1;
                reads_failed += u64::from(!read);
                #[cfg(target_os = "macos")]
                if guest_heap && guest_descriptors::unpublished_direct(record, guest.as_ref()) {
                    continue;
                }
                if self.guest_claim_or_clear(h, index, record, guest) {
                    self.forget_guest_stamp(h, index);
                    continue;
                }
                // A preceding UAV can create a twin and invalidate later SRVs in this table.
                let res_gen = self.resources_epoch.get();
                let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
                let has_stamp = h.mirrored.borrow().contains_key(&index);
                let pending = h.pending_mirror.borrow();
                let slot_has_views = h.slot_has_views(index);
                // Pending foreign/empty: skip before Quick::General / mirror_record_typed.
                // Direct guest records never take this skip when pool_gen/res_gen moved.
                let non_view_pending = skip_pending_non_view(
                    &record,
                    has_stamp,
                    &pending,
                    index,
                    slot_has_views,
                );
                let non_view_cleared_zero = cleared_zero_skip_enabled()
                    && cleared_zero_non_view_skip(
                        &record,
                        has_stamp,
                        guest_descriptors::direct_record(&record),
                        false,
                        h.is_cleared_zero(index),
                        slot_has_views,
                    );
                let foreign_miss = record_tag(&record) != view_tag
                    && !has_stamp
                    && !guest_descriptors::direct_record(&record)
                    && !slot_has_views
                    && self.foreign_miss_hit(&record);
                let pending_exact = !guest_descriptors::direct_record(&record)
                    && pending.get(&index) == Some(&(record, pool_gen, res_gen));
                let skip = ((record_is_zero(&record) || is_freelist_slot(&record, h.count)) && !has_stamp)
                    || non_view_cleared_zero
                    || foreign_miss
                    || self.mirror_current(h, index, record, pool_gen, res_gen)
                    || non_view_pending
                    || pending_exact;
                drop(pending);
                if skip {
                    continue;
                }
                mirror_entry(index, record, read, Quick::General, res_gen);
            }
            whole_all &= whole;
            budget_processed.push((gap_at, gap_end));
            }
            if self.clean_tables.remirror_budget.enabled() {
                let scanned: u64 = budget_processed.iter().map(|(a, b)| (*b - *a) as u64).sum();
                self.clean_tables.remirror_budget.note_remirrored(scanned);
            }
            self.clean_tables.recycle(gaps);
            // A UAV can create a twin during this scan; never certify earlier entries against
            // an epoch they were not checked against. Mapping changes likewise force a retry.
            // Fresh spans bump `spans_made` only (marks stay valid); replacements refuse.
            if let Some(b) = batch.as_mut() {
                b.invalidate_range(h.start, *at, end);
            }
            if live
                && self.memory.generation() == dependencies.memory
                && self.resources_epoch.get() == dependencies.resources
                && self.spans_replaced.get() == start_spans_replaced
            {
                let final_deps = table_clean::Dependencies {
                    memory: dependencies.memory,
                    resources: dependencies.resources,
                    spans: start_spans_replaced,
                };
                if budget_capped && failed_slots.is_empty() {
                    // Prefix only: remainder stays dirty and resumes under the next frame's budget.
                    for &(a, b) in &budget_processed {
                        self.clean_tables.mark((h.start, table.1, a, b), final_deps);
                    }
                } else if whole_all && failed_slots.is_empty() {
                    self.clean_tables.mark(table, final_deps);
                    if let Some(b) = batch.as_mut() {
                        b.note_clean(table, final_deps);
                    }
                } else if whole_all && self.table_ranges && failed_slots.len() <= 64 {
                    failed_slots.sort_unstable();
                    failed_slots.dedup();
                    self.mark_clean_excluding(h.start, table.1, &[*at..end], &failed_slots, final_deps);
                }
            }
            causes.reads_failed = reads_failed;
            super::descriptor_trace::record(h.start, slot, (*at, end), checked, &causes);
            if let Some(from) = past_from {
                super::descriptor_trace::past_bound(h.start, (end - from) as u64, &past);
            }
        }
        if let Some(mut v) = views {
            v.clear();
            self.quick_views.replace(v);
        }
        let deps_moved = self.memory.generation() != start_deps.memory
            || self.resources_epoch.get() != start_deps.resources
            || self.spans_replaced.get() != start_deps.spans;
        // Preserve unrelated clean tables in the MRU when a single-slot mirror did not move any
        // dependency epoch (overlapping MRU entries were already invalidated per-table above).
        if mirrored_any
            && (deps_moved || !self.table_ranges)
            && let Some(b) = batch.as_mut()
        {
            b.clear_clean_mru();
        }
    }

    /// Why `remirror_tables` mirrors entry `index` of `h` again (`BAREMETAL_TRACE_DESCRIPTORS`,
    /// #15): its bytes (`None`: unreadable) against its pending attempt or its stamp, unless an
    /// unreadable attempt left those, then what made the stamp stale (`stamp_current`, at mappings
    /// `memory` and resource epoch `epoch`). Asked only about entries found changed, before they
    /// are mirrored.
    fn remirror_cause(&self, h: &NativeHeap<B>, index: usize, record: Option<[u8; 12]>, memory: u64, epoch: u64) -> super::descriptor_trace::Why {
        use super::descriptor_trace::{Stamp, left_unread, why};
        let after_unreadable = left_unread(&h.unread, index, Self::trace_reference(h, index));
        let pending = h.pending_mirror.borrow().get(&index).map(|p| p.0);
        let mirrored = h.mirrored.borrow();
        let stamp = mirrored.get(&index).map(|s| Stamp {
            record: &s.record,
            memory_moved: !s.fixed_null() && s.memory != memory,
            resource_moved: s.resources().map(|(key, version)| self.resource_version(key) != version),
            epoch_moved: !s.resource_independent() && s.epoch.get() != epoch,
        });
        why(record.as_ref(), pending.as_ref(), stamp, after_unreadable)
    }

    /// What the next check of entry `index` of `h` compares its record with (the trace, #15).
    fn trace_reference(h: &NativeHeap<B>, index: usize) -> super::descriptor_trace::Reference {
        super::descriptor_trace::Reference {
            pending: h.pending_mirror.borrow().get(&index).copied(),
            stamp: h.mirrored.borrow().get(&index).map(|s| s.record),
        }
    }

    /// Promotes unmaterialized buffer entries to `texture_buffer` views lazily when the bound
    /// shader uses DXIL `TypedBuffer` operations: only the bound `Root::Table` spans, plus
    /// explicit (`stride == 0`) typed buffer views in `heap` when the shader also indexes
    /// `ResourceDescriptorHeap` directly.
    fn materialize_typed_buffers(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        heap: Option<&Rc<NativeHeap<B>>>,
    ) {
        if !Self::needs_typed_materialize(root, binding, heap) {
            return;
        }
        self.materialize_typed_buffers_inner(root, binding, heap);
    }

    /// Promotes an already-drained slice of pending typed-buffer slot indices on `h` in one
    /// batched pass (preferring inline `PendingTyped` metadata and taking at most one `VIEWS` lock).
    fn materialize_typed_drained(
        &self,
        h: &NativeHeap<B>,
        indices: &[usize],
        memory: u64,
        epoch: u64,
    ) {
        if indices.is_empty() {
            return;
        }
        let mut decoded = std::mem::take(&mut *self.typed_decoded_scratch.borrow_mut());
        decoded.clear();
        let mut need_views = false;
        {
            let mut pending = h.typed_pending.borrow_mut();
            let cache = self.cache_mirrors.then(|| self.mirror_cache.borrow());
            let mut writer: Option<B::HeapWriter<'_>> = None;
            let mut cached_typed_added = 0u64;
            #[cfg(target_os = "macos")]
            let mut cached_count = 0u64;
            let readable = self.records_readable(h);
            let step = Self::step(h.kind);
            let heap_start = h.start;
            let heap_count = h.count;
            for &index in indices {
                // The title supplied this live slot, and must not rewrite it while its command is
                // being prepared. Hoist `records_readable` outside the 10k-slot loop.
                let record = if index >= heap_count {
                    [0; 12]
                } else {
                    let handle = heap_start + index as u64 * step;
                    if readable {
                        // SAFETY: `readable` verified the live heap and `index < heap_count`.
                        unsafe { record_loaded(handle) }
                    } else {
                        record_at(handle)
                    }
                };
                let inline = pending.take_meta(index);
                let hit = if let Some(cache) = cache.as_deref()
                    && let Some(c) = cache.get(&record)
                    && self.cached_entry_current(c, memory, epoch)
                    && let Some((entry, is_typed)) = c.typed.get()
                {
                    c.observed_frame.set(cache.touch());
                    writer
                        .get_or_insert_with(|| self.backend.begin_heap_writes(&h.heap))
                        .write_descriptor(index, entry);
                    cached_typed_added += u64::from(*is_typed);
                    #[cfg(target_os = "macos")]
                    {
                        cached_count += 1;
                    }
                    true
                } else {
                    false
                };
                if !hit {
                    let resolved =
                        inline.and_then(|(meta_rec, spec)| (meta_rec == record).then_some(spec));
                    if resolved.is_none() {
                        need_views = true;
                    }
                    decoded.push((index, record, resolved));
                }
            }
            drop(writer);
            if cached_typed_added != 0 {
                self.typed_views.set(self.typed_views.get() + cached_typed_added);
            }
            #[cfg(target_os = "macos")]
            if cached_count != 0 && self.trace_mirrors {
                frame_time::count(Metric::MirrorCached, cached_count);
            }
        }
        if need_views {
            let views = crate::descriptor::view_records();
            let resources = self.resources.borrow();
            for (_, record, typed) in decoded.iter_mut() {
                if typed.is_some() {
                    continue;
                }
                *typed = views.get(*record).ok().and_then(|view| {
                    match (decode(view, &resources), typed_buffer(view, &resources)) {
                        (Some(Decoded::Buffer { addr, size }), Some((format, writable, _))) => {
                            Some((addr, size, format, writable))
                        }
                        _ => None,
                    }
                });
            }
        }
        let floor = self.mem_dep_effective_floor(memory);
        let spans_replaced = self.spans_replaced.get();
        let own_made = self.own_made.get();
        let mut promoted_any = false;
        let mut writer: Option<B::HeapWriter<'_>> = None;
        let mut cached_typed_added = 0u64;
        #[cfg(target_os = "macos")]
        let mut cached_count = 0u64;
        let mut to_cache_typed: Vec<(usize, [u8; 12], bool, Rc<B::Descriptor>)> = Vec::new();
        let mut iter = decoded.drain(..);
        while let Some((index, record, typed)) = iter.next() {
            let Some((addr, size, format, writable)) = typed else { continue };
            // Only re-probe `mirror_cache` if an earlier slot in this same batch promoted & cached a record.
            if promoted_any && self.cache_mirrors {
                if writer.is_none() && iter.len() == 0 {
                    if self.cached_typed(h, index, record, memory, epoch) {
                        continue;
                    }
                } else {
                    let cache = self.mirror_cache.borrow();
                    if let Some(c) = cache.get(&record)
                        && self.cached_entry_current(c, memory, epoch)
                        && let Some((entry, is_typed)) = c.typed.get()
                    {
                        c.observed_frame.set(cache.touch());
                        writer
                            .get_or_insert_with(|| self.backend.begin_heap_writes(&h.heap))
                            .write_descriptor(index, entry);
                        cached_typed_added += u64::from(*is_typed);
                        #[cfg(target_os = "macos")]
                        {
                            cached_count += 1;
                        }
                        continue;
                    }
                }
            }
            if self.cache_mirrors && addr != 0 && size != 0 {
                let mut content = self.typed_content_cache.borrow_mut();
                if let Some((entry, is_typed)) =
                    content.get((addr, size, format, writable), floor, spans_replaced, own_made)
                {
                    writer
                        .get_or_insert_with(|| self.backend.begin_heap_writes(&h.heap))
                        .write_descriptor(index, entry);
                    let entry_rc = Rc::clone(entry);
                    drop(content);
                    h.clear_cleared_zero(index);
                    h.shows_own(index, None);
                    cached_typed_added += u64::from(is_typed);
                    if self
                        .mirror_cache
                        .borrow()
                        .get(&record)
                        .is_some_and(|c| c.typed.get().is_none())
                    {
                        to_cache_typed.push((index, record, is_typed, entry_rc));
                    }
                    continue;
                }
            }
            // Flush open dense borrow before `write_typed_buffer` / `capture_descriptor`
            // borrow `heap.dense` directly.
            writer = None;
            let resolved = self
                .resolve_view(addr, u64::from(size))
                .ok()
                .map(|v| (v.buf, v.ptr, v.own))
                .or_else(|| self.title_alias(addr, u64::from(size)).map(|(b, p, _)| (b, p, None)));
            if let Some((buf, ptr, own_key)) = resolved {
                let typed = self.backend.write_typed_buffer(
                    &h.heap,
                    index,
                    &buf,
                    ptr,
                    size,
                    format,
                    writable,
                );
                h.clear_cleared_zero(index);
                h.shows_own(index, own_key);
                self.typed_views.set(self.typed_views.get() + u64::from(typed));
                if own_key.is_none() {
                    let cached_entry = self.cache_typed(h, index, record, typed);
                    if self.cache_mirrors && addr != 0 && size != 0 {
                        let entry = cached_entry.unwrap_or_else(|| {
                            Rc::new(self.backend.capture_descriptor(&h.heap, index))
                        });
                        self.typed_content_cache.borrow_mut().insert(
                            (addr, size, format, writable),
                            floor,
                            spans_replaced,
                            own_made,
                            (entry, typed),
                        );
                    }
                    promoted_any = true;
                }
            }
        }
        drop(iter);
        drop(writer);
        if cached_typed_added != 0 {
            self.typed_views.set(self.typed_views.get() + cached_typed_added);
        }
        #[cfg(target_os = "macos")]
        if cached_count != 0 && self.trace_mirrors {
            frame_time::count(Metric::MirrorCached, cached_count);
        }
        for (index, record, typed, entry) in to_cache_typed {
            self.cache_typed_with(h, index, record, typed, Some(entry));
        }
        decoded.clear();
        *self.typed_decoded_scratch.borrow_mut() = decoded;
    }

    /// Pre-materializes pending typed-buffer slots (and direct-guest structured candidates) once
    /// per heap inside `batch_tables_guest`, so per-draw `needs_typed_materialize` returns `false`
    /// in O(1) for every covered draw/dispatch in the submission.
    pub(super) fn batch_materialize_typed_heap(
        &self,
        heap: &NativeHeap<B>,
        spans: &[std::ops::Range<usize>],
        blocked: &[std::ops::Range<usize>],
        promote_all: bool,
        promote_slots: &[usize],
    ) {
        if heap.kind != HeapKind::Resource
            || (!promote_all && promote_slots.is_empty())
            || super::descriptors::tracing_formats()
        {
            return;
        }
        let in_blocked = |index: usize| {
            if blocked.is_empty() {
                return false;
            }
            let i = blocked.partition_point(|r| r.end <= index);
            blocked.get(i).is_some_and(|r| index >= r.start && index < r.end)
        };
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        if !heap.typed_pending.borrow().is_empty() {
            let mut indices = std::mem::take(&mut *self.typed_indices_scratch.borrow_mut());
            indices.clear();
            {
                let mut pending = heap.typed_pending.borrow_mut();
                if promote_all {
                    for span in spans {
                        if !pending.has_any_in_range(span.start..span.end) {
                            continue;
                        }
                        if blocked.is_empty() {
                            pending.drain_range(span.start, span.end, &mut indices);
                        } else {
                            let mut cur = span.start;
                            let first = blocked.partition_point(|r| r.end <= span.start);
                            for bad in &blocked[first..] {
                                if bad.start >= span.end {
                                    break;
                                }
                                if cur < bad.start {
                                    pending.drain_range(cur, bad.start, &mut indices);
                                }
                                cur = cur.max(bad.end);
                            }
                            if cur < span.end {
                                pending.drain_range(cur, span.end, &mut indices);
                            }
                        }
                    }
                } else {
                    for &slot in promote_slots {
                        if slot < heap.count && !in_blocked(slot) && pending.take_slot(slot) {
                            indices.push(slot);
                        }
                    }
                }
            }
            if !indices.is_empty() {
                self.materialize_typed_drained(heap, &indices, memory, epoch);
            }
            indices.clear();
            *self.typed_indices_scratch.borrow_mut() = indices;
        }
        #[cfg(target_os = "macos")]
        if heap.guest.borrow().has_typed_candidates() {
            if promote_all {
                for span in spans {
                    if !heap.guest.borrow().has_typed_candidates_in_range(span.start, span.end) {
                        continue;
                    }
                    if blocked.is_empty() {
                        self.promote_direct_guest_typed_range(
                            heap,
                            span.start..span.end,
                            None,
                            memory,
                            epoch,
                        );
                    } else {
                        let mut cur = span.start;
                        let first = blocked.partition_point(|r| r.end <= span.start);
                        for bad in &blocked[first..] {
                            if bad.start >= span.end {
                                break;
                            }
                            if cur < bad.start {
                                self.promote_direct_guest_typed_range(
                                    heap,
                                    cur..bad.start,
                                    None,
                                    memory,
                                    epoch,
                                );
                            }
                            cur = cur.max(bad.end);
                        }
                        if cur < span.end {
                            self.promote_direct_guest_typed_range(
                                heap,
                                cur..span.end,
                                None,
                                memory,
                                epoch,
                            );
                        }
                    }
                }
            } else if blocked.is_empty() {
                self.promote_direct_guest_typed_slots(heap, promote_slots, memory, epoch);
            } else {
                let filtered: Vec<usize> = promote_slots
                    .iter()
                    .copied()
                    .filter(|&s| !in_blocked(s))
                    .collect();
                self.promote_direct_guest_typed_slots(heap, &filtered, memory, epoch);
            }
        }
    }

    /// Inner body of [`Self::materialize_typed_buffers`] when the caller already verified
    /// [`Self::needs_typed_materialize`] (avoids redundant double-check on hot draws/dispatches).
    fn materialize_typed_buffers_inner(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        heap: Option<&Rc<NativeHeap<B>>>,
    ) {
        let masks = binding.and_then(|b| match &b.ps {
            Some(p) => super::list::combine_typed_buf_masks(b.typed_buf_masks, p.typed_buf_masks),
            None => b.typed_buf_masks,
        });
        let heap_typed = binding.is_some_and(|b| {
            b.heap_typed_buffers || b.ps.as_ref().is_some_and(|p| p.heap_typed_buffers)
        });
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        let mut indices = std::mem::take(&mut *self.typed_indices_scratch.borrow_mut());
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let slot_mask = match masks {
                Some(m) => match m.get(slot).copied() {
                    Some(sm) if sm != 0 => Some(sm),
                    _ => continue,
                },
                None => None,
            };
            let check = table_check_count(slot, binding, Self::TABLE_CHECK);
            let end = (*at + check).min(h.count);
            if super::descriptors::tracing_formats() {
                super::descriptors::note_typed_use(h.start, *at, end, binding.map_or("?", |b| &b.name));
            }
            {
                let pending = h.typed_pending.borrow();
                let any_pending = match slot_mask {
                    Some(sm) => pending.has_any_in_mask(*at, end, sm),
                    None => pending.has_any_in_range(*at..end),
                };
                if any_pending {
                    drop(pending);
                    indices.clear();
                    if let Some(sm) = slot_mask {
                        h.typed_pending.borrow_mut().drain_mask(*at, end, sm, &mut indices);
                    } else {
                        h.typed_pending.borrow_mut().drain_range(*at, end, &mut indices);
                    }
                    self.materialize_typed_drained(h, &indices, memory, epoch);
                }
            }
            #[cfg(target_os = "macos")]
            if {
                let g = h.guest.borrow();
                match slot_mask {
                    Some(sm) => g.has_typed_candidates_in_mask(*at, end, sm),
                    None => g.has_typed_candidates_in_range(*at, end),
                }
            } {
                self.promote_direct_guest_typed_range(h, *at..end, slot_mask, memory, epoch);
            }
        }
        if heap_typed
            && let Some(h) = heap
            && h.typed_pending.borrow().has_explicit()
        {
            indices.clear();
            h.typed_pending.borrow_mut().drain_explicit(&mut indices);
            self.materialize_typed_drained(h, &indices, memory, epoch);
        }
        indices.clear();
        *self.typed_indices_scratch.borrow_mut() = indices;
    }

    /// The arguments of a translated title shader: its user-data block, then its root views.
    /// `threads`: the dispatch's thread counts, for a shader that reads them.
    fn translated_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        heap: Option<&Rc<NativeHeap<B>>>,
        threads: [u32; 3],
        quad_sample_mask: Option<u8>,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        root_cbv_reads: &mut Vec<(u64, u64)>,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), PrepError> {
        use baremetal_shader::emit::{
            DISPATCH_THREADS, HW_RT_TLAS, QUAD_SAMPLE_MASK, ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET,
        };
        use baremetal_shader::RootType;
        let set = |slot: u8| {
            root.get(usize::from(slot))
                .and_then(|r| r.as_ref())
                .ok_or_else(|| PrepError::never_set(slot))
        };
        let mut args = std::mem::take(&mut p.root);
        // Every draw and dispatch comes here (a draw twice, with its pixel stage): the user data is
        // written in place in one reservation, with no scratch vector, second copy or regrowth
        // for the view addresses after it (about 6.5 ms a world frame went to this loop, #23).
        args.0.reserve(b.dwords * 4 + b.views.len() * 8 + 8);
        if b.dwords > 0 {
            let block = args.zeroed_dwords(b.dwords);
            // A root view's SRV, UAV and offset dwords name one address: one pair lookup for them.
            // Keyed on the heap too, since the pair index depends on it (`heap.count`).
            let mut last_view: Option<(*const NativeHeap<B>, u64, (u32, u32))> = None;
            let has_silent = super::silent::on();
            let pool_chunks_on = self.pool_chunks.enabled();
            for u in &b.user_data {
                if u.slot == DISPATCH_THREADS {
                    args.set_dword(block, u.index as usize, threads.get(u.dword as usize).copied().unwrap_or(u32::MAX));
                    continue;
                }
                if u.slot == baremetal_shader::emit::FRAME_SECONDS {
                    args.set_dword(block, u.index as usize, super::exposure::step_bits());
                    continue;
                }
                if u.slot == QUAD_SAMPLE_MASK {
                    args.set_dword(block, u.index as usize, u32::from(quad_sample_mask.unwrap_or(0xf)));
                    continue;
                }
                // Metal patches the TLAS `gpuResourceID` into this dword at encode time.
                if u.slot == HW_RT_TLAS {
                    args.set_dword(block, u.index as usize, 0);
                    continue;
                }
                let value = match (u.root, set(u.slot)?) {
                    (RootType::Constants, Root::Constants(c)) => {
                        c.get(u.dword as usize).copied().unwrap_or(0)
                    }
                    // The byte offset of the table's first entry in its heap.
                    (RootType::Table, Root::Table(h, at)) => (*at as u64 * Self::step(h.kind)) as u32,
                    (RootType::Descriptor, Root::View(a)) if u.dword < 2 => {
                        if pool_chunks_on && u.dword == 0 && let Some(m) = self.memory.mapping_at(*a) {
                            self.pool_chunks.note_mapping_addr(&m, *a);
                        }
                        // The shader computes addresses from these dwords through the page table:
                        // outside every pool they read zeros (`BAREMETAL_TRACE_SILENT`).
                        if u.dword == 0 && has_silent {
                            super::silent::used("root-address", &b.name, u32::from(u.slot));
                            if self.memory.mapping_at(*a).is_none() {
                                let class = super::silent::class(*a, self.has_own_buffer(*a));
                                super::silent::note("root-address", &b.name, u32::from(u.slot), *a, class);
                            }
                        }
                        (a >> (32 * u.dword)) as u32
                    }
                    // A view of the pool holding the root view, and the address's offset in it.
                    (RootType::Descriptor, Root::View(a))
                        if matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW | ROOT_VIEW_OFFSET) =>
                    {
                        if p.heap.is_none() {
                            p.heap = Some(match heap {
                                Some(h) => h.clone(),
                                None => self.host_heap()?,
                            });
                        }
                        let heap = p.heap.as_deref().expect("heap populated");
                        let (view, offset) = match last_view {
                            Some((h, at, found)) if std::ptr::eq(h, heap as *const _) && at == *a => found,
                            _ => {
                                let found = self.root_view_memo(heap, *a);
                                last_view = Some((heap as *const _, *a, found));
                                found
                            }
                        };
                        // The null view pair: the shader reads zeros there (`BAREMETAL_TRACE_SILENT`).
                        if u.dword != ROOT_VIEW_OFFSET && has_silent {
                            super::silent::used("root-view", &b.name, u32::from(u.slot));
                            if view == addr::pair_index(heap.count as u32, 0) {
                                let class = super::silent::class(*a, self.has_own_buffer(*a));
                                super::silent::note("root-view", &b.name, u32::from(u.slot), *a, class);
                            }
                        }
                        match u.dword {
                            ROOT_SRV_VIEW => view,
                            ROOT_UAV_VIEW => view + 1,
                            _ => offset,
                        }
                    }
                    (kind, _) => {
                        return Err(format!(
                            "root parameter {} is not what the shader reads it as ({kind:?}, dword {})",
                            u.slot, u.dword
                        )
                        .into());
                    }
                };
                args.set_dword(block, u.index as usize, value);
            }
        }
        if !b.views.is_empty() {
            if self.args_memo_on {
                let mem_gen = self.memory.generation();
                let pair_epoch = self.contract.borrow().pairs.epoch;
                let already_valid = self.release_generation.get() == mem_gen
                    && cache
                        .as_ref()
                        .is_some_and(|c| c.args_memo_validated == Some((mem_gen, pair_epoch)));
                if !already_valid {
                    self.forget_released();
                    let mem_gen = self.memory.generation();
                    let pair_epoch = self.contract.borrow().pairs.epoch;
                    self.args_memo
                        .borrow_mut()
                        .revalidate(&self.memory, mem_gen, pair_epoch);
                    if let Some(c) = cache.as_mut() {
                        c.args_memo_validated = Some((mem_gen, pair_epoch));
                    }
                }
                let mut memo = Some(self.args_memo.borrow());
                for &(slot, kind) in &b.views {
                    if slot == baremetal_shader::emit::VIEW_STRIDES {
                        let heap_ptr = p
                            .heap
                            .as_ref()
                            .or(heap)
                            .map(Rc::as_ptr)
                            .unwrap_or(std::ptr::null());
                        if !heap_ptr.is_null()
                            && let Some(c) = cache.as_mut()
                            && let Some((ptr, buf, gpu)) = &c.view_strides
                            && *ptr == heap_ptr
                        {
                            bufs.push(buf.clone());
                            args = args.address(*gpu);
                            continue;
                        }
                        let heap = match (&p.heap, heap) {
                            (Some(h), _) | (None, Some(h)) => h.clone(),
                            (None, None) => {
                                let h = self.host_heap()?;
                                p.heap = Some(h.clone());
                                h
                            }
                        };
                        let heap_ptr = Rc::as_ptr(&heap);
                        let pages = self.view_strides(&heap)?;
                        let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                        bufs.push(pages.buf.clone());
                        if let Some(c) = cache.as_mut() {
                            c.view_strides = Some((heap_ptr, pages.buf.clone(), gpu));
                        }
                        args = args.address(gpu);
                        continue;
                    }
                    let Root::View(a) = set(slot)? else {
                        return Err(format!("root parameter {slot} is not a root view").into());
                    };
                    let (buf, gpu) = if let Some(hit) = memo.as_ref().and_then(|m| m.bufs.get(a)) {
                        hit.clone()
                    } else {
                        // Drop memo before resolve: forget_released may clear args_memo.
                        drop(memo.take());
                        let (buf, ptr) = self.resolve_root_view(*a)?;
                        let made = (buf.clone(), self.backend.gpu_address(&buf, ptr));
                        let cur_gen = self.memory.generation();
                        let cur_pair = self.contract.borrow().pairs.epoch;
                        {
                            let mut m = self.args_memo.borrow_mut();
                            m.revalidate(&self.memory, cur_gen, cur_pair);
                            // Only a pool mapping is kept in the memo (host/span can change without it).
                            if self.memory.mapping_at(*a).is_some() {
                                if m.bufs.len() >= ArgsMemo::<B>::MAX_ENTRIES {
                                    m.bufs.clear();
                                }
                                m.bufs.insert(*a, made.clone());
                            }
                        }
                        if let Some(c) = cache.as_mut() {
                            c.args_memo_validated = Some((cur_gen, cur_pair));
                        }
                        memo = Some(self.args_memo.borrow());
                        made
                    };
                    bufs.push(buf);
                    if kind == super::list::View::Cbv {
                        root_cbv_reads.push((gpu, 65536));
                    } else {
                        p.untracked_resources = true;
                        if kind != super::list::View::Srv {
                            p.untracked_writes = true;
                        }
                    }
                    args = args.address(gpu);
                }
            } else {
                for &(slot, kind) in &b.views {
                    // The translator's own table, not a title root parameter: the strides of the views
                    // in the heap the shader indexes.
                    if slot == baremetal_shader::emit::VIEW_STRIDES {
                        let heap_ptr = p
                            .heap
                            .as_ref()
                            .or(heap)
                            .map(Rc::as_ptr)
                            .unwrap_or(std::ptr::null());
                        if !heap_ptr.is_null()
                            && let Some(c) = cache.as_mut()
                            && let Some((ptr, buf, gpu)) = &c.view_strides
                            && *ptr == heap_ptr
                        {
                            bufs.push(buf.clone());
                            args = args.address(*gpu);
                            continue;
                        }
                        let heap = match (&p.heap, heap) {
                            (Some(h), _) | (None, Some(h)) => h.clone(),
                            (None, None) => {
                                let h = self.host_heap()?;
                                p.heap = Some(h.clone());
                                h
                            }
                        };
                        let heap_ptr = Rc::as_ptr(&heap);
                        let pages = self.view_strides(&heap)?;
                        let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                        bufs.push(pages.buf.clone());
                        if let Some(c) = cache.as_mut() {
                            c.view_strides = Some((heap_ptr, pages.buf.clone(), gpu));
                        }
                        args = args.address(gpu);
                        continue;
                    }
                    let Root::View(a) = set(slot)? else {
                        return Err(format!("root parameter {slot} is not a root view").into());
                    };
                    let (buf, gpu) = self.root_buffer(*a)?;
                    bufs.push(buf);
                    if kind == super::list::View::Cbv {
                        // D3D12 root CBVs span at most 64 KiB of constant data (clamped to pool bounds).
                        root_cbv_reads.push((gpu, 65536));
                    } else {
                        p.untracked_resources = true;
                        if kind != super::list::View::Srv {
                            p.untracked_writes = true;
                        }
                    }
                    args = args.address(gpu);
                }
            }
        }
        p.root = args;
        Ok(())
    }

    /// The pool buffer and GPU address of root view `a` ([`Self::resolve`] and `gpu_address`), kept
    /// with `BAREMETAL_ARGS_MEMO` for the next command that binds the same address.
    fn root_buffer(&self, a: u64) -> Result<(Rc<B::Buffer>, u64), PrepError> {
        let gpu = |buf: &Rc<B::Buffer>, ptr| self.backend.gpu_address(buf, ptr);
        if !self.args_memo_on {
            let (buf, ptr) = self.resolve_root_view(a)?;
            let at = gpu(&buf, ptr);
            return Ok((buf, at));
        }
        self.forget_released();
        let mut memo = self.args_memo.borrow_mut();
        memo.revalidate(&self.memory, self.memory.generation(), self.contract.borrow().pairs.epoch);
        if let Some(hit) = memo.bufs.get(&a) {
            return Ok(hit.clone());
        }
        drop(memo);
        let (buf, ptr) = self.resolve_root_view(a)?;
        let made = (buf.clone(), gpu(&buf, ptr));
        // Only a pool mapping is kept: a host-memory buffer or a span can change without the pool table.
        if self.memory.mapping_at(a).is_some() {
            let mut memo = self.args_memo.borrow_mut();
            memo.revalidate(
                &self.memory,
                self.memory.generation(),
                self.contract.borrow().pairs.epoch,
            );
            if memo.bufs.len() >= ArgsMemo::<B>::MAX_ENTRIES {
                memo.bufs.clear();
            }
            memo.bufs.insert(a, made.clone());
        }
        Ok(made)
    }

    /// [`Self::root_view`], kept with `BAREMETAL_ARGS_MEMO` (the pair of a pool is stable until a slot is released or reused).
    fn root_view_memo(&self, heap: &NativeHeap<B>, a: u64) -> (u32, u32) {
        if !self.args_memo_on {
            return self.root_view(heap, a);
        }
        let key = (a, heap.count);
        let mem_gen = self.memory.generation();
        let pair_epoch = self.contract.borrow().pairs.epoch;
        {
            let mut memo = self.args_memo.borrow_mut();
            memo.revalidate(&self.memory, mem_gen, pair_epoch);
            if let Some(&hit) = memo.views.get(&key) {
                return hit;
            }
        }
        let found = self.root_view(heap, a);
        // A new pair slot is taken without an epoch change, so the epoch it is kept under is read after.
        let mut memo = self.args_memo.borrow_mut();
        memo.revalidate(&self.memory, self.memory.generation(), self.contract.borrow().pairs.epoch);
        if memo.views.len() >= ArgsMemo::<B>::MAX_ENTRIES {
            memo.views.clear();
        }
        memo.views.insert(key, found);
        found
    }

    /// A heap entry's dword of the view-stride table ([`super::descriptors::stride_word`]).
    fn stride_word(&self, view: Option<&crate::descriptor::View>) -> u32 {
        view.map_or(0, |v| super::descriptors::stride_word(v, &self.resources.borrow()))
    }

    fn image_word(&self, view: &crate::descriptor::View) -> u32 {
        super::descriptors::image_word(view, &self.resources.borrow(), |key| self.dropped_count(key))
    }

    /// [`Self::write_strides`] with the two dwords given.
    pub(super) fn write_stride_words(pages: &Pages<B>, index: usize, stride: u32, image: u32) {
        // Shaders read no view index past `HEAP_VIEWS`; the image words follow there.
        let views = baremetal_shader::emit::HEAP_VIEWS as usize;
        if index < views {
            pages.write_at(index, &[stride]);
            pages.write_at(views + index, &[image]);
        }
    }

    /// The view-stride table of `heap` (the translator's root SRV `t255`, which a shader that
    /// takes a buffer view from the resource heap itself looks up before it reads the entry).
    /// One dword for every index a shader can compute (`HEAP_VIEWS`): the buffer view's element
    /// size at the title's entries, 0 elsewhere (the shader then reads the null buffer view); then
    /// as many for the image view metadata (minimum LOD clamps and 3D UAV ranges).
    /// Made at first use from the heap as the title's memory has it now and kept current by
    /// [`Self::mirror`] (also for a bound table's record the title zeroed with stores,
    /// [`Self::remirror_tables`]). shortcut: an entry the title copied or zeroed as bytes outside
    /// a bound table keeps its old dword until it is mirrored.
    fn view_strides(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        if let Some(made) = &*heap.strides.borrow() {
            return Ok(made.clone());
        }
        self.write_null_buffers(heap)?;
        // A stride, then image metadata, for every index a shader can compute.
        let pages = Rc::new(Pages::new(&self.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8)?);
        // Read in place, a chunk of the heap per lock of the view table (#13).
        self.each_view(heap, |index, view| {
            let stride = self.stride_word(Some(view));
            let image = self.image_word(view);
            if stride != 0 || image != 0 {
                Self::write_stride_words(&pages, index, stride, image);
                heap.set_side_table_nonzero(index);
            }
        });
        *heap.strides.borrow_mut() = Some(pages.clone());
        Ok(pages)
    }

    /// The page table of the pool-offset contract for `heap` and the pool table as it is now:
    /// incrementally patches only dirty 32 KiB L2 blocks into a persistent triple-buffered GPU
    /// buffer ring when `MEMORY_TABLE_FAST=1` (default), avoiding full multi-MB rebuilds on
    /// pool remaps.
    pub(super) fn memory_table(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for title memory views",
                heap.count
            ));
        }
        let table_gen = self.pool_chunks.table_generation(self.memory.generation());
        if let Some((g, t)) = &*heap.table.borrow()
            && *g == table_gen
        {
            return Ok(t.clone());
        }
        #[cfg(target_os = "macos")]
        let _table = Timer::counted(Metric::MemoryTable, Metric::MemoryTables);
        let mut c = self.contract.borrow_mut();
        c.pairs.unhold(|m| self.backend.work_done(m));
        if self.pool_chunks.enabled() {
            return self.memory_table_chunked(heap, &mut c.pairs, table_gen);
        }
        if self.memory_table_fast == super::command_verify::PrepMode::On {
            super::fast_trace::memory_table_built(false);
            let mut pt = heap.page_table.borrow_mut();
            let since_gen = pt.cache.generation();
            let dirty = pt
                .cache
                .patch_from(&self.memory, &mut c.pairs, heap.count as u32, since_gen);
            let generation = dirty.generation;
            if dirty.is_empty()
                && let Some((g, old)) = &mut *heap.table.borrow_mut()
            {
                *g = generation;
                super::fast_trace::memory_table_built(true);
                return Ok(old.clone());
            }
            for slot in &mut pt.ring {
                if dirty.full_rebuild {
                    slot.pending_runs = None;
                } else if let Some(runs) = &mut slot.pending_runs {
                    runs.extend(dirty.dword_runs.iter().cloned());
                    if runs.len() > 64 {
                        slot.pending_runs = None;
                    }
                }
            }
            let need_bytes = pt.cache.words().len() * 4;
            let now = self.submissions.get();
            let align = if need_bytes >= 262_144 { 262_144 } else { 65536 };
            let max_bytes = need_bytes.max(align).saturating_mul(2);
            let current = pt.current;
            let idle_slot = pt.ring.iter().enumerate().position(|(idx, slot)| {
                current != Some(idx)
                    && Rc::strong_count(&slot.pages) == 1
                    && Rc::strong_count(&slot.pages.buf) == 1
                    && slot.pages.byte_len() >= need_bytes
                    && slot.pages.byte_len() <= max_bytes
                    && span_may_go(slot.submitted_at, slot.work_mark, now, |m| {
                        self.backend.work_done(m)
                    })
            });
            let work_mark = self.backend.work_mark();
            // Stamp the outgoing current slot at retirement time so it cannot be reused
            // before the GPU finishes the latest submission that referenced it.
            if let Some(prev) = current {
                pt.ring[prev].submitted_at = now;
                pt.ring[prev].work_mark = work_mark;
            }
            let chosen_idx = if let Some(idx) = idle_slot {
                let HeapPageTable { cache, ring, .. } = &mut *pt;
                let words = cache.words();
                let slot = &mut ring[idx];
                let mut runs = slot.pending_runs.take();
                if let Some(ref mut r) = runs {
                    HeapPageTable::<B>::coalesce_runs(r);
                    for run in r.iter() {
                        slot.pages.write_slice_at(run.start, &words[run.clone()]);
                    }
                    r.clear();
                    slot.pending_runs = runs;
                } else {
                    slot.pages.write(words);
                    slot.pending_runs = Some(Vec::new());
                }
                slot.submitted_at = now;
                slot.work_mark = work_mark;
                super::fast_trace::memory_table_built(true);
                idx
            } else {
                // Allocate with modest headroom (256 KiB once large) so streaming bursts adding
                // L2 blocks do not force immediate reallocation on subsequent frames.
                let alloc_bytes = need_bytes.next_multiple_of(align);
                let pages = Rc::new(Pages::new(&self.backend, alloc_bytes)?);
                pages.write(pt.cache.words());
                let new_slot = TableSlot {
                    pages,
                    submitted_at: now,
                    work_mark,
                    pending_runs: Some(Vec::new()),
                };
                // Replace an idle undersized/oversized slot if the ring already has >= 6 slots.
                let replace_idx = (pt.ring.len() >= 6)
                    .then(|| {
                        pt.ring.iter().enumerate().position(|(idx, slot)| {
                            current != Some(idx)
                                && Rc::strong_count(&slot.pages) == 1
                                && Rc::strong_count(&slot.pages.buf) == 1
                                && span_may_go(slot.submitted_at, slot.work_mark, now, |m| {
                                    self.backend.work_done(m)
                                })
                        })
                    })
                    .flatten();
                if let Some(idx) = replace_idx {
                    pt.ring[idx] = new_slot;
                    idx
                } else {
                    // Bound ring capacity so bursts of in-flight remaps cannot accumulate
                    // retired wrappers indefinitely; the backend's buffer Rc still owns any
                    // in-flight allocation.
                    if pt.ring.len() >= 10
                        && let Some(evict) = (0..pt.ring.len()).find(|&i| current != Some(i))
                    {
                        pt.ring.remove(evict);
                    }
                    pt.ring.push(new_slot);
                    pt.ring.len() - 1
                }
            };
            pt.current = Some(chosen_idx);
            let table = pt.ring[chosen_idx].pages.clone();
            *heap.table.borrow_mut() = Some((generation, table.clone()));
            return Ok(table);
        }
        let (generation, maps) = self.mapping_list();
        let words = match self.memory_table_fast {
            super::command_verify::PrepMode::Off | super::command_verify::PrepMode::On => {
                addr::build(&maps, &mut c.pairs, heap.count as u32)
            }
            super::command_verify::PrepMode::Verify => {
                let legacy = addr::build(&maps, &mut c.pairs, heap.count as u32);
                let mut scratch = self.memory_table_scratch.borrow_mut();
                addr::build_fast_into(&maps, &mut c.pairs, heap.count as u32, &mut scratch);
                super::fast_trace::memory_table_verified(&legacy, &scratch);
                legacy
            }
        };
        // A new generation often leaves the words as they were (a range unmapped and mapped again,
        // a mapping the heap's views do not reach): the current table is kept, as a new buffer for
        // each would stay allocated until the work that read the old one finished (#8).
        if let Some((g, current)) = &mut *heap.table.borrow_mut()
            && current.holds(&words)
        {
            *g = generation;
            return Ok(current.clone());
        }
        let table = Rc::new(Pages::new(&self.backend, words.len() * 4)?);
        table.write(&words);
        // The table it replaces stays with the submissions that read it ([`Pages`]).
        *heap.table.borrow_mut() = Some((generation, table.clone()));
        Ok(table)
    }

    /// The memory of the null view (a page, shown with size 0), made at first use. Borrows the
    /// contract only for the call.
    pub(super) fn null_view(&self) -> Result<Rc<Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if c.null.is_none() {
            c.null = Some(Rc::new(Pages::new(&self.backend, 1)?));
        }
        Ok(c.null.clone().expect("made above"))
    }

    /// The buffer of a shader whose 64-bit image atomics take lock words (`emit`, "Atomic
    /// locks"): `VIEW_WRITES_BYTES`, zeroed, made at first use and shared by every such shader.
    /// The translation frees each lock before its shader ends, so the words are all 0 again
    /// between uses; two shaders running at once only wait for each other on a shared word.
    pub(super) fn lock_words(&self) -> Result<Rc<Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if c.locks.is_none() {
            let bytes = baremetal_shader::emit::VIEW_WRITES_BYTES as usize;
            c.locks = Some(Rc::new(Pages::new(&self.backend, bytes)?));
        }
        Ok(c.locks.clone().expect("made above"))
    }

    /// What a shader with lock words is given last ([`Binding::atomic_locks`]): their address.
    fn lock_word_args(
        &self,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), String> {
        if let Some(c) = cache.as_ref()
            && let Some((buf, gpu)) = &c.locks
        {
            bufs.push(buf.clone());
            p.untracked_resources = true;
            p.root = std::mem::take(&mut p.root).address(*gpu);
            return Ok(());
        }
        let locks = self.lock_words()?;
        let gpu = self.backend.gpu_address(&locks.buf, locks.ptr());
        bufs.push(locks.buf.clone());
        if let Some(c) = cache {
            c.locks = Some((locks.buf.clone(), gpu));
        }
        p.untracked_resources = true;
        p.root = std::mem::take(&mut p.root).address(gpu);
        Ok(())
    }

    /// Writes the view pairs the table names into `heap`'s reserved entries (those it lacks).
    pub(super) fn write_pairs(&self, heap: &NativeHeap<B>) -> Result<(), String> {
        let null = self.null_view()?;
        let c = self.contract.borrow();
        let (epoch, have) = heap.pairs.get();
        let have = if epoch == c.pairs.epoch { have } else { 0 };
        let want = c.pairs.keys.len() + 1;
        for n in have..want {
            let index = addr::pair_index(heap.count as u32, n as u32) as usize;
            // Pair 0, and a pair whose pool was released: the null view.
            let (buffer, ptr, size) = match n.checked_sub(1).and_then(|k| c.pairs.keys[k]) {
                None => (null.buf.clone(), null.ptr().cast_const(), 0),
                Some(key) => self.pair_buffer(&key)?,
            };
            // Both of the pair name the same bytes (the converter's descriptors are the same).
            for i in [index, index + 1] {
                self.backend.write_buffer(&heap.heap, i, &buffer, ptr, size);
            }
        }
        heap.pairs.set((c.pairs.epoch, want));
        Ok(())
    }

    /// The pair view and the offset in it of root view address `a` (see [`addr::root_view`]).
    fn root_view(&self, heap: &NativeHeap<B>, a: u64) -> (u32, u32) {
        #[cfg(test)]
        ROOT_VIEWS.with(|n| n.set(n.get() + 1));
        let mapping = self.memory.mapping_at(a);
        self.mapped_root_view_for(heap, mapping.as_ref(), a)
    }

    /// The pool table in title-address order, and its generation: made again only
    /// when the pool table changed.
    pub(crate) fn mapping_list(&self) -> (u64, Rc<[Mapping]>) {
        if let Some((g, maps)) = &*self.maps.borrow()
            && *g == self.memory.generation()
        {
            return (*g, maps.clone());
        }
        let (generation, mappings) = self.memory.mappings();
        let maps: Rc<[Mapping]> = mappings
            .iter()
            .map(|(at, len, pool, offset)| Mapping {
                at: *at as u64,
                len: *len as u64,
                pool: pool.id,
                base: pool.base,
                pool_len: pool.len as u64,
                offset: *offset as u64,
            })
            .collect();
        *self.maps.borrow_mut() = Some((generation, maps.clone()));
        (generation, maps)
    }

    /// What a shader that finds title memory through the page table is given besides its user data:
    /// the table (the last root parameter) and, in the heap it reads, the view pairs.
    fn memory_args(
        &self,
        heap: Option<&Rc<NativeHeap<B>>>,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), String> {
        let table_gen = self.pool_chunks.table_generation(self.memory.generation());
        let (pair_epoch, want) = {
            let c = self.contract.borrow();
            (c.pairs.epoch, c.pairs.keys.len() + 1)
        };
        let bind_heap = |p: &mut Prep<B>, h: &Rc<NativeHeap<B>>| {
            if !p.heap.as_ref().is_some_and(|ph| Rc::ptr_eq(ph, h)) {
                p.heap = Some(h.clone());
            }
        };
        if let Some(h) = heap {
            let heap_ptr = Rc::as_ptr(h);
            if let Some(c) = cache.as_mut()
                && let Some((ptr, cached_gen, epoch, buf, gpu)) = &c.mem
                && *ptr == heap_ptr
                && *cached_gen == table_gen
                && *epoch == pair_epoch
            {
                let (he, have) = h.pairs.get();
                if he != pair_epoch || have < want {
                    self.write_pairs(h)?;
                }
                bufs.push(buf.clone());
                p.root = std::mem::take(&mut p.root).address(*gpu);
                bind_heap(p, h);
                c.pairs_done = Some((heap_ptr, pair_epoch, want));
                return Ok(());
            }
            let table = self.memory_table(h)?;
            self.write_pairs(h)?;
            let gpu = self.backend.gpu_address(&table.buf, table.ptr());
            bufs.push(table.buf.clone());
            p.root = std::mem::take(&mut p.root).address(gpu);
            bind_heap(p, h);
            if let Some(c) = cache {
                c.mem = Some((heap_ptr, table_gen, pair_epoch, table.buf.clone(), gpu));
                c.pairs_done = Some((heap_ptr, pair_epoch, want));
            }
            return Ok(());
        }
        let heap = self.host_heap()?;
        let heap_ptr = Rc::as_ptr(&heap);
        if let Some(c) = cache.as_mut()
            && let Some((ptr, cached_gen, epoch, buf, gpu)) = &c.mem
            && *ptr == heap_ptr
            && *cached_gen == table_gen
            && *epoch == pair_epoch
        {
            let (he, have) = heap.pairs.get();
            if he != pair_epoch || have < want {
                self.write_pairs(&heap)?;
            }
            bufs.push(buf.clone());
            p.root = std::mem::take(&mut p.root).address(*gpu);
            p.heap = Some(heap);
            c.pairs_done = Some((heap_ptr, pair_epoch, want));
            return Ok(());
        }
        let table = self.memory_table(&heap)?;
        self.write_pairs(&heap)?;
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        if let Some(c) = cache {
            c.mem = Some((heap_ptr, table_gen, pair_epoch, table.buf.clone(), gpu));
            c.pairs_done = Some((heap_ptr, pair_epoch, want));
        }
        p.heap = Some(heap);
        Ok(())
    }

    /// `write_pairs` skipped when this submission already wrote `(heap, epoch, want)`.
    fn write_pairs_cached(
        &self,
        heap: &NativeHeap<B>,
        cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), String> {
        let heap_ptr = heap as *const _;
        let (pair_epoch, want) = {
            let c = self.contract.borrow();
            (c.pairs.epoch, c.pairs.keys.len() + 1)
        };
        if let Some(c) = cache.as_ref()
            && let Some((ptr, epoch, done_want)) = c.pairs_done
            && ptr == heap_ptr
            && epoch == pair_epoch
            && done_want >= want
        {
            let (he, have) = heap.pairs.get();
            if he == pair_epoch && have >= want {
                return Ok(());
            }
        }
        self.write_pairs(heap)?;
        if let Some(c) = cache {
            c.pairs_done = Some((heap_ptr, pair_epoch, want));
        }
        Ok(())
    }

    /// What a shader that reads views' title addresses or texture sizes from descriptors is given
    /// after the page table: the view addresses of the heap it reads.
    fn view_address_args(
        &self,
        heap: Option<&Rc<NativeHeap<B>>>,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), String> {
        // Cache hit against prep's heap: no Rc clone.
        let prep_hit = p.heap.as_ref().and_then(|h| {
            let heap_ptr = Rc::as_ptr(h);
            cache.as_mut().and_then(|c| {
                c.view_addr.as_ref().and_then(|(ptr, buf, gpu)| {
                    (*ptr == heap_ptr).then(|| (buf.clone(), *gpu))
                })
            })
        });
        if let Some((buf, gpu)) = prep_hit {
            bufs.push(buf);
            p.root = std::mem::take(&mut p.root).address(gpu);
            return Ok(());
        }
        // Cache hit against the caller's heap (prep heap empty).
        if p.heap.is_none()
            && let Some(h) = heap
        {
            let heap_ptr = Rc::as_ptr(h);
            let hit = cache.as_mut().and_then(|c| {
                c.view_addr.as_ref().and_then(|(ptr, buf, gpu)| {
                    (*ptr == heap_ptr).then(|| (buf.clone(), *gpu))
                })
            });
            if let Some((buf, gpu)) = hit {
                bufs.push(buf);
                p.root = std::mem::take(&mut p.root).address(gpu);
                p.heap = Some(h.clone());
                return Ok(());
            }
        }
        let heap = match (&p.heap, heap) {
            (Some(h), _) => h.clone(),
            (None, Some(h)) => h.clone(),
            (None, None) => self.host_heap()?,
        };
        let heap_ptr = Rc::as_ptr(&heap);
        let table = self.view_addresses(&heap)?;
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        if let Some(c) = cache {
            c.view_addr = Some((heap_ptr, table.buf.clone(), gpu));
        }
        p.heap = Some(heap);
        Ok(())
    }

    /// The eight dwords of a heap entry in the view addresses (32 bytes, as a heap record): a
    /// view's title address in dword 0, then a texture view's size and array fields
    /// ([`crate::descriptor::texture_words`], with its texture bit in dword 1 bit 0) or a buffer
    /// view's address high (dword 1 bits 0-15), stride (bits 16-29), record count (dword 2) and a
    /// nominal format and type word (dword 3) ([`super::descriptors::buffer_words`]); zeros for a
    /// null view (address 0) and anything else.
    fn address_words(&self, view: Option<&crate::descriptor::View>) -> [u32; 8] {
        use crate::descriptor::View;
        let Some(view) = view else { return [0; 8] };
        let resources = self.resources.borrow();
        // Native keys can be opaque (including placed hashes), and records can outlive
        // registrations. texture_words dereferences object views: only pass real Resources.
        let texture = match view {
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                !matches!(resources.get(r), Some(Res::Buffer(..)))
                    && crate::resource::is_resource(*r as crate::object::This)
            }
            _ => true, // Placed views carry their own description, not an object pointer.
        };
        if texture && let Some(words) = crate::descriptor::texture_words(view) {
            return words;
        }
        // A buffer's dword 3 keeps its type field (bits 28-31) below 8, an image's 8 and up: the
        // translator tells the two apart there. A null view reads all 0 (#545).
        match super::descriptors::buffer_words(view, |r| super::descriptors::registered_buffer(&resources, r)) {
            Some(w) if w[0] != 0 || w[1] & 0xFFFF != 0 => [w[0], w[1], w[2], w[3], 0, 0, 0, 0],
            _ => [0; 8],
        }
    }

    /// The view addresses of `heap` (the translator's root SRV `t1` of the memory space,
    /// `baremetal_shader::emit`, "View addresses"): per title entry, the eight dwords of the console
    /// descriptor as far as the host knows them ([`Self::address_words`]), so a shader that walks
    /// a BVH from its SRV's address, or sizes a texture from its descriptor, reads them. 32 bytes
    /// an entry. Made at first use from the heap as the title's memory has it now and kept
    /// current by [`Self::mirror`]. shortcut: an entry the title copied as bytes outside a bound
    /// table keeps its old words until it is mirrored.
    fn view_addresses(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        if let Some(made) = &*heap.addresses.borrow() {
            return Ok(made.clone());
        }
        let pages = Rc::new(Pages::new(&self.backend, heap.count.max(1) * 32)?);
        // Read in place, a chunk of the heap per lock of the view table (#13).
        self.each_view(heap, |index, view| {
            let words = self.address_words(Some(view));
            if words != [0; 8] {
                pages.write_at(8 * index, &words);
                heap.set_side_table_nonzero(index);
            }
        });
        *heap.addresses.borrow_mut() = Some(pages.clone());
        Ok(pages)
    }

    /// A resource heap of the host's own, for work that needs the view pairs and has no heap.
    fn host_heap(&self) -> Result<Rc<NativeHeap<B>>, String> {
        if let Some(h) = &self.contract.borrow().heap {
            return Ok(h.clone());
        }
        let heap = Rc::new(NativeHeap {
            heap: self.backend.create_heap(HeapKind::Resource, Self::resource_entries(0))?,
            kind: HeapKind::Resource,
            start: 0,
            count: 0,
            meta: Arc::new(super::list::HeapMeta::new(HeapKind::Resource, 0, 0)),
            pairs: Default::default(),
            guest: Default::default(),
            table: Default::default(),
            page_table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            sampler_words: Default::default(),
            mirrored: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            pending_mirror: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            title_views: RefCell::new(super::list::TitleViews::new(0, self.dense_entries)),
            images: RefCell::new(super::list::Shown::new(0, self.dense_entries)),
            own_buffers: RefCell::new(super::list::OwnShown::new(0, self.dense_entries)),
            spanned: RefCell::new(super::list::SpannedEntries::new(0, false)),
            unmapped: Default::default(),
            twin_uavs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            twin_srvs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            depth_srvs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            twin_index: Default::default(),
            slot_has_views: RefCell::default(),
            cleared_zero: RefCell::default(),
            side_table_nonzero: RefCell::default(),
            page_watch: Default::default(),
            used: Default::default(),
            typed_pending: Default::default(),
            records: Cell::new(super::list::Records::Title(None)),
            unread: Default::default(),
        });
        self.contract.borrow_mut().heap = Some(heap.clone());
        Ok(heap)
    }

    fn root_args(
        &self,
        root: &[Option<Root<B>>],
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
    ) -> Result<(), PrepError> {
        // One take for the whole root: preserves Vec capacity across slots (unlike per-slot take).
        let mut args = std::mem::take(&mut p.root);
        for (i, r) in root.iter().enumerate() {
            args = match r
                .as_ref()
                .ok_or_else(|| PrepError::never_set(i))?
            {
                Root::Constants(w) => args.constants(w),
                Root::View(a) => {
                    let (buf, ptr) = self.resolve_root_view(*a)?;
                    let gpu = self.backend.gpu_address(&buf, ptr);
                    bufs.push(buf);
                    p.untracked_resources = true;
                    p.untracked_writes = true;
                    args.address(gpu)
                }
                Root::Table(h, at) => args.address(self.backend.heap_address(&h.heap, *at)),
            };
        }
        p.root = args;
        Ok(())
    }

    /// `BAREMETAL_TRACE_TARGETS=1`: the root parameters of the first draws that have vertex buffers,
    /// and the title memory they name (descriptor words, then the first 64 bytes at the address a
    /// constant buffer descriptor holds).
    fn trace_draw(&self, root: &[Option<Root<B>>], binding: Option<&Binding>, dispatch: bool) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
        if !env_set!("BAREMETAL_TRACE_TARGETS") || N[usize::from(dispatch)].fetch_add(1, Ordering::Relaxed) >= 6 {
            return;
        }
        self.trace_args(root, binding);
    }

    /// `BAREMETAL_TRACE_ROOT_SPAN[=<bytes>]`: each root SRV or UAV a translated shader binds whose
    /// title range stays linear in its pool for less than `<bytes>` (default 1 MiB) from its address:
    /// what the shader reaches past that is not what the title has there when it reads the root
    /// view through a pair view (`through = "pair"`), linear in the pool. Once per pipeline, root
    /// parameter and mapping; at most 2000 lines of each kind.
    /// Programs reading title memory (`through = "table"`) look each access up in the page table.
    fn trace_root_span(&self, root: &[Option<Root<B>>], binding: Option<&Binding>, groups: &[usize; 3]) {
        use baremetal_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW};
        static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let Some(limit) = *LIMIT.get_or_init(|| {
            let v = std::env::var("BAREMETAL_TRACE_ROOT_SPAN").ok()?;
            Some(v.parse().ok().filter(|&n| n > 1).unwrap_or(1 << 20))
        }) else {
            return;
        };
        type Seen = [std::collections::HashSet<(Rc<str>, u8, u64)>; 2];
        thread_local! {
            static SORTED: RefCell<(u64, Vec<usize>)> = RefCell::default();
            static SEEN: RefCell<Seen> = RefCell::default();
        }
        let (generation, maps) = self.mapping_list();
        for b in binding.into_iter().chain(binding.and_then(|b| b.ps.as_deref())) {
            for u in &b.user_data {
                let (through, k) = match u.dword {
                    ROOT_SRV_VIEW | ROOT_UAV_VIEW => ("pair", 0),
                    0 if b.memory && u.root == baremetal_shader::RootType::Descriptor => ("table", 1),
                    _ => continue,
                };
                let Some(Some(Root::View(a))) = root.get(usize::from(u.slot)) else { continue };
                let run = SORTED.with_borrow_mut(|(g, sorted)| {
                    if *g != generation || sorted.len() != maps.len() {
                        *sorted = (0..maps.len()).collect();
                        sorted.sort_by_key(|&i| maps[i].at);
                        *g = generation;
                    }
                    addr::linear_run(&maps, sorted, *a, limit)
                });
                let Some((run, m, next)) = run.filter(|r| r.0 < limit) else { continue };
                if !SEEN.with_borrow_mut(|s| s[k].len() < 2000 && s[k].insert((b.name.clone(), u.slot, m.at))) {
                    continue;
                }
                // Whose bytes the pool offsets past the run are: what a pair view reaches there.
                let pool_end = m.offset + (a + run - m.at);
                let linear = maps.iter().find(|n| n.pool == m.pool && pool_end >= n.offset && pool_end - n.offset < n.len);
                tracing::info!(
                    pipeline = &*b.name,
                    slot = u.slot,
                    uav = u.dword == ROOT_UAV_VIEW,
                    through,
                    ?groups,
                    address = format!("{a:#x}"),
                    run = format!("{run:#x}"),
                    mapping = format!("{:#x}+{:#x} pool {} at {:#x}", m.at, m.len, m.pool, m.offset),
                    title_next = ?next.map(|n| format!("pool {} at {:#x}", n.pool, n.offset)),
                    pool_next_is = ?linear.map(|n| format!("{:#x}", n.at + (pool_end - n.offset))),
                    "a root view's range leaves its pool's linear run"
                );
            }
        }
    }

    /// The root parameters and binding [`Self::trace_draw`] logs, for any one draw.
    pub(super) fn trace_args(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        let read = |at: u64, n: usize| {
            let mut b = vec![0u8; n];
            let ok = super::safe_read(at as *const u8, &mut b);
            let words: Vec<String> = b.chunks(4).map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap()))).collect();
            format!("{}{}", if ok { "" } else { "UNREADABLE " }, words.join(" "))
        };
        for (i, r) in root.iter().enumerate() {
            match r {
                Some(Root::Constants(w)) => tracing::info!(slot = i, ?w, "draw root constants"),
                Some(Root::View(a)) => tracing::info!(slot = i, addr = format!("{a:#x}"), mem = read(*a, 64), "draw root view"),
                Some(Root::Table(h, at)) => {
                    let base = h.start + *at as u64 * Self::step(h.kind);
                    let d = read(base, 32 * 4);
                    tracing::info!(slot = i, heap_start = format!("{:#x}", h.start), index = at, kind = ?h.kind, descriptors = d, "draw root table");
                    // Copied out under one lock of the view table (#13).
                    for (k, view) in (0u64..).zip(self.entries_copied(h, *at, 4)) {
                        match view {
                            Some(crate::descriptor::View::Constant(a, n)) => tracing::info!(entry = k, addr = format!("{a:#x}"), size = n, mem = read(a, 64), "table constant buffer"),
                            Some(crate::descriptor::View::Shader(r, d)) => {
                                #[cfg(target_os = "macos")]
                                let info = crate::resource::texture_info(r as crate::object::This);
                                #[cfg(not(target_os = "macos"))]
                                let info: Option<super::textures::TextureInfo> = None;
                                let (nz, total) = info.as_ref().map_or((0, 0), |i| {
                                    let m = super::textures::read_memory(i.memory, i.size.min(1 << 22));
                                    (m.iter().filter(|&&b| b != 0).count(), m.len())
                                });
                                tracing::info!(entry = k, resource = format!("{r:#x}"), desc = ?d, texture = ?info.as_ref().map(|i| (i.format, i.width, i.height, i.memory as usize, i.size)), nonzero_bytes = nz, of = total, "table texture");
                            }
                            Some(crate::descriptor::View::Unordered(r, counter, d)) => {
                                let info = texture_info_of(r);
                                let buffer = self.resources.borrow().get(&r).map(|b| match b {
                                    Res::Buffer(a, n) => (*a, *n),
                                    _ => (0, 0),
                                });
                                tracing::info!(entry = k, resource = format!("{r:#x}"), counter, desc = ?d, texture = ?info.as_ref().map(|i| (i.format, i.width, i.height, i.memory as usize, i.size)), buffer = ?buffer, "table unordered view");
                            }
                            Some(crate::descriptor::View::Placed(_, res, d)) => {
                                let at = u64::from(d[10]) | u64::from(d[11]) << 32;
                                let mem = if res[0] == 1 { read(at, 128) } else { String::new() };
                                tracing::info!(entry = k, ?res, ?d, mem, "table placed view")
                            }
                            Some(v) => tracing::info!(entry = k, ?v, "table view"),
                            None => {}
                        }
                    }
                }
                None => {}
            }
        }
        if let Some(b) = binding {
            tracing::info!(dwords = b.dwords, user_data = ?b.user_data, views = ?b.views, ps = ?b.ps.as_ref().map(|p| p.user_data.clone()), "draw binding");
        }
    }

    /// The textures the first 32 entries from each of `root`'s tables name as unordered-access
    /// views (for traces of work whose program is not known: a table may be shorter).
    #[cfg(target_os = "macos")]
    pub(super) fn table_uav_textures(&self, root: &[Option<Root<B>>]) -> Vec<usize> {
        let tables = root.iter().flatten().filter_map(|r| match r {
            Root::Table(h, at) if h.kind == HeapKind::Resource => Some((h, *at)),
            _ => None,
        });
        let mut out: Vec<usize> = tables
            // Each table copied out under one lock of the view table (#13).
            .flat_map(|(h, at)| self.entries_copied(h, at, 32))
            .filter_map(|view| match view {
                Some(crate::descriptor::View::Unordered(r, _, _)) if texture_info_of(r).is_some() => Some(r),
                _ => None,
            })
            .collect();
        out.dedup();
        out
    }

    /// What `root` names, for `BAREMETAL_TRACE_FLOW`: its root views (`r<slot> <address>`) and, for
    /// each resource table, the entries the shader takes (`entries`: `(slot, count)` from its
    /// translation; 8 where that is not known): `<kind><slot>.<entry>` with kind `u` (unordered
    /// access), `s` (shader resource) or `c` (constants), then a buffer's title address and size
    /// or a texture's object, format and size.
    #[cfg(target_os = "macos")]
    pub(super) fn root_views(&self, root: &[Option<Root<B>>], entries: Option<&[(u8, usize)]>) -> Vec<String> {
        let resources = self.resources.borrow();
        let mut out = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            match r {
                Some(Root::View(a)) => out.push(format!("r{slot} {a:#x}")),
                Some(Root::Constants(c)) => out.push(format!("k{slot} {:08x?}", &c[..c.len().min(16)])),
                Some(Root::Table(h, at)) if h.kind == HeapKind::Resource => {
                    let count = match entries {
                        Some(e) => e.iter().filter(|e| usize::from(e.0) == slot).map(|e| e.1).max().unwrap_or(0),
                        None => 8,
                    };
                    // Not past the heap's end; copied out under one lock of the view table (#13).
                    let (step, count) = (Self::step(HeapKind::Resource), count.min(h.count.saturating_sub(*at)));
                    for (k, view) in (0..count).zip(self.entries_copied(h, *at, count)) {
                        let Some(view) = view else { continue };
                        let kind = match &view {
                            crate::descriptor::View::Constant(..) => 'c',
                            crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..) => 'u',
                            _ => 's',
                        };
                        match decode(&view, &resources) {
                            Some(Decoded::Buffer { addr, size, .. }) => out.push(format!("{kind}{slot}.{k} {addr:#x}+{size:#x}")),
                            Some(Decoded::Image { resource, mips, .. }) => {
                                let mip = mips.map_or(0, |m| m.0);
                                match &view {
                                    // A texture the title placed itself: its key is no object.
                                    crate::descriptor::View::Placed(_, res, d) => {
                                        let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                                        let key = super::textures::placed_key(base, res);
                                        out.push(format!("{kind}{slot}.{k} placed tex {key:#x} at {base:#x} fmt {} {}x{} mip {mip}", d[0], res[4], res[6]));
                                    }
                                    _ => {
                                        let i = crate::resource::is_resource(resource as crate::object::This)
                                            .then(|| texture_info_of(resource))
                                            .flatten();
                                        let (f, w, h2, a) = i.map_or((0, 0, 0, 0), |i| (i.format, i.width, i.height, i.memory as usize));
                                        out.push(format!("{kind}{slot}.{k} tex {resource:#x} at {a:#x} fmt {f} {w}x{h2} mip {mip}"));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Pass trace: the textures `root`'s tables name: shader-resource ones, unordered-access ones, and
    /// how many of the entries hold no view at all. `limits`: entries per table slot (else 24).
    /// `binding`: the shader's, for which entries a submission mirrors ([`Self::table_span`]).
    #[cfg(target_os = "macos")]
    /// The views of each resource table at `root`: as many entries as `limits` gives its slot (24 when
    /// `limits` is empty). Past entry `reads_past`, only views the shader can write are listed.
    pub(super) fn pass_views(&self, root: &[Option<Root<B>>], limits: &[(u8, usize)], binding: Option<&Binding>, reads_past: usize) -> (Vec<String>, Vec<String>, usize, Vec<usize>) {
        use crate::descriptor::View;
        let (mut reads, mut writes, mut none, mut keys) = (Vec::new(), Vec::new(), 0usize, Vec::new());
        let d = |r: usize, i: Option<super::textures::TextureInfo>| match i {
            Some(i) => format!("{r:#x}:f{}:{}x{}@{:#x}", i.format, i.width, i.height, i.memory as usize),
            None => format!("{r:#x}:buf"),
        };
        // A shader-resource view's minimum LOD clamp (in the resource's mips), and its component
        // mapping when not the default.
        let clamp = |v: &[u32; 10]| {
            let map = if v[2] == 0x1688 { String::new() } else { format!(":map{:#x}", v[2]) };
            match super::descriptors::min_lod(v, 0) {
                0.0 => map,
                c => format!(":clamp{c}{map}"),
            }
        };
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let n = listed_entries(limits, slot);
            // Not past the heap's end; entries the shader names beyond it are counted.
            let past = n.saturating_sub(h.count.saturating_sub(*at));
            if past > 0 {
                reads.push(format!("{slot}.past-heap={past}@{at}/{}", h.count));
            }
            let (step, count) = (Self::step(HeapKind::Resource), n.min(h.count.saturating_sub(*at)) as u64);
            // Copied out under one lock of the view table (#13).
            for (k, view) in (0..count).zip(self.entries_copied(h, *at, count as usize)) {
                let handle = h.start + (*at as u64 + k) * step;
                let (r0, w0, k0) = (reads.len(), writes.len(), keys.len());
                match view {
                    Some(View::Shader(r, desc)) => match texture_info_of(r) {
                        Some(i) => { keys.push(r); reads.push(format!("{slot}.{k}={}{}", d(r, Some(i)), desc.as_ref().map(clamp).unwrap_or_default())); }
                        // Named too, so a table entry the host cannot draw from shows in the trace.
                        None => {
                            let buffer = matches!(self.resources.borrow().get(&r), Some(Res::Buffer(..)));
                            reads.push(format!("{slot}.{k}={}", untextured_srv(r, buffer, desc)));
                        }
                    },
                    Some(View::Unordered(r, _, _)) => {
                        if texture_info_of(r).is_some() { keys.push(r); }
                        writes.push(format!("{slot}.{k}={}", d(r, texture_info_of(r))));
                    }
                    Some(View::Placed(u, res, v)) if res[0] > 1 => {
                        let address = u64::from(v[10]) | u64::from(v[11]) << 32;
                        let info = placed_info_of(address, &res);
                        // Named for `PASSTEX` (per-mip contents of formats it does not decode).
                        if info.is_some() && !u {
                            keys.push(super::textures::placed_key(address, &res));
                        }
                        let s = format!("{slot}.{k}=placed:{}{}", d(address as usize, info), if u { String::new() } else { clamp(v[..10].try_into().unwrap()) });
                        if u { writes.push(s) } else { reads.push(s) }
                    }
                    // A constant buffer view: its address, size and first dwords now (up to 512 bytes).
                    Some(View::Constant(a, size)) => {
                        let mut w = vec![0u8; (size as usize).clamp(4, 512) & !3];
                        let ok = a != 0 && super::safe_read(a as *const u8, &mut w);
                        let words: Vec<String> = w.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
                        reads.push(format!("{slot}.{k}=cbv:{a:#x}+{size}:{}", if ok { words.join(",") } else { "unreadable".into() }));
                    }
                    Some(v @ View::Placed(u, res, _)) => {
                        // Dimension 1 is a buffer, which the host reads as memory: its range and first dwords (up to 512 bytes).
                        let s = match res[0] {
                            1 => match super::descriptors::decode(&v, &self.resources.borrow()) {
                                Some(super::descriptors::Decoded::Buffer { addr, size }) => {
                                    let mut w = vec![0u8; (size as usize).clamp(4, 512) & !3];
                                    let ok = addr != 0 && super::safe_read(addr as *const u8, &mut w);
                                    let words: Vec<String> = w.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
                                    format!("{slot}.{k}=placed:buf:{addr:#x}+{size}:desc{:?}:{}", if let View::Placed(_, _, d) = &v { &d[..10] } else { &[][..] }, if ok { words.join(",") } else { "unreadable".into() })
                                }
                                _ => format!("{slot}.{k}=placed:buf"),
                            },
                            n => format!("{slot}.{k}=placed-dim{n}"),
                        };
                        if u { writes.push(s) } else { reads.push(s) }
                    }
                    Some(_) => {}
                    None => none += 1,
                }
                if !listed_read(k, reads_past) && reads.len() > r0 {
                    reads.truncate(r0);
                    keys.truncate(k0);
                    continue;
                }
                // Whether the host's mirror of the entry (what the GPU reads) was made from the
                // record title memory holds now (#43: the title copies records with plain stores).
                // A null view reads zeros whatever the mirror holds, so it gets no note; nor does an
                // entry past those a submission mirrors (the shader does not reach it).
                if !mirror_noted(k, slot, binding, Self::TABLE_CHECK) {
                    continue;
                }
                let entry = match reads.get_mut(r0..).and_then(|e| e.first_mut()) {
                    Some(e) => Some(e),
                    None => writes.get_mut(w0..).and_then(|e| e.first_mut()),
                };
                if let Some(e) = entry.filter(|e| !e.contains("=null"))
                    && let Some(m) = mirror_note(self.mirrored_record(handle), Some(record_read(handle)).filter(|r| r.1).map(|r| r.0))
                {
                    e.push_str(m)
                }
            }
        }
        (reads, writes, none, keys)
    }

    /// Pass trace: the table entries of a noted draw or dispatch as they are when it is submitted,
    /// against its `PASS` line (made when it was recorded). A `PASSSUB` line lists the entries that
    /// read differently now: the title rewrote them between recording and submitting.
    #[cfg(target_os = "macos")]
    fn pass_at_submit(&self, exec: u64, notes: &[(usize, String)], li: usize, ci: usize, c: &Cmd<B>) {
        // Only work that ran: a dropped draw's note reads its tables to other limits.
        let Some((_, note)) = notes.iter().find(|(at, n)| *at == ci && n.contains("out=\"ran")) else { return };
        let (root, limits, binding) = match c {
            Cmd::Draw { root, binding, .. } => {
                let mut limits: Vec<(u8, usize)> = Vec::new();
                // As the `PASS` note read them (`glue::pass_note`).
                if let Some(b) = binding {
                    limits.extend(b.table_entries.iter().copied());
                    if let Some(ps) = &b.ps {
                        limits.extend(ps.table_entries.iter().copied());
                    }
                    if limits.is_empty() {
                        limits.push((255, 0));
                    }
                }
                (root, limits, binding.as_deref())
            }
            Cmd::Dispatch { root, pso, .. } => (root, Vec::new(), pso.binding.as_ref()),
            _ => return,
        };
        let (reads, writes, _, _) = self.pass_views(root, &limits, binding, usize::MAX);
        let changed = changed_entries(note, reads.iter().chain(&writes));
        if !changed.is_empty() {
            eprintln!("PASSSUB exec={exec} li={li} ci={ci} changed={changed:?}");
        }
    }

    /// `BAREMETAL_TRACE_IC` ([`super::ic_trace`]): what entry `entry` of the resource table at root
    /// parameter `slot` names: a buffer view's title range, element size and typed format, or a
    /// texture view's resource.
    #[cfg(target_os = "macos")]
    pub(super) fn entry_view(&self, root: &[Option<Root<B>>], slot: usize, entry: u64) -> Option<EntryView> {
        let Some(Some(Root::Table(h, at))) = root.get(slot) else { return None };
        if h.kind != HeapKind::Resource || *at as u64 + entry >= h.count as u64 {
            return None;
        }
        let view = self.entry_view_of(h, *at + usize::try_from(entry).ok()?)?;
        let resources = self.resources.borrow();
        match decode(&view, &resources)? {
            Decoded::Buffer { addr, size } => {
                let format = typed_buffer(&view, &resources).map(|(f, ..)| f);
                let element = match format {
                    Some(f) => f.block().1 as u32,
                    None => super::descriptors::stride_word(&view, &resources) & baremetal_shader::emit::VIEW_STRIDE_BITS,
                };
                Some(EntryView::Buffer { addr, size, element: element.max(1), format })
            }
            Decoded::Image { resource, .. } => Some(EntryView::Image(resource)),
            Decoded::Sampler { .. } => None,
        }
    }

    /// For `BAREMETAL_TRACE_RECORD_WRITERS`: what the first 64 entries from each of `root`'s tables
    /// name: the title memory (start, size) of buffers viewed for unordered access, the textures
    /// viewed as shader resources, and the textures viewed for unordered access. A table may be
    /// shorter, so a neighbour's views can be counted in; views of memory without a resource
    /// object are left out.
    #[cfg(target_os = "macos")]
    #[allow(clippy::type_complexity)]
    pub(super) fn table_views(&self, root: &[Option<Root<B>>]) -> (Vec<(u64, u64)>, Vec<usize>, Vec<usize>) {
        use crate::descriptor::View;
        let (mut buffers, mut reads, mut writes) = (Vec::new(), Vec::new(), Vec::new());
        for r in root.iter().flatten() {
            let Root::Table(h, at) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            // Copied out under one lock of the view table (#13).
            let step = Self::step(HeapKind::Resource);
            for view in self.entries_copied(h, *at, 64) {
                match view {
                    Some(View::Shader(r, _)) if texture_info_of(r).is_some() => reads.push(r),
                    Some(View::Unordered(r, _, _)) if texture_info_of(r).is_some() => writes.push(r),
                    Some(View::Unordered(r, _, _)) => {
                        if let Some((p, n)) = crate::resource::buffer_bytes(r as crate::object::This) {
                            buffers.push((p as u64, n));
                        }
                    }
                    _ => {}
                }
            }
        }
        (buffers, reads, writes)
    }

    /// `BAREMETAL_TRACE_CONTENT=<dir>`: for the first draws into a depth target, every texture and
    /// constant buffer their descriptor tables hold: its view, the fraction of its title memory
    /// that is non-zero, and (8-bit colour textures) the title memory detiled and the host
    /// texture, written as `<dir>/c<n>_<entry>_{title,host}.ppm`.
    #[inline(never)]
    fn trace_content(&self, root: &[Option<Root<B>>], vertex: &[(usize, u64, u32)], call: &baremetal_backend::resources::DrawCall, binding: Option<&Binding>, targets: &Targets<B>) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        // `<dir>[,<seconds>[,<format>]]`: from that many seconds after the first draw on; with a
        // format, only the draws into render targets of that title format, boot passes included.
        static OPTIONS: std::sync::OnceLock<Option<(std::path::PathBuf, u64, Option<u32>)>> = std::sync::OnceLock::new();
        let Some((dir, after, only)) = OPTIONS.get_or_init(|| {
            let v = std::env::var_os("BAREMETAL_TRACE_CONTENT")?.to_string_lossy().into_owned();
            let mut parts = v.split(',');
            let dir = std::path::PathBuf::from(parts.next().unwrap_or_default());
            let after: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            Some((dir, after, parts.next().and_then(|s| s.parse().ok())))
        }) else {
            return;
        };
        let (after, only) = (*after, *only);
        let start = START.get_or_init(std::time::Instant::now);
        if start.elapsed().as_secs() < after {
            return;
        }
        let target = targets.color.first().and_then(|c| {
            self.resources.borrow().iter().find_map(|(k, r)| matches!(r, Res::Texture(t) if Rc::ptr_eq(t, c)).then_some(*k))
        });
        if let Some(f) = only
            && target.and_then(texture_info_of).map(|i| i.format) != Some(f)
        {
            return;
        }
        // The boot passes (a 3840-wide texture sampled, nothing else) are skipped.
        let boot = root.iter().any(|r| {
            let Some(Root::Table(h, at)) = r else { return false };
            let base = h.start + *at as u64 * Self::step(h.kind);
            self.entries_copied(h, *at, 8).into_iter().any(|view| match view {
                Some(crate::descriptor::View::Shader(r, _)) => texture_info_of(r).is_some_and(|i| i.width >= 3840),
                _ => false,
            })
        });
        // ... and the fullscreen triangle's (one 96-byte constant buffer and no texture).
        let plain = !root.iter().any(|r| {
            let Some(Root::Table(h, at)) = r else { return false };
            let base = h.start + *at as u64 * Self::step(h.kind);
            self.entries_copied(h, *at, 8).into_iter().any(|view| match view {
                Some(crate::descriptor::View::Shader(..) | crate::descriptor::View::Placed(..)) => true,
                Some(crate::descriptor::View::Constant(_, n)) => n != 96,
                _ => false,
            })
        });
        if only.is_none() && (boot || plain) {
            return;
        }
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n >= 600 {
            return;
        }
        let ppm = |name: String, w: usize, h: usize, px: &[u8], bgra: bool| {
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            let _ = std::fs::write(std::path::Path::new(&dir).join(name), out);
        };
        let kinds: Vec<String> = root
            .iter()
            .map(|r| match r {
                Some(Root::Constants(w)) => format!("constants{w:?}"),
                Some(Root::View(a)) => format!("view{a:#x}"),
                Some(Root::Table(_, at)) => format!("table@{at}"),
                None => "unset".into(),
            })
            .collect();
        let head = vertex.first().map(|&(_, a, _)| {
            let mut b = [0u8; 32];
            super::safe_read(a as *const u8, &mut b);
            b
        });
        let target = target.map(|k| format!("{k:#x}"));
        tracing::info!(draw = n, ?target, ?kinds, ?vertex, ?call, ?head, vs = ?binding.map(|b| (b.dwords, b.user_data.clone(), b.views.clone())), ps = ?binding.and_then(|b| b.ps.as_ref()).map(|p| (p.dwords, p.user_data.clone())), "content: draw");
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            let base = h.start + *at as u64 * Self::step(h.kind);
            // Copied out under one lock of the view table (#13).
            for (k, view) in (0u64..).zip(self.entries_copied(h, *at, 8)) {
                let (key, info, what) = match view {
                    Some(crate::descriptor::View::Constant(a, size)) => {
                        let mut b = vec![0u8; (size as usize).min(1 << 16)];
                        let ok = super::safe_read(a as *const u8, &mut b);
                        let nz = b.iter().filter(|&&x| x != 0).count();
                        let floats: Vec<f32> = b.as_chunks::<4>().0.iter().take(24).map(|w| f32::from_le_bytes(*w)).collect();
                        tracing::info!(draw = n, slot, entry = k, addr = format!("{a:#x}"), size, readable = ok, nonzero = nz, ?floats, "content: constant buffer");
                        continue;
                    }
                    Some(crate::descriptor::View::Shader(r, d)) => (r, texture_info_of(r), format!("srv {d:?}")),
                    Some(crate::descriptor::View::Placed(_, res, d)) if res[0] > 1 => {
                        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                        (super::textures::placed_key(address, &res), placed_info_of(address, &res), format!("placed {res:?}"))
                    }
                    _ => continue,
                };
                let Some(info) = info else {
                    tracing::info!(draw = n, slot, entry = k, what, "content: view without a texture");
                    continue;
                };
                let tiled = super::textures::read_memory(info.memory, info.size.min(1 << 26));
                let nz = tiled.iter().filter(|&&b| b != 0).count();
                tracing::info!(draw = n, slot, entry = k, key = format!("{key:#x}"), format = info.format, w = info.width, h = info.height, layers = info.depth_or_layers, flags = info.flags, at = format!("{:#x}", info.memory as usize), size = info.size, nonzero = nz, fraction = nz as f64 / tiled.len().max(1) as f64, what, "content: texture");
                // A single-channel 8-bit texture (A8, R8) is written as grey: the title's memory once,
                // the host texture at every draw (the last one standing).
                if matches!(info.format, 65 | 61) {
                    let (w, hh) = (info.width as usize, info.height as usize);
                    let grey = |px: &[u8]| px.iter().flat_map(|&v| [v, v, v, 255]).collect::<Vec<u8>>();
                    let mut px = vec![0u8; w * hh];
                    if !SEEN.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
                        SEEN.lock().unwrap_or_else(|e| e.into_inner()).push(key);
                        if let Some(desc) = info.desc()
                            && let Ok(tmp) = self.backend.create_texture(&desc)
                            && super::textures::upload(&self.backend, &tmp, &info, &tiled).is_ok()
                        {
                            self.backend.read_texture(&tmp, 0, 0, &mut px, w, w * hh);
                            ppm(format!("{key:x}_title_{n}.ppm"), w, hh, &grey(&px), false);
                        }
                    }
                    if let Some(Res::Texture(t)) = self.resources.borrow().get(&key) {
                        let (_, w, hh) = self.top_level(key, w, hh);
                        let mut px = vec![0u8; w * hh];
                        self.backend.read_texture(t, 0, 0, &mut px, w, w * hh);
                        ppm(format!("{key:x}_host.ppm"), w, hh, &grey(&px), false);
                    }
                    continue;
                }
                if !matches!(info.format, 28 | 87 | 91 | 29) || SEEN.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
                    continue;
                }
                SEEN.lock().unwrap_or_else(|e| e.into_inner()).push(key);
                let (w, hh) = (info.width as usize, info.height as usize);
                let bgra = matches!(info.format, 87 | 91);
                let mut px = vec![0u8; w * hh * 4];
                if let Some(desc) = info.desc()
                    && let Ok(tmp) = self.backend.create_texture(&desc)
                    && super::textures::upload(&self.backend, &tmp, &info, &tiled).is_ok()
                {
                    self.backend.read_texture(&tmp, 0, 0, &mut px, w * 4, w * hh * 4);
                    ppm(format!("c{n}_{k}_title.ppm"), w, hh, &px, bgra);
                }
                if let Some(Res::Texture(t)) = self.resources.borrow().get(&key) {
                    let (_, w, hh) = self.top_level(key, w, hh);
                    let mut px = vec![0u8; w * hh * 4];
                    self.backend.read_texture(t, 0, 0, &mut px, w * 4, w * hh * 4);
                    ppm(format!("c{n}_{k}_host.ppm"), w, hh, &px, bgra);
                }
            }
        }
    }

    /// Frame-line counts for #745 C1.2 (`rp_same_subresource`, `rp_repeat_targets`): render pass
    /// boundaries between adjacent draws on the same texels through different view objects
    /// (counted inside a merged pass too, so both arms of an A/B count the same boundaries), and
    /// render passes on the previous render pass's targets with other passes between them.
    #[cfg(target_os = "macos")]
    fn count_target_repeats(
        &self,
        cmds: &[&Cmd<B>],
        groups: &[Group],
        cut: &[bool],
        same_texels: impl Fn(&Targets<B>, &Targets<B>) -> bool,
    ) {
        fn targets<B: GraphicsBackend>(c: &Cmd<B>) -> Option<&Targets<B>> {
            match c {
                Cmd::Draw { targets, .. } => Some(targets),
                _ => None,
            }
        }
        let (mut same, mut repeat) = (0, 0);
        // The last render pass's targets, and whether nothing came after it.
        let mut last: Option<(&Targets<B>, bool)> = None;
        for g in groups {
            let Group::Render(a, b) = *g else {
                if let Some((_, adjacent)) = &mut last {
                    *adjacent = false;
                }
                continue;
            };
            let Some(first) = targets(cmds[a]) else { continue };
            if let Some((before, adjacent)) = last
                && !before.same(first)
                && same_texels(before, first)
            {
                if adjacent && !cut[a] {
                    same += 1;
                } else {
                    repeat += 1;
                }
            } else if let Some((before, false)) = last
                && before.same(first)
            {
                repeat += 1;
            }
            // Boundaries a merged pass took in.
            same += (a + 1..b)
                .filter(|&k| {
                    targets(cmds[k])
                        .zip(targets(cmds[k - 1]))
                        .is_some_and(|(x, y)| !x.same(y))
                })
                .count() as u64;
            last = targets(cmds[b - 1]).map(|t| (t, true));
        }
        frame_time::count(Metric::RpSameSubresource, same);
        frame_time::count(Metric::RpRepeatTargets, repeat);
    }

    /// For each of `cmds`, the twin copies to run before it (the twin, and whether into the depth
    /// texture), in order; a command that has any starts a pass (`cut`). A command uses the
    /// depth side of a texture as its depth target, as a copy's source or destination, or
    /// through a shader resource view in a table it binds; the twin side through an unordered
    /// access view in one. The side the commands leave newer is kept for the next submission.
    fn twin_copies_before(&self, cmds: &[&Cmd<B>], cut: &mut [bool]) -> Vec<Vec<TwinCopy<B>>> {
        // Empty active twins: skip Metric::Twin and the command walk entirely.
        if self.twins.borrow().values().all(Option::is_none) {
            return Vec::new();
        }
        #[cfg(target_os = "macos")]
        let _twin = Timer::new(Metric::Twin);
        match self.twin_fast {
            super::command_verify::PrepMode::Off => self.twin_copies_before_legacy(cmds, cut, true),
            super::command_verify::PrepMode::On => self.twin_copies_before_fast(cmds, cut, true),
            super::command_verify::PrepMode::Verify => {
                let saved_newer: Vec<(Rc<Twin<B>>, u8)> = self
                    .twins
                    .borrow()
                    .values()
                    .flatten()
                    .map(|t| (t.clone(), t.newer.get()))
                    .collect();
                let saved_copies = self.twin_copies.get();
                let mut cut_legacy = cut.to_vec();
                let pre_legacy = self.twin_copies_before_legacy(cmds, &mut cut_legacy, false);
                let legacy_copies = self.twin_copies.get();
                let legacy_newer: Vec<u8> = saved_newer.iter().map(|(t, _)| t.newer.get()).collect();
                for (t, v) in &saved_newer {
                    t.newer.set(*v);
                }
                self.twin_copies.set(saved_copies);
                let pre_fast = self.twin_copies_before_fast(cmds, cut, true);
                let fast_copies = self.twin_copies.get();
                let fast_newer: Vec<u8> = saved_newer.iter().map(|(t, _)| t.newer.get()).collect();
                let same_pre = (pre_fast.is_empty() && pre_legacy.iter().all(Vec::is_empty))
                    || (pre_legacy.len() == pre_fast.len()
                        && pre_legacy.iter().zip(&pre_fast).all(|(a, b)| {
                            a.len() == b.len()
                                && a.iter()
                                    .zip(b)
                                    .all(|((ta, da, wa), (tb, db, wb))| Rc::ptr_eq(ta, tb) && da == db && wa == wb)
                        }));
                let same = same_pre
                    && cut == cut_legacy.as_slice()
                    && fast_copies == legacy_copies
                    && fast_newer == legacy_newer;
                if !same {
                    super::fast_trace::twin_fast_mismatch(
                        cmds.len(),
                        same_pre,
                        cut == cut_legacy.as_slice(),
                        fast_copies == legacy_copies,
                        fast_newer == legacy_newer,
                    );
                    cut.copy_from_slice(&cut_legacy);
                    for ((t, _), v) in saved_newer.iter().zip(legacy_newer) {
                        t.newer.set(v);
                    }
                    self.twin_copies.set(legacy_copies);
                    return pre_legacy;
                }
                pre_fast
            }
        }
    }

    fn twin_copies_before_legacy(&self, cmds: &[&Cmd<B>], cut: &mut [bool], trace: bool) -> Vec<Vec<TwinCopy<B>>> {
        let twins = self.twins.borrow();
        if !twins.values().any(Option::is_some) {
            return Vec::new();
        }
        let of_texture = |t: &Rc<B::Texture>| {
            twins.values().flatten().find(|w| Rc::ptr_eq(&w.depth, t) || self.backend.is_texture_view_of(t, &w.depth)).cloned()
        };
        let mut pre: Vec<Vec<TwinCopy<B>>> = vec![Vec::new(); cmds.len()];
        for (k, c) in cmds.iter().enumerate() {
            let mut out = Vec::new();
            let mut need = |t: &Rc<Twin<B>>, side: u8, writes: bool| {
                let was = t.newer.get();
                if let Some(to_depth) = t.need(side) {
                    out.push((t.clone(), to_depth, was));
                }
                if writes {
                    t.newer.set(side);
                }
            };
            let (root, binding, target) = match c {
                Cmd::Dispatch { root, pso, .. } => (Some(root), pso.binding.as_ref(), None),
                Cmd::Draw { root, binding, targets, .. } => (Some(root), binding.as_deref(), targets.depth.as_ref()),
                Cmd::Clear { color, depth, .. } => {
                    // An unordered access clear of a depth texture clears a plane of its twin.
                    if let Some((plane, _)) = color
                        && let Some(t) = twins.values().flatten().find(|w| w.planes.iter().any(|p| Rc::ptr_eq(&p.texture, plane))).cloned()
                    {
                        need(&t, twin::TWIN, true);
                    }
                    (None, None, depth.as_ref().map(|d| &d.0))
                }
                Cmd::CopyTexture { src, dst, .. } => {
                    if let Some(t) = of_texture(src) {
                        need(&t, twin::DEPTH, false);
                    }
                    (None, None, Some(dst))
                }
                Cmd::CopyTextureToBuffer { src, .. } => {
                    if let Some(t) = of_texture(src) {
                        need(&t, twin::DEPTH, false);
                    }
                    (None, None, None)
                }
                Cmd::CopyBufferToTexture { dst, .. } => (None, None, Some(dst)),
                #[cfg(target_os = "macos")]
                Cmd::Ambient { .. } | Cmd::Upscale { .. } => (None, None, None),
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::Barrier
                | Cmd::BufferBarrier
                | Cmd::BufferBarrierTargeted { .. }
                | Cmd::NonComputeBarrier => (None, None, None),
            };
            // The depth target (or a copy's destination): the depth side, which the command may
            // write (a draw's depth state is not looked at: at worst one copy more).
            let target = target.and_then(of_texture);
            if let Some(t) = &target {
                need(t, twin::DEPTH, true);
            }
            // No Resource table → only texture-side work above can touch twins (Barrier/Fill/…).
            let scan = root.filter(|r| {
                r.iter()
                    .any(|s| matches!(s, Some(Root::Table(h, _)) if h.kind == HeapKind::Resource))
            });
            if let Some(root) = scan {
                for (slot, r) in root.iter().enumerate() {
                    let Some(Root::Table(h, at)) = r else { continue };
                    if h.kind != HeapKind::Resource {
                        continue;
                    }
                    let end = (*at + table_check_count(slot, binding, Self::TABLE_CHECK)).min(h.count);
                    let of_key = |key: &usize| twins.get(key).and_then(Option::as_ref).filter(|t| !target.as_ref().is_some_and(|d| Rc::ptr_eq(d, t)));
                    h.depth_srvs.borrow().for_each_in(*at..end, |_, key| {
                        if let Some(t) = of_key(key) {
                            need(t, twin::DEPTH, false);
                        }
                    });
                    h.twin_srvs.borrow().for_each_in(*at..end, |_, key| {
                        if let Some(t) = of_key(key) {
                            need(t, twin::TWIN, false);
                        }
                    });
                    h.twin_uavs.borrow().for_each_in(*at..end, |_, key| {
                        if let Some(t) = of_key(key) {
                            need(t, twin::TWIN, true);
                        }
                    });
                }
            }
            if !out.is_empty() {
                if trace {
                    self.trace_twin_copies(k, c, &out);
                }
                self.twin_copies.set(self.twin_copies.get() + out.len() as u64);
                cut[k] = true;
                if pre.is_empty() {
                    pre.resize_with(cmds.len(), Vec::new);
                }
                pre[k] = out;
            }
        }
        pre
    }

    fn twin_copies_before_fast<'a>(&self, cmds: &[&'a Cmd<B>], cut: &mut [bool], trace: bool) -> Vec<Vec<TwinCopy<B>>> {
        let twins = self.twins.borrow();
        let active_twins: Vec<&Rc<Twin<B>>> = twins.values().flatten().collect();
        if active_twins.is_empty() {
            return Vec::new();
        }
        super::fast_trace::twin_fast_pass(cmds.len());
        let host_twins_ver = self.twins_version.get();
        let mut tex_cache: CacheMap<usize, Option<usize>> = CacheMap::default();
        let mut plane_cache: CacheMap<usize, Option<usize>> = CacheMap::default();
        // Hoist `h.twin_index.borrow()` once per distinct heap across the entire command batch.
        let mut validated_heaps: Vec<(usize, std::cell::Ref<'a, super::twin::CachedTwinIndex>)> =
            Vec::with_capacity(2);
        let mut pre: Vec<Vec<TwinCopy<B>>> = Vec::new();
        let mut last_heap: (usize, usize) = (0, 0);
        let mut last_tex: (usize, Option<usize>) = (0, None);
        for (k, &c) in cmds.iter().enumerate() {
            let mut out = Vec::new();
            let mut need = |t: &Rc<Twin<B>>, side: u8, writes: bool| {
                let was = t.newer.get();
                if let Some(to_depth) = t.need(side) {
                    out.push((t.clone(), to_depth, was));
                }
                if writes {
                    t.newer.set(side);
                }
            };
            let mut of_tex = |t: &Rc<B::Texture>| -> Option<usize> {
                let ptr = Rc::as_ptr(t) as usize;
                if ptr == last_tex.0 {
                    return last_tex.1;
                }
                let res = *tex_cache.entry(ptr).or_insert_with(|| {
                    active_twins
                        .iter()
                        .position(|w| Rc::ptr_eq(&w.depth, t) || self.backend.is_texture_view_of(t, &w.depth))
                });
                last_tex = (ptr, res);
                res
            };
            let (root, binding, target) = match c {
                Cmd::Dispatch { root, pso, .. } => (Some(root), pso.binding.as_ref(), None),
                Cmd::Draw { root, binding, targets, .. } => (Some(root), binding.as_deref(), targets.depth.as_ref()),
                Cmd::Clear { color, depth, .. } => {
                    if let Some((plane, _)) = color
                        && let Some(idx) = *plane_cache
                            .entry(Rc::as_ptr(plane) as usize)
                            .or_insert_with(|| {
                                active_twins
                                    .iter()
                                    .position(|w| w.planes.iter().any(|p| Rc::ptr_eq(&p.texture, plane)))
                            })
                    {
                        need(active_twins[idx], twin::TWIN, true);
                    }
                    (None, None, depth.as_ref().map(|d| &d.0))
                }
                Cmd::CopyTexture { src, dst, .. } => {
                    if let Some(idx) = of_tex(src) {
                        need(active_twins[idx], twin::DEPTH, false);
                    }
                    (None, None, Some(dst))
                }
                Cmd::CopyTextureToBuffer { src, .. } => {
                    if let Some(idx) = of_tex(src) {
                        need(active_twins[idx], twin::DEPTH, false);
                    }
                    (None, None, None)
                }
                Cmd::CopyBufferToTexture { dst, .. } => (None, None, Some(dst)),
                #[cfg(target_os = "macos")]
                Cmd::Ambient { .. } | Cmd::Upscale { .. } => (None, None, None),
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::Barrier
                | Cmd::BufferBarrier
                | Cmd::BufferBarrierTargeted { .. }
                | Cmd::NonComputeBarrier => (None, None, None),
            };
            let target_ptr = target.and_then(&mut of_tex).map(|idx| {
                let t = active_twins[idx];
                need(t, twin::DEPTH, true);
                Rc::as_ptr(t)
            });
            if let Some(root) = root {
                for (slot, r) in root.iter().enumerate() {
                    let Some(Root::Table(h, at)) = r else { continue };
                    if h.kind != HeapKind::Resource {
                        continue;
                    }
                    let end = (*at + table_check_count(slot, binding, Self::TABLE_CHECK)).min(h.count);
                    if end <= *at {
                        continue;
                    }
                    let h_ptr = Rc::as_ptr(h) as usize;
                    let heap_pos = if h_ptr == last_heap.0 {
                        last_heap.1
                    } else if let Some(pos) = validated_heaps.iter().position(|(p, _)| *p == h_ptr) {
                        last_heap = (h_ptr, pos);
                        pos
                    } else {
                        {
                            let depth = h.depth_srvs.borrow();
                            let srv = h.twin_srvs.borrow();
                            let uav = h.twin_uavs.borrow();
                            if !h.twin_index.borrow().is_current(
                                depth.version(),
                                srv.version(),
                                uav.version(),
                                host_twins_ver,
                            ) {
                                h.twin_index.borrow_mut().refresh(
                                    &depth,
                                    &srv,
                                    &uav,
                                    host_twins_ver,
                                    |key| twins.get(key).is_some_and(Option::is_some),
                                );
                            }
                        }
                        let pos = validated_heaps.len();
                        validated_heaps.push((h_ptr, h.twin_index.borrow()));
                        last_heap = (h_ptr, pos);
                        pos
                    };
                    let idx = &*validated_heaps[heap_pos].1;
                    if idx.min_slot == usize::MAX || *at >= idx.max_slot || end <= idx.min_slot {
                        continue;
                    }
                    let mut scan = |vec: &[(usize, usize)], side: u8, writes: bool| {
                        if vec.is_empty() || *at > vec[vec.len() - 1].0 || end <= vec[0].0 {
                            return;
                        }
                        let start = vec.partition_point(|&(i, _)| i < *at);
                        for &(i, key) in &vec[start..] {
                            if i >= end {
                                break;
                            }
                            if let Some(t) = twins.get(&key).and_then(Option::as_ref)
                                && target_ptr != Some(Rc::as_ptr(t))
                            {
                                need(t, side, writes);
                            }
                        }
                    };
                    scan(&idx.depth_srvs, twin::DEPTH, false);
                    scan(&idx.twin_srvs, twin::TWIN, false);
                    scan(&idx.twin_uavs, twin::TWIN, true);
                }
            }
            if !out.is_empty() {
                if trace {
                    self.trace_twin_copies(k, c, &out);
                }
                self.twin_copies.set(self.twin_copies.get() + out.len() as u64);
                cut[k] = true;
                if pre.is_empty() {
                    pre.resize_with(cmds.len(), Vec::new);
                }
                pre[k] = out;
            }
        }
        pre
    }

    /// `BAREMETAL_TRACE_TWIN=1`: each copy, and the kind of command it is for.
    fn trace_twin_copies(&self, k: usize, c: &Cmd<B>, out: &[TwinCopy<B>]) {
        if env_set!("BAREMETAL_TRACE_TWIN") {
            let kind = match c {
                Cmd::Dispatch { .. } => "dispatch",
                Cmd::Draw { .. } => "draw",
                Cmd::Clear { .. } => "clear",
                _ => "copy",
            };
            for (t, to_depth, _) in out {
                tracing::info!(submission = self.submissions.get(), command = k, kind, to_depth, size = ?t.size(), planes = t.planes.len(), "twin copy");
            }
        }
    }

    /// Visits records `1..n` of an `ExecuteIndirect` command ([`Cmd::Draw::records`]): each record
    /// resolves only its own indirect argument address and, when counted, its count index, sharing
    /// record 0's `Prep` without cloning it (#11).
    fn more_records(
        &self,
        cmd: &Cmd<B>,
        has_count: bool,
        mut visit: impl FnMut(Result<IndirectRecord<B>, PrepError>),
    ) {
        let (Cmd::Draw { indirect: Some(first), count, records: (stride, n), .. }
        | Cmd::Dispatch { indirect: Some(first), count, records: (stride, n), .. }) = cmd
        else {
            return;
        };
        if *n <= 1 {
            return;
        }
        let size = indirect_size(cmd);
        let base_count = has_count.then_some(*count).flatten().map(|(_, index)| index);
        for i in 1..*n {
            let entry = self
                .resolve_or_alias(first + u64::from(i) * u64::from(*stride), size)
                .map(|indirect| IndirectRecord {
                    indirect,
                    count_index: base_count.map(|index| index + i),
                });
            visit(entry);
        }
    }

    /// Pure-POD fill of one binding's root args from immutable memo/contract views. `Err(())` →
    /// serial fallback (cache miss, side-effect path, or unsupported shape). Never clones `Rc`.
    /// Writes into the caller-owned `out` (cleared first) so workers reuse one `RootArgs` capacity.
    /// `strides_gpu` is the pre-warmed `VIEW_STRIDES` table address (`0` = unavailable).
    #[cfg(target_os = "macos")]
    fn parallel_fill_binding(
        root: &[Option<Root<B>>],
        b: &Binding,
        threads: [u32; 3],
        quad_sample_mask: Option<u8>,
        heap_count: Option<usize>,
        views: &CacheMap<(u64, usize), (u32, u32)>,
        buf_gpus: &CacheMap<u64, (Rc<B::Buffer>, u64)>,
        pool_chunks_on: bool,
        strides_gpu: u64,
        out: &mut RootArgs,
        out_keys: &mut Vec<u64>,
        out_cbv: &mut Vec<(u64, u64)>,
        needs_heap: &mut bool,
        untracked: &mut bool,
        untracked_writes: &mut bool,
    ) -> Result<(), ()> {
        use baremetal_shader::emit::{
            DISPATCH_THREADS, HW_RT_TLAS, QUAD_SAMPLE_MASK, ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET,
            VIEW_STRIDES,
        };
        use baremetal_shader::RootType;
        let set = |slot: u8| {
            root.get(usize::from(slot))
                .and_then(|r| r.as_ref())
                .ok_or(())
        };
        out.0.clear();
        let args = out;
        args.0.reserve(b.dwords * 4 + b.views.len() * 8 + 8);
        if b.dwords > 0 {
            let block = args.zeroed_dwords(b.dwords);
            let mut last_view: Option<(usize, u64, (u32, u32))> = None;
            for u in &b.user_data {
                if u.slot == DISPATCH_THREADS {
                    args.set_dword(
                        block,
                        u.index as usize,
                        threads.get(u.dword as usize).copied().unwrap_or(u32::MAX),
                    );
                    continue;
                }
                if u.slot == baremetal_shader::emit::FRAME_SECONDS {
                    args.set_dword(block, u.index as usize, super::exposure::step_bits());
                    continue;
                }
                if u.slot == QUAD_SAMPLE_MASK {
                    args.set_dword(
                        block,
                        u.index as usize,
                        u32::from(quad_sample_mask.unwrap_or(0xf)),
                    );
                    continue;
                }
                if u.slot == HW_RT_TLAS {
                    args.set_dword(block, u.index as usize, 0);
                    continue;
                }
                let value = match (u.root, set(u.slot)?) {
                    (RootType::Constants, Root::Constants(c)) => {
                        c.get(u.dword as usize).copied().unwrap_or(0)
                    }
                    (RootType::Table, Root::Table(h, at)) => {
                        (*at as u64 * Self::step(h.kind)) as u32
                    }
                    (RootType::Descriptor, Root::View(a)) if u.dword < 2 => {
                        if pool_chunks_on && u.dword == 0 {
                            return Err(());
                        }
                        (a >> (32 * u.dword)) as u32
                    }
                    (RootType::Descriptor, Root::View(a))
                        if matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW | ROOT_VIEW_OFFSET) =>
                    {
                        let count = heap_count.ok_or(())?;
                        *needs_heap = true;
                        let (view, offset) = match last_view {
                            Some((c, at, found)) if c == count && at == *a => found,
                            _ => {
                                let found = *views.get(&(*a, count)).ok_or(())?;
                                last_view = Some((count, *a, found));
                                found
                            }
                        };
                        match u.dword {
                            ROOT_SRV_VIEW => view,
                            ROOT_UAV_VIEW => view + 1,
                            _ => offset,
                        }
                    }
                    _ => return Err(()),
                };
                args.set_dword(block, u.index as usize, value);
            }
        }
        for &(slot, kind) in &b.views {
            if slot == VIEW_STRIDES {
                if strides_gpu == 0 {
                    return Err(());
                }
                if heap_count.is_none() {
                    *needs_heap = true;
                }
                out_keys.push(PARALLEL_PREP_STRIDES_KEY);
                Self::parallel_prep_append_gpu(args, strides_gpu);
                continue;
            }
            let Root::View(a) = set(slot)? else {
                return Err(());
            };
            let (_, gpu) = buf_gpus.get(a).ok_or(())?;
            out_keys.push(*a);
            if kind == super::list::View::Cbv {
                out_cbv.push((*gpu, 65536));
            } else {
                *untracked = true;
                if kind != super::list::View::Srv {
                    *untracked_writes = true;
                }
            }
            Self::parallel_prep_append_gpu(args, *gpu);
        }
        Ok(())
    }

    /// 6-way parallel POD prep into `scratch`. False when disabled, too small, or helpers busy.
    #[cfg(target_os = "macos")]
    fn try_parallel_prep(&self, scratch: &mut arena::ParallelPrepScratch<B>) -> bool {
        self.parallel_prep_fill(scratch, false, false)
    }

    /// Whether a candidate can run through parallel POD fill (memory / locks / VIEW_STRIDES / indirect included).
    #[cfg(target_os = "macos")]
    fn parallel_prep_cmd_eligible(cmd: &Cmd<B>) -> bool {
        match cmd {
            Cmd::Dispatch { pso, .. } => pso.binding.is_some(),
            Cmd::Draw { binding, .. } => binding.is_some(),
            _ => false,
        }
    }

    /// Fills `scratch` from `scratch.candidates` (`*const Cmd<B>`). `force` skips the env gate;
    /// `inline_if_busy` runs the partition work on this thread when helpers are busy (tests).
    #[cfg(target_os = "macos")]
    fn parallel_prep_fill(
        &self,
        scratch: &mut arena::ParallelPrepScratch<B>,
        force: bool,
        inline_if_busy: bool,
    ) -> bool {
        let n = scratch.candidates.len();
        if !(force || parallel_prep_enabled()) || !self.args_memo_on {
            scratch.pods.clear();
            return false;
        }
        if !force && n < parallel_prep_min_eligible() {
            scratch.pods.clear();
            return false;
        }
        // `spans` carries spans_replaced (not spans_made): brand-new span keys do not invalidate.
        scratch.fill_deps = table_clean::Dependencies {
            memory: self.memory.generation(),
            resources: self.resources_epoch.get(),
            spans: self.spans_replaced.get(),
        };
        self.parallel_prep_fill_inner(scratch, inline_if_busy, force)
    }

    #[cfg(target_os = "macos")]
    fn parallel_prep_append_gpu(args: &mut RootArgs, gpu: u64) {
        args.0.resize(args.0.len().next_multiple_of(8), 0);
        args.0.extend(gpu.to_le_bytes());
    }

    #[cfg(all(target_os = "macos", test))]
    fn parallel_prep_tmp_prep() -> Prep<B> {
        Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: (0, 0),
            vertex: (0, 0),
            index: None,
            blit: (0, 0),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: (0, 0),
        }
    }

    /// Warm only what parallel workers read (`write_pairs` + `view_strides`) into
    /// `self.parallel_prep_heap_gpus`; other host tables (`memory`/`view_addresses`/`sampler_words`/
    /// `locks`) append after `sync_tables` at commit and hit `SubArgCache`.
    /// Returns `fallback_strides_gpu` (0 when no command needs fallback strides).
    #[cfg(target_os = "macos")]
    fn parallel_prep_heap_gpus(&self, candidates: &[*const ()]) -> Result<u64, String> {
        use baremetal_shader::emit::VIEW_STRIDES;
        let mut heaps = self.parallel_prep_heap_gpus.borrow_mut();
        heaps.clear();
        let mut pairs_warmed = self.parallel_prep_pairs_warmed.borrow_mut();
        pairs_warmed.clear();
        let mut fallback_strides_gpu = 0u64;
        let upsert = |heaps: &mut Vec<(*const (), u64, u64, u64, u64)>, ptr: *const ()| -> usize {
            if let Some(i) = heaps.iter().position(|(p, _, _, _, _)| *p == ptr) {
                return i;
            }
            heaps.push((ptr, 0, 0, 0, 0));
            heaps.len() - 1
        };
        let warm_pairs = |h: &NativeHeap<B>, warmed: &mut Vec<*const ()>| -> Result<(), String> {
            let ptr = h as *const _ as *const ();
            if warmed.contains(&ptr) {
                return Ok(());
            }
            self.write_pairs_cached(h, None)?;
            warmed.push(ptr);
            Ok(())
        };
        for &p in candidates {
            // SAFETY: candidate pointers are live cmds held for this fill.
            let cmd = unsafe { &*p.cast::<Cmd<B>>() };
            let (res_heap, needs_strides) = match cmd {
                Cmd::Dispatch { pso, heaps, .. } => {
                    let Some(b) = pso.binding.as_ref() else { continue };
                    (
                        heaps.0.as_ref(),
                        b.views.iter().any(|&(slot, _)| slot == VIEW_STRIDES),
                    )
                }
                Cmd::Draw { binding, heaps, .. } => {
                    let Some(b) = binding.as_deref() else { continue };
                    (
                        heaps.0.as_ref(),
                        b.views.iter().any(|&(slot, _)| slot == VIEW_STRIDES)
                            || b.ps.as_ref().is_some_and(|ps| {
                                ps.views.iter().any(|&(slot, _)| slot == VIEW_STRIDES)
                            }),
                    )
                }
                _ => continue,
            };
            if let Some(h) = res_heap {
                warm_pairs(h, &mut pairs_warmed)?;
            }
            if needs_strides {
                match res_heap {
                    Some(h) => {
                        let ptr = Rc::as_ptr(h) as *const ();
                        let i = upsert(&mut heaps, ptr);
                        if heaps[i].3 == 0 {
                            let pages = self.view_strides(h)?;
                            heaps[i].3 = self.backend.gpu_address(&pages.buf, pages.ptr());
                        }
                    }
                    None if fallback_strides_gpu == 0 => {
                        let heap = self.host_heap()?;
                        warm_pairs(&heap, &mut pairs_warmed)?;
                        let pages = self.view_strides(&heap)?;
                        fallback_strides_gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                    }
                    None => {}
                }
            }
        }
        Ok(fallback_strides_gpu)
    }

    #[cfg(target_os = "macos")]
    fn parallel_prep_lookup_gpu(
        table: &[(*const (), u64, u64, u64, u64)],
        ptr: *const (),
        field: u8,
    ) -> Option<u64> {
        table.iter().find(|(p, _, _, _, _)| *p == ptr).map(|e| match field {
            0 => e.1,
            1 => e.2,
            2 => e.3,
            _ => e.4,
        })
    }

    #[cfg(target_os = "macos")]
    fn parallel_prep_fill_inner(
        &self,
        scratch: &mut arena::ParallelPrepScratch<B>,
        inline_if_busy: bool,
        force: bool,
    ) -> bool {
        let n = scratch.candidates.len();
        if self.release_generation.get() != self.memory.generation() {
            self.forget_released();
        }
        let mem_gen = self.memory.generation();
        let pair_epoch = self.contract.borrow().pairs.epoch;
        {
            let mut memo = self.args_memo.borrow_mut();
            memo.revalidate(&self.memory, mem_gen, pair_epoch);
        }

        // Skip wakeup below the floor; early-out at the floor; force+inline skips the scan.
        if !(force && inline_if_busy) {
            let min = parallel_prep_min_eligible();
            let mut eligible = 0usize;
            for &p in &scratch.candidates {
                // SAFETY: candidates held for this fill.
                let cmd = unsafe { &*p.cast::<Cmd<B>>() };
                if Self::parallel_prep_cmd_eligible(cmd) {
                    eligible += 1;
                    if eligible >= min {
                        break;
                    }
                }
            }
            if eligible < min {
                scratch.pods.clear();
                return false;
            }
        }

        let fallback_strides_gpu = match self.parallel_prep_heap_gpus(&scratch.candidates) {
            Ok(v) => v,
            Err(_) => {
                scratch.pods.clear();
                return false;
            }
        };
        let heap_gpus = self.parallel_prep_heap_gpus.borrow();

        let memo = self.args_memo.borrow();
        let pool_chunks_on = self.pool_chunks.enabled();

        for w in &mut scratch.workers {
            w.clear();
        }
        scratch.resolved_bufs.clear();
        scratch.pods.clear();
        scratch.pods.resize(n, arena::ParallelPrepPod::serial());

        let mut arg_scratch = self.parallel_prep_arg_scratch.take();
        for pair in &mut arg_scratch {
            pair[0].clear();
            pair[1].clear();
        }

        struct Ctx {
            candidates: *const [*const ()],
            views: *const CacheMap<(u64, usize), (u32, u32)>,
            bufs: *const (),
            pods: *mut [arena::ParallelPrepPod],
            workers: *mut [arena::ParallelPrepWorkerSlab; arena::PARALLEL_PREP_WORKERS],
            heap_gpus: *const [(*const (), u64, u64, u64, u64)],
            arg_scratch: *mut [[Vec<u8>; 2]; arena::PARALLEL_PREP_WORKERS],
            fallback_strides_gpu: u64,
            pool_chunks_on: bool,
        }
        // SAFETY: TITLE held; memo/cmds immutable until helpers::run joins; workers never Rc::clone.
        unsafe impl Sync for Ctx {}

        let ctx = Ctx {
            candidates: scratch.candidates.as_slice() as *const [*const ()],
            views: &memo.views,
            bufs: &memo.bufs as *const _ as *const (),
            pods: scratch.pods.as_mut_slice() as *mut [arena::ParallelPrepPod],
            workers: &mut scratch.workers as *mut _,
            heap_gpus: heap_gpus.as_slice() as *const [(*const (), u64, u64, u64, u64)],
            arg_scratch: &mut arg_scratch as *mut _,
            fallback_strides_gpu,
            pool_chunks_on,
        };
        let next = AtomicUsize::new(0);
        let parts = parallel_prep_active_parts();
        let step = n.div_ceil(parts).max(1);
        let work = || {
            let ctx = &ctx;
            loop {
                let part = next.fetch_add(1, Ordering::Relaxed);
                if part >= parts {
                    break;
                }
                let start = part * step;
                if start >= n {
                    continue;
                }
                let end = (start + step).min(n);
                // SAFETY: each part claimed once; pointee live until join.
                let (cands, views, bufs, pods_slice, workers, heap_gpus, arg_pair) = unsafe {
                    (
                        &*ctx.candidates,
                        &*ctx.views,
                        &*ctx.bufs.cast::<CacheMap<u64, (Rc<B::Buffer>, u64)>>(),
                        &mut *ctx.pods,
                        &mut *ctx.workers,
                        &*ctx.heap_gpus,
                        &mut (*ctx.arg_scratch)[part],
                    )
                };
                let slab = &mut workers[part];
                let mut scratch_root = RootArgs(std::mem::take(&mut arg_pair[0]));
                let mut scratch_ps = RootArgs(std::mem::take(&mut arg_pair[1]));
                let strides_for = |heaps: &(Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>)| {
                    match heaps.0.as_ref() {
                        Some(h) => Self::parallel_prep_lookup_gpu(
                            heap_gpus,
                            Rc::as_ptr(h) as *const (),
                            2,
                        )
                        .unwrap_or(0),
                        None => ctx.fallback_strides_gpu,
                    }
                };
                // Host tables (memory / view_addresses / sampler_words / locks) append at commit.
                for i in start..end {
                    // SAFETY: cmd pointer from live candidates held across helpers::run.
                    let cmd = unsafe { &*cands[i].cast::<Cmd<B>>() };
                    let pod = &mut pods_slice[i];
                    let filled = (|| {
                        match cmd {
                            Cmd::Dispatch {
                                root,
                                pso,
                                heaps,
                                threads,
                                ..
                            } => {
                                let b = pso.binding.as_ref().ok_or(())?;
                                let heap_count = heaps.0.as_ref().map(|h| h.count);
                                let heap_info =
                                    heaps.0.as_ref().map(|h| (h.count, h.pairs.get().1));
                                let keys_start = slab.buf_keys.len();
                                let cbv_start = slab.cbv_reads.len();
                                let mut needs_heap = false;
                                let mut untracked = false;
                                let mut untracked_writes = false;
                                Self::parallel_fill_binding(
                                    root,
                                    b,
                                    *threads,
                                    None,
                                    heap_count,
                                    views,
                                    bufs,
                                    ctx.pool_chunks_on,
                                    strides_for(heaps),
                                    &mut scratch_root,
                                    &mut slab.buf_keys,
                                    &mut slab.cbv_reads,
                                    &mut needs_heap,
                                    &mut untracked,
                                    &mut untracked_writes,
                                )?;
                                if b.memory {
                                    needs_heap = true;
                                }
                                if b.view_addresses {
                                    needs_heap = true;
                                }
                                if b.atomic_locks {
                                    untracked = true;
                                }
                                let root_start = slab.root_bytes.len() as u32;
                                slab.root_bytes.extend_from_slice(&scratch_root.0);
                                let root_end = slab.root_bytes.len() as u32;
                                let mut stub = Prep {
                                    root: RootArgs(std::mem::take(&mut scratch_root.0)),
                                    ps_root: None,
                                    bufs: (0, 0),
                                    vertex: (0, 0),
                                    index: None,
                                    blit: (0, 0),
                                    indirect: None,
                                    count: None,
                                    heap: None,
                                    heap_all_stages: 0,
                                    heap_all_writes: false,
                                    heap_ranges: (0, 0),
                                    heap_ranges_complete: true,
                                    untracked_resources: untracked,
                                    untracked_writes,
                                    root_cbv_reads: (0, 0),
                                };
                                let ranges_start = slab.ranges.len();
                                push_stage_heap_ranges_with(
                                    &b.heap_access,
                                    false,
                                    root,
                                    heap_info,
                                    &mut stub,
                                    ranges_start,
                                    &mut slab.ranges,
                                );
                                *pod = arena::ParallelPrepPod {
                                    worker: part as u8,
                                    root_span: (root_start, root_end),
                                    ps_root_span: (0, 0),
                                    ranges_span: (ranges_start as u32, slab.ranges.len() as u32),
                                    cbv_span: (cbv_start as u32, slab.cbv_reads.len() as u32),
                                    keys_span: (keys_start as u32, keys_start as u32),
                                    resolved_span: (keys_start as u32, slab.buf_keys.len() as u32),
                                    heap_all_stages: stub.heap_all_stages,
                                    heap_all_writes: stub.heap_all_writes,
                                    heap_ranges_complete: stub.heap_ranges_complete,
                                    needs_heap,
                                    untracked_resources: untracked,
                                    untracked_writes,
                                };
                                scratch_root.0 = std::mem::take(&mut stub.root.0);
                                scratch_root.0.clear();
                                Ok(())
                            }
                            Cmd::Draw {
                                root,
                                binding,
                                heaps,
                                state,
                                ..
                            } => {
                                let b = binding.as_deref().ok_or(())?;
                                let heap_count = heaps.0.as_ref().map(|h| h.count);
                                let heap_info =
                                    heaps.0.as_ref().map(|h| (h.count, h.pairs.get().1));
                                let keys_start = slab.buf_keys.len();
                                let cbv_start = slab.cbv_reads.len();
                                let mut needs_heap = false;
                                let mut untracked = false;
                                let mut untracked_writes = false;
                                Self::parallel_fill_binding(
                                    root,
                                    b,
                                    [u32::MAX; 3],
                                    None,
                                    heap_count,
                                    views,
                                    bufs,
                                    ctx.pool_chunks_on,
                                    strides_for(heaps),
                                    &mut scratch_root,
                                    &mut slab.buf_keys,
                                    &mut slab.cbv_reads,
                                    &mut needs_heap,
                                    &mut untracked,
                                    &mut untracked_writes,
                                )?;
                                if b.memory {
                                    needs_heap = true;
                                }
                                if b.view_addresses {
                                    needs_heap = true;
                                }
                                if b.atomic_locks {
                                    untracked = true;
                                }
                                let root_start = slab.root_bytes.len() as u32;
                                slab.root_bytes.extend_from_slice(&scratch_root.0);
                                let root_end = slab.root_bytes.len() as u32;
                                // VS key count stashed in resolved_span.0 until main-thread resolve.
                                let vs_key_count = (slab.buf_keys.len() - keys_start) as u32;
                                let mut ps_root_span = (0u32, 0u32);
                                if let Some(ps) = &b.ps {
                                    let mut ps_needs = needs_heap;
                                    let mut ps_untracked = untracked;
                                    let mut ps_untracked_writes = untracked_writes;
                                    Self::parallel_fill_binding(
                                        root,
                                        ps,
                                        [u32::MAX; 3],
                                        state.quad_sample_mask,
                                        heap_count,
                                        views,
                                        bufs,
                                        ctx.pool_chunks_on,
                                        strides_for(heaps),
                                        &mut scratch_ps,
                                        &mut slab.buf_keys,
                                        &mut slab.cbv_reads,
                                        &mut ps_needs,
                                        &mut ps_untracked,
                                        &mut ps_untracked_writes,
                                    )?;
                                    if ps.memory {
                                        ps_needs = true;
                                    }
                                    if ps.view_addresses {
                                        ps_needs = true;
                                    }
                                    if ps.atomic_locks {
                                        ps_untracked = true;
                                    }
                                    needs_heap = ps_needs;
                                    untracked = ps_untracked;
                                    untracked_writes = ps_untracked_writes;
                                    let ps0 = slab.root_bytes.len() as u32;
                                    slab.root_bytes.extend_from_slice(&scratch_ps.0);
                                    ps_root_span = (ps0, slab.root_bytes.len() as u32);
                                }
                                let mut stub = Prep {
                                    root: RootArgs(std::mem::take(&mut scratch_root.0)),
                                    ps_root: if ps_root_span != (0, 0) {
                                        Some(RootArgs(std::mem::take(&mut scratch_ps.0)))
                                    } else {
                                        None
                                    },
                                    bufs: (0, 0),
                                    vertex: (0, 0),
                                    index: None,
                                    blit: (0, 0),
                                    indirect: None,
                                    count: None,
                                    heap: None,
                                    heap_all_stages: 0,
                                    heap_all_writes: false,
                                    heap_ranges: (0, 0),
                                    heap_ranges_complete: true,
                                    untracked_resources: untracked,
                                    untracked_writes,
                                    root_cbv_reads: (0, 0),
                                };
                                let ranges_start = slab.ranges.len();
                                push_stage_heap_ranges_with(
                                    &b.heap_access,
                                    false,
                                    root,
                                    heap_info,
                                    &mut stub,
                                    ranges_start,
                                    &mut slab.ranges,
                                );
                                if let Some(ps_access) = b
                                    .ps_heap_access
                                    .as_ref()
                                    .or_else(|| b.ps.as_ref().map(|ps| &ps.heap_access))
                                {
                                    push_stage_heap_ranges_with(
                                        ps_access,
                                        true,
                                        root,
                                        heap_info,
                                        &mut stub,
                                        ranges_start,
                                        &mut slab.ranges,
                                    );
                                }
                                let vs_end = (keys_start as u32).saturating_add(vs_key_count);
                                *pod = arena::ParallelPrepPod {
                                    worker: part as u8,
                                    root_span: (root_start, root_end),
                                    ps_root_span,
                                    ranges_span: (ranges_start as u32, slab.ranges.len() as u32),
                                    cbv_span: (cbv_start as u32, slab.cbv_reads.len() as u32),
                                    keys_span: (keys_start as u32, vs_end),
                                    resolved_span: (vs_end, slab.buf_keys.len() as u32),
                                    heap_all_stages: stub.heap_all_stages,
                                    heap_all_writes: stub.heap_all_writes,
                                    heap_ranges_complete: stub.heap_ranges_complete,
                                    needs_heap,
                                    untracked_resources: untracked,
                                    untracked_writes,
                                };
                                scratch_root.0 = std::mem::take(&mut stub.root.0);
                                scratch_root.0.clear();
                                if let Some(ps) = stub.ps_root.take() {
                                    scratch_ps = ps;
                                    scratch_ps.0.clear();
                                }
                                Ok(())
                            }
                            _ => Err(()),
                        }
                    })();
                    if filled.is_err() {
                        *pod = arena::ParallelPrepPod::serial();
                    }
                }
                arg_pair[0] = std::mem::take(&mut scratch_root.0);
                arg_pair[1] = std::mem::take(&mut scratch_ps.0);
            }
        };
        // Under `BAREMETAL_OFFLOCK_PREP=1` / `BAREMETAL_TITLE_SPLIT=1`, release `TITLE` under
        // `PREP_GATE` while the parallel-prep workers fill POD root args, heap ranges, and CBV
        // reads on immutable closed command lists. When neither switch is on, `with_title_unlocked`
        // runs inline with zero overhead.
        let ran = {
            let ran_workers = if super::offlock_prep::should_unlock_parallel_prep(
                super::offlock_prep::unlock_enabled(),
                n,
            ) {
                super::glue::with_title_unlocked(|| super::textures::helpers::run(&work))
            } else {
                super::textures::helpers::run(&work)
            };
            if ran_workers {
                true
            } else if inline_if_busy {
                work();
                true
            } else {
                false
            }
        };
        for pair in &mut arg_scratch {
            pair[0].clear();
            pair[1].clear();
        }
        self.parallel_prep_arg_scratch.replace(arg_scratch);
        if !ran {
            scratch.pods.clear();
            return false;
        }
        drop(memo);
        drop(heap_gpus);
        // `pod.keys_span` (VS) and `pod.resolved_span` (PS / Dispatch) now slice `slab.buf_keys`
        // directly; `prep_commit_parallel` resolves them straight into `prep_arena.prep_bufs`
        // (single `Rc::clone`, avoiding the intermediate `scratch.resolved_bufs` clone/drop pass).
        true
    }

    /// Resolves worker-emitted `buf_keys` directly into `prep_arena.prep_bufs` via `SubArgCache`
    /// MRU + `args_memo.bufs` (at most one `Rc::clone` per draw buffer, zero `resolved_bufs` pass).
    #[cfg(target_os = "macos")]
    fn push_parallel_buf_keys(
        &self,
        keys: &[u64],
        mem_gen: u64,
        heaps: &(Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>),
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        cache: &mut Option<&mut SubArgCache<B>>,
    ) -> Result<(), PrepError> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut memo_ref: Option<std::cell::Ref<'_, ArgsMemo<B>>> = None;
        for &k in keys {
            if k == PARALLEL_PREP_STRIDES_KEY {
                let heap_ptr = p
                    .heap
                    .as_ref()
                    .or(heaps.0.as_ref())
                    .map(Rc::as_ptr)
                    .unwrap_or(std::ptr::null());
                if !heap_ptr.is_null()
                    && let Some(c) = cache.as_deref()
                    && let Some((ptr, buf, _)) = &c.view_strides
                    && *ptr == heap_ptr
                {
                    bufs.push(buf.clone());
                    continue;
                }
                let heap = match (&p.heap, &heaps.0) {
                    (Some(h), _) | (None, Some(h)) => h.clone(),
                    (None, None) => self.host_heap()?,
                };
                let heap_ptr = Rc::as_ptr(&heap);
                let pages = self.view_strides(&heap)?;
                let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                bufs.push(pages.buf.clone());
                if let Some(c) = cache.as_deref_mut() {
                    c.view_strides = Some((heap_ptr, pages.buf.clone(), gpu));
                }
                continue;
            }
            if let Some(c) = cache.as_deref()
                && let Some(buf) = c.memo_buf_mru.iter().find_map(|e| {
                    e.as_ref()
                        .and_then(|(g, addr, b)| (*g == mem_gen && *addr == k).then_some(b))
                })
            {
                bufs.push(buf.clone());
                continue;
            }
            let hit = {
                let memo = memo_ref.get_or_insert_with(|| self.args_memo.borrow());
                memo.bufs.get(&k).map(|(b, _)| b.clone())
            };
            if let Some(buf) = hit {
                if let Some(c) = cache.as_deref_mut() {
                    let i = (c.memo_buf_mru_cursor as usize) & 3;
                    c.memo_buf_mru[i] = Some((mem_gen, k, buf.clone()));
                    c.memo_buf_mru_cursor = c.memo_buf_mru_cursor.wrapping_add(1);
                }
                bufs.push(buf);
                continue;
            }
            // Rare fallback if a prior serial command evicted `args_memo.bufs` mid-submit.
            memo_ref = None;
            let (buf, _) = self.root_buffer(k)?;
            if let Some(c) = cache.as_deref_mut() {
                let i = (c.memo_buf_mru_cursor as usize) & 3;
                c.memo_buf_mru[i] = Some((mem_gen, k, buf.clone()));
                c.memo_buf_mru_cursor = c.memo_buf_mru_cursor.wrapping_add(1);
            }
            bufs.push(buf);
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn prep_commit_parallel(
        &self,
        cmd: &Cmd<B>,
        pod: &arena::ParallelPrepPod,
        scratch: &arena::ParallelPrepScratch<B>,
        p: &mut Prep<B>,
        prep_arena: &mut arena::PrepArena<B>,
        pass_slabs: &mut arena::PassSlabs,
        check: &mut descriptor_batch::Check,
        range_start: usize,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<bool, PrepError> {
        if self.parallel_fill_stale(&scratch.fill_deps) {
            return Ok(false);
        }
        let bufs = &mut prep_arena.prep_bufs;
        let vertex_slab = &mut prep_arena.prep_vertex;
        let ranges = &mut prep_arena.heap_ranges;
        let root_cbv_reads = &mut prep_arena.root_cbv_reads;
        let slab = &scratch.workers[pod.worker as usize];
        let copy_root = |dst: &mut RootArgs, span: (u32, u32)| {
            dst.0.clear();
            dst.0
                .extend_from_slice(&slab.root_bytes[span.0 as usize..span.1 as usize]);
        };
        match cmd {
            Cmd::Dispatch {
                root,
                pso,
                heaps,
                groups,
                indirect,
                count,
                ..
            } => {
                if let Some(a) = indirect {
                    #[cfg(target_os = "macos")]
                    let _t = Timer::new(Metric::PrepResolve);
                    p.indirect = Some(self.resolve_or_alias(*a, 12)?);
                }
                if let Some((a, index)) = count {
                    #[cfg(target_os = "macos")]
                    let _t = Timer::new(Metric::PrepResolve);
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                if self.any_trace_on || super::descriptor_trace::on() {
                    if env_set!("BAREMETAL_TRACE_TARGETS") {
                        static G: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if G.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                            tracing::info!(?groups, threads = ?pso.threads, "dispatch");
                        }
                    }
                    {
                        #[cfg(target_os = "macos")]
                        let _t = Timer::new(Metric::PrepTrace);
                        self.trace_draw(root, pso.binding.as_ref(), true);
                    }
                    {
                        #[cfg(target_os = "macos")]
                        let _t = Timer::new(Metric::PrepTrace);
                        self.trace_root_span(root, pso.binding.as_ref(), groups);
                    }
                    super::descriptor_trace::heap_reads(
                        heaps.0.as_ref().map(|h| h.start),
                        pso.binding.as_ref(),
                    );
                }
                {
                    #[cfg(target_os = "macos")]
                    let _t = Timer::new(Metric::PrepRemirror);
                    check.sync_tables(self, root, pso.binding.as_ref());
                }
                if Self::needs_typed_materialize(root, pso.binding.as_ref(), heaps.0.as_ref()) {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers_inner(root, pso.binding.as_ref(), heaps.0.as_ref());
                }
                if self.parallel_fill_stale(&scratch.fill_deps) {
                    return Ok(false);
                }
                copy_root(&mut p.root, pod.root_span);
                p.ps_root = None;
                p.untracked_resources = pod.untracked_resources;
                p.untracked_writes = pod.untracked_writes;
                p.heap_all_stages = pod.heap_all_stages;
                p.heap_all_writes = pod.heap_all_writes;
                p.heap_ranges_complete = pod.heap_ranges_complete;
                // Dispatch: all buf_keys live in resolved_span (keys_span empty).
                let (r0, r1) = pod.resolved_span;
                self.push_parallel_buf_keys(
                    &slab.buf_keys[r0 as usize..r1 as usize],
                    scratch.fill_deps.memory,
                    heaps,
                    p,
                    bufs,
                    &mut cache,
                )?;
                let (c0, c1) = pod.cbv_span;
                root_cbv_reads.extend_from_slice(&slab.cbv_reads[c0 as usize..c1 as usize]);
                if let Some(b) = pso.binding.as_ref() {
                    // Append host tables onto p.root after sync_tables (same order as serial prep).
                    if b.memory {
                        self.memory_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?;
                    } else if pod.needs_heap {
                        let h = match heaps.0.clone() {
                            Some(h) => h,
                            None => self.host_heap()?,
                        };
                        self.write_pairs_cached(&h, cache.as_deref_mut())?;
                        p.heap = Some(h);
                    }
                    if b.view_addresses {
                        self.view_address_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?;
                    }
                    if b.sampler_words {
                        self.sampler_word_args(heaps.1.as_ref(), p, bufs, cache.as_deref_mut())?;
                    }
                    if b.atomic_locks {
                        self.lock_word_args(p, bufs, cache.as_deref_mut())?;
                    }
                } else if pod.needs_heap {
                    let h = heaps
                        .0
                        .clone()
                        .ok_or_else(|| String::from("parallel prep needs a bound resource heap"))?;
                    self.write_pairs_cached(&h, cache.as_deref_mut())?;
                    p.heap = Some(h);
                }
                let (s0, s1) = pod.ranges_span;
                ranges.extend_from_slice(&slab.ranges[s0 as usize..s1 as usize]);
                p.heap_ranges = (range_start, ranges.len());
                let _ = pass_slabs;
            }
            Cmd::Draw {
                root,
                binding,
                heaps,
                vertex,
                index,
                call,
                targets,
                indirect,
                count,
                ..
            } => {
                if let Some(a) = indirect {
                    p.indirect = Some(self.resolve_or_alias(*a, indirect_size(cmd))?);
                }
                if let Some((a, index)) = count {
                    #[cfg(target_os = "macos")]
                    let _t = Timer::new(Metric::PrepResolve);
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                if self.any_trace_on || super::descriptor_trace::on() {
                    if !vertex.is_empty() {
                        {
                            #[cfg(target_os = "macos")]
                            let _t = Timer::new(Metric::PrepTrace);
                            self.trace_draw(root, binding.as_deref(), false);
                        }
                    }
                    super::descriptor_trace::heap_reads(
                        heaps.0.as_ref().map(|h| h.start),
                        binding.as_deref(),
                    );
                    self.trace_root_span(root, binding.as_deref(), &[0; 3]);
                    self.trace_content(root, vertex, call, binding.as_deref(), targets);
                }
                {
                    #[cfg(target_os = "macos")]
                    let _t = Timer::new(Metric::PrepRemirror);
                    check.sync_tables(self, root, binding.as_deref());
                }
                if Self::needs_typed_materialize(root, binding.as_deref(), heaps.0.as_ref()) {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers_inner(root, binding.as_deref(), heaps.0.as_ref());
                }
                if self.parallel_fill_stale(&scratch.fill_deps) {
                    return Ok(false);
                }
                copy_root(&mut p.root, pod.root_span);
                p.untracked_resources = pod.untracked_resources;
                p.untracked_writes = pod.untracked_writes;
                p.heap_all_stages = pod.heap_all_stages;
                p.heap_all_writes = pod.heap_all_writes;
                p.heap_ranges_complete = pod.heap_ranges_complete;
                let (c0, c1) = pod.cbv_span;
                root_cbv_reads.extend_from_slice(&slab.cbv_reads[c0 as usize..c1 as usize]);
                if let Some(b) = binding.as_deref() {
                    // Serial order: VS views → memory → view_addr → sampler → locks → PS…
                    self.push_parallel_buf_keys(
                        &slab.buf_keys[pod.keys_span.0 as usize..pod.keys_span.1 as usize],
                        scratch.fill_deps.memory,
                        heaps,
                        p,
                        bufs,
                        &mut cache,
                    )?;
                    if b.memory {
                        self.memory_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?;
                    }
                    if b.view_addresses {
                        self.view_address_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?;
                    }
                    if b.sampler_words {
                        self.sampler_word_args(heaps.1.as_ref(), p, bufs, cache.as_deref_mut())?;
                    }
                    if b.atomic_locks {
                        self.lock_word_args(p, bufs, cache.as_deref_mut())?;
                    }
                    if let Some(ps) = &b.ps {
                        let vs_args = std::mem::replace(&mut p.root, pass_slabs.take_root());
                        copy_root(&mut p.root, pod.ps_root_span);
                        self.push_parallel_buf_keys(
                            &slab.buf_keys[pod.resolved_span.0 as usize..pod.resolved_span.1 as usize],
                            scratch.fill_deps.memory,
                            heaps,
                            p,
                            bufs,
                            &mut cache,
                        )?;
                        if ps.memory {
                            self.memory_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?;
                        }
                        if ps.view_addresses {
                            self.view_address_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?;
                        }
                        if ps.sampler_words {
                            self.sampler_word_args(heaps.1.as_ref(), p, bufs, cache.as_deref_mut())?;
                        }
                        if ps.atomic_locks {
                            self.lock_word_args(p, bufs, cache.as_deref_mut())?;
                        }
                        p.ps_root = Some(std::mem::replace(&mut p.root, vs_args));
                    } else {
                        p.ps_root = None;
                        self.push_parallel_buf_keys(
                            &slab.buf_keys[pod.resolved_span.0 as usize..pod.resolved_span.1 as usize],
                            scratch.fill_deps.memory,
                            heaps,
                            p,
                            bufs,
                            &mut cache,
                        )?;
                    }
                    if pod.needs_heap && p.heap.is_none() {
                        let h = match heaps.0.clone() {
                            Some(h) => h,
                            None => self.host_heap()?,
                        };
                        p.heap = Some(h);
                    }
                    // Draw write_pairs runs after VS/PS args even if VS/MS used memory, since PS may add root-view pairs.
                    if let Some(h) = p.heap.as_ref() {
                        self.write_pairs_cached(h, cache.as_deref_mut())?;
                    }
                } else if pod.needs_heap {
                    p.ps_root = None;
                    let h = heaps
                        .0
                        .clone()
                        .ok_or_else(|| String::from("parallel prep needs a bound resource heap"))?;
                    self.write_pairs_cached(&h, cache.as_deref_mut())?;
                    p.heap = Some(h);
                } else {
                    p.ps_root = None;
                }
                if !matches!(call, DrawCall::Mesh { .. }) {
                    let has_index = matches!(call, DrawCall::Indexed { .. }) && index.is_some();
                    if !vertex.is_empty() || has_index {
                        let vb_mem_gen = self.memory.generation();
                        let vb_replaced = self.spans_replaced.get();
                        for &(slot, address, size) in vertex {
                            let (buffer, ptr) = self.resolve_span_cached_at(
                                address,
                                size,
                                vb_mem_gen,
                                vb_replaced,
                                &mut cache,
                            )?;
                            vertex_slab.push((slot, buffer, ptr));
                        }
                        if has_index
                            && let Some((a, size, _)) = index
                        {
                            p.index = Some(self.resolve_span_cached_at(
                                *a,
                                *size,
                                vb_mem_gen,
                                vb_replaced,
                                &mut cache,
                            )?);
                        }
                    }
                }
                let (s0, s1) = pod.ranges_span;
                ranges.extend_from_slice(&slab.ranges[s0 as usize..s1 as usize]);
                p.heap_ranges = (range_start, ranges.len());
            }
            _ => return Err(String::from("parallel prep commit on non draw/dispatch").into()),
        }
        Ok(true)
    }

    #[cfg(target_os = "macos")]
    fn parallel_prep_verify_snap(
        p: &Prep<B>,
        prep_arena: &arena::PrepArena<B>,
        bufs_start: usize,
        vertex_start: usize,
        cbv_start: usize,
    ) -> ParallelPrepVerifySnap {
        ParallelPrepVerifySnap {
            root: p.root.0.clone(),
            ps_root: p.ps_root.as_ref().map(|r| r.0.clone()),
            buf_ptrs: prep_arena.prep_bufs[bufs_start..]
                .iter()
                .map(|b| Rc::as_ptr(b) as usize)
                .collect(),
            vertex: prep_arena.prep_vertex[vertex_start..]
                .iter()
                .map(|(slot, buf, ptr)| (*slot, Rc::as_ptr(buf) as usize, *ptr as usize))
                .collect(),
            index: p
                .index
                .as_ref()
                .map(|(b, ptr)| (Rc::as_ptr(b) as usize, *ptr as usize)),
            indirect: p
                .indirect
                .as_ref()
                .map(|(b, ptr)| (Rc::as_ptr(b) as usize, *ptr as usize)),
            count: p
                .count
                .as_ref()
                .map(|(b, ptr, idx)| (Rc::as_ptr(b) as usize, *ptr as usize, *idx)),
            heap_ptr: p.heap.as_ref().map(|h| Rc::as_ptr(h) as usize),
            heap_ranges: prep_arena.heap_ranges[p.heap_ranges.0..p.heap_ranges.1].to_vec(),
            heap_all_stages: p.heap_all_stages,
            heap_all_writes: p.heap_all_writes,
            untracked_resources: p.untracked_resources,
            untracked_writes: p.untracked_writes,
            root_cbv_reads: prep_arena.root_cbv_reads[cbv_start..].to_vec(),
        }
    }

    #[cfg(target_os = "macos")]
    fn parallel_prep_verify_log_diffs(kind: &str, parallel: &ParallelPrepVerifySnap, serial: &ParallelPrepVerifySnap) {
        static REMAINING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(10);
        let mut fields = Vec::new();
        if parallel.root != serial.root {
            fields.push("root");
        }
        if parallel.ps_root != serial.ps_root {
            fields.push("ps_root");
        }
        if parallel.buf_ptrs != serial.buf_ptrs {
            fields.push("bufs");
        }
        if parallel.vertex != serial.vertex {
            fields.push("vertex");
        }
        if parallel.index != serial.index {
            fields.push("index");
        }
        if parallel.indirect != serial.indirect {
            fields.push("indirect");
        }
        if parallel.count != serial.count {
            fields.push("count");
        }
        if parallel.heap_ptr != serial.heap_ptr {
            fields.push("heap");
        }
        if parallel.heap_ranges != serial.heap_ranges {
            fields.push("heap_ranges");
        }
        if parallel.heap_all_stages != serial.heap_all_stages {
            fields.push("heap_all_stages");
        }
        if parallel.heap_all_writes != serial.heap_all_writes {
            fields.push("heap_all_writes");
        }
        if parallel.untracked_resources != serial.untracked_resources {
            fields.push("untracked_resources");
        }
        if parallel.untracked_writes != serial.untracked_writes {
            fields.push("untracked_writes");
        }
        if parallel.root_cbv_reads != serial.root_cbv_reads {
            fields.push("root_cbv_reads");
        }
        if fields.is_empty() {
            return;
        }
        let left = REMAINING.fetch_sub(1, Ordering::Relaxed);
        if left == 0 || left > 10 {
            REMAINING.store(0, Ordering::Relaxed);
            return;
        }
        tracing::warn!(cmd = kind, fields = ?fields, "BAREMETAL_PARALLEL_PREP=verify mismatch");
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_draw_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        heaps: &(Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>),
        quad_sample_mask: Option<u8>,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        root_cbv_reads: &mut Vec<(u64, u64)>,
        pass_slabs: &mut arena::PassSlabs,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), String> {
        {
            #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTranslated);
            self.translated_args(root, b, heaps.0.as_ref(), [u32::MAX; 3], None, p, bufs, root_cbv_reads, cache.as_deref_mut())?;
        }
        if b.memory {
            { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepMemory); self.memory_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?; }
        }
        if b.view_addresses {
            { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepViewAddr); self.view_address_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?; }
        }
        if b.sampler_words {
            self.sampler_word_args(heaps.1.as_ref(), p, bufs, cache.as_deref_mut())?;
        }
        if b.atomic_locks {
            { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepLocks); self.lock_word_args(p, bufs, cache.as_deref_mut())?; }
        }
        if let Some(ps) = &b.ps {
            let vs_args = std::mem::replace(&mut p.root, pass_slabs.take_root());
            {
                #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTranslated);
                self.translated_args(
                    root, ps, heaps.0.as_ref(), [u32::MAX; 3], quad_sample_mask, p, bufs, root_cbv_reads, cache.as_deref_mut(),
                )?;
            }
            if ps.memory {
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepMemory); self.memory_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?; }
            }
            if ps.view_addresses {
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepViewAddr); self.view_address_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?; }
            }
            if ps.sampler_words {
                self.sampler_word_args(heaps.1.as_ref(), p, bufs, cache.as_deref_mut())?;
            }
            if ps.atomic_locks {
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepLocks); self.lock_word_args(p, bufs, cache.as_deref_mut())?; }
            }
            p.ps_root = Some(std::mem::replace(&mut p.root, vs_args));
        }
        if let Some(h) = p.heap.as_ref() {
            { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepPairs); self.write_pairs_cached(h, cache.as_deref_mut())?; }
        }
        Ok(())
    }

    fn prep(
        &self,
        cmd: &Cmd<B>,
        prep_arena: &mut arena::PrepArena<B>,
        pass_slabs: &mut arena::PassSlabs,
        check: &mut descriptor_batch::Check,
    ) -> Result<Prep<B>, PrepError> {
        self.prep_with_pod(cmd, prep_arena, pass_slabs, check, None, None)
    }

    fn prep_with_pod(
        &self,
        cmd: &Cmd<B>,
        prep_arena: &mut arena::PrepArena<B>,
        pass_slabs: &mut arena::PassSlabs,
        check: &mut descriptor_batch::Check,
        #[cfg(target_os = "macos")] parallel: Option<(
            &arena::ParallelPrepScratch<B>,
            arena::ParallelPrepPod,
        )>,
        #[cfg(not(target_os = "macos"))] parallel: Option<&()>,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<Prep<B>, PrepError> {
        let bufs_start = prep_arena.prep_bufs.len();
        let vertex_start = prep_arena.prep_vertex.len();
        let blit_start = prep_arena.prep_blit.len();
        let range_start = prep_arena.heap_ranges.len();
        let cbv_start = prep_arena.root_cbv_reads.len();
        let needs_root = matches!(cmd, Cmd::Dispatch { .. } | Cmd::Draw { .. });
        let mut p = Prep {
            root: if needs_root { pass_slabs.take_root() } else { RootArgs::default() },
            ps_root: None,
            bufs: (bufs_start, bufs_start),
            vertex: (vertex_start, vertex_start),
            index: None,
            blit: (blit_start, blit_start),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (range_start, range_start),
            heap_ranges_complete: true,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: (cbv_start, cbv_start),
        };
        let res = {
            #[cfg(target_os = "macos")]
            {
                if let Some((scratch, pod)) = parallel.filter(|(_, p)| p.is_parallel()) {
                    if parallel_prep_verify() {
                        // Run parallel first, snapshot, roll back, then commit serial (keeps the run clean).
                        let parallel_res = self.prep_commit_parallel(
                            cmd,
                            &pod,
                            scratch,
                            &mut p,
                            prep_arena,
                            pass_slabs,
                            check,
                            range_start,
                            cache.as_deref_mut(),
                        );
                        let parallel_snap = if matches!(parallel_res, Ok(true)) {
                            Some(Self::parallel_prep_verify_snap(
                                &p,
                                prep_arena,
                                bufs_start,
                                vertex_start,
                                cbv_start,
                            ))
                        } else {
                            None
                        };
                        prep_arena.rollback_prep(
                            bufs_start,
                            vertex_start,
                            blit_start,
                            range_start,
                            cbv_start,
                        );
                        if let Some(ps) = p.ps_root.take() {
                            pass_slabs.recycle_root(ps);
                        }
                        pass_slabs.recycle_root(std::mem::take(&mut p.root));
                        p = Prep {
                            root: if needs_root {
                                pass_slabs.take_root()
                            } else {
                                RootArgs::default()
                            },
                            ps_root: None,
                            bufs: (bufs_start, bufs_start),
                            vertex: (vertex_start, vertex_start),
                            index: None,
                            blit: (blit_start, blit_start),
                            indirect: None,
                            count: None,
                            heap: None,
                            heap_all_stages: 0,
                            heap_all_writes: false,
                            heap_ranges: (range_start, range_start),
                            heap_ranges_complete: true,
                            untracked_resources: false,
                            untracked_writes: false,
                            root_cbv_reads: (cbv_start, cbv_start),
                        };
                        let serial_res = self.prep_into(
                            cmd,
                            &mut p,
                            prep_arena,
                            pass_slabs,
                            check,
                            range_start,
                            cache.as_deref_mut(),
                        );
                        if let (Some(par), Ok(())) = (parallel_snap, &serial_res) {
                            let serial_snap = Self::parallel_prep_verify_snap(
                                &p,
                                prep_arena,
                                bufs_start,
                                vertex_start,
                                cbv_start,
                            );
                            let kind = match cmd {
                                Cmd::Dispatch { .. } => "Dispatch",
                                Cmd::Draw { .. } => "Draw",
                                _ => "Other",
                            };
                            Self::parallel_prep_verify_log_diffs(kind, &par, &serial_snap);
                        }
                        serial_res
                    } else {
                        match self.prep_commit_parallel(
                            cmd,
                            &pod,
                            scratch,
                            &mut p,
                            prep_arena,
                            pass_slabs,
                            check,
                            range_start,
                            cache.as_deref_mut(),
                        ) {
                            Ok(true) => Ok(()),
                            Ok(false) => {
                                p.indirect = None;
                                p.count = None;
                                self.prep_into(
                                    cmd,
                                    &mut p,
                                    prep_arena,
                                    pass_slabs,
                                    check,
                                    range_start,
                                    cache.as_deref_mut(),
                                )
                            }
                            Err(e) => Err(e),
                        }
                    }
                } else {
                    self.prep_into(cmd, &mut p, prep_arena, pass_slabs, check, range_start, cache.as_deref_mut())
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = parallel;
                self.prep_into(cmd, &mut p, prep_arena, pass_slabs, check, range_start, cache.as_deref_mut())
            }
        };
        match res {
            Ok(()) => {
                p.bufs = (bufs_start, prep_arena.prep_bufs.len());
                p.vertex = (vertex_start, prep_arena.prep_vertex.len());
                p.blit = (blit_start, prep_arena.prep_blit.len());
                p.root_cbv_reads = (cbv_start, prep_arena.root_cbv_reads.len());
                Ok(p)
            }
            Err(e) => {
                prep_arena.rollback_prep(bufs_start, vertex_start, blit_start, range_start, cbv_start);
                pass_slabs.recycle_root(p.root);
                if let Some(ps_root) = p.ps_root {
                    pass_slabs.recycle_root(ps_root);
                }
                Err(e)
            }
        }
    }

    fn prep_into(
        &self,
        cmd: &Cmd<B>,
        p: &mut Prep<B>,
        prep_arena: &mut arena::PrepArena<B>,
        pass_slabs: &mut arena::PassSlabs,
        check: &mut descriptor_batch::Check,
        range_start: usize,
        mut cache: Option<&mut SubArgCache<B>>,
    ) -> Result<(), PrepError> {
        let bufs = &mut prep_arena.prep_bufs;
        let vertex_slab = &mut prep_arena.prep_vertex;
        let blit_slab = &mut prep_arena.prep_blit;
        let ranges = &mut prep_arena.heap_ranges;
        let root_cbv_reads = &mut prep_arena.root_cbv_reads;
        if self.release_generation.get() != self.memory.generation() {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepForget);
            self.forget_released();
        }
        match cmd {
            Cmd::Dispatch {
                root,
                pso,
                heaps,
                groups,
                threads,
                indirect,
                count,
                ..
            } => {
                if let Some(a) = indirect {
                    { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepResolve); p.indirect = Some(self.resolve_or_alias(*a, 12)?); }
                }
                if let Some((a, index)) = count {
                    #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepResolve);
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                tracing::debug!(?groups, "dispatch");
                if self.any_trace_on || super::descriptor_trace::on() {
                    if env_set!("BAREMETAL_TRACE_TARGETS") {
                        static G: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if G.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                            tracing::info!(?groups, threads = ?pso.threads, "dispatch");
                        }
                    }
                    { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTrace); self.trace_draw(root, pso.binding.as_ref(), true); }
                    { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTrace); self.trace_root_span(root, pso.binding.as_ref(), groups); }
                    super::descriptor_trace::heap_reads(heaps.0.as_ref().map(|h| h.start), pso.binding.as_ref());
                }
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRemirror); check.sync_tables(self, root, pso.binding.as_ref()); }
                if Self::needs_typed_materialize(root, pso.binding.as_ref(), heaps.0.as_ref()) {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers_inner(root, pso.binding.as_ref(), heaps.0.as_ref());
                }
                #[cfg(target_os = "macos")]
                let args_timer = Timer::new(Metric::Args);
                match &pso.binding {
                Some(b) => {
                    {
                        #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTranslated);
                        self.translated_args(root, b, heaps.0.as_ref(), *threads, None, p, bufs, root_cbv_reads, cache.as_deref_mut())?;
                    }
                    if b.memory {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepMemory); self.memory_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?; }
                    } else if let Some(h) = p.heap.as_ref() {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepPairs); self.write_pairs_cached(h, cache.as_deref_mut())?; }
                    }
                    if b.view_addresses {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepViewAddr); self.view_address_args(heaps.0.as_ref(), p, bufs, cache.as_deref_mut())?; }
                    }
                    if b.sampler_words {
                        self.sampler_word_args(heaps.1.as_ref(), p, bufs, cache.as_deref_mut())?;
                    }
                    if b.atomic_locks {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepLocks); self.lock_word_args(p, bufs, cache.as_deref_mut())?; }
                    }
                    #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRanges);
                    push_stage_heap_ranges(
                        &b.heap_access,
                        false,
                        root,
                        heaps.0.as_ref(),
                        p,
                        range_start,
                        ranges,
                    );
                    p.heap_ranges = (range_start, ranges.len());
                }
                None => {
                    { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRootArgs); self.root_args(root, p, bufs)?; }
                    p.heap_all_stages = STAGE_FIRST;
                    p.heap_all_writes = true;
                }
            }
                #[cfg(target_os = "macos")]
                drop(args_timer);
            },
            Cmd::Draw {
                root,
                binding,
                heaps,
                vertex,
                index,
                call,
                targets,
                indirect,
                count,
                state,
                ..
            } => {
                if let Some(a) = indirect {
                    p.indirect = Some(self.resolve_or_alias(*a, indirect_size(cmd))?);
                }
                if let Some((a, index)) = count {
                    #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepResolve);
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                if self.any_trace_on || super::descriptor_trace::on() {
                    if !vertex.is_empty() {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTrace); self.trace_draw(root, binding.as_deref(), false); }
                    }
                    super::descriptor_trace::heap_reads(heaps.0.as_ref().map(|h| h.start), binding.as_deref());
                    self.trace_root_span(root, binding.as_deref(), &[0; 3]);
                    self.trace_content(root, vertex, call, binding.as_deref(), targets);
                }
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRemirror); check.sync_tables(self, root, binding.as_deref()); }
                if Self::needs_typed_materialize(root, binding.as_deref(), heaps.0.as_ref()) {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers_inner(root, binding.as_deref(), heaps.0.as_ref());
                }
                #[cfg(target_os = "macos")]
                let args_timer = Timer::new(Metric::Args);
                match binding {
                    Some(b) => self.bind_draw_args(
                        root,
                        b,
                        heaps,
                        state.quad_sample_mask,
                        p,
                        bufs,
                        root_cbv_reads,
                        pass_slabs,
                        cache.as_deref_mut(),
                    )?,
                    None => { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRootArgs); self.root_args(root, p, bufs)?; }
                }
                if !matches!(call, DrawCall::Mesh { .. }) {
                    for &(slot, address, size) in vertex {
                        #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepResolve);
                        let (buffer, ptr) = self.resolve_span_cached(address, size, &mut cache)?;
                        vertex_slab.push((slot, buffer, ptr));
                    }
                    if matches!(call, DrawCall::Indexed { .. })
                        && let Some((a, size, _)) = index
                    {
                        #[cfg(target_os = "macos")]
                        let _t = Timer::new(Metric::PrepResolve);
                        p.index = Some(self.resolve_span_cached(*a, *size, &mut cache)?);
                    }
                }
                match binding {
                    Some(b) => {
                        #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRanges);
                        push_stage_heap_ranges(
                            &b.heap_access,
                            false,
                            root,
                            heaps.0.as_ref(),
                            p,
                            range_start,
                            ranges,
                        );
                        if let Some(ps_access) = b
                            .ps_heap_access
                            .as_ref()
                            .or_else(|| b.ps.as_ref().map(|ps| &ps.heap_access))
                        {
                            #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRanges);
                            push_stage_heap_ranges(
                                ps_access,
                                true,
                                root,
                                heaps.0.as_ref(),
                                p,
                                range_start,
                                ranges,
                            );
                        }
                        p.heap_ranges = (range_start, ranges.len());
                    }
                    None => {
                        p.heap_all_stages = STAGE_FIRST | STAGE_FRAGMENT;
                        p.heap_all_writes = true;
                    }
                }
                #[cfg(target_os = "macos")]
                drop(args_timer);
            }
            Cmd::Copy { dst, src, len } => {
                blit_slab.push(self.resolve_or_alias(*src, *len as u64)?);
                blit_slab.push(self.resolve_or_alias(*dst, *len as u64)?);
            }
            Cmd::Fill { dst, len, .. } => {
                let r = self.resolve_or_alias(*dst, *len as u64)?;
                if self.backend.traces_fills() {
                    self.backend.note_fill(r.1, self.describe_title(*dst, *len));
                }
                blit_slab.push(r);
            }
            Cmd::CopyBufferToTexture { src, len, .. } => {
                blit_slab.push(self.resolve_or_alias(*src, *len as u64)?);
            }
            Cmd::CopyTextureToBuffer { dst, len, .. } => {
                blit_slab.push(self.resolve_or_alias(*dst, *len as u64)?);
            }
            #[cfg(target_os = "macos")]
            Cmd::Ambient { .. } | Cmd::Upscale { .. } => {}
            Cmd::CopyTexture { .. }
            | Cmd::Clear { .. }
            | Cmd::Barrier
            | Cmd::BufferBarrier
            | Cmd::BufferBarrierTargeted { .. }
            | Cmd::NonComputeBarrier => {}
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn submit_arena_slab_allocs(&self) -> u64 {
        self.submit_arena.borrow().slab_allocs()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn drain_texture_gpu_writes(&self) {
        self.texture_gpu_writes.borrow_mut().drain(|mark| self.backend.work_done(mark));
    }

    /// `ExecuteCommandLists` plus the queue's waits and signals: resolve every title address, group
    /// the commands into compute, render and blit passes in order, and queue them. Never waits.
    pub fn execute(
        &self,
        queue: &B::Queue,
        lists: &[&NativeList<B>],
        waits: &[(&Rc<B::Fence>, u64)],
        signals: &[(&B::Fence, u64)],
    ) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        let _execute = Timer::counted(Metric::Execute, Metric::Executes);
        let _counted = super::descriptor_trace::Submission;
        self.submissions.set(self.submissions.get() + 1);
        self.pay_held_fills();
        self.refresh_spans();
        self.flush_twin_remirror();
        #[cfg(target_os = "macos")]
        let released = Timer::new(Metric::Released);
        // Pools released since the last look are held from here (`forget_released`).
        self.forget_released();
        self.refresh_pending_own();
        #[cfg(target_os = "macos")]
        drop(released);
        // `BAREMETAL_SUBMIT_TIMING=1`: this submission's CPU time, entry to commit, split into
        // prep (everything before encoding: page following and per-command preparation) and
        // encode+commit (#461).
        let timing = env_set!("BAREMETAL_SUBMIT_TIMING");
        let t0 = timing.then(std::time::Instant::now);
        if self.followed.get() != self.memory.generation() {
            #[cfg(target_os = "macos")]
            let _follow = Timer::new(Metric::Follow);
            self.follow_title_pages();
        }
        #[cfg(target_os = "macos")]
        let released = Timer::new(Metric::Released);
        self.let_go_of_pools();
        #[cfg(target_os = "macos")]
        drop(released);
        let _tables = self.clean_tables.begin(self.table_clean);
        self.prep_scope.set(self.prep_scope.get() + 1);
        // Like deferred mirrors, take the direct writes before preparing command snapshots.
        #[cfg(target_os = "macos")]
        self.claim_queued_guest_views();
        // A draw or dispatch that reads a root parameter the title never set is dropped by itself:
        // refusing the whole piece for it also dropped the piece's value writes, and a queue that
        // waits for one of those then holds everything behind it for good. (What the console
        // gives a shader in a root slot the title set nothing in is not known. Slot 255 is not
        // one: it is the translator's view-stride table, which `translated_args` binds.) Any
        // other error drops its command alone too.
        let mut sub_args = SubArgCache::<B>::default();
        // A dropped command still ends the pass it would have ended: the commands either side of it
        // that it kept apart stay in two passes (`cut`), so the backend still orders their
        // accesses to pool buffers. `BAREMETAL_TRACE_TARGETS=1` warns at the first drop of each kind.
        // `BAREMETAL_PASS_TIMING_BY_PROGRAM=1` (diagnostics, with `BAREMETAL_PASS_TIMING=1`): a
        // compute pass ends where the program changes, so the timing ranks programs, not passes.
        let by_program = env_set!("BAREMETAL_PASS_TIMING_BY_PROGRAM");
        // `BAREMETAL_MERGE_SAME_TARGETS=1` (#745 C1.2): draws on the same texture levels through
        // two view objects of the title's (two descriptors of one target) share a pass too.
        let merge_views = baremetal_core::switch_on!(baremetal_core::switches::MERGE_SAME_TARGETS);
        let same_texels = |x: &Targets<B>, y: &Targets<B>| {
            x.same_by(y, |a, b| Rc::ptr_eq(a, b) || self.backend.same_attachment(a, b))
        };
        let same = |a: &Cmd<B>, b: &Cmd<B>| match (a, b) {
            (Cmd::Dispatch { pso: x, .. }, Cmd::Dispatch { pso: y, .. }) => !by_program || Rc::ptr_eq(x, y),
            (
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::CopyTexture { .. }
                | Cmd::CopyBufferToTexture { .. }
                | Cmd::CopyTextureToBuffer { .. },
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::CopyTexture { .. }
                | Cmd::CopyBufferToTexture { .. }
                | Cmd::CopyTextureToBuffer { .. },
            ) => true,
            (Cmd::Draw { targets: x, .. }, Cmd::Draw { targets: y, .. }) => {
                x.same(y) || (merge_views && same_texels(x, y))
            }
            _ => false,
        };
        let trace = env_set!("BAREMETAL_TRACE_TARGETS");
        struct RestoreArena<'a, B: DescriptorBackend> {
            host: &'a RefCell<arena::SubmitArena<B>>,
            arena: Option<arena::SubmitArena<B>>,
        }
        impl<B: DescriptorBackend> Drop for RestoreArena<'_, B> {
            fn drop(&mut self) {
                if let Some(arena) = self.arena.take() {
                    #[cfg(target_os = "macos")]
                    match try_retire_submit_arena_offlock(arena) {
                        Ok(spare) => {
                            *self.host.borrow_mut() = spare;
                        }
                        Err(mut arena) => {
                            arena.clear();
                            *self.host.borrow_mut() = arena;
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        let mut arena = arena;
                        arena.clear();
                        *self.host.borrow_mut() = arena;
                    }
                }
            }
        }
        let mut restore = RestoreArena {
            host: &self.submit_arena,
            arena: Some(self.submit_arena.take()),
        };
        let arena = restore.arena.as_mut().expect("taken above");
        let caps_before = arena.snapshot_caps();
        let mut cmds: Vec<&Cmd<B>> = arena.pass.cmds.take_as();
        let mut pending_barrier = PendingBarrierState::new();
        let mut cmd_target_ranges: Vec<(usize, u32, u32)> = Vec::new();
        let mut cmd_target_intervals: Vec<(u64, u64)> = Vec::new();
        let mut dropped: Vec<&Cmd<B>> = arena.pass.dropped.take_as();
        #[cfg(target_os = "macos")]
        let prep = Timer::new(Metric::Prep);
        let mut batch_check = self.batch_tables(lists);
        // The pass trace (`glue::pass_note`): its lines in queue order. Only lists recorded while
        // its window was open hold notes.
        let noted = lists.iter().any(|l| !l.notes.is_empty());
        let exec = if noted {
            static EXEC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            EXEC.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        } else {
            0
        };
        if noted {
            for (li, l) in lists.iter().enumerate() {
                for (ci, note) in &l.notes {
                    eprintln!("PASS exec={exec} q={queue:p} li={li} ci={ci} {note}");
                }
            }
        }
        let (per_list_value_fills, trailing_value_fills) =
            super::value_writes::partition_value_writes(lists);
        #[cfg(target_os = "macos")]
        let parallel_ok = {
            let scratch = &mut arena.parallel_prep;
            scratch.clear();
            if parallel_prep_enabled() {
                for (li, l) in lists.iter().enumerate() {
                    for c in l
                        .cmds
                        .iter()
                        .chain(per_list_value_fills.get(li).into_iter().flatten())
                    {
                        if c.is_barrier() {
                            continue;
                        }
                        let no_target = match c {
                            Cmd::Draw { targets, pso, .. } => {
                                targets.color.is_empty()
                                    && targets.depth.is_none()
                                    && !self.backend.render_pipeline_targetless(pso)
                            }
                            Cmd::Clear { color, depth, .. } => color.is_none() && depth.is_none(),
                            _ => false,
                        };
                        if no_target {
                            continue;
                        }
                        scratch.candidates.push(c as *const Cmd<B> as *const ());
                    }
                }
                for c in &trailing_value_fills {
                    scratch.candidates.push(c as *const Cmd<B> as *const ());
                }
                self.try_parallel_prep(scratch)
            } else {
                false
            }
        };
        #[cfg(target_os = "macos")]
        let mut prep_pod_i = 0usize;
        arena.cmd_discards.clear();
        for (li, l) in lists.iter().enumerate() {
            static BOUNDARY_FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if li > 0 && !*BOUNDARY_FREE.get_or_init(|| baremetal_core::switches::LIST_BOUNDARY_FREE.on()) {
                pending_barrier.note_kind(BarrierBefore::Required);
            }
            arena.discarded.clear();
            let mut discard_i = 0usize;
            let mut aliasing_i = 0usize;
            for (ci, c) in l
                .cmds
                .iter()
                .chain(per_list_value_fills.get(li).into_iter().flatten())
                .enumerate()
            {
            while discard_i < l.discard_marks.len() && l.discard_marks[discard_i].0 <= ci {
                let tex = l.discard_marks[discard_i].1.clone();
                arena.discarded.retain(|d| !Rc::ptr_eq(d, &tex));
                arena.discarded.push(tex);
                discard_i += 1;
            }
            while aliasing_i < l.aliasing_barriers.len() && l.aliasing_barriers[aliasing_i] <= ci {
                pending_barrier.note_kind(BarrierBefore::Aliasing);
                aliasing_i += 1;
            }
            match c {
                Cmd::Barrier => {
                    let _ = c.submit_barrier_kind();
                    pending_barrier.note_kind(BarrierBefore::Title);
                    continue;
                }
                Cmd::BufferBarrier => {
                    let _ = c.submit_barrier_kind();
                    pending_barrier.note_kind(BarrierBefore::TitleBuffers);
                    continue;
                }
                Cmd::BufferBarrierTargeted { targets, count } => {
                    let _ = c.submit_barrier_kind();
                    let raw = &targets[..(*count as usize).min(targets.len())];
                    let mut gpu_targets =
                        [(0u64, 0u64); crate::native::list::MAX_BUFFER_BARRIER_TARGETS];
                    let mut gpu_count = 0usize;
                    let mut all_resolved = !raw.is_empty();
                    for &(gs, ge) in raw {
                        match self.resolve_barrier_target_gpu_interval(gs, ge) {
                            Some(interval) if gpu_count < gpu_targets.len() => {
                                gpu_targets[gpu_count] = interval;
                                gpu_count += 1;
                            }
                            _ => {
                                all_resolved = false;
                                break;
                            }
                        }
                    }
                    if all_resolved {
                        pending_barrier.note_targeted_buffers(&gpu_targets[..gpu_count]);
                    } else {
                        pending_barrier.note_kind(BarrierBefore::TitleBuffers);
                    }
                    continue;
                }
                Cmd::NonComputeBarrier => {
                    #[cfg(target_os = "macos")]
                    frame_time::count(Metric::BarrierMarkersSubmitted, 1);
                    pending_barrier.note_non_compute();
                    continue;
                }
                _ => {}
            }
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::Cmds, 1);
            // A draw or clear left with no target (the title's targets have formats the host does
            // not represent, so none was realized) cannot open a render pass: Metal gives no
            // encoder for the pass its pipeline was made for, and that refused the whole piece.
            // A draw of a pipeline the title made for no target is another matter: it writes
            // through unordered access views (the lighting rasterizes its light volumes into the
            // light masks so) and runs in a pass without attachments where the backend has them.
            let no_target = match c {
                Cmd::Draw { targets, pso, .. } => {
                    targets.color.is_empty() && targets.depth.is_none() && !self.backend.render_pipeline_targetless(pso)
                }
                Cmd::Clear { color, depth, .. } => color.is_none() && depth.is_none(),
                _ => false,
            };
            if no_target {
                self.no_targets.set(self.no_targets.get() + 1);
                static ONCE: std::sync::Once = std::sync::Once::new();
                if trace {
                    ONCE.call_once(|| {
                        tracing::warn!("native host drops work: a draw or clear with no render target the host represents (first time)");
                    });
                }
                dropped.push(c);
                continue;
            }
            // Reported from this one preparation: preparing again for the trace would mirror tables
            // and write view pairs twice.
            let prepared = {
                #[cfg(target_os = "macos")] let _kind = Timer::counted(
                    match c {
                        Cmd::Dispatch { .. } => Metric::PrepDispatch,
                        Cmd::Draw { .. } => Metric::PrepDraw,
                        _ => Metric::PrepOtherCmd,
                    },
                    match c {
                        Cmd::Dispatch { .. } => Metric::PrepDispatches,
                        Cmd::Draw { .. } => Metric::PrepDraws,
                        _ => Metric::PrepOthers,
                    },
                );
                #[cfg(target_os = "macos")]
                let parallel = {
                    let pod = parallel_ok
                        .then(|| arena.parallel_prep.pods.get(prep_pod_i).copied())
                        .flatten();
                    prep_pod_i += 1;
                    pod.map(|p| (&arena.parallel_prep, p))
                };
                #[cfg(not(target_os = "macos"))]
                let parallel = None;
                self.prep_with_pod(c, &mut arena.prep, &mut arena.pass, &mut batch_check, parallel, Some(&mut sub_args))
            };
            #[cfg(target_os = "macos")]
            if noted {
                self.pass_at_submit(exec, &lists[li].notes, li, ci, c);
            }
            if noted && let Err(e) = &prepared {
                eprintln!("PASSFAIL exec={exec} li={li} ci={ci} err={e}");
            }
            match prepared {
                Ok(mut p) => {
                    // Only a dispatch that will run writes its views.
                    if let Cmd::Dispatch { root, pso, .. } = c {
                        #[cfg(target_os = "macos")]
                        let _note = Timer::new(Metric::NoteWritten);
                        self.note_written(root, pso.binding.as_ref());
                    }
                    let disc = if arena.discarded.is_empty() {
                        (0u8, false)
                    } else {
                        match c {
                            Cmd::Draw { targets, .. } => {
                                let mut color_mask = 0u8;
                                for (i, t) in targets.color.iter().enumerate() {
                                    if let Some(pos) = arena.discarded.iter().position(|d| Rc::ptr_eq(d, t)) {
                                        arena.discarded.swap_remove(pos);
                                        if i < 8 {
                                            color_mask |= 1u8 << i;
                                        }
                                    }
                                }
                                let depth = targets.depth.as_ref().is_some_and(|t| {
                                    if let Some(pos) = arena.discarded.iter().position(|d| Rc::ptr_eq(d, t)) {
                                        arena.discarded.swap_remove(pos);
                                        true
                                    } else {
                                        false
                                    }
                                });
                                (color_mask, depth)
                            }
                            Cmd::Clear { color, depth, .. } => {
                                if let Some((t, _)) = color {
                                    arena.discarded.retain(|d| !Rc::ptr_eq(d, t));
                                }
                                if let Some((t, _, _)) = depth {
                                    arena.discarded.retain(|d| !Rc::ptr_eq(d, t));
                                }
                                (0u8, false)
                            }
                            Cmd::CopyTexture { dst, .. } | Cmd::CopyBufferToTexture { dst, .. } => {
                                arena.discarded.retain(|d| !Rc::ptr_eq(d, dst));
                                (0u8, false)
                            }
                            _ => (0u8, false),
                        }
                    };
                    let cut_here = dropped.drain(..).any(|d| !same(d, c));
                    let mid_compute = matches!(c, Cmd::Dispatch { .. })
                        && !cut_here
                        && cmds.last().is_some_and(|prev| same(prev, c));
                    let (eff_barrier, eff_targets) = pending_barrier.take_for_cmd(mid_compute);
                    let cmd_idx = cmds.len();
                    arena.prep.cut.push(cut_here);
                    arena.prep.cmd_barriers.push(eff_barrier);
                    if let Some((buf, count)) = eff_targets
                        && matches!(c, Cmd::Dispatch { .. })
                        && let (Ok(s), Ok(e)) = (
                            u32::try_from(cmd_target_intervals.len()),
                            u32::try_from(cmd_target_intervals.len().saturating_add(count)),
                        )
                    {
                        cmd_target_intervals.extend_from_slice(&buf[..count]);
                        cmd_target_ranges.push((cmd_idx, s, e));
                    }
                    arena.cmd_discards.push(disc);
                    let prep_idx = arena.prep.preps.len();
                    let has_count = p.count.is_some();
                    cmds.push(c);
                    arena.prep.slots.push(PrepSlot::base(prep_idx));
                    let p_root = std::mem::take(&mut p.root);
                    let p_ps_root = p.ps_root.take();
                    arena.prep.prep_roots.push(p_root);
                    arena.prep.prep_ps_roots.push(p_ps_root);
                    arena.prep.preps.push(p);
                    arena.prep.prep_uses.push(1);
                    // The other records of an `ExecuteIndirect`: share the preparation by index,
                    // resolving only each record's own indirect address and count index (#11).
                    #[cfg(target_os = "macos")]
                    let more_timer = Timer::new(Metric::MoreRecords);
                    self.more_records(c, has_count, |entry| match entry {
                        Ok(record) => {
                            arena.prep.cut.push(false);
                            arena.prep.cmd_barriers.push(BarrierBefore::None);
                            arena.cmd_discards.push((0u8, false));
                            cmds.push(c);
                            arena.prep.slots.push(PrepSlot::record(prep_idx, record));
                            arena.prep.prep_uses[prep_idx] += 1;
                        }
                        Err(e) => {
                            self.unmapped.set(self.unmapped.get() + 1);
                            tracing::debug!(error = %e, "native host drops a record at unmapped title memory");
                        }
                    });
                    #[cfg(target_os = "macos")]
                    drop(more_timer);
                }
                Err(e)
                    if e.cause == Cause::NeverSet
                        && matches!(c, Cmd::Draw { .. } | Cmd::Dispatch { .. }) =>
                {
                    self.unset_roots.set(self.unset_roots.get() + 1);
                    // Logged without a switch (the first of each root parameter): such work was
                    // dropped for a whole run unseen (every shader that reads root parameter 255,
                    // the view-stride table, before the host had one).
                    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    if seen.len() < 16 && seen.insert(e.to_string()) {
                        tracing::warn!(error = %e, "native host drops work: a draw or dispatch that reads a root parameter the title never set (first time for this parameter; counted as dropped_unset_root in \"native draws so far\")");
                    }
                    drop(seen);
                    dropped.push(c);
                }
                // The GPU cannot reach that memory, so the command is not encoded (no GPU fault),
                // but the rest of the piece still runs: refusing it all dropped its valid
                // dispatches, copies and value writes too, and the title read their buffers stale.
                Err(e) if e.cause == Cause::NotMapped => {
                    self.unmapped.set(self.unmapped.get() + 1);
                    // Logged without a switch, as the refused piece was: each one at debug level.
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(error = %e, "native host drops work: a command names title memory outside every mapped pool (first time; each at debug level)");
                    });
                    tracing::debug!(error = %e, "native host drops a command at unmapped title memory");
                    if trace {
                        let kind = match c {
                            Cmd::Dispatch { .. } => "dispatch",
                            Cmd::Draw { .. } => "draw",
                            Cmd::Copy { .. } => "copy",
                            Cmd::Fill { .. } => "fill",
                            Cmd::CopyTexture { .. } => "texture copy",
                            Cmd::CopyBufferToTexture { .. } => "buffer to texture",
                            Cmd::CopyTextureToBuffer { .. } => "texture to buffer",
                            Cmd::Clear { .. } => "clear",
                            #[cfg(target_os = "macos")]
                            Cmd::Ambient { .. } => "ambient",
                            #[cfg(target_os = "macos")]
                            Cmd::Upscale { .. } => "upscale",
                            Cmd::Barrier
                            | Cmd::BufferBarrier
                            | Cmd::BufferBarrierTargeted { .. }
                            | Cmd::NonComputeBarrier => "barrier",
                        };
                        let mut kinds = self.unmapped_kinds.borrow_mut();
                        let key = format!("{kind}: {e}");
                        if kinds.len() < 512 || kinds.contains_key(&key) {
                            *kinds.entry(key).or_insert(0) += 1;
                        } else {
                            *kinds.entry("others".into()).or_insert(0) += 1;
                        }
                    }
                    lost_fill(c, &e);
                    dropped.push(c);
                }
                // Anything else the host cannot give one command (arguments that are not what the
                // shader reads, a heap without room for the view pairs, a buffer not made) drops
                // that command alone too: refusing the piece also dropped its value writes.
                Err(e) => {
                    self.failed.set(self.failed.get() + 1);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(error = %e, "native host drops work: a command the host could not prepare (first time; each at debug level)");
                    });
                    tracing::debug!(error = %e, "native host drops a command it could not prepare");
                    lost_fill(c, &e);
                    dropped.push(c);
                }
            }
            }
        }
        for c in &trailing_value_fills {
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::Cmds, 1);
            match self.prep(c, &mut arena.prep, &mut arena.pass, &mut batch_check) {
                Ok(mut p) => {
                    let cut_here = dropped.drain(..).any(|d| !same(d, c));
                    let (eff_barrier, _) = pending_barrier.take_for_cmd(false);
                    arena.prep.cut.push(cut_here);
                    arena.prep.cmd_barriers.push(eff_barrier);
                    arena.cmd_discards.push((0u8, false));
                    let prep_idx = arena.prep.preps.len();
                    cmds.push(c);
                    arena.prep.slots.push(PrepSlot::base(prep_idx));
                    arena.prep.prep_roots.push(std::mem::take(&mut p.root));
                    arena.prep.prep_ps_roots.push(p.ps_root.take());
                    arena.prep.preps.push(p);
                    arena.prep.prep_uses.push(1);
                }
                Err(e) => {
                    lost_fill(c, &e);
                    dropped.push(c);
                }
            }
        }

        #[cfg(target_os = "macos")]
        drop(prep);
        batch_check.report(self.submissions.get());
        self.batch_check_scratch.replace(batch_check);
        self.translate_guests();

        // Depth textures with a writable twin: before each command, the copies that bring the
        // side it uses up to date (`super::twin`), in a pass of their own.
        let pre = self.twin_copies_before(&cmds, &mut arena.prep.cut);

        // From here to the backend: the kept commands grouped into passes (`build`).
        #[cfg(target_os = "macos")]
        let build = Timer::new(Metric::Build);
        // WAIT_FOR_CULL: start the meshlet cull in its own compute pass so prior GPU writes can
        // be committed and waited before it is encoded (WinMac DRAIN_BEFORE=4fb41636).
        let drain_cull = wait_for_cull();
        {
            let mut i = 0;
            while i < cmds.len() {
                let mut j = i + 1;
                while j < cmds.len() && !arena.prep.cut[j] && same(cmds[i], cmds[j]) {
                    if drain_cull && dispatch_is_meshlet_cull(cmds[j]) {
                        break;
                    }
                    j += 1;
                }
                arena.prep.groups.push(match cmds[i] {
                    Cmd::Dispatch { .. } => Group::Compute(i, j),
                    Cmd::Copy { .. }
                    | Cmd::Fill { .. }
                    | Cmd::CopyTexture { .. }
                    | Cmd::CopyBufferToTexture { .. }
                    | Cmd::CopyTextureToBuffer { .. } => Group::Blit(i, j),
                    Cmd::Draw { .. } => Group::Render(i, j),
                    Cmd::Clear { .. } => {
                        j = i + 1;
                        Group::Clear(i)
                    }
                    #[cfg(target_os = "macos")]
                    Cmd::Ambient { .. } => Group::Ambient(i),
                    #[cfg(target_os = "macos")]
                    Cmd::Upscale { .. } => Group::Upscale(i),
                    Cmd::Barrier
                    | Cmd::BufferBarrier
                    | Cmd::BufferBarrierTargeted { .. }
                    | Cmd::NonComputeBarrier => unreachable!(),
                });
                i = j;
            }
        }
        #[cfg(target_os = "macos")]
        if frame_time::enabled() {
            self.count_target_repeats(&cmds, &arena.prep.groups, &arena.prep.cut, same_texels);
        }

        let arena::SubmitArena {
            prep: prep_arena,
            pass: pass_slabs,
            cmd_discards,
            ..
        } = arena;
        let arena::PrepArena {
            prep_bufs,
            prep_vertex,
            prep_blit,
            preps,
            prep_roots,
            prep_ps_roots,
            prep_uses,
            slots,
            heap_ranges,
            root_cbv_reads,
            cmd_barriers,
            groups,
            copy_passes,
            compute_spans,
            ..
        } = prep_arena;

        // Every pool buffer the work reaches is resident for the queue's work from now on (once).
        // Deduplicate by pointer as we collect: 9,800-draw frames share ~5-20 pool buffers across
        // ~80k prep_bufs/prep_vertex/index entries, avoiding huge Vec writes + redundant atomic
        // `is_resident()` probes in `backend.make_resident`.
        let mut buffers: Vec<&B::Buffer> = pass_slabs.buffers.take_as();
        let mut last_buf: *const B::Buffer = std::ptr::null();
        let mut seen_bufs: Option<CacheSet<usize>> = None;
        for b in prep_bufs.iter() {
            push_unique_resident_buf(&**b, &mut buffers, &mut last_buf, &mut seen_bufs);
        }
        for (_, buffer, _) in prep_vertex.iter() {
            push_unique_resident_buf(&**buffer, &mut buffers, &mut last_buf, &mut seen_bufs);
        }
        for b in prep_blit.iter() {
            push_unique_resident_buf(&*b.0, &mut buffers, &mut last_buf, &mut seen_bufs);
        }
        for p in preps.iter() {
            if let Some(b) = &p.index {
                push_unique_resident_buf(&*b.0, &mut buffers, &mut last_buf, &mut seen_bufs);
            }
            if let Some(b) = &p.indirect {
                push_unique_resident_buf(&*b.0, &mut buffers, &mut last_buf, &mut seen_bufs);
            }
            if let Some(b) = &p.count {
                push_unique_resident_buf(&*b.0, &mut buffers, &mut last_buf, &mut seen_bufs);
            }
        }
        for b in slots.iter().filter_map(PrepSlot::extra_buffer) {
            push_unique_resident_buf(b, &mut buffers, &mut last_buf, &mut seen_bufs);
        }
        #[cfg(target_os = "macos")]
        let resident = Timer::new(Metric::Resident);
        if let Err(e) = self.backend.make_resident(queue, &buffers) {
            tracing::warn!(error = %e, "pool buffers were not made resident");
        }
        #[cfg(target_os = "macos")]
        drop(resident);
        pass_slabs.buffers.put_from(buffers);

        #[cfg(target_os = "macos")]
        let track_hazards = baremetal_metal::gfx::track_compute_hazards();
        #[cfg(not(target_os = "macos"))]
        let track_hazards = false;
        let va_aliases = self.memory.has_va_aliases();
        let guest_descriptors = self.guest_mode == PrepMode::On;
        // Single flat `dispatches` slab replaces `Vec<Vec<Dispatch>>`.
        let mut dispatches: Vec<Dispatch<'_, B>> = pass_slabs.dispatches.take_as();
        let mut dispatch_targets: Vec<(usize, u32, u32)> = Vec::new();
        let mut target_cursor = 0usize;
        compute_spans.reserve(groups.len());
        for g in groups.iter() {
            let start = dispatches.len();
            if let Group::Compute(a, b) = g {
                for k in *a..*b {
                    if !va_aliases && !cmd_target_ranges.is_empty() {
                        while cmd_target_ranges
                            .get(target_cursor)
                            .is_some_and(|&(ci, _, _)| ci < k)
                        {
                            target_cursor += 1;
                        }
                        if let Some(&(ci, s, e)) = cmd_target_ranges.get(target_cursor)
                            && ci == k
                        {
                            dispatch_targets.push((dispatches.len(), s, e));
                            target_cursor += 1;
                        }
                    }
                    let Cmd::Dispatch {
                        pso,
                        heaps: h,
                        groups: g_cnt,
                        ..
                    } = cmds[k]
                    else {
                        unreachable!()
                    };
                    let entry = &slots[k];
                    let prep_idx = entry.prep;
                    let prep = &preps[prep_idx];
                    let uses = &mut prep_uses[prep_idx];
                    let root = if *uses <= 1 {
                        *uses = 0;
                        std::mem::take(&mut prep_roots[prep_idx])
                    } else {
                        *uses -= 1;
                        let mut r = pass_slabs.take_root();
                        r.0.extend_from_slice(&prep_roots[prep_idx].0);
                        r
                    };
                    let root_heap_views = pso.binding.as_ref().filter(|_| track_hazards).and_then(|b| {
                        let mut v = pass_slabs.take_root_views();
                        if b.heap_access.bound_root_pairs_into(&root, &mut v) {
                            Some(v)
                        } else {
                            pass_slabs.recycle_root_views(v);
                            None
                        }
                    });
                    let resources = if prep.bufs.0 == prep.bufs.1 {
                        Vec::new()
                    } else {
                        let mut r = pass_slabs.take_buf_refs::<B>();
                        r.extend(prep_bufs[prep.bufs.0..prep.bufs.1].iter().map(|b| &**b));
                        r
                    };
                    dispatches.push(Dispatch {
                        pipeline: &pso.pso,
                        root,
                        resources,
                        heaps: match &prep.heap {
                            Some(m) => Heaps {
                                resource: Some(&m.heap),
                                sampler: h.1.as_ref().map(|s| &s.heap),
                            },
                            None => heaps(h),
                        },
                        heap_access: HeapAccess {
                            all_stages: prep.heap_all_stages,
                            all_writes: prep.heap_all_writes,
                            heap_write_mask: if !prep.heap_all_writes {
                                0
                            } else {
                                pso.binding.as_ref().map_or(
                                    baremetal_backend::backend::HEAP_WRITE_BOTH,
                                    |b| b.effective_unbounded_write_mask(),
                                )
                            },
                            ranges: &heap_ranges[prep.heap_ranges.0..prep.heap_ranges.1],
                            ranges_complete: prep.heap_ranges_complete,
                            guest_descriptors,
                            buffer_only: pso.binding.as_ref().is_some_and(|b| b.buffer_only),
                            writes_textures: pso.binding.as_ref().is_none_or(|b| b.writes_textures),
                            reads_typed_buffers: pso
                                .binding
                                .as_ref()
                                .is_none_or(|b| b.reads_typed_buffers),
                            unbounded_typed_buffers: pso.binding.as_ref().map_or(
                                prep.heap_all_stages != 0,
                                |b| prep.heap_all_stages != 0 && b.effective_unbounded_typed_buffers(),
                            ),
                            unbounded_buffers: pso.binding.as_ref().map_or(
                                prep.heap_all_stages != 0,
                                |b| prep.heap_all_stages != 0 && b.effective_unbounded_buffers(),
                            ),
                            unbounded_textures: pso.binding.as_ref().map_or(
                                prep.heap_all_stages != 0,
                                |b| prep.heap_all_stages != 0 && b.effective_unbounded_textures(),
                            ),
                            va_aliases,
                            untracked_resources: prep.untracked_resources,
                            untracked_writes: prep.untracked_writes,
                            root_cbv_reads: &root_cbv_reads[prep.root_cbv_reads.0..prep.root_cbv_reads.1],
                        },
                        root_heap_views,
                        groups: *g_cnt,
                        threads_per_group: pso.threads,
                        indirect: entry.indirect(prep.indirect.as_ref()),
                        count: entry.count(prep.count.as_ref()),
                        barrier_before: cmd_barriers[k],
                    });
                }
            }
            compute_spans.push((start, dispatches.len()));
        }

        #[cfg(target_os = "macos")]
        let ambient: Vec<(usize, AmbientPass<Rc<B::Texture>>)> =
            if groups.iter().any(|g| matches!(g, Group::Ambient(_))) {
            groups
                .iter()
                .enumerate()
                .filter_map(|(n, group)| {
                    let Group::Ambient(k) = group else { return None };
                    let Cmd::Ambient { request, root, sky } = cmds[*k] else { unreachable!() };
                    let image = match sky {
                        Some(sky) => sky.clone(),
                        None => {
                            let Some(texture) = request.output.and_then(|at| self.ambient_image(root, at, true)) else {
                                super::ambient::warn_missing(request.stage);
                                return None;
                            };
                            texture
                        }
                    };
                    let depth = request.depth.and_then(|at| self.ambient_image(root, at, false));
                    Some((
                        n,
                        AmbientPass { stage: request.stage, image, depth, constants: request.constants, gather: true },
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(target_os = "macos")]
        let upscale: Vec<(usize, UpscalePass<Rc<B::Texture>>)> =
            if super::metalfx::on() && groups.iter().any(|g| matches!(g, Group::Upscale(_))) {
                groups
                    .iter()
                    .enumerate()
                    .filter_map(|(n, group)| {
                        let Group::Upscale(k) = group else { return None };
                        let Cmd::Upscale { constants, inputs, root } = cmds[*k] else { unreachable!() };
                        super::metalfx::pass(*constants, inputs, root, |root, at, write| {
                            self.ambient_image(root, at, write)
                        })
                        .map(|pass| (n, pass))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let mut passes: Vec<Pass<'_, B>> = pass_slabs.passes.take_as();
        let mut cull_at_pass: Option<usize> = None;
        for (n, g) in groups.iter().enumerate() {
            let first = match g {
                #[cfg(target_os = "macos")]
                Group::Ambient(a) | Group::Upscale(a) => *a,
                Group::Compute(a, _) | Group::Blit(a, _) | Group::Render(a, _) | Group::Clear(a) => *a,
            };
            if let Some(copies) = pre.get(first).filter(|c| !c.is_empty()) {
                copy_passes.push((passes.len(), first));
                let mut ops = pass_slabs.take_blits::<B>();
                ops.extend(copies.iter().flat_map(|(t, to_depth, _)| t.copy(*to_depth)));
                passes.push(Pass::Blit(ops));
            }
            if drain_cull
                && cull_at_pass.is_none()
                && let Group::Compute(a, b) = g
                && (*a..*b).any(|k| dispatch_is_meshlet_cull(cmds[k]))
            {
                cull_at_pass = Some(passes.len());
            }
            passes.push(match g {
                #[cfg(target_os = "macos")]
                Group::Ambient(_) => {
                    let Some((_, pass)) = ambient.iter().find(|(idx, _)| *idx == n) else { continue };
                    Pass::Ambient(pass)
                }
                #[cfg(target_os = "macos")]
                Group::Upscale(_) => {
                    let Some((_, pass)) = upscale.iter().find(|(idx, _)| *idx == n) else { continue };
                    Pass::Upscale(pass)
                }
                Group::Compute(..) => {
                    let (s, e) = compute_spans[n];
                    Pass::Compute(&dispatches[s..e])
                }
                Group::Blit(a, b) => {
                    let mut ops = pass_slabs.take_blits::<B>();
                    for k in *a..*b {
                        ops.push(match cmds[k] {
                            Cmd::Copy { len, .. } => {
                                let r = preps[slots[k].prep].blit;
                                let p = &prep_blit[r.0..r.1];
                                BlitOp::Copy {
                                    src: (&*p[0].0, p[0].1),
                                    dst: (&*p[1].0, p[1].1),
                                    len: *len,
                                }
                            }
                            Cmd::Fill { len, value, .. } => {
                                let p = &prep_blit[preps[slots[k].prep].blit.0];
                                BlitOp::Fill {
                                    dst: (&*p.0, p.1),
                                    len: *len,
                                    value: *value,
                                }
                            }
                            Cmd::CopyTexture {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                            } => BlitOp::CopyTexture {
                                src: &**src,
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: &**dst,
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            Cmd::CopyBufferToTexture {
                                len,
                                row_pitch,
                                slice_pitch,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                                ..
                            } => {
                                let p = &prep_blit[preps[slots[k].prep].blit.0];
                                BlitOp::CopyBufferToTexture {
                                    src: (&*p.0, p.1),
                                    len: *len,
                                    row_pitch: *row_pitch,
                                    slice_pitch: *slice_pitch,
                                    size: *size,
                                    dst: &**dst,
                                    dst_mip: *dst_mip,
                                    dst_slice: *dst_slice,
                                    dst_origin: *dst_origin,
                                }
                            }
                            Cmd::CopyTextureToBuffer {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                len,
                                row_pitch,
                                slice_pitch,
                                ..
                            } => {
                                let p = &prep_blit[preps[slots[k].prep].blit.0];
                                BlitOp::CopyTextureToBuffer {
                                    src: &**src,
                                    src_mip: *src_mip,
                                    src_slice: *src_slice,
                                    src_origin: *src_origin,
                                    size: *size,
                                    dst: (&*p.0, p.1),
                                    len: *len,
                                    row_pitch: *row_pitch,
                                    slice_pitch: *slice_pitch,
                                }
                            }
                            _ => unreachable!(),
                        });
                    }
                    Pass::Blit(ops)
                }
                Group::Clear(k) => match cmds[*k] {
                    Cmd::Clear {
                        color: Some((target, color)),
                        rects: Some(rects),
                        ..
                    } => Pass::ClearColorRects {
                        target,
                        color: *color,
                        rects,
                    },
                    Cmd::Clear { color, depth, .. } => {
                        let color_targets = if let Some((t, c)) = color {
                            let mut v = pass_slabs.take_colors::<B>();
                            v.push(ColorTarget {
                                texture: &**t,
                                clear: Some(*c),
                            });
                            v
                        } else {
                            Vec::new()
                        };
                        Pass::Render(RenderPass {
                            color: color_targets,
                            depth: depth.as_ref().map(|(t, d, s)| DepthTarget {
                                texture: &**t,
                                clear: *d,
                                clear_stencil: *s,
                            }),
                            draws: Vec::new(),
                            barrier_before: cmd_barriers[*k].is_set(),
                            discard_color_mask: 0,
                            discard_depth: false,
                        })
                    }
                    _ => unreachable!(),
                },
                Group::Render(a, b) => {
                    let Cmd::Draw {
                        targets: Targets { color, depth },
                        ..
                    } = cmds[*a]
                    else {
                        unreachable!()
                    };
                    let color_targets = if color.is_empty() {
                        Vec::new()
                    } else {
                        let mut v = pass_slabs.take_colors::<B>();
                        v.extend(color.iter().map(|t| ColorTarget {
                            texture: &**t,
                            clear: None,
                        }));
                        v
                    };
                    let mut draws = pass_slabs.take_draws::<B>();
                    for k in *a..*b {
                        let Cmd::Draw {
                            pso,
                            binding,
                            topology,
                            heaps: h,
                            state,
                            call,
                            ..
                        } = cmds[k]
                        else {
                            unreachable!()
                        };
                        let entry = &slots[k];
                        let prep_idx = entry.prep;
                        let prep = &preps[prep_idx];
                        let uses = &mut prep_uses[prep_idx];
                        let (root, fragment_root) = if *uses <= 1 {
                            *uses = 0;
                            (
                                std::mem::take(&mut prep_roots[prep_idx]),
                                prep_ps_roots[prep_idx].take(),
                            )
                        } else {
                            *uses -= 1;
                            let mut r = pass_slabs.take_root();
                            r.0.extend_from_slice(&prep_roots[prep_idx].0);
                            let fr = prep_ps_roots[prep_idx].as_ref().map(|ps| {
                                let mut pr = pass_slabs.take_root();
                                pr.0.extend_from_slice(&ps.0);
                                pr
                            });
                            (r, fr)
                        };
                        let resources = if prep.bufs.0 == prep.bufs.1 {
                            Vec::new()
                        } else {
                            let mut r = pass_slabs.take_buf_refs::<B>();
                            r.extend(prep_bufs[prep.bufs.0..prep.bufs.1].iter().map(|b| &**b));
                            r
                        };
                        let vertex_buffers = if prep.vertex.0 == prep.vertex.1 {
                            Vec::new()
                        } else {
                            let mut v = pass_slabs.take_vertex_refs::<B>();
                            v.extend(
                                prep_vertex[prep.vertex.0..prep.vertex.1]
                                    .iter()
                                    .map(|(slot, buf, ptr)| (*slot, &**buf, *ptr)),
                            );
                            v
                        };
                        draws.push(Draw {
                            pipeline: &**pso,
                            topology: *topology,
                            state: *state,
                            root,
                            fragment_root,
                            object_root: None,
                            heaps: match &prep.heap {
                                Some(m) => Heaps {
                                    resource: Some(&m.heap),
                                    sampler: h.1.as_ref().map(|s| &s.heap),
                                },
                                None => heaps(h),
                            },
                            heap_access: HeapAccess {
                                all_stages: prep.heap_all_stages,
                                all_writes: prep.heap_all_writes,
                                heap_write_mask: if prep.heap_all_writes {
                                    baremetal_backend::backend::HEAP_WRITE_BOTH
                                } else {
                                    0
                                },
                                ranges: &heap_ranges[prep.heap_ranges.0..prep.heap_ranges.1],
                                ranges_complete: prep.heap_ranges_complete,
                                guest_descriptors,
                                buffer_only: false,
                                writes_textures: true,
                                reads_typed_buffers: binding.as_deref().is_none_or(|b| {
                                    b.typed_buffers
                                        || b.ps.as_ref().is_some_and(|ps| ps.typed_buffers)
                                }),
                                unbounded_typed_buffers: binding.as_ref().map_or(
                                    prep.heap_all_stages != 0,
                                    |b| {
                                        let vs_unbounded = (prep.heap_all_stages & STAGE_FIRST) != 0
                                            && b.effective_unbounded_typed_buffers();
                                        let ps_unbounded = (prep.heap_all_stages & STAGE_FRAGMENT)
                                            != 0
                                            && match b.ps.as_ref() {
                                                Some(ps) => ps.effective_unbounded_typed_buffers(),
                                                None => b.ps_heap_access.as_ref().map_or(
                                                    true,
                                                    StageHeapAccess::effective_unbounded_buffers,
                                                ),
                                            };
                                        vs_unbounded || ps_unbounded
                                    },
                                ),
                                unbounded_buffers: binding.as_ref().map_or(
                                    prep.heap_all_stages != 0,
                                    |b| {
                                        let vs_unbounded = (prep.heap_all_stages & STAGE_FIRST) != 0
                                            && b.effective_unbounded_buffers();
                                        // Prefer `b.ps` when kept; when the pixel Binding was
                                        // filtered away, `ps_heap_access` still carries the
                                        // texture/buffer split from `Binding::of`.
                                        let ps_unbounded = (prep.heap_all_stages & STAGE_FRAGMENT)
                                            != 0
                                            && match b.ps.as_ref() {
                                                Some(ps) => ps.effective_unbounded_buffers(),
                                                None => b.ps_heap_access.as_ref().map_or(
                                                    true,
                                                    StageHeapAccess::effective_unbounded_buffers,
                                                ),
                                            };
                                        vs_unbounded || ps_unbounded
                                    },
                                ),
                                unbounded_textures: binding.as_ref().map_or(
                                    prep.heap_all_stages != 0,
                                    |b| {
                                        let vs_unbounded = (prep.heap_all_stages & STAGE_FIRST) != 0
                                            && b.effective_unbounded_textures();
                                        let ps_unbounded = (prep.heap_all_stages & STAGE_FRAGMENT)
                                            != 0
                                            && match b.ps.as_ref() {
                                                Some(ps) => ps.effective_unbounded_textures(),
                                                None => b.ps_heap_access.as_ref().map_or(
                                                    true,
                                                    StageHeapAccess::effective_unbounded_textures,
                                                ),
                                            };
                                        vs_unbounded || ps_unbounded
                                    },
                                ),
                                va_aliases,
                                untracked_resources: prep.untracked_resources,
                                untracked_writes: prep.untracked_writes,
                                root_cbv_reads: &root_cbv_reads[prep.root_cbv_reads.0..prep.root_cbv_reads.1],
                            },
                            resources,
                            vertex_buffers,
                            index_buffer: prep.index.as_ref().map(|(b, p)| (&**b, *p)),
                            call: *call,
                            indirect: entry.indirect(prep.indirect.as_ref()),
                            count: entry.count(prep.count.as_ref()),
                        });
                    }
                    let (discard_color_mask, discard_depth) = cmd_discards[*a];
                    Pass::Render(RenderPass {
                        color: color_targets,
                        depth: depth.as_ref().map(|t| DepthTarget {
                            texture: &**t,
                            clear: None,
                            clear_stencil: None,
                        }),
                        draws,
                        barrier_before: cmd_barriers[*a].is_set(),
                        discard_color_mask,
                        discard_depth,
                    })
                }
            });
        }
        self.passes.set(self.passes.get() + passes.len() as u64);
        #[cfg(target_os = "macos")]
        drop(build);
        // Sample-ready uploads queued during remirror: attach before commit waits on the round.
        #[cfg(target_os = "macos")]
        self.flush_sample_uploads();
        #[cfg(target_os = "macos")]
        let _backend = Timer::new(Metric::Backend);
        let t_encode = t0.map(|_| std::time::Instant::now());
        let mut gpu_waits: Vec<(&B::Fence, u64)> = pass_slabs.gpu_waits.take_as();
        gpu_waits.extend(waits.iter().map(|(f, v)| (&***f, *v)));
        #[cfg(target_os = "macos")]
        let texture_writes = super::textures::write_watch::GpuWrites::capture(&self.memory, &cmds);
        let targets_guard = if !dispatch_targets.is_empty() {
            let mut table = self.title_barrier_targets.take();
            table.clear();
            for &(d_idx, s, e) in &dispatch_targets {
                let ptr = std::ptr::from_ref(&dispatches[d_idx]) as usize;
                table.push(ptr, &cmd_target_intervals[s as usize..e as usize]);
            }
            Some(baremetal_backend::backend::TitleBarrierTargetsGuard::enter(table))
        } else {
            None
        };
        let cull_split = cull_drain_split_pass(drain_cull, cull_at_pass);
        let submitted = if let Some(0) = cull_split {
            // Cull is first in this submit: wait for previously committed GPU work.
            #[cfg(target_os = "macos")]
            baremetal_metal::gfx::wait_prior_gpu_before_cull();
            self.backend.submit_passes(
                queue,
                &PassSubmission {
                    waits: &gpu_waits,
                    passes: &passes,
                    signals,
                },
            )
        } else if let Some(split) = cull_split {
            // Commit producers, wait, then encode the cull (WinMac DRAIN_BEFORE wait).
            let drain = match self.backend.create_fence(0) {
                Ok(f) => f,
                Err(e) => {
                    if let Some(guard) = targets_guard {
                        let mut table = guard.into_inner();
                        table.clear();
                        self.title_barrier_targets.replace(table);
                    }
                    pass_slabs.recycle_passes(passes);
                    pass_slabs.recycle_dispatches(dispatches);
                    pass_slabs.gpu_waits.put_from(gpu_waits);
                    return Err(e);
                }
            };
            match self.backend.submit_passes(
                queue,
                &PassSubmission {
                    waits: &gpu_waits,
                    passes: &passes[..split],
                    signals: &[(&drain, 1)],
                },
            ) {
                Err(f) => Err(f),
                Ok(()) => {
                    debug_assert!(cull_drain_waits_before_pass(true, Some(split), split));
                    if !self.backend.wait(&drain, 1, 60_000) {
                        if let Some(guard) = targets_guard {
                            let mut table = guard.into_inner();
                            table.clear();
                            self.title_barrier_targets.replace(table);
                        }
                        pass_slabs.recycle_passes(passes);
                        pass_slabs.recycle_dispatches(dispatches);
                        pass_slabs.gpu_waits.put_from(gpu_waits);
                        return Err(
                            "BAREMETAL_WAIT_FOR_CULL: GPU did not finish before meshlet cull".into(),
                        );
                    }
                    let drain_wait = [(&drain, 1u64)];
                    self.backend.submit_passes(
                        queue,
                        &PassSubmission {
                            waits: &drain_wait,
                            passes: &passes[split..],
                            signals,
                        },
                    )
                }
            }
        } else {
            self.backend.submit_passes(
                queue,
                &PassSubmission {
                    waits: &gpu_waits,
                    passes: &passes,
                    signals,
                },
            )
        };
        if let Some(guard) = targets_guard {
            let mut table = guard.into_inner();
            table.clear();
            self.title_barrier_targets.replace(table);
        }
        // Recycle `Pass`, `Dispatch`, `Draw`, and `gpu_waits` back into the arena immediately
        // after `submit_passes` returns so capacities stay warm for the next submission.
        pass_slabs.recycle_passes(passes);
        pass_slabs.recycle_dispatches(dispatches);
        pass_slabs.gpu_waits.put_from(gpu_waits);
        #[cfg(target_os = "macos")]
        if submitted.is_ok() && !texture_writes.is_empty() && let Some(mark) = self.backend.work_mark() {
            self.texture_gpu_writes.borrow_mut().submitted(mark, texture_writes);
        }
        if let Some(t0) = t0 {
            let total = t0.elapsed();
            let submit = t_encode.map(|t| t.elapsed()).unwrap_or_default();
            let prep = total.checked_sub(submit).unwrap_or_default();
            tracing::info!("{}", submit_timing_line(lists.len(), cmds.len(), prep, submit));
        }
        // A twin copy that never ran (nothing committed, a refused pass, a piece that never
        // started): its twin goes back to the side newer before its first such copy, so a later
        // use copies again (#20). A lost write with no copy before it costs at most a needless copy.
        if let Err(f) = &submitted {
            let mut back: Vec<&Rc<Twin<B>>> = vec![];
            for &(n, k) in copy_passes.iter() {
                if f.committed && !f.refused.contains(&n) {
                    continue;
                }
                for (t, _, was) in pre.get(k).into_iter().flatten() {
                    if !back.iter().any(|b| Rc::ptr_eq(b, t)) {
                        t.newer.set(*was);
                        back.push(t);
                    }
                }
            }
        }
        // A refused submission must not lose its bottom-of-pipe value writes: another queue waits
        // on one of them with no other way to go on, and a lost write is the title's
        // `Unsignaled CrossQueueBarrier`, which kills it (#80).
        //
        // A command buffer that committed carries the refused passes' fills itself: the backend
        // re-encodes them as a blit pass of the same command buffer, in the GPU's order (after
        // the passes that ran, before the fence signals), so a queue the fence releases or a
        // value wait the CPU polls sees the writes only once this submission's earlier GPU passes
        // have run. Paying them here instead would let a waiting queue go on before those passes
        // ran, and a GPU fill that did run would then overwrite a newer value the title wrote.
        //
        // A submission that never committed lost every pass, and no GPU work of its is in
        // flight: its fills are paid on the CPU. They still come after the fence values the
        // submission waited for (#484): while one is not reached, the fills are held and paid by
        // [`Self::pay_held_fills`] once it is. A later lost submission behind held fills is held
        // too, so the fills keep their order. Pass `n` is group `n` below.
        if let Err(f) = &submitted
            && !f.committed
        {
            let mut fills = Vec::new();
            for group in groups.iter() {
                let Group::Blit(a, b) = group else { continue };
                for cmd in &cmds[*a..*b] {
                    if let Cmd::Fill { dst, len, value } = cmd {
                        fills.push((*dst, *len, *value));
                    }
                }
            }
            if !fills.is_empty() {
                let paid = fills.len();
                self.held_fills.borrow_mut().push_back(HeldFills {
                    waits: waits.iter().map(|(f, v)| (Rc::clone(f), *v)).collect(),
                    fills,
                });
                let (_, left) = self.pay_held_fills();
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!("native host pays a lost submission's value writes on the CPU (first time; each after at debug level)");
                });
                if left == 0 {
                    tracing::debug!("native host paid {paid} value writes of a submission that never committed on the CPU: {f}");
                } else {
                    tracing::debug!(
                        "native host holds {paid} value writes of a submission that never committed until its waits are reached ({left} submissions held): {f}"
                    );
                }
            }
        }
        pass_slabs.cmds.put_from(cmds);
        pass_slabs.dropped.put_from(dropped);
        arena.clear();
        arena.record_growth(&caps_before);
        // One log line per run for MTL4 root slot-patch vs full-rebuild (prep/execute watch).
        #[cfg(target_os = "macos")]
        baremetal_metal::gfx::log_mtl4_root_slot_patch_stats_once();
        submitted.map_err(|e| e.to_string())
    }

    /// Pays the held fills of submissions that never committed ([`Self::execute`]) whose waits
    /// are now reached, oldest first, and stops at the first whose waits are not. Returns how
    /// many submissions' fills it paid and how many are still held.
    pub fn pay_held_fills(&self) -> (usize, usize) {
        let mut held = self.held_fills.borrow_mut();
        let mut paid = 0;
        while let Some(front) = held.front() {
            if !front.waits.iter().all(|(f, v)| self.backend.completed(f) >= *v) {
                break;
            }
            let front = held.pop_front().expect("front exists");
            for &(dst, len, value) in &front.fills {
                match self.resolve_or_alias(dst, len as u64) {
                    Ok((_buffer, ptr)) => {
                        // SAFETY: the range lies inside title memory mapped now: it resolved.
                        unsafe { std::ptr::write_bytes(ptr as *mut u8, value, len) };
                        #[cfg(target_os = "macos")]
                        super::note_texture_write(dst as usize, len);
                    }
                    Err(e) => tracing::warn!("a held value write at {dst:#x} was dropped: {e}"),
                }
            }
            paid += 1;
        }
        if paid > 0 {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        (paid, held.len())
    }

    /// Whether fills of a submission that never committed wait for a fence value.
    pub fn holds_fills(&self) -> bool {
        !self.held_fills.borrow().is_empty()
    }

    #[cfg(test)]
    pub(super) fn push_test_held_fill(&self, fence: Rc<B::Fence>, value: u64) {
        self.held_fills.borrow_mut().push_back(HeldFills {
            waits: vec![(fence, value)],
            fills: vec![(0, 4, 1)],
        });
    }
}

/// What an unordered access clear writes ([`NativeHost::unordered_clear_target`]).
#[cfg(target_os = "macos")]
pub(crate) enum ClearTarget<B: GraphicsBackend> {
    /// The attachment and the host format a clear writes it in (`None`: not known, a texture
    /// the title did not describe).
    Texture(Rc<B::Texture>, Option<Format>),
    /// Clear through a scratch attachment and blit into this texture.
    StagedTexture(Rc<B::Texture>, Option<Format>),
    /// Title address and length.
    Buffer(u64, usize),
}

/// The host format of title texture `r`.
fn info_format(r: usize) -> Option<Format> {
    texture_info_of(r)?.desc().map(|d| d.format)
}

/// The title texture a view names (macOS only; the target trace's).
#[cfg(target_os = "macos")]
fn texture_info_of(r: usize) -> Option<super::textures::TextureInfo> {
    // A key that is no live resource object (a placed texture's, a released one) is not read.
    crate::resource::is_resource(r as crate::object::This).then(|| crate::resource::texture_info(r as crate::object::This)).flatten()
}

#[cfg(not(target_os = "macos"))]
fn texture_info_of(_: usize) -> Option<super::textures::TextureInfo> {
    None
}

/// The entries (`<slot>.<index>=<view>`) of `now` (at submission) that read otherwise than in
/// `note` (at recording), and those whose mirror is still not current (`:mir=`, see [`mirror_note`]). Only the mirror note
/// changing does not count: entries are mirrored when the work is submitted.
#[cfg(any(test, target_os = "macos"))]
fn changed_entries<'a>(note: &str, now: impl Iterator<Item = &'a String>) -> Vec<&'a String> {
    now.filter(|e| {
        e.contains(":mir=")
            || ![String::new(), ":mir=none".into(), ":mir=stale".into()].iter().any(|m| note.contains(&format!("\"{e}{m}\"")))
    })
    .collect()
}

/// The `BAREMETAL_SUBMIT_TIMING=1` line for one `ExecuteCommandLists` (#461): the submission's
/// CPU time from entry to commit, split into prep (page following and per-command preparation:
/// translation, descriptor remirror, memory syncs) and encode+commit.
fn submit_timing_line(
    lists: usize,
    cmds: usize,
    prep: std::time::Duration,
    submit: std::time::Duration,
) -> String {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    format!(
        "submit timing: lists={lists} cmds={cmds} prep={:.1}ms encode_commit={:.1}ms total={:.1}ms",
        ms(prep),
        ms(submit),
        ms(prep + submit)
    )
}

/// WinMac `WINMAC_WAIT_FOR_CULL` / `DRAIN_BEFORE=4fb41636` meshlet-cull hash prefix.
const MESHLET_CULL_HASH_PREFIX: u32 = 0x4fb4_1636;

/// Parse `BAREMETAL_WAIT_FOR_CULL` (only `"1"` enables).
#[inline]
fn parse_wait_for_cull(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// `BAREMETAL_WAIT_FOR_CULL=1`: drain GPU work the meshlet cull depends on before encoding it.
#[inline]
fn wait_for_cull() -> bool {
    #[cfg(target_os = "macos")]
    {
        baremetal_metal::gfx::wait_for_cull()
    }
    #[cfg(not(target_os = "macos"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| parse_wait_for_cull(std::env::var("BAREMETAL_WAIT_FOR_CULL").ok().as_deref()))
    }
}

/// Whether `hash` is the meshlet cull WinMac drains before (`4fb41636…`).
#[inline]
fn is_meshlet_cull_hash(hash: u64) -> bool {
    (hash >> 32) as u32 == MESHLET_CULL_HASH_PREFIX
}

#[inline]
fn dispatch_is_meshlet_cull<B: GraphicsBackend>(cmd: &Cmd<B>) -> bool {
    match cmd {
        Cmd::Dispatch { pso, .. } => pso
            .binding
            .as_ref()
            .and_then(|b| b.shader_hash)
            .is_some_and(is_meshlet_cull_hash),
        _ => false,
    }
}

/// Pass index where the meshlet cull begins, when `BAREMETAL_WAIT_FOR_CULL=1`.
fn cull_drain_split_pass(wait: bool, cull_at_pass: Option<usize>) -> Option<usize> {
    wait.then_some(()).and(cull_at_pass)
}

/// Whether encoding `pass_idx` should wait for prior GPU work under WAIT_FOR_CULL.
fn cull_drain_waits_before_pass(wait: bool, cull_at_pass: Option<usize>, pass_idx: usize) -> bool {
    wait && cull_at_pass == Some(pass_idx)
}

#[test]
fn submit_timing_line_splits_prep_from_encode_commit() {
    use std::time::Duration;
    assert_eq!(
        submit_timing_line(2, 17, Duration::from_micros(1500), Duration::from_micros(300)),
        "submit timing: lists=2 cmds=17 prep=1.5ms encode_commit=0.3ms total=1.8ms"
    );
    assert_eq!(
        submit_timing_line(0, 0, Duration::ZERO, Duration::ZERO),
        "submit timing: lists=0 cmds=0 prep=0.0ms encode_commit=0.0ms total=0.0ms"
    );
}

#[test]
fn wait_for_cull_parse_default_off() {
    assert!(!parse_wait_for_cull(None));
    assert!(!parse_wait_for_cull(Some("")));
    assert!(!parse_wait_for_cull(Some("0")));
    assert!(!parse_wait_for_cull(Some("2")));
    assert!(parse_wait_for_cull(Some("1")));
}

#[test]
fn meshlet_cull_hash_matches_winmac_drain_before_prefix() {
    assert!(is_meshlet_cull_hash(0x4fb4_1636_9fc5_0b6e));
    assert!(is_meshlet_cull_hash(0x4fb4_1636_0000_0000));
    assert!(!is_meshlet_cull_hash(0x4fb4_1635_9fc5_0b6e));
    assert!(!is_meshlet_cull_hash(0xeee7_6bf6_265f_33bb));
}

#[test]
fn wait_for_cull_split_and_wait_gate() {
    assert_eq!(cull_drain_split_pass(false, Some(3)), None);
    assert_eq!(cull_drain_split_pass(true, None), None);
    assert_eq!(cull_drain_split_pass(true, Some(0)), Some(0));
    assert_eq!(cull_drain_split_pass(true, Some(4)), Some(4));
    assert!(!cull_drain_waits_before_pass(false, Some(2), 2));
    assert!(!cull_drain_waits_before_pass(true, Some(2), 1));
    assert!(cull_drain_waits_before_pass(true, Some(2), 2));
}

/// RTT aliasing producer→consumer: consumer encode is legal only after the producer's after-write
/// fence is published (same contract as bake::rtt_aliasing_consumer_sees_producer_fence).
fn rtt_aliasing_encode_after_producer_fence(
    producer_fence_seq: Option<u64>,
    consumer_encode_seq: u64,
) -> bool {
    super::textures::bake::rtt_aliasing_consumer_sees_producer_fence(
        producer_fence_seq,
        consumer_encode_seq,
    )
}

#[test]
fn rtt_aliasing_consumer_cannot_encode_before_producer_write_is_fenced() {
    assert!(
        !rtt_aliasing_encode_after_producer_fence(None, 10),
        "fail closed: no producer fence"
    );
    assert!(
        !rtt_aliasing_encode_after_producer_fence(Some(3), 3),
        "fail closed: consumer at producer fence seq"
    );
    assert!(
        !rtt_aliasing_encode_after_producer_fence(Some(7), 2),
        "fail closed: consumer encoded before producer fence"
    );
    assert!(
        rtt_aliasing_encode_after_producer_fence(Some(1), 2),
        "producer write fenced then consumer encode/sample"
    );
}

#[test]
fn an_entry_rewritten_after_recording_is_listed_at_submit() {
    let note = r#"kind=draw rd=["1.29=0x10:f54:240x135@0xa0", "1.30=null:f34:dim4"] wr=[]"#;
    let now = ["1.29=0x10:f54:240x135@0xa0".to_owned(), "1.30=0x20:f34:1280x720@0xb0".to_owned()];
    assert_eq!(changed_entries(note, now.iter()), [&now[1]]);
    // A prefix of an entry is not that entry.
    assert_eq!(changed_entries(r#"rd=["1.3=0x2"]"#, ["1.3=0x".to_owned()].iter()).len(), 1);
    // Mirrored at submission as recorded: not listed. Still not current after it: listed.
    let note = r#"rd=["1.2=0x10:f28:64x64@0xa0:mir=none"]"#;
    assert!(changed_entries(note, ["1.2=0x10:f28:64x64@0xa0".to_owned()].iter()).is_empty());
    assert_eq!(changed_entries(note, ["1.2=0x10:f28:64x64@0xa0:mir=stale".to_owned()].iter()).len(), 1);
}

/// The pass trace's note on a table entry's mirror: `:mir=none` when the host never mirrored it,
/// `:mir=stale` when it mirrored another record than title memory holds now, nothing when they
/// agree or title memory cannot be read.
#[cfg(any(test, target_os = "macos"))]
fn mirror_note(mirrored: Option<[u8; 12]>, now: Option<[u8; 12]>) -> Option<&'static str> {
    match (mirrored, now?) {
        (None, _) => Some(":mir=none"),
        (Some(m), n) if m != n => Some(":mir=stale"),
        _ => None,
    }
}


/// Entries of a dispatch's tables the pass trace lists at most (`compute_pass_limits`).
#[cfg(any(test, target_os = "macos"))]
pub(super) const PASS_TABLE_CAP: usize = 4096;
/// Entries of a dispatch's tables past which the pass trace lists only views the shader can write.
#[cfg(any(test, target_os = "macos"))]
pub(super) const PASS_READS_LISTED: usize = 24;

/// What the pass trace lists of a dispatch's tables: every entry its shader declares
/// (`Binding::table_entries`), up to `PASS_TABLE_CAP` a table. Empty without a binding, which
/// lists 24 of each table as before (`listed_entries`).
#[cfg(any(test, target_os = "macos"))]
pub(super) fn compute_pass_limits(binding: Option<&Binding>) -> Vec<(u8, usize)> {
    binding.map(|b| b.table_entries.iter().map(|&(s, n)| (s, n.min(PASS_TABLE_CAP))).collect()).unwrap_or_default()
}

/// How many entries of the table at root `slot` the pass trace lists: the most `limits` gives that
/// slot, none for a slot it does not name, 24 when it names none.
#[cfg(any(test, target_os = "macos"))]
fn listed_entries(limits: &[(u8, usize)], slot: usize) -> usize {
    limits.iter().filter(|(s, _)| *s as usize == slot).map(|(_, n)| *n).max().unwrap_or(if limits.is_empty() { 24 } else { 0 })
}

/// Whether the pass trace lists entry `k` when the shader only reads it: below `reads_past`.
#[cfg(any(test, target_os = "macos"))]
fn listed_read(k: u64, reads_past: usize) -> bool {
    k < reads_past as u64
}

#[cfg(test)]
#[test]
fn a_dispatch_lists_every_table_entry_its_shader_declares_and_only_writes_past_24() {
    // Before, a dispatch listed 24 entries of each table: a view at entry 81 never showed.
    let b = Binding { table_entries: vec![(0, 179), (1, 9), (2, 1 << 20)], ..Binding::default() };
    let limits = compute_pass_limits(Some(&b));
    assert_eq!(listed_entries(&limits, 0), 179);
    assert_eq!(listed_entries(&limits, 1), 9);
    assert_eq!(listed_entries(&limits, 2), PASS_TABLE_CAP, "an unbounded range is capped, so the window does not stall");
    assert_eq!(listed_entries(&limits, 3), 0, "a table the shader declares nothing of");
    assert_eq!(listed_entries(&compute_pass_limits(None), 0), 24);
    assert!(listed_read(23, PASS_READS_LISTED));
    assert!(!listed_read(24, PASS_READS_LISTED), "past 24 only views the shader can write");
    assert!(listed_read(1 << 30, usize::MAX), "draws list reads as far as their limits go");
}

/// Whether the pass trace notes the mirror of entry `k` of the table at root `slot`: only entries
/// a submission mirrors (`NativeHost::table_span`, at least `floor`) are.
#[cfg(any(test, target_os = "macos"))]
fn mirror_noted(k: u64, slot: usize, binding: Option<&Binding>, floor: usize) -> bool {
    k < table_check_count(slot, binding, floor) as u64
}

#[cfg(test)]
#[test]
fn a_mirror_note_covers_only_the_entries_a_submission_mirrors() {
    assert!(mirror_noted(15, 0, None, 16));
    assert!(!mirror_noted(16, 0, None, 16), "a dispatch's entries 16..23 are listed but never mirrored");
    let b = Binding { table_entries: vec![(1, 20)], ..Binding::default() };
    assert!(mirror_noted(19, 1, Some(&b), 16));
    assert!(!mirror_noted(20, 1, Some(&b), 16));
    assert!(!mirror_noted(16, 0, Some(&b), 16), "another slot's range does not widen this one");
}

#[cfg(test)]
#[test]
fn a_mirror_note_names_entries_never_mirrored_or_mirrored_from_another_record() {
    let (a, b) = ([1u8; 12], [2u8; 12]);
    assert_eq!(mirror_note(None, Some(a)), Some(":mir=none"));
    assert_eq!(mirror_note(Some(a), Some(b)), Some(":mir=stale"));
    assert_eq!(mirror_note(Some(a), Some(a)), None);
    assert_eq!(mirror_note(Some(a), None), None);
}

/// The pass trace's name for a shader-resource view the host has no texture for: a buffer the host
/// knows (`<key>:buf`), a null resource with its view description's format and dimension
/// (`null:f<format>:dim<dimension>`, read as zeros), or anything else (`<key>:untracked`).
#[cfg(any(test, target_os = "macos"))]
fn untextured_srv(r: usize, buffer: bool, desc: Option<[u32; 10]>) -> String {
    match (r, desc) {
        (0, Some(d)) => format!("null:f{}:dim{}", d[0], d[1]),
        (0, None) => "null".into(),
        _ if buffer => format!("{r:#x}:buf"),
        _ => format!("{r:#x}:untracked"),
    }
}

#[cfg(target_os = "macos")]
#[test]
fn compatible_placed_srv_survives_until_its_replacement_is_registered() {
    let mut host = NativeHost::new(baremetal_metal::metal::Metal::new().unwrap());
    host.keep_placed_srv = true;
    let mut slot = [0u32; 8];
    let at = slot.as_mut_ptr() as u64;
    let heap = host.heap(HeapKind::Resource, at, 1).unwrap();
    let mut words = [0u32; 14];
    (words[0], words[8]) = (3, 28);
    let view = |address: u64, unordered| {
        let mut words = words;
        words[1] = address as u32;
        let mut d = [0u32; 16];
        (d[0], d[1], d[5], d[10], d[11]) = (28, 4, 1, address as u32, (address >> 32) as u32);
        if unordered {
            crate::descriptor::create_placed_uav(std::ptr::null(), &words, &d, at);
        } else {
            crate::descriptor::create_placed_srv(std::ptr::null(), &words, &d, at);
        }
        super::textures::placed_key(address, &words)
    };
    let texture = Rc::new(host.backend.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16)).unwrap());
    let old = view(0x40_0000, false);
    host.register_texture(old, &texture);
    assert!(host.mirror(at).unwrap());
    let next = view(0x50_0000, false);
    host.register_texture(next, &texture);
    host.evict_texture(next);
    assert!(!host.mirror(at).unwrap());
    assert_eq!(heap.shown(0), Some(old));
    assert_eq!(host.take_wanted(), [next]);

    // An unordered view cannot keep a read-only view in the slot.
    view(0x50_0000, true);
    assert!(!host.mirror(at).unwrap());
    assert_eq!(heap.shown(0), None);
    view(0x50_0000, false);
    host.register_texture(next, &texture);
    assert!(host.mirror(at).unwrap());
    assert_eq!(heap.shown(0), Some(next));
}

#[test]
fn the_pass_trace_names_views_without_a_texture_by_kind() {
    assert_eq!(untextured_srv(0, false, Some([34, 4, 0, 0, 0, 0, 0, 0, 0, 0])), "null:f34:dim4");
    assert_eq!(untextured_srv(0, false, None), "null");
    assert_eq!(untextured_srv(0x1000, true, None), "0x1000:buf");
    assert_eq!(untextured_srv(0x1000, false, None), "0x1000:untracked");
}

#[cfg(target_os = "macos")]
fn placed_info_of(address: u64, res: &[u32; 14]) -> Option<super::textures::TextureInfo> {
    crate::resource::placed_info(address, res)
}

#[cfg(not(target_os = "macos"))]
fn placed_info_of(_: u64, _: &[u32; 14]) -> Option<super::textures::TextureInfo> {
    None
}

/// Entries of a bound table at root `slot` to check for plain-store updates at submission:
/// at least `floor`, extended to cover any higher table entry declared or read by the bound
/// shader(s).
/// `BAREMETAL_TRACE_HEAP_SET=<frames>`: report what the heaps keep resident that no bound table has
/// named for that many frames (diagnostics; [`NativeHost::heap_set_report`]).
pub(super) fn heap_set_trace() -> Option<u32> {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("BAREMETAL_TRACE_HEAP_SET").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0))
}

/// The entries of the table at root `slot` the shader's metadata declares (its own or its pixel
/// stage's, the larger), if it declares that table at all.
fn table_declared_count(slot: usize, binding: Option<&Binding>) -> Option<usize> {
    let slot = u8::try_from(slot).ok()?;
    let b = binding?;
    std::iter::once(b)
        .chain(b.ps.as_deref())
        .flat_map(|b| b.table_entries.iter())
        .filter(|&&(s, _)| s == slot)
        .map(|&(_, n)| n)
        .max()
}

fn table_check_count(slot: usize, binding: Option<&Binding>, floor: usize) -> usize {
    let mut count = floor;
    let Ok(slot) = u8::try_from(slot) else {
        return count;
    };
    let mut scan = |b: &Binding| {
        for &(s, n) in &b.table_entries {
            if s == slot {
                count = count.max(n);
            }
        }
    };
    if let Some(b) = binding {
        scan(b);
        if let Some(ps) = &b.ps {
            scan(ps);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_check_count_uses_shader_metadata_above_default() {
        assert_eq!(table_check_count(0, None, 16), 16);
        let vs = Binding {
            table_entries: vec![(0, 4), (2, 24)],
            ps: Some(Rc::new(Binding {
                table_entries: vec![(2, 30), (3, 19)],
                ..Binding::default()
            })),
            ..Binding::default()
        };
        assert_eq!(table_check_count(0, Some(&vs), 16), 16);
        assert_eq!(table_check_count(1, Some(&vs), 16), 16);
        assert_eq!(table_check_count(2, Some(&vs), 16), 30);
        assert_eq!(table_check_count(3, Some(&vs), 16), 19);
    }

    /// The mappings are read from the pool table once per generation, not at every root view.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_mapping_list_is_read_again_only_when_the_pool_table_changes() {
        use super::super::memory::{PoolInfo, PoolObserver};
        let h = NativeHost::new(super::super::vertex_tests::Capture::default());
        let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 0x10_0000, memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0);
        let (g, a) = h.mapping_list();
        let (_, b) = h.mapping_list();
        assert!(Rc::ptr_eq(&a, &b));
        h.memory().mapped(0x7001_0000, 0x1_0000, &pool, 0x1_0000);
        let (g2, c) = h.mapping_list();
        assert!(g2 != g && c.len() == 2);
    }

    #[test]
    fn root_view_looks_up_pool_table_without_rebuilding_mapping_list() {
        use super::super::memory::{PoolInfo, PoolObserver};
        let h = NativeHost::new(super::super::vertex_tests::Capture::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 0x10_0000, memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);

        let (view, offset) = h.root_view(&heap, 0x7000_0180);
        assert_eq!((view, offset), (addr::pair_index(8, 1), 0x2180));
        assert!(h.maps.borrow().is_none(), "root_view should not snapshot all mappings");

        // Streaming maps another tile and bumps generation; root_view still avoids mapping_list().
        h.memory().mapped(0x7002_0000, 0x1_0000, &pool, 0x4000);
        assert_eq!(h.root_view(&heap, 0x7002_0040), (addr::pair_index(8, 1), 0x4040));
        assert_eq!(h.root_view(&heap, 0x7001_5000), (addr::pair_index(8, 0), 0));
        assert!(h.maps.borrow().is_none());
    }

    /// The user-data block is written in place, word for word what the scratch-vector form gave,
    /// and a root view's SRV, UAV and offset dwords share one pair lookup.
    #[test]
    fn translated_args_write_user_data_in_place_with_one_lookup_per_root_view() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use baremetal_shader::emit::{DISPATCH_THREADS, QUAD_SAMPLE_MASK, ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET, UserData};
        use baremetal_shader::RootType;
        let h = NativeHost::new(super::super::vertex_tests::Capture::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 0x10_0000, memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);
        let root = vec![Some(Root::View(0x7000_0180)), Some(Root::Constants(vec![7, 8]))];
        let ud = |index, slot, root, dword| UserData { index, slot, root, dword };
        let b = Binding {
            dwords: 9,
            user_data: vec![
                ud(0, 1, RootType::Constants, 1),
                ud(1, 0, RootType::Descriptor, ROOT_SRV_VIEW),
                ud(2, 0, RootType::Descriptor, ROOT_UAV_VIEW),
                ud(3, 0, RootType::Descriptor, ROOT_VIEW_OFFSET),
                ud(4, QUAD_SAMPLE_MASK, RootType::Constants, 0),
                ud(5, 0, RootType::Descriptor, 0),
                ud(6, 0, RootType::Descriptor, 1),
                ud(7, DISPATCH_THREADS, RootType::Constants, 1),
                ud(8, baremetal_shader::emit::FRAME_SECONDS, RootType::Constants, 0),
            ],
            ..Binding::default()
        };
        let mut p = Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: (0, 0),
            vertex: (0, 0),
            index: None,
            blit: (0, 0),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: (0, 0),
        };
        let mut bufs = Vec::new();
        let mut cbv_reads = Vec::new();
        ROOT_VIEWS.with(|n| n.set(0));
        h.translated_args(&root, &b, Some(&heap), [4, 5, 6], Some(0b1010), &mut p, &mut bufs, &mut cbv_reads, None).unwrap();
        assert_eq!(ROOT_VIEWS.with(Cell::get), 1, "one pair lookup for the root view's three dwords");
        let view = addr::pair_index(8, 1);
        let want = RootArgs::default().constants(&[8, view, view + 1, 0x2180, 0b1010, 0x7000_0180, 0, 5, super::super::exposure::step_bits()]);
        assert_eq!(p.root.0, want.0);
    }

    /// `BAREMETAL_ARGS_MEMO`: a second command binding the same root view reuses what the first
    /// resolved; another address, or a change of the pool table, resolves again.
    #[cfg(target_os = "macos")]
    #[test]
    fn args_memo_reuses_a_root_view_until_its_inputs_change() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use baremetal_shader::emit::{ROOT_SRV_VIEW, UserData};
        use baremetal_shader::RootType;
        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let mem = vec![0u8; 0x2_0000].into_boxed_slice();
        let pool = PoolInfo { id: 1, base: mem.as_ptr() as usize, len: mem.len(), memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);
        let b = Binding {
            dwords: 4,
            user_data: vec![UserData { index: 0, slot: 0, root: RootType::Descriptor, dword: ROOT_SRV_VIEW }],
            views: vec![(0, super::super::list::View::Cbv)],
            ..Binding::default()
        };
        let run = |a: u64| {
            let mut p = Prep {
                root: RootArgs::default(),
                ps_root: None,
                bufs: (0, 0),
                vertex: (0, 0),
                index: None,
                blit: (0, 0),
                indirect: None,
                count: None,
                heap: None,
                heap_all_stages: 0,
                heap_all_writes: false,
                heap_ranges: (0, 0),
                heap_ranges_complete: true,
                untracked_resources: false,
                untracked_writes: false,
                root_cbv_reads: (0, 0),
            };
            let mut bufs = Vec::new();
            let mut cbv_reads = Vec::new();
            ROOT_VIEWS.with(|n| n.set(0));
            h.translated_args(&[Some(Root::View(a))], &b, Some(&heap), [1; 3], None, &mut p, &mut bufs, &mut cbv_reads, None).unwrap();
            (ROOT_VIEWS.with(Cell::get), p.root.0.clone())
        };
        let (first, args) = run(0x7000_0180);
        assert_eq!(first, 1);
        assert_eq!(run(0x7000_0180), (0, args.clone()), "the same root view is not looked up again");
        assert_eq!(run(0x7000_0240).0, 1, "another address is");
        // An unrelated streaming remap leaves untouched root-view entries cached (#179).
        h.memory().mapped(0x7002_0000, 0x1_0000, &pool, 0x1_0000);
        assert_eq!(run(0x7000_0180), (0, args.clone()), "unrelated remap keeps cached entry");
        // Remapping the covering VA range invalidates the cached entry and resolves the new offset.
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x4000);
        assert_eq!(run(0x7000_0180).0, 1, "overlapping remap invalidates cached entry");
        // `root_buffer` follows the same range-scoped invalidation.
        let (_, gpu_a) = h.root_buffer(0x7000_0180).unwrap();
        h.memory().mapped(0x7004_0000, 0x1_0000, &pool, 0x1_0000);
        assert_eq!(h.root_buffer(0x7000_0180).unwrap().1, gpu_a, "unrelated remap keeps root_buffer");
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x6000);
        assert_ne!(h.root_buffer(0x7000_0180).unwrap().1, gpu_a, "overlapping remap updates root_buffer");
    }

    #[test]
    fn pixel_root_view_pairs_are_written_after_memory_vertex_stage() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use baremetal_shader::emit::{ROOT_SRV_VIEW, UserData};
        use baremetal_shader::RootType;

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let mem = vec![0u8; 0x2_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x1000, &pool, 0x2000);

        let root = vec![Some(Root::View(0x7000_0180))];
        let b = Binding {
            memory: true,
            ps: Some(Rc::new(Binding {
                dwords: 1,
                user_data: vec![UserData {
                    index: 0,
                    slot: 0,
                    root: RootType::Descriptor,
                    dword: ROOT_SRV_VIEW,
                }],
                ..Binding::default()
            })),
            ..Binding::default()
        };
        let mut p = Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: (0, 0),
            vertex: (0, 0),
            index: None,
            blit: (0, 0),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: (0, 0),
        };
        let mut bufs = Vec::new();
        let mut cbv_reads = Vec::new();
        let mut pass_slabs = arena::PassSlabs::default();

        h.bind_draw_args(
            &root,
            &b,
            &(Some(heap.clone()), None),
            None,
            &mut p,
            &mut bufs,
            &mut cbv_reads,
            &mut pass_slabs,
            None,
        )
        .unwrap();
        assert_eq!(heap.pairs.get().1, 2);
    }

    #[test]
    fn a_pool_view_resolves_without_rebuilding_the_mapping_list() {
        use super::super::memory::{PoolInfo, PoolObserver};
        let h = NativeHost::new(super::super::vertex_tests::Capture::default());
        let mem = vec![0u8; 0x2_0000].into_boxed_slice();
        let base = mem.as_ptr() as usize;
        let pool = PoolInfo { id: 1, base, len: mem.len(), memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);

        let (_, ptr, _) = h.resolve_pool_followed(0x7000_0180, 16).unwrap().expect("mapped");
        assert_eq!(ptr as usize, base + 0x2180);
        assert!(h.maps.borrow().is_none(), "a resolve should not snapshot all mappings");

        // Streaming maps another range and changes the generation: the next resolve finds it,
        // still without a snapshot, and an address in neither range resolves to nothing.
        h.memory().mapped(0x7002_0000, 0x1_0000, &pool, 0x1_0000);
        let (_, ptr, _) = h.resolve_pool_followed(0x7002_0040, 16).unwrap().expect("mapped");
        assert_eq!(ptr as usize, base + 0x1_0040);
        assert!(h.resolve_pool_followed(0x7001_5000, 16).unwrap().is_none());
        // A view running past its mapping goes to the multi-mapping resolver.
        assert!(h.resolve_pool_followed(0x7000_fff8, 16).unwrap().is_none());
        assert!(h.maps.borrow().is_none());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn twin_copies_before_fast_matches_legacy() {
        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        let desc = TextureDesc {
            render_target: true,
            unordered_access: true,
            ..TextureDesc::d2(Format::D32Float, 16, 16)
        };
        let depth = h.texture(&desc).unwrap();
        let other = h.texture(&TextureDesc::d2(Format::R32Float, 16, 16)).unwrap();
        let twin = Rc::new(Twin::new(&h.backend, &depth, &desc).unwrap());
        let plane = twin.planes[0].texture.clone();
        h.twins.borrow_mut().insert(101, Some(twin.clone()));
        let heap = h.heap(HeapKind::Resource, 0x1000, 32).unwrap();
        heap.depth_srvs.borrow_mut().insert(2, 101);
        heap.twin_srvs.borrow_mut().insert(4, 101);
        heap.twin_uavs.borrow_mut().insert(20, 101);
        for slot in [2, 4, 20] {
            heap.mark_slot_has_view(slot);
        }
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1, 1, 1],
            binding: Some(Binding { table_entries: vec![(0, 24)], ..Binding::default() }),
        });
        let c0 = Cmd::Dispatch {
            pso: pso.clone(),
            root: vec![Some(Root::Table(heap.clone(), 0))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        };
        let c1 = Cmd::Clear { color: Some((plane.clone(), [0.0; 4])), depth: None, rects: None };
        let c2 = Cmd::Clear { color: None, depth: Some((depth.clone(), Some(1.0), None)), rects: None };
        let c3 = Cmd::CopyTexture {
            src: depth.clone(),
            src_mip: 0,
            src_slice: 0,
            src_origin: [0; 3],
            size: [16, 16, 1],
            dst: other,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0; 3],
        };
        let c4 = Cmd::Dispatch {
            pso,
            root: vec![Some(Root::Table(heap, 1))],
            heaps: (None, None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        };
        let cmds = [&c0, &c1, &c2, &c3, &c4];
        let mut cut_legacy = vec![false; cmds.len()];
        h.twin_fast = super::super::command_verify::PrepMode::Off;
        let pre_legacy = h.twin_copies_before(&cmds, &mut cut_legacy);
        let newer_legacy = twin.newer.get();
        let copies_legacy = h.twin_copies();

        twin.newer.set(twin::DEPTH);
        h.twin_copies.set(0);
        let mut cut_fast = vec![false; cmds.len()];
        h.twin_fast = super::super::command_verify::PrepMode::On;
        let pre_fast = h.twin_copies_before(&cmds, &mut cut_fast);
        assert_eq!(cut_fast, cut_legacy);
        assert_eq!(twin.newer.get(), newer_legacy);
        assert_eq!(h.twin_copies(), copies_legacy);
        assert_eq!(pre_fast.len(), pre_legacy.len());
        for (a, b) in pre_fast.iter().zip(&pre_legacy) {
            assert_eq!(a.len(), b.len());
            for ((ta, da, wa), (tb, db, wb)) in a.iter().zip(b) {
                assert!(Rc::ptr_eq(ta, tb) && da == db && wa == wb);
            }
        }

        twin.newer.set(twin::DEPTH);
        h.twin_copies.set(0);
        let mut cut_verify = vec![false; cmds.len()];
        h.twin_fast = super::super::command_verify::PrepMode::Verify;
        let pre_verify = h.twin_copies_before(&cmds, &mut cut_verify);
        assert_eq!(cut_verify, cut_legacy);
        assert_eq!(twin.newer.get(), newer_legacy);
        assert_eq!(h.twin_copies(), copies_legacy);
        assert_eq!(pre_verify.len(), pre_legacy.len());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn twin_copies_before_fast_empty_index_fast_path_and_non_empty_correctness() {
        use baremetal_backend::resources::{DrawCall, DrawState, Topology};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        let desc = TextureDesc {
            render_target: true,
            unordered_access: true,
            ..TextureDesc::d2(Format::D32FloatS8, 16, 16)
        };
        let depth = h.texture(&desc).unwrap();
        let other = h.texture(&TextureDesc::d2(Format::R32Float, 16, 16)).unwrap();
        let empty_heap = h.heap(HeapKind::Resource, 0x2000, 32).unwrap();
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1, 1, 1],
            binding: Some(Binding { table_entries: vec![(0, 16)], ..Binding::default() }),
        });

        let d0 = Cmd::Dispatch {
            pso: pso.clone(),
            root: vec![Some(Root::Table(empty_heap.clone(), 0))],
            heaps: (Some(empty_heap.clone()), None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        };
        let d1 = Cmd::Dispatch {
            pso: pso.clone(),
            root: vec![Some(Root::Table(empty_heap.clone(), 4))],
            heaps: (Some(empty_heap.clone()), None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        };

        // 1) Tombstone-only `h.twins` (no active twin) early-outs with zero work.
        h.twins.borrow_mut().insert(99, None);
        let mut cut = vec![false; 2];
        assert!(h.twin_copies_before_fast(&[&d0, &d1], &mut cut, false).is_empty());
        assert_eq!(cut, vec![false, false]);

        // 2) Active twin present, but bound heap has empty twin_index -> fast-path skips cleanly.
        let twin = Rc::new(Twin::new(&h.backend, &depth, &desc).unwrap());
        let plane = twin.planes[0].texture.clone();
        h.twins.borrow_mut().insert(201, Some(twin.clone()));
        h.twins_version.set(h.twins_version.get().wrapping_add(1));
        twin.newer.set(twin::TWIN);
        let mut cut_empty = vec![false; 2];
        let pre_empty = h.twin_copies_before_fast(&[&d0, &d1], &mut cut_empty, false);
        assert!(pre_empty.is_empty());
        assert_eq!(cut_empty, vec![false, false]);
        assert_eq!(twin.newer.get(), twin::TWIN);
        assert_eq!(empty_heap.twin_index.borrow().min_slot, usize::MAX);

        // 3) Non-empty twin index across two heaps + repeated textures hitting `last_tex` matches legacy.
        let twin_heap = h.heap(HeapKind::Resource, 0x3000, 32).unwrap();
        twin_heap.depth_srvs.borrow_mut().insert(2, 201);
        twin_heap.twin_uavs.borrow_mut().insert(10, 201);
        twin_heap.mark_slot_has_view(2);
        twin_heap.mark_slot_has_view(10);

        let draw_depth = Cmd::Draw {
            pso: Rc::new(()),
            binding: Some(Rc::new(Binding { table_entries: vec![(0, 12)], ..Binding::default() })),
            topology: Topology::Triangles,
            root: vec![Some(Root::Table(twin_heap.clone(), 0))],
            heaps: (Some(twin_heap.clone()), None),
            targets: Targets { color: Rc::from([]), depth: Some(depth.clone()) },
            vertex: vec![],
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
        let copy_depth = Cmd::CopyTexture {
            src: depth.clone(),
            src_mip: 0,
            src_slice: 0,
            src_origin: [0; 3],
            size: [16, 16, 1],
            dst: other,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0; 3],
        };
        let clear_plane = Cmd::Clear { color: Some((plane, [0.0; 4])), depth: None, rects: None };
        let disp_twin = Cmd::Dispatch {
            pso,
            root: vec![Some(Root::Table(twin_heap.clone(), 0)), Some(Root::Table(empty_heap, 0))],
            heaps: (Some(twin_heap), None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        };

        let cmds = [&d0, &clear_plane, &draw_depth, &copy_depth, &copy_depth, &disp_twin];
        twin.newer.set(twin::DEPTH);
        h.twin_copies.set(0);
        let mut cut_legacy = vec![false; cmds.len()];
        h.twin_fast = super::super::command_verify::PrepMode::Off;
        let pre_legacy = h.twin_copies_before(&cmds, &mut cut_legacy);
        let newer_legacy = twin.newer.get();
        let copies_legacy = h.twin_copies();

        twin.newer.set(twin::DEPTH);
        h.twin_copies.set(0);
        let mut cut_fast = vec![false; cmds.len()];
        h.twin_fast = super::super::command_verify::PrepMode::On;
        let pre_fast = h.twin_copies_before(&cmds, &mut cut_fast);
        assert_eq!(cut_fast, cut_legacy);
        assert_eq!(twin.newer.get(), newer_legacy);
        assert_eq!(h.twin_copies(), copies_legacy);
        assert_eq!(pre_fast.len(), pre_legacy.len());
        for (a, b) in pre_fast.iter().zip(&pre_legacy) {
            assert_eq!(a.len(), b.len());
            for ((ta, da, wa), (tb, db, wb)) in a.iter().zip(b) {
                assert!(Rc::ptr_eq(ta, tb) && da == db && wa == wb);
            }
        }
    }

    /// `mirror_expected_batch` quick runs must match per-slot `mirror_record` bit-for-bit.
    #[cfg(target_os = "macos")]
    #[test]
    fn mirror_expected_batch_fast_quick_runs_match_ordered() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        fn setup() -> (
            NativeHost<super::mirror_tests::Recording>,
            Rc<NativeHeap<super::mirror_tests::Recording>>,
            Rc<NativeHeap<super::mirror_tests::Recording>>,
            Vec<u32>,
            Vec<u32>,
            [u8; 12],
        ) {
            let mut h = NativeHost::new(super::mirror_tests::Recording::default());
            h.dense_entries = true;
            h.fast_buffers = true;
            h.record_loads = true;
            h.cache_mirrors = true;
            h.quick_run = quick_run::Switch::new(PrepMode::Off);
            h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
            h.memory.mapped(
                0x7000_0000,
                65536,
                &PoolInfo {
                    id: 1,
                    base: 0x3000_0000,
                    len: 65536,
                    memory_entry: None,
                },
                0,
            );

            const N: usize = 32;
            let mut slots_a = vec![0u32; 8 * N];
            let mut slots_b = vec![0u32; 8 * N];
            let start_a = slots_a.as_mut_ptr() as u64;
            let start_b = slots_b.as_mut_ptr() as u64;
            let heap_a = h.heap(HeapKind::Resource, start_a, N).unwrap();
            let heap_b = h.heap(HeapKind::Resource, start_b, N).unwrap();
            heap_a.records.set(super::super::list::Records::Owned);
            heap_b.records.set(super::super::list::Records::Owned);

            let tex = h
                .backend
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
                .unwrap();
            let tex_key = 0xCACE_B001usize;
            h.register_texture(tex_key, &Rc::new(tex));
            let mut srv = [0u32; 10];
            (srv[0], srv[1], srv[5]) = (28, 4, 1);
            crate::descriptor::create_srv(
                std::ptr::null(),
                tex_key as crate::object::This,
                &srv,
                start_a,
            );
            let root = [Some(Root::Table(heap_a.clone(), 0))];
            let binding = Binding {
                table_entries: vec![(0, 1)],
                ..Binding::default()
            };
            h.remirror_tables(&root, Some(&binding));
            let cached_rec = record_at(start_a);
            assert!(h.mirror_cache.borrow().contains_key(&cached_rec));
            heap_a.mirrored.borrow_mut().clear();
            heap_a.pending_mirror.borrow_mut().clear();
            h.backend.clear_entry(&heap_a.heap, 0);

            for i in 0..N {
                let at_a = start_a + (i as u64) * 32;
                let at_b = start_b + (i as u64) * 32;
                match i % 8 {
                    0 | 1 => {
                        // SAFETY: both slot buffers own the heap for this test.
                        unsafe {
                            (at_a as *mut [u8; 12]).write_unaligned(cached_rec);
                            (at_b as *mut [u8; 12]).write_unaligned(cached_rec);
                        }
                    }
                    2 | 3 => {
                        record(at_a, View::Constant(0x7000_0000 + (i as u64) * 256, 256));
                        record(at_b, View::Constant(0x7000_0000 + (i as u64) * 256, 256));
                    }
                    4 => {
                        // empty / null
                    }
                    5 => {
                        slots_a[i * 8] = 0xDEAD_BEEF;
                        slots_a[i * 8 + 1] = 7;
                        slots_b[i * 8] = 0xDEAD_BEEF;
                        slots_b[i * 8 + 1] = 7;
                    }
                    6 => {
                        let other = 0xCACE_B100 + i;
                        let t = h
                            .backend
                            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                            .unwrap();
                        h.register_texture(other, &Rc::new(t));
                        let mut d = [0u32; 10];
                        (d[0], d[1], d[5]) = (28, 4, 1);
                        crate::descriptor::create_srv(
                            std::ptr::null(),
                            other as crate::object::This,
                            &d,
                            at_a,
                        );
                        // SAFETY: copy the 12-byte record onto heap_b.
                        unsafe {
                            (at_b as *mut [u8; 12])
                                .write_unaligned((at_a as *const [u8; 12]).read_unaligned());
                        }
                    }
                    _ => {
                        // Intentionally mismatched `want` below: leave a buffer view.
                        record(at_a, View::Constant(0x7000_1000 + (i as u64) * 64, 64));
                        record(at_b, View::Constant(0x7000_1000 + (i as u64) * 64, 64));
                    }
                }
            }
            (h, heap_a, heap_b, slots_a, slots_b, cached_rec)
        }

        let (h, heap_a, heap_b, slots_a, slots_b, _cached) = setup();
        const N: usize = 32;
        let step = NativeHost::<super::mirror_tests::Recording>::step(HeapKind::Resource);
        let mut ops_a = Vec::with_capacity(N * 2);
        let mut ops_b = Vec::with_capacity(N * 2);
        for (heap, start, ops) in [
            (&heap_a, heap_a.start, &mut ops_a),
            (&heap_b, heap_b.start, &mut ops_b),
        ] {
            for i in 0..N {
                let handle = start + i as u64 * step;
                let want = if i % 8 == 7 {
                    [0xFF; 12] // mismatched: batch and ordered both skip
                } else {
                    record_at(handle)
                };
                ops.push(((*heap).clone(), i, handle, true, want));
            }
        }

        let memory = h.memory.generation();
        let epoch = h.resources_epoch.get();
        assert!(h.mirror_expected_batch(&ops_a).is_empty());
        for &(_, index, handle, _, want) in &ops_b {
            let record = unsafe { record_loaded(handle) };
            if !same_record(&record, &want) {
                continue;
            }
            if h.mirror_current(&heap_b, index, record, memory, epoch)
                || ((record == [0; 12] || is_freelist_slot(&record, heap_b.count))
                    && !heap_b.mirrored.borrow().contains_key(&index))
            {
                continue;
            }
            h.mirror_record(&heap_b, index, record, memory, epoch).unwrap();
        }

        for i in 0..N {
            assert_eq!(
                h.backend.argument_words(&heap_a.heap, i),
                h.backend.argument_words(&heap_b.heap, i),
                "argument words mismatch at slot {i}"
            );
            let mask = !(STAMP_NO_TITLE | STAMP_NO_IMAGE);
            let sa = heap_a.mirrored.borrow().get(&i).map(|s| (s.record, s.memory, s.resources(), s.flags.get() & mask));
            let sb = heap_b.mirrored.borrow().get(&i).map(|s| (s.record, s.memory, s.resources(), s.flags.get() & mask));
            assert_eq!(sa, sb, "mirrored stamp mismatch at slot {i}");
            assert_eq!(
                heap_a.pending_mirror.borrow().get(&i).map(|(r, m, e)| (*r, *m, *e)),
                heap_b.pending_mirror.borrow().get(&i).map(|(r, m, e)| (*r, *m, *e)),
                "pending mismatch at slot {i}"
            );
        }
        let _ = (slots_a, slots_b);
    }

    /// Parallel `mirror_cache` pre-lookup (≥512 slots) must match the serial classify path bit-for-bit.
    #[cfg(target_os = "macos")]
    #[test]
    fn mirror_tests_parallel_cache_prelookup_matches_serial() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::Off);
        h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 512;
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let tex_key = 0xCACE_0001usize;
        h.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            start,
        );
        // Seed mirror_cache via a normal remirror of the texture slot.
        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        h.remirror_tables(&root, Some(&binding));
        let cached_rec = record_at(start);
        assert!(h.mirror_cache.borrow().contains_key(&cached_rec));

        // Mixed changed span: Cached copies, Nothing (foreign), Buffer, General (texture not cached).
        for i in 0..N {
            let at = start + (i as u64) * 32;
            match i {
                0..=3 => {
                    // SAFETY: `slots` owns this heap for the test.
                    unsafe {
                        (at as *mut [u8; 12]).write_unaligned(cached_rec);
                    }
                    heap.mirrored.borrow_mut().remove(&i);
                }
                4..=7 => {
                    slots[i * 8] = 0xDEAD_BEEF;
                    slots[i * 8 + 1] = 7;
                    heap.clear_cleared_zero(i);
                }
                8..=11 => {
                    record(at, View::Constant(0x7000_0000 + (i as u64) * 256, 256));
                    heap.mirrored.borrow_mut().remove(&i);
                }
                12..=15 => {
                    let other = 0xCACE_00F0 + i;
                    let t = h
                        .backend
                        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                        .unwrap();
                    h.register_texture(other, &Rc::new(t));
                    let mut d = [0u32; 10];
                    (d[0], d[1], d[5]) = (28, 4, 1);
                    crate::descriptor::create_srv(
                        std::ptr::null(),
                        other as crate::object::This,
                        &d,
                        at,
                    );
                    heap.mirrored.borrow_mut().remove(&i);
                }
                _ => {}
            }
        }

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };
        let mut quick_par = Vec::new();
        let mut hits_par = Vec::new();
        h.classify_changes_tiled_guest(
            &heap,
            0,
            N,
            deps,
            &mut quick_par,
            &mut hits_par,
            None,
            PrepMode::Off,
        );

        let mut quick_ser = Vec::new();
        let mut hits_ser = Vec::new();
        let step = NativeHost::<super::mirror_tests::Recording>::step(HeapKind::Resource) as usize;
        h.classify_changes(
            &heap,
            0..N,
            deps,
            &mut quick_ser,
            Some(&mut hits_ser),
            None,
            |index| {
                let rec = record_at(start + (index * step) as u64);
                (rec, true, None)
            },
        );

        fn tag(q: &Quick) -> u8 {
            match q {
                Quick::Cached(_) => 0,
                Quick::Buffer { .. } => 1,
                Quick::Nothing { .. } => 2,
                Quick::General => 3,
                Quick::VerifyForeign => 4,
            }
        }
        assert_eq!(quick_par.len(), quick_ser.len());
        assert!(
            quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Cached(_))),
            "parallel path must emit Quick::Cached hits"
        );
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Nothing { .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Buffer { .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::General)));
        for ((i_a, r_a, k_a), (i_b, r_b, k_b)) in quick_par.iter().zip(quick_ser.iter()) {
            assert_eq!(i_a, i_b);
            assert_eq!(r_a, r_b);
            assert_eq!(tag(k_a), tag(k_b), "slot {i_a} kind mismatch");
            if let (Quick::Cached(a), Quick::Cached(b)) = (k_a, k_b) {
                assert!(Rc::ptr_eq(&hits_par[*a as usize], &hits_ser[*b as usize]));
            }
        }
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn classify_spans_guest_matches_serial_per_span() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::Off);
        h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 2048;
        const SPAN_LEN: usize = 27;
        const SPAN_COUNT: usize = 20;
        const STRIDE: usize = 100; // 27 used + 73 gap → disjoint
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let tex_key = 0xCACE_0001usize;
        h.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            start,
        );
        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        h.remirror_tables(&root, Some(&binding));
        let cached_rec = record_at(start);
        assert!(h.mirror_cache.borrow().contains_key(&cached_rec));

        let mut spans = Vec::with_capacity(SPAN_COUNT);
        for s in 0..SPAN_COUNT {
            let base = s * STRIDE;
            assert!(base + SPAN_LEN <= N);
            spans.push(base..base + SPAN_LEN);
            for j in 0..SPAN_LEN {
                let i = base + j;
                let at = start + (i as u64) * 32;
                match j % 5 {
                    0 => {
                        // SAFETY: `slots` owns this heap for the test.
                        unsafe {
                            (at as *mut [u8; 12]).write_unaligned(cached_rec);
                        }
                        heap.mirrored.borrow_mut().remove(&i);
                    }
                    1 => {
                        slots[i * 8] = 0xDEAD_BEEF;
                        slots[i * 8 + 1] = 7;
                        heap.clear_cleared_zero(i);
                    }
                    2 => {
                        record(
                            at,
                            View::Constant(0x7000_0000 + ((i % 200) as u64) * 256, 256),
                        );
                        heap.mirrored.borrow_mut().remove(&i);
                    }
                    3 => {
                        let other = 0xCACE_0100 + i;
                        let t = h
                            .backend
                            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                            .unwrap();
                        h.register_texture(other, &Rc::new(t));
                        let mut d = [0u32; 10];
                        (d[0], d[1], d[5]) = (28, 4, 1);
                        crate::descriptor::create_srv(
                            std::ptr::null(),
                            other as crate::object::This,
                            &d,
                            at,
                        );
                        heap.mirrored.borrow_mut().remove(&i);
                    }
                    _ => {
                        // Stale stamp over cleared bytes → Nothing::Empty (post-join fast path).
                        heap.mirrored.borrow_mut().insert(
                            i,
                            MirrorStamp::new(
                                [0x11; 12],
                                h.memory.generation(),
                                h.resources_epoch.get(),
                                false,
                                false,
                                false,
                                None,
                            ),
                        );
                    }
                }
            }
        }
        let total: usize = spans.iter().map(|r| r.end - r.start).sum();
        assert!(total >= 256, "need ≥256 slots to exercise multi-span parallel");
        assert_eq!(total, SPAN_COUNT * SPAN_LEN);

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };

        let mut quick_ser = Vec::new();
        let mut hits_ser = Vec::new();
        for span in &spans {
            h.classify_changes_tiled_guest(
                &heap,
                span.start,
                span.end,
                deps,
                &mut quick_ser,
                &mut hits_ser,
                None,
                PrepMode::Off,
            );
        }

        // Re-seed stamp removals for a second classify from the same record bytes.
        for span in &spans {
            for i in span.clone() {
                match (i - span.start) % 5 {
                    0 | 2 | 3 => {
                        heap.mirrored.borrow_mut().remove(&i);
                    }
                    1 => heap.clear_cleared_zero(i),
                    _ => {
                        heap.mirrored.borrow_mut().insert(
                            i,
                            MirrorStamp::new(
                                [0x11; 12],
                                deps.memory,
                                deps.resources,
                                false,
                                false,
                                false,
                                None,
                            ),
                        );
                    }
                }
            }
        }

        let mut quick_par = Vec::new();
        let mut hits_par = Vec::new();
        h.classify_spans_guest(
            &heap,
            &spans,
            deps,
            &mut quick_par,
            &mut hits_par,
            None,
            PrepMode::Off,
        );

        fn tag(q: &Quick) -> u8 {
            match q {
                Quick::Cached(_) => 0,
                Quick::Buffer { .. } => 1,
                Quick::Nothing { kind: Nothing::Empty, .. } => 2,
                Quick::Nothing { kind: Nothing::Foreign, .. } => 3,
                Quick::Nothing { .. } => 4,
                Quick::General => 5,
                Quick::VerifyForeign => 6,
            }
        }
        assert_eq!(quick_par.len(), quick_ser.len());
        assert!(
            quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Cached(_))),
            "multi-span path must emit Quick::Cached hits"
        );
        assert!(
            quick_par
                .iter()
                .any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Foreign, .. })),
            "multi-span path must emit Foreign hits"
        );
        assert!(
            quick_par
                .iter()
                .any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Empty, .. })),
            "multi-span path must emit Empty hits"
        );
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Buffer { .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::General)));
        for ((i_a, r_a, k_a), (i_b, r_b, k_b)) in quick_par.iter().zip(quick_ser.iter()) {
            assert_eq!(i_a, i_b);
            assert_eq!(r_a, r_b);
            assert_eq!(tag(k_a), tag(k_b), "slot {i_a} kind mismatch");
            if let (Quick::Cached(a), Quick::Cached(b)) = (k_a, k_b) {
                assert!(Rc::ptr_eq(&hits_par[*a as usize], &hits_ser[*b as usize]));
            }
        }
        let _ = slots;
    }

    /// A single merged 2048-slot span must match serial `classify_changes_tiled_guest` bit-for-bit
    /// (parallel tile path when `total_slots >= min`, not gated on `spans.len() > 1`).
    #[cfg(target_os = "macos")]
    #[test]
    fn classify_spans_guest_single_large_span_matches_serial() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::Off);
        h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 2048;
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let tex_key = 0xCACE_0002usize;
        h.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            start,
        );
        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        h.remirror_tables(&root, Some(&binding));
        let cached_rec = record_at(start);
        assert!(h.mirror_cache.borrow().contains_key(&cached_rec));

        for i in 0..N {
            let at = start + (i as u64) * 32;
            match i % 5 {
                0 => {
                    // SAFETY: `slots` owns this heap for the test.
                    unsafe {
                        (at as *mut [u8; 12]).write_unaligned(cached_rec);
                    }
                    heap.mirrored.borrow_mut().remove(&i);
                }
                1 => {
                    slots[i * 8] = 0xDEAD_BEEF;
                    slots[i * 8 + 1] = 7;
                    heap.clear_cleared_zero(i);
                }
                2 => {
                    record(
                        at,
                        View::Constant(0x7000_0000 + ((i % 200) as u64) * 256, 256),
                    );
                    heap.mirrored.borrow_mut().remove(&i);
                }
                3 => {
                    let other = 0xCACE_0200 + i;
                    let t = h
                        .backend
                        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                        .unwrap();
                    h.register_texture(other, &Rc::new(t));
                    let mut d = [0u32; 10];
                    (d[0], d[1], d[5]) = (28, 4, 1);
                    crate::descriptor::create_srv(
                        std::ptr::null(),
                        other as crate::object::This,
                        &d,
                        at,
                    );
                    heap.mirrored.borrow_mut().remove(&i);
                }
                _ => {
                    // Stale stamp over cleared bytes → Nothing::Empty (post-join fast path).
                    heap.mirrored.borrow_mut().insert(
                        i,
                        MirrorStamp::new(
                            [0x11; 12],
                            h.memory.generation(),
                            h.resources_epoch.get(),
                            false,
                            false,
                            false,
                            None,
                        ),
                    );
                }
            }
        }

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };

        let mut quick_ser = Vec::new();
        let mut hits_ser = Vec::new();
        h.classify_changes_tiled_guest(
            &heap,
            0,
            N,
            deps,
            &mut quick_ser,
            &mut hits_ser,
            None,
            PrepMode::Off,
        );

        for i in 0..N {
            match i % 5 {
                0 | 2 | 3 => {
                    heap.mirrored.borrow_mut().remove(&i);
                }
                1 => heap.clear_cleared_zero(i),
                _ => {
                    heap.mirrored.borrow_mut().insert(
                        i,
                        MirrorStamp::new(
                            [0x11; 12],
                            deps.memory,
                            deps.resources,
                            false,
                            false,
                            false,
                            None,
                        ),
                    );
                }
            }
        }

        let mut quick_par = Vec::new();
        let mut hits_par = Vec::new();
        h.classify_spans_guest(
            &heap,
            &[0..N],
            deps,
            &mut quick_par,
            &mut hits_par,
            None,
            PrepMode::Off,
        );

        fn tag(q: &Quick) -> u8 {
            match q {
                Quick::Cached(_) => 0,
                Quick::Buffer { .. } => 1,
                Quick::Nothing { kind: Nothing::Empty, .. } => 2,
                Quick::Nothing { kind: Nothing::Foreign, .. } => 3,
                Quick::Nothing { .. } => 4,
                Quick::General => 5,
                Quick::VerifyForeign => 6,
            }
        }
        assert_eq!(quick_par.len(), quick_ser.len());
        assert!(
            quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Cached(_))),
            "single-span parallel path must emit Quick::Cached hits"
        );
        assert!(
            quick_par
                .iter()
                .any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Foreign, .. })),
            "single-span parallel path must emit Foreign hits"
        );
        assert!(
            quick_par
                .iter()
                .any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Empty, .. })),
            "single-span parallel path must emit Empty hits"
        );
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Buffer { .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::General)));
        for ((i_a, r_a, k_a), (i_b, r_b, k_b)) in quick_par.iter().zip(quick_ser.iter()) {
            assert_eq!(i_a, i_b);
            assert_eq!(r_a, r_b);
            assert_eq!(tag(k_a), tag(k_b), "slot {i_a} kind mismatch");
            if let (Quick::Cached(a), Quick::Cached(b)) = (k_a, k_b) {
                assert!(Rc::ptr_eq(&hits_par[*a as usize], &hits_ser[*b as usize]));
            }
        }
        let _ = slots;
    }

    /// Under `BAREMETAL_OFFLOCK_PREP=1` / `BAREMETAL_TITLE_SPLIT=1`, the restored 6-thread
    /// parallel `classify_changes_tiled_guest` path (with `TITLE` unlocked under `PREP_GATE`)
    /// produces bit-identical classifications and `CachedMirror` hits vs serial `select_changed`
    /// + `classify_changes` across a 1024-slot multi-tile guest heap.
    #[cfg(target_os = "macos")]
    #[test]
    fn offlock_prep_parallel_tiled_guest_matches_serial_bit_for_bit() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use super::super::offlock_prep::{prefer_parallel_tiled_guest, with_unlock_for_test};
        use mirror_cache::PrepMode;

        // Routing predicate truth table.
        assert!(prefer_parallel_tiled_guest(false, true, true, true, false));
        assert!(!prefer_parallel_tiled_guest(true, true, true, true, false));
        assert!(!prefer_parallel_tiled_guest(false, false, true, true, false));
        assert!(!prefer_parallel_tiled_guest(false, true, false, true, false));
        assert!(!prefer_parallel_tiled_guest(false, true, true, false, false));
        assert!(!prefer_parallel_tiled_guest(false, true, true, true, true));

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::Off);
        h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        h.memory.mapped(
            0x7100_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3100_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 1024;
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let tex_key = 0xCAFE_0001usize;
        h.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            start,
        );
        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        h.remirror_tables(&root, Some(&binding));
        let cached_rec = record_at(start);
        assert!(h.mirror_cache.borrow().contains_key(&cached_rec));

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };

        for i in 0..N {
            let at = start + (i as u64) * 32;
            match i % 6 {
                0 => {
                    // Cached SRV (worker-side `pre_cached` lookup).
                    // SAFETY: `slots` backs `heap` for the duration of this test.
                    unsafe {
                        (at as *mut [u8; 12]).write_unaligned(cached_rec);
                    }
                    heap.mirrored.borrow_mut().remove(&i);
                }
                1 => {
                    // Foreign non-view bytes.
                    slots[i * 8] = 0xDEAD_BEEF;
                    slots[i * 8 + 1] = 7;
                    heap.mirrored.borrow_mut().remove(&i);
                    heap.clear_cleared_zero(i);
                }
                2 => {
                    // Fresh CBV (Quick::Buffer).
                    record(
                        at,
                        View::Constant(0x7100_0000 + ((i % 200) as u64) * 256, 256),
                    );
                    heap.mirrored.borrow_mut().remove(&i);
                }
                3 => {
                    // Fresh uncached SRV (Quick::General).
                    let other = 0xCAFE_1000 + i;
                    let t = h
                        .backend
                        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                        .unwrap();
                    h.register_texture(other, &Rc::new(t));
                    let mut d = [0u32; 10];
                    (d[0], d[1], d[5]) = (28, 4, 1);
                    crate::descriptor::create_srv(
                        std::ptr::null(),
                        other as crate::object::This,
                        &d,
                        at,
                    );
                    heap.mirrored.borrow_mut().remove(&i);
                }
                4 => {
                    // Stale stamp over zeroed bytes (Nothing::Empty).
                    slots[i * 8..i * 8 + 8].fill(0);
                    heap.mirrored.borrow_mut().insert(
                        i,
                        MirrorStamp::new(
                            [0x11; 12],
                            deps.memory,
                            deps.resources,
                            false,
                            false,
                            false,
                            None,
                        ),
                    );
                }
                _ => {
                    // Unchanged current stamp (must be skipped).
                    // SAFETY: `slots` backs `heap` for the duration of this test.
                    unsafe {
                        (at as *mut [u8; 12]).write_unaligned(cached_rec);
                    }
                    heap.mirrored.borrow_mut().insert(
                        i,
                        MirrorStamp::new(
                            cached_rec,
                            deps.memory,
                            deps.resources,
                            false,
                            false,
                            false,
                            None,
                        ),
                    );
                }
            }
        }

        // Recompute `deps` and re-stamp unchanged/stale entries at the final `resources_epoch`.
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };
        for i in 0..N {
            if i % 6 == 4 || i % 6 == 5 {
                let rec = if i % 6 == 4 { [0x11; 12] } else { cached_rec };
                heap.mirrored.borrow_mut().insert(
                    i,
                    MirrorStamp::new(rec, deps.memory, deps.resources, false, false, false, None),
                );
            }
        }

        // 1. Serial offlock fallback: select_changed_indices_serial + classify_changes.
        let indices: Vec<usize> = (0..N).collect();
        let mut records = Vec::with_capacity(N);
        let mut guest_present = Vec::with_capacity(N);
        for &i in &indices {
            let (rec, _, guest) = h.scan_record(&heap, i, true, None, true);
            records.push(rec);
            guest_present.push(guest.is_some());
        }
        let changed =
            h.select_changed_indices_serial(&heap, &indices, &records, &guest_present, deps);
        let mut quick_ser = Vec::new();
        let mut hits_ser = Vec::new();
        h.classify_changes(
            &heap,
            changed.iter().map(|&i| indices[i]),
            deps,
            &mut quick_ser,
            Some(&mut hits_ser),
            None,
            |i| h.scan_record(&heap, i, true, None, true),
        );

        // 2. Parallel offlock tiled-guest path under `unlock_enabled() == true`.
        let mut quick_par = Vec::new();
        let mut hits_par = Vec::new();
        with_unlock_for_test(true, || {
            h.classify_changes_tiled_guest(
                &heap,
                0,
                N,
                deps,
                &mut quick_par,
                &mut hits_par,
                None,
                PrepMode::Off,
            );
        });

        fn tag(q: &Quick) -> u8 {
            match q {
                Quick::Cached(_) => 0,
                Quick::Buffer { .. } => 1,
                Quick::Nothing { kind: Nothing::Empty, .. } => 2,
                Quick::Nothing { kind: Nothing::Foreign, .. } => 3,
                Quick::Nothing { .. } => 4,
                Quick::General => 5,
                Quick::VerifyForeign => 6,
            }
        }

        assert_eq!(quick_par.len(), quick_ser.len());
        assert!(quick_par.len() < N, "unchanged stamped entries must be skipped");
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Cached(_))));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Buffer { .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::General)));
        assert!(quick_par
            .iter()
            .any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Foreign, .. })));
        assert!(quick_par
            .iter()
            .any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Empty, .. })));
        for ((i_a, r_a, k_a), (i_b, r_b, k_b)) in quick_par.iter().zip(quick_ser.iter()) {
            assert_eq!(i_a, i_b);
            assert_eq!(r_a, r_b);
            assert_eq!(tag(k_a), tag(k_b), "slot {i_a} kind mismatch");
            if let (Quick::Cached(a), Quick::Cached(b)) = (k_a, k_b) {
                assert!(Rc::ptr_eq(&hits_par[*a as usize], &hits_ser[*b as usize]));
            }
        }
        let _ = slots;
    }

    /// 12 small 64-slot tables (each < 256 min_slots, total = 768 >= 256) batched via
    /// `classify_spans_guest` under `OFFLOCK_PREP` / `TITLE_SPLIT` unlock must match serial
    /// per-table `classify_changes_tiled_guest` bit-for-bit.
    #[cfg(target_os = "macos")]
    #[test]
    fn classify_spans_guest_twelve_small_tables_matches_serial_under_title_unlock() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use crate::native::offlock_prep::with_unlock_for_test;
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::On);
        h.remirror_fast = quick_run::Switch::new(PrepMode::On);
        h.memory.mapped(
            0x7400_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3400_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const TABLES: usize = 12;
        const TABLE_LEN: usize = 64;
        const STRIDE: usize = 96; // 64 used + 32 gap → 12 disjoint small tables (total = 768 >= 256)
        const N: usize = TABLES * STRIDE;
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let tex_key = 0xCACE_0012usize;
        h.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            start,
        );
        let cached_rec: [u8; 12] = unsafe { std::slice::from_raw_parts(start as *const u8, 12) }
            .try_into()
            .unwrap();
        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        h.remirror_tables(&root, Some(&binding));

        let write_rec = |i: usize, r: [u8; 12]| {
            let dst = unsafe { std::slice::from_raw_parts_mut((start as *mut u8).add(i * 32), 12) };
            dst.copy_from_slice(&r);
        };

        let uncached_tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
            .unwrap();
        let uncached_key = 0xCACE_9012usize;
        h.register_texture(uncached_key, &Rc::new(uncached_tex));
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };
        let mut spans = Vec::with_capacity(TABLES);
        for t in 0..TABLES {
            let base = t * STRIDE;
            spans.push(base..base + TABLE_LEN);
            for off in 0..TABLE_LEN {
                let i = base + off;
                let at = start + (i as u64) * 32;
                match off % 6 {
                    0 => write_rec(i, cached_rec),
                    1 => record(at, View::Constant(0x7400_0000, 256)),
                    2 => {
                        crate::descriptor::create_srv(
                            std::ptr::null(),
                            uncached_key as crate::object::This,
                            &srv,
                            at,
                        );
                    }
                    3 => {
                        write_rec(i, [0xEF, 0xBE, 0xAD, 0xDE, 7, 0, 0, 0, 0, 0, 0, 0]);
                        heap.clear_cleared_zero(i);
                    }
                    4 => {
                        write_rec(i, [0u8; 12]);
                        heap.mirrored.borrow_mut().insert(
                            i,
                            MirrorStamp::new([0x22; 12], deps.memory, deps.resources, false, false, false, None),
                        );
                    }
                    _ => write_rec(i, [0u8; 12]),
                }
            }
        }

        // Serial baseline: 12 separate 64-slot calls (each < 256 min_slots → single-threaded).
        let mut quick_ser = Vec::new();
        let mut hits_ser = Vec::new();
        for span in &spans {
            h.classify_changes_tiled_guest(
                &heap,
                span.start,
                span.end,
                deps,
                &mut quick_ser,
                &mut hits_ser,
                None,
                PrepMode::On,
            );
        }

        // Parallel batched path: 1 call over all 12 spans (768 >= 256) with TITLE unlocked.
        let mut quick_par = Vec::new();
        let mut hits_par = Vec::new();
        with_unlock_for_test(true, || {
            h.classify_spans_guest(
                &heap,
                &spans,
                deps,
                &mut quick_par,
                &mut hits_par,
                None,
                PrepMode::On,
            );
        });

        fn tag(q: &Quick) -> u8 {
            match q {
                Quick::Cached(_) => 0,
                Quick::Buffer { .. } => 1,
                Quick::Nothing { kind: Nothing::Empty, .. } => 2,
                Quick::Nothing { kind: Nothing::Foreign, .. } => 3,
                Quick::Nothing { .. } => 4,
                Quick::General => 5,
                Quick::VerifyForeign => 6,
            }
        }
        assert_eq!(quick_par.len(), quick_ser.len());
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Cached(_))));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Buffer { .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::General)));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Foreign, .. })));
        assert!(quick_par.iter().any(|(_, _, k)| matches!(k, Quick::Nothing { kind: Nothing::Empty, .. })));
        for ((i_a, r_a, k_a), (i_b, r_b, k_b)) in quick_par.iter().zip(quick_ser.iter()) {
            assert_eq!(i_a, i_b);
            assert_eq!(r_a, r_b);
            assert_eq!(tag(k_a), tag(k_b), "slot {i_a} kind mismatch");
            if let (Quick::Cached(a), Quick::Cached(b)) = (k_a, k_b) {
                assert!(Rc::ptr_eq(&hits_par[*a as usize], &hits_ser[*b as usize]));
            }
        }
        let _ = slots;
    }

    /// Flat-slab parallel prep matches serial `prep` bit-for-bit and reuses worker capacity cleanly.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_prep_zero_alloc_slab_matches_serial_and_reuses_cleanly() {
        use baremetal_backend::resources::{DrawCall, DrawState, Topology};
        use baremetal_shader::emit::UserData;
        use baremetal_shader::RootType;
        use super::super::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;

        let mem = vec![0u8; 0x4_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x2_0000, &pool, 0x2000);
        let heap = h.heap(HeapKind::Resource, 0x1000, 64).unwrap();

        let cached_va = 0x7000_0180u64;
        let uncached_va = 0x7000_0F00u64;
        // Warm memo for the cached root view so parallel workers hit without Rc work.
        let _ = h.root_buffer(cached_va).unwrap();

        let const_binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                unbounded_textures: false,
                unbounded_buffers: false,
                bounded: vec![],
            },
            ..Binding::default()
        };
        let table_binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Table,
                dword: 0,
            }],
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                unbounded_textures: false,
                unbounded_buffers: false,
                bounded: vec![StageHeapElem::Table {
                    slot: 0,
                    offset: 0,
                    writes: false,
                }],
            },
            ..Binding::default()
        };
        let cached_view_binding = Binding {
            dwords: 0,
            views: vec![(0, super::super::list::View::Cbv)],
            heap_access: StageHeapAccess::default(),
            ..Binding::default()
        };
        let uncached_view_binding = Binding {
            dwords: 0,
            views: vec![(0, super::super::list::View::Cbv)],
            heap_access: StageHeapAccess::default(),
            ..Binding::default()
        };
        let unbounded_binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            heap_access: StageHeapAccess {
                unbounded: true,
                unbounded_writes: false,
                unbounded_textures: true,
                unbounded_buffers: true,
                bounded: vec![],
            },
            ..Binding::default()
        };
        let vs_ps_binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            ps: Some(Rc::new(Binding {
                dwords: 4,
                user_data: vec![UserData {
                    index: 0,
                    slot: 0,
                    root: RootType::Constants,
                    dword: 0,
                }],
                heap_access: StageHeapAccess {
                    unbounded: true,
                    unbounded_writes: false,
                    unbounded_textures: true,
                    unbounded_buffers: true,
                    bounded: vec![],
                },
                ..Binding::default()
            })),
            ps_heap_access: Some(StageHeapAccess {
                unbounded: true,
                unbounded_writes: false,
                unbounded_textures: true,
                unbounded_buffers: true,
                bounded: vec![],
            }),
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                unbounded_textures: false,
                unbounded_buffers: false,
                bounded: vec![],
            },
            ..Binding::default()
        };

        let dispatch = |binding: Binding, root: Vec<Option<Root<_>>>, heaps: bool| {
            Cmd::Dispatch {
                pso: Rc::new(ComputePso {
                    pso: (),
                    threads: [1, 1, 1],
                    binding: Some(binding),
                }),
                root,
                heaps: (heaps.then(|| heap.clone()), None),
                groups: [1, 1, 1],
                threads: [4, 1, 1],
                indirect: None,
                count: None,
                records: (0, 1),
            }
        };
        let draw = |binding: Binding, root: Vec<Option<Root<_>>>, heaps: bool| {
            let rt = Rc::new(1usize);
            Cmd::Draw {
                pso: Rc::new(()),
                binding: Some(Rc::new(binding)),
                topology: Topology::Triangles,
                root,
                heaps: (heaps.then(|| heap.clone()), None),
                targets: Targets {
                    color: Rc::from([rt]),
                    depth: None,
                },
                vertex: vec![],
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
            }
        };

        let mut cmds: Vec<Cmd<_>> = Vec::with_capacity(128);
        for i in 0..128 {
            match i % 6 {
                0 => cmds.push(dispatch(
                    const_binding.clone(),
                    vec![Some(Root::Constants(vec![i as u32, 1, 2, 3]))],
                    false,
                )),
                1 => cmds.push(dispatch(
                    table_binding.clone(),
                    vec![Some(Root::Table(heap.clone(), (i % 8) as usize))],
                    true,
                )),
                2 => cmds.push(dispatch(
                    cached_view_binding.clone(),
                    vec![Some(Root::View(cached_va))],
                    false,
                )),
                3 => cmds.push(dispatch(
                    uncached_view_binding.clone(),
                    vec![Some(Root::View(uncached_va.wrapping_add((i as u64) * 0x40)))],
                    false,
                )),
                4 => cmds.push(draw(
                    vs_ps_binding.clone(),
                    vec![Some(Root::Constants(vec![7, 8, 9, 10]))],
                    true,
                )),
                _ => cmds.push(dispatch(
                    unbounded_binding.clone(),
                    vec![Some(Root::Constants(vec![11, 12, 13, 14]))],
                    true,
                )),
            }
        }
        assert_eq!(cmds.len(), 128);

        #[derive(Clone, PartialEq, Eq, Debug)]
        struct Snap {
            root: Vec<u8>,
            ps_root: Option<Vec<u8>>,
            ranges: Vec<HeapRange>,
            cbv: Vec<(u64, u64)>,
            buf_gpus: Vec<u64>,
            heap_all_stages: u8,
            heap_all_writes: bool,
            heap_ranges_complete: bool,
            untracked: bool,
            needs_heap: bool,
        }
        let snap = |p: &Prep<_>, arena: &arena::PrepArena<_>| Snap {
            root: p.root.0.clone(),
            ps_root: p.ps_root.as_ref().map(|r| r.0.clone()),
            ranges: arena.heap_ranges[p.heap_ranges.0..p.heap_ranges.1].to_vec(),
            cbv: arena.root_cbv_reads[p.root_cbv_reads.0..p.root_cbv_reads.1].to_vec(),
            buf_gpus: arena.prep_bufs[p.bufs.0..p.bufs.1]
                .iter()
                .map(|b| Rc::as_ptr(b) as usize as u64)
                .collect(),
            heap_all_stages: p.heap_all_stages,
            heap_all_writes: p.heap_all_writes,
            heap_ranges_complete: p.heap_ranges_complete,
            untracked: p.untracked_resources,
            needs_heap: p.heap.is_some(),
        };

        let run_serial = |h: &NativeHost<_>, cmds: &[Cmd<_>]| {
            let mut arena = arena::SubmitArena::default();
            let mut check = descriptor_batch::Check::default();
            let mut out = Vec::with_capacity(cmds.len());
            for c in cmds {
                let p = h.prep(c, &mut arena.prep, &mut arena.pass, &mut check).unwrap();
                out.push(snap(&p, &arena.prep));
                if let Some(ps) = p.ps_root {
                    arena.pass.recycle_root(ps);
                }
                arena.pass.recycle_root(p.root);
            }
            arena.clear();
            out
        };

        let run_parallel = |h: &NativeHost<_>,
                            cmds: &[Cmd<_>],
                            scratch_out: &mut arena::ParallelPrepScratch<_>| {
            let mut arena = arena::SubmitArena::default();
            // Move any prior capacity into this arena's scratch, then fill.
            std::mem::swap(&mut arena.parallel_prep, scratch_out);
            arena.parallel_prep.candidates.clear();
            arena.parallel_prep.pods.clear();
            for w in &mut arena.parallel_prep.workers {
                w.clear();
            }
            arena.parallel_prep.resolved_bufs.clear();
            for c in cmds {
                arena
                    .parallel_prep
                    .candidates
                    .push(c as *const Cmd<_> as *const ());
            }
            assert!(
                h.parallel_prep_fill(&mut arena.parallel_prep, true, true),
                "parallel prep fill must succeed (forced + inline)"
            );
            assert_eq!(arena.parallel_prep.pods.len(), cmds.len());
            let mut check = descriptor_batch::Check::default();
            let mut out = Vec::with_capacity(cmds.len());
            for (i, c) in cmds.iter().enumerate() {
                let pod = arena.parallel_prep.pods[i];
                let p = h
                    .prep_with_pod(
                        c,
                        &mut arena.prep,
                        &mut arena.pass,
                        &mut check,
                        Some((&arena.parallel_prep, pod)),
                        None,
                    )
                    .unwrap();
                out.push(snap(&p, &arena.prep));
                if let Some(ps) = p.ps_root {
                    arena.pass.recycle_root(ps);
                }
                arena.pass.recycle_root(p.root);
            }
            // Keep worker capacities on the caller's scratch for the reuse check.
            std::mem::swap(&mut arena.parallel_prep, scratch_out);
            scratch_out.resolved_bufs.clear();
            arena.clear();
            out
        };

        let serial = run_serial(&h, &cmds);
        let mut scratch = arena::ParallelPrepScratch::default();
        let parallel1 = run_parallel(&h, &cmds, &mut scratch);
        assert_eq!(
            parallel1, serial,
            "parallel slab prep must match serial prep bit-for-bit"
        );
        assert!(
            scratch.workers[0].root_bytes.capacity() > 0
                || scratch.workers.iter().any(|w| w.root_bytes.capacity() > 0),
            "worker root_bytes capacity must be retained after first fill"
        );
        let cap0: [usize; arena::PARALLEL_PREP_WORKERS] =
            std::array::from_fn(|i| scratch.workers[i].root_bytes.capacity());
        let marker = 0xABu8;
        for w in &mut scratch.workers {
            if w.root_bytes.capacity() > 0 {
                w.root_bytes.clear();
                // Capacity retained; next fill must not see stale logical length.
                assert_eq!(w.root_bytes.len(), 0);
                let _ = marker;
            }
        }

        let parallel2 = run_parallel(&h, &cmds, &mut scratch);
        assert_eq!(parallel2, serial, "second parallel pass must still match serial");
        for i in 0..arena::PARALLEL_PREP_WORKERS {
            assert!(
                scratch.workers[i].root_bytes.capacity() >= cap0[i],
                "worker {i} must reuse (or grow) capacity without reset"
            );
        }
        // No stale bytes from a prior clear: spans only cover the latest fill lengths.
        for pod in &scratch.pods {
            if !pod.is_parallel() {
                continue;
            }
            let w = &scratch.workers[pod.worker as usize];
            assert!(pod.root_span.1 as usize <= w.root_bytes.len());
            assert!(pod.ps_root_span.1 as usize <= w.root_bytes.len());
            assert!(pod.ranges_span.1 as usize <= w.ranges.len());
            assert!(pod.cbv_span.1 as usize <= w.cbv_reads.len());
            assert!(pod.keys_span.1 as usize <= w.buf_keys.len());
            assert!(pod.resolved_span.1 as usize <= w.buf_keys.len());
        }
        assert!(
            scratch.resolved_bufs.is_empty(),
            "parallel prep must resolve buf_keys directly at commit without populating resolved_bufs"
        );
        let _ = mem;
    }

    /// view_addresses draws/dispatches match serial prep; below min eligible skips worker wakeup.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_prep_handles_view_addresses_and_gates_on_eligible_count() {
        use baremetal_backend::resources::{DrawCall, DrawState, Topology};
        use baremetal_shader::emit::UserData;
        use baremetal_shader::RootType;
        use super::super::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;

        let mem = vec![0u8; 0x4_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x2_0000, &pool, 0x2000);
        let heap = h.heap(HeapKind::Resource, 0x1000, 64).unwrap();

        let view_cs = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            view_addresses: true,
            heap_access: StageHeapAccess::default(),
            ..Binding::default()
        };
        let view_vs_ps = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            view_addresses: true,
            ps: Some(Rc::new(Binding {
                dwords: 4,
                user_data: vec![UserData {
                    index: 0,
                    slot: 0,
                    root: RootType::Constants,
                    dword: 0,
                }],
                view_addresses: true,
                heap_access: StageHeapAccess::default(),
                ..Binding::default()
            })),
            heap_access: StageHeapAccess::default(),
            ..Binding::default()
        };

        let dispatch = |binding: Binding| Cmd::Dispatch {
            pso: Rc::new(ComputePso {
                pso: (),
                threads: [1, 1, 1],
                binding: Some(binding),
            }),
            root: vec![Some(Root::Constants(vec![1, 2, 3, 4]))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [4, 1, 1],
            indirect: None,
            count: None,
            records: (0, 1),
        };
        let draw = |binding: Binding| {
            let rt = Rc::new(1usize);
            Cmd::Draw {
                pso: Rc::new(()),
                binding: Some(Rc::new(binding)),
                topology: Topology::Triangles,
                root: vec![Some(Root::Constants(vec![5, 6, 7, 8]))],
                heaps: (Some(heap.clone()), None),
                targets: Targets {
                    color: Rc::from([rt]),
                    depth: None,
                },
                vertex: vec![],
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
            }
        };

        let mut cmds: Vec<Cmd<_>> = Vec::with_capacity(128);
        for i in 0..128 {
            if i % 2 == 0 {
                cmds.push(dispatch(view_cs.clone()));
            } else {
                cmds.push(draw(view_vs_ps.clone()));
            }
        }

        #[derive(Clone, PartialEq, Eq, Debug)]
        struct Snap {
            root: Vec<u8>,
            ps_root: Option<Vec<u8>>,
            buf_gpus: Vec<u64>,
            needs_heap: bool,
        }
        let snap = |p: &Prep<_>, arena: &arena::PrepArena<_>| Snap {
            root: p.root.0.clone(),
            ps_root: p.ps_root.as_ref().map(|r| r.0.clone()),
            buf_gpus: arena.prep_bufs[p.bufs.0..p.bufs.1]
                .iter()
                .map(|b| Rc::as_ptr(b) as usize as u64)
                .collect(),
            needs_heap: p.heap.is_some(),
        };

        let run_serial = |h: &NativeHost<_>, cmds: &[Cmd<_>]| {
            let mut arena = arena::SubmitArena::default();
            let mut check = descriptor_batch::Check::default();
            let mut out = Vec::with_capacity(cmds.len());
            for c in cmds {
                let p = h.prep(c, &mut arena.prep, &mut arena.pass, &mut check).unwrap();
                out.push(snap(&p, &arena.prep));
                if let Some(ps) = p.ps_root {
                    arena.pass.recycle_root(ps);
                }
                arena.pass.recycle_root(p.root);
            }
            out
        };
        let run_parallel = |h: &NativeHost<_>, cmds: &[Cmd<_>]| {
            let mut arena = arena::SubmitArena::default();
            for c in cmds {
                arena
                    .parallel_prep
                    .candidates
                    .push(c as *const Cmd<_> as *const ());
            }
            assert!(
                h.parallel_prep_fill(&mut arena.parallel_prep, true, true),
                "forced parallel fill with view_addresses"
            );
            let parallel_ok = arena.parallel_prep.pods.iter().filter(|p| p.is_parallel()).count();
            assert!(
                parallel_ok >= cmds.len() * 9 / 10,
                "most view_addresses cmds must be parallel, got {parallel_ok}/{}",
                cmds.len()
            );
            let mut check = descriptor_batch::Check::default();
            let mut out = Vec::with_capacity(cmds.len());
            for (i, c) in cmds.iter().enumerate() {
                let pod = arena.parallel_prep.pods[i];
                let p = h
                    .prep_with_pod(
                        c,
                        &mut arena.prep,
                        &mut arena.pass,
                        &mut check,
                        Some((&arena.parallel_prep, pod)),
                        None,
                    )
                    .unwrap();
                out.push(snap(&p, &arena.prep));
                if let Some(ps) = p.ps_root {
                    arena.pass.recycle_root(ps);
                }
                arena.pass.recycle_root(p.root);
            }
            out
        };

        let serial = run_serial(&h, &cmds);
        let parallel = run_parallel(&h, &cmds);
        assert_eq!(parallel, serial, "view_addresses parallel must match serial bit-for-bit");

        // Gate: fewer than parallel_prep_min_eligible() → no worker wakeup (pods cleared, false).
        let mut small = arena::ParallelPrepScratch::default();
        for c in cmds.iter().take(parallel_prep_min_eligible() - 1) {
            small.candidates.push(c as *const Cmd<_> as *const ());
        }
        assert!(
            !h.parallel_prep_fill(&mut small, true, false),
            "<parallel_prep_min_eligible() must skip parallel prep without waking workers"
        );
        assert!(small.pods.is_empty());

        // force+inline bypasses the eligible gate for unit tests.
        assert!(h.parallel_prep_fill(&mut small, true, true));
        let _ = mem;
    }

    /// Threshold stays low enough for Heavy Prison's smaller 40–100 cmd executes.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_prep_min_eligible_covers_small_executes() {
        assert_eq!(parallel_prep_min_eligible(), 12);
        assert!(parallel_prep_min_eligible() < 48);
        assert!(parallel_prep_min_eligible() >= parallel_prep_active_parts());
        assert!(parallel_prep_active_parts() >= 2);
        assert!(parallel_prep_active_parts() <= PARALLEL_PREP_PARTS);
        assert_eq!(PARALLEL_PREP_PARTS, 8);
    }

    /// Per-worker root/ps arg scratch retains capacity across consecutive parallel fills.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_prep_arg_scratch_reuses_capacity_across_fills() {
        use baremetal_shader::emit::UserData;
        use baremetal_shader::RootType;
        use super::super::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;
        let mem = vec![0u8; 0x1_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x8000, &pool, 0x1000);

        let binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            ..Binding::default()
        };
        type TestBackend = crate::native::host::mirror_tests::Recording;
        let cmds: Vec<Cmd<TestBackend>> = (0..parallel_prep_min_eligible())
            .map(|i| Cmd::Dispatch {
                pso: Rc::new(ComputePso {
                    pso: (),
                    threads: [1, 1, 1],
                    binding: Some(binding.clone()),
                }),
                root: vec![Some(Root::Constants(vec![i as u32, 1, 2, 3]))],
                heaps: (None, None),
                groups: [1, 1, 1],
                threads: [4, 1, 1],
                indirect: None,
                count: None,
                records: (0, 1),
            })
            .collect();

        let fill = |h: &NativeHost<_>, cmds: &[Cmd<_>]| {
            let mut scratch = arena::ParallelPrepScratch::default();
            for c in cmds {
                scratch.candidates.push(c as *const Cmd<_> as *const ());
            }
            assert!(h.parallel_prep_fill(&mut scratch, true, true));
        };
        fill(&h, &cmds);
        let caps_after_first: Vec<usize> = h
            .parallel_prep_arg_scratch
            .borrow()
            .iter()
            .flat_map(|p| [p[0].capacity(), p[1].capacity()])
            .collect();
        assert!(
            caps_after_first.iter().any(|&c| c > 0),
            "first fill must grow at least one worker arg scratch"
        );
        fill(&h, &cmds);
        let caps_after_second: Vec<usize> = h
            .parallel_prep_arg_scratch
            .borrow()
            .iter()
            .flat_map(|p| [p[0].capacity(), p[1].capacity()])
            .collect();
        assert_eq!(
            caps_after_first.len(),
            caps_after_second.len(),
            "worker scratch shape must be stable"
        );
        for (a, b) in caps_after_first.iter().zip(caps_after_second.iter()) {
            assert!(b >= a, "arg scratch capacity must not shrink: {a} → {b}");
        }
        let _ = mem;
    }

    /// memory + atomic_locks + VIEW_STRIDES must match serial prep byte-for-bit (Dispatch + Draw).
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_prep_memory_locks_and_view_strides_match_serial() {
        use baremetal_backend::resources::{DrawCall, DrawState, Topology};
        use baremetal_shader::emit::{UserData, VIEW_STRIDES};
        use baremetal_shader::RootType;
        use super::super::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;

        let mem = vec![0u8; 0x4_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x2_0000, &pool, 0x2000);
        let heap = h.heap(HeapKind::Resource, 0x1000, 64).unwrap();

        let dispatch_binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            views: vec![(VIEW_STRIDES, super::super::list::View::Srv)],
            memory: true,
            atomic_locks: true,
            heap_access: StageHeapAccess::default(),
            ..Binding::default()
        };
        let draw_binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            views: vec![(VIEW_STRIDES, super::super::list::View::Srv)],
            memory: true,
            heap_access: StageHeapAccess::default(),
            ps: Some(Rc::new(Binding {
                dwords: 4,
                user_data: vec![UserData {
                    index: 0,
                    slot: 0,
                    root: RootType::Constants,
                    dword: 0,
                }],
                views: vec![(VIEW_STRIDES, super::super::list::View::Srv)],
                memory: true,
                atomic_locks: true,
                heap_access: StageHeapAccess::default(),
                ..Binding::default()
            })),
            ..Binding::default()
        };

        let dispatch = || Cmd::Dispatch {
            pso: Rc::new(ComputePso {
                pso: (),
                threads: [1, 1, 1],
                binding: Some(dispatch_binding.clone()),
            }),
            root: vec![Some(Root::Constants(vec![1, 2, 3, 4]))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [4, 1, 1],
            indirect: None,
            count: None,
            records: (0, 1),
        };
        let draw = || {
            let rt = Rc::new(1usize);
            Cmd::Draw {
                pso: Rc::new(()),
                binding: Some(Rc::new(draw_binding.clone())),
                topology: Topology::Triangles,
                root: vec![Some(Root::Constants(vec![5, 6, 7, 8]))],
                heaps: (Some(heap.clone()), None),
                targets: Targets {
                    color: Rc::from([rt]),
                    depth: None,
                },
                vertex: vec![],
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
            }
        };

        let mut cmds: Vec<Cmd<_>> = Vec::with_capacity(8);
        for i in 0..8 {
            if i % 2 == 0 {
                cmds.push(dispatch());
            } else {
                cmds.push(draw());
            }
        }

        #[derive(Clone, PartialEq, Eq, Debug)]
        struct Snap {
            root: Vec<u8>,
            ps_root: Option<Vec<u8>>,
            ranges: Vec<HeapRange>,
            cbv: Vec<(u64, u64)>,
            buf_gpus: Vec<u64>,
            heap_all_stages: u8,
            heap_all_writes: bool,
            heap_ranges_complete: bool,
            untracked: bool,
            needs_heap: bool,
        }
        let snap = |p: &Prep<_>, arena: &arena::PrepArena<_>| Snap {
            root: p.root.0.clone(),
            ps_root: p.ps_root.as_ref().map(|r| r.0.clone()),
            ranges: arena.heap_ranges[p.heap_ranges.0..p.heap_ranges.1].to_vec(),
            cbv: arena.root_cbv_reads[p.root_cbv_reads.0..p.root_cbv_reads.1].to_vec(),
            buf_gpus: arena.prep_bufs[p.bufs.0..p.bufs.1]
                .iter()
                .map(|b| Rc::as_ptr(b) as usize as u64)
                .collect(),
            heap_all_stages: p.heap_all_stages,
            heap_all_writes: p.heap_all_writes,
            heap_ranges_complete: p.heap_ranges_complete,
            untracked: p.untracked_resources,
            needs_heap: p.heap.is_some(),
        };

        let run_serial = |h: &NativeHost<_>, cmds: &[Cmd<_>]| {
            let mut arena = arena::SubmitArena::default();
            let mut check = descriptor_batch::Check::default();
            let mut out = Vec::with_capacity(cmds.len());
            for c in cmds {
                let p = h.prep(c, &mut arena.prep, &mut arena.pass, &mut check).unwrap();
                out.push(snap(&p, &arena.prep));
                if let Some(ps) = p.ps_root {
                    arena.pass.recycle_root(ps);
                }
                arena.pass.recycle_root(p.root);
            }
            out
        };
        let run_parallel = |h: &NativeHost<_>, cmds: &[Cmd<_>]| {
            let mut arena = arena::SubmitArena::default();
            for c in cmds {
                arena
                    .parallel_prep
                    .candidates
                    .push(c as *const Cmd<_> as *const ());
            }
            assert!(
                h.parallel_prep_fill(&mut arena.parallel_prep, true, true),
                "forced parallel fill for memory/locks/VIEW_STRIDES"
            );
            let parallel_ok = arena
                .parallel_prep
                .pods
                .iter()
                .filter(|p| p.is_parallel())
                .count();
            assert_eq!(
                parallel_ok,
                cmds.len(),
                "all memory/locks/VIEW_STRIDES cmds must be parallel"
            );
            let mut check = descriptor_batch::Check::default();
            let mut out = Vec::with_capacity(cmds.len());
            for (i, c) in cmds.iter().enumerate() {
                let pod = arena.parallel_prep.pods[i];
                let p = h
                    .prep_with_pod(
                        c,
                        &mut arena.prep,
                        &mut arena.pass,
                        &mut check,
                        Some((&arena.parallel_prep, pod)),
                        None,
                    )
                    .unwrap();
                out.push(snap(&p, &arena.prep));
                if let Some(ps) = p.ps_root {
                    arena.pass.recycle_root(ps);
                }
                arena.pass.recycle_root(p.root);
            }
            out
        };

        let serial = run_serial(&h, &cmds);
        let parallel = run_parallel(&h, &cmds);
        assert_eq!(
            parallel, serial,
            "memory/locks/VIEW_STRIDES parallel must match serial bit-for-bit"
        );

        // A span *replacement* after parallel_prep_fill must bail; a brand-new spans_made bump must not.
        {
            let mut arena = arena::SubmitArena::default();
            for c in &cmds {
                arena
                    .parallel_prep
                    .candidates
                    .push(c as *const Cmd<_> as *const ());
            }
            assert!(h.parallel_prep_fill(&mut arena.parallel_prep, true, true));
            h.spans_made.set(h.spans_made.get() + 1);
            assert!(
                !h.parallel_fill_stale(&arena.parallel_prep.fill_deps),
                "fresh spans_made alone must not invalidate parallel prep"
            );
            h.spans_replaced.set(h.spans_replaced.get() + 1);
            assert!(
                h.parallel_fill_stale(&arena.parallel_prep.fill_deps),
                "spans_replaced bump must stale fill_deps"
            );
            let mut check = descriptor_batch::Check::default();
            let pod = arena.parallel_prep.pods[0];
            assert!(pod.is_parallel());
            let mut p = NativeHost::parallel_prep_tmp_prep();
            let committed = h
                .prep_commit_parallel(
                    &cmds[0],
                    &pod,
                    &arena.parallel_prep,
                    &mut p,
                    &mut arena.prep,
                    &mut arena.pass,
                    &mut check,
                    0,
                    None,
                )
                .unwrap();
            assert!(
                !committed,
                "stale spans_replaced must bail out to serial prepare_one"
            );
        }
        let _ = mem;
    }

    /// Indirect + count Dispatches and Draws run through parallel POD fill and match serial bit-for-bit.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_prep_indirect_and_count_dispatch_and_draw_match_serial() {
        use baremetal_backend::resources::{DrawCall, DrawState, Topology};
        use baremetal_shader::emit::{UserData, VIEW_STRIDES};
        use baremetal_shader::RootType;
        use super::super::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;

        let mem = vec![0u8; 0x4_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x2_0000, &pool, 0x2000);
        let heap = h.heap(HeapKind::Resource, 0x1000, 64).unwrap();

        let binding = Binding {
            dwords: 4,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            views: vec![(VIEW_STRIDES, super::super::list::View::Srv)],
            heap_access: StageHeapAccess::default(),
            ..Binding::default()
        };

        let rt = Rc::new(1usize);
        let cmds = vec![
            Cmd::Dispatch {
                pso: Rc::new(ComputePso {
                    pso: (),
                    threads: [1, 1, 1],
                    binding: Some(binding.clone()),
                }),
                root: vec![Some(Root::Constants(vec![11, 22, 33, 44]))],
                heaps: (Some(heap.clone()), None),
                groups: [0, 0, 0],
                threads: [8, 1, 1],
                indirect: Some(0x7000_0100),
                count: Some((0x7000_0200, 2)),
                records: (0, 1),
            },
            Cmd::Draw {
                pso: Rc::new(()),
                binding: Some(Rc::new(binding.clone())),
                topology: Topology::Triangles,
                root: vec![Some(Root::Constants(vec![55, 66, 77, 88]))],
                heaps: (Some(heap.clone()), None),
                targets: Targets {
                    color: Rc::from([rt.clone()]),
                    depth: None,
                },
                vertex: vec![],
                index: None,
                state: DrawState::default(),
                call: DrawCall::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: Some(0x7000_0300),
                count: Some((0x7000_0400, 1)),
                records: (0, 1),
            },
        ];

        #[derive(Clone, PartialEq, Eq, Debug)]
        struct IndirectSnap {
            root: Vec<u8>,
            indirect: Option<(usize, usize)>,
            count: Option<(usize, usize, u32)>,
            buf_ptrs: Vec<usize>,
            ranges: Vec<HeapRange>,
        }
        let snap = |p: &Prep<_>, arena: &arena::PrepArena<_>| IndirectSnap {
            root: p.root.0.clone(),
            indirect: p.indirect.as_ref().map(|(b, ptr)| (Rc::as_ptr(b) as usize, *ptr as usize)),
            count: p.count.as_ref().map(|(b, ptr, idx)| (Rc::as_ptr(b) as usize, *ptr as usize, *idx)),
            buf_ptrs: arena.prep_bufs[p.bufs.0..p.bufs.1]
                .iter()
                .map(|b| Rc::as_ptr(b) as usize)
                .collect(),
            ranges: arena.heap_ranges[p.heap_ranges.0..p.heap_ranges.1].to_vec(),
        };

        let mut serial_arena = arena::SubmitArena::default();
        let mut serial_check = descriptor_batch::Check::default();
        let serial: Vec<_> = cmds
            .iter()
            .map(|c| {
                let p = h
                    .prep(c, &mut serial_arena.prep, &mut serial_arena.pass, &mut serial_check)
                    .unwrap();
                snap(&p, &serial_arena.prep)
            })
            .collect();

        let mut par_arena = arena::SubmitArena::default();
        for c in &cmds {
            par_arena
                .parallel_prep
                .candidates
                .push(c as *const Cmd<_> as *const ());
        }
        assert!(h.parallel_prep_fill(&mut par_arena.parallel_prep, true, true));
        for (i, pod) in par_arena.parallel_prep.pods.iter().enumerate() {
            assert!(
                pod.is_parallel(),
                "indirect cmd {i} must take parallel POD path instead of falling back to serial"
            );
        }
        let mut par_check = descriptor_batch::Check::default();
        let parallel: Vec<_> = cmds
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let pod = par_arena.parallel_prep.pods[i];
                let p = h
                    .prep_with_pod(
                        c,
                        &mut par_arena.prep,
                        &mut par_arena.pass,
                        &mut par_check,
                        Some((&par_arena.parallel_prep, pod)),
                        None,
                    )
                    .unwrap();
                snap(&p, &par_arena.prep)
            })
            .collect();
        assert_eq!(parallel, serial, "indirect parallel prep must match serial bit-for-bit");

        // Negative control: unmapped indirect address still returns Err(PrepError::Unmapped).
        let unmapped_cmd = Cmd::Dispatch {
            pso: Rc::new(ComputePso {
                pso: (),
                threads: [1, 1, 1],
                binding: Some(binding),
            }),
            root: vec![Some(Root::Constants(vec![1, 2, 3, 4]))],
            heaps: (Some(heap), None),
            groups: [0, 0, 0],
            threads: [8, 1, 1],
            indirect: Some(0x9000_0000),
            count: None,
            records: (0, 1),
        };
        let mut err_arena = arena::SubmitArena::default();
        err_arena
            .parallel_prep
            .candidates
            .push(&unmapped_cmd as *const Cmd<_> as *const ());
        assert!(h.parallel_prep_fill(&mut err_arena.parallel_prep, true, true));
        assert!(err_arena.parallel_prep.pods[0].is_parallel());
        let mut err_check = descriptor_batch::Check::default();
        let err = h.prep_with_pod(
            &unmapped_cmd,
            &mut err_arena.prep,
            &mut err_arena.pass,
            &mut err_check,
            Some((&err_arena.parallel_prep, err_arena.parallel_prep.pods[0])),
            None,
        );
        assert!(err.is_err(), "unmapped indirect address must still return Err under parallel prep");
        let _ = mem;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn offlock_arena_retire_clears_and_reuses_capacity() {
        struct ResetOfflock;
        impl Drop for ResetOfflock {
            fn drop(&mut self) {
                super::super::glue::set_submit_thread_for_test(false);
                super::OFFLOCK_ARENAS.with(|pool| {
                    let mut pool = pool.borrow_mut();
                    pool.retired.clear();
                    pool.spares.clear();
                });
            }
        }
        let _reset = ResetOfflock;
        super::super::glue::set_submit_thread_for_test(true);

        let mut dirty = super::arena::SubmitArena::<baremetal_metal::metal::Metal>::default();
        dirty.prep.prep_bufs.reserve(1024);
        let cap = dirty.prep.prep_bufs.capacity();
        assert!(cap >= 1024);

        let Ok(spare) = super::try_retire_submit_arena_offlock(dirty) else {
            panic!("submit thread retires");
        };
        assert_eq!(spare.prep.prep_bufs.len(), 0);
        super::OFFLOCK_ARENAS.with(|pool| assert_eq!(pool.borrow().retired.len(), 1));

        super::drain_offlock_arenas();
        super::OFFLOCK_ARENAS.with(|pool| {
            let pool = pool.borrow();
            assert!(pool.retired.is_empty());
            assert_eq!(pool.spares.len(), 1);
            assert!(pool.spares[0].prep.prep_bufs.capacity() >= cap);
        });

        let Ok(reused) = super::try_retire_submit_arena_offlock(
            super::arena::SubmitArena::<baremetal_metal::metal::Metal>::default(),
        ) else {
            panic!("retire takes spare");
        };
        assert!(reused.prep.prep_bufs.capacity() >= cap);
        super::OFFLOCK_ARENAS.with(|pool| assert!(pool.borrow().spares.is_empty()));
        super::drain_offlock_arenas();

        super::super::glue::set_submit_thread_for_test(false);
        assert!(
            super::try_retire_submit_arena_offlock(
                super::arena::SubmitArena::<baremetal_metal::metal::Metal>::default()
            )
            .is_err()
        );
    }

    fn empty_prep<B: DescriptorBackend>() -> Prep<B> {
        Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: (0, 0),
            vertex: (0, 0),
            index: None,
            blit: (0, 0),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: (0, 0),
        }
    }

    /// Root-view MRU matches `resolve` on repeated/offset hits; misses when gen or spans_replaced advance.
    #[test]
    fn root_view_mru_hits_within_run_and_misses_on_gen_or_spans_replaced() {
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::super::vertex_tests::Capture::default());
        let mem = vec![0u8; 0x2_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        const VA: u64 = 0x7000_0000;
        const RUN: u64 = 0x1_0000;
        h.memory().mapped(VA as usize, RUN as usize, &pool, 0);

        let (buf0, ptr0) = h.resolve(VA, 1).unwrap();
        let (mru0, mru_ptr0) = h.resolve_root_view(VA).unwrap();
        assert!(Rc::ptr_eq(&buf0, &mru0));
        assert_eq!(ptr0, mru_ptr0);

        // Offset within the same pool run: same buffer, ptr advanced.
        let off = 0x180u64;
        let (want_buf, want_ptr) = h.resolve(VA + off, 1).unwrap();
        let (hit_buf, hit_ptr) = h.resolve_root_view(VA + off).unwrap();
        assert!(Rc::ptr_eq(&want_buf, &hit_buf));
        assert_eq!(want_ptr, hit_ptr);
        assert!(Rc::ptr_eq(&hit_buf, &mru0));
        assert_eq!(hit_ptr as usize, (mru_ptr0 as usize) + off as usize);

        // Cached: a second identical resolve_root_view still matches resolve.
        let (again_buf, again_ptr) = h.resolve_root_view(VA + off).unwrap();
        assert!(Rc::ptr_eq(&again_buf, &want_buf));
        assert_eq!(again_ptr, want_ptr);
        assert!(
            h.root_view_mru.borrow().iter().flatten().any(|(g, sr, base, run_len, ..)| {
                *g == h.memory.generation()
                    && *sr == h.spans_replaced.get()
                    && *base == VA
                    && *run_len == RUN
            }),
            "pool run must sit in root_view_mru"
        );

        // spans_replaced bump invalidates without clearing the slot contents.
        h.spans_replaced.set(h.spans_replaced.get() + 1);
        let before = h.root_view_mru.borrow().iter().flatten().count();
        assert!(before > 0);
        let (after_sr_buf, after_sr_ptr) = h.resolve_root_view(VA).unwrap();
        let (ser_buf, ser_ptr) = h.resolve(VA, 1).unwrap();
        assert!(Rc::ptr_eq(&after_sr_buf, &ser_buf));
        assert_eq!(after_sr_ptr, ser_ptr);

        // Generation bump (new mapping) invalidates prior ring entries.
        let gen_before = h.memory.generation();
        h.memory().mapped((VA + RUN) as usize, RUN as usize, &pool, RUN as usize);
        let mem_gen = h.memory.generation();
        assert_ne!(mem_gen, gen_before);
        let (g_buf, g_ptr) = h.resolve_root_view(VA + RUN + 0x40).unwrap();
        let (g_ser_buf, g_ser_ptr) = h.resolve(VA + RUN + 0x40, 1).unwrap();
        assert!(Rc::ptr_eq(&g_buf, &g_ser_buf));
        assert_eq!(g_ptr, g_ser_ptr);
        assert!(
            h.root_view_mru.borrow().iter().flatten().any(|(g, ..)| *g == mem_gen),
            "fresh run must re-enter MRU under the new generation"
        );
        // Lookup under the new generation must not accept a stale gen_before ring entry.
        let (old_va_buf, old_va_ptr) = h.resolve_root_view(VA).unwrap();
        let (old_ser_buf, old_ser_ptr) = h.resolve(VA, 1).unwrap();
        assert!(Rc::ptr_eq(&old_va_buf, &old_ser_buf));
        assert_eq!(old_va_ptr, old_ser_ptr);

        let _ = mem;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sub_arg_cache_hits_memory_view_strides_and_invalidates() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use baremetal_shader::emit::VIEW_STRIDES;

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x1000_0000,
            len: 0x10_0000,
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0);

        let mut cache = SubArgCache::default();
        let mut bufs = Vec::new();
        let mut p = empty_prep();
        h.memory_args(Some(&heap), &mut p, &mut bufs, Some(&mut cache))
            .unwrap();
        let (gen0, epoch0, gpu_mem) = match &cache.mem {
            Some((_, g, e, _, gpu)) => (*g, *e, *gpu),
            None => panic!("memory_args must fill SubArgCache.mem"),
        };
        assert!(cache.pairs_done.is_some());

        let mut p2 = empty_prep();
        let n = bufs.len();
        h.memory_args(Some(&heap), &mut p2, &mut bufs, Some(&mut cache))
            .unwrap();
        assert_eq!(bufs.len(), n + 1);
        assert_eq!(cache.mem.as_ref().unwrap().1, gen0);
        assert_eq!(cache.mem.as_ref().unwrap().2, epoch0);
        assert_eq!(cache.mem.as_ref().unwrap().4, gpu_mem);
        assert_eq!(p2.root.0, gpu_mem.to_le_bytes());

        let mut p3 = empty_prep();
        h.view_address_args(Some(&heap), &mut p3, &mut bufs, Some(&mut cache))
            .unwrap();
        let gpu_view = cache.view_addr.as_ref().unwrap().2;
        let mut p4 = empty_prep();
        h.view_address_args(Some(&heap), &mut p4, &mut bufs, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.view_addr.as_ref().unwrap().2, gpu_view);
        assert_eq!(p4.root.0, gpu_view.to_le_bytes());

        let b = Binding {
            views: vec![(VIEW_STRIDES, super::super::list::View::Srv)],
            ..Binding::default()
        };
        let mut p5 = empty_prep();
        let mut cbv = Vec::new();
        h.translated_args(
            &[],
            &b,
            Some(&heap),
            [u32::MAX; 3],
            None,
            &mut p5,
            &mut bufs,
            &mut cbv,
            Some(&mut cache),
        )
        .unwrap();
        let gpu_stride = cache.view_strides.as_ref().unwrap().2;
        let mut p6 = empty_prep();
        h.translated_args(
            &[],
            &b,
            Some(&heap),
            [u32::MAX; 3],
            None,
            &mut p6,
            &mut bufs,
            &mut cbv,
            Some(&mut cache),
        )
        .unwrap();
        assert_eq!(cache.view_strides.as_ref().unwrap().2, gpu_stride);
        assert_eq!(p6.root.0, gpu_stride.to_le_bytes());

        h.memory().mapped(0x7001_0000, 0x1_0000, &pool, 0x1_0000);
        let mut p7 = empty_prep();
        h.memory_args(Some(&heap), &mut p7, &mut bufs, Some(&mut cache))
            .unwrap();
        assert_ne!(cache.mem.as_ref().unwrap().1, gen0, "mem_gen / table_gen must invalidate");

        let epoch_before = cache.mem.as_ref().unwrap().2;
        h.contract.borrow_mut().pairs.epoch += 1;
        let mut p8 = empty_prep();
        h.memory_args(Some(&heap), &mut p8, &mut bufs, Some(&mut cache))
            .unwrap();
        assert_ne!(
            cache.mem.as_ref().unwrap().2,
            epoch_before,
            "pair_epoch must invalidate"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_classify_reuses_scratch_capacity() {
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::Off);
        h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 2048;
        const PARTS: usize = arena::PARALLEL_PREP_WORKERS;
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        for i in 0..N {
            slots[i * 8] = 0xDEAD_BEEF;
            slots[i * 8 + 1] = 7;
            heap.clear_cleared_zero(i);
        }

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };
        let mut quick = Vec::new();
        let mut cached = Vec::new();
        let spans = [0..N];
        h.classify_spans_guest(
            &heap,
            &spans,
            deps,
            &mut quick,
            &mut cached,
            None,
            PrepMode::Off,
        );
        let caps: [usize; PARTS] = {
            let scratch = h.parallel_classify_out.borrow();
            let parts = scratch.as_ref().expect("scratch retained after classify");
            assert_eq!(parts.len(), PARTS);
            std::array::from_fn(|i| {
                assert_eq!(parts[i].len(), 0, "scratch cleared after consume");
                parts[i].capacity()
            })
        };
        assert!(
            caps.iter().any(|&c| c > 0),
            "at least one part should have retained capacity"
        );

        quick.clear();
        cached.clear();
        h.classify_spans_guest(
            &heap,
            &spans,
            deps,
            &mut quick,
            &mut cached,
            None,
            PrepMode::Off,
        );
        let caps2: [usize; PARTS] = {
            let scratch = h.parallel_classify_out.borrow();
            let parts = scratch.as_ref().expect("scratch still retained");
            std::array::from_fn(|i| parts[i].capacity())
        };
        for i in 0..PARTS {
            assert!(
                caps2[i] >= caps[i],
                "part {i} must reuse (or grow) capacity across classify calls"
            );
        }
        let _ = slots;
    }

    #[test]
    fn foreign_miss_cache_and_pending_skip_view_tag_same_record() {
        let mut cache = ForeignMissCache::default();
        let foreign = [0xAAu8; 12];
        let all_ff = [0xFFu8; 12];
        let empty = [0u8; 12];
        let mut view = [0u8; 12];
        view[..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
        assert!(!cache.contains(&foreign));
        assert!(!cache.contains(&all_ff));
        cache.insert(&foreign);
        cache.insert(&all_ff);
        cache.insert(&empty);
        cache.insert(&view);
        assert!(cache.contains(&foreign));
        assert!(cache.contains(&all_ff), "0xffffffff tail dword must cache cleanly without sentinel collision");
        assert!(cache.contains(&empty));
        assert!(!cache.contains(&view), "VIEW_TAG must never stick as a negative miss");

        let mut pending = super::super::entries::Entries::new(4, true);
        let mut foreign_a = [0u8; 12];
        foreign_a[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let mut foreign_b = [0u8; 12];
        foreign_b[..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        pending.insert(1, (foreign_a, 1, 1));
        assert!(skip_pending_non_view(&foreign_a, false, &pending, 1, false));
        assert!(
            !skip_pending_non_view(&foreign_b, false, &pending, 1, false),
            "different foreign bytes remirror on the exact-match path (FAST reuse is separate)"
        );
        assert!(!skip_pending_non_view(&foreign_b, false, &pending, 1, true));
        pending.insert(2, (view, 1, 1));
        assert!(
            !skip_pending_non_view(&view, false, &pending, 2, false),
            "live unrealized VIEW_TAG with finite (memory, epoch) must NOT skip across epoch bumps"
        );
        pending.insert(2, (view, PENDING_PERMANENT, PENDING_PERMANENT));
        assert!(
            skip_pending_non_view(&view, false, &pending, 2, false),
            "permanently undecodable dead VIEW_TAG must skip without re-probing every submit"
        );
        view[4] = 1;
        assert!(
            !skip_pending_non_view(&view, false, &pending, 2, false),
            "changed VIEW_TAG bytes must remirror"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn foreign_miss_cache_survives_resources_epoch_and_skips_offlock_select() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let heap = h.heap(HeapKind::Resource, 0x4000, 16).unwrap();

        let mut foreign = [0u8; 12];
        foreign[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        foreign[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let mut view = [0u8; 12];
        view[..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
        view[4..8].copy_from_slice(&1u32.to_le_bytes());
        let mut direct_srv = [0u8; 12];
        direct_srv[..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
        direct_srv[4..8].copy_from_slice(&crate::descriptor::DIRECT_GUEST_INDEX.to_le_bytes());
        let mut direct_uav = [0u8; 12];
        direct_uav[..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
        direct_uav[4..8].copy_from_slice(&crate::descriptor::DIRECT_GUEST_UAV_INDEX.to_le_bytes());

        // Populate cache and reject VIEW_TAG / direct guest descriptors.
        h.note_foreign_miss(&foreign);
        h.note_foreign_miss(&view);
        h.note_foreign_miss(&direct_srv);
        h.note_foreign_miss(&direct_uav);
        assert!(h.foreign_miss_hit(&foreign));
        assert!(!h.foreign_miss_hit(&view), "VIEW_TAG must never cache");
        assert!(!h.foreign_miss_hit(&direct_srv), "direct guest SRV must never cache");
        assert!(!h.foreign_miss_hit(&direct_uav), "direct guest UAV must never cache");

        // Bump `resources_epoch` and prove ForeignMissCache survives intact.
        h.resources_epoch.set(h.resources_epoch.get() + 7);
        assert!(
            h.foreign_miss_hit(&foreign),
            "ForeignMissCache must survive resources_epoch bumps"
        );
        assert!(!h.foreign_miss_hit(&view));
        assert!(!h.foreign_miss_hit(&direct_srv));
        assert!(!h.foreign_miss_hit(&direct_uav));

        // Slot 0: un-stamped known foreign -> skipped by offlock & serial select.
        // Slot 1: un-stamped VIEW_TAG -> MUST be selected.
        // Slot 2: un-stamped direct guest SRV -> MUST be selected.
        // Slot 3: un-stamped direct guest UAV -> MUST be selected.
        // Slot 4: un-stamped known foreign with `guest_present == true` -> MUST be selected.
        // Slot 5: un-stamped known foreign with `slot_has_views == true` -> MUST be selected.
        // Slot 6: stamped slot overwritten by known foreign -> MUST be selected to clear stamp.
        heap.mark_slot_has_view(5);
        heap.mirrored.borrow_mut().insert(
            6,
            MirrorStamp::new(view, h.memory.generation(), h.resources_epoch.get(), false, false, false, None),
        );
        let indices = [0, 1, 2, 3, 4, 5, 6];
        let records = [foreign, view, direct_srv, direct_uav, foreign, foreign, foreign];
        let guest_present = [false, false, false, false, true, false, false];
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };

        let offlock = h
            .select_changed_offlock(&heap, &indices, &records, &guest_present, deps)
            .expect("offlock select returns Some");
        let serial = h.select_changed_indices_serial(&heap, &indices, &records, &guest_present, deps);
        assert_eq!(offlock, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(serial, vec![1, 2, 3, 4, 5, 6]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn select_changed_offlock_reuses_scratch_and_reads_volatile_offlock_bit_identical() {
        const N: usize = 16;
        let mut slots = vec![0u32; N * 8];
        let start = slots.as_mut_ptr() as u64;
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
        // Slot 0: zero/empty -> skipped.
        // Slot 1: freelist sentinel (`u32::MAX`) -> skipped.
        slots[8] = u32::MAX;
        // Slot 2: known foreign cached in ForeignMissCache -> skipped.
        slots[2 * 8] = 0xDEAD_BEEF;
        slots[2 * 8 + 1] = 0x1122_3344;
        let mut foreign = [0u8; 12];
        foreign[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        foreign[4..8].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        h.note_foreign_miss(&foreign);
        // Slot 3: plain VIEW_TAG -> selected.
        slots[3 * 8] = view_tag;
        slots[3 * 8 + 1] = 7;
        // Slot 4: direct guest header (VIEW_TAG + nonzero check dword at +12) -> selected.
        slots[4 * 8] = view_tag;
        slots[4 * 8 + 1] = crate::descriptor::DIRECT_GUEST_INDEX;
        slots[4 * 8 + 3] = 0xABCD_1234;
        // Slot 5: known foreign with `slot_has_views == true` -> selected.
        slots[5 * 8] = 0xDEAD_BEEF;
        slots[5 * 8 + 1] = 0x1122_3344;
        heap.mark_slot_has_view(5);
        // Slot 6: stamped slot overwritten by known foreign -> selected.
        slots[6 * 8] = 0xDEAD_BEEF;
        slots[6 * 8 + 1] = 0x1122_3344;
        let mut view_rec = [0u8; 12];
        view_rec[..4].copy_from_slice(&view_tag.to_le_bytes());
        view_rec[4..8].copy_from_slice(&7u32.to_le_bytes());
        heap.mirrored.borrow_mut().insert(
            6,
            MirrorStamp::new(view_rec, h.memory.generation(), h.resources_epoch.get(), false, false, false, None),
        );
        // Slot 7: unknown foreign (not in ForeignMissCache, not cleared_zero) -> selected.
        slots[7 * 8] = 0xCAFE_BABE;
        heap.clear_cleared_zero(7);

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };

        let mut run_volatile = |guest_heap: bool| {
            let mut scratch = h.offlock_select_scratch.take();
            scratch.indices.clear();
            scratch.indices.extend(0..N);
            h.select_changed_offlock_into(&heap, &mut scratch, Some((start, 32, guest_heap)), deps);
            let serial = h.select_changed_indices_serial(
                &heap,
                &scratch.indices,
                &scratch.records,
                &scratch.guest_present,
                deps,
            );
            assert_eq!(scratch.changed, serial, "volatile offlock select must match serial bit-for-bit");
            let changed = scratch.changed.clone();
            let ptrs = (
                scratch.indices.as_ptr() as usize,
                scratch.records.as_ptr() as usize,
                scratch.guest_present.as_ptr() as usize,
                scratch.stamps.as_ptr() as usize,
                scratch.changed.as_ptr() as usize,
            );
            let caps = (
                scratch.indices.capacity(),
                scratch.records.capacity(),
                scratch.guest_present.capacity(),
                scratch.stamps.capacity(),
                scratch.changed.capacity(),
            );
            h.offlock_select_scratch.replace(scratch);
            (changed, ptrs, caps)
        };

        let (first, ptrs1, caps1) = run_volatile(true);
        assert_eq!(first, vec![3, 4, 5, 6, 7]);
        assert!(caps1.0 >= N && caps1.1 >= N && caps1.2 >= N && caps1.3 >= N && caps1.4 >= 5);

        // Second call reuses the exact same scratch allocations without reallocating.
        let (second, ptrs2, caps2) = run_volatile(true);
        assert_eq!(second, first);
        assert_eq!(ptrs2, ptrs1, "scratch Vec allocations must be reused across calls");
        assert_eq!(caps2, caps1);

        // Non-guest heap volatile path (`record_at`) also matches serial bit-for-bit.
        let (non_guest, _, _) = run_volatile(false);
        assert_eq!(non_guest, vec![3, 4, 5, 6, 7]);
        let _ = slots;
    }

    /// Epoch-only bumps revalidate resource stamps in place; a real key version change still emits.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_classify_revalidates_resource_stamps_on_epoch_bump() {
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::Off);
        h.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 512;
        let mut slots = vec![0u32; 8 * N];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let tex_key = 0xCACE_00A1usize;
        h.register_texture(tex_key, &Rc::new(tex));
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(
            std::ptr::null(),
            tex_key as crate::object::This,
            &srv,
            start,
        );
        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        h.remirror_tables(&root, Some(&binding));
        let stamped = heap.mirrored.borrow().get(&0).expect("slot 0 mirrored").clone();
        let key_version = stamped.resources().expect("resource stamp");
        assert_eq!(key_version.0, tex_key);
        let epoch0 = stamped.epoch.get();
        assert_eq!(epoch0, h.resources_epoch.get());
        let rec = stamped.record;
        for i in 1..N {
            let at = start + (i as u64) * 32;
            // SAFETY: `slots` owns this heap for the test.
            unsafe {
                (at as *mut [u8; 12]).write_unaligned(rec);
            }
            heap.mirrored.borrow_mut().insert(i, stamped.clone());
        }

        let other = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
            .unwrap();
        h.register_texture(0xCACE_00A2, &Rc::new(other));
        assert_eq!(h.resource_version(tex_key), key_version.1);
        let epoch1 = h.resources_epoch.get();
        assert_ne!(epoch1, epoch0);
        assert_eq!(heap.mirrored.borrow().get(&0).unwrap().epoch.get(), epoch0);

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: epoch1,
            spans: h.spans_made.get(),
        };
        let mut quick = Vec::new();
        let mut cached = Vec::new();
        h.classify_spans_guest(
            &heap,
            &[0..N],
            deps,
            &mut quick,
            &mut cached,
            None,
            PrepMode::Off,
        );
        assert!(quick.is_empty(), "epoch-only bump must revalidate with no quick work");
        for i in 0..N {
            assert_eq!(
                heap.mirrored.borrow().get(&i).unwrap().epoch.get(),
                epoch1,
                "slot {i} epoch must advance in place"
            );
        }

        let replacement = h
            .backend
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        h.register_texture(tex_key, &Rc::new(replacement));
        let epoch2 = h.resources_epoch.get();
        assert_ne!(h.resource_version(tex_key), key_version.1);
        let deps2 = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: epoch2,
            spans: h.spans_made.get(),
        };
        quick.clear();
        cached.clear();
        h.classify_spans_guest(
            &heap,
            &[0..N],
            deps2,
            &mut quick,
            &mut cached,
            None,
            PrepMode::Off,
        );
        assert!(
            !quick.is_empty(),
            "real resource version change must emit classify work"
        );
        let _ = slots;
    }

    /// Fresh span keys bump `spans_made` only; replacing an existing key bumps `spans_replaced`.
    #[cfg(target_os = "macos")]
    #[test]
    fn spans_replaced_tracks_replacements_not_fresh_creates() {
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        const PAGE: usize = 65536;
        const VA: usize = 0x23_4560_0000;
        let pools: Vec<_> = (0..3)
            .map(|i| PoolInfo {
                id: i + 11,
                base: 0x1000_4000 + i * 2 * PAGE,
                len: 2 * PAGE,
                memory_entry: None,
            })
            .collect();
        h.memory.mapped(VA, PAGE, &pools[0], PAGE);
        h.memory.mapped(VA + PAGE, PAGE, &pools[1], 0);

        assert_eq!(h.spans_replaced.get(), 0);
        assert_eq!(h.spans_made.get(), 0);
        let (_buf, _ptr, key) = h.span(VA as u64, (2 * PAGE) as u64).unwrap();
        assert_eq!(key.0, (VA, 2 * PAGE));
        assert_eq!(h.spans_made.get(), 1);
        assert_eq!(h.spans_replaced.get(), 0, "fresh create must not bump spans_replaced");

        h.memory.mapped(VA + PAGE, PAGE, &pools[2], 0);
        let _ = h.span(VA as u64, (2 * PAGE) as u64).unwrap();
        assert_eq!(h.spans_made.get(), 2);
        assert_eq!(h.spans_replaced.get(), 1, "same key remap must bump spans_replaced");
    }

    /// Fresh span creates during a table scan must not self-invalidate the clean mark;
    /// a span *replacement* during the scan still refuses it.
    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_marks_clean_after_fresh_span_not_after_replacement() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        const PAGE: usize = 65536;
        const VA: usize = 0x24_5670_0000;
        let pools: Vec<_> = (0..3)
            .map(|i| PoolInfo {
                id: i + 21,
                base: 0x1000_8000 + i * 2 * PAGE,
                len: 2 * PAGE,
                memory_entry: None,
            })
            .collect();

        // Fresh span create during scan → mark clean under spans_replaced; second call skips.
        {
            let h = NativeHost::new(super::mirror_tests::Recording::default());
            h.memory.mapped(VA, PAGE, &pools[0], PAGE);
            h.memory.mapped(VA + PAGE, PAGE, &pools[1], 0);
            let records = [0u32; 128];
            let start = records.as_ptr() as u64;
            let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
            let roots = [Some(Root::Table(heap.clone(), 0))];
            record(start, View::Constant(VA as u64 + (PAGE as u64 - 16), 64));
            let table = (heap.start, Rc::as_ptr(&heap).cast(), 0, 16);
            let _scope = h.clean_tables.begin(true);

            assert_eq!(h.spans_made.get(), 0);
            assert_eq!(h.spans_replaced.get(), 0);
            h.remirror_tables_with_batch(&roots, None, None);
            assert!(h.spans_made.get() >= 1, "scan must create a fresh span");
            assert_eq!(h.spans_replaced.get(), 0, "fresh create must not bump spans_replaced");
            let deps = table_clean::Dependencies {
                memory: h.memory.generation(),
                resources: h.resources_epoch.get(),
                spans: h.spans_replaced.get(),
            };
            assert!(
                h.clean_tables.is_clean(table, deps),
                "table must be marked clean under spans_replaced"
            );

            let made = h.spans_made.get();
            heap.heap.borrow_mut().clear();
            h.remirror_tables_with_batch(&roots, None, None);
            assert_eq!(h.spans_made.get(), made, "second remirror must not re-create spans");
            assert!(heap.heap.borrow().is_empty(), "clean hit must skip re-mirroring");
            assert!(h.clean_tables.is_clean(table, deps));
        }

        // spans_replaced generation stamp: bump after a clean mark must stale it.
        {
            let h = NativeHost::new(super::mirror_tests::Recording::default());
            h.memory.mapped(VA, PAGE, &pools[0], PAGE);
            h.memory.mapped(VA + PAGE, PAGE, &pools[1], 0);

            let records = [0u32; 128];
            let start = records.as_ptr() as u64;
            let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
            let roots = [Some(Root::Table(heap.clone(), 0))];
            record(start, View::Constant(VA as u64 + (PAGE as u64 - 16), 64));
            let table = (heap.start, Rc::as_ptr(&heap).cast(), 0, 16);
            let _scope = h.clean_tables.begin(true);

            h.remirror_tables_with_batch(&roots, None, None);
            let deps = h.batch_dependencies();
            assert!(h.clean_tables.is_clean(table, deps));

            h.spans_made.set(h.spans_made.get() + 1);
            assert!(
                h.clean_tables.is_clean(table, h.batch_dependencies()),
                "spans_made-only must keep clean marks"
            );
            h.spans_replaced.set(h.spans_replaced.get() + 1);
            assert!(
                !h.clean_tables.is_clean(table, h.batch_dependencies()),
                "spans_replaced bump must stale clean marks"
            );
        }
    }

    /// Fresh spans on table B must not force table A to re-scan (spans_replaced generation stamp).
    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_clean_survives_spans_made_from_sibling_table() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        const PAGE: usize = 65536;
        const VA: usize = 0x25_5670_0000;
        let pools: Vec<_> = (0..2)
            .map(|i| PoolInfo {
                id: i + 41,
                base: 0x1001_8000 + i * 2 * PAGE,
                len: 2 * PAGE,
                memory_entry: None,
            })
            .collect();
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        h.memory.mapped(VA, PAGE, &pools[0], PAGE);
        h.memory.mapped(VA + PAGE, PAGE, &pools[1], 0);

        let records_a = [0u32; 128];
        let records_b = [0u32; 128];
        let start_a = records_a.as_ptr() as u64;
        let start_b = records_b.as_ptr() as u64;
        let heap_a = h.heap(HeapKind::Resource, start_a, 16).unwrap();
        let heap_b = h.heap(HeapKind::Resource, start_b, 16).unwrap();
        // Table A: plain empty slots (no span create). Table B: CBV that creates a fresh span.
        record(start_b, View::Constant(VA as u64 + (PAGE as u64 - 16), 64));
        let table_a = (heap_a.start, Rc::as_ptr(&heap_a).cast(), 0, 16);
        let _scope = h.clean_tables.begin(true);

        h.remirror_tables_with_batch(&[Some(Root::Table(heap_a.clone(), 0))], None, None);
        let deps_after_a = h.batch_dependencies();
        assert!(h.clean_tables.is_clean(table_a, deps_after_a));
        assert_eq!(h.spans_made.get(), 0);
        assert_eq!(h.spans_replaced.get(), 0);

        h.remirror_tables_with_batch(&[Some(Root::Table(heap_b.clone(), 0))], None, None);
        assert!(h.spans_made.get() >= 1, "table B must create a fresh span");
        assert_eq!(h.spans_replaced.get(), 0);
        let deps_after_b = h.batch_dependencies();
        assert_eq!(deps_after_b, deps_after_a, "spans_made must not change clean deps");
        assert!(
            h.clean_tables.is_clean(table_a, deps_after_b),
            "sibling fresh span must leave table A clean"
        );

        heap_a.heap.borrow_mut().clear();
        h.remirror_tables_with_batch(&[Some(Root::Table(heap_a.clone(), 0))], None, None);
        assert!(
            heap_a.heap.borrow().is_empty(),
            "clean hit must not remirror table A after sibling spans_made"
        );
    }

    /// Seed a mem_dep `CachedMirror` for refresh_spans floor tests.
    fn seed_mem_dep_mirror(
        h: &NativeHost<super::mirror_tests::Recording>,
        record: [u8; 12],
        addr: usize,
        len: usize,
        memory: u64,
    ) {
        use super::mirror_cache::CachedMirror;
        // Heap stays registered on the host; leak the guest slot storage for the test process.
        let slots = Box::leak(Box::new([0u32; 16]));
        let heap = h
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 1)
            .expect("test heap");
        h.backend.clear_entry(&heap.heap, 0);
        let desc = h.backend.capture_descriptor(&heap.heap, 0);
        let entry = Rc::new(CachedMirror {
            stamp: Rc::new(MirrorStamp::new(
                record,
                memory,
                1,
                false,
                false,
                false,
                Some((1, 1)),
            )),
            memory: Cell::new(memory),
            observed_frame: Cell::new(u64::MAX),
            kind: HeapKind::Resource,
            entry: desc,
            entry_words: None,
            typed: std::cell::OnceCell::new(),
            typed_raw_compat: Cell::new(false),
            pending: (false, false),
            has_aux: true,
            span: Some(((addr, len), 1)),
            title: None,
            image: None,
            twin_uav: None,
            twin_srv: None,
            depth_srv: None,
            stride: 0,
            image_word: 0,
            address: [0; 8],
            sampler_words: [0; 4],
        });
        let mut cache = h.mirror_cache.borrow_mut();
        let mut idx = h.mirror_cache_index.borrow_mut();
        let replacing = cache.contains_key(&record);
        idx.record_entry(record, &entry, replacing);
        entry.observed_frame.set(cache.touch());
        cache.insert(record, entry);
    }

    /// Generation-only bump (`pool_created` → empty change log) keeps mem_dep entries valid in O(1)
    /// without touching their `memory` cells or raising `mem_dep_floor`.
    #[test]
    fn refresh_spans_no_remap_keeps_mem_dep_without_scan() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use super::mirror_cache::MirrorCacheMap;

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x10_0000,
            memory_entry: None,
        };
        h.memory.pool_created(&pool);
        h.memory.mapped(0x7000_0000, 0x10000, &pool, 0);
        h.memory.mapped(0x7001_0000, 0x10000, &pool, 0x10000);
        let gen0 = h.memory.generation();
        h.refresh_spans();
        assert_eq!(h.mem_dep_floor.get(), gen0);

        let r_keep = MirrorCacheMap::<super::mirror_tests::RecordedEntry>::make_record(10, 1);
        seed_mem_dep_mirror(&h, r_keep, 0x7000_0000, 0x10000, gen0);
        assert!(h.cached_entry_current(
            h.mirror_cache.borrow().get(&r_keep).unwrap(),
            gen0,
            1
        ));
        let mem_before = h.mirror_cache.borrow().get(&r_keep).unwrap().memory.get();
        let floor_before = h.mem_dep_floor.get();
        let cache_len_before = h.mirror_cache.borrow().len();

        // Unrelated pool_created: generation bumps, change log empty → no_remap.
        h.memory.pool_created(&PoolInfo {
            id: 99,
            base: 0x4000_0000,
            len: 0x1000,
            memory_entry: None,
        });
        let gen1 = h.memory.generation();
        assert!(gen1 > gen0);
        assert_eq!(h.memory.changed_since(gen0), Some(vec![]));
        h.refresh_spans();

        assert_eq!(h.mem_dep_floor.get(), floor_before, "no_remap must not raise the floor");
        let c = h.mirror_cache.borrow();
        let entry = c.get(&r_keep).expect("untouched mem_dep entry must survive");
        assert_eq!(entry.memory.get(), mem_before, "O(1) path must not rewrite memory cells");
        assert!(
            h.cached_entry_current(entry, gen1, 1),
            "floor-aware currency must accept the unmoved stamp"
        );
        assert_eq!(c.len(), cache_len_before);
    }

    /// Selective `pool_changed` remap evicts touched mem_dep entries without raising `mem_dep_floor`
    /// or rewriting `c.memory` on untouched survivors; `!own_same` still raises `mem_dep_floor`.
    #[test]
    fn refresh_spans_remap_raises_floor_and_evicts_touched() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use super::mirror_cache::MirrorCacheMap;

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x10_0000,
            memory_entry: None,
        };
        h.memory.pool_created(&pool);
        h.memory.mapped(0x7000_0000, 0x10000, &pool, 0);
        h.memory.mapped(0x7001_0000, 0x10000, &pool, 0x10000);
        let gen0 = h.memory.generation();
        h.refresh_spans();
        assert_eq!(h.mem_dep_floor.get(), gen0);

        let r_keep = MirrorCacheMap::<super::mirror_tests::RecordedEntry>::make_record(11, 1);
        let r_drop = MirrorCacheMap::<super::mirror_tests::RecordedEntry>::make_record(12, 1);
        seed_mem_dep_mirror(&h, r_keep, 0x7000_0000, 0x10000, gen0);
        seed_mem_dep_mirror(&h, r_drop, 0x7001_0000, 0x10000, gen0);

        h.memory.unmapped(0x7001_0000, 0x10000);
        let gen1 = h.memory.generation();
        assert!(gen1 > gen0);
        let changed = h.memory.changed_since(gen0).expect("change log must cover gen0");
        assert!(!changed.is_empty());
        h.refresh_spans();

        assert_eq!(
            h.mem_dep_floor.get(),
            gen0,
            "selective pool_changed remap must not raise mem_dep_floor"
        );
        {
            let cache = h.mirror_cache.borrow();
            let kept = cache.get(&r_keep).expect("untouched range must survive");
            assert_eq!(
                kept.memory.get(),
                gen0,
                "selective remap must not rewrite surviving c.memory"
            );
            assert!(h.cached_entry_current(kept, gen1, 1));
            assert!(cache.get(&r_drop).is_none(), "touched range must be evicted");
            assert_eq!(cache.len(), 1);
        }

        // `!own_same` (new host-owned buffer) must still raise `mem_dep_floor`.
        h.own_made.set(h.own_made.get() + 1);
        h.refresh_spans();
        assert_eq!(h.mem_dep_floor.get(), gen1);
    }

    /// `refresh_spans` returns in O(1) when `(memory.generation, spans_made)` match the last run
    /// and retired/prune work is idle; a generation bump forces a real refresh.
    #[cfg(target_os = "macos")]
    #[test]
    fn refresh_spans_epoch_cache_skips_unchanged() {
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mem_gen = h.memory.generation();
        h.refresh_spans();
        let epoch = h.last_refresh_spans.get();
        assert_eq!(epoch, (mem_gen, h.spans_made.get()));
        SPAN_REFRESH_TRIED.with(|n| n.set(0));
        SPANNED_LOOKS.with(|n| n.set(0));
        h.refresh_spans();
        assert_eq!(h.last_refresh_spans.get(), epoch, "identical epoch must skip");
        assert_eq!(SPAN_REFRESH_TRIED.with(|n| n.get()), 0);
        assert_eq!(SPANNED_LOOKS.with(|n| n.get()), 0);

        h.memory.mapped(
            0x7001_0000,
            65536,
            &PoolInfo {
                id: 2,
                base: 0x3001_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let gen2 = h.memory.generation();
        assert_ne!(gen2, mem_gen);
        h.refresh_spans();
        assert_eq!(h.last_refresh_spans.get().0, gen2);

        // own_made alone must not stay cached (null-view retries for host-owned buffers).
        let epoch2 = h.last_refresh_spans.get();
        let own_before = h.last_refresh_own.get();
        h.own_made.set(h.own_made.get() + 1);
        h.refresh_spans();
        assert_eq!(h.last_refresh_spans.get(), epoch2);
        assert_ne!(h.last_refresh_own.get(), own_before);
        assert_eq!(h.last_refresh_own.get(), h.own_made.get());
    }

    /// Hoisted `dependencies` must re-read `resources_epoch` after a bump so a later remirror
    /// does not certify under a stale epoch.
    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_hoisted_deps_refresh_after_resource_epoch_bump() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let records = [0u32; 128];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let table = (heap.start, Rc::as_ptr(&heap).cast(), 0usize, 16usize);
        let _scope = h.clean_tables.begin(true);

        h.remirror_tables_with_batch(&roots, None, None);
        let deps0 = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_replaced.get(),
        };
        assert!(
            h.clean_tables.is_clean(table, deps0),
            "first remirror must mark clean under current deps"
        );

        h.resources_epoch.set(h.resources_epoch.get() + 1);
        let deps1 = table_clean::Dependencies {
            memory: deps0.memory,
            resources: h.resources_epoch.get(),
            spans: deps0.spans,
        };
        assert!(
            !h.clean_tables.is_clean(table, deps1),
            "epoch bump must stale the prior clean mark"
        );

        h.remirror_tables_with_batch(&roots, None, None);
        assert!(
            h.clean_tables.is_clean(table, deps1),
            "remirror must re-read resources_epoch and remark under the fresh deps"
        );
        assert!(
            !h.clean_tables.is_clean(table, deps0),
            "stale pre-bump deps must not hit after refresh"
        );
    }

    /// Call-site / internal fast-skip: no typed_buffers → no promotion; typed_buffers still promotes.
    #[cfg(target_os = "macos")]
    #[test]
    fn materialize_typed_buffers_fast_skip_without_typed_flag() {
        use crate::descriptor::View;
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let records = [0u32; 32];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        };
        h.memory.mapped(0x7000_0000, pool.len, &pool, 0);

        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        let typed_view = View::Placed(false, res, desc);
        crate::descriptor::record(start, typed_view);
        assert!(h.mirror(start).unwrap());
        assert!(heap.typed_pending.borrow().contains(0));

        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding_raw = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: false,
            ..Binding::default()
        };
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::binding_reads_typed(Some(&binding_raw)),
            "zero typed_buffers must skip Metric::Typed call site"
        );
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::typed_materialize_live(
                &root,
                Some(&binding_raw),
                None
            )
        );
        let typed_before = h.typed_views();
        let pending_before = heap.typed_pending.borrow().contains(0);
        h.materialize_typed_buffers(&root, Some(&binding_raw), None);
        assert_eq!(h.typed_views(), typed_before);
        assert_eq!(
            heap.typed_pending.borrow().contains(0),
            pending_before,
            "fast-skip must leave pending untouched without typed_buffers"
        );

        let binding_typed = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: true,
            ..Binding::default()
        };
        assert!(NativeHost::<super::mirror_tests::Recording>::binding_reads_typed(Some(
            &binding_typed
        )));
        // Typed shader but no Resource table and no heap_typed → still skip the timer path.
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::typed_materialize_live(
                &[],
                Some(&binding_typed),
                None
            ),
            "no Root::Table must skip typed materialize"
        );
        assert!(NativeHost::<super::mirror_tests::Recording>::typed_materialize_live(
            &root,
            Some(&binding_typed),
            None
        ));
        h.materialize_typed_buffers(&root, Some(&binding_typed), None);
        assert!(h.typed_views() > typed_before, "typed_buffers must still promote");
        assert!(!heap.typed_pending.borrow().contains(0));
    }

    /// `needs_typed_materialize` skips Metric::Typed when typed_buffers is set but nothing is pending
    /// in the bound table span (`*at..end`), and when the slot's `typed_buf_masks` bit is 0.
    #[cfg(target_os = "macos")]
    #[test]
    fn needs_typed_materialize_fast_skip_and_pending() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let records = [0u32; 32];
        let start = records.as_ptr() as u64;
        let table = h.heap(HeapKind::Resource, start, 4).unwrap();
        let root = [Some(Root::Table(table.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: true,
            ..Binding::default()
        };
        assert!(
            table.typed_pending.borrow().is_empty(),
            "fresh resource table starts with empty typed_pending"
        );
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &root,
                Some(&binding),
                None
            ),
            "typed_buffers with empty pending must skip Metric::Typed"
        );

        table.typed_pending.borrow_mut().set(0, true, false);
        assert!(
            NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &root,
                Some(&binding),
                None
            ),
            "pending typed bit inside *at..end must enter materialize"
        );
        table.typed_pending.borrow_mut().set(0, false, false);

        // Heap-wide pending outside the bound span must not trip Metric::Typed.
        let wide = [0u32; 256];
        let wide_start = wide.as_ptr() as u64;
        let wide_table = h.heap(HeapKind::Resource, wide_start, 64).unwrap();
        let wide_root = [Some(Root::Table(wide_table.clone(), 0))];
        // table_entries (0,4) → check = max(TABLE_CHECK=16, 4) = 16 → span 0..16.
        wide_table.typed_pending.borrow_mut().set(32, true, false);
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &wide_root,
                Some(&binding),
                None
            ),
            "pending typed bit outside *at..end must skip Metric::Typed"
        );
        wide_table.typed_pending.borrow_mut().set(32, false, false);
        wide_table.typed_pending.borrow_mut().set(5, true, false);
        assert!(
            NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &wide_root,
                Some(&binding),
                None
            ),
            "pending typed bit inside *at..end must enter materialize"
        );

        let masked = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: true,
            typed_buf_masks: Some([0u64; 16]),
            ..Binding::default()
        };
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &wide_root,
                Some(&masked),
                None
            ),
            "slot with typed_buf_masks bit 0 must skip Metric::Typed"
        );
        wide_table.typed_pending.borrow_mut().set(5, false, false);

        let heap_binding = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: true,
            heap_typed_buffers: true,
            ..Binding::default()
        };
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &[],
                Some(&heap_binding),
                Some(&table)
            ),
            "heap_typed_buffers without explicit pending must skip"
        );
        table.typed_pending.borrow_mut().set(1, true, true);
        assert!(
            NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &[],
                Some(&heap_binding),
                Some(&table)
            ),
            "heap_typed_buffers with explicit pending must enter materialize"
        );
    }

    /// Empty active twins: no command walk, cut untouched, no twin copies counted.
    #[cfg(target_os = "macos")]
    #[test]
    fn twin_copies_before_empty_twins_skips_commands() {
        let h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        assert!(h.twins.borrow().values().all(Option::is_none));
        let barrier = Cmd::Barrier;
        let fill = Cmd::Fill {
            dst: 0,
            len: 0,
            value: 0,
        };
        let cmds = [&barrier, &fill, &barrier];
        let mut cut = vec![true, true, true];
        let pre = h.twin_copies_before(&cmds, &mut cut);
        assert!(pre.is_empty(), "empty twins must return before allocating pre");
        assert_eq!(cut, [true, true, true], "empty twins must not rewrite cut");
        assert_eq!(h.twin_copies(), 0);
    }

    /// Mask-aware O(1) `needs_typed_materialize` skips unselected pending slots (including across
    /// 64-bit word boundaries and truncated spans) and `PendingTyped::take_slot` drains cleanly.
    #[cfg(target_os = "macos")]
    #[test]
    fn needs_typed_materialize_mask_filters_unselected_slots_and_crosses_word_boundary() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        const N: usize = 128;
        let records = vec![0u32; 8 * N];
        let start = records.as_ptr() as u64;
        let table = h.heap(HeapKind::Resource, start, N).unwrap();

        // Slot 5 pending, but typed_buf_masks[0] only selects bit 0 → must skip!
        table.typed_pending.borrow_mut().set(5, true, true);
        let root0 = [Some(Root::Table(table.clone(), 0))];
        let mut mask_bit0 = [0u64; 16];
        mask_bit0[0] = 1u64 << 0;
        let binding_bit0 = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: true,
            typed_buf_masks: Some(mask_bit0),
            ..Binding::default()
        };
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &root0,
                Some(&binding_bit0),
                None
            ),
            "pending slot 5 outside typed_buf_masks[0]=bit0 must skip Metric::Typed"
        );
        // Positive control: selecting bit 5 enters materialize.
        let mut mask_bit5 = [0u64; 16];
        mask_bit5[0] = 1u64 << 5;
        let binding_bit5 = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: true,
            typed_buf_masks: Some(mask_bit5),
            ..Binding::default()
        };
        assert!(
            NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &root0,
                Some(&binding_bit5),
                None
            ),
            "positive control: typed_buf_masks bit 5 must trigger materialize"
        );
        // `take_slot` clears both typed and explicit bits.
        assert!(table.typed_pending.borrow_mut().take_slot(5));
        assert!(!table.typed_pending.borrow().contains(5));
        assert!(!table.typed_pending.borrow().has_explicit());
        assert!(!table.typed_pending.borrow_mut().take_slot(5));

        // Cross-word boundary: table starts at 60, slot 66 is offset 6 (word 1).
        table.typed_pending.borrow_mut().set(66, true, false);
        let root60 = [Some(Root::Table(table.clone(), 60))];
        let mut mask_off5 = [0u64; 16];
        mask_off5[0] = 1u64 << 5;
        let mut mask_off6 = [0u64; 16];
        mask_off6[0] = 1u64 << 6;
        let binding_off5 = Binding {
            table_entries: vec![(0, 32)],
            typed_buffers: true,
            typed_buf_masks: Some(mask_off5),
            ..Binding::default()
        };
        let binding_off6 = Binding {
            table_entries: vec![(0, 32)],
            typed_buffers: true,
            typed_buf_masks: Some(mask_off6),
            ..Binding::default()
        };
        assert!(
            !NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &root60,
                Some(&binding_off5),
                None
            ),
            "word-boundary offset 5 must not match pending slot 66 (offset 6)"
        );
        assert!(
            NativeHost::<super::mirror_tests::Recording>::needs_typed_materialize(
                &root60,
                Some(&binding_off6),
                None
            ),
            "word-boundary offset 6 must match pending slot 66"
        );
        // Truncated span: end = 65 (< 66) must mask out offset 6.
        assert!(
            !table.typed_pending.borrow().has_any_in_mask(60, 65, 1u64 << 6),
            "bits past span end must not trigger has_any_in_mask"
        );
        let _ = records;
    }

    /// Parallel `FilterCtx` fast paths (`SlotOrigin::ParallelFiltered` for VIEW_TAG cache misses +
    /// `SlotOrigin::ParallelGuest` for direct-guest slots with pre-read tail & single-hash check)
    /// must emit identical `quick` and `cached_hits` outputs to the serial tiled path.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_classify_filtered_and_guest_parity_matches_serial() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::On);
        h.remirror_fast = quick_run::Switch::new(PrepMode::On);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 1024;
        let mut slots_p = vec![0u32; 8 * N];
        let mut slots_s = vec![0u32; 8 * N];
        let heap_p = h.heap(HeapKind::Resource, slots_p.as_mut_ptr() as u64, N).unwrap();
        let heap_s = h.heap(HeapKind::Resource, slots_s.as_mut_ptr() as u64, N).unwrap();
        heap_p.records.set(super::super::list::Records::Owned);
        heap_s.records.set(super::super::list::Records::Owned);

        // Seed 1 cached VIEW_TAG record on slot 0 (hits `pre_cached` on workers).
        record(heap_p.start, View::Constant(0x7000_0000, 256));
        assert!(h.mirror(heap_p.start).unwrap());
        let cached_rec = record_at(heap_p.start);
        heap_p.mirrored.borrow_mut().clear();

        // Seed 1 uncached VIEW_TAG record (hits `SlotOrigin::ParallelFiltered` on workers).
        let mut tmp_slot = [0u32; 8];
        record(tmp_slot.as_mut_ptr() as u64, View::Constant(0x7000_0200, 128));
        let uncached_rec = record_at(tmp_slot.as_ptr() as u64);
        assert!(!h.mirror_cache.borrow().contains_key(&uncached_rec));

        // Build 1 valid direct-guest slot (valid checksum) and 1 bad-checksum direct-guest slot.
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
        let mut good_guest = [0u8; 32];
        good_guest[0..4].copy_from_slice(&view_tag.to_le_bytes());
        good_guest[4..12].copy_from_slice(&0x0000_0000_0000_1234u64.to_le_bytes());
        let tail_words: [u32; 4] = [0x7000_0400, 0x0004_0000, 64, 0x0000_0000];
        for (k, w) in tail_words.iter().enumerate() {
            good_guest[16 + k * 4..20 + k * 4].copy_from_slice(&w.to_le_bytes());
        }
        let good_tail: [u8; 16] = good_guest[16..32].try_into().unwrap();
        let good_check = baremetal_backend::guest_descriptor::slot_check(&good_guest[4..12], &good_tail);
        good_guest[12..16].copy_from_slice(&good_check.to_le_bytes());

        let mut bad_guest = good_guest;
        bad_guest[12..16].copy_from_slice(&(good_check ^ 0xFFFF_FFFF).to_le_bytes());

        let write_raw = |buf: &mut [u32], idx: usize, bytes: &[u8]| {
            // SAFETY: `buf` holds `8 * N` u32s (`32 * N` bytes).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.as_mut_ptr().add(idx * 8).cast::<u8>(),
                    bytes.len(),
                );
            }
        };
        for i in 0..N {
            heap_p.clear_cleared_zero(i);
            heap_s.clear_cleared_zero(i);
            match i % 5 {
                0 => {
                    write_raw(&mut slots_p, i, &cached_rec);
                    write_raw(&mut slots_s, i, &cached_rec);
                }
                1 => {
                    write_raw(&mut slots_p, i, &uncached_rec);
                    write_raw(&mut slots_s, i, &uncached_rec);
                }
                2 => {
                    let mut foreign = [0u8; 12];
                    foreign[0..4].copy_from_slice(&(0xDEAD_0000u32 | i as u32).to_le_bytes());
                    write_raw(&mut slots_p, i, &foreign);
                    write_raw(&mut slots_s, i, &foreign);
                }
                3 => {
                    write_raw(&mut slots_p, i, &good_guest);
                    write_raw(&mut slots_s, i, &good_guest);
                }
                _ => {
                    write_raw(&mut slots_p, i, &bad_guest);
                    write_raw(&mut slots_s, i, &bad_guest);
                }
            }
        }

        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_made.get(),
        };
        // Parallel run: single 1024-slot span (>= parallel min_slots).
        let mut quick_p = Vec::new();
        let mut cached_p = Vec::new();
        h.classify_spans_guest(
            &heap_p,
            &[0..N],
            deps,
            &mut quick_p,
            &mut cached_p,
            None,
            PrepMode::On,
        );

        // Serial reference: small 64-slot spans (< parallel min_slots) force serial tiled path.
        let mut quick_s = Vec::new();
        let mut cached_s = Vec::new();
        for start in (0..N).step_by(64) {
            let mut q = Vec::new();
            let mut c = Vec::new();
            let base = cached_s.len() as u32;
            h.classify_spans_guest(
                &heap_s,
                &[start..start + 64],
                deps,
                &mut q,
                &mut c,
                None,
                PrepMode::On,
            );
            cached_s.extend(c);
            for (idx, rec, kind) in q {
                let kind = match kind {
                    Quick::Cached(k) => Quick::Cached(k + base),
                    other => other,
                };
                quick_s.push((idx, rec, kind));
            }
        }

        let fmt = |v: &[(usize, [u8; 12], Quick)]| -> Vec<(usize, [u8; 12], String)> {
            v.iter().map(|(i, r, k)| (*i, *r, format!("{k:?}"))).collect()
        };
        assert_eq!(fmt(&quick_p), fmt(&quick_s), "parallel FilterCtx + SlotOrigin must match serial exactly");
        assert_eq!(cached_p.len(), cached_s.len());
        assert!(!quick_p.is_empty());
        let _ = (slots_p, slots_s, tmp_slot);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn entry_cache_preserved_across_no_remap_pool_bump_and_foreign_general_populates_cache() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        h.entry_mode.set(EntryMode::On);
        h.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();
        let gen0 = h.memory.generation();
        let mut slots = [0u32; 8 * 4];
        let heap = h.heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 4).unwrap();
        record(heap.start, View::Constant(0x7000_0000, 256));
        let rec = unsafe { record_loaded(heap.start) };
        let res = h.resolve_entry(rec, 0x7000_0000, 256, None, true, None, h.resources_epoch.get());
        assert!(res.is_some());
        assert_eq!(h.entry_cache.borrow().map.len(), 1);
        assert_eq!(h.entry_cache.borrow().generation, gen0);

        // Generation-only pool creation (no remap): `refresh_spans` must carry `entry_cache.generation`
        // forward so cached buffer resolutions are NOT wiped.
        h.memory.pool_created(&PoolInfo { id: 2, base: 0x4000_0000, len: 65536, memory_entry: None });
        let gen1 = h.memory.generation();
        assert!(gen1 > gen0);
        h.refresh_spans();
        assert_eq!(h.entry_cache.borrow().generation, gen1);
        assert_eq!(h.entry_cache.borrow().map.len(), 1);

        // General path (`mirror_record_typed`) on a foreign non-view record must populate ForeignMissCache.
        let foreign = [0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8];
        assert!(!h.foreign_miss_hit(&foreign));
        assert_eq!(
            h.mirror_record_typed(&heap, 1, foreign, gen1, h.resources_epoch.get(), false).unwrap(),
            false
        );
        assert!(
            h.foreign_miss_hit(&foreign),
            "general mirror_record_typed on foreign record must populate ForeignMissCache"
        );
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn drain_deferred_mirrors_skips_known_foreign_and_cleared_zero_then_mirrors_new_view() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        h.memory.mapped(
            0x7100_0000,
            65536,
            &PoolInfo { id: 1, base: 0x3100_0000, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();
        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        // Slot 0: cleared_zero (default true on fresh heap) with foreign bytes -> skipped.
        let foreign_a: [u8; 12] = [0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8];
        unsafe {
            std::ptr::copy_nonoverlapping(foreign_a.as_ptr(), start as *mut u8, 12);
        }
        // Slot 1: cleared_zero=false, known in ForeignMissCache -> skipped.
        let foreign_b: [u8; 12] = [0xCA, 0xFE, 0xBA, 0xBE, 9, 8, 7, 6, 5, 4, 3, 2];
        heap.clear_cleared_zero(1);
        h.note_foreign_miss(&foreign_b);
        unsafe {
            std::ptr::copy_nonoverlapping(foreign_b.as_ptr(), (start + 32) as *mut u8, 12);
        }
        // Slot 2: cleared_zero=false, NOT in ForeignMissCache -> runs Quick::Nothing once and caches.
        let foreign_c: [u8; 12] = [0xBA, 0xAD, 0xF0, 0x0D, 3, 3, 3, 3, 4, 4, 4, 4];
        heap.clear_cleared_zero(2);
        unsafe {
            std::ptr::copy_nonoverlapping(foreign_c.as_ptr(), (start + 64) as *mut u8, 12);
        }

        h.quick_mirrored.set(0);
        let ops = [
            (heap.clone(), 0usize, start, true, foreign_a),
            (heap.clone(), 1usize, start + 32, true, foreign_b),
            (heap.clone(), 2usize, start + 64, true, foreign_c),
        ];
        assert!(h.mirror_expected_batch(&ops).is_empty());
        assert_eq!(
            h.quick_mirrored.get(),
            1,
            "slots 0 (cleared_zero) and 1 (ForeignMissCache) must skip; only slot 2 runs once"
        );
        assert_eq!(
            h.foreign_miss_hit(&foreign_c),
            !cleared_zero_skip_enabled(),
            "foreign_miss skips insert when will_set_cz && cz_skip (matching quick_run.rs)"
        );
        assert!(heap.is_cleared_zero(2));

        // Second pass over the exact same 3 slots: all 3 skip (0 quick mirrors).
        h.quick_mirrored.set(0);
        assert!(h.mirror_expected_batch(&ops).is_empty());
        assert_eq!(h.quick_mirrored.get(), 0, "repeat foreign drain must skip every slot");

        // Writing a valid view into previously-skipped slot 0 MUST mirror immediately.
        record(start, View::Constant(0x7100_0000, 256));
        let valid_rec = unsafe { record_loaded(start) };
        let valid_ops = [(heap.clone(), 0usize, start, true, valid_rec)];
        assert!(h.mirror_expected_batch(&valid_ops).is_empty());
        assert_eq!(
            h.mirrored_record(start),
            Some(valid_rec),
            "subsequent valid view written into skipped foreign slot must mirror immediately"
        );
        assert!(!heap.is_cleared_zero(0));

        // `count_quick` with `Nothing::Empty` must NOT pollute ForeignMissCache with `[0; 12]`.
        assert!(!h.foreign_miss_hit(&[0u8; 12]));
        h.count_quick([0u8; 12], Some(Nothing::Empty), false);
        assert!(
            !h.foreign_miss_hit(&[0u8; 12]),
            "Nothing::Empty must not insert [0; 12] into ForeignMissCache"
        );
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn refresh_spans_entry_cache_va_hull_skips_disjoint_and_evicts_overlapping() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        h.entry_mode.set(EntryMode::On);
        // Map two distant ranges (0x7000_0000 and 0x7200_0000) plus two disjoint scratch ranges
        // below (0x6000_0000) and above (0x8000_0000).
        let p1 = PoolInfo { id: 1, base: 0x3000_0000, len: 0x4_0000, memory_entry: None };
        let p2 = PoolInfo { id: 2, base: 0x3100_0000, len: 0x4_0000, memory_entry: None };
        h.memory.mapped(0x7000_0000, 0x2_0000, &p1, 0);
        h.memory.mapped(0x7200_0000, 0x2_0000, &p1, 0x2_0000);
        h.refresh_spans();

        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();

        // Populate EntryCache with two entries:
        // - slot 0: unaligned offset inside page [0x7000_0000, 0x7001_0000)
        // - slot 1: inside page [0x7200_0000, 0x7201_0000)
        record(start, View::Constant(0x7000_4000, 256));
        record(start + 32, View::Constant(0x7200_0100, 256));
        let rec0 = unsafe { record_loaded(start) };
        let rec1 = unsafe { record_loaded(start + 32) };
        let ep = h.resources_epoch.get();
        assert!(h.resolve_entry(rec0, 0x7000_4000, 256, None, true, None, ep).is_some());
        assert!(h.resolve_entry(rec1, 0x7200_0100, 256, None, true, None, ep).is_some());
        {
            let ec = h.entry_cache.borrow();
            assert_eq!(ec.map.len(), 2);
            assert_eq!(ec.min_va, 0x7000_0000);
            assert_eq!(ec.max_va, 0x7201_0000);
            assert_eq!(ec.retain_walks, 0);
        }

        // 1) Selective remap strictly BELOW min_va: hull short-circuits (`retain_walks` stays 0).
        h.memory.mapped(0x6000_0000, 0x1_0000, &p2, 0);
        h.refresh_spans();
        {
            let ec = h.entry_cache.borrow();
            assert_eq!(ec.generation, h.memory.generation());
            assert_eq!(ec.map.len(), 2);
            assert_eq!(ec.retain_walks, 0, "disjoint remap below min_va must skip map.retain");
        }

        // 2) Selective remap strictly ABOVE max_va (exact boundary `c_min == max_va`): skips.
        h.memory.mapped(0x7201_0000, 0x1_0000, &p2, 0x1_0000);
        h.refresh_spans();
        {
            let ec = h.entry_cache.borrow();
            assert_eq!(ec.generation, h.memory.generation());
            assert_eq!(ec.map.len(), 2);
            assert_eq!(ec.retain_walks, 0, "disjoint remap at c_min == max_va must skip map.retain");
        }

        // 3) Overlapping selective remap on page [0x7000_0000, 0x7001_0000) (even though rec0
        //    starts at 0x7000_4000): page-aligned hull catches it, walks retain, evicts ONLY rec0.
        h.memory.mapped(0x7000_0000, 0x1_0000, &p2, 0x2_0000);
        h.refresh_spans();
        {
            let ec = h.entry_cache.borrow();
            assert_eq!(ec.generation, h.memory.generation());
            assert_eq!(ec.retain_walks, 1);
            assert_eq!(ec.map.len(), 1, "only overlapping entry rec0 must be evicted");
            let t0 = u64::from_ne_bytes(rec0[4..].try_into().unwrap());
            let t1 = u64::from_ne_bytes(rec1[4..].try_into().unwrap());
            assert!(!ec.map.contains_key(&t0));
            assert!(ec.map.contains_key(&t1));
            // Monotonic hull does not shrink on partial retain.
            assert_eq!(ec.min_va, 0x7000_0000);
            assert_eq!(ec.max_va, 0x7201_0000);
        }

        // 4) Insert a third entry at 0x7100_0000 and then evict both surviving entries.
        record(start + 64, View::Constant(0x7100_0000, 256));
        let rec2 = unsafe { record_loaded(start + 64) };
        h.memory.mapped(0x7100_0000, 0x1_0000, &p2, 0x3_0000);
        h.refresh_spans();
        assert!(h.resolve_entry(rec2, 0x7100_0000, 256, None, true, None, ep).is_some());
        assert_eq!(h.entry_cache.borrow().map.len(), 2);

        h.memory.unmapped(0x7100_0000, 0x1_0000);
        h.memory.unmapped(0x7200_0000, 0x1_0000);
        h.refresh_spans();
        {
            let ec = h.entry_cache.borrow();
            assert!(ec.map.is_empty(), "all overlapping entries must be evicted");
            assert_eq!(ec.min_va, u64::MAX, "empty cache must reset hull min_va");
            assert_eq!(ec.max_va, 0, "empty cache must reset hull max_va");
        }
        let _ = (heap, slots);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mirror_nothing_drain_run_skips_volatile_writes_only_when_cleanly_cleared_zero() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        let addr_pages = h.view_addresses(&heap).expect("addr table");
        let stride_pages = h.view_strides(&heap).expect("stride table");

        // Seed distinct non-zero sentinels in addresses & strides for slots 0..4 so we can observe
        // directly whether `mirror_nothing_drain_run` wrote zeros or skipped the volatile writes.
        let sentinel_addr = [0xDEAD_BEEFu32; 8];
        let sentinel_stride = 0xCAFE_BABEu32;
        let sentinel_image = 0x1234_5678u32;
        for slot in 0..4usize {
            addr_pages.write_at(8 * slot, &sentinel_addr);
            NativeHost::<super::mirror_tests::Recording>::write_stride_words(
                &stride_pages,
                slot,
                sentinel_stride,
                sentinel_image,
            );
            heap.set_side_table_nonzero(slot);
        }

        // Slot 0: unstamped + cleared_zero=true (default on fresh heap) + !slot_has_views -> SKIPS writes.
        assert!(heap.is_cleared_zero(0));

        // Slot 1: stamped (`old_stamp.is_some()`) + cleared_zero=true + !slot_has_views -> MUST zero.
        heap.mirrored.borrow_mut().insert(
            1,
            MirrorStamp::new(
                [1; 12],
                h.memory.generation(),
                h.resources_epoch.get(),
                false,
                false,
                false,
                None,
            ),
        );
        assert!(heap.is_cleared_zero(1));

        // Slot 2: unstamped + cleared_zero=false + !slot_has_views -> MUST zero and set cleared_zero.
        heap.clear_cleared_zero(2);
        assert!(!heap.is_cleared_zero(2));

        // Slot 3: unstamped + cleared_zero=true + slot_has_views=true -> MUST zero and clear view bit.
        heap.mark_slot_has_view(3);
        assert!(heap.is_cleared_zero(3));

        let nothing_empty = Quick::Nothing {
            kind: Nothing::Empty,
            words: Some(([0; 8], 0)),
        };
        let foreign_rec: [u8; 12] = [0xFA, 0xCE, 0xB0, 0x0C, 1, 2, 3, 4, 5, 6, 7, 8];
        let nothing_foreign = Quick::Nothing {
            kind: Nothing::Foreign,
            words: Some(([0; 8], 0)),
        };
        let entries = [
            (0usize, [0u8; 12], nothing_empty),
            (1usize, foreign_rec, nothing_foreign),
            (2usize, [0u8; 12], nothing_empty),
            (3usize, [0u8; 12], nothing_empty),
        ];
        h.mirror_nothing_drain_run(&heap, &entries);

        let read_addr = |slot: usize| -> [u32; 8] {
            unsafe { addr_pages.ptr().cast::<u32>().add(8 * slot).cast::<[u32; 8]>().read() }
        };
        let read_stride = |slot: usize| -> (u32, u32) {
            unsafe {
                let base = stride_pages.ptr().cast::<u32>();
                (
                    base.add(slot).read(),
                    base.add(baremetal_shader::emit::HEAP_VIEWS as usize + slot).read(),
                )
            }
        };

        // Slot 0: cleanly unstamped + cleared_zero + !slot_has_views -> redundant volatile writes skipped.
        assert_eq!(read_addr(0), sentinel_addr, "slot 0 must skip redundant addresses zero write");
        assert_eq!(
            read_stride(0),
            (sentinel_stride, sentinel_image),
            "slot 0 must skip redundant strides zero write"
        );
        assert!(heap.is_cleared_zero(0));

        // Slots 1, 2, 3: MUST all have been zeroed!
        for slot in [1usize, 2, 3] {
            assert_eq!(read_addr(slot), [0u32; 8], "slot {slot} addresses must be zeroed");
            assert_eq!(read_stride(slot), (0, 0), "slot {slot} strides must be zeroed");
            assert!(heap.is_cleared_zero(slot), "slot {slot} must be marked cleared_zero");
        }
        assert!(heap.mirrored.borrow().get(&1).is_none(), "slot 1 stamp must be removed");
        assert!(
            heap.slot_has_views
                .borrow()
                .get(0)
                .is_none_or(|&w| (w & (1u64 << 3)) == 0),
            "slot 3 slot_has_views bit must be cleared"
        );
        assert_eq!(
            h.foreign_miss_hit(&foreign_rec),
            !cleared_zero_skip_enabled(),
            "foreign_miss skips insert when will_set_cz && cz_skip (matching quick_run.rs)"
        );
        let _ = slots;
    }

    /// Off-lock parallel prep (`with_unlock_for_test(true)`) with multi-CBV draws (exercising the
    /// 4-entry `memo_mru` ring), `sampler_words`, `atomic_locks`, and 6 distinct VBs/IBs (exercising
    /// the 8-entry `SubArgCache::span_mru`) must match serial `prep` bit-for-bit.
    #[cfg(target_os = "macos")]
    #[test]
    fn offlock_parallel_prep_matches_serial_and_caches_sampler_locks_and_8_spans() {
        use baremetal_shader::emit::{UserData, VIEW_STRIDES};
        use baremetal_shader::RootType;
        use super::super::list::View as RootView;
        use super::super::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        h.args_memo_on = true;
        let mem = vec![0u8; 0x2_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x1000);
        let mut rslots = [0u32; 8 * 8];
        let mut sslots = [0u32; 8 * 4];
        let rheap = h
            .heap(HeapKind::Resource, rslots.as_mut_ptr() as u64, 8)
            .unwrap();
        let sheap = h
            .heap(HeapKind::Sampler, sslots.as_mut_ptr() as u64, 4)
            .unwrap();

        let ps_binding = Binding {
            dwords: 2,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            views: vec![(1, RootView::Cbv), (2, RootView::Cbv), (3, RootView::Cbv)],
            sampler_words: true,
            atomic_locks: true,
            ..Binding::default()
        };
        let vs_binding = Binding {
            dwords: 2,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 1,
            }],
            views: vec![
                (1, RootView::Cbv),
                (2, RootView::Cbv),
                (VIEW_STRIDES, RootView::Srv),
            ],
            sampler_words: true,
            atomic_locks: true,
            ps: Some(Rc::new(ps_binding)),
            ..Binding::default()
        };

        // Warm args_memo with 3 CBV addresses so parallel workers hit the memo (4-entry MRU ring).
        let cbv_addrs = [0x7000_0000u64, 0x7000_0400, 0x7000_0800];
        let mut warm_arena = arena::SubmitArena::default();
        let mut warm_check = descriptor_batch::Check::default();
        let mut sub_cache = SubArgCache::default();
        type TestBackend = crate::native::host::mirror_tests::Recording;
        let cmds: Vec<Cmd<TestBackend>> = (0..16)
            .map(|i| {
                let vb_base = 0x7000_2000u64 + ((i % 6) as u64) * 0x200;
                Cmd::Draw {
                    pso: Rc::new(()),
                    binding: Some(Rc::new(vs_binding.clone())),
                    topology: baremetal_backend::resources::Topology::Triangles,
                    state: Default::default(),
                    targets: Targets {
                        color: Vec::new().into(),
                        depth: None,
                    },
                    root: vec![
                        Some(Root::Constants(vec![i as u32, (i * 3) as u32])),
                        Some(Root::View(cbv_addrs[0])),
                        Some(Root::View(cbv_addrs[1])),
                        Some(Root::View(cbv_addrs[2])),
                    ],
                    heaps: (Some(rheap.clone()), Some(sheap.clone())),
                    vertex: vec![(0, vb_base, 128), (1, vb_base + 128, 128)],
                    index: Some((0x7000_4000, 64, false)),
                    call: DrawCall::Indexed {
                        index_count: 3,
                        instance_count: 1,
                        first_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                        wide: false,
                    },
                    indirect: None,
                    count: None,
                    records: (0, 1),
                }
            })
            .collect();

        // Prime memo via serial prep of cmd[0] and verify SubArgCache populates sampler/locks/memo.
        let _ = h
            .prep_with_pod(
                &cmds[0],
                &mut warm_arena.prep,
                &mut warm_arena.pass,
                &mut warm_check,
                None,
                Some(&mut sub_cache),
            )
            .unwrap();
        assert!(sub_cache.sampler_words.is_some());
        assert!(sub_cache.locks.is_some());
        assert!(sub_cache.args_memo_validated.is_some());

        // Serial reference snapshots across all 16 commands.
        let mut ser_arena = arena::SubmitArena::default();
        let mut ser_check = descriptor_batch::Check::default();
        let mut ser_cache = SubArgCache::default();
        let mut ser_snaps = Vec::with_capacity(cmds.len());
        for c in &cmds {
            let b0 = ser_arena.prep.prep_bufs.len();
            let v0 = ser_arena.prep.prep_vertex.len();
            let c0 = ser_arena.prep.root_cbv_reads.len();
            let p = h
                .prep_with_pod(
                    c,
                    &mut ser_arena.prep,
                    &mut ser_arena.pass,
                    &mut ser_check,
                    None,
                    Some(&mut ser_cache),
                )
                .unwrap();
            ser_snaps.push(NativeHost::parallel_prep_verify_snap(
                &p,
                &ser_arena.prep,
                b0,
                v0,
                c0,
            ));
        }

        // Parallel off-lock prep (`with_unlock_for_test(true)`) must match serial bit-for-bit.
        let mut par_arena = arena::SubmitArena::default();
        let mut par_check = descriptor_batch::Check::default();
        let mut par_cache = SubArgCache::default();
        for c in &cmds {
            par_arena
                .parallel_prep
                .candidates
                .push(c as *const Cmd<_> as *const ());
        }
        let filled = crate::native::offlock_prep::with_unlock_for_test(true, || {
            h.parallel_prep_fill(&mut par_arena.parallel_prep, true, true)
        });
        assert!(filled);
        assert!(
            par_arena.parallel_prep.pods.iter().all(|p| p.is_parallel()),
            "all multi-CBV draws must stay on the parallel pod path"
        );
        for (i, c) in cmds.iter().enumerate() {
            let b0 = par_arena.prep.prep_bufs.len();
            let v0 = par_arena.prep.prep_vertex.len();
            let c0 = par_arena.prep.root_cbv_reads.len();
            let pod = par_arena.parallel_prep.pods[i];
            let p = h
                .prep_with_pod(
                    c,
                    &mut par_arena.prep,
                    &mut par_arena.pass,
                    &mut par_check,
                    Some((&par_arena.parallel_prep, pod)),
                    Some(&mut par_cache),
                )
                .unwrap();
            let snap = NativeHost::parallel_prep_verify_snap(&p, &par_arena.prep, b0, v0, c0);
            assert!(
                snap == ser_snaps[i],
                "off-lock parallel prep mismatch at cmd {i}"
            );
        }
        assert!(
            par_arena.parallel_prep.resolved_bufs.is_empty(),
            "direct buf_keys commit must not populate intermediate resolved_bufs"
        );
        // Verify single-pool linear run_mru captured the pool run without thrashing exact span_mru.
        let live_runs = par_cache.run_mru.iter().filter(|e| e.is_some()).count();
        assert_eq!(
            live_runs, 1,
            "all 13 VB/IB offsets in one linear pool must hit a single run_mru entry"
        );
        assert!(
            par_cache.span_mru.iter().all(Option::is_none),
            "linear pool spans must stay in run_mru without evicting exact span_mru"
        );
        // Verify mid-submit `args_memo.bufs` eviction still commits bit-for-bit via fallback.
        h.args_memo.borrow_mut().bufs.clear();
        let mut evicted_cache = SubArgCache::default();
        let b0 = par_arena.prep.prep_bufs.len();
        let v0 = par_arena.prep.prep_vertex.len();
        let c0 = par_arena.prep.root_cbv_reads.len();
        let p = h
            .prep_with_pod(
                &cmds[0],
                &mut par_arena.prep,
                &mut par_arena.pass,
                &mut par_check,
                Some((&par_arena.parallel_prep, par_arena.parallel_prep.pods[0])),
                Some(&mut evicted_cache),
            )
            .unwrap();
        let evicted_snap = NativeHost::parallel_prep_verify_snap(&p, &par_arena.prep, b0, v0, c0);
        assert!(
            evicted_snap == ser_snaps[0],
            "parallel commit must match serial after mid-submit args_memo.bufs eviction"
        );
        let _ = (rslots, sslots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_single_slot_mirror_preserves_clean_mru_and_clears_on_invalidation() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        let mem = vec![0u8; 0x1_0000].into_boxed_slice();
        h.memory.mapped(
            0x7200_0000,
            mem.len(),
            &PoolInfo {
                id: 1,
                base: mem.as_ptr() as usize,
                len: mem.len(),
                memory_entry: None,
            },
            0,
        );
        let step = NativeHost::<super::mirror_tests::Recording>::TABLE_CHECK;
        let total = step * 3;
        let mut slots = vec![0u32; 8 * total];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, total).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        record(start, View::Constant(0x7200_0000, 256));
        record(start + (step * 32) as u64, View::Constant(0x7200_0200, 256));

        let _scope = h.clean_tables.begin(true);
        let mut check = descriptor_batch::Check::default();
        let binding = Binding {
            table_entries: vec![(0, step)],
            ..Binding::default()
        };
        let table_a = (start, Rc::as_ptr(&heap).cast(), 0usize, step);
        let table_b = (start, Rc::as_ptr(&heap).cast(), step, step * 2);

        // First scan mirrors slot 0 (table A) and marks table A clean in MRU.
        h.remirror_tables_with_batch(&[Some(Root::Table(heap.clone(), 0))], Some(&binding), Some(&mut check));
        let deps = h.batch_dependencies();
        assert!(
            check.is_mru_clean(table_a, deps),
            "table A must remain in clean MRU after single-slot mirror with unchanged epochs"
        );

        // Second scan mirrors slot `step` (disjoint table B): table A must NOT be wiped from MRU, and table B joins MRU.
        h.remirror_tables_with_batch(&[Some(Root::Table(heap.clone(), step))], Some(&binding), Some(&mut check));
        assert!(
            check.is_mru_clean(table_a, deps),
            "mirroring a single slot in disjoint table B must not wipe unrelated clean table A from MRU"
        );
        assert!(
            check.is_mru_clean(table_b, deps),
            "newly mirrored table B must remain in clean MRU"
        );

        // Moving a dependency epoch (`resources_epoch`) during a mirror MUST clear the MRU.
        h.resources_epoch.set(h.resources_epoch.get() + 1);
        record(start + (step * 2 * 32) as u64, View::Constant(0x7200_0400, 256));
        h.remirror_tables_with_batch(&[Some(Root::Table(heap.clone(), step * 2))], Some(&binding), Some(&mut check));
        assert!(
            !check.is_mru_clean(table_a, deps),
            "MRU must not match stale deps after resources_epoch moves"
        );
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_large_ordered_slice_parallel_matches_serial_bit_for_bit() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        // Pure coalescing unit checks: contiguous merge, dedup, sparse runs, and unsorted fail-closed.
        let mut ranges = Vec::new();
        assert!(ordered_slice_to_ranges(&[], &mut ranges));
        assert!(ranges.is_empty());
        assert!(ordered_slice_to_ranges(&[2, 3, 3, 4, 10, 11, 20], &mut ranges));
        assert_eq!(ranges, vec![2..5, 10..12, 20..21]);
        assert!(!ordered_slice_to_ranges(&[5, 4, 6], &mut ranges));
        assert!(ranges.is_empty());

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        h.dense_entries = true;
        h.fast_buffers = true;
        h.record_loads = true;
        h.cache_mirrors = true;
        h.quick_run = quick_run::Switch::new(PrepMode::On);
        h.remirror_fast = quick_run::Switch::new(PrepMode::On);
        let mem = vec![0u8; 0x2_0000].into_boxed_slice();
        h.memory.mapped(
            0x7300_0000,
            mem.len(),
            &PoolInfo {
                id: 1,
                base: mem.as_ptr() as usize,
                len: mem.len(),
                memory_entry: None,
            },
            0,
        );

        const N: usize = 1024;
        let mut slots_p = vec![0u32; 8 * N];
        let mut slots_s = vec![0u32; 8 * N];
        let heap_p = h.heap(HeapKind::Resource, slots_p.as_mut_ptr() as u64, N).unwrap();
        let heap_s = h.heap(HeapKind::Resource, slots_s.as_mut_ptr() as u64, N).unwrap();
        heap_p.records.set(super::super::list::Records::Owned);
        heap_s.records.set(super::super::list::Records::Owned);

        // Sparse sorted ordered slice with >= 512 slots (triggers both 6-thread scan + TITLE unlock).
        let mut ordered = Vec::with_capacity(600);
        for i in 0..N {
            if i % 3 != 1 && ordered.len() < 600 {
                ordered.push(i);
            }
        }
        assert!(ordered.len() >= 512);
        for (k, &idx) in ordered.iter().enumerate() {
            if k % 5 == 0 {
                let addr = 0x7300_0000u64 + ((k % 64) as u64) * 256;
                record(heap_p.start + idx as u64 * 32, View::Constant(addr, 256));
                record(heap_s.start + idx as u64 * 32, View::Constant(addr, 256));
            }
        }
        // Populate an excluded slot (not in `ordered`) to prove parallel ordered scan skips it.
        record(heap_p.start + 32, View::Constant(0x7300_0000, 256));
        record(heap_s.start + 32, View::Constant(0x7300_0000, 256));

        let deps = h.batch_dependencies();
        let mut quick_p = Vec::new();
        let mut cached_p = Vec::new();
        let mut spans = Vec::new();
        assert!(ordered_slice_to_ranges(&ordered, &mut spans));
        crate::native::offlock_prep::with_unlock_for_test(true, || {
            h.classify_spans_guest(
                &heap_p,
                &spans,
                deps,
                &mut quick_p,
                &mut cached_p,
                None,
                PrepMode::On,
            );
        });

        let mut quick_s = Vec::new();
        let mut cached_s = Vec::new();
        h.classify_changes(
            &heap_s,
            ordered.iter().copied(),
            deps,
            &mut quick_s,
            Some(&mut cached_s),
            None,
            |index| h.scan_record(&heap_s, index, true, None, true),
        );

        let proj = |q: &[(usize, [u8; 12], Quick)]| -> Vec<(usize, [u8; 12])> {
            q.iter().map(|&(i, r, _)| (i, r)).collect()
        };
        assert_eq!(
            proj(&quick_p),
            proj(&quick_s),
            "parallel ordered_slice classify must match serial classify_changes in exact slot order"
        );
        assert!(
            !quick_p.iter().any(|&(i, _, _)| i == 1),
            "excluded slot 1 must not be scanned by parallel ordered_slice path"
        );
        let _ = (slots_p, slots_s, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resolve_span_cached_run_mru_hits_and_invalidates_and_resident_dedups() {
        use crate::native::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mem_a = vec![0u8; 0x2_0000].into_boxed_slice();
        let mem_b = vec![0u8; 0x2_0000].into_boxed_slice();
        let pool_a = PoolInfo {
            id: 1,
            base: mem_a.as_ptr() as usize,
            len: mem_a.len(),
            memory_entry: None,
        };
        let pool_b = PoolInfo {
            id: 2,
            base: mem_b.as_ptr() as usize,
            len: mem_b.len(),
            memory_entry: None,
        };
        h.memory.mapped(0x7400_0000, mem_a.len(), &pool_a, 0);
        let mut cache_val = SubArgCache::default();
        let mut cache = Some(&mut cache_val);

        // First lookup populates 1 run_mru entry covering [0x7400_0000, 0x7402_0000).
        let (b0, p0) = h.resolve_span_cached(0x7400_0100, 64, &mut cache).unwrap();
        // Distinct mesh offset in the same pool hits run_mru with exact pointer arithmetic.
        let (b1, p1) = h.resolve_span_cached(0x7400_1200, 128, &mut cache).unwrap();
        assert!(Rc::ptr_eq(&b0, &b1));
        assert_eq!(p1 as usize - p0 as usize, 0x1100);
        assert_eq!(
            cache.as_ref().unwrap().run_mru.iter().filter(|e| e.is_some()).count(),
            1
        );

        // Remapping bumps memory generation and invalidates the old run_mru entry.
        h.memory.unmapped(0x7400_0000, mem_a.len());
        h.memory.mapped(0x7400_0000, mem_b.len(), &pool_b, 0);
        let (b2, p2) = h.resolve_span_cached(0x7400_0100, 64, &mut cache).unwrap();
        assert!(!Rc::ptr_eq(&b0, &b2));
        assert_eq!(p2 as usize, mem_b.as_ptr() as usize + 0x100);

        // Resident buffer deduplication: collapses repeats (fast path <= 32 + overflow > 32).
        let vals: Vec<usize> = (0..40).collect();
        let mut out: Vec<&usize> = Vec::new();
        let mut last: *const usize = std::ptr::null();
        let mut overflow: Option<CacheSet<usize>> = None;
        for _ in 0..3 {
            for v in &vals {
                push_unique_resident_buf(v, &mut out, &mut last, &mut overflow);
                push_unique_resident_buf(v, &mut out, &mut last, &mut overflow);
            }
        }
        assert_eq!(out.len(), 40);
        assert!(overflow.is_some(), "overflow CacheSet must engage above 32 unique buffers");
        assert!(out.iter().enumerate().all(|(i, &&v)| v == i));
        let _ = (mem_a, mem_b);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn stamp_current_keeps_memory_independent_across_floor_bumps_and_selective_remaps() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};
        use super::mirror_cache::MirrorCacheMap;

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mem = vec![0u8; 0x3_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 71,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory.pool_created(&pool);
        h.memory.mapped(0x7500_0000, 0x1_0000, &pool, 0);
        h.memory.mapped(0x7501_0000, 0x1_0000, &pool, 0x1_0000);
        h.refresh_spans();
        let gen0 = h.memory.generation();
        assert_eq!(h.mem_dep_floor.get(), gen0);

        let mut slots = [0u32; 8 * 4];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        // Slot 0: texture SRV (`memory_independent = true`).
        // Slot 1: untouched buffer view at `0x7500_0000`.
        // Slot 2: buffer view at `0x7501_0000` (will be unmapped selectively).
        let tex = Rc::new(701usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start, View::Shader(tex_key, None));
        record(start + 32, View::Constant(0x7500_0000, 256));
        record(start + 64, View::Constant(0x7501_0000, 256));
        assert_eq!(h.mirror(start), Ok(true));
        assert_eq!(h.mirror(start + 32), Ok(true));
        assert_eq!(h.mirror(start + 64), Ok(true));
        let epoch0 = h.resources_epoch.get();
        assert!(
            heap.mirrored.borrow().get(&0).unwrap().memory_independent(),
            "texture SRV stamp must be marked memory_independent"
        );

        let r_keep = MirrorCacheMap::<super::mirror_tests::RecordedEntry>::make_record(710, 1);
        let r_drop = MirrorCacheMap::<super::mirror_tests::RecordedEntry>::make_record(711, 1);
        seed_mem_dep_mirror(&h, r_keep, 0x7500_0000, 0x1_0000, gen0);
        seed_mem_dep_mirror(&h, r_drop, 0x7501_0000, 0x1_0000, gen0);

        // Selective remap of `0x7501_0000`: must NOT raise `mem_dep_floor` or rewrite surviving `c.memory`,
        // must keep untouched slot 1 & `r_keep` valid, and must invalidate touched slot 2 & `r_drop`.
        h.memory.unmapped(0x7501_0000, 0x1_0000);
        let gen1 = h.memory.generation();
        assert!(gen1 > gen0);
        h.refresh_spans();
        h.follow_title_pages();
        assert_eq!(h.mem_dep_floor.get(), gen0, "selective pool_changed must not raise mem_dep_floor");
        {
            let cache = h.mirror_cache.borrow();
            let kept = cache.get(&r_keep).expect("untouched mem_dep cache entry must survive");
            assert_eq!(kept.memory.get(), gen0, "surviving c.memory must remain untouched");
            assert!(h.cached_entry_current(kept, gen1, 1));
            assert!(cache.get(&r_drop).is_none(), "touched mem_dep cache entry must be evicted");
        }
        {
            let mirrored = heap.mirrored.borrow();
            assert!(
                h.stamp_current(mirrored.get(&0).unwrap(), gen1, epoch0),
                "texture stamp stays valid across selective remap"
            );
            assert!(
                h.stamp_current(mirrored.get(&1).unwrap(), gen1, epoch0),
                "untouched buffer stamp stays valid without mem_dep_floor bump"
            );
            assert!(
                mirrored.get(&2).is_none_or(|s| s.memory != gen0),
                "touched buffer stamp must be invalidated/remirrored by follow_title_pages on selective remap"
            );
        }

        // Hard floor bump (`purge_memory_cache` as on pool release): invalidates buffer stamp 1,
        // while `memory_independent()` texture stamp 0 MUST remain valid.
        let gen2 = gen1 + 5;
        h.purge_memory_cache(gen2);
        assert_eq!(h.mem_dep_floor.get(), gen2);
        {
            let mirrored = heap.mirrored.borrow();
            assert!(
                h.stamp_current(mirrored.get(&0).unwrap(), gen2, epoch0),
                "memory_independent stamp must survive mem_dep_floor bump"
            );
            assert!(
                !h.stamp_current(mirrored.get(&1).unwrap(), gen2, epoch0),
                "mem-dep buffer stamp must invalidate when mem_dep_floor passes its generation"
            );
        }

        // Replacing the texture bumps resource_version and invalidates stamp 0 cleanly.
        let tex2 = Rc::new(702usize);
        h.register_texture(tex_key, &tex2);
        let epoch1 = h.resources_epoch.get();
        assert!(
            !h.stamp_current(heap.mirrored.borrow().get(&0).unwrap(), gen2, epoch1),
            "replacing texture must still invalidate memory_independent stamp"
        );

        crate::descriptor::forget(tex_key);
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn single_slot_mirror_skips_cleared_zero_and_foreign_miss_non_view_records() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mem = vec![0u8; 0x1_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 72,
            base: mem.as_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        h.memory.pool_created(&pool);
        h.memory.mapped(0x7600_0000, mem.len(), &pool, 0);
        h.refresh_spans();

        let mut slots = [0u32; 8 * 4];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        // Slot 0: fresh cleared_zero slot with foreign non-view bytes -> skips in O(1).
        let foreign_a: [u8; 12] = [0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8];
        // SAFETY: `slots` owns 4 * 32 bytes at `start`.
        unsafe { std::ptr::copy_nonoverlapping(foreign_a.as_ptr(), start as *mut u8, 12) };
        h.quick_mirrored.set(0);
        assert_eq!(h.mirror(start), Ok(false));
        assert_eq!(
            h.quick_mirrored.get(),
            0,
            "cleared_zero foreign non-view slot must skip before quick_mirrors/view_records"
        );
        assert!(heap.pending_mirror.borrow().is_empty());

        // Slot 1: cleared_zero=false, record in ForeignMissCache -> skips in O(1).
        let foreign_b: [u8; 12] = [0xCA, 0xFE, 0xBA, 0xBE, 9, 8, 7, 6, 5, 4, 3, 2];
        heap.clear_cleared_zero(1);
        h.note_foreign_miss(&foreign_b);
        // SAFETY: slot 1 is inside `slots`.
        unsafe { std::ptr::copy_nonoverlapping(foreign_b.as_ptr(), (start + 32) as *mut u8, 12) };
        assert_eq!(h.mirror(start + 32), Ok(false));
        assert_eq!(
            h.quick_mirrored.get(),
            0,
            "ForeignMissCache hit on non-view unstamped slot must skip in O(1)"
        );

        // Writing a real VIEW_TAG record into previously-skipped slot 0 mirrors immediately.
        record(start, View::Constant(0x7600_0000, 256));
        assert_eq!(h.mirror(start), Ok(true));
        assert!(heap.mirrored.borrow().contains_key(&0));
        assert!(!heap.is_cleared_zero(0));

        // Overwriting live-stamped slot 0 with foreign bytes must NOT skip: drops stamp and sets cleared_zero.
        // SAFETY: slot 0 is inside `slots`.
        unsafe { std::ptr::copy_nonoverlapping(foreign_a.as_ptr(), start as *mut u8, 12) };
        assert_eq!(h.mirror(start), Ok(false));
        assert!(!heap.mirrored.borrow().contains_key(&0));
        assert!(heap.is_cleared_zero(0));

        // Releasing a texture with `remirror = true` and absent/zeroed side tables sets `cleared_zero`.
        let tex = Rc::new(703usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start + 64, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start + 64), Ok(true));
        assert!(!heap.is_cleared_zero(2));
        h.release_resource_inner(tex_key, true);
        assert!(!heap.mirrored.borrow().contains_key(&2));
        assert!(
            heap.is_cleared_zero(2),
            "release_resource_inner(remirror=true) with no aux/side tables must set cleared_zero"
        );

        crate::descriptor::forget(tex_key);
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resource_independent_stamps_survive_unrelated_resources_epoch_bumps() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut mem = vec![0u32; 32768];
        let base = mem.as_mut_ptr() as usize;
        h.memory.mapped(
            0x7700_0000,
            65536,
            &PoolInfo { id: 1, base, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();
        let gen0 = h.memory.generation();

        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        let mut samp_slots = [0u32; 4 * 4];
        let samp_start = samp_slots.as_mut_ptr() as u64;
        let samp_heap = h.heap(HeapKind::Sampler, samp_start, 4).unwrap();
        samp_heap.records.set(super::super::list::Records::Owned);

        // Slot 0: Placed typed buffer (`res[0] == 1`, explicit R32_FLOAT SRV) -> cached in mirror_cache & resource_independent.
        let mut res_buf = [0u32; 14];
        res_buf[0] = 1;
        let placed_typed = |addr: u64| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[6], d[7]) = (41, 1, 16, 0);
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res_buf, d)
        };
        record(start, placed_typed(0x7700_0000));
        // Slot 1: View::Constant over pool memory -> resource_independent.
        record(start + 32, View::Constant(0x7700_1000, 256));
        // Sampler slot 0: View::Sampler -> memory_independent + resource_independent.
        record(samp_start, View::Sampler([0u32; 13]));

        let placed_rec = unsafe { record_loaded(start) };
        let const_rec = unsafe { record_loaded(start + 32) };
        let samp_rec = unsafe { record_loaded(samp_start) };

        let epoch0 = h.resources_epoch.get();
        assert_eq!(h.mirror(start), Ok(true));
        // Also populate `mirror_cache` via `mirror_record` (non-quick path) so we test both
        // `heap.mirrored` stamps (`Quick::Buffer`) and `mirror_cache` entries across epoch bumps.
        assert_eq!(h.mirror_record(&heap, 3, placed_rec, gen0, epoch0), Ok(true));
        assert_eq!(h.mirror(start + 32), Ok(true));
        assert_eq!(h.mirror(samp_start), Ok(true));
        assert!(heap.mirrored.borrow().get(&0).unwrap().resource_independent());
        assert!(heap.mirrored.borrow().get(&1).unwrap().resource_independent());
        assert!(samp_heap.mirrored.borrow().get(&0).unwrap().resource_independent());
        assert!(samp_heap.mirrored.borrow().get(&0).unwrap().memory_independent());

        // Bump resources_epoch via an unrelated texture registration & eviction.
        let tex = Rc::new(901usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        h.evict_texture(tex_key);
        let epoch_after = h.resources_epoch.get();

        // All three stamps AND their mirror_cache entries must stay current without remirroring.
        assert!(h.mirror_current(&heap, 0, placed_rec, gen0, epoch_after));
        assert!(h.mirror_current(&heap, 1, const_rec, gen0, epoch_after));
        assert!(h.mirror_current(&samp_heap, 0, samp_rec, gen0, epoch_after));
        {
            let cache = h.mirror_cache.borrow();
            let c_placed = cache.get(&placed_rec).expect("placed typed buffer cached");
            assert!(h.cached_entry_current(c_placed, gen0, epoch_after));
            let c_samp = cache.get(&samp_rec).expect("sampler cached");
            assert!(h.cached_entry_current(c_samp, gen0, epoch_after));
        }

        // Counter UAV (`View::Unordered(r, counter != 0, _)`) must NOT become resource_independent.
        let buf_obj = Box::new(0u32);
        let ctr_obj = Box::new(0u32);
        let (buf_key, ctr_key) = (&*buf_obj as *const u32 as usize, &*ctr_obj as *const u32 as usize);
        h.register_buffer(buf_key, 0x7700_2000, 256);
        h.register_buffer(ctr_key, 0x7700_3000, 16);
        let mut uav_d = [0u32; 10];
        (uav_d[0], uav_d[1], uav_d[4], uav_d[5]) = (0, 1, 16, 4);
        record(start + 64, View::Unordered(buf_key, ctr_key, Some(uav_d)));
        let uav_rec = unsafe { record_loaded(start + 64) };
        let epoch_uav = h.resources_epoch.get();
        assert_eq!(h.mirror(start + 64), Ok(true));
        assert!(!heap.mirrored.borrow().get(&2).unwrap().resource_independent());
        assert!(h.mirror_current(&heap, 2, uav_rec, gen0, epoch_uav));
        h.register_texture(tex_key, &tex);
        assert!(!h.mirror_current(&heap, 2, uav_rec, gen0, h.resources_epoch.get()));

        // Pool release / floor bump must still invalidate buffer stamps while keeping samplers valid.
        let epoch_final = h.resources_epoch.get();
        let gen1 = gen0 + 3;
        h.purge_memory_cache(gen1);
        assert!(!h.mirror_current(&heap, 0, placed_rec, gen1, epoch_final));
        assert!(!h.mirror_current(&heap, 1, const_rec, gen1, epoch_final));
        assert!(h.mirror_current(&samp_heap, 0, samp_rec, gen1, epoch_final));

        crate::descriptor::forget(buf_key);
        crate::descriptor::forget(ctr_key);
        crate::descriptor::forget(tex_key);
        let _ = (slots, samp_slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn materialize_typed_drained_replays_fresh_tickets_via_content_cache_and_invalidates_on_remap() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut mem_a = vec![0u32; 16384];
        let mut mem_b = vec![0u32; 16384];
        let mut mem_c = vec![0u32; 16384];
        h.memory.mapped(
            0x7800_0000,
            65536,
            &PoolInfo { id: 1, base: mem_a.as_mut_ptr() as usize, len: 65536, memory_entry: None },
            0,
        );
        h.memory.mapped(
            0x7801_0000,
            65536,
            &PoolInfo { id: 2, base: mem_b.as_mut_ptr() as usize, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();

        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let mut res_buf = [0u32; 14];
        res_buf[0] = 1;
        let placed_typed = |addr: u64| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[6], d[7]) = (0, 1, 16, 8);
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res_buf, d)
        };

        // Slot 0: first ticket for 0x7800_0000 -> cold miss calls write_typed_buffer (replays += 0).
        record(start, placed_typed(0x7800_0000));
        assert_eq!(h.mirror(start), Ok(true));
        let writes0 = h.backend.writes.get();
        let replays0 = h.backend.replays.get();
        h.materialize_typed_drained(&heap, &[0], h.memory.generation(), h.resources_epoch.get());
        assert_eq!(h.backend.writes.get(), writes0 + 1);
        assert_eq!(h.backend.replays.get(), replays0, "cold typed promote calls write_typed_buffer");

        // Slots 1 & 2: two brand-new VIEWS tickets for the exact same (addr, size, format, writable)
        // plus slot 3 for a cold second address -> slots 1 & 2 replay via HeapWriteBatch::write_descriptor
        // (replays += 2) and slot 3 misses cleanly (writes += 3, replays += 2).
        record(start + 32, placed_typed(0x7800_0000));
        record(start + 64, placed_typed(0x7800_0000));
        record(start + 96, placed_typed(0x7801_0000));
        let rec1 = unsafe { record_loaded(start + 32) };
        let rec2 = unsafe { record_loaded(start + 64) };
        assert_eq!(h.mirror(start + 32), Ok(true));
        assert_eq!(h.mirror(start + 64), Ok(true));
        assert_eq!(h.mirror(start + 96), Ok(true));
        let writes1 = h.backend.writes.get();
        let replays1 = h.backend.replays.get();
        h.materialize_typed_drained(
            &heap,
            &[1, 2, 3],
            h.memory.generation(),
            h.resources_epoch.get(),
        );
        assert_eq!(h.backend.writes.get(), writes1 + 3);
        assert_eq!(
            h.backend.replays.get(),
            replays1 + 2,
            "fresh tickets matching content cache must replay via HeapWriteBatch::write_descriptor"
        );
        {
            let cache = h.mirror_cache.borrow();
            assert!(cache.get(&rec1).and_then(|c| c.typed.get()).is_some(), "slot 1 c.typed populated");
            assert!(cache.get(&rec2).and_then(|c| c.typed.get()).is_some(), "slot 2 c.typed populated");
        }

        // Selective remap of 0x7800_0000 evicts its content-cache entry while keeping 0x7801_0000 cached.
        h.memory.unmapped(0x7800_0000, 65536);
        h.memory.mapped(
            0x7800_0000,
            65536,
            &PoolInfo { id: 3, base: mem_c.as_mut_ptr() as usize, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();
        record(start + 128, placed_typed(0x7800_0000));
        record(start + 160, placed_typed(0x7801_0000));
        assert_eq!(h.mirror(start + 128), Ok(true));
        assert_eq!(h.mirror(start + 160), Ok(true));
        let writes2 = h.backend.writes.get();
        let replays2 = h.backend.replays.get();
        h.materialize_typed_drained(
            &heap,
            &[4, 5],
            h.memory.generation(),
            h.resources_epoch.get(),
        );
        assert_eq!(h.backend.writes.get(), writes2 + 2);
        assert_eq!(
            h.backend.replays.get(),
            replays2 + 1,
            "remapped VA must miss content cache while untouched VA still replays"
        );

        let _ = (slots, mem_a, mem_b, mem_c);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn image_mirrored_version_ignores_buffer_mirrors_and_bumps_on_image_mutations() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut mem = vec![0u32; 16384];
        h.memory.mapped(
            0x7900_0000,
            65536,
            &PoolInfo { id: 1, base: mem.as_mut_ptr() as usize, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();

        let mut slots = [0u32; 8 * 4];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = Rc::new(902usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start, View::Shader(tex_key, None));
        let v0 = h.image_mirrored_version();
        assert_eq!(h.mirror(start), Ok(true));
        let v1 = h.image_mirrored_version();
        assert!(v1 > v0, "mirroring a texture must bump image_mirrored_version");

        // Buffer-only mirrors bump heap.mirrored.version() but must NOT bump image_mirrored_version.
        let heap_ver_before = heap.mirrored.borrow().version();
        record(start + 32, View::Constant(0x7900_0000, 256));
        record(start + 64, View::Constant(0x7900_0100, 256));
        assert_eq!(h.mirror(start + 32), Ok(true));
        assert_eq!(h.mirror(start + 64), Ok(true));
        assert!(heap.mirrored.borrow().version() > heap_ver_before);
        assert_eq!(
            h.image_mirrored_version(),
            v1,
            "buffer-only mirrors must never bump image_mirrored_version"
        );

        // mirror_index, evict_texture, and register_texture (gone) must all bump image_mirrored_version.
        assert!(h.mirror_index(&heap, 0));
        let v2 = h.image_mirrored_version();
        assert!(v2 > v1, "mirror_index must bump image_mirrored_version");

        h.evict_texture(tex_key);
        let v3 = h.image_mirrored_version();
        assert!(v3 > v2, "evict_texture must bump image_mirrored_version");

        h.register_texture(tex_key, &tex);
        let v4 = h.image_mirrored_version();
        assert!(v4 > v3, "register_texture clearing gone entries must bump image_mirrored_version");

        crate::descriptor::forget(tex_key);
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pending_mirror_retries_unrealized_texture_on_register_and_skips_dead_view() {
        use crate::descriptor::{View, record};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut slots = [0u32; 8 * 4];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = Rc::new(903usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        let dead_key = 0xDEAD_C0DEusize;
        // Slot 0: live VIEW_TAG naming a texture not registered yet.
        record(start, View::Shader(tex_key, None));
        // Slot 1: VIEW_TAG whose resource is forgotten -> DeadView (RecordError::Stale).
        record(start + 32, View::Shader(dead_key, None));
        crate::descriptor::forget(dead_key);

        let root = [Some(Root::Table(heap.clone(), 0))];
        h.refresh_spans();
        h.remirror_tables(&root, None);
        assert_eq!(
            h.entry_mirror_status(&heap, 0, Some(tex_key)).1,
            "mir=pending",
            "unrealized texture starts pending"
        );
        assert_eq!(
            heap.pending_mirror.borrow().get(&1).map(|&(_, m, e)| (m, e)),
            Some((PENDING_PERMANENT, PENDING_PERMANENT)),
            "dead VIEW_TAG must store permanent pending sentinel"
        );

        // Registering tex_key bumps resources_epoch; next remirror must realize slot 0
        // (previously broken by skip_pending_non_view ignoring epoch on VIEW_TAG) while
        // keeping dead slot 1 skipped without overwriting its permanent sentinel.
        h.register_texture(tex_key, &tex);
        h.remirror_tables(&root, None);
        assert_eq!(
            h.entry_mirror_status(&heap, 0, Some(tex_key)).1,
            "mir=ok",
            "remirror must retry unrealized VIEW_TAG texture once registered"
        );
        assert_eq!(heap.shows_at(0), Some(tex_key));
        assert_eq!(
            heap.pending_mirror.borrow().get(&1).map(|&(_, m, e)| (m, e)),
            Some((PENDING_PERMANENT, PENDING_PERMANENT))
        );

        crate::descriptor::forget(tex_key);
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn quick_run_and_cached_mirror_clean_stale_images_of_and_bump_image_mirrored_version() {
        use crate::descriptor::{View, record};
        use super::super::memory::{PoolInfo, PoolObserver};

        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut mem = vec![0u32; 16384];
        h.memory.mapped(
            0x7b00_0000,
            65536,
            &PoolInfo { id: 1, base: mem.as_mut_ptr() as usize, len: 65536, memory_entry: None },
            0,
        );
        h.refresh_spans();

        let mut slots = [0u32; 8 * 4];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = Rc::new(904usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);

        // Mirror texture into slot 0 (populates mirror_cache & images.of[0] == Some(tex_key)).
        record(start, View::Shader(tex_key, None));
        let tex_rec = unsafe { record_loaded(start) };
        assert_eq!(h.mirror(start), Ok(true));
        assert_eq!(heap.shows_at(0), Some(tex_key));

        // Replaying the cached texture into slot 1 via cached_mirror must bump image_mirrored_ver.
        let v_before_cached = h.image_mirrored_version();
        assert!(h
            .cached_mirror(&heap, 1, tex_rec, h.memory.generation(), h.resources_epoch.get(), false)
            .is_ok());
        assert!(
            h.image_mirrored_version() > v_before_cached,
            "cached_mirror of an image must bump image_mirrored_version"
        );
        assert_eq!(heap.shows_at(1), Some(tex_key));

        // Warm `last_pool` via a separate buffer slot so `run_quick_batch` takes `Quick::Buffer`.
        record(start + 64, View::Constant(0x7b00_0100, 256));
        assert_eq!(h.mirror(start + 64), Ok(true));

        // Drop mirrored[0] while leaving images.of[0] == Some(tex_key) (matches remirror_shown
        // / mirror_index window), then overwrite slot 0 with a Quick::Buffer via run_quick_batch.
        // Without the fix, old==None used STAMP_NO_IMAGE and leaked images.of[0] == Some(tex_key)
        // without bumping image_mirrored_version!
        heap.mirrored.borrow_mut().remove(&0);
        record(start, View::Constant(0x7b00_0000, 256));
        let buf_rec = unsafe { record_loaded(start) };
        let v_before_quick = h.image_mirrored_version();
        let entries = [(
            0usize,
            buf_rec,
            Quick::Buffer {
                addr: 0x7b00_0000,
                size: 256,
                key: None,
                constant: true,
                words: Some(([0; 8], 4)),
            },
        )];
        let done = h.run_quick_batch(
            &heap,
            &entries,
            &[],
            &quick_run::Views::new(),
            (h.memory.generation(), h.resources_epoch.get()),
            mirror_cache::PrepMode::Off,
        );
        assert_eq!(done, 1);
        assert_eq!(
            heap.shows_at(0),
            None,
            "Quick::Buffer over unstamped slot with stale images.of must clear images.of"
        );
        assert!(
            h.image_mirrored_version() > v_before_quick,
            "Quick::Buffer clearing stale images.of must bump image_mirrored_version"
        );

        crate::descriptor::forget(tex_key);
        let _ = (slots, mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resources_named_from_tables_tiled_parallel_matches_expected_and_dedups() {
        use crate::descriptor::{View, record};
        use baremetal_backend::guest_descriptor::{VIEW_TAG, buffer_dword3, checked_words};

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        // 2048 slots exercises the >= 1024 parallel 6-worker + 512-slot tiled path.
        let mut slots = vec![[0u32; 8]; 2048];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, slots.len()).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex_a = Rc::new(910usize);
        let tex_b = Rc::new(911usize);
        let key_a = Rc::as_ptr(&tex_a) as usize;
        let key_b = Rc::as_ptr(&tex_b) as usize;
        let buf_key = 0x5555_1234usize;
        h.register_texture(key_a, &tex_a);
        h.register_texture(key_b, &tex_b);
        h.register_buffer(buf_key, 0x7200_0000, 4096);

        // Texture A duplicated across multiple tiles; Texture B in second half; Buffer SRV must be excluded.
        for slot in [0usize, 511, 512, 1500] {
            record(start + slot as u64 * 32, View::Shader(key_a, None));
        }
        record(start + 1700 * 32, View::Unordered(key_b, 0, None));
        record(start + 300 * 32, View::Shader(buf_key, None));
        // Valid direct-guest buffer V# slot must be skipped cleanly.
        let v = [0x7200_0000u32, 0, 256, buffer_dword3(true)];
        let tail = checked_words([u32::MAX, 1], v);
        slots[700] = [VIEW_TAG, u32::MAX, 1, tail[0], tail[1], tail[2], tail[3], tail[4]];
        // Foreign non-view slot must be skipped cleanly.
        slots[900][0] = 0xDEAD_BEEF;

        let named = h.resources_named_from_tables(vec![(start, 0, slots.len(), true)]);
        assert!(named.contains(&key_a));
        assert!(named.contains(&key_b));
        assert!(!named.contains(&buf_key), "buffer SRV must not appear in named textures");
        assert_eq!(named.len(), 2);

        crate::descriptor::forget(key_a);
        crate::descriptor::forget(key_b);
        crate::descriptor::forget(buf_key);
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn classify_spans_guest_multi_span_hoisted_versions_and_cleared_zero() {
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.guest_mode = PrepMode::On;
        let mut mem = vec![0u8; 65536];
        h.memory.mapped(
            0x7c00_0000,
            mem.len(),
            &PoolInfo { id: 1, base: mem.as_mut_ptr() as usize, len: mem.len(), memory_entry: None },
            0,
        );
        h.refresh_spans();

        let mut slots = [[0u32; 8]; 32];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, slots.len()).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = Rc::new(920usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        let other = Rc::new(921usize);
        let other_key = Rc::as_ptr(&other) as usize;
        h.register_texture(tex_key, &tex);

        // Mirror texture into slot 2 (span 1: 0..8); put foreign bytes into cleared_zero slot 18 (span 2: 16..24);
        // put fresh constant buffer into slot 20 (span 2: 16..24).
        record(start + 2 * 32, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start + 2 * 32), Ok(true));
        slots[18][0] = 0xCAFE_BABE;
        record(start + 20 * 32, View::Constant(0x7c00_0000, 256));

        // Bump resources_epoch via an unrelated texture so slot 2 must revalidate via hoisted resource_versions.
        h.register_texture(other_key, &other);
        let deps = h.batch_dependencies();
        assert_ne!(heap.mirrored.borrow().get(&2).unwrap().epoch.get(), deps.resources);

        let mut quick = Vec::new();
        let mut cached = Vec::new();
        h.classify_spans_guest(
            &heap,
            &[0..8, 16..24],
            deps,
            &mut quick,
            &mut cached,
            None,
            mirror_cache::PrepMode::On,
        );

        // Slot 2 revalidated in place (epoch bumped, NOT emitted to quick);
        // Slot 18 skipped via hoisted cleared_zero; ONLY slot 20 emitted!
        assert_eq!(
            heap.mirrored.borrow().get(&2).unwrap().epoch.get(),
            deps.resources,
            "hoisted resource_versions must revalidate unchanged texture stamp in place"
        );
        assert_eq!(quick.len(), 1, "only changed slot 20 should be emitted");
        assert_eq!(quick[0].0, 20);

        crate::descriptor::forget(tex_key);
        crate::descriptor::forget(other_key);
        let _ = (slots, mem);
    }

    #[test]
    fn non_compute_barrier_orders_render_without_splitting_compute_dispatches() {
        // Compute0 -> NonComputeBarrier -> Compute1 (mid_compute) -> Render0 (non-compute):
        // Compute1 must NOT get a mid-compute barrier, while Render0 MUST get BarrierBefore::Title.
        let mut p = PendingBarrierState::new();
        p.note_non_compute();
        let (b_compute1, t_compute1) = p.take_for_cmd(true);
        assert_eq!(b_compute1, BarrierBefore::None, "mid-compute dispatch must not receive NonComputeBarrier");
        assert!(t_compute1.is_none());
        let (b_render0, t_render0) = p.take_for_cmd(false);
        assert_eq!(b_render0, BarrierBefore::Title, "downstream render pass must receive barrier_before=true");
        assert!(t_render0.is_none());
        // Already consumed: next render pass has no leftover barrier.
        let (b_render1, _) = p.take_for_cmd(false);
        assert_eq!(b_render1, BarrierBefore::None);

        // Render0 -> NonComputeBarrier -> Compute0 (cross-pass, mid_compute=false) -> Compute1 (mid_compute=true):
        // Compute0 gets Title (cuts cross-pass fence wave, zero intra-compute barrier at idx 0),
        // Compute1 gets None.
        p.note_non_compute();
        let (b_c0, _) = p.take_for_cmd(false);
        assert_eq!(b_c0, BarrierBefore::Title);
        let (b_c1, _) = p.take_for_cmd(true);
        assert_eq!(b_c1, BarrierBefore::None);

        // Mixed: BufferBarrierTargeted([A]) + NonComputeBarrier before Compute1 -> Render0:
        // Compute1 receives TitleBuffers + exact [A]; Render0 still receives Title.
        p.note_targeted_buffers(&[(0x1000, 0x2000)]);
        p.note_non_compute();
        let (b_mid, t_mid) = p.take_for_cmd(true);
        assert_eq!(b_mid, BarrierBefore::TitleBuffers);
        let (buf, cnt) = t_mid.expect("exact targets preserved for mid-compute dispatch");
        assert_eq!(&buf[..cnt], &[(0x1000, 0x2000)]);
        let (b_draw, _) = p.take_for_cmd(false);
        assert_eq!(b_draw, BarrierBefore::Title, "NonComputeBarrier must survive targeted compute consume");

        // Two targeted buffer barriers coalesce by union; wildcard or Title degrades to None targets.
        p.note_targeted_buffers(&[(0x1000, 0x2000)]);
        p.note_targeted_buffers(&[(0x3000, 0x4000)]);
        let (b_union, t_union) = p.take_for_cmd(true);
        assert_eq!(b_union, BarrierBefore::TitleBuffers);
        let (buf, cnt) = t_union.expect("coalesced targets");
        assert_eq!(&buf[..cnt], &[(0x1000, 0x2000), (0x3000, 0x4000)]);

        p.note_targeted_buffers(&[(0x1000, 0x2000)]);
        p.note_kind(BarrierBefore::TitleBuffers); // wildcard degrades
        let (b_wild, t_wild) = p.take_for_cmd(true);
        assert_eq!(b_wild, BarrierBefore::TitleBuffers);
        assert!(t_wild.is_none(), "wildcard TitleBuffers must clear exact targets");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resolve_barrier_target_gpu_interval_maps_guest_va_to_metal_gpu_va_and_fails_closed() {
        use baremetal_backend::backend::ComputeBackend as _;
        use crate::native::memory::{PoolInfo, PoolObserver};
        let host = NativeHost::new(super::mirror_tests::Recording::default());
        let mut backing = vec![0u8; 4096];
        let guest_base = 0x7c00_0000u64;
        host.memory.mapped(
            guest_base as usize,
            backing.len(),
            &PoolInfo {
                id: 999_001,
                base: backing.as_mut_ptr() as usize,
                len: backing.len(),
                memory_entry: None,
            },
            0,
        );
        let off = 256u64;
        let len = 512u64;
        let guest_start = guest_base + off;
        let guest_end = guest_start + len;

        let (gpu_start, gpu_end) = host
            .resolve_barrier_target_gpu_interval(guest_start, guest_end)
            .expect("mapped pool interval must resolve to backend GPU VA");
        let (buf, ptr) = host.resolve(guest_start, len).expect("resolve mapped pool");
        let expected_gpu = host.backend.gpu_address(&buf, ptr);
        assert_ne!(expected_gpu, 0);
        assert_eq!(
            gpu_start, expected_gpu,
            "barrier target must use backend GPU VA, not guest VA"
        );
        assert_eq!(gpu_end, expected_gpu + len);
        assert_ne!(
            gpu_start, guest_start,
            "backend GPU VA must differ from guest VA (regression guard)"
        );

        // Unmapped, reversed, and empty intervals must fail closed to None (wildcard TitleBuffers).
        assert!(host.resolve_barrier_target_gpu_interval(guest_start, guest_start).is_none());
        assert!(host.resolve_barrier_target_gpu_interval(guest_end, guest_start).is_none());
        assert!(host.resolve_barrier_target_gpu_interval(0x1000, 0x2000).is_none());
        host.memory.unmapped(guest_base as usize, backing.len());
    }

    /// Proves `side_table_nonzero` skips redundant uncached GPU-shared volatile zero writes when
    /// `side_table_nonzero == 0`, zeros them when `== 1`, AND `release_resource_inner` clears
    /// `slot_has_views`, zeroes side tables, and sets `cleared_zero` so evicted texture & buffer
    /// slots produce zero post-eviction foreign misses.
    #[cfg(target_os = "macos")]
    #[test]
    fn side_table_nonzero_skips_redundant_zeros_and_eviction_sets_cleared_zero() {
        use crate::descriptor::{View, record};

        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.record_loads = true;
        h.dense_entries = true;
        h.cache_mirrors = true;
        h.remirror_fast = quick_run::Switch::new(mirror_cache::PrepMode::On);
        h.quick_run = quick_run::Switch::new(mirror_cache::PrepMode::On);

        let mut slots = [[0u32; 8]; 16];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, slots.len()).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        let addr_pages = h.view_addresses(&heap).expect("addr table");
        let stride_pages = h.view_strides(&heap).expect("stride table");

        let read_addr = |slot: usize| -> [u32; 8] {
            // SAFETY: `addr_pages` covers 0..16.
            unsafe { addr_pages.ptr().cast::<u32>().add(8 * slot).cast::<[u32; 8]>().read() }
        };
        let read_stride = |slot: usize| -> (u32, u32) {
            // SAFETY: `stride_pages` covers `HEAP_VIEWS`.
            unsafe {
                let base = stride_pages.ptr().cast::<u32>();
                (
                    base.add(slot).read(),
                    base.add(baremetal_shader::emit::HEAP_VIEWS as usize + slot).read(),
                )
            }
        };

        // 1. Stamped slot with `side_table_nonzero == 0` -> Foreign in `mirror_nothing_drain_run`
        //    must skip volatile zero writes (proven via canary written without setting bit).
        let canary = [0x1357_9BDFu32; 8];
        addr_pages.write_at(0, &canary);
        NativeHost::<super::mirror_tests::Recording>::write_stride_words(&stride_pages, 0, 0x44, 0x55);
        heap.mirrored.borrow_mut().insert(
            0,
            MirrorStamp::new([9; 12], h.memory.generation(), h.resources_epoch.get(), false, false, false, None),
        );
        heap.clear_cleared_zero(0);
        assert!(!heap.is_side_table_nonzero(0));
        let foreign_rec: [u8; 12] = [0xFA, 0xCE, 0x11, 0x22, 1, 2, 3, 4, 5, 6, 7, 8];
        h.mirror_nothing_drain_run(
            &heap,
            &[(0, foreign_rec, Quick::Nothing { kind: Nothing::Foreign, words: Some(([0; 8], 0)) })],
        );
        assert_eq!(read_addr(0), canary, "side_table_nonzero == 0 must skip addresses zero store");
        assert_eq!(read_stride(0), (0x44, 0x55), "side_table_nonzero == 0 must skip strides zero store");
        assert!(heap.is_cleared_zero(0));
        assert!(!heap.mirrored.borrow().contains_key(&0));

        // 2. Evicting a texture (`release_resource_inner(remirror = true)`) that had non-zero side
        //    tables AND `slot_has_views == true` must clear `slot_has_views`, zero side tables,
        //    clear `side_table_nonzero`, and set `cleared_zero` so subsequent foreign bytes skip.
        let tex = Rc::new(777usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start + 2 * 32, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start + 2 * 32), Ok(true));
        // Simulate non-zero side tables + auxiliary view (e.g. depth twin) on slot 2.
        addr_pages.write_at(8 * 2, &[0xDEAD_0002; 8]);
        NativeHost::<super::mirror_tests::Recording>::write_stride_words(&stride_pages, 2, 32, 9);
        heap.set_side_table_nonzero(2);
        heap.twin_srvs.borrow_mut().insert(2, tex_key);
        heap.mark_slot_has_view(2);
        assert!(heap.slot_has_views(2));
        assert!(heap.is_side_table_nonzero(2));
        assert!(!heap.is_cleared_zero(2));

        h.release_resource_inner(tex_key, true);
        assert!(!heap.mirrored.borrow().contains_key(&2));
        assert!(!heap.slot_has_views(2), "eviction must clear slot_has_views");
        assert!(!heap.is_side_table_nonzero(2), "eviction must clear side_table_nonzero");
        assert_eq!(read_addr(2), [0; 8], "eviction must zero addresses");
        assert_eq!(read_stride(2), (0, 0), "eviction must zero strides");
        assert!(heap.is_cleared_zero(2), "eviction must set cleared_zero");

        // Overwrite evicted slot 2 with foreign bytes: `remirror_tables` must skip it with 0 misses!
        slots[2][0] = 0xBEEF_CAFE;
        let binding = Binding { table_entries: vec![(0, 4)], ..Binding::default() };
        let roots = [Some(Root::Table(heap.clone(), 0))];
        h.quick_mirrored.set(0);
        h.remirror_tables(&roots, Some(&binding));
        assert_eq!(
            h.quick_mirrored.get(),
            0,
            "evicted slot overwritten with foreign bytes must cause zero foreign misses"
        );

        // 3. Releasing an own buffer (`release_resource_inner` buffer branch) clears `slot_has_views`,
        //    zeros side tables, clears `side_table_nonzero`, and sets `cleared_zero`.
        let mut own_backing = vec![0u8; 4096];
        let own_addr = own_backing.as_mut_ptr() as u64;
        let own_key = 0x5555_1234usize;
        h.register_own_buffer(own_key, own_addr, own_backing.len() as u64);
        record(start + 3 * 32, View::Shader(own_key, None));
        assert_eq!(h.mirror(start + 3 * 32), Ok(true));
        assert!(heap.slot_has_views(3), "own buffer must set slot_has_views");
        assert!(heap.is_side_table_nonzero(3), "buffer view must set side_table_nonzero");
        assert!(!heap.is_cleared_zero(3));

        h.release_resource_inner(own_key, true);
        assert!(!heap.mirrored.borrow().contains_key(&3));
        assert!(!heap.slot_has_views(3), "buffer release must clear slot_has_views");
        assert!(!heap.is_side_table_nonzero(3), "buffer release must clear side_table_nonzero");
        assert_eq!(read_addr(3), [0; 8], "buffer release must zero addresses");
        assert_eq!(read_stride(3), (0, 0), "buffer release must zero strides");
        assert!(heap.is_cleared_zero(3), "buffer release must set cleared_zero");

        crate::descriptor::forget(tex_key);
        crate::descriptor::forget(own_key);
        let _ = (slots, own_backing);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sample_entry_ready_forces_pending_mirror_via_remirror() {
        use crate::native::textures::{SampleContentStage, sample_ready};

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let slots = [[0u32; 8]; 4];
        let start = slots.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        let live = h.memory.generation();
        heap.pending_mirror
            .borrow_mut()
            .insert(0, ([0u8; 12], live, 0));
        assert_eq!(
            heap.sample_entry_ready(0, live),
            Err(SampleContentStage::Alias)
        );
        let before = sample_ready::forced_mirror();
        let _scope = h.clean_tables.begin(true);
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        assert!(
            sample_ready::forced_mirror() > before,
            "remirror must consult sample_entry_ready and force a pending mirror"
        );
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sample_entry_ready_attaches_upload_when_shown_unmirrored() {
        use crate::native::textures::sample_ready;

        sample_ready::reset_counts();
        let _on = sample_ready::force(true);
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let slots = [[0u32; 8]; 4];
        let start = slots.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.shows(0, Some(0xABCD));
        assert!(heap.mirrored.borrow().get(&0).is_none());
        let before = sample_ready::upload_attached();
        let _scope = h.clean_tables.begin(true);
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        assert!(
            sample_ready::upload_attached() > before,
            "remirror must attach upload for shown-unmirrored sample"
        );
        assert!(
            h.take_sample_uploads().contains(&0xABCD),
            "shown key must be queued for the pre-commit upload round"
        );
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sample_entry_ready_switch_off_is_noop() {
        use crate::native::textures::sample_ready;

        sample_ready::reset_counts();
        let _off = sample_ready::force(false);
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let slots = [[0u32; 8]; 4];
        let start = slots.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        let live = h.memory.generation();
        heap.pending_mirror
            .borrow_mut()
            .insert(0, ([0u8; 12], live, 0));
        heap.shows(1, Some(99));
        let _scope = h.clean_tables.begin(true);
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        assert_eq!(sample_ready::forced_mirror(), 0);
        assert_eq!(sample_ready::upload_attached(), 0);
        assert!(h.take_sample_uploads().is_empty());
        assert!(
            heap.pending_mirror.borrow().contains_key(&0),
            "switch off must not force pending mirrors"
        );
        let _ = slots;
    }

    /// Draw-ramp Class B: remirror pays per dirty table binding; budget caps dirty entries/frame
    /// and marks only the prefix so the next frame resumes the remainder (never drops work).
    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_budget_caps_dirty_scan_and_resumes_next_frame() {
        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.table_ranges = true;
        h.clean_tables.remirror_budget.set_limit(Some(4));
        let slots = [[0u32; 8]; 16];
        let start = slots.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
        let table = (heap.start, Rc::as_ptr(&heap).cast(), 0usize, 16usize);
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let _scope = h.clean_tables.begin(true);

        h.remirror_tables(&roots, None);
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_replaced.get(),
        };
        assert_eq!(h.clean_tables.remirror_budget.remirrored(), 4);
        assert!(
            h.clean_tables.is_clean((heap.start, table.1, 0, 4), deps),
            "budget must mark the scanned prefix clean"
        );
        assert!(
            !h.clean_tables.is_clean(table, deps),
            "remainder must stay dirty for resume"
        );
        assert!(h.clean_tables.remirror_budget.budgeted_frames() >= 1);

        h.clean_tables.remirror_budget.invalidate_frame_for_test();
        h.remirror_tables(&roots, None);
        assert_eq!(
            h.clean_tables.remirror_budget.remirrored(),
            8,
            "next frame must remirror the next dirty prefix"
        );
        assert!(h.clean_tables.is_clean((heap.start, table.1, 0, 8), deps));
        assert!(!h.clean_tables.is_clean(table, deps));

        // Drain the rest across frames; work is deferred, never dropped.
        for expect in [12u64, 16] {
            h.clean_tables.remirror_budget.invalidate_frame_for_test();
            h.remirror_tables(&roots, None);
            assert_eq!(h.clean_tables.remirror_budget.remirrored(), expect);
        }
        assert!(
            h.clean_tables.is_clean(table, deps),
            "full table clean after budgeted drain"
        );
        h.remirror_tables(&roots, None);
        assert!(
            h.clean_tables.remirror_budget.skipped_clean() >= 16,
            "clean hit must count skipped-clean entries"
        );
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_budget_off_is_exact_noop_on_remirror_path() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        h.clean_tables.remirror_budget.set_limit(None);
        let slots = [[0u32; 8]; 8];
        let start = slots.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        let table = (heap.start, Rc::as_ptr(&heap).cast(), 0usize, 8usize);
        let _scope = h.clean_tables.begin(true);
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_replaced.get(),
        };
        assert_eq!(h.clean_tables.remirror_budget.remirrored(), 0);
        assert_eq!(h.clean_tables.remirror_budget.budgeted_frames(), 0);
        assert_eq!(h.clean_tables.remirror_budget.skipped_clean(), 0);
        assert!(
            h.clean_tables.is_clean(table, deps),
            "disabled budget must remirror the whole dirty table in one call"
        );
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
        assert_eq!(
            h.clean_tables.remirror_budget.skipped_clean(),
            0,
            "disabled budget must not touch counters on clean hits either"
        );
        assert!(h.clean_tables.is_clean(table, deps));
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn covered_history_skips_cover_while_heap_shows_srv() {
        use crate::descriptor::{View, record};

        history_cover::reset_counts();
        let _on = history_cover::force(true);
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut slots = [0u32; 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        let tex = Rc::new(0xC0usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start), Ok(true));
        assert!(h.texture_in_use(tex_key));
        assert!(h.knows(tex_key));

        h.cover_texture(tex_key);
        assert!(
            h.knows(tex_key),
            "live history SRV must not be cleared under HISTORY_COVER"
        );
        assert!(!h.is_covered(tex_key));
        assert!(history_cover::prevented() >= 1);
        assert_eq!(heap.shows_at(0), Some(tex_key));
        crate::descriptor::forget(tex_key);
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn covered_history_off_clears_shown_copy_as_today() {
        use crate::descriptor::{View, record};

        history_cover::reset_counts();
        let _off = history_cover::force(false);
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let mut slots = [0u32; 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        let tex = Rc::new(0xC1usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start), Ok(true));

        h.cover_texture(tex_key);
        assert!(!h.knows(tex_key), "HISTORY_COVER=0 must clear as today's path");
        assert!(h.is_covered(tex_key));
        assert_eq!(history_cover::prevented(), 0);
        assert!(!heap.shows_texture(tex_key));
        crate::descriptor::forget(tex_key);
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn covered_history_protects_unordered_uav_without_heap_show() {
        history_cover::reset_counts();
        let _on = history_cover::force(true);
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let tex = Rc::new(0xC2usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        h.unordered.borrow_mut().insert(tex_key);
        assert!(h.texture_in_use(tex_key));
        h.cover_texture(tex_key);
        assert!(h.knows(tex_key), "ever-UAV history must not be covered");
        assert!(history_cover::prevented() >= 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_budget_history_bypasses_gpu_written_slot() {
        use crate::descriptor::{View, record};

        table_clean::remirror_history::reset_counts();
        let _hist = table_clean::remirror_history::force(true);
        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.table_ranges = true;
        h.clean_tables.remirror_budget.set_limit(Some(1));
        let mut slots = [0u32; 8 * 8];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        heap.records.set(super::super::list::Records::Owned);

        let tex = Rc::new(0xD0usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        // Slot 7 is history; slots 0..6 are ordinary dirt. Budget of 1 would otherwise stop early.
        record(start + 7 * 32, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start + 7 * 32), Ok(true));
        h.note_written_key_for_test(tex_key);
        assert!(h.slot_is_history(&heap, 7));

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let _scope = h.clean_tables.begin(true);
        // Invalidate so the whole table is dirty.
        h.clean_tables.invalidate(heap.start, 0, 8);
        h.remirror_tables(&roots, None);
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_replaced.get(),
        };
        assert!(
            h.clean_tables.remirror_budget.history_bypassed() >= 1,
            "gpu_written slot must bypass the remirror budget"
        );
        assert!(
            table_clean::remirror_history::bypassed() >= 1,
            "global bypass counter must rise"
        );
        assert!(
            h.clean_tables.is_clean((heap.start, Rc::as_ptr(&heap).cast(), 7, 8), deps),
            "history slot must remirror even when the frame budget is exhausted on earlier dirt"
        );
        // Sticky survives take_gpu_written.
        let drained = h.take_gpu_written();
        assert!(drained.contains(&tex_key));
        assert!(h.gpu_written_sticky.borrow().contains(&tex_key));
        assert!(h.slot_is_history(&heap, 7));
        crate::descriptor::forget(tex_key);
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remirror_budget_history_off_defers_like_today() {
        use crate::descriptor::{View, record};

        table_clean::remirror_history::reset_counts();
        let _hist = table_clean::remirror_history::force(false);
        let mut h = NativeHost::new(super::mirror_tests::Recording::default());
        h.table_ranges = true;
        h.clean_tables.remirror_budget.set_limit(Some(1));
        let mut slots = [0u32; 8 * 4];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        let tex = Rc::new(0xD1usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        h.register_texture(tex_key, &tex);
        record(start + 3 * 32, View::Shader(tex_key, None));
        assert_eq!(h.mirror(start + 3 * 32), Ok(true));
        h.note_written_key_for_test(tex_key);

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let _scope = h.clean_tables.begin(true);
        h.clean_tables.invalidate(heap.start, 0, 4);
        h.remirror_tables(&roots, None);
        assert_eq!(
            h.clean_tables.remirror_budget.history_bypassed(),
            0,
            "REMIRROR_HISTORY=0 must not bypass"
        );
        assert_eq!(table_clean::remirror_history::bypassed(), 0);
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(),
            resources: h.resources_epoch.get(),
            spans: h.spans_replaced.get(),
        };
        assert!(
            !h.clean_tables.is_clean((heap.start, Rc::as_ptr(&heap).cast(), 3, 4), deps),
            "without bypass, budget of 1 leaves later history dirt for the next frame"
        );
        crate::descriptor::forget(tex_key);
        let _ = slots;
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "mirror_tests.rs"]
pub(super) mod mirror_tests;
