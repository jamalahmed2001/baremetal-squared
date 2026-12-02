//! The native host: what `host.rs` is for D3D12, over any [`GraphicsBackend`].
//!
//! One thread drives it (backends hold Objective-C objects). Queues, fences, pipelines, descriptor
//! heaps and textures are made here; title lists are [`NativeList`]s; [`NativeHost::execute`] turns
//! lists into passes and submits them without waiting. Title memory is wrapped lazily, one buffer
//! per pool (see [`super::memory`]); nothing is copied to or from it.

use super::addr::{self, Mapping, Pages, Pairs};
use super::descriptors::{Decoded, Res, decode, typed_buffer};
use super::list::{
    Binding, Cmd, ComputePso, NativeHeap, NativeList, Root, StageHeapAccess, StageHeapElem, Targets,
};
use super::memory::PoolTable;
use std::cell::{Cell, RefCell};
use super::fast_hash::HashMap as FastMap;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use victory_backend::backend::{
    Dispatch, HeapAccess, HeapRange, Heaps, RootArgs, STAGE_FIRST, STAGE_FRAGMENT,
};
use victory_backend::resources::*;
use super::twin::{self, Twin};
#[cfg(target_os = "macos")]
use victory_metal::frame_time::{self, Metric, Timer};

#[cfg(test)]
thread_local! {
    /// Signature walks to compare or build direct title wraps, for tests.
    pub(crate) static SIGNATURES: Cell<u64> = const { Cell::new(0) };
}

/// Buffers over ranges of the title's own addresses, by `(start, end)`: the signature of the
/// mappings they were made over, the pool-table generation last verified against, when they were
/// last used, and the buffer.
type TitleAliases<Buf> = RefCell<HashMap<(u64, u64), (u64, u64, u64, Rc<Buf>)>>;

/// `VICTORY_DEFER_OWN_BUFFER=1|check`: tracked no-copy wraps, heap clearing, deferred Memory drop
/// (baremetal 9902eb869). Off matches `perf/next`. `=1` and `=check` both run the deferred path;
/// `=check` fails closed (never early-frees on uncertainty).
pub(crate) fn defer_own_buffer() -> bool {
    if let Some(v) = DEFER_OWN_BUFFER_TEST.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_DEFER_OWN_BUFFER").as_deref(), Ok("1") | Ok("check")))
}

std::thread_local! {
    static DEFER_OWN_BUFFER_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Test override for [`defer_own_buffer`]. Restored when the guard drops.
#[cfg(test)]
pub(crate) fn force_defer_own_buffer(on: bool) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DEFER_OWN_BUFFER_TEST.with(|c| c.set(None));
        }
    }
    DEFER_OWN_BUFFER_TEST.with(|c| c.set(Some(on)));
    Guard
}

/// Count of live or pending tracked no-copy `own_buffer` wraps across hosts: lets `Memory::drop`
/// skip locking `TITLE` when no host-memory buffer has been wrapped for the GPU.
static OWN_WRAPS_LIVE: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "macos")]
pub(crate) fn has_live_own_wraps() -> bool {
    OWN_WRAPS_LIVE.load(Ordering::Acquire) != 0
}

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

/// A dropping host-memory allocation held until every overlapping no-copy wrap has finished
/// and, when it is a pool-backed block retired under `VICTORY_HOLD_UNTIL_FENCE` (#863), until
/// the work submitted before its release has finished too.
#[cfg(target_os = "macos")]
struct HeldMemory {
    memory: crate::resource::RawMemory,
    /// The work mark of the block's retirement under the pool hold: while it is not done, a
    /// submission still on the GPU can write the block's pool pages. `None`: no fence to wait for.
    pool_mark: Option<u64>,
    waits: Vec<(Arc<AtomicBool>, Option<u64>)>,
}

#[cfg(target_os = "macos")]
impl HeldMemory {
    fn is_ready(&self, work_done: impl Fn(u64) -> bool) -> bool {
        pool_may_go(self.pool_mark, |mark| work_done(mark))
            && self.waits.iter().all(|(rel, mark)| {
                rel.load(Ordering::Acquire) && pool_may_go(*mark, |mark| work_done(mark))
            })
    }
}

#[cfg(target_os = "macos")]
#[derive(Default)]
struct HeldMemories(Vec<HeldMemory>);

#[cfg(target_os = "macos")]
impl Drop for HeldMemories {
    fn drop(&mut self) {
        for entry in self.0.drain(..) {
            // This is the last host field. Without the backend a still-queued pool hold
            // cannot be proven complete, so returning that memory would permit early reuse.
            if entry.pool_mark.is_none()
                && entry.waits.iter().all(|(rel, _)| rel.load(Ordering::Acquire))
            {
                drop(entry.memory);
            } else {
                tracing::warn!(
                    at = format_args!("{:#x}", entry.memory.address()),
                    len = entry.memory.len(),
                    "native host dropped with an unresolved memory hold; keeping pages mapped"
                );
                std::mem::forget(entry.memory);
            }
        }
    }
}

/// Buffers in the host's own memory by `(start, key)`: their end and their wrap once made.
type OwnBuffers<Buf> = RefCell<std::collections::BTreeMap<(u64, usize), OwnBuffer<Buf>>>;

type DepthTextures<T> = RefCell<HashMap<usize, (Rc<T>, TextureDesc)>>;
/// A pool mapping resolved, its buffer, and the mapping's signature if asked for.
type PoolWay<Buf> = (Mapping, Rc<Buf>, Option<u64>);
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

/// How many prior executes' full fingerprints are checked for cross-frame identity.
const FINGER_RECENT_N: usize = 64;

/// Immutable descriptor-twin tables for one split generation (TRANSLATE reads; COMMIT swaps).
#[cfg(target_os = "macos")]
#[derive(Clone, Debug)]
pub(crate) struct RemirrorSnap {
    pub generation: u64,
    pub heaps: Vec<HeapTwinSnap>,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Debug)]
pub(crate) struct HeapTwinSnap {
    pub start: u64,
    pub count: usize,
    pub title_views: Vec<(usize, super::list::TitleView)>,
    pub pending: Vec<(usize, ([u8; 12], u64, u64))>,
    pub mirrored: Vec<usize>,
}

/// Non-copy Metal class sizes for `VICTORY_MEMORY_SUMMARY` (bytes).
pub(crate) struct MemoryClassBytes {
    pub twin: u64,
    pub depth: u64,
    pub heap: u64,
    pub heap_gap: u64,
    pub own: u64,
}

/// Ablation of [`NativeHost::encode_stream_fingerprint`] to name which field blocks reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FingerKind {
    /// Every field `prep` reads (the live encode-replay key).
    Full,
    /// Like Full but `Root::Constants` contribute only their length (not word values).
    NoConstants,
    /// Like Full but root views hash as tag only (addresses ignored).
    NoRootViews,
    /// Like Full but copy/fill/indirect/vertex/index addresses ignored.
    NoAddresses,
    /// Cmd tag + PSO/binding ptrs + lengths only (no roots, addresses, draw state, targets).
    Shape,
}

/// What a table scan found a record to be before mirroring it, decoded under one lock of the
/// view table for the whole table ([`NativeHost::classify`]).
#[derive(Clone, Copy, Debug)]
enum Quick {
    /// A kind only the general path writes (images, samplers, null and typed buffer views).
    General,
    /// No view, or one that decodes to nothing now: the entry keeps what it shows.
    Nothing { kind: Nothing, words: Option<([u32; 4], u32)> },
    /// A plain buffer view (constant buffer or raw / structured view that needs no typed view):
    /// its title range, the resource its stamp follows, and its address and stride words.
    Buffer { addr: u64, size: u32, key: Option<usize>, constant: bool, words: Option<([u32; 4], u32)> },
}

/// Why a record decodes to nothing (the kinds of `miss_unknown` before the third pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Nothing {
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
type ResolvedView<B> = (Rc<B>, *const u8, Option<SpanRef>, Option<usize>);
#[cfg(target_os = "macos")]
type TwinPlane<T> = (usize, usize, Rc<T>, [usize; 3]);
#[cfg(target_os = "macos")]
type TwinDepth<T> = (usize, Rc<T>, Rc<T>, [usize; 3]);

#[path = "descriptor_batch.rs"]
mod descriptor_batch;
#[path = "mirror_cache.rs"]
mod mirror_cache;
#[path = "quick_run.rs"]
mod quick_run;
#[path = "table_clean.rs"]
mod table_clean;
mod page_map;
#[cfg(target_os = "macos")]
mod texture_census;
#[path = "note_written.rs"]
mod note_written;
pub use mirror_cache::DescriptorBackend;

/// `VICTORY_PAGE_MAP_INCREMENTAL=1`: refresh only changed GPU page-map ranges.
fn page_map_incremental() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_PAGE_MAP_INCREMENTAL").as_deref(), Ok("1")))
}

/// `VICTORY_TEXTURE_CENSUS_CACHE=1`: cache placed-view keys across budget census scans.
#[cfg(target_os = "macos")]
fn texture_census_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_TEXTURE_CENSUS_CACHE").as_deref(), Ok("1")))
}

pub struct NativeHost<B: DescriptorBackend> {
    pub backend: B,
    cache_mirrors: bool,
    fast_buffers: bool,
    /// `VICTORY_POOL_RELEASE_HOLD`: flush heaps, clear freed pairs, hold invalidated aliases until
    /// GPU work completes before unmapping (baremetal `8a5745869`). Tests may set this.
    pub(crate) pool_release_hold: bool,
    /// Heap buffer views one pool run holds are followed when the title's pages under them
    /// change ([`Self::follow_title_pages`]), unless `VICTORY_FOLLOW_POOL_VIEWS=0`.
    follow_pool_views: bool,
    /// Walk only views overlapping pool-table dirty ranges (`VICTORY_FOLLOW_CHANGED=0`: every view).
    pub follow_changed: bool,
    /// Views whose ranges overlapped dirty (or every view when the dirty log flooded).
    follow_checked: Cell<u64>,
    /// Followed views skipped because their range did not overlap a dirty mapping.
    follow_skipped: Cell<u64>,
    /// Number of followed [`NativeHeap::title_views`] entries. The dirty-overlap test scans the
    /// views themselves, so nothing here is indexed per page on the mirror's hot path.
    title_view_n: Cell<u64>,
    /// Cross-execute prep replay when the command stream fingerprint matches (`VICTORY_ENCODE_REPLAY=0` off).
    encode_replay: bool,
    /// Executes that reused a cached prep set under encode-replay.
    encode_replayed: Cell<u64>,
    /// Per-queue finger → (primary preps, heap ranges). Sharded so split TRANSLATE/COMMIT
    /// queues do not thrash one shared slot list (`VICTORY_ENCODE_REPLAY_SLOTS`, default 32).
    encode_replay_slots: RefCell<HashMap<usize, Vec<(u64, Vec<Prep<B>>, Vec<HeapRange>)>>>,
    encode_replay_slot_limit: usize,
    /// Immutable twin-table snapshot for split TRANSLATE (generation swapped at COMMIT).
    #[cfg(target_os = "macos")]
    remirror_snap: RefCell<Option<Arc<RemirrorSnap>>>,
    #[cfg(target_os = "macos")]
    remirror_gen: Cell<u64>,
    /// Recent full stream fingerprints (cross-frame identity; last [`FINGER_RECENT_N`]).
    finger_recent: RefCell<VecDeque<u64>>,
    /// `(interval_id, set)` of full / no-constants / shape fingers seen this frame interval.
    finger_frame: RefCell<(u64, HashSet<u64>)>,
    finger_const_frame: RefCell<(u64, HashSet<u64>)>,
    finger_view_frame: RefCell<(u64, HashSet<u64>)>,
    finger_addr_frame: RefCell<(u64, HashSet<u64>)>,
    finger_shape_frame: RefCell<(u64, HashSet<u64>)>,
    /// Lifetime counts for unit tests ([`Self::finger_dups`]).
    finger_dup_total: Cell<u64>,
    finger_const_dup_total: Cell<u64>,
    finger_view_dup_total: Cell<u64>,
    finger_addr_dup_total: Cell<u64>,
    finger_shape_dup_total: Cell<u64>,
    finger_recent_dup_total: Cell<u64>,
    dense_entries: bool,
    /// Read descriptor records with plain loads where the heap's memory is known readable
    /// (`VICTORY_RECORD_LOADS=0`, or `VICTORY_DENSE_ENTRIES=0`: always through the kernel).
    record_loads: bool,
    /// Counts submission preparations: what a title-placed heap's readability is asked once for.
    prep_scope: Cell<u64>,
    /// Scratch of [`Self::remirror_tables`]: each record of the table being scanned and its kind.
    quick: RefCell<Vec<(usize, [u8; 12], Quick)>>,
    /// Entries [`Self::mirror_quick`] wrote or settled, for tests.
    #[cfg(test)]
    quick_mirrored: Cell<u64>,
    /// `VICTORY_QUICK_RUN=1|check`: mirror classified Buffer/Nothing entries in runs (#537).
    quick_run: quick_run::Switch,
    descriptor_batch: descriptor_batch::Mode,
    table_clean: bool,
    /// Replay a previous command's preparation when its root/PSO/heaps match (`VICTORY_PREP_REUSE=0` off).
    prep_reuse: bool,
    /// Preparations reused so far ([`Self::prep_reused`]).
    prep_reused: Cell<u64>,
    clean_tables: table_clean::CleanTables,
    persistent_tables: table_clean::PersistentTables,
    last_pool: PoolHit<B::Buffer>,
    release_generation: Cell<u64>,
    mirror_cache_limit: usize,
    // Diagnostic history holds keys/reasons only, never allocations. Absent with tracing off.
    mirror_misses: RefCell<FastMap<[u8; 12], mirror_cache::Miss>>,
    #[cfg(target_os = "macos")]
    cache_working: RefCell<(u64, std::collections::HashSet<[u8; 12]>)>,
    mirror_cache: RefCell<FastMap<[u8; 12], mirror_cache::CachedMirror<B::Descriptor>>>,
    #[cfg(target_os = "macos")]
    trace_mirrors: bool,
    memory: Arc<PoolTable>,
    /// A buffer over each pool, made the first time the GPU needs it.
    buffers: RefCell<HashMap<usize, Rc<B::Buffer>>>,
    /// Buffers over the title's own addresses, by page-aligned range ([`Self::title_alias`]).
    aliases: TitleAliases<B::Buffer>,
    /// The pool table's mappings as [`Self::mapping_list`] last read them, and their generation.
    maps: RefCell<Option<(u64, Rc<[Mapping]>)>>,
    /// Pools released whose buffers went, not yet taken by [`Self::released_pools`].
    released: RefCell<Vec<usize>>,
    /// Released pools whose buffers and memory are kept until the work submitted before the host
    /// heard of the release has finished ([`Self::let_go_of_pools`]).
    held_pools: RefCell<std::collections::VecDeque<HeldPools<B::Buffer>>>,
    /// The pool-table generation [`Self::follow_title_pages`] last looked at.
    followed: Cell<u64>,
    resources: RefCell<HashMap<usize, Res<Rc<B::Texture>>>>,
    /// Buffers in the host's own memory (committed, or placed in a heap), which no pool holds
    /// ([`Self::own_buffer`]).
    own: OwnBuffers<B::Buffer>,
    /// Released `own_buffer` wraps still waiting for the backend and in-flight GPU work to let go.
    pending_own: RefCell<Vec<PendingOwnWrap>>,
    /// Counts changes to [`Self::resources`], so unrealized table entries retry once registered.
    resources_epoch: std::cell::Cell<u64>,
    /// Each live resource key's last change, from `resources_epoch`. Absent keys have version 0;
    /// a re-registration always gets a fresh nonzero version, even at the same title address.
    resource_versions: RefCell<FastMap<usize, u64>>,
    /// Textures made without their top levels (`VICTORY_TEXTURE_DROP_TOP_MIP`): key to
    /// (levels dropped, levels the host texture has).
    dropped: RefCell<HashMap<usize, (usize, usize)>>,
    heaps: RefCell<Vec<Rc<NativeHeap<B>>>>,
    contract: RefCell<Contract<B>>,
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
    /// Span buffers made so far (each gets the next number as its version).
    spans_made: std::cell::Cell<u64>,
    /// Calls of [`Self::execute`] so far.
    submissions: std::cell::Cell<u64>,
    /// Draws and dispatches dropped because they read a root parameter the title never set.
    unset_roots: std::cell::Cell<u64>,
    /// Draws and clears dropped because none of their targets has a host texture.
    no_targets: std::cell::Cell<u64>,
    /// Commands dropped because they name title memory outside every mapped pool.
    unmapped: std::cell::Cell<u64>,
    /// With `VICTORY_TRACE_TARGETS`: those commands by kind and error text (at most 512 kinds).
    unmapped_kinds: RefCell<HashMap<String, u64>>,
    /// Heap entries cleared because the texture they showed was released.
    cleared: std::cell::Cell<u64>,
    /// Commands dropped because the host could not prepare them for another reason.
    failed: std::cell::Cell<u64>,
    /// Passes handed to the backend.
    passes: std::cell::Cell<u64>,
    /// Value writes of submissions that never committed and waited for a fence value not yet
    /// reached, oldest first ([`Self::pay_held_fills`]; #484).
    held_fills: RefCell<std::collections::VecDeque<HeldFills<B>>>,
    /// Buffer heap entries promoted lazily to `texture_buffer` views so far.
    typed_views: std::cell::Cell<u64>,
    /// With texture copy-back on: the keys dispatches had bound for unordered access, not yet
    /// taken by [`Self::take_written`].
    written: RefCell<Option<std::collections::HashSet<usize>>>,
    /// The same keys always, for the title side to stop filling them from title memory
    /// ([`Self::take_gpu_written`]).
    gpu_written: RefCell<std::collections::HashSet<usize>>,
    /// Textures given up under the texture budget (`Title::keep_to_budget`) and not made again.
    evicted: RefCell<std::collections::HashSet<usize>>,
    /// Covered placed copies stay null until the title places them again. Unlike budget
    /// evictions, merely reading or copying an old descriptor cannot revive them.
    covered: RefCell<std::collections::HashSet<usize>>,
    /// Evicted textures an entry's record named since the last [`Self::take_wanted`].
    wanted: RefCell<Vec<usize>>,
    /// Textures a heap entry showed through an unordered access view: what a shader may write,
    /// so the host texture may hold what title memory does not and is never given up.
    unordered: RefCell<std::collections::HashSet<usize>>,    /// The depth textures among the title's, by key, as their descriptions say
    /// ([`Self::register_depth`]).
    depths: DepthTextures<B::Texture>,
    /// Their writable twins ([`super::twin`]), each made at the first unordered access view of
    /// its texture; `None` where the host could make none.
    twins: RefCell<HashMap<usize, Option<Rc<Twin<B>>>>>,
    /// Copies between a depth texture and its twin so far, either way.
    twin_copies: std::cell::Cell<u64>,
    /// The colour textures that can be render pass attachments ([`Self::register_attachable`]):
    /// what an unordered access clear can clear.
    clearable: RefCell<std::collections::HashSet<usize>>,
    /// Inplace keep: Metal descriptor + resource stamp + classic 12 B record.
    /// Stamp/resources live here (not in title slot bytes 24..32); tag in the slot only names the keep.
    inplace_keeps: RefCell<HashMap<(u32, u32), InplaceKeep<B::Descriptor>>>,
    /// Pool-table generation when inplace keeps were last cleared.
    inplace_memory: Cell<u64>,
    /// Host-memory allocations whose `Memory::drop` arrived while overlapping `own_buffer` wraps
    /// were still live in Metal. Declared last so all host-held buffers, caches, and heaps drop
    /// before [`HeldMemories::drop`] frees any backing memory.
    #[cfg(target_os = "macos")]
    held_memory: RefCell<HeldMemories>,
}

/// Host-side identity for an inplace title slot (resource version stays off the title heap).
struct InplaceKeep<D> {
    desc: D,
    resources: Option<(usize, u64)>,
    record: [u8; 12],
}

/// Warns that a dropped command was a fill: a bottom-of-pipe value write, which another queue's
/// list (or this queue's next segment) may wait for with no other way to go on.
fn lost_fill<B: GraphicsBackend>(c: &Cmd<B>, why: &str) {
    // Once per page: a title writes the same unmapped words every frame.
    static PAGES: std::sync::Mutex<std::collections::BTreeSet<u64>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    if let Cmd::Fill { dst, len, value } = c {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        if pages.len() < 50 && pages.insert(dst >> 12) {
            tracing::warn!("native host drops a value write: byte {value:#x} x{len} at {dst:#x}: {why}");
        }
    }
}

/// How the error of a root parameter read with nothing set in it ends ([`NativeHost::execute`]
/// drops that draw or dispatch alone).
const NEVER_SET: &str = "was never set";

/// How the error of title memory outside every mapped pool ends ([`NativeHost::execute`] drops
/// that command alone).
const NOT_MAPPED: &str = "is not in a mapped pool";

/// The host's side of the pool-offset contract ([`super::addr`]).
/// A buffer over a title range whose 64 KiB pages come from several pools, or from places of one
/// pool that are not next to each other: an alias of those pages side by side
/// (`ComputeBackend::wrap_title_span`), or a no-copy wrap of the title's own VA when that range is
/// already mapped in this process (`wrap_title_memory`, `pieces == 0`).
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
    /// Last submission that asked for this span (idle prune).
    used: u64,
    /// `mach_vm_remap` pieces in a [`victory_metal::mem::Stitch`] (one VM region each on macOS);
    /// `0` when the span wraps the title's own already-mapped VA instead.
    pieces: usize,
}

/// How many submissions a replaced span buffer outlives the rewrite of the heap entries that
/// showed it, on a backend that cannot tell when submitted work has finished
/// (`ComputeBackend::work_mark` is `None`). Where it can (Metal), the buffer is kept until the
/// work submitted before it was replaced has finished, however many submissions that takes: a
/// count let a buffer go (and its alias be unmapped) while command buffers that read it were
/// still queued behind held work, and the GPU then faulted on the unmapped pages (docs/hang-notes.md).
const SPAN_GRACE: u64 = 64;
/// Cap on live span buffers that no resource-heap entry currently names.
const IDLE_SPANS: usize = 64;

fn prune_idle_spans_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_PRUNE_IDLE_SPANS").as_deref(), Ok("1")))
}

fn pool_release_hold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_POOL_RELEASE_HOLD").as_deref() {
        Ok("1") | Ok("check") => true,
        _ => false,
    })
}

/// Released pools ([`NativeHost::held_pools`]): generation, work mark, whether dirty heaps were
/// flushed, buffers (pool wraps + invalidated aliases) kept alive, and released pool ids.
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
fn span_may_go(at: u64, mark: Option<u64>, now: u64, done: impl FnOnce(u64) -> bool) -> bool {
    match mark {
        Some(mark) => done(mark),
        None => at + SPAN_GRACE <= now,
    }
}

/// Whether `layout` covers `[start, start + size)` with no title-address gaps.
fn covering_gapless(layout: &[(usize, usize, usize, usize)], start: usize, size: usize) -> bool {
    let mut at = start;
    for &(a, n, ..) in layout {
        if a != at {
            return false;
        }
        at = match at.checked_add(n) {
            Some(next) => next,
            None => return false,
        };
    }
    at == start.saturating_add(size)
}

/// Coalesce [`PoolTable::covering`] entries into Stitch pieces: one piece per contiguous run of
/// the same pool (title-adjacent and pool-offset-adjacent), not one per 64 KiB title page. A
/// world arena view of three non-adjacent pool runs becomes three remaps instead of thousands
/// (#639). Different pools never merge even if their bases sit next to each other in a fixture.
fn coalesce_span_pieces(
    layout: &[(usize, usize, usize, usize)],
    start: usize,
) -> Vec<(usize, *mut u8, usize)> {
    let mut pieces: Vec<(usize, *mut u8, usize, usize)> = Vec::new();
    for &(at, n, pool, from) in layout {
        let at_off = at - start;
        if let Some((last_at, last_from, last_n, last_pool)) = pieces.last_mut()
            && *last_pool == pool
            && *last_at + *last_n == at_off
            && (*last_from as usize).saturating_add(*last_n) == from
        {
            *last_n += n;
            continue;
        }
        pieces.push((at_off, from as *mut u8, n, pool));
    }
    pieces
        .into_iter()
        .map(|(at, from, n, _)| (at, from, n))
        .collect()
}

/// Why a gapless title wrap was not used for a span (Stitch path instead).
fn wrap_skip_reason(gapless: bool, mapped: bool, wrap_err: Option<&str>) -> &'static str {
    if !gapless {
        "title_gap"
    } else if !mapped {
        "title_unmapped"
    } else if wrap_err.is_some() {
        "title_wrap_refused"
    } else {
        "stitched"
    }
}

/// Whether `[start, start + size)` is mapped readable in this process (title VA is local).
fn title_range_mapped(start: usize, size: usize) -> bool {
    use victory_platform::mem::{Protect, query};
    let Some(end) = start.checked_add(size.max(1)) else {
        return false;
    };
    let mut at = start;
    while at < end {
        let Some(r) = query(at) else {
            return false;
        };
        if r.protect.0 & Protect::READ.0 == 0 {
            return false;
        }
        let next = r.base.saturating_add(r.len);
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

/// The most heap entries with a view of unmapped memory that are tried again when the pool table
/// changes ([`NativeHost::refresh_spans`]).
const UNMAPPED_ENTRIES: usize = 4096;

/// A span's key (64 KiB aligned start and length) and the version of its buffer.
pub(super) type SpanRef = ((usize, usize), u64);

/// The longest title range one span buffer covers.
const SPAN_LIMIT: usize = 1 << 30;

struct Contract<B: GraphicsBackend> {
    pairs: Pairs,
    /// The memory the null view (pair 0) has, with size 0.
    null: Option<Rc<Pages<B>>>,
    /// A resource heap of the host's own, for shaders that need the pairs and the title bound none.
    heap: Option<Rc<NativeHeap<B>>>,
}

impl<B: GraphicsBackend> Default for Contract<B> {
    fn default() -> Self {
        Contract {
            pairs: Pairs::default(),
            null: None,
            heap: None,
        }
    }
}

// By hand: `B` itself is not `Clone`.
impl<B: GraphicsBackend> Clone for Prep<B> {
    fn clone(&self) -> Self {
        Prep {
            root: self.root.clone(),
            ps_root: self.ps_root.clone(),
            bufs: self.bufs.clone(),
            vertex: self.vertex.clone(),
            index: self.index.clone(),
            blit: self.blit.clone(),
            indirect: self.indirect.clone(),
            count: self.count.clone(),
            heap: self.heap.clone(),
            heap_all_stages: self.heap_all_stages,
            heap_all_writes: self.heap_all_writes,
            heap_ranges: self.heap_ranges,
        }
    }
}

/// One fill of a submission that never committed, held until its waits are reached (#484).
struct HeldFill<B: GraphicsBackend> {
    len: usize,
    value: u8,
    /// Retains the destination's pool pages until the write lands. Re-resolving the title VA after
    /// a remap would write into whatever now owns it (often a soft-list node) and zero a next-link
    /// the walk at `image+0x4e9b4bf` then follows to null.
    buffer: Rc<B::Buffer>,
    ptr: *mut u8,
}

/// Fills of a submission that never committed, held on the CPU until every fence it waited for
/// reaches its value (#484).
struct HeldFills<B: GraphicsBackend> {
    waits: Vec<(Rc<B::Fence>, u64)>,
    /// Fills in queue order, each pinned to the buffer resolved at hold time.
    fills: Vec<HeldFill<B>>,
}

/// What one command resolved to: title addresses are made into buffers here, kept alive until the
/// submission has been handed over.
struct Prep<B: GraphicsBackend> {
    root: RootArgs,
    /// The pixel stage's own arguments.
    ps_root: Option<RootArgs>,
    bufs: Vec<Rc<B::Buffer>>,
    vertex: Vec<(usize, Rc<B::Buffer>, *const u8)>,
    index: Option<(Rc<B::Buffer>, *const u8)>,
    blit: Vec<(Rc<B::Buffer>, *const u8)>,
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
}

fn push_stage_heap_ranges<B: GraphicsBackend>(
    stage: &StageHeapAccess,
    fragment: bool,
    root: &[Option<Root<B>>],
    bound_heap: Option<&Rc<NativeHeap<B>>>,
    p: &mut Prep<B>,
    ranges_from: usize,
    ranges: &mut Vec<HeapRange>,
) {
    if stage.unbounded {
        p.heap_all_stages |= if fragment { STAGE_FRAGMENT } else { STAGE_FIRST };
        p.heap_all_writes |= stage.unbounded_writes;
        if stage.unbounded_writes {
            return;
        }
    }
    let max_idx = victory_shader::emit::HEAP_VIEWS as usize - 1;
    let mut push = |start: usize, end: usize, writes: bool| {
        if start >= end || (stage.unbounded && !writes) {
            return;
        }
        if ranges.len() > ranges_from
            && let Some(last) = ranges.last_mut()
            && last.end == start
            && last.writes == writes
            && last.fragment == fragment
        {
            last.end = end;
        } else {
            ranges.push(HeapRange {
                start,
                end,
                writes,
                fragment,
            });
        }
    };
    for &elem in &stage.bounded {
        match elem {
            StageHeapElem::Table { slot, offset, writes } => {
                if let Some(Some(Root::Table(h, at))) = root.get(usize::from(slot))
                    && h.kind == HeapKind::Resource
                {
                    let idx = (*at + offset as usize).min(max_idx);
                    push(idx, idx + 1, writes);
                }
            }
            StageHeapElem::Pairs { writes } => {
                if let Some(bh) = bound_heap {
                    let pairs = bh.pairs.get().1;
                    push(bh.count, bh.count + 2 * pairs, writes);
                }
            }
            StageHeapElem::Fixed { index, writes } => {
                let idx = (index as usize).min(max_idx);
                push(idx, idx + 1, writes);
            }
        }
    }
}

/// The bytes of an `ExecuteIndirect` argument record of `cmd`'s kind.
fn indirect_size<B: GraphicsBackend>(cmd: &Cmd<B>) -> u64 {
    match cmd {
        Cmd::Draw { call: DrawCall::Indexed { .. }, .. } => 20,
        Cmd::Draw { call: DrawCall::Arrays { .. } | DrawCall::Rects, .. } => 16,
        _ => 12,
    }
}

enum Group {
    Compute(usize, usize),
    Blit(usize, usize),
    Render(usize, usize),
    Clear(usize),
    Upscale(usize),
}

type HeapPair<B> = (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>);

fn heaps<B: GraphicsBackend>(h: &HeapPair<B>) -> Heaps<'_, B> {
    Heaps {
        resource: h.0.as_ref().map(|h| &h.heap),
        sampler: h.1.as_ref().map(|h| &h.heap),
    }
}

/// The title's record in descriptor slot `handle` (tag, view index, generation).
fn record_at(handle: u64) -> [u8; 12] {
    if super::inplace_entries::wanted() {
        return super::inplace_entries::record_from_slot(&super::inplace_entries::read_slot(handle));
    }
    let mut r = [0u8; 12];
    super::safe_read(handle as *const u8, &mut r);
    r
}

/// [`record_at`] with a plain load, for a slot of a heap whose memory is known readable
/// ([`NativeHost::records_readable`]).
///
/// # Safety
/// `handle..handle + 12` (or +32 when inplace is on) is mapped readable.
unsafe fn record_loaded(handle: u64) -> [u8; 12] {
    if super::inplace_entries::wanted() {
        return super::inplace_entries::record_from_slot(&unsafe {
            super::inplace_entries::load_slot(handle)
        });
    }
    unsafe { (handle as *const [u8; 12]).read_volatile() }
}

fn record_load_len() -> usize {
    if super::inplace_entries::wanted() {
        super::inplace_entries::SLOT
    } else {
        12
    }
}

/// Title descriptor record: under `VICTORY_MAPPED_READ`, pin → leaf load → unpin; else
/// `records_readable` plain load or `safe_read`.
fn title_record<B: DescriptorBackend>(host: &NativeHost<B>, heap: &NativeHeap<B>, handle: u64) -> [u8; 12] {
    if super::mapped_read::wanted() {
        return super::mapped_read::with_pinned_title(
            &host.memory,
            handle as usize,
            record_load_len(),
            || unsafe { record_loaded(handle) },
        )
        .unwrap_or_else(|| record_at(handle));
    }
    if host.records_readable(heap) {
        // SAFETY: records_readable covers the heap.
        unsafe { record_loaded(handle) }
    } else {
        record_at(handle)
    }
}

/// Merge overlapping / adjacent `[first, end)` index ranges.
#[cfg(target_os = "macos")]
fn coalesce_index_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut out = Vec::with_capacity(ranges.len());
    let (mut a, mut b) = ranges[0];
    for &(c, d) in &ranges[1..] {
        if c <= b {
            b = b.max(d);
        } else {
            out.push((a, b));
            (a, b) = (c, d);
        }
    }
    out.push((a, b));
    out
}

/// Intersection of two coalesced sorted `[first, end)` range lists.
#[cfg(target_os = "macos")]
fn intersect_index_ranges(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (a0, a1) = a[i];
        let (b0, b1) = b[j];
        let lo = a0.max(b0);
        let hi = a1.min(b1);
        if lo < hi {
            out.push((lo, hi));
        }
        if a1 <= b1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Singleton indices → coalesced `[first, end)` ranges (sorted unique input).
#[cfg(target_os = "macos")]
fn indices_to_ranges(indices: &[usize]) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &i in indices {
        if let Some(last) = ranges.last_mut() {
            if last.1 == i {
                last.1 = i + 1;
                continue;
            }
        }
        ranges.push((i, i + 1));
    }
    ranges
}

/// Dirty / leftover sync ranges clipped to live heap slots the GPU may already hold
/// (`mirrored` ∪ `pending_mirror` ∪ `title_views`). Remirror still covers newly bound dirty slots.
#[cfg(target_os = "macos")]
fn sync_heap_visit_ranges(
    heap_start: u64,
    count: usize,
    step: usize,
    page: usize,
    dirty: &[usize],
    left: &[(usize, usize)],
    live: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    if live.is_empty() {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = left.to_vec();
    if !dirty.is_empty() {
        ranges.extend(super::change_proportional::dirty_index_ranges(
            0, count, heap_start, step, page, dirty,
        ));
    } else if left.is_empty() {
        return Vec::new();
    }
    ranges = coalesce_index_ranges(ranges);
    intersect_index_ranges(&ranges, live)
}

/// Whether two records are the same bytes: two integer compares, not a call.
fn same_record(a: &[u8; 12], b: &[u8; 12]) -> bool {
    let words = |r: &[u8; 12]| {
        (u64::from_ne_bytes(r[..8].try_into().expect("8 bytes")), u32::from_ne_bytes(r[8..].try_into().expect("4 bytes")))
    };
    words(a) == words(b)
}

/// Descriptor bytes alone do not identify a GPU view: streaming can remap the
/// same title address to another pool slice without changing the descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorStamp {
    record: [u8; 12],
    memory: u64,
    /// An address-only buffer record naming zero cannot change without a record rewrite.
    fixed_null: bool,
    /// The single key this view names and its version. None uses the global epoch instead
    /// (address-only views, samplers, and UAVs with a separate counter resource).
    resources: Option<(usize, u64)>,
    /// Global epoch when the dependency was last checked, so the usual table scan needs no
    /// descriptor decode or resource-version lookup. Pending mirrors always use this epoch.
    epoch: Cell<u64>,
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
    fn undecoded<T>(view: &crate::descriptor::View, resources: &HashMap<usize, Res<T>>) -> Self {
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
    #[cfg(test)]
    pub(super) fn enable_descriptor_batch_for_test(&mut self) {
        self.descriptor_batch = descriptor_batch::Mode::On;
    }

    #[cfg(test)]
    pub(super) fn enable_quick_run_for_test(&mut self, check: bool) {
        self.quick_run = quick_run::Switch::for_test(if check {
            quick_run::PrepMode::Verify
        } else {
            quick_run::PrepMode::On
        });
    }

    #[cfg(test)]
    pub(super) fn quick_run_differences_for_test(&self) -> u64 {
        self.quick_run.differences()
    }

    #[cfg(test)]
    pub(super) fn mirrored_resources_for_test(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
    ) -> Option<(usize, u64)> {
        heap.mirrored.borrow().get(&index).and_then(|s| s.resources)
    }

    #[cfg(test)]
    pub(super) fn set_resource_version_for_test(&self, key: usize, version: u64) {
        self.resource_versions.borrow_mut().insert(key, version);
    }

    pub fn new(backend: B) -> Self {
        Self::with_memory(backend, Arc::new(PoolTable::default()))
    }

    /// A host over a pool table the pool observer already feeds.
    pub fn with_memory(backend: B, memory: Arc<PoolTable>) -> Self {
        NativeHost {
            backend,
            cache_mirrors: std::env::var_os("VICTORY_MIRROR_CACHE").is_none_or(|v| v != "0"),
            mirror_cache: RefCell::default(),
            mirror_cache_limit: std::env::var("VICTORY_MIRROR_CACHE_LIMIT").ok().and_then(|n| n.parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(mirror_cache::CACHE_LIMIT),
            mirror_misses: RefCell::default(),
            #[cfg(target_os = "macos")]
            cache_working: RefCell::default(),
            dense_entries: std::env::var("VICTORY_DENSE_ENTRIES").as_deref() != Ok("0"),
            record_loads: std::env::var("VICTORY_RECORD_LOADS").as_deref() != Ok("0"),
            prep_scope: Cell::new(0),
            quick: RefCell::default(),
            #[cfg(test)]
            quick_mirrored: Cell::new(0),
            quick_run: quick_run::Switch::new(),
            fast_buffers: std::env::var("VICTORY_BUFFER_FAST").as_deref() != Ok("0"),
            pool_release_hold: pool_release_hold_enabled(),
            #[cfg(target_os = "macos")]
            held_memory: RefCell::default(),
            follow_pool_views: std::env::var("VICTORY_FOLLOW_POOL_VIEWS").as_deref() != Ok("0"),
            follow_changed: std::env::var("VICTORY_FOLLOW_CHANGED").as_deref() != Ok("0"),
            follow_checked: Cell::new(0),
            follow_skipped: Cell::new(0),
            title_view_n: Cell::new(0),
            encode_replay: std::env::var("VICTORY_ENCODE_REPLAY").as_deref() != Ok("0"),
            encode_replayed: Cell::new(0),
            encode_replay_slots: RefCell::new(HashMap::new()),
            encode_replay_slot_limit: std::env::var("VICTORY_ENCODE_REPLAY_SLOTS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(32)
                .clamp(1, 256),
            #[cfg(target_os = "macos")]
            remirror_snap: RefCell::new(None),
            #[cfg(target_os = "macos")]
            remirror_gen: Cell::new(0),
            finger_recent: RefCell::new(VecDeque::with_capacity(FINGER_RECENT_N)),
            finger_frame: RefCell::new((0, HashSet::new())),
            finger_const_frame: RefCell::new((0, HashSet::new())),
            finger_view_frame: RefCell::new((0, HashSet::new())),
            finger_addr_frame: RefCell::new((0, HashSet::new())),
            finger_shape_frame: RefCell::new((0, HashSet::new())),
            finger_dup_total: Cell::new(0),
            finger_const_dup_total: Cell::new(0),
            finger_view_dup_total: Cell::new(0),
            finger_addr_dup_total: Cell::new(0),
            finger_shape_dup_total: Cell::new(0),
            finger_recent_dup_total: Cell::new(0),
            descriptor_batch: descriptor_batch::Mode::from_switch(),
            table_clean: std::env::var("VICTORY_TABLE_CLEAN").as_deref() != Ok("0"),
            prep_reuse: std::env::var("VICTORY_PREP_REUSE").as_deref() != Ok("0"),
            prep_reused: Cell::new(0),
            clean_tables: Default::default(),
            persistent_tables: Default::default(),
            last_pool: RefCell::default(),
            release_generation: Cell::new(u64::MAX),
            #[cfg(target_os = "macos")]
            trace_mirrors: frame_time::enabled(),
            memory,
            buffers: RefCell::default(),
            aliases: RefCell::default(),
            released: RefCell::default(),
            held_pools: RefCell::default(),
            followed: Cell::new(0),
            maps: RefCell::default(),
            resources: RefCell::default(),
            own: RefCell::default(),
            pending_own: RefCell::default(),
            resources_epoch: std::cell::Cell::new(0),
            resource_versions: RefCell::default(),
            dropped: RefCell::default(),
            heaps: RefCell::default(),
            contract: RefCell::default(),
            spans: RefCell::default(),
            retired_spans: RefCell::default(),
            // Not a generation the table has: the first submission checks.
            span_generation: std::cell::Cell::new(u64::MAX),
            spans_made: std::cell::Cell::new(0),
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
            evicted: Default::default(),
            covered: Default::default(),
            wanted: Default::default(),
            unordered: Default::default(),
            depths: RefCell::default(),
            twins: RefCell::default(),
            twin_copies: std::cell::Cell::new(0),
            clearable: RefCell::default(),
            inplace_keeps: RefCell::default(),
            inplace_memory: Cell::new(0),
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
            self.twins.borrow_mut().remove(&key);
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
                let regions = super::uav_clear_regions::on();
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
                    Rc::new(self.backend.create_texture_view(&texture, &ViewDesc { format: own?, mips: (mip, 1), slices: (0, usize::MAX), swizzle: ViewDesc::IDENTITY, }).ok()?)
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
        match crate::descriptor::view(h.start + (at + entry) as u64 * Self::step(h.kind))? {
            crate::descriptor::View::Shader(r, Some(d)) | crate::descriptor::View::Unordered(r, _, Some(d)) if d[1] != 1 => Some(r),
            _ => None,
        }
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
    /// Depth-format reads stay on the depth texture. `VICTORY_DEPTH_TWINS=0` disables twins.
    fn twin_plane(&self, resource: usize, depth: &Rc<B::Texture>, view: &crate::descriptor::View) -> Option<(Rc<B::Texture>, Format)> {
        use crate::descriptor::View;
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
            return None;
        }
        let (unordered, d): (bool, &[u32]) = match view {
            View::Unordered(_, _, Some(d)) => (true, d),
            View::Shader(_, Some(d)) => (false, d),
            View::Placed(unordered, _, d) => (*unordered, d),
            _ => return None,
        };
        // Texture2D (4) or Texture2DArray (5); any mip. Plane slice sits after the array fields
        // on array views (UAV d[5], SRV d[8]), else at the 2D slot (UAV d[3], SRV d[6]).
        let plane = match (unordered, d[1]) {
            (true, 4) => d[3],
            (true, 5) => d[5],
            (false, 4) => d[6],
            (false, 5) => d[8],
            _ => return None,
        };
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
            // including resource aliases that share this host texture.
            for (&key, res) in self.resources.borrow().iter() {
                if matches!(res, Res::Texture(t) if Rc::ptr_eq(t, depth)) {
                    self.resources_changed(key);
                }
            }
            made
        };
        let texture = twin.planes.get(plane as usize)?.texture.clone();
        self.twins.borrow_mut().insert(resource, Some(twin));
        Some((texture, format))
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

    /// With `VICTORY_TRACE_TARGETS=1`: the `n` kinds of commands dropped most often at unmapped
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

    /// Commands whose preparation was replayed from the previous kept command in the same
    /// submission (`VICTORY_PREP_REUSE`).
    pub fn prep_reused(&self) -> u64 {
        self.prep_reused.get()
    }

    /// Followed views signature-checked under `VICTORY_FOLLOW_CHANGED`.
    pub fn follow_checked(&self) -> u64 {
        self.follow_checked.get()
    }

    /// Followed views skipped as outside the dirty ranges.
    pub fn follow_skipped(&self) -> u64 {
        self.follow_skipped.get()
    }

    /// Same [`Self::follow_title_pages`] the game calls — for offline host replay.
    pub fn replay_follow(&self) {
        self.follow_title_pages();
    }

    /// Executes that reused a previous prep set (`VICTORY_ENCODE_REPLAY`).
    pub fn encode_replayed(&self) -> u64 {
        self.encode_replayed.get()
    }

    fn encode_replay_queue(&self) -> usize {
        #[cfg(target_os = "macos")]
        {
            super::exec::current_queue().unwrap_or(0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Publish an immutable twin-table snapshot for split TRANSLATE; bumps generation.
    #[cfg(target_os = "macos")]
    pub(crate) fn publish_remirror_snap(&self) -> Arc<RemirrorSnap> {
        let generation = self.remirror_gen.get().wrapping_add(1);
        self.remirror_gen.set(generation);
        let heaps: Vec<HeapTwinSnap> = self
            .heaps
            .borrow()
            .iter()
            .map(|h| HeapTwinSnap {
                start: h.start,
                count: h.count,
                title_views: h
                    .title_views
                    .borrow()
                    .iter()
                    .map(|(i, v)| (i, *v))
                    .collect(),
                pending: h
                    .pending_mirror
                    .borrow()
                    .iter()
                    .map(|(i, v)| (i, *v))
                    .collect(),
                mirrored: h.mirrored.borrow().iter().map(|(i, _)| i).collect(),
            })
            .collect();
        let snap = Arc::new(RemirrorSnap { generation, heaps });
        *self.remirror_snap.borrow_mut() = Some(snap.clone());
        snap
    }

    #[cfg(target_os = "macos")]
    #[allow(dead_code)] // TRANSLATE remirror planning reads this.
    pub(crate) fn remirror_snap(&self) -> Option<Arc<RemirrorSnap>> {
        self.remirror_snap.borrow().clone()
    }

    #[cfg(target_os = "macos")]
    #[allow(dead_code)]
    pub(crate) fn remirror_gen(&self) -> u64 {
        self.remirror_gen.get()
    }

    /// Shared prep once per split COMMIT (follow + remirror sync + spans).
    #[cfg(target_os = "macos")]
    pub(crate) fn prep_split_commit(&self) {
        let _ = self.publish_remirror_snap();
        self.refresh_spans();
        self.follow_title_pages();
        self.sync_heaps(None);
    }

    /// Lifetime fingerprint-identity hits: `(full, recent, no_constants, no_views, no_addrs, shape)`.
    pub fn finger_dups(&self) -> (u64, u64, u64, u64, u64, u64) {
        (
            self.finger_dup_total.get(),
            self.finger_recent_dup_total.get(),
            self.finger_const_dup_total.get(),
            self.finger_view_dup_total.get(),
            self.finger_addr_dup_total.get(),
            self.finger_shape_dup_total.get(),
        )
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
    pub fn resolve(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), String> {
        crate::native::freed::check(addr, len, "resolve");
        self.forget_released();
        match self.memory.resolve(addr, len) {
            Some((pool, ptr)) => Ok((self.pool_buffer(pool.id, pool.base, pool.len)?, ptr)),
            None => self.own_buffer(addr, len)
                .map_or_else(|| self.span(addr, len).map(|(buf, ptr, _)| (buf, ptr)), Ok),
        }
    }

    /// [`Self::resolve`] for a heap entry: also the span the view is shown through, if it is
    /// (its key and the buffer's version), for [`Self::refresh_spans`].
    fn resolve_view(&self, addr: u64, len: u64) -> Result<ResolvedView<B::Buffer>, String> {
        self.forget_released();
        if self.fast_buffers && let Some((buf, ptr)) = self.resolve_pool_cached(addr, len)? {
            return Ok((buf, ptr, None, None));
        }
        match self.memory.resolve(addr, len) {
            Some((pool, ptr)) => Ok((self.pool_buffer(pool.id, pool.base, pool.len)?, ptr, None, None)),
            None => match self.own_buffer_key(addr, len) {
                Some((buf, ptr, key)) => Ok((buf, ptr, None, Some(key))),
                None => self.span(addr, len).map(|(buf, ptr, at)| (buf, ptr, Some(at), None)),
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
    /// and pool-table generation, not one a view). `None` with `VICTORY_FOLLOW_POOL_VIEWS=0`.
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
        {
            let mut last = self.last_pool.borrow_mut();
            if last.generation == generation {
                for i in 0..ways {
                    if let Some((m, buf, sig)) = &last.hits[i]
                        && fits(m)
                    {
                        let found = (buf.clone(), (m.base as u64 + m.offset + addr - m.at) as *const u8, signature(m, *sig));
                        if i != 0 { last.hits.swap(0, i); }
                        #[cfg(target_os = "macos")]
                        if self.trace_mirrors { frame_time::count(Metric::PoolLast, 1); }
                        return Ok(Some(found));
                    }
                }
            }
        }
        let (generation, maps) = self.mapping_list();
        let Some(i) = maps.partition_point(|m| m.at <= addr).checked_sub(1) else { return Ok(None) };
        let m = maps[i];
        if !fits(&m) { return Ok(None); } // multi-mapping runs/spans use the established resolver
        let buf = self.pool_buffer(m.pool, m.base, m.pool_len as usize)?;
        let ptr = (m.base as u64 + m.offset + addr - m.at) as *const u8;
        let of_mapping = if self.follow_pool_views { self.memory.signature(m.at, m.len) } else { None };
        let mut last = self.last_pool.borrow_mut();
        if last.generation != generation {
            *last = PoolHits { generation, hits: Default::default() };
        }
        last.hits[..ways].rotate_right(1);
        last.hits[0] = Some((m, buf.clone(), of_mapping));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::PoolSearch, 1); }
        Ok(Some((buf, ptr, signature(&m, of_mapping))))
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
        #[cfg(target_os = "macos")]
        let _refresh = Timer::new(Metric::RefreshSpans);
        let now = self.submissions.get();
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
        let generation = self.memory.generation();
        if self.span_generation.get() == generation {
            if prune_idle_spans_enabled() {
                let _ = self.prune_idle_spans(now);
            }
            return;
        }
        self.span_generation.set(generation);
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = c.current_memory(generation);
            self.note_cache_removal(*record, keep);
            keep
        });
        // The spans whose range is mapped differently now (their buffers show the old pages).
        // Peek dirty ranges (follow takes them): spans outside them keep their layout.
        let dirty = self.memory.dirty();
        let mut stale: Vec<(usize, usize)> = Vec::new();
        let mut versions: HashMap<(usize, usize), u64> = HashMap::new();
        for (&k, s) in self.spans.borrow_mut().iter_mut() {
            if s.generation != generation {
                if self.follow_changed
                    && !matches!(dirty, super::memory::DirtyRanges::Full)
                    && (dirty.is_empty() || !dirty.overlaps(k.0, k.0 + k.1))
                {
                    s.generation = generation;
                    versions.insert(k, s.version);
                    continue;
                }
                if self.memory.covering(k.0, k.0 + k.1) == s.layout {
                    s.generation = generation;
                } else {
                    stale.push(k);
                    continue;
                }
            }
            versions.insert(k, s.version);
        }
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        let mut again = 0usize;
        for heap in heaps.iter().filter(|h| h.kind == HeapKind::Resource) {
            let mut entries: Vec<usize> = heap
                .spanned
                .borrow()
                .iter()
                .filter(|&(_, &(key, version))| versions.get(&key) != Some(&version))
                .map(|(i, _)| i)
                .collect();
            entries.extend(heap.unmapped.borrow().iter().copied());
            entries.sort_unstable();
            let step = Self::step(heap.kind);
            for index in entries {
                again += 1;
                if let Err(e) = self.mirror(heap.start + index as u64 * step) {
                    tracing::debug!(error = %e, index, "a heap entry was not mirrored when title memory changed");
                }
            }
        }
        // What no entry asked for again shows nothing any more (its range starts unmapped now, or
        // the title's records moved on).
        let mut spans = self.spans.borrow_mut();
        let mut dropped = 0usize;
        for k in &stale {
            if spans.get(k).is_some_and(|s| s.generation != generation && self.memory.covering(k.0, k.0 + k.1) != s.layout)
                && let Some(old) = spans.remove(k)
            {
                dropped += 1;
                crate::native::span_cover::forget(k.0, k.1);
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
        if prune_idle_spans_enabled() {
            let _ = self.prune_idle_spans(now);
        }
    }

    /// Drop idle unreferenced span buffers once more than [`IDLE_SPANS`] are live.
    /// Opt-in via `VICTORY_PRUNE_IDLE_SPANS=1` (harvest3 always-on default would change flags-off).
    /// Honor every tracked span reference regardless of heap kind: descriptor entries can keep
    /// resolved addresses between submissions (baremetal `7915e2e09`).
    fn prune_idle_spans(&self, now: u64) -> usize {
        if self.spans.borrow().len() <= IDLE_SPANS {
            return 0;
        }
        let mut shown = HashSet::new();
        for heap in self.heaps.borrow().iter() {
            shown.extend(heap.spanned.borrow().values().map(|&(k, _)| k));
        }
        let mut spans = self.spans.borrow_mut();
        let excess = spans.len().saturating_sub(IDLE_SPANS);
        if excess == 0 {
            return 0;
        }
        let mut idle: Vec<(u64, (usize, usize))> = spans
            .iter()
            .filter(|&(&k, s)| !shown.contains(&k) && s.used < now)
            .map(|(&k, s)| (s.used, k))
            .collect();
        idle.sort_unstable();
        let mut pruned = 0;
        for (_, k) in idle.into_iter().take(excess) {
            if let Some(old) = spans.remove(&k) {
                crate::native::span_cover::forget(k.0, k.1);
                self.retired_spans
                    .borrow_mut()
                    .push_back((now, self.backend.work_mark(), old.buf));
                pruned += 1;
            }
        }
        pruned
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
    fn span(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8, SpanRef), String> {
        const PAGE: usize = 1 << 16;
        let unmapped = || format!("title address {addr:#x}+{len:#x} {NOT_MAPPED}");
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
            && s.generation == generation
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
        let mapped: usize = layout.iter().map(|p| p.1).sum();
        let mut pools: Vec<usize> = layout.iter().map(|p| p.2).collect();
        pools.sort_unstable();
        pools.dedup();
        let layout_pages = layout.len();
        // Gapless + mapped title VA: wrap it (no Stitch regions). Else one Stitch remap per
        // contiguous pool run (not per title page) so world arenas stay a handful of regions (#639).
        let gapless = covering_gapless(&layout, start, size);
        let title_mapped = gapless && title_range_mapped(start, size);
        let resolve_refusal = self.memory.resolve_refusal(start as u64, size as u64);
        let (buf, base, piece_count, wrap_skip, wrap_err) = if title_mapped {
            match self.backend.wrap_title_memory(start as *mut u8, size) {
                Ok(buf) => (Rc::new(buf), start as *mut u8, 0usize, None, None),
                Err(e) => {
                    tracing::debug!(error = %e, "title VA wrap refused; stitching pool runs");
                    let pieces = coalesce_span_pieces(&layout, start);
                    let (buf, base) = self.backend.wrap_title_span(size, &pieces).map_err(|e| {
                        tracing::debug!(error = %e, "no buffer over a title range of several pool runs");
                        unmapped()
                    })?;
                    let n = pieces.len();
                    (Rc::new(buf), base, n, Some(wrap_skip_reason(true, true, Some(&e))), Some(e))
                }
            }
        } else {
            let pieces = coalesce_span_pieces(&layout, start);
            // A backend without such buffers leaves the range as unreachable as it was (the command
            // is dropped and counted with the unmapped ones).
            let (buf, base) = self.backend.wrap_title_span(size, &pieces).map_err(|e| {
                tracing::debug!(error = %e, "no buffer over a title range of several pool runs");
                unmapped()
            })?;
            let n = pieces.len();
            (
                Rc::new(buf),
                base,
                n,
                Some(wrap_skip_reason(gapless, false, None)),
                None,
            )
        };
        let made = self.spans_made.get() + 1;
        self.spans_made.set(made);
        if made <= 64 || made.is_power_of_two() {
            tracing::info!(
                start = format!("{start:#x}"),
                size = format!("{size:#x}"),
                mapped = format!("{mapped:#x}"),
                layout_pages,
                pieces = piece_count,
                pools = pools.len(),
                title_wrap = piece_count == 0,
                resolve_refusal,
                wrap_skip,
                wrap_err,
                made,
                "a title range over several pool runs is shown through a buffer of its own"
            );
        }
        if let Some(old) = spans.insert(
            (start, size),
            Span {
                buf: buf.clone(),
                base,
                layout,
                generation,
                version: made,
                used: self.submissions.get(),
                pieces: piece_count,
            },
        ) {
            self.retired_spans.borrow_mut().push_back((self.submissions.get(), self.backend.work_mark(), old.buf));
        }
        crate::native::span_cover::note(start, size, piece_count, made);
        Ok((buf, base.wrapping_add(a - start).cast_const(), ((start, size), made)))
    }

    /// As [`Self::resolve`], falling back to [`Self::title_alias`] when `[addr, addr + len)` is
    /// mapped without gaps across non-adjacent pool pages or multiple pools.
    pub fn resolve_or_alias(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), String> {
        self.resolve(addr, len).or_else(|e| {
            self.title_alias(addr, len)
                .map(|(b, p, _)| (b, p))
                .ok_or(e)
        })
    }

    /// Resolves the mapped prefix of `[addr, addr + len)` for a hardware vertex or index buffer
    /// view: uses the pool buffer directly when all mapped pages of the view follow linearly in one
    /// pool, wraps the title's own virtual pages via [`Self::title_alias`] when the mapped prefix
    /// spans descending or scattered pool pages (even if a reserved buffer's `SizeInBytes` extends
    /// past its mapped tail), and falls back to [`Self::own_buffer`] outside every pool.
    pub fn resolve_span(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), String> {
        let len = len.max(1);
        crate::native::freed::check(addr, len, "resolve");
        self.forget_released();
        match self.memory.resolve_prefix(addr, len) {
            Some(super::memory::ResolvedPrefix::Linear(pool, ptr)) => {
                Ok((self.pool_buffer(pool.id, pool.base, pool.len)?, ptr))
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
                .ok_or_else(|| format!("title address {addr:#x}+{len:#x} {NOT_MAPPED}")),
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
            if defer_own_buffer() {
                let released = Arc::new(AtomicBool::new(false));
                let buf = Rc::new(
                    self.backend
                        .wrap_title_memory_tracked(base as *mut u8, (top - base) as usize, released.clone())
                        .ok()?,
                );
                entry.wrap = Some(OwnWrap { buf, released, guard: OwnWrapGuard::new() });
            } else {
                let buf = Rc::new(self.backend.wrap_title_memory(base as *mut u8, (top - base) as usize).ok()?);
                // Flags-off: pretend already released so pending path is unused.
                entry.wrap = Some(OwnWrap {
                    buf,
                    released: Arc::new(AtomicBool::new(true)),
                    guard: OwnWrapGuard::new(),
                });
            }
        }
        Some((entry.wrap.as_ref()?.buf.clone(), addr as *const u8, key))
    }

    /// Drops what the host keeps of pools released since the last call: their buffers, and their
    /// view pairs (free for other pools from now on). [`Self::released_pools`] lists them.
    fn forget_released(&self) {
        let generation = self.memory.generation();
        if self.release_generation.replace(generation) == generation { return; }
        let gone = self.memory.take_released();
        if gone.is_empty() {
            return;
        }
        let generation = self.memory.generation();
        let hold = self.pool_release_hold;
        if hold {
            // Purge cached descriptors from earlier generations so mirror_cache cannot pin a
            // released pool's buffer across unmap.
            self.mirror_cache.borrow_mut().retain(|record, c| {
                let keep = c.current_memory(generation);
                self.note_cache_removal(*record, keep);
                keep
            });
        }
        let mut kept = Vec::new();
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
                    if hold {
                        kept.push(buf);
                    }
                }
            }
        }
        *self.last_pool.borrow_mut() = Default::default();
        let mut freed_pairs = Vec::new();
        let contract_heap = {
            let mut buffers = self.buffers.borrow_mut();
            let mut c = self.contract.borrow_mut();
            for &id in &gone {
                kept.extend(buffers.remove(&id));
                let freed = c.pairs.release(id);
                if hold {
                    freed_pairs.extend(freed);
                }
            }
            c.heap.clone()
        };
        if hold
            && !freed_pairs.is_empty()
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
            flushed: !hold,
            buffers: kept,
            ids: gone.clone(),
        });
        self.released.borrow_mut().extend(gone);
        self.let_go_of_pools();
    }

    /// Lets go of released pools once prior GPU work (and, under `VICTORY_POOL_RELEASE_HOLD`,
    /// follow + heap flush) has finished.
    fn let_go_of_pools(&self) {
        let hold = self.pool_release_hold;
        let has_heaps = !self.heaps.borrow().is_empty();
        let followed = self.followed.get();
        let mut flushed_now = false;
        loop {
            let gone = {
                let mut held = self.held_pools.borrow_mut();
                let Some(front) = held.front_mut() else { break };
                if hold && has_heaps && followed < front.release_gen {
                    break;
                }
                if hold && !front.flushed {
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
            if hold {
                self.backend.reclaim_completed();
            }
            self.refresh_pending_own();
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
        // Wraps kept for reuse: the heap entries that show one keep it alive themselves.
        const KEPT_SMALL: usize = 1024;
        const KEPT_LARGE: usize = 64;
        const LARGE_BYTES: u64 = 16 << 20;
        static USE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (base, end) = Self::alias_range(addr, len)?;
        // s72/s133: pin across signature→wrap so physical unmap waits out this use.
        let pin = self
            .memory
            .pin_mapped(base as usize, (end - base) as usize)?;
        let generation = self.memory.generation();
        let now = USE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut aliases = self.aliases.borrow_mut();
            if let Some((sig, g, used, b)) = aliases.get_mut(&(base, end))
                && *g == generation
            {
                // s70/s72: gen-cache alone is not enough across unmap — re-validate signature
                // (and snap generation when published) before returning the wrap.
                let still = self.memory.signature(base, end - base) == Some(*sig)
                    && self
                        .memory
                        .snap_generation()
                        .map_or(true, |sg| sg == generation);
                if still {
                    *used = now;
                    let out = Some((b.clone(), addr as *const u8, *sig));
                    drop(pin);
                    return out;
                }
            }
        }
        let Some(sig) = self.memory.signature(base, end - base) else {
            // A real gap: the title maps nothing at part of the view. It stays the null view.
            static GAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if GAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                tracing::info!(addr = format!("{addr:#x}"), len, "a buffer view over title memory with a gap stays the null view");
            }
            drop(pin);
            return None;
        };
        {
            let mut aliases = self.aliases.borrow_mut();
            if let Some((s, g, used, b)) = aliases.get_mut(&(base, end))
                && *s == sig
            {
                *g = generation;
                *used = now;
                let out = Some((b.clone(), addr as *const u8, sig));
                drop(pin);
                return out;
            }
        }
        // What a large wrap costs (#267 review): the process footprint and Metal's own count.
        #[cfg(target_os = "macos")]
        let footprint = victory_platform::mem::footprint;
        #[cfg(not(target_os = "macos"))]
        let footprint = || 0usize;
        let measure = || (footprint(), self.backend.allocated_bytes());
        let before = (len >= LARGE_BYTES).then(measure);
        let buf = Rc::new(if self.pool_release_hold {
            self.backend.wrap_title_alias(base as *mut u8, (end - base) as usize).ok()?
        } else {
            self.backend.wrap_title_memory(base as *mut u8, (end - base) as usize).ok()?
        });
        if let Some(before) = before {
            static BIG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                let after = measure();
                tracing::info!(addr = format!("{addr:#x}"), len, signature = format!("{sig:#x}"), footprint_before = before.0, footprint_after = after.0, metal_before = before.1, metal_after = after.1, "a large buffer view wraps the title's own pages");
            }
        }
        let large = end - base >= LARGE_BYTES;
        let mut aliases = self.aliases.borrow_mut();
        let over = if large {
            aliases.keys().filter(|&&(b, e)| e - b >= LARGE_BYTES).count() >= KEPT_LARGE
        } else {
            aliases.len() >= KEPT_SMALL
        };
        if over {
            // Only a wrap no heap entry shows goes: one that is shown would be made again, and the
            // entry's copy would stay alive beside it.
            let shown: std::collections::HashSet<(u64, u64, u64)> = self
                .heaps
                .borrow()
                .iter()
                .flat_map(|h| {
                    h.title_views
                        .borrow()
                        .values()
                        .filter_map(|&(a, l, s)| Some((Self::alias_range(a, l)?, s?)))
                        .map(|((b, e), s)| (b, e, s))
                        .collect::<Vec<_>>()
                })
                .collect();
            if let Some(&oldest) = aliases
                .iter()
                .filter(|&(&(b, e), &(s, _, _, _))| {
                    (e - b >= LARGE_BYTES) == large && !shown.contains(&(b, e, s))
                })
                .min_by_key(|(_, (_, _, used, _))| *used)
                .map(|(k, _)| k)
            {
                aliases.remove(&oldest);
            }
        }
        aliases.insert((base, end), (sig, generation, now, buf.clone()));
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(addr = format!("{addr:#x}"), len, "a buffer view not linear in its pool reads the title's own mapping (first time)");
        });
        drop(pin);
        Some((buf, addr as *const u8, sig))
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
    /// Insert, replace, or clear one heap's followed title view; keeps [`Self::title_view_n`].
    /// O(1): no per-page index is maintained here — the dirty-overlap test scans the views.
    fn set_title_view(&self, heap: &NativeHeap<B>, index: usize, view: Option<super::list::TitleView>) {
        let mut tv = heap.title_views.borrow_mut();
        let had = tv.get(&index).is_some();
        match view {
            Some(v) => {
                tv.insert(index, v);
                if !had {
                    self.title_view_n.set(self.title_view_n.get() + 1);
                }
            }
            None => {
                tv.remove(&index);
                if had {
                    self.title_view_n.set(self.title_view_n.get().saturating_sub(1));
                }
            }
        }
    }

    /// Views whose 16 KiB-aligned range overlaps any 4 KiB page of `dirty`, unique by
    /// `(heap.start, index)`. Empty when dirty misses every view.
    ///
    /// Default: scans the followed views themselves rather than a page→owner index: that index was
    /// built on the mirror hot path (a `set_title_view` per remirror) and walked `len / 4 KiB`
    /// pages each time, so a large buffer view cost ~10x the whole mirror (#regression). This runs
    /// once per follow / submit, not per mirror.
    ///
    /// `VICTORY_DIRTY_INDEX=1`: sort/coalesce dirty ranges once, binary-search per view (still no
    /// per-page structure on `set_title_view`). `=check`: both paths; mismatch keeps the scan.
    fn dirty_title_view_candidates(&self, dirty: &super::memory::DirtyRanges) -> Vec<(u64, usize)> {
        #[cfg(target_os = "macos")]
        let _t = Timer::new(Metric::DirtyCandidates);
        let super::memory::DirtyRanges::Ranges(r) = dirty else {
            return Vec::new();
        };
        if r.is_empty() {
            return Vec::new();
        }
        match dirty_index_mode() {
            DirtyIndexMode::Off => self.dirty_title_view_candidates_scan(r),
            DirtyIndexMode::Use => {
                let views = self.collect_title_view_ranges();
                dirty_candidates_index(&views, r)
            }
            DirtyIndexMode::Check => {
                let scan = self.dirty_title_view_candidates_scan(r);
                let views = self.collect_title_view_ranges();
                let index = dirty_candidates_index(&views, r);
                if scan != index {
                    tracing::error!(
                        scan = scan.len(),
                        index = index.len(),
                        "VICTORY_DIRTY_INDEX=check mismatch; using scan"
                    );
                }
                scan
            }
        }
    }

    /// Legacy nested scan (default): no extra view-list allocation.
    fn dirty_title_view_candidates_scan(&self, r: &[(usize, usize)]) -> Vec<(u64, usize)> {
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        let mut out: Vec<(u64, usize)> = Vec::new();
        for h in &heaps {
            for (index, &(addr, len, _)) in h.title_views.borrow().iter() {
                let Some((base, end)) = Self::alias_range(addr, len) else {
                    continue;
                };
                let hit = r.iter().any(|&(a, e)| {
                    let ds = (a & !0xfff) as u64;
                    let de = ((e + 0xfff) & !0xfff) as u64;
                    ds < end && base < de
                });
                if hit {
                    out.push((h.start, index));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// `(heap.start, index, addr, len)` for every followed title view (alias inputs).
    fn collect_title_view_ranges(&self) -> Vec<(u64, usize, u64, u64)> {
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        let mut views = Vec::with_capacity(self.title_view_n.get() as usize);
        for h in &heaps {
            for (index, &(addr, len, _)) in h.title_views.borrow().iter() {
                views.push((h.start, index, addr, len));
            }
        }
        views
    }

    /// True when any dirty title page is covered by a followed buffer view (`VICTORY_DIRTY_ONCE`).
    fn dirty_hits_title_views(&self, dirty: &super::memory::DirtyRanges) -> bool {
        match dirty {
            super::memory::DirtyRanges::Full => true,
            super::memory::DirtyRanges::Ranges(r) if r.is_empty() => false,
            super::memory::DirtyRanges::Ranges(r) => match dirty_once_mode() {
                DirtyOnceMode::Off => !self.dirty_title_view_candidates(dirty).is_empty(),
                DirtyOnceMode::Use => self.dirty_title_view_any(r),
                DirtyOnceMode::Check => {
                    let full = !self.dirty_title_view_candidates(dirty).is_empty();
                    let any = self.dirty_title_view_any(r);
                    if full != any {
                        tracing::error!(
                            full,
                            any,
                            "VICTORY_DIRTY_ONCE=check hit mismatch; using full list"
                        );
                    }
                    full
                }
            },
        }
    }

    /// First-hit oracle for [`Self::dirty_hits_title_views`] (no full candidate list).
    fn dirty_title_view_any(&self, r: &[(usize, usize)]) -> bool {
        if r.is_empty() {
            return false;
        }
        match dirty_index_mode() {
            DirtyIndexMode::Off | DirtyIndexMode::Check => {
                // Nested any; DIRTY_INDEX=check stays independent of this short-circuit.
                let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
                for h in &heaps {
                    for &(addr, len, _) in h.title_views.borrow().values() {
                        let Some((base, end)) = Self::alias_range(addr, len) else {
                            continue;
                        };
                        if r.iter().any(|&(a, e)| {
                            let ds = (a & !0xfff) as u64;
                            let de = ((e + 0xfff) & !0xfff) as u64;
                            ds < end && base < de
                        }) {
                            return true;
                        }
                    }
                }
                false
            }
            DirtyIndexMode::Use => {
                let views = self.collect_title_view_ranges();
                let index = coalesce_dirty_index(r);
                views.iter().any(|&(_, _, addr, len)| {
                    title_view_alias_range(addr, len)
                        .is_some_and(|(base, end)| dirty_index_hits(&index, base, end))
                })
            }
        }
    }

    /// With `VICTORY_FOLLOW_CHANGED` (default on), only views overlapping
    /// [`super::memory::PoolTable::take_dirty`] ranges are signature-checked.
    fn follow_title_pages(&self) {
        let generation = self.memory.generation();
        if self.followed.replace(generation) == generation {
            return;
        }
        let dirty = self.memory.take_dirty();
        // pool_created alone bumps generation with no mapping change: nothing to re-sign.
        if self.follow_changed && dirty.is_empty() {
            return;
        }
        let filter = self.follow_changed && !matches!(dirty, super::memory::DirtyRanges::Full);
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        static LOOKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let looks = LOOKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if matches!(looks, 1 | 10 | 100 | 1_000 | 10_000 | 100_000 | 1_000_000) {
            let large: Vec<String> = heaps
                .iter()
                .flat_map(|h| h.title_views.borrow().iter().filter(|v| v.1.1 >= 16 << 20).map(|(i, &(a, l, _))| format!("{i}: {a:#x}+{l:#x} {:?}", self.alias_signature(a, l).map(|s| format!("{s:#x}")))).collect::<Vec<_>>())
                .collect();
            tracing::info!(looks, generation, ?large, "following the title's pages under heap buffer views");
        }

        // Change-only follow; `VICTORY_DIRTY_ONCE=1` builds the candidate list once (default: twice).
        let candidates: Option<Vec<(u64, usize)>> = if filter {
            let n = self.title_view_n.get();
            let c = match dirty_once_mode() {
                DirtyOnceMode::Off => {
                    if !self.dirty_hits_title_views(&dirty) {
                        if n > 0 {
                            self.follow_skipped.set(self.follow_skipped.get() + n);
                            #[cfg(target_os = "macos")]
                            frame_time::count(Metric::FollowSkip, n);
                        }
                        return;
                    }
                    self.dirty_title_view_candidates(&dirty)
                }
                DirtyOnceMode::Use => self.dirty_title_view_candidates(&dirty),
                DirtyOnceMode::Check => {
                    let two = {
                        let hit = !self.dirty_title_view_candidates(&dirty).is_empty();
                        if hit {
                            self.dirty_title_view_candidates(&dirty)
                        } else {
                            Vec::new()
                        }
                    };
                    let one = self.dirty_title_view_candidates(&dirty);
                    if two != one {
                        tracing::error!(
                            two = two.len(),
                            one = one.len(),
                            "VICTORY_DIRTY_ONCE=check follow mismatch; using two-scan list"
                        );
                    }
                    two
                }
            };
            if c.is_empty() {
                if n > 0 {
                    self.follow_skipped.set(self.follow_skipped.get() + n);
                    #[cfg(target_os = "macos")]
                    frame_time::count(Metric::FollowSkip, n);
                }
                return;
            }
            let checked = c.len() as u64;
            let skipped = n.saturating_sub(checked);
            if skipped > 0 {
                self.follow_skipped.set(self.follow_skipped.get() + skipped);
                #[cfg(target_os = "macos")]
                frame_time::count(Metric::FollowSkip, skipped);
            }
            Some(c)
        } else {
            None
        };

        let mut walked: HashMap<(u64, u64), Option<u64>> = HashMap::new();
        let by_start: HashMap<u64, Rc<NativeHeap<B>>> =
            heaps.iter().map(|h| (h.start, h.clone())).collect();

        let check_one = |host: &Self,
                         heap: &Rc<NativeHeap<B>>,
                         index: usize,
                         addr: u64,
                         len: u64,
                         was: Option<u64>,
                         walked: &mut HashMap<(u64, u64), Option<u64>>| {
            host.follow_checked.set(host.follow_checked.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FollowCheck, 1);
            let now = match Self::alias_range(addr, len) {
                Some(range) => *walked
                    .entry(range)
                    .or_insert_with(|| host.alias_signature(addr, len)),
                None => None,
            };
            if now == was {
                return;
            }
            let handle = heap.start + index as u64 * Self::step(heap.kind);
            let result = host.mirror(handle);
            if let Ok(false) = result {
                host.set_title_view(heap, index, None);
            }
            static LARGE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            static SMALL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let logged = if len >= 16 << 20 { &LARGE } else { &SMALL };
            if logged.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                let sig = |s: Option<u64>| s.map(|s| format!("{s:#x}"));
                tracing::info!(index, addr = format!("{addr:#x}"), len, was = ?sig(was), now = ?sig(now), ?result, "a heap buffer view's title pages changed: mirrored again");
            }
        };

        if let Some(cands) = candidates {
            for (heap_start, index) in cands {
                let Some(heap) = by_start.get(&heap_start) else {
                    continue;
                };
                let Some(&(addr, len, was)) = heap.title_views.borrow().get(&index) else {
                    continue;
                };
                check_one(self, heap, index, addr, len, was, &mut walked);
            }
            return;
        }

        for heap in &heaps {
            let views: Vec<_> = heap.title_views.borrow().iter().map(|(i, v)| (i, *v)).collect();
            for (index, (addr, len, was)) in views {
                check_one(self, heap, index, addr, len, was, &mut walked);
            }
        }
    }

    /// Class bytes for `VICTORY_MEMORY_SUMMARY` (twins, depth attachments, descriptor heap and gap,
    /// host-owned buffers). Not title texture copies.
    pub(crate) fn memory_class_bytes(&self) -> MemoryClassBytes {
        const ENTRY: u64 = 24;
        let depth: u64 = self
            .depths
            .borrow()
            .values()
            .map(|(t, _)| self.backend.texture_bytes(t))
            .sum();
        let twin: u64 = self
            .twins
            .borrow()
            .values()
            .flatten()
            .map(|t| self.backend.texture_bytes(&t.depth))
            .sum();
        let own: u64 = self
            .own
            .borrow()
            .iter()
            .map(|(&(start, _), ob)| ob.stop.saturating_sub(start))
            .sum();
        let mut heap = 0u64;
        let mut heap_gap = 0u64;
        for h in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
            let metal = Self::resource_entries(h.count) as u64;
            heap += metal * ENTRY;
            // Gap title-used (+ RESERVED pairs) .. null views at HEAP_VIEWS-2.
            let used = (h.count + addr::RESERVED) as u64;
            let null_at = victory_shader::emit::HEAP_VIEWS as u64 - 2;
            if null_at > used {
                heap_gap += (null_at - used) * ENTRY;
            }
        }
        MemoryClassBytes {
            twin,
            depth,
            heap,
            heap_gap,
            own,
        }
    }

    /// Host-side counters for `VICTORY_MEMORY_SUMMARY`: mirror-cache entries, own-buffer MiB,
    /// dense descriptor entry pages.
    pub(crate) fn host_memory_counters(&self) -> (usize, u64, usize) {
        let mirror_cache_n = self.mirror_cache.borrow().len();
        let host_own_mib = self
            .own
            .borrow()
            .iter()
            .map(|(&(start, _), ob)| ob.stop.saturating_sub(start))
            .sum::<u64>()
            >> 20;
        let mut entry_pages = 0usize;
        for h in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
            entry_pages += h.mirrored.borrow().pages_made()
                + h.pending_mirror.borrow().pages_made()
                + h.title_views.borrow().pages_made()
                + h.spanned.borrow().pages_made()
                + h.twin_uavs.borrow().pages_made()
                + h.twin_srvs.borrow().pages_made()
                + h.depth_srvs.borrow().pages_made()
                + h.images.borrow().of.pages_made();
        }
        (mirror_cache_n, host_own_mib, entry_pages)
    }

    /// What the host keeps besides texture copies, for `VICTORY_TRACE_MEMORY`: buffers over pools
    /// (they wrap title memory: no memory of their own), span buffers and wraps of the title's
    /// own pages (aliases of title pages: no memory of their own either), the host's own buffers
    /// (committed and heap-placed resources: memory of their own), released pools still held for
    /// work in flight, depth textures and twins, Metal's whole count, and descriptor-heap
    /// asked-vs-allocated (title `NumDescriptors` vs Metal `HEAP_VIEWS` padding, #639). Span lines
    /// split title wraps (`pieces=0`) from Stitch remaps (one anonymous VM region per coalesced
    /// pool run).
    pub(crate) fn buffer_breakdown(&self) -> String {
        let mib = |b: u64| b >> 20;
        let pools = self.buffers.borrow().len();
        let tables = self.memory.mappings().1;
        let mapping_n = tables.len();
        let mut pool_lens: HashMap<usize, usize> = HashMap::new();
        for (_, _, p, _) in &tables {
            pool_lens.insert(p.id, p.len);
        }
        let pool_bytes: u64 = pool_lens.values().map(|&l| l as u64).sum();
        let spans = self.spans.borrow();
        let span_bytes: u64 = spans.keys().map(|&(_, size)| size as u64).sum();
        let stitch_spans = spans.values().filter(|s| s.pieces > 0).count();
        let stitch_pieces: u64 = spans.values().map(|s| s.pieces as u64).sum();
        let title_wrap_spans = spans.values().filter(|s| s.pieces == 0).count();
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
        // Title-asked descriptor slots vs Metal heap length (`resource_entries` pads to HEAP_VIEWS).
        const ENTRY: u64 = 24;
        let (mut heap_n, mut asked, mut metal_entries, mut entry_pages) = (0u64, 0u64, 0u64, 0usize);
        for h in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
            heap_n += 1;
            asked += h.count as u64;
            metal_entries += Self::resource_entries(h.count) as u64;
            entry_pages += h.mirrored.borrow().pages_made()
                + h.pending_mirror.borrow().pages_made()
                + h.title_views.borrow().pages_made()
                + h.spanned.borrow().pages_made()
                + h.twin_uavs.borrow().pages_made()
                + h.twin_srvs.borrow().pages_made()
                + h.depth_srvs.borrow().pages_made()
                + h.images.borrow().of.pages_made();
        }
        format!(
            "metal allocated {} MiB; title pools mapped {} ({} MiB, {mapping_n} mappings), wrapped {pools}; span buffers {} ({} MiB of title pages; {stitch_spans} stitched with {stitch_pieces} pieces, {title_wrap_spans} title wraps), replaced and kept {retired}; wraps of title pages {} ({} MiB); host buffers {} ({} MiB, {own_wrapped} wrapped); released pools held for work in flight {held_pools} in {} batches; depth textures {} ({} MiB), twins {} ({} MiB); resource heaps {heap_n}: title asked {} entries ({} MiB), Metal {} ({} MiB), dense entry pages {entry_pages}",
            mib(self.backend.allocated_bytes()),
            pool_lens.len(), mib(pool_bytes),
            spans.len(), mib(span_bytes),
            aliases.len(), mib(alias_bytes),
            own.len(), mib(own_bytes),
            held.len(),
            depths.len(), mib(depth_bytes),
            twins.values().flatten().count(), mib(twin_bytes),
            asked, mib(asked * ENTRY),
            metal_entries, mib(metal_entries * ENTRY),
        )
    }

    /// Crash diagnostics for one address: pool membership and buffer views that cover it.
    pub fn describe(&self, at: u64) -> String {
        let pool = if self.memory.resolve(at, 1).is_some() {
            "in a pool"
        } else {
            "in no pool"
        };
        let mut over = Vec::new();
        for h in self.heaps.borrow().iter() {
            for (i, &(a, n, _)) in h.title_views.borrow().iter() {
                if at >= a && at < a.saturating_add(n) {
                    over.push(format!("heap {:#x}[{i}] {a:#x}+{n:#x}", h.start));
                    if over.len() == 8 {
                        break;
                    }
                }
            }
            if over.len() == 8 {
                break;
            }
        }
        format!("{pool}, {} buffer views over it {}", over.len(), over.join(", "))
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
    fn pool_buffer(&self, id: usize, base: usize, len: usize) -> Result<Rc<B::Buffer>, String> {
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
        if defer_own_buffer()
            && let Some(OwnBuffer { stop, wrap: Some(OwnWrap { buf, released, guard }) }) = old
        {
            #[cfg(not(target_os = "macos"))]
            let _ = stop;
            drop(buf);
            let mark = self.backend.work_mark();
            #[cfg(target_os = "macos")]
            self.retarget_held_waits(&released, mark);
            self.pending_own.borrow_mut().push(PendingOwnWrap {
                #[cfg(target_os = "macos")]
                start: addr,
                #[cfg(target_os = "macos")]
                stop,
                released,
                mark,
                _guard: guard,
            });
        }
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
            for index in indices {
                // A cleared entry's stamp may be the one a covered key was given.
                heap.mirrored.borrow_mut().remove(&index);
                heap.pending_mirror.borrow_mut().remove(&index);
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
        use crate::descriptor::View;
        if index >= heap.count {
            return None;
        }
        let handle = heap.start + index as u64 * Self::step(heap.kind);
        let record = title_record(self, heap, handle);
        match crate::descriptor::view_record(record)? {
            View::Shader(r, _) => texture_info_of(r).map(|_| (r, None)),
            View::Placed(false, res, d) if res[0] > 1 => {
                let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                Some((super::textures::placed_key(address, &res), Some((address, res))))
            }
            _ => None,
        }
    }

    /// The title's 12-byte record in entry `index` of `heap` (`[0; 12]` when past the heap).
    #[cfg(target_os = "macos")]
    pub(crate) fn entry_record(&self, heap: &NativeHeap<B>, index: usize) -> [u8; 12] {
        if index >= heap.count {
            return [0; 12];
        }
        let handle = heap.start + index as u64 * Self::step(heap.kind);
        title_record(self, heap, handle)
    }

    /// Whether the mirror of entry `index` of `heap` was made from `record` and texture `key` at `version`.
    #[cfg(target_os = "macos")]
    pub(crate) fn mirror_carries(&self, heap: &NativeHeap<B>, index: usize, record: &[u8; 12], key: usize, version: u64) -> bool {
        heap.mirrored.borrow().get(&index).is_some_and(|st| st.record == *record && st.resources == Some((key, version)))
    }

    /// Live slots `sync_heaps` may touch: already mirrored, pending, or followed title views.
    #[cfg(target_os = "macos")]
    fn live_sync_ranges(heap: &NativeHeap<B>) -> Vec<(usize, usize)> {
        let mut indices = Vec::new();
        for (i, _) in heap.mirrored.borrow().iter() {
            if i < heap.count {
                indices.push(i);
            }
        }
        for (i, _) in heap.pending_mirror.borrow().iter() {
            if i < heap.count {
                indices.push(i);
            }
        }
        for (i, _) in heap.title_views.borrow().iter() {
            if i < heap.count {
                indices.push(i);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        indices_to_ranges(&indices)
    }

    /// Writes entry `index` of `heap` again from the title's record there when the stamp is
    /// missing or record/deps changed. Ahead/sync must not force-remirror a current stamp.
    #[cfg(target_os = "macos")]
    pub(crate) fn mirror_index(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        if index >= heap.count {
            return false;
        }
        let handle = heap.start + index as u64 * Self::step(heap.kind);
        let record = title_record(self, heap, handle);
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        if self.mirror_current(heap, index, record, memory, epoch) {
            return true;
        }
        if heap.pending_mirror.borrow().get(&index) == Some(&(record, memory, epoch)) {
            return false;
        }
        self.mirror(handle).is_ok_and(|done| done)
    }

    /// Johnny `sync_heaps`: mirror dirty (or leftover) live descriptor slots once before remirror.
    /// `ran` ends an ahead round early; unfinished ranges are left for the next sync.
    #[cfg(target_os = "macos")]
    pub(crate) fn sync_heaps(&self, ran: Option<&dyn Fn() -> bool>) {
        if !super::heap_mirror::enabled() {
            return;
        }
        let left = super::heap_mirror::take_left();
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        let page = victory_platform::mem::page_size();
        let dirty = if super::change_proportional::dirty_only_ok() {
            super::change_proportional::sorted_dirty_pages()
        } else {
            Vec::new()
        };
        let mut changed = 0usize;
        for heap in &heaps {
            let step = Self::step(heap.kind) as usize;
            if step == 0 || heap.count == 0 {
                continue;
            }
            let left_here: Vec<(usize, usize)> = left
                .iter()
                .filter(|l| l.heap_start == heap.start)
                .map(|l| (l.first.min(heap.count), l.end.min(heap.count)))
                .filter(|(a, b)| a < b)
                .collect();
            let live = Self::live_sync_ranges(heap);
            let ranges = sync_heap_visit_ranges(
                heap.start,
                heap.count,
                step,
                page,
                &dirty,
                &left_here,
                &live,
            );
            if ranges.is_empty() {
                continue;
            }
            for &(mut first, end) in &ranges {
                while first < end {
                    if ran.is_some_and(|r| r()) {
                        super::heap_mirror::leave(heap.start, first, end);
                        for &(a, b) in ranges.iter().skip_while(|&&(a, _)| a < end).skip(1) {
                            super::heap_mirror::leave(heap.start, a, b);
                        }
                        super::heap_mirror::cut();
                        super::heap_mirror::changed(changed);
                        return;
                    }
                    if self.mirror_index(heap, first) {
                        changed += 1;
                    }
                    first += 1;
                }
            }
        }
        super::heap_mirror::changed(changed);
    }

    /// Johnny `sync_heaps_ahead` while GPU / submit work runs.
    #[cfg(target_os = "macos")]
    pub(crate) fn sync_heaps_ahead(&self, ran: &dyn Fn() -> bool) {
        if !super::heap_mirror::ahead_on() {
            return;
        }
        let _round = super::heap_mirror::Round::start();
        self.sync_heaps(Some(ran));
    }

    /// Replaces `key`'s host texture and dropped mip range (for example when unmapped fine mips
    /// become mapped), re-mirroring every heap entry currently showing `key`.
    pub fn upgrade_texture(&self, key: usize, texture: &Rc<B::Texture>, dropped: usize, host_mips: usize) {
        self.set_dropped_levels(key, dropped, host_mips);
        self.register_texture(key, texture);
        let mut handles = Vec::new();
        for heap in self.heaps.borrow().iter() {
            let step = Self::step(heap.kind);
            for index in heap.take_entries(key) {
                heap.shows(index, None);
                heap.shows_own(index, None);
                handles.push(heap.start + (index as u64 * step));
            }
        }
        for handle in handles {
            let _ = self.mirror(handle);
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
        self.twins.borrow_mut().remove(&key);
        self.clearable.borrow_mut().remove(&key);
        // The entries cleared when the texture last at this address was released are checked
        // again: the record the title writes for the new one may equal the old one's.
        for heap in self.heaps.borrow().iter() {
            for index in heap.take_gone(key) {
                heap.mirrored.borrow_mut().remove(&index);
                heap.pending_mirror.borrow_mut().remove(&index);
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
            pairs: Default::default(),
            table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            mirrored: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            pending_mirror: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            title_views: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            images: RefCell::new(super::list::Shown::new(count, self.dense_entries)),
            own_buffers: RefCell::new(super::list::OwnShown::new(count, self.dense_entries)),
            spanned: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            unmapped: Default::default(),
            twin_uavs: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            twin_srvs: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            depth_srvs: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            used: Default::default(),
            typed_pending: Default::default(),
            records: Cell::new(super::list::Records::Title(None)),
        });
        self.heaps.borrow_mut().push(heap.clone());
        #[cfg(target_os = "macos")]
        super::store_sites::adopt(start, count, kind == HeapKind::Resource);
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
        let entries = count + addr::RESERVED;
        if addr::fits(count) {
            entries.max(victory_shader::emit::HEAP_VIEWS as usize)
        } else {
            entries
        }
    }

    /// Writes the null raw buffer views a translated shader reads in place of a heap entry that
    /// holds no buffer view (`victory_shader::emit`, "Buffer views at computed heap indices"):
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
        let at = victory_shader::emit::NULL_BUFFER_VIEW as usize;
        for index in [at - 1, at] {
            self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
        }
        // Offer the unused middle (title count..null views) back; null slots stay mapped.
        self.backend.free_descriptor_gap(&heap.heap, heap.count + addr::RESERVED);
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

    /// The title released the heap whose descriptors start at `start`.
    pub fn drop_heap(&self, start: u64) {
        #[cfg(target_os = "macos")]
        super::store_sites::let_go(start);
        self.clean_tables.invalidate(start, 0, usize::MAX);
        self.persistent_tables.invalidate(start, 0, usize::MAX);
        // Lists recorded earlier may still bind it: its memory is the title's to free now.
        self.heaps.borrow_mut().retain(|h| {
            if h.start == start {
                h.records.set(super::list::Records::Released);
                let n = h.title_views.borrow().iter().count() as u64;
                self.title_view_n.set(self.title_view_n.get().saturating_sub(n));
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
        self.twins.borrow_mut().remove(&key);
        self.clearable.borrow_mut().remove(&key);
    }

    fn resources_changed(&self, key: usize) {
        let epoch = self.resources_epoch.get().checked_add(1).expect("resource version overflow");
        self.resources_epoch.set(epoch);
        let mut versions = self.resource_versions.borrow_mut();
        if self.resources.borrow().contains_key(&key) {
            versions.insert(key, epoch);
        } else {
            versions.remove(&key);
        }
    }

    pub(crate) fn resource_version(&self, key: usize) -> u64 {
        self.resource_versions.borrow().get(&key).copied().unwrap_or(0)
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
        MirrorStamp {
            record,
            memory,
            fixed_null: false,
            resources: key.map(|key| (key, self.resource_version(key))),
            epoch: Cell::new(epoch),
        }
    }

    /// Fast path shared by device writes and table checks. Keep the pool generation for every
    /// kind except fixed null buffers, including placed images: glue resolves their backing
    /// memory through the pool table.
    fn mirror_current(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        let mirrored = heap.mirrored.borrow();
        let Some(stamp) = mirrored.get(&index) else { return false };
        if stamp.record != record {
            return false;
        }
        self.stamp_current(stamp, memory, epoch)
    }

    fn stamp_current(&self, stamp: &MirrorStamp, memory: u64, epoch: u64) -> bool {
        if stamp.fixed_null {
            return true;
        }
        if stamp.memory != memory {
            return false;
        }
        if stamp.epoch.get() == epoch {
            return true;
        }
        if let Some((key, version)) = stamp.resources
            && self.resource_version(key) == version
        {
            stamp.epoch.set(epoch);
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::StampRevalidated, 1); }
            return true;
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
        self.twins.borrow_mut().remove(&key);
        self.clearable.borrow_mut().remove(&key);
        if buffer {
            if defer_own_buffer() {
                for heap in self.heaps.borrow().iter() {
                    let entries = heap.take_own_entries(key);
                    if entries.is_empty() {
                        continue;
                    }
                    for index in entries {
                        heap.mirrored.borrow_mut().remove(&index);
                        heap.pending_mirror.borrow_mut().remove(&index);
                        heap.title_views.borrow_mut().remove(&index);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        self.clean_tables.invalidate(heap.start, index, index + 1);
                        self.backend.clear_entry(&heap.heap, index);
                        self.cleared.set(self.cleared.get() + 1);
                    }
                    self.backend.flush_heap(&heap.heap);
                }
                if let Some((start, stop, wrap)) = retired_own {
                    #[cfg(not(target_os = "macos"))]
                    let _ = (start, stop);
                    let OwnWrap { buf, released, guard } = wrap;
                    drop(buf);
                    let mark = self.backend.work_mark();
                    #[cfg(target_os = "macos")]
                    self.retarget_held_waits(&released, mark);
                    self.pending_own.borrow_mut().push(PendingOwnWrap {
                        #[cfg(target_os = "macos")]
                        start,
                        #[cfg(target_os = "macos")]
                        stop,
                        released,
                        mark,
                        _guard: guard,
                    });
                    self.refresh_pending_own();
                }
            }
            return;
        }
        if !texture {
            return;
        }
        for heap in self.heaps.borrow().iter() {
            for index in heap.take_entries(key) {
                if remirror {
                    heap.mirrored.borrow_mut().remove(&index);
                    heap.pending_mirror.borrow_mut().remove(&index);
                }
                heap.typed_pending.borrow_mut().set(index, false, false);
                self.backend.clear_entry(&heap.heap, index);
                self.cleared.set(self.cleared.get() + 1);
            }
        }
    }

    /// Reclaims backend objects whose GPU work has completed and prunes released `own_buffer`
    /// wraps once both their work mark has landed and the backend has dropped the buffer.
    #[cfg(test)]
    pub(crate) fn refresh_pending_own_for_test(&self) {
        self.refresh_pending_own();
        #[cfg(target_os = "macos")]
        let _ = self.take_ready_memory();
    }

    fn refresh_pending_own(&self) {
        if !defer_own_buffer() {
            return;
        }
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
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn defer_or_return_memory(
        &self,
        raw: crate::resource::RawMemory,
    ) -> Option<crate::resource::RawMemory> {
        self.defer_or_return_memory_for(raw, false)
    }

    /// Like [`Self::defer_or_return_memory`], and when `hold_pool` also waits for the work mark
    /// if `raw`'s pages lie in mapped pool memory (`VICTORY_HOLD_UNTIL_FENCE`, #863).
    #[cfg(target_os = "macos")]
    pub(crate) fn defer_or_return_memory_for(
        &self,
        raw: crate::resource::RawMemory,
        hold_pool: bool,
    ) -> Option<crate::resource::RawMemory> {
        self.refresh_pending_own();
        let mem_start = raw.address();
        let mem_end = mem_start.saturating_add(raw.len());
        let mut waits = Vec::new();
        // Live wraps carry the GPU mark now (not None): release may flip `released` before
        // in-flight work that still names the range finishes; mark-less waits would free early.
        let mark_now = self.backend.work_mark();
        for (&(start, _), entry) in self.own.borrow().iter() {
            if mem_start < entry.stop
                && start < mem_end
                && let Some(wrap) = &entry.wrap
            {
                waits.push((wrap.released.clone(), mark_now));
            }
        }
        for w in self.pending_own.borrow().iter() {
            if mem_start < w.stop && w.start < mem_end {
                waits.push((w.released.clone(), w.mark));
            }
        }
        let pool_mark = if hold_pool && self.memory.any_mapped(mem_start, raw.len()) {
            self.backend.work_mark()
        } else {
            None
        };
        let entry = HeldMemory {
            memory: raw,
            waits,
            pool_mark,
        };
        if entry.is_ready(|m| self.backend.work_done(m)) {
            return Some(entry.memory);
        }
        self.held_memory.borrow_mut().0.push(entry);
        None
    }

    /// When a live wrap moves to `pending_own`, refresh HeldMemory waits that still name it so
    /// they use the release-time GPU mark (s157: snapshot-at-drop can predate later submits).
    #[cfg(target_os = "macos")]
    fn retarget_held_waits(&self, released: &Arc<AtomicBool>, mark: Option<u64>) {
        for held in self.held_memory.borrow_mut().0.iter_mut() {
            for (rel, m) in held.waits.iter_mut() {
                if Arc::ptr_eq(rel, released) {
                    *m = mark;
                }
            }
        }
    }

    /// GPU marks on held Memory::drop waits (s157 / s163).
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn held_wait_marks_for_test(&self) -> Vec<Option<u64>> {
        self.held_memory
            .borrow()
            .0
            .iter()
            .flat_map(|h| h.waits.iter().map(|(_, m)| *m))
            .collect()
    }

    /// Count of `HeldMemory` entries waiting for wrap and/or pool marks (tests).
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn held_memory_count_for_test(&self) -> usize {
        self.held_memory.borrow().0.len()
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
            if entry.is_ready(|m| self.backend.work_done(m)) {
                ready.push(entry.memory);
            } else {
                keep.push(entry);
            }
        }
        held.0 = keep;
        ready
    }

    /// What the host noted of texture `key`, which is gone for good (the next object at its
    /// address starts afresh).
    fn forget_marks(&self, key: usize) {
        self.evicted.borrow_mut().remove(&key);
        self.covered.borrow_mut().remove(&key);
        self.unordered.borrow_mut().remove(&key);
    }

    /// Gives up the host texture of `key` under the texture budget: as [`Self::release_resource`]
    /// but cleared entries lose their stamps too, so an unchanged record asks for the texture
    /// again ([`Self::take_wanted`]). Backend clears retire their allocations through the heap's
    /// existing residency reconciliation; they do not edit a residency set directly.
    pub(crate) fn evict_texture(&self, key: usize) {
        self.release_resource_inner(key, true);
        self.evicted.borrow_mut().insert(key);
    }

    /// A later placement owns this copy's memory. Keep its records null, including copies of
    /// them into other entries, until an explicit title placement authorizes another copy.
    pub(crate) fn cover_texture(&self, key: usize) {
        self.release_resource_inner(key, true);
        self.covered.borrow_mut().insert(key);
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

    /// Whether an entry ever showed texture `key` for unordered access.
    pub(crate) fn ever_unordered(&self, key: usize) -> bool {
        self.unordered.borrow().contains(&key)
    }

    /// Whether a heap entry shows texture `key` (shaders index heaps themselves, so a texture an
    /// entry shows counts as used), or ever showed it for unordered access.
    pub(crate) fn texture_in_use(&self, key: usize) -> bool {
        self.unordered.borrow().contains(&key) || self.heaps.borrow().iter().any(|h| h.shows_texture(key))
    }

    /// For `VICTORY_TRACE_STALE`: how many heap entries show a texture, and of those the ones
    /// written for another version of their key than the one registered now (the key was
    /// forgotten, or its texture made again, and nothing wrote the entry since: it still shows
    /// the old host texture), counted by key and the version their stamp names.
    pub(crate) fn stale_entries(&self) -> (usize, HashMap<(usize, u64), u32>) {
        let (mut shown, mut stale) = (0, HashMap::new());
        for heap in self.heaps.borrow().iter() {
            let mirrored = heap.mirrored.borrow();
            for (index, key) in heap.shown_entries() {
                shown += 1;
                let version = match mirrored.get(&index).and_then(|s| s.resources) {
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
    /// (`VICTORY_TRACE_HEAP_SET`): `[all, idle, never]`, each `(textures, texture bytes, buffers,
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
    /// Whether heap entry `handle` currently has a mirrored backend view.
    pub(crate) fn is_mirrored(&self, handle: u64) -> bool {
        self.heaps.borrow().iter().any(|h| {
            handle
                .checked_sub(h.start)
                .map(|at| (at / Self::step(h.kind)) as usize)
                .is_some_and(|idx| idx < h.count && h.mirrored.borrow().contains_key(&idx))
        })
    }

    pub fn mirror(&self, handle: u64) -> Result<bool, String> {
        #[cfg(target_os = "macos")]
        if victory_metal::gfx::device_failed() {
            return Ok(false);
        }
        #[cfg(target_os = "macos")]
        let _mirror = self.trace_mirrors.then(|| Timer::counted(Metric::Mirror, Metric::Mirrors));
        let Some((heap, index)) = self.heap_at(handle) else { return Ok(false) };
        self.clean_tables.invalidate(heap.start, index, index + 1);
        // Capture before resolving; a concurrent mapping change cannot certify old memory.
        let record = title_record(self, &heap, handle);
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        if self.mirror_current(&heap, index, record, memory, epoch) {
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::MirrorSame, 1); }
            return Ok(true);
        }
        if self.quick_mirrors(&heap) {
            let quick = {
                let resources = self.resources.borrow();
                // The view table's lock is held for the decode alone, never across a write.
                let views = crate::descriptor::view_records();
                Self::classify(views.get(record), &resources)
            };
            if let Some(done) = self.mirror_quick(&heap, index, record, quick, memory, epoch) {
                return done;
            }
        }
        self.mirror_record(&heap, index, record, memory, epoch)
    }

    /// What the host noted of entry `index` beyond its backend entry, which a new record there
    /// replaces: the first step of every mirror, quick or general.
    fn forget_entry(heap: &NativeHeap<B>, index: usize) {
        heap.mirrored.borrow_mut().remove(&index);
        Self::forget_views(heap, index);
    }

    /// [`Self::forget_entry`] without the stamp.
    fn forget_views(heap: &NativeHeap<B>, index: usize) {
        heap.spanned.borrow_mut().remove(&index);
        {
            let mut unmapped = heap.unmapped.borrow_mut();
            if !unmapped.is_empty() { unmapped.remove(&index); }
        }
        heap.twin_uavs.borrow_mut().remove(&index);
        heap.twin_srvs.borrow_mut().remove(&index);
        heap.depth_srvs.borrow_mut().remove(&index);
    }

    /// Whether `heap`'s descriptor records can be read with plain loads now: memory the heap
    /// object owns while the title holds the heap, or title memory the kernel reported readable
    /// over the heap's whole range in this preparation scope (one query a heap and scope instead
    /// of a kernel read a table). Otherwise records are read through the kernel, which cannot
    /// fault.
    ///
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

    /// Collect remirror slots under a leaf pin when `VICTORY_MAPPED_READ` is on.
    /// Pin drops before return (no locks/waits while pinned).
    fn remirror_load_slots_pinned(
        &self,
        heap: &NativeHeap<B>,
        at: usize,
        end: usize,
        step: usize,
    ) -> Option<Vec<[u8; super::inplace_entries::SLOT]>> {
        if !super::mapped_read::wanted() || end <= at {
            return None;
        }
        let start = (heap.start.saturating_add((at * step) as u64)) as usize;
        let len = (end - at).checked_mul(step)?;
        super::mapped_read::with_pinned_title(&self.memory, start, len, || {
            (at..end)
                .map(|index| {
                    let handle = heap.start + (index * step) as u64;
                    // SAFETY: pin covers [at, end).
                    unsafe { super::inplace_entries::load_slot(handle) }
                })
                .collect()
        })
    }

    fn remirror_title_loads_ok(
        &self,
        heap: &NativeHeap<B>,
        pinned: bool,
    ) -> bool {
        use super::list::Records;
        if pinned {
            return true;
        }
        if super::mapped_read::wanted() {
            // Title-backed: never in-place without pin. Owned heaps are not xmem-unmapped VAs.
            matches!(heap.records.get(), Records::Owned)
                && self.record_loads
                && self.dense_entries
        } else {
            self.records_readable(heap)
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
        resources: &HashMap<usize, Res<Rc<B::Texture>>>,
    ) -> Quick {
        let view = match view {
            Ok(view) => view,
            Err(e) => return Quick::Nothing { kind: Nothing::of(e), words: Some(([0; 4], 0)) },
        };
        match decode(view, resources) {
            // Its address words may be a texture's, read from the title's object: left to
            // `mirror_quick`, outside the lock.
            None => Quick::Nothing { kind: Nothing::undecoded(view, resources), words: None },
            Some(Decoded::Buffer { addr, size }) if addr != 0 && typed_buffer(view, resources).is_none() => {
                let words = Some((
                    super::descriptors::buffer_words(view, resources).unwrap_or([0; 4]),
                    super::descriptors::stride_word(view, resources),
                ));
                use crate::descriptor::View;
                // As `stamp_of`: a view of a buffer object follows that object's version.
                let key = match view {
                    View::Shader(r, _) | View::Unordered(r, 0, _) => Some(*r),
                    _ => None,
                };
                Quick::Buffer { addr, size, key, constant: matches!(view, View::Constant(..)), words }
            }
            Some(_) => Quick::General,
        }
    }

    /// Shared with the ordered path. Stamps, pending attempts, and view records use the
    /// same comparison and classification in both modes.
    fn classify_changes(
        &self,
        heap: &NativeHeap<B>,
        span: Range<usize>,
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        record_of: impl Fn(usize) -> [u8; 12],
    ) {
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let resources = self.resources.borrow();
        let mut views = None;
        let mut stamps = mirrored.cursor();
        for index in span {
            let record = record_of(index);
            let current = match stamps.get(index) {
                Some(stamp) => {
                    same_record(&stamp.record, &record)
                        && self.stamp_current(stamp, dependencies.memory, dependencies.resources)
                }
                None => same_record(&record, &[0; 12]),
            };
            if !current
                && pending.get(&index)
                    != Some(&(record, dependencies.memory, dependencies.resources))
            {
                let views = views.get_or_insert_with(crate::descriptor::view_records);
                quick.push((index, record, Self::classify(views.get(record), &resources)));
            }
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
        let tables = |words: Option<([u32; 4], u32)>| {
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            if addresses.is_none() && strides.is_none() { return; }
            let (address, stride) = words.unwrap_or_else(|| {
                let view = crate::descriptor::view_record(record);
                (self.address_words(view.as_ref()), self.stride_word(view.as_ref()))
            });
            if let Some(pages) = &*addresses { pages.write_at(4 * index, &address); }
            // No texture view takes this path: no minimum LOD clamp.
            if let Some(pages) = &*strides { Self::write_stride_words(pages, index, stride, 0); }
        };
        match quick {
            Quick::General => None,
            Quick::Nothing { kind, words } => {
                // A snapshot of the record replays in the general path (a view whose resource
                // the title is still releasing).
                if self.cache_mirrors && self.mirror_cache.borrow().contains_key(&record) { return None; }
                Self::forget_entry(heap, index);
                tables(words);
                self.count_quick(record, Some(kind), false);
                Some(Ok(false))
            }
            Quick::Buffer { addr, size, key, constant, words } => {
                self.forget_released();
                let (buf, ptr, sig) = self.resolve_pool_followed(addr, u64::from(size)).ok().flatten()?;
                // The stamp is replaced below: nothing between here and there can fail.
                Self::forget_views(heap, index);
                tables(words);
                // Followed as the general path follows a view one pool run holds.
                self.set_title_view(
                    heap,
                    index,
                    sig.map(|sig| (addr, u64::from(size), Some(sig))),
                );
                write(BufferEntry { index, buffer: buf, address: ptr, size });
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
                heap.shows_own(index, None);
                heap.mark_mirrored(index, MirrorStamp {
                    record,
                    memory,
                    fixed_null: false,
                    resources: key.map(|key| (key, self.resource_version(key))),
                    epoch: Cell::new(epoch),
                });
                self.count_quick(record, None, constant);
                self.publish_inplace(heap, index, record, None);
                Some(Ok(true))
            }
        }
    }

    /// Write finished Metal words into the title slot. Classic VIEW_TAG left = per-slot fallback.
    fn publish_inplace(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        kind: Option<super::inplace_entries::Published>,
    ) {
        use super::inplace_entries::{self, Fallback};
        if !inplace_entries::wanted() {
            return;
        }
        if heap.kind == HeapKind::Sampler {
            inplace_entries::note_fallback(Fallback::Sampler);
            return;
        }
        let record = {
            let tag = u32::from_le_bytes(record[..4].try_into().expect("4"));
            if tag == crate::descriptor::VIEW_TAG {
                record
            } else {
                inplace_entries::record_from_slot(&inplace_entries::read_slot(
                    heap.start + index as u64 * Self::step(heap.kind),
                ))
            }
        };
        let tag = u32::from_le_bytes(record[..4].try_into().expect("4"));
        if tag != crate::descriptor::VIEW_TAG {
            inplace_entries::note_fallback(Fallback::Other);
            return;
        }
        let view_i = u32::from_le_bytes(record[4..8].try_into().expect("4"));
        let generation = u32::from_le_bytes(record[8..12].try_into().expect("4"));
        if generation == 0 {
            inplace_entries::note_fallback(Fallback::Other);
            return;
        }
        if heap.typed_pending.borrow().contains(index) {
            inplace_entries::note_fallback(Fallback::TypedPending);
            return;
        }
        let Some(words) = self.backend.argument_words(&heap.heap, index) else {
            inplace_entries::note_fallback(Fallback::Other);
            return;
        };
        let published = kind.unwrap_or_else(|| inplace_entries::classify_words(words));
        let desc = self.backend.capture_descriptor(&heap.heap, index);
        let resources = heap
            .mirrored
            .borrow()
            .get(&index)
            .and_then(|s| s.resources);
        let classic = inplace_entries::classic_record(view_i, generation);
        self.inplace_keeps.borrow_mut().insert(
            (view_i, generation),
            InplaceKeep {
                desc,
                resources,
                record: classic,
            },
        );
        let handle = heap.start + index as u64 * Self::step(heap.kind);
        // SAFETY: `handle` is the live title slot this mirror just wrote.
        unsafe {
            inplace_entries::write_slot(handle, words, view_i, generation, published);
        }
    }

    fn clear_inplace_keeps_if_memory_moved(&self) {
        if !super::inplace_entries::wanted() {
            return;
        }
        let memory_gen = self.memory.generation();
        if self.inplace_memory.get() != memory_gen {
            self.inplace_keeps.borrow_mut().clear();
            self.inplace_memory.set(memory_gen);
        }
    }

    /// Keep usable only while its stamped resource version still matches (s171).
    fn inplace_keep_fresh(&self, keep: &InplaceKeep<B::Descriptor>) -> bool {
        match keep.resources {
            Some((key, version)) => self.resource_version(key) == version,
            None => true,
        }
    }

    /// Lookup-free strided apply for one inplace title slot. `None` → caller falls back.
    fn apply_inplace_slot(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        slot: &[u8],
        memory: u64,
        epoch: u64,
    ) -> Option<()> {
        let words = super::inplace_entries::entry_words(slot)?;
        let (view_i, generation) = super::inplace_entries::slot_tag(slot)?;
        let keep = self.inplace_keeps.borrow().get(&(view_i, generation)).and_then(|k| {
            if !self.inplace_keep_fresh(k) {
                return None;
            }
            Some((
                self.backend.descriptor_with_words(&k.desc, words),
                k.resources,
                k.record,
            ))
        });
        let Some((desc, resources, record)) = keep else {
            super::inplace_entries::note_fallback(super::inplace_entries::Fallback::Stale);
            return None;
        };
        self.backend.write_descriptor(&heap.heap, index, &desc);
        heap.mark_mirrored(
            index,
            MirrorStamp {
                record,
                memory,
                fixed_null: words[2] == 0,
                resources,
                epoch: Cell::new(epoch),
            },
        );
        heap.pending_mirror.borrow_mut().remove(&index);
        super::inplace_entries::note_strided(1);
        Some(())
    }

    /// Shadow inplace apply (no live heap write): what `apply_inplace_slot` would produce.
    fn shadow_inplace_words(&self, slot: &[u8]) -> Option<[u64; 3]> {
        let words = super::inplace_entries::entry_words(slot)?;
        let key = super::inplace_entries::slot_tag(slot)?;
        let keeps = self.inplace_keeps.borrow();
        let keep = keeps.get(&key)?;
        if !self.inplace_keep_fresh(keep) {
            return None;
        }
        let shadow = self.backend.descriptor_with_words(&keep.desc, words);
        Some(self.backend.descriptor_words(&shadow))
    }

    /// After classic remirror: shadow-apply inplace and panic if words differ.
    fn inplace_check_slot(&self, heap: &NativeHeap<B>, index: usize, slot: &[u8]) {
        if !super::inplace_entries::checking() {
            return;
        }
        let Some(shadow) = self.shadow_inplace_words(slot) else {
            return;
        };
        let Some(classic) = self.backend.argument_words(&heap.heap, index) else {
            return;
        };
        let ok = shadow == classic;
        if !ok {
            super::inplace_entries::note_compare(false);
            panic!(
                "inplace entries check: shadow apply {shadow:?} != classic remirror {classic:?} (heap {:#x} index {index})",
                heap.start
            );
        }
        super::inplace_entries::note_compare(true);
    }

    /// The decode-cache miss counters of one quick mirror, as the general path counts them.
    fn count_quick(&self, record: [u8; 12], nothing: Option<Nothing>, constant: bool) {
        #[cfg(test)]
        self.quick_mirrored.set(self.quick_mirrored.get() + 1);
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            use mirror_cache::Miss;
            let reason = if !self.cache_mirrors { Miss::Disabled } else {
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

    /// Both callers have already checked the slot's stamp; table scans also supply its bytes.
    fn mirror_record(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> Result<bool, String> {
        Self::forget_entry(heap, index);
        let miss = match self.cached_mirror(heap, index, record, memory, epoch) {
            Ok(()) => {
                self.publish_inplace(heap, index, record, None);
                return Ok(true);
            }
            Err(reason) => reason,
        };
        let (view, nothing) = match crate::descriptor::view_records().get(record) {
            Ok(view) => (Some(view.clone()), Nothing::Unknown),
            Err(e) => (None, Nothing::of(e)),
        };
        if heap.kind == HeapKind::Resource
            && let Some(addresses) = &*heap.addresses.borrow()
        {
            addresses.write_at(4 * index, &self.address_words(view.as_ref()));
        }
        if heap.kind == HeapKind::Resource
            && let Some(strides) = &*heap.strides.borrow()
        {
            self.write_strides(strides, index, view.as_ref());
        }
        let Some(view) = view else {
            let _miss = self.miss_counter(miss, None, None, nothing);
            return Ok(false);
        };
        let mut stamp = self.stamp_of(record, memory, epoch, &view);
        let resources = self.resources.borrow();
        let decoded = decode(&view, &resources);
        let nothing = Nothing::undecoded(&view, &resources);
        // Plain buffer views are just a pool lookup and entry words. Only views that may
        // need an expensive texture-buffer promotion retain decoded backend snapshots.
        let mut cacheable = !self.fast_buffers
            || !matches!(&decoded, Some(Decoded::Buffer { addr, .. }) if *addr != 0)
            || typed_buffer(&view, &resources).is_some();
        let miss = self.miss_counter(miss, decoded.as_ref(), Some(&view), nothing);
        let Some(decoded) = decoded else {
            if super::inplace_entries::wanted() {
                super::inplace_entries::note_fallback(super::inplace_entries::Fallback::Empty);
            }
            return Ok(false);
        };
        if !matches!(decoded, Decoded::Buffer { .. }) {
            self.set_title_view(heap, index, None);
        }
        let mut published_kind = None;
        match decoded {
            // A buffer view of address 0 (what D3D12 writes for a null view): the null view, and
            // mirrored like any other entry, whatever its size. Nothing is ever mapped at 0 here
            // (title addresses are this process's, and `apps/victory/build.rs` keeps page 0 as
            // `__PAGEZERO`), and no buffer object is at 0 (a resource at address 0 is refused), so
            // neither a pool nor a wrap of the title's pages can ever hold it. Taken for memory in
            // no pool, it was tried again after every change to the pool table, which world
            // streaming makes all the time. Not a view whose title pages are followed either.
            Decoded::Buffer { addr: 0, .. } => {
                published_kind = Some(super::inplace_entries::Published::Null);
                stamp.fixed_null = matches!(view, crate::descriptor::View::Constant(..) | crate::descriptor::View::Placed(..));
                self.set_title_view(heap, index, None);
                let null = self.null_view()?;
                self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
                // No typed view over the null view: one pending from the entry's last record goes.
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
                heap.shows_own(index, None);
            }
            Decoded::Buffer { addr, size } => {
                // Resolve through pool pointers (including stitched spans) first, as on the
                // pre-merge host: a title VA in the pool table need not be mapped in this
                // process. Only a range the span contract cannot serve tries a direct wrap.
                // Keep the wrap's own signature instead of walking again to infer its origin.
                let alias = || self.title_alias(addr, u64::from(size)).map(|(b, p, sig)| (b, p, None, None, Some(sig)));
                let found = self.resolve_view(addr, u64::from(size)).map(|(b, p, span, own)| (b, p, span, own, None));
                let (buf, ptr, own_key) = match found.map_or_else(|e| alias().ok_or(e), Ok) {
                    Ok((buf, ptr, span, own_key, wrapped)) => {
                        if own_key.is_some() {
                            // Short-lived host-memory wraps must never be retained in `mirror_cache`.
                            cacheable = false;
                        } else {
                            cacheable |= span.is_some() || wrapped.is_some();
                        }
                        if let Some(span) = span {
                            heap.spanned.borrow_mut().insert(index, span);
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
                        });
                        self.set_title_view(
                            heap,
                            index,
                            sig.map(|sig| (addr, u64::from(size), Some(sig))),
                        );
                        (buf, ptr, own_key)
                    }
                    Err(e) => {
                        // Tried again when the title maps memory (a null record is not a view).
                        let mut unmapped = heap.unmapped.borrow_mut();
                        if addr != 0 && size != 0 && unmapped.len() < UNMAPPED_ENTRIES {
                            unmapped.insert(index);
                        }
                        drop(unmapped);
                        // Tried again once the pages under it change: a gap the title maps
                        // later, say ([`Self::follow_title_pages`]).
                        if addr != 0 && size != 0 {
                            let sig = self.alias_signature(addr, u64::from(size));
                            self.set_title_view(heap, index, Some((addr, u64::from(size), sig)));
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
                        heap.mirrored.borrow_mut().remove(&index);
                        heap.pending_mirror.borrow_mut().insert(
                            index,
                            (
                                stamp.record,
                                stamp.memory,
                                stamp.epoch.get(),
                            ),
                        );
                        heap.shows(index, None);
                        heap.shows_own(index, None);
                        return Err(e);
                    }
                };
                self.backend
                    .write_buffer(&heap.heap, index, &buf, ptr, size);
                let (is_typed, is_explicit) = match typed_buffer(&view, &resources) {
                    Some((_, _, explicit)) => (true, explicit),
                    None => (false, false),
                };
                heap.typed_pending
                    .borrow_mut()
                    .set(index, is_typed, is_explicit);
                heap.shows(index, None);
                published_kind = Some(super::inplace_entries::Published::Buffer);
                heap.shows_own(index, own_key);
            }
            Decoded::Image {
                resource,
                mips,
                slices,
                format,
                min_lod,
                swizzle,
            } => {
                let Some(Res::Texture(tex)) = resources.get(&resource) else {
                    if self.is_covered(resource) {
                        self.backend.clear_entry(&heap.heap, index);
                        heap.shows(index, None);
                        heap.shows_own(index, None);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        heap.pending_mirror.borrow_mut().remove(&index);
                        heap.mirrored.borrow_mut().insert(index, stamp);
                        self.publish_inplace(
                            heap,
                            index,
                            record,
                            Some(super::inplace_entries::Published::Null),
                        );
                        return Ok(true);
                    }
                    // Pending (not realized until a table names it) or evicted: ask the next
                    // submission to make it; remirror then writes the entry. Evicted entries are
                    // cleared so they do not keep showing the old texture. With the texture budget
                    // off, `names_wanted` skips `keep_named`, so pending textures only reach the
                    // host through this path.
                    self.wanted.borrow_mut().push(resource);
                    if self.evicted.borrow().contains(&resource) {
                        self.backend.clear_entry(&heap.heap, index);
                        heap.shows(index, None);
                        heap.shows_own(index, None);
                    }
                    // A view of no resource (D3D12's null descriptor): reads 0 and sizes 0, as the
                    // zeroed entry does, not as the view shown there before.
                    if resource == 0 {
                        self.backend.clear_entry(&heap.heap, index);
                        heap.shows(index, None);
                        heap.shows_own(index, None);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        heap.pending_mirror.borrow_mut().remove(&index);
                        heap.mirrored.borrow_mut().insert(index, stamp);
                        self.publish_inplace(
                            heap,
                            index,
                            record,
                            Some(super::inplace_entries::Published::Null),
                        );
                        return Ok(true);
                    }
                    if super::inplace_entries::wanted() {
                        super::inplace_entries::note_fallback(
                            super::inplace_entries::Fallback::ImagePending,
                        );
                    }
                    return Ok(false);
                };
                // A depth texture: an unordered access view shows a plane of its writable twin
                // (in the plane's own format, whatever the view's), any other view the texture.
                let plane = self.twin_plane(resource, tex, &view);
                if plane.is_some() {
                    let uses = if matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)) { &heap.twin_uavs } else { &heap.twin_srvs };
                    uses.borrow_mut().insert(index, resource);
                } else if self.depths.borrow().contains_key(&resource) {
                    heap.depth_srvs.borrow_mut().insert(index, resource);
                }
                if matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)) {
                    self.unordered.borrow_mut().insert(resource);
                }
                // Twin plane views use the view's mip/slice range on the twin, not hardcoded mip0/slice0.
                // shortcut: depth/twin planes stay unswizzled (which plane a mapping names is not modelled).
                let (tex, format, swizzle) = match &plane {
                    Some((t, f)) => (t, Some(*f), ViewDesc::IDENTITY),
                    None => (tex, format, swizzle),
                };
                // A view with a component mapping but no mip range is the whole texture, mapped.
                let mips = mips.or((swizzle != ViewDesc::IDENTITY).then_some((0, u32::MAX)));
                match (mips, format) {
                    (Some((first, count)), Some(format)) if count > 0 => {
                        let (dropped, host_mips) = self.dropped.borrow().get(&resource).copied().unwrap_or((0, 0));
                        let mips = super::textures::host_mip_range(first as usize, count as usize, dropped, host_mips);
                        let v = self.backend.create_texture_view(
                            tex,
                            &ViewDesc {
                                format,
                                mips,
                                slices: slices.map_or((0, usize::MAX), |(first, count)| {
                                    (first as usize, count as usize)
                                }),
                                swizzle,
                            },
                        )?;
                        self.backend.write_texture(&heap.heap, index, &v, min_lod);
                    }
                    _ => self.backend.write_texture(&heap.heap, index, tex, min_lod),
                }
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, Some(resource));
                published_kind = Some(super::inplace_entries::Published::Image);
                heap.shows_own(index, None);
            }
            Decoded::Sampler { desc, lod_bias } => {
                let s = self.backend.create_sampler(&desc)?;
                self.backend.write_sampler(&heap.heap, index, &s, lod_bias);
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
                if super::inplace_entries::wanted() {
                    super::inplace_entries::note_fallback(super::inplace_entries::Fallback::Sampler);
                }
                heap.shows_own(index, None);
            }
        }
        if cacheable { self.cache_mirror(heap, index, &Rc::new(stamp.clone()), &view); }
        else if self.cache_mirrors && miss.reason.get() == mirror_cache::Miss::Cold {
            miss.reason.set(mirror_cache::Miss::Uncacheable);
        }
        heap.mark_mirrored(index, stamp);
        if let Some(kind) = published_kind {
            self.publish_inplace(heap, index, record, Some(kind));
        }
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
        self.written.borrow_mut().as_mut().map_or_else(Vec::new, |w| w.drain().collect())
    }

    /// The textures dispatches prepared since the last call bound for unordered access, copy-back
    /// or not ([`Self::note_written`]).
    #[cfg(target_os = "macos")]
    pub(super) fn take_gpu_written(&self) -> Vec<usize> {
        self.gpu_written.borrow_mut().drain().collect()
    }

    /// Notes the textures the tables `root` binds hold unordered access views of: what a prepared
    /// dispatch may write. More than it does write (the shader may not use every entry).
    ///
    /// shortcut: a shader that indexes the descriptor heap itself, and pixel shader writes, are
    /// not seen; add them when a title texture needs it.
    fn note_written(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        let mut written = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let span = Self::table_span(h, slot, *at, binding);
            self.append_table_written(h, span, &mut written);
        }
        if let Some(back) = self.written.borrow_mut().as_mut() {
            back.extend(written.iter().copied());
        }
        self.gpu_written.borrow_mut().extend(written);
    }

    /// The entries of the table bound at root `slot` from entry `at` that a submission checks
    /// ([`Self::remirror_tables`]): as many as the shader's table ranges reach, at least
    /// [`Self::TABLE_CHECK`], within the heap.
    fn table_span(h: &NativeHeap<B>, slot: usize, at: usize, binding: Option<&Binding>) -> std::ops::Range<usize> {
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
    /// there must be made before (the texture budget). Guest `safe_read` + view-table lookup only
    /// — safe outside TITLE when the lists are owned snapshots.
    pub(crate) fn resources_named<'a>(
        lists: impl Iterator<Item = &'a NativeList<B>>,
    ) -> std::collections::HashSet<usize>
    where
        B: 'a,
    {
        #[cfg(target_os = "macos")]
        {
            Self::resources_named_with_cache(lists, texture_census_cache())
        }
        #[cfg(not(target_os = "macos"))]
        {
            use crate::descriptor::View;
            let (mut tables, mut named) =
                (std::collections::HashSet::new(), std::collections::HashSet::new());
            for cmd in lists.flat_map(|l| &l.cmds) {
                let (root, binding) = match cmd {
                    Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                    Cmd::Draw { root, binding, .. } => (root, binding.as_deref()),
                    _ => continue,
                };
                for (slot, r) in root.iter().enumerate() {
                    let Some(Root::Table(h, at)) = r else { continue };
                    let span = Self::table_span(h, slot, *at, binding);
                    if h.kind != HeapKind::Resource || !tables.insert((h.start, span.clone())) {
                        continue;
                    }
                    let step = Self::step(h.kind) as usize;
                    let mut records = vec![0u8; span.len() * step];
                    if !super::safe_read(
                        (h.start + (span.start * step) as u64) as *const u8,
                        &mut records,
                    ) {
                        continue;
                    }
                    for (i, record) in records.chunks(step).enumerate() {
                        if record[..12] == [0; 12] {
                            continue;
                        }
                        match crate::descriptor::view(h.start + ((span.start + i) * step) as u64) {
                            Some(View::Shader(r, _) | View::Unordered(r, ..)) => named.insert(r),
                            Some(View::Placed(_, res, d)) => named.insert(super::textures::placed_key(
                                u64::from(d[10]) | u64::from(d[11]) << 32,
                                &res,
                            )),
                            _ => continue,
                        };
                    }
                }
            }
            named
        }
    }

    /// Whether any texture is given up under the texture budget and not made again.
    pub(crate) fn any_evicted(&self) -> bool {
        !self.evicted.borrow().is_empty()
    }

    /// When `VICTORY_PARALLEL_HOST` is on and at least two bound tables need a scan, copy each
    /// span's records, classify dirty indices across heaps in parallel, then mirror serially
    /// (twin epoch bumps stay single-threaded). Returns false to use the serial path.
    #[cfg(target_os = "macos")]
    fn try_remirror_parallel(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) -> bool {
        if !super::parallel_host::enabled() {
            return false;
        }
        // Slot marks are serial (one take per remirror).
        if super::store_sites::use_marks() {
            return false;
        }
        let pool_gen = self.memory.generation();
        // Sparse dirty-only visits stay on the serial remirror path.
        if super::change_proportional::dirty_only_ok() {
            let deps = table_clean::Dependencies {
                memory: pool_gen,
                resources: self.resources_epoch.get(),
                spans: self.spans_made.get(),
            };
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(h, at)) = r else { continue };
                let end = Self::table_span(h, slot, *at, binding).end;
                if self.persistent_tables.contains((h.start, Rc::as_ptr(h).cast(), *at, end), deps) {
                    return false;
                }
            }
        }
        struct Work<B: GraphicsBackend> {
            heap: Rc<NativeHeap<B>>,
            at: usize,
            end: usize,
            table: table_clean::Table,
            dependencies: table_clean::Dependencies,
            records: Vec<[u8; 12]>,
            clean: Vec<usize>,
            whole: bool,
        }
        let mut works: Vec<Work<B>> = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            let end = Self::table_span(h, slot, *at, binding).end;
            if heap_set_trace().is_some() {
                let frame = (crate::frame::current() as u32).saturating_add(1);
                let mut used = h.used.borrow_mut();
                if used.len() < end {
                    used.resize(h.count.max(end), 0);
                }
                used[*at..end].fill(frame);
            }
            let table = (h.start, Rc::as_ptr(h).cast(), *at, end);
            let dependencies = table_clean::Dependencies {
                memory: pool_gen,
                resources: self.resources_epoch.get(),
                spans: self.spans_made.get(),
            };
            let live = !matches!(h.records.get(), super::list::Records::Released);
            if live && self.clean_tables.contains(table, dependencies) {
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                continue;
            }
            if !self.quick_mirrors(h) {
                return false;
            }
            let step = Self::step(h.kind) as usize;
            let pinned_slots = self.remirror_load_slots_pinned(h, *at, end, step);
            let mut loads = self.remirror_title_loads_ok(h, pinned_slots.is_some());
            let mut span = Vec::new();
            let whole = if super::mapped_read::checking() && pinned_slots.is_some() {
                span.resize(end.saturating_sub(*at) * step, 0u8);
                let addr = (h.start + (*at * step) as u64) as *const u8;
                let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                let ok = super::safe_read(addr, &mut span);
                if ok {
                    let direct = pinned_slots.as_ref().unwrap();
                    for (i, slot) in direct.iter().enumerate() {
                        let rec = super::inplace_entries::record_from_slot(slot);
                        let safe: [u8; 12] = span[i * step..][..12].try_into().expect("12");
                        if rec != safe {
                            tracing::error!(
                                heap = format_args!("{:#x}", h.start),
                                index = *at + i,
                                "VICTORY_MAPPED_READ=check remirror load mismatch; using safe_read"
                            );
                            loads = false;
                            break;
                        }
                    }
                }
                ok
            } else {
                loads || {
                    span.resize(end.saturating_sub(*at) * step, 0u8);
                    let addr = (h.start + (*at * step) as u64) as *const u8;
                    let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                    super::safe_read(addr, &mut span)
                }
            };
            let pinned_slots = pinned_slots.filter(|_| loads);
            if loads && self.trace_mirrors {
                frame_time::count(Metric::RecordLoads, 1);
            }
            if self.trace_mirrors {
                frame_time::count(Metric::TableScan, 1);
            }
            let classified = self.resources_epoch.get();
            let mut records = Vec::with_capacity(end - *at);
            let mut clean = Vec::new();
            {
                let mirrored = h.mirrored.borrow();
                let pending = h.pending_mirror.borrow();
                let mut stamps = mirrored.cursor();
                for index in *at..end {
                    let handle = h.start + (index * step) as u64;
                    let record = if let Some(ref pinned) = pinned_slots {
                        super::inplace_entries::record_from_slot(&pinned[index - *at])
                    } else if loads {
                        // SAFETY: Owned heap (or flag-off records_readable).
                        unsafe { record_loaded(handle) }
                    } else if whole {
                        span[(index - *at) * step..][..12]
                            .try_into()
                            .expect("12 bytes")
                    } else {
                        let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                        record_at(handle)
                    };
                    let rel = index - *at;
                    let skip = if super::change_proportional::skip_clean_record(handle, step)
                        && let Some(stamp) = stamps.get(index)
                    {
                        self.stamp_current(stamp, pool_gen, classified)
                    } else {
                        match stamps.get(index) {
                            Some(stamp) => {
                                same_record(&stamp.record, &record)
                                    && self.stamp_current(stamp, pool_gen, classified)
                            }
                            None => same_record(&record, &[0; 12]),
                        }
                    } || pending.get(&index) == Some(&(record, pool_gen, classified))
                        || (record == [0; 12] && !mirrored.contains_key(&index));
                    records.push(record);
                    if skip {
                        clean.push(rel);
                    }
                }
            }
            works.push(Work {
                heap: h.clone(),
                at: *at,
                end,
                table,
                dependencies,
                records,
                clean,
                whole,
            });
        }
        if works.len() < 2 {
            return false;
        }
        let jobs: Vec<super::parallel_host::HeapClassifyJob> = works
            .iter()
            .map(|w| {
                let mut packed = Vec::with_capacity(w.records.len() * 12);
                for r in &w.records {
                    packed.extend_from_slice(r);
                }
                super::parallel_host::HeapClassifyJob {
                    records: packed,
                    clean: w.clean.clone(),
                }
            })
            .collect();
        let threads = super::parallel_host::workers();
        let changed = super::parallel_host::classify_heaps(&jobs, threads);
        for (work, changed_rel) in works.into_iter().zip(changed) {
            let h = &work.heap;
            let mut checked = (work.end - work.at) as u64;
            let mut changed_n = 0u64;
            let mut complete = work.whole;
            let mut exact_from = work.end;
            let classified = self.resources_epoch.get();
            for &rel in &changed_rel {
                let index = work.at + rel;
                let record = work.records[rel];
                changed_n += 1;
                let kind = {
                    let resources = self.resources.borrow();
                    let views = crate::descriptor::view_records();
                    Self::classify(views.get(record), &resources)
                };
                let quick_done = self.mirror_quick(h, index, record, kind, pool_gen, classified);
                if quick_done.is_some() && self.trace_mirrors {
                    frame_time::count(Metric::Mirrors, 1);
                }
                let result = if let Some(done) = quick_done {
                    done
                } else if self.cache_mirrors {
                    let _mirror = self
                        .trace_mirrors
                        .then(|| Timer::counted(Metric::Mirror, Metric::Mirrors));
                    self.mirror_record(h, index, record, pool_gen, classified)
                } else {
                    self.mirror(h.start + (index * Self::step(h.kind) as usize) as u64)
                };
                match result {
                    Ok(true) => {}
                    Ok(false) => {
                        h.pending_mirror
                            .borrow_mut()
                            .insert(index, (record, pool_gen, classified));
                    }
                    Err(_) => complete = false,
                }
                if self.resources_epoch.get() != classified {
                    exact_from = index + 1;
                    break;
                }
            }
            for index in exact_from..work.end {
                let step = Self::step(h.kind) as usize;
                let handle = h.start + (index * step) as u64;
                let record = work.records[index - work.at];
                let res_gen = self.resources_epoch.get();
                if (record == [0; 12] && !h.mirrored.borrow().contains_key(&index))
                    || self.mirror_current(h, index, record, pool_gen, res_gen)
                    || h.pending_mirror.borrow().get(&index) == Some(&(record, pool_gen, res_gen))
                {
                    continue;
                }
                checked += 1;
                changed_n += 1;
                let kind = Quick::General;
                let quick_done = self.mirror_quick(h, index, record, kind, pool_gen, res_gen);
                let result = if let Some(done) = quick_done {
                    done
                } else if self.cache_mirrors {
                    self.mirror_record(h, index, record, pool_gen, res_gen)
                } else {
                    self.mirror(handle)
                };
                match result {
                    Ok(true) => {}
                    Ok(false) => {
                        h.pending_mirror
                            .borrow_mut()
                            .insert(index, (record, pool_gen, res_gen));
                    }
                    Err(_) => complete = false,
                }
            }
            if !matches!(h.records.get(), super::list::Records::Released)
                && complete
                && work.whole
                && work.dependencies
                    == (table_clean::Dependencies {
                        memory: self.memory.generation(),
                        resources: self.resources_epoch.get(),
                        spans: self.spans_made.get(),
                    })
            {
                self.clean_tables.mark(work.table, work.dependencies);
                self.persistent_tables.mark(work.table, work.dependencies);
            }
            super::descriptor_trace::record(h.start, checked, changed_n);
        }
        true
    }

    #[cfg(not(target_os = "macos"))]
    fn try_remirror_parallel(&self, _root: &[Option<Root<B>>], _binding: Option<&Binding>) -> bool {
        false
    }

    /// Marked-slot or dirty-page index ranges when those switches apply; else the full span.
    fn remirror_visit_ranges(
        &self,
        table: table_clean::Table,
        dependencies: table_clean::Dependencies,
        heap_start: u64,
        step: usize,
    ) -> (Vec<(usize, usize)>, bool) {
        let (at, end) = (table.2, table.3);
        #[cfg(target_os = "macos")]
        if (super::change_proportional::dirty_only_ok()
            && self.persistent_tables.contains(table, dependencies))
            || (super::heap_mirror::enabled() && super::change_proportional::dirty_only_ok())
        {
            let page = victory_platform::mem::page_size();
            let dirty = super::change_proportional::sorted_dirty_pages();
            return (
                super::change_proportional::dirty_index_ranges(
                    at, end, heap_start, step, page, &dirty,
                ),
                true,
            );
        }
        (vec![(at, end)], false)
    }

    /// Mirrors again entries whose record, mapping or resource identity changed since
    /// they were last mirrored. The title copies records into its shader-visible heaps with plain
    /// stores (the content draws' constant buffers, from frame ~700), which no device call reports,
    /// so their host entries stayed empty and the shaders read zeros.
    fn remirror_tables(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        // Inclusive of mirror() calls; report separately so they are not added twice to mirror.
        #[cfg(target_os = "macos")]
        let _remirror = Timer::counted(Metric::Remirror, Metric::Remirrors);
        self.clear_inplace_keeps_if_memory_moved();
        if self.try_remirror_parallel(root, binding) {
            return;
        }
        let pool_gen = self.memory.generation();
        #[cfg(target_os = "macos")]
        let use_store_marks = super::store_sites::use_marks();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            let (mut checked, mut changed) = (0, 0);
            let step = Self::step(h.kind) as usize;
            let end = Self::table_span(h, slot, *at, binding).end;
            if heap_set_trace().is_some() {
                let frame = (crate::frame::current() as u32).saturating_add(1);
                let mut used = h.used.borrow_mut();
                if used.len() < end {
                    used.resize(h.count.max(end), 0);
                }
                used[*at..end].fill(frame);
            }
            let table = (h.start, Rc::as_ptr(h).cast(), *at, end);
            let dependencies = table_clean::Dependencies {
                memory: pool_gen, resources: self.resources_epoch.get(), spans: self.spans_made.get(),
            };
            let live = !matches!(h.records.get(), super::list::Records::Released);
            if live && self.clean_tables.contains(table, dependencies) {
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                continue;
            }
            #[cfg(target_os = "macos")]
            let (visit, dirty_only) = if use_store_marks {
                let runs = super::store_sites::take_span(h.start, *at, end);
                if runs.is_empty() {
                    self.remirror_visit_ranges(table, dependencies, h.start, step)
                } else {
                    (runs, true)
                }
            } else {
                self.remirror_visit_ranges(table, dependencies, h.start, step)
            };
            #[cfg(not(target_os = "macos"))]
            let (visit, dirty_only) = self.remirror_visit_ranges(table, dependencies, h.start, step);
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::TableScan, 1); }
            let mut complete = true;
            // Plain loads where the heap's memory is known readable; otherwise the whole span in
            // one read (a system call each), entry by entry only if part of it cannot be read.
            // Dirty-only skips the whole-span read (clean pages stay untouched).
            let pinned_slots = self.remirror_load_slots_pinned(h, *at, end, step);
            let mut loads = self.remirror_title_loads_ok(h, pinned_slots.is_some());
            let mut span = Vec::new();
            let whole = !dirty_only
                && if super::mapped_read::checking() && pinned_slots.is_some() {
                    span.resize(end.saturating_sub(*at) * step, 0u8);
                    #[cfg(target_os = "macos")]
                    let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                    let ok = super::safe_read((h.start + (*at * step) as u64) as *const u8, &mut span);
                    if ok {
                        let direct = pinned_slots.as_ref().unwrap();
                        for (i, slot) in direct.iter().enumerate() {
                            let rec = super::inplace_entries::record_from_slot(slot);
                            let safe: [u8; 12] = span[i * step..][..12].try_into().expect("12");
                            if rec != safe {
                                tracing::error!(
                                    heap = format_args!("{:#x}", h.start),
                                    index = *at + i,
                                    "VICTORY_MAPPED_READ=check remirror load mismatch; using safe_read"
                                );
                                loads = false;
                                break;
                            }
                        }
                    }
                    ok
                } else {
                    loads || {
                        span.resize(end.saturating_sub(*at) * step, 0u8);
                        #[cfg(target_os = "macos")]
                        let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                        super::safe_read((h.start + (*at * step) as u64) as *const u8, &mut span)
                    }
                };
            let pinned_slots = pinned_slots.filter(|_| loads);
            #[cfg(target_os = "macos")]
            if loads && self.trace_mirrors { frame_time::count(Metric::RecordLoads, 1); }
            let slot_of = |index: usize| -> [u8; super::inplace_entries::SLOT] {
                if let Some(ref pinned) = pinned_slots {
                    return pinned[index - *at];
                }
                let handle = h.start + (index * step) as u64;
                if !super::inplace_entries::wanted() {
                    let mut slot = [0u8; super::inplace_entries::SLOT];
                    let r = if loads {
                        unsafe { (handle as *const [u8; 12]).read_volatile() }
                    } else if whole {
                        span[(index - *at) * step..][..12].try_into().expect("12")
                    } else {
                        record_at(handle)
                    };
                    slot[..12].copy_from_slice(&r);
                    return slot;
                }
                if loads {
                    unsafe { super::inplace_entries::load_slot(handle) }
                } else if whole && step >= super::inplace_entries::SLOT {
                    let mut slot = [0u8; super::inplace_entries::SLOT];
                    slot.copy_from_slice(&span[(index - *at) * step..][..super::inplace_entries::SLOT]);
                    slot
                } else {
                    super::inplace_entries::read_slot(handle)
                }
            };
            let record_of = |index: usize| -> [u8; 12] {
                if super::inplace_entries::wanted() {
                    return super::inplace_entries::record_from_slot(&slot_of(index));
                }
                let handle = h.start + (index * step) as u64;
                if let Some(ref pinned) = pinned_slots {
                    super::inplace_entries::record_from_slot(&pinned[index - *at])
                } else if loads {
                    unsafe { record_loaded(handle) }
                } else if whole {
                    span[(index - *at) * step..][..12].try_into().expect("12 bytes")
                } else {
                    #[cfg(target_os = "macos")]
                    let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                    record_at(handle)
                }
            };
            let mut mirror_entry = |index: usize, record: [u8; 12], kind: Quick, res_gen: u64| {
                let handle = h.start + (index * step) as u64;
                changed += 1;
                // Capture title words before remirror/publish so =check compares the carried entry.
                let check_slot = super::inplace_entries::checking().then(|| slot_of(index));
                if super::inplace_entries::on() {
                    let slot = slot_of(index);
                    if self.apply_inplace_slot(h, index, &slot, pool_gen, res_gen).is_some() {
                        return;
                    }
                }
                let quick_done = self.mirror_quick(h, index, record, kind, pool_gen, res_gen);
                #[cfg(target_os = "macos")]
                if quick_done.is_some() && self.trace_mirrors { frame_time::count(Metric::Mirrors, 1); }
                let result = if let Some(done) = quick_done {
                    done
                } else if self.cache_mirrors {
                    #[cfg(target_os = "macos")]
                    let _mirror = self.trace_mirrors.then(|| Timer::counted(Metric::Mirror, Metric::Mirrors));
                    self.mirror_record(h, index, record, pool_gen, res_gen)
                } else {
                    self.mirror(handle)
                };
                match result {
                    Ok(true) => {}
                    Ok(false) => {
                        h.pending_mirror
                            .borrow_mut()
                            .insert(index, (record, pool_gen, res_gen));
                    }
                    Err(e) => {
                        complete = false;
                        tracing::debug!(error = %e, handle = format!("{handle:#x}"), "a table entry was not mirrored at submission");
                    }
                }
                if let Some(ref slot) = check_slot {
                    self.inplace_check_slot(h, index, slot);
                }
            };
            // Visit ranges: full span, or dirty pages only under VICTORY_PERSISTENT_DESC.
            // Epoch bump mid-table fails the remainder toward a full exact loop.
            let mut exact_from = *at;
            let mut epoch_broke = false;
            if (whole || dirty_only) && self.quick_mirrors(h) {
                let mut quick = self.quick.take();
                quick.clear();
                let classified = self.resources_epoch.get();
                {
                    let mirrored = h.mirrored.borrow();
                    let pending = h.pending_mirror.borrow();
                    let resources = self.resources.borrow();
                    let mut views = None;
                    let mut stamps = mirrored.cursor();
                    for &(va, ve) in &visit {
                        for index in va..ve {
                            let handle = h.start + (index * step) as u64;
                            if !dirty_only
                                && super::change_proportional::skip_clean_record(handle, step)
                                && let Some(stamp) = stamps.get(index)
                            {
                                if self.stamp_current(stamp, pool_gen, classified) {
                                    continue;
                                }
                                let views = views.get_or_insert_with(crate::descriptor::view_records);
                                quick.push((
                                    index,
                                    stamp.record,
                                    Self::classify(views.get(stamp.record), &resources),
                                ));
                                continue;
                            }
                            let record = record_of(index);
                            let current = match stamps.get(index) {
                                Some(stamp) => same_record(&stamp.record, &record) && self.stamp_current(stamp, pool_gen, classified),
                                None => same_record(&record, &[0; 12]),
                            };
                            if current || pending.get(&index) == Some(&(record, pool_gen, classified)) {
                                continue;
                            }
                            // Inplace slots with a *fresh* keep: no view-table lookup; mirror_entry strided-applies.
                            if super::inplace_entries::on() {
                                let slot = slot_of(index);
                                if super::inplace_entries::slot_tag(&slot).is_some_and(|k| {
                                    self.inplace_keeps
                                        .borrow()
                                        .get(&k)
                                        .is_some_and(|keep| self.inplace_keep_fresh(keep))
                                }) {
                                    quick.push((index, record, Quick::General));
                                    continue;
                                }
                            }
                            let views = views.get_or_insert_with(crate::descriptor::view_records);
                            quick.push((index, record, Self::classify(views.get(record), &resources)));
                        }
                    }
                }
                let mode = self.quick_run.mode(super::descriptor_trace::on());
                exact_from = self
                    .run_quick(h, &quick, (pool_gen, classified), mode, |(index, record, kind)| {
                        mirror_entry(index, record, kind, classified);
                    })
                    .unwrap_or(end);
                if exact_from < end {
                    epoch_broke = true;
                }
                if dirty_only {
                    checked += visit.iter().map(|&(a, b)| b.saturating_sub(a) as u64).sum::<u64>();
                } else {
                    checked += (exact_from - *at) as u64;
                }
                self.quick.replace(quick);
            }
            let exact_end = end;
            let exact_start = if epoch_broke { exact_from } else if !((whole || dirty_only) && self.quick_mirrors(h)) {
                *at
            } else {
                end
            };
            if exact_start < exact_end {
                let exact_visit: Vec<(usize, usize)> = if epoch_broke {
                    vec![(exact_start, exact_end)]
                } else {
                    visit.clone()
                };
                for &(va, ve) in &exact_visit {
                    for index in va..ve {
                        if epoch_broke && index < exact_start {
                            continue;
                        }
                        let handle = h.start + (index * step) as u64;
                        if !dirty_only && !epoch_broke && super::change_proportional::skip_clean_record(handle, step) {
                            let res_gen = self.resources_epoch.get();
                            if let Some(stamp) = h.mirrored.borrow().get(&index).cloned() {
                                if self.stamp_current(&stamp, pool_gen, res_gen) {
                                    continue;
                                }
                                checked += 1;
                                mirror_entry(index, stamp.record, Quick::General, res_gen);
                                continue;
                            }
                        }
                        let record = record_of(index);
                        checked += 1;
                        let res_gen = self.resources_epoch.get();
                        if (record == [0; 12] && !h.mirrored.borrow().contains_key(&index))
                            || self.mirror_current(h, index, record, pool_gen, res_gen)
                            || h.pending_mirror.borrow().get(&index) == Some(&(record, pool_gen, res_gen))
                        {
                            continue;
                        }
                        mirror_entry(index, record, Quick::General, res_gen);
                    }
                }
            }
            if live && complete && (whole || dirty_only) && !epoch_broke && dependencies == (table_clean::Dependencies {
                memory: self.memory.generation(), resources: self.resources_epoch.get(), spans: self.spans_made.get(),
            }) {
                self.clean_tables.mark(table, dependencies);
                self.persistent_tables.mark(table, dependencies);
            }
            super::descriptor_trace::record(h.start, checked, changed);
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
        let any_typed = binding
            .is_none_or(|b| b.typed_buffers || b.ps.as_ref().is_some_and(|p| p.typed_buffers));
        if !any_typed {
            return;
        }
        let memory = self.memory.generation();
        let promote = |h: &NativeHeap<B>, index: usize| {
            let handle = h.start + index as u64 * Self::step(h.kind);
            // Same descriptor-write exclusion as descriptor::view: the title supplied this
            // live slot, and must not rewrite it while its command is being prepared.
            let record = if super::inplace_entries::wanted() {
                super::inplace_entries::record_from_slot(&super::inplace_entries::read_slot(handle))
            } else {
                // SAFETY: live heap slot; same as the old promotion path's view(handle).
                unsafe { (handle as *const [u8; 12]).read_unaligned() }
            };
            if self.cached_typed(h, index, record, memory, self.resources_epoch.get()) {
                self.publish_inplace(
                    h,
                    index,
                    record,
                    Some(super::inplace_entries::Published::Typed),
                );
                return;
            }
            let Some(view) = crate::descriptor::view_record(record) else { return };
            let resources = self.resources.borrow();
            let (Some(Decoded::Buffer { addr, size }), Some((format, writable, _))) =
                (decode(&view, &resources), typed_buffer(&view, &resources))
            else {
                return;
            };
            drop(resources);
            let resolved = self
                .resolve_view(addr, u64::from(size))
                .map(|(b, p, _, own)| (b, p, own))
                .ok()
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
                self.typed_views.set(self.typed_views.get() + u64::from(typed));
                h.shows_own(index, own_key);
                if own_key.is_none() {
                    self.cache_typed(h, index, record, typed);
                }
                if typed {
                    self.publish_inplace(
                        h,
                        index,
                        record,
                        Some(super::inplace_entries::Published::Typed),
                    );
                } else if super::inplace_entries::wanted() {
                    super::inplace_entries::note_fallback(
                        super::inplace_entries::Fallback::TypedFailed,
                    );
                }
            }
        };
        let mut indices = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let check = table_check_count(slot, binding, Self::TABLE_CHECK);
            let end = (*at + check).min(h.count);
            indices.clear();
            h.typed_pending.borrow_mut().drain_range(*at, end, &mut indices);
            for &index in &indices {
                promote(h, index);
            }
        }
        let heap_typed = binding.is_some_and(|b| {
            b.heap_typed_buffers || b.ps.as_ref().is_some_and(|p| p.heap_typed_buffers)
        });
        if heap_typed
            && let Some(h) = heap
            && h.typed_pending.borrow().has_explicit()
        {
            indices.clear();
            h.typed_pending.borrow_mut().drain_explicit(&mut indices);
            for &index in &indices {
                promote(h, index);
            }
        }
    }

    /// The arguments of a translated title shader: its user-data block, then its root views.
    /// `threads`: the dispatch's thread counts, for a shader that reads them.
    fn translated_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        heap: Option<&Rc<NativeHeap<B>>>,
        threads: [u32; 3],
        p: &mut Prep<B>,
    ) -> Result<(), String> {
        use victory_shader::emit::{DISPATCH_THREADS, ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        use victory_shader::RootType;
        let set = |slot: u8| {
            root.get(usize::from(slot))
                .and_then(|r| r.as_ref())
                .ok_or_else(|| format!("root parameter {slot} {NEVER_SET}"))
        };
        let mut args = std::mem::take(&mut p.root);
        if b.dwords > 0 {
            let mut values = vec![0u32; b.dwords];
            for u in &b.user_data {
                if u.slot == DISPATCH_THREADS {
                    values[u.index as usize] = threads.get(u.dword as usize).copied().unwrap_or(u32::MAX);
                    continue;
                }
                values[u.index as usize] = match (u.root, set(u.slot)?) {
                    (RootType::Constants, Root::Constants(c)) => {
                        c.get(u.dword as usize).copied().unwrap_or(0)
                    }
                    // The byte offset of the table's first entry in its heap.
                    (RootType::Table, Root::Table(h, at)) => (*at as u64 * Self::step(h.kind)) as u32,
                    (RootType::Descriptor, Root::View(a)) if u.dword < 2 => {
                        (a >> (32 * u.dword)) as u32
                    }
                    // A view of the pool holding the root view, and the address's offset in it.
                    (RootType::Descriptor, Root::View(a))
                        if matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW | ROOT_VIEW_OFFSET) =>
                    {
                        let heap = match &p.heap {
                            Some(h) => h.clone(),
                            None => match heap {
                                Some(h) => h.clone(),
                                None => self.host_heap()?,
                            },
                        };
                        p.heap = Some(heap.clone());
                        let (view, offset) = self.root_view(&heap, *a);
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
                        ));
                    }
                };
            }
            args = args.constants(&values);
        }
        for &(slot, _) in &b.views {
            // The translator's own table, not a title root parameter: the strides of the views
            // in the heap the shader indexes.
            if slot == victory_shader::emit::VIEW_STRIDES {
                let heap = match (&p.heap, heap) {
                    (Some(h), _) | (None, Some(h)) => h.clone(),
                    (None, None) => {
                        let h = self.host_heap()?;
                        p.heap = Some(h.clone());
                        h
                    }
                };
                let pages = self.view_strides(&heap)?;
                let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                p.bufs.push(pages.buf.clone());
                args = args.address(gpu);
                continue;
            }
            let Root::View(a) = set(slot)? else {
                return Err(format!("root parameter {slot} is not a root view"));
            };
            let (buf, ptr) = self.resolve(*a, 1)?;
            let gpu = self.backend.gpu_address(&buf, ptr);
            p.bufs.push(buf);
            args = args.address(gpu);
        }
        p.root = args;
        Ok(())
    }

    /// A heap entry's dword of the view-stride table ([`super::descriptors::stride_word`]).
    fn stride_word(&self, view: Option<&crate::descriptor::View>) -> u32 {
        view.map_or(0, |v| super::descriptors::stride_word(v, &self.resources.borrow()))
    }

    /// Writes entry `index`'s dwords of the view-stride table: its stride, and past the first
    /// `HEAP_VIEWS` its minimum LOD clamp ([`super::descriptors::min_lod_word`]).
    fn write_strides(&self, pages: &Pages<B>, index: usize, view: Option<&crate::descriptor::View>) {
        let lod = view.map_or(0, |v| super::descriptors::min_lod_word(v, &self.resources.borrow()));
        Self::write_stride_words(pages, index, self.stride_word(view), lod);
    }

    /// [`Self::write_strides`] with the two dwords given.
    pub(super) fn write_stride_words(pages: &Pages<B>, index: usize, stride: u32, lod: u32) {
        // Shaders read no index past `HEAP_VIEWS`; the clamps follow there.
        let views = victory_shader::emit::HEAP_VIEWS as usize;
        if index < views {
            pages.write_at(index, &[stride]);
            pages.write_at(views + index, &[lod]);
        }
    }

    /// The view-stride table of `heap` (the translator's root SRV `t255`, which a shader that
    /// takes a buffer view from the resource heap itself looks up before it reads the entry).
    /// One dword for every index a shader can compute (`HEAP_VIEWS`): the buffer view's element
    /// size at the title's entries, 0 elsewhere (the shader then reads the null buffer view); then
    /// as many for the texture views' minimum LOD clamps (0 elsewhere).
    /// Made at first use from the heap as the title's memory has it now and kept current by
    /// [`Self::mirror`] (also for a bound table's record the title zeroed with stores,
    /// [`Self::remirror_tables`]). shortcut: an entry the title copied or zeroed as bytes outside
    /// a bound table keeps its old dword until it is mirrored.
    fn view_strides(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        if let Some(made) = &*heap.strides.borrow() {
            return Ok(made.clone());
        }
        self.write_null_buffers(heap)?;
        // A stride, then a LOD clamp, for every index a shader can compute.
        let pages = Rc::new(Pages::new(&self.backend, victory_shader::emit::HEAP_VIEWS as usize * 8)?);
        let step = Self::step(heap.kind);
        for index in 0..heap.count {
            let view = crate::descriptor::view(heap.start + index as u64 * step);
            if view.is_some() {
                self.write_strides(&pages, index, view.as_ref());
            }
        }
        *heap.strides.borrow_mut() = Some(pages.clone());
        Ok(pages)
    }

    /// The page table of the pool-offset contract for `heap` and the pool table as it is now:
    /// rebuilt, into a buffer of its own, when a pool or a mapping changed since it was made.
    fn memory_table(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        self.memory_table_with_incremental(heap, page_map_incremental())
    }

    fn memory_table_with_incremental(
        &self,
        heap: &NativeHeap<B>,
        incremental: bool,
    ) -> Result<Rc<Pages<B>>, String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for title memory views",
                heap.count
            ));
        }
        let mut cached = heap.table.borrow_mut();
        if let Some(table) = &*cached
            && table.generation == self.memory.generation()
            && table.image.is_some() == incremental
        {
            return Ok(table.pages.clone());
        }
        #[cfg(target_os = "macos")]
        let _table = Timer::counted(Metric::MemoryTable, Metric::MemoryTables);
        #[cfg(target_os = "macos")]
        let _page_map = incremental.then(|| Timer::new(Metric::PageMap));
        let first = heap.count as u32;
        let pairs = &mut self.contract.borrow_mut().pairs;
        let table = if incremental {
            let delta = cached
                .as_ref()
                .and_then(|t| Some((t.generation, t.image.as_ref()?)))
                .filter(|(_, image)| image.pair_epoch == pairs.epoch)
                .and_then(|(generation, image)| {
                    let (generation, changes) = self.memory.page_changes_since(generation)?;
                    Some((generation, changes, image))
                });
            let (generation, image) = match delta {
                Some((generation, changes, _)) if changes.is_empty() => {
                    let table = cached.as_mut().expect("delta has a cached image");
                    table.generation = generation;
                    return Ok(table.pages.clone());
                }
                Some((generation, changes, previous)) => {
                    let mut image = previous.clone();
                    image.update(&changes, pairs, first);
                    (generation, image)
                }
                None => {
                    let (generation, maps) = self.memory.page_mappings();
                    (generation, addr::PageImage::build(&maps, pairs, first))
                }
            };
            let pages = Rc::new(image.upload(&self.backend, first)?);
            addr::CachedPageTable {
                generation,
                pages,
                image: Some(image),
            }
        } else {
            let (generation, maps) = self.mapping_list();
            let words = addr::build(&maps, pairs, first);
            let pages = Rc::new(Pages::new(&self.backend, words.len() * 4)?);
            pages.write(&words);
            addr::CachedPageTable {
                generation,
                pages,
                image: None,
            }
        };
        let pages = table.pages.clone();
        // Existing submissions retain the Pages buffer they bound and its existing pool leases.
        *cached = Some(table);
        Ok(pages)
    }

    /// The memory of the null view (a page, shown with size 0), made at first use. Borrows the
    /// contract only for the call.
    fn null_view(&self) -> Result<Rc<Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if c.null.is_none() {
            c.null = Some(Rc::new(Pages::new(&self.backend, 1)?));
        }
        Ok(c.null.clone().expect("made above"))
    }

    /// Writes the view pairs the table names into `heap`'s reserved entries (those it lacks).
    fn write_pairs(&self, heap: &NativeHeap<B>) -> Result<(), String> {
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
                Some(key) => {
                    let buffer = self.pool_buffer(key.pool, key.base, key.len as usize)?;
                    let (from, size) = Pairs::span(&key);
                    (buffer, (key.base + from as usize) as *const u8, size)
                }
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
        let mapping = self.memory.mapping_at(a);
        addr::mapped_root_view(mapping.as_ref(), &mut self.contract.borrow_mut().pairs, heap.count as u32, a)
    }

    /// The pool table in title-address order, and its generation: made again only
    /// when the pool table changed.
    fn mapping_list(&self) -> (u64, Rc<[Mapping]>) {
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
    ) -> Result<(), String> {
        let heap = match heap {
            Some(h) => h.clone(),
            None => self.host_heap()?,
        };
        let table = self.memory_table(&heap)?;
        self.write_pairs(&heap)?;
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        p.bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        p.heap = Some(heap);
        Ok(())
    }

    /// What a shader that reads views' title addresses or texture sizes from descriptors is given
    /// after the page table: the view addresses of the heap it reads.
    fn view_address_args(&self, heap: Option<&Rc<NativeHeap<B>>>, p: &mut Prep<B>) -> Result<(), String> {
        let heap = match (&p.heap, heap) {
            (Some(h), _) | (None, Some(h)) => h.clone(),
            (None, None) => self.host_heap()?,
        };
        let table = self.view_addresses(&heap)?;
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        p.bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        p.heap = Some(heap);
        Ok(())
    }

    /// The four dwords of a heap entry in the view addresses: a buffer view's title address
    /// (dword 0, and dword 1 bits 0-15), stride (dword 1 bits 16-29) and record count (dword 2)
    /// ([`super::descriptors::buffer_words`]), a texture view's size fields
    /// ([`crate::descriptor::texture_words`]) with dword 0 (and dword 1 bits 0-15) the host
    /// GPU address of the image's wrapped backing when that memory is mapped, zeros for
    /// anything else.
    fn address_words(&self, view: Option<&crate::descriptor::View>) -> [u32; 4] {
        use crate::descriptor::View;
        let Some(view) = view else { return [0; 4] };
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
        if texture && let Some(mut words) = crate::descriptor::texture_words(view) {
            // The Mac has no title GPU VA: put the host `gpuAddress` of the wrapped pool
            // pages so bindless loads through dword 0 resolve to the right bytes. Tiled
            // layout is still the console's — a load through this address sees tiled
            // bytes, not Metal's linear texels (GPU detile is the other half).
            if let Some(gpu) = self.image_gpu_address(view) {
                words[0] = gpu as u32;
                words[1] = (words[1] & 0xC000_0000) | ((gpu >> 32) as u32 & 0xFFFF);
            }
            return words;
        }
        super::descriptors::buffer_words(view, &resources).unwrap_or([0; 4])
    }

    /// Host GPU address of the title memory an image view names, when that range is wrapped.
    fn image_gpu_address(&self, view: &crate::descriptor::View) -> Option<u64> {
        use crate::descriptor::View;
        let title = match view {
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                let (ptr, _) = crate::resource::texture_memory(*r as crate::object::This)?;
                ptr as u64
            }
            View::Placed(_, res, d) if res[0] != 1 => u64::from(d[10]) | u64::from(d[11]) << 32,
            _ => return None,
        };
        if title == 0 {
            return None;
        }
        let (buf, ptr) = self.resolve(title, 1).ok()?;
        Some(self.backend.gpu_address(&buf, ptr))
    }

    /// The view addresses of `heap` (the translator's root SRV `t1` of the memory space,
    /// `victory_shader::emit`, "View addresses"): per title entry, four dwords of the console
    /// descriptor as far as the host knows them ([`Self::address_words`]), so a shader that walks
    /// a BVH from its SRV's address, or sizes a texture from its descriptor, reads them. 16 bytes
    /// an entry. Made at first use from the heap as the title's memory has it now and kept
    /// current by [`Self::mirror`]. shortcut: an entry the title copied as bytes outside a bound
    /// table keeps its old words until it is mirrored.
    fn view_addresses(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        if let Some(made) = &*heap.addresses.borrow() {
            return Ok(made.clone());
        }
        let pages = Rc::new(Pages::new(&self.backend, heap.count.max(1) * 16)?);
        let step = Self::step(heap.kind);
        for index in 0..heap.count {
            let view = crate::descriptor::view(heap.start + index as u64 * step);
            if view.is_some() {
                pages.write_at(4 * index, &self.address_words(view.as_ref()));
            }
        }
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
            pairs: Default::default(),
            table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            mirrored: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            pending_mirror: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            title_views: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            images: RefCell::new(super::list::Shown::new(0, self.dense_entries)),
            own_buffers: RefCell::new(super::list::OwnShown::new(0, self.dense_entries)),
            spanned: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            unmapped: Default::default(),
            twin_uavs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            twin_srvs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            depth_srvs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            used: Default::default(),
            typed_pending: Default::default(),
            records: Cell::new(super::list::Records::Title(None)),
        });
        self.contract.borrow_mut().heap = Some(heap.clone());
        Ok(heap)
    }

    fn root_args(&self, root: &[Option<Root<B>>], p: &mut Prep<B>) -> Result<(), String> {
        for (i, r) in root.iter().enumerate() {
            let args = std::mem::take(&mut p.root);
            p.root = match r
                .as_ref()
                .ok_or_else(|| format!("root parameter {i} {NEVER_SET}"))?
            {
                Root::Constants(w) => args.constants(w),
                Root::View(a) => {
                    let (buf, ptr) = self.resolve(*a, 1)?;
                    let gpu = self.backend.gpu_address(&buf, ptr);
                    p.bufs.push(buf);
                    args.address(gpu)
                }
                Root::Table(h, at) => args.address(self.backend.heap_address(&h.heap, *at)),
                Root::PendingTable(_) => {
                    return Err(format!("root parameter {i} still pending"));
                }
            };
        }
        Ok(())
    }

    /// `VICTORY_TRACE_TARGETS=1`: the root parameters of the first draws that have vertex buffers,
    /// and the title memory they name (descriptor words, then the first 64 bytes at the address a
    /// constant buffer descriptor holds).
    fn trace_draw(&self, root: &[Option<Root<B>>], binding: Option<&Binding>, dispatch: bool) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
        if !env_set!("VICTORY_TRACE_TARGETS") || N[usize::from(dispatch)].fetch_add(1, Ordering::Relaxed) >= 6 {
            return;
        }
        self.trace_args(root, binding);
    }

    /// `VICTORY_TRACE_ROOT_VALUES=<hash>[,<hash>…]` or `=1`: at submit, for matching pipelines, the
    /// root-constant words and root-CBV dwords the shader binds (sizes and `u32` values only — no
    /// addresses). See [`root_values_filter`]. Off by default; first 8 dispatches per pipeline name.
    fn trace_root_values(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        use super::list::View;
        use std::sync::atomic::{AtomicU32, Ordering};
        let Some(filter) = root_values_filter() else { return };
        let Some(b) = binding else { return };
        if !filter.matches(&b.name) {
            return;
        }
        thread_local! {
            static SEEN: RefCell<std::collections::HashMap<Rc<str>, u32>> = RefCell::default();
        }
        let n = SEEN.with_borrow_mut(|s| {
            let e = s.entry(b.name.clone()).or_insert(0);
            let n = *e;
            if n < 8 {
                *e = n + 1;
            }
            n
        });
        if n >= 8 {
            return;
        }
        static TOTAL: AtomicU32 = AtomicU32::new(0);
        if TOTAL.fetch_add(1, Ordering::Relaxed) >= 512 {
            return;
        }
        let words = filter.dwords;
        for (slot, r) in root.iter().enumerate() {
            match r {
                Some(Root::Constants(c)) => {
                    let take = c.len().min(words);
                    let nonzero = c.iter().take(take).filter(|&&w| w != 0).count();
                    let values: Vec<String> =
                        c.iter().take(take).map(|w| format!("{w:08x}")).collect();
                    tracing::info!(
                        pipeline = &*b.name,
                        slot,
                        len_u32 = c.len(),
                        words = take,
                        nonzero_u32 = nonzero,
                        values = %values.join(" "),
                        "root constant values"
                    );
                }
                Some(Root::View(a)) => {
                    let is_cbv = b.views.iter().any(|&(s, k)| usize::from(s) == slot && k == View::Cbv);
                    if !is_cbv {
                        continue;
                    }
                    let nbytes = words.saturating_mul(4);
                    let mut bytes = vec![0u8; nbytes];
                    let ok = super::safe_read(*a as *const u8, &mut bytes);
                    let nonzero = bytes.chunks(4).filter(|c| c != &[0, 0, 0, 0]).count();
                    let values: Vec<String> = bytes
                        .chunks(4)
                        .map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap())))
                        .collect();
                    tracing::info!(
                        pipeline = &*b.name,
                        slot,
                        readable = ok,
                        words,
                        nonzero_u32 = nonzero,
                        values = %values.join(" "),
                        "root CBV values"
                    );
                }
                _ => {}
            }
        }
    }

    /// `VICTORY_TRACE_ROOT_SPAN[=<bytes>]`: each root SRV or UAV a translated shader binds whose
    /// title range stays linear in its pool for less than `<bytes>` (default 1 MiB) from its address:
    /// what the shader reaches past that is not what the title has there when it reads the root
    /// view through a pair view (`through = "pair"`), linear in the pool. Once per pipeline, root
    /// parameter and mapping; at most 2000 lines of each kind.
    /// Programs reading title memory (`through = "table"`) look each access up in the page table.
    fn trace_root_span(&self, root: &[Option<Root<B>>], binding: Option<&Binding>, groups: &[usize; 3]) {
        use victory_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW};
        static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let Some(limit) = *LIMIT.get_or_init(|| {
            let v = std::env::var("VICTORY_TRACE_ROOT_SPAN").ok()?;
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
                    0 if b.memory && u.root == victory_shader::RootType::Descriptor => ("table", 1),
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
                    for k in 0..4u64 {
                        let handle = base + k * Self::step(h.kind);
                        match crate::descriptor::view(handle) {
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
                Some(Root::PendingTable(h)) => {
                    tracing::info!(slot = i, handle = format!("{h:#x}"), "draw root table still pending")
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
        let handles = root.iter().flatten().filter_map(|r| match r {
            Root::Table(h, at) if h.kind == HeapKind::Resource => Some((h.start, *at as u64)),
            _ => None,
        });
        let mut out: Vec<usize> = handles
            .flat_map(|(start, at)| (0..32).map(move |k| start + (at + k) * Self::step(HeapKind::Resource)))
            .filter_map(|handle| match crate::descriptor::view(handle) {
                Some(crate::descriptor::View::Unordered(r, _, _)) if texture_info_of(r).is_some() => Some(r),
                _ => None,
            })
            .collect();
        out.dedup();
        out
    }

    /// What `root` names, for `VICTORY_TRACE_FLOW`: its root views (`r<slot> <address>`) and, for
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
                    for k in 0..count {
                        if at + k >= h.count {
                            break;
                        }
                        let handle = h.start + (*at + k) as u64 * Self::step(HeapKind::Resource);
                        let Some(view) = crate::descriptor::view(handle) else { continue };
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
    #[cfg(target_os = "macos")]
    pub(super) fn pass_views(&self, root: &[Option<Root<B>>], limits: &[(u8, usize)]) -> (Vec<String>, Vec<String>, usize, Vec<usize>) {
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
            let n = limits.iter().filter(|(s, _)| *s as usize == slot).map(|(_, n)| *n).max().unwrap_or(if limits.is_empty() { 24 } else { 0 });
            // Not past the heap's end; entries the shader names beyond it are counted.
            let past = n.saturating_sub(h.count.saturating_sub(*at));
            if past > 0 {
                reads.push(format!("{slot}.past-heap={past}@{at}/{}", h.count));
            }
            for k in 0..n.min(h.count.saturating_sub(*at)) as u64 {
                match crate::descriptor::view(h.start + (*at as u64 + k) * Self::step(HeapKind::Resource)) {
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
        let (root, limits): (&[Option<Root<B>>], Vec<(u8, usize)>) = match c {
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
                (root.as_slice(), limits)
            }
            Cmd::Dispatch { root, .. } => (root.as_slice(), Vec::new()),
            _ => return,
        };
        let (reads, writes, _, _) = self.pass_views(root, &limits);
        let changed = changed_entries(note, reads.iter().chain(&writes));
        if !changed.is_empty() {
            eprintln!("PASSSUB exec={exec} li={li} ci={ci} changed={changed:?}");
        }
    }

    /// For `VICTORY_TRACE_RECORD_WRITERS`: what the first 64 entries from each of `root`'s tables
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
            for k in 0..64u64 {
                match crate::descriptor::view(h.start + (*at as u64 + k) * Self::step(HeapKind::Resource)) {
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

    /// `VICTORY_TRACE_CONTENT=<dir>`: for the first draws into a depth target, every texture and
    /// constant buffer their descriptor tables hold: its view, the fraction of its title memory
    /// that is non-zero, and (8-bit colour textures) the title memory detiled and the host
    /// texture, written as `<dir>/c<n>_<entry>_{title,host}.ppm`.
    #[inline(never)]
    fn trace_content(&self, root: &[Option<Root<B>>], vertex: &[(usize, u64, u32)], call: &victory_backend::resources::DrawCall, binding: Option<&Binding>, targets: &Targets<B>) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        // `<dir>[,<seconds>[,<format>]]`: from that many seconds after the first draw on; with a
        // format, only the draws into render targets of that title format, boot passes included.
        static OPTIONS: std::sync::OnceLock<Option<(std::path::PathBuf, u64, Option<u32>)>> = std::sync::OnceLock::new();
        let Some((dir, after, only)) = OPTIONS.get_or_init(|| {
            let v = std::env::var_os("VICTORY_TRACE_CONTENT")?.to_string_lossy().into_owned();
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
            (0..8u64).any(|k| match crate::descriptor::view(base + k * Self::step(h.kind)) {
                Some(crate::descriptor::View::Shader(r, _)) => texture_info_of(r).is_some_and(|i| i.width >= 3840),
                _ => false,
            })
        });
        // ... and the fullscreen triangle's (one 96-byte constant buffer and no texture).
        let plain = !root.iter().any(|r| {
            let Some(Root::Table(h, at)) = r else { return false };
            let base = h.start + *at as u64 * Self::step(h.kind);
            (0..8u64).any(|k| match crate::descriptor::view(base + k * Self::step(h.kind)) {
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
                Some(Root::PendingTable(h)) => format!("pending{h:#x}"),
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
            for k in 0..8u64 {
                let handle = base + k * Self::step(h.kind);
                let (key, info, what) = match crate::descriptor::view(handle) {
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
                    self.backend.read_texture(t, 0, 0, &mut px, w * 4, w * hh * 4);
                    ppm(format!("c{n}_{k}_host.ppm"), w, hh, &px, bgra);
                }
            }
        }
    }

    /// For each of `cmds`, the twin copies to run before it (the twin, and whether into the depth
    /// texture), in order; a command that has any starts a pass (`cut`). A command uses the
    /// depth side of a texture as its depth target, as a copy's source or destination, or
    /// through a shader resource view in a table it binds; the twin side through an unordered
    /// access view in one. The side the commands leave newer is kept for the next submission.
    fn twin_copies_before(&self, cmds: &[&Cmd<B>], cut: &mut [bool]) -> Vec<Vec<(Rc<Twin<B>>, bool)>> {
        #[cfg(target_os = "macos")]
        let _twin = Timer::new(Metric::Twin);
        let twins = self.twins.borrow();
        if !twins.values().any(Option::is_some) {
            return Vec::new();
        }
        let of_texture = |t: &Rc<B::Texture>| twins.values().flatten().find(|w| Rc::ptr_eq(&w.depth, t)).cloned();
        let mut pre: Vec<Vec<(Rc<Twin<B>>, bool)>> = vec![Vec::new(); cmds.len()];
        for (k, c) in cmds.iter().enumerate() {
            let mut out = Vec::new();
            let mut need = |t: &Rc<Twin<B>>, side: u8, writes: bool| {
                if let Some(to_depth) = t.need(side) {
                    out.push((t.clone(), to_depth));
                }
                if writes {
                    t.newer.set(side);
                }
            };
            let (root, binding, target) = match c {
                Cmd::Dispatch { root, pso, .. } => (Some(root.as_slice()), pso.binding.as_ref(), None),
                Cmd::Draw { root, binding, targets, .. } => {
                    (Some(root.as_slice()), binding.as_deref(), targets.depth.as_ref())
                }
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
                Cmd::Copy { .. } | Cmd::Fill { .. } | Cmd::Upscale { .. } => (None, None, None),
            };
            // The depth target (or a copy's destination): the depth side, which the command may
            // write (a draw's depth state is not looked at: at worst one copy more).
            let target = target.and_then(of_texture);
            if let Some(t) = &target {
                need(t, twin::DEPTH, true);
            }
            for (slot, r) in root.into_iter().flatten().enumerate() {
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
            if !out.is_empty() {
                // `VICTORY_TRACE_TWIN=1`: each copy, and the kind of command it is for.
                if env_set!("VICTORY_TRACE_TWIN") {
                    let kind = match c {
                        Cmd::Dispatch { .. } => "dispatch",
                        Cmd::Draw { .. } => "draw",
                        Cmd::Clear { .. } => "clear",
                        _ => "copy",
                    };
                    for (t, to_depth) in &out {
                        tracing::info!(submission = self.submissions.get(), command = k, kind, to_depth, size = ?t.size(), planes = t.planes.len(), "twin copy");
                    }
                }
                self.twin_copies.set(self.twin_copies.get() + out.len() as u64);
                cut[k] = true;
                pre[k] = out;
            }
        }
        pre
    }

    /// Fingerprint of a submission's recorded commands (prep identity, not GPU-side bytes).
    /// Covers every field `prep` reads so a false match cannot reuse blit/draw Prep for different
    /// addresses, roots, or targets (that left memory waits unmet and Signals stuck in the FIFO).
    fn encode_stream_fingerprint(lists: &[&NativeList<B>]) -> u64 {
        Self::encode_stream_fingerprint_kind(lists, FingerKind::Full)
    }

    fn encode_stream_fingerprint_kind(lists: &[&NativeList<B>], kind: FingerKind) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        kind.hash(&mut h);
        lists.len().hash(&mut h);
        for l in lists {
            l.cmds.len().hash(&mut h);
            for c in &l.cmds {
                match c {
                    Cmd::Dispatch {
                        pso,
                        root,
                        heaps,
                        groups,
                        threads,
                        indirect,
                        count,
                        records,
                    } => {
                        0u8.hash(&mut h);
                        Rc::as_ptr(pso).hash(&mut h);
                        groups.hash(&mut h);
                        threads.hash(&mut h);
                        if kind != FingerKind::Shape {
                            if kind != FingerKind::NoAddresses {
                                indirect.hash(&mut h);
                                count.hash(&mut h);
                                records.hash(&mut h);
                            }
                            Self::hash_heaps(&mut h, heaps);
                            Self::hash_roots(&mut h, root, kind);
                        }
                    }
                    Cmd::Draw {
                        pso,
                        binding,
                        topology,
                        root,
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
                        1u8.hash(&mut h);
                        Rc::as_ptr(pso).hash(&mut h);
                        match binding {
                            Some(b) => Rc::as_ptr(b).hash(&mut h),
                            None => 0usize.hash(&mut h),
                        }
                        if kind == FingerKind::Shape {
                            continue;
                        }
                        core::mem::discriminant(topology).hash(&mut h);
                        Self::hash_draw_state(&mut h, state);
                        Self::hash_draw_call(&mut h, call);
                        if kind != FingerKind::NoAddresses {
                            vertex.hash(&mut h);
                            index.hash(&mut h);
                            indirect.hash(&mut h);
                            count.hash(&mut h);
                            records.hash(&mut h);
                        }
                        Self::hash_heaps(&mut h, heaps);
                        Self::hash_roots(&mut h, root, kind);
                        targets.color.len().hash(&mut h);
                        for t in &targets.color {
                            Rc::as_ptr(t).hash(&mut h);
                        }
                        match &targets.depth {
                            Some(t) => {
                                true.hash(&mut h);
                                Rc::as_ptr(t).hash(&mut h);
                            }
                            None => false.hash(&mut h),
                        }
                    }
                    Cmd::Copy { dst, src, len } => {
                        2u8.hash(&mut h);
                        if kind != FingerKind::Shape && kind != FingerKind::NoAddresses {
                            dst.hash(&mut h);
                            src.hash(&mut h);
                            len.hash(&mut h);
                        }
                    }
                    Cmd::Fill { dst, len, value } => {
                        3u8.hash(&mut h);
                        if kind != FingerKind::Shape && kind != FingerKind::NoAddresses {
                            dst.hash(&mut h);
                            len.hash(&mut h);
                            value.hash(&mut h);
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
                    } => {
                        4u8.hash(&mut h);
                        if kind != FingerKind::Shape && kind != FingerKind::NoAddresses {
                            Rc::as_ptr(src).hash(&mut h);
                            src_mip.hash(&mut h);
                            src_slice.hash(&mut h);
                            src_origin.hash(&mut h);
                            size.hash(&mut h);
                            Rc::as_ptr(dst).hash(&mut h);
                            dst_mip.hash(&mut h);
                            dst_slice.hash(&mut h);
                            dst_origin.hash(&mut h);
                        }
                    }
                    Cmd::CopyBufferToTexture {
                        src,
                        len,
                        row_pitch,
                        slice_pitch,
                        size,
                        dst,
                        dst_mip,
                        dst_slice,
                        dst_origin,
                    } => {
                        5u8.hash(&mut h);
                        if kind != FingerKind::Shape && kind != FingerKind::NoAddresses {
                            src.hash(&mut h);
                            len.hash(&mut h);
                            row_pitch.hash(&mut h);
                            slice_pitch.hash(&mut h);
                            size.hash(&mut h);
                            Rc::as_ptr(dst).hash(&mut h);
                            dst_mip.hash(&mut h);
                            dst_slice.hash(&mut h);
                            dst_origin.hash(&mut h);
                        }
                    }
                    Cmd::CopyTextureToBuffer {
                        src,
                        src_mip,
                        src_slice,
                        src_origin,
                        size,
                        dst,
                        len,
                        row_pitch,
                        slice_pitch,
                    } => {
                        6u8.hash(&mut h);
                        if kind != FingerKind::Shape && kind != FingerKind::NoAddresses {
                            Rc::as_ptr(src).hash(&mut h);
                            src_mip.hash(&mut h);
                            src_slice.hash(&mut h);
                            src_origin.hash(&mut h);
                            size.hash(&mut h);
                            dst.hash(&mut h);
                            len.hash(&mut h);
                            row_pitch.hash(&mut h);
                            slice_pitch.hash(&mut h);
                        }
                    }
                    Cmd::Clear {
                        color,
                        depth,
                        rects,
                    } => {
                        7u8.hash(&mut h);
                        if kind == FingerKind::Shape {
                            continue;
                        }
                        match color {
                            Some((t, c)) => {
                                true.hash(&mut h);
                                Rc::as_ptr(t).hash(&mut h);
                                for v in c {
                                    v.to_bits().hash(&mut h);
                                }
                            }
                            None => false.hash(&mut h),
                        }
                        match depth {
                            Some((t, d, s)) => {
                                true.hash(&mut h);
                                Rc::as_ptr(t).hash(&mut h);
                                match d {
                                    Some(v) => {
                                        true.hash(&mut h);
                                        v.to_bits().hash(&mut h);
                                    }
                                    None => false.hash(&mut h),
                                }
                                s.hash(&mut h);
                            }
                            None => false.hash(&mut h),
                        }
                        match rects {
                            Some(r) => {
                                true.hash(&mut h);
                                r.len().hash(&mut h);
                                for rect in r.iter() {
                                    rect.left.hash(&mut h);
                                    rect.top.hash(&mut h);
                                    rect.right.hash(&mut h);
                                    rect.bottom.hash(&mut h);
                                }
                            }
                            None => false.hash(&mut h),
                        }
                    }
                    Cmd::Upscale {
                        scaler,
                        color,
                        depth,
                        motion,
                        output,
                        exposure,
                        reactive,
                        jitter,
                        motion_scale,
                        render,
                        reset,
                        pre_exposure,
                        depth_reversed,
                        auto_exposure,
                    } => {
                        8u8.hash(&mut h);
                        if kind == FingerKind::Shape {
                            continue;
                        }
                        scaler.hash(&mut h);
                        Rc::as_ptr(color).hash(&mut h);
                        Rc::as_ptr(depth).hash(&mut h);
                        Rc::as_ptr(motion).hash(&mut h);
                        Rc::as_ptr(output).hash(&mut h);
                        match exposure {
                            Some(t) => Rc::as_ptr(t).hash(&mut h),
                            None => 0usize.hash(&mut h),
                        }
                        match reactive {
                            Some(t) => Rc::as_ptr(t).hash(&mut h),
                            None => 0usize.hash(&mut h),
                        }
                        for v in jitter {
                            v.to_bits().hash(&mut h);
                        }
                        for v in motion_scale {
                            v.to_bits().hash(&mut h);
                        }
                        render.hash(&mut h);
                        reset.hash(&mut h);
                        pre_exposure.to_bits().hash(&mut h);
                        depth_reversed.hash(&mut h);
                        auto_exposure.hash(&mut h);
                    }
                }
            }
        }
        h.finish()
    }

    /// Record whether this stream's fingerprint (full / no-constants / shape) matched an earlier
    /// execute this frame or in the last [`FINGER_RECENT_N`] executes. Cheap; answers whether
    /// encode-replay can ever hit on this workload.
    fn note_stream_fingerprint(&self, lists: &[&NativeList<B>], full: u64) {
        if lists.is_empty() || full == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        let interval = if frame_time::enabled() {
            frame_time::interval_id()
        } else {
            0
        };
        #[cfg(not(target_os = "macos"))]
        let interval = 0u64;

        let mut recent = self.finger_recent.borrow_mut();
        if recent.iter().any(|f| *f == full) {
            self.finger_recent_dup_total
                .set(self.finger_recent_dup_total.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FingerRecent, 1);
        }
        recent.push_back(full);
        while recent.len() > FINGER_RECENT_N {
            recent.pop_front();
        }
        drop(recent);

        let track = |slot: &RefCell<(u64, HashSet<u64>)>, finger: u64, on_dup: &dyn Fn()| {
            let mut g = slot.borrow_mut();
            if g.0 != interval {
                g.0 = interval;
                g.1.clear();
            }
            if !g.1.insert(finger) {
                on_dup();
            }
        };
        track(&self.finger_frame, full, &|| {
            self.finger_dup_total.set(self.finger_dup_total.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FingerDup, 1);
        });
        let no_const = Self::encode_stream_fingerprint_kind(lists, FingerKind::NoConstants);
        track(&self.finger_const_frame, no_const, &|| {
            self.finger_const_dup_total
                .set(self.finger_const_dup_total.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FingerConstDup, 1);
        });
        let no_views = Self::encode_stream_fingerprint_kind(lists, FingerKind::NoRootViews);
        track(&self.finger_view_frame, no_views, &|| {
            self.finger_view_dup_total
                .set(self.finger_view_dup_total.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FingerViewDup, 1);
        });
        let no_addrs = Self::encode_stream_fingerprint_kind(lists, FingerKind::NoAddresses);
        track(&self.finger_addr_frame, no_addrs, &|| {
            self.finger_addr_dup_total
                .set(self.finger_addr_dup_total.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FingerAddrDup, 1);
        });
        let shape = Self::encode_stream_fingerprint_kind(lists, FingerKind::Shape);
        track(&self.finger_shape_frame, shape, &|| {
            self.finger_shape_dup_total
                .set(self.finger_shape_dup_total.get() + 1);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::FingerShapeDup, 1);
        });
    }

    fn hash_heaps(h: &mut impl std::hash::Hasher, heaps: &(Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>)) {
        use std::hash::Hash;
        match &heaps.0 {
            Some(x) => Rc::as_ptr(x).hash(h),
            None => 0usize.hash(h),
        }
        match &heaps.1 {
            Some(x) => Rc::as_ptr(x).hash(h),
            None => 0usize.hash(h),
        }
    }

    fn hash_roots(h: &mut impl std::hash::Hasher, root: &[Option<Root<B>>], kind: FingerKind) {
        use std::hash::Hash;
        root.len().hash(h);
        for r in root {
            match r {
                None => 0u8.hash(h),
                Some(Root::View(v)) => {
                    1u8.hash(h);
                    if kind != FingerKind::NoRootViews {
                        v.hash(h);
                    }
                }
                Some(Root::Constants(c)) => {
                    2u8.hash(h);
                    c.len().hash(h);
                    // Full and address/view ablations still hash constant words; only NoConstants skips them.
                    if kind != FingerKind::NoConstants {
                        c.hash(h);
                    }
                }
                Some(Root::Table(heap, i)) => {
                    3u8.hash(h);
                    Rc::as_ptr(heap).hash(h);
                    i.hash(h);
                }
                Some(Root::PendingTable(handle)) => {
                    4u8.hash(h);
                    handle.hash(h);
                }
            }
        }
    }

    fn hash_draw_call(h: &mut impl std::hash::Hasher, call: &DrawCall) {
        use std::hash::Hash;
        match call {
            DrawCall::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                0u8.hash(h);
                vertex_count.hash(h);
                instance_count.hash(h);
                first_vertex.hash(h);
                first_instance.hash(h);
            }
            DrawCall::Indexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
                wide,
            } => {
                1u8.hash(h);
                index_count.hash(h);
                instance_count.hash(h);
                first_index.hash(h);
                base_vertex.hash(h);
                first_instance.hash(h);
                wide.hash(h);
            }
            DrawCall::Mesh { groups } => {
                2u8.hash(h);
                groups.hash(h);
            }
            DrawCall::Rects => 3u8.hash(h),
        }
    }

    fn hash_draw_state(h: &mut impl std::hash::Hasher, state: &DrawState) {
        use std::hash::Hash;
        match state.viewport {
            Some(v) => {
                true.hash(h);
                v.x.to_bits().hash(h);
                v.y.to_bits().hash(h);
                v.width.to_bits().hash(h);
                v.height.to_bits().hash(h);
                v.min_depth.to_bits().hash(h);
                v.max_depth.to_bits().hash(h);
            }
            None => false.hash(h),
        }
        state.scissor.hash(h);
        state.stencil_ref.hash(h);
        for c in state.blend_factor {
            c.to_bits().hash(h);
        }
    }

    fn remirror_cmd(&self, cmd: &Cmd<B>) {
        match cmd {
            Cmd::Dispatch { root, pso, heaps, .. } => {
                self.remirror_tables(root, pso.binding.as_ref());
                self.materialize_typed_buffers(root, pso.binding.as_ref(), heaps.0.as_ref());
            }
            Cmd::Draw {
                root,
                binding,
                heaps,
                ..
            } => {
                self.remirror_tables(root, binding.as_deref());
                self.materialize_typed_buffers(root, binding.as_deref(), heaps.0.as_ref());
            }
            _ => {}
        }
    }

    /// Whether `a` and `b` share the preparation inputs that `prep` reads for a dispatch or draw
    /// (PSO, binding, root slots, heaps, threads/groups, vertex/index addresses). Indirect and
    /// count addresses may differ: the reuse path re-resolves those.
    fn same_prep_inputs(a: &Cmd<B>, b: &Cmd<B>) -> bool {
        fn roots_eq<B: GraphicsBackend>(a: &[Option<Root<B>>], b: &[Option<Root<B>>]) -> bool {
            if a.len() != b.len() {
                return false;
            }
            a.iter().zip(b).all(|(a, b)| match (a, b) {
                (None, None) => true,
                (Some(Root::View(x)), Some(Root::View(y))) => x == y,
                (Some(Root::Constants(x)), Some(Root::Constants(y))) => x == y,
                (Some(Root::Table(h, i)), Some(Root::Table(g, j))) => Rc::ptr_eq(h, g) && i == j,
                _ => false,
            })
        }
        type BoundHeaps<'a, B> = &'a (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>);
        fn heaps_eq<B: GraphicsBackend>(a: BoundHeaps<'_, B>, b: BoundHeaps<'_, B>) -> bool {
            match (&a.0, &b.0) {
                (None, None) => {}
                (Some(x), Some(y)) if Rc::ptr_eq(x, y) => {}
                _ => return false,
            }
            match (&a.1, &b.1) {
                (None, None) => true,
                (Some(x), Some(y)) => Rc::ptr_eq(x, y),
                _ => false,
            }
        }
        match (a, b) {
            (
                Cmd::Dispatch {
                    pso: pa,
                    root: ra,
                    heaps: ha,
                    groups: ga,
                    threads: ta,
                    ..
                },
                Cmd::Dispatch {
                    pso: pb,
                    root: rb,
                    heaps: hb,
                    groups: gb,
                    threads: tb,
                    ..
                },
            ) => {
                // Groups may differ when the binding does not embed DISPATCH_THREADS in root args.
                let groups_ok = ga == gb
                    || pa.binding.as_ref().is_none_or(|b| {
                        !b.user_data.iter().any(|u| u.slot == victory_shader::emit::DISPATCH_THREADS)
                    });
                Rc::ptr_eq(pa, pb)
                    && ta == tb
                    && groups_ok
                    && heaps_eq(ha, hb)
                    && roots_eq(ra, rb)
            }
            (
                Cmd::Draw {
                    pso: pa,
                    binding: ba,
                    root: ra,
                    heaps: ha,
                    targets: ta,
                    vertex: va,
                    index: ia,
                    state: sa,
                    call: ca,
                    ..
                },
                Cmd::Draw {
                    pso: pb,
                    binding: bb,
                    root: rb,
                    heaps: hb,
                    targets: tb,
                    vertex: vb,
                    index: ib,
                    state: sb,
                    call: cb,
                    ..
                },
            ) => {
                Rc::ptr_eq(pa, pb)
                    && match (ba, bb) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Rc::ptr_eq(x, y),
                        _ => false,
                    }
                    && sa == sb
                    && ca == cb
                    && va == vb
                    && ia == ib
                    && heaps_eq(ha, hb)
                    && roots_eq(ra, rb)
                    && ta.color.len() == tb.color.len()
                    && ta.color.iter().zip(&tb.color).all(|(x, y)| Rc::ptr_eq(x, y))
                    && match (&ta.depth, &tb.depth) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Rc::ptr_eq(x, y),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// Replay `prev` for `cmd` when only the indirect/count record differs (or nothing does).
    fn reuse_prep(&self, cmd: &Cmd<B>, prev: &Prep<B>) -> Result<Prep<B>, String> {
        let mut p = prev.clone();
        match cmd {
            Cmd::Dispatch {
                indirect, count, ..
            }
            | Cmd::Draw {
                indirect, count, ..
            } => {
                if let Some(a) = indirect {
                    p.indirect = Some(self.resolve_or_alias(*a, indirect_size(cmd))?);
                } else {
                    p.indirect = None;
                }
                if let Some((a, index)) = count {
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                } else {
                    p.count = None;
                }
            }
            _ => {}
        }
        Ok(p)
    }

    /// The preparations of records 1 to n - 1 of `cmd` ([`Cmd::Draw::records`]), from `p`, the
    /// first's: each its own record, resolved as the first's, and count index.
    fn more_records(&self, cmd: &Cmd<B>, p: &Prep<B>) -> Vec<Result<Prep<B>, String>> {
        let (Cmd::Draw { indirect: Some(first), count, records: (stride, n), .. }
        | Cmd::Dispatch { indirect: Some(first), count, records: (stride, n), .. }) = cmd
        else {
            return Vec::new();
        };
        (1..*n)
            .map(|i| {
                let mut q = p.clone();
                q.indirect = Some(self.resolve_or_alias(first + u64::from(i) * u64::from(*stride), indirect_size(cmd))?);
                if let (Some((b, at, _)), Some((_, index))) = (&p.count, count) {
                    q.count = Some((b.clone(), *at, index + i));
                }
                Ok(q)
            })
            .collect()
    }

    /// Record one prepared command into `VICTORY_TRACE_FRAME` when that window is open.
    #[cfg(target_os = "macos")]
    fn frame_trace_cmd(&self, cmd: &Cmd<B>, prep: &Prep<B>) {
        if !super::frame_trace::capturing() {
            return;
        }
        match cmd {
            Cmd::Dispatch {
                pso,
                root,
                groups,
                indirect,
                ..
            } => {
                let pipe = pso
                    .binding
                    .as_ref()
                    .map(|b| b.name.as_ref().to_owned())
                    .unwrap_or_else(|| "compute".into());
                let heap = pso.binding.as_ref().is_some_and(|b| b.heap);
                let mut views = Vec::new();
                if let Some(b) = pso.binding.as_ref() {
                    for &(slot, kind) in &b.views {
                        if slot == victory_shader::emit::VIEW_STRIDES {
                            continue;
                        }
                        let Some(Some(Root::View(va))) = root.get(usize::from(slot)) else {
                            continue;
                        };
                        let vk = super::frame_trace::view_kind_from_binding(kind);
                        let bytes = super::frame_trace::dump_title_bytes(
                            &self.memory,
                            *va,
                            vk.cap(),
                        );
                        let gpu_va = self
                            .resolve(*va, 1)
                            .ok()
                            .map(|(buf, ptr)| self.backend.gpu_address(&buf, ptr))
                            .unwrap_or(0);
                        views.push(super::frame_trace::RootViewBlob {
                            title_va: *va,
                            kind: vk,
                            bytes,
                            gpu_va,
                        });
                    }
                } else {
                    for r in root.iter().flatten() {
                        if let Root::View(va) = r {
                            let bytes = super::frame_trace::dump_title_bytes(
                                &self.memory,
                                *va,
                                super::frame_trace::ViewKind::Cbv.cap(),
                            );
                            views.push(super::frame_trace::RootViewBlob {
                                title_va: *va,
                                kind: super::frame_trace::ViewKind::Cbv,
                                bytes,
                                gpu_va: 0,
                            });
                        }
                    }
                }
                super::frame_trace::record_dispatch(super::frame_trace::DispatchRec {
                    pipe,
                    groups: *groups,
                    tpg: pso.threads,
                    root_args: prep.root.0.clone(),
                    views,
                    heap,
                    indirect: indirect.is_some(),
                });
            }
            Cmd::Draw { binding, .. } => {
                let pipe = binding
                    .as_ref()
                    .map(|b| b.name.as_ref())
                    .unwrap_or("draw");
                super::frame_trace::record_draw(pipe);
            }
            Cmd::Copy { .. }
            | Cmd::CopyTexture { .. }
            | Cmd::CopyBufferToTexture { .. }
            | Cmd::CopyTextureToBuffer { .. } => {
                super::frame_trace::record_blit("copy");
            }
            Cmd::Fill { .. } => super::frame_trace::record_blit("fill"),
            Cmd::Clear { .. } => super::frame_trace::record_clear(),
            Cmd::Upscale { .. } => super::frame_trace::note_pass_kind("upscale"),
        }
    }

    fn prep(&self, cmd: &Cmd<B>, ranges: &mut Vec<HeapRange>, check: &mut descriptor_batch::Check) -> Result<Prep<B>, String> {
        let range_start = ranges.len();
        let mut p = Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: vec![],
            vertex: vec![],
            index: None,
            blit: vec![],
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (range_start, range_start),
        };
        self.forget_released();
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
                    p.indirect = Some(self.resolve_or_alias(*a, 12)?);
                }
                if let Some((a, index)) = count {
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                tracing::debug!(?groups, "dispatch");
                if env_set!("VICTORY_TRACE_TARGETS") {
                    static G: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if G.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                        tracing::info!(?groups, threads = ?pso.threads, "dispatch");
                    }
                }
                self.trace_draw(root, pso.binding.as_ref(), true);
                self.trace_root_values(root, pso.binding.as_ref());
                self.trace_root_span(root, pso.binding.as_ref(), groups);
                check.sync_tables(self, root, pso.binding.as_ref());
                {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers(root, pso.binding.as_ref(), heaps.0.as_ref());
                }
                #[cfg(target_os = "macos")]
                let args_timer = Timer::new(Metric::Args);
                match &pso.binding {
                Some(b) => {
                    self.translated_args(root, b, heaps.0.as_ref(), *threads, &mut p)?;
                    if b.memory {
                        self.memory_args(heaps.0.as_ref(), &mut p)?;
                    } else if let Some(h) = p.heap.clone() {
                        self.write_pairs(&h)?;
                    }
                    if b.view_addresses {
                        self.view_address_args(heaps.0.as_ref(), &mut p)?;
                    }
                    let bh = p.heap.clone().or_else(|| heaps.0.clone());
                    push_stage_heap_ranges(
                        &b.heap_access,
                        false,
                        root,
                        bh.as_ref(),
                        &mut p,
                        range_start,
                        ranges,
                    );
                    p.heap_ranges = (range_start, ranges.len());
                }
                None => {
                    self.root_args(root, &mut p)?;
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
                ..
            } => {
                if let Some(a) = indirect {
                    p.indirect = Some(self.resolve_or_alias(*a, indirect_size(cmd))?);
                }
                if let Some((a, index)) = count {
                    let (b, at) = self.resolve_or_alias(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                if !vertex.is_empty() {
                    self.trace_draw(root, binding.as_deref(), false);
                }
                check.sync_tables(self, root, binding.as_deref());
                {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers(root, binding.as_deref(), heaps.0.as_ref());
                }
                self.trace_root_span(root, binding.as_deref(), &[0; 3]);
                self.trace_content(root, vertex, call, binding.as_deref(), targets);
                #[cfg(target_os = "macos")]
                let args_timer = Timer::new(Metric::Args);
                match binding {
                    Some(b) => {
                        self.translated_args(root, b, heaps.0.as_ref(), [u32::MAX; 3], &mut p)?;
                        if b.memory {
                            self.memory_args(heaps.0.as_ref(), &mut p)?;
                        }
                        if b.view_addresses {
                            self.view_address_args(heaps.0.as_ref(), &mut p)?;
                        }
                        if let Some(ps) = &b.ps {
                            let vs_args = std::mem::take(&mut p.root);
                            self.translated_args(root, ps, heaps.0.as_ref(), [u32::MAX; 3], &mut p)?;
                            if ps.memory {
                                self.memory_args(heaps.0.as_ref(), &mut p)?;
                            }
                            if ps.view_addresses {
                                self.view_address_args(heaps.0.as_ref(), &mut p)?;
                            }
                            p.ps_root = Some(std::mem::replace(&mut p.root, vs_args));
                        }
                        if !b.memory && !b.ps.as_ref().is_some_and(|ps| ps.memory)
                            && let Some(h) = p.heap.clone()
                        {
                            self.write_pairs(&h)?;
                        }
                    }
                    None => self.root_args(root, &mut p)?,
                }
                if !matches!(call, DrawCall::Mesh { .. }) {
                    for &(slot, address, size) in vertex {
                        let (buffer, ptr) = self.resolve_span(address, u64::from(size))?;
                        p.vertex.push((slot, buffer, ptr));
                    }
                    if matches!(call, DrawCall::Indexed { .. })
                        && let Some((a, size, _)) = index
                    {
                        p.index = Some(self.resolve_span(*a, u64::from(*size))?);
                    }
                }
                match binding {
                    Some(b) => {
                        let bh = p.heap.clone().or_else(|| heaps.0.clone());
                        push_stage_heap_ranges(
                            &b.heap_access,
                            false,
                            root,
                            bh.as_ref(),
                            &mut p,
                            range_start,
                            ranges,
                        );
                        if let Some(ps_access) = b
                            .ps_heap_access
                            .as_ref()
                            .or_else(|| b.ps.as_ref().map(|ps| &ps.heap_access))
                        {
                            push_stage_heap_ranges(
                                ps_access,
                                true,
                                root,
                                bh.as_ref(),
                                &mut p,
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
                p.blit.push(self.resolve_or_alias(*src, *len as u64)?);
                p.blit.push(self.resolve_or_alias(*dst, *len as u64)?);
            }
            Cmd::Fill { dst, len, .. } => {
                let r = self.resolve_or_alias(*dst, *len as u64)?;
                if self.backend.traces_fills() {
                    self.backend.note_fill(r.1, self.describe_title(*dst, *len));
                }
                p.blit.push(r);
            }
            Cmd::CopyBufferToTexture { src, len, .. } => {
                p.blit.push(self.resolve_or_alias(*src, *len as u64)?);
            }
            Cmd::CopyTextureToBuffer { dst, len, .. } => {
                p.blit.push(self.resolve_or_alias(*dst, *len as u64)?);
            }
            Cmd::CopyTexture { .. } | Cmd::Clear { .. } | Cmd::Upscale { .. } => {}
        }
        Ok(p)
    }

    /// `ExecuteCommandLists` plus the queue's waits and signals: resolve every title address, group
    /// the commands into compute, render and blit passes in order, and queue them. Never waits.
    /// Follow/remirror/prep stay under TITLE (not offlockable); see `reports/pipeline.md`.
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
        #[cfg(target_os = "macos")]
        let split_prepped = super::exec::split() && super::exec::split_commit_prepped();
        #[cfg(not(target_os = "macos"))]
        let split_prepped = false;
        if !split_prepped {
            self.refresh_spans();
        }
        // Pools released since the last look are held from here (`forget_released`).
        self.forget_released();
        if !self.pool_release_hold {
            self.let_go_of_pools();
        }
        // `VICTORY_SUBMIT_TIMING=1`: this submission's CPU time, entry to commit, split into
        // prep (everything before encoding: page following and per-command preparation) and
        // encode+commit (#461).
        let timing = env_set!("VICTORY_SUBMIT_TIMING");
        let t0 = timing.then(std::time::Instant::now);
        // Peek before follow takes dirty: encode-replay when no followed buffer view covers a
        // dirty page (same oracle as change-only follow). Descriptor remirror still runs.
        // Waits/signals still reach submit_passes — prep reuse only skips CPU prep. The fingerprint
        // covers every field prep reads (including EI addresses), so a matching stream is safe
        // even when the submit carries waits/signals or ExecuteIndirect commands (run 960 crashed
        // on a discriminant-only finger that reused the wrong blit Prep).
        let dirty_peek = self.memory.dirty();
        let pool_views_clean = dirty_peek.is_empty()
            || (self.follow_changed
                && !matches!(dirty_peek, super::memory::DirtyRanges::Full)
                && !self.dirty_hits_title_views(&dirty_peek));
        let stream_finger = Self::encode_stream_fingerprint(lists);
        self.note_stream_fingerprint(lists, stream_finger);
        let mut encode_cache: Option<(Vec<Prep<B>>, usize)> = None;
        let mut encode_ranges: Option<Vec<HeapRange>> = None;
        let replay_q = self.encode_replay_queue();
        if self.encode_replay && pool_views_clean && !lists.is_empty() && stream_finger != 0 {
            let mut by_q = self.encode_replay_slots.borrow_mut();
            let slots = by_q.entry(replay_q).or_default();
            if let Some(i) = slots.iter().position(|(f, _, _)| *f == stream_finger) {
                let (_, preps, ranges) = slots.remove(i);
                if !preps.is_empty() {
                    encode_cache = Some((preps, 0));
                    encode_ranges = Some(ranges);
                }
            }
        }
        #[cfg(target_os = "macos")]
        let follow = Timer::new(Metric::Follow);
        // Fence-only executes must not take_dirty (would clear the oracle before real work).
        // Split COMMIT already followed once for the whole effect list.
        // Under POOL_RELEASE_HOLD, follow even for empty lists so held pools can flush/unmap.
        if (!lists.is_empty() && !split_prepped)
            || (self.pool_release_hold && !self.held_pools.borrow().is_empty())
        {
            self.follow_title_pages();
        }
        #[cfg(target_os = "macos")]
        drop(follow);
        if self.pool_release_hold {
            self.let_go_of_pools();
        }
        #[cfg(target_os = "macos")]
        if !split_prepped {
            let _sync = Timer::counted(Metric::Remirror, Metric::Remirrors);
            self.sync_heaps(None);
        }
        let _tables = self.clean_tables.begin(self.table_clean);
        self.prep_scope.set(self.prep_scope.get() + 1);
        // A draw or dispatch that reads a root parameter the title never set is dropped by itself:
        // refusing the whole piece for it also dropped the piece's value writes, and a queue that
        // waits for one of those then holds everything behind it for good. (What the console
        // gives a shader in a root slot the title set nothing in is not known. Slot 255 is not
        // one: it is the translator's view-stride table, which `translated_args` binds.) Any
        // other error drops its command alone too.
        // A dropped command still ends the pass it would have ended: the commands either side of it
        // that it kept apart stay in two passes (`cut`), so the backend still orders their
        // accesses to pool buffers. `VICTORY_TRACE_TARGETS=1` warns at the first drop of each kind.
        let same = |a: &Cmd<B>, b: &Cmd<B>| match (a, b) {
            (Cmd::Dispatch { .. }, Cmd::Dispatch { .. }) => true,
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
            (Cmd::Draw { targets: x, .. }, Cmd::Draw { targets: y, .. }) => x.same(y),
            _ => false,
        };
        let trace = env_set!("VICTORY_TRACE_TARGETS");
        let mut cmds: Vec<&Cmd<B>> = Vec::new();
        let mut preps = Vec::new();
        let mut heap_ranges: Vec<HeapRange> = encode_ranges.unwrap_or_default();
        let mut encode_hit = encode_cache.is_some();
        // One prep per input command (before ExecuteIndirect record expansion). The cache must
        // match input cmds 1:1 so replay can re-run `more_records` the same way as a fresh prep.
        let mut encode_store: Vec<Prep<B>> = Vec::new();
        // Whether a pass ends before the kept command of that index, and the commands dropped since
        // the last kept one.
        let mut cut: Vec<bool> = Vec::new();
        let mut dropped: Vec<&Cmd<B>> = Vec::new();
        // Last kept command and its prep, for `VICTORY_PREP_REUSE` (default on).
        let mut last_kept: Option<(&Cmd<B>, usize)> = None;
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
        for (li, ci, c) in lists
            .iter()
            .enumerate()
            .flat_map(|(li, l)| l.cmds.iter().enumerate().map(move |(ci, c)| (li, ci, c)))
        {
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
            let prepared = match (&mut encode_cache, last_kept) {
                (Some((cache, idx)), _) if *idx < cache.len() => {
                    self.remirror_cmd(c);
                    let replayed = if matches!(c, Cmd::Dispatch { .. } | Cmd::Draw { .. }) {
                        self.reuse_prep(c, &cache[*idx])
                    } else {
                        // Short feed-ahead segments collide fingerprints more often;
                        // reject a blit prep whose shape cannot encode this command.
                        let cached = &cache[*idx];
                        let need = match c {
                            Cmd::Copy { .. } => 2,
                            Cmd::Fill { .. }
                            | Cmd::CopyBufferToTexture { .. }
                            | Cmd::CopyTextureToBuffer { .. } => 1,
                            _ => 0,
                        };
                        if cached.blit.len() < need {
                            Err("encode_replay blit shape mismatch".into())
                        } else {
                            Ok(cached.clone())
                        }
                    };
                    match replayed {
                        Ok(p) => {
                            *idx += 1;
                            self.encode_replayed.set(self.encode_replayed.get() + 1);
                            #[cfg(target_os = "macos")]
                            frame_time::count(Metric::EncodeReplay, 1);
                            Ok(p)
                        }
                        Err(e) => {
                            encode_cache = None;
                            encode_hit = false;
                            heap_ranges.clear();
                            Err(e)
                        }
                    }
                }
                (_, Some((prev, pi)))
                    if self.prep_reuse
                        && matches!(c, Cmd::Dispatch { .. } | Cmd::Draw { .. })
                        && Self::same_prep_inputs(prev, c) =>
                {
                    self.prep_reused.set(self.prep_reused.get() + 1);
                    #[cfg(target_os = "macos")]
                    frame_time::count(Metric::PrepReuse, 1);
                    self.reuse_prep(c, &preps[pi])
                }
                _ => self.prep(c, &mut heap_ranges, &mut batch_check),
            };
            let prepared = match prepared {
                Err(_) if encode_hit => {
                    encode_hit = false;
                    self.prep(c, &mut heap_ranges, &mut batch_check)
                }
                other => other,
            };
            #[cfg(target_os = "macos")]
            if noted {
                self.pass_at_submit(exec, &lists[li].notes, li, ci, c);
            }
            if noted && let Err(e) = &prepared {
                eprintln!("PASSFAIL exec={exec} li={li} ci={ci} err={e}");
            }
            match prepared {
                Ok(p) => {
                    // Only a dispatch that will run writes its views.
                    if let Cmd::Dispatch { root, pso, .. } = c {
                        #[cfg(target_os = "macos")]
                        let _note = Timer::new(Metric::NoteWritten);
                        self.note_written(root, pso.binding.as_ref());
                    }
                    #[cfg(target_os = "macos")]
                    self.frame_trace_cmd(c, &p);
                    cut.push(dropped.drain(..).any(|d| !same(d, c)));
                    // The other records of an `ExecuteIndirect`: the same preparation, each with
                    // its own record (and count index), as if recorded one by one.
                    #[cfg(target_os = "macos")]
                    let more_timer = Timer::new(Metric::MoreRecords);
                    let more = self.more_records(c, &p);
                    #[cfg(target_os = "macos")]
                    drop(more_timer);
                    let idx = preps.len();
                    cmds.push(c);
                    preps.push(p);
                    if self.encode_replay {
                        encode_store.push(preps[idx].clone());
                    }
                    last_kept = Some((c, idx));
                    for q in more {
                        match q {
                            Ok(q) => {
                                #[cfg(target_os = "macos")]
                                self.frame_trace_cmd(c, &q);
                                cut.push(false);
                                let idx = preps.len();
                                cmds.push(c);
                                preps.push(q);
                                last_kept = Some((c, idx));
                            }
                            Err(e) => {
                                self.unmapped.set(self.unmapped.get() + 1);
                                tracing::debug!(error = %e, "native host drops a record at unmapped title memory");
                            }
                        }
                    }
                }
                Err(e)
                    if e.ends_with(NEVER_SET)
                        && matches!(c, Cmd::Draw { .. } | Cmd::Dispatch { .. }) =>
                {
                    self.unset_roots.set(self.unset_roots.get() + 1);
                    // Logged without a switch (the first of each root parameter): such work was
                    // dropped for a whole run unseen (every shader that reads root parameter 255,
                    // the view-stride table, before the host had one).
                    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    if seen.len() < 16 && seen.insert(e.clone()) {
                        tracing::warn!(error = %e, "native host drops work: a draw or dispatch that reads a root parameter the title never set (first time for this parameter; counted as dropped_unset_root in \"native draws so far\")");
                    }
                    drop(seen);
                    dropped.push(c);
                }
                // The GPU cannot reach that memory, so the command is not encoded (no GPU fault),
                // but the rest of the piece still runs: refusing it all dropped its valid
                // dispatches, copies and value writes too, and the title read their buffers stale.
                Err(e) if e.ends_with(NOT_MAPPED) => {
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
                            Cmd::Upscale { .. } => "upscale",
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

        #[cfg(target_os = "macos")]
        drop(prep);
        batch_check.report(self.submissions.get());

        #[cfg(target_os = "macos")]
        let group = Timer::new(Metric::Group);
        // Depth textures with a writable twin: before each command, the copies that bring the
        // side it uses up to date (`super::twin`), in a pass of their own.
        let pre = self.twin_copies_before(&cmds, &mut cut);

        let mut groups = vec![];
        let mut i = 0;
        while i < cmds.len() {
            let mut j = i + 1;
            while j < cmds.len() && !cut[j] && same(cmds[i], cmds[j]) {
                j += 1;
            }
            groups.push(match cmds[i] {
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
                Cmd::Upscale { .. } => {
                    j = i + 1;
                    Group::Upscale(i)
                }
            });
            i = j;
        }

        // Record primary prep for this stream while roots are still filled.
        // Store even when this execute saw pool dirty (so the next clean frame can hit).
        // Primary-only: EI expansions are rebuilt by more_records on replay.
        // Per-queue multi-slot LRU: world ~38 executes/frame thrash a single last-finger slot.
        if self.encode_replay && !encode_store.is_empty() && stream_finger != 0 {
            let mut by_q = self.encode_replay_slots.borrow_mut();
            let slots = by_q.entry(replay_q).or_default();
            slots.retain(|(f, _, _)| *f != stream_finger);
            slots.push((stream_finger, encode_store, heap_ranges.clone()));
            let lim = self.encode_replay_slot_limit.max(1);
            while slots.len() > lim {
                slots.remove(0);
            }
        }
        // Move root args out of prep before borrowing prep buffers into passes (no RootArgs clone).
        let mut roots: Vec<RootArgs> = preps.iter_mut().map(|p| std::mem::take(&mut p.root)).collect();
        let mut ps_roots: Vec<Option<RootArgs>> = preps.iter_mut().map(|p| p.ps_root.take()).collect();
        let mut compute: Vec<Vec<Dispatch<'_, B>>> = Vec::with_capacity(groups.len());
        for g in &groups {
            compute.push(match g {
                Group::Compute(a, b) => {
                    let mut batch = Vec::with_capacity(b - a);
                    for k in *a..*b {
                        let Cmd::Dispatch {
                            pso,
                            heaps: h,
                            groups,
                            ..
                        } = cmds[k]
                        else {
                            unreachable!()
                        };
                        batch.push(Dispatch {
                            pipeline: &pso.pso,
                            root: std::mem::take(&mut roots[k]),
                            resources: preps[k].bufs.iter().map(|b| &**b).collect(),
                            heaps: match &preps[k].heap {
                                Some(m) => Heaps {
                                    resource: Some(&m.heap),
                                    sampler: h.1.as_ref().map(|s| &s.heap),
                                },
                                None => heaps(h),
                            },
                            heap_access: HeapAccess {
                                all_stages: preps[k].heap_all_stages,
                                all_writes: preps[k].heap_all_writes,
                                ranges: &heap_ranges[preps[k].heap_ranges.0..preps[k].heap_ranges.1],
                            },
                            groups: *groups,
                            threads_per_group: pso.threads,
                            indirect: preps[k].indirect.as_ref().map(|(b, p)| (&**b, *p)),
                            count: preps[k].count.as_ref().map(|(b, p, i)| (&**b, *p, *i)),
                        });
                    }
                    batch
                }
                _ => vec![],
            });
        }

        let mut passes: Vec<Pass<'_, B>> = vec![];
        for (n, g) in groups.iter().enumerate() {
            let first = match g {
                Group::Compute(a, _)
                | Group::Blit(a, _)
                | Group::Render(a, _)
                | Group::Clear(a)
                | Group::Upscale(a) => *a,
            };
            if let Some(copies) = pre.get(first).filter(|c| !c.is_empty()) {
                passes.push(Pass::Blit(copies.iter().flat_map(|(t, to_depth)| t.copy(*to_depth)).collect()));
            }
            passes.push(match g {
                Group::Compute(..) => {
                    #[cfg(target_os = "macos")]
                    if super::frame_trace::capturing() {
                        super::frame_trace::note_pass_kind("compute");
                    }
                    Pass::Compute(&compute[n])
                }
                Group::Blit(a, b) => {
                    #[cfg(target_os = "macos")]
                    if super::frame_trace::capturing() {
                        super::frame_trace::note_pass_kind("blit");
                    }
                    Pass::Blit(
                    (*a..*b)
                        .map(|k| match cmds[k] {
                            Cmd::Copy { len, .. } => {
                                let p = &preps[k].blit;
                                BlitOp::Copy {
                                    src: (&*p[0].0, p[0].1),
                                    dst: (&*p[1].0, p[1].1),
                                    len: *len,
                                }
                            }
                            Cmd::Fill { len, value, .. } => {
                                let p = &preps[k].blit[0];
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
                                let p = &preps[k].blit[0];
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
                                let p = &preps[k].blit[0];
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
                        })
                        .collect(),
                    )
                }
                Group::Clear(k) => {
                    #[cfg(target_os = "macos")]
                    if super::frame_trace::capturing() {
                        super::frame_trace::note_pass_kind("clear");
                    }
                    match cmds[*k] {
                    Cmd::Clear {
                        color: Some((target, color)),
                        rects: Some(rects),
                        ..
                    } => Pass::ClearColorRects {
                        target,
                        color: *color,
                        rects,
                    },
                    Cmd::Clear { color, depth, .. } => Pass::Render(RenderPass {
                        color: color
                            .iter()
                            .map(|(t, c)| ColorTarget {
                                texture: &**t,
                                clear: Some(*c),
                            })
                            .collect(),
                        depth: depth.as_ref().map(|(t, d, s)| DepthTarget {
                            texture: &**t,
                            clear: *d,
                            clear_stencil: *s,
                        }),
                        draws: vec![],
                    }),
                    _ => unreachable!(),
                    }
                }
                Group::Upscale(k) => match cmds[*k] {
                    Cmd::Upscale {
                        scaler,
                        color,
                        depth,
                        motion,
                        output,
                        exposure,
                        reactive,
                        jitter,
                        motion_scale,
                        render,
                        reset,
                        pre_exposure,
                        depth_reversed,
                        auto_exposure,
                    } => Pass::Upscale(victory_backend::resources::UpscalePass {
                        scaler: *scaler,
                        color: &**color,
                        depth: &**depth,
                        motion: &**motion,
                        output: &**output,
                        exposure: exposure.as_deref(),
                        reactive: reactive.as_deref(),
                        jitter: *jitter,
                        motion_scale: *motion_scale,
                        render: *render,
                        reset: *reset,
                        pre_exposure: *pre_exposure,
                        depth_reversed: *depth_reversed,
                        auto_exposure: *auto_exposure,
                    }),
                    _ => unreachable!(),
                },
                Group::Render(a, b) => {
                    #[cfg(target_os = "macos")]
                    if super::frame_trace::capturing() {
                        super::frame_trace::note_pass_kind("render");
                    }
                    let Cmd::Draw {
                        targets: Targets { color, depth },
                        ..
                    } = cmds[*a]
                    else {
                        unreachable!()
                    };
                    let mut draws = Vec::with_capacity(b - a);
                    for k in *a..*b {
                        let Cmd::Draw {
                            pso,
                            topology,
                            heaps: h,
                            state,
                            call,
                            ..
                        } = cmds[k]
                        else {
                            unreachable!()
                        };
                        draws.push(Draw {
                            pipeline: &**pso,
                            topology: *topology,
                            state: *state,
                            root: std::mem::take(&mut roots[k]),
                            fragment_root: ps_roots[k].take(),
                            object_root: None,
                            heaps: match &preps[k].heap {
                                Some(m) => Heaps {
                                    resource: Some(&m.heap),
                                    sampler: h.1.as_ref().map(|s| &s.heap),
                                },
                                None => heaps(h),
                            },
                            heap_access: HeapAccess {
                                all_stages: preps[k].heap_all_stages,
                                all_writes: preps[k].heap_all_writes,
                                ranges: &heap_ranges[preps[k].heap_ranges.0..preps[k].heap_ranges.1],
                            },
                            resources: preps[k].bufs.iter().map(|b| &**b).collect(),
                            vertex_buffers: preps[k]
                                .vertex
                                .iter()
                                .map(|(slot, b, p)| (*slot, &**b, *p))
                                .collect(),
                            index_buffer: preps[k].index.as_ref().map(|(b, p)| (&**b, *p)),
                            call: *call,
                            indirect: preps[k].indirect.as_ref().map(|(b, p)| (&**b, *p)),
                            count: preps[k].count.as_ref().map(|(b, p, i)| (&**b, *p, *i)),
                        });
                    }
                    Pass::Render(RenderPass {
                        color: color
                            .iter()
                            .map(|t| ColorTarget {
                                texture: &**t,
                                clear: None,
                            })
                            .collect(),
                        depth: depth.as_ref().map(|t| DepthTarget {
                            texture: &**t,
                            clear: None,
                            clear_stencil: None,
                        }),
                        draws,
                    })
                }
            });
        }
        #[cfg(target_os = "macos")]
        drop(group);
        // Every pool buffer the work reaches is resident for the queue's work from now on (once).
        #[cfg(target_os = "macos")]
        let resident = Timer::new(Metric::Resident);
        let mut buffers: Vec<&B::Buffer> = Vec::new();
        for p in &preps {
            buffers.extend(p.bufs.iter().map(|b| &**b));
            buffers.extend(p.vertex.iter().map(|(_, buffer, _)| &**buffer));
            buffers.extend(p.index.iter().map(|b| &*b.0));
            buffers.extend(p.blit.iter().map(|b| &*b.0));
            buffers.extend(p.indirect.iter().map(|b| &*b.0));
            buffers.extend(p.count.iter().map(|b| &*b.0));
        }
        #[cfg(target_os = "macos")]
        let resident_result = if super::exec::title_free() {
            super::exec::with_residency_order(|| self.backend.make_resident(queue, &buffers))
        } else {
            self.backend.make_resident(queue, &buffers)
        };
        #[cfg(not(target_os = "macos"))]
        let resident_result = self.backend.make_resident(queue, &buffers);
        if let Err(e) = resident_result {
            tracing::warn!(error = %e, "pool buffers were not made resident");
        }
        #[cfg(target_os = "macos")]
        drop(resident);
        self.passes.set(self.passes.get() + passes.len() as u64);
        #[cfg(target_os = "macos")]
        let _backend = Timer::new(Metric::Backend);
        let t_encode = t0.map(|_| std::time::Instant::now());
        let gpu_waits: Vec<(&B::Fence, u64)> = waits.iter().map(|(f, v)| (&***f, *v)).collect();
        let submitted = self.backend.submit_passes(
            queue,
            &PassSubmission {
                waits: &gpu_waits,
                passes: &passes,
                signals,
            },
        );
        if let Some(t0) = t0 {
            let total = t0.elapsed();
            let submit = t_encode.map(|t| t.elapsed()).unwrap_or_default();
            let prep = total.checked_sub(submit).unwrap_or_default();
            tracing::info!("{}", submit_timing_line(lists.len(), cmds.len(), prep, submit));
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
            for group in &groups {
                let Group::Blit(a, b) = group else { continue };
                for k in *a..*b {
                    let Cmd::Fill { len, value, .. } = cmds[k] else { continue };
                    let (buffer, ptr) = &preps[k].blit[0];
                    fills.push(HeldFill {
                        len: *len,
                        value: *value,
                        buffer: Rc::clone(buffer),
                        ptr: (*ptr).cast_mut(),
                    });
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
        submitted.map_err(|e| e.to_string())
    }

    /// Pays held fills of submissions that never committed whose waits are now reached, oldest
    /// first; stops at the first whose waits are not. Returns (paid submissions, still held).
    pub fn pay_held_fills(&self) -> (usize, usize) {
        let mut held = self.held_fills.borrow_mut();
        let mut paid = 0;
        while let Some(front) = held.front() {
            if !front
                .waits
                .iter()
                .all(|(f, v)| self.backend.completed(f) >= *v)
            {
                break;
            }
            let front = held.pop_front().expect("front exists");
            for fill in &front.fills {
                let _pin = &fill.buffer;
                victory_platform::host_writes::note_host_write(
                    victory_platform::host_writes::HostWriter::UncommittedFill,
                    fill.ptr as usize,
                    fill.len,
                );
                // SAFETY: `_pin` keeps the pool pages from hold time mapped; ptr is that range.
                // Do not re-resolve the title VA — a remap would retarget the write.
                unsafe { std::ptr::write_bytes(fill.ptr, fill.value, fill.len) };
            }
            paid += 1;
        }
        if paid > 0 {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        (paid, held.len())
    }

    /// Whether fills of a submission that never committed wait for a fence value (#484).
    pub fn holds_fills(&self) -> bool {
        !self.held_fills.borrow().is_empty()
    }

    /// Pays on the CPU the value writes of lists that will never reach the GPU (#532 / #80).
    pub fn pay_fills_on_cpu(&self, lists: &[&NativeList<B>]) -> usize {
        let mut paid = 0usize;
        for c in lists.iter().flat_map(|l| &l.cmds) {
            let Cmd::Fill { dst, len, value } = c else { continue };
            match self.resolve_or_alias(*dst, *len as u64) {
                Ok((_, ptr)) => {
                    victory_platform::host_writes::note_host_write(
                        victory_platform::host_writes::HostWriter::UncommittedFill,
                        ptr as usize,
                        *len,
                    );
                    // SAFETY: the range lies inside a mapped pool's title memory: it resolved.
                    unsafe { std::ptr::write_bytes(ptr.cast_mut(), *value, *len) };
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
}

/// `VICTORY_TRACE_ROOT_VALUES` filter: pipeline-name substrings (shader hashes) and how many `u32`
/// words to print. `=1` / `=*` matches every pipeline; default word count is 48 (covers CBV dword 42).
#[derive(Clone, Debug, PartialEq, Eq)]
struct RootValuesFilter {
    all: bool,
    hashes: Vec<String>,
    dwords: usize,
}

impl RootValuesFilter {
    fn matches(&self, pipeline: &str) -> bool {
        self.all || self.hashes.iter().any(|h| !h.is_empty() && pipeline.contains(h.as_str()))
    }
}

fn root_values_filter() -> Option<&'static RootValuesFilter> {
    static FILTER: std::sync::OnceLock<Option<RootValuesFilter>> = std::sync::OnceLock::new();
    FILTER
        .get_or_init(|| {
            let raw = std::env::var("VICTORY_TRACE_ROOT_VALUES").ok()?;
            Some(parse_root_values_filter(&raw))
        })
        .as_ref()
}

fn parse_root_values_filter(raw: &str) -> RootValuesFilter {
    let mut dwords = 48usize;
    let mut hashes = Vec::new();
    let mut all = false;
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(n) = part.strip_prefix("dwords=") {
            if let Ok(v) = n.parse::<usize>() {
                dwords = v.clamp(1, 256);
            }
            continue;
        }
        if part == "1" || part == "*" {
            all = true;
            continue;
        }
        hashes.push(part.to_ascii_lowercase());
    }
    if hashes.is_empty() && !all {
        // Bare `VICTORY_TRACE_ROOT_VALUES=1` already handled; empty / unknown → all.
        all = true;
    }
    RootValuesFilter { all, hashes, dwords }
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
#[cfg(target_os = "macos")]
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

/// The pass trace's name for a shader-resource view the host has no texture for: a buffer the host
/// knows (`<key>:buf`), a null resource with its view description's format and dimension
/// (`null:f<format>:dim<dimension>`, read as zeros), or anything else (`<key>:untracked`).
/// The entries (`<slot>.<index>=<view>`) of `now` that a `PASS` note does not hold as they are.
#[cfg(any(test, target_os = "macos"))]
fn changed_entries<'a>(note: &str, now: impl Iterator<Item = &'a String>) -> Vec<&'a String> {
    now.filter(|e| !note.contains(&format!("\"{e}\""))).collect()
}

/// The `VICTORY_SUBMIT_TIMING=1` line for one `ExecuteCommandLists` (#461): the submission's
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
fn an_entry_rewritten_after_recording_is_listed_at_submit() {
    let note = r#"kind=draw rd=["1.29=0x10:f54:240x135@0xa0", "1.30=null:f34:dim4"] wr=[]"#;
    let now = ["1.29=0x10:f54:240x135@0xa0".to_owned(), "1.30=0x20:f34:1280x720@0xb0".to_owned()];
    assert_eq!(changed_entries(note, now.iter()), [&now[1]]);
    // A prefix of an entry is not that entry.
    assert_eq!(changed_entries(r#"rd=["1.3=0x2"]"#, ["1.3=0x".to_owned()].iter()).len(), 1);
}

#[test]
fn root_values_filter_matches_hash_substrings_and_dwords() {
    let f = parse_root_values_filter("d95f558b98c9a026,2a9c3a0930911a90,dwords=64");
    assert!(!f.all);
    assert_eq!(f.dwords, 64);
    assert!(f.matches("d95f558b98c9a026"));
    assert!(f.matches("cs:d95f558b98c9a026"));
    assert!(f.matches("2a9c3a0930911a90"));
    assert!(!f.matches("08aeb5e5c0096fb6"));
    let all = parse_root_values_filter("1");
    assert!(all.all && all.matches("anything"));
    assert_eq!(parse_root_values_filter("dwords=8").dwords, 8);
}

#[cfg(any(test, target_os = "macos"))]
fn untextured_srv(r: usize, buffer: bool, desc: Option<[u32; 10]>) -> String {
    match (r, desc) {
        (0, Some(d)) => format!("null:f{}:dim{}", d[0], d[1]),
        (0, None) => "null".into(),
        _ if buffer => format!("{r:#x}:buf"),
        _ => format!("{r:#x}:untracked"),
    }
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
/// `VICTORY_TRACE_HEAP_SET=<frames>`: report what the heaps keep resident that no bound table has
/// named for that many frames (diagnostics; [`NativeHost::heap_set_report`]).
pub(crate) fn heap_set_trace() -> Option<u32> {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_TRACE_HEAP_SET").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0))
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

/// `VICTORY_DIRTY_INDEX`: off (nested scan), `1` (sorted dirty index), `check` (both; scan wins on mismatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirtyIndexMode {
    Off,
    Use,
    Check,
}

fn dirty_index_mode() -> DirtyIndexMode {
    static MODE: std::sync::OnceLock<DirtyIndexMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_DIRTY_INDEX").ok().as_deref() {
        None | Some("" | "0") => DirtyIndexMode::Off,
        Some("check") => DirtyIndexMode::Check,
        Some(_) => DirtyIndexMode::Use,
    })
}

/// `VICTORY_DIRTY_ONCE`: off / `1` (one follow scan + first-hit emptiness) / `check`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirtyOnceMode {
    Off,
    Use,
    Check,
}

fn dirty_once_mode() -> DirtyOnceMode {
    static MODE: std::sync::OnceLock<DirtyOnceMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_DIRTY_ONCE").ok().as_deref() {
        None | Some("" | "0") => DirtyOnceMode::Off,
        Some("check") => DirtyOnceMode::Check,
        Some(_) => DirtyOnceMode::Use,
    })
}

/// 16 KiB-aligned `[base, end)` for a title wrap — same rounding as [`NativeHost::alias_range`].
fn title_view_alias_range(addr: u64, len: u64) -> Option<(u64, u64)> {
    const PAGE: u64 = 1 << 14;
    if addr == 0 || len == 0 {
        return None;
    }
    let end = addr.checked_add(len)?.checked_add(PAGE - 1)? & !(PAGE - 1);
    Some((addr & !(PAGE - 1), end))
}

/// Page-round dirty ranges (4 KiB), sort by start, coalesce overlaps/touches.
fn coalesce_dirty_index(ranges: &[(usize, usize)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges
        .iter()
        .filter_map(|&(a, e)| {
            if e <= a {
                return None;
            }
            let ds = (a & !0xfff) as u64;
            let de = ((e + 0xfff) & !0xfff) as u64;
            (ds < de).then_some((ds, de))
        })
        .collect();
    v.sort_unstable_by_key(|&(s, _)| s);
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (s, e) in v {
        if let Some(last) = out.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        out.push((s, e));
    }
    out
}

/// Whether `[base, end)` overlaps any coalesced dirty interval (sorted, non-overlapping).
fn dirty_index_hits(index: &[(u64, u64)], base: u64, end: u64) -> bool {
    if base >= end || index.is_empty() {
        return false;
    }
    // First range with start >= end; previous is the only coalesced candidate that can overlap.
    let i = index.partition_point(|&(s, _)| s < end);
    i > 0 && base < index[i - 1].1
}

/// Nested scan: each view × each dirty range (legacy path).
fn dirty_candidates_scan(views: &[(u64, usize, u64, u64)], ranges: &[(usize, usize)]) -> Vec<(u64, usize)> {
    let mut out: Vec<(u64, usize)> = Vec::new();
    for &(heap, index, addr, len) in views {
        let Some((base, end)) = title_view_alias_range(addr, len) else {
            continue;
        };
        let hit = ranges.iter().any(|&(a, e)| {
            let ds = (a & !0xfff) as u64;
            let de = ((e + 0xfff) & !0xfff) as u64;
            ds < end && base < de
        });
        if hit {
            out.push((heap, index));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// First-hit form of [`dirty_candidates_scan`] (no sort/dedup).
fn dirty_candidates_any(views: &[(u64, usize, u64, u64)], ranges: &[(usize, usize)]) -> bool {
    for &(_, _, addr, len) in views {
        let Some((base, end)) = title_view_alias_range(addr, len) else {
            continue;
        };
        if ranges.iter().any(|&(a, e)| {
            let ds = (a & !0xfff) as u64;
            let de = ((e + 0xfff) & !0xfff) as u64;
            ds < end && base < de
        }) {
            return true;
        }
    }
    false
}

/// First-hit form of [`dirty_candidates_index`].
fn dirty_candidates_any_indexed(views: &[(u64, usize, u64, u64)], ranges: &[(usize, usize)]) -> bool {
    let index = coalesce_dirty_index(ranges);
    views.iter().any(|&(_, _, addr, len)| {
        title_view_alias_range(addr, len).is_some_and(|(base, end)| dirty_index_hits(&index, base, end))
    })
}

/// Sort/coalesce dirty once, binary-search per view. No per-page owner map on remirror.
fn dirty_candidates_index(views: &[(u64, usize, u64, u64)], ranges: &[(usize, usize)]) -> Vec<(u64, usize)> {
    let index = coalesce_dirty_index(ranges);
    if index.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(u64, usize)> = Vec::new();
    for &(heap, idx, addr, len) in views {
        let Some((base, end)) = title_view_alias_range(addr, len) else {
            continue;
        };
        if dirty_index_hits(&index, base, end) {
            out.push((heap, idx));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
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
        // Gap so adjacent-pool coalesce does not fold into one map entry.
        h.memory().mapped(0x7002_0000, 0x1_0000, &pool, 0x2_0000);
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

    /// Emptiness of the full candidate set matches first-hit any() (DIRTY_ONCE oracle).
    #[test]
    fn dirty_once_any_matches_full_candidate_emptiness() {
        const ALIAS: u64 = 1 << 14;
        let views = vec![
            (1u64, 0usize, 0x1000u64, 1u64),
            (1, 1, ALIAS - 1, 1),
            (1, 2, ALIAS, 0x100),
            (2, 0, 0x8000_1000, 0x200),
            (0, 0, 0u64, 0x1000u64),
        ];
        let hit = vec![(0x3000usize, 0x3001)];
        let miss = vec![(0x9000_0000usize, 0x9000_1000)];
        assert_eq!(
            !dirty_candidates_scan(&views, &hit).is_empty(),
            dirty_candidates_any(&views, &hit)
        );
        assert_eq!(
            !dirty_candidates_scan(&views, &miss).is_empty(),
            dirty_candidates_any(&views, &miss)
        );
        assert_eq!(
            !dirty_candidates_index(&views, &hit).is_empty(),
            dirty_candidates_any_indexed(&views, &hit)
        );
        assert_eq!(
            !dirty_candidates_index(&views, &miss).is_empty(),
            dirty_candidates_any_indexed(&views, &miss)
        );
    }

    /// 16 KiB alias edges: view at +0x1000 rounds down; dirty just below / at the rounded end.
    #[test]
    fn dirty_index_matches_scan_on_alias_rounding_edges() {
        const ALIAS: u64 = 1 << 14;
        let views = vec![
            // [0x1000, 0x1001) → alias [0, 0x4000)
            (1u64, 0usize, 0x1000u64, 1u64),
            // touches alias end from below via dirty page-round
            (1, 1, ALIAS - 1, 1),
            // starts exactly at next alias page — must miss dirty ending at ALIAS
            (1, 2, ALIAS, 0x100),
            (2, 0, 0x8000_1000, 0x200),
            (0, 0, 0u64, 0x1000u64), // addr 0 skipped
        ];
        let ranges = vec![
            (0x3000usize, 0x3001),           // inside first alias
            (0x3fff, 0x4000),                // ends at alias end (half-open: still inside [0,4000))
            (0x4000, 0x4001),                // starts at alias end — miss view 0/1, hit view 2
            (0x8000_0000, 0x8000_0001),      // page-rounds into 0x8000_1000's alias [0x8000_0000, 0x8000_4000)
            (0x9000_0000, 0x9000_1000),      // hits nothing
        ];
        let scan = dirty_candidates_scan(&views, &ranges);
        let index = dirty_candidates_index(&views, &ranges);
        assert_eq!(scan, index);
        assert_eq!(scan, vec![(1, 0), (1, 1), (1, 2), (2, 0)]);
    }

    /// 10k views × 1k dirty ranges: index equals scan (incl. edge overlaps); fails without index path.
    #[test]
    fn dirty_index_matches_scan_on_10k_views_x_1k_ranges() {
        const VIEWS: usize = 10_000;
        const RANGES: usize = 1_000;
        const STRIDE: u64 = 1 << 20; // 1 MiB apart so aliases do not merge
        let mut views = Vec::with_capacity(VIEWS);
        for i in 0..VIEWS {
            let addr = 0x1000_0000 + i as u64 * STRIDE + 0x1800; // not 16 KiB aligned
            let len = if i % 7 == 0 { 1 } else { 0x2000 + (i as u64 % 0x1000) };
            views.push((i as u64 / 64, i % 64, addr, len));
        }
        let mut ranges = Vec::with_capacity(RANGES);
        // Hits: first, last, mid views; also a range that only overlaps via 4 KiB page round.
        for i in 0..RANGES {
            let kind = i % 5;
            let (a, e) = match kind {
                0 => {
                    let v = i % VIEWS;
                    let base = 0x1000_0000 + v as u64 * STRIDE;
                    (base as usize + 0x10, base as usize + 0x20)
                }
                1 => {
                    // Just below next view's alias floor — should miss that view.
                    let v = (i * 3) % VIEWS;
                    let next = 0x1000_0000 + v as u64 * STRIDE;
                    (next as usize - 0x20, next as usize - 0x10)
                }
                2 => {
                    // Touches alias end from inside via unaligned dirty end.
                    let v = (i * 5) % VIEWS;
                    let alias_end = (0x1000_0000 + v as u64 * STRIDE + 0x1800 + 0x2000 + 0x3fff) & !0x3fff;
                    (alias_end as usize - 1, alias_end as usize)
                }
                3 => (0xdead_0000 + i * 0x1000, 0xdead_0000 + i * 0x1000 + 0x100),
                _ => {
                    let v = VIEWS - 1 - (i % 17);
                    let base = 0x1000_0000 + v as u64 * STRIDE + 0x3f00;
                    (base as usize, base as usize + 0x80)
                }
            };
            ranges.push((a, e.max(a + 1)));
        }
        // Unsorted / non-coalesced on purpose (PoolTable only coalesces with last).
        ranges.swap(0, RANGES / 2);
        ranges.swap(1, RANGES - 1);

        let scan = dirty_candidates_scan(&views, &ranges);
        let index = dirty_candidates_index(&views, &ranges);
        assert_eq!(scan, index, "index must match nested scan on 10k×1k");
        assert!(!scan.is_empty(), "fixture must produce hits");
        // Index must stay well under nested scan time on this shape.
        let t0 = std::time::Instant::now();
        for _ in 0..8 {
            std::hint::black_box(dirty_candidates_scan(&views, &ranges));
        }
        let scan_ns = t0.elapsed().as_nanos();
        let t1 = std::time::Instant::now();
        for _ in 0..8 {
            std::hint::black_box(dirty_candidates_index(&views, &ranges));
        }
        let index_ns = t1.elapsed().as_nanos();
        assert!(
            index_ns * 4 < scan_ns,
            "index should be much faster than scan (scan={scan_ns}ns index={index_ns}ns)"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "mirror_tests.rs"]
pub(super) mod mirror_tests;
