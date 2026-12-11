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
use baremetal_core::fast_hash::{FxHashMap, FxHashSet, HashMap as CacheMap, HashSet as CacheSet};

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
    pool_mark: Option<u64>,
    waits: Vec<(Arc<AtomicBool>, Option<u64>)>,
}

#[cfg(target_os = "macos")]
impl HeldMemory {
    fn is_ready<B: DescriptorBackend>(&self, backend: &B) -> bool {
        pool_may_go(self.pool_mark, |mark| backend.work_done(mark))
            && self.waits.iter().all(|(rel, mark)| {
                rel.load(Ordering::Acquire) && pool_may_go(*mark, |mark| backend.work_done(mark))
            })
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

type DepthTextures<T> = RefCell<CacheMap<usize, (Rc<T>, TextureDesc)>>;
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

/// `BAREMETAL_ARGS_MEMO`: what root views resolved to, for the pool-table generation and pair-slot
/// epoch in `at`; a change of either empties it.
struct ArgsMemo<B: DescriptorBackend> {
    at: (u64, u64),
    /// Root view address: its pool buffer and GPU address.
    bufs: FxHashMap<u64, (Rc<B::Buffer>, u64)>,
    /// Root view address and heap size: the pair and offset the shader is given.
    views: FxHashMap<(u64, usize), (u32, u32)>,
}
impl<B: DescriptorBackend> ArgsMemo<B> {
    fn revalidate(&mut self, generation: u64, epoch: u64) {
        if self.at != (generation, epoch) {
            self.at = (generation, epoch);
            self.bufs.clear();
            self.views.clear();
        }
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
    /// Weak: the cache never keeps a pool buffer alive.
    buf: std::rc::Weak<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    words: [u64; 3],
}

/// Resolutions by view ticket (index, generation). All are valid for `generation` only: the
/// signatures, mappings and buffers they came from change with the pool table's generation.
struct EntryCache<Buf> {
    generation: u64,
    map: FxHashMap<u64, EntryHit<Buf>>,
}
impl<Buf> Default for EntryCache<Buf> {
    fn default() -> Self { Self { generation: u64::MAX, map: FxHashMap::default() } }
}
/// Resolutions kept at most; a full cache starts over.
const ENTRY_CACHE_LIMIT: usize = 1 << 18;

/// What a table scan found a record to be before mirroring it, decoded under one lock of the
/// view table for the whole table ([`NativeHost::classify`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quick {
    /// A kind only the general path writes (images, samplers, null and typed buffer views).
    General,
    /// No view, or one that decodes to nothing now: the entry keeps what it shows.
    Nothing { kind: Nothing, words: Option<([u32; 8], u32)> },
    /// A plain buffer view (constant buffer or raw / structured view that needs no typed view):
    /// its title range, the resource its stamp follows, and its address and stride words.
    Buffer { addr: u64, size: u32, key: Option<usize>, constant: bool, words: Option<([u32; 8], u32)> },
    /// A null buffer view (`addr == 0`): writes the shared null view without general-path decode.
    Null { fixed: bool, key: Option<usize>, words: Option<([u32; 8], u32)> },
    /// A null image view (`resource == 0`): clears the slot without general-path decode.
    ImageNull { key: Option<usize> },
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

/// O(1) sparse slot table: `pages[idx >> 10][idx & 1023]` (empty pages = one `None`).
pub(crate) mod paged_slots {
    pub const PAGE: usize = 1024;

    #[derive(Clone)]
    pub struct PagedSlots<T> {
        pages: Vec<Option<Box<[Option<T>]>>>,
        live_pages: Vec<usize>,
        occupied: usize,
    }

    impl<T> Default for PagedSlots<T> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<T> PagedSlots<T> {
        pub fn new() -> Self {
            Self {
                pages: Vec::new(),
                live_pages: Vec::new(),
                occupied: 0,
            }
        }

        #[inline]
        fn page_i(index: usize) -> usize {
            index >> 10
        }

        #[inline]
        fn slot_i(index: usize) -> usize {
            index & (PAGE - 1)
        }

        #[inline]
        fn ensure_page_slot(&mut self, index: usize) {
            let p = Self::page_i(index);
            if p >= self.pages.len() {
                self.pages.resize_with(p + 1, || None);
            }
        }

        #[inline]
        fn make_page(&mut self, p: usize) -> &mut [Option<T>] {
            if self.pages[p].is_none() {
                let page: Box<[Option<T>]> =
                    std::iter::repeat_with(|| None).take(PAGE).collect();
                self.pages[p] = Some(page);
                self.live_pages.push(p);
            }
            self.pages[p].as_mut().expect("page just made").as_mut()
        }

        #[inline]
        pub fn get(&self, index: usize) -> Option<&T> {
            let page = self.pages.get(Self::page_i(index))?.as_ref()?;
            page.get(Self::slot_i(index))?.as_ref()
        }

        #[inline]
        pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
            let page = self.pages.get_mut(Self::page_i(index))?.as_mut()?;
            page.get_mut(Self::slot_i(index))?.as_mut()
        }

        #[inline]
        pub fn contains_key(&self, index: usize) -> bool {
            self.get(index).is_some()
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.occupied
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.occupied == 0
        }

        pub fn pages_allocated(&self) -> usize {
            self.live_pages.len()
        }

        #[inline]
        pub fn insert(&mut self, index: usize, value: T) -> Option<T> {
            self.ensure_page_slot(index);
            let p = Self::page_i(index);
            let slot = &mut self.make_page(p)[Self::slot_i(index)];
            let old = slot.replace(value);
            if old.is_none() {
                self.occupied += 1;
            }
            old
        }

        #[inline]
        pub fn remove(&mut self, index: usize) -> Option<T> {
            let p = Self::page_i(index);
            let page = self.pages.get_mut(p)?.as_mut()?;
            let old = page.get_mut(Self::slot_i(index))?.take();
            if old.is_some() {
                self.occupied -= 1;
            }
            old
        }

        pub fn clear(&mut self) {
            for &p in &self.live_pages {
                self.pages[p] = None;
            }
            self.live_pages.clear();
            self.occupied = 0;
        }

        pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> + '_ {
            self.pages.iter().enumerate().flat_map(|(p, page)| {
                page.iter().flat_map(move |slots| {
                    slots.iter().enumerate().filter_map(move |(i, slot)| {
                        slot.as_ref().map(|v| ((p << 10) | i, v))
                    })
                })
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use baremetal_core::fast_hash::FxHashMap;
        use std::hint::black_box;
        use std::time::Instant;

        #[test]
        fn sparse_high_index_parity_with_hashmap() {
            let mut dense = PagedSlots::new();
            let mut hash = FxHashMap::default();
            let idx = 1_200_000usize;
            assert_eq!(dense.insert(idx, 42u32), hash.insert(idx, 42));
            assert_eq!(dense.get(idx), hash.get(&idx));
            assert_eq!(dense.get_mut(idx).copied(), hash.get_mut(&idx).copied());
            assert_eq!(dense.contains_key(idx), hash.contains_key(&idx));
            assert_eq!(dense.len(), hash.len());
            *dense.get_mut(idx).unwrap() = 7;
            *hash.get_mut(&idx).unwrap() = 7;
            assert_eq!(dense.get(idx), hash.get(&idx));
            assert_eq!(dense.remove(idx), hash.remove(&idx));
            assert!(dense.is_empty() && hash.is_empty());
            dense.insert(idx, 1);
            dense.insert(idx + 1, 2);
            dense.insert(3, 3);
            hash.insert(idx, 1);
            hash.insert(idx + 1, 2);
            hash.insert(3, 3);
            let mut from_dense: Vec<_> = dense.iter().map(|(i, &v)| (i, v)).collect();
            let mut from_hash: Vec<_> = hash.iter().map(|(&i, &v)| (i, v)).collect();
            from_dense.sort_unstable();
            from_hash.sort_unstable();
            assert_eq!(from_dense, from_hash);
            dense.clear();
            hash.clear();
            assert!(dense.is_empty() && dense.pages_allocated() == 0);
            assert_eq!(dense.len(), hash.len());
        }

        #[test]
        fn allocating_slot_1_200_000_makes_one_page_not_1_2m_slots() {
            let mut slots = PagedSlots::new();
            slots.insert(1_200_000, 99u8);
            assert_eq!(slots.pages_allocated(), 1);
            assert_eq!(slots.len(), 1);
            // Page table grows to cover the index, but only one live page body exists.
            assert!(slots.pages.len() > 1);
            assert_eq!(slots.pages.iter().filter(|p| p.is_some()).count(), 1);
            slots.insert(0, 1);
            assert_eq!(slots.pages_allocated(), 2);
            slots.insert(1023, 2);
            assert_eq!(slots.pages_allocated(), 2, "same page as index 0");
            slots.insert(1024, 3);
            assert_eq!(slots.pages_allocated(), 3);
        }

        #[test]
        fn lookup_100k_matches_hashmap_and_stays_o1() {
            const N: usize = 100_000;
            let mut dense = PagedSlots::new();
            let mut hash = FxHashMap::default();
            // Spread across many pages (and one very high index) like a large resource heap.
            for i in 0..N {
                let index = if i == N - 1 {
                    1_200_000
                } else {
                    (i * 17) % 500_000
                };
                dense.insert(index, i as u32);
                hash.insert(index, i as u32);
            }
            let start = Instant::now();
            let mut sum = 0u64;
            for i in 0..N {
                let index = if i == N - 1 {
                    1_200_000
                } else {
                    (i * 17) % 500_000
                };
                sum += u64::from(*black_box(dense.get(index)).unwrap_or(&0));
                assert_eq!(dense.get(index), hash.get(&index));
            }
            let dense_ns = start.elapsed().as_nanos() as f64 / N as f64;
            let start = Instant::now();
            let mut hash_sum = 0u64;
            for i in 0..N {
                let index = if i == N - 1 {
                    1_200_000
                } else {
                    (i * 17) % 500_000
                };
                hash_sum += u64::from(*black_box(hash.get(&index)).unwrap_or(&0));
            }
            let hash_ns = start.elapsed().as_nanos() as f64 / N as f64;
            assert_eq!(sum, hash_sum);
            // Soft bound: paged O(1) must not be catastrophically slower than FxHash on this machine.
            assert!(
                dense_ns < hash_ns * 8.0 + 200.0,
                "PagedSlots {dense_ns:.1} ns/lookup vs HashMap {hash_ns:.1} ns/lookup"
            );
            black_box((dense_ns, hash_ns));
        }
    }
}

pub(crate) use paged_slots::PagedSlots;

#[path = "descriptor_batch.rs"]
mod descriptor_batch;
#[path = "desc_sites.rs"]
mod desc_sites;
#[cfg(target_os = "macos")]
mod raw_generation;
#[cfg(target_os = "macos")]
mod raw_publish;
#[path = "mirror_cache.rs"]
mod mirror_cache;
#[path = "note_written.rs"]
mod note_written;
#[path = "remirror_pool.rs"]
mod remirror_pool;
#[path = "quick_run.rs"]
mod quick_run;
#[path = "span_pruning.rs"]
pub(super) mod span_pruning;
#[path = "table_clean.rs"]
mod table_clean;
mod page_map;
#[path = "view_scan.rs"]
mod view_scan;
pub use mirror_cache::{DescriptorBackend, GuestFeedback, GuestJob};
#[path = "guest_descriptors.rs"]
mod guest_descriptors;
pub(super) use guest_descriptors::GuestHeap;
use guest_descriptors::{GuestClaim, Slot as GuestSlot};
use super::command_verify::PrepMode;
#[path = "gpu_desc_translate.rs"]
mod gpu_desc_translate;

/// Host-side identity for an inplace title slot (resource version stays off the title heap).
struct InplaceKeep<D> {
    desc: D,
    resources: Option<(usize, u64)>,
    record: [u8; 12],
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
    /// Reused across [`Self::remirror_tables_with_batch`] calls: saved view words for `quick_run`.
    quick_views: RefCell<quick_run::Views>,
    /// Reused record-span bytes for one kernel read of a table gap.
    remirror_span: RefCell<Vec<u8>>,
    /// Cleared [`Prep`] values reused across [`Self::execute`] submissions.
    prep_pool: RefCell<Vec<Prep<B>>>,
    /// Spare root-argument byte buffers (fragment roots) retained across submissions.
    root_buf_pool: RefCell<Vec<Vec<u8>>>,
    /// `BAREMETAL_ENTRY_CACHE`: what [`Self::mirror_quick`] keeps of a buffer view's resolution.
    entry_cache: RefCell<EntryCache<B::Buffer>>,
    entry_mode: Cell<EntryMode>,
    /// Buffer views answered from `entry_cache`, and verified answers that differed.
    entry_hits: Cell<u64>,
    entry_missed: Cell<u64>,
    /// Entries [`Self::mirror_quick`] wrote or settled, for tests.
    #[cfg(test)]
    quick_mirrored: Cell<u64>,
    quick_buffer_cleanup: mirror_cache::PrepMode,
    quick_run: quick_run::Switch,
    /// Inplace keep: Metal descriptor + resource stamp + classic 12 B record.
    inplace_keeps: RefCell<FxHashMap<(u32, u32), InplaceKeep<B::Descriptor>>>,
    /// Pool-table generation when inplace keeps were last cleared.
    inplace_memory: Cell<u64>,
    pool_map_signature: mirror_cache::PrepMode,
    descriptor_batch: descriptor_batch::Mode,
    guest_mode: PrepMode,
    gpu_desc_translate: PrepMode,
    /// Cached [`Self::gpu_pool_map`] keyed by [`PoolTable::generation`].
    gpu_pool_map_cache: RefCell<(u64, Vec<mirror_cache::PoolMapEntry>)>,
    /// Reused slot-index list for [`gpu_desc_translate::gpu_desc_stage_on`] (no per-remirror alloc).
    gpu_desc_indices_scratch: RefCell<Vec<u32>>,
    guest_stale: RefCell<Vec<usize>>,
    guest_clear: RefCell<Vec<usize>>,
    /// Scratch for remirror index materialization / parallel pre-filter candidates.
    remirror_candidates: RefCell<Vec<usize>>,
    table_clean: bool,
    /// `BAREMETAL_TABLE_CLEAN_RANGES`: a table overlapping clean entries reads only the rest.
    table_ranges: bool,
    /// `BAREMETAL_DESC_SITES` (#536): whether the title's write announces let
    /// clean tables survive submissions, and whether `check` scans to compare.
    desc_sites: desc_sites::Mode,
    clean_tables: table_clean::CleanTables,
    /// Per-submission O(1) skip of clean `(heap_ptr, at, end)` under [`Self::seen_deps`].
    seen_tables: RefCell<FxHashSet<(usize, usize, usize)>>,
    seen_deps: Cell<table_clean::Dependencies>,
    #[cfg(test)]
    seen_table_hits: Cell<u64>,
    note_written_memo: super::command_verify::PrepMode,
    note_written_fast: super::command_verify::PrepMode,
    note_written_epoch: Cell<u64>,
    note_written_scratch: RefCell<Vec<usize>>,
    /// Reused across [`Self::materialize_typed_buffers`] drains (indices + decoded specs).
    typed_indices_scratch: RefCell<Vec<usize>>,
    #[allow(clippy::type_complexity)]
    typed_decoded_scratch: RefCell<Vec<(usize, [u8; 12], Option<(u64, u32, Format, bool)>)>>,
    typed_hits_scratch: RefCell<Vec<(usize, [u8; 12])>>,
    typed_unread_scratch: RefCell<Vec<usize>>,
    memory_table_fast: super::command_verify::PrepMode,
    memory_table_scratch: RefCell<Vec<u32>>,
    #[allow(clippy::type_complexity)]
    retired_tables: RefCell<Vec<(u64, Option<u64>, Rc<Pages<B>>)>>,
    memory_table_words_len: RefCell<FxHashMap<u64, usize>>,
    /// Per-`memory` generation cache of `PoolTable::changed_since(old_gen)` results,
    /// avoiding repeated PoolTable lock + Vec allocations when adjacent slots carry different old gens.
    #[allow(clippy::type_complexity)]
    changed_since_cache: RefCell<(u64, FxHashMap<u64, Option<Vec<(usize, usize)>>>)>,
    /// Reused by [`Self::mirror_expected_batch`] across drain_deferred batches.
    #[cfg(target_os = "macos")]
    #[allow(clippy::type_complexity)]
    mirror_batch_surviving: RefCell<Vec<(usize, [u8; 12], bool)>>,
    #[cfg(target_os = "macos")]
    mirror_batch_quicks: RefCell<Vec<Option<Quick>>>,
    twin_fast: super::command_verify::PrepMode,
    last_pool: PoolHit<B::Buffer>,
    release_generation: Cell<u64>,
    /// `BAREMETAL_ARGS_MEMO`: root views' buffers and pairs, kept while the pool table and the pair slots are as they were.
    args_memo: RefCell<ArgsMemo<B>>,
    args_memo_on: bool,
    mirror_cache_limit: usize,
    // Diagnostic history holds keys/reasons only, never allocations. Absent with tracing off.
    mirror_misses: RefCell<FxHashMap<[u8; 12], mirror_cache::Miss>>,
    #[cfg(target_os = "macos")]
    cache_working: RefCell<(u64, FxHashSet<[u8; 12]>)>,
    mirror_cache: RefCell<FxHashMap<[u8; 12], mirror_cache::CachedMirror<B::Descriptor>>>,
    #[cfg(target_os = "macos")]
    trace_mirrors: bool,
    memory: Arc<PoolTable>,
    /// A buffer over each pool, made the first time the GPU needs it.
    buffers: RefCell<CacheMap<usize, Rc<B::Buffer>>>,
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
    #[cfg(target_os = "macos")]
    bake_buffers: RefCell<Option<(u64, BakeBuffers)>>,
    /// Each live resource key's last change, from `resources_epoch`. Absent keys have version 0;
    /// a re-registration always gets a fresh nonzero version, even at the same title address.
    resource_versions: RefCell<CacheMap<usize, u64>>,
    /// Textures made without their top levels (`BAREMETAL_TEXTURE_DROP_TOP_MIP`): key to
    /// (levels dropped, levels the host texture has).
    dropped: RefCell<CacheMap<usize, (usize, usize)>>,
    heaps: RefCell<Vec<Rc<NativeHeap<B>>>>,
    contract: RefCell<Contract<B>>,
    /// Buffers over title ranges that no single run of one pool shows ([`Self::span`]), by their
    /// 64 KiB aligned start and length.
    spans: RefCell<FxHashMap<(usize, usize), Span<B>>>,
    /// Span buffers whose range the title has mapped differently since, with the submission
    /// count they were replaced at and the backend's work mark then. The heap entries that showed
    /// one are written again at the next submission ([`Self::refresh_spans`]); the buffer is kept
    /// until the work submitted before it was replaced has finished (where the backend cannot tell,
    /// for [`SPAN_GRACE`] submissions more).
    retired_spans: RefCell<std::collections::VecDeque<RetiredSpan<B::Buffer>>>,
    /// The pool-table generation [`Self::refresh_spans`] last ran for.
    span_generation: std::cell::Cell<u64>,
    /// The frame [`Self::prune_idle_spans`] last ran in (#1005: avoid re-scanning all heaps on
    /// every refresh within the same frame once spans exceed `IDLE_SPANS`).
    pub(super) last_span_prune_frame: std::cell::Cell<Option<u64>>,
    #[cfg(test)]
    pub(super) span_prune_runs: std::cell::Cell<u64>,
    /// Span buffers made so far (each gets the next number as its version).
    spans_made: std::cell::Cell<u64>,
    /// [`Self::spans_made`] when [`Self::refresh_spans`] last looked through the entries that show
    /// a span.
    spans_looked: std::cell::Cell<u64>,
    /// Calls of [`Self::execute`] so far.
    submissions: std::cell::Cell<u64>,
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
    /// Textures given up under the texture budget (`Title::keep_to_budget`) and not made again.
    evicted: RefCell<CacheSet<usize>>,
    #[cfg(target_os = "macos")]
    texture_give_ups: std::cell::Cell<u64>,
    /// Covered placed copies stay null until the title places them again. Unlike budget
    /// evictions, merely reading or copying an old descriptor cannot revive them.
    covered: RefCell<CacheSet<usize>>,
    /// Evicted textures an entry's record named since the last [`Self::take_wanted`].
    wanted: RefCell<Vec<usize>>,
    /// Textures a heap entry showed through an unordered access view: what a shader may write,
    /// so the host texture may hold what title memory does not and is never given up.
    unordered: RefCell<CacheSet<usize>>,
    /// The depth textures among the title's, by key, as their descriptions say
    /// ([`Self::register_depth`]).
    depths: DepthTextures<B::Texture>,
    /// Their writable twins ([`super::twin`]), each made at the first unordered access view of
    /// its texture; `None` where the host could make none.
    twins: RefCell<CacheMap<usize, Option<Rc<Twin<B>>>>>,
    /// Depth keys whose colour SRVs were mirrored before their writable twin existed and must be
    /// re-mirrored once the current mirror or clear lookup releases `resources` (#230).
    twin_remirror: RefCell<Vec<usize>>,
    /// Copies between a depth texture and its twin so far, either way.
    twin_copies: std::cell::Cell<u64>,
    /// The colour textures that can be render pass attachments ([`Self::register_attachable`]):
    /// what an unordered access clear can clear.
    clearable: RefCell<CacheSet<usize>>,
    /// #533: pool-backed blocks held from the title's allocator until the fence of their release
    /// (`BAREMETAL_HOLD_UNTIL_FENCE`), in their own fence-ordered queue
    /// ([`hold_until_fence::FenceHolds`]) so a title-lock drop that reclaims memory pays one
    /// fence check, not a walk of every held block. Declared before [`Self::held_memory`], whose
    /// `Drop` frees what it can first.
    #[cfg(target_os = "macos")]
    fence_holds: RefCell<super::hold_until_fence::FenceHolds>,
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
fn span_may_go(at: u64, mark: Option<u64>, now: u64, done: impl FnOnce(u64) -> bool) -> bool {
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

struct Contract<B: GraphicsBackend> {
    pairs: Pairs,
    /// The memory the null view (pair 0) has, with size 0.
    null: Option<Rc<Pages<B>>>,
    /// The lock words of 64-bit image atomics under locks ([`NativeHost::lock_words`]).
    locks: Option<Rc<Pages<B>>>,
    /// A resource heap of the host's own, for shaders that need the pairs and the title bound none.
    heap: Option<Rc<NativeHeap<B>>>,
}

impl<B: GraphicsBackend> Default for Contract<B> {
    fn default() -> Self {
        Contract {
            pairs: Pairs::default(),
            null: None,
            locks: None,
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
    heap_ranges_complete: bool,
    /// Title root buffers / lock words / flat memory table pushed into `bufs` (not read-only
    /// host metadata like view strides or view addresses).
    has_root_buffers: bool,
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
    let max_idx = baremetal_shader::emit::HEAP_VIEWS as usize - 1;
    let mut push = |start: usize, end: usize, writes: bool, pool_pairs: bool| {
        if start >= end || (stage.unbounded && !writes) {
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
    let mut included_pairs = false;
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
            StageHeapElem::Pairs { .. } | StageHeapElem::RootPair { .. } => {
                if std::mem::replace(&mut included_pairs, true) {
                    continue;
                }
                let writes = stage.bounded.iter().any(|e| {
                    matches!(e, StageHeapElem::Pairs { writes: true } | StageHeapElem::RootPair { writes: true, .. })
                });
                if let Some(bh) = bound_heap {
                    let pairs = bh.pairs.get().1;
                    p.heap_ranges_complete &= pairs > 0;
                    push(bh.count, bh.count + 2 * pairs, writes, true);
                } else {
                    p.heap_ranges_complete = false;
                }
            }
            StageHeapElem::Fixed { index, writes } => {
                let idx = (index as usize).min(max_idx);
                p.heap_ranges_complete &= idx == index as usize;
                push(idx, idx + 1, writes, false);
            }
        }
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
    if super::inplace_entries::wanted() {
        let mut slot = [0u8; super::inplace_entries::SLOT];
        let read = super::safe_read(handle as *const u8, &mut slot);
        return (super::inplace_entries::record_from_slot(&slot), read);
    }
    let mut r = [0u8; 12];
    let read = super::safe_read(handle as *const u8, &mut r);
    (r, read)
}

/// [`record_at`] with a plain load, for a slot of a heap whose memory is known readable
/// ([`NativeHost::records_readable`]).
///
/// # Safety
/// `handle..handle + 12` (or +32 when inplace is on) is mapped readable. The title may store to it
/// meanwhile, as it may between any two reads of the kernel path.
pub(crate) unsafe fn record_loaded(handle: u64) -> [u8; 12] {
    // SAFETY: forwarded to record_loaded_with with the same caller contract.
    unsafe { record_loaded_with(handle, super::inplace_entries::wanted()) }
}

#[cfg(target_os = "macos")]
impl<B: PresentBackend + DescriptorBackend> super::title::Title<B> {
    pub(super) fn mirror_heap_contents(&mut self, heap: &NativeHeap<B>, unordered_now_bytes: u64) {
        use crate::descriptor::View;
        let step = NativeHost::<B>::step(heap.kind);
        let eager = unordered_now_bytes > 0 && heap.kind == HeapKind::Resource;
        for index in 0..heap.count {
            let handle = heap.start + index as u64 * step;
            if !matches!(self.host.mirror(handle), Ok(false)) || !eager || self.pending.is_empty() {
                continue;
            }
            // Heap-indexed shaders may be the only users of a UAV-only texture, so no list
            // names it. Ported from readmet3xt-lab/foxhound (GPL-3.0), commit 86ed737 (#230).
            let record = if self.host.records_readable(heap) {
                // SAFETY: the heap's whole range is readable, and `index` is inside it.
                unsafe { record_loaded(handle) }
            } else {
                record_at(handle)
            };
            let key = match crate::descriptor::view_records().get(record).as_deref() {
                Ok(&(View::Shader(key, _) | View::Unordered(key, ..))) => key,
                _ => continue,
            };
            if self.pending.get(&key).is_some_and(|info| {
                !info.render_target() && info.desc().is_some_and(|desc| {
                    desc.unordered_access
                        && super::textures::host_texture_bytes(&desc)
                            .saturating_mul(u64::from(info.layout.desc.samples.max(1))) <= unordered_now_bytes
                })
            }) && self.realize(key) {
                let _ = self.host.mirror(handle);
            }
        }
    }
}

/// Empty descriptor record (12 zero bytes).
pub(crate) const ZERO_RECORD: [u8; 12] = [0; 12];

/// Whether two records are the same bytes: two integer compares, not a call.
#[inline(always)]
pub(crate) fn same_record(a: &[u8; 12], b: &[u8; 12]) -> bool {
    // Unaligned (u64, u32) loads — identical to byte-wise equality, no try_into/expect.
    // SAFETY: both arrays are 12 readable bytes; unaligned integer loads are defined on ARM64/x86_64.
    unsafe {
        let a64 = std::ptr::read_unaligned(a.as_ptr().cast::<u64>());
        let b64 = std::ptr::read_unaligned(b.as_ptr().cast::<u64>());
        let a32 = std::ptr::read_unaligned(a.as_ptr().add(8).cast::<u32>());
        let b32 = std::ptr::read_unaligned(b.as_ptr().add(8).cast::<u32>());
        a64 == b64 && a32 == b32
    }
}

/// `same_record(r, &ZERO_RECORD)` without materializing a temporary zero array at the call site.
#[inline(always)]
pub(crate) fn is_zero_record(r: &[u8; 12]) -> bool {
    same_record(r, &ZERO_RECORD)
}

/// Whether the 12 title bytes at `ptr` equal `expected` (same predicate as [`same_record`] after a load).
///
/// # Safety
/// `ptr..ptr + 12` must be mapped readable. Volatile so concurrent title stores are observed.
#[inline(always)]
pub(crate) unsafe fn record_eq(ptr: *const u8, expected: &[u8; 12]) -> bool {
    // SAFETY: caller guarantees 12 readable bytes; [u8; 12] has alignment 1.
    let got = unsafe { std::ptr::read_volatile(ptr.cast::<[u8; 12]>()) };
    same_record(&got, expected)
}

/// [`record_loaded`] with a hoisted inplace switch (no OnceLock probe per slot).
///
/// # Safety
/// Same as [`record_loaded`].
#[inline(always)]
pub(crate) unsafe fn record_loaded_with(handle: u64, inplace_wanted: bool) -> [u8; 12] {
    if inplace_wanted {
        // SAFETY: caller's mapped range covers the full slot when inplace is on.
        return super::inplace_entries::record_from_slot(&unsafe {
            super::inplace_entries::load_slot(handle)
        });
    }
    // SAFETY: the caller's. Volatile: the bytes are the title's, never assumed unchanged.
    unsafe { (handle as *const [u8; 12]).read_volatile() }
}

/// Descriptor bytes alone do not identify a GPU view: streaming can remap the
/// same title address to another pool slice without changing the descriptor.
/// Packed: `Option<MirrorStamp>` is 56 bytes (was 80).
#[derive(Clone, Debug)]
pub struct MirrorStamp {
    pub(crate) record: [u8; 12],
    pub(crate) memory: Cell<u64>,
    /// Global epoch when the dependency was last checked.
    pub(crate) epoch: Cell<u64>,
    range_addr: u64,
    /// 0 = no PoolTable range dependency (`range` was `None`).
    range_len: u32,
    res_key: usize,
    res_version: u32,
    /// bit0 fixed_null, bit1 memory_free, bit2 quick_buffer, bits3-4 null_kind, bit5 has_resources.
    flags: u8,
    /// Always 1 — niche so `Option<MirrorStamp>` matches `MirrorStamp` size.
    _niche: std::num::NonZeroU8,
}

impl PartialEq for MirrorStamp {
    fn eq(&self, other: &Self) -> bool {
        same_record(&self.record, &other.record)
            && self.memory.get() == other.memory.get()
            && self.epoch.get() == other.epoch.get()
            && self.range() == other.range()
            && self.resources() == other.resources()
            && self.flags == other.flags
    }
}
impl Eq for MirrorStamp {}

impl MirrorStamp {
    const FIXED_NULL: u8 = 1 << 0;
    const MEMORY_FREE: u8 = 1 << 1;
    const QUICK_BUFFER: u8 = 1 << 2;
    const HAS_RESOURCES: u8 = 1 << 5;

    #[inline]
    pub(crate) fn new(
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        resources: Option<(usize, u64)>,
        quick_buffer: bool,
    ) -> Self {
        let mut stamp = Self {
            record,
            memory: Cell::new(memory),
            epoch: Cell::new(epoch),
            range_addr: 0,
            range_len: 0,
            res_key: 0,
            res_version: 0,
            flags: 0,
            _niche: std::num::NonZeroU8::new(1).expect("nonzero"),
        };
        if quick_buffer {
            stamp.flags |= Self::QUICK_BUFFER;
        }
        stamp.set_resources(resources);
        stamp
    }

    #[inline]
    pub(crate) fn range(&self) -> Option<(u64, u64)> {
        (self.range_len != 0).then_some((self.range_addr, u64::from(self.range_len)))
    }

    #[inline]
    pub(crate) fn set_range(&mut self, range: Option<(u64, u64)>) {
        match range {
            Some((addr, len)) if len != 0 => {
                debug_assert!(len <= u64::from(u32::MAX));
                self.range_addr = addr;
                self.range_len = len as u32;
            }
            _ => {
                self.range_addr = 0;
                self.range_len = 0;
            }
        }
    }

    #[inline]
    pub(crate) fn resources(&self) -> Option<(usize, u64)> {
        (self.flags & Self::HAS_RESOURCES != 0)
            .then_some((self.res_key, u64::from(self.res_version)))
    }

    #[inline]
    pub(crate) fn set_resources(&mut self, resources: Option<(usize, u64)>) {
        match resources {
            Some((key, version)) => {
                debug_assert!(version <= u64::from(u32::MAX));
                self.res_key = key;
                self.res_version = version as u32;
                self.flags |= Self::HAS_RESOURCES;
            }
            None => {
                self.res_key = 0;
                self.res_version = 0;
                self.flags &= !Self::HAS_RESOURCES;
            }
        }
    }

    /// Stamp hit with no Cell write (revalidation stays on the main thread).
    #[inline(always)]
    pub(crate) fn instant_current(&self, memory: u64, epoch: u64) -> bool {
        if self.fixed_null() {
            return true;
        }
        let stamp_epoch = self.epoch.get();
        stamp_epoch == epoch && (self.memory_free() || self.memory.get() == memory)
    }

    #[inline]
    pub(crate) fn fixed_null(&self) -> bool {
        self.flags & Self::FIXED_NULL != 0
    }

    #[inline]
    pub(crate) fn set_fixed_null(&mut self, v: bool) {
        if v {
            self.flags |= Self::FIXED_NULL;
        } else {
            self.flags &= !Self::FIXED_NULL;
        }
    }

    #[inline]
    pub(crate) fn memory_free(&self) -> bool {
        self.flags & Self::MEMORY_FREE != 0
    }

    #[inline]
    pub(crate) fn set_memory_free(&mut self, v: bool) {
        if v {
            self.flags |= Self::MEMORY_FREE;
        } else {
            self.flags &= !Self::MEMORY_FREE;
        }
    }

    #[inline]
    pub(crate) fn quick_buffer(&self) -> bool {
        self.flags & Self::QUICK_BUFFER != 0
    }

    #[inline]
    pub(crate) fn set_quick_buffer(&mut self, v: bool) {
        if v {
            self.flags |= Self::QUICK_BUFFER;
        } else {
            self.flags &= !Self::QUICK_BUFFER;
        }
    }

    #[inline]
    pub(crate) fn null_kind(&self) -> u8 {
        (self.flags >> 3) & 0b11
    }

    #[inline]
    pub(crate) fn set_null_kind(&mut self, kind: u8) {
        debug_assert!(kind <= 2);
        self.flags = (self.flags & !(0b11 << 3)) | ((kind & 0b11) << 3);
    }
}

#[cfg(target_os = "macos")]
impl MirrorStamp {
    #[inline]
    pub(crate) fn carries(&self, record: &[u8; 12], key: usize, version: u64) -> bool {
        same_record(&self.record, record) && self.resources() == Some((key, version))
    }
}

#[cfg(test)]
const _: () = {
    assert!(std::mem::size_of::<Option<MirrorStamp>>() <= 56);
    assert!(std::mem::size_of::<MirrorStamp>() <= 56);
};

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

    #[cfg(test)]
    pub(super) fn mirrored_resources_for_test(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
    ) -> Option<(usize, u64)> {
        heap.mirrored.borrow().get(&index).and_then(|s| s.resources())
    }

    #[cfg(test)]
    pub(super) fn set_resource_version_for_test(&self, key: usize, version: u64) {
        self.resource_versions.borrow_mut().insert(key, version);
    }

    #[cfg(test)]
    pub(super) fn seen_table_hits_for_test(&self) -> u64 {
        self.seen_table_hits.get()
    }

    #[cfg(test)]
    pub(super) fn seen_tables_len_for_test(&self) -> usize {
        self.seen_tables.borrow().len()
    }

    #[cfg(test)]
    pub(super) fn clear_seen_table_hits_for_test(&self) {
        self.seen_table_hits.set(0);
    }

    /// Run one classify path for parity tests; returns quick `(index, record)` rows plus guest actives.
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn classify_guest_span_for_test(
        &self,
        heap: &NativeHeap<B>,
        end: usize,
        guest_loaded: bool,
    ) -> (Vec<(usize, [u8; 12], String)>, Vec<u32>, usize) {
        let deps = table_clean::Dependencies {
            memory: self.memory.generation(),
            resources: self.resources_epoch.get(),
            spans: self.spans_made.get(),
        };
        let need_tables = heap.addresses.borrow().is_some() || heap.strides.borrow().is_some();
        let mut quick = Vec::new();
        if guest_loaded {
            self.classify_changes_guest_loaded(
                heap,
                remirror_pool::Span::Range(0..end),
                deps,
                &mut quick,
                None,
                need_tables,
                heap.start,
                32,
            );
        } else {
            self.classify_changes(
                heap,
                0..end,
                deps,
                &mut quick,
                None,
                need_tables,
                |index| self.scan_record(heap, index, true, None, true),
            );
        }
        let rows = quick
            .into_iter()
            .map(|(i, r, k)| (i, r, format!("{k:?}")))
            .collect();
        let guest = heap.guest.borrow();
        let active = guest.active_indices_for_test();
        let count = guest.active_count();
        (rows, active, count)
    }

    pub(super) fn bust_seen_tables(&self) {
        self.seen_tables.borrow_mut().clear();
    }

    pub fn new(backend: B) -> Self {
        Self::with_memory(backend, Arc::new(PoolTable::default()))
    }

    /// A host over a pool table the pool observer already feeds.
    pub fn with_memory(backend: B, memory: Arc<PoolTable>) -> Self {
        NativeHost {
            backend,
            keep_placed_srv: baremetal_core::switches::TEXTURE_KEEP_PLACED_SRV.on(),
            span_prune: baremetal_core::switches::SPAN_PRUNE.on(),
            cache_mirrors: std::env::var_os("BAREMETAL_MIRROR_CACHE").is_none_or(|v| v != "0"),
            mirror_cache: RefCell::default(),
            mirror_cache_limit: std::env::var("BAREMETAL_MIRROR_CACHE_LIMIT").ok().and_then(|n| n.parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(mirror_cache::CACHE_LIMIT),
            mirror_misses: RefCell::default(),
            #[cfg(target_os = "macos")]
            cache_working: RefCell::default(),
            dense_entries: std::env::var("BAREMETAL_DENSE_ENTRIES").as_deref() != Ok("0"),
            record_loads: std::env::var("BAREMETAL_RECORD_LOADS").as_deref() != Ok("0"),
            prep_scope: Cell::new(0),
            quick: RefCell::default(),
            quick_views: RefCell::default(),
            remirror_span: RefCell::default(),
            prep_pool: RefCell::default(),
            root_buf_pool: RefCell::default(),
            entry_cache: RefCell::default(),
            entry_mode: Cell::new(match std::env::var("BAREMETAL_ENTRY_CACHE").as_deref() {
                Ok("1") => EntryMode::On,
                Ok("verify") => EntryMode::Verify,
                _ => EntryMode::Off,
            }),
            entry_hits: Cell::new(0),
            entry_missed: Cell::new(0),
            #[cfg(test)]
            quick_mirrored: Cell::new(0),
            quick_buffer_cleanup: mirror_cache::PrepMode::read(&baremetal_core::switches::QUICK_BUFFER_CLEANUP),
            quick_run: quick_run::Switch::new(mirror_cache::PrepMode::read(&baremetal_core::switches::QUICK_RUN)),
            inplace_keeps: RefCell::default(),
            inplace_memory: Cell::new(0),
            pool_map_signature: mirror_cache::PrepMode::read(&baremetal_core::switches::POOL_MAP_SIGNATURE),
            fast_buffers: std::env::var("BAREMETAL_BUFFER_FAST").as_deref() != Ok("0"),
            follow_pool_views: std::env::var("BAREMETAL_FOLLOW_POOL_VIEWS").as_deref() != Ok("0"),
            follow_changed: std::env::var("BAREMETAL_FOLLOW_CHANGED").as_deref() != Ok("0"),
            descriptor_batch: descriptor_batch::Mode::from_switch(),
            #[cfg(target_os = "macos")]
            guest_mode: crate::descriptor::guest_mode(),
            #[cfg(not(target_os = "macos"))]
            guest_mode: PrepMode::Off,
            gpu_desc_translate: gpu_desc_translate::mode(),
            gpu_pool_map_cache: RefCell::new((u64::MAX, Vec::new())),
            gpu_desc_indices_scratch: RefCell::default(),
            guest_stale: RefCell::default(),
            guest_clear: RefCell::default(),
            remirror_candidates: RefCell::default(),
            table_clean: std::env::var("BAREMETAL_TABLE_CLEAN").as_deref() != Ok("0"),
            table_ranges: std::env::var("BAREMETAL_TABLE_CLEAN_RANGES").as_deref() != Ok("0"),
            desc_sites: desc_sites::Mode::from_switch(),
            clean_tables: Default::default(),
            seen_tables: RefCell::default(),
            seen_deps: Cell::new(table_clean::Dependencies {
                memory: u64::MAX,
                resources: u64::MAX,
                spans: u64::MAX,
            }),
            #[cfg(test)]
            seen_table_hits: Cell::new(0),
            note_written_memo: super::command_verify::PrepMode::read(&baremetal_core::switches::NOTE_WRITTEN_MEMO),
            note_written_fast: super::command_verify::PrepMode::read(&baremetal_core::switches::NOTE_WRITTEN_FAST),
            note_written_epoch: Cell::new(1),
            note_written_scratch: RefCell::default(),
            typed_indices_scratch: RefCell::default(),
            typed_decoded_scratch: RefCell::default(),
            typed_hits_scratch: RefCell::default(),
            typed_unread_scratch: RefCell::default(),
            memory_table_fast: super::command_verify::PrepMode::read(&baremetal_core::switches::MEMORY_TABLE_FAST),
            memory_table_scratch: RefCell::default(),
            retired_tables: RefCell::default(),
            memory_table_words_len: RefCell::default(),
            changed_since_cache: RefCell::new((u64::MAX, FxHashMap::default())),
            #[cfg(target_os = "macos")]
            mirror_batch_surviving: RefCell::default(),
            #[cfg(target_os = "macos")]
            mirror_batch_quicks: RefCell::default(),
            twin_fast: super::command_verify::PrepMode::read(&baremetal_core::switches::TWIN_FAST),
            last_pool: RefCell::default(),
            release_generation: Cell::new(u64::MAX),
            args_memo: RefCell::new(ArgsMemo { at: (u64::MAX, 0), bufs: Default::default(), views: Default::default() }),
            args_memo_on: baremetal_core::switches::ARGS_MEMO.on(),
            #[cfg(target_os = "macos")]
            trace_mirrors: frame_time::enabled(),
            memory,
            buffers: RefCell::default(),
            aliases: RefCell::default(),
            new_aliases: Cell::default(),
            released: RefCell::default(),
            held_pools: RefCell::default(),
            followed: Cell::new(0),
            maps: RefCell::default(),
            resources: RefCell::default(),
            own: RefCell::default(),
            pending_own: RefCell::default(),
            own_made: Cell::new(0),
            own_seen: Cell::new(0),
            resources_epoch: std::cell::Cell::new(0),
            #[cfg(target_os = "macos")]
            bake_buffers: RefCell::default(),
            resource_versions: RefCell::default(),
            dropped: RefCell::default(),
            heaps: RefCell::default(),
            contract: RefCell::default(),
            spans: RefCell::default(),
            retired_spans: RefCell::default(),
            // Not a generation the table has: the first submission checks.
            span_generation: std::cell::Cell::new(u64::MAX),
            last_span_prune_frame: std::cell::Cell::new(None),
            #[cfg(test)]
            span_prune_runs: std::cell::Cell::new(0),
            spans_made: std::cell::Cell::new(0),
            // Not a count the host has had: the first look goes through them.
            spans_looked: std::cell::Cell::new(u64::MAX),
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
            #[cfg(target_os = "macos")]
            texture_give_ups: Default::default(),
            covered: Default::default(),
            wanted: Default::default(),
            unordered: Default::default(),
            depths: RefCell::default(),
            twins: RefCell::default(),
            twin_remirror: RefCell::default(),
            twin_copies: std::cell::Cell::new(0),
            clearable: RefCell::default(),
            #[cfg(target_os = "macos")]
            fence_holds: RefCell::default(),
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
        let view = self.entry_view_of(heap, index);
        let Some(view) = view else {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !write && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(slot, entry, index, rec = ?self.entry_record(heap, index), "ambient_image: no view_record");
            }
            return None;
        };
        match &view {
            View::Unordered(..) | View::Placed(true, ..) if write => {}
            View::Shader(..) | View::Placed(false, ..) if !write => {}
            other => {
                static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !write && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(slot, entry, index, ?other, "ambient_image: wrong view kind");
                }
                return None;
            }
        }
        let resources = self.resources.borrow();
        let Some(Decoded::Image { resource, mips, slices, dim, format, swizzle, .. }) = decode(&view, &resources) else {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !write && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(slot, entry, index, ?view, "ambient_image: decode returned non-image/None");
            }
            return None;
        };
        let Some(Res::Texture(texture)) = resources.get(&resource) else {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !write && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(slot, entry, index, resource = format_args!("{resource:#x}"), "ambient_image: resource not a texture");
            }
            return None;
        };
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
        match self.backend.create_texture_view(texture, &desc) {
            Ok(v) => Some(Rc::new(v)),
            Err(e) => {
                static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !write && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(slot, entry, index, error = %e, "ambient_image: create_texture_view failed");
                }
                None
            }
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
        let (mip, plane) = if unordered { (d[2], d[3]) } else { (d[4], d[6]) };
        if d[1] != 4 || (mip != 0 && (unordered || !twin::preserve_view())) {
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
            Some((pool, ptr)) => Ok((self.pool_buffer(pool.id, pool.base, pool.len)?, ptr)),
            None => self.own_buffer(addr, len)
                .map_or_else(|| self.span(addr, len).map(|(buf, ptr, _)| (buf, ptr)), Ok),
        }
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
                buf: self.pool_buffer(pool.id, pool.base, pool.len)?,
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
        // One lookup in the pool table, not a snapshot of all of it (`mapping_list`): streaming
        // changes the table between draws, and a snapshot made again per change cost about a
        // fifth of the remirror time in the world (#537). `generation` was read before the
        // lookup, so a change after it only makes the hit below stale, never wrong.
        let Some(m) = self.memory.mapping_at(addr) else { return Ok(None) };
        if !fits(&m) { return Ok(None); } // multi-mapping runs/spans use the established resolver
        let buf = self.pool_buffer(m.pool, m.base, m.pool_len as usize)?;
        let ptr = (m.base as u64 + m.offset + addr - m.at) as *const u8;
        let of_mapping = self.pool_mapping_signature(&m, generation);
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
        let since = self.span_generation.replace(generation);
        if since == generation {
            if self.prune_idle_spans(now) > 0 {
                self.forget_stale_spans();
            }
            return;
        }
        // One `changed_since` for the mirror cache, span covering checks, and null-view filter.
        // Bounds let retain / span loops reject non-overlapping ranges without scanning.
        const PAGE: usize = 1 << 16;
        let changed = (since < generation).then(|| self.memory.changed_since(since)).flatten();
        let changed_bounds = changed.as_ref().and_then(|c| {
            let &(c_min, _) = c.first()?;
            let &(_, c_max) = c.last()?;
            Some((c_min, c_max))
        });
        let overlaps_changed = |start: usize, end: usize| match (&changed, changed_bounds) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(c), Some((c_min, c_max))) => {
                if end <= c_min || start >= c_max {
                    return false;
                }
                let i = c.partition_point(|&(_, r_end)| r_end <= start);
                c.get(i).is_some_and(|&(r_start, _)| r_start < end)
            }
        };
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = if c.stamp.fixed_null() || c.stamp.memory_free() {
                true
            } else if c.stamp.memory.get() == since
                && let Some(ranges) = changed.as_ref()
            {
                let Some((addr, len)) = c.stamp.range() else {
                    return {
                        self.note_cache_removal(*record, false);
                        false
                    };
                };
                if len == 0 {
                    self.note_cache_removal(*record, false);
                    return false;
                }
                let end = addr.saturating_add(len);
                let untouched = match changed_bounds {
                    Some((c_min, c_max)) if (end as usize) <= c_min || (addr as usize) >= c_max => true,
                    Some(_) => {
                        let i = ranges.partition_point(|&(_, r_end)| (r_end as u64) <= addr);
                        !ranges.get(i).is_some_and(|&(r_start, _)| (r_start as u64) < end)
                    }
                    None => true,
                };
                if untouched {
                    c.stamp.memory.set(generation);
                }
                untouched
            } else {
                self.memory_untouched(&c.stamp, generation)
            };
            self.note_cache_removal(*record, keep);
            keep
        });
        // The spans whose range is mapped differently now (their buffers show the old pages).
        // Skip `covering()` when the change log proves the span's 64 KiB pages were untouched.
        let mut stale: Vec<(usize, usize)> = Vec::new();
        for (&k, s) in self.spans.borrow_mut().iter_mut() {
            if s.generation != generation {
                let a = k.0 & !(PAGE - 1);
                let b = (k.0 + k.1 + PAGE - 1) & !(PAGE - 1);
                if !overlaps_changed(a, b) {
                    s.generation = generation;
                } else if self.memory.covering(k.0, k.0 + k.1) == s.layout {
                    s.generation = generation;
                } else {
                    stale.push(k);
                }
            }
        }
        // The entries left with the null view are tried again only where the mappings over their
        // range changed since the last look (the pool table's change log,
        // `PoolTable::changed_since`), rounded out to the title's 64 KiB pages (what `span` and
        // `title_alias` look at); all of them when the log does not reach back that far, or when
        // the host registered buffers of its own since (`own_buffer` may reach the range now).
        // Such an entry resolves through the mappings over its range alone, so the others fail
        // again as they did. The world remaps some range before nearly every submission, and
        // trying up to 4,096 such entries each time took ~10 ms a world frame under the lock.
        let own = self.own_made.get();
        let own_same = self.own_seen.replace(own) == own;
        let touched = |&(addr, len): &(u64, u64)| {
            if !own_same {
                return true;
            }
            let a = (addr as usize) & !(PAGE - 1);
            let b = (addr.saturating_add(len) as usize).saturating_add(PAGE - 1) & !(PAGE - 1);
            overlaps_changed(a, b)
        };
        // An entry that shows a span names the buffer it was given, and is written again when that
        // is no longer the span's buffer. That takes a span made again (`span`, which counts it in
        // `spans_made`) or one whose layout went stale here; the last look wrote again every entry
        // that named an older one. With neither since, no entry can name an old buffer, and the
        // entries are not gone through: thousands of them in a world heap's pages, ~3 ms a world
        // frame. The count is taken before the mirrors below, which may make spans again.
        let made = self.spans_made.get();
        let look = !stale.is_empty() || self.spans_looked.replace(made) != made;
        #[cfg(test)]
        if look { SPANNED_LOOKS.with(|n| n.set(n.get() + 1)); }
        let versions: CacheMap<(usize, usize), u64> = if look {
            self.spans
                .borrow()
                .iter()
                .filter(|(_, s)| s.generation == generation)
                .map(|(&k, s)| (k, s.version))
                .collect()
        } else {
            CacheMap::default()
        };
        let heaps: Vec<Rc<NativeHeap<B>>> = self.heaps.borrow().clone();
        let mut again = 0usize;
        for heap in heaps.iter().filter(|h| h.kind == HeapKind::Resource) {
            let mut entries: Vec<usize> = if look {
                heap.spanned
                    .borrow()
                    .iter()
                    .filter(|&(_, &(key, version))| versions.get(&key) != Some(&version))
                    .map(|(i, _)| i)
                    .collect()
            } else {
                Vec::new()
            };
            entries.extend(heap.unmapped.borrow().iter().filter(|(_, r)| touched(r)).map(|(i, _)| i));
            #[cfg(test)]
            SPAN_REFRESH_TRIED.with(|n| n.set(n.get() + entries.len() as u64));
            entries.sort_unstable();
            entries.dedup();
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
        let pruned = self.prune_idle_spans(now);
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
        self.bust_seen_tables();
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
            self.retired_spans.borrow_mut().push_back((self.submissions.get(), self.backend.work_mark(), old.buf));
        }
        Ok((buf, base.wrapping_add(a - start).cast_const(), ((start, size), made)))
    }



    /// As [`Self::resolve`], falling back to [`Self::title_alias`] when `[addr, addr + len)` is
    /// mapped without gaps across non-adjacent pool pages or multiple pools.
    pub fn resolve_or_alias(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        self.resolve(addr, len).or_else(|e| {
            self.title_alias(addr, len)
                .map(|(b, p, _)| (b, p))
                .ok_or(e)
        })
    }

    /// Pays on the CPU the value writes of lists that will never reach the GPU (their queue has
    /// no backend queue): as for a submission that never committed ([`Self::execute`]), no GPU
    /// work of theirs is in flight, and a waiter on one has no other way to go on (#80, #532).
    pub fn pay_fills_on_cpu(&self, lists: &[&NativeList<B>]) -> usize {
        let mut paid = 0usize;
        for c in lists.iter().flat_map(|l| &l.cmds) {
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
    pub fn resolve_span(&self, addr: u64, len: u64) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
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
        if self.release_generation.replace(generation) == generation { return; }
        let gone = self.memory.take_released();
        if gone.is_empty() {
            return;
        }
        // Purge cached descriptor snapshots from earlier pool-table generations now so
        // `mirror_cache` cannot pin a released pool's or stale alias's buffer across unmap.
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = c.current_memory(generation);
            self.note_cache_removal(*record, keep);
            keep
        });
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
        self.args_memo.borrow_mut().revalidate(u64::MAX, 0);
        let mut freed_pairs = Vec::new();
        let contract_heap = {
            let mut buffers = self.buffers.borrow_mut();
            let mut c = self.contract.borrow_mut();
            for &id in &gone {
                kept.extend(buffers.remove(&id));
                freed_pairs.extend(c.pairs.release(id));
            }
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
                    #[cfg(target_os = "macos")]
                    if !self.memory.released_backing_idle(&front.ids) {
                        break;
                    }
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
            let mut check = |index: usize, &(addr, len, was): &TitleView| {
                visited += 1;
                let now = match Self::alias_range(addr, len) {
                    Some(range) if !touches(range) => return None,
                    Some(range) => *walked.entry(range).or_insert_with(|| self.alias_signature(addr, len)),
                    None => None,
                };
                (now != was).then_some((index, addr, len, was, now))
            };
            let moved: Vec<_> = match &changed {
                Some(c) => views.near(c).into_iter().filter_map(|i| check(i, views.get(&i)?)).collect(),
                None => views.iter().filter_map(|(i, v)| check(i, v)).collect(),
            };
            drop(views);
            for (index, addr, len, was, now) in moved {
                #[cfg(test)]
                FOLLOW_MIRRORED.with(|m| m.borrow_mut().push(index));
                let handle = heap.start + index as u64 * Self::step(heap.kind);
                let result = self.mirror(handle);
                if let Ok(false) = result {
                    // The old buffer view's title mappings changed or disappeared and the slot's
                    // record is no longer a valid view (e.g. zeroed or overwritten with foreign
                    // bytes): clear the stale backend entry so a released pool or alias buffer is
                    // not left retained in the heap or its residency set.
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    heap.shows(index, None);
                    self.clear_slot_to_null(&heap, index);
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
            "metal allocated {} MiB; title pools mapped {} ({} MiB), wrapped {pools}; span buffers {} ({} MiB of title pages), replaced and kept {retired}; wraps of title pages {} ({} MiB); host buffers {} ({} MiB, {own_wrapped} wrapped); released pools held for work in flight {held_pools} in {} batches; depth textures {} ({} MiB), twins {} ({} MiB)",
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
    fn pool_buffer(&self, id: usize, base: usize, len: usize) -> Result<Rc<B::Buffer>, String> {
        let mut buffers = self.buffers.borrow_mut();
        Ok(match buffers.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let buffer = Rc::new(self.backend.wrap_title_memory(base as *mut u8, len)?);
                #[cfg(target_os = "macos")]
                if self.backend.prepares_ready_packets()
                    && let Some(pool) = self.memory.live_pool(id, base, len)
                {
                    let memory = Arc::downgrade(&self.memory);
                    self.backend.register_pool_backing(
                        &buffer,
                        Box::new(move || memory.upgrade()?.pin_backing(&pool)),
                    );
                }
                e.insert(buffer).clone()
            }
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
        let record = self.entry_record(heap, index);
        if !crate::descriptor::is_view_record(record) {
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

    /// Whether [`Self::entry_mirror_status`]`(heap, index, Some(key)).1 == "mir=ok"`, without the
    /// `pending_mirror` borrow or status string: one `mirrored` lookup, a fast record read, and a
    /// resource key/version compare. Callers that already hold `mirrored` / `resource_versions`
    /// should use [`Self::is_entry_mir_ok_from`] instead.
    #[cfg(target_os = "macos")]
    #[inline(always)]
    pub(crate) fn is_entry_mir_ok_fast(&self, heap: &NativeHeap<B>, index: usize, key: usize) -> bool {
        if index >= heap.count {
            return false;
        }
        self.is_entry_mir_ok_from(
            &heap.mirrored.borrow(),
            &self.resource_versions.borrow(),
            heap,
            index,
            key,
        )
    }

    /// [`Self::is_entry_mir_ok_fast`] with hoisted `mirrored` and `resource_versions` borrows for
    /// a batch of indices (held refresh: drop them only on the rare remirror path).
    #[cfg(target_os = "macos")]
    #[inline(always)]
    pub(crate) fn is_entry_mir_ok_from(
        &self,
        mirrored: &super::list::MirrorStamps,
        versions: &CacheMap<usize, u64>,
        heap: &NativeHeap<B>,
        index: usize,
        key: usize,
    ) -> bool {
        let Some(st) = mirrored.get(&index) else {
            return false;
        };
        let rec = self.entry_record(heap, index);
        if st.record != rec {
            return false;
        }
        !st.resources().is_some_and(|(rk, rv)| {
            rk != key || rv != versions.get(&key).copied().unwrap_or(0)
        })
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

    /// The view in entry `index` of `heap`, its record read as [`Self::entry_record`] reads it:
    /// none past the heap's end or where the title's memory cannot be read (#19).
    pub(crate) fn entry_view_of(
        &self, heap: &NativeHeap<B>, index: usize,
    ) -> Option<crate::descriptor::View> {
        crate::descriptor::view_record(self.entry_record(heap, index))
    }

    /// Title address and byte length of a buffer view in entry `index` of `heap`.
    #[cfg(target_os = "macos")]
    pub(crate) fn entry_buffer(&self, heap: &NativeHeap<B>, index: usize) -> Option<(u64, u32)> {
        let rec = self.entry_record(heap, index);
        if !crate::descriptor::is_view_record(rec) {
            return None;
        }
        self.view_buffer(crate::descriptor::view_records().get(rec).ok().as_deref()?)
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
        self.twins.borrow_mut().remove(&key);
        self.twin_remirror.borrow_mut().retain(|&k| k != key);
        self.clearable.borrow_mut().remove(&key);
        // The entries cleared when the texture last at this address was released are checked
        // again: the record the title writes for the new one may equal the old one's. Leave
        // `gone` intact until `remirror_shown` runs after depth/mip metadata are set (#230).
        for heap in self.heaps.borrow().iter() {
            for index in heap.gone_of(key) {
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
            // The title's own stores announce their writes into this range
            // (#536) once the loader's site patches are in; until then the
            // generations would never move, so no table would be re-scanned.
            writes: std::cell::Cell::new(
                self.desc_sites.announce().then(|| {
                    baremetal_core::desc_writes::register(start, start + count as u64 * Self::step(kind))
                })
                .flatten(),
            ),
            pairs: Default::default(),
            guest: Default::default(),
            table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            mirrored: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            pending_mirror: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            null_slots: RefCell::new(super::list::NullSlots::new(count)),
            title_views: RefCell::new(super::list::TitleViews::new(count, self.dense_entries)),
            images: RefCell::new(super::list::Shown::new(count, self.dense_entries)),
            own_buffers: RefCell::new(super::list::OwnShown::new(count, self.dense_entries)),
            spanned: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            unmapped: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            twin_uavs: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            twin_srvs: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            depth_srvs: RefCell::new(super::entries::Entries::new(count, self.dense_entries)),
            used: Default::default(),
            typed_pending: RefCell::new(super::list::PendingTyped::new(
                self.descriptor_batch != descriptor_batch::Mode::Off,
            )),
            records: Cell::new(super::list::Records::Title(None)),
            unread: Default::default(),
        });
        self.heaps.borrow_mut().push(heap.clone());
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
        self.bust_seen_tables();
        self.clean_tables.invalidate(start, 0, usize::MAX);
        // Its announce range goes too (#536): no write of the title's can
        // reach its records any more, and the memory is the title's again.
        let heaps = self.heaps.borrow().clone();
        for h in &heaps {
            if h.start == start
                && let Some(writes) = h.writes.get()
            {
                baremetal_core::desc_writes::unregister(writes, start);
            }
        }
        // Lists recorded earlier may still bind it: its memory is the title's to free now.
        self.heaps.borrow_mut().retain(|h| {
            if h.start == start { h.records.set(super::list::Records::Released); }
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
        self.bust_seen_tables();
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

    #[cfg(target_os = "macos")]
    pub(crate) fn guest_descriptors_on(&self) -> bool {
        self.guest_mode != PrepMode::Off
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn set_guest_mode_on_for_tests(&mut self) {
        self.guest_mode = PrepMode::On;
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn set_gpu_desc_translate_for_tests(&mut self, mode: PrepMode) {
        self.gpu_desc_translate = mode;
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
            key.map(|key| (key, self.resource_version(key))),
            false,
        )
    }

    /// True when `stamp`'s PoolTable dependency is still valid at `memory`, revalidating
    /// range-tracked buffer stamps against the cached `PoolTable::changed_since` log.
    fn memory_untouched(&self, stamp: &MirrorStamp, memory: u64) -> bool {
        if stamp.fixed_null() || stamp.memory_free() {
            return true;
        }
        let old = stamp.memory.get();
        if old == memory {
            return true;
        }
        let Some((addr, len)) = stamp.range() else {
            return false;
        };
        if len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        let mut cache = self.changed_since_cache.borrow_mut();
        if cache.0 != memory {
            cache.0 = memory;
            cache.1.clear();
        }
        let ranges = cache.1.entry(old).or_insert_with(|| {
            if memory == self.memory.generation() {
                self.memory.changed_since(old)
            } else {
                None
            }
        });
        let Some(ranges) = ranges.as_deref() else {
            return false;
        };
        // `changed_since` ranges are sorted and disjoint: one partition_point finds any overlap.
        let i = ranges.partition_point(|&(_, r_end)| (r_end as u64) <= addr);
        if ranges.get(i).is_some_and(|&(r_start, _)| (r_start as u64) < end) {
            return false;
        }
        stamp.memory.set(memory);
        true
    }

    /// Fast path shared by device writes and table checks. Keep the pool generation for every
    /// kind except fixed null buffers, including placed images: glue resolves their backing
    /// memory through the pool table.
    fn mirror_current(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        let mirrored = heap.mirrored.borrow();
        let Some(stamp) = mirrored.get(&index) else { return false };
        if !same_record(&stamp.record, &record) {
            return false;
        }
        self.stamp_current(stamp, memory, epoch)
    }

    #[inline]
    fn stamp_current(&self, stamp: &MirrorStamp, memory: u64, epoch: u64) -> bool {
        // Fixed null never depends on pool/resource epochs.
        if stamp.fixed_null() {
            return true;
        }
        // Hot path: unchanged epoch + (memory_free | same pool generation) — no range walk.
        let stamp_epoch = stamp.epoch.get();
        if stamp_epoch == epoch && (stamp.memory_free() || stamp.memory.get() == memory) {
            return true;
        }
        if !self.memory_untouched(stamp, memory) {
            return false;
        }
        if stamp_epoch == epoch {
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
        self.twin_remirror.borrow_mut().retain(|&k| k != key);
        self.clearable.borrow_mut().remove(&key);
        if buffer {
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
                    self.bust_seen_tables();
                    self.clean_tables.invalidate(heap.start, index, index + 1);
                    self.clear_slot_to_null(heap, index);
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
            for index in heap.take_entries(key) {
                if remirror {
                    heap.mirrored.borrow_mut().remove(&index);
                    heap.pending_mirror.borrow_mut().remove(&index);
                }
                heap.typed_pending.borrow_mut().set(index, false, false);
                self.clear_slot_to_null(heap, index);
                self.cleared.set(self.cleared.get() + 1);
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
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn defer_or_return_memory(
        &self,
        raw: crate::resource::RawMemory,
    ) -> Option<crate::resource::RawMemory> {
        self.defer_or_return_memory_for(raw, false)
    }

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
        let pool_mark = if hold_pool && self.memory.any_mapped(mem_start, raw.len()) {
            self.backend.work_mark()
        } else {
            None
        };
        if waits.is_empty() {
            // #533: a pool-backed block with no wrap of its own waits in its own fence-ordered
            // queue, where the front's fence decides for everything: the walk of every held
            // block this queue used to join cost the first A/B of this change (PR #836) about
            // 39% of a world frame. A block with overlapping wraps keeps the `HeldMemory` path,
            // whose `pool_mark` makes the same fence part of its wait.
            return match pool_mark {
                Some(mark) if !self.backend.work_done(mark) => {
                    self.fence_holds.borrow_mut().push(raw, mark);
                    None
                }
                _ => Some(raw),
            };
        }
        let entry = HeldMemory {
            memory: raw,
            waits,
            pool_mark,
        };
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
        // #533: the pool holds first, decided by the front's fence alone; only a wrap-carrying
        // block remains for the per-entry scan below.
        let mut ready = self
            .fence_holds
            .borrow_mut()
            .take_ready(|mark| self.backend.work_done(mark));
        let mut held = self.held_memory.borrow_mut();
        if held.0.is_empty() {
            return ready;
        }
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
    pub(crate) fn cover_texture(&self, key: usize) {
        self.release_resource_inner(key, true);
        self.covered.borrow_mut().insert(key);
        #[cfg(target_os = "macos")]
        self.texture_give_ups.set(self.texture_give_ups.get().wrapping_add(1));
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
        super::recorded_root::table_step(kind)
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
        self.bust_seen_tables();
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
        let guest_slot = if self.guest_heap(&heap) && index < heap.count {
            let ptr = (heap.start + index as u64 * 32) as *const u8;
            if readable {
                // SAFETY: caller verified heap readability and `index < heap.count`.
                let head = unsafe { ptr.cast::<[u8; 16]>().read_volatile() };
                (baremetal_backend::guest_descriptor::is_view_tag_bytes(&head[..4])
                    && head[12..16] != [0; 4])
                    .then(|| {
                        // SAFETY: `index < heap.count` guarantees bytes 16..32 are live.
                        let tail = unsafe { ptr.cast::<[u8; 16]>().add(1).read_volatile() };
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
        if self.guest_claim_or_clear(&heap, index, record, guest_slot) {
            self.forget_guest_stamp(&heap, index);
            return Ok(true);
        }
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        if self.mirror_current(&heap, index, record, memory, epoch) {
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::MirrorSame, 1); }
            return Ok(true);
        }
        if self.quick_mirrors(&heap) {
            let need_tables = heap.addresses.borrow().is_some() || heap.strides.borrow().is_some();
            let quick = if let Some((addr, size)) = crate::descriptor::decode_inline_cbv_record(record) {
                Self::classify_inline_cbv(addr, size, need_tables)
            } else {
                let resources = self.resources.borrow();
                // The view table's lock is held for the decode alone, never across a write.
                let views = crate::descriptor::view_records();
                Self::classify(views.get(record).as_deref().map_err(|&e| e), &resources, need_tables)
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
        let clean_active = self.clean_tables.is_active();
        self.bust_seen_tables();
        let mut surviving = std::mem::take(&mut *self.mirror_batch_surviving.borrow_mut());
        surviving.clear();
        surviving.reserve(ops.len());
        let mut run_start = 0;
        while run_start < ops.len() {
            let heap = &ops[run_start].0;
            let mut run_end = run_start + 1;
            while run_end < ops.len() && Rc::ptr_eq(heap, &ops[run_end].0) {
                run_end += 1;
            }
            let guest_heap = self.guest_heap(heap);
            let mut guest_state = guest_heap.then(|| heap.guest.borrow_mut());
            let (mut stale, mut to_clear) = if guest_heap {
                let mut stale = std::mem::take(&mut *self.guest_stale.borrow_mut());
                stale.clear();
                let mut to_clear = std::mem::take(&mut *self.guest_clear.borrow_mut());
                to_clear.clear();
                (stale, to_clear)
            } else {
                (Vec::new(), Vec::new())
            };
            let mirrored = heap.mirrored.borrow();
            let pending = heap.pending_mirror.borrow();
            let is_quick_heap = self.quick_mirrors(heap);
            for (offset, (_, index, handle, readable, want)) in
                ops[run_start..run_end].iter().enumerate()
            {
                let op_idx = run_start + offset;
                if clean_active {
                    self.clean_tables.invalidate(heap.start, *index, *index + 1);
                }
                let (record, guest) = if *readable {
                    if guest_heap && *index < heap.count {
                        // SAFETY: `*readable` covers the live heap and `*index < heap.count`.
                        let head = unsafe { (*handle as *const [u8; 16]).read_volatile() };
                        let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
                        if !same_record(&record, want) {
                            continue;
                        }
                        let slot = (baremetal_backend::guest_descriptor::is_view_tag_bytes(&head[..4])
                            && head[12..16] != [0; 4])
                            .then(|| {
                            // SAFETY: `*index < heap.count` guarantees bytes 16..32 are live.
                            let tail =
                                unsafe { (*handle as *const [u8; 16]).add(1).read_volatile() };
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
                if let Some(guest_state) = guest_state.as_deref_mut() {
                    let claim = match guest {
                        Some(ref slot) => guest_state.claim_slot(*index, slot, self.guest_mode),
                        None => {
                            let tag =
                                u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                            guest_state.claim_non_guest(*index, tag, self.guest_mode)
                        }
                    };
                    match claim {
                        GuestClaim::GuestKept => continue,
                        GuestClaim::Guest => {
                            if mirrored.contains_key(index) {
                                guest_state.mark_dirty(*index);
                                stale.push(*index);
                            } else if !pending.is_empty() && pending.contains_key(index) {
                                stale.push(*index);
                            }
                            continue;
                        }
                        GuestClaim::ClearAndCpu => to_clear.push(*index),
                        GuestClaim::Cpu => {}
                    }
                }
                let is_current = mirrored.get(index).is_some_and(|stamp| {
                    same_record(&stamp.record, &record) && self.stamp_current(stamp, memory, epoch)
                });
                if is_current {
                    if self.trace_mirrors {
                        frame_time::count(Metric::MirrorSame, 1);
                    }
                    continue;
                }
                surviving.push((op_idx, record, is_quick_heap));
            }
            drop((mirrored, pending, guest_state));
            if guest_heap {
                for &index in &to_clear {
                    self.clear_guest_entry(heap, index);
                }
                self.forget_guest_stamps(heap, &stale);
                stale.clear();
                to_clear.clear();
                *self.guest_stale.borrow_mut() = stale;
                *self.guest_clear.borrow_mut() = to_clear;
            }
            run_start = run_end;
        }
        if surviving.is_empty() {
            *self.mirror_batch_surviving.borrow_mut() = surviving;
            return failed;
        }
        let any_quick = surviving.iter().any(|&(_, _, q)| q);
        let mut quicks = std::mem::take(&mut *self.mirror_batch_quicks.borrow_mut());
        quicks.clear();
        quicks.reserve(surviving.len());
        if any_quick {
            let mut resources = None;
            let mirror_cache = (self.cache_mirrors
                && !self.keep_placed_srv
                && !super::inplace_entries::wanted())
            .then(|| self.mirror_cache.borrow());
            let mut views = None;
            for &(op_idx, record, is_quick) in &surviving {
                quicks.push(is_quick.then(|| {
                    if record == [0; 12] {
                        Quick::Nothing {
                            kind: Nothing::Empty,
                            words: Some(([0; 8], 0)),
                        }
                    } else if !crate::descriptor::is_view_record(record) {
                        Quick::Nothing {
                            kind: Nothing::Foreign,
                            words: Some(([0; 8], 0)),
                        }
                    } else if let Some((addr, size)) =
                        crate::descriptor::decode_inline_cbv_record(record)
                    {
                        Self::classify_inline_cbv(addr, size, true)
                    } else if let Some(cache) = mirror_cache.as_deref()
                        && let Some(c) = cache.get(&record)
                        && c.kind == ops[op_idx].0.kind
                        && self.stamp_current(&c.stamp, memory, epoch)
                    {
                        Quick::General
                    } else {
                        let views = views.get_or_insert_with(crate::descriptor::view_records);
                        let resources = resources.get_or_insert_with(|| self.resources.borrow());
                        Self::classify(views.get(record).as_deref().map_err(|&e| e), resources, true)
                    }
                }));
            }
        } else {
            quicks.resize(surviving.len(), None);
        }
        for ((op_idx, record, _), quick) in surviving.iter().zip(quicks.iter()) {
            let (heap, index, handle, _, _) = &ops[*op_idx];
            let res = if let Some(q) = *quick
                && let Some(done) = self.mirror_quick(heap, *index, *record, q, memory, epoch)
            {
                done
            } else {
                self.mirror_record(heap, *index, *record, memory, epoch)
            };
            if let Err(e) = res {
                failed.push((*handle, e));
            }
        }
        surviving.clear();
        quicks.clear();
        *self.mirror_batch_surviving.borrow_mut() = surviving;
        *self.mirror_batch_quicks.borrow_mut() = quicks;
        failed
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
    fn forget_entry(heap: &NativeHeap<B>, index: usize) {
        let mut mirrored = heap.mirrored.borrow_mut();
        if mirrored.contains_fast(index) {
            mirrored.remove(&index);
        }
        drop(mirrored);
        Self::forget_views(heap, index);
    }

    /// Write the cleared null descriptor into `index` once; skip when the host slot already holds it.
    #[inline]
    fn clear_slot_to_null(&self, heap: &NativeHeap<B>, index: usize) {
        if heap.slot_is_null(index) {
            return;
        }
        self.backend.clear_entry(&heap.heap, index);
        heap.note_null_written(index);
    }

    /// Foreign/empty with no stamp: host already holds cleared null and pending has no stale view.
    #[inline]
    fn skip_redundant_null(
        null_slots: &super::list::NullSlots,
        index: usize,
        record: [u8; 12],
        pending: &super::entries::Entries<([u8; 12], u64, u64)>,
        cleared_guest: bool,
    ) -> bool {
        if cleared_guest || crate::descriptor::is_view_record(record) {
            return false;
        }
        if !null_slots.is_set(index) {
            return false;
        }
        pending.is_empty()
            || pending
                .get(&index)
                .is_none_or(|&(rec, ..)| !crate::descriptor::is_view_record(rec))
    }

    /// [`Self::forget_entry`] without the stamp.
    fn forget_views(heap: &NativeHeap<B>, index: usize) {
        {
            let mut spanned = heap.spanned.borrow_mut();
            if !spanned.is_empty() && spanned.contains_fast(index) {
                spanned.remove(&index);
            }
        }
        {
            let mut unmapped = heap.unmapped.borrow_mut();
            if !unmapped.is_empty() && unmapped.contains_fast(index) {
                unmapped.remove(&index);
            }
        }
        {
            let mut own = heap.own_buffers.borrow_mut();
            if !own.of.is_empty() && own.of.contains_fast(index) {
                own.of.remove(&index);
            }
        }
        {
            let mut uavs = heap.twin_uavs.borrow_mut();
            if !uavs.is_empty() && uavs.contains_fast(index) {
                uavs.remove(&index);
            }
        }
        {
            let mut srvs = heap.twin_srvs.borrow_mut();
            if !srvs.is_empty() && srvs.contains_fast(index) {
                srvs.remove(&index);
            }
        }
        {
            let mut depth = heap.depth_srvs.borrow_mut();
            if !depth.is_empty() && depth.contains_fast(index) {
                depth.remove(&index);
            }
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

    /// Address/stride words of an inline CBV without locking the view table.
    #[inline]
    fn inline_cbv_words(addr: u64, size: u32) -> ([u32; 8], u32) {
        let view = crate::descriptor::View::Constant(addr, size);
        (
            super::descriptors::buffer_words(&view, |_| None)
                .map_or([0; 8], |w| [w[0], w[1], w[2], w[3], 0, 0, 0, 0]),
            4,
        )
    }

    /// [`Self::classify`] for an inline `"vC"` record: no `VIEWS` lock and no `Cow<View>`.
    #[inline]
    fn classify_inline_cbv(addr: u64, size: u32, need_tables: bool) -> Quick {
        if addr == 0 {
            Quick::Null {
                fixed: true,
                key: None,
                words: Some(([0; 8], 0)),
            }
        } else {
            Quick::Buffer {
                addr,
                size,
                key: None,
                constant: true,
                words: need_tables.then(|| Self::inline_cbv_words(addr, size)),
            }
        }
    }

    /// What a record is, from its view (`Err`: none) and the registered resources, with the
    /// address and stride words the heap's tables take where they follow from those alone
    /// (as [`Self::address_words`] and [`Self::stride_word`] give them). It writes nothing,
    /// takes no lock and reads no title object, so a table's records are classified together
    /// under one lock of the view table.
    fn classify(
        view: Result<&crate::descriptor::View, crate::descriptor::RecordError>,
        resources: &CacheMap<usize, Res<Rc<B::Texture>>>,
        need_tables: bool,
    ) -> Quick {
        let view = match view {
            Ok(view) => view,
            Err(e) => return Quick::Nothing { kind: Nothing::of(e), words: Some(([0; 8], 0)) },
        };
        match decode(view, resources) {
            // Its address words may be a texture's, read from the title's object: left to
            // `mirror_quick`, outside the lock.
            None => Quick::Nothing { kind: Nothing::undecoded(view, resources), words: None },
            Some(Decoded::Buffer { addr, size }) if addr != 0 && typed_buffer(view, resources).is_none() => {
                let words = need_tables.then(|| (super::descriptors::buffer_words(view, |r| super::descriptors::registered_buffer(resources, r)).map_or([0; 8], |w| [w[0], w[1], w[2], w[3], 0, 0, 0, 0]), super::descriptors::stride_word(view, resources)));
                use crate::descriptor::View;
                // As `stamp_of`: a view of a buffer object follows that object's version.
                let key = match view {
                    View::Shader(r, _) | View::Unordered(r, 0, _) => Some(*r),
                    _ => None,
                };
                Quick::Buffer { addr, size, key, constant: matches!(view, View::Constant(..)), words }
            }
            Some(Decoded::Buffer { addr: 0, .. }) => {
                use crate::descriptor::View;
                let key = match view {
                    View::Shader(r, _) | View::Unordered(r, 0, _) => Some(*r),
                    _ => None,
                };
                Quick::Null {
                    fixed: matches!(view, View::Constant(..) | View::Placed(..)),
                    key,
                    words: Some(([0; 8], 0)),
                }
            }
            Some(Decoded::Image { resource: 0, .. }) => {
                use crate::descriptor::View;
                let key = match view {
                    View::Shader(r, _) | View::Unordered(r, 0, _) => Some(*r),
                    _ => None,
                };
                Quick::ImageNull { key }
            }
            Some(_) => Quick::General,
        }
    }

    /// Shared with the ordered path. Stamps, pending attempts, and view records use the
    /// same comparison and classification in both modes.
    fn classify_changes(
        &self,
        heap: &NativeHeap<B>,
        indices: impl IntoIterator<Item = usize>,
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        mut saved: Option<&mut quick_run::Views>,
        need_tables: bool,
        record_of: impl Fn(usize) -> ([u8; 12], bool, Option<GuestSlot>),
    ) {
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let null_slots = heap.null_slots.borrow();
        let mut resources = None;
        // Hoist OnceLock once per classify (not per entry / miss).
        let inplace_off = !super::inplace_entries::wanted();
        let mirror_cache = (self.cache_mirrors && !self.keep_placed_srv && inplace_off)
            .then(|| self.mirror_cache.borrow());
        let guest_heap = self.guest_heap(heap);
        let mut guest_state = guest_heap.then(|| heap.guest.borrow_mut());
        let mut views = None;
        let mut stamps = mirrored.cursor();
        let (mut stale, mut to_clear) = if guest_heap {
            let mut stale = std::mem::take(&mut *self.guest_stale.borrow_mut());
            stale.clear();
            let mut to_clear = std::mem::take(&mut *self.guest_clear.borrow_mut());
            to_clear.clear();
            (stale, to_clear)
        } else {
            (Vec::new(), Vec::new())
        };
        for index in indices {
            let (record, read, guest) = record_of(index);
            let mut cleared_guest = false;
            if let Some(guest_state) = guest_state.as_deref_mut() {
                let claim = match guest {
                    Some(ref slot) => guest_state.claim_slot(index, slot, self.guest_mode),
                    None => {
                        let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                        guest_state.claim_non_guest(index, tag, self.guest_mode)
                    }
                };
                match claim {
                    // Unchanged active guest: skip pending HashMap; only clean a rare reinserted stamp.
                    GuestClaim::GuestKept => {
                        if stamps.contains_fast(index) {
                            guest_state.mark_dirty(index);
                            stale.push(index);
                        }
                        continue;
                    }
                    GuestClaim::Guest => {
                        if stamps.contains_fast(index) {
                            guest_state.mark_dirty(index);
                            stale.push(index);
                        } else if !pending.is_empty() && pending.get(&index).is_some() {
                            stale.push(index);
                        }
                        continue;
                    }
                    GuestClaim::ClearAndCpu => {
                        to_clear.push(index);
                        cleared_guest = true;
                    }
                    GuestClaim::Cpu => {}
                }
            }
            // Failed reads must not remirror/null: keep the host entry (unread diagnostics only).
            if !read {
                continue;
            }
            let _ = self.classify_slot(
                index,
                record,
                cleared_guest,
                dependencies,
                &pending,
                &null_slots,
                &mut stamps,
                &mirror_cache,
                &mut resources,
                &mut views,
                &mut saved,
                need_tables,
                quick,
                heap,
            );
        }
        drop((mirrored, pending, null_slots, resources, mirror_cache, views, guest_state));
        if guest_heap {
            for &index in &to_clear {
                self.clear_guest_entry(heap, index);
            }
            self.forget_guest_stamps(heap, &stale);
            stale.clear();
            to_clear.clear();
            *self.guest_stale.borrow_mut() = stale;
            *self.guest_clear.borrow_mut() = to_clear;
        }
    }

    /// Hot path for `records_readable` non-guest spans: pointer arithmetic + [`record_eq`] against
    /// stamps, no closure / slice bounds per slot. Same predicates as [`Self::classify_changes`].
    /// Small / pool-off spans iterate `indices` directly (no `Vec` copy); large opt-in parallel
    /// spans use [`remirror_pool`] without materializing a range as indices first.
    fn classify_changes_loaded(
        &self,
        heap: &NativeHeap<B>,
        indices: remirror_pool::Span<'_>,
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        mut saved: Option<&mut quick_run::Views>,
        need_tables: bool,
        heap_start: u64,
        step: u64,
        inplace_wanted: bool,
    ) {
        let mut candidates = std::mem::take(&mut *self.remirror_candidates.borrow_mut());
        let parallel = remirror_pool::should_parallel(indices.len());
        if parallel {
            let mirrored = heap.mirrored.borrow();
            let pending = heap.pending_mirror.borrow();
            let null_slots = heap.null_slots.borrow();
            let filter = remirror_pool::LoadedFilter {
                heap_start,
                step,
                deps: dependencies,
                inplace_wanted,
                mirrored: &mirrored,
                null_slots: &null_slots,
                pending: &pending,
            };
            match &indices {
                remirror_pool::Span::Range(range) => {
                    remirror_pool::prefilter_loaded_range(&filter, range.clone(), &mut candidates);
                }
                remirror_pool::Span::Slice(slice) => {
                    remirror_pool::prefilter_loaded(&filter, slice, &mut candidates);
                }
            }
        }
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let null_slots = heap.null_slots.borrow();
        let mut resources = None;
        let mirror_cache = (self.cache_mirrors && !self.keep_placed_srv && !inplace_wanted)
            .then(|| self.mirror_cache.borrow());
        let mut views = None;
        let mut stamps = mirrored.cursor();
        let pending_empty = pending.is_empty();
        let mut classify_one = |index: usize| {
            let handle = heap_start + index as u64 * step;
            // One volatile load reused on miss (avoids TOCTOU double-read).
            // SAFETY: `loads` from records_readable; index is inside the scanned gap.
            let record = unsafe { record_loaded_with(handle, inplace_wanted) };
            if let Some(stamp) = stamps.get(index) {
                if same_record(&record, &stamp.record)
                    && self.stamp_current(stamp, dependencies.memory, dependencies.resources)
                {
                    return;
                }
            } else if Self::skip_redundant_null(&null_slots, index, record, &pending, false) {
                return;
            }
            if !pending_empty
                && pending.get(&index).is_some_and(|&(rec, mem, res)| {
                    (!crate::descriptor::is_view_record(rec)
                        && !crate::descriptor::is_view_record(record))
                        || (same_record(&rec, &record)
                            && mem == dependencies.memory
                            && res == dependencies.resources)
                })
            {
                return;
            }
            let kind = self.classify_miss_kind(
                heap,
                index,
                record,
                dependencies,
                &mirror_cache,
                &mut resources,
                &mut views,
                &mut saved,
                need_tables,
            );
            quick.push((index, record, kind));
        };
        if parallel {
            for &index in &candidates {
                classify_one(index);
            }
        } else {
            match indices {
                remirror_pool::Span::Range(range) => {
                    for index in range {
                        classify_one(index);
                    }
                }
                remirror_pool::Span::Slice(slice) => {
                    for &index in slice {
                        classify_one(index);
                    }
                }
            }
        }
        drop((mirrored, pending, null_slots, resources, mirror_cache, views));
        candidates.clear();
        *self.remirror_candidates.borrow_mut() = candidates;
    }

    /// Hot path for `loads && guest_heap && !inplace`: 16-byte head reads, bitset stamp probes,
    /// same claims/clears/quick as [`Self::classify_changes`].
    /// Small / pool-off spans iterate directly (no index `Vec`); large opt-in parallel spans use
    /// [`remirror_pool::prefilter_guest_range`] / slice prefilter without a forced copy first.
    fn classify_changes_guest_loaded(
        &self,
        heap: &NativeHeap<B>,
        indices: remirror_pool::Span<'_>,
        dependencies: table_clean::Dependencies,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        mut saved: Option<&mut quick_run::Views>,
        need_tables: bool,
        heap_start: u64,
        step: u64,
    ) {
        debug_assert_eq!(step, 32, "resource guest heaps use 32-byte slots");
        let mut candidates = std::mem::take(&mut *self.remirror_candidates.borrow_mut());
        let parallel = remirror_pool::should_parallel(indices.len());
        if parallel {
            let mirrored = heap.mirrored.borrow();
            let pending = heap.pending_mirror.borrow();
            let null_slots = heap.null_slots.borrow();
            let guest = heap.guest.borrow();
            let filter = remirror_pool::GuestFilter {
                heap_start,
                step,
                deps: dependencies,
                mode: self.guest_mode,
                mirrored: &mirrored,
                guest: &guest,
                null_slots: &null_slots,
                pending: &pending,
            };
            match &indices {
                remirror_pool::Span::Range(range) => {
                    remirror_pool::prefilter_guest_range(&filter, range.clone(), &mut candidates);
                }
                remirror_pool::Span::Slice(slice) => {
                    remirror_pool::prefilter_guest(&filter, slice, &mut candidates);
                }
            }
        }
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let null_slots = heap.null_slots.borrow();
        let mut resources = None;
        let mirror_cache = (self.cache_mirrors && !self.keep_placed_srv)
            .then(|| self.mirror_cache.borrow());
        let mut views = None;
        let mut stamps = mirrored.cursor();
        let pending_empty = pending.is_empty();
        let mut guest_state = heap.guest.borrow_mut();
        let mut stale = std::mem::take(&mut *self.guest_stale.borrow_mut());
        stale.clear();
        let mut to_clear = std::mem::take(&mut *self.guest_clear.borrow_mut());
        to_clear.clear();
        let mode = self.guest_mode;
        let mut classify_one = |index: usize| {
            let ptr = (heap_start + index as u64 * step) as *const u8;
            // SAFETY: `loads` from records_readable; guest_heap implies index < count.
            let head = unsafe { ptr.cast::<[u8; 16]>().read_volatile() };
            let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
            let is_guest = baremetal_backend::guest_descriptor::is_view_tag_bytes(&head[..4])
                && head[12..16] != [0; 4];
            let mut cleared_guest = false;
            if is_guest {
                // SAFETY: guest slot; bytes 16..32 lie in the same live heap entry.
                let tail = unsafe { ptr.cast::<[u8; 16]>().add(1).read_volatile() };
                let mut slot = std::mem::MaybeUninit::<GuestSlot>::uninit();
                // SAFETY: both halves written before assume_init.
                let slot = unsafe {
                    std::ptr::copy_nonoverlapping(head.as_ptr(), slot.as_mut_ptr().cast(), 16);
                    std::ptr::copy_nonoverlapping(
                        tail.as_ptr(),
                        slot.as_mut_ptr().cast::<u8>().add(16),
                        16,
                    );
                    slot.assume_init()
                };
                match guest_state.claim_slot(index, &slot, mode) {
                    GuestClaim::GuestKept => {
                        if stamps.contains_fast(index) {
                            guest_state.mark_dirty(index);
                            stale.push(index);
                        }
                        return;
                    }
                    GuestClaim::Guest => {
                        if stamps.contains_fast(index) {
                            guest_state.mark_dirty(index);
                            stale.push(index);
                        } else if !pending_empty && pending.get(&index).is_some() {
                            stale.push(index);
                        }
                        return;
                    }
                    GuestClaim::ClearAndCpu => {
                        to_clear.push(index);
                        cleared_guest = true;
                    }
                    GuestClaim::Cpu => {}
                }
            } else if guest_state.needs_non_guest_claim(index) {
                let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                match guest_state.claim_non_guest(index, tag, mode) {
                    GuestClaim::ClearAndCpu => {
                        to_clear.push(index);
                        cleared_guest = true;
                    }
                    GuestClaim::Cpu => {}
                    GuestClaim::GuestKept | GuestClaim::Guest => unreachable!("non-guest claim"),
                }
            }
            if !stamps.contains_fast(index) {
                if !cleared_guest && is_zero_record(&record) && null_slots.is_set(index) {
                    return;
                }
                if !cleared_guest
                    && !pending_empty
                    && pending.get(&index).is_some_and(|&(rec, mem, res)| {
                        (!crate::descriptor::is_view_record(rec)
                            && !crate::descriptor::is_view_record(record))
                            || (same_record(&rec, &record)
                                && mem == dependencies.memory
                                && res == dependencies.resources)
                    })
                {
                    return;
                }
                if Self::skip_redundant_null(&null_slots, index, record, &pending, cleared_guest) {
                    return;
                }
            } else if let Some(stamp) = stamps.get(index) {
                if same_record(&stamp.record, &record)
                    && self.stamp_current(stamp, dependencies.memory, dependencies.resources)
                {
                    return;
                }
                if !cleared_guest
                    && !pending_empty
                    && pending.get(&index).is_some_and(|&(rec, mem, res)| {
                        (!crate::descriptor::is_view_record(rec)
                            && !crate::descriptor::is_view_record(record))
                            || (same_record(&rec, &record)
                                && mem == dependencies.memory
                                && res == dependencies.resources)
                    })
                {
                    return;
                }
            }
            // Stamped ring slot overwritten with zeros / foreign: skip classify_miss_kind.
            if is_zero_record(&record) {
                quick.push((
                    index,
                    record,
                    Quick::Nothing {
                        kind: Nothing::Empty,
                        words: Some(([0; 8], 0)),
                    },
                ));
                return;
            }
            if !crate::descriptor::is_view_record(record) {
                quick.push((
                    index,
                    record,
                    Quick::Nothing {
                        kind: Nothing::Foreign,
                        words: Some(([0; 8], 0)),
                    },
                ));
                return;
            }
            let kind = self.classify_miss_kind(
                heap,
                index,
                record,
                dependencies,
                &mirror_cache,
                &mut resources,
                &mut views,
                &mut saved,
                need_tables,
            );
            quick.push((index, record, kind));
        };
        if parallel {
            for &index in &candidates {
                classify_one(index);
            }
        } else {
            match indices {
                remirror_pool::Span::Range(range) => {
                    for index in range {
                        classify_one(index);
                    }
                }
                remirror_pool::Span::Slice(slice) => {
                    for &index in slice {
                        classify_one(index);
                    }
                }
            }
        }
        drop((mirrored, pending, null_slots, resources, mirror_cache, views, guest_state));
        for &index in &to_clear {
            self.clear_guest_entry(heap, index);
        }
        self.forget_guest_stamps(heap, &stale);
        stale.clear();
        to_clear.clear();
        *self.guest_stale.borrow_mut() = stale;
        *self.guest_clear.borrow_mut() = to_clear;
        candidates.clear();
        *self.remirror_candidates.borrow_mut() = candidates;
    }

    /// Stamp / pending / miss classification for one slot after its 12-byte record is known.
    /// Returns true when the slot is current (or pending-current) and should not enter `quick`.
    #[inline(always)]
    fn classify_slot<'a>(
        &'a self,
        index: usize,
        record: [u8; 12],
        cleared_guest: bool,
        dependencies: table_clean::Dependencies,
        pending: &super::entries::Entries<([u8; 12], u64, u64)>,
        null_slots: &super::list::NullSlots,
        stamps: &mut super::entries::Cursor<'_, MirrorStamp>,
        mirror_cache: &Option<std::cell::Ref<'_, FxHashMap<[u8; 12], mirror_cache::CachedMirror<B::Descriptor>>>>,
        resources: &mut Option<std::cell::Ref<'a, CacheMap<usize, Res<Rc<B::Texture>>>>>,
        views: &mut Option<crate::descriptor::ViewRecords>,
        saved: &mut Option<&mut quick_run::Views>,
        need_tables: bool,
        quick: &mut Vec<(usize, [u8; 12], Quick)>,
        heap: &NativeHeap<B>,
    ) -> bool {
        let has_stamp = stamps.contains_fast(index);
        let current = if has_stamp {
            let stamp = stamps.get(index).expect("present bit");
            same_record(&stamp.record, &record)
                && self.stamp_current(stamp, dependencies.memory, dependencies.resources)
        } else {
            // Empty + host already null: current. Empty without null bit falls through to write once.
            !cleared_guest && is_zero_record(&record) && null_slots.is_set(index)
        };
        if current {
            return true;
        }
        // Only consult pending when the stamp path is stale — otherwise ~40k+ wasted HashMap gets/frame.
        // Skip the get entirely when pending is empty (common after a clean ring drain).
        let pending_current = !cleared_guest
            && !pending.is_empty()
            && pending.get(&index).is_some_and(|&(rec, mem, res)| {
                (!crate::descriptor::is_view_record(rec)
                    && !crate::descriptor::is_view_record(record))
                    || (same_record(&rec, &record)
                        && mem == dependencies.memory
                        && res == dependencies.resources)
            });
        if pending_current {
            return true;
        }
        if !has_stamp && Self::skip_redundant_null(null_slots, index, record, pending, cleared_guest)
        {
            return true;
        }
        let kind = self.classify_miss_kind(
            heap,
            index,
            record,
            dependencies,
            mirror_cache,
            resources,
            views,
            saved,
            need_tables,
        );
        quick.push((index, record, kind));
        false
    }

    #[inline(always)]
    fn classify_miss_kind<'a>(
        &'a self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        dependencies: table_clean::Dependencies,
        mirror_cache: &Option<std::cell::Ref<'_, FxHashMap<[u8; 12], mirror_cache::CachedMirror<B::Descriptor>>>>,
        resources: &mut Option<std::cell::Ref<'a, CacheMap<usize, Res<Rc<B::Texture>>>>>,
        views: &mut Option<crate::descriptor::ViewRecords>,
        saved: &mut Option<&mut quick_run::Views>,
        need_tables: bool,
    ) -> Quick {
        if is_zero_record(&record) {
            Quick::Nothing {
                kind: Nothing::Empty,
                words: Some(([0; 8], 0)),
            }
        } else if !crate::descriptor::is_view_record(record) {
            Quick::Nothing {
                kind: Nothing::Foreign,
                words: Some(([0; 8], 0)),
            }
        } else if let Some((addr, size)) = crate::descriptor::decode_inline_cbv_record(record) {
            Self::classify_inline_cbv(addr, size, need_tables)
        } else if let Some(cache) = mirror_cache.as_deref()
            && let Some(c) = cache.get(&record)
            && c.kind == heap.kind
            && self.stamp_current(&c.stamp, dependencies.memory, dependencies.resources)
        {
            // Cached mirror hit: quick_run_prefix replays the cached entry directly without
            // contending on the global VIEWS mutex or classifying against resources.
            Quick::General
        } else {
            let views = views.get_or_insert_with(crate::descriptor::view_records);
            let resources = resources.get_or_insert_with(|| self.resources.borrow());
            let view = views.get(record);
            let kind = Self::classify(view.as_deref().map_err(|&e| e), resources, need_tables);
            if let Quick::Nothing { words: None, .. } = kind
                && let (Some(saved), Ok(view)) = (saved.as_deref_mut(), view)
            {
                saved.push((index, view.into_owned()));
            }
            kind
        }
    }

    /// [`Self::mirror_record`] for the two kinds a ring heap's fresh entries mostly are, with
    /// nothing decoded twice, hashed or allocated: a plain buffer view that one pool mapping
    /// holds, and a record that is no view. The same state as the general path leaves; `None`
    /// when that path must run (a buffer no single mapping holds: spans, wraps, unmapped memory;
    /// a record with a cached snapshot).
    fn mirror_quick(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], quick: Quick, memory: u64, epoch: u64) -> Option<Result<bool, String>> {
        self.mirror_quick_skip(heap, index, record, quick, memory, epoch, false)
    }

    /// Like [`Self::mirror_quick`], but when `skip_backend` the IR write/clear is left to GPU translate.
    fn mirror_quick_skip(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        quick: Quick,
        memory: u64,
        epoch: u64,
        skip_backend: bool,
    ) -> Option<Result<bool, String>> {
        self.mirror_quick_with(heap, index, quick, (record, memory, epoch), skip_backend, |entry| {
            self.backend.write_buffer(&heap.heap, entry.index, &entry.buffer, entry.address, entry.size);
        })
    }

    fn mirror_quick_with(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        quick: Quick,
        (record, memory, epoch): ([u8; 12], u64, u64),
        skip_backend: bool,
        write: impl FnOnce(BufferEntry<Rc<B::Buffer>>),
    ) -> Option<Result<bool, String>> {
        // The heap's address and stride tables, if made, as the general path writes them.
        let tables = |words: Option<([u32; 8], u32)>| {
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            if addresses.is_none() && strides.is_none() { return; }
            let (address, stride) = words.unwrap_or_else(|| {
                if let Some((addr, size)) = crate::descriptor::decode_inline_cbv_record(record) {
                    if addr == 0 {
                        ([0; 8], 0)
                    } else {
                        Self::inline_cbv_words(addr, size)
                    }
                } else {
                    // Read in place (#13): neither takes a lock of the view table.
                    let views = crate::descriptor::view_records();
                    let view = views.get(record).ok();
                    (self.address_words(view.as_deref()), self.stride_word(view.as_deref()))
                }
            });
            if let Some(pages) = &*addresses { pages.write_at(8 * index, &address); }
            // No texture view takes this path: no minimum LOD clamp.
            if let Some(pages) = &*strides { Self::write_stride_words(pages, index, stride, 0); }
        };
        match quick {
            Quick::General => None,
            Quick::Nothing { kind, words } => {
                // A snapshot of the record replays in the general path (a view whose resource
                // the title is still releasing).
                if crate::descriptor::is_view_record(record)
                    && self.cache_mirrors
                    && self.mirror_cache.borrow().contains_key(&record)
                {
                    return None;
                }
                Self::forget_entry(heap, index);
                tables(words);
                // Only empty/foreign need a cleared Metal null; unregistered/pending views keep
                // the prior host entry until they resolve.
                if matches!(kind, Nothing::Empty | Nothing::Foreign) {
                    if skip_backend {
                        heap.note_null_written(index);
                    } else {
                        self.clear_slot_to_null(heap, index);
                    }
                }
                self.count_quick(record, Some(kind), false);
                Some(Ok(false))
            }
            Quick::Null { fixed, key, words } => {
                // Metal slot already holds the buffer null: refresh the stamp only.
                // Guests never reach here (classify/claim filter them); pending means incomplete.
                let already_buffer_null = {
                    let pending = heap.pending_mirror.borrow();
                    let mirrored = heap.mirrored.borrow();
                    !pending.contains_fast(index)
                        && mirrored.get(&index).is_some_and(|s| s.null_kind() == 1)
                };
                if already_buffer_null {
                    let mut stamp = self.quick_stamp(record, memory, epoch, key);
                    stamp.set_fixed_null(fixed);
                    stamp.set_null_kind(1);
                    heap.mark_mirrored(index, stamp);
                    return Some(Ok(true));
                }
                let Ok(null) = self.null_view() else {
                    return None;
                };
                let skip_cleanup = self.skip_quick_buffer_cleanup(heap, index);
                if !skip_cleanup {
                    Self::forget_views(heap, index);
                }
                tables(words);
                heap.title_views.borrow_mut().remove(&index);
                if !skip_backend {
                    self.backend
                        .write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
                }
                heap.note_non_null_written(index);
                if !skip_cleanup {
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    heap.shows(index, None);
                }
                let mut stamp = self.quick_stamp(record, memory, epoch, key);
                stamp.set_fixed_null(fixed);
                stamp.set_null_kind(1);
                heap.mark_mirrored(index, stamp);
                self.publish_inplace(heap, index, record, Some(super::inplace_entries::Published::Null));
                Some(Ok(true))
            }
            Quick::ImageNull { key } => {
                let already_image_null = {
                    let pending = heap.pending_mirror.borrow();
                    let mirrored = heap.mirrored.borrow();
                    !pending.contains_fast(index)
                        && mirrored.get(&index).is_some_and(|s| s.null_kind() == 2)
                };
                if already_image_null {
                    let mut stamp = self.quick_stamp(record, memory, epoch, key);
                    stamp.set_fixed_null(true);
                    stamp.set_null_kind(2);
                    stamp.set_memory_free(true);
                    heap.mark_mirrored(index, stamp);
                    return Some(Ok(true));
                }
                let skip_cleanup = self.skip_quick_buffer_cleanup(heap, index);
                if !skip_cleanup {
                    Self::forget_views(heap, index);
                }
                tables(None);
                heap.title_views.borrow_mut().remove(&index);
                self.clear_slot_to_null(heap, index);
                if !skip_cleanup {
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    heap.shows(index, None);
                }
                let mut stamp = self.quick_stamp(record, memory, epoch, key);
                stamp.set_fixed_null(true);
                stamp.set_null_kind(2);
                stamp.set_memory_free(true);
                heap.pending_mirror.borrow_mut().remove(&index);
                heap.mark_mirrored(index, stamp);
                self.publish_inplace(heap, index, record, Some(super::inplace_entries::Published::Null));
                Some(Ok(true))
            }
            Quick::Buffer { addr, size, key, constant, words } => {
                self.forget_released();
                let (buf, ptr, sig, entry) = self.resolve_entry(record, addr, size)?;
                let skip_cleanup = self.skip_quick_buffer_cleanup(heap, index);
                // The stamp is replaced below: nothing between here and there can fail.
                if !skip_cleanup { Self::forget_views(heap, index); }
                tables(words);
                // Followed as the general path follows a view one pool run holds.
                match sig {
                    Some(sig) => drop(heap.title_views.borrow_mut().insert(index, (addr, u64::from(size), Some(sig)))),
                    None => drop(heap.title_views.borrow_mut().remove(&index)),
                }
                if !skip_backend {
                    match entry {
                        Some(entry) => {
                            self.backend.write_buffer_words(&heap.heap, index, &buf, entry, size)
                        }
                        None => write(BufferEntry {
                            index,
                            buffer: buf,
                            address: ptr,
                            size,
                        }),
                    }
                }
                heap.note_non_null_written(index);
                if !skip_cleanup {
                    heap.typed_pending.borrow_mut().set(index, false, false);
                    heap.shows(index, None);
                }
                let mut stamp = self.quick_stamp(record, memory, epoch, key);
                stamp.set_range((size > 0).then_some((addr, u64::from(size))));
                heap.mark_mirrored(index, stamp);
                self.count_quick(record, None, constant);
                self.publish_inplace(heap, index, record, None);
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
    #[allow(clippy::type_complexity)]
    fn resolve_entry(&self, record: [u8; 12], addr: u64, size: u32) -> Option<(Rc<B::Buffer>, *const u8, Option<u64>, Option<[u64; 3]>)> {
        let mode = self.entry_mode.get();
        let len = u64::from(size);
        if mode == EntryMode::Off {
            let (buf, ptr, sig) = self.resolve_pool_followed(addr, len).ok().flatten()?;
            return Some((buf, ptr, sig, None));
        }
        let generation = self.memory.generation();
        let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
        let kept = {
            let mut cache = self.entry_cache.borrow_mut();
            if cache.generation != generation || cache.map.len() >= ENTRY_CACHE_LIMIT {
                cache.map.clear();
                cache.generation = generation;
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
            self.entry_cache.borrow_mut().map.insert(ticket, EntryHit { addr, size, buf: Rc::downgrade(&buf), ptr, sig, words });
        }
        // Verify mode writes as the cache-off path does.
        Some((buf, ptr, sig, if mode == EntryMode::On { words } else { None }))
    }

    /// The decode-cache miss counters of one quick mirror, as the general path counts them.
    fn count_quick(&self, record: [u8; 12], nothing: Option<Nothing>, constant: bool) {
        #[cfg(test)]
        self.quick_mirrored.set(self.quick_mirrored.get() + 1);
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
        let (Ok(old_view), Ok(new_view)) = (views.get(stamp.record), views.get(record)) else {
            return false;
        };
        let (View::Placed(false, old_res, old_desc), View::Placed(false, res, desc)) =
            (old_view.as_ref(), new_view.as_ref())
        else {
            return false;
        };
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
            .and_then(|s| s.resources());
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
        heap.note_non_null_written(index);
        heap.mark_mirrored(
            index,
            {
                let mut stamp = MirrorStamp::new(record, memory, epoch, resources, false);
                stamp.set_fixed_null(words[2] == 0);
                stamp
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

    /// Both callers have already checked the slot's stamp; table scans also supply its bytes.
    fn mirror_record(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> Result<bool, String> {
        self.mirror_record_typed(heap, index, record, memory, epoch, false)
    }

    fn mirror_record_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64, promote_typed: bool) -> Result<bool, String> {
        if self.keep_placed_srv && self.defer_placed_srv(heap, index, record) {
            return Ok(false);
        }
        Self::forget_entry(heap, index);
        let miss = match self.cached_mirror(heap, index, record, memory, epoch, promote_typed) {
            Ok(()) => {
                self.publish_inplace(heap, index, record, None);
                return Ok(true);
            }
            Err(reason) => reason,
        };
        let (view, nothing) = match crate::descriptor::view_records().get(record) {
            Ok(view) => (Some(view.into_owned()), Nothing::Unknown),
            Err(e) => (None, Nothing::of(e)),
        };
        if heap.kind == HeapKind::Resource
            && let Some(addresses) = &*heap.addresses.borrow()
        {
            addresses.write_at(8 * index, &self.address_words(view.as_ref()));
        }
        if heap.kind == HeapKind::Resource
            && let Some(strides) = &*heap.strides.borrow()
        {
            self.write_strides(strides, index, view.as_ref());
        }
        let Some(view) = view else {
            if matches!(nothing, Nothing::Empty | Nothing::Foreign) {
                self.clear_slot_to_null(heap, index);
            }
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
            heap.title_views.borrow_mut().remove(&index);
        }
        let mut published_kind = None;
        match decoded {
            // A buffer view of address 0 (what D3D12 writes for a null view): the null view, and
            // mirrored like any other entry, whatever its size. Nothing is ever mapped at 0 here
            // (title addresses are this process's, and `apps/baremetal/build.rs` keeps page 0 as
            // `__PAGEZERO`), and no buffer object is at 0 (a resource at address 0 is refused), so
            // neither a pool nor a wrap of the title's pages can ever hold it. Taken for memory in
            // no pool, it was tried again after every change to the pool table, which world
            // streaming makes all the time. Not a view whose title pages are followed either.
            Decoded::Buffer { addr: 0, .. } => {
                published_kind = Some(super::inplace_entries::Published::Null);
                stamp.set_fixed_null(matches!(view, crate::descriptor::View::Constant(..) | crate::descriptor::View::Placed(..)));
                stamp.set_null_kind(1);
                heap.title_views.borrow_mut().remove(&index);
                let null = self.null_view()?;
                self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
                heap.note_non_null_written(index);
                // No typed view over the null view: one pending from the entry's last record goes.
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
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
                            // Cross-mapping views benefit from caching their expensive validation.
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
                        if addr != 0 && size != 0 && unmapped.len() < UNMAPPED_ENTRIES {
                            unmapped.insert(index, (addr, u64::from(size)));
                        }
                        drop(unmapped);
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
                        heap.note_non_null_written(index);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        // The null view has replaced whatever the cached record used to show.
                        heap.mirrored.borrow_mut().remove(&index);
                        heap.pending_mirror.borrow_mut().insert(
                            index,
                            (
                                stamp.record,
                                stamp.memory.get(),
                                stamp.epoch.get(),
                            ),
                        );
                        heap.shows(index, None);
                        return Err(e.into());
                    }
                };
                self.backend
                    .write_buffer(&heap.heap, index, &buf, ptr, size);
                heap.note_non_null_written(index);
                let (is_typed, is_explicit) = match typed_buffer(&view, &resources) {
                    Some((_, _, explicit)) => (true, explicit),
                    None => (false, false),
                };
                if super::descriptors::tracing_formats() {
                    super::descriptors::note_untyped(heap.start, index, &view, is_typed);
                }
                heap.typed_pending
                    .borrow_mut()
                    .set(index, is_typed, is_explicit);
                heap.shows(index, None);
                if own_key.is_none() && size > 0 {
                    stamp.set_range(Some((addr, u64::from(size))));
                }
                published_kind = Some(super::inplace_entries::Published::Buffer);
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
                        self.clear_slot_to_null(heap, index);
                        heap.shows(index, None);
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
                    // An evicted texture: made again at the next submission, which writes this
                    // entry then (registering bumps the epoch its retry waits for). Until then the
                    // entry shows nothing rather than what it showed before.
                    if self.evicted.borrow().contains(&resource) {
                        self.wanted.borrow_mut().push(resource);
                        self.clear_slot_to_null(heap, index);
                        heap.shows(index, None);
                    }
                    // A view of no resource (D3D12's null descriptor): reads 0 and sizes 0, as the
                    // zeroed entry does, not as the view shown there before.
                    if resource == 0 {
                        self.clear_slot_to_null(heap, index);
                        heap.shows(index, None);
                        heap.typed_pending.borrow_mut().set(index, false, false);
                        heap.pending_mirror.borrow_mut().remove(&index);
                        stamp.set_fixed_null(true);
                        stamp.set_null_kind(2);
                        stamp.set_memory_free(true);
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
                heap.note_non_null_written(index);
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, Some(resource));
                if !matches!(view, crate::descriptor::View::Placed(..)) {
                    stamp.set_memory_free(true);
                }
                published_kind = Some(super::inplace_entries::Published::Image);
            }
            Decoded::Sampler { desc, lod_bias } => {
                let s = self.backend.create_sampler(&desc)?;
                self.backend.write_sampler(&heap.heap, index, &s, lod_bias);
                heap.note_non_null_written(index);
                heap.typed_pending.borrow_mut().set(index, false, false);
                heap.shows(index, None);
                stamp.set_memory_free(true);
                if super::inplace_entries::wanted() {
                    super::inplace_entries::note_fallback(super::inplace_entries::Fallback::Sampler);
                }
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
    }

    /// Notes the textures the tables `root` binds hold unordered access views of: what a prepared
    /// dispatch may write. More than it does write (the shader may not use every entry).
    ///
    /// shortcut: a shader that indexes the descriptor heap itself, and pixel shader writes, are
    /// not seen; add them when a title texture needs it.
    fn note_written(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        // Most draws bind no resource tables; skip scratch take + loop (~8500 cmds/frame).
        if !root.iter().any(|r| {
            matches!(r, Some(Root::Table(h, _)) if h.kind == HeapKind::Resource)
        }) {
            return;
        }
        let mut written = std::mem::take(&mut *self.note_written_scratch.borrow_mut());
        written.clear();
        // Hoist OnceLock out of the per-table loop.
        let uav_declared_only = super::textures::uav_declared_only();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            // `BAREMETAL_UAV_DECLARED_ONLY=1`: only the entries the shader's metadata declares for
            // this table, so a neighbour it never names keeps taking the title's uploads.
            let declared = uav_declared_only
                .then(|| table_declared_count(slot, binding))
                .flatten();
            let span = match declared {
                Some(n) => *at..(*at + n).min(h.count),
                None => Self::table_span(h, slot, *at, binding),
            };
            self.append_table_written_for_note(h, span, &mut written);
        }
        if !written.is_empty() {
            // UAV binds in this command: drop per-submission clean skips so later draws recheck.
            self.bust_seen_tables();
            if let Some(back) = self.written.borrow_mut().as_mut() {
                back.extend(written.iter().copied());
            }
            self.gpu_written.borrow_mut().extend(written.iter().copied());
            written.clear();
        }
        *self.note_written_scratch.borrow_mut() = written;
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
    ) -> FxHashSet<usize>
    where
        B: 'a,
    {
        #[cfg(target_os = "macos")]
        let _timer = baremetal_metal::frame_time::Timer::new(
            baremetal_metal::frame_time::Metric::TextureCensus,
        );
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
    ) -> FxHashSet<usize> {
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
        let mut named = FxHashSet::default();
        let mut records = Vec::new();
        let mut views = None;
        let resources = self.resources.borrow();
        let step = Self::step(HeapKind::Resource) as usize;
        let add_view = |v: &View, out: &mut FxHashSet<usize>| match v {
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
        let mut scan = |heap: u64, start: usize, end: usize, readable: bool| {
            if fast_mode_on && readable {
                for index in start..end {
                    let handle = heap + (index * step) as u64;
                    // SAFETY: `readable` came from `records_readable` over the whole heap (32B resource slot).
                    let head = unsafe { (handle as *const [u8; 16]).read_volatile() };
                    let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
                    // Only vVIE / vP name textures; empty, foreign, and inline vC never take VIEWS.
                    if &record[..4] != b"vVIE" && &record[..2] != b"vP" {
                        continue;
                    }
                    if guest_on {
                        let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
                        if check != 0 {
                            // SAFETY: bytes `16..32` belong to the same 32-byte slot in the resource heap.
                            let v = unsafe { ((handle + 16) as *const [u8; 16]).read_volatile() };
                            if check == baremetal_backend::guest_descriptor::check_word(&v) {
                                continue;
                            }
                        }
                    }
                    let views = views.get_or_insert_with(crate::descriptor::view_records);
                    if let Ok(v) = views.get(record) {
                        add_view(&v, &mut named);
                    }
                }
                return true;
            }
            records.resize((end - start) * step, 0);
            if !super::safe_read((heap + (start * step) as u64) as *const u8, &mut records) {
                return false;
            }
            for record in records.chunks_exact(step).filter(|r| r[..12] != [0; 12]) {
                let record: [u8; 12] = record[..12].try_into().expect("12 bytes");
                // Only vVIE / vP name textures; skip empty, foreign, and inline vC before VIEWS.
                if &record[..4] != b"vVIE" && &record[..2] != b"vP" {
                    continue;
                }
                let views = views.get_or_insert_with(crate::descriptor::view_records);
                if let Ok(v) = views.get(record) {
                    add_view(&v, &mut named);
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
        named
    }

    /// Whether any texture is given up under the texture budget and not made again.
    pub(crate) fn any_evicted(&self) -> bool {
        !self.evicted.borrow().is_empty()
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
        batch: Option<&descriptor_batch::Check>,
    ) {
        #[cfg(target_os = "macos")]
        let _pool = baremetal_metal::metal::AutoreleaseGuard::push();
        // Inclusive of mirror() calls; report separately so they are not added twice to mirror.
        #[cfg(target_os = "macos")]
        let _remirror = Timer::counted(Metric::Remirror, Metric::Remirrors);
        self.clear_inplace_keeps_if_memory_moved();
        let pool_gen = self.memory.generation();
        // Hoist OnceLock / switch lookups out of the per-table and per-entry loops: with
        // `BAREMETAL_DESC_SITES=off` these must not pay even an atomic load per entry (#536).
        let trace = super::descriptor_trace::on();
        let silent_on = super::silent::on();
        let inplace_on = super::inplace_entries::on();
        let inplace_checking = super::inplace_entries::checking();
        let heap_trace = heap_set_trace();
        let sites_announce = self.desc_sites.announce();
        let sites_skip = self.desc_sites.skip_scans();
        let sites_check = self.desc_sites == desc_sites::Mode::Check;
        let program = binding.map_or("no binding", |b| &*b.name);
        let promote_typed = binding
            .is_some_and(|b| b.typed_buffers || b.ps.as_ref().is_some_and(|p| p.typed_buffers));
        let mut views = self.quick_views.take();
        views.clear();
        let mut span = self.remirror_span.take();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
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
                let needed_end = reach.map_or(end, |n| at.saturating_add(n).min(h.count));
                super::descriptor_trace::needed(h.start, (*at, needed_end));
            }
            let mut past = trace.then(Vec::new);
            if heap_trace.is_some() {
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
            if dependencies != self.seen_deps.get() {
                self.bust_seen_tables();
                self.seen_deps.set(dependencies);
            }
            // Ordered batch slots in this span must be settled; skip the seen_tables shortcut for
            // this span only without wiping seen_tables for all other clean spans.
            let has_ordered = batch.is_some_and(|batch| {
                self.clean_tables
                    .ordered_slots(table, dependencies)
                    .is_some_and(|ordered| !batch.ordered_slots(table.1, ordered).is_empty())
            });
            let seen_key = (Rc::as_ptr(h) as usize, *at, end);
            if !has_ordered && !trace && self.seen_tables.borrow().contains(&seen_key) {
                #[cfg(test)]
                self.seen_table_hits.set(self.seen_table_hits.get() + 1);
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                continue;
            }
            let live = !matches!(h.records.get(), super::list::Records::Released);
            // Write generations of this span, read *before* any record (#536). Off: no HashMap.
            let announce = sites_announce.then(|| {
                (
                    desc_sites::SpanGens::new(h.writes.get(), *at, end, step as u64),
                    self.clean_tables.across_gens(table),
                )
            });
            // Across-submission skip when DESC_SITES=1 and generations still hold
            // (within-submission range marks still go through gaps below for seen_tables).
            // One gaps() here: reuse the probe as the scan gaps when across does not hold.
            let mut gaps = self.clean_tables.gaps(table, dependencies);
            if live && sites_skip && !gaps.is_empty() && self.clean_tables.across_holds(table, dependencies)
            {
                self.clean_tables.recycle(gaps);
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                super::descriptor_trace::clean(h.start, slot, (*at, end));
                continue;
            }
            if !live {
                gaps.clear();
                gaps.push((*at, end));
            }
            // Off: a table not wholly clean is read whole, as before ranges were kept.
            if !self.table_ranges && !gaps.is_empty() {
                gaps.clear();
                gaps.push((*at, end));
            }
            if gaps.is_empty() {
                self.clean_tables.recycle(gaps);
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableClean, 1);
                    frame_time::count(Metric::TableEntriesSkipped, end.saturating_sub(*at) as u64);
                }
                if !trace {
                    self.seen_tables.borrow_mut().insert(seen_key);
                }
                super::descriptor_trace::clean(h.start, slot, (*at, end));
                continue;
            }
            #[cfg(target_os = "macos")]
            if self.trace_mirrors { frame_time::count(Metric::TableScan, 1); }
            let (snapshot, previous) = match announce {
                Some((snapshot, previous)) => (snapshot, previous),
                None => (None, None),
            };
            // `check` (#536): what this scan finds against what the announces
            // would have done with the table.
            if sites_check
                && let (Some(scan), Some(previous)) = (&snapshot, &previous)
            {
                desc_sites::note_announced_chunks(scan.announced_since(previous));
                if previous.current() {
                    desc_sites::note_would_skip();
                }
            }
            let mut complete = true;
            let mut whole_all = true;
            let mut reads_failed = 0;
            let guest_heap = self.guest_heap(h);
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                let scanned: usize = gaps.iter().map(|g| g.1 - g.0).sum();
                frame_time::count(Metric::TableEntriesScanned, scanned as u64);
                frame_time::count(Metric::TableEntriesSkipped, (end - *at - scanned) as u64);
            }
            // Each part of the table not known clean is read on its own.
            for &(gap_at, gap_end) in &gaps {
            let (at, end) = (&gap_at, gap_end);
            // Plain loads where the heap's memory is known readable; otherwise the whole span in
            // one read (a system call each), entry by entry only if part of it cannot be read.
            let loads = self.records_readable(h);
            let whole = loads || {
                span.resize(end.saturating_sub(*at) * step, 0u8);
                #[cfg(target_os = "macos")]
                let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                super::safe_read((h.start + (*at * step) as u64) as *const u8, &mut span)
            };
            #[cfg(target_os = "macos")]
            if loads && self.trace_mirrors { frame_time::count(Metric::RecordLoads, 1); }
            // Hoist inplace OnceLock out of the per-entry loaded path (83k slots/frame).
            let inplace_wanted = super::inplace_entries::wanted();
            let need_tables = h.addresses.borrow().is_some() || h.strides.borrow().is_some();
            // Direct pointer arithmetic when loads && !guest: no scan_record/closure slice bounds.
            let heap_start = h.start;
            let step_u64 = step as u64;
            let record_of = |index: usize| -> ([u8; 12], bool, Option<GuestSlot>) {
                if loads && !guest_heap {
                    let handle = heap_start + index as u64 * step_u64;
                    // SAFETY: `loads` from records_readable over the live heap, index in scanned gap.
                    let record = unsafe { record_loaded_with(handle, inplace_wanted) };
                    (record, true, None)
                } else {
                    self.scan_record(
                        h,
                        index,
                        loads,
                        (whole && !loads).then(|| {
                            let offset = (index - *at) * step;
                            &span[offset..offset + step]
                        }),
                        guest_heap,
                    )
                }
            };
            // One entry that needs it, mirrored: the quick path if it was classified for it.
            // `check` (#536): count before remirror. `run_quick`'s prefix path
            // remirrors without `mirror_entry`, so the note lives here.
            let note_miss = |index: usize| {
                if sites_check
                    && let (Some(scan), Some(previous)) = (&snapshot, &previous)
                    && !scan.wrote_entry_since(previous, index, step)
                {
                    desc_sites::note_changed_without_announce_at(
                        (index * step) as u64,
                        step,
                    );
                }
            };
            let mut mirror_entry = |index: usize, record: [u8; 12], read: bool, kind: Quick, res_gen: u64| {
                let handle = h.start + (index * step) as u64;
                // Asked before the mirror below replaces the stamp or the pending attempt.
                if trace {
                    causes.add(self.remirror_cause(h, index, read.then_some(record), pool_gen, res_gen));
                    if past_from.is_some_and(|from| index >= from)
                        && let Some(past) = past.as_mut()
                    {
                        past.push(index);
                    }
                }
                if !read {
                    // Keep the host entry; unread diagnostics only (do not null/remirror).
                    if trace {
                        causes.put_off += 1;
                        super::descriptor_trace::attempted_unread(
                            &h.unread,
                            index,
                            Self::trace_reference(h, index),
                        );
                    }
                    return;
                }
                if silent_on {
                    super::silent::used("table-view", program, slot as u32);
                }
                // Capture title words before remirror/publish so =check compares the carried entry.
                let check_slot = inplace_checking.then(|| {
                    if loads {
                        // SAFETY: table span is records_readable.
                        unsafe { super::inplace_entries::load_slot(handle) }
                    } else if whole && step >= super::inplace_entries::SLOT {
                        let mut slot = [0u8; super::inplace_entries::SLOT];
                        slot.copy_from_slice(&span[(index - *at) * step..][..super::inplace_entries::SLOT]);
                        slot
                    } else {
                        super::inplace_entries::read_slot(handle)
                    }
                });
                if inplace_on {
                    let slot = check_slot.clone().unwrap_or_else(|| {
                        if loads {
                            // SAFETY: table span is records_readable.
                            unsafe { super::inplace_entries::load_slot(handle) }
                        } else if whole && step >= super::inplace_entries::SLOT {
                            let mut slot = [0u8; super::inplace_entries::SLOT];
                            slot.copy_from_slice(&span[(index - *at) * step..][..super::inplace_entries::SLOT]);
                            slot
                        } else {
                            super::inplace_entries::read_slot(handle)
                        }
                    });
                    if self.apply_inplace_slot(h, index, &slot, pool_gen, res_gen).is_some() {
                        if trace { causes.made += 1; }
                        return;
                    }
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
                    self.mirror_record_typed(h, index, record, pool_gen, res_gen, promote_typed)
                } else {
                    self.mirror(handle)
                };
                match result {
                    Ok(true) => {
                        if trace { causes.made += 1; }
                    }
                    Ok(false) => {
                        if trace { causes.put_off += 1; }
                        h.pending_mirror
                            .borrow_mut()
                            .insert(index, (record, pool_gen, res_gen));
                    }
                    Err(e) => {
                        if trace { causes.failed += 1; }
                        complete = false;
                        tracing::debug!(error = %e, handle = format!("{handle:#x}"), "a table entry was not mirrored at submission");
                        // The entry keeps its old view for this submission (`BAREMETAL_TRACE_SILENT`).
                        if silent_on {
                            super::silent::note("table-view", program, slot as u32, handle, "entry");
                        }
                    }
                }
                if let Some(ref slot) = check_slot {
                    self.inplace_check_slot(h, index, slot);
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
                let classified = self.resources_epoch.get();
                let mode = self.quick_run.mode(trace, silent_on);
                views.clear();
                let saved = (mode != mirror_cache::PrepMode::Off && need_tables).then_some(&mut views);
                if let Some(batch) = batch
                    && let Some(ordered) = self.clean_tables.ordered_slots(table, dependencies)
                {
                    let indices = batch.ordered_slots(table.1, ordered);
                    let lo = indices.partition_point(|&i| i < *at);
                    let hi = indices.partition_point(|&i| i < end);
                    if loads && guest_heap && !inplace_wanted {
                        self.classify_changes_guest_loaded(
                            h,
                            remirror_pool::Span::Slice(&indices[lo..hi]),
                            dependencies,
                            &mut quick,
                            saved,
                            need_tables,
                            heap_start,
                            step_u64,
                        );
                    } else if loads && !guest_heap {
                        self.classify_changes_loaded(
                            h,
                            remirror_pool::Span::Slice(&indices[lo..hi]),
                            dependencies,
                            &mut quick,
                            saved,
                            need_tables,
                            heap_start,
                            step_u64,
                            inplace_wanted,
                        );
                    } else {
                        self.classify_changes(
                            h,
                            indices[lo..hi].iter().copied(),
                            dependencies,
                            &mut quick,
                            saved,
                            need_tables,
                            record_of,
                        );
                    }
                } else if loads && guest_heap && !inplace_wanted {
                    self.classify_changes_guest_loaded(
                        h,
                        remirror_pool::Span::Range(*at..end),
                        dependencies,
                        &mut quick,
                        saved,
                        need_tables,
                        heap_start,
                        step_u64,
                    );
                } else if loads && !guest_heap {
                    self.classify_changes_loaded(
                        h,
                        remirror_pool::Span::Range(*at..end),
                        dependencies,
                        &mut quick,
                        saved,
                        need_tables,
                        heap_start,
                        step_u64,
                        inplace_wanted,
                    );
                } else {
                    self.classify_changes(
                        h,
                        *at..end,
                        dependencies,
                        &mut quick,
                        saved,
                        need_tables,
                        record_of,
                    );
                }
                exact_from = if quick.is_empty() {
                    end
                } else {
                    for &(index, _, _) in &quick {
                        note_miss(index);
                    }
                    // Stage-2: queue GPU translate for CBV/null/foreign before CPU remirror writes.
                    let gpu_handled = self.gpu_desc_stage_on(h, &quick);
                    let exact = self.run_quick(h, &quick, &views, (pool_gen, classified), mode, promote_typed, gpu_handled, |(index, record, kind)| {
                        if gpu_handled && gpu_desc_translate::is_gpu_candidate(record, &kind) {
                            // Ordered fallthrough (cold last_pool): stamp only; GPU owns IR words.
                            let _ = self.mirror_quick_skip(
                                h, index, record, kind, pool_gen, classified, true,
                            );
                        } else {
                            mirror_entry(index, record, true, kind, classified);
                        }
                    }).unwrap_or(end);
                    self.gpu_desc_verify_after(h, &quick);
                    exact
                };
                checked += (exact_from - *at) as u64;
                self.quick.replace(quick);
            }
            // Hoist mirrored/pending across the fallback span; re-borrow after mirror_entry.
            if guest_heap {
                for index in exact_from..end {
                    let (record, read, guest) = record_of(index);
                    checked += 1;
                    reads_failed += u64::from(!read);
                    if self.guest_claim_or_clear(h, index, record, guest) {
                        self.forget_guest_stamp(h, index);
                        continue;
                    }
                    let res_gen = self.resources_epoch.get();
                    let mirrored = h.mirrored.borrow();
                    let pending = h.pending_mirror.borrow();
                    let skip = (is_zero_record(&record) && !mirrored.contains_fast(index))
                        || mirrored.get(&index).is_some_and(|stamp| {
                            same_record(&stamp.record, &record)
                                && self.stamp_current(stamp, pool_gen, res_gen)
                        })
                        || (!pending.is_empty()
                            && pending.get(&index).is_some_and(|&(rec, mem, res)| {
                                (!crate::descriptor::is_view_record(rec)
                                    && !crate::descriptor::is_view_record(record))
                                    || (same_record(&rec, &record)
                                        && mem == pool_gen
                                        && res == res_gen)
                            }));
                    drop((mirrored, pending));
                    if skip {
                        continue;
                    }
                    note_miss(index);
                    mirror_entry(index, record, read, Quick::General, res_gen);
                }
            } else {
                let mut mirrored = h.mirrored.borrow();
                let mut pending = h.pending_mirror.borrow();
                let mut index = exact_from;
                while index < end {
                    let res_gen = self.resources_epoch.get();
                    let (record, read) = if loads {
                        let handle = heap_start + index as u64 * step_u64;
                        // Stamp / empty hit via in-place compare before materializing a local record.
                        let current = match mirrored.get(&index) {
                            Some(stamp) => {
                                // SAFETY: loads from records_readable over the scanned gap.
                                let same = unsafe { record_eq(handle as *const u8, &stamp.record) };
                                same && self.stamp_current(stamp, pool_gen, res_gen)
                            }
                            // SAFETY: as above.
                            None => unsafe { record_eq(handle as *const u8, &ZERO_RECORD) },
                        };
                        if current {
                            checked += 1;
                            index += 1;
                            continue;
                        }
                        // SAFETY: as above.
                        (unsafe { record_loaded_with(handle, inplace_wanted) }, true)
                    } else {
                        let (record, read, _) = record_of(index);
                        let current = match mirrored.get(&index) {
                            Some(stamp) => {
                                same_record(&stamp.record, &record)
                                    && self.stamp_current(stamp, pool_gen, res_gen)
                            }
                            None => is_zero_record(&record),
                        };
                        if current {
                            checked += 1;
                            reads_failed += u64::from(!read);
                            index += 1;
                            continue;
                        }
                        (record, read)
                    };
                    checked += 1;
                    reads_failed += u64::from(!read);
                    let pending_ok = read
                        && !pending.is_empty()
                        && pending.get(&index).is_some_and(|&(rec, mem, res)| {
                            (!crate::descriptor::is_view_record(rec)
                                && !crate::descriptor::is_view_record(record))
                                || (same_record(&rec, &record) && mem == pool_gen && res == res_gen)
                        });
                    if pending_ok {
                        index += 1;
                        continue;
                    }
                    drop((mirrored, pending));
                    if read {
                        note_miss(index);
                    }
                    mirror_entry(index, record, read, Quick::General, res_gen);
                    mirrored = h.mirrored.borrow();
                    pending = h.pending_mirror.borrow();
                    index += 1;
                }
            }
            whole_all &= whole;
            }
            self.clean_tables.recycle(gaps);
            // A UAV can create a twin during this scan; never certify earlier entries against
            // an epoch they were not checked against. Mapping changes likewise force a retry.
            let deps_now = table_clean::Dependencies {
                memory: self.memory.generation(), resources: self.resources_epoch.get(), spans: self.spans_made.get(),
            };
            if deps_now != dependencies {
                self.bust_seen_tables();
                self.seen_deps.set(deps_now);
            } else if live && complete && whole_all {
                self.clean_tables.mark(table, dependencies, snapshot);
                if !trace && reads_failed == 0 {
                    let pending = h.typed_pending.borrow();
                    if !pending.has_any_in(*at..end) {
                        self.seen_tables.borrow_mut().insert(seen_key);
                    }
                }
            }
            causes.reads_failed = reads_failed;
            super::descriptor_trace::record(h.start, slot, (*at, end), checked, &causes);
            if let (Some(from), Some(past)) = (past_from, past.as_ref()) {
                super::descriptor_trace::past_bound(h.start, (end - from) as u64, past);
            }
        }
        self.quick_views.replace(views);
        self.remirror_span.replace(span);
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
            memory_moved: !s.fixed_null() && !s.memory_free() && s.memory.get() != memory,
            resource_moved: s.resources().map(|(key, version)| self.resource_version(key) != version),
            epoch_moved: s.epoch.get() != epoch,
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
        #[cfg(target_os = "macos")]
        let _pool = baremetal_metal::metal::AutoreleaseGuard::push();
        let any_typed = binding
            .is_none_or(|b| b.typed_buffers || b.ps.as_ref().is_some_and(|p| p.typed_buffers));
        if !any_typed {
            return;
        }
        let memory = self.memory.generation();
        let resources_epoch = self.resources_epoch.get();
        // Hoist OnceLock switches once per command (not per table / miss).
        let publish = super::inplace_entries::wanted();
        let tracing_formats = super::descriptors::tracing_formats();
        type TypedSpec = (u64, u32, Format, bool);
        type PendingTyped = (usize, [u8; 12], Option<TypedSpec>);
        let mut indices = std::mem::take(&mut *self.typed_indices_scratch.borrow_mut());
        let mut decoded = std::mem::take(&mut *self.typed_decoded_scratch.borrow_mut());
        let mut hits = std::mem::take(&mut *self.typed_hits_scratch.borrow_mut());
        let mut unread = std::mem::take(&mut *self.typed_unread_scratch.borrow_mut());
        indices.clear();
        decoded.clear();
        hits.clear();
        unread.clear();
        // A batch's cache misses, decoded under one lock of the view table (#13), not one lock
        // and copy of the view per entry. Cache hits come first and need no view, as before:
        // most entries hit, so decoding them all cost more than the locks it saved.
        let decode_typed = |h: &NativeHeap<B>,
                            indices: &[usize],
                            explicit: bool,
                            out: &mut Vec<PendingTyped>,
                            hits: &mut Vec<(usize, [u8; 12])>,
                            unread: &mut Vec<usize>| {
            out.clear();
            hits.clear();
            unread.clear();
            if indices.is_empty() {
                return;
            }
            let loads = self.records_readable(h);
            let step = Self::step(h.kind);
            let inplace_wanted = publish;
            let read_record = |index: usize| -> Option<[u8; 12]> {
                if index >= h.count {
                    return Some(ZERO_RECORD);
                }
                let handle = h.start + index as u64 * step;
                if loads {
                    // SAFETY: `loads` came from `records_readable` over the whole heap.
                    Some(unsafe { record_loaded_with(handle, inplace_wanted) })
                } else {
                    let (record, read) = record_read(handle);
                    read.then_some(record)
                }
            };
            if self.cache_mirrors {
                let cache = self.mirror_cache.borrow();
                for &index in indices {
                    let Some(record) = read_record(index) else {
                        unread.push(index);
                        continue;
                    };
                    if self.cached_typed_with(
                        &cache,
                        h,
                        index,
                        record,
                        memory,
                        resources_epoch,
                    ) {
                        if publish {
                            hits.push((index, record));
                        }
                    } else {
                        out.push((index, record, None));
                    }
                }
            } else {
                for &index in indices {
                    let Some(record) = read_record(index) else {
                        unread.push(index);
                        continue;
                    };
                    out.push((index, record, None));
                }
            }
            if !unread.is_empty() {
                let mut pending = h.typed_pending.borrow_mut();
                for &index in unread.iter() {
                    pending.set(index, true, explicit);
                }
            }
            for &(index, record) in hits.iter() {
                self.publish_inplace(
                    h,
                    index,
                    record,
                    Some(super::inplace_entries::Published::Typed),
                );
            }
            if out.is_empty() {
                return;
            }
            let views = crate::descriptor::view_records();
            let resources = self.resources.borrow();
            for (_, record, typed) in out.iter_mut() {
                *typed = views.get(*record).ok().and_then(|view| {
                    match (decode(&view, &resources), typed_buffer(&view, &resources)) {
                        (Some(Decoded::Buffer { addr, size }), Some((format, writable, _))) => {
                            Some((addr, size, format, writable))
                        }
                        _ => None,
                    }
                });
            }
        };
        let promote = |h: &NativeHeap<B>, (index, record, typed): PendingTyped| {
            let Some((addr, size, format, writable)) = typed else { return };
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
                h.note_non_null_written(index);
                h.shows_own(index, own_key);
                self.typed_views.set(self.typed_views.get() + u64::from(typed));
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
                } else if publish {
                    super::inplace_entries::note_fallback(
                        super::inplace_entries::Fallback::TypedFailed,
                    );
                }
            }
        };
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let check = table_check_count(slot, binding, Self::TABLE_CHECK);
            let end = (*at + check).min(h.count);
            if tracing_formats {
                super::descriptors::note_typed_use(h.start, *at, end, binding.map_or("?", |b| &b.name));
            }
            // Steady-state: no pending typed bits — skip mut borrow + empty drain (~8800 cmds/f).
            if !h.typed_pending.borrow().has_any_in(*at..end) {
                continue;
            }
            indices.clear();
            h.typed_pending.borrow_mut().drain_range(*at, end, &mut indices);
            decode_typed(h, &indices, false, &mut decoded, &mut hits, &mut unread);
            for entry in decoded.drain(..) {
                promote(h, entry);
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
            decode_typed(h, &indices, true, &mut decoded, &mut hits, &mut unread);
            for entry in decoded.drain(..) {
                promote(h, entry);
            }
        }
        *self.typed_indices_scratch.borrow_mut() = indices;
        *self.typed_decoded_scratch.borrow_mut() = decoded;
        *self.typed_hits_scratch.borrow_mut() = hits;
        *self.typed_unread_scratch.borrow_mut() = unread;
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
        replay: super::recorded_root::Replay<'_>,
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
        let _ = args.take_tables();
        // Every draw and dispatch comes here (a draw twice, with its pixel stage): the user data is
        // written in place in one reservation, with no scratch vector, second copy or regrowth
        // for the view addresses after it (about 6.5 ms a world frame went to this loop, #23).
        args.0.reserve(b.dwords * 4 + b.views.len() * 8 + 8);
        // Hoist pool/pair epochs once; one args_memo borrow covers the whole command.
        let (memo_gen, memo_epoch) = if self.args_memo_on {
            let generation = self.memory.generation();
            let epoch = self.contract.borrow().pairs.epoch;
            (generation, epoch)
        } else {
            (0, 0)
        };
        let mut memo = self.args_memo_on.then(|| self.args_memo.borrow_mut());
        if let Some(memo) = memo.as_mut() {
            memo.revalidate(memo_gen, memo_epoch);
        }
        // Hoist silent OnceLock out of the per-dword loop (#97a851474 pattern).
        let silent_on = super::silent::on();
        if b.dwords > 0 {
            let block = args.0.len();
            let words = replay.start(&mut args, b.dwords, &b.user_data);
            let put = |buf: &mut [u8], index: usize, value: u32| {
                let from = index * 4;
                buf[from..from + 4].copy_from_slice(&value.to_le_bytes());
            };
            // A root view's SRV, UAV and offset dwords name one address: one pair lookup for them.
            // Keyed on the heap too, since the pair index depends on it (`heap.count`).
            let mut last_view: Option<(*const NativeHeap<B>, u64, (u32, u32))> = None;
            for u in words {
                if u.slot == DISPATCH_THREADS {
                    put(&mut args.0[block..], u.index as usize, threads.get(u.dword as usize).copied().unwrap_or(u32::MAX));
                    continue;
                }
                if u.slot == baremetal_shader::emit::FRAME_SECONDS {
                    put(&mut args.0[block..], u.index as usize, super::exposure::step_bits());
                    continue;
                }
                if u.slot == QUAD_SAMPLE_MASK {
                    put(&mut args.0[block..], u.index as usize, u32::from(quad_sample_mask.unwrap_or(0xf)));
                    continue;
                }
                // Metal patches the TLAS `gpuResourceID` into this dword at encode time.
                if u.slot == HW_RT_TLAS {
                    put(&mut args.0[block..], u.index as usize, 0);
                    continue;
                }
                let value = match (u.root, set(u.slot)?) {
                    (RootType::Constants, Root::Constants(c)) => {
                        c.get(u.dword as usize).copied().unwrap_or(0)
                    }
                    // The byte offset of the table's first entry in its heap.
                    (RootType::Table, Root::Table(h, at)) => (*at as u64 * Self::step(h.kind)) as u32,
                    (RootType::Descriptor, Root::View(a)) if u.dword < 2 => {
                        // The shader computes addresses from these dwords through the page table:
                        // outside every pool they read zeros (`BAREMETAL_TRACE_SILENT`).
                        if u.dword == 0 && silent_on {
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
                        // Resolve the host heap once per Prep; avoid double-cloning Rc every dword.
                        let heap_ptr = match p.heap.as_ref() {
                            Some(h) => Rc::as_ptr(h),
                            None => {
                                let h = match heap {
                                    Some(h) => h.clone(),
                                    None => self.host_heap()?,
                                };
                                let ptr = Rc::as_ptr(&h);
                                p.heap = Some(h);
                                ptr
                            }
                        };
                        let heap = p.heap.as_ref().expect("set above");
                        let (view, offset) = match last_view {
                            Some((h, at, found)) if std::ptr::eq(h, heap_ptr) && at == *a => found,
                            _ => {
                                let found = self.root_view_memo_with(
                                    heap,
                                    *a,
                                    memo.as_deref_mut(),
                                );
                                last_view = Some((heap_ptr, *a, found));
                                found
                            }
                        };
                        // The null view pair: the shader reads zeros there (`BAREMETAL_TRACE_SILENT`).
                        if u.dword != ROOT_VIEW_OFFSET && silent_on {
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
                put(&mut args.0[block..], u.index as usize, value);
            }
            replay.compare(&b.user_data, &args.0[block..]);
        }
        // Resolve the host heap once for view args; avoid per-view RefCell/Rc churn.
        if p.heap.is_none() {
            if let Some(h) = heap {
                p.heap = Some(h.clone());
            }
        }
        for &(slot, _) in &b.views {
            // The translator's own table, not a title root parameter: the strides of the views
            // in the heap the shader indexes.
            if slot == baremetal_shader::emit::VIEW_STRIDES {
                if p.heap.is_none() {
                    p.heap = Some(self.host_heap()?);
                }
                let pages = self.view_strides(p.heap.as_ref().expect("set above"))?;
                let gpu = pages.gpu_address(&self.backend);
                // Read-only host metadata: residency only, not a title root buffer hazard.
                p.bufs.push(pages.buf.clone());
                args = args.address(gpu);
                continue;
            }
            let Root::View(a) = set(slot)? else {
                return Err(format!("root parameter {slot} is not a root view").into());
            };
            let (buf, gpu) = self.root_buffer_memo_with(*a, memo.as_deref_mut())?;
            p.bufs.push(buf);
            p.has_root_buffers = true;
            args = args.address(gpu);
        }
        p.root = args;
        Ok(())
    }

    /// Shared null/dummy root CBV: a real Metal buffer of zeros. Never GPU address 0 (#1011 / BIF0).
    fn root_null_buffer(&self) -> Result<(Rc<B::Buffer>, u64), PrepError> {
        let null = self.null_view().map_err(PrepError::from)?;
        let gpu = null.gpu_address(&self.backend);
        // A zero GPU address still faults Metal (BIF0 284); refuse it even from a backend quirk.
        if gpu == 0 {
            return Err("null root CBV resolved to GPU address 0".to_owned().into());
        }
        Ok((null.buf.clone(), gpu))
    }

    /// Pool buffer + GPU address of root view `a`, using a caller-held memo borrow (one RefCell/command).
    /// `0x0` root CBVs (and any wrap that reports GPU address 0) bind the host null buffer so Metal
    /// never sees a null GPU address (BIF0 fault 284 / silent queue restart; #1011). Non-zero
    /// unmapped addresses still return `Cause::NotMapped` so stale/released commands drop cleanly.
    fn root_buffer_memo_with(
        &self,
        a: u64,
        memo: Option<&mut ArgsMemo<B>>,
    ) -> Result<(Rc<B::Buffer>, u64), PrepError> {
        if a == 0 {
            return self.root_null_buffer();
        }
        let gpu = |buf: &Rc<B::Buffer>, ptr| self.backend.gpu_address(buf, ptr);
        let resolve_non_zero = |this: &Self| -> Result<(Rc<B::Buffer>, u64), PrepError> {
            let (buf, ptr) = this.resolve(a, 1)?;
            let at = gpu(&buf, ptr);
            // Unreadable / released wraps can still report GPU address 0.
            if at == 0 {
                this.root_null_buffer()
            } else {
                Ok((buf.clone(), at))
            }
        };
        let Some(memo) = memo else {
            return resolve_non_zero(self);
        };
        self.forget_released();
        if let Some(hit) = memo.bufs.get(&a) {
            return Ok(hit.clone());
        }
        crate::native::freed::check(a, 1, "resolve");
        // Only a pool mapping is kept: a host-memory buffer or a span can change without the pool table.
        let Some((pool, ptr)) = self.memory.resolve(a, 1) else {
            return resolve_non_zero(self);
        };
        let buf = self.pool_buffer(pool.id, pool.base, pool.len)?;
        let at = gpu(&buf, ptr);
        if at == 0 {
            return self.root_null_buffer();
        }
        let made = (buf.clone(), at);
        memo.bufs.insert(a, made.clone());
        Ok(made)
    }

    /// [`Self::root_view`] with a caller-held args memo (pair stable until slot release/reuse).
    fn root_view_memo_with(
        &self,
        heap: &NativeHeap<B>,
        a: u64,
        memo: Option<&mut ArgsMemo<B>>,
    ) -> (u32, u32) {
        let Some(memo) = memo else {
            return self.root_view(heap, a);
        };
        let key = (a, heap.count);
        if let Some(&hit) = memo.views.get(&key) {
            return hit;
        }
        let found = self.root_view(heap, a);
        // A new pair slot is taken without an epoch change, so the epoch it is kept under is read after.
        let generation = self.memory.generation();
        let epoch = self.contract.borrow().pairs.epoch;
        memo.revalidate(generation, epoch);
        memo.views.insert(key, found);
        found
    }

    /// A heap entry's dword of the view-stride table ([`super::descriptors::stride_word`]).
    fn stride_word(&self, view: Option<&crate::descriptor::View>) -> u32 {
        view.map_or(0, |v| super::descriptors::stride_word(v, &self.resources.borrow()))
    }

    /// Writes entry `index`'s dwords of the view-stride table: its stride, and past the first
    /// `HEAP_VIEWS` its image metadata ([`super::descriptors::image_word`]).
    fn write_strides(&self, pages: &Pages<B>, index: usize, view: Option<&crate::descriptor::View>) {
        let image = view.map_or(0, |v| self.image_word(v));
        Self::write_stride_words(pages, index, self.stride_word(view), image);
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
        self.each_view(heap, |index, view| self.write_strides(&pages, index, Some(view)));
        *heap.strides.borrow_mut() = Some(pages.clone());
        Ok(pages)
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
    fn lock_word_args(&self, p: &mut Prep<B>) -> Result<(), String> {
        let locks = self.lock_words()?;
        let gpu = locks.gpu_address(&self.backend);
        p.bufs.push(locks.buf.clone());
        // Shared atomic lock words: concurrent waves can race on the same words.
        p.has_root_buffers = true;
        p.root = std::mem::take(&mut p.root).address(gpu);
        Ok(())
    }

    /// Writes the view pairs the table names into `heap`'s reserved entries (those it lacks).
    pub(super) fn write_pairs(&self, heap: &NativeHeap<B>) -> Result<(), String> {
        {
            let c = self.contract.borrow();
            let (epoch, have) = heap.pairs.get();
            if epoch == c.pairs.epoch && have >= c.pairs.keys.len() + 1 {
                return Ok(());
            }
        }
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
        #[cfg(test)]
        ROOT_VIEWS.with(|n| n.set(n.get() + 1));
        let mapping = self.memory.mapping_at(a);
        addr::mapped_root_view(mapping.as_ref(), &mut self.contract.borrow_mut().pairs, heap.count as u32, a)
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
    ) -> Result<(), String> {
        let heap = match heap {
            Some(h) => h.clone(),
            None => self.host_heap()?,
        };
        let (table, gpu) = self.memory_table_with_gpu(&heap)?;
        self.write_pairs(&heap)?;
        p.bufs.push(table.buf.clone());
        // Flat loads/stores through the page table are not classified by StageHeapAccess ranges
        // (`unbounded` only covers ResourceDescriptorHeap indexing), so keep elision fail-closed.
        p.has_root_buffers = true;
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
        let gpu = table.gpu_address(&self.backend);
        // Read-only host metadata: residency only, not a title root buffer hazard.
        p.bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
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
        self.each_view(heap, |index, view| pages.write_at(8 * index, &self.address_words(Some(view))));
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
            writes: Default::default(),
            pairs: Default::default(),
            guest: Default::default(),
            table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            mirrored: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            pending_mirror: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            null_slots: RefCell::new(super::list::NullSlots::new(0)),
            title_views: RefCell::new(super::list::TitleViews::new(0, self.dense_entries)),
            images: RefCell::new(super::list::Shown::new(0, self.dense_entries)),
            own_buffers: RefCell::new(super::list::OwnShown::new(0, self.dense_entries)),
            spanned: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            unmapped: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            twin_uavs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            twin_srvs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            depth_srvs: RefCell::new(super::entries::Entries::new(0, self.dense_entries)),
            used: Default::default(),
            typed_pending: Default::default(),
            records: Cell::new(super::list::Records::Title(None)),
            unread: Default::default(),
        });
        self.contract.borrow_mut().heap = Some(heap.clone());
        Ok(heap)
    }

    fn root_args(&self, root: &[Option<Root<B>>], p: &mut Prep<B>) -> Result<(), PrepError> {
        for (i, r) in root.iter().enumerate() {
            let args = std::mem::take(&mut p.root);
            p.root = match r
                .as_ref()
                .ok_or_else(|| PrepError::never_set(i))?
            {
                Root::Constants(w) => args.constants(w),
                Root::View(a) => {
                    // Same null-CBV guard as translated root views (#1011).
                    let (buf, gpu) = self.root_buffer_memo_with(*a, None)?;
                    p.bufs.push(buf);
                    p.has_root_buffers = true;
                    args.address(gpu)
                }
                Root::Table(h, at) => args.address(self.backend.heap_address(&h.heap, *at)),
            };
        }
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
            same += (a + 1..b)
                .filter(|&k| targets(cmds[k]).zip(targets(cmds[k - 1])).is_some_and(|(x, y)| !x.same(y)))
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
        #[cfg(target_os = "macos")]
        let _twin = Timer::new(Metric::Twin);
        match self.twin_fast {
            super::command_verify::PrepMode::Off => self.twin_copies_before_legacy(cmds, cut, true),
            super::command_verify::PrepMode::On => self.twin_copies_before_fast(cmds, cut, true),
            super::command_verify::PrepMode::Verify => {
                if self.twins.borrow().values().all(Option::is_none) {
                    return Vec::new();
                }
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
                let same_pre = pre_legacy.len() == pre_fast.len()
                    && pre_legacy.iter().zip(&pre_fast).all(|(a, b)| {
                        a.len() == b.len()
                            && a.iter()
                                .zip(b)
                                .all(|((ta, da, wa), (tb, db, wb))| Rc::ptr_eq(ta, tb) && da == db && wa == wb)
                    });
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
        // Cache texture→twin lookups: the uncached walk was O(twins) per depth/copy use.
        let mut tex_cache: CacheMap<usize, Option<Rc<Twin<B>>>> = CacheMap::default();
        let mut plane_cache: CacheMap<usize, Option<Rc<Twin<B>>>> = CacheMap::default();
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
            let mut of_texture = |t: &Rc<B::Texture>| -> Option<Rc<Twin<B>>> {
                tex_cache
                    .entry(Rc::as_ptr(t) as usize)
                    .or_insert_with(|| {
                        twins
                            .values()
                            .flatten()
                            .find(|w| Rc::ptr_eq(&w.depth, t) || self.backend.is_texture_view_of(t, &w.depth))
                            .cloned()
                    })
                    .clone()
            };
            let (root, binding, target) = match c {
                Cmd::Dispatch { root, pso, .. } => (Some(root), pso.binding.as_ref(), None),
                Cmd::Draw { root, binding, targets, .. } => (Some(root), binding.as_deref(), targets.depth.as_ref()),
                Cmd::Clear { color, depth, .. } => {
                    // An unordered access clear of a depth texture clears a plane of its twin.
                    if let Some((plane, _)) = color
                        && let Some(t) = plane_cache
                            .entry(Rc::as_ptr(plane) as usize)
                            .or_insert_with(|| {
                                twins
                                    .values()
                                    .flatten()
                                    .find(|w| w.planes.iter().any(|p| Rc::ptr_eq(&p.texture, plane)))
                                    .cloned()
                            })
                            .as_ref()
                    {
                        need(t, twin::TWIN, true);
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
                Cmd::Copy { .. } | Cmd::Fill { .. } | Cmd::Barrier => (None, None, None),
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
                if trace {
                    self.trace_twin_copies(k, c, &out);
                }
                self.twin_copies.set(self.twin_copies.get() + out.len() as u64);
                cut[k] = true;
                pre[k] = out;
            }
        }
        pre
    }

    fn twin_copies_before_fast(&self, cmds: &[&Cmd<B>], cut: &mut [bool], trace: bool) -> Vec<Vec<TwinCopy<B>>> {
        struct HeapTwinIndex<B: GraphicsBackend> {
            depth_srvs: Vec<(usize, Rc<Twin<B>>)>,
            twin_srvs: Vec<(usize, Rc<Twin<B>>)>,
            twin_uavs: Vec<(usize, Rc<Twin<B>>)>,
        }
        let twins = self.twins.borrow();
        if !twins.values().any(Option::is_some) {
            return Vec::new();
        }
        super::fast_trace::twin_fast_pass(cmds.len());
        let mut tex_cache: CacheMap<usize, Option<Rc<Twin<B>>>> = CacheMap::default();
        let mut plane_cache: CacheMap<usize, Option<Rc<Twin<B>>>> = CacheMap::default();
        let mut heap_cache: CacheMap<usize, HeapTwinIndex<B>> = CacheMap::default();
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
            let mut of_tex = |t: &Rc<B::Texture>| -> Option<Rc<Twin<B>>> {
                tex_cache
                    .entry(Rc::as_ptr(t) as usize)
                    .or_insert_with(|| {
                        twins
                            .values()
                            .flatten()
                            .find(|w| Rc::ptr_eq(&w.depth, t) || self.backend.is_texture_view_of(t, &w.depth))
                            .cloned()
                    })
                    .clone()
            };
            let (root, binding, target) = match c {
                Cmd::Dispatch { root, pso, .. } => (Some(root), pso.binding.as_ref(), None),
                Cmd::Draw { root, binding, targets, .. } => (Some(root), binding.as_deref(), targets.depth.as_ref()),
                Cmd::Clear { color, depth, .. } => {
                    if let Some((plane, _)) = color
                        && let Some(t) = plane_cache
                            .entry(Rc::as_ptr(plane) as usize)
                            .or_insert_with(|| {
                                twins
                                    .values()
                                    .flatten()
                                    .find(|w| w.planes.iter().any(|p| Rc::ptr_eq(&p.texture, plane)))
                                    .cloned()
                            })
                            .as_ref()
                    {
                        need(t, twin::TWIN, true);
                    }
                    (None, None, depth.as_ref().map(|d| &d.0))
                }
                Cmd::CopyTexture { src, dst, .. } => {
                    if let Some(t) = of_tex(src) {
                        need(&t, twin::DEPTH, false);
                    }
                    (None, None, Some(dst))
                }
                Cmd::CopyTextureToBuffer { src, .. } => {
                    if let Some(t) = of_tex(src) {
                        need(&t, twin::DEPTH, false);
                    }
                    (None, None, None)
                }
                Cmd::CopyBufferToTexture { dst, .. } => (None, None, Some(dst)),
                #[cfg(target_os = "macos")]
                Cmd::Ambient { .. } | Cmd::Upscale { .. } => (None, None, None),
                Cmd::Copy { .. } | Cmd::Fill { .. } | Cmd::Barrier => (None, None, None),
            };
            let target = target.and_then(of_tex);
            if let Some(t) = &target {
                need(t, twin::DEPTH, true);
            }
            for (slot, r) in root.into_iter().flatten().enumerate() {
                let Some(Root::Table(h, at)) = r else { continue };
                if h.kind != HeapKind::Resource {
                    continue;
                }
                let end = (*at + table_check_count(slot, binding, Self::TABLE_CHECK)).min(h.count);
                if end <= *at {
                    continue;
                }
                let idx = heap_cache.entry(Rc::as_ptr(h) as usize).or_insert_with(|| {
                    let collect = |entries: &super::entries::Entries<usize>| -> Vec<(usize, Rc<Twin<B>>)> {
                        if entries.is_empty() {
                            return Vec::new();
                        }
                        entries
                            .iter()
                            .filter_map(|(i, key)| twins.get(key).and_then(Option::as_ref).map(|t| (i, t.clone())))
                            .collect()
                    };
                    HeapTwinIndex {
                        depth_srvs: collect(&h.depth_srvs.borrow()),
                        twin_srvs: collect(&h.twin_srvs.borrow()),
                        twin_uavs: collect(&h.twin_uavs.borrow()),
                    }
                });
                let scan = |vec: &[(usize, Rc<Twin<B>>)], side: u8, writes: bool, need: &mut dyn FnMut(&Rc<Twin<B>>, u8, bool)| {
                    if vec.is_empty() {
                        return;
                    }
                    let start = vec.partition_point(|&(i, _)| i < *at);
                    for &(i, ref t) in &vec[start..] {
                        if i >= end {
                            break;
                        }
                        if !target.as_ref().is_some_and(|d| Rc::ptr_eq(d, t)) {
                            need(t, side, writes);
                        }
                    }
                };
                scan(&idx.depth_srvs, twin::DEPTH, false, &mut need);
                scan(&idx.twin_srvs, twin::TWIN, false, &mut need);
                scan(&idx.twin_uavs, twin::TWIN, true, &mut need);
            }
            if !out.is_empty() {
                if trace {
                    self.trace_twin_copies(k, c, &out);
                }
                self.twin_copies.set(self.twin_copies.get() + out.len() as u64);
                cut[k] = true;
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

    fn acquire_prep(&self, range_start: usize) -> Prep<B> {
        let mut p = self.prep_pool.borrow_mut().pop().unwrap_or_else(|| Prep {
            root: RootArgs::from_bytes(Vec::with_capacity(256)),
            ps_root: None,
            bufs: Vec::with_capacity(8),
            vertex: Vec::new(),
            index: None,
            blit: Vec::new(),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            has_root_buffers: false,
        });
        p.root.0.clear();
        let _ = p.root.take_tables();
        if let Some(mut ps) = p.ps_root.take() {
            ps.0.clear();
            let _ = ps.take_tables();
            if ps.0.capacity() > 0 {
                self.root_buf_pool.borrow_mut().push(ps.0);
            }
        }
        p.bufs.clear();
        p.vertex.clear();
        p.blit.clear();
        p.index = None;
        p.indirect = None;
        p.count = None;
        p.heap = None;
        p.heap_all_stages = 0;
        p.heap_all_writes = false;
        p.heap_ranges = (range_start, range_start);
        p.heap_ranges_complete = true;
        p.has_root_buffers = false;
        p
    }

    fn recycle_preps(&self, preps: Vec<Prep<B>>) {
        let mut pool = self.prep_pool.borrow_mut();
        let mut roots = self.root_buf_pool.borrow_mut();
        for mut p in preps {
            p.root.0.clear();
            let _ = p.root.take_tables();
            if let Some(mut ps) = p.ps_root.take() {
                ps.0.clear();
                let _ = ps.take_tables();
                if ps.0.capacity() > 0 {
                    roots.push(ps.0);
                }
            }
            p.bufs.clear();
            p.vertex.clear();
            p.blit.clear();
            p.index = None;
            p.indirect = None;
            p.count = None;
            p.heap = None;
            p.heap_all_stages = 0;
            p.heap_all_writes = false;
            p.heap_ranges = (0, 0);
            p.heap_ranges_complete = true;
            p.has_root_buffers = false;
            pool.push(p);
        }
    }

    /// Fills draw-stage root args (vertex then pixel) and writes heap view pairs afterward, even
    /// when the vertex stage needs the page table (`memory`): pixel root-view pairs still land.
    fn bind_draw_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        heap: Option<&Rc<NativeHeap<B>>>,
        quad_sample_mask: Option<u8>,
        p: &mut Prep<B>,
        first: super::recorded_root::Replay<'_>,
        fragment: super::recorded_root::Replay<'_>,
    ) -> Result<(), PrepError> {
        {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepTranslated);
            self.translated_args(root, b, heap, [u32::MAX; 3], None, p, first)?;
        }
        if b.memory {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepMemory);
            self.memory_args(heap, p)?;
        }
        if b.view_addresses {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepViewAddr);
            self.view_address_args(heap, p)?;
        }
        if b.atomic_locks {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepLocks);
            self.lock_word_args(p)?;
        }
        if let Some(ps) = &b.ps {
            let vs_args = std::mem::take(&mut p.root);
            p.root = RootArgs::from_bytes(self.root_buf_pool.borrow_mut().pop().unwrap_or_default());
            {
                #[cfg(target_os = "macos")]
                let _t = Timer::new(Metric::PrepTranslated);
                self.translated_args(root, ps, heap, [u32::MAX; 3], quad_sample_mask, p, fragment)?;
            }
            if ps.memory {
                #[cfg(target_os = "macos")]
                let _t = Timer::new(Metric::PrepMemory);
                self.memory_args(heap, p)?;
            }
            if ps.view_addresses {
                #[cfg(target_os = "macos")]
                let _t = Timer::new(Metric::PrepViewAddr);
                self.view_address_args(heap, p)?;
            }
            if ps.atomic_locks {
                #[cfg(target_os = "macos")]
                let _t = Timer::new(Metric::PrepLocks);
                self.lock_word_args(p)?;
            }
            p.ps_root = Some(std::mem::replace(&mut p.root, vs_args));
        }
        if let Some(h) = p.heap.as_ref() {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepPairs);
            self.write_pairs(h)?;
        }
        Ok(())
    }

    fn prep(&self, cmd: &Cmd<B>, ranges: &mut Vec<HeapRange>, check: &mut descriptor_batch::Check) -> Result<Prep<B>, PrepError> {
        use super::recorded_root::Replay;
        let range_start = ranges.len();
        let mut p = self.acquire_prep(range_start);
        // Generation already matches: skip the timer + call (8500 cmds/frame, usually no release).
        let generation = self.memory.generation();
        if self.release_generation.get() != generation {
            #[cfg(target_os = "macos")]
            let _t = Timer::new(Metric::PrepForget);
            self.forget_released();
        }
        match cmd {
            Cmd::Dispatch {
                root,
                recorded,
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
                if env_set!("BAREMETAL_TRACE_TARGETS") {
                    static G: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if G.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                        tracing::info!(?groups, threads = ?pso.threads, "dispatch");
                    }
                }
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTrace); self.trace_draw(root, pso.binding.as_ref(), true); }
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTrace); self.trace_root_span(root, pso.binding.as_ref(), groups); }
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRemirror); check.sync_tables(self, root, pso.binding.as_ref()); }
                super::descriptor_trace::heap_reads(heaps.0.as_ref().map(|h| h.start), pso.binding.as_ref());
                {
                    #[cfg(target_os = "macos")]
                    let _typed = Timer::new(Metric::Typed);
                    self.materialize_typed_buffers(root, pso.binding.as_ref(), heaps.0.as_ref());
                }
                #[cfg(target_os = "macos")]
                let args_timer = Timer::new(Metric::Args);
                match &pso.binding {
                Some(b) => {
                    {
                        #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTranslated);
                        self.translated_args(
                            root, b, heaps.0.as_ref(), *threads, None, &mut p,
                            Replay::for_stage(recorded.as_deref().and_then(|args| args.first.as_ref())),
                        )?;
                    }
                    if b.memory {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepMemory); self.memory_args(heaps.0.as_ref(), &mut p)?; }
                    } else if let Some(h) = p.heap.as_ref() {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepPairs); self.write_pairs(h)?; }
                    }
                    if b.view_addresses {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepViewAddr); self.view_address_args(heaps.0.as_ref(), &mut p)?; }
                    }
                    if b.atomic_locks {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepLocks); self.lock_word_args(&mut p)?; }
                    }
                    let bh = p.heap.clone().or_else(|| heaps.0.clone());
                    #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRanges);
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
                    { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRootArgs); self.root_args(root, &mut p)?; }
                    p.heap_all_stages = STAGE_FIRST;
                    p.heap_all_writes = true;
                }
            }
                #[cfg(target_os = "macos")]
                drop(args_timer);
            },
            Cmd::Draw {
                root,
                recorded,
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
                if !vertex.is_empty() {
                    { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepTrace); self.trace_draw(root, binding.as_deref(), false); }
                }
                { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRemirror); check.sync_tables(self, root, binding.as_deref()); }
                super::descriptor_trace::heap_reads(heaps.0.as_ref().map(|h| h.start), binding.as_deref());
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
                    Some(b) => self.bind_draw_args(
                        root,
                        b,
                        heaps.0.as_ref(),
                        state.quad_sample_mask,
                        &mut p,
                        Replay::for_stage(recorded.as_deref().and_then(|args| args.first.as_ref())),
                        Replay::for_stage(recorded.as_deref().and_then(|args| args.fragment.as_ref())),
                    )?,
                    None => { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRootArgs); self.root_args(root, &mut p)?; }
                }
                if !matches!(call, DrawCall::Mesh { .. }) {
                    for &(slot, address, size) in vertex {
                        #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepResolve);
                        let (buffer, ptr) = self.resolve_span(address, u64::from(size))?;
                        p.vertex.push((slot, buffer, ptr));
                    }
                    if matches!(call, DrawCall::Indexed { .. })
                        && let Some((a, size, _)) = index
                    {
                        { #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepResolve); p.index = Some(self.resolve_span(*a, u64::from(*size))?); }
                    }
                }
                match binding {
                    Some(b) => {
                        let bh = p.heap.clone().or_else(|| heaps.0.clone());
                        #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRanges);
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
                            #[cfg(target_os = "macos")] let _t = Timer::new(Metric::PrepRanges);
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
            #[cfg(target_os = "macos")]
            Cmd::Ambient { .. } | Cmd::Upscale { .. } => {}
            Cmd::CopyTexture { .. } | Cmd::Clear { .. } | Cmd::Barrier => {}
        }
        Ok(p)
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
        #[cfg(target_os = "macos")]
        let follow = Timer::new(Metric::Follow);
        self.follow_title_pages();
        #[cfg(target_os = "macos")]
        drop(follow);
        #[cfg(target_os = "macos")]
        let released = Timer::new(Metric::Released);
        self.let_go_of_pools();
        #[cfg(target_os = "macos")]
        drop(released);
        let _tables = self.clean_tables.begin(self.table_clean, self.desc_sites.skip_scans());
        self.bust_seen_tables();
        self.seen_deps.set(table_clean::Dependencies {
            memory: u64::MAX,
            resources: u64::MAX,
            spans: u64::MAX,
        });
        desc_sites::report(self.submissions.get());
        self.prep_scope.set(self.prep_scope.get() + 1);
        // A draw or dispatch that reads a root parameter the title never set is dropped by itself:
        // refusing the whole piece for it also dropped the piece's value writes, and a queue that
        // waits for one of those then holds everything behind it for good. (What the console
        // gives a shader in a root slot the title set nothing in is not known. Slot 255 is not
        // one: it is the translator's view-stride table, which `translated_args` binds.) Any
        // other error drops its command alone too.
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
            (Cmd::Draw { targets: x, .. }, Cmd::Draw { targets: y, .. }) => x.same(y) || (merge_views && same_texels(x, y)),
            _ => false,
        };
        let trace = env_set!("BAREMETAL_TRACE_TARGETS");
        let mut cmds: Vec<&Cmd<B>> = Vec::new();
        let mut preps = Vec::new();
        let mut slots: Vec<PrepSlot<B>> = Vec::new();
        let mut heap_ranges: Vec<HeapRange> = Vec::new();
        // Whether a pass ends before the kept command of that index, and the commands dropped since
        // the last kept one.
        let mut cut: Vec<bool> = Vec::new();
        let mut cmd_barriers = Vec::new();
        // Per kept command: colour-attachment and depth discard marks for DontCare loads.
        let mut cmd_discards: Vec<(Vec<bool>, bool)> = Vec::new();
        let mut pending_barrier = BarrierBefore::None;
        let mut dropped: Vec<&Cmd<B>> = Vec::new();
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
        for (li, l) in lists.iter().enumerate() {
            static BOUNDARY_FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if li > 0 && !*BOUNDARY_FREE.get_or_init(|| baremetal_core::switches::LIST_BOUNDARY_FREE.on()) {
                pending_barrier = BarrierBefore::Required;
            }
            let mut discarded: Vec<Rc<B::Texture>> = Vec::new();
            let mut discard_i = 0usize;
            let take_discard = |discarded: &mut Vec<Rc<B::Texture>>, tex: &Rc<B::Texture>, backend: &B| -> bool {
                let hit = discarded.iter().position(|d| {
                    Rc::ptr_eq(d, tex) || backend.same_attachment(d, tex)
                });
                if let Some(i) = hit {
                    discarded.swap_remove(i);
                    true
                } else {
                    false
                }
            };
            let drop_discard = |discarded: &mut Vec<Rc<B::Texture>>, tex: &Rc<B::Texture>, backend: &B| {
                discarded.retain(|d| !Rc::ptr_eq(d, tex) && !backend.same_attachment(d, tex));
            };
            for (ci, c) in l.cmds.iter().enumerate() {
            while discard_i < l.discard_marks.len() && l.discard_marks[discard_i].0 <= ci {
                let tex = l.discard_marks[discard_i].1.clone();
                drop_discard(&mut discarded, &tex, &self.backend);
                discarded.push(tex);
                discard_i += 1;
            }
            if c.submit_barrier() {
                pending_barrier = pending_barrier.max(BarrierBefore::Title);
                continue;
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
                self.prep(c, &mut heap_ranges, &mut batch_check)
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
                    let disc = match c {
                        Cmd::Draw { targets, .. } => {
                            let color: Vec<bool> = targets
                                .color
                                .iter()
                                .map(|t| take_discard(&mut discarded, t, &self.backend))
                                .collect();
                            let depth = targets
                                .depth
                                .as_ref()
                                .is_some_and(|t| take_discard(&mut discarded, t, &self.backend));
                            (color, depth)
                        }
                        Cmd::Clear { color, depth, .. } => {
                            if let Some((t, _)) = color {
                                drop_discard(&mut discarded, t, &self.backend);
                            }
                            if let Some((t, _, _)) = depth {
                                drop_discard(&mut discarded, t, &self.backend);
                            }
                            (Vec::new(), false)
                        }
                        Cmd::CopyTexture { dst, .. } | Cmd::CopyBufferToTexture { dst, .. } => {
                            drop_discard(&mut discarded, dst, &self.backend);
                            (Vec::new(), false)
                        }
                        _ => (Vec::new(), false),
                    };
                    cut.push(dropped.drain(..).any(|d| !same(d, c)));
                    cmd_barriers.push(std::mem::take(&mut pending_barrier));
                    let prep_idx = preps.len();
                    let has_count = p.count.is_some();
                    cmds.push(c);
                    cmd_discards.push(disc);
                    slots.push(PrepSlot::base(prep_idx));
                    preps.push(p);
                    // The other records of an `ExecuteIndirect`: share the preparation by index,
                    // resolving only each record's own indirect address and count index (#11).
                    #[cfg(target_os = "macos")]
                    let more_timer = Timer::new(Metric::MoreRecords);
                    self.more_records(c, has_count, |entry| match entry {
                        Ok(record) => {
                            cut.push(false);
                            cmd_barriers.push(BarrierBefore::None);
                            cmds.push(c);
                            cmd_discards.push((Vec::new(), false));
                            slots.push(PrepSlot::record(prep_idx, record));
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
                            Cmd::Barrier => "barrier",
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

        #[cfg(target_os = "macos")]
        drop(prep);
        batch_check.report(self.submissions.get());
        self.translate_guests();

        // Depth textures with a writable twin: before each command, the copies that bring the
        // side it uses up to date (`super::twin`), in a pass of their own.
        let pre = self.twin_copies_before(&cmds, &mut cut);

        // From here to the backend: the kept commands grouped into passes (`build`).
        #[cfg(target_os = "macos")]
        let build = Timer::new(Metric::Build);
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
                #[cfg(target_os = "macos")]
                Cmd::Ambient { .. } => Group::Ambient(i),
                #[cfg(target_os = "macos")]
                Cmd::Upscale { .. } => Group::Upscale(i),
                Cmd::Barrier => unreachable!(),
            });
            i = j;
        }
        #[cfg(target_os = "macos")]
        if frame_time::enabled() {
            self.count_target_repeats(&cmds, &groups, &cut, same_texels);
        }

        // Every pool buffer the work reaches is resident for the queue's work from now on (once).
        let mut buffers: Vec<&B::Buffer> = Vec::new();
        for p in &preps {
            buffers.extend(p.bufs.iter().map(|b| &**b));
            buffers.extend(p.vertex.iter().map(|(_, buffer, _)| &**buffer));
            buffers.extend(p.index.iter().map(|b| &*b.0));
            buffers.extend(p.blit.iter().map(|b| &*b.0));
            buffers.extend(p.indirect.iter().map(|b| &*b.0));
            buffers.extend(p.count.iter().map(|b| &*b.0));
        }
        buffers.extend(slots.iter().filter_map(PrepSlot::extra_buffer));
        #[cfg(target_os = "macos")]
        let resident = Timer::new(Metric::Resident);
        if let Err(e) = self.backend.make_resident(queue, &buffers) {
            tracing::warn!(error = %e, "pool buffers were not made resident");
        }
        #[cfg(target_os = "macos")]
        drop(resident);

        #[cfg(target_os = "macos")]
        let track_hazards = baremetal_metal::gfx::track_compute_hazards();
        #[cfg(not(target_os = "macos"))]
        let track_hazards = false;
        let compute: Vec<Vec<Dispatch<'_, B>>> = groups
            .iter()
            .map(|g| match g {
                Group::Compute(a, b) => (*a..*b)
                    .map(|k| {
                        let Cmd::Dispatch {
                            pso,
                            heaps: h,
                            groups,
                            ..
                        } = cmds[k]
                        else {
                            unreachable!()
                        };
                        let entry = &slots[k];
                        let prep = &preps[entry.prep];
                        Dispatch {
                            pipeline: &pso.pso,
                            root: prep.root.clone(),
                            resources: prep.bufs.iter().map(|b| &**b).collect(),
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
                                ranges: &heap_ranges[prep.heap_ranges.0..prep.heap_ranges.1],
                                ranges_complete: prep.heap_ranges_complete,
                                guest_descriptors: false,
                                buffer_only: pso.binding.as_ref().is_some_and(|b| b.buffer_only),
                                writes_textures: pso.binding.as_ref().is_none_or(|b| b.writes_textures),
                                has_root_buffers: prep.has_root_buffers,
                            },
                            root_heap_views: pso.binding.as_ref().filter(|_| track_hazards)
                                .and_then(|b| b.heap_access.bound_root_pairs(&prep.root)),
                            groups: *groups,
                            threads_per_group: pso.threads,
                            indirect: entry.indirect(prep.indirect.as_ref()),
                            count: entry.count(prep.count.as_ref()),
                            barrier_before: cmd_barriers[k],
                        }
                    })
                    .collect(),
                _ => vec![],
            })
            .collect();

        #[cfg(target_os = "macos")]
        let ambient: Vec<_> = groups.iter().map(|group| {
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
            Some(AmbientPass { stage: request.stage, image, depth, constants: request.constants, gather: true })
        }).collect();
        #[cfg(target_os = "macos")]
        let upscale: Vec<_> = groups.iter().filter(|_| super::metalfx::on()).map(|group| {
            let Group::Upscale(k) = group else { return None };
            let Cmd::Upscale { constants, inputs, root } = cmds[*k] else { unreachable!() };
            super::metalfx::pass(*constants, inputs, root, |root, at, write| self.ambient_image(root, at, write))
        }).collect();
        let mut passes: Vec<Pass<'_, B>> = vec![];
        // Each twin copy pass: its index and its command's.
        let mut copy_passes = vec![];
        for (n, g) in groups.iter().enumerate() {
            let first = match g {
                #[cfg(target_os = "macos")]
                Group::Ambient(a) | Group::Upscale(a) => *a,
                Group::Compute(a, _) | Group::Blit(a, _) | Group::Render(a, _) | Group::Clear(a) => *a,
            };
            if let Some(copies) = pre.get(first).filter(|c| !c.is_empty()) {
                copy_passes.push((passes.len(), first));
                passes.push(Pass::Blit(
                    copies
                        .iter()
                        .flat_map(|(t, to_depth, _)| t.copy(*to_depth))
                        .collect(),
                ));
            }
            passes.push(match g {
                #[cfg(target_os = "macos")]
                Group::Ambient(_) => {
                    let Some(pass) = ambient[n].as_ref() else { continue };
                    Pass::Ambient(pass)
                }
                #[cfg(target_os = "macos")]
                Group::Upscale(_) => {
                    let Some(Some(pass)) = upscale.get(n) else { continue };
                    Pass::Upscale(pass)
                }
                Group::Compute(..) => Pass::Compute(&compute[n]),
                Group::Blit(a, b) => Pass::Blit(
                    (*a..*b)
                        .map(|k| match cmds[k] {
                            Cmd::Copy { len, .. } => {
                                let p = &preps[slots[k].prep].blit;
                                BlitOp::Copy {
                                    src: (&*p[0].0, p[0].1),
                                    dst: (&*p[1].0, p[1].1),
                                    len: *len,
                                }
                            }
                            Cmd::Fill { len, value, .. } => {
                                let p = &preps[slots[k].prep].blit[0];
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
                                let p = &preps[slots[k].prep].blit[0];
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
                                let p = &preps[slots[k].prep].blit[0];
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
                ),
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
                        barrier_before: cmd_barriers[*k].is_set(),
                    }),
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
                    let (color_disc, depth_disc) = &cmd_discards[*a];
                    Pass::Render(RenderPass {
                        color: color
                            .iter()
                            .enumerate()
                            .map(|(i, t)| {
                                if color_disc.get(i).copied().unwrap_or(false) {
                                    self.backend.note_discarded_attachment(&**t);
                                }
                                ColorTarget {
                                    texture: &**t,
                                    clear: None,
                                }
                            })
                            .collect(),
                        depth: depth.as_ref().map(|t| {
                            if *depth_disc {
                                self.backend.note_discarded_attachment(&**t);
                            }
                            DepthTarget {
                                texture: &**t,
                                clear: None,
                                clear_stencil: None,
                            }
                        }),
                        draws: (*a..*b)
                            .map(|k| {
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
                                let entry = &slots[k];
                                let prep = &preps[entry.prep];
                                Draw {
                                    pipeline: &**pso,
                                    topology: *topology,
                                    state: *state,
                                    root: prep.root.clone(),
                                    fragment_root: prep.ps_root.clone(),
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
                                        ranges: &heap_ranges[prep.heap_ranges.0..prep.heap_ranges.1],
                                        ranges_complete: prep.heap_ranges_complete,
                                        guest_descriptors: false,
                                        buffer_only: false,
                                        writes_textures: true,
                                        has_root_buffers: prep.has_root_buffers,
                                    },
                                    resources: prep.bufs.iter().map(|b| &**b).collect(),
                                    vertex_buffers: prep
                                        .vertex
                                        .iter()
                                        .map(|(slot, b, p)| (*slot, &**b, *p))
                                        .collect(),
                                    index_buffer: prep.index.as_ref().map(|(b, p)| (&**b, *p)),
                                    call: *call,
                                    indirect: entry.indirect(prep.indirect.as_ref()),
                                    count: entry.count(prep.count.as_ref()),
                                }
                            })
                            .collect(),
                        barrier_before: cmd_barriers[*a].is_set(),
                    })
                }
            });
        }
        self.passes.set(self.passes.get() + passes.len() as u64);
        #[cfg(target_os = "macos")]
        drop(build);
        #[cfg(target_os = "macos")]
        let _backend = Timer::new(Metric::Backend);
        let t_encode = t0.map(|_| std::time::Instant::now());
        let gpu_waits: Vec<(&B::Fence, u64)> = waits.iter().map(|(f, v)| (&***f, *v)).collect();
        #[cfg(target_os = "macos")]
        let texture_writes = super::textures::write_watch::GpuWrites::capture(&self.memory, &cmds);
        if super::frame_capture::capturing() {
            self.backend.record_frame_capture(&passes, gpu_waits.len(), signals.len());
        }
        #[cfg(target_os = "macos")]
        let submitted = if !self.backend.prepares_ready_packets() {
            self.backend.submit_passes(
                queue,
                &PassSubmission {
                    waits: &gpu_waits,
                    passes: &passes,
                    signals,
                },
            )
        } else {
            self.backend.submit_ready_passes(
                queue,
                &PassSubmission {
                    waits: &gpu_waits,
                    passes: &passes,
                    signals,
                },
                !texture_writes.is_empty(),
            )
        };
        #[cfg(not(target_os = "macos"))]
        let submitted = self.backend.submit_passes(
            queue,
            &PassSubmission {
                waits: &gpu_waits,
                passes: &passes,
                signals,
            },
        );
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
            for &(n, k) in &copy_passes {
                if f.committed && !f.refused.contains(&n) {
                    continue;
                }
                for (t, _, was) in &pre[k] {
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
            for group in &groups {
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
        // Submit no longer borrows prep buffers; reclaim RootArgs capacity for the next execute.
        drop(passes);
        drop(compute);
        drop(buffers);
        #[cfg(target_os = "macos")]
        {
            drop(ambient);
            drop(upscale);
        }
        self.recycle_preps(preps);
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
pub(crate) fn heap_set_trace() -> Option<u32> {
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

    #[cfg(target_os = "macos")]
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
            bufs: vec![],
            vertex: vec![],
            index: None,
            blit: vec![],
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            has_root_buffers: false,
        };

        h.bind_draw_args(
            &root,
            &b,
            Some(&heap),
            None,
            &mut p,
            super::super::recorded_root::Replay::Legacy,
            super::super::recorded_root::Replay::Legacy,
        )
        .unwrap();
        assert_eq!(heap.pairs.get().1, 2);
        let _keep = mem;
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
            bufs: vec![],
            vertex: vec![],
            index: None,
            blit: vec![],
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            has_root_buffers: false,
        };
        ROOT_VIEWS.with(|n| n.set(0));
        h.translated_args(&root, &b, Some(&heap), [4, 5, 6], Some(0b1010), &mut p, super::super::recorded_root::Replay::Legacy).unwrap();
        assert_eq!(ROOT_VIEWS.with(Cell::get), 1, "one pair lookup for the root view's three dwords");
        let view = addr::pair_index(8, 1);
        let want = RootArgs::default().constants(&[8, view, view + 1, 0x2180, 0b1010, 0x7000_0180, 0, 5, super::super::exposure::step_bits()]);
        assert_eq!(p.root.0, want.0);

        use super::super::recorded_root::{Input, Replay, Stage};
        let stage = Stage::capture(
            b.dwords, &b.user_data,
            &|slot| root.get(usize::from(slot))?.as_ref().map(Input::from_root),
            [4, 5, 6], Some(0b1010),
        ).unwrap();
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x5000);
        p.root = RootArgs::default();
        ROOT_VIEWS.with(|n| n.set(0));
        h.translated_args(
            &root, &b, Some(&heap), [4, 5, 6], Some(0b1010), &mut p, Replay::Recorded(&stage),
        ).unwrap();
        assert_eq!(ROOT_VIEWS.with(Cell::get), 1);
        let mut want = want;
        want.set_dword(0, 3, 0x5180);
        assert_eq!(p.root.0, want.0);
    }

    /// A `0x0` root CBV binds the host null buffer (never GPU address 0); a non-zero unmapped
    /// address still fails with `Cause::NotMapped` so stale/released commands drop cleanly.
    #[test]
    fn null_and_unmapped_root_cbvs_bind_the_host_null_buffer() {
        let h = NativeHost::new(super::mirror_tests::Recording::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let null = h.null_view().unwrap();
        let null_gpu = null.gpu_address(&h.backend);
        assert_ne!(null_gpu, 0, "null view must have a real GPU address");
        let b = Binding {
            views: vec![(0, super::super::list::View::Cbv)],
            ..Binding::default()
        };
        let run = |a: u64| -> Result<u64, PrepError> {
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
                heap_ranges: (0, 0),
                heap_ranges_complete: true,
                has_root_buffers: false,
            };
            h.translated_args(
                &[Some(Root::View(a))],
                &b,
                Some(&heap),
                [1; 3],
                None,
                &mut p,
                super::super::recorded_root::Replay::Legacy,
            )?;
            assert_eq!(p.root.0.len(), 8);
            Ok(u64::from_le_bytes(p.root.0[..8].try_into().unwrap()))
        };
        assert_eq!(run(0).unwrap(), null_gpu, "0x0 root CBV must bind the null buffer");
        let err = run(0x7000_0180).unwrap_err();
        assert_eq!(err.cause, Cause::NotMapped, "non-zero unmapped root CBV must fail NotMapped");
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
                bufs: vec![],
                vertex: vec![],
                index: None,
                blit: vec![],
                indirect: None,
                count: None,
                heap: None,
                heap_all_stages: 0,
                heap_all_writes: false,
                heap_ranges: (0, 0),
                heap_ranges_complete: true,
                has_root_buffers: false,
            };
            ROOT_VIEWS.with(|n| n.set(0));
            h.translated_args(&[Some(Root::View(a))], &b, Some(&heap), [1; 3], None, &mut p, super::super::recorded_root::Replay::Legacy).unwrap();
            (ROOT_VIEWS.with(Cell::get), p.root.0.clone())
        };
        let (first, args) = run(0x7000_0180);
        assert_eq!(first, 1);
        assert_eq!(run(0x7000_0180), (0, args.clone()), "the same root view is not looked up again");
        assert_eq!(run(0x7000_0240).0, 1, "another address is");
        h.memory().mapped(0x7002_0000, 0x1_0000, &pool, 0x1_0000);
        assert_eq!(run(0x7000_0180), (1, args), "a change of the pool table is looked up again");
    }

    #[test]
    fn prep_has_root_buffers_tracks_title_roots_not_host_metadata() {
        use super::super::memory::{PoolInfo, PoolObserver};
        use baremetal_shader::emit::VIEW_STRIDES;
        let h = NativeHost::new(crate::native::host::mirror_tests::Recording::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x1000_0000,
            len: 0x10_0000,
            memory_entry: None,
        };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);

        let empty = || Prep {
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
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            has_root_buffers: false,
        };

        let strides = Binding {
            views: vec![(VIEW_STRIDES, super::super::list::View::Srv)],
            ..Binding::default()
        };
        let mut p = empty();
        h.translated_args(&[], &strides, Some(&heap), [1; 3], None, &mut p, super::super::recorded_root::Replay::Legacy)
            .unwrap();
        assert!(!p.has_root_buffers);
        assert!(!p.bufs.is_empty(), "view_strides still pushed for residency");

        let root_view = Binding {
            views: vec![(0, super::super::list::View::Cbv)],
            ..Binding::default()
        };
        let mut p = empty();
        h.translated_args(
            &[Some(Root::View(0x7000_0180))],
            &root_view,
            Some(&heap),
            [1; 3],
            None,
            &mut p,
            super::super::recorded_root::Replay::Legacy,
        )
        .unwrap();
        assert!(p.has_root_buffers);

        let mut p = empty();
        h.view_address_args(Some(&heap), &mut p).unwrap();
        assert!(!p.has_root_buffers);
        h.lock_word_args(&mut p).unwrap();
        assert!(p.has_root_buffers);
        let mut p = empty();
        h.memory_args(Some(&heap), &mut p).unwrap();
        assert!(p.has_root_buffers);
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
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1, 1, 1],
            binding: Some(Binding { table_entries: vec![(0, 24)], ..Binding::default() }),
        });
        let c0 = Cmd::Dispatch {
            pso: pso.clone(),
            root: vec![Some(Root::Table(heap.clone(), 0))],
            recorded: None,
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
            recorded: None,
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
}

#[cfg(all(test, target_os = "macos"))]
mod is_entry_mir_ok_fast_tests {
    use super::*;
    use baremetal_backend::resources::HeapKind;

    /// `is_entry_mir_ok_fast` matches `entry_mirror_status(...).1 == "mir=ok"` for every status.
    #[test]
    fn is_entry_mir_ok_fast_matches_entry_mirror_status_across_all_six_states() {
        let h = NativeHost::new(mirror_tests::Recording::default());
        let mut records = vec![0u8; 32 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        let key = 0x42usize;
        let ver = 7u64;
        let mut rec = [0u8; 12];
        rec[..4].copy_from_slice(b"vVIE");
        rec[4..8].copy_from_slice(&0x1111_2222u32.to_le_bytes());
        records[..12].copy_from_slice(&rec);

        let status = |h: &NativeHost<mirror_tests::Recording>, index, k| {
            h.entry_mirror_status(&heap, index, Some(k)).1
        };
        let fast = |h: &NativeHost<mirror_tests::Recording>, index, k| {
            h.is_entry_mir_ok_fast(&heap, index, k)
        };
        let expect = |h: &NativeHost<mirror_tests::Recording>, index, k, want: &str| {
            assert_eq!(status(h, index, k), want, "status at {index}");
            assert_eq!(fast(h, index, k), want == "mir=ok", "fast at {index} want {want}");
        };

        // out
        expect(&h, 99, key, "out");

        // mir=none
        expect(&h, 0, key, "mir=none");

        // mir=pending
        heap.pending_mirror.borrow_mut().insert(0, (rec, 0, 0));
        expect(&h, 0, key, "mir=pending");
        heap.pending_mirror.borrow_mut().remove(&0);

        // mir=ok
        heap.mark_mirrored(0, MirrorStamp::new(rec, 0, 0, Some((key, ver)), false));
        h.set_resource_version_for_test(key, ver);
        expect(&h, 0, key, "mir=ok");

        // mir=ver_stale
        h.set_resource_version_for_test(key, ver + 1);
        expect(&h, 0, key, "mir=ver_stale");
        h.set_resource_version_for_test(key, ver);
        expect(&h, 0, key, "mir=ok");

        // mir=rec_stale
        records[4] = 0xAB;
        expect(&h, 0, key, "mir=rec_stale");
        records[..12].copy_from_slice(&rec);
        expect(&h, 0, key, "mir=ok");

        // Stamp with no resources still counts as mir=ok (matches entry_mirror_status).
        heap.mark_mirrored(1, MirrorStamp::new(rec, 0, 0, None, false));
        records[32..44].copy_from_slice(&rec);
        expect(&h, 1, key, "mir=ok");
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "mirror_tests.rs"]
pub(super) mod mirror_tests;

#[cfg(all(test, target_os = "macos"))]
#[path = "gpu_desc_translate_tests.rs"]
mod gpu_desc_translate_tests;
