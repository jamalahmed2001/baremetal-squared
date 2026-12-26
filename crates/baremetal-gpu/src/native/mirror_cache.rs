//! Content-addressed mirrors. Only successful decoding publishes an entry; replay retains the
//! backend allocation and reproduces the host's auxiliary tables and lifetime tracking too.
use super::*;

pub(super) use super::super::command_verify::PrepMode;
pub use baremetal_backend::guest_descriptor::{GuestCompactJob, GuestFeedback, GuestJob};

/// Native descriptor snapshots, kept here so the platform-neutral backend API need not change.
/// A snapshot owns everything needed to replay the entry after its original slot is overwritten.
/// Batched descriptor-heap write sink opened across consecutive `quick_run_prefix` entries.
pub trait HeapWriteSink<B: DescriptorBackend + ?Sized> {
    fn write_descriptor(&mut self, index: usize, entry: &B::Descriptor);
    fn write_buffer_words(&mut self, index: usize, buffer: &B::Buffer, words: [u64; 3], size: u32);
    fn write_buffer(&mut self, index: usize, buffer: &B::Buffer, ptr: *const u8, size: u32);
}

/// Default pass-through [`HeapWriteSink`] for backends without a specialized batch writer.
pub struct DirectHeapWriter<'a, B: DescriptorBackend + ?Sized> {
    backend: &'a B,
    heap: &'a B::Heap,
}

impl<'a, B: DescriptorBackend + ?Sized> DirectHeapWriter<'a, B> {
    #[inline]
    pub fn new(backend: &'a B, heap: &'a B::Heap) -> Self {
        Self { backend, heap }
    }
}

impl<B: DescriptorBackend + ?Sized> HeapWriteSink<B> for DirectHeapWriter<'_, B> {
    #[inline]
    fn write_descriptor(&mut self, index: usize, entry: &B::Descriptor) {
        self.backend.write_descriptor(self.heap, index, entry);
    }

    #[inline]
    fn write_buffer_words(&mut self, index: usize, buffer: &B::Buffer, words: [u64; 3], size: u32) {
        self.backend.write_buffer_words(self.heap, index, buffer, words, size);
    }

    #[inline]
    fn write_buffer(&mut self, index: usize, buffer: &B::Buffer, ptr: *const u8, size: u32) {
        self.backend.write_buffer(self.heap, index, buffer, ptr, size);
    }
}

pub trait DescriptorBackend: GraphicsBackend {
    type Descriptor;
    type HeapWriter<'a>: HeapWriteSink<Self>
    where
        Self: 'a;

    fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a>;
    /// Collects completed feedback before the host stages this submission's slots.
    fn take_guest_feedback(&self, _heap: &Self::Heap) -> GuestFeedback {
        GuestFeedback::default()
    }

    /// Queues translation for the next submission and returns any immediate CPU fallbacks.
    fn translate_guest(&self, _heap: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
        job.entries.iter().map(|entry| entry.index).collect()
    }

    /// Queues compact translation for validated GPU-owned slots. Returns `None` when the backend
    /// only supports the full [`GuestJob`] path.
    fn translate_guest_compact(
        &self,
        _heap: &Self::Heap,
        _job: &GuestCompactJob<'_, Self::Buffer>,
    ) -> Option<Vec<u32>> {
        None
    }

    /// Releases backend ownership of overwritten slots without clearing argument words.
    fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
        for &index in indices {
            self.clear_entry(heap, index);
        }
    }

    /// Raw coherent slot storage `(ptr, count)` when pool residency sets allow direct CPU writes
    /// of single-pool buffer V# descriptors without routing through `GuestHeap`.
    fn direct_pool_slots_ptr(&self, _heap: &Self::Heap) -> Option<(*mut [u64; 3], usize)> {
        None
    }

    /// Clears a slot's backend guest-active bit after a direct CPU write overwrites a GPU-staged slot.
    fn clear_guest_active(&self, _heap: &Self::Heap, _index: usize) {}

    /// Raw argument words, where the backend exposes the descriptor layout used by batch check.
    fn argument_words(&self, _heap: &Self::Heap, _index: usize) -> Option<[u64; 3]> {
        None
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor;
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor);
}

#[cfg(target_os = "macos")]
impl HeapWriteSink<baremetal_metal::metal::Metal> for baremetal_metal::gfx::HeapWriteBatch<'_> {
    #[inline]
    fn write_descriptor(&mut self, index: usize, entry: &baremetal_metal::gfx::Descriptor) {
        baremetal_metal::gfx::HeapWriteBatch::write_descriptor(self, index, entry);
    }

    #[inline]
    fn write_buffer_words(
        &mut self,
        index: usize,
        buffer: &baremetal_metal::metal::Buffer,
        words: [u64; 3],
        size: u32,
    ) {
        baremetal_metal::gfx::HeapWriteBatch::write_buffer_words(self, index, buffer, words, size);
    }

    #[inline]
    fn write_buffer(
        &mut self,
        index: usize,
        buffer: &baremetal_metal::metal::Buffer,
        ptr: *const u8,
        size: u32,
    ) {
        baremetal_metal::gfx::HeapWriteBatch::write_buffer(self, index, buffer, ptr, size);
    }
}

#[cfg(target_os = "macos")]
impl DescriptorBackend for baremetal_metal::metal::Metal {
    type Descriptor = baremetal_metal::gfx::Descriptor;
    type HeapWriter<'a> = baremetal_metal::gfx::HeapWriteBatch<'a>;

    #[inline]
    fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
        baremetal_metal::metal::Metal::begin_heap_writes(self, heap)
    }
    fn argument_words(&self, heap: &Self::Heap, index: usize) -> Option<[u64; 3]> {
        Some(heap.argument_words(index))
    }
    fn take_guest_feedback(&self, heap: &Self::Heap) -> GuestFeedback {
        baremetal_metal::metal::Metal::take_guest_feedback(self, heap)
    }
    fn translate_guest(&self, heap: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
        baremetal_metal::metal::Metal::translate_guest(self, heap, job)
    }
    fn translate_guest_compact(
        &self,
        heap: &Self::Heap,
        job: &GuestCompactJob<'_, Self::Buffer>,
    ) -> Option<Vec<u32>> {
        Some(baremetal_metal::metal::Metal::translate_guest_compact(self, heap, job))
    }
    fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
        baremetal_metal::metal::Metal::release_entries(self, heap, indices);
    }
    fn direct_pool_slots_ptr(&self, heap: &Self::Heap) -> Option<(*mut [u64; 3], usize)> {
        baremetal_metal::metal::Metal::direct_pool_slots_ptr(self, heap)
    }
    fn clear_guest_active(&self, heap: &Self::Heap, index: usize) {
        baremetal_metal::metal::Metal::clear_guest_active(self, heap, index);
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
        heap.capture_descriptor(index)
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
        self.write_descriptor(heap, index, entry);
    }
}

pub(super) const CACHE_LIMIT: usize = 32768;

#[inline(always)]
fn hash_key(k: &[u8; 12]) -> u64 {
    let lo = u64::from_ne_bytes([k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]]);
    let hi = u32::from_ne_bytes([k[8], k[9], k[10], k[11]]) as u64;
    let mut h = lo.wrapping_mul(0x517c_c1b7_2722_0a95);
    h = (h.rotate_left(5) ^ hi).wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^ (h >> 32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
struct MirrorKey([u8; 12]);

impl std::hash::Hash for MirrorKey {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(hash_key(&self.0));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) enum Miss { Cold, Evicted, Stale, Uncacheable, Disabled }

#[cfg(target_os = "macos")]
impl Miss {
    pub(super) fn metric(self) -> Metric {
        match self {
            Miss::Cold => Metric::MissCold, Miss::Evicted => Metric::MissEvicted,
            Miss::Stale => Metric::MissStale, Miss::Uncacheable => Metric::MissUncacheable,
            Miss::Disabled => Metric::MissDisabled,
        }
    }
}

/// Count on every exit, including failed resolution; a successful direct buffer can select
/// bypass after resolution reveals that it needed neither a span nor an alias validation.
pub(super) struct MissCounter {
    pub reason: Cell<Miss>,
    #[cfg(target_os = "macos")]
    kind: Option<Metric>,
}
impl Drop for MissCounter {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(kind) = self.kind {
            frame_time::count(self.reason.get().metric(), 1);
            frame_time::count(kind, 1);
        }
    }
}

/// `mem_dep` row with direct index + pool range so revalidate can skip HashMap on untouched entries.
#[derive(Clone, Copy, Debug)]
struct MemDepEntry {
    record: [u8; 12],
    /// Direct `view_index`, or `u32::MAX` for overflow / non-VIEW keys.
    direct_idx: u32,
    /// Span range else title range; `None` => always evict on generation bump.
    range: Option<(u64, u64)>,
}

#[inline]
fn mem_dep_range<E>(c: &CachedMirror<E>) -> Option<(u64, u64)> {
    if let Some(((addr, len), _)) = c.span {
        Some((addr as u64, len as u64))
    } else if let Some((addr, len, _)) = c.title {
        Some((addr, len))
    } else {
        None
    }
}

#[derive(Default)]
pub(super) struct MirrorCacheIndex {
    /// Resource key -> cached records whose single dependency is that key.
    by_res: CacheMap<usize, Vec<[u8; 12]>>,
    /// Non-`fixed_null` cached records with `stamp.resources == None` (global epoch / samplers / address-only).
    multi: Vec<[u8; 12]>,
    /// Cached records carrying `c.span.is_some()`.
    spanned: Vec<[u8; 12]>,
    /// Cached records depending on pool-table mappings (`!fixed_null && !memory_independent`).
    mem_dep: Vec<MemDepEntry>,
}

impl MirrorCacheIndex {
    fn clear(&mut self) {
        self.by_res.clear();
        self.multi.clear();
        self.spanned.clear();
        self.mem_dep.clear();
    }

    pub(super) fn record_entry<E>(&mut self, record: [u8; 12], c: &CachedMirror<E>, replacing: bool) {
        if !c.stamp.fixed_null() {
            if !c.stamp.resource_independent() {
                match c.stamp.resources() {
                    Some((r, _)) => {
                        let list = self.by_res.entry(r).or_default();
                        if !replacing || !list.contains(&record) {
                            list.push(record);
                        }
                    }
                    None => {
                        if !replacing || !self.multi.contains(&record) {
                            self.multi.push(record);
                        }
                    }
                }
            }
            if !c.stamp.memory_independent() {
                let entry = MemDepEntry {
                    record,
                    direct_idx: MirrorCacheMap::<E>::direct_key(&record)
                        .map(|(idx, _)| idx as u32)
                        .unwrap_or(u32::MAX),
                    range: mem_dep_range(c),
                };
                if replacing {
                    if let Some(slot) = self.mem_dep.iter_mut().rev().find(|e| e.record == record) {
                        *slot = entry;
                    } else {
                        self.mem_dep.push(entry);
                    }
                } else {
                    self.mem_dep.push(entry);
                }
            } else if replacing {
                self.mem_dep.retain(|e| e.record != record);
            }
        }
        if c.span.is_some() && (!replacing || !self.spanned.contains(&record)) {
            self.spanned.push(record);
        }
    }
}

enum DirectSlot<E> {
    Vacant,
    Removed,
    Live(u32, Rc<CachedMirror<E>>),
}

/// Direct-indexed mirror cache keyed by `[VIEW_TAG, view_index, generation]` for O(1) lookups.
///
/// Almost every cached descriptor record carries `VIEW_TAG` and a dense `view_index` well below
/// `DIRECT_LIMIT` (strictly below `DIRECT_GUEST_UAV_INDEX = 0xFFFF_FFFD`). Storing those entries
/// in a flat `Vec` indexed by `view_index` replaces per-entry 12-byte hashing with one bounds
/// check and one `u32` generation compare, falling back to `overflow` only for sentinel indices
/// or generation collisions.
pub(super) struct MirrorCacheMap<E> {
    direct: Vec<DirectSlot<E>>,
    live_direct: Vec<u32>,
    direct_len: usize,
    overflow: CacheMap<MirrorKey, Rc<CachedMirror<E>>>,
    /// Monotonic stamp for `CachedMirror::observed_frame` (hot-preserving limit eviction).
    touch_gen: Cell<u64>,
}

impl<E> Default for MirrorCacheMap<E> {
    fn default() -> Self {
        Self {
            direct: Vec::new(),
            live_direct: Vec::new(),
            direct_len: 0,
            overflow: CacheMap::default(),
            touch_gen: Cell::new(0),
        }
    }
}

impl<E> MirrorCacheMap<E> {
    /// Upper bound on direct-indexed view slots (strictly below `DIRECT_GUEST_UAV_INDEX = 0xFFFF_FFFD`).
    /// Covers >500k outdoor live heap entries / typed views in O(1) without spilling to `overflow`.
    const DIRECT_LIMIT: usize = 1_048_576;
    const TAG_BYTES: [u8; 4] = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();

    #[inline(always)]
    fn direct_key(record: &[u8; 12]) -> Option<(usize, u32)> {
        if record[0..4] != Self::TAG_BYTES {
            return None;
        }
        let idx = u32::from_le_bytes([record[4], record[5], record[6], record[7]]) as usize;
        if idx >= Self::DIRECT_LIMIT {
            return None;
        }
        let ver = u32::from_le_bytes([record[8], record[9], record[10], record[11]]);
        Some((idx, ver))
    }

    #[inline(always)]
    pub(super) fn make_record(idx: u32, ver: u32) -> [u8; 12] {
        let mut r = [0u8; 12];
        r[0..4].copy_from_slice(&Self::TAG_BYTES);
        r[4..8].copy_from_slice(&idx.to_le_bytes());
        r[8..12].copy_from_slice(&ver.to_le_bytes());
        r
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.direct_len + self.overflow.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.direct_len == 0 && self.overflow.is_empty()
    }

    #[inline(always)]
    pub(super) fn get(&self, record: &[u8; 12]) -> Option<&Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(record) {
            match self.direct.get(idx) {
                Some(DirectSlot::Live(g, v)) if *g == ver => return Some(v),
                // A `direct_key` only enters `overflow` on a generation collision of an already
                // populated slot; `None` / `Vacant` proves it was never inserted since clear.
                None | Some(DirectSlot::Vacant) => return None,
                _ => {}
            }
        }
        if self.overflow.is_empty() {
            return None;
        }
        self.overflow.get(&MirrorKey(*record))
    }

    #[inline]
    fn get_mem_dep(&self, e: &MemDepEntry) -> Option<&Rc<CachedMirror<E>>> {
        if e.direct_idx != u32::MAX {
            let ver = u32::from_le_bytes([e.record[8], e.record[9], e.record[10], e.record[11]]);
            if let Some(DirectSlot::Live(g, v)) = self.direct.get(e.direct_idx as usize)
                && *g == ver
            {
                return Some(v);
            }
        }
        self.get(&e.record)
    }

    #[inline(always)]
    pub(super) fn get_mut(&mut self, record: &[u8; 12]) -> Option<&mut Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(record) {
            match self.direct.get(idx) {
                Some(DirectSlot::Live(g, _)) if *g == ver => {
                    return match &mut self.direct[idx] {
                        DirectSlot::Live(_, v) => Some(v),
                        _ => unreachable!(),
                    };
                }
                None | Some(DirectSlot::Vacant) => return None,
                _ => {}
            }
        }
        if self.overflow.is_empty() {
            return None;
        }
        self.overflow.get_mut(&MirrorKey(*record))
    }

    #[inline]
    pub(super) fn contains_key(&self, record: &[u8; 12]) -> bool {
        self.get(record).is_some()
    }

    #[inline(always)]
    pub(super) fn touch(&self) -> u64 {
        let g = self.touch_gen.get().wrapping_add(1);
        self.touch_gen.set(g);
        g
    }

    fn for_each_live(&self, mut f: impl FnMut([u8; 12], &Rc<CachedMirror<E>>)) {
        for &idx in &self.live_direct {
            if let Some(DirectSlot::Live(g, c)) = self.direct.get(idx as usize) {
                f(Self::make_record(idx, *g), c);
            }
        }
        for (k, v) in &self.overflow {
            f(k.0, v);
        }
    }

    fn all_keys(&self) -> Vec<[u8; 12]> {
        let mut out = Vec::with_capacity(self.len());
        self.for_each_live(|record, _| out.push(record));
        out
    }

    pub(super) fn insert(
        &mut self,
        record: [u8; 12],
        value: Rc<CachedMirror<E>>,
    ) -> Option<Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(&record) {
            if idx >= self.direct.len() {
                let next_len = (idx + 1).next_power_of_two().clamp(1024, Self::DIRECT_LIMIT);
                self.direct.resize_with(next_len, || DirectSlot::Vacant);
            }
            match &mut self.direct[idx] {
                DirectSlot::Live(g, slot) if *g == ver => {
                    return Some(std::mem::replace(slot, value));
                }
                slot @ DirectSlot::Live(..) => {
                    let prev = std::mem::replace(slot, DirectSlot::Live(ver, value));
                    let DirectSlot::Live(old_ver, old_val) = prev else { unreachable!() };
                    self.overflow.insert(MirrorKey(Self::make_record(idx as u32, old_ver)), old_val);
                    return self.overflow.remove(&MirrorKey(record));
                }
                slot @ DirectSlot::Removed => {
                    *slot = DirectSlot::Live(ver, value);
                    self.direct_len += 1;
                    if self.overflow.is_empty() {
                        return None;
                    }
                    return self.overflow.remove(&MirrorKey(record));
                }
                slot @ DirectSlot::Vacant => {
                    *slot = DirectSlot::Live(ver, value);
                    self.live_direct.push(idx as u32);
                    self.direct_len += 1;
                    if self.overflow.is_empty() {
                        return None;
                    }
                    return self.overflow.remove(&MirrorKey(record));
                }
            }
        }
        self.overflow.insert(MirrorKey(record), value)
    }

    pub(super) fn remove(&mut self, record: &[u8; 12]) -> Option<Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(record) {
            match self.direct.get(idx) {
                Some(DirectSlot::Live(g, _)) if *g == ver => {
                    let prev = std::mem::replace(&mut self.direct[idx], DirectSlot::Removed);
                    self.direct_len -= 1;
                    let DirectSlot::Live(_, v) = prev else { unreachable!() };
                    return Some(v);
                }
                None | Some(DirectSlot::Vacant) => return None,
                _ => {}
            }
        }
        if self.overflow.is_empty() {
            return None;
        }
        self.overflow.remove(&MirrorKey(*record))
    }

    pub(super) fn clear(&mut self) {
        for idx in self.live_direct.drain(..) {
            if let Some(slot) = self.direct.get_mut(idx as usize) {
                *slot = DirectSlot::Vacant;
            }
        }
        self.direct_len = 0;
        self.overflow.clear();
    }

    #[cfg(target_os = "macos")]
    pub(super) fn keys_vec(&self) -> Vec<[u8; 12]> {
        self.all_keys()
    }
}

fn prune_index_records(idx: &mut MirrorCacheIndex, removed: &[[u8; 12]]) {
    if removed.is_empty() {
        return;
    }
    let gone: baremetal_core::fast_hash::HashSet<[u8; 12]> = removed.iter().copied().collect();
    idx.by_res.retain(|_, recs| {
        recs.retain(|r| !gone.contains(r));
        !recs.is_empty()
    });
    idx.multi.retain(|r| !gone.contains(r));
    idx.spanned.retain(|r| !gone.contains(r));
    idx.mem_dep.retain(|e| !gone.contains(&e.record));
}

/// Partial cold eviction at `limit`: evicts entries older than `touch_gen - limit/2` in O(N);
/// if fewer than `limit/4` leave (e.g. a hot outdoor frame touching the whole cache), deterministically
/// selects the coldest `limit/4` entries via `select_nth_unstable_by_key` instead of wiping the whole cache.
fn evict_on_limit<E>(
    cache: &mut MirrorCacheMap<E>,
    idx: &mut MirrorCacheIndex,
    limit: usize,
) -> Vec<[u8; 12]> {
    let current = cache.touch_gen.get();
    let cutoff = current.saturating_sub(limit as u64 / 2);
    let mut victims = Vec::new();
    cache.for_each_live(|record, c| {
        if c.observed_frame.get() < cutoff {
            victims.push(record);
        }
    });
    let mut removed = Vec::with_capacity(victims.len());
    for record in victims {
        if cache.remove(&record).is_some() {
            removed.push(record);
        }
    }
    let min_partial = (limit / 4).max(1);
    if removed.len() < min_partial || cache.len() >= limit {
        let need_from_min = min_partial.saturating_sub(removed.len());
        let need_for_cap = cache.len().saturating_sub(limit.saturating_sub(1));
        let need = need_from_min.max(need_for_cap);
        if need > 0 && !cache.is_empty() {
            let mut remaining: Vec<(u64, [u8; 12])> = Vec::with_capacity(cache.len());
            cache.for_each_live(|record, c| remaining.push((c.observed_frame.get(), record)));
            let k = need.min(remaining.len());
            if k < remaining.len() {
                remaining.select_nth_unstable_by_key(k, |&(obs, _)| obs);
            }
            for &(_, record) in &remaining[..k] {
                if cache.remove(&record).is_some() {
                    removed.push(record);
                }
            }
        }
    }
    prune_index_records(idx, &removed);
    if cache.len() >= limit {
        removed.extend(cache.all_keys());
        cache.clear();
        idx.clear();
    }
    removed
}

pub(super) struct CachedMirror<E> {
    pub(super) stamp: Rc<MirrorStamp>,
    /// Latest pool-table generation this cached entry is known valid for. Updated in place by
    /// `refresh_spans` on a real remap when the backing range is untouched; generation-only bumps
    /// leave it alone and rely on `NativeHost::mem_dep_floor` (`validated >= floor`).
    pub(super) memory: Cell<u64>,
    /// Last-touch generation (`MirrorCacheMap::touch_gen`) for hot-preserving limit eviction.
    pub(super) observed_frame: Cell<u64>,
    pub(super) kind: HeapKind,
    pub(super) entry: E,
    pub(super) entry_words: Option<[u64; 3]>,
    pub(super) typed: std::cell::OnceCell<(E, bool)>,
    /// True when `typed` holds a typed descriptor with `skip == 0` whose raw buffer words (`[0]`
    /// gpu addr, `[2]` byte size) match `entry` (`entry_words[1] == 0`), so it can be written
    /// directly even for non-typed draws without double-write ping-pong.
    pub(super) typed_raw_compat: Cell<bool>,
    pub(super) pending: (bool, bool),
    pub(super) has_aux: bool,
    pub(super) span: Option<SpanRef>,
    pub(super) title: Option<super::super::list::TitleView>,
    pub(super) image: Option<usize>,
    pub(super) twin_uav: Option<usize>,
    pub(super) twin_srv: Option<usize>,
    pub(super) depth_srv: Option<usize>,
    pub(super) stride: u32,
    /// The image metadata word (`descriptors::image_word`).
    pub(super) image_word: u32,
    pub(super) address: [u32; 8],
    pub(super) sampler_words: [u32; 4],
}

impl<E> CachedMirror<E> {
    #[inline(always)]
    pub(super) fn current_memory(&self, memory: u64, floor: u64) -> bool {
        self.stamp.fixed_null()
            || self.stamp.memory_independent()
            || {
                let v = self.memory.get();
                v >= floor && v <= memory
            }
    }

    pub(super) fn revalidate_memory(
        &self,
        memory: u64,
        own_same: bool,
        bump_memory: bool,
        pool_touched: impl Fn(&(u64, u64)) -> bool,
    ) -> bool {
        if self.stamp.fixed_null() || self.stamp.memory_independent() || self.memory.get() == memory {
            return true;
        }
        if !own_same {
            return false;
        }
        if let Some(((addr, len), _)) = self.span {
            if !pool_touched(&(addr as u64, len as u64)) {
                if bump_memory {
                    self.memory.set(memory);
                }
                return true;
            }
            return false;
        }
        if let Some((addr, len, _)) = self.title
            && !pool_touched(&(addr, len))
        {
            if bump_memory {
                self.memory.set(memory);
            }
            return true;
        }
        false
    }
}

fn revalidate_mem_dep<E>(
    cache: &mut MirrorCacheMap<E>,
    mem_dep: &mut Vec<MemDepEntry>,
    generation: u64,
    own_same: bool,
    bump_memory: bool,
    pool_touched: &impl Fn(&(u64, u64)) -> bool,
    mut on_remove: impl FnMut([u8; 12]),
) {
    let mut i = 0;
    while i < mem_dep.len() {
        let e = mem_dep[i];
        // Fast path on selective remaps (`own_same && !bump_memory`): skip untouched entries
        // before touching the 16-24 MiB `direct` table or dereferencing `Rc<CachedMirror>`.
        if own_same
            && !bump_memory
            && let Some(range) = e.range
            && !pool_touched(&range)
        {
            i += 1;
            continue;
        }
        let keep = {
            let Some(c) = cache.get_mem_dep(&e) else {
                mem_dep.swap_remove(i);
                continue;
            };
            if c.stamp.fixed_null() || c.stamp.memory_independent() || c.memory.get() == generation
            {
                true
            } else if own_same {
                match e.range {
                    Some(range) if !pool_touched(&range) => {
                        if bump_memory {
                            c.memory.set(generation);
                        }
                        true
                    }
                    Some(_) => false,
                    None => c.revalidate_memory(generation, own_same, bump_memory, pool_touched),
                }
            } else {
                false
            }
        };
        if keep {
            i += 1;
        } else {
            let record = mem_dep[i].record;
            cache.remove(&record);
            on_remove(record);
            mem_dep.swap_remove(i);
        }
    }
}

fn purge_mem_dep<E>(
    cache: &mut MirrorCacheMap<E>,
    mem_dep: &mut Vec<MemDepEntry>,
    generation: u64,
    floor: u64,
    mut on_remove: impl FnMut([u8; 12]),
) {
    let mut i = 0;
    while i < mem_dep.len() {
        let e = mem_dep[i];
        let keep = match cache.get_mem_dep(&e) {
            Some(c) => c.current_memory(generation, floor),
            None => {
                mem_dep.swap_remove(i);
                continue;
            }
        };
        if keep {
            i += 1;
        } else {
            let record = mem_dep[i].record;
            cache.remove(&record);
            on_remove(record);
            mem_dep.swap_remove(i);
        }
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// A successful quick write clears this state and publishes its stamp last. General mirrors
    /// remove or replace the stamp before installing any of it. Promotion needs a pending bit,
    /// which a quick buffer never sets. The stamp stays valid for cleanup across record changes.
    #[inline]
    pub(super) fn skip_quick_buffer_cleanup(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        if self.quick_buffer_cleanup == PrepMode::Off
            || !heap.mirrored.borrow().get(&index).is_some_and(|s| s.quick_buffer())
        {
            return false;
        }
        if self.quick_buffer_cleanup == PrepMode::On {
            return true;
        }
        #[cfg(target_os = "macos")]
        {
            frame_time::count(Metric::QuickBufferCleanupCompared, 1);
            if !Self::quick_buffer_metadata_empty(heap, index) {
                frame_time::count(Metric::QuickBufferCleanupMismatch, 1);
            }
        }
        false
    }

    #[cfg(any(target_os = "macos", test))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn quick_buffer_metadata_empty(heap: &NativeHeap<B>, index: usize) -> bool {
        !heap.spanned.borrow().contains_key(&index)
            && !heap.unmapped.borrow().contains_key(&index)
            && !heap.shows_own_at(index)
            && !heap.twin_uavs.borrow().contains_key(&index)
            && !heap.twin_srvs.borrow().contains_key(&index)
            && !heap.depth_srvs.borrow().contains_key(&index)
            && !heap.typed_pending.borrow().has_slot_metadata(index)
            && heap.shown(index).is_none()
    }

    #[inline]
    pub(super) fn pool_mapping_signature(&self, mapping: &Mapping, generation: u64) -> Option<u64> {
        if !self.follow_pool_views {
            return None;
        }
        if self.pool_map_signature == PrepMode::On {
            return Some(PoolTable::single_mapping_signature(mapping));
        }
        let old = self.memory.signature(mapping.at, mapping.len);
        if self.pool_map_signature == PrepMode::Verify && generation == self.memory.generation() {
            #[cfg(target_os = "macos")]
            {
                frame_time::count(Metric::PoolMapSignatureCompared, 1);
                if old != Some(PoolTable::single_mapping_signature(mapping)) {
                    frame_time::count(Metric::PoolMapSignatureMismatch, 1);
                }
            }
        }
        old
    }

    /// Eviction/release must let cached allocations go too, even if the record is never read
    /// again. Multi-resource stamps use the global epoch and cannot outlive any release.
    pub(super) fn forget_cached_resource(&self, key: usize) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let mut idx = self.mirror_cache_index.borrow_mut();
        if let Some(records) = idx.by_res.remove(&key) {
            for record in records {
                if cache.remove(&record).is_some() {
                    self.note_cache_removal(record, false);
                }
            }
        }
        for record in idx.multi.drain(..) {
            if cache.remove(&record).is_some() {
                self.note_cache_removal(record, false);
            }
        }
    }

    pub(super) fn forget_stale_spans(&self) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let spans = self.spans.borrow();
        let mut idx = self.mirror_cache_index.borrow_mut();
        idx.spanned.retain(|&record| {
            let Some(c) = cache.get(&record) else {
                return false;
            };
            let stale = c
                .span
                .is_some_and(|(key, version)| spans.get(&key).is_none_or(|s| s.version != version));
            if stale {
                cache.remove(&record);
                self.note_cache_removal(record, false);
                false
            } else {
                true
            }
        });
    }

    pub(super) fn revalidate_memory_cache(
        &self,
        generation: u64,
        own_same: bool,
        bump_memory: bool,
        pool_touched: impl Fn(&(u64, u64)) -> bool,
    ) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let mut idx = self.mirror_cache_index.borrow_mut();
        revalidate_mem_dep(
            &mut *cache,
            &mut idx.mem_dep,
            generation,
            own_same,
            bump_memory,
            &pool_touched,
            |record| self.note_cache_removal(record, false),
        );
    }

    pub(super) fn purge_memory_cache(&self, generation: u64) {
        // Raise the floor first so floor-aware currency rejects every pre-generation stamp.
        self.mem_dep_floor.set(generation);
        #[cfg(target_os = "macos")]
        self.direct_typed_cache.borrow_mut().clear();
        for heap in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
            let mut g = heap.guest.borrow_mut();
            if g.has_promoted() {
                g.clear_promoted();
            }
        }
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let floor = self.mem_dep_floor.get();
        let mut idx = self.mirror_cache_index.borrow_mut();
        purge_mem_dep(&mut *cache, &mut idx.mem_dep, generation, floor, |record| {
            self.note_cache_removal(record, false);
        });
    }

    pub(super) fn cached_mirror(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        promote_typed: bool,
    ) -> Result<(), Miss> {
        if !self.cache_mirrors { return Err(Miss::Disabled); }
        if record[..4] != MirrorCacheMap::<B::Descriptor>::TAG_BYTES {
            return Err(Miss::Cold);
        }
        let mut cache = self.mirror_cache.borrow_mut();
        let Some(c) = cache.get_mut(&record) else {
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                return Err(self.mirror_misses.borrow().get(&record).copied().unwrap_or(Miss::Cold));
            }
            return Err(Miss::Cold);
        };
        if c.kind != heap.kind || !self.cached_entry_current(c, memory, epoch)
            || c.span.is_some_and(|(key, version)| {
                self.spans.borrow().get(&key).is_none_or(|s| s.version != version)
            })
        {
            self.note_cache_removal(record, false);
            cache.remove(&record);
            return Err(Miss::Stale);
        }
        self.observe_cached_record(c, record);
        let direct_typed = if let Some((entry, typed)) = c.typed.get()
            && (promote_typed || c.typed_raw_compat.get())
        {
            self.backend.write_descriptor(&heap.heap, index, entry);
            self.typed_views.set(self.typed_views.get() + u64::from(*typed));
            true
        } else {
            self.backend.write_descriptor(&heap.heap, index, &c.entry);
            false
        };
        if let Some(pages) = &*heap.addresses.borrow() {
            pages.write_at(8 * index, &c.address);
        }
        if let Some(pages) = &*heap.strides.borrow() {
            Self::write_stride_words(pages, index, c.stride, c.image_word);
        }
        if heap.kind == HeapKind::Sampler
            && let Some(pages) = &*heap.sampler_words.borrow()
        {
            pages.write_at(4 * index, &c.sampler_words);
        }
        let mut any_view = false;
        if let Some(span) = c.span {
            heap.spanned.borrow_mut().insert(index, span);
            any_view = true;
        }
        if let Some(title) = c.title {
            heap.title_views.borrow_mut().insert(index, title);
        } else if !heap.title_views.borrow().is_empty() {
            heap.title_views.borrow_mut().remove(&index);
        }
        if let Some(key) = c.twin_uav {
            heap.twin_uavs.borrow_mut().insert(index, key);
            any_view = true;
        }
        if let Some(key) = c.twin_srv {
            heap.twin_srvs.borrow_mut().insert(index, key);
            any_view = true;
        }
        if let Some(key) = c.depth_srv {
            heap.depth_srvs.borrow_mut().insert(index, key);
            any_view = true;
        }
        if any_view {
            heap.mark_slot_has_view(index);
        }
        let image_changed = c.image.is_some()
            || c.stamp.resources().is_some()
            || heap.shows_at(index).is_some()
            || heap
                .mirrored
                .borrow()
                .get(&index)
                .is_some_and(|s| s.resources().is_some());
        heap.shows(index, c.image);
        {
            let mut tp = heap.typed_pending.borrow_mut();
            if !direct_typed && (c.pending.0 || c.pending.1) {
                tp.set(index, c.pending.0, c.pending.1);
            } else if tp.has_slot_metadata(index) {
                tp.set(index, false, false);
            }
        }
        let mut st = (*c.stamp).clone();
        st.memory = memory;
        heap.mark_mirrored(index, st);
        if image_changed {
            self.bump_image_mirrored_ver();
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        Ok(())
    }

    pub(super) fn cache_mirror(&self, heap: &NativeHeap<B>, index: usize, stamp: &Rc<MirrorStamp>, view: &crate::descriptor::View) {
        if !self.cache_mirrors { return; }
        self.observe_cache_record(stamp.record);
        let pending = heap.typed_pending.borrow();
        let span = heap.spanned.borrow().get(&index).copied();
        let twin_uav = heap.twin_uavs.borrow().get(&index).copied();
        let twin_srv = heap.twin_srvs.borrow().get(&index).copied();
        let depth_srv = heap.depth_srvs.borrow().get(&index).copied();
        let c = Rc::new(CachedMirror {
            memory: Cell::new(stamp.memory),
            observed_frame: Cell::new(0),
            stamp: stamp.clone(),
            kind: heap.kind,
            entry: self.backend.capture_descriptor(&heap.heap, index),
            entry_words: self.backend.argument_words(&heap.heap, index),
            typed: std::cell::OnceCell::new(),
            typed_raw_compat: Cell::new(false),
            pending: (pending.contains(index), pending.is_explicit(index)),
            has_aux: span.is_some() || twin_uav.is_some() || twin_srv.is_some() || depth_srv.is_some(),
            span,
            title: heap.title_views.borrow().get(&index).copied(),
            image: heap.shown(index),
            twin_uav,
            twin_srv,
            depth_srv,
            stride: self.stride_word(Some(view)),
            image_word: self.image_word(view),
            address: self.address_words(Some(view)),
            sampler_words: Self::sampler_word_entry(Some(view)),
        });
        let mut cache = self.mirror_cache.borrow_mut();
        let mut idx = self.mirror_cache_index.borrow_mut();
        let replacing = cache.contains_key(&stamp.record);
        if !replacing && cache.len() >= self.mirror_cache_limit {
            #[cfg(target_os = "macos")]
            {
                let removed = evict_on_limit(&mut *cache, &mut *idx, self.mirror_cache_limit);
                if self.trace_mirrors {
                    frame_time::count(Metric::CacheEvictions, removed.len() as u64);
                    self.mirror_misses
                        .borrow_mut()
                        .extend(removed.into_iter().map(|r| (r, Miss::Evicted)));
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                evict_on_limit(&mut *cache, &mut *idx, self.mirror_cache_limit);
            }
        }
        c.observed_frame.set(cache.touch());
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            self.mirror_misses.borrow_mut().remove(&stamp.record);
        }
        idx.record_entry(stamp.record, &c, replacing);
        cache.insert(stamp.record, c);
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::maximum(Metric::CacheEntriesMax, cache.len() as u64); }
    }

    #[inline]
    pub(super) fn observe_cached_record(&self, c: &CachedMirror<B::Descriptor>, record: [u8; 12]) {
        let touch = match self.mirror_cache.try_borrow() {
            Ok(cache) => cache.touch(),
            Err(_) => {
                #[cfg(target_os = "macos")]
                {
                    crate::frame::current()
                }
                #[cfg(not(target_os = "macos"))]
                {
                    c.observed_frame.get().wrapping_add(1)
                }
            }
        };
        c.observed_frame.set(touch);
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            self.observe_cache_record(record);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = record;
    }

    pub(super) fn observe_cache_record(&self, record: [u8; 12]) {
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            let frame = crate::frame::current();
            let mut working = self.cache_working.borrow_mut();
            if working.0 != frame { working.0 = frame; working.1.clear(); }
            if working.1.insert(record) { frame_time::count(Metric::CacheWorking, 1); }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = record;
    }

    pub(super) fn note_cache_removal(&self, record: [u8; 12], keep: bool) {
        #[cfg(target_os = "macos")]
        if !keep && self.trace_mirrors { self.mirror_misses.borrow_mut().insert(record, Miss::Stale); }
        #[cfg(not(target_os = "macos"))]
        let _ = (record, keep);
    }

    pub(super) fn miss_counter(&self, reason: Miss, decoded: Option<&Decoded>, view: Option<&crate::descriptor::View>, nothing: Nothing) -> MissCounter {
        #[cfg(target_os = "macos")]
        let kind = self.trace_mirrors.then(|| match decoded {
            Some(Decoded::Buffer { addr: 0, .. }) => Metric::MissNull,
            Some(Decoded::Buffer { .. }) if matches!(view, Some(crate::descriptor::View::Constant(..))) => Metric::MissConstant,
            Some(Decoded::Buffer { .. }) if view.is_some_and(|v| typed_buffer(v, &self.resources.borrow()).is_some()) => Metric::MissTyped,
            Some(Decoded::Buffer { .. }) => Metric::MissBuffer,
            Some(Decoded::Image { .. }) => Metric::MissImage,
            Some(Decoded::Sampler { .. }) => Metric::MissSampler,
            None => nothing.metric(),
        });
        #[cfg(not(target_os = "macos"))]
        let _ = (view, nothing);
        MissCounter {
            reason: Cell::new(if reason == Miss::Cold && decoded.is_none() { Miss::Uncacheable } else { reason }),
            #[cfg(target_os = "macos")]
            kind,
        }
    }

    pub(super) fn cached_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        if !self.cache_mirrors { return false; }
        let cache = self.mirror_cache.borrow();
        let Some(c) = cache.get(&record) else { return false };
        if !self.cached_entry_current(c, memory, epoch) { return false; }
        let Some((entry, typed)) = c.typed.get() else { return false };
        c.observed_frame.set(cache.touch());
        self.backend.write_descriptor(&heap.heap, index, entry);
        self.typed_views.set(self.typed_views.get() + u64::from(*typed));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        true
    }

    pub(super) fn cache_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], typed: bool) {
        if self.cache_mirrors
            && let Some(c) = self.mirror_cache.borrow().get(&record)
            && c.typed.get().is_none()
        {
            let raw_compat = if typed
                && let Some(raw_w) = c.entry_words
                && let Some(typed_w) = self.backend.argument_words(&heap.heap, index)
            {
                raw_w[1] == 0
                    && (typed_w[2] >> 32) == 0
                    && typed_w[0] == raw_w[0]
                    && typed_w[2] == raw_w[2]
            } else {
                false
            };
            c.typed_raw_compat.set(raw_compat);
            let _ = c.typed.set((self.backend.capture_descriptor(&heap.heap, index), typed));
        }
    }

    /// Four console GFX10 sampler words (`SQ_IMG_SAMP_WORD0..3`) for `view`, or zeros for any
    /// empty or non-sampler slot.
    pub(super) fn sampler_word_entry(view: Option<&crate::descriptor::View>) -> [u32; 4] {
        use crate::descriptor::View;
        match view {
            Some(View::ConsoleSampler(w)) => {
                crate::sampler::encode_gfx10_words(&crate::sampler::console_fields(w))
            }
            Some(View::Sampler(w)) => {
                crate::sampler::encode_gfx10_words(&crate::sampler::d3d12_fields(w))
            }
            _ => [0; 4],
        }
    }

    /// Shared zeroed 32 KiB companion sampler-words table for shaders executed without a bound
    /// sampler heap.
    fn empty_sampler_words(&self) -> Result<Rc<super::addr::Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if c.sampler_words.is_none() {
            let bytes = (baremetal_shader::emit::HEAP_SAMPLERS as usize) * 16;
            c.sampler_words = Some(Rc::new(super::addr::Pages::new(&self.backend, bytes)?));
        }
        Ok(c.sampler_words.clone().expect("made above"))
    }

    /// The companion sampler-words table of sampler `heap` (the translator's root SRV `t3` in
    /// `MEMORY_SPACE`, four dwords per sampler-heap slot, 32 KiB for `HEAP_SAMPLERS` entries).
    /// Lazily allocated on first use from current heap records and kept current by mirroring.
    fn sampler_words(&self, heap: &NativeHeap<B>) -> Result<Rc<super::addr::Pages<B>>, String> {
        if let Some(made) = &*heap.sampler_words.borrow() {
            return Ok(made.clone());
        }
        let count = (baremetal_shader::emit::HEAP_SAMPLERS as usize).max(heap.count);
        let pages = Rc::new(super::addr::Pages::new(&self.backend, count * 16)?);
        self.each_view(heap, |index, view| {
            pages.write_at(4 * index, &Self::sampler_word_entry(Some(view)));
        });
        *heap.sampler_words.borrow_mut() = Some(pages.clone());
        Ok(pages)
    }

    /// What a shader that reads samplers' console words as data is given after the view addresses:
    /// the companion sampler-words table of the bound sampler heap (or a zeroed 32 KiB fallback
    /// when no sampler heap is bound).
    pub(super) fn sampler_word_args(
        &self,
        heap: Option<&Rc<NativeHeap<B>>>,
        p: &mut super::Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        cache: Option<&mut super::SubArgCache<B>>,
    ) -> Result<(), String> {
        let heap_ptr = heap.map(Rc::as_ptr).unwrap_or(std::ptr::null());
        if let Some(c) = cache.as_ref()
            && let Some((ptr, buf, gpu)) = &c.sampler_words
            && *ptr == heap_ptr
        {
            bufs.push(buf.clone());
            p.root = std::mem::take(&mut p.root).address(*gpu);
            return Ok(());
        }
        let table = match heap {
            Some(h) => self.sampler_words(h)?,
            None => self.empty_sampler_words()?,
        };
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        if let Some(c) = cache {
            c.sampler_words = Some((heap_ptr, table.buf.clone(), gpu));
        }
        Ok(())
    }
}

#[cfg(test)]
mod mirror_cache_map_tests {
    use super::*;

    fn dummy_entry(record: [u8; 12], tag: u32) -> Rc<CachedMirror<u32>> {
        Rc::new(CachedMirror {
            stamp: Rc::new(MirrorStamp::new(record, 1, 1, false, true, false, None)),
            memory: Cell::new(1),
            observed_frame: Cell::new(u64::MAX),
            kind: HeapKind::Resource,
            entry: tag,
            entry_words: None,
            typed: std::cell::OnceCell::new(),
            typed_raw_compat: Cell::new(false),
            pending: (false, false),
            has_aux: false,
            span: None,
            title: None,
            image: None,
            twin_uav: None,
            twin_srv: None,
            depth_srv: None,
            stride: 0,
            image_word: 0,
            address: [0; 8],
            sampler_words: [0; 4],
        })
    }

    #[test]
    fn direct_index_handles_dense_views_gen_collisions_sentinels_and_clear() {
        let mut map = MirrorCacheMap::<u32>::default();
        let r1 = MirrorCacheMap::<u32>::make_record(42, 1);
        let r1_gen2 = MirrorCacheMap::<u32>::make_record(42, 2);
        let sentinel = MirrorCacheMap::<u32>::make_record(0xFFFF_FFFD, 1);
        let foreign = [0xAA; 12];

        assert!(map.is_empty());
        map.insert(r1, dummy_entry(r1, 10));
        map.insert(sentinel, dummy_entry(sentinel, 20));
        map.insert(foreign, dummy_entry(foreign, 30));
        assert_eq!(map.len(), 3);
        assert_eq!(map.get(&r1).unwrap().entry, 10);
        assert_eq!(map.get(&sentinel).unwrap().entry, 20);
        assert_eq!(map.get(&foreign).unwrap().entry, 30);

        // Generation collision on same view_index keeps both live without losing older entry.
        map.insert(r1_gen2, dummy_entry(r1_gen2, 11));
        assert_eq!(map.len(), 4);
        assert_eq!(map.get(&r1).unwrap().entry, 10);
        assert_eq!(map.get(&r1_gen2).unwrap().entry, 11);

        // Repeated remove + re-insert on the same index must not grow `live_direct`.
        let live_before = map.live_direct.len();
        for g in 3..10u32 {
            let rec = MirrorCacheMap::<u32>::make_record(42, g);
            assert!(map.remove(&MirrorCacheMap::<u32>::make_record(42, g - 1)).is_some());
            map.insert(rec, dummy_entry(rec, g));
        }
        assert_eq!(map.live_direct.len(), live_before);
        assert_eq!(map.len(), 4);

        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert!(map.get(&r1).is_none());
        assert!(map.get(&sentinel).is_none());
    }

    fn entry_with_span(
        record: [u8; 12],
        addr: usize,
        len: usize,
        memory: u64,
    ) -> Rc<CachedMirror<u32>> {
        Rc::new(CachedMirror {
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
            entry: 0,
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
        })
    }

    #[test]
    fn revalidate_mem_dep_keeps_untouched_evicts_touched_no_dup_dead_keys() {
        let mut cache = MirrorCacheMap::<u32>::default();
        let mut idx = MirrorCacheIndex::default();

        let r_keep = MirrorCacheMap::<u32>::make_record(10, 1);
        let r_drop = MirrorCacheMap::<u32>::make_record(20, 1);
        let e_keep = entry_with_span(r_keep, 0x1000, 0x100, 1);
        let e_drop = entry_with_span(r_drop, 0x2000, 0x100, 1);

        idx.record_entry(r_keep, &e_keep, false);
        cache.insert(r_keep, e_keep);
        idx.record_entry(r_drop, &e_drop, false);
        cache.insert(r_drop, e_drop);

        // Re-cache the kept record: mem_dep must not grow a duplicate row.
        let e_keep2 = entry_with_span(r_keep, 0x1000, 0x100, 1);
        idx.record_entry(r_keep, &e_keep2, true);
        cache.insert(r_keep, e_keep2);
        assert_eq!(
            idx.mem_dep.iter().filter(|e| e.record == r_keep).count(),
            1
        );
        assert_eq!(idx.mem_dep.len(), 2);

        let touched = |&(addr, _): &(u64, u64)| addr == 0x2000;
        // Selective remap (`bump_memory = false`): evicts touched range without rewriting surviving `c.memory`.
        revalidate_mem_dep(&mut cache, &mut idx.mem_dep, 2, true, false, &touched, |_| {});

        assert_eq!(cache.get(&r_keep).unwrap().memory.get(), 1);
        assert!(cache.get(&r_drop).is_none());
        assert_eq!(idx.mem_dep.len(), 1);
        assert_eq!(idx.mem_dep[0].record, r_keep);

        // Stale dead key left in mem_dep is compacted away without revive; `bump_memory = true` advances `c.memory`.
        idx.mem_dep.push(MemDepEntry {
            record: r_drop,
            direct_idx: 20,
            range: Some((0x2000, 0x100)),
        });
        revalidate_mem_dep(&mut cache, &mut idx.mem_dep, 2, true, true, &touched, |_| {});
        assert_eq!(cache.get(&r_keep).unwrap().memory.get(), 2);
        assert_eq!(idx.mem_dep.len(), 1);
        assert_eq!(idx.mem_dep[0].record, r_keep);
        assert!(cache.get(&r_drop).is_none());
    }

    fn insert_with_limit(
        cache: &mut MirrorCacheMap<u32>,
        idx: &mut MirrorCacheIndex,
        record: [u8; 12],
        value: Rc<CachedMirror<u32>>,
        limit: usize,
    ) {
        let replacing = cache.contains_key(&record);
        if !replacing && cache.len() >= limit {
            evict_on_limit(cache, idx, limit);
        }
        value.observed_frame.set(cache.touch());
        idx.record_entry(record, &value, replacing);
        cache.insert(record, value);
    }

    fn index_consistent(cache: &MirrorCacheMap<u32>, idx: &MirrorCacheIndex) {
        for e in &idx.mem_dep {
            assert!(cache.get(&e.record).is_some(), "stale mem_dep {:?}", e.record);
        }
        for r in &idx.multi {
            assert!(cache.get(r).is_some(), "stale multi {:?}", r);
        }
        for r in &idx.spanned {
            assert!(cache.get(r).is_some(), "stale spanned {:?}", r);
        }
        for recs in idx.by_res.values() {
            for r in recs {
                assert!(cache.get(r).is_some(), "stale by_res {:?}", r);
            }
        }
    }

    #[test]
    fn limit_eviction_keeps_hot_drops_cold_and_index_stays_consistent() {
        let mut cache = MirrorCacheMap::<u32>::default();
        let mut idx = MirrorCacheIndex::default();
        const LIMIT: usize = 16;

        for i in 0..LIMIT as u32 {
            let r = MirrorCacheMap::<u32>::make_record(i, 1);
            let e = entry_with_span(r, 0x1000 + i as usize * 0x100, 0x100, 1);
            insert_with_limit(&mut cache, &mut idx, r, e, LIMIT);
        }
        assert_eq!(cache.len(), LIMIT);
        assert_eq!(idx.mem_dep.len(), LIMIT);

        for i in 0..8u32 {
            cache
                .get(&MirrorCacheMap::<u32>::make_record(i, 1))
                .unwrap()
                .observed_frame
                .set(1);
        }
        for i in 8..16u32 {
            cache
                .get(&MirrorCacheMap::<u32>::make_record(i, 1))
                .unwrap()
                .observed_frame
                .set(100);
        }
        cache.touch_gen.set(100);

        let extra = MirrorCacheMap::<u32>::make_record(99, 1);
        let e_extra = entry_with_span(extra, 0x9000, 0x100, 1);
        insert_with_limit(&mut cache, &mut idx, extra, e_extra, LIMIT);

        for i in 0..8u32 {
            assert!(
                cache
                    .get(&MirrorCacheMap::<u32>::make_record(i, 1))
                    .is_none(),
                "cold entry {i} should be evicted"
            );
        }
        for i in 8..16u32 {
            assert!(
                cache
                    .get(&MirrorCacheMap::<u32>::make_record(i, 1))
                    .is_some(),
                "hot entry {i} should survive"
            );
        }
        assert!(cache.get(&extra).is_some());
        assert_eq!(cache.len(), 9);
        index_consistent(&cache, &idx);
        assert_eq!(idx.mem_dep.len(), cache.len());
        assert_eq!(idx.spanned.len(), cache.len());
    }

    #[test]
    fn fast_12byte_key_hash_lookup_update_eviction_collision_free() {
        let mut cache = MirrorCacheMap::<u32>::default();
        let mut idx = MirrorCacheIndex::default();
        const LIMIT: usize = 14;

        // Mix direct VIEW keys, generation collisions, sentinel, and foreign-tag overflow keys.
        let mut keys = Vec::new();
        for i in 0..8u32 {
            keys.push(MirrorCacheMap::<u32>::make_record(i, 1));
        }
        keys.push(MirrorCacheMap::<u32>::make_record(0, 2)); // gen collision -> overflow
        keys.push(MirrorCacheMap::<u32>::make_record(0xFFFF_FFFD, 1)); // sentinel
        for i in 0..4u32 {
            let mut foreign = [0xAAu8; 12];
            foreign[8..12].copy_from_slice(&i.to_ne_bytes());
            keys.push(foreign);
        }
        assert_eq!(keys.len(), LIMIT);

        // Distinct keys must not share hash_key (collision-free for this set).
        let mut seen = baremetal_core::fast_hash::HashSet::default();
        for k in &keys {
            assert!(seen.insert(hash_key(k)), "hash_key collision on {k:?}");
        }

        for (tag, &r) in keys.iter().enumerate() {
            let e = dummy_entry(r, tag as u32);
            insert_with_limit(&mut cache, &mut idx, r, e, LIMIT);
        }
        assert_eq!(cache.len(), keys.len());
        for (tag, &r) in keys.iter().enumerate() {
            assert_eq!(cache.get(&r).unwrap().entry, tag as u32);
        }

        // In-place update via get_mut + re-insert must keep identity.
        let upd = keys[0];
        cache.get_mut(&upd).unwrap().observed_frame.set(1);
        let e2 = dummy_entry(upd, 999);
        insert_with_limit(&mut cache, &mut idx, upd, e2, LIMIT);
        assert_eq!(cache.get(&upd).unwrap().entry, 999);
        assert_eq!(cache.len(), keys.len());

        // Hot-preserving partial eviction (same policy as CACHE_LIMIT=32768).
        for &r in &keys {
            cache.get(&r).unwrap().observed_frame.set(1);
        }
        for &r in &keys[8..] {
            cache.get(&r).unwrap().observed_frame.set(100);
        }
        cache.touch_gen.set(100);
        let extra = [0xBBu8; 12];
        insert_with_limit(&mut cache, &mut idx, extra, dummy_entry(extra, 42), LIMIT);
        for &r in &keys[..8] {
            assert!(cache.get(&r).is_none(), "cold key should evict");
        }
        for &r in &keys[8..] {
            assert!(cache.get(&r).is_some(), "hot key should survive");
        }
        assert!(cache.get(&extra).is_some());
        index_consistent(&cache, &idx);
        assert_eq!(CACHE_LIMIT, 32768);
    }

    #[test]
    fn direct_index_covers_outdoor_500k_views_without_overflow_spill() {
        let mut map = MirrorCacheMap::<u32>::default();
        let high = MirrorCacheMap::<u32>::make_record(508_605, 7);
        map.insert(high, dummy_entry(high, 508));
        assert_eq!(map.overflow.len(), 0, "508,605 must stay in O(1) direct table");
        assert_eq!(map.direct_len, 1);
        assert_eq!(map.get(&high).unwrap().entry, 508);
    }

    #[test]
    fn evict_on_limit_never_wipes_hot_working_set_when_all_entries_recently_touched() {
        let mut cache = MirrorCacheMap::<u32>::default();
        let mut idx = MirrorCacheIndex::default();
        const LIMIT: usize = 32;
        for i in 0..LIMIT as u32 {
            let r = MirrorCacheMap::<u32>::make_record(i, 1);
            let e = entry_with_span(r, 0x1000 + i as usize * 0x100, 0x100, 1);
            insert_with_limit(&mut cache, &mut idx, r, e, LIMIT);
        }
        // Touch every entry within [90..100] so the fast `cutoff = 100 - 16 = 84` finds 0 victims.
        // Previously this triggered a full cache wipe; now it must deterministically evict only
        // the coldest 25% (8 entries) and keep the hottest 24 entries alive.
        for i in 0..LIMIT as u32 {
            let r = MirrorCacheMap::<u32>::make_record(i, 1);
            cache.get(&r).unwrap().observed_frame.set(90 + (i as u64 / 4));
        }
        cache.touch_gen.set(100);
        let extra = MirrorCacheMap::<u32>::make_record(999, 1);
        insert_with_limit(
            &mut cache,
            &mut idx,
            extra,
            entry_with_span(extra, 0x9000, 0x100, 1),
            LIMIT,
        );
        assert_eq!(
            cache.len(),
            LIMIT - (LIMIT / 4) + 1,
            "must evict coldest 25% instead of wiping the whole cache"
        );
        for i in 0..8u32 {
            assert!(
                cache.get(&MirrorCacheMap::<u32>::make_record(i, 1)).is_none(),
                "coldest entry {i} should be evicted"
            );
        }
        for i in 8..LIMIT as u32 {
            assert!(
                cache.get(&MirrorCacheMap::<u32>::make_record(i, 1)).is_some(),
                "hot entry {i} must survive partial eviction"
            );
        }
        index_consistent(&cache, &idx);
    }

    #[test]
    fn replacing_entry_does_not_duplicate_index_lists() {
        let mut cache = MirrorCacheMap::<u32>::default();
        let mut idx = MirrorCacheIndex::default();
        let r = MirrorCacheMap::<u32>::make_record(7, 1);
        for _ in 0..5 {
            let e = entry_with_span(r, 0x4000, 0x100, 1);
            insert_with_limit(&mut cache, &mut idx, r, e, 32);
        }
        assert_eq!(idx.spanned.len(), 1);
        assert_eq!(idx.mem_dep.len(), 1);
        assert_eq!(idx.by_res.get(&1).map(Vec::len), Some(1));
    }

    #[test]
    fn direct_vacant_miss_skips_overflow_while_removed_slot_keeps_collision_reachable() {
        let mut map = MirrorCacheMap::<u32>::default();
        let r_old = MirrorCacheMap::<u32>::make_record(42, 1);
        let r_new = MirrorCacheMap::<u32>::make_record(42, 2);
        let r_vacant = MirrorCacheMap::<u32>::make_record(99, 1);
        let r_oob = MirrorCacheMap::<u32>::make_record(500_000, 1);

        map.insert(r_old, dummy_entry(r_old, 1));
        map.insert(r_new, dummy_entry(r_new, 2)); // moves r_old to overflow
        assert!(!map.overflow.is_empty());

        // Vacant / out-of-bounds direct indices return None cleanly even with non-empty overflow.
        assert!(map.get(&r_vacant).is_none());
        assert!(map.get_mut(&r_vacant).is_none());
        assert!(map.remove(&r_vacant).is_none());
        assert!(map.get(&r_oob).is_none());

        // Removing r_new leaves DirectSlot::Removed, keeping r_old reachable in overflow.
        assert_eq!(map.remove(&r_new).unwrap().entry, 2);
        assert_eq!(map.get(&r_old).unwrap().entry, 1);
        assert_eq!(map.get_mut(&r_old).unwrap().entry, 1);
        assert_eq!(map.remove(&r_old).unwrap().entry, 1);
        assert!(map.is_empty());
    }

    #[test]
    fn non_direct_empty_overflow_and_non_view_tag_fast_exits() {
        let mut map = MirrorCacheMap::<u32>::default();
        let foreign = [0xDEu8; 12];
        let sentinel = MirrorCacheMap::<u32>::make_record(0xFFFF_FFFD, 1);
        let direct = MirrorCacheMap::<u32>::make_record(7, 1);

        // Empty overflow fast-exit for non-direct keys.
        map.insert(direct, dummy_entry(direct, 1));
        assert!(map.overflow.is_empty());
        assert!(map.get(&foreign).is_none());
        assert!(map.get_mut(&foreign).is_none());
        assert!(map.remove(&foreign).is_none());
        assert!(map.get(&sentinel).is_none());
        assert!(map.get_mut(&sentinel).is_none());
        assert!(map.remove(&sentinel).is_none());

        // Once overflow is populated, non-direct keys are still found and removable.
        map.insert(sentinel, dummy_entry(sentinel, 2));
        assert_eq!(map.get(&sentinel).unwrap().entry, 2);
        assert_eq!(map.get_mut(&sentinel).unwrap().entry, 2);
        assert_eq!(map.remove(&sentinel).unwrap().entry, 2);
        assert!(map.overflow.is_empty());
        assert!(map.get(&sentinel).is_none());

        // cached_mirror fast-exits non-VIEW_TAG records and skips mirror_misses when !trace_mirrors.
        #[cfg(target_os = "macos")]
        {
            let mut h = NativeHost::new(super::super::mirror_tests::Recording::default());
            h.cache_mirrors = true;
            h.trace_mirrors = false;
            let records = [0u32; 8];
            let start = records.as_ptr() as u64;
            let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
            let view_rec = MirrorCacheMap::<u32>::make_record(123, 9);
            h.mirror_misses.borrow_mut().insert(foreign, Miss::Stale);
            h.mirror_misses.borrow_mut().insert(view_rec, Miss::Evicted);
            assert_eq!(h.cached_mirror(&heap, 0, foreign, 1, 1, false), Err(Miss::Cold));
            assert_eq!(
                h.cached_mirror(&heap, 0, view_rec, 1, 1, false),
                Err(Miss::Cold),
                "!trace_mirrors must skip mirror_misses lookup"
            );
            h.trace_mirrors = true;
            assert_eq!(h.cached_mirror(&heap, 0, foreign, 1, 1, false), Err(Miss::Cold));
            assert_eq!(
                h.cached_mirror(&heap, 0, view_rec, 1, 1, false),
                Err(Miss::Evicted),
                "trace_mirrors=true still reports mirror_misses reason for VIEW_TAG records"
            );
        }
    }
}
