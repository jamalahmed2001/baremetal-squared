//! A command list on the native host: the calls a title makes on its list (`SetPipelineState`,
//! `SetComputeRoot*`, `Dispatch`, `CopyBufferRegion`, `ClearRenderTargetView`, `DrawInstanced`, ...)
//! recorded as they arrive and turned into backend passes at submission ([`super::host::NativeHost::execute`]).
//!
//! Title addresses are kept as addresses: they resolve to GPU buffers when the list is submitted, by
//! which time the pool observer has told us about every mapping the title made.

use std::collections::BTreeMap;
use std::rc::Rc;
use baremetal_backend::backend::{RootArgs, RootLayout, RootParam};
use baremetal_backend::resources::{
    ClearRect, DrawCall, DrawState, GraphicsBackend, HeapKind, Topology, Viewport,
};

/// `(record, pool_generation, resources_epoch)` of a heap entry whose mirror attempt has not completed yet.
type PendingMirror = ([u8; 12], u64, u64);

pub type MirrorStamps = super::entries::Entries<super::host::MirrorStamp>;
use super::entries::Entries;

/// Inline decoded typed-buffer view metadata stored alongside a pending bit so
/// `materialize_typed_buffers` can promote the slot without re-locking `VIEWS`.
pub(super) type TypedSpec = (u64, u32, baremetal_backend::resources::Format, bool);

/// Per-entry bitsets of buffer views written by `NativeHost::mirror` that have not yet materialized
/// a backend `texture_buffer` view (`typed`: all typed and 4-, 8-, or 16-byte structured views;
/// `explicit`: `stride == 0` typed views). Two bits per entry (~10 KiB for a 40,000-entry heap).
#[derive(Default)]
pub struct PendingTyped {
    typed: Vec<u64>,
    typed_count: usize,
    explicit: Vec<u64>,
    explicit_count: usize,
    /// Inline `(record, (addr, size, format, writable))` cached at mirror time to avoid
    /// `view_records()` lock churn during `materialize_typed_buffers`.
    meta: baremetal_core::fast_hash::HashMap<usize, ([u8; 12], TypedSpec)>,
    /// The batch leaves typed candidates ordered even after their pending bits are drained.
    /// Stored as a 1-bit-per-slot bitset (mirroring `typed`/`explicit`) so `has_slot_metadata`
    /// is a single L1D bit test instead of a `BTreeSet` lookup on every `Quick::Cached` entry.
    batch_ordered: Option<Vec<u64>>,
    batch_ordered_count: usize,
}

impl PendingTyped {
    pub(super) fn new(track_batch: bool) -> Self {
        Self { batch_ordered: track_batch.then(Vec::new), ..Self::default() }
    }

    pub(super) fn batch_ordered_into(&self, range: std::ops::Range<usize>, out: &mut Vec<usize>) {
        if self.batch_ordered_count == 0 {
            return;
        }
        let Some(bits) = &self.batch_ordered else {
            return;
        };
        let end = range.end.min(bits.len() * 64);
        if range.start >= end {
            return;
        }
        let (first_w, last_w) = (range.start >> 6, (end - 1) >> 6);
        for w in first_w..=last_w {
            let lo = if w == first_w { range.start & 63 } else { 0 };
            let hi = if w == last_w { ((end - 1) & 63) + 1 } else { 64 };
            let hi_mask = if hi == 64 { u64::MAX } else { (1u64 << hi) - 1 };
            let mask = hi_mask & !((1u64 << lo) - 1);
            let mut word = bits[w] & mask;
            while word != 0 {
                let b = word.trailing_zeros() as usize;
                word &= word - 1;
                out.push(w * 64 + b);
            }
        }
    }

    pub fn set(&mut self, index: usize, is_typed: bool, is_explicit: bool) {
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        if let Some(slots) = &mut self.batch_ordered {
            if is_typed {
                if word >= slots.len() {
                    slots.resize(word + 1, 0);
                }
                if (slots[word] & bit) == 0 {
                    slots[word] |= bit;
                    self.batch_ordered_count += 1;
                }
            } else if word < slots.len() && (slots[word] & bit) != 0 {
                slots[word] &= !bit;
                self.batch_ordered_count -= 1;
            }
        }
        if !self.meta.is_empty() {
            self.meta.remove(&index);
        }
        if !is_typed && word >= self.typed.len() {
            return;
        }
        if word >= self.typed.len() {
            self.typed.resize(word + 1, 0);
            self.explicit.resize(word + 1, 0);
        }
        let was_typed = (self.typed[word] & bit) != 0;
        if is_typed && !was_typed {
            self.typed[word] |= bit;
            self.typed_count += 1;
        } else if !is_typed && was_typed {
            self.typed[word] &= !bit;
            self.typed_count -= 1;
        }
        let was_explicit = (self.explicit[word] & bit) != 0;
        let now_explicit = is_typed && is_explicit;
        if now_explicit && !was_explicit {
            self.explicit[word] |= bit;
            self.explicit_count += 1;
        } else if !now_explicit && was_explicit {
            self.explicit[word] &= !bit;
            self.explicit_count -= 1;
        }
    }

    pub(super) fn set_with_meta(
        &mut self,
        index: usize,
        record: [u8; 12],
        spec: TypedSpec,
        is_explicit: bool,
    ) {
        self.set(index, true, is_explicit);
        self.meta.insert(index, (record, spec));
    }

    pub(super) fn take_meta(&mut self, index: usize) -> Option<([u8; 12], TypedSpec)> {
        if self.meta.is_empty() {
            return None;
        }
        self.meta.remove(&index)
    }

    pub fn is_empty(&self) -> bool {
        self.typed_count == 0
    }

    #[inline]
    pub(super) fn has_any_metadata(&self) -> bool {
        self.typed_count != 0 || self.batch_ordered_count != 0
    }

    /// O(words) bitset probe: any pending typed bit in `range`?
    #[inline]
    pub(super) fn has_any_in_range(&self, range: std::ops::Range<usize>) -> bool {
        if self.typed_count == 0 {
            return false;
        }
        let end = range.end.min(self.typed.len() * 64);
        if range.start >= end {
            return false;
        }
        let (first_w, last_w) = (range.start >> 6, (end - 1) >> 6);
        for w in first_w..=last_w {
            let lo = if w == first_w { range.start & 63 } else { 0 };
            let hi = if w == last_w { ((end - 1) & 63) + 1 } else { 64 };
            let hi_mask = if hi == 64 { u64::MAX } else { (1u64 << hi) - 1 };
            let mask = hi_mask & !((1u64 << lo) - 1);
            if self.typed[w] & mask != 0 {
                return true;
            }
        }
        false
    }

    /// O(1) bitset probe: any pending typed bit at `start + o` where `o < 64`,
    /// `(mask >> o) & 1 != 0`, and `start + o < end`. Read-only mirror of [`Self::drain_mask`].
    #[inline]
    pub(super) fn has_any_in_mask(&self, start: usize, end: usize, mut mask: u64) -> bool {
        if self.typed_count == 0 || mask == 0 {
            return false;
        }
        let end = end.min(self.typed.len() * 64);
        if start >= end {
            return false;
        }
        let span = end - start;
        if span < 64 {
            mask &= (1u64 << span) - 1;
            if mask == 0 {
                return false;
            }
        }
        let w = start >> 6;
        let shift = start & 63;
        if (self.typed[w] & (mask << shift)) != 0 {
            return true;
        }
        if shift != 0 {
            let hi_mask = mask >> (64 - shift);
            if hi_mask != 0 && w + 1 < self.typed.len() && (self.typed[w + 1] & hi_mask) != 0 {
                return true;
            }
        }
        false
    }

    /// Clears and returns whether `index` had a pending typed bit (`typed` and `explicit` cleared;
    /// `batch_ordered` untouched, matching [`Self::drain_mask`] / [`Self::drain_range`]).
    #[inline]
    pub(super) fn take_slot(&mut self, index: usize) -> bool {
        if self.typed_count == 0 {
            return false;
        }
        let word = index >> 6;
        if word >= self.typed.len() {
            return false;
        }
        let bit = 1u64 << (index & 63);
        if (self.typed[word] & bit) == 0 {
            return false;
        }
        self.typed[word] &= !bit;
        self.typed_count -= 1;
        if (self.explicit[word] & bit) != 0 {
            self.explicit[word] &= !bit;
            self.explicit_count -= 1;
        }
        true
    }

    pub fn contains(&self, index: usize) -> bool {
        self.typed
            .get(index >> 6)
            .is_some_and(|w| (w >> (index & 63)) & 1 != 0)
    }

    pub fn count(&self) -> usize {
        self.typed_count
    }

    pub fn is_explicit(&self, index: usize) -> bool {
        self.explicit.get(index >> 6).is_some_and(|w| (w >> (index & 63)) & 1 != 0)
    }

    pub fn has_explicit(&self) -> bool {
        self.explicit_count > 0
    }

    #[inline]
    pub(super) fn has_slot_metadata(&self, index: usize) -> bool {
        self.contains(index)
            || self.is_explicit(index)
            || (self.batch_ordered_count != 0
                && self
                    .batch_ordered
                    .as_ref()
                    .and_then(|slots| slots.get(index >> 6))
                    .is_some_and(|w| (w >> (index & 63)) & 1 != 0))
    }

    fn drain_word_mask(&mut self, w: usize, mask: u64, out: &mut Vec<usize>) {
        let mut bits = self.typed[w] & mask;
        if bits == 0 {
            return;
        }
        self.typed[w] &= !mask;
        self.typed_count -= bits.count_ones() as usize;
        let ex = self.explicit[w] & mask;
        if ex != 0 {
            self.explicit[w] &= !mask;
            self.explicit_count -= ex.count_ones() as usize;
        }
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out.push(w * 64 + b);
        }
    }

    pub fn drain_range(&mut self, start: usize, end: usize, out: &mut Vec<usize>) {
        if self.typed_count == 0 {
            return;
        }
        let end = end.min(self.typed.len() * 64);
        if start >= end {
            return;
        }
        let (first_w, last_w) = (start >> 6, (end - 1) >> 6);
        for w in first_w..=last_w {
            let lo = if w == first_w { start & 63 } else { 0 };
            let hi = if w == last_w { ((end - 1) & 63) + 1 } else { 64 };
            let hi_mask = if hi == 64 { u64::MAX } else { (1u64 << hi) - 1 };
            let mask = hi_mask & !((1u64 << lo) - 1);
            self.drain_word_mask(w, mask, out);
        }
    }

    /// Drains pending typed-buffer slots `start + o` where `o < 64`, `(mask >> o) & 1 != 0`, and
    /// `start + o < end`.
    pub fn drain_mask(&mut self, start: usize, end: usize, mut mask: u64, out: &mut Vec<usize>) {
        if self.typed_count == 0 || mask == 0 {
            return;
        }
        let end = end.min(self.typed.len() * 64);
        if start >= end {
            return;
        }
        let span = end - start;
        if span < 64 {
            mask &= (1u64 << span) - 1;
            if mask == 0 {
                return;
            }
        }
        let w = start >> 6;
        let shift = start & 63;
        self.drain_word_mask(w, mask << shift, out);
        if shift != 0 {
            let hi_mask = mask >> (64 - shift);
            if hi_mask != 0 && w + 1 < self.typed.len() {
                self.drain_word_mask(w + 1, hi_mask, out);
            }
        }
    }

    pub fn drain_explicit(&mut self, out: &mut Vec<usize>) {
        if self.explicit_count == 0 {
            return;
        }
        self.explicit_count = 0;
        for (w, slot) in self.explicit.iter_mut().enumerate() {
            let mut bits = std::mem::take(slot);
            if bits == 0 {
                continue;
            }
            let cleared = self.typed[w] & bits;
            self.typed[w] &= !bits;
            self.typed_count -= cleared.count_ones() as usize;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(w * 64 + b);
            }
        }
    }
}

/// Immutable, thread-safe metadata for a [`NativeHeap`] shared via `Arc` across worker threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapMeta {
    pub kind: HeapKind,
    pub start: u64,
    pub end: u64,
    pub step: u64,
    pub count: usize,
}

impl HeapMeta {
    pub fn new(kind: HeapKind, start: u64, count: usize) -> Self {
        let step: u64 = if kind == HeapKind::Sampler { 16 } else { 32 };
        let end = start.saturating_add(step.saturating_mul(count as u64));
        Self { kind, start, end, step, count }
    }
}

/// A heap the title wrote views into: `start` is its descriptor memory (title addresses).
pub struct NativeHeap<B: GraphicsBackend> {
    pub heap: B::Heap,
    pub kind: HeapKind,
    pub start: u64,
    pub count: usize,
    /// Read-only heap bounds shared via `Arc` for lock-free worker-thread lookup.
    pub meta: std::sync::Arc<HeapMeta>,
    /// View pairs of the pool-offset contract ([`super::addr`]) written into the heap's reserved
    /// entries so far, and the pairs' epoch they were written in.
    pub pairs: std::cell::Cell<(u64, usize)>,
    pub(super) guest: std::cell::RefCell<super::host::GuestHeap>,
    /// The page table built for this heap (its view indices are the heap's own) and the pool-table
    /// generation it is current for.
    pub table: std::cell::RefCell<Option<(u64, Rc<super::addr::Pages<B>>)>>,
    /// Incremental 32 KiB L2 page-table cache and triple-buffered reusable GPU buffer ring (W2-01).
    pub(super) page_table: std::cell::RefCell<super::host::HeapPageTable<B>>,
    /// The view-stride table (the translator's root SRV `t255`: a dword an entry, see
    /// `NativeHost::view_strides`), made the first time a shader needs it and kept current by
    /// every mirrored write after that.
    pub strides: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// The view addresses (the translator's root SRV `t1` of the memory space: four dwords an
    /// entry, see `NativeHost::view_addresses`), made the first time a shader reads them and kept
    /// current by every mirrored write after that.
    pub addresses: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// The sampler words (the translator's root SRV `t3` of the memory space: four dwords an
    /// entry, see `NativeHost::sampler_words`), made the first time a shader reads them and kept
    /// current by every mirrored write after that.
    pub sampler_words: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// Successful mirrors, including the mappings/resource identities they resolved against.
    pub mirrored: std::cell::RefCell<MirrorStamps>,
    /// Entries whose last mirror attempt could not complete yet, keyed by `(record, pool_gen, res_gen)`
    /// so unchanged entries are retried only once the pool table or registered resources change.
    pub pending_mirror: std::cell::RefCell<Entries<PendingMirror>>,
    pub images: std::cell::RefCell<Shown>,
    /// The entries that show a host-memory buffer (`NativeHost::own_buffer`), by buffer key.
    pub own_buffers: std::cell::RefCell<OwnShown>,
    /// The entries that show a buffer view through a span buffer (`NativeHost::span`): which
    /// span, and which of its buffers. Written again when the title maps the range differently.
    pub spanned: std::cell::RefCell<SpannedEntries>,
    /// The entries given the null view because their buffer view's memory was not mapped, with
    /// the view's range: tried again when the pool table changes over that range
    /// (`NativeHost::refresh_spans`).
    pub unmapped: std::cell::RefCell<std::collections::BTreeMap<usize, (u64, u64)>>,
    /// The entries that show a plane of a depth texture's writable twin (an unordered access
    /// view of the depth texture, `NativeHost::twin_plane`), with the depth texture's key.
    pub twin_uavs: std::cell::RefCell<Entries<usize>>,
    /// Colour reads that follow an existing twin, without marking it written.
    pub twin_srvs: std::cell::RefCell<Entries<usize>>,
    /// The entries that show a depth texture itself (a shader resource view), with its key:
    /// what a use reads once the texture has a twin.
    pub depth_srvs: std::cell::RefCell<Entries<usize>>,
    /// Cached sorted twin slot index reused across submissions while versions match.
    pub(super) twin_index: std::cell::RefCell<super::twin::CachedTwinIndex>,
    /// 1-bit-per-slot conservative superset marking slots present in any of the six rare view
    /// maps (`spanned`, `unmapped`, `own_buffers`, `twin_uavs`, `twin_srvs`, `depth_srvs`).
    /// Lets `quick_run_prefix` skip all six BTreeMap removes in a single L1D bit test on 99%+ of slots.
    pub slot_has_views: std::cell::RefCell<Vec<u64>>,
    /// 1-bit-per-slot: Metal entry known cleared/zero (fresh heaps start all-1).
    pub cleared_zero: std::cell::RefCell<Vec<u64>>,
    /// 1-bit-per-slot conservative superset: any companion side table (`addresses`, `strides`,
    /// `sampler_words`) may hold a non-zero dword at `index`. Fresh heaps start all-0 so clearing
    /// slots with all-zero side tables skips redundant uncached GPU-shared volatile zero writes.
    pub side_table_nonzero: std::cell::RefCell<Vec<u64>>,
    /// Adaptive per-16 KiB-page write-watch skipping provably-unwritten cold pages across submits.
    pub(super) page_watch: std::cell::RefCell<super::host::table_clean::HeapPageWatch>,
    /// With `BAREMETAL_TRACE_HEAP_SET`: the frame (+1; 0: never) each entry was last inside a table a
    /// draw or dispatch bound (diagnostics).
    pub used: std::cell::RefCell<Vec<u32>>,
    /// Buffer views over title memory, by entry: their range and the signature of the title's
    /// mappings under it when the entry was written ([`super::memory::PoolTable::signature`]):
    /// `Some` for a view one pool run holds or a wrap of the title's own pages, `None` for the
    /// null view a gap left. The host mirrors such an entry again when that changes
    /// (`NativeHost::follow_title_pages`).
    pub title_views: std::cell::RefCell<TitleViews>,
    /// Unmaterialized `texture_buffer` entry bits set by `NativeHost::mirror` and promoted lazily
    /// at draw or dispatch when a bound shader uses DXIL `TypedBuffer` operations.
    pub typed_pending: std::cell::RefCell<PendingTyped>,
    /// Whether the title's records of this heap can be read with plain loads
    /// (`NativeHost::records_readable`).
    pub records: std::cell::Cell<Records>,
    /// `BAREMETAL_TRACE_DESCRIPTORS` (#15): the entries last attempted from a record that could
    /// not be read, with what that attempt left them compared with. Here, they go with the heap.
    pub(crate) unread: super::descriptor_trace::Unread,
}

/// How the host may read a heap's descriptor records (the title's memory at `NativeHeap::start`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Records {
    /// Memory the title placed the heap in, or of unknown origin: `Some((scope, readable))`
    /// once the whole range was asked of the kernel in preparation scope `scope`.
    Title(Option<(u64, bool)>),
    /// Memory the descriptor heap object itself owns: mapped until the title releases the heap,
    /// which reaches `NativeHost::drop_heap` first, under the host's lock.
    Owned,
    /// The title released the heap: lists that still bind it read through the kernel.
    Released,
}

/// A heap buffer view over title memory: its address, length and the signature of the mappings
/// under it when written (see [`NativeHeap::title_views`]).
pub type TitleView = (u64, u64, Option<u64>);

/// [`NativeHeap::title_views`]: the entries, read as [`Entries`], and an index of them by address,
/// so `NativeHost::follow_title_pages` finds the views over the ranges the pool table changed
/// without walking all of them (up to ~800,000 in a world run). The mirror path writes these
/// entries for nearly every remirror, so a write only notes the entry when its range changed
/// (`moved`), and nothing on a remove: the index is brought up to date by the next look
/// ([`Self::near`]), which also drops the indices it finds stale. An ordered index kept by every
/// write cost ~35 times a bare [`Entries`] write and made each remirror slower (PR #220).
pub struct TitleViews {
    entries: Entries<TitleView>,
    /// Entries written with another range since the last look, indexed by it.
    moved: Vec<usize>,
    /// The views shorter than [`Self::SMALL`] by MiB of address. An index there may be stale
    /// (its entry removed or moved since) or repeated: a look checks each against `entries`.
    small: std::collections::BTreeMap<u64, Vec<usize>>,
    /// The other non-null entries grouped by their cached page-rounded `[lo, hi)` wrap range
    /// (typically a few dozen distinct ranges even when thousands of ring-heap slots copy them),
    /// so `near_overlapping` skips non-overlapping ranges in O(1) without touching their slots.
    large: baremetal_core::fast_hash::HashMap<(u64, u64), Vec<usize>>,
    /// Null / zero-length entries (`addr == 0 || len == 0`), kept apart so `near_overlapping`
    /// never scans them on streaming remaps.
    zero_large: Vec<usize>,
    /// The indices in `small`, `large`, and `zero_large`: past the threshold, the next look rebuilds them.
    held: usize,
    /// `moved` outgrew the entries (writes without a look): the next look rebuilds the index.
    rebuild: bool,
}

impl TitleViews {
    const SMALL: u64 = 1 << 20;
    /// The host page a view's wrap is rounded out to (`NativeHost::alias_range`).
    const PAGE: u64 = 1 << 14;
    /// Slack over the entry count before `moved` or `held` count as too long.
    const SLACK: usize = 32_768;

    pub fn new(count: usize, dense: bool) -> Self {
        Self {
            entries: Entries::new(count, dense),
            moved: Vec::new(),
            small: Default::default(),
            large: Default::default(),
            zero_large: Vec::new(),
            held: 0,
            rebuild: false,
        }
    }

    /// Whether `(addr, len)` is kept in `small`: short, and with a wrap range that cannot overflow.
    fn is_small(addr: u64, len: u64) -> bool {
        addr != 0 && len != 0 && len < Self::SMALL && addr < u64::MAX - 2 * Self::SMALL
    }

    pub fn insert(&mut self, index: usize, view: TitleView) -> Option<TitleView> {
        let old = self.entries.insert(index, view);
        // A new signature over the same range (most writes) leaves the index as it is.
        if !self.rebuild && old.is_none_or(|o| (o.0, o.1) != (view.0, view.1)) {
            self.moved.push(index);
            if self.moved.len() > self.entries.len() + Self::SLACK {
                self.moved.clear();
                self.rebuild = true;
            }
        }
        old
    }

    /// The index keeps the entry until a look finds it stale.
    pub fn remove(&mut self, index: &usize) -> Option<TitleView> { self.entries.remove(index) }

    /// Page-rounded wrap range matching `NativeHost::alias_range(addr, len)`.
    #[inline]
    fn wrap_range(addr: u64, len: u64) -> Option<(u64, u64)> {
        if addr == 0 || len == 0 {
            return None;
        }
        let end = addr.checked_add(len)?.checked_add(Self::PAGE - 1)? & !(Self::PAGE - 1);
        Some((addr & !(Self::PAGE - 1), end))
    }

    /// Indexes `index` under its view's address (`small`) or with the long ones (`large`).
    fn place(&mut self, index: usize, (addr, len, _): TitleView) {
        if Self::is_small(addr, len) {
            self.small.entry(addr >> 20).or_default().push(index);
        } else if let Some((lo, hi)) = Self::wrap_range(addr, len) {
            self.large.entry((lo, hi)).or_default().push(index);
        } else {
            self.zero_large.push(index);
        }
        self.held += 1;
    }

    /// The entries, in index order and once each, whose view may touch one of `changes` (sorted
    /// title ranges `(start, end)`): every large one, and the small ones whose wrap range (rounded
    /// out to host pages) can reach a change. The caller tests each exactly.
    pub fn near(&mut self, changes: &[(usize, usize)]) -> Vec<usize> {
        self.near_inner(changes, false)
    }

    /// Like [`Self::near`], but filters large views against `changes` directly so non-overlapping
    /// large views (e.g. untouched 174 MiB arenas) are not visited on unrelated streaming remaps.
    pub fn near_overlapping(&mut self, changes: &[(usize, usize)]) -> Vec<usize> {
        self.near_inner(changes, true)
    }

    fn near_inner(&mut self, changes: &[(usize, usize)], filter_large: bool) -> Vec<usize> {
        let mut moved = std::mem::take(&mut self.moved);
        if !self.rebuild {
            moved.sort_unstable();
            moved.dedup();
            for &index in &moved {
                if let Some(&view) = self.entries.get(&index) { self.place(index, view); }
            }
        }
        moved.clear();
        self.moved = moved;
        if self.rebuild || self.held > 4 * self.entries.len() + Self::SLACK {
            for bucket in self.small.values_mut() {
                bucket.clear();
            }
            if self.small.len() > 4096 {
                self.small.clear();
            }
            for bucket in self.large.values_mut() {
                bucket.clear();
            }
            if self.large.len() > 1024 {
                self.large.clear();
            }
            self.zero_large.clear();
            (self.held, self.rebuild) = (0, false);
            for (index, &(addr, len, _)) in self.entries.iter() {
                if Self::is_small(addr, len) {
                    self.small.entry(addr >> 20).or_default().push(index);
                } else if let Some((lo, hi)) = Self::wrap_range(addr, len) {
                    self.large.entry((lo, hi)).or_default().push(index);
                } else {
                    self.zero_large.push(index);
                }
                self.held += 1;
            }
            self.large.retain(|_, bucket| !bucket.is_empty());
        }
        let entries = &self.entries;
        let overlaps_changes = |lo: u64, hi: u64| -> bool {
            if lo >= hi {
                return false;
            }
            let a = lo as usize;
            let b = hi as usize;
            let idx = changes.partition_point(|&(_, end)| end <= a);
            changes.get(idx).is_some_and(|&(start, _)| start < b)
        };
        // No indexed wrap overlaps `changes`: skip the retain walk (follow_visited stayed 0).
        if filter_large {
            let large_hit = self.large.keys().any(|&(lo, hi)| overlaps_changes(lo, hi));
            let small_hit = !large_hit
                && changes.iter().any(|&(a, b)| {
                    let lo = (a as u64).saturating_sub(Self::SMALL + Self::PAGE);
                    let hi = (b as u64).saturating_add(Self::PAGE);
                    self.small.range(lo >> 20..=hi >> 20).any(|(_, list)| !list.is_empty())
                });
            if !large_hit && !small_hit {
                return Vec::new();
            }
        }
        let mut found = Vec::new();
        let mut dropped = 0usize;
        self.large.retain(|&(lo, hi), bucket| {
            if filter_large && !overlaps_changes(lo, hi) {
                return !bucket.is_empty();
            }
            let before = bucket.len();
            bucket.retain(|&i| {
                let Some(&(a, l, _)) = entries.get(&i) else { return false };
                if Self::is_small(a, l) || Self::wrap_range(a, l) != Some((lo, hi)) {
                    return false;
                }
                found.push(i);
                true
            });
            dropped += before - bucket.len();
            !bucket.is_empty()
        });
        if !filter_large && !self.zero_large.is_empty() {
            let before_z = self.zero_large.len();
            self.zero_large.retain(|&i| {
                let Some(&(a, l, _)) = entries.get(&i) else { return false };
                if Self::is_small(a, l) || Self::wrap_range(a, l).is_some() {
                    return false;
                }
                found.push(i);
                true
            });
            dropped += before_z - self.zero_large.len();
        }
        for &(a, b) in changes {
            // A small view ends before `addr + SMALL + PAGE` and its wrap starts after `addr - PAGE`.
            let lo = (a as u64).saturating_sub(Self::SMALL + Self::PAGE);
            let hi = (b as u64).saturating_add(Self::PAGE);
            for (&mib, list) in self.small.range_mut(lo >> 20..=hi >> 20) {
                let before = list.len();
                list.retain(|&i| match entries.get(&i) {
                    Some(&(addr, len, _)) if Self::is_small(addr, len) && addr >> 20 == mib => {
                        if (lo..hi).contains(&addr) { found.push(i); }
                        true
                    }
                    _ => false,
                });
                dropped += before - list.len();
            }
        }
        self.held -= dropped;
        found.sort_unstable();
        found.dedup();
        found
    }
}

impl std::ops::Deref for TitleViews {
    type Target = Entries<TitleView>;
    fn deref(&self) -> &Entries<TitleView> { &self.entries }
}

/// The title texture each heap entry shows (`of`), and each texture's entries (`entries`; those
/// may be stale: an entry counts only while `of` still names the texture).
pub struct Shown {
    pub(super) of: Entries<usize>,
    pub(super) entries: baremetal_core::fast_hash::HashMap<usize, Vec<usize>>,
    /// The entries cleared when a texture was released, by its object's address.
    gone: baremetal_core::fast_hash::HashMap<usize, Vec<usize>>,
}

impl Shown {
    pub fn new(count: usize, dense: bool) -> Self {
        Self { of: Entries::new(count, dense), entries: Default::default(), gone: Default::default() }
    }
}

/// The host-memory buffer (`NativeHost::own_buffer`) each heap entry shows (`of`), and each
/// buffer's entries (`entries`; may be stale until [`NativeHeap::take_own_entries`] checks `of`).
pub struct OwnShown {
    pub(super) of: Entries<usize>,
    entries: baremetal_core::fast_hash::HashMap<usize, Vec<usize>>,
}

impl OwnShown {
    pub fn new(count: usize, dense: bool) -> Self {
        Self { of: Entries::new(count, dense), entries: Default::default() }
    }
}

/// The stitched span (`NativeHost::span`) each heap entry shows, paired with exact per-span
/// live refcounts (so `prune_idle_spans` is O(distinct spans) instead of O(entries)) and lazy
/// buckets by `(span_key, version)` (so `refresh_spans` visits only stale span buckets).
pub struct SpannedEntries {
    of: Entries<super::host::SpanRef>,
    counts: baremetal_core::fast_hash::HashMap<(usize, usize), usize>,
    by_ref: baremetal_core::fast_hash::HashMap<super::host::SpanRef, Vec<usize>>,
}

impl SpannedEntries {
    pub fn new(count: usize, dense: bool) -> Self {
        Self {
            of: Entries::new(count, dense),
            counts: Default::default(),
            by_ref: Default::default(),
        }
    }

    pub fn insert(&mut self, index: usize, span: super::host::SpanRef) -> Option<super::host::SpanRef> {
        let old = self.of.insert(index, span);
        if old == Some(span) {
            return old;
        }
        if let Some((old_key, _)) = old {
            self.dec_count(old_key);
        }
        *self.counts.entry(span.0).or_insert(0) += 1;
        self.by_ref.entry(span).or_default().push(index);
        old
    }

    pub fn remove(&mut self, index: &usize) -> Option<super::host::SpanRef> {
        let old = self.of.remove(index);
        if let Some((old_key, _)) = old {
            self.dec_count(old_key);
        }
        old
    }

    fn dec_count(&mut self, key: (usize, usize)) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.counts.entry(key) {
            let n = *e.get();
            if n <= 1 {
                e.remove();
            } else {
                *e.get_mut() = n - 1;
            }
        }
    }

    /// Distinct span keys currently shown by at least one live entry in this heap.
    pub fn live_span_keys(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.counts.keys().copied()
    }

    /// Collects all live entry indices whose `(key, version)` no longer matches `versions`,
    /// pruning stale buckets in O(distinct spans + stale entries).
    pub fn collect_stale(
        &mut self,
        versions: &baremetal_core::fast_hash::HashMap<(usize, usize), u64>,
        out: &mut Vec<usize>,
    ) {
        let of = &self.of;
        self.by_ref.retain(|&span_ref @ (key, ver), indices| {
            if versions.get(&key) == Some(&ver) {
                return true;
            }
            for &i in indices.iter() {
                if of.get(&i) == Some(&span_ref) {
                    out.push(i);
                }
            }
            false
        });
    }
}

impl std::ops::Deref for SpannedEntries {
    type Target = Entries<super::host::SpanRef>;
    fn deref(&self) -> &Entries<super::host::SpanRef> {
        &self.of
    }
}

impl<B: GraphicsBackend> NativeHeap<B> {
    #[inline]
    pub fn mark_slot_has_view(&self, index: usize) {
        let mut bits = self.slot_has_views.borrow_mut();
        let word = index >> 6;
        if word >= bits.len() {
            bits.resize(word + 1, 0);
        }
        bits[word] |= 1u64 << (index & 63);
    }

    #[inline]
    pub fn is_cleared_zero(&self, index: usize) -> bool {
        self.cleared_zero
            .borrow()
            .get(index >> 6)
            .is_some_and(|word| word & (1u64 << (index & 63)) != 0)
    }

    #[inline]
    pub fn set_cleared_zero(&self, index: usize) {
        let mut bits = self.cleared_zero.borrow_mut();
        let word = index >> 6;
        if word >= bits.len() {
            bits.resize(word + 1, 0);
        }
        bits[word] |= 1u64 << (index & 63);
    }

    #[inline]
    pub fn clear_cleared_zero(&self, index: usize) {
        if let Some(word) = self.cleared_zero.borrow_mut().get_mut(index >> 6) {
            *word &= !(1u64 << (index & 63));
        }
    }

    #[inline]
    pub fn is_side_table_nonzero(&self, index: usize) -> bool {
        self.side_table_nonzero
            .borrow()
            .get(index >> 6)
            .is_some_and(|word| word & (1u64 << (index & 63)) != 0)
    }

    #[inline]
    pub fn set_side_table_nonzero(&self, index: usize) {
        let mut bits = self.side_table_nonzero.borrow_mut();
        let word = index >> 6;
        if word >= bits.len() {
            bits.resize(word + 1, 0);
        }
        bits[word] |= 1u64 << (index & 63);
    }

    #[inline]
    pub fn take_side_table_nonzero(&self, index: usize) -> bool {
        if let Some(word) = self.side_table_nonzero.borrow_mut().get_mut(index >> 6) {
            let mask = 1u64 << (index & 63);
            if (*word & mask) != 0 {
                *word &= !mask;
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn invalidate_page_watch_slot(&self, index: usize) {
        self.page_watch.borrow_mut().invalidate_slot(index);
    }

    #[inline]
    pub fn invalidate_page_watch_range(&self, first: usize, end: usize) {
        self.page_watch.borrow_mut().invalidate_range(first, end);
    }

    #[inline]
    pub fn slot_has_views(&self, index: usize) -> bool {
        self.slot_has_views
            .borrow()
            .get(index >> 6)
            .is_some_and(|word| word & (1u64 << (index & 63)) != 0)
    }

    /// Entry `index` now shows title texture `resource` (`None`: a buffer or a sampler).
    pub fn shows(&self, index: usize, resource: Option<usize>) {
        let Shown { of, entries, .. } = &mut *self.images.borrow_mut();
        match resource {
            Some(r) => {
                if of.insert(index, r) != Some(r) {
                    entries.entry(r).or_default().push(index);
                }
            }
            None => {
                of.remove(&index);
            }
        }
    }

    pub fn mark_mirrored(&self, index: usize, stamp: super::host::MirrorStamp) {
        let mut pending = self.pending_mirror.borrow_mut();
        if !pending.is_empty() { pending.remove(&index); }
        self.mirrored.borrow_mut().insert(index, stamp);
    }

    /// Pool generation stamped on a still-pending mirror for `index`, if any.
    pub fn pending_mirror_pool_gen(&self, index: usize) -> Option<u64> {
        self.pending_mirror.borrow().get(&index).map(|(_, g, _)| *g)
    }

    /// Whether heap entry `index` may be sampled at `live_pool_gen`: not pending a mirror for
    /// that (or an older) generation, and mirrored when it already shows a texture.
    pub fn sample_entry_ready(
        &self,
        index: usize,
        live_pool_gen: u64,
    ) -> Result<(), super::textures::SampleContentStage> {
        if self
            .pending_mirror_pool_gen(index)
            .is_some_and(|g| g <= live_pool_gen)
        {
            return Err(super::textures::SampleContentStage::Alias);
        }
        if self.shows_at(index).is_some() && self.mirrored.borrow().get(&index).is_none() {
            return Err(super::textures::SampleContentStage::Upload);
        }
        Ok(())
    }

    /// [`Self::sample_entry_ready`] plus per-mip upload bits and alias generation for the title
    /// mip the draw will sample (not a hardcoded base mip).
    pub fn sample_entry_content_ready(
        &self,
        index: usize,
        live_pool_gen: u64,
        uploaded_mips: u32,
        content_alias_gen: u64,
        mip: u32,
    ) -> Result<(), super::textures::SampleContentStage> {
        self.sample_entry_ready(index, live_pool_gen)?;
        let content = super::textures::sample_mip_content(
            uploaded_mips,
            mip,
            content_alias_gen,
            live_pool_gen,
            super::textures::SampleDependency::CpuUploaded,
        );
        match content.incomplete {
            Some(stage) => Err(stage),
            None => Ok(()),
        }
    }

    /// Raise a static-sampler MinLOD dword into host mip space after `dropped` leading title mips
    /// were omitted. Leaves the row unchanged when the adjustment cannot be computed.
    pub fn apply_honest_sampler_min_lod(words: &mut [u32; 10], dropped: usize) {
        let min = f32::from_bits(words[8]);
        if let Some(adj) = super::textures::honest_sampler_min_lod(min, dropped) {
            words[8] = adj.to_bits();
        }
    }

    pub fn shown(&self, index: usize) -> Option<usize> {
        self.images.borrow().of.get(&index).copied()
    }

    /// Every entry that shows a title texture, with the texture's key (`BAREMETAL_TRACE_STALE`).
    pub fn shown_entries(&self) -> Vec<(usize, usize)> {
        self.images.borrow().of.iter().map(|(i, &k)| (i, k)).collect()
    }

    /// Whether an entry shows title texture `resource`.
    pub fn shows_texture(&self, resource: usize) -> bool {
        let Shown { of, entries, .. } = &*self.images.borrow();
        entries.get(&resource).is_some_and(|e| e.iter().any(|i| of.get(i) == Some(&resource)))
    }

    /// The entries that show title texture `resource`, which they stop showing.
    pub fn take_entries(&self, resource: usize) -> Vec<usize> {
        let Shown { of, entries, gone } = &mut *self.images.borrow_mut();
        let mut listed = entries.remove(&resource).unwrap_or_default();
        listed.retain(|i| of.get(i) == Some(&resource));
        listed.sort_unstable();
        listed.dedup();
        listed.iter().for_each(|i| {
            of.remove(i);
        });
        if listed.is_empty() {
            gone.remove(&resource);
        } else {
            gone.insert(resource, listed.clone());
        }
        listed
    }

    /// The title texture entry `index` shows now, if any.
    pub fn shows_at(&self, index: usize) -> Option<usize> {
        self.images.borrow().of.get(&index).copied()
    }

    /// The entries that show title texture `resource` now.
    pub fn entries_of(&self, resource: usize) -> Vec<usize> {
        let Shown { of, entries, .. } = &*self.images.borrow();
        entries.get(&resource).map(|e| e.iter().copied().filter(|i| of.get(i) == Some(&resource)).collect()).unwrap_or_default()
    }

    /// The entries [`Self::take_entries`] took when the texture last at `resource` was released,
    /// without removing them yet (`register_texture` drops their stamps first; `remirror_shown`
    /// takes and re-mirrors them once the texture's depth and mip metadata are set).
    pub fn gone_of(&self, resource: usize) -> Vec<usize> {
        self.images.borrow().gone.get(&resource).cloned().unwrap_or_default()
    }

    /// The entries [`Self::take_entries`] took when the texture last at `resource` was released,
    /// once: the title has made a texture at that address again.
    pub fn take_gone(&self, resource: usize) -> Vec<usize> {
        self.images.borrow_mut().gone.remove(&resource).unwrap_or_default()
    }

    /// Entry `index` now shows host-memory buffer `resource` (`None`: anything else).
    pub fn shows_own(&self, index: usize, resource: Option<usize>) {
        let mut own = self.own_buffers.borrow_mut();
        match resource {
            Some(r) => {
                if own.of.insert(index, r) != Some(r) {
                    own.entries.entry(r).or_default().push(index);
                }
                drop(own);
                self.mark_slot_has_view(index);
            }
            None => {
                if !own.of.is_empty() {
                    own.of.remove(&index);
                }
            }
        }
    }

    #[cfg(any(target_os = "macos", test))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn shows_own_at(&self, index: usize) -> bool {
        self.own_buffers.borrow().of.contains_key(&index)
    }

    /// The entries that show host-memory buffer `resource`, which they stop showing.
    pub fn take_own_entries(&self, resource: usize) -> Vec<usize> {
        let OwnShown { of, entries } = &mut *self.own_buffers.borrow_mut();
        let mut listed = entries.remove(&resource).unwrap_or_default();
        listed.retain(|i| of.get(i) == Some(&resource));
        listed.sort_unstable();
        listed.dedup();
        for i in &listed {
            of.remove(i);
        }
        listed
    }
}

/// How a translated title shader's arguments are laid out (`baremetal_shader::emit::HostShader`):
/// one block of root constants for the user data, then the root constant, shader resource and
/// unordered access views it reads, as addresses. Without it, the title's root parameters go to the
/// shader as they are, in order (shaders compiled for the native host).
#[derive(Clone, Debug)]
pub struct Binding {
    /// Dwords of the user-data block (a multiple of 4).
    pub dwords: usize,
    pub user_data: Vec<baremetal_shader::emit::UserData>,
    /// Title root parameter indices of the root CBVs, SRVs and UAVs, in this order, with their
    /// kind ([`View`]).
    pub views: Vec<(u8, View)>,
    /// The shader finds title memory through the page table (`t0` of the memory space), which
    /// follows the views in the argument buffer, and the heap's reserved view pairs.
    pub memory: bool,
    /// The shader reads views' title addresses or texture sizes from their descriptors: the
    /// heap's view addresses (`t1` of the memory space) follow the page table, if any.
    pub view_addresses: bool,
    /// The shader reads samplers' console words (`SQ_IMG_SAMP_WORD0..3`) as data: the sampler
    /// heap's words (`t3` of the memory space) follow the view addresses, if any.
    pub sampler_words: bool,
    /// The shader's 64-bit image atomics take lock words (`emit`, "Atomic locks"): a zeroed
    /// buffer of `VIEW_WRITES_BYTES` (`u1` of the memory space) follows the sampler words.
    pub atomic_locks: bool,
    /// The pixel stage's own arguments, when the pipeline has a pixel shader that reads any
    /// (a stage has an argument block of its own; this one is the vertex stage's).
    pub ps: Option<Rc<Binding>>,
    /// Some user data takes the heap index of a view of a root view's buffer (and the address's
    /// offset in it): the heap needs the view pairs.
    pub root_views: bool,
    /// The shader's immediate samplers, as [`RootLayout::static_samplers`] declares them.
    pub static_samplers: Vec<[u32; 10]>,
    /// Minimum descriptor-table entries needed per `RootType::Table` root slot: `(slot, count)`.
    pub table_entries: Vec<(u8, usize)>,
    /// Whether the shader's DXIL uses `TypedBuffer` operations (`bufferLoad`, `bufferStore`, or
    /// `getDimensions` on a `TypedBuffer` handle).
    pub typed_buffers: bool,
    /// Whether the shader's DXIL reads from a `TypedBuffer` (`bufferLoad` or `getDimensions` on a
    /// `TypedBuffer` handle, excluding `bufferStore`-only UAV writers).
    pub reads_typed_buffers: bool,
    /// Whether the shader both uses `TypedBuffer` operations and may index
    /// `ResourceDescriptorHeap` directly for a typed buffer (`typed_buf_masks.is_none()`).
    pub heap_typed_buffers: bool,
    /// Per-root-table-slot 64-entry bitmask of statically bounded `TypedBuffer` accesses when
    /// every `TypedBuffer` handle resolves to a `Root::Table` entry (`slot < 16`, `offset < 64`).
    /// `None` falls back to scanning whole bound table spans.
    pub typed_buf_masks: Option<[u64; 16]>,
    /// Whether the shader takes views from the resource heap at indices it computes
    /// (`HostShader::heap`): which ones, no table says (`bake.rs`).
    pub heap: bool,
    /// Resource-heap entries this stage may dereference when residency sets are off.
    pub heap_access: StageHeapAccess,
    /// Whether unbounded resource-heap accesses in this stage may reach texture descriptors
    /// (propagated from `HostShader::stage_heap_access`, conservative `true` by default).
    pub unbounded_textures: bool,
    /// Whether unbounded resource-heap accesses in this stage may reach buffer descriptors
    /// (propagated from `HostShader::stage_heap_access`, conservative `true` by default).
    pub unbounded_buffers: bool,
    /// Whether unbounded resource-heap accesses in this stage may reach typed-buffer descriptors
    /// (`false` when every typed-buffer handle is statically bounded even if raw/structured buffers
    /// are bindless; fail-closed `true`).
    pub unbounded_typed_buffers: bool,
    /// Bindless UAV write domain mask (`HEAP_WRITE_BUFFERS` = 1, `HEAP_WRITE_TEXTURES` = 2,
    /// `HEAP_WRITE_BOTH` = 3) when `heap_access.unbounded_writes` is true.
    pub unbounded_write_mask: u8,
    /// This compute stage uses only raw/structured buffers, CBVs and samplers.
    pub buffer_only: bool,
    /// This compute stage may write to a texture (texture/typed UAV or unproved handle).
    pub writes_textures: bool,
    /// Texture indices loaded from a table SRV at a draw-constant byte offset.
    pub texture_indices: Vec<StageTextureIndex>,
    /// Pixel stage's resource-heap access when the render pipeline has a pixel shader (kept even
    /// when `ps` is `None` because the pixel shader had no user-data or root views of its own).
    pub ps_heap_access: Option<StageHeapAccess>,
    /// The mesh program runs as more than one pass (`MeshPipelineDesc::more`): this binding
    /// describes its first pass only.
    pub split_mesh: bool,
    /// The pipeline's name (its shaders' hashes), for diagnostics.
    pub name: Rc<str>,
    /// Console shader container BLAKE3 prefix (first 8 bytes as big-endian `u64`) for this stage.
    pub shader_hash: Option<u64>,
    /// A described pipeline's rectangle-list variant whose vertex shader fetches stage-in
    /// attributes (`state::rect_strip`): its draws are four-vertex strip instances, a rectangle
    /// each, as a guessed pipeline's rectangles are.
    pub rect_strip: bool,
    /// Hardware RayQuery path (`HostShader::uses_hw_rt` under `BAREMETAL_HW_RT=1`).
    pub uses_hw_rt: bool,
    /// Byte offset of [`baremetal_shader::emit::USER_HW_RT_TLAS`] in the root argument block.
    pub tlas_root_offset: Option<u32>,
    /// Whether the shader writes to any buffer UAV (root UAV or heap/table raw, structured, or
    /// typed buffer UAV — excluding texture UAVs which Metal hardware bounds-checks natively).
    pub has_buffer_uav: bool,
    /// Per-root-table bitmask of offsets `0..64` that may hold a CBV or read-only buffer SRV
    /// (excluding pure Texture/Sampler SRVs and UAVs) when every potentially buffer-reading
    /// resource-heap handle in the stage resolves to statically bounded offsets. `None` falls back
    /// to scanning every table slot conservatively.
    pub bake_buf_masks: Option<[u64; 16]>,
    #[doc(hidden)]
    pub bake_meta_cache: BakeMetaCell,
}

impl Default for Binding {
    fn default() -> Self {
        Self {
            dwords: 0,
            user_data: Vec::new(),
            views: Vec::new(),
            memory: false,
            view_addresses: false,
            sampler_words: false,
            atomic_locks: false,
            ps: None,
            root_views: false,
            static_samplers: Vec::new(),
            table_entries: Vec::new(),
            typed_buffers: false,
            reads_typed_buffers: false,
            heap_typed_buffers: false,
            typed_buf_masks: None,
            heap: false,
            heap_access: StageHeapAccess::default(),
            unbounded_textures: true,
            unbounded_buffers: true,
            unbounded_typed_buffers: true,
            unbounded_write_mask: baremetal_backend::backend::HEAP_WRITE_BOTH,
            buffer_only: false,
            writes_textures: true,
            texture_indices: Vec::new(),
            ps_heap_access: None,
            split_mesh: false,
            name: Rc::from(""),
            shader_hash: None,
            rect_strip: false,
            uses_hw_rt: false,
            tlas_root_offset: None,
            has_buffer_uav: false,
            bake_buf_masks: None,
            bake_meta_cache: BakeMetaCell::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BakeMeta {
    pub is_heap_draw: bool,
    pub has_tex_idx: bool,
    pub root_cbv_mask: u64,
    pub table_max_entries: [u16; 16],
    pub ps_sbuf_masks: [u64; 16],
    pub bake_buf_masks: Option<[u64; 16]>,
}

/// Immutable, `Send + Sync` read-only metadata extracted from a [`Binding`] and shared via `Arc`.
#[derive(Clone, Debug)]
pub struct BindingMeta {
    pub dwords: usize,
    pub memory: bool,
    pub view_addresses: bool,
    pub sampler_words: bool,
    pub atomic_locks: bool,
    pub root_views: bool,
    pub typed_buffers: bool,
    pub heap_typed_buffers: bool,
    pub heap: bool,
    pub unbounded_textures: bool,
    pub unbounded_buffers: bool,
    pub buffer_only: bool,
    pub writes_textures: bool,
    pub split_mesh: bool,
    pub rect_strip: bool,
    pub table_entries: std::sync::Arc<[(u8, usize)]>,
    pub heap_access: StageHeapAccess,
    pub ps_heap_access: Option<StageHeapAccess>,
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = {
    assert_send_sync::<HeapMeta>();
    assert_send_sync::<BindingMeta>();
    assert_send_sync::<BakeMetaCell>();
};

#[doc(hidden)]
#[derive(Debug, Default)]
pub struct BakeMetaCell(std::sync::OnceLock<BakeMeta>, std::sync::OnceLock<std::sync::Arc<BindingMeta>>);

impl Clone for BakeMetaCell {
    fn clone(&self) -> Self {
        Self(std::sync::OnceLock::new(), std::sync::OnceLock::new())
    }
}

impl Binding {
    /// Returns an `Arc`-shared read-only metadata snapshot for cross-thread sharing without `Rc` churn.
    pub fn shared_meta(&self) -> std::sync::Arc<BindingMeta> {
        self.bake_meta_cache
            .1
            .get_or_init(|| {
                std::sync::Arc::new(BindingMeta {
                    dwords: self.dwords,
                    memory: self.memory,
                    view_addresses: self.view_addresses,
                    sampler_words: self.sampler_words,
                    atomic_locks: self.atomic_locks,
                    root_views: self.root_views,
                    typed_buffers: self.typed_buffers,
                    heap_typed_buffers: self.heap_typed_buffers,
                    heap: self.heap,
                    unbounded_textures: self.unbounded_textures,
                    unbounded_buffers: self.unbounded_buffers,
                    buffer_only: self.buffer_only,
                    writes_textures: self.writes_textures,
                    split_mesh: self.split_mesh,
                    rect_strip: self.rect_strip,
                    table_entries: std::sync::Arc::from(self.table_entries.as_slice()),
                    heap_access: self.heap_access.clone(),
                    ps_heap_access: self.ps_heap_access.clone(),
                })
            })
            .clone()
    }

    pub(crate) fn bake_meta(&self) -> &BakeMeta {
        self.bake_meta_cache.0.get_or_init(|| {
            let is_heap_draw = self.heap
                || self.ps.as_ref().is_some_and(|p| p.heap)
                || self.ps_heap_access.as_ref().is_some_and(|a| a.unbounded);
            let has_tex_idx = !self.texture_indices.is_empty()
                || self.ps.as_ref().is_some_and(|p| !p.texture_indices.is_empty());
            let mut root_cbv_mask = 0u64;
            for &(vs, vk) in self.views.iter().chain(self.ps.iter().flat_map(|p| p.views.iter())) {
                if vk == View::Cbv && vs < 64 {
                    root_cbv_mask |= 1u64 << vs;
                }
            }
            let mut table_max_entries = [16u16; 16];
            for &(slot, n) in self.table_entries.iter().chain(self.ps.iter().flat_map(|p| p.table_entries.iter())) {
                if let Some(cur) = table_max_entries.get_mut(usize::from(slot)) {
                    let clamped = n.min(u16::MAX as usize) as u16;
                    if clamped > *cur {
                        *cur = clamped;
                    }
                }
            }
            let mut ps_sbuf_masks = [0u64; 16];
            if let Some(a) = &self.ps_heap_access {
                for el in &a.bounded {
                    if let StageHeapElem::Table { slot, offset, writes: false } = el
                        && *offset < 64
                        && let Some(m) = ps_sbuf_masks.get_mut(usize::from(*slot))
                    {
                        *m |= 1u64 << *offset;
                    }
                }
            }
            let bake_buf_masks = if self.split_mesh
                || self.view_addresses
                || self.ps.as_ref().is_some_and(|p| p.view_addresses)
            {
                None
            } else {
                match (self.bake_buf_masks, self.ps.as_ref()) {
                    (Some(mut masks), Some(ps)) => ps.bake_buf_masks.map(|pm| {
                        for (m, p) in masks.iter_mut().zip(pm) {
                            *m |= p;
                        }
                        masks
                    }),
                    (Some(masks), None) => Some(masks),
                    _ => None,
                }
            };
            if let Some(bm) = bake_buf_masks {
                for (m, b) in ps_sbuf_masks.iter_mut().zip(bm) {
                    *m &= b;
                }
            }
            BakeMeta {
                is_heap_draw,
                has_tex_idx,
                root_cbv_mask,
                table_max_entries,
                ps_sbuf_masks,
                bake_buf_masks,
            }
        })
    }
}

/// The most words a sampled heap index's per-lane selects and phis are followed through.
const TEXTURE_INDEX_WORDS: usize = 64;

/// One raw buffer dword that a translated stage uses as a sampled texture index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StageTextureIndex {
    pub table: u8,
    pub entry: u32,
    pub constants: u8,
    pub dword: u32,
    pub mask: u32,
    pub byte_offset: u32,
    /// `(table, entry)`: the offset's base is dword `dword` of this raw table view rather than
    /// of root constants `constants` (a character's per-figure block offset, #230).
    pub base_view: Option<(u8, u32)>,
    /// Nonzero: the offset also adds a lane's material slot times this many bytes, so the
    /// index may be at any of [`TEXTURE_INDEX_SLOTS`] such offsets (#230).
    pub stride: u32,
    /// Found only by #230's wider analysis (a word a lane picks among several, a view base or a
    /// slot stride): followed only with `BAREMETAL_TABLE_TEXTURE_INDICES_FROM_VIEWS`.
    pub wide: bool,
}

/// The material slots a [`StageTextureIndex`] with a stride is followed over.
pub const TEXTURE_INDEX_SLOTS: u32 = 16;

/// One statically bounded resource-heap access of a translated shader stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageHeapElem {
    /// Entry `offset` (in 32-byte resource descriptors) past root parameter `slot`'s `Root::Table`.
    Table { slot: u8, offset: u32, writes: bool },
    /// Pool-offset contract view pairs `[heap.count .. heap.count + 2 * pairs)`.
    Pairs { writes: bool },
    /// A root SRV/UAV heap index filled into this user-data dword at submit.
    RootPair { dword: u32, writes: bool },
    /// Heap index loaded from root constants at `(slot, dword)`, optionally offset in bytes and
    /// shifted right by 5 (`byte_shift`), or offset directly in descriptor indices.
    RootConstant { slot: u8, dword: u8, byte_shift: bool, offset: u32, writes: bool },
    /// Fixed constant heap index `index`.
    Fixed { index: u32, writes: bool },
}

/// Resource-heap access summary of a single shader stage (`Binding::of`).
/// `unbounded_textures` / `unbounded_buffers` split bindless kinds (fail closed by default).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageHeapAccess {
    /// Whether this stage has any unbounded resource-heap read or write.
    pub unbounded: bool,
    /// Whether any unbounded resource-heap handle in this stage is an unordered-access view.
    pub unbounded_writes: bool,
    /// Unbounded texture/sampler descriptors (`ResourceKind` 1..=9).
    pub unbounded_textures: bool,
    /// Unbounded buffer/CBV/typed-buffer/RTAS/unknown descriptors.
    pub unbounded_buffers: bool,
    /// Deduplicated statically-bounded resource-heap accesses of this stage.
    pub bounded: Vec<StageHeapElem>,
}

impl Default for StageHeapAccess {
    fn default() -> Self {
        StageHeapAccess {
            unbounded: true,
            unbounded_writes: true,
            unbounded_textures: true,
            unbounded_buffers: true,
            bounded: Vec::new(),
        }
    }
}

impl StageHeapAccess {
    /// Proven: no unbounded resource-heap accesses of any kind.
    pub fn none() -> Self {
        StageHeapAccess {
            unbounded: false,
            unbounded_writes: false,
            unbounded_textures: false,
            unbounded_buffers: false,
            bounded: Vec::new(),
        }
    }

    #[inline]
    pub fn effective_unbounded_textures(&self) -> bool {
        self.unbounded && self.unbounded_textures
    }

    #[inline]
    pub fn effective_unbounded_buffers(&self) -> bool {
        self.unbounded && self.unbounded_buffers
    }

    pub(super) fn bound_root_pairs_into(
        &self,
        root: &RootArgs,
        out: &mut Vec<(usize, bool)>,
    ) -> bool {
        out.clear();
        for &elem in &self.bounded {
            match elem {
                StageHeapElem::RootPair { dword, writes } => {
                    let at = dword as usize * 4;
                    let Some(bytes) = root.0.get(at..at + 4).and_then(|s| s.try_into().ok()) else {
                        out.clear();
                        return false;
                    };
                    let index = u32::from_le_bytes(bytes);
                    out.push((index as usize, writes));
                }
                StageHeapElem::Pairs { .. } => {
                    out.clear();
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    pub(super) fn bound_root_pairs(&self, root: &RootArgs) -> Option<Vec<(usize, bool)>> {
        let mut views = Vec::new();
        self.bound_root_pairs_into(root, &mut views).then_some(views)
    }
}

/// A root view's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Cbv,
    Srv,
    Uav,
}

impl Binding {
    /// Whether this stage has any unbounded texture descriptor-heap accesses.
    #[inline]
    pub fn effective_unbounded_textures(&self) -> bool {
        self.heap_access.unbounded && self.unbounded_textures
    }

    /// Whether this stage has any unbounded buffer descriptor-heap accesses.
    #[inline]
    pub fn effective_unbounded_buffers(&self) -> bool {
        self.heap_access.unbounded && self.unbounded_buffers
    }

    /// Whether this stage has any unbounded typed-buffer descriptor-heap accesses.
    #[inline]
    pub fn effective_unbounded_typed_buffers(&self) -> bool {
        self.typed_buffers && self.unbounded_typed_buffers
    }

    /// Effective bindless UAV write domain mask (`0` when no unbounded writes, else bit 0 = buffers,
    /// bit 1 = textures; fail-closed to `HEAP_WRITE_BOTH` if unproved).
    #[inline]
    pub fn effective_unbounded_write_mask(&self) -> u8 {
        if !self.heap_access.unbounded_writes {
            0
        } else if self.unbounded_write_mask != 0 {
            self.unbounded_write_mask
        } else {
            baremetal_backend::backend::HEAP_WRITE_BOTH
        }
    }

    pub fn of(shader: &baremetal_shader::emit::HostShader) -> Binding {
        let info = analyze_dxil(&shader.dxil, &shader.user_data, shader.stage == baremetal_shader::HwStage::Cs);
        let shader_access = shader.stage_heap_access();
        // Prefer a proven texture/buffer split from either classifier. Fail closed to buffers
        // only when an unbounded access is unannotated/unknown — never treat texture-only
        // bindless as `unbounded_buffers` just because list/shader index resolvers disagree.
        let mut heap_access = info.heap_access;
        let mut unbounded_buffer_writes = info.unbounded_buffer_writes;
        let mut unbounded_texture_writes = info.unbounded_texture_writes;
        if !heap_access.unbounded && shader_access.any_unbounded() {
            heap_access.unbounded = true;
            heap_access.unbounded_writes |= shader_access.unbounded_writes;
            heap_access.unbounded_textures = shader_access.unbounded_textures;
            heap_access.unbounded_buffers = shader_access.unbounded_buffers;
            unbounded_buffer_writes |= shader_access.unbounded_buffer_writes;
            unbounded_texture_writes |= shader_access.unbounded_texture_writes;
        } else if heap_access.unbounded && shader_access.any_unbounded() {
            heap_access.unbounded_textures |= shader_access.unbounded_textures;
            heap_access.unbounded_buffers |= shader_access.unbounded_buffers;
            heap_access.unbounded_writes |= shader_access.unbounded_writes;
            unbounded_buffer_writes |= shader_access.unbounded_buffer_writes;
            unbounded_texture_writes |= shader_access.unbounded_texture_writes;
        }
        let (unbounded_textures, unbounded_buffers) = if !heap_access.unbounded {
            (false, false)
        } else {
            (heap_access.unbounded_textures, heap_access.unbounded_buffers)
        };
        let unbounded_typed_buffers = info.typed_buffers
            && (info.unbounded_typed_buffers || shader_access.unbounded_typed_buffers);
        let unbounded_write_mask = if !heap_access.unbounded_writes {
            0
        } else {
            let mut m = 0u8;
            if unbounded_buffer_writes {
                m |= baremetal_backend::backend::HEAP_WRITE_BUFFERS;
            }
            if unbounded_texture_writes && info.writes_textures {
                m |= baremetal_backend::backend::HEAP_WRITE_TEXTURES;
            }
            // TypedBuffer UAV stores write Metal texture views; buffer-only write mask would
            // let CONCURRENT_RUN race a later image sample (per-pixel SPECKLE).
            if m & baremetal_backend::backend::HEAP_WRITE_TEXTURES == 0
                && info.writes_textures
                && info.typed_buffers
                && unbounded_buffer_writes
            {
                m |= baremetal_backend::backend::HEAP_WRITE_TEXTURES;
            }
            if m != 0 { m } else { baremetal_backend::backend::HEAP_WRITE_BOTH }
        };
        let typed_buffers = info.typed_buffers;
        let typed_buf_masks = info.typed_buf_masks;
        Binding {
            dwords: shader.user_data_dwords() as usize,
            user_data: shader.user_data.clone(),
            views: shader
                .root_cbvs
                .iter()
                .map(|&r| (r, View::Cbv))
                .chain(shader.root_srvs.iter().map(|&r| (r, View::Srv)))
                .chain(shader.root_uavs.iter().map(|&r| (r, View::Uav)))
                .collect(),
            memory: shader.memory,
            view_addresses: shader.view_addresses,
            sampler_words: shader.sampler_words,
            // The host translates without write marks: `view_marks` is the lock words.
            atomic_locks: shader.view_marks,
            ps: None,
            root_views: shader.user_data.iter().any(|u| {
                u.root == baremetal_shader::RootType::Descriptor
                    && u.dword >= baremetal_shader::emit::ROOT_SRV_VIEW
            }),
            static_samplers: shader
                .static_samplers
                .iter()
                .map(|s| {
                    // Anisotropic filtering with a point mip filter becomes linear-mip, as on
                    // D3D12 devices without it.
                    let [u, v, w] = s.address;
                    [s.filter_for_host(false), u, v, w, s.mip_lod_bias.to_bits(), s.max_anisotropy, s.comparison, s.border, s.min_lod.to_bits(), s.max_lod.to_bits()]
                })
                .collect(),
            table_entries: shader
                .table_entries
                .iter()
                .map(|&(slot, count)| (slot, count as usize))
                .collect(),
            typed_buffers,
            reads_typed_buffers: info.reads_typed_buffers,
            heap_typed_buffers: typed_buffers && shader.heap && typed_buf_masks.is_none(),
            typed_buf_masks,
            heap: shader.heap,
            heap_access,
            unbounded_textures,
            unbounded_buffers,
            unbounded_typed_buffers,
            unbounded_write_mask,
            buffer_only: info.buffer_only,
            writes_textures: info.writes_textures,
            texture_indices: info.texture_indices,
            ps_heap_access: None,
            split_mesh: false,
            name: "".into(),
            shader_hash: None,
            rect_strip: false,
            uses_hw_rt: shader.uses_hw_rt,
            tlas_root_offset: shader.uses_hw_rt.then_some(
                baremetal_shader::emit::USER_HW_RT_TLAS.saturating_mul(4),
            ),
            has_buffer_uav: info.has_buffer_uav || !shader.root_uavs.is_empty(),
            bake_buf_masks: info.bake_buf_masks,
            bake_meta_cache: BakeMetaCell::default(),
        }
    }

    /// The root signature the converter lays the argument buffer out by, in the order
    /// `NativeHost::translated_args` fills it: the user-data block, the views, the page table, the
    /// view addresses, the sampler words, the atomic locks.
    /// `None` when the shader has no arguments (it takes its own signature, if it has one).
    pub fn layout(&self) -> Option<RootLayout> {
        use baremetal_shader::emit::{MEMORY_SPACE, ROOT_CBV_SPACE, USER_DATA_SPACE};
        let mut params = Vec::new();
        if self.dwords > 0 {
            params.push(RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: self.dwords as u32,
            });
        }
        for &(slot, kind) in &self.views {
            let (register, space) = (u32::from(slot), ROOT_CBV_SPACE);
            params.push(match kind {
                View::Cbv => RootParam::Cbv { register, space },
                View::Srv => RootParam::Srv { register, space },
                View::Uav => RootParam::Uav { register, space },
            });
        }
        if self.memory {
            params.push(RootParam::Srv {
                register: 0,
                space: MEMORY_SPACE,
            });
        }
        if self.view_addresses {
            params.push(RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            });
        }
        if self.sampler_words {
            params.push(RootParam::Srv {
                register: baremetal_shader::emit::SAMPLER_WORDS_REG,
                space: MEMORY_SPACE,
            });
        }
        if self.atomic_locks {
            params.push(RootParam::Uav {
                register: baremetal_shader::emit::VIEW_WRITES,
                space: MEMORY_SPACE,
            });
        }
        (!params.is_empty() || !self.static_samplers.is_empty() || self.uses_hw_rt).then(|| RootLayout {
            params,
            bounds_checked: self.needs_bounds_check(),
            static_samplers: self.static_samplers.clone(),
            uses_hw_rt: self.uses_hw_rt,
            tlas_root_offset: self.tlas_root_offset,
            shader_hash: self.shader_hash,
        })
    }

    /// Parses a stage's 16-hex console container BLAKE3 hash from pipeline labels like
    /// `"compute 13fe788a3c12362f"`, `"vertex <h16> pixel <h16>"`, or `"mesh <h16>"`.
    pub(crate) fn parse_stage_hash(name: &str, stage: &str) -> Option<u64> {
        let mut tokens = name.split_whitespace();
        while let Some(tok) = tokens.next() {
            if tok == stage
                && let Some(hex) = tokens.next()
                && hex.len() == 16
                && let Ok(h) = u64::from_str_radix(hex, 16)
            {
                return Some(h);
            }
        }
        None
    }

    /// Whether Apple Metal Shader Converter must emit explicit `IRCompatibilityFlagBoundsCheck`
    /// bounds checks on buffer accesses for this shader.
    ///
    /// Kept enabled for:
    /// - Shaders binding the title page table (`memory`), where unmapped 64 KiB pages are size-0 views.
    /// - Shaders using `atomic_locks` (`VIEW_WRITES`) or writing to any buffer UAV (`has_buffer_uav`),
    ///   so stores through a null (size-0) buffer UAV are dropped rather than writing the shared null page.
    /// - The two irradiance-cache compute shaders (`24da8a76ee9d2bda` and `655606bde02cfb00`)
    ///   that intentionally index past the end of the probe list with a sentinel and rely on
    ///   D3D12 returning zeros.
    ///
    /// Safe to disable for all other graphics and compute shaders (including those reading the
    /// host-allocated contiguous `view_addresses` table and texture-only UAV shaders, which
    /// Metal's texture unit bounds-checks in hardware).
    pub(crate) fn needs_bounds_check(&self) -> bool {
        self.memory
            || self.atomic_locks
            || self.has_buffer_uav
            || self.name.contains("24da8a76ee9d2bda")
            || self.name.contains("655606bde02cfb00")
    }
}

pub(crate) fn combine_typed_buf_masks(
    a: Option<[u64; 16]>,
    b: Option<[u64; 16]>,
) -> Option<[u64; 16]> {
    let (mut a, b) = (a?, b?);
    for (x, y) in a.iter_mut().zip(b) {
        *x |= y;
    }
    Some(a)
}

struct DxilInfo {
    typed_buffers: bool,
    reads_typed_buffers: bool,
    typed_buf_masks: Option<[u64; 16]>,
    unbounded_typed_buffers: bool,
    buffer_only: bool,
    writes_textures: bool,
    unbounded_buffer_writes: bool,
    unbounded_texture_writes: bool,
    heap_access: StageHeapAccess,
    texture_indices: Vec<StageTextureIndex>,
    has_buffer_uav: bool,
    bake_buf_masks: Option<[u64; 16]>,
}

/// Allowlist of DXIL `dx.op.*` intrinsics that never mutate a texture or typed-buffer UAV.
/// Any `dx.op.*` outside the recognized write ops and this allowlist fails `no_texture_writes`
/// and `buffer_only` closed in [`scan_dxil_info`].
fn is_known_non_writing_dxil_op(name: &[u8]) -> bool {
    name.starts_with(b"dx.op.rawBufferLoad.")
        || name.starts_with(b"dx.op.cbufferLoadLegacy.")
        || name.starts_with(b"dx.op.cbufferLoad.")
        || name.starts_with(b"dx.op.calculateLOD.")
        || name == b"dx.op.checkAccessFullyMapped"
        || name.starts_with(b"dx.op.unary.")
        || name.starts_with(b"dx.op.unaryBits.")
        || name.starts_with(b"dx.op.binary.")
        || name.starts_with(b"dx.op.binaryWithTwoOutputs.")
        || name.starts_with(b"dx.op.tertiary.")
        || name.starts_with(b"dx.op.quaternary.")
        || name.starts_with(b"dx.op.isSpecialFloat.")
        || name.starts_with(b"dx.op.dot2.")
        || name.starts_with(b"dx.op.dot3.")
        || name.starts_with(b"dx.op.dot4.")
        || name.starts_with(b"dx.op.dot2AddHalf.")
        || name.starts_with(b"dx.op.dot4AddPacked.")
        || name == b"dx.op.legacyF32ToF16"
        || name == b"dx.op.legacyF16ToF32"
        || name == b"dx.op.makeDouble"
        || name == b"dx.op.splitDouble"
        || name.starts_with(b"dx.op.threadId.")
        || name.starts_with(b"dx.op.threadIdInGroup.")
        || name.starts_with(b"dx.op.groupId.")
        || name.starts_with(b"dx.op.flattenedThreadIdInGroup.")
        || name == b"dx.op.barrier"
        || name.starts_with(b"dx.op.barrier.")
        || name.starts_with(b"dx.op.wave")
        || name.starts_with(b"dx.op.quad")
        || name == b"dx.op.allocateRayQuery"
        || name.starts_with(b"dx.op.rayQuery_")
        || name.starts_with(b"dx.op.loadInput.")
        || name.starts_with(b"dx.op.storeOutput.")
        || name.starts_with(b"dx.op.storeVertexOutput.")
        || name.starts_with(b"dx.op.storePrimitiveOutput.")
        || name == b"dx.op.emitIndices"
        || name == b"dx.op.setMeshOutputCounts"
        || name == b"dx.op.emitStream"
        || name == b"dx.op.cutStream"
        || name == b"dx.op.discard"
        || name == b"dx.op.isHelperLane"
        || name.starts_with(b"dx.op.isHelperLane.")
        || name.starts_with(b"dx.op.coverage.")
        || name.starts_with(b"dx.op.sampleIndex.")
        || name.starts_with(b"dx.op.attributeAtVertex.")
        || name.starts_with(b"dx.op.eval")
        || name.starts_with(b"dx.op.deriv")
}

/// DXIL `ResourceKind` 1..=9 are textures/samplers; everything else (incl. unknown) is buffer-like.
const fn dxil_texture_kind(kind: u32) -> bool {
    matches!(kind, 1..=9)
}

/// Inspects a DXBC-wrapped DXIL module emitted by `baremetal-shader` for:
/// 1. `TypedBuffer` operations (`dx.op.bufferLoad.*`, `dx.op.bufferStore.*`, or `dx.op.getDimensions`
///    on `ResourceProperties` kind `10`), and
/// 2. Every resource `dx.op.createHandleFromHeap` / `dx.op.annotateHandle` call, proving which heap
///    entries are statically bounded (`Table`, `Pairs`, `Fixed`) vs unbounded (`unbounded`).
///
/// Defaults conservatively on unrecognized or abbreviated bitcode.
fn analyze_dxil(dxil: &[u8], user_data: &[baremetal_shader::emit::UserData], prove_buffer_only: bool) -> DxilInfo {
    baremetal_backend::dxil::dxil_bitcode(dxil)
        .and_then(|bc| {
            let info = scan_dxil_info(bc, user_data, prove_buffer_only);
            if info.is_none() && prove_buffer_only {
                // A program the scope check cannot decode can still use legacy binding analysis.
                scan_dxil_info(bc, user_data, false)
            } else {
                info
            }
        })
        .unwrap_or(DxilInfo {
            typed_buffers: true,
            reads_typed_buffers: true,
            typed_buf_masks: None,
            unbounded_typed_buffers: true,
            buffer_only: false,
            writes_textures: true,
            unbounded_buffer_writes: true,
            unbounded_texture_writes: true,
            heap_access: StageHeapAccess::default(),
            texture_indices: Vec::new(),
            has_buffer_uav: true,
            bake_buf_masks: None,
        })
}

#[allow(clippy::too_many_arguments)]
fn classify_unbounded_handle(
    annotated: bool,
    has_texture: bool,
    has_buffer: bool,
    unknown: bool,
    writes: bool,
    texture_writes: bool,
    buffer_writes: bool,
    textures: &mut bool,
    buffers: &mut bool,
    unbounded_writes: &mut bool,
    unbounded_texture_writes: &mut bool,
    unbounded_buffer_writes: &mut bool,
) {
    if !annotated || unknown || (!has_texture && !has_buffer) {
        *textures = true;
        *buffers = true;
        *unbounded_writes = true;
        *unbounded_texture_writes = true;
        *unbounded_buffer_writes = true;
    } else {
        *textures |= has_texture;
        *buffers |= has_buffer;
        *unbounded_writes |= writes || texture_writes || buffer_writes;
        *unbounded_texture_writes |= texture_writes;
        *unbounded_buffer_writes |= buffer_writes;
    }
}

fn decode_signed(raw: u64) -> i64 {
    if raw & 1 == 0 {
        (raw >> 1) as i64
    } else {
        -((raw >> 1) as i64)
    }
}

fn dedup_stage_elems(elems: &mut Vec<StageHeapElem>) {
    let key = |e: &StageHeapElem| match *e {
        StageHeapElem::Table { slot, offset, writes } => (0u8, slot, 0u16, offset, !writes),
        StageHeapElem::Pairs { writes } => (1, 0, 0, 0, !writes),
        StageHeapElem::RootPair { dword, writes } => (1, 1, 0, dword, !writes),
        StageHeapElem::Fixed { index, writes } => (2, 0, 0, index, !writes),
        StageHeapElem::RootConstant { slot, dword, byte_shift, offset, writes } => (
            3,
            slot,
            u16::from(dword) | (u16::from(byte_shift) << 8),
            offset,
            !writes,
        ),
    };
    elems.sort_unstable_by_key(key);
    elems.dedup_by(|b, a| {
        let ka = key(a);
        let kb = key(b);
        (ka.0, ka.1, ka.2, ka.3) == (kb.0, kb.1, kb.2, kb.3)
    });
}

fn scan_dxil_info(
    bc: &[u8],
    user_data: &[baremetal_shader::emit::UserData],
    prove_buffer_only: bool,
) -> Option<DxilInfo> {
    use baremetal_shader::RootType;
    use baremetal_shader::emit::{
        HEAP_VIEWS, MEMORY_SPACE, ROOT_SRV_VIEW, ROOT_UAV_VIEW, USER_DATA_SPACE,
    };

    #[derive(Clone, Copy)]
    enum PendingStruct {
        None,
        Props,
        Bind,
    }

    #[derive(Clone, Copy)]
    enum Node {
        Other,
        UserCbv,
        Or(u32, u32),
        MemoryTable,
        BindingHandle,
        AnnotatedBinding { kind: u8 },
        AnnotatedBindingUnknown,
        HeapHandle(u32),
        AnnotatedHeap { hh_idx: u32, kind: u8, is_uav: bool },
        AnnotatedHeapUnknown(u32),
        UserRow(u32),
        UserDword(u32),
        MemLoadVec,
        RawLoad { index: u32, offset: u32 },
        RawWord { index: u32, offset: u32 },
        RawBits { index: u32, offset: u32 },
        MemLoadF32,
        PairIndex,
        Add(u32, u32),
        Sub(u32, u32),
        LShr(u32, u32),
        Shl(u32, u32),
        And(u32, u32),
        Select(u32, u32),
        Phi(u32, u16),
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WriteOpKind {
        Texture,
        TypedBuffer,
        RawBuffer,
        Atomic,
    }

    struct HeapHandle {
        index: u32,
        annotated: bool,
        writes: bool,
        texture_writes: bool,
        buffer_writes: bool,
        sampled: bool,
        typed_buffer: bool,
        texture_or_sampler: bool,
        other_kind: bool,
        has_texture: bool,
        has_buffer: bool,
        unknown_props: bool,
    }

    use baremetal_backend::dxil::BitReader;

    let total_bits = bc.len().checked_mul(8)?;
    let mut r = BitReader { words: bc, bit: 0 };
    if r.bits(2, total_bits)? != 1 || r.vbr(8, total_bits)? != 8 {
        return None;
    }
    let mod_w = r.vbr(4, total_bits)? as u32;
    r.align32();
    let mod_words = r.bits(32, total_bits)? as usize;
    let mod_end = r.bit.checked_add(mod_words.checked_mul(32)?)?;
    if mod_end > total_bits {
        return None;
    }

    let mut void_ty: Option<u64> = None;
    let mut props_ty: Option<u64> = None;
    let mut bind_ty: Option<u64> = None;
    let mut func_types: Vec<Option<(bool, u32)>> = Vec::new();
    let mut defined_func_tys: Vec<u64> = Vec::new();
    let mut func_idx = 0usize;
    let mut value_base = 0u64;
    let mut const_int: Vec<Option<u32>> = Vec::new();
    let mut res_props: Vec<Option<u32>> = Vec::new();
    let mut res_bind: Vec<Option<(u32, u32, u8)>> = Vec::new();
    let mut has_typed_props = false;
    let mut has_buf_load = false;
    let mut has_buf_store = false;
    let mut has_get_dims = false;
    let mut buffer_only = prove_buffer_only;
    let mut no_texture_writes = prove_buffer_only;
    let mut seen_symtab = false;
    let mut fn_create_from_binding: Option<u64> = None;
    let mut fn_create_from_heap: Option<u64> = None;
    let mut fn_annotate: Option<u64> = None;
    let mut fn_cbuf_load_i32: Option<u64> = None;
    let mut fn_raw_buf_load_f32: Option<u64> = None;
    let mut texture_reads = Vec::new();
    let mut write_fns: Vec<(u64, WriteOpKind)> = Vec::new();
    let mut stage_unbounded = false;
    let mut stage_unbounded_writes = false;
    let mut stage_unbounded_textures = false;
    let mut stage_unbounded_buffers = false;
    let mut stage_unbounded_texture_writes = false;
    let mut stage_unbounded_buffer_writes = false;
    let mut stage_bounded: Vec<StageHeapElem> = Vec::new();
    let mut has_buffer_uav = false;
    let mut typed_buf_masks = [0u64; 16];
    let mut typed_buf_unbounded = false;
    let mut stage_unbounded_typed_buffers = false;
    let mut bake_buf_masks = [0u64; 16];
    let mut bake_buf_unbounded = false;
    let mut texture_indices = Vec::new();
    let mut scratch = Vec::new();
    let mut ops = Vec::new();

    while r.bit < mod_end {
        match r.bits(mod_w, mod_end)? {
            0 => break,
            3 => {
                let code = r.vbr(6, mod_end)?;
                let n = r.vbr(6, mod_end)? as usize;
                ops.clear();
                for _ in 0..n {
                    ops.push(r.vbr(6, mod_end)?);
                }
                if code == 7 {
                    value_base += 1;
                } else if code == 8 {
                    value_base += 1;
                    if ops.len() >= 3 && ops[2] == 0 {
                        defined_func_tys.push(ops[0]);
                    }
                }
            }
            1 => {
                let sub_id = r.vbr(8, mod_end)?;
                let sub_w = r.vbr(4, mod_end)? as u32;
                r.align32();
                let sub_words = r.bits(32, mod_end)? as usize;
                let sub_end = r.bit.checked_add(sub_words.checked_mul(32)?)?;
                if sub_end > mod_end {
                    return None;
                }
                match sub_id {
                    // TYPE_BLOCK: locate `void`, `ResourceProperties`, `ResBind`, and function types.
                    17 => {
                        let (mut ty_idx, mut pending) = (0u64, PendingStruct::None);
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 19 {
                                        scratch.clear();
                                        for _ in 0..n {
                                            scratch.push(r.vbr(6, sub_end)? as u8);
                                        }
                                        pending = if scratch == b"dx.types.ResourceProperties" {
                                            PendingStruct::Props
                                        } else if scratch == b"dx.types.ResBind" {
                                            PendingStruct::Bind
                                        } else {
                                            PendingStruct::None
                                        };
                                    } else {
                                        ops.clear();
                                        for _ in 0..n {
                                            ops.push(r.vbr(6, sub_end)?);
                                        }
                                        if code != 1 {
                                            let fty = if code == 2 {
                                                void_ty = Some(ty_idx);
                                                None
                                            } else if code == 20 {
                                                match pending {
                                                    PendingStruct::Props => props_ty = Some(ty_idx),
                                                    PendingStruct::Bind => bind_ty = Some(ty_idx),
                                                    PendingStruct::None => {}
                                                }
                                                None
                                            } else if code == 21 && ops.len() >= 2 {
                                                Some((Some(ops[1]) == void_ty, (ops.len() - 2) as u32))
                                            } else {
                                                None
                                            };
                                            func_types.push(fty);
                                            pending = PendingStruct::None;
                                            ty_idx += 1;
                                        }
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // CONSTANTS_BLOCK: record integer constants, `ResourceProperties`, and `ResBind`.
                    11 => {
                        let mut cur_ty = None;
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    ops.clear();
                                    for _ in 0..n {
                                        ops.push(r.vbr(6, sub_end)?);
                                    }
                                    if code == 1 && !ops.is_empty() {
                                        cur_ty = Some(ops[0]);
                                    } else if code == 2 {
                                        const_int.push(Some(0));
                                        res_props.push((cur_ty == props_ty && props_ty.is_some()).then_some(0));
                                        res_bind.push((cur_ty == bind_ty && bind_ty.is_some()).then_some((0, 0, 0)));
                                    } else if code == 4 && !ops.is_empty() {
                                        let val = decode_signed(ops[0]) as u32;
                                        const_int.push(Some(val));
                                        res_props.push(None);
                                        res_bind.push(None);
                                    } else if code == 7 {
                                        let int_at = |id: u64, ci: &[Option<u32>]| {
                                            id.checked_sub(value_base)
                                                .and_then(|k| ci.get(k as usize).copied().flatten())
                                        };
                                        let p = if cur_ty == props_ty && props_ty.is_some() && !ops.is_empty() {
                                            int_at(ops[0], &const_int)
                                        } else {
                                            None
                                        };
                                        if let Some(p0) = p && (p0 & 0xFF) == 10 {
                                            has_typed_props = true;
                                        }
                                        let b = if cur_ty == bind_ty && bind_ty.is_some() && ops.len() >= 4 {
                                            match (int_at(ops[0], &const_int), int_at(ops[2], &const_int), int_at(ops[3], &const_int)) {
                                                (Some(lo), Some(sp), Some(cl)) => Some((lo, sp, cl as u8)),
                                                _ => None,
                                            }
                                        } else {
                                            None
                                        };
                                        const_int.push(None);
                                        res_props.push(p);
                                        res_bind.push(b);
                                    } else {
                                        const_int.push(None);
                                        res_props.push(None);
                                        res_bind.push(None);
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // VALUE_SYMTAB_BLOCK: inspect kept `dx.op.*` declarations.
                    14 => {
                        seen_symtab = true;
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 1 && n >= 1 {
                                        let val_id = r.vbr(6, sub_end)?;
                                        scratch.clear();
                                        for _ in 1..n {
                                            scratch.push(r.vbr(6, sub_end)? as u8);
                                        }
                                        if scratch.starts_with(b"dx.op.bufferLoad.") {
                                            has_buf_load = true;
                                        } else if scratch.starts_with(b"dx.op.bufferStore.") {
                                            has_buf_store = true;
                                            write_fns.push((val_id, WriteOpKind::TypedBuffer));
                                        } else if scratch == b"dx.op.getDimensions" {
                                            has_get_dims = true;
                                        } else if scratch == b"dx.op.createHandleFromBinding" {
                                            fn_create_from_binding = Some(val_id);
                                        } else if scratch == b"dx.op.createHandleFromHeap" {
                                            fn_create_from_heap = Some(val_id);
                                        } else if scratch.starts_with(b"dx.op.createHandle") {
                                            buffer_only = false;
                                            no_texture_writes = false;
                                            typed_buf_unbounded = true;
                                        } else if scratch == b"dx.op.annotateHandle" {
                                            fn_annotate = Some(val_id);
                                        } else if scratch == b"dx.op.cbufferLoadLegacy.i32" {
                                            fn_cbuf_load_i32 = Some(val_id);
                                        } else if scratch == b"dx.op.rawBufferLoad.f32" {
                                            fn_raw_buf_load_f32 = Some(val_id);
                                        } else if scratch.starts_with(b"dx.op.textureLoad.")
                                            || scratch.starts_with(b"dx.op.textureGather")
                                            || scratch.starts_with(b"dx.op.sample")
                                        {
                                            texture_reads.push(val_id);
                                        } else if scratch.starts_with(b"dx.op.textureStore.")
                                            || scratch.starts_with(b"dx.op.textureStoreSample.")
                                        {
                                            write_fns.push((val_id, WriteOpKind::Texture));
                                        } else if scratch.starts_with(b"dx.op.rawBufferStore.")
                                            || scratch == b"dx.op.bufferUpdateCounter"
                                        {
                                            write_fns.push((val_id, WriteOpKind::RawBuffer));
                                        } else if scratch.starts_with(b"dx.op.atomicBinOp.")
                                            || scratch.starts_with(b"dx.op.atomicCompareExchange.")
                                        {
                                            write_fns.push((val_id, WriteOpKind::Atomic));
                                        } else if scratch.starts_with(b"dx.op.")
                                            && !is_known_non_writing_dxil_op(&scratch)
                                        {
                                            // Fail closed on unrecognized DXIL intrinsics (e.g.
                                            // `dx.op.writeSamplerFeedback*` or future UAV stores)
                                            // so `writes_textures == false` is mathematically sound.
                                            buffer_only = false;
                                            no_texture_writes = false;
                                        }
                                    } else {
                                        for _ in 0..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // FUNCTION_BLOCK: trace every resource `createHandleFromHeap` index expression.
                    12 => {
                        if !seen_symtab {
                            return None;
                        }
                        let fty = *defined_func_tys.get(func_idx)?;
                        func_idx += 1;
                        if fn_create_from_heap.is_none() {
                            typed_buf_unbounded = true;
                            if !buffer_only && !no_texture_writes {
                                r.bit = sub_end;
                                continue;
                            }
                        }
                        let (_, n_params) = (*func_types.get(fty as usize)?)?;
                        let inst_base = value_base
                            .checked_add(const_int.len() as u64)?
                            .checked_add(u64::from(n_params))?;
                        let mut inst_id = inst_base;
                        let mut nodes: Vec<Node> = Vec::new();
                        let mut phi_args: Vec<u32> = Vec::new();
                        let mut heap_handles: Vec<HeapHandle> = Vec::new();
                        let mut created_handles: Vec<u64> = Vec::new();
                        let mut unannotated = Vec::new();
                        let mut unannotated_binding: Vec<u32> = Vec::new();
                        let mut write_calls: Vec<(WriteOpKind, Option<u32>)> = Vec::new();

                        let const_raw = |id: u64| -> Option<u32> {
                            id.checked_sub(value_base)
                                .and_then(|k| const_int.get(k as usize).copied().flatten())
                        };
                        let props_raw = |id: u64| -> Option<u32> {
                            id.checked_sub(value_base)
                                .and_then(|k| res_props.get(k as usize).copied().flatten())
                        };
                        let bind_raw = |id: u64| -> Option<(u32, u32, u8)> {
                            id.checked_sub(value_base)
                                .and_then(|k| res_bind.get(k as usize).copied().flatten())
                        };

                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    ops.clear();
                                    for _ in 0..n {
                                        ops.push(r.vbr(6, sub_end)?);
                                    }
                                    let node_at = |id: u32, nodes: &[Node]| -> Option<Node> {
                                        u64::from(id)
                                            .checked_sub(inst_base)
                                            .and_then(|k| nodes.get(k as usize).copied())
                                    };
                                    match code {
                                        1 | 10 | 11 | 44 => {}
                                        2 => {
                                            if ops.len() < 3 {
                                                return None;
                                            }
                                            let a = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let b = u32::try_from(inst_id.checked_sub(ops[1])?).ok()?;
                                            let node = match ops[2] {
                                                0 => Node::Add(a, b),
                                                1 => Node::Sub(a, b),
                                                7 => Node::Shl(a, b),
                                                8 => Node::LShr(a, b),
                                                10 => Node::And(a, b),
                                                11 => Node::Or(a, b),
                                                _ => Node::Other,
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        3 => {
                                            if ops.is_empty() {
                                                return None;
                                            }
                                            let v = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let node = match node_at(v, &nodes) {
                                                Some(Node::MemLoadF32) => Node::PairIndex,
                                                Some(Node::RawWord { index, offset }) if ops.get(2) == Some(&11) => {
                                                    Node::RawBits { index, offset }
                                                }
                                                _ => Node::Other,
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        26 => {
                                            if ops.len() < 2 {
                                                return None;
                                            }
                                            let agg = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let idx = ops[1];
                                            let node = match node_at(agg, &nodes) {
                                                Some(Node::UserRow(row)) if idx < 4 => {
                                                    Node::UserDword(row * 4 + idx as u32)
                                                }
                                                Some(Node::MemLoadVec) if idx == 0 => Node::MemLoadF32,
                                                Some(Node::RawLoad { index, offset }) if idx == 0 => {
                                                    Node::RawWord { index, offset }
                                                }
                                                _ => Node::Other,
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        29 => {
                                            if ops.len() < 3 {
                                                return None;
                                            }
                                            let t = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let f = u32::try_from(inst_id.checked_sub(ops[1])?).ok()?;
                                            nodes.push(Node::Select(t, f));
                                            inst_id += 1;
                                        }
                                        16 => {
                                            if ops.is_empty() || !(ops.len() - 1).is_multiple_of(2) {
                                                return None;
                                            }
                                            let pairs = (ops.len() - 1) / 2;
                                            let start = u32::try_from(phi_args.len()).ok()?;
                                            let len = u16::try_from(pairs).ok()?;
                                            for k in 0..pairs {
                                                let srel = decode_signed(ops[1 + 2 * k]);
                                                let target = i64::try_from(inst_id).ok()?.checked_sub(srel)?;
                                                phi_args.push(u32::try_from(target).ok()?);
                                            }
                                            nodes.push(Node::Phi(start, len));
                                            inst_id += 1;
                                        }
                                        19 | 20 | 28 | 38 | 43 | 46 => {
                                            nodes.push(Node::Other);
                                            inst_id += 1;
                                        }
                                        34 => {
                                            if ops.len() < 4 || ops[1] & (1 << 15) == 0 {
                                                return None;
                                            }
                                            let (is_void, _) = (*func_types.get(ops[2] as usize)?)?;
                                            let callee = inst_id.checked_sub(ops[3])?;
                                            let arg = |k: usize| -> Option<u64> {
                                                inst_id.checked_sub(*ops.get(4 + k)?)
                                            };
                                            if let Some(&(_, write_kind)) =
                                                write_fns.iter().find(|&&(id, _)| id == callee)
                                            {
                                                let h_val =
                                                    arg(1).and_then(|v| u32::try_from(v).ok());
                                                write_calls.push((write_kind, h_val));
                                            }
                                            if is_void {
                                                continue;
                                            }
                                            // The emitter creates every resource handle through
                                            // these two ops and annotates it in the same function.
                                            // Kind 10 (typed buffers) can use a Metal texture view;
                                            // kind 16 (RTAccelerationStructure) is not a texture.
                                            if buffer_only || no_texture_writes {
                                                if Some(callee) == fn_create_from_binding || Some(callee) == fn_create_from_heap {
                                                    created_handles.push(inst_id);
                                                    unannotated.push(inst_id);
                                                } else if Some(callee) == fn_annotate {
                                                    let props = arg(2).and_then(props_raw);
                                                    let kind = props.map(|p| p & 0xff);
                                                    let is_buf_or_sampler = ops.len() == 7 && matches!(kind, Some(11..=14 | 16));
                                                    let known_kind = ops.len() == 7 && matches!(kind, Some(1..=16));
                                                    buffer_only &= is_buf_or_sampler;
                                                    if !known_kind {
                                                        no_texture_writes = false;
                                                    }
                                                    let handle = arg(1)?;
                                                    if let Some(i) = unannotated.iter().position(|&id| id == handle) {
                                                        unannotated.swap_remove(i);
                                                    } else if !created_handles.contains(&handle) {
                                                        buffer_only = false;
                                                        no_texture_writes = false;
                                                    }
                                                }
                                            }
                                            let node = if Some(callee) == fn_create_from_binding && ops.len() == 8 {
                                                let h_id = u32::try_from(inst_id).ok()?;
                                                unannotated_binding.push(h_id);
                                                match bind_raw(arg(1)?) {
                                                    Some((0, USER_DATA_SPACE, 2)) => Node::UserCbv,
                                                    Some((0, MEMORY_SPACE, 0)) => Node::MemoryTable,
                                                    _ => {
                                                        bake_buf_unbounded = true;
                                                        Node::BindingHandle
                                                    }
                                                }
                                            } else if Some(callee) == fn_annotate && ops.len() == 7 {
                                                let h_val = u32::try_from(arg(1)?).ok()?;
                                                let p_val = arg(2)?;
                                                let props = props_raw(p_val);
                                                let is_uav = props.is_none_or(|p| p & 0x1000 != 0);
                                                let kind = props.map(|p| p & 0xff);
                                                if is_uav && !matches!(kind, Some(1..=9 | 14)) {
                                                    has_buffer_uav = true;
                                                }
                                                let may_be_typed_kind = !matches!(kind, Some(1..=9 | 11..=16));
                                                match node_at(h_val, &nodes) {
                                                    Some(
                                                        Node::HeapHandle(hh_idx)
                                                        | Node::AnnotatedHeap { hh_idx, .. }
                                                        | Node::AnnotatedHeapUnknown(hh_idx),
                                                    ) => {
                                                        let handle = &mut heap_handles[hh_idx as usize];
                                                        handle.annotated = true;
                                                        handle.typed_buffer |= may_be_typed_kind;
                                                        // Hazard split uses ResourceKind 1..=9 as textures; bake/sbuf
                                                        // keeps the prior `1..=9 | 14` grouping for texture_or_sampler.
                                                        match kind {
                                                            Some(k) if dxil_texture_kind(k) => {
                                                                handle.has_texture = true;
                                                                if !is_uav {
                                                                    handle.texture_or_sampler = true;
                                                                } else {
                                                                    handle.other_kind = true;
                                                                }
                                                                if handle.unknown_props {
                                                                    Node::AnnotatedHeapUnknown(hh_idx)
                                                                } else {
                                                                    Node::AnnotatedHeap {
                                                                        hh_idx,
                                                                        kind: k as u8,
                                                                        is_uav,
                                                                    }
                                                                }
                                                            }
                                                            Some(14) => {
                                                                handle.has_buffer = true;
                                                                if !is_uav {
                                                                    handle.texture_or_sampler = true;
                                                                } else {
                                                                    handle.other_kind = true;
                                                                }
                                                                if handle.unknown_props {
                                                                    Node::AnnotatedHeapUnknown(hh_idx)
                                                                } else {
                                                                    Node::AnnotatedHeap {
                                                                        hh_idx,
                                                                        kind: 14,
                                                                        is_uav,
                                                                    }
                                                                }
                                                            }
                                                            Some(k @ 10..=16) => {
                                                                handle.has_buffer = true;
                                                                handle.other_kind = true;
                                                                if handle.unknown_props {
                                                                    Node::AnnotatedHeapUnknown(hh_idx)
                                                                } else {
                                                                    Node::AnnotatedHeap {
                                                                        hh_idx,
                                                                        kind: k as u8,
                                                                        is_uav,
                                                                    }
                                                                }
                                                            }
                                                            _ => {
                                                                handle.unknown_props = true;
                                                                handle.has_texture = true;
                                                                handle.has_buffer = true;
                                                                handle.writes = true;
                                                                handle.texture_writes = true;
                                                                handle.buffer_writes = true;
                                                                handle.other_kind = true;
                                                                Node::AnnotatedHeapUnknown(hh_idx)
                                                            }
                                                        }
                                                    }
                                                    Some(Node::UserCbv) => {
                                                        if let Some(i) = unannotated_binding.iter().position(|&id| id == h_val) {
                                                            unannotated_binding.swap_remove(i);
                                                        }
                                                        if may_be_typed_kind {
                                                            typed_buf_unbounded = true;
                                                            stage_unbounded_typed_buffers = true;
                                                        }
                                                        Node::UserCbv
                                                    }
                                                    Some(Node::MemoryTable) => {
                                                        if let Some(i) = unannotated_binding.iter().position(|&id| id == h_val) {
                                                            unannotated_binding.swap_remove(i);
                                                        }
                                                        if may_be_typed_kind {
                                                            typed_buf_unbounded = true;
                                                            stage_unbounded_typed_buffers = true;
                                                        }
                                                        Node::MemoryTable
                                                    }
                                                    Some(
                                                        Node::BindingHandle
                                                        | Node::AnnotatedBinding { .. }
                                                        | Node::AnnotatedBindingUnknown,
                                                    ) => {
                                                        if let Some(i) = unannotated_binding.iter().position(|&id| id == h_val) {
                                                            unannotated_binding.swap_remove(i);
                                                        }
                                                        if may_be_typed_kind {
                                                            typed_buf_unbounded = true;
                                                            stage_unbounded_typed_buffers = true;
                                                        }
                                                        match kind {
                                                            Some(k @ 1..=16) => Node::AnnotatedBinding { kind: k as u8 },
                                                            _ => Node::AnnotatedBindingUnknown,
                                                        }
                                                    }
                                                    _ => {
                                                        if let Some(i) = unannotated_binding.iter().position(|&id| id == h_val) {
                                                            unannotated_binding.swap_remove(i);
                                                        }
                                                        if may_be_typed_kind {
                                                            typed_buf_unbounded = true;
                                                            stage_unbounded_typed_buffers = true;
                                                        }
                                                        Node::Other
                                                    }
                                                }
                                            } else if Some(callee) == fn_cbuf_load_i32 && ops.len() == 7 {
                                                let cbv_h = u32::try_from(arg(1)?).ok()?;
                                                match (node_at(cbv_h, &nodes), const_raw(arg(2)?)) {
                                                    (Some(Node::UserCbv), Some(row)) => Node::UserRow(row),
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_raw_buf_load_f32 && ops.len() == 10 {
                                                let srv_h = u32::try_from(arg(1)?).ok()?;
                                                match node_at(srv_h, &nodes) {
                                                    Some(Node::MemoryTable) => Node::MemLoadVec,
                                                    Some(Node::AnnotatedHeap { hh_idx, kind: 11, is_uav: false })
                                                        if const_raw(arg(4)?) == Some(1) =>
                                                    {
                                                        Node::RawLoad {
                                                            index: heap_handles[hh_idx as usize].index,
                                                            offset: u32::try_from(arg(2)?).ok()?,
                                                        }
                                                    }
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_create_from_heap && ops.len() == 8 {
                                                let idx_val = u32::try_from(arg(1)?).ok()?;
                                                match const_raw(arg(2)?) {
                                                    Some(1 | u32::MAX) => Node::Other,
                                                    Some(0) => {
                                                        let hh_idx = u32::try_from(heap_handles.len()).ok()?;
                                                        heap_handles.push(HeapHandle {
                                                            index: idx_val,
                                                            annotated: false,
                                                            writes: false,
                                                            texture_writes: false,
                                                            buffer_writes: false,
                                                            sampled: false,
                                                            texture_or_sampler: false,
                                                            other_kind: false,
                                                            typed_buffer: false,
                                                            has_texture: false,
                                                            has_buffer: false,
                                                            unknown_props: false,
                                                        });
                                                        Node::HeapHandle(hh_idx)
                                                    }
                                                    _ => {
                                                        has_buffer_uav = true;
                                                        buffer_only = false;
                                                        no_texture_writes = false;
                                                        let hh_idx = u32::try_from(heap_handles.len()).ok()?;
                                                        heap_handles.push(HeapHandle {
                                                            index: idx_val,
                                                            annotated: false,
                                                            writes: true,
                                                            texture_writes: true,
                                                            buffer_writes: true,
                                                            sampled: false,
                                                            texture_or_sampler: false,
                                                            other_kind: true,
                                                            typed_buffer: true,
                                                            has_texture: true,
                                                            has_buffer: true,
                                                            unknown_props: true,
                                                        });
                                                        Node::HeapHandle(hh_idx)
                                                    }
                                                }
                                            } else {
                                                if Some(callee) == fn_create_from_binding
                                                    || Some(callee) == fn_create_from_heap
                                                    || Some(callee) == fn_annotate
                                                {
                                                    has_buffer_uav = true;
                                                    typed_buf_unbounded = true;
                                                    stage_unbounded_typed_buffers = true;
                                                    buffer_only = false;
                                                    no_texture_writes = false;
                                                }
                                                if texture_reads.contains(&callee)
                                                    && let Some(h) = arg(1).and_then(|id| u32::try_from(id).ok())
                                                    && let Some(Node::AnnotatedHeap { hh_idx, kind, is_uav: false }) =
                                                        node_at(h, &nodes)
                                                    && dxil_texture_kind(u32::from(kind))
                                                {
                                                    heap_handles[hh_idx as usize].sampled = true;
                                                }
                                                Node::Other
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        _ => return None,
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                        buffer_only &= unannotated.is_empty();
                        no_texture_writes &= unannotated.is_empty();
                        if !unannotated_binding.is_empty() {
                            typed_buf_unbounded = true;
                            stage_unbounded_typed_buffers = true;
                        }

                        let node_of = |id: u32| -> Option<Node> {
                            u64::from(id)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())
                        };
                        fn eval_const(
                            v: u32,
                            depth: u8,
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<u32> {
                            if depth > 16 {
                                return None;
                            }
                            if let Some(c) = u64::from(v)
                                .checked_sub(value_base)
                                .and_then(|k| const_int.get(k as usize).copied().flatten())
                            {
                                return Some(c);
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::Add(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        .wrapping_add(eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?),
                                ),
                                Node::Sub(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        .wrapping_sub(eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?),
                                ),
                                Node::And(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        & eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?,
                                ),
                                Node::Or(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        | eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?,
                                ),
                                Node::LShr(a, b) => {
                                    let s = eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?;
                                    (s < 32).then(|| {
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)
                                            .map(|x| x >> s)
                                    })?
                                }
                                _ => None,
                            }
                        }
                        fn eval_table_bytes(
                            v: u32,
                            depth: u8,
                            user_data: &[baremetal_shader::emit::UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<(u8, u32)> {
                            if depth > 16 {
                                return None;
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::UserDword(ud_idx) => user_data
                                    .iter()
                                    .find(|u| u.index == ud_idx && u.root == RootType::Table && u.dword == 0)
                                    .map(|u| (u.slot, 0)),
                                Node::Add(a, b) => {
                                    if let (Some((slot, off)), Some(k)) = (
                                        eval_table_bytes(a, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) {
                                        Some((slot, off.wrapping_add(k)))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_table_bytes(b, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                    ) {
                                        Some((slot, off.wrapping_add(k)))
                                    } else {
                                        None
                                    }
                                }
                                Node::Sub(a, b) => {
                                    let (slot, off) = eval_table_bytes(
                                        a, depth + 1, user_data, value_base, const_int, inst_base, nodes,
                                    )?;
                                    let k = eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?;
                                    Some((slot, off.wrapping_sub(k)))
                                }
                                Node::Or(a, b) => {
                                    if let (Some((slot, off)), Some(k)) = (
                                        eval_table_bytes(a, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) && (off & k) == 0 && k < 32
                                    {
                                        Some((slot, off | k))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_table_bytes(b, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                    ) && (off & k) == 0 && k < 32
                                    {
                                        Some((slot, off | k))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        fn eval_table_index(
                            v: u32,
                            depth: u8,
                            user_data: &[baremetal_shader::emit::UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<(u8, u32)> {
                            if depth > 16 {
                                return None;
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::LShr(addr, shift)
                                    if eval_const(shift, depth + 1, value_base, const_int, inst_base, nodes)
                                        == Some(5) =>
                                {
                                    let (slot, byte_off) = eval_table_bytes(
                                        addr, depth + 1, user_data, value_base, const_int, inst_base, nodes,
                                    )?;
                                    ((byte_off as i32) >= 0).then_some((slot, byte_off >> 5))
                                }
                                Node::Add(a, b) => {
                                    if let (Some((slot, off)), Some(k)) = (
                                        eval_table_index(a, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, off.checked_add(k)?))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_table_index(b, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, off.checked_add(k)?))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        fn eval_root_const_add(
                            v: u32,
                            depth: u8,
                            user_data: &[baremetal_shader::emit::UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<(u8, u8, u32)> {
                            if depth > 16 {
                                return None;
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::UserDword(ud_idx) => user_data
                                    .iter()
                                    .find(|u| {
                                        u.index == ud_idx
                                            && u.root == RootType::Constants
                                            && u.slot < 64
                                    })
                                    .and_then(|u| u8::try_from(u.dword).ok().map(|dw| (u.slot, dw, 0))),
                                Node::Add(a, b) => {
                                    if let (Some((slot, dword, off)), Some(k)) = (
                                        eval_root_const_add(
                                            a, depth + 1, user_data, value_base, const_int, inst_base, nodes,
                                        ),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, dword, off.checked_add(k)?))
                                    } else if let (Some(k), Some((slot, dword, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_root_const_add(
                                            b, depth + 1, user_data, value_base, const_int, inst_base, nodes,
                                        ),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, dword, off.checked_add(k)?))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        #[allow(clippy::too_many_arguments)]
                        fn resolve_index(
                            v: u32,
                            writes: bool,
                            user_data: &[baremetal_shader::emit::UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                            phi_args: &[u32],
                            visiting: &mut Vec<u32>,
                            seen: &mut Vec<u32>,
                            out: &mut Vec<StageHeapElem>,
                        ) -> bool {
                            if seen.contains(&v) {
                                return true;
                            }
                            if out.len() > 128 {
                                return false;
                            }
                            if let Some(c) = eval_const(v, 0, value_base, const_int, inst_base, nodes) {
                                out.push(StageHeapElem::Fixed { index: c, writes });
                                seen.push(v);
                                return true;
                            }
                            let Some(n) = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())
                            else {
                                return false;
                            };
                            let ok = match n {
                                Node::PairIndex => {
                                    out.push(StageHeapElem::Pairs { writes });
                                    true
                                }
                                Node::Add(a, b) => {
                                    let node_a = u64::from(a).checked_sub(inst_base).and_then(|k| nodes.get(k as usize).copied());
                                    let node_b = u64::from(b).checked_sub(inst_base).and_then(|k| nodes.get(k as usize).copied());
                                    let is_pair_plus_one = (matches!(node_a, Some(Node::PairIndex))
                                        && eval_const(b, 0, value_base, const_int, inst_base, nodes) == Some(1))
                                        || (eval_const(a, 0, value_base, const_int, inst_base, nodes) == Some(1)
                                            && matches!(node_b, Some(Node::PairIndex)));
                                    if is_pair_plus_one {
                                        out.push(StageHeapElem::Pairs { writes });
                                        true
                                    } else if let Some((slot, offset)) = eval_table_index(
                                        v, 0, user_data, value_base, const_int, inst_base, nodes,
                                    ) {
                                        out.push(StageHeapElem::Table { slot, offset, writes });
                                        true
                                    } else if let Some((slot, dword, offset)) = eval_root_const_add(
                                        v, 0, user_data, value_base, const_int, inst_base, nodes,
                                    ) {
                                        out.push(StageHeapElem::RootConstant {
                                            slot,
                                            dword,
                                            byte_shift: false,
                                            offset,
                                            writes,
                                        });
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::UserDword(ud_idx) => {
                                    let is_root_pair = user_data.iter().any(|u| {
                                        u.index == ud_idx
                                            && u.root == RootType::Descriptor
                                            && matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW)
                                    });
                                    if is_root_pair {
                                        out.push(StageHeapElem::RootPair { dword: ud_idx, writes });
                                        true
                                    } else if let Some((slot, dword, offset)) = eval_root_const_add(
                                        v, 0, user_data, value_base, const_int, inst_base, nodes,
                                    ) {
                                        out.push(StageHeapElem::RootConstant {
                                            slot,
                                            dword,
                                            byte_shift: false,
                                            offset,
                                            writes,
                                        });
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::LShr(addr, shift)
                                    if eval_const(shift, 0, value_base, const_int, inst_base, nodes) == Some(5) =>
                                {
                                    if let Some((slot, offset)) = eval_table_index(
                                        v, 0, user_data, value_base, const_int, inst_base, nodes,
                                    ) {
                                        out.push(StageHeapElem::Table { slot, offset, writes });
                                        true
                                    } else if let Some((slot, dword, byte_off)) = eval_root_const_add(
                                        addr, 0, user_data, value_base, const_int, inst_base, nodes,
                                    ) && (byte_off as i32) >= 0
                                    {
                                        out.push(StageHeapElem::RootConstant {
                                            slot,
                                            dword,
                                            byte_shift: true,
                                            offset: byte_off,
                                            writes,
                                        });
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::Or(a, b) => {
                                    let pair = if let (Some((slot, off)), Some(k)) = (
                                        eval_table_index(
                                            a, 0, user_data, value_base, const_int, inst_base, nodes,
                                        ),
                                        eval_const(b, 0, value_base, const_int, inst_base, nodes),
                                    ) {
                                        Some((slot, off, k))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, 0, value_base, const_int, inst_base, nodes),
                                        eval_table_index(
                                            b, 0, user_data, value_base, const_int, inst_base, nodes,
                                        ),
                                    ) {
                                        Some((slot, off, k))
                                    } else {
                                        None
                                    };
                                    if let Some((slot, off, k)) = pair
                                        && k.is_power_of_two()
                                        && k <= 64
                                        && let Some(off_hi) = off.checked_add(k)
                                    {
                                        out.push(StageHeapElem::Table { slot, offset: off, writes });
                                        out.push(StageHeapElem::Table { slot, offset: off_hi, writes });
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::Select(t, f) => {
                                    resolve_index(t, writes, user_data, value_base, const_int, inst_base, nodes, phi_args, visiting, seen, out)
                                        && resolve_index(f, writes, user_data, value_base, const_int, inst_base, nodes, phi_args, visiting, seen, out)
                                }
                                Node::Phi(start, len) => {
                                    if len == 0 || visiting.contains(&v) {
                                        return false;
                                    }
                                    visiting.push(v);
                                    let args = &phi_args[start as usize..start as usize + usize::from(len)];
                                    let all_ok = args.iter().all(|&arg| {
                                        resolve_index(arg, writes, user_data, value_base, const_int, inst_base, nodes, phi_args, visiting, seen, out)
                                    });
                                    visiting.pop();
                                    all_ok
                                }
                                _ => false,
                            };
                            if ok {
                                seen.push(v);
                            }
                            ok
                        }

                        let constant = |v| eval_const(v, 0, value_base, &const_int, inst_base, &nodes);
                        let skip_null_guard = |v| match node_of(v) {
                            Some(Node::Select(t, f)) if constant(t) == Some(HEAP_VIEWS - 1) => f,
                            _ => v,
                        };
                        fn strip_adds(
                            mut v: u32,
                            node: impl Fn(u32) -> Option<Node>,
                            constant: impl Fn(u32) -> Option<u32>,
                        ) -> Option<(u32, u32)> {
                            let mut offset = 0u32;
                            for _ in 0..16 {
                                let Some(Node::Add(a, b)) = node(v) else { return Some((v, offset)); };
                                if let Some(k) = constant(a) {
                                    offset = offset.wrapping_add(k);
                                    v = b;
                                } else {
                                    offset = offset.wrapping_add(constant(b)?);
                                    v = a;
                                }
                            }
                            None
                        }
                        // The raw table view a heap index names: (table slot, entry).
                        let raw_view = |index: u32| -> Option<(u8, u32)> {
                            let Node::LShr(table_byte, table_shift) = node_of(skip_null_guard(index))? else {
                                return None;
                            };
                            if constant(table_shift) != Some(5) {
                                return None;
                            }
                            let (table, table_offset) = eval_table_bytes(
                                table_byte, 0, user_data, value_base, &const_int, inst_base, &nodes,
                            )?;
                            if !table_offset.is_multiple_of(32) || (table_offset as i32) < 0 {
                                return None;
                            }
                            Some((table, table_offset >> 5))
                        };
                        // One raw dword load: its offset is a constant past a root constant or
                        // past a dword at a fixed offset of another raw table view (#230).
                        // Reject offsets that depend on lane values or additional data.
                        let loaded_word = |word: u32, picked: bool| -> Option<StageTextureIndex> {
                            let Node::RawBits { index, offset } = node_of(word)? else { return None };
                            let (table, entry) = raw_view(index)?;
                            // Constants, one base and at most one lane term `slot << k`, possibly
                            // or-ed with a constant below `1 << k` (#230).
                            let mut terms = vec![offset];
                            let (mut base, mut byte_offset, mut stride) = (None, 0u32, 0u32);
                            let shl_lane = |v: u32| -> Option<u32> {
                                let Node::Shl(x, k) = node_of(v)? else { return None };
                                let k = constant(k)?;
                                (constant(x).is_none() && (2..=8).contains(&k)).then_some(1 << k)
                            };
                            // A lane term may also be a phi whose arguments are all `slot << k`
                            // with the same `k` (the slot computed on two paths that merge).
                            let lane = |v: u32| -> Option<u32> {
                                match node_of(v)? {
                                    Node::Phi(start, len) if len > 0 => {
                                        let mut args = phi_args.iter().skip(start as usize).take(usize::from(len));
                                        let stride = shl_lane(*args.next()?)?;
                                        args.all(|&a| shl_lane(a) == Some(stride)).then_some(stride)
                                    }
                                    _ => shl_lane(v),
                                }
                            };
                            for _ in 0..32 {
                                let Some(t) = terms.pop() else { break };
                                if let Some(k) = constant(t) {
                                    byte_offset = byte_offset.wrapping_add(k);
                                    continue;
                                }
                                match node_of(t)? {
                                    Node::Add(a, b) => terms.extend([a, b]),
                                    _ if stride == 0 && lane(t).is_some() => stride = lane(t)?,
                                    Node::Or(a, b) if stride == 0 => {
                                        let (l, c) = if constant(a).is_some() { (b, a) } else { (a, b) };
                                        let (l, c) = (lane(l)?, constant(c)?);
                                        if c >= l {
                                            return None;
                                        }
                                        stride = l;
                                        byte_offset = byte_offset.wrapping_add(c);
                                    }
                                    _ if base.is_none() => base = Some(t),
                                    _ => return None,
                                }
                            }
                            if !terms.is_empty() {
                                return None;
                            }
                            let base = base?;
                            let (base, mask) = match node_of(base)? {
                                Node::And(a, b) if constant(b) == Some(!3) => (a, !3),
                                Node::And(a, b) if constant(a) == Some(!3) => (b, !3),
                                _ => (base, u32::MAX),
                            };
                            let (constants, dword, base_view) = match node_of(base)? {
                                Node::UserDword(ud_idx) => {
                                    let data =
                                        user_data.iter().find(|u| u.index == ud_idx && u.root == RootType::Constants)?;
                                    (data.slot, data.dword, None)
                                }
                                Node::RawBits { index, offset } => {
                                    let at = constant(offset)?;
                                    if !at.is_multiple_of(4) {
                                        return None;
                                    }
                                    (0, at / 4, Some(raw_view(index)?))
                                }
                                _ => return None,
                            };
                            let wide = picked || base_view.is_some() || stride != 0;
                            Some(StageTextureIndex { table, entry, constants, dword, mask, byte_offset, base_view, stride, wide })
                        };
                        // Recognize the translated 32-byte resource-heap index of a loaded word,
                        // or of each of the words a lane picks from (a material slot's, #230).
                        let loaded_textures = |index, out: &mut Vec<StageTextureIndex>| {
                            let Some(Node::LShr(address, shift)) = node_of(index) else { return };
                            let Some((shifted, add)) = strip_adds(address, node_of, constant) else { return };
                            if add != 0 || constant(shift) != Some(5) {
                                return;
                            }
                            // The shifted word, or each shifted word a lane picks between; an arm
                            // that is not a shifted word (a fallback index) is left out.
                            let mut words = Vec::new();
                            let mut shifts = vec![(shifted, false)];
                            for _ in 0..TEXTURE_INDEX_WORDS {
                                let Some((v, picked)) = shifts.pop() else { break };
                                match node_of(v) {
                                    Some(Node::Select(t, f)) => shifts.extend([(t, true), (f, true)]),
                                    Some(Node::Shl(word, up)) if constant(up) == Some(5) => words.push((word, picked)),
                                    _ => {}
                                }
                            }
                            for _ in 0..TEXTURE_INDEX_WORDS {
                                let Some((w, picked)) = words.pop() else { return };
                                match node_of(w) {
                                    Some(Node::Select(t, f)) => words.extend([(t, true), (f, true)]),
                                    Some(Node::Phi(start, len)) => words.extend(
                                        phi_args.iter().skip(start as usize).take(usize::from(len)).map(|&a| (a, true)),
                                    ),
                                    _ => out.extend(loaded_word(w, picked)),
                                }
                            }
                        };
                        #[allow(clippy::too_many_arguments)]
                        fn mark_write_targets(
                            v: u32,
                            write_kind: WriteOpKind,
                            inst_base: u64,
                            nodes: &[Node],
                            phi_args: &[u32],
                            heap_handles: &mut [HeapHandle],
                            wrote_texture: &mut bool,
                            visiting: &mut Vec<u32>,
                            seen: &mut Vec<u32>,
                            leaves: &mut usize,
                        ) -> bool {
                            if seen.contains(&v) {
                                return true;
                            }
                            if *leaves > 128 {
                                return false;
                            }
                            let Some(n) = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())
                            else {
                                return false;
                            };
                            let ok = match n {
                                Node::UserCbv | Node::MemoryTable => {
                                    *leaves += 1;
                                    if matches!(write_kind, WriteOpKind::Texture | WriteOpKind::TypedBuffer) {
                                        *wrote_texture = true;
                                    }
                                    true
                                }
                                Node::AnnotatedBinding { kind } => {
                                    *leaves += 1;
                                    let is_tex = dxil_texture_kind(u32::from(kind));
                                    let is_typed = kind == 10;
                                    if matches!(write_kind, WriteOpKind::Texture | WriteOpKind::TypedBuffer)
                                        || is_tex
                                        || is_typed
                                    {
                                        *wrote_texture = true;
                                    }
                                    true
                                }
                                Node::BindingHandle | Node::AnnotatedBindingUnknown => {
                                    *leaves += 1;
                                    *wrote_texture = true;
                                    true
                                }
                                Node::AnnotatedHeap { hh_idx, kind, .. } => {
                                    *leaves += 1;
                                    if let Some(h) = heap_handles.get_mut(hh_idx as usize) {
                                        h.writes = true;
                                        let is_tex = dxil_texture_kind(u32::from(kind));
                                        let is_typed = kind == 10;
                                        match write_kind {
                                            WriteOpKind::Texture => {
                                                h.texture_writes = true;
                                                *wrote_texture = true;
                                                if !is_tex {
                                                    h.buffer_writes = true;
                                                }
                                            }
                                            WriteOpKind::TypedBuffer => {
                                                h.buffer_writes = true;
                                                // Metal texture view: Texture L1 + image RAW.
                                                h.texture_writes = true;
                                                *wrote_texture = true;
                                            }
                                            WriteOpKind::RawBuffer => {
                                                h.buffer_writes = true;
                                                if is_tex {
                                                    h.texture_writes = true;
                                                    *wrote_texture = true;
                                                } else if is_typed {
                                                    *wrote_texture = true;
                                                }
                                            }
                                            WriteOpKind::Atomic => {
                                                if is_tex {
                                                    h.texture_writes = true;
                                                    *wrote_texture = true;
                                                } else {
                                                    h.buffer_writes = true;
                                                    if is_typed {
                                                        *wrote_texture = true;
                                                    }
                                                }
                                            }
                                        }
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::HeapHandle(hh_idx) | Node::AnnotatedHeapUnknown(hh_idx) => {
                                    *leaves += 1;
                                    *wrote_texture = true;
                                    if let Some(h) = heap_handles.get_mut(hh_idx as usize) {
                                        h.writes = true;
                                        h.texture_writes = true;
                                        h.buffer_writes = true;
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::Select(t, f) => {
                                    let ok_t = mark_write_targets(
                                        t,
                                        write_kind,
                                        inst_base,
                                        nodes,
                                        phi_args,
                                        heap_handles,
                                        wrote_texture,
                                        visiting,
                                        seen,
                                        leaves,
                                    );
                                    let ok_f = mark_write_targets(
                                        f,
                                        write_kind,
                                        inst_base,
                                        nodes,
                                        phi_args,
                                        heap_handles,
                                        wrote_texture,
                                        visiting,
                                        seen,
                                        leaves,
                                    );
                                    ok_t && ok_f
                                }
                                Node::Phi(start, len) => {
                                    if len == 0 || visiting.contains(&v) {
                                        return false;
                                    }
                                    visiting.push(v);
                                    let args = &phi_args[start as usize..start as usize + usize::from(len)];
                                    let mut all_ok = true;
                                    for &arg in args {
                                        if !mark_write_targets(
                                            arg,
                                            write_kind,
                                            inst_base,
                                            nodes,
                                            phi_args,
                                            heap_handles,
                                            wrote_texture,
                                            visiting,
                                            seen,
                                            leaves,
                                        ) {
                                            all_ok = false;
                                        }
                                    }
                                    visiting.pop();
                                    all_ok
                                }
                                _ => false,
                            };
                            if ok {
                                seen.push(v);
                            }
                            ok
                        }
                        let mut visiting = Vec::new();
                        let mut seen = Vec::new();
                        for (write_kind, h_val) in write_calls {
                            visiting.clear();
                            seen.clear();
                            let mut leaves = 0usize;
                            let mut wrote_texture = false;
                            let resolved = h_val.is_some_and(|hv| {
                                mark_write_targets(
                                    hv,
                                    write_kind,
                                    inst_base,
                                    &nodes,
                                    &phi_args,
                                    &mut heap_handles,
                                    &mut wrote_texture,
                                    &mut visiting,
                                    &mut seen,
                                    &mut leaves,
                                )
                            });
                            if wrote_texture {
                                no_texture_writes = false;
                            }
                            if !resolved {
                                if fn_create_from_heap.is_some() {
                                    stage_unbounded = true;
                                    stage_unbounded_writes = true;
                                }
                                match write_kind {
                                    WriteOpKind::Texture => {
                                        if fn_create_from_heap.is_some() {
                                            stage_unbounded_textures = true;
                                            stage_unbounded_texture_writes = true;
                                        }
                                        no_texture_writes = false;
                                    }
                                    WriteOpKind::TypedBuffer => {
                                        if fn_create_from_heap.is_some() {
                                            stage_unbounded_buffers = true;
                                            stage_unbounded_buffer_writes = true;
                                            // TypedBuffer UAV is a Metal texture view — image
                                            // samples need Texture L1 (per-pixel SPECKLE).
                                            stage_unbounded_textures = true;
                                            stage_unbounded_texture_writes = true;
                                        }
                                        has_buffer_uav = true;
                                        no_texture_writes = false;
                                        typed_buf_unbounded = true;
                                        stage_unbounded_typed_buffers = true;
                                    }
                                    WriteOpKind::RawBuffer => {
                                        if fn_create_from_heap.is_some() {
                                            stage_unbounded_buffers = true;
                                            stage_unbounded_buffer_writes = true;
                                        }
                                        has_buffer_uav = true;
                                    }
                                    WriteOpKind::Atomic => {
                                        if fn_create_from_heap.is_some() {
                                            stage_unbounded_textures = true;
                                            stage_unbounded_buffers = true;
                                            stage_unbounded_texture_writes = true;
                                            stage_unbounded_buffer_writes = true;
                                        }
                                        has_buffer_uav = true;
                                        no_texture_writes = false;
                                        typed_buf_unbounded = true;
                                        stage_unbounded_typed_buffers = true;
                                    }
                                }
                            }
                        }
                        let mut local = Vec::new();
                        for handle in heap_handles {
                            if !handle.annotated {
                                has_buffer_uav = true;
                            }
                            let writes = !handle.annotated || handle.unknown_props || handle.writes;
                            let texture_writes =
                                !handle.annotated || handle.unknown_props || handle.texture_writes;
                            let buffer_writes =
                                !handle.annotated || handle.unknown_props || handle.buffer_writes;
                            let may_be_typed = !handle.annotated || handle.typed_buffer;
                            let may_be_bake_buf = !handle.annotated
                                || (!writes && (!handle.texture_or_sampler || handle.other_kind));
                            let idx_id = skip_null_guard(handle.index);
                            if handle.sampled && !writes {
                                loaded_textures(idx_id, &mut texture_indices);
                            }
                            visiting.clear();
                            seen.clear();
                            local.clear();
                            if resolve_index(
                                idx_id,
                                writes,
                                user_data,
                                value_base,
                                &const_int,
                                inst_base,
                                &nodes,
                                &phi_args,
                                &mut visiting,
                                &mut seen,
                                &mut local,
                            ) {
                                if may_be_bake_buf && !bake_buf_unbounded {
                                    for &elem in &local {
                                        if let StageHeapElem::Table { slot, offset, .. } = elem {
                                            if usize::from(slot) < 16 && offset < 64 {
                                                bake_buf_masks[usize::from(slot)] |= 1u64 << offset;
                                            } else {
                                                bake_buf_unbounded = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                stage_bounded.extend_from_slice(&local);
                                if may_be_typed && !typed_buf_unbounded {
                                    for &elem in &local {
                                        if let StageHeapElem::Table { slot, offset, .. } = elem
                                            && slot < 16
                                            && offset < 64
                                        {
                                            typed_buf_masks[usize::from(slot)] |= 1u64 << offset;
                                        } else {
                                            typed_buf_unbounded = true;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                stage_unbounded = true;
                                classify_unbounded_handle(
                                    handle.annotated,
                                    handle.has_texture,
                                    handle.has_buffer,
                                    handle.unknown_props,
                                    writes,
                                    texture_writes,
                                    buffer_writes,
                                    &mut stage_unbounded_textures,
                                    &mut stage_unbounded_buffers,
                                    &mut stage_unbounded_writes,
                                    &mut stage_unbounded_texture_writes,
                                    &mut stage_unbounded_buffer_writes,
                                );
                                if may_be_typed {
                                    typed_buf_unbounded = true;
                                    stage_unbounded_typed_buffers = true;
                                }
                                if may_be_bake_buf {
                                    bake_buf_unbounded = true;
                                }
                            }
                        }
                    }
                    _ => r.bit = sub_end,
                }
            }
            _ => return None,
        }
    }
    dedup_stage_elems(&mut stage_bounded);
    texture_indices.sort_unstable();
    texture_indices.dedup();
    let complete = seen_symtab && func_idx != 0 && func_idx == defined_func_tys.len();
    let typed_buffers = has_buf_load || has_buf_store || (has_get_dims && has_typed_props);
    let reads_typed_buffers = has_buf_load || (has_get_dims && has_typed_props);
    let typed_buf_masks = if !typed_buffers {
        Some([0u64; 16])
    } else if !typed_buf_unbounded && complete {
        Some(typed_buf_masks)
    } else {
        None
    };
    let (unbounded_textures, unbounded_buffers) = if !stage_unbounded {
        (false, false)
    } else if !complete {
        // Incomplete DXIL parse: fail closed on both kinds.
        (true, true)
    } else {
        (stage_unbounded_textures, stage_unbounded_buffers)
    };
    let (unbounded_texture_writes, unbounded_buffer_writes) = if !stage_unbounded_writes {
        (false, false)
    } else if !complete {
        (true, true)
    } else {
        (stage_unbounded_texture_writes, stage_unbounded_buffer_writes)
    };
    Some(DxilInfo {
        typed_buffers,
        reads_typed_buffers: reads_typed_buffers || !complete,
        typed_buf_masks,
        unbounded_typed_buffers: typed_buffers && (!complete || stage_unbounded_typed_buffers),
        buffer_only: buffer_only && complete,
        writes_textures: !(no_texture_writes && complete),
        unbounded_buffer_writes,
        unbounded_texture_writes,
        heap_access: StageHeapAccess {
            unbounded: stage_unbounded,
            unbounded_writes: stage_unbounded_writes,
            unbounded_textures,
            unbounded_buffers,
            bounded: stage_bounded,
        },
        texture_indices,
        has_buffer_uav: has_buffer_uav || !complete,
        bake_buf_masks: (!bake_buf_unbounded && complete).then_some(bake_buf_masks),
    })
}

/// A compute pipeline and the group size its shader was written with (`numthreads`).
pub struct ComputePso<B: GraphicsBackend> {
    pub pso: B::Pipeline,
    pub threads: [usize; 3],
    pub binding: Option<Binding>,
}

/// One root parameter as the title set it.
pub enum Root<B: GraphicsBackend> {
    Constants(Vec<u32>),
    /// A root SRV, UAV or CBV: a title address.
    View(u64),
    /// A descriptor table: heap and the index of its first entry.
    Table(Rc<NativeHeap<B>>, usize),
}

impl<B: GraphicsBackend> Clone for Root<B> {
    fn clone(&self) -> Self {
        match self {
            Root::Constants(c) => Root::Constants(c.clone()),
            Root::View(a) => Root::View(*a),
            Root::Table(h, i) => Root::Table(h.clone(), *i),
        }
    }
}

type Heaps<B> = (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>);

pub struct Targets<B: GraphicsBackend> {
    pub color: Rc<[Rc<B::Texture>]>,
    pub depth: Option<Rc<B::Texture>>,
}

impl<B: GraphicsBackend> Clone for Targets<B> {
    fn clone(&self) -> Self {
        Targets {
            color: self.color.clone(),
            depth: self.depth.clone(),
        }
    }
}

impl<B: GraphicsBackend> Targets<B> {
    pub(super) fn same(&self, o: &Targets<B>) -> bool {
        self.same_by(o, Rc::ptr_eq)
    }

    /// [`Targets::same`] with `eq` deciding whether two attachments are the same.
    pub(super) fn same_by(
        &self,
        o: &Targets<B>,
        eq: impl Fn(&Rc<B::Texture>, &Rc<B::Texture>) -> bool,
    ) -> bool {
        self.color.len() == o.color.len()
            && self.color.iter().zip(o.color.iter()).all(|(a, b)| eq(a, b))
            && match (&self.depth, &o.depth) {
                (Some(a), Some(b)) => eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

/// Target and independent depth/stencil clear values (`None` preserves a plane).
type DepthClear<T> = (Rc<T>, Option<f32>, Option<u8>);

pub enum Cmd<B: GraphicsBackend> {
    Dispatch {
        pso: Rc<ComputePso<B>>,
        root: Vec<Option<Root<B>>>,
        heaps: Heaps<B>,
        groups: [usize; 3],
        /// The thread counts of a dispatch that gives them (`DispatchX` with thread dimensions),
        /// for the pipeline's lanes to start EXEC by; `u32::MAX` for any other dispatch.
        threads: [u32; 3],
        /// `ExecuteIndirect`: the title address of the group counts, read on the GPU.
        indirect: Option<u64>,
        /// `ExecuteIndirect` with a count buffer: its title address and this record's index.
        count: Option<(u64, u32)>,
        /// `ExecuteIndirect`: `(stride, n)`, this record and the `n - 1` that follow it `stride`
        /// bytes apart, each run as its own dispatch (count index one more each); `(0, 1)` else.
        records: (u32, u32),
    },
    Copy {
        dst: u64,
        src: u64,
        len: usize,
    },
    Fill {
        dst: u64,
        len: usize,
        value: u8,
    },
    CopyTexture {
        src: Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyBufferToTexture {
        src: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyTextureToBuffer {
        src: Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    },
    Clear {
        color: Option<(Rc<B::Texture>, [f64; 4])>,
        depth: Option<DepthClear<B::Texture>>,
        rects: Option<std::sync::Arc<[ClearRect]>>,
    },
    Draw {
        pso: Rc<B::RenderPipeline>,
        binding: Option<Rc<Binding>>,
        topology: Topology,
        root: Vec<Option<Root<B>>>,
        heaps: Heaps<B>,
        targets: Targets<B>,
        vertex: Vec<(usize, u64, u32)>,
        index: Option<(u64, u32, bool)>,
        state: DrawState,
        call: DrawCall,
        /// `ExecuteIndirect`: the title address of the argument record, read on the GPU (`call`
        /// gives only its kind).
        indirect: Option<u64>,
        /// `ExecuteIndirect` with a count buffer: its title address and this record's index.
        count: Option<(u64, u32)>,
        /// As [`Cmd::Dispatch`]'s: the records of one `ExecuteIndirect`, each its own draw.
        records: (u32, u32),
    },
    /// A resource barrier, enhanced barrier group, or pipeline sync recorded by the title.
    Barrier,
    /// Title-recorded buffer-only barrier (`BUFFER_GROUP`): orders buffers without texture cache flush.
    BufferBarrier,
    /// Title-recorded buffer-only barrier (`BUFFER_GROUP`) whose exact `(start, end)` title-VA byte
    /// ranges all resolved (`1..=MAX_BUFFER_BARRIER_TARGETS`).
    BufferBarrierTargeted {
        targets: [(u64, u64); MAX_BUFFER_BARRIER_TARGETS],
        count: u8,
    },
    /// Stage-filtered enhanced barrier whose ordering entries never connect compute to compute
    /// (e.g. `COMPUTE_SHADING -> PIXEL_SHADING` or `RENDER_TARGET -> COMPUTE_SHADING`). Orders the
    /// next render, blit, clear, or cross-pass compute entry without splitting consecutive compute
    /// dispatches inside the same compute pass.
    NonComputeBarrier,
    #[cfg(target_os = "macos")]
    Ambient {
        request: super::ambient::Request,
        root: Vec<Option<Root<B>>>,
        sky: Option<Rc<B::Texture>>,
    },
    /// MetalFX beside the title's FidelityFX (#745): the root its main pass read its inputs
    /// through, and the root of its output pass.
    #[cfg(target_os = "macos")]
    Upscale {
        constants: super::metalfx::Constants,
        inputs: Vec<Option<Root<B>>>,
        root: Vec<Option<Root<B>>>,
    },
}

/// Maximum exact `(start, end)` title-VA byte intervals carried inline on
/// [`Cmd::BufferBarrierTargeted`] before failing closed to wildcard [`Cmd::BufferBarrier`].
pub const MAX_BUFFER_BARRIER_TARGETS: usize = 8;

impl<B: GraphicsBackend> Cmd<B> {
    /// Whether this command is a barrier marker (not GPU work).
    #[inline]
    pub(super) fn is_barrier(&self) -> bool {
        matches!(
            self,
            Self::Barrier
                | Self::BufferBarrier
                | Self::BufferBarrierTargeted { .. }
                | Self::NonComputeBarrier
        )
    }

    /// Counts marker visits in queue order and returns the barrier kind (`None` for non-barriers).
    pub(super) fn submit_barrier_kind(&self) -> Option<baremetal_backend::backend::BarrierBefore> {
        let kind = match self {
            Self::Barrier => baremetal_backend::backend::BarrierBefore::Title,
            Self::BufferBarrier | Self::BufferBarrierTargeted { .. } => {
                baremetal_backend::backend::BarrierBefore::TitleBuffers
            }
            _ => return None,
        };
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersSubmitted, 1);
        Some(kind)
    }
}

impl<B: GraphicsBackend> Clone for Cmd<B> {
    fn clone(&self) -> Self {
        match self {
            Cmd::Dispatch {
                pso,
                root,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: pso.clone(),
                root: root.clone(),
                heaps: heaps.clone(),
                groups: *groups,
                threads: *threads,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            Cmd::Copy { dst, src, len } => Cmd::Copy {
                dst: *dst,
                src: *src,
                len: *len,
            },
            Cmd::Fill { dst, len, value } => Cmd::Fill {
                dst: *dst,
                len: *len,
                value: *value,
            },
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
            } => Cmd::CopyTexture {
                src: src.clone(),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: dst.clone(),
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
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
            } => Cmd::CopyBufferToTexture {
                src: *src,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
                size: *size,
                dst: dst.clone(),
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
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
            } => Cmd::CopyTextureToBuffer {
                src: src.clone(),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: *dst,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
            },
            Cmd::Clear { color, depth, rects } => Cmd::Clear {
                color: color.clone(),
                depth: depth.clone(),
                rects: rects.clone(),
            },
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
            } => Cmd::Draw {
                pso: pso.clone(),
                binding: binding.clone(),
                topology: *topology,
                root: root.clone(),
                heaps: heaps.clone(),
                targets: targets.clone(),
                vertex: vertex.clone(),
                index: *index,
                state: *state,
                call: *call,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            Cmd::Barrier => Cmd::Barrier,
            Cmd::BufferBarrier => Cmd::BufferBarrier,
            Cmd::BufferBarrierTargeted { targets, count } => {
                Cmd::BufferBarrierTargeted { targets: *targets, count: *count }
            }
            Cmd::NonComputeBarrier => Cmd::NonComputeBarrier,
            #[cfg(target_os = "macos")]
            Cmd::Ambient { request, root, sky } => Cmd::Ambient {
                request: *request,
                root: root.clone(),
                sky: sky.clone(),
            },
            #[cfg(target_os = "macos")]
            Cmd::Upscale { constants, inputs, root } => Cmd::Upscale {
                constants: *constants,
                inputs: inputs.clone(),
                root: root.clone(),
            },
        }
    }
}

/// The state a title sets between commands.
struct State<B: GraphicsBackend> {
    compute: Option<Rc<ComputePso<B>>>,
    graphics: Option<(Rc<B::RenderPipeline>, Topology)>,
    graphics_binding: Option<Rc<Binding>>,
    compute_root: Vec<Option<Root<B>>>,
    graphics_root: Vec<Option<Root<B>>>,
    #[cfg(target_os = "macos")]
    compute_root_gen: u64,
    #[cfg(target_os = "macos")]
    graphics_root_gen: u64,
    heaps: Heaps<B>,
    targets: Targets<B>,
    vertex: BTreeMap<usize, (u64, u32)>,
    #[cfg(target_os = "macos")]
    vertex_gen: u64,
    index: Option<(u64, u32, bool)>,
    draw: DrawState,
}

/// The most groups one direct dispatch or mesh dispatch may ask for in all, and the most
/// instances and vertices (or indices) in all one direct draw may: the GPU gate's limits on an
/// indirect record (baremetal-metal `GATE`), kept on direct calls too (#20). A count past them is
/// what a title left unfinished or misread; Metal would run it, and the queue (and on a 16 GB Mac
/// the WindowServer, then the kernel) waits for ever. A guard of ours, not a console rule. Guess:
/// none of the title's direct calls comes near (9,192 groups at most in its indirect records here).
pub(crate) const MAX_GROUPS: u64 = 1 << 22;
pub(crate) const MAX_INSTANCES: u64 = 1 << 20;
pub(crate) const MAX_VERTICES: u64 = 1 << 26;

/// The kinds of direct work the caps drop (`capped`): dispatch, draw, mesh dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Capped {
    Dispatch,
    Draw,
    Mesh,
}

static CAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether direct `groups` ask for more than [`MAX_GROUPS`] in all.
pub(crate) fn groups_over_cap(groups: [u64; 3]) -> bool {
    groups.iter().map(|&g| u128::from(g)).product::<u128>() > u128::from(MAX_GROUPS)
}

/// The kind of a direct draw call over the caps, if it is.
pub(crate) fn draw_over_cap(call: &DrawCall) -> Option<Capped> {
    let many = |vertices: u32, instances: u32| {
        u64::from(instances) > MAX_INSTANCES || u64::from(vertices) * u64::from(instances) > MAX_VERTICES
    };
    match *call {
        DrawCall::Arrays { vertex_count, instance_count, .. } => many(vertex_count, instance_count).then_some(Capped::Draw),
        DrawCall::Indexed { index_count, instance_count, .. } => many(index_count, instance_count).then_some(Capped::Draw),
        DrawCall::Mesh { groups } => groups_over_cap(groups.map(u64::from)).then_some(Capped::Mesh),
        // An indirect record's draw (#13): its counts are only known on the GPU, past the caps.
        DrawCall::Rects | DrawCall::InstancedRect => None,
    }
}

/// Counts one call of `kind` dropped by the caps; the first of each kind is logged with what it
/// asked for. Returns whether this one was logged.
pub(crate) fn note_capped(kind: Capped, asked: &dyn std::fmt::Debug) -> bool {
    let first = CAPPED[kind as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0;
    if first {
        tracing::warn!(
            ?kind,
            ?asked,
            max_groups = MAX_GROUPS,
            max_instances = MAX_INSTANCES,
            max_vertices = MAX_VERTICES,
            "a direct call asks for more work than any of the title's should: it runs nothing (logged once per kind; the count is `capped_*` in the stats line)"
        );
    }
    first
}

/// Drops empty and oversized direct dispatches. Indirect records use the GPU gate.
pub(super) fn skip_direct_dispatch(groups: [usize; 3]) -> bool {
    if groups.contains(&0) {
        return true;
    }
    if groups_over_cap(groups.map(|g| g as u64)) {
        note_capped(Capped::Dispatch, &groups);
        return true;
    }
    false
}

/// Drops empty and oversized direct draws and mesh dispatches.
pub(super) fn skip_direct_draw(call: &DrawCall) -> bool {
    let empty = match *call {
        DrawCall::Arrays { vertex_count, instance_count, .. } => {
            vertex_count == 0 || instance_count == 0
        }
        DrawCall::Indexed { index_count, instance_count, .. } => {
            index_count == 0 || instance_count == 0
        }
        DrawCall::Mesh { groups } => groups.contains(&0),
        DrawCall::Rects | DrawCall::InstancedRect => false,
    };
    if empty {
        return true;
    }
    if let Some(kind) = draw_over_cap(call) {
        note_capped(kind, call);
        return true;
    }
    false
}

/// Direct dispatches, draws and mesh dispatches the caps dropped so far.
#[cfg(target_os = "macos")]
pub(crate) fn capped() -> [u64; 3] {
    CAPPED.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

pub struct NativeList<B: GraphicsBackend> {
    pub(super) cmds: Vec<Cmd<B>>,
    /// Indices into [`Self::cmds`] of `Draw`/`Dispatch` that [`super::textures::bake::is_heap_draw`]
    /// would visit (resource heap bound). Maintained on the title thread; HoldSync walks only these
    /// when [`Self::heap_draw_cmds_synced`] equals `cmds.len()`.
    pub(super) heap_draw_cmds: Vec<u32>,
    /// Indices into [`Self::cmds`] of `Draw`/`Dispatch` whose root binds at least one `Root::Table`.
    /// `batch_tables_guest` walks only these when [`Self::heap_draw_cmds_synced`] equals `cmds.len()`.
    pub(super) table_cmds: Vec<u32>,
    /// `cmds.len()` after the last update of [`Self::heap_draw_cmds`] / [`Self::table_cmds`] through
    /// [`Self::push_cmd`] / rebuild. Direct `cmds.push` leaves this stale → scans fall back to all cmds.
    pub(super) heap_draw_cmds_synced: usize,
    #[cfg(target_os = "macos")]
    pub(super) may_bake: bool,
    #[cfg(target_os = "macos")]
    pub(super) writes_texture_memory: bool,
    /// Pass-trace lines (`BAREMETAL_TRACE_PASSES`), each with the command count when it was recorded;
    /// empty unless the trace's window is open.
    pub(super) notes: Vec<(usize, String)>,
    /// Explicit bottom-of-pipe value writes recorded via [`Self::write_value`] (`(address, bytes, value)`),
    /// preserved across `cut`/`snapshot`/`with_cmds_and_notes` so adjacent 8-byte semaphore writes
    /// and mid-list writes are tracked cleanly without reconstructing them from raw 1-byte fills.
    pub(super) value_writes: Vec<(u64, u8, u64)>,
    /// Per-list ordered HW-RT build/refit/copy batch IDs to run right before this segment.
    pub(super) hw_rt_before: Vec<u64>,
    /// Whole-resource `DiscardResource` marks at command boundary `cmds.len()` (`BAREMETAL_DISCARD_DONTCARE`).
    pub(super) discard_marks: Vec<(usize, Rc<B::Texture>)>,
    /// Command indices where a title aliasing/discard barrier occurred (fails closed heap-placed texture disjointness).
    pub(super) aliasing_barriers: Vec<usize>,
    #[cfg(target_os = "macos")]
    heap_work: std::cell::Cell<Option<bool>>,
    state: State<B>,
}

fn set<B: GraphicsBackend>(root: &mut Vec<Option<Root<B>>>, slot: usize, value: Root<B>) {
    if root.len() <= slot {
        root.resize_with(slot + 1, || None);
    }
    root[slot] = Some(value);
}

impl<B: GraphicsBackend> Default for NativeList<B> {
    fn default() -> Self {
        NativeList {
            cmds: Vec::new(),
            heap_draw_cmds: Vec::new(),
            table_cmds: Vec::new(),
            heap_draw_cmds_synced: 0,
            #[cfg(target_os = "macos")]
            may_bake: false,
            #[cfg(target_os = "macos")]
            writes_texture_memory: false,
            notes: Vec::new(),
            value_writes: Vec::new(),
            hw_rt_before: Vec::new(),
            discard_marks: Vec::new(),
            aliasing_barriers: Vec::new(),
            #[cfg(target_os = "macos")]
            heap_work: std::cell::Cell::new(None),
            state: State {
                compute: None,
                graphics: None,
                graphics_binding: None,
                compute_root: Vec::new(),
                graphics_root: Vec::new(),
                #[cfg(target_os = "macos")]
                compute_root_gen: 1,
                #[cfg(target_os = "macos")]
                graphics_root_gen: 1,
                heaps: (None, None),
                targets: Targets {
                    color: Rc::from([]),
                    depth: None,
                },
                vertex: BTreeMap::new(),
                #[cfg(target_os = "macos")]
                vertex_gen: 1,
                index: None,
                draw: DrawState::default(),
            },
        }
    }
}

impl<B: GraphicsBackend> NativeList<B> {
    /// True if root has Table, View, or Constants (only bindless sources HeapDrawScan reads).
    #[inline]
    fn root_has_bindless_source(root: &[Option<Root<B>>]) -> bool {
        root.iter()
            .any(|r| matches!(r, Some(Root::Table(..) | Root::View(_) | Root::Constants(_))))
    }

    /// Whether `cmd` is a heap-reading draw/dispatch [`HeapDrawScan::visit_native_list`] would visit
    /// with any chance of discovering indices (resource heap + bindless root source).
    #[inline]
    fn cmd_is_heap_draw_indexed(cmd: &Cmd<B>) -> bool {
        match cmd {
            Cmd::Draw {
                binding: Some(b),
                heaps: (Some(_), _),
                root,
                ..
            } => {
                super::textures::bake::is_heap_draw(b) && Self::root_has_bindless_source(root)
            }
            Cmd::Dispatch {
                pso,
                heaps: (Some(_), _),
                root,
                ..
            } => {
                pso.binding
                    .as_ref()
                    .is_some_and(super::textures::bake::is_heap_draw)
                    && Self::root_has_bindless_source(root)
            }
            _ => false,
        }
    }

    /// Whether `cmd` is a draw/dispatch that binds at least one descriptor table.
    #[inline]
    fn cmd_has_table_root(cmd: &Cmd<B>) -> bool {
        match cmd {
            Cmd::Draw { root, .. } | Cmd::Dispatch { root, .. } => {
                root.iter().any(|r| matches!(r, Some(Root::Table(..))))
            }
            _ => false,
        }
    }

    /// Append `cmd` and keep [`Self::heap_draw_cmds`] / [`Self::table_cmds`] in sync with `cmds`.
    #[inline]
    fn push_cmd(&mut self, cmd: Cmd<B>) {
        let track_heap = Self::cmd_is_heap_draw_indexed(&cmd);
        let track_table = Self::cmd_has_table_root(&cmd);
        let ci = self.cmds.len();
        self.cmds.push(cmd);
        if track_heap {
            self.heap_draw_cmds.push(ci as u32);
        }
        if track_table {
            self.table_cmds.push(ci as u32);
        }
        self.heap_draw_cmds_synced = self.cmds.len();
    }

    /// Rebuild [`Self::heap_draw_cmds`] and [`Self::table_cmds`] from `cmds` (after mid-list inserts).
    fn rebuild_heap_draw_cmds(&mut self) {
        self.heap_draw_cmds.clear();
        self.table_cmds.clear();
        self.heap_draw_cmds.reserve(self.cmds.len().min(64));
        self.table_cmds.reserve(self.cmds.len().min(64));
        for (ci, cmd) in self.cmds.iter().enumerate() {
            if Self::cmd_is_heap_draw_indexed(cmd) {
                self.heap_draw_cmds.push(ci as u32);
            }
            if Self::cmd_has_table_root(cmd) {
                self.table_cmds.push(ci as u32);
            }
        }
        self.heap_draw_cmds_synced = self.cmds.len();
    }

    /// Append an ambient pass only when the corresponding draw or dispatch was recorded.
    #[cfg(target_os = "macos")]
    pub(super) fn ambient_after(
        &mut self, request: super::ambient::Request, previous_len: usize, empty_dispatch: bool,
    ) {
        let added = &self.cmds[previous_len..];
        let command = if request.stage.is_sky() {
            let Some(Cmd::Draw { targets, .. }) = added.last() else { return };
            let Some(sky) = targets.color.first() else { return };
            Cmd::Ambient { request, root: Vec::new(), sky: Some(sky.clone()) }
        } else {
            let root = added.iter().rev().find_map(|command| match command {
                Cmd::Dispatch { root, .. } => Some(root),
                _ => None,
            }).or_else(|| empty_dispatch.then_some(&self.state.compute_root));
            let Some(root) = root else { return };
            Cmd::Ambient { request, root: root.clone(), sky: None }
        };
        self.push_cmd(command);
    }

    /// The graphics root parameters and binding the next draw takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn graphics_args(&self) -> (&[Option<Root<B>>], Option<&Binding>) {
        (&self.state.graphics_root, self.state.graphics_binding.as_deref())
    }

    /// The resource heap `SetDescriptorHeaps` bound last: the one a shader that takes views
    /// from the heap at indices it computes reads.
    #[cfg(target_os = "macos")]
    pub(super) fn resource_heap(&self) -> Option<&Rc<NativeHeap<B>>> {
        self.state.heaps.0.as_ref()
    }

    /// The compute root parameters the next dispatch takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn compute_args(&self) -> &[Option<Root<B>>] {
        &self.state.compute_root
    }

    /// The bound compute pipeline's shader binding (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn compute_binding(&self) -> Option<&Binding> {
        self.state.compute.as_ref().and_then(|p| p.binding.as_ref())
    }

    /// Replacing scalar root state is local to this list, except when it would drop a table's
    /// shared Rc. Inspecting the discriminant does not touch that Rc's reference count.
    #[cfg(target_os = "macos")]
    pub(super) fn plain_root(&self, compute: bool, slot: usize) -> bool {
        let roots = if compute { &self.state.compute_root } else { &self.state.graphics_root };
        !matches!(roots.get(slot), Some(Some(Root::Table(..))))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn take_root_table(&mut self, compute: bool, slot: usize) -> Option<Root<B>> {
        let (roots, epoch) = if compute {
            (&mut self.state.compute_root, &mut self.state.compute_root_gen)
        } else {
            (&mut self.state.graphics_root, &mut self.state.graphics_root_gen)
        };
        let entry = roots.get_mut(slot)?;
        if matches!(entry, Some(Root::Table(..))) {
            *epoch += 1;
            entry.take()
        } else {
            None
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn take_all_root_tables(&mut self, compute: bool) -> Vec<(usize, Rc<NativeHeap<B>>, usize)> {
        let (roots, epoch) = if compute {
            (&mut self.state.compute_root, &mut self.state.compute_root_gen)
        } else {
            (&mut self.state.graphics_root, &mut self.state.graphics_root_gen)
        };
        let mut out = Vec::new();
        for (slot, entry) in roots.iter_mut().enumerate() {
            if matches!(entry, Some(Root::Table(..)))
                && let Some(Root::Table(h, idx)) = entry.take()
            {
                out.push((slot, h, idx));
            }
        }
        if !out.is_empty() {
            *epoch += 1;
        }
        out
    }

    #[cfg(target_os = "macos")]
    pub(super) fn take_heaps(&mut self) -> Heaps<B> {
        std::mem::take(&mut self.state.heaps)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn current_targets(&self) -> &Targets<B> {
        &self.state.targets
    }

    #[cfg(target_os = "macos")]
    pub(super) fn clone_targets(&self) -> Targets<B> {
        self.state.targets.clone()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn compute_roots(&self) -> (&[Option<Root<B>>], u64) {
        (&self.state.compute_root, self.state.compute_root_gen)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn graphics_roots(&self) -> (&[Option<Root<B>>], u64) {
        (&self.state.graphics_root, self.state.graphics_root_gen)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn vertex_state(&self) -> (&BTreeMap<usize, (u64, u32)>, u64) {
        (&self.state.vertex, self.state.vertex_gen)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn draw_state(&self, mesh: bool) -> (Option<(u64, u32, bool)>, DrawState) {
        (if mesh { None } else { self.state.index }, self.state.draw)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn with_cmds_and_notes(&self, cmds: Vec<Cmd<B>>) -> NativeList<B> {
        NativeList {
            cmds,
            notes: self.notes.clone(),
            value_writes: self.value_writes.clone(),
            hw_rt_before: self.hw_rt_before.clone(),
            ..NativeList::default()
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn cmds_len(&self) -> usize {
        self.cmds.len()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn push_materialized(&mut self, cmd: Cmd<B>) {
        self.push_cmd(cmd);
        self.heap_work.set(None);
    }

    #[cfg(target_os = "macos")]
    pub(super) fn merge_cmds(&mut self, mut insertions: Vec<(usize, Cmd<B>)>) {
        let mut scratch = Vec::new();
        self.merge_cmds_with_scratch(&mut insertions, &mut scratch);
    }

    /// Merges `(insert_before_index, cmd)` entries into `self.cmds` using reusable `scratch`
    /// storage to avoid fresh heap allocations when materializing list-local commands.
    #[cfg(target_os = "macos")]
    pub(super) fn merge_cmds_with_scratch(
        &mut self,
        insertions: &mut Vec<(usize, Cmd<B>)>,
        scratch: &mut Vec<Cmd<B>>,
    ) {
        if insertions.is_empty() {
            return;
        }
        if super::textures::bake::record_sources() && !self.may_bake {
            self.may_bake = insertions.iter().any(|(_, cmd)| {
                matches!(cmd, Cmd::Draw { binding: Some(b), heaps: (Some(_), _), .. }
                    if super::textures::bake::is_heap_draw(b))
            });
        }
        if self.cmds.is_empty() {
            self.cmds.reserve(insertions.len());
            for (_, cmd) in insertions.drain(..) {
                self.push_cmd(cmd);
            }
            self.heap_work.set(None);
            return;
        }
        // Fast path: every insertion appends at or after the existing command tail.
        let tail = self.cmds.len();
        if insertions.iter().all(|(pos, _)| *pos >= tail) {
            self.cmds.reserve(insertions.len());
            for (_, cmd) in insertions.drain(..) {
                self.push_cmd(cmd);
            }
            self.heap_work.set(None);
            return;
        }
        scratch.clear();
        scratch.reserve(self.cmds.len() + insertions.len());
        let mut ins = insertions.drain(..).peekable();
        for (idx, cmd) in self.cmds.drain(..).enumerate() {
            while ins.peek().is_some_and(|(pos, _)| *pos <= idx) {
                scratch.push(ins.next().expect("peeked").1);
            }
            scratch.push(cmd);
        }
        for (_, cmd) in ins {
            scratch.push(cmd);
        }
        std::mem::swap(&mut self.cmds, scratch);
        scratch.clear();
        self.rebuild_heap_draw_cmds();
        self.heap_work.set(None);
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn has_heap_work(&self) -> bool {
        if let Some(has) = self.heap_work.get() {
            return has;
        }
        let has = self.cmds.iter().any(|c| match c {
            Cmd::Draw { binding: Some(b), heaps: (Some(_), _), .. } => b.bake_meta().is_heap_draw,
            Cmd::Dispatch { pso, heaps: (Some(_), _), .. } => {
                pso.binding.as_ref().is_some_and(|b| b.bake_meta().is_heap_draw)
            }
            _ => false,
        });
        self.heap_work.set(Some(has));
        has
    }

    /// `Reset`: forget everything recorded and set, retaining command buffer capacity.
    pub fn reset(&mut self) {
        self.cmds.clear();
        self.heap_draw_cmds.clear();
        self.table_cmds.clear();
        self.heap_draw_cmds_synced = 0;
        self.notes.clear();
        self.value_writes.clear();
        self.discard_marks.clear();
        self.aliasing_barriers.clear();
        #[cfg(target_os = "macos")]
        self.heap_work.set(None);
        self.state.compute = None;
        self.state.graphics = None;
        self.state.graphics_binding = None;
        self.state.compute_root.clear();
        self.state.graphics_root.clear();
        #[cfg(target_os = "macos")]
        {
            self.state.compute_root_gen = 1;
            self.state.graphics_root_gen = 1;
            self.state.vertex_gen = 1;
        }
        self.state.heaps = (None, None);
        self.state.targets.color = Rc::from([]);
        self.state.targets.depth = None;
        self.state.vertex.clear();
        self.state.index = None;
        self.state.draw = DrawState::default();
    }

    pub fn is_empty(&self) -> bool {
        self.value_writes.is_empty() && !self.cmds.iter().any(|c| !c.is_barrier())
    }

    pub fn barrier(&mut self) {
        self.push_cmd(Cmd::Barrier);
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersRecorded, 1);
    }

    #[cfg(target_os = "macos")]
    pub fn barrier_buffers(&mut self) {
        self.push_cmd(Cmd::BufferBarrier);
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersRecorded, 1);
    }

    #[cfg(target_os = "macos")]
    pub fn barrier_buffers_targeted(&mut self, targets: &[(u64, u64)]) {
        if targets.is_empty() || targets.len() > MAX_BUFFER_BARRIER_TARGETS {
            self.barrier_buffers();
            return;
        }
        let mut buf = [(0u64, 0u64); MAX_BUFFER_BARRIER_TARGETS];
        buf[..targets.len()].copy_from_slice(targets);
        self.push_cmd(Cmd::BufferBarrierTargeted {
            targets: buf,
            count: targets.len() as u8,
        });
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersRecorded, 1);
    }

    #[cfg(target_os = "macos")]
    pub fn non_compute_barrier(&mut self) {
        self.push_cmd(Cmd::NonComputeBarrier);
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersRecorded, 1);
    }

    /// True when the trailing marker already subsumes any wildcard or targeted buffer barrier.
    #[cfg(target_os = "macos")]
    pub(super) fn ends_with_barrier(&self) -> bool {
        matches!(self.cmds.last(), Some(Cmd::Barrier | Cmd::BufferBarrier))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn ends_with_full_barrier(&self) -> bool {
        matches!(self.cmds.last(), Some(Cmd::Barrier))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn ends_with_non_compute_barrier(&self) -> bool {
        matches!(self.cmds.last(), Some(Cmd::Barrier | Cmd::NonComputeBarrier))
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn cmd_count(&self) -> usize {
        self.cmds.len()
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn snapshot_cmds(&self) -> Vec<Cmd<B>> {
        self.cmds.clone()
    }

    /// What was recorded so far as a list of its own, leaving this one empty with its state kept
    /// (the title goes on recording after a wait with the pipeline and root arguments it had set).
    pub fn cut(&mut self) -> NativeList<B> {
        let heap_draw_cmds_synced = self.heap_draw_cmds_synced;
        self.heap_draw_cmds_synced = 0;
        NativeList {
            cmds: std::mem::take(&mut self.cmds),
            heap_draw_cmds: std::mem::take(&mut self.heap_draw_cmds),
            table_cmds: std::mem::take(&mut self.table_cmds),
            heap_draw_cmds_synced,
            #[cfg(target_os = "macos")]
            may_bake: std::mem::take(&mut self.may_bake),
            #[cfg(target_os = "macos")]
            writes_texture_memory: std::mem::take(&mut self.writes_texture_memory),
            notes: std::mem::take(&mut self.notes),
            value_writes: std::mem::take(&mut self.value_writes),
            hw_rt_before: std::mem::take(&mut self.hw_rt_before),
            discard_marks: std::mem::take(&mut self.discard_marks),
            aliasing_barriers: std::mem::take(&mut self.aliasing_barriers),
            ..NativeList::default()
        }
    }

    /// A copy of the recorded commands (a title may reset and re-record a list it submitted).
    pub fn snapshot(&self) -> NativeList<B> {
        NativeList {
            cmds: self.cmds.clone(),
            heap_draw_cmds: self.heap_draw_cmds.clone(),
            table_cmds: self.table_cmds.clone(),
            heap_draw_cmds_synced: self.heap_draw_cmds_synced,
            #[cfg(target_os = "macos")]
            may_bake: self.may_bake,
            #[cfg(target_os = "macos")]
            writes_texture_memory: self.writes_texture_memory,
            notes: self.notes.clone(),
            value_writes: self.value_writes.clone(),
            hw_rt_before: self.hw_rt_before.clone(),
            discard_marks: self.discard_marks.clone(),
            aliasing_barriers: self.aliasing_barriers.clone(),
            ..NativeList::default()
        }
    }

    /// `DiscardResource(resource, NULL)`: next render-pass attachment load of `tex` may use
    /// `MTLLoadAction::DontCare` when `BAREMETAL_DISCARD_DONTCARE=1` and no intervening write occurs.
    /// Also notes an aliasing boundary: discarded tiles are unwritten until covered again (dkCut).
    pub fn discard_resource(&mut self, tex: &Rc<B::Texture>) {
        self.discard_marks.push((self.cmds.len(), tex.clone()));
        self.note_aliasing_barrier();
    }

    /// Record a title aliasing/discard barrier at the current command boundary so the Metal compute
    /// hazard planner fails closed on heap-placed texture disjointness for the affected pass.
    pub fn note_aliasing_barrier(&mut self) {
        let at = self.cmds.len();
        if self.aliasing_barriers.last().copied() != Some(at) {
            self.aliasing_barriers.push(at);
        }
    }

    /// Row-major unwritten tiles from a coverage mask (`false` = never written → dkCut block).
    pub fn unwritten_tile_coords(written: &[bool], tiles_per_row: usize) -> Vec<(usize, usize)> {
        assert!(tiles_per_row > 0);
        written
            .iter()
            .enumerate()
            .filter(|&(_, w)| !*w)
            .map(|(i, _)| (i % tiles_per_row, i / tiles_per_row))
            .collect()
    }

    /// A write of `value`'s low `bytes` (little endian) at title address `at`, in order with the
    /// rest of the list on the GPU (bottom-of-pipe value writes): 4- and 8-byte writes stay in
    /// `value_writes` and materialize as one coalesced trailing blit pass at submission time so
    /// mid-list hang breadcrumbs do not split compute/render encoders.
    pub fn write_value(&mut self, at: u64, value: u64, bytes: usize) {
        if bytes == 4 || bytes == 8 {
            let mask = if bytes == 4 { u64::from(u32::MAX) } else { u64::MAX };
            self.value_writes.push((at, bytes as u8, value & mask));
            return;
        }
        for (i, b) in value.to_le_bytes().iter().take(bytes).enumerate() {
            self.fill(at + i as u64, 1, *b);
        }
    }

    /// `SetDescriptorHeaps`.
    pub fn set_heaps(
        &mut self,
        resource: Option<&Rc<NativeHeap<B>>>,
        sampler: Option<&Rc<NativeHeap<B>>>,
    ) {
        self.state.heaps = (resource.cloned(), sampler.cloned());
    }

    pub fn set_compute_pipeline(&mut self, pso: &Rc<ComputePso<B>>) {
        self.state.compute = Some(pso.clone());
    }

    pub fn set_graphics_pipeline(&mut self, pso: &Rc<B::RenderPipeline>, topology: Topology) {
        self.state.graphics = Some((pso.clone(), topology));
        self.state.graphics_binding = None;
    }

    /// The argument layout of the graphics pipeline set last (a translated title shader's).
    pub fn set_graphics_binding(&mut self, binding: Option<Rc<Binding>>) {
        self.state.graphics_binding = binding;
    }

    /// `SetComputeRoot32BitConstants` (the whole parameter).
    pub fn set_compute_root_constants(&mut self, slot: usize, words: &[u32]) {
        #[cfg(target_os = "macos")]
        {
            self.state.compute_root_gen += 1;
        }
        set(
            &mut self.state.compute_root,
            slot,
            Root::Constants(words.to_vec()),
        );
    }

    /// `SetComputeRoot32BitConstant(s)` / `SetGraphicsRoot32BitConstant(s)` at `offset` words into
    /// the parameter: the words before it keep what was set (zero if nothing was).
    pub fn set_root_constants_at(&mut self, compute: bool, slot: usize, offset: usize, words: &[u32]) {
        #[cfg(target_os = "macos")]
        {
            if compute {
                self.state.compute_root_gen += 1;
            } else {
                self.state.graphics_root_gen += 1;
            }
        }
        let root = if compute {
            &mut self.state.compute_root
        } else {
            &mut self.state.graphics_root
        };
        if let Some(Some(Root::Constants(all))) = root.get_mut(slot) {
            if all.len() < offset + words.len() {
                all.resize(offset + words.len(), 0);
            }
            all[offset..offset + words.len()].copy_from_slice(words);
            return;
        }
        let mut all = vec![0; offset + words.len()];
        all[offset..offset + words.len()].copy_from_slice(words);
        set(root, slot, Root::Constants(all));
    }

    /// `SetComputeRootShaderResourceView` / `UnorderedAccessView` / `ConstantBufferView`.
    pub fn set_compute_root_view(&mut self, slot: usize, address: u64) {
        #[cfg(target_os = "macos")]
        {
            self.state.compute_root_gen += 1;
        }
        set(&mut self.state.compute_root, slot, Root::View(address));
    }

    /// `SetComputeRootDescriptorTable`.
    pub fn set_compute_root_table(&mut self, slot: usize, heap: &Rc<NativeHeap<B>>, index: usize) {
        #[cfg(target_os = "macos")]
        {
            self.state.compute_root_gen += 1;
        }
        set(
            &mut self.state.compute_root,
            slot,
            Root::Table(heap.clone(), index),
        );
    }

    pub fn set_graphics_root_constants(&mut self, slot: usize, words: &[u32]) {
        #[cfg(target_os = "macos")]
        {
            self.state.graphics_root_gen += 1;
        }
        set(
            &mut self.state.graphics_root,
            slot,
            Root::Constants(words.to_vec()),
        );
    }

    /// The graphics root views set (slot, title address), for diagnostics.
    pub fn graphics_root_views(&self) -> Vec<(usize, u64)> {
        let views = self.state.graphics_root.iter().enumerate();
        views.filter_map(|(slot, r)| match r {
            Some(Root::View(address)) => Some((slot, *address)),
            _ => None,
        })
        .collect()
    }

    pub fn set_graphics_root_view(&mut self, slot: usize, address: u64) {
        #[cfg(target_os = "macos")]
        {
            self.state.graphics_root_gen += 1;
        }
        set(&mut self.state.graphics_root, slot, Root::View(address));
    }

    pub fn set_graphics_root_table(&mut self, slot: usize, heap: &Rc<NativeHeap<B>>, index: usize) {
        #[cfg(target_os = "macos")]
        {
            self.state.graphics_root_gen += 1;
        }
        set(
            &mut self.state.graphics_root,
            slot,
            Root::Table(heap.clone(), index),
        );
    }

    /// `Dispatch`. Needs the compute pipeline set.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), String> {
        self.dispatch_from([x as usize, y as usize, z as usize], [u32::MAX; 3], None, None)
    }

    /// `DispatchX` with thread counts, of a pipeline translated for them
    /// (`baremetal_shader::emit::Options::thread_counts`): whole groups, rounded up, whose threads
    /// past the counts start with EXEC off.
    pub fn dispatch_threads(&mut self, threads: [u32; 3]) -> Result<(), String> {
        let per = self.state.compute.as_ref().ok_or("dispatch without a compute pipeline")?.threads;
        let groups = std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d]));
        self.dispatch_from(groups, threads, None, None)
    }

    /// One dispatch of `ExecuteIndirect`: its group counts are the three words at title address
    /// `record`, read on the GPU.
    pub fn dispatch_indirect(&mut self, record: u64) -> Result<(), String> {
        self.dispatch_from([0; 3], [u32::MAX; 3], Some(record), None)
    }

    /// Record `index` of an `ExecuteIndirect` of dispatches with a count buffer at title address
    /// `count`: it runs only if `index` is below the count, read on the GPU when it runs.
    pub fn dispatch_indirect_counted(
        &mut self,
        record: u64,
        count: u64,
        index: u32,
    ) -> Result<(), String> {
        self.dispatch_from([0; 3], [u32::MAX; 3], Some(record), Some((count, index)))
    }

    fn dispatch_from(
        &mut self,
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let pso = self
            .state
            .compute
            .clone()
            .ok_or("dispatch without a compute pipeline")?;
        if indirect.is_none() && skip_direct_dispatch(groups) {
            return Ok(());
        }
        self.push_cmd(Cmd::Dispatch {
            pso,
            root: self.state.compute_root.clone(),
            heaps: self.state.heaps.clone(),
            groups,
            threads,
            indirect,
            count,
            records: (0, 1),
        });
        Ok(())
    }

    /// Flushes any deferred `value_writes` overlapping `addr..addr+len` into `self.cmds` in order
    /// before a subsequent copy/fill accesses the same memory range.
    fn flush_overlapping_value_writes(&mut self, addr: u64, len: usize) {
        if self.value_writes.is_empty() || len == 0 {
            return;
        }
        let end = addr.saturating_add(len as u64);
        if !self
            .value_writes
            .iter()
            .any(|&(at, bytes, _)| at < end && addr < at.saturating_add(u64::from(bytes)))
        {
            return;
        }
        let flushed = std::mem::take(&mut self.value_writes);
        self.cmds.extend(super::value_writes::materialize_value_write_entries(flushed));
        // Value-write fills are never heap draws; keep the watermark honest for fail-closed scans.
        self.heap_draw_cmds_synced = self.cmds.len();
    }

    /// `CopyBufferRegion` between title addresses. Runs on the GPU, in order with the rest.
    pub fn copy_buffer_region(&mut self, dst: u64, src: u64, len: usize) {
        if len > 0 {
            self.flush_overlapping_value_writes(dst, len);
            self.flush_overlapping_value_writes(src, len);
            self.push_cmd(Cmd::Copy { dst, src, len });
        }
    }

    /// A byte fill of title memory (the console's `FillMemoryX`).
    pub fn fill(&mut self, dst: u64, len: usize, value: u8) {
        if len > 0 {
            self.flush_overlapping_value_writes(dst, len);
            self.push_cmd(Cmd::Fill { dst, len, value });
        }
    }

    /// Texture-to-texture region copy, ordered on the GPU with the rest of the list.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_region(
        &mut self,
        src: &Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: &Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    ) {
        if size.contains(&0) {
            return;
        }
        self.push_cmd(Cmd::CopyTexture {
            src: src.clone(),
            src_mip,
            src_slice,
            src_origin,
            size,
            dst: dst.clone(),
            dst_mip,
            dst_slice,
            dst_origin,
        });
    }

    /// Linear buffer footprint to texture region copy, ordered on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture(
        &mut self,
        src: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: &Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    ) {
        if len == 0 || size.contains(&0) {
            return;
        }
        self.flush_overlapping_value_writes(src, len);
        self.push_cmd(Cmd::CopyBufferToTexture {
            src,
            len,
            row_pitch,
            slice_pitch,
            size,
            dst: dst.clone(),
            dst_mip,
            dst_slice,
            dst_origin,
        });
    }

    /// Texture region to linear buffer footprint copy, ordered on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_buffer(
        &mut self,
        src: &Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    ) {
        if len == 0 || size.contains(&0) {
            return;
        }
        self.flush_overlapping_value_writes(dst, len);
        self.push_cmd(Cmd::CopyTextureToBuffer {
            src: src.clone(),
            src_mip,
            src_slice,
            src_origin,
            size,
            dst,
            len,
            row_pitch,
            slice_pitch,
        });
    }

    /// `OMSetRenderTargets`.
    pub fn set_render_targets(&mut self, color: &[Rc<B::Texture>], depth: Option<&Rc<B::Texture>>) {
        self.state.targets = Targets {
            color: Rc::from(color),
            depth: depth.cloned(),
        };
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn color_targets(&self) -> &[Rc<B::Texture>] {
        &self.state.targets.color
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn depth_target(&self) -> Option<&Rc<B::Texture>> {
        self.state.targets.depth.as_ref()
    }

    /// `ClearRenderTargetView`. shortcut: each clear is a render pass of its own (load action
    /// clear); folding it into the following draws' pass saves one pass per clear.
    pub fn clear_render_target(&mut self, target: &Rc<B::Texture>, color: [f32; 4]) {
        self.clear_render_target_exact(target, color.map(f64::from));
    }

    /// The same, to a clear colour in doubles: an integer target's 32-bit values exactly.
    pub fn clear_render_target_exact(&mut self, target: &Rc<B::Texture>, color: [f64; 4]) {
        self.push_cmd(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: None,
        });
    }

    pub fn clear_render_target_rects(
        &mut self,
        target: &Rc<B::Texture>,
        color: [f32; 4],
        rects: &[ClearRect],
    ) {
        self.clear_render_target_rects_exact(target, color.map(f64::from), rects);
    }

    pub fn clear_render_target_rects_exact(
        &mut self,
        target: &Rc<B::Texture>,
        color: [f64; 4],
        rects: &[ClearRect],
    ) {
        self.push_cmd(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: Some(std::sync::Arc::from(rects)),
        });
    }

    pub fn clear_depth(&mut self, target: &Rc<B::Texture>, depth: f32) {
        self.clear_depth_stencil(target, Some(depth), None);
    }

    /// Clear only the requested planes; absent values preserve their contents.
    pub fn clear_depth_stencil(
        &mut self,
        target: &Rc<B::Texture>,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) {
        if depth.is_some() || stencil.is_some() {
            self.push_cmd(Cmd::Clear {
                color: None,
                depth: Some((target.clone(), depth, stencil)),
                rects: None,
            });
        }
    }

    /// `RSSetViewports` (the first viewport; the host draws into one).
    pub fn set_viewport(&mut self, viewport: Option<Viewport>) {
        self.state.draw.viewport = viewport;
    }

    /// `RSSetScissorRects` (the first rectangle): left, top, right, bottom.
    pub fn set_scissor(&mut self, rect: Option<[i32; 4]>) {
        self.state.draw.scissor = rect;
    }

    /// `OMSetStencilRef`.
    pub fn set_stencil_ref(&mut self, reference: u32) {
        self.state.draw.stencil_ref = reference;
    }

    /// `OMSetSampleMaskX`: the single-sample Metal target uses sample 0 of each pixel.
    #[cfg(target_os = "macos")]
    pub fn set_sample_mask(&mut self, mask: u64) {
        let pixels = (0..4).fold(0, |bits, pixel| bits | (((mask >> (16 * pixel)) & 1) as u8) << pixel);
        self.state.draw.quad_sample_mask = (pixels != 0xf).then_some(pixels);
    }

    /// `OMSetBlendFactor`.
    pub fn set_blend_factor(&mut self, factor: [f32; 4]) {
        self.state.draw.blend_factor = factor;
    }

    /// `IASetVertexBuffers` for one slot: the title address of its data (the stride is the pipeline's).
    pub fn set_vertex_buffer(&mut self, slot: usize, address: u64) {
        self.set_vertex_buffer_sized(slot, address, u32::from(address != 0));
    }

    /// `IASetVertexBuffers` for one slot with its `SizeInBytes`.
    pub fn set_vertex_buffer_sized(&mut self, slot: usize, address: u64, size: u32) {
        let changed = if address == 0 || size == 0 {
            self.state.vertex.remove(&slot).is_some()
        } else {
            self.state.vertex.insert(slot, (address, size)) != Some((address, size))
        };
        #[cfg(target_os = "macos")]
        if changed {
            self.state.vertex_gen += 1;
        }
        #[cfg(not(target_os = "macos"))]
        let _ = changed;
    }

    /// The address bound as vertex buffer `slot`, if any (for the target trace).
    pub fn vertex_buffer_address(&self, slot: usize) -> Option<u64> {
        self.state.vertex.get(&slot).map(|&(addr, _)| addr)
    }

    pub fn set_index_buffer(&mut self, address: u64, wide: bool) {
        self.set_index_buffer_sized(address, u32::from(address != 0), wide);
    }

    /// `IASetIndexBuffer` with its `SizeInBytes`.
    pub fn set_index_buffer_sized(&mut self, address: u64, size: u32, wide: bool) {
        if address == 0 || size == 0 {
            self.state.index = None;
        } else {
            self.state.index = Some((address, size, wide));
        }
    }

    /// The bound index buffer: address, size and whether indices are 32-bit.
    pub fn index_buffer(&self) -> Option<(u64, u32, bool)> {
        self.state.index
    }

    pub fn clear_index_buffer(&mut self) {
        self.state.index = None;
    }

    fn draw_call(&mut self, call: DrawCall) -> Result<(), String> {
        self.draw_from(call, None, None)
    }

    /// One draw of `ExecuteIndirect`: its counts are the record at title address `record`
    /// (`D3D12_DRAW_INDEXED_ARGUMENTS` when `indexed`, else `D3D12_DRAW_ARGUMENTS`), read on the GPU.
    pub fn draw_indirect(&mut self, record: u64, indexed: bool) -> Result<(), String> {
        self.draw_indirect_from(record, indexed, None)
    }

    /// Record `index` of an `ExecuteIndirect` of draws with a count buffer at title address
    /// `count`: it draws only if `index` is below the count, read on the GPU when it runs.
    pub fn draw_indirect_counted(
        &mut self,
        record: u64,
        indexed: bool,
        count: u64,
        index: u32,
    ) -> Result<(), String> {
        self.draw_indirect_from(record, indexed, Some((count, index)))
    }

    /// One rectangle-list draw of `ExecuteIndirect` (`DrawCall::Rects`): the record at title
    /// address `record`, with `count` as [`Self::draw_indirect_counted`]'s.
    pub fn draw_rects_indirect(&mut self, record: u64, count: Option<(u64, u32)>) -> Result<(), String> {
        self.draw_from(DrawCall::Rects, Some(record), count)
    }

    /// One indexed rectangle-list draw of `ExecuteIndirect` whose index buffer holds one
    /// rectangle (`DrawCall::InstancedRect`), with `count` as [`Self::draw_indirect_counted`]'s.
    pub fn draw_one_rect_indirect(&mut self, record: u64, count: Option<(u64, u32)>) -> Result<(), String> {
        self.draw_from(DrawCall::InstancedRect, Some(record), count)
    }

    fn draw_indirect_from(
        &mut self,
        record: u64,
        indexed: bool,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let call = if indexed {
            DrawCall::Indexed {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
                wide: self
                    .state
                    .index
                    .ok_or("indexed draw without an index buffer")?
                    .2,
            }
        } else {
            DrawCall::Arrays {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }
        };
        self.draw_from(call, Some(record), count)
    }

    fn draw_from(
        &mut self,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let (pso, topology) = self
            .state
            .graphics
            .as_ref()
            .ok_or("draw without a graphics pipeline")?;
        if indirect.is_none() && skip_direct_draw(&call) {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if super::textures::bake::record_sources() && self.state.heaps.0.is_some() {
            self.may_bake |= self.state.graphics_binding.as_deref().is_some_and(super::textures::bake::is_heap_draw);
        }
        self.push_cmd(Cmd::Draw {
            pso: pso.clone(),
            binding: self.state.graphics_binding.clone(),
            topology: *topology,
            root: self.state.graphics_root.clone(),
            heaps: self.state.heaps.clone(),
            targets: self.state.targets.clone(),
            // A mesh dispatch reads no vertex or index buffers: stale ones are not resolved.
            vertex: if matches!(call, DrawCall::Mesh { .. }) {
                Vec::new()
            } else {
                self.state.vertex.iter().map(|(&slot, &(addr, size))| (slot, addr, size)).collect()
            },
            index: if matches!(call, DrawCall::Mesh { .. }) { None } else { self.state.index },
            state: self.state.draw,
            call,
            indirect,
            count,
            records: (0, 1),
        });
        super::slab_trace::note_draw(
            &self.state.draw,
            self.state.targets.color.len(),
            self.state.targets.depth.is_some(),
        );
        Ok(())
    }

    /// The `n` records of one `ExecuteIndirect`, at title address `first` and `stride` bytes apart,
    /// as one command: `record` records the first (with count index 0), and the command is
    /// widened to all `n`. The host prepares it once and runs each record as its own draw or
    /// dispatch, as `n` calls of `record` at each record (index `i`) would.
    pub fn indirect_records(
        &mut self,
        first: u64,
        stride: u32,
        n: u32,
        count: Option<u64>,
        record: impl FnOnce(&mut Self, u64, Option<(u64, u32)>) -> Result<(), String>,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let before = self.cmds.len();
        record(self, first, count.map(|c| (c, 0)))?;
        if self.cmds.len() > before
            && let Some(Cmd::Draw { records, .. } | Cmd::Dispatch { records, .. }) = self.cmds.last_mut()
        {
            *records = (stride, n);
        }
        Ok(())
    }

    pub fn draw_instanced(
        &mut self,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<(), String> {
        self.draw_call(DrawCall::Arrays {
            vertex_count: vertices,
            instance_count: instances,
            first_vertex,
            first_instance,
        })
    }

    /// `DispatchMesh` of a mesh pipeline.
    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) -> Result<(), String> {
        self.draw_call(DrawCall::Mesh { groups: [x, y, z] })
    }

    /// One `DispatchMesh` of `ExecuteIndirect`: its group counts are the record at title address
    /// `record`, read on the GPU; with `count`, only if the record's index is below the count.
    /// `groups` is `[0; 3]`, or `[0, 1, 1]` for a `DispatchMeshX` record (x only, see `DrawCall`).
    pub fn dispatch_mesh_indirect(&mut self, record: u64, count: Option<(u64, u32)>, groups: [u32; 3]) -> Result<(), String> {
        self.draw_from(DrawCall::Mesh { groups }, Some(record), count)
    }

    pub fn draw_indexed_instanced(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Result<(), String> {
        let wide = self
            .state
            .index
            .ok_or("indexed draw without an index buffer")?
            .2;
        self.draw_call(DrawCall::Indexed {
            index_count: indices,
            instance_count: instances,
            first_index,
            base_vertex,
            first_instance,
            wide,
        })
    }
}

#[cfg(all(test, target_os = "macos"))]
mod heap_draw_cmds_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use crate::native::title::Title;
    use baremetal_backend::resources::HeapKind;

    fn heap_binding() -> Binding {
        Binding {
            heap: true,
            name: "heap_draw_cmds_test".into(),
            ..Binding::default()
        }
    }

    #[test]
    fn heap_draw_cmds_tracks_draw_dispatch_reset_and_cut() {
        let title = Title::new(Recording::default(), Default::default());
        let slots = vec![0u32; 32 * 8];
        let heap = title.host.heap(HeapKind::Resource, slots.as_ptr() as u64, 32).unwrap();
        let mut l = NativeList::<Recording>::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(heap_binding()),
        }));
        l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        l.set_graphics_binding(Some(Rc::new(heap_binding())));

        l.barrier();
        assert_eq!(l.heap_draw_cmds_synced, l.cmds.len());
        assert!(l.heap_draw_cmds.is_empty());
        assert!(l.table_cmds.is_empty());

        // Empty root: heap-draw scan would no-op — not indexed.
        l.dispatch(1, 1, 1).unwrap();
        assert!(l.heap_draw_cmds.is_empty());
        assert!(l.table_cmds.is_empty(), "no Root::Table bound yet");
        assert_eq!(l.heap_draw_cmds_synced, 2);

        l.set_compute_root_constants(0, &[7]);
        l.dispatch(1, 1, 1).unwrap();
        assert_eq!(l.heap_draw_cmds, vec![2]);
        assert!(l.table_cmds.is_empty());

        l.copy_buffer_region(0x1000, 0x2000, 16);
        l.set_graphics_root_constants(0, &[3]);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        assert_eq!(l.heap_draw_cmds, vec![2, 4]);
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds_synced, l.cmds.len());

        let cut = l.cut();
        assert!(l.cmds.is_empty());
        assert!(l.heap_draw_cmds.is_empty());
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds_synced, 0);
        assert_eq!(cut.heap_draw_cmds, vec![2, 4]);
        assert!(cut.table_cmds.is_empty());
        assert_eq!(cut.heap_draw_cmds_synced, cut.cmds.len());

        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(heap_binding()),
        }));
        l.set_compute_root_constants(0, &[1]);
        l.dispatch(1, 1, 1).unwrap();
        assert_eq!(l.heap_draw_cmds, vec![0]);
        l.reset();
        assert!(l.heap_draw_cmds.is_empty());
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds_synced, 0);
        assert!(l.cmds.is_empty());
        drop(slots);
    }

    #[test]
    fn table_cmds_tracks_table_draws_across_push_reset_cut_snapshot_merge() {
        let title = Title::new(Recording::default(), Default::default());
        let slots = vec![0u32; 32 * 8];
        let heap = title.host.heap(HeapKind::Resource, slots.as_ptr() as u64, 32).unwrap();
        let mut l = NativeList::<Recording>::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(Binding {
                table_entries: vec![(0, 4)],
                ..heap_binding()
            }),
        }));
        l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        l.set_graphics_binding(Some(Rc::new(Binding {
            table_entries: vec![(0, 4)],
            ..heap_binding()
        })));

        l.barrier();
        l.copy_buffer_region(0x1000, 0x2000, 16);
        l.fill(0x3000, 64, 0);
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds_synced, l.cmds.len());

        // Constants-only dispatch: not indexed in table_cmds.
        l.set_compute_root_constants(0, &[1, 2, 3, 4]);
        l.dispatch(1, 1, 1).unwrap();
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds, vec![3]);

        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        assert_eq!(l.table_cmds, vec![4]);
        assert_eq!(l.heap_draw_cmds_synced, l.cmds.len());

        l.set_graphics_root_table(0, &heap, 8);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        assert_eq!(l.table_cmds, vec![4, 5]);

        let snap = l.snapshot();
        assert_eq!(snap.table_cmds, l.table_cmds);
        assert_eq!(snap.heap_draw_cmds_synced, snap.cmds.len());

        let cut = l.cut();
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds_synced, 0);
        assert_eq!(cut.table_cmds, vec![4, 5]);
        assert_eq!(cut.heap_draw_cmds_synced, cut.cmds.len());

        // Mid-list merge rebuilds both indexes (insert shifts indices after pos 1).
        let mut m = cut;
        m.merge_cmds(vec![(1, Cmd::Barrier)]);
        assert_eq!(m.table_cmds, vec![5, 6]);
        assert_eq!(m.heap_draw_cmds_synced, m.cmds.len());

        m.reset();
        assert!(m.table_cmds.is_empty());
        assert_eq!(m.heap_draw_cmds_synced, 0);

        // Direct cmds.push leaves watermark stale → fail-closed.
        let mut stale = NativeList::<Recording>::default();
        stale.set_heaps(Some(&heap), None);
        stale.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(Binding {
                table_entries: vec![(0, 4)],
                ..heap_binding()
            }),
        }));
        stale.set_compute_root_table(0, &heap, 0);
        stale.cmds.push(Cmd::Dispatch {
            pso: Rc::new(ComputePso {
                pso: (),
                threads: [64, 1, 1],
                binding: Some(Binding {
                    table_entries: vec![(0, 4)],
                    ..heap_binding()
                }),
            }),
            root: vec![Some(Root::Table(heap.clone(), 0))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [64, 1, 1],
            indirect: None,
            count: None,
            records: (0, 1),
        });
        assert!(stale.table_cmds.is_empty());
        assert_ne!(stale.heap_draw_cmds_synced, stale.cmds.len());
        drop(slots);
    }

    #[test]
    fn non_heap_draw_and_dispatch_without_heap_are_not_indexed() {
        let mut l = NativeList::<Recording>::default();
        l.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(Binding {
                heap: false,
                name: "plain".into(),
                ..Binding::default()
            }),
        }));
        l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        l.set_graphics_binding(Some(Rc::new(Binding::default())));
        l.dispatch(1, 1, 1).unwrap();
        l.draw_instanced(3, 1, 0, 0).unwrap();
        assert!(l.heap_draw_cmds.is_empty());
        assert!(l.table_cmds.is_empty());
        assert_eq!(l.heap_draw_cmds_synced, l.cmds.len());
    }
}

/// The caps on direct work (#20), on a list of the CPU-only `Recording` backend: no GPU runs.
#[cfg(all(test, target_os = "macos"))]
mod cap_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;

    fn list() -> NativeList<Recording> {
        let mut l = NativeList::<Recording>::default();
        l.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [64, 1, 1], binding: None }));
        l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        l.set_index_buffer(0x1000, true);
        l
    }

    #[test]
    fn quad_sample_mask_is_captured_per_draw_and_reset_with_the_list() {
        let mut l = list();
        l.set_sample_mask(0x0000_ffff_0000_ffff);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        l.set_sample_mask(0xffff_0000_ffff_0000);
        l.draw_indexed_instanced(3, 1, 0, 0, 0).unwrap();
        l.set_sample_mask(0x0002_0002_0002_0002);
        l.dispatch_mesh(1, 1, 1).unwrap();
        l.set_sample_mask(u64::MAX);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        let masks: Vec<_> = l.cmds.iter().map(|cmd| match cmd {
            Cmd::Draw { state, .. } => state.quad_sample_mask,
            _ => panic!("expected a draw"),
        }).collect();
        assert_eq!(masks, [Some(0b0101), Some(0b1010), Some(0), None]);
        l.set_sample_mask(0);
        l.reset();
        assert_eq!(l.state.draw.quad_sample_mask, None);
    }

    #[test]
    fn work_up_to_the_caps_is_recorded() {
        let mut l = list();
        l.dispatch(1 << 11, 1 << 11, 1).unwrap();
        l.dispatch(9192, 1, 1).unwrap();
        l.draw_instanced(1 << 6, 1 << 20, 0, 0).unwrap();
        l.draw_indexed_instanced(1 << 26, 1, 0, 0, 0).unwrap();
        l.dispatch_mesh(1 << 22, 1, 1).unwrap();
        assert_eq!(l.cmds.len(), 5);
    }

    #[test]
    fn a_direct_call_past_a_cap_records_nothing_and_is_counted() {
        let before = capped();
        let mut l = list();
        // The garbage of #20's record, as direct counts.
        l.dispatch(3_190_467_240, 1_051_372_204, 2_139_095_039).unwrap();
        l.dispatch(1 << 11, 1 << 11, 2).unwrap();
        l.dispatch_threads([u32::MAX, u32::MAX, 1]).unwrap();
        l.draw_instanced(3, 864_026_624, 0, 0).unwrap();
        l.draw_instanced((1 << 26) + 1, 1, 0, 0).unwrap();
        l.draw_indexed_instanced(1 << 14, 1 << 13, 0, 0, 0).unwrap();
        l.dispatch_mesh(1 << 11, 1 << 11, 2).unwrap();
        assert!(l.cmds.is_empty());
        let after = capped();
        assert!(after[Capped::Dispatch as usize] >= before[Capped::Dispatch as usize] + 3);
        assert!(after[Capped::Draw as usize] >= before[Capped::Draw as usize] + 3);
        assert!(after[Capped::Mesh as usize] >= before[Capped::Mesh as usize] + 1);
    }

    #[test]
    fn a_capped_draw_still_needs_its_pipeline() {
        let mut l = NativeList::<Recording>::default();
        assert!(l.draw_instanced(3, u32::MAX, 0, 0).is_err());
        assert!(l.dispatch(u32::MAX, u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn the_caps_are_on_the_product_and_do_not_overflow() {
        assert!(!groups_over_cap([MAX_GROUPS, 1, 1]));
        assert!(groups_over_cap([MAX_GROUPS + 1, 1, 1]));
        assert!(groups_over_cap([u64::from(u32::MAX); 3]));
        assert!(!groups_over_cap([0, u64::from(u32::MAX), u64::from(u32::MAX)]));
        let arrays = |v, i| DrawCall::Arrays { vertex_count: v, instance_count: i, first_vertex: 0, first_instance: 0 };
        assert_eq!(draw_over_cap(&arrays(u32::MAX, u32::MAX)), Some(Capped::Draw));
        assert_eq!(draw_over_cap(&arrays(1, (1 << 20) + 1)), Some(Capped::Draw));
        assert_eq!(draw_over_cap(&arrays(1 << 6, 1 << 20)), None);
        assert_eq!(draw_over_cap(&DrawCall::Rects), None);
    }

    /// One log line per kind: only the first call of a kind is logged.
    #[test]
    fn only_the_first_capped_call_of_a_kind_is_logged() {
        // Whichever test caps a mesh dispatch first logs it; after that none is.
        note_capped(Capped::Mesh, &"first");
        assert!(!note_capped(Capped::Mesh, &"second"));
        assert!(!note_capped(Capped::Mesh, &"third"));
    }
}

#[cfg(test)]
mod targets_same_by_tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;

    #[test]
    fn same_by_compares_color_len_pairs_and_depth_with_eq() {
        let color_a = Rc::new(1usize);
        let color_b = Rc::new(1usize);
        let depth_a = Rc::new(9usize);
        let depth_b = Rc::new(9usize);
        let left = Targets::<Recording> {
            color: Rc::from([color_a.clone()]),
            depth: Some(depth_a.clone()),
        };
        let right = Targets::<Recording> {
            color: Rc::from([color_b.clone()]),
            depth: Some(depth_b.clone()),
        };
        assert!(!left.same(&right), "distinct Rc objects are not same by pointer");
        assert!(
            left.same_by(&right, |a, b| **a == **b),
            "same_by accepts equal attachment values"
        );
        assert!(!left.same_by(&right, |_, _| false));
        let longer = Targets::<Recording> {
            color: Rc::from([color_a.clone(), color_a.clone()]),
            depth: Some(depth_a),
        };
        assert!(!left.same_by(&longer, |_, _| true), "color length must match");
        let no_depth = Targets::<Recording> {
            color: Rc::from([color_a]),
            depth: None,
        };
        assert!(!left.same_by(&no_depth, |_, _| true), "depth Option pairs must match");
    }
}

#[cfg(test)]
mod dxil_scanner_tests {
    use super::*;
    use baremetal_shader::emit::HostShader;

    struct BitWriter {
        words: Vec<u32>,
        cur: u32,
        used: u32,
        widths: Vec<u32>,
        starts: Vec<usize>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { words: Vec::new(), cur: 0, used: 0, widths: Vec::new(), starts: Vec::new() }
        }

        fn bits(&mut self, mut val: u64, mut width: u32) {
            while width > 0 {
                let take = width.min(32 - self.used);
                let mask = if take == 32 { u64::from(u32::MAX) } else { (1u64 << take) - 1 };
                self.cur |= ((val & mask) as u32) << self.used;
                self.used += take;
                val >>= take;
                width -= take;
                if self.used == 32 {
                    self.words.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }

        fn vbr(&mut self, mut val: u64, width: u32) {
            let step = width - 1;
            let hi = 1u64 << step;
            let mask = hi - 1;
            loop {
                let chunk = val & mask;
                val >>= step;
                if val == 0 {
                    self.bits(chunk, width);
                    break;
                }
                self.bits(chunk | hi, width);
            }
        }

        fn align32(&mut self) {
            if self.used > 0 {
                self.words.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }

        fn enter(&mut self, id: u64, new_w: u32) {
            let cur_w = self.widths.last().copied().unwrap_or(2);
            self.bits(1, cur_w);
            self.vbr(id, 8);
            self.vbr(u64::from(new_w), 4);
            self.align32();
            self.starts.push(self.words.len());
            self.words.push(0);
            self.widths.push(new_w);
        }

        fn record(&mut self, code: u64, ops: &[u64]) {
            let cur_w = *self.widths.last().expect("inside block");
            self.bits(3, cur_w);
            self.vbr(code, 6);
            self.vbr(ops.len() as u64, 6);
            for &op in ops {
                self.vbr(op, 6);
            }
        }

        fn exit(&mut self) {
            let cur_w = self.widths.pop().expect("open block");
            self.bits(0, cur_w);
            self.align32();
            let start = self.starts.pop().expect("block length slot");
            self.words[start] = (self.words.len() - start - 1) as u32;
        }

        fn finish_dxbc(mut self) -> Vec<u8> {
            self.align32();
            let mut bc = Vec::with_capacity(4 + self.words.len() * 4);
            bc.extend_from_slice(b"BC\xC0\xDE");
            for w in self.words {
                bc.extend_from_slice(&w.to_le_bytes());
            }
            let part_len = (24 + bc.len()) as u32;
            let total_len = 36 + 8 + part_len;
            let mut out = Vec::with_capacity(total_len as usize);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&total_len.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&36u32.to_le_bytes());
            out.extend_from_slice(b"DXIL");
            out.extend_from_slice(&part_len.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(b"DXIL");
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&16u32.to_le_bytes());
            out.extend_from_slice(&(bc.len() as u32).to_le_bytes());
            out.extend_from_slice(&bc);
            out
        }
    }

    fn signed(v: i64) -> u64 {
        if v >= 0 { (v as u64) << 1 } else { ((-v) as u64) << 1 | 1 }
    }

    const TY_VOID: u64 = 0;
    const TY_I32: u64 = 1;
    const TY_I1: u64 = 2;
    const TY_HANDLE: u64 = 3;
    const TY_PROPS: u64 = 4;
    const TY_FN_MAIN: u64 = 5;
    const TY_FN_TID: u64 = 6;
    const TY_FN_CREATE_HEAP: u64 = 7;
    const TY_FN_ANNOTATE: u64 = 8;
    const TY_FN_RES_NONVOID: u64 = 9;
    const TY_FN_RES_VOID: u64 = 10;
    const TY_BIND: u64 = 11;
    const TY_FN_CREATE_BIND: u64 = 12;

    enum TestInst {
        Alloca { ty: u64, size: u64 },
        Store { ptr: u64, val: u64 },
        Load { ptr: u64, ty: u64 },
        Bin { op: u64, lhs: u64, rhs: u64 },
        Extract { agg: u64, idx: u64 },
        Call { fn_ty: u64, callee: u64, args: Vec<u64>, is_void: bool },
    }

    struct MiniDxil {
        funcs: Vec<(String, u64, bool)>,
        i32_consts: Vec<u32>,
        props_consts: Vec<u32>,
        bind_consts: Vec<(u32, u32, u8)>,
        insts: Vec<TestInst>,
        next_inst: u64,
        inst_base: u64,
        bool_false: u64,
        bool_true: u64,
        props_base: u64,
        bind_base: u64,
        const_base: u64,
    }

    impl MiniDxil {
        fn new(decls: &[(&str, u64)], extra_i32s: &[u32], props: &[u32]) -> Self {
            Self::new_with_binds(decls, extra_i32s, props, &[])
        }

        fn new_with_binds(
            decls: &[(&str, u64)],
            extra_i32s: &[u32],
            props: &[u32],
            binds: &[(u32, u32, u8)],
        ) -> Self {
            let mut funcs = vec![("main".to_string(), TY_FN_MAIN, true)];
            for &(name, fty) in decls {
                funcs.push((name.to_string(), fty, false));
            }
            let mut i32_consts = vec![0u32, 1u32];
            for &v in extra_i32s.iter().chain(props.iter()) {
                if !i32_consts.contains(&v) {
                    i32_consts.push(v);
                }
            }
            for &(lo, sp, cl) in binds {
                for v in [lo, sp, u32::from(cl)] {
                    if !i32_consts.contains(&v) {
                        i32_consts.push(v);
                    }
                }
            }
            let const_base = funcs.len() as u64;
            let bool_false = const_base + i32_consts.len() as u64;
            let bool_true = bool_false + 1;
            let props_base = bool_true + 1;
            let bind_base = props_base + props.len() as u64;
            let inst_base = bind_base + binds.len() as u64;
            Self {
                funcs,
                i32_consts,
                props_consts: props.to_vec(),
                bind_consts: binds.to_vec(),
                insts: Vec::new(),
                next_inst: inst_base,
                inst_base,
                bool_false,
                bool_true,
                props_base,
                bind_base,
                const_base,
            }
        }

        fn fn_id(&self, name: &str) -> u64 {
            self.funcs.iter().position(|(n, ..)| n == name).expect("declared fn") as u64
        }

        fn c_i32(&self, v: u32) -> u64 {
            let idx = self.i32_consts.iter().position(|&x| x == v).expect("i32 const");
            self.const_base + idx as u64
        }

        fn c_props(&self, p0: u32) -> u64 {
            let idx = self.props_consts.iter().position(|&x| x == p0).expect("props const");
            self.props_base + idx as u64
        }

        fn c_bind(&self, b: (u32, u32, u8)) -> u64 {
            let idx = self.bind_consts.iter().position(|&x| x == b).expect("bind const");
            self.bind_base + idx as u64
        }

        fn alloca(&mut self, ty: u64) -> u64 {
            let id = self.next_inst;
            let one = self.c_i32(1);
            self.insts.push(TestInst::Alloca { ty, size: one });
            self.next_inst += 1;
            id
        }

        fn store(&mut self, ptr: u64, val: u64) {
            self.insts.push(TestInst::Store { ptr, val });
        }

        fn load(&mut self, ptr: u64, ty: u64) -> u64 {
            let id = self.next_inst;
            self.insts.push(TestInst::Load { ptr, ty });
            self.next_inst += 1;
            id
        }

        fn bin(&mut self, op: u64, lhs: u64, rhs: u64) -> u64 {
            let id = self.next_inst;
            self.insts.push(TestInst::Bin { op, lhs, rhs });
            self.next_inst += 1;
            id
        }

        fn extract(&mut self, agg: u64, idx: u64) -> u64 {
            let id = self.next_inst;
            self.insts.push(TestInst::Extract { agg, idx });
            self.next_inst += 1;
            id
        }

        fn call(&mut self, name: &str, args: Vec<u64>) -> Option<u64> {
            let callee = self.fn_id(name);
            let fn_ty = self.funcs[callee as usize].1;
            let is_void = fn_ty == TY_FN_RES_VOID || fn_ty == TY_FN_MAIN;
            self.insts.push(TestInst::Call { fn_ty, callee, args, is_void });
            if is_void {
                None
            } else {
                let id = self.next_inst;
                self.next_inst += 1;
                Some(id)
            }
        }

        fn build(self) -> Vec<u8> {
            let mut w = BitWriter::new();
            w.enter(8, 4); // MODULE_BLOCK

            // TYPE_BLOCK
            w.enter(17, 4);
            w.record(1, &[13]);
            w.record(2, &[]); // 0: void
            w.record(7, &[32]); // 1: i32
            w.record(7, &[1]); // 2: i1
            let chars = |s: &str| s.bytes().map(u64::from).collect::<Vec<_>>();
            w.record(19, &chars("dx.types.Handle"));
            w.record(20, &[0, TY_I32]); // 3: dx.types.Handle
            w.record(19, &chars("dx.types.ResourceProperties"));
            w.record(20, &[0, TY_I32, TY_I32]); // 4: dx.types.ResourceProperties
            w.record(21, &[0, TY_VOID]); // 5: void ()
            w.record(21, &[0, TY_I32, TY_I32, TY_I32]); // 6: i32 (i32, i32)
            w.record(21, &[0, TY_HANDLE, TY_I32, TY_I32, TY_I1, TY_I1]); // 7: createHandleFromHeap
            w.record(21, &[0, TY_HANDLE, TY_I32, TY_HANDLE, TY_PROPS]); // 8: annotateHandle
            w.record(21, &[0, TY_I32, TY_I32, TY_HANDLE, TY_I32]); // 9: res non-void
            w.record(21, &[0, TY_VOID, TY_I32, TY_HANDLE, TY_I32]); // 10: res void
            w.record(19, &chars("dx.types.ResBind"));
            w.record(20, &[0, TY_I32, TY_I32, TY_I32, TY_I32]); // 11: dx.types.ResBind
            w.record(21, &[0, TY_HANDLE, TY_I32, TY_BIND, TY_I32, TY_I1]); // 12: createHandleFromBinding
            w.exit();

            for &(_, fty, has_body) in &self.funcs {
                w.record(8, &[fty, 0, u64::from(!has_body), 0]);
            }

            // CONSTANTS_BLOCK
            w.enter(11, 4);
            w.record(1, &[TY_I32]);
            for &v in &self.i32_consts {
                w.record(4, &[signed(i64::from(v as i32))]);
            }
            w.record(1, &[TY_I1]);
            w.record(4, &[signed(0)]);
            w.record(4, &[signed(-1)]);
            if !self.props_consts.is_empty() {
                w.record(1, &[TY_PROPS]);
                let zero = self.c_i32(0);
                for &p0 in &self.props_consts {
                    let p0_id = self.c_i32(p0);
                    w.record(7, &[p0_id, zero]);
                }
            }
            if !self.bind_consts.is_empty() {
                w.record(1, &[TY_BIND]);
                for &(lo, sp, cl) in &self.bind_consts {
                    let lo_id = self.c_i32(lo);
                    let sp_id = self.c_i32(sp);
                    let cl_id = self.c_i32(u32::from(cl));
                    w.record(7, &[lo_id, lo_id, sp_id, cl_id]);
                }
            }
            w.exit();

            // VALUE_SYMTAB_BLOCK
            w.enter(14, 4);
            for (i, (name, ..)) in self.funcs.iter().enumerate() {
                let mut ops = vec![i as u64];
                ops.extend(name.bytes().map(u64::from));
                w.record(1, &ops);
            }
            w.exit();

            // FUNCTION_BLOCK
            w.enter(12, 4);
            w.record(1, &[1]);
            let mut inst_id = self.inst_base;
            for inst in self.insts {
                match inst {
                    TestInst::Alloca { ty, size } => {
                        w.record(19, &[ty, TY_I32, size, (1 << 6) | 4]);
                        inst_id += 1;
                    }
                    TestInst::Store { ptr, val } => {
                        w.record(44, &[inst_id - ptr, inst_id - val, 3, 0]);
                    }
                    TestInst::Load { ptr, ty } => {
                        w.record(20, &[inst_id - ptr, ty, 3, 0]);
                        inst_id += 1;
                    }
                    TestInst::Bin { op, lhs, rhs } => {
                        w.record(2, &[inst_id - lhs, inst_id - rhs, op]);
                        inst_id += 1;
                    }
                    TestInst::Extract { agg, idx } => {
                        w.record(26, &[inst_id - agg, idx]);
                        inst_id += 1;
                    }
                    TestInst::Call { fn_ty, callee, args, is_void } => {
                        let mut ops = vec![0, 1 << 15, fn_ty, inst_id - callee];
                        for a in args {
                            ops.push(inst_id - a);
                        }
                        w.record(34, &ops);
                        if !is_void {
                            inst_id += 1;
                        }
                    }
                }
            }
            w.record(10, &[]); // ret
            w.exit();

            w.exit(); // MODULE_BLOCK
            w.finish_dxbc()
        }
    }

    fn host_cs(dxil: Vec<u8>) -> HostShader {
        HostShader {
            stage: baremetal_shader::HwStage::Cs,
            dxil,
            user_data: vec![],
            samplers: vec![],
            static_samplers: vec![],
            root_cbvs: vec![],
            root_srvs: vec![],
            root_uavs: vec![],
            memory: false,
            memory_writes: false,
            view_addresses: false,
            sampler_words: false,
            heap: true,
            heap_writes: false,
            view_marks: false,
            splits: vec![],
            table_entries: vec![],
            uses_hw_rt: false,
        }
    }

    #[test]
    fn dxil_alloca_record_does_not_fail_closed() {
        let mut m = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.textureLoad.f32", TY_FN_RES_NONVOID),
            ],
            &[66, 93, 216, 218],
            &[2],
        );
        let z = m.c_i32(0);
        // Op::Alloca (code 19) + store + load before bindless Texture2D SRV.
        let slot = m.alloca(TY_I32);
        m.store(slot, z);
        let _loaded = m.load(slot, TY_I32);
        let tid = m.call("dx.op.threadId.i32", vec![m.c_i32(93), z]).unwrap();
        let h_raw = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), tid, m.bool_false, m.bool_true])
            .unwrap();
        let h_tex = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h_raw, m.c_props(2)]).unwrap();
        let _ = m.call("dx.op.textureLoad.f32", vec![m.c_i32(66), h_tex, z]);
        let dxil = m.build();

        let info = analyze_dxil(&dxil, &[], true);
        assert!(!info.writes_textures, "Op::Alloca must not cause fail-closed writes_textures");
        assert!(!info.unbounded_texture_writes);
        assert!(!info.unbounded_buffer_writes);
        assert!(!info.typed_buffers);
        assert!(!info.reads_typed_buffers);
        assert!(!info.unbounded_typed_buffers);
        assert!(info.heap_access.unbounded);
        assert!(info.heap_access.unbounded_textures);
        assert!(!info.heap_access.unbounded_buffers);

        let binding = Binding::of(&host_cs(dxil));
        assert!(!binding.writes_textures);
        assert!(!binding.reads_typed_buffers);
        assert!(binding.effective_unbounded_textures());
        assert!(!binding.effective_unbounded_buffers());
        assert_eq!(binding.effective_unbounded_write_mask(), 0);
    }

    #[test]
    fn dxil_cse_multi_annotated_handle_separates_texture_srv_and_buffer_uav_writes() {
        // Shared createHandleFromHeap annotated as Texture2D SRV (2) + RawBuffer UAV (11 | 0x1000),
        // with textureLoad on the SRV and rawBufferStore on the UAV.
        let mut m = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.textureLoad.f32", TY_FN_RES_NONVOID),
                ("dx.op.rawBufferStore.f32", TY_FN_RES_VOID),
            ],
            &[66, 93, 140, 216, 218],
            &[2, 11 | 0x1000],
        );
        let z = m.c_i32(0);
        let tid = m.call("dx.op.threadId.i32", vec![m.c_i32(93), z]).unwrap();
        let h_shared = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), tid, m.bool_false, m.bool_true])
            .unwrap();
        let h_tex = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h_shared, m.c_props(2)]).unwrap();
        let h_buf = m
            .call("dx.op.annotateHandle", vec![m.c_i32(216), h_shared, m.c_props(11 | 0x1000)])
            .unwrap();
        let _ = m.call("dx.op.textureLoad.f32", vec![m.c_i32(66), h_tex, z]);
        let _ = m.call("dx.op.rawBufferStore.f32", vec![m.c_i32(140), h_buf, z]);
        let dxil = m.build();

        let info = analyze_dxil(&dxil, &[], true);
        assert!(!info.writes_textures, "CSE multi-annotated Texture SRV + Buffer UAV must not mark writes_textures");
        assert!(info.heap_access.unbounded);
        assert!(info.heap_access.unbounded_textures);
        assert!(info.heap_access.unbounded_buffers);
        assert!(info.heap_access.unbounded_writes);
        assert!(
            !info.unbounded_texture_writes,
            "Texture SRV sharing createHandleFromHeap with Buffer UAV must not set unbounded_texture_writes"
        );
        assert!(info.unbounded_buffer_writes);

        let binding = Binding::of(&host_cs(dxil));
        assert!(!binding.writes_textures);
        assert_eq!(binding.effective_unbounded_write_mask(), baremetal_backend::backend::HEAP_WRITE_BUFFERS);

        // Negative control: annotateHandle on a non-created handle (loaded from alloca) fails closed.
        let mut bad = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
            ],
            &[93, 216, 218],
            &[11],
        );
        let z = bad.c_i32(0);
        let tid = bad.call("dx.op.threadId.i32", vec![bad.c_i32(93), z]).unwrap();
        let h_raw = bad
            .call("dx.op.createHandleFromHeap", vec![bad.c_i32(218), tid, bad.bool_false, bad.bool_true])
            .unwrap();
        let slot = bad.alloca(TY_HANDLE);
        bad.store(slot, h_raw);
        let h_loaded = bad.load(slot, TY_HANDLE);
        let _ = bad.call("dx.op.annotateHandle", vec![bad.c_i32(216), h_loaded, bad.c_props(11)]);
        let bad_info = analyze_dxil(&bad.build(), &[], true);
        assert!(bad_info.writes_textures, "unknown handle passed to annotateHandle must fail closed");
    }

    #[test]
    fn dxil_readonly_rw_texture_uav_does_not_mark_texture_writes() {
        // 1. Read-only RWTexture2D UAV (2 | 0x1000) used only by textureLoad: no texture writes.
        let mut ro = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.textureLoad.f32", TY_FN_RES_NONVOID),
            ],
            &[66, 93, 216, 218],
            &[2 | 0x1000],
        );
        let z = ro.c_i32(0);
        let tid = ro.call("dx.op.threadId.i32", vec![ro.c_i32(93), z]).unwrap();
        let h_raw = ro
            .call("dx.op.createHandleFromHeap", vec![ro.c_i32(218), tid, ro.bool_false, ro.bool_true])
            .unwrap();
        let h_uav = ro
            .call("dx.op.annotateHandle", vec![ro.c_i32(216), h_raw, ro.c_props(2 | 0x1000)])
            .unwrap();
        let _ = ro.call("dx.op.textureLoad.f32", vec![ro.c_i32(66), h_uav, z]);
        let ro_dxil = ro.build();

        let ro_info = analyze_dxil(&ro_dxil, &[], true);
        assert!(!ro_info.writes_textures, "read-only RWTexture UAV must not mark writes_textures");
        assert!(!ro_info.unbounded_texture_writes);
        assert!(!ro_info.unbounded_buffer_writes);
        assert!(!ro_info.heap_access.unbounded_writes);
        assert!(ro_info.heap_access.unbounded_textures);
        assert!(!ro_info.heap_access.unbounded_buffers);
        let ro_binding = Binding::of(&host_cs(ro_dxil));
        assert!(!ro_binding.writes_textures);
        assert_eq!(ro_binding.effective_unbounded_write_mask(), 0);

        // 2. Positive control: actual textureStore.f32 marks writes_textures + unbounded_texture_writes.
        let mut wr = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.textureStore.f32", TY_FN_RES_VOID),
            ],
            &[67, 93, 216, 218],
            &[2 | 0x1000],
        );
        let z = wr.c_i32(0);
        let tid = wr.call("dx.op.threadId.i32", vec![wr.c_i32(93), z]).unwrap();
        let h_raw = wr
            .call("dx.op.createHandleFromHeap", vec![wr.c_i32(218), tid, wr.bool_false, wr.bool_true])
            .unwrap();
        let h_uav = wr
            .call("dx.op.annotateHandle", vec![wr.c_i32(216), h_raw, wr.c_props(2 | 0x1000)])
            .unwrap();
        let _ = wr.call("dx.op.textureStore.f32", vec![wr.c_i32(67), h_uav, z]);
        let wr_dxil = wr.build();
        let wr_info = analyze_dxil(&wr_dxil, &[], true);
        assert!(wr_info.writes_textures);
        assert!(wr_info.unbounded_texture_writes);
        assert!(!wr_info.unbounded_buffer_writes);
        let wr_binding = Binding::of(&host_cs(wr_dxil));
        assert!(wr_binding.writes_textures);
        assert_eq!(wr_binding.effective_unbounded_write_mask(), baremetal_backend::backend::HEAP_WRITE_TEXTURES);

        // 3. Negative control: unknown handle (loaded from alloca) reaching textureStore fails closed.
        let mut unk = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.textureStore.f32", TY_FN_RES_VOID),
            ],
            &[67, 93, 216, 218],
            &[2 | 0x1000],
        );
        let z = unk.c_i32(0);
        let tid = unk.call("dx.op.threadId.i32", vec![unk.c_i32(93), z]).unwrap();
        let h_raw = unk
            .call("dx.op.createHandleFromHeap", vec![unk.c_i32(218), tid, unk.bool_false, unk.bool_true])
            .unwrap();
        let h_uav = unk
            .call("dx.op.annotateHandle", vec![unk.c_i32(216), h_raw, unk.c_props(2 | 0x1000)])
            .unwrap();
        let slot = unk.alloca(TY_HANDLE);
        unk.store(slot, h_uav);
        let h_loaded = unk.load(slot, TY_HANDLE);
        let _ = unk.call("dx.op.textureStore.f32", vec![unk.c_i32(67), h_loaded, z]);
        let unk_info = analyze_dxil(&unk.build(), &[], true);
        assert!(unk_info.writes_textures);
        assert!(unk_info.unbounded_texture_writes);
    }

    #[test]
    fn dxil_buffer_store_only_sets_typed_buffers_but_not_reads_typed_buffers() {
        // 1. bufferStore-only TypedBuffer UAV: needs descriptor materialization (typed_buffers=true)
        //    but does NOT read typed buffers (reads_typed_buffers=false).
        let mut store_only = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.bufferStore.f32", TY_FN_RES_VOID),
            ],
            &[69, 93, 216, 218],
            &[10 | 0x1000],
        );
        let z = store_only.c_i32(0);
        let tid = store_only.call("dx.op.threadId.i32", vec![store_only.c_i32(93), z]).unwrap();
        let h_raw = store_only
            .call("dx.op.createHandleFromHeap", vec![store_only.c_i32(218), tid, store_only.bool_false, store_only.bool_true])
            .unwrap();
        let h_uav = store_only
            .call("dx.op.annotateHandle", vec![store_only.c_i32(216), h_raw, store_only.c_props(10 | 0x1000)])
            .unwrap();
        let _ = store_only.call("dx.op.bufferStore.f32", vec![store_only.c_i32(69), h_uav, z]);
        let store_dxil = store_only.build();

        let store_info = analyze_dxil(&store_dxil, &[], true);
        assert!(store_info.typed_buffers, "bufferStore must keep typed_buffers=true for materialization");
        assert!(!store_info.reads_typed_buffers, "bufferStore-only must not set reads_typed_buffers");
        assert!(store_info.writes_textures, "TypedBuffer UAV store writes through a Metal texture view");
        assert!(store_info.unbounded_buffer_writes);
        assert!(
            store_info.unbounded_texture_writes,
            "TypedBuffer UAV is a Metal texture view: image samples need Texture L1 (SPECKLE)"
        );
        let store_binding = Binding::of(&host_cs(store_dxil));
        assert!(store_binding.typed_buffers);
        assert!(!store_binding.reads_typed_buffers);
        assert_eq!(
            store_binding.effective_unbounded_write_mask()
                & baremetal_backend::backend::HEAP_WRITE_TEXTURES,
            baremetal_backend::backend::HEAP_WRITE_TEXTURES,
            "TypedBuffer UAV write mask must include textures for hazard tracking"
        );

        // 2. Positive control: bufferLoad sets both typed_buffers and reads_typed_buffers.
        let mut load = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.bufferLoad.f32", TY_FN_RES_NONVOID),
            ],
            &[68, 93, 216, 218],
            &[10],
        );
        let z = load.c_i32(0);
        let tid = load.call("dx.op.threadId.i32", vec![load.c_i32(93), z]).unwrap();
        let h_raw = load
            .call("dx.op.createHandleFromHeap", vec![load.c_i32(218), tid, load.bool_false, load.bool_true])
            .unwrap();
        let h_srv = load
            .call("dx.op.annotateHandle", vec![load.c_i32(216), h_raw, load.c_props(10)])
            .unwrap();
        let _ = load.call("dx.op.bufferLoad.f32", vec![load.c_i32(68), h_srv, z]);
        let load_info = analyze_dxil(&load.build(), &[], true);
        assert!(load_info.typed_buffers);
        assert!(load_info.reads_typed_buffers);
        assert!(!load_info.writes_textures);
    }

    #[test]
    fn dxil_unknown_op_fails_closed_for_writes_textures_and_buffer_only() {
        // Positive control: texture SRV + rawBufferStore + atomicBinOp on raw buffer proves
        // writes_textures == false (buffer-only writer that also samples a texture SRV).
        let mut raw_writer = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.textureLoad.f32", TY_FN_RES_NONVOID),
                ("dx.op.rawBufferStore.f32", TY_FN_RES_VOID),
                ("dx.op.atomicBinOp.i32", TY_FN_RES_NONVOID),
            ],
            &[66, 78, 93, 140, 216, 218],
            &[2, 11 | 0x1000],
        );
        let z = raw_writer.c_i32(0);
        let tid = raw_writer
            .call("dx.op.threadId.i32", vec![raw_writer.c_i32(93), z])
            .unwrap();
        let h_tex_raw = raw_writer
            .call(
                "dx.op.createHandleFromHeap",
                vec![raw_writer.c_i32(218), tid, raw_writer.bool_false, raw_writer.bool_true],
            )
            .unwrap();
        let h_tex = raw_writer
            .call(
                "dx.op.annotateHandle",
                vec![raw_writer.c_i32(216), h_tex_raw, raw_writer.c_props(2)],
            )
            .unwrap();
        let _ = raw_writer.call("dx.op.textureLoad.f32", vec![raw_writer.c_i32(66), h_tex, z]);
        let h_buf_raw = raw_writer
            .call(
                "dx.op.createHandleFromHeap",
                vec![raw_writer.c_i32(218), tid, raw_writer.bool_false, raw_writer.bool_true],
            )
            .unwrap();
        let h_buf = raw_writer
            .call(
                "dx.op.annotateHandle",
                vec![raw_writer.c_i32(216), h_buf_raw, raw_writer.c_props(11 | 0x1000)],
            )
            .unwrap();
        let _ = raw_writer.call("dx.op.rawBufferStore.f32", vec![raw_writer.c_i32(140), h_buf, z]);
        let _ = raw_writer.call("dx.op.atomicBinOp.i32", vec![raw_writer.c_i32(78), h_buf, z]);
        let raw_info = analyze_dxil(&raw_writer.build(), &[], true);
        assert!(!raw_info.writes_textures, "texture SRV + rawBufferStore/atomic must prove writes_textures=false");
        assert!(!raw_info.buffer_only, "texture SRV keeps buffer_only=false");

        // Negative control 1: unknown dx.op.* (e.g. writeSamplerFeedback) MUST fail closed!
        let mut unk_op = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.writeSamplerFeedback", TY_FN_RES_VOID),
            ],
            &[93, 174, 216, 218],
            &[11 | 0x1000],
        );
        let z = unk_op.c_i32(0);
        let tid = unk_op.call("dx.op.threadId.i32", vec![unk_op.c_i32(93), z]).unwrap();
        let h_raw = unk_op
            .call(
                "dx.op.createHandleFromHeap",
                vec![unk_op.c_i32(218), tid, unk_op.bool_false, unk_op.bool_true],
            )
            .unwrap();
        let h_buf = unk_op
            .call(
                "dx.op.annotateHandle",
                vec![unk_op.c_i32(216), h_raw, unk_op.c_props(11 | 0x1000)],
            )
            .unwrap();
        let _ = unk_op.call("dx.op.writeSamplerFeedback", vec![unk_op.c_i32(174), h_buf, z]);
        let unk_info = analyze_dxil(&unk_op.build(), &[], true);
        assert!(unk_info.writes_textures, "unknown dx.op.* must fail closed to writes_textures=true");
        assert!(!unk_info.buffer_only, "unknown dx.op.* must fail closed to buffer_only=false");

        // Negative control 2: atomicBinOp on texture UAV MUST set writes_textures=true.
        let mut tex_atomic = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.atomicBinOp.i32", TY_FN_RES_NONVOID),
            ],
            &[78, 93, 216, 218],
            &[2 | 0x1000],
        );
        let z = tex_atomic.c_i32(0);
        let tid = tex_atomic
            .call("dx.op.threadId.i32", vec![tex_atomic.c_i32(93), z])
            .unwrap();
        let h_raw = tex_atomic
            .call(
                "dx.op.createHandleFromHeap",
                vec![tex_atomic.c_i32(218), tid, tex_atomic.bool_false, tex_atomic.bool_true],
            )
            .unwrap();
        let h_tex = tex_atomic
            .call(
                "dx.op.annotateHandle",
                vec![tex_atomic.c_i32(216), h_raw, tex_atomic.c_props(2 | 0x1000)],
            )
            .unwrap();
        let _ = tex_atomic.call("dx.op.atomicBinOp.i32", vec![tex_atomic.c_i32(78), h_tex, z]);
        let tex_atomic_info = analyze_dxil(&tex_atomic.build(), &[], true);
        assert!(tex_atomic_info.writes_textures, "atomic on texture UAV must set writes_textures=true");
    }

    #[test]
    fn dxil_rtas_kind_16_keeps_buffer_only() {
        let mut m = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.rawBufferStore.f32", TY_FN_RES_VOID),
            ],
            &[93, 140, 216, 218],
            &[16, 11 | 0x1000],
        );
        let z = m.c_i32(0);
        let tid = m.call("dx.op.threadId.i32", vec![m.c_i32(93), z]).unwrap();
        let h_rtas_raw = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), tid, m.bool_false, m.bool_true])
            .unwrap();
        let _h_rtas = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h_rtas_raw, m.c_props(16)]).unwrap();
        let h_out_raw = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), z, m.bool_false, m.bool_false])
            .unwrap();
        let h_out = m
            .call("dx.op.annotateHandle", vec![m.c_i32(216), h_out_raw, m.c_props(11 | 0x1000)])
            .unwrap();
        let _ = m.call("dx.op.rawBufferStore.f32", vec![m.c_i32(140), h_out, z]);
        let dxil = m.build();

        let info = analyze_dxil(&dxil, &[], true);
        assert!(info.buffer_only, "RTAccelerationStructure (kind 16) must keep buffer_only=true");
        assert!(!info.writes_textures);
        assert!(!info.heap_access.unbounded_textures);
        assert!(info.heap_access.unbounded_buffers);
        assert!(!info.unbounded_texture_writes);
        assert!(!info.unbounded_buffer_writes);

        let binding = Binding::of(&host_cs(dxil));
        assert!(binding.buffer_only);
        assert!(!binding.writes_textures);
        assert!(!binding.effective_unbounded_textures());
        assert!(binding.effective_unbounded_buffers());
    }

    #[test]
    fn dxil_post_shift_add_sound_or_and_root_constant_resolve_bounded() {
        use baremetal_shader::RootType;
        use baremetal_shader::emit::{USER_DATA_SPACE, UserData};

        let user_data = vec![
            UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 1, slot: 2, root: RootType::Constants, dword: 3 },
        ];
        let mut m = MiniDxil::new_with_binds(
            &[
                ("dx.op.createHandleFromBinding", TY_FN_CREATE_BIND),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.cbufferLoadLegacy.i32", TY_FN_RES_NONVOID),
                ("dx.op.rawBufferStore.f32", TY_FN_RES_VOID),
            ],
            &[3, 5, 16, 32, 59, 64, 140, 216, 217, 218],
            &[11, 11 | 0x1000, 13],
            &[(0, USER_DATA_SPACE, 2)],
        );
        let z = m.c_i32(0);
        let cbv_raw = m
            .call(
                "dx.op.createHandleFromBinding",
                vec![m.c_i32(217), m.c_bind((0, USER_DATA_SPACE, 2)), z, m.bool_false],
            )
            .unwrap();
        let cbv = m
            .call("dx.op.annotateHandle", vec![m.c_i32(216), cbv_raw, m.c_props(13)])
            .unwrap();
        let row = m.call("dx.op.cbufferLoadLegacy.i32", vec![m.c_i32(59), cbv, z]).unwrap();
        let tbl_base = m.extract(row, 0);
        let rc = m.extract(row, 1);

        // (a) Add(LShr(Add(Table, 32), 5), 3) -> Table { slot: 0, offset: 4, writes: false }
        let tbl_p32 = m.bin(0, tbl_base, m.c_i32(32));
        let tbl_idx = m.bin(8, tbl_p32, m.c_i32(5));
        let post_add = m.bin(0, tbl_idx, m.c_i32(3));
        let h0 = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), post_add, m.bool_false, m.bool_false])
            .unwrap();
        let _ = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h0, m.c_props(11)]);

        // (b) LShr(Or(Add(Table, 32), 16), 5) -> Table { slot: 0, offset: 1, writes: false }
        let bytes_or = m.bin(11, tbl_p32, m.c_i32(16));
        let idx_bytes_or = m.bin(8, bytes_or, m.c_i32(5));
        let h1 = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), idx_bytes_or, m.bool_false, m.bool_false])
            .unwrap();
        let _ = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h1, m.c_props(11)]);

        // (c) Or(post_add, 1) -> BOTH Table(0, 4) and Table(0, 5)
        let idx_or = m.bin(11, post_add, m.c_i32(1));
        let h2 = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), idx_or, m.bool_false, m.bool_false])
            .unwrap();
        let _ = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h2, m.c_props(11)]);

        // (d) Direct RootConstant
        let h3 = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), rc, m.bool_false, m.bool_false])
            .unwrap();
        let _ = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h3, m.c_props(11)]);

        // (e) Add(RootConstant, 3)
        let rc_add = m.bin(0, rc, m.c_i32(3));
        let h4 = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), rc_add, m.bool_false, m.bool_false])
            .unwrap();
        let _ = m.call("dx.op.annotateHandle", vec![m.c_i32(216), h4, m.c_props(11)]);

        // (f) LShr(Add(RootConstant, 64), 5) with rawBufferStore -> byte_shift: true, writes: true
        let rc_bytes = m.bin(0, rc, m.c_i32(64));
        let rc_shifted = m.bin(8, rc_bytes, m.c_i32(5));
        let h5_raw = m
            .call("dx.op.createHandleFromHeap", vec![m.c_i32(218), rc_shifted, m.bool_false, m.bool_false])
            .unwrap();
        let h5 = m
            .call("dx.op.annotateHandle", vec![m.c_i32(216), h5_raw, m.c_props(11 | 0x1000)])
            .unwrap();
        let _ = m.call("dx.op.rawBufferStore.f32", vec![m.c_i32(140), h5, z]);

        let dxil = m.build();
        let info = analyze_dxil(&dxil, &user_data, true);
        assert!(!info.heap_access.unbounded, "all 6 patterns must resolve statically bounded");
        assert!(!info.heap_access.unbounded_writes);
        assert_eq!(
            info.heap_access.bounded,
            vec![
                StageHeapElem::Table { slot: 0, offset: 1, writes: false },
                StageHeapElem::Table { slot: 0, offset: 4, writes: false },
                StageHeapElem::Table { slot: 0, offset: 5, writes: false },
                StageHeapElem::RootConstant { slot: 2, dword: 3, byte_shift: false, offset: 0, writes: false },
                StageHeapElem::RootConstant { slot: 2, dword: 3, byte_shift: false, offset: 3, writes: false },
                StageHeapElem::RootConstant { slot: 2, dword: 3, byte_shift: true, offset: 64, writes: true },
            ]
        );

        let mut hs = host_cs(dxil);
        hs.user_data = user_data.clone();
        let binding = Binding::of(&hs);
        assert!(!binding.heap_access.unbounded);
        assert!(!binding.effective_unbounded_buffers());
        assert!(!binding.effective_unbounded_textures());

        // Negative control 1: non-power-of-two Or(LShr(Table, 5), 3) must remain unbounded.
        let mut bad_or = MiniDxil::new_with_binds(
            &[
                ("dx.op.createHandleFromBinding", TY_FN_CREATE_BIND),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.cbufferLoadLegacy.i32", TY_FN_RES_NONVOID),
            ],
            &[3, 5, 59, 216, 217, 218],
            &[11, 13],
            &[(0, USER_DATA_SPACE, 2)],
        );
        let z = bad_or.c_i32(0);
        let cbv_raw = bad_or
            .call(
                "dx.op.createHandleFromBinding",
                vec![bad_or.c_i32(217), bad_or.c_bind((0, USER_DATA_SPACE, 2)), z, bad_or.bool_false],
            )
            .unwrap();
        let cbv = bad_or
            .call("dx.op.annotateHandle", vec![bad_or.c_i32(216), cbv_raw, bad_or.c_props(13)])
            .unwrap();
        let row = bad_or.call("dx.op.cbufferLoadLegacy.i32", vec![bad_or.c_i32(59), cbv, z]).unwrap();
        let tbl_base = bad_or.extract(row, 0);
        let tbl_idx = bad_or.bin(8, tbl_base, bad_or.c_i32(5));
        let bad_idx = bad_or.bin(11, tbl_idx, bad_or.c_i32(3));
        let h_bad = bad_or
            .call("dx.op.createHandleFromHeap", vec![bad_or.c_i32(218), bad_idx, bad_or.bool_false, bad_or.bool_false])
            .unwrap();
        let _ = bad_or.call("dx.op.annotateHandle", vec![bad_or.c_i32(216), h_bad, bad_or.c_props(11)]);
        let bad_info = analyze_dxil(&bad_or.build(), &user_data, true);
        assert!(bad_info.heap_access.unbounded && bad_info.heap_access.unbounded_buffers);

        // Positive control for Fix 3: bounded TypedBuffer (kind 10) + dynamic RawBuffer (kind 11)
        // keeps `typed_buffers = true` and `effective_unbounded_buffers() = true` while keeping
        // `effective_unbounded_typed_buffers() = false`.
        let mut mixed = MiniDxil::new(
            &[
                ("dx.op.threadId.i32", TY_FN_TID),
                ("dx.op.createHandleFromHeap", TY_FN_CREATE_HEAP),
                ("dx.op.annotateHandle", TY_FN_ANNOTATE),
                ("dx.op.bufferLoad.f32", TY_FN_RES_NONVOID),
            ],
            &[68, 93, 216, 218],
            &[10, 11],
        );
        let z = mixed.c_i32(0);
        let tid = mixed.call("dx.op.threadId.i32", vec![mixed.c_i32(93), z]).unwrap();
        let h_typed_raw = mixed
            .call("dx.op.createHandleFromHeap", vec![mixed.c_i32(218), z, mixed.bool_false, mixed.bool_false])
            .unwrap();
        let h_typed = mixed
            .call("dx.op.annotateHandle", vec![mixed.c_i32(216), h_typed_raw, mixed.c_props(10)])
            .unwrap();
        let _ = mixed.call("dx.op.bufferLoad.f32", vec![mixed.c_i32(68), h_typed, z]);
        let h_raw = mixed
            .call("dx.op.createHandleFromHeap", vec![mixed.c_i32(218), tid, mixed.bool_false, mixed.bool_true])
            .unwrap();
        let _ = mixed.call("dx.op.annotateHandle", vec![mixed.c_i32(216), h_raw, mixed.c_props(11)]);
        let mixed_binding = Binding::of(&host_cs(mixed.build()));
        assert!(mixed_binding.typed_buffers);
        assert!(mixed_binding.effective_unbounded_buffers());
        assert!(
            !mixed_binding.effective_unbounded_typed_buffers(),
            "dynamic RawBuffer must not poison unbounded_typed_buffers when all TypedBuffers are bounded"
        );
    }
}

#[cfg(test)]
mod title_view_tests {
    use super::TitleViews;

    /// The address index follows inserts, removes and moves: a range query finds the live views
    /// near it and every large one, never an entry removed or moved away.
    #[test]
    fn the_address_index_finds_only_live_views_near_a_change() {
        for dense in [true, false] {
            let mut v = TitleViews::new(16, dense);
            v.insert(0, (0x10_0000, 256, None));
            v.insert(1, (0x40_0000, 256, Some(1)));
            v.insert(2, (0x80_0000, 64 << 20, Some(2)));
            v.insert(3, (0, 0, None));
            assert_eq!(v.near(&[(0x10_0000, 0x10_4000)]), [0, 2, 3]);
            // A new signature over the same range, then a move far away.
            v.insert(1, (0x40_0000, 256, Some(9)));
            assert_eq!(v.near(&[(0x40_0000, 0x40_4000)]), [1, 2, 3]);
            v.insert(1, (0x900_0000, 256, Some(1)));
            assert_eq!(v.near(&[(0x40_0000, 0x40_4000)]), [2, 3], "dense {dense}: the old address stayed indexed");
            assert_eq!(v.near(&[(0x900_0000, 0x900_4000)]), [1, 2, 3]);
            v.remove(&0);
            v.remove(&2);
            v.remove(&2);
            assert_eq!(v.near(&[(0x10_0000, 0x10_4000)]), [3], "dense {dense}: a removed view stayed indexed");
            // A view starting in the page a change ends in, or ending just past its start.
            v.insert(4, (0x20_3f00, 0x200, None));
            v.insert(5, (0x1f_0000, 0x1_0001, None));
            assert_eq!(v.near(&[(0x20_0000, 0x20_0100)]), [3, 4, 5]);
            assert_eq!((v.len(), v.get(&1).copied()), (4, Some((0x900_0000, 256, Some(1)))));
        }
    }

    /// Writes between looks reach the index at the next look, also when there were too many to
    /// note one by one (the index is rebuilt), and stale indices do not pile up: a removed entry
    /// written again over the same range is found, and the index holds a bounded count.
    #[test]
    fn writes_between_looks_are_indexed_by_the_next_look() {
        let page = |a: usize| [(a, a + 0x4000)];
        for dense in [true, false] {
            let mut v = TitleViews::new(64, dense);
            v.insert(0, (0x10_0000, 256, None));
            v.insert(1, (0x40_0000, 256, None));
            assert_eq!(v.near(&page(0x10_0000)), [0]);
            // Removed, then written again over the same range before the next look.
            v.remove(&0);
            v.insert(0, (0x10_0000, 256, Some(3)));
            assert_eq!(v.near(&page(0x10_0000)), [0], "dense {dense}: a view written again was lost");
            // More moves than `moved` keeps, between two looks.
            for k in 0..2 * TitleViews::SLACK as u64 {
                v.insert(1, (0x100_0000 + (k << 20), 256, None));
            }
            assert!(v.rebuild && v.moved.is_empty());
            let last = 0x100_0000 + ((2 * TitleViews::SLACK as u64 - 1) << 20);
            assert_eq!(v.near(&page(last as usize)), [1], "dense {dense}: the rebuilt index lost a move");
            assert_eq!(v.near(&page(0x40_0000)), [] as [usize; 0]);
            // Moves with a look between each: the stale indices are dropped or rebuilt away.
            for k in 0..4 * TitleViews::SLACK as u64 {
                v.insert(1, (0x100_0000 + ((k % 64) << 20), 256, None));
                v.near(&page(0x100_0000 + (((k as usize + 7) % 64) << 20)));
            }
            assert!(v.held <= 2 * v.len() + TitleViews::SLACK, "dense {dense}: {} indices held", v.held);
            assert_eq!(v.near(&page(0x100_0000 + (63 << 20))), [1]);
        }
    }
}

#[cfg(test)]
mod title_view_cost {
    use super::{Entries, TitleView, TitleViews};
    use std::time::Instant;

    /// What the mirror path pays per `title_views` write (`TitleViews::insert` and `remove`)
    /// against a bare `Entries` (`title_views` before the address index), on a heap of 1 Mi
    /// entries holding ~800,000 followed views, where most writes move a view to another address
    /// (the worst case: a new signature over the same range costs nothing more). Also the same
    /// writes with a look (`near`, a few changed pages) every 1,000 writes. Timing only:
    /// `cargo test --release -p baremetal-gpu title_view_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing, run by hand"]
    fn title_view_writes_cost_about_what_entries_writes_do() {
        const COUNT: usize = 1 << 20;
        const OPS: usize = 4_000_000;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut write = || {
            let r = next();
            let addr = 0x7_0000_0000 + (((r >> 24) % (16 << 30)) & !255);
            let len = if r % 20_000 == 0 { 32 << 20 } else { 256 + (r >> 8) % (64 << 10) };
            // One write in eight is a remove (the entry became a texture, or not followed).
            ((r % COUNT as u64) as usize, (r >> 3) % 8 != 0, (addr, len & !3, Some(r)))
        };
        let fill: Vec<_> = (0..COUNT).map(|i| (i, true, write().2)).filter(|&(i, ..)| i % 5 != 0).collect();
        let ops: Vec<(usize, bool, TitleView)> = (0..OPS).map(|_| write()).collect();
        let changes: Vec<Vec<(usize, usize)>> = (0..OPS / 1000)
            .map(|_| {
                let a = (0x7_0000_0000 + ((next() % (16 << 30)) & !0xffff)) as usize;
                vec![(a, a + 0x1_0000)]
            })
            .collect();
        let mut entries = Entries::new(COUNT, true);
        let mut views = TitleViews::new(COUNT, true);
        for &(i, _, v) in &fill {
            entries.insert(i, v);
            views.insert(i, v);
        }
        let ns = |t: Instant| t.elapsed().as_nanos() as f64 / OPS as f64;
        let t = Instant::now();
        for &(i, add, v) in &ops {
            if add { entries.insert(i, v); } else { entries.remove(&i); }
        }
        let bare = ns(t);
        let t = Instant::now();
        for &(i, add, v) in &ops {
            if add { views.insert(i, v); } else { views.remove(&i); }
        }
        let indexed = ns(t);
        let (mut found, t) = (0, Instant::now());
        for (k, &(i, add, v)) in ops.iter().enumerate() {
            if add { views.insert(i, v); } else { views.remove(&i); }
            if k % 1000 == 999 { found += views.near(&changes[k / 1000]).len(); }
        }
        let looked = ns(t);
        println!(
            "per write: Entries {bare:.1} ns, TitleViews {indexed:.1} ns, TitleViews with a look every 1,000 writes {looked:.1} ns ({} views held, {found} found)",
            views.len()
        );
        assert_eq!(entries.len(), views.len());
    }

    #[test]
    fn title_views_near_overlapping_skips_unrelated_grouped_large_buckets() {
        let mut views = TitleViews::new(1024, false);
        let arena_a = 0x10_0000_0000u64;
        let arena_b = 0x20_0000_0000u64;
        for i in 0..256 {
            views.insert(i, (arena_a, 16 << 20, Some(1)));
        }
        views.insert(300, (arena_b, 8 << 20, Some(2)));
        views.insert(301, (0, 0, None));

        // Unrelated remap hits neither arena.
        assert!(views.near_overlapping(&[(0x30_0000_0000, 0x30_0001_0000)]).is_empty());
        // Remap inside arena B returns only slot 300.
        assert_eq!(
            views.near_overlapping(&[(arena_b as usize + 0x10_0000, arena_b as usize + 0x11_0000)]),
            vec![300]
        );
        // Move slot 0 out of arena A and remove slot 1; remap in arena A returns 2..256.
        views.insert(0, (arena_b, 8 << 20, Some(3)));
        views.remove(&1);
        let got = views.near_overlapping(&[(arena_a as usize, arena_a as usize + 0x1_0000)]);
        assert_eq!(got, (2..256).collect::<Vec<_>>());
    }

    #[test]
    fn spanned_entries_tracks_live_keys_and_collects_only_stale_buckets() {
        let mut s = super::SpannedEntries::new(64, false);
        let k1 = (0x1000, 0x2000);
        let k2 = (0x4000, 0x8000);
        s.insert(0, (k1, 1));
        s.insert(1, (k1, 1));
        s.insert(2, (k2, 7));

        let mut live: Vec<_> = s.live_span_keys().collect();
        live.sort_unstable();
        assert_eq!(live, vec![k1, k2]);

        // Overwrite slot 1 with k2 and remove slot 0 -> k1 has zero live entries.
        s.insert(1, (k2, 7));
        s.remove(&0);
        let live: Vec<_> = s.live_span_keys().collect();
        assert_eq!(live, vec![k2]);

        let mut versions = baremetal_core::fast_hash::HashMap::default();
        versions.insert(k2, 7);
        let mut stale = Vec::new();
        s.collect_stale(&versions, &mut stale);
        assert!(stale.is_empty());

        versions.insert(k2, 8);
        s.collect_stale(&versions, &mut stale);
        stale.sort_unstable();
        assert_eq!(stale, vec![1, 2]);
    }

    #[test]
    fn selective_bounds_check_keeps_memory_buffer_uav_and_irradiance_cache_shaders() {
        use super::Binding;

        let plain = Binding { dwords: 8, view_addresses: true, name: "compute 0123456789abcdef".into(), ..Binding::default() };
        assert!(!plain.layout().unwrap().bounds_checked, "view_addresses alone does not need BOUNDS_CHECK");

        let with_memory = Binding { dwords: 8, memory: true, ..Binding::default() };
        assert!(with_memory.layout().unwrap().bounds_checked);

        let with_buf_uav = Binding { dwords: 8, has_buffer_uav: true, ..Binding::default() };
        assert!(with_buf_uav.layout().unwrap().bounds_checked);

        let with_locks = Binding { dwords: 8, atomic_locks: true, ..Binding::default() };
        assert!(with_locks.layout().unwrap().bounds_checked);

        for name in [
            "compute 24da8a76ee9d2bda",
            "compute 655606bde02cfb00",
            "compute 24da8a76ee9d2bda by thread counts",
        ] {
            let ic = Binding { dwords: 8, name: name.into(), ..Binding::default() };
            assert!(ic.layout().unwrap().bounds_checked, "{name} must stay bounds-checked");
        }
    }

    #[test]
    fn unbounded_texture_only_does_not_set_unbounded_buffers() {
        use super::{Binding, StageHeapAccess};
        use baremetal_shader::emit::HostShader;

        let tex_only = Binding {
            heap_access: StageHeapAccess {
                unbounded: true,
                unbounded_writes: false,
                unbounded_textures: true,
                unbounded_buffers: false,
                bounded: Vec::new(),
            },
            unbounded_textures: true,
            unbounded_buffers: false,
            ..Binding::default()
        };
        assert!(tex_only.effective_unbounded_textures());
        assert!(!tex_only.effective_unbounded_buffers());
        assert!(!tex_only.heap_access.effective_unbounded_buffers());

        let buf_only = Binding {
            heap_access: StageHeapAccess {
                unbounded: true,
                unbounded_writes: false,
                unbounded_textures: false,
                unbounded_buffers: true,
                bounded: Vec::new(),
            },
            unbounded_textures: false,
            unbounded_buffers: true,
            ..Binding::default()
        };
        assert!(!buf_only.effective_unbounded_textures());
        assert!(buf_only.effective_unbounded_buffers());

        let empty = HostShader {
            stage: baremetal_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![],
            samplers: vec![],
            static_samplers: vec![],
            root_cbvs: vec![],
            root_srvs: vec![],
            root_uavs: vec![],
            memory: false,
            memory_writes: false,
            view_addresses: false,
            sampler_words: false,
            heap: true,
            heap_writes: false,
            view_marks: false,
            splits: vec![],
            table_entries: vec![],
            uses_hw_rt: false,
        };
        let fail_closed = Binding::of(&empty);
        assert!(fail_closed.heap_access.unbounded);
        assert!(fail_closed.unbounded_textures);
        assert!(fail_closed.unbounded_buffers);
        assert!(fail_closed.effective_unbounded_buffers());
        assert!(
            fail_closed.effective_unbounded_typed_buffers(),
            "incomplete/empty DXIL must fail closed on effective_unbounded_typed_buffers"
        );

        let raw_bindless_bounded_typed = Binding {
            typed_buffers: true,
            unbounded_typed_buffers: false,
            ..buf_only
        };
        assert!(raw_bindless_bounded_typed.effective_unbounded_buffers());
        assert!(!raw_bindless_bounded_typed.effective_unbounded_typed_buffers());

        // Non-buffer-bindless shader with unprovable typed-buffer handle must still fail closed.
        let unprovable_typed = Binding {
            typed_buffers: true,
            unbounded_buffers: false,
            unbounded_typed_buffers: true,
            ..Binding::default()
        };
        assert!(
            unprovable_typed.effective_unbounded_typed_buffers(),
            "unbounded_typed_buffers=true must not be masked off when unbounded_buffers=false"
        );
    }

    #[test]
    fn fresh_and_reset_list_default_blend_factor_to_ones() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::NativeList;
        let mut l = NativeList::<Recording>::default();
        assert_eq!(l.state.draw.blend_factor, [1.0; 4]);
        l.set_blend_factor([0.25, 0.5, 0.75, 1.0]);
        assert_eq!(l.state.draw.blend_factor, [0.25, 0.5, 0.75, 1.0]);
        let _cut = l.cut();
        assert_eq!(l.state.draw.blend_factor, [0.25, 0.5, 0.75, 1.0], "cut keeps live state");
        l.reset();
        assert_eq!(l.state.draw.blend_factor, [1.0; 4], "reset restores D3D12 default ones");
    }

    #[test]
    fn discard_notes_aliasing_and_unwritten_tile_coords_report_holes() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::NativeList;
        use std::rc::Rc;

        let mut l = NativeList::<Recording>::default();
        let tex = Rc::new(0usize);
        assert!(l.aliasing_barriers.is_empty());
        l.discard_resource(&tex);
        assert_eq!(l.discard_marks.len(), 1);
        assert_eq!(
            l.aliasing_barriers,
            vec![0],
            "discard must note aliasing so heap-placed tiles fail closed"
        );
        l.note_aliasing_barrier();
        assert_eq!(l.aliasing_barriers, vec![0], "same cmd index stays idempotent");

        let mut cover = vec![true; 16];
        cover[5] = false;
        cover[10] = false;
        assert_eq!(
            NativeList::<Recording>::unwritten_tile_coords(&cover, 4),
            vec![(1, 1), (2, 2)],
            "dkCut holes must report tile coordinates"
        );
        assert!(
            NativeList::<Recording>::unwritten_tile_coords(&[true; 4], 2).is_empty(),
            "fully written coverage must report no unwritten tiles"
        );
    }

    #[test]
    fn sample_entry_ready_reports_pending_mirror_as_alias() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::PoolTable;
        use crate::native::textures::SampleContentStage;
        use crate::native::title::Title;
        use baremetal_backend::resources::HeapKind;
        use std::sync::Arc;

        let t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        assert!(heap.sample_entry_ready(0, 1).is_ok());
        heap.pending_mirror
            .borrow_mut()
            .insert(0, ([0u8; 12], 3, 0));
        assert_eq!(heap.pending_mirror_pool_gen(0), Some(3));
        assert_eq!(
            heap.sample_entry_ready(0, 3),
            Err(SampleContentStage::Alias),
            "pending mirror at live gen must block sample"
        );
        assert_eq!(heap.sample_entry_ready(0, 4), Err(SampleContentStage::Alias));
        heap.pending_mirror.borrow_mut().remove(&0);
        assert!(heap.sample_entry_ready(0, 4).is_ok());
        let _ = slots;
    }

    #[test]
    fn sample_entry_ready_reports_shown_unmirrored_as_upload() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::PoolTable;
        use crate::native::textures::SampleContentStage;
        use crate::native::title::Title;
        use baremetal_backend::resources::HeapKind;
        use std::sync::Arc;

        let t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(42));
        assert_eq!(
            heap.sample_entry_ready(0, 1),
            Err(SampleContentStage::Upload),
            "shown without mirror stamp must block sample"
        );
        let _ = slots;
    }

    #[test]
    fn mip_lod_sample_entry_content_ready_checks_uploaded_mips() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::host::MirrorStamp;
        use crate::native::memory::PoolTable;
        use crate::native::textures::SampleContentStage;
        use crate::native::title::Title;
        use baremetal_backend::resources::HeapKind;
        use std::sync::Arc;

        let t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(7));
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], 1, 0, false, false, false, Some((7, 1))),
        );
        assert!(heap.sample_entry_ready(0, 1).is_ok());
        assert_eq!(
            heap.sample_entry_content_ready(0, 1, 0, 1, 0),
            Err(SampleContentStage::Upload),
            "clear uploaded_mips must fail closed even when heap-mirrored"
        );
        assert_eq!(
            heap.sample_entry_content_ready(0, 1, 1 << 2, 1, 2),
            Ok(()),
            "uploaded sampled mip must pass"
        );
        assert_eq!(
            heap.sample_entry_content_ready(0, 2, 1 << 2, 1, 2),
            Err(SampleContentStage::Alias),
            "content alias gen behind live must Alias"
        );
        let _ = slots;
    }

    /// present_1600: heap Ok while clear uploaded_mips is not — remirror must consult content.
    #[test]
    fn magenta_slab_heap_ready_still_reports_upload_when_mips_clear() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::host::MirrorStamp;
        use crate::native::memory::PoolTable;
        use crate::native::textures::SampleContentStage;
        use crate::native::title::Title;
        use baremetal_backend::resources::HeapKind;
        use std::sync::Arc;

        let t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let slots = [0u32; 8];
        let heap = t
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 1)
            .unwrap();
        heap.shows(0, Some(11));
        heap.mark_mirrored(
            0,
            MirrorStamp::new([0; 12], 5, 0, false, false, false, Some((11, 1))),
        );
        assert!(
            heap.sample_entry_ready(0, 5).is_ok(),
            "heap path alone would let the slab sample"
        );
        assert_eq!(
            heap.sample_entry_content_ready(0, 5, 0, 5, 0),
            Err(SampleContentStage::Upload),
            "content readiness must refuse the same bind"
        );
        let _ = slots;
    }

    #[test]
    fn mip_lod_apply_honest_sampler_min_lod_shifts_dword() {
        use crate::native::textures::trimmed_lod;
        trimmed_lod::reset_counts();
        let _on = trimmed_lod::force(true);
        let mut words = [0u32; 10];
        words[8] = 3.0f32.to_bits();
        super::NativeHeap::<crate::native::host::mirror_tests::Recording>::apply_honest_sampler_min_lod(
            &mut words, 2,
        );
        assert_eq!(f32::from_bits(words[8]), 1.0);
        let _off = trimmed_lod::force(false);
        words[8] = 3.0f32.to_bits();
        super::NativeHeap::<crate::native::host::mirror_tests::Recording>::apply_honest_sampler_min_lod(
            &mut words, 2,
        );
        assert_eq!(f32::from_bits(words[8]), 3.0, "kill switch keeps today's MinLOD");
    }
}
