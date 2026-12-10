//! A command list on the native host: the calls a title makes on its list (`SetPipelineState`,
//! `SetComputeRoot*`, `Dispatch`, `CopyBufferRegion`, `ClearRenderTargetView`, `DrawInstanced`, ...)
//! recorded as they arrive and turned into backend passes at submission ([`super::host::NativeHost::execute`]).
//!
//! Title addresses are kept as addresses: they resolve to GPU buffers when the list is submitted, by
//! which time the pool observer has told us about every mapping the title made.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use baremetal_backend::backend::{RootArgs, RootLayout, RootParam};
use baremetal_backend::resources::{
    ClearRect, DrawCall, DrawState, GraphicsBackend, HeapKind, Topology, Viewport,
};

/// `(record, pool_generation, resources_epoch)` of a heap entry whose mirror attempt has not completed yet.
type PendingMirror = ([u8; 12], u64, u64);

pub type MirrorStamps = super::entries::Entries<super::host::MirrorStamp>;
use super::entries::Entries;

/// 1-bit-per-slot: host entry known to hold cleared null (`clear_entry`). Starts all-0.
pub struct NullSlots {
    bits: Vec<u64>,
}

impl NullSlots {
    pub fn new(count: usize) -> Self {
        Self {
            bits: vec![0; count.div_ceil(64)],
        }
    }

    #[inline]
    pub fn is_set(&self, index: usize) -> bool {
        self.bits
            .get(index >> 6)
            .is_some_and(|w| (w >> (index & 63)) & 1 != 0)
    }

    #[inline]
    pub fn set(&mut self, index: usize) {
        let word = index >> 6;
        if let Some(w) = self.bits.get_mut(word) {
            *w |= 1u64 << (index & 63);
        }
    }

    #[inline]
    pub fn clear(&mut self, index: usize) {
        let word = index >> 6;
        if let Some(w) = self.bits.get_mut(word) {
            *w &= !(1u64 << (index & 63));
        }
    }

    #[cfg(test)]
    pub fn clear_all(&mut self) {
        self.bits.fill(0);
    }
}

/// Per-entry bitsets of buffer views written by `NativeHost::mirror` that have not yet materialized
/// a backend `texture_buffer` view (`typed`: all typed and 4-, 8-, or 16-byte structured views;
/// `explicit`: `stride == 0` typed views). Two bits per entry (~10 KiB for a 40,000-entry heap).
#[derive(Default)]
pub struct PendingTyped {
    typed: Vec<u64>,
    explicit: Vec<u64>,
    explicit_count: usize,
    /// The batch leaves typed candidates ordered even after their pending bits are drained.
    batch_ordered: Option<BTreeSet<usize>>,
}

impl PendingTyped {
    pub(super) fn new(track_batch: bool) -> Self {
        Self { batch_ordered: track_batch.then(BTreeSet::new), ..Self::default() }
    }

    pub(super) fn batch_ordered(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        self.batch_ordered.iter().flat_map(move |slots| slots.range(range.clone()).copied())
    }

    pub fn set(&mut self, index: usize, is_typed: bool, is_explicit: bool) {
        if let Some(slots) = &mut self.batch_ordered {
            if is_typed {
                slots.insert(index);
            } else {
                slots.remove(&index);
            }
        }
        let word = index >> 6;
        if !is_typed && word >= self.typed.len() {
            return;
        }
        if word >= self.typed.len() {
            self.typed.resize(word + 1, 0);
            self.explicit.resize(word + 1, 0);
        }
        let bit = 1u64 << (index & 63);
        if is_typed {
            self.typed[word] |= bit;
        } else {
            self.typed[word] &= !bit;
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

    pub fn contains(&self, index: usize) -> bool {
        self.typed
            .get(index >> 6)
            .is_some_and(|w| (w >> (index & 63)) & 1 != 0)
    }

    /// Word-level any-bit test over `range` (`typed` empty → false in O(1)).
    #[inline]
    pub fn has_any_in(&self, range: std::ops::Range<usize>) -> bool {
        let end = range.end.min(self.typed.len().saturating_mul(64));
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

    pub fn count(&self) -> usize {
        self.typed.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn is_explicit(&self, index: usize) -> bool {
        self.explicit.get(index >> 6).is_some_and(|w| (w >> (index & 63)) & 1 != 0)
    }

    pub fn has_explicit(&self) -> bool {
        self.explicit_count > 0
    }

    pub(super) fn has_slot_metadata(&self, index: usize) -> bool {
        self.contains(index)
            || self.is_explicit(index)
            || self.batch_ordered.as_ref().is_some_and(|slots| slots.contains(&index))
    }

    pub fn drain_range(&mut self, start: usize, end: usize, out: &mut Vec<usize>) {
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
            let mut bits = self.typed[w] & mask;
            if bits == 0 {
                continue;
            }
            self.typed[w] &= !mask;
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
            self.typed[w] &= !bits;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(w * 64 + b);
            }
        }
    }
}

#[cfg(test)]
mod pending_typed_tests {
    use super::PendingTyped;

    #[test]
    fn has_any_in_matches_per_index_contains() {
        let mut p = PendingTyped::new(false);
        assert!(!p.has_any_in(0..10_000));
        p.set(0, true, false);
        p.set(63, true, true);
        p.set(64, true, false);
        p.set(200, true, false);
        p.set(200, false, false);
        for (start, end) in [(0, 1), (0, 64), (63, 65), (64, 65), (65, 200), (200, 201), (0, 256)] {
            let slow = (start..end).any(|i| p.contains(i));
            assert_eq!(p.has_any_in(start..end), slow, "{start}..{end}");
        }
        assert!(!p.has_any_in(201..10_000));
        assert!(!p.has_any_in(0..0));
    }
}

/// A heap the title wrote views into: `start` is its descriptor memory (title addresses).
pub struct NativeHeap<B: GraphicsBackend> {
    pub heap: B::Heap,
    pub kind: HeapKind,
    pub start: u64,
    pub count: usize,
    /// The heap's entry in the write-announce table (`BAREMETAL_DESC_SITES`,
    /// #536): its instrumented store sites bump this range's chunk
    /// generations, and scans that prove a table clean take their snapshot of
    /// them. `None` while the switch is off or the table is full.
    pub writes: std::cell::Cell<Option<baremetal_core::desc_writes::Range>>,
    /// View pairs of the pool-offset contract ([`super::addr`]) written into the heap's reserved
    /// entries so far, and the pairs' epoch they were written in.
    pub pairs: std::cell::Cell<(u64, usize)>,
    pub(super) guest: std::cell::RefCell<super::host::GuestHeap>,
    /// The page table built for this heap (its view indices are the heap's own) and the pool-table
    /// generation it is current for.
    pub(super) table: std::cell::RefCell<Option<super::addr::CachedPageTable<B>>>,
    /// The view-stride table (the translator's root SRV `t255`: a dword an entry, see
    /// `NativeHost::view_strides`), made the first time a shader needs it and kept current by
    /// every mirrored write after that.
    pub strides: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// The view addresses (the translator's root SRV `t1` of the memory space: four dwords an
    /// entry, see `NativeHost::view_addresses`), made the first time a shader reads them and kept
    /// current by every mirrored write after that.
    pub addresses: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// Successful mirrors, including the mappings/resource identities they resolved against.
    pub mirrored: std::cell::RefCell<MirrorStamps>,
    /// Entries whose last mirror attempt could not complete yet, keyed by `(record, pool_gen, res_gen)`
    /// so unchanged entries are retried only once the pool table or registered resources change.
    pub pending_mirror: std::cell::RefCell<Entries<PendingMirror>>,
    pub null_slots: std::cell::RefCell<NullSlots>,
    pub images: std::cell::RefCell<Shown>,
    /// The entries that show a host-memory buffer (`NativeHost::own_buffer`), by buffer key.
    pub own_buffers: std::cell::RefCell<OwnShown>,
    /// The entries that show a buffer view through a span buffer (`NativeHost::span`): which
    /// span, and which of its buffers. Written again when the title maps the range differently.
    pub spanned: std::cell::RefCell<Entries<super::host::SpanRef>>,
    /// The entries given the null view because their buffer view's memory was not mapped, with
    /// the view's range: tried again when the pool table changes over that range
    /// (`NativeHost::refresh_spans`). Dense pages match the other per-slot maps (remirror hot path).
    pub unmapped: std::cell::RefCell<Entries<(u64, u64)>>,
    /// The entries that show a plane of a depth texture's writable twin (an unordered access
    /// view of the depth texture, `NativeHost::twin_plane`), with the depth texture's key.
    pub twin_uavs: std::cell::RefCell<Entries<usize>>,
    /// Colour reads that follow an existing twin, without marking it written.
    pub twin_srvs: std::cell::RefCell<Entries<usize>>,
    /// The entries that show a depth texture itself (a shader resource view), with its key:
    /// what a use reads once the texture has a twin.
    pub depth_srvs: std::cell::RefCell<Entries<usize>>,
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
    /// The other entries (a few dozen: the copies of the 174 MiB view, null addresses), visited
    /// at every look; stale or repeated ones as in `small`.
    large: Vec<usize>,
    /// The indices in `small` and `large`: past twice the entries, the next look rebuilds them.
    held: usize,
    /// `moved` outgrew the entries (writes without a look): the next look rebuilds the index.
    rebuild: bool,
}

impl TitleViews {
    const SMALL: u64 = 1 << 20;
    /// The host page a view's wrap is rounded out to (`NativeHost::alias_range`).
    const PAGE: u64 = 1 << 14;
    /// Slack over the entry count before `moved` or `held` count as too long.
    const SLACK: usize = 4096;

    pub fn new(count: usize, dense: bool) -> Self {
        Self {
            entries: Entries::new(count, dense),
            moved: Vec::new(),
            small: Default::default(),
            large: Vec::new(),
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

    /// Indexes `index` under its view's address (`small`) or with the long ones (`large`).
    fn place(&mut self, index: usize, (addr, len, _): TitleView) {
        match Self::is_small(addr, len) {
            true => self.small.entry(addr >> 20).or_default().push(index),
            false => self.large.push(index),
        }
        self.held += 1;
    }

    /// The entries, in index order and once each, whose view may touch one of `changes` (sorted
    /// title ranges `(start, end)`): every large one, and the small ones whose wrap range (rounded
    /// out to host pages) can reach a change. The caller tests each exactly.
    pub fn near(&mut self, changes: &[(usize, usize)]) -> Vec<usize> {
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
        if self.rebuild || self.held > 2 * self.entries.len() + Self::SLACK {
            self.small.clear();
            self.large.clear();
            (self.held, self.rebuild) = (0, false);
            let all: Vec<(usize, TitleView)> = self.entries.iter().map(|(i, &v)| (i, v)).collect();
            all.into_iter().for_each(|(i, v)| self.place(i, v));
        }
        let entries = &self.entries;
        let before = self.large.len();
        self.large.retain(|i| entries.get(i).is_some_and(|&(a, l, _)| !Self::is_small(a, l)));
        let mut found = self.large.clone();
        let mut dropped = before - self.large.len();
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
    entries: baremetal_core::fast_hash::HashMap<usize, Vec<usize>>,
    /// The entries cleared when a texture was released, by its object's address.
    gone: baremetal_core::fast_hash::HashMap<usize, Vec<usize>>,
}

impl Shown {
    pub fn new(count: usize, dense: bool) -> Self {
        Self { of: Entries::new(count, dense), entries: Default::default(), gone: Default::default() }
    }

    pub(super) fn set(&mut self, index: usize, resource: Option<usize>) {
        match resource {
            Some(r) => {
                if self.of.insert(index, r) != Some(r) {
                    self.entries.entry(r).or_default().push(index);
                }
            }
            None => {
                self.of.remove(&index);
            }
        }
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

impl<B: GraphicsBackend> NativeHeap<B> {
    #[inline]
    pub fn slot_is_null(&self, index: usize) -> bool {
        self.null_slots.borrow().is_set(index)
    }

    #[inline]
    pub fn note_null_written(&self, index: usize) {
        self.null_slots.borrow_mut().set(index);
    }

    /// Clears the null bit after any non-`clear_entry` descriptor write (incl. size-0 buffer views).
    #[inline]
    pub fn note_non_null_written(&self, index: usize) {
        self.null_slots.borrow_mut().clear(index);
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
#[derive(Clone, Debug, Default)]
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
    /// The shader's 64-bit image atomics take lock words (`emit`, "Atomic locks"): a zeroed
    /// buffer of `VIEW_WRITES_BYTES` (`u1` of the memory space) follows the view addresses.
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
    /// Whether the shader both uses `TypedBuffer` operations and indexes
    /// `ResourceDescriptorHeap` directly (`HostShader::heap`).
    pub heap_typed_buffers: bool,
    /// Whether the shader takes views from the resource heap at indices it computes
    /// (`HostShader::heap`): which ones, no table says (`bake.rs`).
    pub heap: bool,
    /// Resource-heap entries this stage may dereference when residency sets are off.
    pub heap_access: StageHeapAccess,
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
    /// A described pipeline's rectangle-list variant whose vertex shader fetches stage-in
    /// attributes (`state::rect_strip`): its draws are four-vertex strip instances, a rectangle
    /// each, as a guessed pipeline's rectangles are.
    pub rect_strip: bool,
    /// Hardware RayQuery path (`HostShader::uses_hw_rt` under `BAREMETAL_HW_RT=1`).
    pub uses_hw_rt: bool,
    /// Byte offset of [`baremetal_shader::emit::USER_HW_RT_TLAS`] in the root argument block.
    pub tlas_root_offset: Option<u32>,
    #[doc(hidden)]
    pub bake_meta_cache: BakeMetaCell,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BakeMeta {
    pub is_heap_draw: bool,
    pub has_tex_idx: bool,
    pub root_cbv_mask: u64,
    pub table_max_entries: [u16; 16],
    pub ps_sbuf_masks: [u64; 16],
}

#[doc(hidden)]
#[derive(Debug, Default)]
pub struct BakeMetaCell(std::cell::OnceCell<BakeMeta>);

impl Clone for BakeMetaCell {
    fn clone(&self) -> Self {
        Self(std::cell::OnceCell::new())
    }
}

impl Binding {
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
            BakeMeta {
                is_heap_draw,
                has_tex_idx,
                root_cbv_mask,
                table_max_entries,
                ps_sbuf_masks,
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
    /// Fixed constant heap index `index`.
    Fixed { index: u32, writes: bool },
}

/// Resource-heap access summary of a single shader stage (`Binding::of`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageHeapAccess {
    /// Whether this stage has any unbounded resource-heap read or write.
    pub unbounded: bool,
    /// Whether any unbounded resource-heap handle in this stage is an unordered-access view.
    pub unbounded_writes: bool,
    /// Deduplicated statically-bounded resource-heap accesses of this stage.
    pub bounded: Vec<StageHeapElem>,
}

impl Default for StageHeapAccess {
    fn default() -> Self {
        StageHeapAccess {
            unbounded: true,
            unbounded_writes: true,
            bounded: Vec::new(),
        }
    }
}

impl StageHeapAccess {
    pub(super) fn bound_root_pairs(&self, root: &RootArgs) -> Option<Vec<(usize, bool)>> {
        let mut views = Vec::new();
        for &elem in &self.bounded {
            match elem {
                StageHeapElem::RootPair { dword, writes } => {
                    let at = dword as usize * 4;
                    let index = u32::from_le_bytes(root.0.get(at..at + 4)?.try_into().ok()?);
                    views.push((index as usize, writes));
                }
                StageHeapElem::Pairs { .. } => return None,
                _ => {}
            }
        }
        Some(views)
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
    pub fn of(shader: &baremetal_shader::emit::HostShader) -> Binding {
        let info = analyze_dxil(&shader.dxil, &shader.user_data, shader.stage == baremetal_shader::HwStage::Cs);
        let typed_buffers = info.typed_buffers;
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
            heap_typed_buffers: typed_buffers && shader.heap,
            heap: shader.heap,
            heap_access: info.heap_access,
            buffer_only: info.buffer_only,
            writes_textures: info.writes_textures,
            texture_indices: info.texture_indices,
            ps_heap_access: None,
            split_mesh: false,
            name: "".into(),
            rect_strip: false,
            uses_hw_rt: shader.uses_hw_rt,
            tlas_root_offset: shader.uses_hw_rt.then_some(
                baremetal_shader::emit::USER_HW_RT_TLAS.saturating_mul(4),
            ),
            bake_meta_cache: BakeMetaCell::default(),
        }
    }

    /// The root signature the converter lays the argument buffer out by, in the order
    /// `NativeHost::translated_args` fills it: the user-data block, the views, the page table, the
    /// view addresses.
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
        if self.atomic_locks {
            params.push(RootParam::Uav {
                register: baremetal_shader::emit::VIEW_WRITES,
                space: MEMORY_SPACE,
            });
        }
        (!params.is_empty() || !self.static_samplers.is_empty() || self.uses_hw_rt).then(|| RootLayout {
            params,
            // Memory no mapped pool holds is read through a view of size 0.
            bounds_checked: true,
            static_samplers: self.static_samplers.clone(),
            uses_hw_rt: self.uses_hw_rt,
            tlas_root_offset: self.tlas_root_offset,
        })
    }
}

struct DxilInfo {
    typed_buffers: bool,
    buffer_only: bool,
    writes_textures: bool,
    heap_access: StageHeapAccess,
    texture_indices: Vec<StageTextureIndex>,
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
            buffer_only: false,
            writes_textures: true,
            heap_access: StageHeapAccess::default(),
            texture_indices: Vec::new(),
        })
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
        StageHeapElem::Table { slot, offset, writes } => (0u8, slot, offset, !writes),
        StageHeapElem::Pairs { writes } => (1, 0, 0, !writes),
        StageHeapElem::RootPair { dword, writes } => (1, 1, dword, !writes),
        StageHeapElem::Fixed { index, writes } => (2, 0, index, !writes),
    };
    elems.sort_unstable_by_key(key);
    elems.dedup_by(|b, a| {
        let ka = key(a);
        let kb = key(b);
        (ka.0, ka.1, ka.2) == (kb.0, kb.1, kb.2)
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
        UserRow(u32),
        UserDword(u32),
        MemLoadVec,
        RawHandle(u32),
        TextureHandle(u32),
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

    struct HeapHandle {
        id: u32,
        index: u32,
        annotated: bool,
        writes: bool,
        sampled: bool,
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
    let mut has_buf_load_store = false;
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
    let mut stage_unbounded = false;
    let mut stage_unbounded_writes = false;
    let mut stage_bounded: Vec<StageHeapElem> = Vec::new();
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
                                        if scratch.starts_with(b"dx.op.bufferLoad.")
                                            || scratch.starts_with(b"dx.op.bufferStore.")
                                        {
                                            has_buf_load_store = true;
                                        } else if scratch == b"dx.op.getDimensions" {
                                            has_get_dims = true;
                                        } else if scratch == b"dx.op.createHandleFromBinding" {
                                            fn_create_from_binding = Some(val_id);
                                        } else if scratch == b"dx.op.createHandleFromHeap" {
                                            fn_create_from_heap = Some(val_id);
                                        } else if scratch.starts_with(b"dx.op.createHandle") {
                                            buffer_only = false;
                                            no_texture_writes = false;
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
                        if fn_create_from_heap.is_none() && !buffer_only && !no_texture_writes {
                            r.bit = sub_end;
                            continue;
                        }
                        let (_, n_params) = (*func_types.get(fty as usize)?)?;
                        let inst_base = value_base
                            .checked_add(const_int.len() as u64)?
                            .checked_add(u64::from(n_params))?;
                        let mut inst_id = inst_base;
                        let mut nodes: Vec<Node> = Vec::new();
                        let mut phi_args: Vec<u32> = Vec::new();
                        let mut heap_handles: Vec<HeapHandle> = Vec::new();
                        let mut unannotated = Vec::new();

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
                                        20 | 28 | 38 | 43 | 46 => {
                                            nodes.push(Node::Other);
                                            inst_id += 1;
                                        }
                                        34 => {
                                            if ops.len() < 4 || ops[1] & (1 << 15) == 0 {
                                                return None;
                                            }
                                            let (is_void, _) = (*func_types.get(ops[2] as usize)?)?;
                                            let callee = inst_id.checked_sub(ops[3])?;
                                            if is_void {
                                                continue;
                                            }
                                            let arg = |k: usize| -> Option<u64> {
                                                inst_id.checked_sub(*ops.get(4 + k)?)
                                            };
                                            // The emitter creates every resource handle through
                                            // these two ops and annotates it in the same function.
                                            // Kind 10 (typed buffers) can use a Metal texture view.
                                            if buffer_only || no_texture_writes {
                                                if Some(callee) == fn_create_from_binding || Some(callee) == fn_create_from_heap {
                                                    unannotated.push(inst_id);
                                                } else if Some(callee) == fn_annotate {
                                                    let props = arg(2).and_then(props_raw);
                                                    let is_buf_or_sampler = ops.len() == 7 && matches!(props.map(|p| p & 0xff), Some(11..=14));
                                                    let is_uav = props.is_none_or(|p| p & 0x1000 != 0);
                                                    buffer_only &= is_buf_or_sampler;
                                                    no_texture_writes &= !is_uav || is_buf_or_sampler;
                                                    let handle = arg(1)?;
                                                    if let Some(i) = unannotated.iter().position(|&id| id == handle) {
                                                        unannotated.swap_remove(i);
                                                    } else {
                                                        buffer_only = false;
                                                        no_texture_writes = false;
                                                    }
                                                }
                                            }
                                            let node = if Some(callee) == fn_create_from_binding && ops.len() == 8 {
                                                match bind_raw(arg(1)?) {
                                                    Some((0, USER_DATA_SPACE, 2)) => Node::UserCbv,
                                                    Some((0, MEMORY_SPACE, 0)) => Node::MemoryTable,
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_annotate && ops.len() == 7 {
                                                let h_val = u32::try_from(arg(1)?).ok()?;
                                                let p_val = arg(2)?;
                                                let props = props_raw(p_val);
                                                let is_uav = props.is_none_or(|p| p & 0x1000 != 0);
                                                let kind = props.map(|p| p & 0xff);
                                                let mut raw = None;
                                                if let Some(handle) = heap_handles.iter_mut().find(|h| h.id == h_val) {
                                                    handle.annotated = true;
                                                    handle.writes |= is_uav;
                                                    if !is_uav && kind == Some(11) {
                                                        raw = Some(handle.index);
                                                    }
                                                }
                                                match node_at(h_val, &nodes) {
                                                    Some(Node::UserCbv) => Node::UserCbv,
                                                    Some(Node::MemoryTable) => Node::MemoryTable,
                                                    _ if !is_uav && matches!(kind, Some(1..=9)) => {
                                                        Node::TextureHandle(h_val)
                                                    }
                                                    _ => raw.map_or(Node::Other, Node::RawHandle),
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
                                                    Some(Node::RawHandle(index)) if const_raw(arg(4)?) == Some(1) => {
                                                        Node::RawLoad { index, offset: u32::try_from(arg(2)?).ok()? }
                                                    }
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_create_from_heap && ops.len() == 8 {
                                                let idx_val = u32::try_from(arg(1)?).ok()?;
                                                match const_raw(arg(2)?) {
                                                    Some(1) => {}
                                                    Some(0) => {
                                                        let h_id = u32::try_from(inst_id).ok()?;
                                                        heap_handles.push(HeapHandle {
                                                            id: h_id, index: idx_val, annotated: false, writes: false, sampled: false,
                                                        });
                                                    }
                                                    _ => {
                                                        let h_id = u32::try_from(inst_id).ok()?;
                                                        heap_handles.push(HeapHandle {
                                                            id: h_id, index: idx_val, annotated: true, writes: true, sampled: false,
                                                        });
                                                    }
                                                }
                                                Node::Other
                                            } else {
                                                if texture_reads.contains(&callee)
                                                    && let Some(h) = arg(1).and_then(|id| u32::try_from(id).ok())
                                                    && let Some(Node::TextureHandle(original)) = node_at(h, &nodes)
                                                    && let Some(handle) = heap_handles.iter_mut().find(|h| h.id == original)
                                                {
                                                    handle.sampled = true;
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
                                    }
                                    is_pair_plus_one
                                }
                                Node::UserDword(ud_idx) => {
                                    let is_root_pair = user_data.iter().any(|u| {
                                        u.index == ud_idx
                                            && u.root == RootType::Descriptor
                                            && matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW)
                                    });
                                    if is_root_pair {
                                        out.push(StageHeapElem::RootPair { dword: ud_idx, writes });
                                    }
                                    is_root_pair
                                }
                                Node::LShr(addr, shift)
                                    if eval_const(shift, 0, value_base, const_int, inst_base, nodes) == Some(5) =>
                                {
                                    if let Some((slot, byte_off)) = eval_table_bytes(
                                        addr, 0, user_data, value_base, const_int, inst_base, nodes,
                                    ) && (byte_off as i32) >= 0
                                    {
                                        out.push(StageHeapElem::Table {
                                            slot,
                                            offset: byte_off >> 5,
                                            writes,
                                        });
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
                            let lane = |v: u32| -> Option<u32> {
                                let Node::Shl(x, k) = node_of(v)? else { return None };
                                let k = constant(k)?;
                                (constant(x).is_none() && (2..=8).contains(&k)).then_some(1 << k)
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
                            let Some(Node::Shl(word, up)) = node_of(shifted) else { return };
                            if add != 0 || constant(shift) != Some(5) || constant(up) != Some(5) {
                                return;
                            }
                            let mut words = vec![(word, false)];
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
                        let mut visiting = Vec::new();
                        let mut seen = Vec::new();
                        let mut local = Vec::new();
                        for handle in heap_handles {
                            let writes = !handle.annotated || handle.writes;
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
                                stage_bounded.extend_from_slice(&local);
                            } else {
                                stage_unbounded = true;
                                stage_unbounded_writes |= writes;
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
    let proven = seen_symtab && func_idx != 0 && func_idx == defined_func_tys.len();
    Some(DxilInfo {
        typed_buffers: has_buf_load_store || (has_get_dims && has_typed_props),
        buffer_only: buffer_only && proven,
        writes_textures: !(no_texture_writes && proven),
        heap_access: StageHeapAccess {
            unbounded: stage_unbounded,
            unbounded_writes: stage_unbounded_writes,
            bounded: stage_bounded,
        },
        texture_indices,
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
    pub color: Vec<Rc<B::Texture>>,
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
    pub(super) fn same_by(&self, o: &Targets<B>, eq: impl Fn(&Rc<B::Texture>, &Rc<B::Texture>) -> bool) -> bool {
        self.color.len() == o.color.len()
            && self.color.iter().zip(&o.color).all(|(a, b)| eq(a, b))
            && match (&self.depth, &o.depth) {
                (Some(a), Some(b)) => eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

/// Target and independent depth/stencil clear values (`None` preserves a plane).
type DepthClear<T> = (Rc<T>, Option<f32>, Option<u8>);
type VertexBindings = Vec<(usize, u64, u32)>;

pub enum Cmd<B: GraphicsBackend> {
    Dispatch {
        pso: Rc<ComputePso<B>>,
        root: Vec<Option<Root<B>>>,
        recorded: Option<std::sync::Arc<super::recorded_root::RecordedArgs>>,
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
        rects: Option<Rc<[ClearRect]>>,
    },
    Draw {
        pso: Rc<B::RenderPipeline>,
        binding: Option<Rc<Binding>>,
        topology: Topology,
        root: Vec<Option<Root<B>>>,
        recorded: Option<std::sync::Arc<super::recorded_root::RecordedArgs>>,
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

impl<B: GraphicsBackend> Cmd<B> {
    /// Counts marker visits in queue order, including repeated submissions of the recording.
    pub(super) fn submit_barrier(&self) -> bool {
        let barrier = matches!(self, Self::Barrier);
        #[cfg(target_os = "macos")]
        if barrier {
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersSubmitted, 1);
        }
        barrier
    }
}

impl<B: GraphicsBackend> Clone for Cmd<B> {
    fn clone(&self) -> Self {
        self.clone_with_payload(None, None)
    }
}

impl<B: GraphicsBackend> Cmd<B> {
    pub(super) fn clone_with_payload(
        &self,
        prepared_root: Option<Vec<Option<Root<B>>>>,
        prepared_vertex: Option<VertexBindings>,
    ) -> Self {
        match self {
            Cmd::Dispatch {
                pso,
                root,
                recorded,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: pso.clone(),
                root: prepared_root.unwrap_or_else(|| root.clone()),
                recorded: recorded.clone(),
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
                recorded,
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
                root: prepared_root.unwrap_or_else(|| root.clone()),
                recorded: recorded.clone(),
                heaps: heaps.clone(),
                targets: targets.clone(),
                vertex: prepared_vertex.unwrap_or_else(|| vertex.clone()),
                index: *index,
                state: *state,
                call: *call,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            Cmd::Barrier => Cmd::Barrier,
            #[cfg(target_os = "macos")]
            Cmd::Ambient { request, root, sky } => Cmd::Ambient {
                request: *request,
                root: prepared_root.unwrap_or_else(|| root.clone()),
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

/// How many times a direct rectangle-list draw of `rects` rectangles is drawn for the caller's
/// `instances` (#528). The host's instance is a rectangle (the strip's instance ID is the
/// rectangle), so the caller's instances cannot be host instances; each is the same strip draw
/// again. Guess: that is all they change, as the translation keeps the console instance ID at 0
/// and refuses per-instance vertex attributes of a rectangle list, so `first_instance` has
/// nothing to offset. The caller's instance count and rectangles together stay within the caps
/// (`draw_over_cap`), else none is drawn. One instance is one draw, as before.
pub(crate) fn rect_strip_repeats(rects: u32, instances: u32) -> u32 {
    if rects == 0 || instances == 0 {
        return 0;
    }
    let all = DrawCall::Arrays {
        vertex_count: 4,
        instance_count: rects.saturating_mul(instances),
        first_vertex: 0,
        first_instance: 0,
    };
    if let Some(kind) = draw_over_cap(&all) {
        note_capped(kind, &all);
        return 0;
    }
    instances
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
    #[cfg(target_os = "macos")]
    pub(super) may_bake: bool,
    #[cfg(target_os = "macos")]
    pub(super) writes_texture_memory: bool,
    /// Pass-trace lines (`BAREMETAL_TRACE_PASSES`), each with the command count when it was recorded;
    /// empty unless the trace's window is open.
    pub(super) notes: Vec<(usize, String)>,
    /// Whole-resource `DiscardResource` marks at command boundary `cmds.len()` (`BAREMETAL_DISCARD_DONTCARE`).
    pub(super) discard_marks: Vec<(usize, Rc<B::Texture>)>,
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
            #[cfg(target_os = "macos")]
            may_bake: false,
            #[cfg(target_os = "macos")]
            writes_texture_memory: false,
            notes: Vec::new(),
            discard_marks: Vec::new(),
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
                    color: Vec::new(),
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
        self.cmds.push(command);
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
            ..NativeList::default()
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn cmds_len(&self) -> usize {
        self.cmds.len()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn merge_cmds(&mut self, mut insertions: Vec<(usize, Cmd<B>)>) {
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
            self.cmds = insertions.into_iter().map(|(_, cmd)| cmd).collect();
            return;
        }
        let existing = std::mem::take(&mut self.cmds);
        let mut merged = Vec::with_capacity(existing.len() + insertions.len());
        let mut ins = insertions.drain(..).peekable();
        for (idx, cmd) in existing.into_iter().enumerate() {
            while ins.peek().is_some_and(|(pos, _)| *pos <= idx) {
                merged.push(ins.next().expect("peeked").1);
            }
            merged.push(cmd);
        }
        for (_, cmd) in ins {
            merged.push(cmd);
        }
        self.cmds = merged;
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

    /// `Reset`: forget everything recorded and set.
    pub fn reset(&mut self) {
        *self = NativeList::default();
    }

    pub fn is_empty(&self) -> bool {
        !self.cmds.iter().any(|c| !matches!(c, Cmd::Barrier))
    }

    pub fn barrier(&mut self) {
        self.cmds.push(Cmd::Barrier);
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::BarrierMarkersRecorded, 1);
    }

    #[cfg(target_os = "macos")]
    pub(super) fn ends_with_barrier(&self) -> bool {
        matches!(self.cmds.last(), Some(Cmd::Barrier))
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn cmd_count(&self) -> usize {
        self.cmds.len()
    }

    /// What was recorded so far as a list of its own, leaving this one empty with its state kept
    /// (the title goes on recording after a wait with the pipeline and root arguments it had set).
    pub fn cut(&mut self) -> NativeList<B> {
        NativeList {
            cmds: std::mem::take(&mut self.cmds),
            #[cfg(target_os = "macos")]
            may_bake: std::mem::take(&mut self.may_bake),
            #[cfg(target_os = "macos")]
            writes_texture_memory: std::mem::take(&mut self.writes_texture_memory),
            notes: std::mem::take(&mut self.notes),
            discard_marks: std::mem::take(&mut self.discard_marks),
            ..NativeList::default()
        }
    }

    /// A copy of the recorded commands (a title may reset and re-record a list it submitted).
    pub fn snapshot(&self) -> NativeList<B> {
        self.snapshot_using(Clone::clone)
    }

    pub(super) fn snapshot_using(&self, clone: impl FnMut(&Cmd<B>) -> Cmd<B>) -> NativeList<B> {
        NativeList {
            cmds: self.cmds.iter().map(clone).collect(),
            #[cfg(target_os = "macos")]
            may_bake: self.may_bake,
            #[cfg(target_os = "macos")]
            writes_texture_memory: self.writes_texture_memory,
            notes: self.notes.clone(),
            discard_marks: self.discard_marks.clone(),
            ..NativeList::default()
        }
    }

    /// `DiscardResource(resource, NULL)`: next attachment load of `tex` may use DontCare
    /// (`BAREMETAL_DISCARD_DONTCARE` gates the Metal load action).
    pub fn discard_resource(&mut self, tex: &Rc<B::Texture>) {
        let open = self.state.targets.color.iter().any(|t| Rc::ptr_eq(t, tex))
            || self.state.targets.depth.as_ref().is_some_and(|t| Rc::ptr_eq(t, tex));
        if open {
            return;
        }
        self.forget_discard(tex);
        self.discard_marks.push((self.cmds.len(), tex.clone()));
    }

    fn forget_discard(&mut self, tex: &Rc<B::Texture>) {
        self.discard_marks.retain(|(_, t)| !Rc::ptr_eq(t, tex));
    }

    /// A write of `value`'s low `bytes` (little endian) at title address `at`, in order with the
    /// rest of the list on the GPU (bottom-of-pipe value writes): byte fills.
    pub fn write_value(&mut self, at: u64, value: u64, bytes: usize) {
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
        let recorded = super::recorded_root::RecordedArgs::capture(
            pso.binding.as_ref(), &self.state.compute_root, threads, None,
        );
        self.cmds.push(Cmd::Dispatch {
            pso,
            recorded,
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

    /// `CopyBufferRegion` between title addresses. Runs on the GPU, in order with the rest.
    pub fn copy_buffer_region(&mut self, dst: u64, src: u64, len: usize) {
        if len > 0 {
            #[cfg(target_os = "macos")]
            {
                self.writes_texture_memory = true;
            }
            self.cmds.push(Cmd::Copy { dst, src, len });
        }
    }

    /// A byte fill of title memory (the console's `FillMemoryX`).
    pub fn fill(&mut self, dst: u64, len: usize, value: u8) {
        if len > 0 {
            #[cfg(target_os = "macos")]
            {
                self.writes_texture_memory = true;
            }
            self.cmds.push(Cmd::Fill { dst, len, value });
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
        self.forget_discard(dst);
        self.cmds.push(Cmd::CopyTexture {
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
        self.forget_discard(dst);
        self.cmds.push(Cmd::CopyBufferToTexture {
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
        #[cfg(target_os = "macos")]
        {
            self.writes_texture_memory = true;
        }
        self.cmds.push(Cmd::CopyTextureToBuffer {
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
            color: color.to_vec(),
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
        self.forget_discard(target);
        self.cmds.push(Cmd::Clear {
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
        self.forget_discard(target);
        self.cmds.push(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: Some(Rc::from(rects)),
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
            self.forget_discard(target);
            self.cmds.push(Cmd::Clear {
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
        let recorded = super::recorded_root::RecordedArgs::capture(
            self.state.graphics_binding.as_deref(), &self.state.graphics_root,
            [u32::MAX; 3], self.state.draw.quad_sample_mask,
        );
        self.cmds.push(Cmd::Draw {
            recorded,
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

    /// A direct rectangle-list draw of `rects` rectangles from rectangle `first_rect`, as the
    /// four-vertex strip instances a rectangle each (see [`rect_strip_repeats`]): one draw per
    /// caller instance.
    pub fn draw_rect_strips(&mut self, rects: u32, first_rect: u32, instances: u32) -> Result<(), String> {
        for _ in 0..rect_strip_repeats(rects, instances) {
            self.draw_instanced(4, rects, 0, first_rect)?;
        }
        Ok(())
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

    /// A rectangle-list draw reaches the backend once for each of the caller's instances, with
    /// the rectangle count and first rectangle intact (#528).
    #[test]
    fn a_rectangle_list_draw_is_recorded_once_per_instance() {
        let draws = |l: &NativeList<Recording>| l.cmds.iter().map(|cmd| match cmd {
            Cmd::Draw { call: DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance }, .. } => {
                (*vertex_count, *instance_count, *first_vertex, *first_instance)
            }
            _ => panic!("expected an array draw"),
        }).collect::<Vec<_>>();
        let mut l = list();
        l.draw_rect_strips(2, 3, 3).unwrap();
        assert_eq!(draws(&l), [(4, 2, 0, 3); 3]);
        // One instance: the one draw it always was.
        let mut one = list();
        one.draw_rect_strips(2, 3, 1).unwrap();
        assert_eq!(draws(&one), [(4, 2, 0, 3)]);
        // No instances draw nothing; rectangles and instances together stay within the caps.
        let mut none = list();
        none.draw_rect_strips(2, 0, 0).unwrap();
        none.draw_rect_strips(1 << 11, 0, 1 << 10).unwrap();
        assert!(none.cmds.is_empty());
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
mod discard_tests {
    use super::*;
    use baremetal_backend::resources::{Format, TextureDesc};
    use crate::native::vertex_tests::Capture;

    #[test]
    fn discard_resource_records_a_mark_that_a_clear_forgets() {
        let tex = Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 4, 4));
        let mut list = NativeList::<Capture>::default();
        list.discard_resource(&tex);
        assert_eq!(list.discard_marks.len(), 1);
        assert_eq!(list.discard_marks[0].0, 0);
        list.clear_render_target(&tex, [0.0; 4]);
        assert!(list.discard_marks.is_empty(), "clear invalidates the discard mark");
        assert_eq!(list.cmds.len(), 1);
    }

    #[test]
    fn discard_resource_skips_textures_currently_bound_as_targets() {
        let tex = Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 4, 4));
        let mut list = NativeList::<Capture>::default();
        list.set_render_targets(&[tex.clone()], None);
        list.discard_resource(&tex);
        assert!(list.discard_marks.is_empty());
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
}
