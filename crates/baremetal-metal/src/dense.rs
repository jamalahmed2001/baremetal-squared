//! Dense descriptor-heap ownership: what each entry names, as a small id into a per-heap slab of
//! allocations with reference counts, instead of a hash map by entry index and another by
//! allocation pointer. An entry that keeps naming an allocation the heap already holds (the pool
//! buffer of every buffer view into one pool) costs an index and an increment: no hash, no retain,
//! no allocation.
//!
//! The residency rules of `Heap::commit_set` are kept by construction:
//! - each allocation carries the membership Metal last saw (`committed`); [`Dense::reconcile`]
//!   compares it with the desired one (`count != 0`) and issues at most one add or one remove per
//!   allocation, never both, never an add of a member or a remove of a non-member;
//! - an allocation no entry names any more stays owned by its slab slot until
//!   [`Dense::finish_commit`], which the caller runs only after the set was published, so a
//!   pending removal always names a live object and its address cannot be reused meanwhile.
use baremetal_core::fast_hash::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const PAGE: usize = 4096;

/// Globally unique token assigned to each newly-created [`ViewEntry`] so cached view spans in
/// `compute_hazards` never alias across freed/reused Objective-C pointer addresses.
static NEXT_VIEW_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Pages and their bytes made by every live heap (`BAREMETAL_TRACE_MEMORY`).
static PAGES: AtomicUsize = AtomicUsize::new(0);
static PAGE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The pages all live dense heaps have made, and their bytes.
#[cfg(target_os = "macos")]
pub(crate) fn pages_live() -> (usize, usize) {
    (PAGES.load(Relaxed), PAGE_BYTES.load(Relaxed))
}
/// Direct-mapped Fibonacci cache of allocation keys -> slab ids: 2048 slots (32 KiB L1D-resident
/// on Apple Silicon) eliminates `HashMap` lookups across both pool buffers and ~1,500+ hot
/// working-set textures on ring-heap rewrites.
const DIRECT_SLOTS: usize = 2048;
const DIRECT_FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn direct_slot(key: usize) -> usize {
    ((key as u64).wrapping_mul(DIRECT_FIB_MULT) >> 53) as usize
}

const VIEW_RO_BIT: u32 = 1 << 31;
const VIEW_ID_MASK: u32 = !VIEW_RO_BIT;

#[derive(Clone, Copy)]
struct Slot {
    /// Index into `allocations`; 0 names nothing.
    allocation: u32,
    /// Low 31 bits: index into `view_entries` (0 = no view). Bit 31: `read_only`.
    view_and_ro: u32,
}

impl Slot {
    const EMPTY: Self = Self { allocation: 0, view_and_ro: 0 };

    #[inline(always)]
    fn view_id(self) -> u32 {
        self.view_and_ro & VIEW_ID_MASK
    }

    #[inline(always)]
    fn read_only(self) -> bool {
        (self.view_and_ro & VIEW_RO_BIT) != 0
    }

    #[inline(always)]
    fn set_view_and_ro(&mut self, view_id: u32, read_only: bool) {
        debug_assert!(view_id <= VIEW_ID_MASK);
        self.view_and_ro = view_id | if read_only { VIEW_RO_BIT } else { 0 };
    }

    #[inline(always)]
    fn set_read_only(&mut self, read_only: bool) -> bool {
        let next = if read_only { self.view_and_ro | VIEW_RO_BIT } else { self.view_and_ro & VIEW_ID_MASK };
        let changed = next != self.view_and_ro;
        self.view_and_ro = next;
        changed
    }
}

struct ViewEntry<V> {
    key: usize,
    /// Globally unique, never-reused token for this interned view entry.
    token: u64,
    view: V,
    count: usize,
    retired_queued: bool,
    /// Owning allocation slab id while `count > 0` (`0` = unattached, `u32::MAX` = multi-owner fail-closed).
    owner_alloc: u32,
    /// Index of this view id inside `allocations[owner_alloc].live_views` for O(1) swap-remove.
    live_idx: u32,
}

/// Incremental view-attachment delta recorded by [`Dense`] so downstream interval indices can
/// update in `O(deltas)` without rescanning all live views on every submit.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ViewDelta {
    Attach { alloc_id: u32, view_id: u32, token: u64 },
    Detach { view_id: u32 },
    Overflow,
}

const VIEW_DELTA_MAX_LEN: usize = 4096;
const VIEW_DELTA_TRIM_LEN: usize = 2048;

/// Zero-alloc view cursor over the live interned views currently attached to one [`Dense`] allocation.
pub(crate) struct DenseAllocViews<'a, V> {
    ids: &'a [u32],
    views: &'a [Option<ViewEntry<V>>],
}

impl<'a, V> DenseAllocViews<'a, V> {
    #[inline]
    pub(crate) fn first(&self) -> Option<(u64, &'a V)> {
        let &vid = self.ids.first()?;
        let entry = self.views[vid as usize].as_ref()?;
        Some((entry.token, &entry.view))
    }

    #[inline]
    pub(crate) fn for_each(&self, mut f: impl FnMut(u64, &'a V) -> bool) -> bool {
        for &vid in self.ids {
            if let Some(entry) = self.views[vid as usize].as_ref()
                && !f(entry.token, &entry.view)
            {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn for_each_with_id(&self, mut f: impl FnMut(u32, u64, &'a V) -> bool) -> bool {
        for &vid in self.ids {
            if let Some(entry) = self.views[vid as usize].as_ref()
                && !f(vid, entry.token, &entry.view)
            {
                return false;
            }
        }
        true
    }
}

/// Stable pointer identity of a view object interned by [`Dense`].
pub(crate) trait ViewKey {
    fn view_key(&self) -> usize;
}

impl<T> ViewKey for std::rc::Rc<T> {
    #[inline]
    fn view_key(&self) -> usize {
        std::rc::Rc::as_ptr(self) as usize
    }
}

struct Allocation<R> {
    key: usize,
    resource: R,
    /// Entries naming it: the desired membership is `count != 0`.
    count: usize,
    /// Whether the residency set holds it as of the last reconciliation.
    committed: bool,
    /// Already queued in `Dense::dirty_ids` for the next reconciliation.
    dirty: bool,
    /// Already queued in `Dense::sticky_ids` (was `committed && count == 0`).
    sticky: bool,
    /// Distinct live `view_id`s currently attached to slots of this allocation.
    live_views: Vec<u32>,
    /// Fail-closed marker when a view was attached across two different allocations.
    views_overflow: bool,
    /// Index in `Dense::allocs_with_views`, or `u32::MAX` when absent.
    allocs_with_views_idx: u32,
}

/// Whether a resource held by [`Dense`] is still live outside the heap (for sticky residency).
/// Resources that have already been destroyed/evicted outside the heap return `false` so
/// retiring their last descriptor slot marks the heap dirty immediately.
pub(crate) trait StickyAlive {
    #[inline]
    fn is_alive(&self) -> bool {
        true
    }
}

impl<T> StickyAlive for std::rc::Rc<T> {}

/// What one entry write changed, for the heap's dirty flag and typed-view count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Change {
    /// An allocation went from no entries to one.
    pub added: bool,
    /// An allocation lost its last entry.
    pub retired: bool,
    /// An allocation went from no entries to one and is not yet committed in the residency set.
    pub needs_add: bool,
    /// An allocation lost its last entry and is currently committed in the residency set.
    pub was_committed: bool,
    /// An allocation lost its last entry while already dead outside the heap.
    pub retired_dead: bool,
}

pub(crate) struct Dense<R, V> {
    pages: Vec<Option<Box<[Slot]>>>,
    len: usize,
    /// Slot 0 is never used: id 0 means "names nothing".
    allocations: Vec<Option<Allocation<R>>>,
    free: Vec<u32>,
    ids: HashMap<usize, u32>,
    direct: Box<[(u64, u32); DIRECT_SLOTS]>,
    /// Slot 0 is never used: id 0 means "no view". Interning views eliminates redundant retain/release
    /// churn when ring-heap slots cycle through the same hot typed-buffer and texture views.
    view_entries: Vec<Option<ViewEntry<V>>>,
    view_free: Vec<u32>,
    view_ids: HashMap<usize, u32>,
    view_direct: Box<[(u64, u32); DIRECT_SLOTS]>,
    retired_view_ids: Vec<u32>,
    retired_views_count: usize,
    entries: usize,
    typed: usize,
    /// Allocations with entries (the old `alloc_counts.len()`).
    live: usize,
    /// Allocations with no entry, still owned for a pending reconciliation or sticky residency.
    retired: usize,
    /// Subset of `retired` that remain committed in Metal's residency set (`committed && count == 0`).
    sticky_count: usize,
    /// Uncommitted allocation ids whose membership changed since the last reconciliation.
    dirty_ids: Vec<u32>,
    /// Committed allocation ids that dropped to `count == 0` (candidates for lazy/sticky removal).
    sticky_ids: Vec<u32>,
    /// Allocation ids confirmed non-resident by reconciliation, waiting for [`Self::finish_commit`].
    retired_ids: Vec<u32>,
    /// Live allocation ids with `!live_views.is_empty() || views_overflow` (O(1) maintained).
    allocs_with_views: Vec<u32>,
    /// Monotonic version bumped whenever any allocation's `live_views` or `views_overflow` mutates.
    views_version: u64,
    /// Rolling delta log of view attach/detach/overflow events starting at `view_delta_base_seq`.
    view_deltas: Vec<ViewDelta>,
    view_delta_base_seq: u64,
    /// Whether retired allocations wait for a commit (a residency set exists). Without one they
    /// are released at once, as the per-encoder naming needs nothing kept.
    keep_retired: bool,
}

impl<R, V> Drop for Dense<R, V> {
    fn drop(&mut self) {
        let bytes: usize = self.pages.iter().flatten().map(|p| std::mem::size_of_val(&**p)).sum();
        PAGES.fetch_sub(self.pages_made(), Relaxed);
        PAGE_BYTES.fetch_sub(bytes, Relaxed);
    }
}

impl<R, V> Dense<R, V> {
    pub fn new(len: usize, keep_retired: bool) -> Self {
        Self {
            pages: std::iter::repeat_with(|| None).take(len.div_ceil(PAGE)).collect(),
            len,
            allocations: vec![None],
            free: Vec::new(),
            ids: HashMap::default(),
            direct: Box::new([(0, 0); DIRECT_SLOTS]),
            view_entries: vec![None],
            view_free: Vec::new(),
            view_ids: HashMap::default(),
            view_direct: Box::new([(0, 0); DIRECT_SLOTS]),
            retired_view_ids: Vec::new(),
            retired_views_count: 0,
            entries: 0,
            typed: 0,
            live: 0,
            retired: 0,
            sticky_count: 0,
            dirty_ids: Vec::new(),
            sticky_ids: Vec::new(),
            retired_ids: Vec::new(),
            allocs_with_views: Vec::new(),
            views_version: 1,
            view_deltas: Vec::new(),
            view_delta_base_seq: 1,
            keep_retired,
        }
    }

    #[inline]
    fn push_view_delta(&mut self, delta: ViewDelta) {
        if self.view_deltas.len() >= VIEW_DELTA_MAX_LEN {
            self.view_deltas.drain(..VIEW_DELTA_TRIM_LEN);
            self.view_delta_base_seq = self.view_delta_base_seq.wrapping_add(VIEW_DELTA_TRIM_LEN as u64);
        }
        self.view_deltas.push(delta);
        self.views_version = self.view_delta_base_seq.wrapping_add(self.view_deltas.len() as u64);
    }

    /// Monotonic generation bumped whenever any live view attaches, detaches, or overflows.
    #[inline]
    pub(crate) fn views_version(&self) -> u64 {
        self.views_version
    }

    /// Returns incremental [`ViewDelta`]s since `since_version` if still inside the rolling window,
    /// or `None` if the consumer must perform a one-time full rebuild.
    #[inline]
    pub(crate) fn view_deltas_since(&self, since_version: u64) -> Option<&[ViewDelta]> {
        if since_version < self.view_delta_base_seq || since_version > self.views_version {
            return None;
        }
        let off = (since_version - self.view_delta_base_seq) as usize;
        self.view_deltas.get(off..)
    }

    /// Direct O(1) lookup by `(alloc_id, view_id)` for cached interval indices valid at `views_version()`.
    #[inline]
    pub(crate) fn alloc_and_view(&self, alloc_id: u32, view_id: u32) -> Option<(&R, &V)> {
        let a = self.allocations.get(alloc_id as usize)?.as_ref()?;
        let v = self.view_entries.get(view_id as usize)?.as_ref()?;
        Some((&a.resource, &v.view))
    }

    /// Visits every allocation with >= 1 attached view, passing `(alloc_id, &R, overflow, views)` (zero-alloc).
    #[inline]
    pub(crate) fn for_each_alloc_id_with_views(
        &self,
        mut f: impl FnMut(u32, &R, bool, DenseAllocViews<'_, V>) -> bool,
    ) -> bool {
        for &alloc_id in &self.allocs_with_views {
            let Some(a) = self.allocations[alloc_id as usize].as_ref() else {
                continue;
            };
            let views = DenseAllocViews {
                ids: &a.live_views,
                views: &self.view_entries,
            };
            if !f(alloc_id, &a.resource, a.views_overflow, views) {
                return false;
            }
        }
        true
    }

    /// Visits every allocation that currently has >= 1 attached view (or view-owner overflow).
    /// Returns `false` if `f` stops early. Zero heap allocations and zero per-slot scans.
    #[inline]
    pub(crate) fn for_each_alloc_with_views(
        &self,
        mut f: impl FnMut(usize, &R, bool, DenseAllocViews<'_, V>) -> bool,
    ) -> bool {
        for &alloc_id in &self.allocs_with_views {
            let Some(a) = self.allocations[alloc_id as usize].as_ref() else {
                continue;
            };
            let views = DenseAllocViews {
                ids: &a.live_views,
                views: &self.view_entries,
            };
            if !f(a.key, &a.resource, a.views_overflow, views) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn slot(&self, index: usize) -> Option<&Slot> {
        self.pages.get(index / PAGE)?.as_ref()?.get(index % PAGE)
    }

    /// The allocation key, resource and view of entry `index`, if it names an allocation.
    #[inline]
    pub fn get(&self, index: usize) -> Option<(usize, &R, Option<&V>)> {
        let slot = self.slot(index)?;
        let a = self.allocations[slot.allocation as usize].as_ref()?;
        let view = self.view_entries[slot.view_id() as usize].as_ref().map(|v| &v.view);
        Some((a.key, &a.resource, view))
    }

    /// Whether entry `index` names allocation `key` with no view: the raw-buffer rewrite.
    #[inline]
    pub fn is_raw(&self, index: usize, key: usize) -> bool {
        self.slot(index).is_some_and(|slot| {
            slot.view_and_ro == 0
                && self.allocations[slot.allocation as usize].as_ref().is_some_and(|a| a.key == key)
        })
    }

    #[inline]
    pub fn is_read_only(&self, index: usize) -> bool {
        self.slot(index).is_some_and(|slot| slot.read_only())
    }

    #[inline]
    pub fn set_read_only(&mut self, index: usize, read_only: bool) -> bool {
        if let Some(page) = self.pages.get_mut(index / PAGE).and_then(|p| p.as_mut()) {
            page[index % PAGE].set_read_only(read_only)
        } else {
            false
        }
    }

    /// Every entry that names an allocation, in index order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, usize, &R, Option<&V>)> {
        let allocations = &self.allocations;
        let views = &self.view_entries;
        self.pages.iter().enumerate().flat_map(move |(p, page)| {
            page.iter().flat_map(|slots| slots.iter().enumerate()).filter_map(move |(i, slot)| {
                let a = allocations[slot.allocation as usize].as_ref()?;
                let view = views[slot.view_id() as usize].as_ref().map(|v| &v.view);
                Some((p * PAGE + i, a.key, &a.resource, view))
            })
        })
    }

    /// The allocations entries name, with how many name each.
    pub fn counts(&self) -> impl Iterator<Item = (usize, usize, &R)> {
        self.allocations.iter().flatten().filter(|a| a.count != 0).map(|a| (a.key, a.count, &a.resource))
    }

    /// The pages of slots this heap has made.
    pub fn pages_made(&self) -> usize { self.pages.iter().flatten().count() }
    pub fn entries(&self) -> usize { self.entries }
    pub fn typed(&self) -> usize { self.typed }
    pub fn live(&self) -> usize { self.live }
    pub fn retired(&self) -> usize { self.retired }
    pub fn sticky_retired(&self) -> usize { self.sticky_count }
    pub fn uncommitted_retired(&self) -> usize { self.retired.saturating_sub(self.sticky_count) }
    pub fn retired_views(&self) -> usize { self.retired_views_count }

    /// Whether any sticky-retired allocation (`committed && count == 0`) satisfies `pred`.
    pub fn has_sticky_matching(&self, mut pred: impl FnMut(usize, &R) -> bool) -> bool {
        self.sticky_ids.iter().any(|&id| {
            self.allocations[id as usize]
                .as_ref()
                .is_some_and(|a| a.committed && a.count == 0 && pred(a.key, &a.resource))
        })
    }

    /// Whether `dirty_ids` holds any allocation that still requires `addAllocations`
    /// (`!committed && count != 0`).
    pub fn has_pending_adds(&self) -> bool {
        self.dirty_ids.iter().any(|&id| {
            self.allocations[id as usize]
                .as_ref()
                .is_some_and(|a| !a.committed && a.count != 0)
        })
    }

    /// The keys the residency set holds as of the last reconciliation.
    #[cfg(test)]
    pub fn membership(&self) -> std::collections::HashSet<usize> {
        self.allocations.iter().flatten().filter(|a| a.committed).map(|a| a.key).collect()
    }

    /// The slab id of allocation `key`, made (with no entries yet) if the heap does not hold it.
    #[inline]
    fn id(&mut self, key: usize, make: impl FnOnce() -> R) -> u32 {
        let slot = direct_slot(key);
        // SAFETY: `slot < DIRECT_SLOTS` (2048, top 11 bits of u64).
        let (k, id) = unsafe { *self.direct.get_unchecked(slot) };
        if id != 0 && k == key as u64 {
            // `release` clears `direct[slot]` before freeing `id`, so a matching entry is live.
            debug_assert!(
                self.allocations
                    .get(id as usize)
                    .is_some_and(|a| a.as_ref().is_some_and(|a| a.key == key))
            );
            return id;
        }
        self.id_slow(key, slot, make)
    }

    #[cold]
    fn id_slow(&mut self, key: usize, slot: usize, make: impl FnOnce() -> R) -> u32 {
        let id = match self.ids.get(&key) {
            Some(id) => *id,
            None => {
                let a = Some(Allocation {
                    key,
                    resource: make(),
                    count: 0,
                    committed: false,
                    dirty: false,
                    sticky: false,
                    live_views: Vec::new(),
                    views_overflow: false,
                    allocs_with_views_idx: u32::MAX,
                });
                let id = match self.free.pop() {
                    Some(id) => {
                        self.allocations[id as usize] = a;
                        id
                    }
                    None => {
                        let id = u32::try_from(self.allocations.len()).expect("allocation slab fits u32");
                        self.allocations.push(a);
                        id
                    }
                };
                self.ids.insert(key, id);
                // No entry yet: the caller's increment takes it out of the retired count again.
                self.retired += 1;
                id
            }
        };
        // SAFETY: `slot < DIRECT_SLOTS`.
        unsafe { *self.direct.get_unchecked_mut(slot) = (key as u64, id) };
        id
    }

    #[inline]
    fn view_id(&mut self, key: usize, make: impl FnOnce() -> V) -> u32 {
        let slot = direct_slot(key);
        // SAFETY: `slot < DIRECT_SLOTS` (2048, top 11 bits of u64).
        let (k, id) = unsafe { *self.view_direct.get_unchecked(slot) };
        if id != 0 && k == key as u64 {
            // `release_view` clears `view_direct[slot]` before freeing `id`, so a match is live.
            debug_assert!(
                self.view_entries
                    .get(id as usize)
                    .is_some_and(|v| v.as_ref().is_some_and(|v| v.key == key))
            );
            return id;
        }
        self.view_id_slow(key, slot, make)
    }

    #[cold]
    fn view_id_slow(&mut self, key: usize, slot: usize, make: impl FnOnce() -> V) -> u32 {
        let id = match self.view_ids.get(&key) {
            Some(&id) => id,
            None => {
                let entry = Some(ViewEntry {
                    key,
                    token: NEXT_VIEW_TOKEN.fetch_add(1, Relaxed),
                    view: make(),
                    count: 0,
                    retired_queued: false,
                    owner_alloc: 0,
                    live_idx: 0,
                });
                let id = match self.view_free.pop() {
                    Some(id) => {
                        self.view_entries[id as usize] = entry;
                        id
                    }
                    None => {
                        let id = u32::try_from(self.view_entries.len()).expect("view slab fits u32");
                        assert!(id <= VIEW_ID_MASK, "view slab id overflow");
                        self.view_entries.push(entry);
                        id
                    }
                };
                self.view_ids.insert(key, id);
                self.retired_views_count += 1;
                id
            }
        };
        // SAFETY: `slot < DIRECT_SLOTS`.
        unsafe { *self.view_direct.get_unchecked_mut(slot) = (key as u64, id) };
        id
    }

    #[inline]
    fn ensure_alloc_in_with_views(&mut self, alloc_id: u32) {
        let a = self.allocations[alloc_id as usize].as_mut().expect("named allocation");
        if a.allocs_with_views_idx == u32::MAX {
            a.allocs_with_views_idx = self.allocs_with_views.len() as u32;
            self.allocs_with_views.push(alloc_id);
        }
    }

    #[inline]
    fn remove_alloc_from_with_views(&mut self, alloc_id: u32) {
        let idx = self.allocations[alloc_id as usize]
            .as_mut()
            .map_or(u32::MAX, |a| std::mem::replace(&mut a.allocs_with_views_idx, u32::MAX));
        if idx == u32::MAX {
            return;
        }
        let idx = idx as usize;
        self.allocs_with_views.swap_remove(idx);
        if let Some(&swapped_id) = self.allocs_with_views.get(idx)
            && let Some(swapped) = self.allocations[swapped_id as usize].as_mut()
        {
            swapped.allocs_with_views_idx = idx as u32;
        }
    }

    #[inline]
    fn detach_view_from_owner(&mut self, view_id: u32) {
        let (owner, live_idx) = {
            let v = self.view_entries[view_id as usize].as_mut().expect("counted view");
            let o = v.owner_alloc;
            let li = v.live_idx;
            v.owner_alloc = 0;
            v.live_idx = 0;
            (o, li)
        };
        if owner == 0 || owner == u32::MAX {
            return;
        }
        let (swapped_vid, became_empty) = {
            let a = self.allocations[owner as usize].as_mut().expect("owning allocation");
            let li = live_idx as usize;
            debug_assert_eq!(a.live_views.get(li), Some(&view_id));
            a.live_views.swap_remove(li);
            let swapped = a.live_views.get(li).copied();
            (swapped, a.live_views.is_empty() && !a.views_overflow)
        };
        if let Some(sv) = swapped_vid
            && let Some(sv_entry) = self.view_entries[sv as usize].as_mut()
        {
            sv_entry.live_idx = live_idx;
        }
        if became_empty {
            self.remove_alloc_from_with_views(owner);
        }
        self.push_view_delta(ViewDelta::Detach { view_id });
    }

    #[cold]
    fn mark_view_multi_owner(&mut self, view_id: u32, alloc_a: u32, alloc_b: u32) {
        let prev_owner = self.view_entries[view_id as usize]
            .as_ref()
            .map_or(0, |v| v.owner_alloc);
        if prev_owner != 0 && prev_owner != u32::MAX {
            self.detach_view_from_owner(view_id);
            if let Some(a) = self.allocations[prev_owner as usize].as_mut() {
                a.views_overflow = true;
            }
            self.ensure_alloc_in_with_views(prev_owner);
        }
        if let Some(v) = self.view_entries[view_id as usize].as_mut() {
            v.owner_alloc = u32::MAX;
            v.live_idx = 0;
        }
        for id in [alloc_a, alloc_b] {
            if id != 0
                && let Some(a) = self.allocations[id as usize].as_mut()
            {
                a.views_overflow = true;
                self.ensure_alloc_in_with_views(id);
            }
        }
        self.push_view_delta(ViewDelta::Overflow);
    }

    #[inline]
    fn attach_view_to_alloc(&mut self, view_id: u32, alloc_id: u32) {
        if alloc_id == 0 {
            return;
        }
        let owner = self.view_entries[view_id as usize]
            .as_ref()
            .expect("named view")
            .owner_alloc;
        if owner == alloc_id {
            return;
        }
        if owner == 0 {
            self.ensure_alloc_in_with_views(alloc_id);
            let live_idx = {
                let a = self.allocations[alloc_id as usize].as_mut().expect("named allocation");
                let idx = a.live_views.len() as u32;
                a.live_views.push(view_id);
                idx
            };
            let token = {
                let v = self.view_entries[view_id as usize].as_mut().expect("named view");
                v.owner_alloc = alloc_id;
                v.live_idx = live_idx;
                v.token
            };
            self.push_view_delta(ViewDelta::Attach {
                alloc_id,
                view_id,
                token,
            });
        } else {
            self.mark_view_multi_owner(view_id, owner, alloc_id);
        }
    }

    #[inline]
    fn update_view_counts(&mut self, old_id: u32, old_view_id: u32, new_id: u32, new_view_id: u32) -> bool {
        if old_view_id == 0 && new_view_id == 0 {
            return false;
        }
        if old_view_id == new_view_id {
            if old_id != new_id {
                self.mark_view_multi_owner(new_view_id, old_id, new_id);
            }
            return false;
        }
        if new_view_id != 0 {
            let v = self.view_entries[new_view_id as usize].as_mut().expect("named view");
            if v.count == 0 {
                self.retired_views_count -= 1;
            }
            v.count += 1;
            self.attach_view_to_alloc(new_view_id, new_id);
        }
        let mut view_retired = false;
        if old_view_id != 0 {
            let dropped_to_zero = {
                let v = self.view_entries[old_view_id as usize].as_mut().expect("counted view");
                v.count -= 1;
                v.count == 0
            };
            if dropped_to_zero {
                self.detach_view_from_owner(old_view_id);
                self.retired_views_count += 1;
                if self.keep_retired {
                    view_retired = true;
                    let v = self.view_entries[old_view_id as usize].as_mut().expect("counted view");
                    if !v.retired_queued {
                        v.retired_queued = true;
                        self.retired_view_ids.push(old_view_id);
                    }
                } else {
                    drop(self.release_view(old_view_id));
                }
            }
        }
        self.typed = self.typed + usize::from(new_view_id != 0) - usize::from(old_view_id != 0);
        view_retired
    }

    fn release_view(&mut self, id: u32) -> V {
        let v = self.view_entries[id as usize].take().expect("retired view");
        assert!(v.count == 0, "only an unreferenced view is released");
        self.view_ids.remove(&v.key);
        self.view_free.push(id);
        self.retired_views_count -= 1;
        let slot = direct_slot(v.key);
        if self.view_direct[slot].1 == id {
            self.view_direct[slot] = (0, 0);
        }
        v.view
    }

    /// Updates allocation refcounts when a slot transitions from `old_id` to `new_id` (`old_id != new_id`).
    /// Fast-paths steady-state ring-heap rewrites where both allocations stay live (`count >= 1`)
    /// with a single lookup per allocation and zero residency transitions.
    #[inline(always)]
    fn update_allocation_counts(&mut self, old_id: u32, new_id: u32) -> Change
    where
        R: StickyAlive,
    {
        if old_id != 0 && new_id != 0 {
            let (lo, hi, old_is_lo) = if old_id < new_id {
                (old_id as usize, new_id as usize, true)
            } else {
                (new_id as usize, old_id as usize, false)
            };
            let (head, tail) = self.allocations.split_at_mut(hi);
            let (old_slot, new_slot) = if old_is_lo {
                (&mut head[lo], &mut tail[0])
            } else {
                (&mut tail[0], &mut head[lo])
            };
            if let (Some(old_a), Some(new_a)) = (old_slot.as_mut(), new_slot.as_mut())
                && new_a.count != 0
                && old_a.count > 1
            {
                new_a.count += 1;
                old_a.count -= 1;
                return Change::default();
            }
        }
        self.update_allocation_counts_slow(old_id, new_id)
    }

    #[cold]
    fn update_allocation_counts_slow(&mut self, old_id: u32, new_id: u32) -> Change
    where
        R: StickyAlive,
    {
        let mut change = Change::default();
        if new_id != 0 {
            let a = self.allocations[new_id as usize].as_mut().expect("named allocation");
            if a.count == 0 {
                self.retired -= 1;
                self.live += 1;
                change.added = true;
                if a.committed {
                    self.sticky_count -= 1;
                } else {
                    change.needs_add = true;
                    if self.keep_retired && !a.dirty {
                        a.dirty = true;
                        self.dirty_ids.push(new_id);
                    }
                }
            }
            a.count += 1;
        }
        if old_id != 0 {
            let a = self.allocations[old_id as usize].as_mut().expect("counted allocation");
            a.count -= 1;
            if a.count == 0 {
                self.retired += 1;
                self.live -= 1;
                change.retired = true;
                if a.committed {
                    change.was_committed = true;
                    change.retired_dead = !a.resource.is_alive();
                    self.sticky_count += 1;
                    if self.keep_retired && !a.sticky {
                        a.sticky = true;
                        self.sticky_ids.push(old_id);
                    }
                } else if self.keep_retired && !a.dirty {
                    a.dirty = true;
                    self.dirty_ids.push(old_id);
                }
            }
        }
        self.entries = self.entries + usize::from(new_id != 0) - usize::from(old_id != 0);
        change
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn set(&mut self, index: usize, key: Option<usize>, make: impl FnOnce() -> R, view: Option<V>) -> Change
    where
        R: StickyAlive,
        V: ViewKey,
    {
        self.set_entry(index, key, make, view, false)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write_entry_core<const CHECK_WORDS: bool>(
        &mut self,
        index: usize,
        key: Option<usize>,
        view_key: Option<usize>,
        words_equal: impl FnOnce() -> bool,
        write_words: impl FnOnce(),
        make: impl FnOnce() -> R,
        make_view: impl FnOnce() -> V,
        read_only: bool,
    ) -> Option<(Change, bool, bool, bool)>
    where
        R: StickyAlive,
    {
        assert!(index < self.len, "descriptor index {index} out of {}", self.len);
        let page_idx = index / PAGE;
        let slot_idx = index % PAGE;
        let (old_id, old_key, old_view_id, old_view_key, was_ro) =
            if let Some(page) = self.pages[page_idx].as_deref() {
                let s = page[slot_idx];
                let old_id = s.allocation;
                let old_key = if old_id != 0 {
                    self.allocations[old_id as usize].as_ref().map(|a| a.key)
                } else {
                    None
                };
                let old_vid = s.view_id();
                let old_vkey = if old_vid != 0 {
                    self.view_entries[old_vid as usize].as_ref().map(|v| v.key)
                } else {
                    None
                };
                (old_id, old_key, old_vid, old_vkey, s.read_only())
            } else {
                (0, None, 0, None, false)
            };
        let same_key = old_key == key;
        let same_view = old_view_key == view_key;
        let new_ro = key.is_some() && read_only;
        if CHECK_WORDS && same_key && same_view && was_ro == new_ro && words_equal() {
            return None;
        }
        write_words();
        if same_key && same_view {
            let ro_changed = if was_ro != new_ro {
                if let Some(page) = self.pages[page_idx].as_deref_mut() {
                    page[slot_idx].set_read_only(new_ro)
                } else {
                    false
                }
            } else {
                false
            };
            return Some((Change::default(), ro_changed, false, true));
        }
        if self.pages[page_idx].is_none() {
            if key.is_none() && view_key.is_none() {
                return Some((Change::default(), false, false, false));
            }
            let first = index - slot_idx;
            let made: Box<[Slot]> = vec![Slot::EMPTY; PAGE.min(self.len - first)].into_boxed_slice();
            PAGES.fetch_add(1, Relaxed);
            PAGE_BYTES.fetch_add(std::mem::size_of_val(&*made), Relaxed);
            self.pages[page_idx] = Some(made);
        }
        let new_id = if same_key {
            old_id
        } else {
            key.map_or(0, |k| self.id(k, make))
        };
        let new_view_id = if same_view {
            old_view_id
        } else {
            view_key.map_or(0, |vk| self.view_id(vk, make_view))
        };
        let change = if old_id != new_id {
            self.update_allocation_counts(old_id, new_id)
        } else {
            Change::default()
        };
        let view_retired = self.update_view_counts(old_id, old_view_id, new_id, new_view_id);
        let slot = &mut self.pages[page_idx].as_mut().expect("made")[slot_idx];
        slot.allocation = new_id;
        slot.set_view_and_ro(new_view_id, new_id != 0 && read_only);
        if change.retired && !self.keep_retired {
            drop(self.release(old_id));
        }
        Some((change, was_ro != (new_id != 0 && read_only), view_retired, false))
    }

    /// Combined check + update for `Metal::heap_entry_ref`: inspects `pages[index / PAGE][index % PAGE]`
    /// once instead of 2–3 times (`get` + `is_read_only` + `set_entry`). Returns `None` when the
    /// slot already holds the exact `(key, view_key, read_only, words)` (no write performed);
    /// otherwise writes `words` via `write_words` and returns `Some((change, ro_changed, view_retired))`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write_entry_fused(
        &mut self,
        index: usize,
        key: Option<usize>,
        view_key: Option<usize>,
        words_equal: impl FnOnce() -> bool,
        write_words: impl FnOnce(),
        make: impl FnOnce() -> R,
        make_view: impl FnOnce() -> V,
        read_only: bool,
    ) -> Option<(Change, bool, bool)>
    where
        R: StickyAlive,
    {
        self.write_entry_core::<true>(
            index,
            key,
            view_key,
            words_equal,
            write_words,
            make,
            make_view,
            read_only,
        )
        .map(|(change, ro_changed, view_retired, _)| (change, ro_changed, view_retired))
    }

    /// Blind-write variant of [`Self::write_entry_fused`] for callers (`HeapWriteBatch`) that
    /// already verified the guest descriptor changed: skips coherent GPU-shared `words_equal`
    /// reads and returns `(change, ro_changed, view_retired, same_slot)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write_entry_blind(
        &mut self,
        index: usize,
        key: Option<usize>,
        view_key: Option<usize>,
        write_words: impl FnOnce(),
        make: impl FnOnce() -> R,
        make_view: impl FnOnce() -> V,
        read_only: bool,
    ) -> (Change, bool, bool, bool)
    where
        R: StickyAlive,
    {
        self.write_entry_core::<false>(
            index,
            key,
            view_key,
            || false,
            write_words,
            make,
            make_view,
            read_only,
        )
        .expect("blind write always writes")
    }

    /// Entry `index` now names allocation `key` (none: nothing) through `view`. `make` produces
    /// the owned resource only when the heap does not hold `key` yet (a retired allocation not
    /// yet reconciled is still held, so naming it again cancels its removal).
    #[inline]
    pub fn set_entry(
        &mut self,
        index: usize,
        key: Option<usize>,
        make: impl FnOnce() -> R,
        view: Option<V>,
        read_only: bool,
    ) -> Change
    where
        R: StickyAlive,
        V: ViewKey,
    {
        assert!(index < self.len, "descriptor index {index} out of {}", self.len);
        let page_idx = index / PAGE;
        let slot_idx = index % PAGE;
        if self.pages[page_idx].is_none() {
            if key.is_none() && view.is_none() { return Change::default(); }
            let first = index - slot_idx;
            let made: Box<[Slot]> = vec![Slot::EMPTY; PAGE.min(self.len - first)].into_boxed_slice();
            PAGES.fetch_add(1, Relaxed);
            PAGE_BYTES.fetch_add(std::mem::size_of_val(&*made), Relaxed);
            self.pages[page_idx] = Some(made);
        }
        let prev_slot = self.pages[page_idx].as_ref().expect("made")[slot_idx];
        let old_id = prev_slot.allocation;
        let old_view_id = prev_slot.view_id();
        let old_key = self.allocations[old_id as usize].as_ref().map(|a| a.key);
        let new_id = if old_key == key { old_id } else { key.map_or(0, |k| self.id(k, make)) };
        let new_view_id = match view {
            Some(v) => {
                let vk = v.view_key();
                if self.view_entries[old_view_id as usize].as_ref().is_some_and(|e| e.key == vk) {
                    old_view_id
                } else {
                    self.view_id(vk, || v)
                }
            }
            None => 0,
        };
        let change = if old_id != new_id {
            self.update_allocation_counts(old_id, new_id)
        } else {
            Change::default()
        };
        self.update_view_counts(old_id, old_view_id, new_id, new_view_id);
        let slot = &mut self.pages[page_idx].as_mut().expect("made")[slot_idx];
        slot.allocation = new_id;
        slot.set_view_and_ro(new_view_id, new_id != 0 && read_only);
        if change.retired && !self.keep_retired { drop(self.release(old_id)); }
        change
    }

    /// Slab slot `id` has no entry and nothing pending in Metal: the heap lets the object go.
    fn release(&mut self, id: u32) -> R {
        self.remove_alloc_from_with_views(id);
        let a = self.allocations[id as usize].take().expect("a retired allocation");
        assert!(a.count == 0 && !a.committed, "only an allocation Metal no longer holds is released");
        self.ids.remove(&a.key);
        self.free.push(id);
        self.retired -= 1;
        let slot = direct_slot(a.key);
        if self.direct[slot].1 == id {
            self.direct[slot] = (0, 0);
        }
        a.resource
    }

    /// Brings Metal's membership to the exact desired one in O(changed) time: one `add` for each
    /// allocation with entries the set does not hold, one `remove` for each it holds that has none.
    /// The caller publishes the set (if either count is not 0) and only then calls [`Self::finish_commit`].
    pub fn reconcile(&mut self, add: impl FnMut(&R), remove: impl FnMut(&R)) -> (u64, u64) {
        self.reconcile_sticky(add, remove, true, |_, _| true)
    }

    /// Brings Metal's membership up to date in O(changed) time when `scan_sticky == false` or
    /// O(changed + sticky) when `scan_sticky == true`, removing a committed `count == 0`
    /// allocation only when `scan_sticky && should_remove(key, resource)` returns `true`.
    /// Live allocations where `should_remove` returns `false` remain committed and owned so
    /// ring-heap `1 -> 0 -> 1` overwrites trigger zero residency-set commits.
    pub fn reconcile_sticky(
        &mut self,
        mut add: impl FnMut(&R),
        mut remove: impl FnMut(&R),
        scan_sticky: bool,
        mut should_remove: impl FnMut(usize, &R) -> bool,
    ) -> (u64, u64) {
        let (mut adds, mut removes) = (0, 0);
        for id in self.dirty_ids.drain(..) {
            let Some(a) = self.allocations[id as usize].as_mut() else { continue };
            a.dirty = false;
            match (a.committed, a.count != 0) {
                (false, true) => {
                    add(&a.resource);
                    adds += 1;
                    a.committed = true;
                }
                (false, false) => {
                    self.retired_ids.push(id);
                }
                (true, false) => {
                    if scan_sticky && should_remove(a.key, &a.resource) {
                        remove(&a.resource);
                        removes += 1;
                        a.committed = false;
                        self.sticky_count -= 1;
                        self.retired_ids.push(id);
                    } else if !a.sticky {
                        a.sticky = true;
                        self.sticky_ids.push(id);
                    }
                }
                (true, true) => {}
            }
        }
        if scan_sticky {
            let mut i = 0;
            while i < self.sticky_ids.len() {
                let id = self.sticky_ids[i];
                let Some(a) = self.allocations[id as usize].as_mut() else {
                    self.sticky_ids.swap_remove(i);
                    continue;
                };
                if a.count != 0 {
                    // Re-used while still resident: leave committed, drop from sticky list.
                    a.sticky = false;
                    self.sticky_ids.swap_remove(i);
                } else if !a.committed {
                    a.sticky = false;
                    self.retired_ids.push(id);
                    self.sticky_ids.swap_remove(i);
                } else if should_remove(a.key, &a.resource) {
                    remove(&a.resource);
                    removes += 1;
                    a.committed = false;
                    a.sticky = false;
                    self.sticky_count -= 1;
                    self.retired_ids.push(id);
                    self.sticky_ids.swap_remove(i);
                } else {
                    i += 1;
                }
            }
        }
        (adds, removes)
    }

    /// The reconciled membership is published (or had no difference): the heap lets its retired
    /// non-committed objects and their views go, and returns them. Work submitted before may still
    /// read them (the caller keeps them until it has finished).
    pub fn finish_commit(&mut self) -> (Vec<R>, Vec<V>) {
        let mut gone = Vec::new();
        let mut retired = std::mem::take(&mut self.retired_ids);
        for id in retired.drain(..) {
            if self.allocations[id as usize].as_ref().is_some_and(|a| a.count == 0 && !a.committed) {
                gone.push(self.release(id));
            }
        }
        self.retired_ids = retired;
        debug_assert_eq!(self.retired, self.sticky_count);
        (gone, self.take_retired_views())
    }

    /// Drains views of overwritten or cleared entries whose refcount is still zero without
    /// reconciling allocations (views reused before commit stay owned in the slab).
    pub fn take_retired_views(&mut self) -> Vec<V> {
        let mut out = Vec::new();
        let mut retired = std::mem::take(&mut self.retired_view_ids);
        for id in retired.drain(..) {
            let Some(v) = self.view_entries[id as usize].as_mut() else { continue };
            v.retired_queued = false;
            if v.count == 0 {
                out.push(self.release_view(id));
            }
        }
        self.retired_view_ids = retired;
        debug_assert_eq!(self.retired_views_count, 0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::{reconcile, replace};
    use std::{collections::HashSet, rc::Rc};

    /// The old maps and the dense state under the same random writes: counts after every write,
    /// the adds and removes of every commit, and the committed membership.
    #[test]
    fn pages_made_counts_pages_with_an_entry() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(10 * PAGE, false);
        assert_eq!(dense.pages_made(), 0);
        dense.set(7 * PAGE + 3, Some(1), || Rc::new(1), None);
        assert_eq!(dense.pages_made(), 1);
    }

    #[test]
    fn random_sequences_match_old_maps_and_retain_through_commit() {
        use std::collections::HashMap;
        const SLOTS: usize = 8195;
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(SLOTS, true);
        let mut slots: Vec<Option<(usize, bool)>> = vec![None; SLOTS];
        let (mut counts, mut retired, mut membership) = (HashMap::new(), HashMap::new(), HashSet::new());
        // One object per key while the old maps hold it, as one Metal object has one address.
        let mut objects: HashMap<usize, Rc<usize>> = HashMap::new();
        let mut seed = 0x243f6a8885a308d3u64;
        let mut commits = 0;
        for n in 0..200_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Fewer slots than keys (both ends and across a page boundary), so allocations do
            // lose their last entry between commits.
            let i = match (seed >> 20) as usize % 14 { 12 => 0, 13 => SLOTS - 1, w => 4090 + w };
            let key = (!(seed >> 16).is_multiple_of(4)).then_some((seed >> 32) as usize % 23);
            let typed = key.is_some() && (seed >> 40).is_multiple_of(3);
            let resource = key.map(|k| objects.entry(k).or_insert_with(|| Rc::new(k)).clone());
            let (added, gone) = replace(&mut counts, slots[i].map(|(k, _)| k), key.zip(resource.as_ref()));
            let old_retired = gone.is_some();
            if let Some((id, r)) = gone { retired.insert(id, r); }
            let made = std::cell::Cell::new(false);
            let change = dense.set(i, key, || { made.set(true); resource.clone().expect("a key") }, typed.then(|| Rc::new(n)));
            assert_eq!((change.added, change.retired), (added, old_retired));
            if made.get() { assert!(added, "an object is taken only for an allocation the heap did not hold"); }
            slots[i] = key.map(|k| (k, typed));
            assert_eq!(dense.get(i).map(|(k, r, v)| (k, **r, v.is_some())), key.map(|k| (k, k, typed)));
            if n % 64 == 0 {
                assert_eq!(dense.counts().map(|(k, n, _)| (k, n)).collect::<HashMap<_, _>>(), counts.iter().map(|(&k, (n, _))| (k, *n)).collect());
                assert_eq!(dense.live(), counts.len());
                assert_eq!(dense.entries(), slots.iter().flatten().count());
                assert_eq!(dense.typed(), slots.iter().flatten().filter(|s| s.1).count());
                assert_eq!(dense.iter().map(|(i, k, _, v)| (i, (k, v.is_some()))).collect::<Vec<_>>(),
                    slots.iter().enumerate().filter_map(|(i, s)| s.map(|s| (i, s))).collect::<Vec<_>>());
            }
            // Every member, old and new, is owned until the commit that removes it.
            for id in &membership { assert!(counts.contains_key(id) || retired.contains_key(id)); }
            if n % 37 == 0 || n == 199_999 {
                let (mut adds, mut removes) = (HashSet::new(), HashSet::new());
                let before = dense.membership();
                dense.reconcile(
                    |r| { assert!(adds.insert(**r), "added twice"); assert!(!before.contains(&**r), "added a member"); },
                    |r| { assert!(removes.insert(**r), "removed twice"); assert!(before.contains(&**r), "removed a non-member"); },
                );
                assert!(adds.is_disjoint(&removes));
                let (mut old_adds, mut old_removes) = (HashSet::new(), HashSet::new());
                reconcile(&counts, &mut membership, &retired, |r| { old_adds.insert(**r); }, |r| { old_removes.insert(**r); });
                commits += usize::from(!old_removes.is_empty());
                assert_eq!((adds, removes), (old_adds, old_removes));
                assert_eq!(dense.membership(), membership);
                dense.finish_commit();
                retired.clear();
                assert_eq!((dense.retired(), dense.retired_views()), (0, 0));
                objects.retain(|k, _| counts.contains_key(k));
            }
        }
        assert!(commits > 100, "the sequence must exercise removals: {commits}");
    }

    #[test]
    fn retirement_readdition_recycling_and_same_pool_do_not_clone() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(8195, true);
        let resource = Rc::new(7);
        let weak = Rc::downgrade(&resource);
        dense.set(4096, Some(7), || resource.clone(), None);
        dense.set(8194, Some(7), || panic!("the heap already holds it"), None);
        dense.set(4096, Some(7), || panic!("same allocation"), None);
        assert!(dense.is_raw(4096, 7) && !dense.is_raw(4096, 8) && !dense.is_raw(0, 7));
        assert_eq!(Rc::strong_count(&resource), 2);
        assert_eq!(dense.reconcile(|_| {}, |_| unreachable!()), (1, 0));
        dense.finish_commit();
        drop(resource);
        dense.set(4096, None, || unreachable!(), None);
        assert_eq!(dense.set(8194, None, || unreachable!(), None), Change { added: false, retired: true, needs_add: false, was_committed: true, retired_dead: false });
        assert!(weak.upgrade().is_some(), "owned until the removal is committed");
        // Named again before the commit: the removal is cancelled, with the object the heap kept.
        assert_eq!(dense.set(0, Some(7), || panic!("retired allocation reused"), None), Change { added: true, retired: false, needs_add: false, was_committed: false, retired_dead: false });
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| unreachable!()), (0, 0));
        dense.finish_commit();
        dense.set(0, None, || unreachable!(), None);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| assert!(weak.upgrade().is_some())), (0, 1));
        assert!(weak.upgrade().is_some());
        dense.finish_commit();
        assert!(weak.upgrade().is_none());
        // The slab slot and the recent list do not resurrect the old key.
        dense.set(0, Some(8), || Rc::new(8), None);
        assert_eq!(dense.counts().map(|(k, n, _)| (k, n)).collect::<Vec<_>>(), [(8, 1)]);
        assert!(dense.get(8194).is_none());
    }

    #[test]
    fn views_wait_with_their_retired_allocation_and_no_set_releases_at_once() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(4, true);
        let (buffer, view) = (Rc::new(1), Rc::new(2));
        dense.set(0, Some(1), || buffer.clone(), Some(view.clone()));
        dense.set(1, Some(1), || unreachable!(), None);
        assert_eq!(dense.typed(), 1);
        // Another entry still names the buffer: the replaced view still waits for finish_commit.
        dense.set(0, Some(1), || unreachable!(), None);
        assert_eq!((Rc::strong_count(&view), dense.retired_views(), dense.typed()), (2, 1, 0));
        // Reusing the same view before commit cancels its retirement with no extra retain.
        dense.set(1, Some(1), || unreachable!(), Some(view.clone()));
        assert_eq!((Rc::strong_count(&view), dense.retired_views(), dense.typed()), (2, 0, 1));
        dense.set(0, None, || unreachable!(), None);
        dense.set(1, None, || unreachable!(), None);
        assert_eq!((dense.retired(), dense.retired_views(), Rc::strong_count(&view), Rc::strong_count(&buffer)), (1, 1, 2, 2));
        dense.reconcile(|_| unreachable!(), |_| unreachable!());
        dense.finish_commit();
        assert_eq!((Rc::strong_count(&view), Rc::strong_count(&buffer)), (1, 1));

        let mut unset = Dense::<Rc<usize>, Rc<usize>>::new(4, false);
        unset.set(0, Some(1), || buffer.clone(), Some(view.clone()));
        unset.set(0, None, || unreachable!(), None);
        assert_eq!((unset.retired(), unset.retired_views(), Rc::strong_count(&view), Rc::strong_count(&buffer)), (0, 0, 1, 1));
        unset.set(3, Some(1), || buffer.clone(), None);
        assert_eq!(unset.counts().count(), 1);
    }

    #[test]
    fn overwritten_or_cleared_view_waits_for_commit_even_when_allocation_stays_live() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(4, true);
        let (buffer, view1, view2) = (Rc::new(1), Rc::new(2), Rc::new(3));
        dense.set(0, Some(1), || buffer.clone(), Some(view1.clone()));
        dense.set(1, Some(1), || unreachable!(), None);
        assert_eq!(dense.reconcile(|_| {}, |_| unreachable!()), (1, 0));
        dense.finish_commit();
        assert_eq!(dense.typed(), 1);

        // Overwrite with a raw entry while slot 1 still holds allocation 1 (`!change.retired`),
        // and drain it through the views-only fast path without reconciling allocations.
        let change = dense.set(0, Some(1), || unreachable!(), None);
        assert!(!change.retired);
        assert_eq!(dense.retired_views(), 1);
        assert_eq!(Rc::strong_count(&view1), 2);
        let flushed = dense.take_retired_views();
        assert_eq!((flushed.len(), dense.retired_views(), Rc::strong_count(&view1)), (1, 0, 2));
        drop(flushed);
        assert_eq!(Rc::strong_count(&view1), 1);

        // Replace a typed view with another typed view, then clear it while slot 1 stays live.
        let change = dense.set(0, Some(1), || unreachable!(), Some(view2.clone()));
        assert!(!change.retired);
        let change = dense.set(0, None, || unreachable!(), None);
        assert!(!change.retired);
        assert_eq!(dense.retired_views(), 1);
        assert_eq!(Rc::strong_count(&view2), 2);

        dense.reconcile(|_| unreachable!(), |_| unreachable!());
        dense.finish_commit();
        assert_eq!((dense.retired_views(), Rc::strong_count(&view1), Rc::strong_count(&view2)), (0, 1, 1));
    }

    #[test]
    fn read_only_flags_track_live_entries() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(16, true);
        dense.set_entry(0, Some(1), || Rc::new(1), None, true);
        dense.set_entry(1, Some(2), || Rc::new(2), None, false);
        assert!(dense.is_read_only(0));
        assert!(!dense.is_read_only(1));

        assert_eq!(dense.reconcile(|_| {}, |_| {}), (2, 0));
        dense.finish_commit();

        dense.set_entry(0, None, || unreachable!(), None, false);
        dense.set_entry(1, None, || unreachable!(), None, false);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| {}), (0, 2));
        dense.finish_commit();
        assert_eq!(dense.retired(), 0);
    }

    #[test]
    fn sticky_reconcile_keeps_live_allocations_and_removes_only_evicted_or_swept() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(16, true);
        let live_tex = Rc::new(10);
        let dead_tex = Rc::new(20);
        let c1 = dense.set_entry(0, Some(10), || live_tex.clone(), None, true);
        let c2 = dense.set_entry(1, Some(20), || dead_tex.clone(), None, true);
        assert!(c1.needs_add && c2.needs_add);
        assert_eq!(dense.reconcile_sticky(|_| {}, |_| unreachable!(), false, |_, _| panic!("must not scan")), (2, 0));
        dense.finish_commit();
        assert_eq!(dense.sticky_retired(), 0);

        // Both drop 1 -> 0 on ring-heap overwrite.
        let r1 = dense.set_entry(0, None, || unreachable!(), None, false);
        let r2 = dense.set_entry(1, None, || unreachable!(), None, false);
        assert!(r1.retired && r1.was_committed);
        assert!(r2.retired && r2.was_committed);
        assert_eq!(dense.sticky_retired(), 2);

        // Reconcile while only key 20 is evicted (dead): key 10 stays sticky-resident!
        let mut removed = Vec::new();
        let (adds, removes) = dense.reconcile_sticky(
            |_| unreachable!(),
            |r| removed.push(**r),
            true,
            |key, _| key == 20,
        );
        assert_eq!((adds, removes), (0, 1));
        assert_eq!(removed, [20]);
        let (gone, _) = dense.finish_commit();
        assert_eq!(gone.len(), 1);
        assert_eq!(*gone[0], 20);
        assert_eq!(dense.sticky_retired(), 1);
        assert_eq!(dense.membership(), HashSet::from([10]));

        // Ring heap re-binds key 10: zero clone, zero needs_add, zero commit!
        let readd = dense.set_entry(2, Some(10), || panic!("still owned by sticky dense"), None, true);
        assert!(readd.added && !readd.needs_add);
        assert_eq!(dense.sticky_retired(), 0);
        assert_eq!(dense.reconcile_sticky(|_| unreachable!(), |_| unreachable!(), true, |_, _| true), (0, 0));
        dense.finish_commit();
        assert_eq!(dense.membership(), HashSet::from([10]));

        // Clear key 10 again and sweep it via eager reconcile.
        dense.set_entry(2, None, || unreachable!(), None, false);
        assert_eq!(dense.sticky_retired(), 1);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| {}), (0, 1));
        let (gone, _) = dense.finish_commit();
        assert_eq!(gone.len(), 1);
        assert_eq!(dense.sticky_retired(), 0);
        assert!(dense.membership().is_empty());
    }

    #[test]
    fn deferred_dead_sticky_removal_retires_uncommitted_without_set_commit() {
        let mut dense: Dense<Rc<usize>, Rc<usize>> = Dense::new(4, true);
        // Commit key 10, then retire it into sticky_ids.
        dense.set_entry(0, Some(10), || Rc::new(10), None, false);
        assert!(dense.has_pending_adds());
        assert_eq!(dense.reconcile_sticky(|_| {}, |_| unreachable!(), false, |_, _| panic!("must not scan")), (1, 0));
        dense.finish_commit();
        assert!(!dense.has_pending_adds());
        dense.set_entry(0, None, || unreachable!(), None, false);
        assert_eq!(dense.sticky_retired(), 1);

        // Uncommitted transient key 20 goes 0 -> 1 -> 0 while dead key 10 is sticky:
        // has_pending_adds() is false, so deferring dead removal yields (0, 0) (no set.commit / drain)
        // while still retiring transient key 20 cleanly without scanning sticky_ids.
        dense.set_entry(1, Some(20), || Rc::new(20), None, false);
        assert!(dense.has_pending_adds());
        dense.set_entry(1, None, || unreachable!(), None, false);
        assert!(!dense.has_pending_adds());
        let mut scanned = 0usize;
        assert_eq!(
            dense.reconcile_sticky(|_| unreachable!(), |_| unreachable!(), false, |_, _| {
                scanned += 1;
                true
            }),
            (0, 0)
        );
        assert_eq!(scanned, 0, "scan_sticky=false must not visit sticky_ids");
        let (gone, _) = dense.finish_commit();
        assert_eq!(gone.len(), 1);
        assert_eq!(*gone[0], 20);
        assert_eq!(dense.sticky_retired(), 1);
        assert_eq!(dense.membership(), HashSet::from([10]));

        // Adding key 30 with scan_sticky=false stays O(dirty_ids) and never touches sticky_ids.
        dense.set_entry(2, Some(30), || Rc::new(30), None, false);
        let mut added = Vec::new();
        assert_eq!(
            dense.reconcile_sticky(|r| added.push(**r), |_| unreachable!(), false, |_, _| {
                scanned += 1;
                true
            }),
            (1, 0)
        );
        assert_eq!(added, [30]);
        assert_eq!(scanned, 0, "add-only reconcile with scan_sticky=false must skip sticky_ids");
        dense.finish_commit();
        assert_eq!(dense.sticky_retired(), 1);

        // Once idle, dead sticky key 10 is reclaimed cleanly in one batch.
        assert_eq!(dense.reconcile_sticky(|_| unreachable!(), |_| {}, true, |k, _| k == 10), (0, 1));
        let (gone, _) = dense.finish_commit();
        assert_eq!(gone.len(), 1);
        assert_eq!(*gone[0], 10);
        assert_eq!(dense.sticky_retired(), 0);
    }

    #[test]
    fn write_entry_fused_interns_views_without_recloning_or_retiring_hot_ring_views() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(8, true);
        let buf = Rc::new(10);
        let v1 = Rc::new(100);
        let v2 = Rc::new(200);
        let mut v1_clones = 0usize;
        let mut v2_clones = 0usize;

        let r0 = dense.write_entry_fused(
            0, Some(10), Some(v1.view_key()), || false, || {},
            || buf.clone(), || { v1_clones += 1; v1.clone() }, false,
        ).unwrap();
        assert!(!r0.2);
        let r1 = dense.write_entry_fused(
            1, Some(10), Some(v2.view_key()), || false, || {},
            || unreachable!(), || { v2_clones += 1; v2.clone() }, false,
        ).unwrap();
        assert!(!r1.2);
        assert_eq!((v1_clones, v2_clones, dense.typed(), dense.retired_views()), (1, 1, 2, 0));

        // Copy v1 to slot 2, overwrite slot 0 with v2 -> ZERO new clones and ZERO retired views!
        let r2 = dense.write_entry_fused(
            2, Some(10), Some(v1.view_key()), || false, || {},
            || unreachable!(), || panic!("already interned v1 must not re-clone"), false,
        ).unwrap();
        assert!(!r2.2);
        let r3 = dense.write_entry_fused(
            0, Some(10), Some(v2.view_key()), || false, || {},
            || unreachable!(), || panic!("already interned v2 must not re-clone"), false,
        ).unwrap();
        assert!(!r3.2, "v1 is still live in slot 2 so nothing retired");
        assert_eq!((Rc::strong_count(&v1), Rc::strong_count(&v2), dense.retired_views()), (2, 2, 0));

        // Overwrite slot 2 with raw -> v1 drops to 0 and retires (view_retired == true).
        let r4 = dense.write_entry_fused(
            2, Some(10), None, || false, || {},
            || unreachable!(), || unreachable!(), false,
        ).unwrap();
        assert!(r4.2);
        assert_eq!(dense.retired_views(), 1);
        // Reuse v1 in slot 3 before commit -> cancels retirement without re-cloning!
        let r5 = dense.write_entry_fused(
            3, Some(10), Some(v1.view_key()), || false, || {},
            || unreachable!(), || panic!("retired-but-retained v1 must reuse slab entry"), false,
        ).unwrap();
        assert!(!r5.2);
        assert_eq!(dense.retired_views(), 0);
        assert!(dense.take_retired_views().is_empty());
    }

    #[test]
    fn direct_cache_hit_invalidates_on_release_and_reuses() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(8, false);
        let r1 = Rc::new(100);
        let c = dense.set(0, Some(0x1000), || r1.clone(), None);
        assert!(c.added);
        // Second slot naming the same key must hit the direct cache / slab (no re-make).
        dense.set(1, Some(0x1000), || panic!("direct/slab must hit"), None);
        let slot = direct_slot(0x1000);
        assert_eq!(dense.direct[slot].0, 0x1000);
        assert_ne!(dense.direct[slot].1, 0);

        // Drop both entries: keep_retired=false releases immediately and must clear the cache slot.
        dense.set(0, None, || unreachable!(), None);
        dense.set(1, None, || unreachable!(), None);
        assert_eq!(dense.direct[slot], (0, 0));
        assert!(dense.get(0).is_none());

        // Reuse the same key with a new object: must allocate fresh, not return a stale id.
        let r2 = Rc::new(200);
        dense.set(0, Some(0x1000), || r2.clone(), None);
        assert_eq!(dense.get(0).map(|(_, r, _)| **r), Some(200));
        assert_eq!(dense.direct[slot].0, 0x1000);
        assert_ne!(dense.direct[slot].1, 0);
        dense.set(1, Some(0x1000), || panic!("reused key must hit refreshed cache"), None);
        assert_eq!(dense.get(1).map(|(_, r, _)| **r), Some(200));

        // Same for views: intern, release, reuse must not hand back a freed view id.
        let v1 = Rc::new(1);
        dense.set(2, Some(0x2000), || Rc::new(1), Some(v1.clone()));
        let vslot = direct_slot(v1.view_key());
        assert_ne!(dense.view_direct[vslot].1, 0);
        dense.set(2, None, || unreachable!(), None);
        assert_eq!(dense.view_direct[vslot], (0, 0));
        let v2 = Rc::new(2);
        dense.set(2, Some(0x2000), || Rc::new(2), Some(v2.clone()));
        assert_eq!(dense.get(2).map(|(_, _, v)| v.map(|v| **v)), Some(Some(2)));
    }

    #[test]
    fn direct_cache_2048_and_steady_state_ring_rewrites_preserve_residency() {
        const PERSISTENT: usize = 1500;
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(PERSISTENT + 256, true);
        let resources: Vec<Rc<usize>> = (1..=PERSISTENT).map(Rc::new).collect();
        for (i, r) in resources.iter().enumerate() {
            let key = (i + 1) * 64;
            let c = dense.set_entry(i, Some(key), || r.clone(), None, true);
            assert!(c.added && c.needs_add);
        }
        assert_eq!(dense.reconcile(|_| {}, |_| unreachable!()), (PERSISTENT as u64, 0));
        dense.finish_commit();

        // Populate a ring slot once (transitions key 64 count 1 -> 2), then rotate across all 1500
        // persistent allocations via write_entry_fused: every rewrite stays on the steady-state
        // path with zero residency changes and exact entry/live counts.
        let ring_slot = PERSISTENT + 7;
        let first = dense
            .write_entry_fused(
                ring_slot,
                Some(64),
                None,
                || false,
                || {},
                || panic!("already resident"),
                || unreachable!(),
                true,
            )
            .expect("initial ring write");
        assert_eq!(first, (Change::default(), true, false));
        for i in 1..PERSISTENT {
            let key = (i + 1) * 64;
            let res = dense
                .write_entry_fused(
                    ring_slot,
                    Some(key),
                    None,
                    || false,
                    || {},
                    || panic!("already resident"),
                    || unreachable!(),
                    true,
                )
                .expect("ring rewrite");
            assert_eq!(res, (Change::default(), false, false));
        }
        assert_eq!(dense.entries(), PERSISTENT + 1);
        assert_eq!(dense.live(), PERSISTENT);
        assert_eq!(dense.retired(), 0);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| unreachable!()), (0, 0));
    }

    #[test]
    fn live_views_per_alloc_tracks_add_refcount_swap_remove_and_multi_owner_fail_closed() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(32, true);
        let r_raw = Rc::new(1);
        let r_pool_a = Rc::new(2);
        let r_pool_b = Rc::new(3);
        let v_a1 = Rc::new(101);
        let v_a2 = Rc::new(102);
        let v_b1 = Rc::new(201);

        let snapshot = |d: &Dense<Rc<usize>, Rc<usize>>| -> Vec<(usize, bool, Vec<usize>)> {
            let mut out = Vec::new();
            d.for_each_alloc_with_views(|key, _, overflow, views| {
                let mut vs = Vec::new();
                views.for_each(|_, v| {
                    vs.push(**v);
                    true
                });
                vs.sort_unstable();
                out.push((key, overflow, vs));
                true
            });
            out.sort_by_key(|&(k, _, _)| k);
            out
        };

        // Raw-only buffers are never added to allocs_with_views.
        dense.set(0, Some(10), || r_raw.clone(), None);
        assert!(snapshot(&dense).is_empty());

        // Add two views on pool A (with v_a1 referenced by 2 slots) and one view on pool B.
        dense.set(1, Some(20), || r_pool_a.clone(), Some(v_a1.clone()));
        dense.set(2, Some(20), || unreachable!(), Some(v_a1.clone()));
        dense.set(3, Some(20), || unreachable!(), Some(v_a2.clone()));
        dense.set(4, Some(30), || r_pool_b.clone(), Some(v_b1.clone()));
        assert_eq!(
            snapshot(&dense),
            vec![(20, false, vec![101, 102]), (30, false, vec![201])]
        );

        // Clearing one of two slots for v_a1 keeps v_a1 live!
        dense.set(1, Some(20), || unreachable!(), None);
        assert_eq!(
            snapshot(&dense),
            vec![(20, false, vec![101, 102]), (30, false, vec![201])]
        );

        // Clearing the second slot for v_a1 removes v_a1 via swap_remove while keeping v_a2 valid!
        dense.set(2, None, || unreachable!(), None);
        assert_eq!(
            snapshot(&dense),
            vec![(20, false, vec![102]), (30, false, vec![201])]
        );

        // Clearing v_a2 empties pool A and removes it from allocs_with_views via swap_remove.
        dense.set(3, None, || unreachable!(), None);
        assert_eq!(snapshot(&dense), vec![(30, false, vec![201])]);

        // Clearing v_b1 empties allocs_with_views completely.
        dense.set(4, None, || unreachable!(), None);
        assert!(snapshot(&dense).is_empty());

        // Multi-owner synthetic reuse of one view across two allocations marks overflow (fail-closed).
        let shared = Rc::new(999);
        dense.set(5, Some(20), || r_pool_a.clone(), Some(shared.clone()));
        dense.set(6, Some(30), || r_pool_b.clone(), Some(shared.clone()));
        let snap = snapshot(&dense);
        assert_eq!(snap.len(), 2);
        assert!(snap.iter().all(|&(_, overflow, _)| overflow));
    }

    #[test]
    fn write_entry_fused_skips_words_equal_when_id_view_or_ro_differs_and_short_circuits_when_identical() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(16, true);
        let r1 = Rc::new(1);
        let r2 = Rc::new(2);
        let v1 = Rc::new(10);
        let v2 = Rc::new(20);
        let mut eq_calls = 0usize;
        let mut writes = 0usize;

        // Fresh empty slot -> Some(1): old_id != new_id must NOT invoke words_equal.
        assert!(dense
            .write_entry_fused(
                0,
                Some(1),
                None,
                || { eq_calls += 1; true },
                || { writes += 1; },
                || r1.clone(),
                || unreachable!(),
                false,
            )
            .is_some());
        assert_eq!((eq_calls, writes), (0, 1));

        // Identical (id, view, ro, words) -> invokes words_equal once and short-circuits without write.
        assert!(dense
            .write_entry_fused(
                0,
                Some(1),
                None,
                || { eq_calls += 1; true },
                || { writes += 1; },
                || unreachable!(),
                || unreachable!(),
                false,
            )
            .is_none());
        assert_eq!((eq_calls, writes), (1, 1));

        // Same (id, view) but read_only flipped -> must NOT invoke words_equal, updates ro flag.
        let (_, ro_changed, _) = dense
            .write_entry_fused(
                0,
                Some(1),
                None,
                || { eq_calls += 1; true },
                || { writes += 1; },
                || unreachable!(),
                || unreachable!(),
                true,
            )
            .expect("ro flip must write");
        assert!(ro_changed);
        assert!(dense.is_read_only(0));
        assert_eq!((eq_calls, writes), (1, 2));

        // Same id, different view -> must NOT invoke words_equal.
        assert!(dense
            .write_entry_fused(
                0,
                Some(1),
                Some(v1.view_key()),
                || { eq_calls += 1; true },
                || { writes += 1; },
                || unreachable!(),
                || v1.clone(),
                true,
            )
            .is_some());
        assert_eq!((eq_calls, writes), (1, 3));

        // Different view v1 -> v2 -> must NOT invoke words_equal.
        assert!(dense
            .write_entry_fused(
                0,
                Some(1),
                Some(v2.view_key()),
                || { eq_calls += 1; true },
                || { writes += 1; },
                || unreachable!(),
                || v2.clone(),
                true,
            )
            .is_some());
        assert_eq!((eq_calls, writes), (1, 4));

        // Different allocation id 1 -> 2 -> must NOT invoke words_equal.
        assert!(dense
            .write_entry_fused(
                0,
                Some(2),
                None,
                || { eq_calls += 1; true },
                || { writes += 1; },
                || r2.clone(),
                || unreachable!(),
                false,
            )
            .is_some());
        assert_eq!((eq_calls, writes), (1, 5));
    }

    #[test]
    fn write_entry_blind_preserves_residency_ro_and_same_slot_parity() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(8, true);
        let r1 = Rc::new(1);
        let r2 = Rc::new(2);
        let v1 = Rc::new(100);
        let mut writes = 0usize;

        let (c0, ro0, vr0, same0) = dense.write_entry_blind(
            0, Some(1), None, || { writes += 1; }, || r1.clone(), || unreachable!(), false,
        );
        assert!(c0.added && c0.needs_add && !ro0 && !vr0 && !same0);
        // Same allocation & no view -> same_slot == true, zero residency change.
        let (c1, ro1, vr1, same1) = dense.write_entry_blind(
            0, Some(1), None, || { writes += 1; }, || panic!("already held"), || unreachable!(), false,
        );
        assert_eq!((c1, ro1, vr1, same1), (Change::default(), false, false, true));
        // Attach a view on the same allocation -> same_slot == false, typed == 1.
        let (c2, ro2, vr2, same2) = dense.write_entry_blind(
            0, Some(1), Some(v1.view_key()), || { writes += 1; }, || unreachable!(), || v1.clone(), true,
        );
        assert_eq!((c2, ro2, vr2, same2, dense.typed()), (Change::default(), true, false, false, 1));
        // Switch allocation to r2 (raw, writable) -> r1 retires, v1 retires, ro_changed == true.
        let (c3, ro3, vr3, same3) = dense.write_entry_blind(
            0, Some(2), None, || { writes += 1; }, || r2.clone(), || unreachable!(), false,
        );
        assert!(c3.added && c3.retired && ro3 && vr3 && !same3);
        assert_eq!((writes, dense.live(), dense.retired(), dense.retired_views(), dense.typed()), (4, 1, 1, 1, 0));
    }
}
