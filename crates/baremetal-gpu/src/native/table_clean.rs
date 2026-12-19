//! Clean tables are valid only while preparing one submission. Plain title stores have no
//! notification; the next submission must read the records again, even with unchanged epochs.
//! Entries found clean are kept as ranges, so a table overlapping earlier ones reads only the rest.
use baremetal_core::fast_hash::{HashMap, HashSet};
use std::{cell::{Cell, Ref, RefCell, RefMut}, collections::{hash_map::Entry, BTreeMap}, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dependencies {
    pub memory: u64,
    pub resources: u64,
    pub spans: u64,
}

/// Cross-execute 64-slot (`2 KiB`) header digest for incremental `remirror` without `mprotect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockDigest {
    pub hash: u64,
    pub deps: Dependencies,
    pub dirty: bool,
}

impl Default for BlockDigest {
    fn default() -> Self {
        Self {
            hash: 0,
            deps: Dependencies { memory: 0, resources: 0, spans: 0 },
            dirty: true,
        }
    }
}

struct BlockDigestTable {
    blocks: Vec<BlockDigest>,
    mem_dep_floor: u64,
}

#[inline(always)]
fn is_direct_guest_slot(lo: u64, chk: u32, view_tag: u32) -> bool {
    let tag = lo as u32;
    if tag != view_tag {
        return false;
    }
    if chk != 0 {
        return true;
    }
    let idx = (lo >> 32) as u32;
    idx == crate::descriptor::DIRECT_GUEST_INDEX
        || idx == crate::descriptor::DIRECT_GUEST_UAV_INDEX
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_crc() -> bool {
    #[cfg(target_feature = "crc")]
    {
        true
    }
    #[cfg(not(target_feature = "crc"))]
    {
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        static CRC: AtomicU8 = AtomicU8::new(0);
        match CRC.load(Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let ok = std::arch::is_aarch64_feature_detected!("crc");
                CRC.store(if ok { 1 } else { 2 }, Relaxed);
                ok
            }
        }
    }
}

const SEED_C0: u32 = 0x0000_0000;
const SEED_C1: u32 = 0x9e37_79b9;
const SEED_D0: u32 = 0x85eb_ca6b;
const SEED_D1: u32 = 0xc2b2_ae35;
const FX_SEED0: u64 = 0x243f_6a88_85a3_08d3;
const FX_SEED1: u64 = 0x9e37_79b9_7f4a_7c15;
const FX_MUL: u64 = 0x517c_c1b7_2722_0a95;

#[inline(always)]
fn fx_fold(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(FX_MUL)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
#[inline]
unsafe fn hash_block_64_crc(base: *const u8, view_tag: u32) -> Option<u64> {
    use std::arch::aarch64::{__crc32cd, __crc32cw, __crc32d, __crc32w};
    let (mut c0, mut c1) = (SEED_C0, SEED_C1);
    let (mut d0, mut d1) = (SEED_D0, SEED_D1);
    let aligned8 = (base as usize) & 7 == 0;
    for pair in 0..32usize {
        let p0 = unsafe { base.add(pair * 64) };
        let p1 = unsafe { base.add(pair * 64 + 32) };
        let (lo0, hi_chk0, lo1, hi_chk1) = if aligned8 {
            // SAFETY: caller guarantees `base..base+2048` is readable and 8-byte aligned.
            unsafe {
                (
                    u64::from_le(p0.cast::<u64>().read_volatile()),
                    u64::from_le(p0.add(8).cast::<u64>().read_volatile()),
                    u64::from_le(p1.cast::<u64>().read_volatile()),
                    u64::from_le(p1.add(8).cast::<u64>().read_volatile()),
                )
            }
        } else {
            // SAFETY: caller guarantees `base..base+2048` is readable; `[u8; 8]` has align 1.
            unsafe {
                (
                    u64::from_le_bytes(p0.cast::<[u8; 8]>().read_volatile()),
                    u64::from_le_bytes(p0.add(8).cast::<[u8; 8]>().read_volatile()),
                    u64::from_le_bytes(p1.cast::<[u8; 8]>().read_volatile()),
                    u64::from_le_bytes(p1.add(8).cast::<[u8; 8]>().read_volatile()),
                )
            }
        };
        let hi0 = hi_chk0 as u32;
        let chk0 = (hi_chk0 >> 32) as u32;
        let hi1 = hi_chk1 as u32;
        let chk1 = (hi_chk1 >> 32) as u32;
        if is_direct_guest_slot(lo0, chk0, view_tag) || is_direct_guest_slot(lo1, chk1, view_tag) {
            return None;
        }
        c0 = __crc32cd(c0, lo0);
        c1 = __crc32d(c1, lo0);
        c0 = __crc32cw(c0, hi0);
        c1 = __crc32w(c1, hi0);

        d0 = __crc32cd(d0, lo1);
        d1 = __crc32d(d1, lo1);
        d0 = __crc32cw(d0, hi1);
        d1 = __crc32w(d1, hi1);
    }
    c0 = __crc32cw(c0, d0);
    c1 = __crc32w(c1, d1);
    Some((u64::from(c1) << 32) | u64::from(c0))
}

unsafe fn hash_block_64_fx(base: *const u8, view_tag: u32) -> Option<u64> {
    let (mut h0, mut h1) = (FX_SEED0, FX_SEED1);
    let aligned8 = (base as usize) & 7 == 0;
    for pair in 0..32usize {
        let p0 = unsafe { base.add(pair * 64) };
        let p1 = unsafe { base.add(pair * 64 + 32) };
        let (lo0, hi_chk0, lo1, hi_chk1) = if aligned8 {
            unsafe {
                (
                    u64::from_le(p0.cast::<u64>().read_volatile()),
                    u64::from_le(p0.add(8).cast::<u64>().read_volatile()),
                    u64::from_le(p1.cast::<u64>().read_volatile()),
                    u64::from_le(p1.add(8).cast::<u64>().read_volatile()),
                )
            }
        } else {
            unsafe {
                (
                    u64::from_le_bytes(p0.cast::<[u8; 8]>().read_volatile()),
                    u64::from_le_bytes(p0.add(8).cast::<[u8; 8]>().read_volatile()),
                    u64::from_le_bytes(p1.cast::<[u8; 8]>().read_volatile()),
                    u64::from_le_bytes(p1.add(8).cast::<[u8; 8]>().read_volatile()),
                )
            }
        };
        let hi0 = hi_chk0 as u32;
        let chk0 = (hi_chk0 >> 32) as u32;
        let hi1 = hi_chk1 as u32;
        let chk1 = (hi_chk1 >> 32) as u32;
        if is_direct_guest_slot(lo0, chk0, view_tag) || is_direct_guest_slot(lo1, chk1, view_tag) {
            return None;
        }
        h0 = fx_fold(fx_fold(h0, lo0), u64::from(hi0));
        h1 = fx_fold(fx_fold(h1, lo1), u64::from(hi1));
    }
    Some(fx_fold(h0, h1))
}

/// Computes the 64-bit digest over bytes `0..12` of 64 consecutive 32-byte descriptor slots
/// starting at `base`. Returns `None` if any slot is a direct-guest descriptor.
///
/// # Safety
/// Caller guarantees `base..base + 64 * 32` is mapped readable.
#[inline]
pub(super) unsafe fn hash_block_64(base: *const u8, view_tag: u32) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    if has_crc() {
        // SAFETY: caller guarantees readability; `has_crc()` confirmed ARMv8 CRC32.
        return unsafe { hash_block_64_crc(base, view_tag) };
    }
    // SAFETY: caller guarantees readability.
    unsafe { hash_block_64_fx(base, view_tag) }
}

/// Incremental 64-slot block digest accumulator matching [`hash_block_64`] bit-for-bit, so
/// `classify_changes_tiled_guest_with` hashes the exact 64 `head` values it already volatile-read.
#[derive(Clone, Copy)]
pub(super) struct BlockDigestAcc {
    c0: u32,
    c1: u32,
    d0: u32,
    d1: u32,
    h0: u64,
    h1: u64,
    use_crc: bool,
    odd: bool,
    ok: bool,
}

impl BlockDigestAcc {
    #[inline]
    pub(super) fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        let use_crc = has_crc();
        #[cfg(not(target_arch = "aarch64"))]
        let use_crc = false;
        Self {
            c0: SEED_C0,
            c1: SEED_C1,
            d0: SEED_D0,
            d1: SEED_D1,
            h0: FX_SEED0,
            h1: FX_SEED1,
            use_crc,
            odd: false,
            ok: true,
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "crc")]
    #[inline]
    unsafe fn fold_crc(a: &mut u32, b: &mut u32, lo: u64, hi: u32) {
        use std::arch::aarch64::{__crc32cd, __crc32cw, __crc32d, __crc32w};
        *a = __crc32cd(*a, lo);
        *b = __crc32d(*b, lo);
        *a = __crc32cw(*a, hi);
        *b = __crc32w(*b, hi);
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "crc")]
    #[inline]
    unsafe fn finish_crc(c0: u32, c1: u32, d0: u32, d1: u32) -> u64 {
        use std::arch::aarch64::{__crc32cw, __crc32w};
        let lo = __crc32cw(c0, d0);
        let hi = __crc32w(c1, d1);
        (u64::from(hi) << 32) | u64::from(lo)
    }

    #[inline(always)]
    pub(super) fn push_head(&mut self, head: &[u8; 16], view_tag: u32) {
        if !self.ok {
            return;
        }
        let lo = u64::from_le_bytes(head[0..8].try_into().expect("8 bytes"));
        let hi = u32::from_le_bytes(head[8..12].try_into().expect("4 bytes"));
        let chk = u32::from_le_bytes(head[12..16].try_into().expect("4 bytes"));
        if is_direct_guest_slot(lo, chk, view_tag) {
            self.ok = false;
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_crc {
            if !self.odd {
                // SAFETY: `self.use_crc` confirmed ARMv8 CRC32 support.
                unsafe { Self::fold_crc(&mut self.c0, &mut self.c1, lo, hi) };
            } else {
                // SAFETY: `self.use_crc` confirmed ARMv8 CRC32 support.
                unsafe { Self::fold_crc(&mut self.d0, &mut self.d1, lo, hi) };
            }
            self.odd = !self.odd;
            return;
        }
        if !self.odd {
            self.h0 = fx_fold(fx_fold(self.h0, lo), u64::from(hi));
        } else {
            self.h1 = fx_fold(fx_fold(self.h1, lo), u64::from(hi));
        }
        self.odd = !self.odd;
    }

    #[inline]
    pub(super) fn finish(self) -> Option<u64> {
        if !self.ok {
            return None;
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_crc {
            // SAFETY: `self.use_crc` confirmed ARMv8 CRC32 support.
            return Some(unsafe { Self::finish_crc(self.c0, self.c1, self.d0, self.d1) });
        }
        Some(fx_fold(self.h0, self.h1))
    }
}

/// Computes the 64-slot block digest directly from 64 L1D-loaded 16-byte headers.
#[inline]
pub(super) fn hash_heads_64(heads: &[std::mem::MaybeUninit<[u8; 16]>], view_tag: u32) -> Option<u64> {
    debug_assert_eq!(heads.len(), 64);
    let mut acc = BlockDigestAcc::new();
    for slot in heads {
        // SAFETY: caller initialized all 64 slots in `heads`.
        let head = unsafe { slot.assume_init_ref() };
        acc.push_head(head, view_tag);
        if !acc.ok {
            return None;
        }
    }
    acc.finish()
}

pub(super) type Table = (u64, *const (), usize, usize); // title address, heap identity, first, end

type Heap = (u64, *const ());

/// The entries of one heap found clean under one set of dependencies: disjoint, merged ranges
/// `start -> end`. A mark under other dependencies replaces them (older marks are only dropped).
#[derive(Default)]
struct Clean {
    dependencies: Option<Dependencies>,
    ranges: BTreeMap<usize, usize>,
    written: Option<HashMap<(usize, usize), Written>>,
}

#[derive(Default)]
pub(super) struct Written {
    pub records: Vec<[u8; 12]>,
    pub keys: Vec<usize>,
    pub written_epoch: u64,
}

#[derive(Default)]
pub(super) struct CleanTables {
    active: Cell<bool>,
    entries: RefCell<HashMap<Heap, Clean>>,
    /// O(1) exact-table hit set for `(addr, heap_id, first, end)` under `seen_deps` (bypasses BTreeMap).
    seen: RefCell<HashSet<(u64, usize, usize, usize)>>,
    seen_deps: Cell<Option<Dependencies>>,
    /// Tables the ordered (batched) path read only in part: the slots it still has to settle.
    partial: RefCell<HashMap<Table, (Dependencies, Range<usize>)>>,
    scratch: RefCell<Vec<(usize, usize)>>,
    touching: RefCell<Vec<usize>>,
    invalidations: Cell<u64>,
    /// Emptied `written` maps recycled across submissions (HashMap capacity retained).
    written_maps: RefCell<Vec<HashMap<(usize, usize), Written>>>,
    /// Cleared `Written` values recycled across submissions (Vec capacity retained).
    written_vals: RefCell<Vec<Written>>,
    /// Cross-execute 64-slot header digests per readable resource heap `(addr, id)`.
    /// Unlike `entries`/`seen`/`partial`, these persist across `begin()`/`Drop` scopes and are
    /// invalidated per-block by `invalidate()` and `Entries::block_dirty`.
    block_digests: RefCell<HashMap<Heap, BlockDigestTable>>,
    /// Scanned-block digest candidates pooled across `batch_tables_guest` calls.
    pending_digests: RefCell<Vec<(usize, u64)>>,
    #[cfg(test)]
    block_digest_hits: Cell<u64>,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.recycle_entries();
        self.0.seen.borrow_mut().clear();
        self.0.seen_deps.set(None);
        self.0.partial.borrow_mut().clear();
    }
}

impl CleanTables {
    pub fn begin(&self, enabled: bool) -> Preparation<'_> {
        self.recycle_entries();
        self.seen.borrow_mut().clear();
        self.seen_deps.set(None);
        self.partial.borrow_mut().clear();
        self.active.set(enabled);
        Preparation(self)
    }

    /// Drain heap entries into the written pools so Vec/HashMap capacity survives submissions.
    fn recycle_entries(&self) {
        let mut entries = self.entries.borrow_mut();
        let mut maps = self.written_maps.borrow_mut();
        let mut vals = self.written_vals.borrow_mut();
        for (_, mut clean) in entries.drain() {
            if let Some(mut map) = clean.written.take() {
                for (_, mut w) in map.drain() {
                    w.records.clear();
                    w.keys.clear();
                    w.written_epoch = 0;
                    vals.push(w);
                }
                maps.push(map);
            }
        }
    }

    fn take_written_map(&self) -> HashMap<(usize, usize), Written> {
        self.written_maps.borrow_mut().pop().unwrap_or_default()
    }

    fn take_written_val(&self) -> Written {
        self.written_vals.borrow_mut().pop().unwrap_or_default()
    }

    #[cfg(test)]
    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        self.gaps(table, dependencies).is_empty()
    }

    /// Zero-allocation read-only check: `table` is wholly covered under matching `dependencies`.
    /// Same answer as `gaps(...).is_empty()` without popping, allocating, or recycling a `Vec`.
    pub(super) fn is_clean(&self, (addr, id, first, end): Table, dependencies: Dependencies) -> bool {
        if first >= end {
            return true;
        }
        if self.active.get()
            && self.seen_deps.get() == Some(dependencies)
            && self.seen.borrow().contains(&(addr, id as usize, first, end))
        {
            return true;
        }
        let entries = self.entries.borrow();
        let Some(clean) = entries
            .get(&(addr, id))
            .filter(|c| self.active.get() && c.dependencies == Some(dependencies))
        else {
            return false;
        };
        let before = clean.ranges.range(..=first).next_back().map(|(&a, &b)| (a, b));
        if before.is_some_and(|(_, b)| b >= end) {
            return true;
        }
        let mut from = first;
        for (a, b) in before
            .into_iter()
            .chain(clean.ranges.range(first + 1..end).map(|(&a, &b)| (a, b)))
        {
            if from >= end {
                break;
            }
            if a > from {
                return false;
            }
            from = from.max(b);
        }
        from >= end
    }

    /// The parts of `table` not known clean under `dependencies`, in order. Give the vector back
    /// to [`Self::recycle`] when done.
    pub fn gaps(&self, (addr, id, first, end): Table, dependencies: Dependencies) -> Vec<(usize, usize)> {
        if first >= end {
            return Vec::new();
        }
        if self.active.get()
            && self.seen_deps.get() == Some(dependencies)
            && self.seen.borrow().contains(&(addr, id as usize, first, end))
        {
            return Vec::new();
        }
        let entries = self.entries.borrow();
        let clean = entries.get(&(addr, id)).filter(|c| self.active.get() && c.dependencies == Some(dependencies));
        let Some(clean) = clean else {
            let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
            gaps.clear();
            gaps.push((first, end));
            return gaps;
        };
        let before = clean.ranges.range(..=first).next_back().map(|(&a, &b)| (a, b));
        if before.is_some_and(|(_, b)| b >= end) {
            return Vec::new();
        }
        let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
        gaps.clear();
        let mut from = first;
        // The range starting at or before `first` may reach into the table; then those after it.
        for (a, b) in before.into_iter().chain(clean.ranges.range(first + 1..end).map(|(&a, &b)| (a, b))) {
            if from >= end {
                break;
            }
            if a > from {
                gaps.push((from, a.min(end)));
            }
            from = from.max(b);
        }
        if from < end {
            gaps.push((from, end));
        }
        gaps
    }

    pub fn recycle(&self, gaps: Vec<(usize, usize)>) {
        if gaps.capacity() != 0 {
            *self.scratch.borrow_mut() = gaps;
        }
    }

    pub fn mark(&self, (addr, id, first, end): Table, dependencies: Dependencies) {
        if !self.active.get() || first >= end {
            return;
        }
        self.partial.borrow_mut().remove(&(addr, id, first, end));
        let mut entries = self.entries.borrow_mut();
        let clean = entries.entry((addr, id)).or_default();
        if clean.dependencies != Some(dependencies) {
            clean.ranges.clear();
            if let Some(mut map) = clean.written.take() {
                let mut vals = self.written_vals.borrow_mut();
                for (_, mut w) in map.drain() {
                    w.records.clear();
                    w.keys.clear();
                    w.written_epoch = 0;
                    vals.push(w);
                }
                self.written_maps.borrow_mut().push(map);
            }
            clean.dependencies = Some(dependencies);
        }
        let (mut a, mut b) = (first, end);
        // Merge every range that overlaps or touches [a, b).
        let mut touching = self.touching.borrow_mut();
        touching.clear();
        touching.extend(
            clean
                .ranges
                .range(..=b)
                .rev()
                .take_while(|&(_, &e)| e >= a)
                .map(|(&s, _)| s),
        );
        for &s in touching.iter() {
            let e = clean.ranges.remove(&s).expect("listed");
            a = a.min(s);
            b = b.max(e);
        }
        clean.ranges.insert(a, b);
        if self.seen_deps.get() != Some(dependencies) {
            self.seen.borrow_mut().clear();
            self.seen_deps.set(Some(dependencies));
        }
        self.seen.borrow_mut().insert((addr, id as usize, first, end));
    }

    pub fn written(
        &self,
        (addr, id, first, end): Table,
        dependencies: Dependencies,
    ) -> Option<RefMut<'_, Written>> {
        if !self.active.get() {
            return None;
        }
        // Exact `seen` hit: O(1) cover check, skip the BTreeMap walk.
        let exact = self.seen_deps.get() == Some(dependencies)
            && self.seen.borrow().contains(&(addr, id as usize, first, end));
        RefMut::filter_map(self.entries.borrow_mut(), |entries| {
            let clean = entries.get_mut(&(addr, id))?;
            if clean.dependencies != Some(dependencies) {
                return None;
            }
            if !exact
                && !clean.ranges.range(..=first).next_back().is_some_and(|(_, &e)| e >= end)
            {
                return None;
            }
            if clean.written.is_none() {
                clean.written = Some(self.take_written_map());
            }
            let written = clean.written.as_mut()?;
            Some(match written.entry((first, end)) {
                Entry::Occupied(o) => o.into_mut(),
                Entry::Vacant(v) => v.insert(self.take_written_val()),
            })
        })
        .ok()
    }

    /// Takes `table` out of the clean ranges and notes the `ordered` slots the batched path settled.
    pub fn mark_partial(&self, table: Table, dependencies: Dependencies, ordered: Range<usize>) {
        if !self.active.get() {
            return;
        }
        let (addr, id, first, end) = table;
        self.seen.borrow_mut().remove(&(addr, id as usize, first, end));
        if let Some(clean) = self.entries.borrow_mut().get_mut(&(addr, id)) {
            Self::cut(clean, first, end);
        }
        self.partial.borrow_mut().insert(table, (dependencies, ordered));
    }

    pub fn ordered_slots(&self, table: Table, dependencies: Dependencies) -> Option<Range<usize>> {
        match self.partial.borrow().get(&table) {
            Some((saved, ordered)) if self.active.get() && *saved == dependencies => Some(ordered.clone()),
            _ => None,
        }
    }

    pub fn invalidate(&self, heap: u64, first: usize, end: usize) {
        self.mark_block_dirty(heap, first, end);
        if !self.active.get() {
            return;
        }
        self.invalidations
            .set(self.invalidations.get().wrapping_add(1));
        self.seen.borrow_mut().clear();
        for (&(addr, _), clean) in self.entries.borrow_mut().iter_mut() {
            if addr == heap {
                Self::cut(clean, first, end);
            }
        }
        self.partial.borrow_mut().retain(|&(h, _, a, b), _| h != heap || end <= a || b <= first);
    }

    pub(super) fn mark_block_dirty(&self, heap: u64, first: usize, end: usize) {
        let mut digests = self.block_digests.borrow_mut();
        if digests.is_empty() {
            return;
        }
        for (&(addr, _), table) in digests.iter_mut() {
            if addr != heap {
                continue;
            }
            if first == 0 && end == usize::MAX {
                for b in &mut table.blocks {
                    b.dirty = true;
                }
            } else if first < end && !table.blocks.is_empty() {
                let b0 = first >> 6;
                let b1 = ((end - 1) >> 6).min(table.blocks.len() - 1);
                if b0 <= b1 {
                    for b in &mut table.blocks[b0..=b1] {
                        b.dirty = true;
                    }
                }
            }
        }
    }

    pub(super) fn block_digests_borrow(
        &self,
        heap: Heap,
        block_count: usize,
        mem_dep_floor: u64,
    ) -> Ref<'_, [BlockDigest]> {
        {
            let mut digests = self.block_digests.borrow_mut();
            let table = digests.entry(heap).or_insert_with(|| BlockDigestTable {
                blocks: vec![BlockDigest::default(); block_count],
                mem_dep_floor,
            });
            if table.blocks.len() != block_count {
                table.blocks.resize(block_count, BlockDigest::default());
            }
            if table.mem_dep_floor != mem_dep_floor {
                for b in &mut table.blocks {
                    b.dirty = true;
                }
                table.mem_dep_floor = mem_dep_floor;
            }
        }
        Ref::map(self.block_digests.borrow(), |m| m[&heap].blocks.as_slice())
    }

    pub(super) fn commit_block_digests(
        &self,
        heap: Heap,
        block_count: usize,
        deps: Dependencies,
        mem_dep_floor: u64,
        candidates: &[(usize, u64)],
        mut allow: impl FnMut(usize) -> bool,
    ) {
        let mut digests = self.block_digests.borrow_mut();
        let table = digests.entry(heap).or_insert_with(|| BlockDigestTable {
            blocks: vec![BlockDigest::default(); block_count],
            mem_dep_floor,
        });
        if table.blocks.len() != block_count {
            table.blocks.resize(block_count, BlockDigest::default());
        }
        if table.mem_dep_floor != mem_dep_floor {
            for b in &mut table.blocks {
                b.dirty = true;
            }
            table.mem_dep_floor = mem_dep_floor;
        }
        for &(b, hash) in candidates {
            if b >= table.blocks.len() {
                continue;
            }
            if allow(b) {
                table.blocks[b] = BlockDigest { hash, deps, dirty: false };
            } else {
                table.blocks[b].dirty = true;
            }
        }
    }

    pub(super) fn take_pending_digests(&self) -> Vec<(usize, u64)> {
        let mut v = self.pending_digests.take();
        v.clear();
        v
    }

    pub(super) fn put_pending_digests(&self, mut v: Vec<(usize, u64)>) {
        v.clear();
        self.pending_digests.replace(v);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn note_block_digest_hits(&self, n: u64) {
        self.block_digest_hits.set(self.block_digest_hits.get() + n);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn block_digest_hits(&self) -> u64 {
        self.block_digest_hits.get()
    }

    #[inline]
    pub(super) fn invalidations(&self) -> u64 {
        self.invalidations.get()
    }

    fn cut(clean: &mut Clean, first: usize, end: usize) {
        if let Some(written) = &mut clean.written {
            written.retain(|&(a, b), _| end <= a || b <= first);
        }
        let hit: Vec<(usize, usize)> = clean
            .ranges
            .range(..end)
            .rev()
            .take_while(|&(_, &e)| e > first)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in hit {
            clean.ranges.remove(&s);
            if s < first {
                clean.ranges.insert(s, first);
            }
            if end < e {
                clean.ranges.insert(end, e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_dependencies_and_overlapping_writes() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        clean.mark(table, deps);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true);
            clean.mark(table, deps);
            assert!(clean.contains(table, deps));
            assert!(!clean.contains((100, heap, 4, 17), deps));
            assert!(!clean.contains((101, heap, 4, 16), deps));
            assert!(!clean.contains((100, std::ptr::null(), 4, 16), deps));
            for changed in [Dependencies { memory: 2, ..deps }, Dependencies { resources: 3, ..deps }, Dependencies { spans: 4, ..deps }] {
                assert!(!clean.contains(table, changed));
            }
            for range in [(100, 0, 4), (100, 16, 20), (101, 4, 16)] {
                clean.invalidate(range.0, range.1, range.2);
                assert!(clean.contains(table, deps));
            }
            for range in [(3, 5), (15, 17), (5, 6), (0, 20)] {
                clean.mark(table, deps);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps);
            clean.mark_partial(table, deps, 2..3);
            assert!(!clean.contains(table, deps));
            assert_eq!(clean.ordered_slots(table, deps), Some(2..3));
            assert_eq!(clean.ordered_slots(table, Dependencies { memory: 2, ..deps }), None);
            clean.invalidate(100, 8, 9);
            assert_eq!(clean.ordered_slots(table, deps), None);
            clean.mark(table, deps);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn overlapping_tables_leave_only_the_unread_part() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let _scope = clean.begin(true);
        let h = std::ptr::dangling::<()>();
        assert_eq!(clean.gaps((7, h, 10, 26), deps), [(10, 26)]);
        clean.mark((7, h, 10, 26), deps);
        assert_eq!(clean.gaps((7, h, 14, 30), deps), [(26, 30)]);
        assert_eq!(clean.gaps((7, h, 4, 12), deps), [(4, 10)]);
        assert_eq!(clean.gaps((7, h, 4, 40), deps), [(4, 10), (26, 40)]);
        assert!(clean.gaps((7, h, 12, 20), deps).is_empty());
        assert_eq!(clean.gaps((8, h, 12, 20), deps), [(12, 20)]);
        clean.mark((7, h, 30, 40), deps);
        clean.mark((7, h, 26, 30), deps);
        assert!(clean.gaps((7, h, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert_eq!(clean.gaps((7, h, 10, 40), deps), [(20, 22)]);
        assert!(clean.gaps((7, h, 10, 20), deps).is_empty() && clean.gaps((7, h, 22, 40), deps).is_empty());
        let other = Dependencies { spans: 4, ..deps };
        assert_eq!(clean.gaps((7, h, 10, 12), other), [(10, 12)]);
        clean.mark((7, h, 10, 12), other);
        assert_eq!(clean.gaps((7, h, 10, 40), deps), [(10, 40)], "marks under other dependencies replace the old");
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false);
        let deps = Dependencies { memory: 1, resources: 1, spans: 1 };
        let h = std::ptr::dangling::<()>();
        clean.mark((1, h, 0, 16), deps);
        assert!(!clean.contains((1, h, 0, 16), deps));
    }

    #[test]
    fn is_clean_matches_gaps_empty() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let h = std::ptr::dangling::<()>();
        let table = (7, h, 10, 26);
        assert_eq!(clean.is_clean(table, deps), clean.gaps(table, deps).is_empty());
        let _scope = clean.begin(true);
        assert_eq!(clean.is_clean(table, deps), clean.gaps(table, deps).is_empty());
        clean.mark(table, deps);
        assert!(clean.is_clean(table, deps));
        assert!(clean.gaps(table, deps).is_empty());
        assert!(!clean.is_clean((7, h, 10, 30), deps));
        assert!(!clean.gaps((7, h, 10, 30), deps).is_empty());
        assert!(!clean.is_clean((7, h, 4, 12), deps));
        assert!(!clean.gaps((7, h, 4, 12), deps).is_empty());
        assert!(clean.is_clean((7, h, 12, 20), deps));
        assert!(clean.gaps((7, h, 12, 20), deps).is_empty());
        let stale = Dependencies { memory: 9, ..deps };
        assert!(!clean.is_clean(table, stale));
        assert!(!clean.gaps(table, stale).is_empty());
        clean.mark((7, h, 26, 40), deps);
        assert!(clean.is_clean((7, h, 10, 40), deps));
        assert!(clean.gaps((7, h, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert!(!clean.is_clean((7, h, 10, 40), deps));
        assert_eq!(clean.gaps((7, h, 10, 40), deps), [(20, 22)]);
        assert!(clean.is_clean((7, h, 0, 0), deps));
        assert!(clean.gaps((7, h, 0, 0), deps).is_empty());
    }

    #[test]
    fn written_reuses_capacity_across_submissions_and_o1_exact_hit() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let h = std::ptr::dangling::<()>();
        let table = (100, h, 0, 16);
        let (rec_cap, key_cap) = {
            let _scope = clean.begin(true);
            clean.mark(table, deps);
            assert!(clean.is_clean(table, deps));
            let caps = {
                let mut w = clean.written(table, deps).expect("clean table yields written memo");
                w.records.resize(64, [0; 12]);
                w.keys.resize(32, 0);
                w.written_epoch = 9;
                (w.records.capacity(), w.keys.capacity())
            };
            let w = clean.written(table, deps).unwrap();
            assert_eq!(w.written_epoch, 9);
            assert!(w.records.len() >= 64);
            caps
        };
        assert!(
            !clean.written_vals.borrow().is_empty(),
            "drop must pool Written values"
        );
        assert!(
            !clean.written_maps.borrow().is_empty(),
            "drop must pool written HashMaps"
        );
        let pooled_rec = clean
            .written_vals
            .borrow()
            .iter()
            .map(|w| w.records.capacity())
            .max()
            .unwrap_or(0);
        let pooled_keys = clean
            .written_vals
            .borrow()
            .iter()
            .map(|w| w.keys.capacity())
            .max()
            .unwrap_or(0);
        assert!(pooled_rec >= rec_cap, "records Vec capacity must survive recycle");
        assert!(pooled_keys >= key_cap, "keys Vec capacity must survive recycle");

        let _scope = clean.begin(true);
        clean.mark(table, deps);
        let w = clean.written(table, deps).unwrap();
        assert_eq!(w.written_epoch, 0, "recycled Written must clear epoch");
        assert!(w.records.is_empty());
        assert!(w.records.capacity() >= rec_cap);
        assert!(w.keys.capacity() >= key_cap);
    }

    #[test]
    fn block_digest_64_matches_accumulator_and_detects_any_header_byte() {
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
        let mut mem = vec![0u8; 64 * 32];
        for slot in 0..64usize {
            for b in 0..12usize {
                mem[slot * 32 + b] = ((slot * 17 + b * 31 + 5) & 0xFF) as u8;
            }
            // Non-VIEW_TAG payload bytes 12..32
            for b in 12..32usize {
                mem[slot * 32 + b] = 0xAA;
            }
        }
        let base_hash = unsafe { hash_block_64(mem.as_ptr(), view_tag) }.expect("non-guest block");
        let mut heads = [const { std::mem::MaybeUninit::<[u8; 16]>::uninit() }; 64];
        for slot in 0..64usize {
            let h: [u8; 16] = mem[slot * 32..slot * 32 + 16].try_into().unwrap();
            heads[slot].write(h);
        }
        assert_eq!(
            hash_heads_64(&heads, view_tag),
            Some(base_hash),
            "hash_heads_64 / BlockDigestAcc must match hash_block_64 bit-for-bit"
        );

        // Mutating bytes 12..32 on non-VIEW_TAG slots must NOT change the digest.
        for slot in [0, 31, 63] {
            for b in 12..32 {
                mem[slot * 32 + b] ^= 0x55;
            }
        }
        assert_eq!(
            unsafe { hash_block_64(mem.as_ptr(), view_tag) },
            Some(base_hash),
            "bytes 12..32 on non-VIEW_TAG slots must not perturb block digest"
        );

        // Mutating ANY single byte in 0..12 of ANY of the 64 slots MUST change the digest.
        for slot in 0..64usize {
            for b in 0..12usize {
                let idx = slot * 32 + b;
                mem[idx] ^= 0x01;
                let h = unsafe { hash_block_64(mem.as_ptr(), view_tag) };
                assert_ne!(
                    h,
                    Some(base_hash),
                    "mutating slot {slot} byte {b} must bust the 64-slot block digest"
                );
                mem[idx] ^= 0x01;
            }
        }

        // Direct-guest descriptor (VIEW_TAG + nonzero check dword) returns None.
        mem[3 * 32..3 * 32 + 4].copy_from_slice(&view_tag.to_le_bytes());
        mem[3 * 32 + 12..3 * 32 + 16].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            unsafe { hash_block_64(mem.as_ptr(), view_tag) },
            None,
            "direct-guest slot must disable block digest"
        );
    }
}
