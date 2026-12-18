//! Per-entry host state of a descriptor heap, by entry index: lazily made pages of slots (a heap
//! has a known entry count, and a ring heap's fresh entries each touched several hash maps), or
//! with `BAREMETAL_DENSE_ENTRIES=0` an ordered map as the reference. Both iterate in index order,
//! so nothing a caller does depends on which one holds the state.
use super::command_verify::{self, PrepMode};
use crate::descriptor::paged::{PAGE, Paged};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::OnceLock;

pub struct Entries<T> {
    /// The slots of indices below `slots`, unless this is the reference.
    dense: Option<Paged<T>>,
    slots: usize,
    /// Everything in the reference; otherwise only indices past the heap's end, which no caller
    /// uses today and which must not be lost or panic if one ever does.
    sparse: BTreeMap<usize, T>,
    occupied: usize,
    version: u64,
    page_mode: PrepMode,
    page_live: Vec<u16>,
    /// 1-bit-per-page summary over `page_live` so sparse full-table walks jump straight to live pages.
    page_bits: Vec<u64>,
    /// 1-bit-per-slot occupancy bitset for dense indices (`0..slots`), letting `get`/`remove`
    /// reject empty slots in a single L1D bit test without dereferencing paged slot storage.
    slot_bits: Vec<u64>,
}

impl<T> Entries<T> {
    pub fn new(count: usize, dense: bool) -> Self {
        static MODE: OnceLock<PrepMode> = OnceLock::new();
        let mode = *MODE.get_or_init(|| PrepMode::read(&baremetal_core::switches::ENTRIES_PAGE_LIVE));
        Self::with_mode(count, dense, mode)
    }

    fn with_mode(count: usize, dense: bool, mode: PrepMode) -> Self {
        let page_mode = if dense { mode } else { PrepMode::Off };
        let pages = count.div_ceil(PAGE);
        let (page_live, page_bits) = if page_mode == PrepMode::Off {
            (Vec::new(), Vec::new())
        } else {
            (vec![0; pages], vec![0u64; pages.div_ceil(64)])
        };
        Self {
            dense: dense.then(|| Paged::new(count)),
            slots: count,
            sparse: BTreeMap::new(),
            occupied: 0,
            version: 0,
            page_mode,
            page_live,
            page_bits,
            slot_bits: if dense { vec![0; count.div_ceil(64)] } else { Vec::new() },
        }
    }

    /// Monotonic counter bumped on every mutation (`insert`, `remove` of a present entry, `clear`).
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    #[inline]
    pub fn get(&self, index: &usize) -> Option<&T> {
        if self.occupied == 0 { return None; }
        match &self.dense {
            Some(d) if *index < self.slots => {
                // SAFETY: `*index < self.slots` implies `(*index >> 6) < self.slot_bits.len()`.
                if (unsafe { *self.slot_bits.get_unchecked(*index >> 6) } & (1u64 << (*index & 63))) == 0 {
                    return None;
                }
                d.get(*index)
            }
            _ => self.sparse.get(index),
        }
    }

    #[inline]
    pub fn contains_key(&self, index: &usize) -> bool {
        if self.occupied == 0 { return false; }
        if !self.slot_bits.is_empty() && *index < self.slots {
            // SAFETY: `*index < self.slots` implies `(*index >> 6) < self.slot_bits.len()`.
            return (unsafe { *self.slot_bits.get_unchecked(*index >> 6) } & (1u64 << (*index & 63))) != 0;
        }
        self.get(index).is_some()
    }
    #[inline]
    pub fn is_empty(&self) -> bool { self.occupied == 0 }
    pub fn len(&self) -> usize { self.occupied }

    #[inline]
    pub fn insert(&mut self, index: usize, value: T) -> Option<T> {
        let old = match self.dense.as_mut().and_then(|d| d.slot(index, true)) {
            Some(slot) => {
                let old = slot.replace(value);
                if old.is_none() {
                    if !self.page_live.is_empty() {
                        let p = index / PAGE;
                        let live = &mut self.page_live[p];
                        if *live == 0 {
                            self.page_bits[p >> 6] |= 1u64 << (p & 63);
                        }
                        *live += 1;
                    }
                    // SAFETY: `d.slot(index, true)` only returns `Some` for `index < self.slots`.
                    unsafe {
                        *self.slot_bits.get_unchecked_mut(index >> 6) |= 1u64 << (index & 63);
                    }
                }
                old
            }
            None => self.sparse.insert(index, value),
        };
        self.occupied += usize::from(old.is_none());
        self.version = self.version.wrapping_add(1);
        old
    }

    /// In-place replace: run `f` on the old value (if any) before overwriting. Same bookkeeping as [`Self::insert`].
    #[inline]
    pub fn replace_with_prev_map<R>(
        &mut self,
        index: usize,
        value: T,
        f: impl FnOnce(Option<&T>) -> R,
    ) -> R {
        match self.dense.as_mut().and_then(|d| d.slot(index, true)) {
            Some(slot) => {
                let r = if let Some(old) = slot.as_mut() {
                    let r = f(Some(old));
                    *old = value;
                    r
                } else {
                    let r = f(None);
                    *slot = Some(value);
                    if !self.page_live.is_empty() {
                        let p = index / PAGE;
                        let live = &mut self.page_live[p];
                        if *live == 0 {
                            self.page_bits[p >> 6] |= 1u64 << (p & 63);
                        }
                        *live += 1;
                    }
                    // SAFETY: `d.slot(index, true)` only returns `Some` for `index < self.slots`.
                    unsafe {
                        *self.slot_bits.get_unchecked_mut(index >> 6) |= 1u64 << (index & 63);
                    }
                    self.occupied += 1;
                    r
                };
                self.version = self.version.wrapping_add(1);
                r
            }
            None => {
                let r = f(self.sparse.get(&index));
                self.occupied += usize::from(self.sparse.insert(index, value).is_none());
                self.version = self.version.wrapping_add(1);
                r
            }
        }
    }

    /// In-place replace: run `pred` on the old value (if any) before overwriting. Same bookkeeping as [`Self::insert`].
    #[inline]
    pub fn replace_with_prev_pred(
        &mut self,
        index: usize,
        value: T,
        pred: impl FnOnce(&T) -> bool,
    ) -> bool {
        self.replace_with_prev_map(index, value, |old| old.map_or(false, pred))
    }

    #[inline]
    pub fn remove(&mut self, index: &usize) -> Option<T> {
        if self.occupied == 0 { return None; }
        let old = match &mut self.dense {
            Some(d) if *index < self.slots => {
                let word_idx = *index >> 6;
                let bit = 1u64 << (*index & 63);
                // SAFETY: `*index < self.slots` implies `word_idx < self.slot_bits.len()`.
                let word = unsafe { self.slot_bits.get_unchecked_mut(word_idx) };
                if (*word & bit) == 0 {
                    return None;
                }
                *word &= !bit;
                let old = d.slot(*index, false).and_then(Option::take);
                if old.is_some()
                    && let Some(live) = self.page_live.get_mut(*index / PAGE)
                {
                    *live -= 1;
                    if *live == 0 {
                        let p = *index / PAGE;
                        self.page_bits[p >> 6] &= !(1u64 << (p & 63));
                    }
                }
                old
            }
            _ => self.sparse.remove(index),
        };
        if old.is_some() {
            self.occupied -= 1;
            self.version = self.version.wrapping_add(1);
        }
        old
    }

    /// Empties the table in place. Only tests do this; heap teardown drops the table.
    #[cfg(test)]
    pub fn clear(&mut self) {
        if self.dense.is_some() { self.dense = Some(Paged::new(self.slots)); }
        self.sparse.clear();
        self.occupied = 0;
        self.version = self.version.wrapping_add(1);
        self.page_live.fill(0);
        self.page_bits.fill(0);
        self.slot_bits.fill(0);
    }

    /// Reads of neighbouring entries (a table's span) that find a dense page once.
    pub fn cursor(&self) -> Cursor<'_, T> {
        Cursor { entries: self, first: usize::MAX, page: None }
    }

    /// Every held entry in index order.
    pub fn iter(&self) -> Box<dyn Iterator<Item = (usize, &T)> + '_> {
        let sparse = self.sparse.iter().map(|(&i, v)| (i, v));
        match &self.dense {
            Some(d) if self.occupied != 0 && !self.page_live.is_empty() => {
                Box::new(d.iter_live(&self.page_live).chain(sparse))
            }
            Some(d) if self.occupied != 0 => Box::new(d.iter().chain(sparse)),
            Some(_) => Box::new(std::iter::empty()),
            None => Box::new(sparse),
        }
    }

    pub fn values(&self) -> impl Iterator<Item = &T> { self.iter().map(|(_, v)| v) }

    /// Visits every held entry in index order without boxing an iterator, jumping straight to
    /// occupied pages via `page_bits` when page tracking is enabled.
    pub fn for_each(&self, mut f: impl FnMut(usize, &T)) {
        if self.occupied == 0 {
            return;
        }
        if let Some(d) = &self.dense {
            if self.page_mode != PrepMode::Off && !self.page_bits.is_empty() {
                for (w, &bits) in self.page_bits.iter().enumerate() {
                    let mut mask = bits;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let p = (w << 6) + bit;
                        if let Some((first, page)) = d.page_of(p * PAGE) {
                            let w_start = first >> 6;
                            let w_end = (first + page.len()).div_ceil(64);
                            for (wi, &sbits) in self.slot_bits[w_start..w_end].iter().enumerate() {
                                let mut smask = sbits;
                                while smask != 0 {
                                    let sbit = smask.trailing_zeros() as usize;
                                    smask &= smask - 1;
                                    let idx = ((w_start + wi) << 6) + sbit;
                                    if let Some(v) = page.get(idx - first).and_then(Option::as_ref) {
                                        f(idx, v);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (i, v) in d.iter() {
                    f(i, v);
                }
            }
        }
        for (&i, v) in &self.sparse {
            f(i, v);
        }
    }

    /// The held entries of `range` in index order (a bound table's span: no allocation).
    pub fn for_each_in(&self, range: Range<usize>, f: impl FnMut(usize, &T)) {
        match self.page_mode {
            PrepMode::Off => self.walk(range, false, f),
            PrepMode::On => self.walk(range, true, f),
            PrepMode::Verify => command_verify::entries(self, range, f),
        }
    }

    pub(super) fn walk<'a>(&'a self, range: Range<usize>, skip_empty: bool, mut f: impl FnMut(usize, &'a T)) {
        if self.occupied == 0 { return; }
        if let Some(d) = &self.dense {
            let end = range.end.min(self.slots);
            if skip_empty {
                let use_bits = !self.slot_bits.is_empty() && !self.page_live.is_empty();
                let mut first = range.start;
                while first < end {
                    let offset = first % PAGE;
                    let next = end.min(first.saturating_add(PAGE - offset));
                    let page_idx = first / PAGE;
                    if self.page_live.get(page_idx).copied().unwrap_or(0) != 0
                        && let Some((page_first, page)) = d.page_of(first)
                    {
                        if use_bits {
                            let w_start = first >> 6;
                            let w_end = next.div_ceil(64).min(self.slot_bits.len());
                            for wi in w_start..w_end {
                                let mut smask = self.slot_bits[wi];
                                if wi == w_start {
                                    smask &= !((1u64 << (first & 63)) - 1);
                                }
                                if wi + 1 == w_end && (next & 63) != 0 {
                                    smask &= (1u64 << (next & 63)) - 1;
                                }
                                while smask != 0 {
                                    let sbit = smask.trailing_zeros() as usize;
                                    smask &= smask - 1;
                                    let idx = (wi << 6) + sbit;
                                    if let Some(v) = page.get(idx - page_first).and_then(Option::as_ref) {
                                        f(idx, v);
                                    }
                                }
                            }
                        } else {
                            for (i, slot) in page[offset..offset + (next - first)].iter().enumerate() {
                                if let Some(v) = slot {
                                    f(first + i, v);
                                }
                            }
                        }
                    }
                    first = next;
                }
            } else if !self.slot_bits.is_empty() {
                let w_start = range.start >> 6;
                let w_end = end.div_ceil(64).min(self.slot_bits.len());
                for wi in w_start..w_end {
                    let mut smask = self.slot_bits[wi];
                    if wi == w_start {
                        smask &= !((1u64 << (range.start & 63)) - 1);
                    }
                    if wi + 1 == w_end && (end & 63) != 0 {
                        smask &= (1u64 << (end & 63)) - 1;
                    }
                    while smask != 0 {
                        let sbit = smask.trailing_zeros() as usize;
                        smask &= smask - 1;
                        let idx = (wi << 6) + sbit;
                        if let Some(v) = d.get(idx) {
                            f(idx, v);
                        }
                    }
                }
            } else {
                (range.start..end).for_each(|i| {
                    if let Some(v) = d.get(i) {
                        f(i, v);
                    }
                });
            }
        }
        if !self.sparse.is_empty() {
            self.sparse.range(range).for_each(|(&i, v)| f(i, v));
        }
    }
}

/// See [`Entries::cursor`].
pub struct Cursor<'a, T> {
    entries: &'a Entries<T>,
    /// The first index of the page looked up last and its slots (none: no such page).
    first: usize,
    page: Option<&'a [Option<T>]>,
}

impl<'a, T> Cursor<'a, T> {
    #[inline]
    pub fn get(&mut self, index: usize) -> Option<&'a T> {
        let entries = self.entries;
        if entries.occupied == 0 { return None; }
        let Some(dense) = entries.dense.as_ref().filter(|_| index < entries.slots) else { return entries.sparse.get(&index) };
        if let Some(page) = self.page
            && let Some(slot) = index.checked_sub(self.first).and_then(|i| page.get(i))
        {
            return slot.as_ref();
        }
        // SAFETY: `index < entries.slots` and `dense.is_some()` implies `(index >> 6) < entries.slot_bits.len()`.
        if (unsafe { *entries.slot_bits.get_unchecked(index >> 6) } & (1u64 << (index & 63))) == 0 {
            return None;
        }
        match dense.page_of(index) {
            Some((first, page)) => {
                (self.first, self.page) = (first, Some(page));
                page.get(index - first)?.as_ref()
            }
            None => None,
        }
    }
}

impl<T> std::ops::Index<&usize> for Entries<T> {
    type Output = T;
    fn index(&self, index: &usize) -> &T { self.get(index).expect("occupied entry") }
}

/// Persistent per-heap dirty bitset for coalescing deferred writes to descriptor slots without
/// per-drain `HashMap` allocations. Each slot stores the index of the latest op that touched it
/// in the current drain; [`Self::clear_dirty`] resets only the touched 64-slot words in O(k).
#[cfg(target_os = "macos")]
pub(super) struct DirtySlots {
    last_op: Vec<u32>,
    dirty_bits: Vec<u64>,
    dirty_slots: Vec<u32>,
}

#[cfg(target_os = "macos")]
impl DirtySlots {
    pub(super) fn new(count: usize) -> Self {
        Self {
            last_op: vec![0; count],
            dirty_bits: vec![0; count.div_ceil(64)],
            dirty_slots: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.last_op.len()
    }

    #[inline]
    pub(super) fn mark(&mut self, slot: usize, op_idx: u32) {
        let word = slot >> 6;
        let bit = 1u64 << (slot & 63);
        if self.dirty_bits[word] & bit == 0 {
            self.dirty_bits[word] |= bit;
            self.dirty_slots.push(slot as u32);
        }
        self.last_op[slot] = op_idx;
    }

    #[inline]
    pub(super) fn is_last(&self, slot: usize, op_idx: u32) -> bool {
        let word = slot >> 6;
        let bit = 1u64 << (slot & 63);
        (self.dirty_bits[word] & bit != 0) && self.last_op[slot] == op_idx
    }

    pub(super) fn clear_dirty(&mut self) {
        for &slot in &self.dirty_slots {
            self.dirty_bits[(slot as usize) >> 6] = 0;
        }
        self.dirty_slots.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense pages against the reference map under random inserts and removes.
    #[test]
    fn dense_pages_match_the_reference_map() {
        const N: usize = 9000;
        let mut dense = Entries::with_mode(N, true, PrepMode::On);
        let mut sparse = Entries::new(N, false);
        let mut seed = 0x243f6a8885a308d3u64;
        for n in 0..50_000u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Around a page boundary, anywhere, and now and then past the end.
            let i = match seed % 8 {
                0..4 => 4090 + (seed >> 8) as usize % 12,
                4 => N + (seed >> 8) as usize % 3,
                _ => (seed >> 8) as usize % N,
            };
            match (seed >> 40) % 3 {
                0 => assert_eq!(dense.remove(&i), sparse.remove(&i)),
                _ => assert_eq!(dense.insert(i, n), sparse.insert(i, n)),
            }
            assert_eq!((dense.get(&i), dense.len(), dense.is_empty()), (sparse.get(&i), sparse.len(), sparse.is_empty()));
            let (mut a, mut b) = (dense.cursor(), sparse.cursor());
            for j in [i, i + 1, i.saturating_sub(1), (i + 4096) % N, i, N + 5] {
                assert_eq!((a.get(j), b.get(j)), (dense.get(&j), sparse.get(&j)), "cursor at {j}");
            }
            if n % 997 == 0 {
                assert!(dense.iter().eq(sparse.iter()));
                assert!(dense.values().eq(sparse.values()));
                for range in [4000..4200, 4095..4097, 4096..4096, N - 20..N + 2, N..N + 9] {
                    let (mut fast, mut old, mut reference) = (Vec::new(), Vec::new(), Vec::new());
                    dense.for_each_in(range.clone(), |i, v| fast.push((i, *v)));
                    dense.walk(range.clone(), false, |i, v| old.push((i, *v)));
                    sparse.for_each_in(range, |i, v| reference.push((i, *v)));
                    assert_eq!(fast, reference);
                    assert_eq!(fast, old);
                }
            }
            if n % 5000 == 0 {
                dense.clear();
                sparse.clear();
                assert!(dense.is_empty() && dense.page_live.iter().all(|&n| n == 0));
            }
        }
    }

    #[test]
    fn emptied_pages_and_a_short_last_page_keep_visit_order() {
        for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
            let mut entries = Entries::with_mode(3 * PAGE + 1, true, mode);
            for i in [3 * PAGE + 1, PAGE - 1, PAGE, PAGE + 1, 3 * PAGE, 5] {
                entries.insert(i, i);
            }
            entries.insert(PAGE, 7);
            entries.remove(&PAGE);
            entries.remove(&(PAGE + 1));
            assert_eq!(entries.remove(&PAGE), None);
            let mut visits = Vec::new();
            entries.for_each_in(PAGE - 1..3 * PAGE + 2, |i, &v| visits.push((i, v)));
            assert_eq!(visits, [(PAGE - 1, PAGE - 1), (3 * PAGE, 3 * PAGE), (3 * PAGE + 1, 3 * PAGE + 1)]);
        }
    }

    #[test]
    #[ignore = "CPU benchmark: run --release --ignored --nocapture"]
    fn entries_page_live_command_benchmark() {
        use std::{hint::black_box, time::Instant};

        const COMMANDS: usize = 100_000;
        const SLOTS: usize = 32 * 1024;
        let measure = |mode| {
            let entries: [_; 3] = std::array::from_fn(|map| {
                let mut entries = Entries::with_mode(SLOTS, true, mode);
                for i in (map * PAGE + 30..SLOTS).step_by(20 * PAGE) {
                    entries.insert(i, i);
                    entries.insert(i + PAGE, i);
                    entries.remove(&(i + PAGE));
                }
                entries
            });
            let start = Instant::now();
            let mut sum = 0;
            for command in 0..COMMANDS {
                let ring = black_box((command * 16) % (SLOTS - 16));
                for map in black_box(&entries) {
                    map.for_each_in(ring..ring + 16, |_, &v| sum += v);
                    map.for_each_in(250..340, |_, &v| sum += v);
                }
            }
            black_box(sum);
            start.elapsed().as_nanos() as f64 / COMMANDS as f64
        };
        let mut off = [0.0; 7];
        let mut on = [0.0; 7];
        for (a, b) in off.iter_mut().zip(&mut on) {
            *a = measure(PrepMode::Off);
            *b = measure(PrepMode::On);
        }
        off.sort_by(f64::total_cmp);
        on.sort_by(f64::total_cmp);
        println!("entries page-live median ns/command: off {:.1}, on {:.1}", off[3], on[3]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dirty_slots_coalesces_across_word_boundaries_and_resets_cleanly() {
        let mut dirty = DirtySlots::new(131);
        assert_eq!(dirty.len(), 131);
        for &(slot, op) in &[(0, 0), (63, 1), (64, 2), (65, 3), (130, 4), (63, 5), (0, 6)] {
            dirty.mark(slot, op);
        }
        assert!(!dirty.is_last(0, 0));
        assert!(dirty.is_last(0, 6));
        assert!(!dirty.is_last(63, 1));
        assert!(dirty.is_last(63, 5));
        assert!(dirty.is_last(64, 2));
        assert!(dirty.is_last(65, 3));
        assert!(dirty.is_last(130, 4));
        assert!(!dirty.is_last(1, 0));
        assert!(!dirty.is_last(129, 0));

        dirty.clear_dirty();
        for slot in 0..131 {
            assert!(!dirty.is_last(slot, 0));
            assert!(!dirty.is_last(slot, 5));
            assert!(!dirty.is_last(slot, 6));
        }

        // Second round reuses the same allocations with op index 0.
        dirty.mark(64, 0);
        assert!(dirty.is_last(64, 0));
        assert!(!dirty.is_last(63, 0));
        dirty.clear_dirty();
        assert!(!dirty.is_last(64, 0));
    }

    #[test]
    fn replace_with_prev_pred_matches_insert_bookkeeping() {
        let mut dense = Entries::with_mode(PAGE + 8, true, PrepMode::On);
        let mut sparse = Entries::new(PAGE + 8, false);
        assert!(!dense.replace_with_prev_pred(3, 10, |_| true));
        assert_eq!(sparse.insert(3, 10), None);
        assert_eq!((dense.get(&3), dense.len(), dense.version()), (sparse.get(&3), sparse.len(), sparse.version()));
        assert!(dense.replace_with_prev_pred(3, 20, |&v| v == 10));
        assert_eq!(sparse.insert(3, 20), Some(10));
        assert_eq!((dense.get(&3), dense.len(), dense.version()), (Some(&20), sparse.len(), sparse.version()));
        // Sparse past-end path.
        assert!(!dense.replace_with_prev_pred(PAGE + 8 + 2, 7, |_| true));
        assert_eq!(sparse.insert(PAGE + 8 + 2, 7), None);
        assert!(dense.replace_with_prev_pred(PAGE + 8 + 2, 9, |&v| v == 7));
        assert_eq!(sparse.insert(PAGE + 8 + 2, 9), Some(7));
        assert_eq!(dense.get(&(PAGE + 8 + 2)), sparse.get(&(PAGE + 8 + 2)));
        assert_eq!((dense.len(), dense.version()), (sparse.len(), sparse.version()));
    }

    #[test]
    fn walk_slot_bits_matches_page_scan_across_partial_ranges() {
        const N: usize = PAGE * 3 + 17;
        let mut dense = Entries::with_mode(N, true, PrepMode::On);
        let mut sparse = Entries::new(N, false);
        for i in [0usize, 1, PAGE - 1, PAGE, PAGE + 3, 2 * PAGE + 5, N - 1, N + 2] {
            dense.insert(i, i as u64);
            sparse.insert(i, i as u64);
        }
        for range in [
            0..N,
            0..1,
            PAGE - 2..PAGE + 2,
            PAGE..2 * PAGE,
            2 * PAGE + 1..N + 5,
            3..3,
        ] {
            let (mut bit_on, mut bit_off, mut reference) = (Vec::new(), Vec::new(), Vec::new());
            dense.walk(range.clone(), true, |i, v| bit_on.push((i, *v)));
            dense.walk(range.clone(), false, |i, v| bit_off.push((i, *v)));
            sparse.for_each_in(range, |i, v| reference.push((i, *v)));
            assert_eq!(bit_on, reference, "skip_empty slot_bits walk");
            assert_eq!(bit_off, reference, "occupied slot_bits walk");
        }
    }

    fn page_bits_for_each_matches_iter_across_sparse_mutations() {
        const N: usize = PAGE * 130;
        let mut e = Entries::with_mode(N, true, PrepMode::On);
        let mut expected = Vec::new();
        e.for_each(|i, v| expected.push((i, *v)));
        assert!(expected.is_empty());

        let samples = [0, 63, 64, PAGE - 1, PAGE, PAGE * 64 + 7, PAGE * 129 + 15, N + 5];
        for (k, &idx) in samples.iter().enumerate() {
            e.insert(idx, k as u32 + 1);
        }
        let mut got = Vec::new();
        e.for_each(|i, v| got.push((i, *v)));
        let via_iter: Vec<_> = e.iter().map(|(i, v)| (i, *v)).collect();
        assert_eq!(got, via_iter);
        assert_eq!(got.len(), samples.len());

        // Removing the sole entry on a page clears its page_bits bit; removing one of two keeps it.
        e.remove(&(PAGE * 64 + 7));
        e.remove(&0);
        got.clear();
        e.for_each(|i, v| got.push((i, *v)));
        let via_iter: Vec<_> = e.iter().map(|(i, v)| (i, *v)).collect();
        assert_eq!(got, via_iter);
        assert_eq!(got.len(), samples.len() - 2);

        e.clear();
        got.clear();
        e.for_each(|i, v| got.push((i, *v)));
        assert!(got.is_empty());
    }
}
