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
    page_mode: PrepMode,
    page_live: Vec<u16>,
    /// 1 bit per `0..slots` index: occupied without touching `Option<T>` pages.
    present: Vec<u64>,
}

impl<T> Entries<T> {
    pub fn new(count: usize, dense: bool) -> Self {
        static MODE: OnceLock<PrepMode> = OnceLock::new();
        let mode = *MODE.get_or_init(|| PrepMode::read(&baremetal_core::switches::ENTRIES_PAGE_LIVE));
        Self::with_mode(count, dense, mode)
    }

    fn with_mode(count: usize, dense: bool, mode: PrepMode) -> Self {
        let page_mode = if dense { mode } else { PrepMode::Off };
        let page_live = if page_mode == PrepMode::Off {
            Vec::new()
        } else {
            vec![0; count.div_ceil(PAGE)]
        };
        Self {
            dense: dense.then(|| Paged::new(count)),
            slots: count,
            sparse: BTreeMap::new(),
            occupied: 0,
            page_mode,
            page_live,
            present: vec![0; count.div_ceil(64)],
        }
    }

    #[inline]
    pub fn get(&self, index: &usize) -> Option<&T> {
        if self.occupied == 0 { return None; }
        match &self.dense {
            Some(d) if *index < self.slots => d.get(*index),
            _ => self.sparse.get(index),
        }
    }

    #[inline]
    pub fn contains_key(&self, index: &usize) -> bool { self.get(index).is_some() }

    /// Occupied without loading an `Option<T>` page (L2 bitset for remirror probes).
    #[inline(always)]
    pub(crate) fn contains_fast(&self, index: usize) -> bool {
        if self.occupied == 0 {
            return false;
        }
        if index < self.slots {
            let word = index / 64;
            return self
                .present
                .get(word)
                .is_some_and(|&w| (w & (1u64 << (index % 64))) != 0);
        }
        self.sparse.contains_key(&index)
    }

    #[inline]
    fn set_present(&mut self, index: usize, occupied: bool) {
        if index >= self.slots {
            return;
        }
        let bit = 1u64 << (index % 64);
        let word = &mut self.present[index / 64];
        if occupied {
            *word |= bit;
        } else {
            *word &= !bit;
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool { self.occupied == 0 }
    pub fn len(&self) -> usize { self.occupied }

    #[inline]
    pub fn insert(&mut self, index: usize, value: T) -> Option<T> {
        let old = match self.dense.as_mut().and_then(|d| d.slot(index, true)) {
            Some(slot) => {
                let old = slot.replace(value);
                if !self.page_live.is_empty() {
                    self.page_live[index / PAGE] += u16::from(old.is_none());
                }
                old
            }
            None => self.sparse.insert(index, value),
        };
        if old.is_none() {
            self.occupied += 1;
            self.set_present(index, true);
        }
        old
    }

    #[inline]
    pub fn remove(&mut self, index: &usize) -> Option<T> {
        if self.occupied == 0 { return None; }
        let old = match &mut self.dense {
            Some(d) if *index < self.slots => {
                let live = self.page_live.get_mut(*index / PAGE);
                if live.as_deref() == Some(&0) { return None; }
                let old = d.slot(*index, false).and_then(Option::take);
                if let Some(live) = live { *live -= u16::from(old.is_some()); }
                old
            }
            _ => self.sparse.remove(index),
        };
        if old.is_some() {
            self.occupied -= 1;
            self.set_present(*index, false);
        }
        old
    }

    /// Empties the table in place. Only tests do this; heap teardown drops the table.
    #[cfg(test)]
    pub fn clear(&mut self) {
        if self.dense.is_some() { self.dense = Some(Paged::new(self.slots)); }
        self.sparse.clear();
        self.occupied = 0;
        self.page_live.fill(0);
        self.present.fill(0);
    }

    /// Reads of neighbouring entries (a table's span) that find a dense page once.
    pub fn cursor(&self) -> Cursor<'_, T> {
        Cursor { entries: self, first: usize::MAX, page: None }
    }

    /// Every held entry in index order.
    pub fn iter(&self) -> Box<dyn Iterator<Item = (usize, &T)> + '_> {
        let sparse = self.sparse.iter().map(|(&i, v)| (i, v));
        match &self.dense {
            Some(d) if self.occupied != 0 => Box::new(d.iter().chain(sparse)),
            Some(_) => Box::new(std::iter::empty()),
            None => Box::new(sparse),
        }
    }

    pub fn values(&self) -> impl Iterator<Item = &T> { self.iter().map(|(_, v)| v) }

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
                let mut first = range.start;
                while first < end {
                    let offset = first % PAGE;
                    let next = end.min(first.saturating_add(PAGE - offset));
                    if self.page_live[first / PAGE] != 0
                        && let Some((_, page)) = d.page_of(first)
                    {
                        for (i, slot) in page[offset..offset + (next - first)].iter().enumerate() {
                            if let Some(v) = slot { f(first + i, v); }
                        }
                    }
                    first = next;
                }
            } else {
                (range.start..end).for_each(|i| {
                    if let Some(v) = d.get(i) { f(i, v); }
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
    #[inline(always)]
    pub(crate) fn contains_fast(&self, index: usize) -> bool {
        self.entries.contains_fast(index)
    }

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
    fn contains_fast_tracks_insert_remove_clear_in_dense_and_sparse() {
        for dense in [true, false] {
            let n = 2 * PAGE + 3;
            let mut entries = Entries::with_mode(n, dense, PrepMode::On);
            assert!(!entries.contains_fast(0));
            assert!(!entries.cursor().contains_fast(0));
            assert_eq!(entries.contains_fast(0), entries.get(&0).is_some());

            entries.insert(0, 10u32);
            entries.insert(PAGE + 1, 11);
            entries.insert(n + 2, 12); // past end → sparse only
            assert!(entries.contains_fast(0));
            assert!(entries.contains_fast(PAGE + 1));
            assert!(entries.contains_fast(n + 2));
            assert!(!entries.contains_fast(1));
            assert_eq!(entries.contains_fast(0), entries.get(&0).is_some());
            assert_eq!(entries.contains_fast(n + 2), entries.get(&(n + 2)).is_some());
            assert!(entries.cursor().contains_fast(PAGE + 1));
            assert!(!entries.cursor().contains_fast(2));

            assert_eq!(entries.remove(&(PAGE + 1)), Some(11));
            assert!(!entries.contains_fast(PAGE + 1));
            assert_eq!(entries.contains_fast(PAGE + 1), entries.get(&(PAGE + 1)).is_some());

            entries.insert(PAGE + 1, 99);
            entries.clear();
            assert!(entries.is_empty());
            for i in [0, PAGE + 1, n + 2, n - 1] {
                assert!(!entries.contains_fast(i), "cleared {i}");
                assert_eq!(entries.contains_fast(i), entries.get(&i).is_some());
            }
        }
    }

    #[test]
    fn contains_fast_matches_get_under_random_dense_and_sparse_ops() {
        const N: usize = 512;
        for dense in [true, false] {
            let mut entries = Entries::with_mode(N, dense, PrepMode::On);
            let mut seed = 0x9e3779b97f4a7c15u64;
            for n in 0..20_000u64 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let i = match seed % 10 {
                    0 => N + (seed >> 8) as usize % 4,
                    _ => (seed >> 8) as usize % N,
                };
                match (seed >> 40) % 5 {
                    0 => {
                        entries.remove(&i);
                    }
                    1 if n % 4000 == 0 => entries.clear(),
                    _ => {
                        entries.insert(i, n);
                    }
                }
                assert_eq!(
                    entries.contains_fast(i),
                    entries.get(&i).is_some(),
                    "dense={dense} i={i} n={n}"
                );
                let mut cursor = entries.cursor();
                assert_eq!(cursor.contains_fast(i), entries.get(&i).is_some());
            }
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
}
