//! Per-entry host state of a descriptor heap, by entry index: lazily made pages of slots (a heap
//! has a known entry count, and a ring heap's fresh entries each touched several hash maps), or
//! with `VICTORY_DENSE_ENTRIES=0` an ordered map as the reference. Both iterate in index order,
//! so nothing a caller does depends on which one holds the state.
//!
//! `VICTORY_ENTRIES_PAGE_LIVE=1` keeps per-page live counts so range walks skip empty pages
//! (BareMetalVI #824). `=check` walks both ways and keeps the reference order on a mismatch.
use super::prep_mode::{self, PrepMode};
use crate::descriptor::paged::{PAGE, Paged};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

pub struct Entries<T> {
    dense: Option<Paged<T>>,
    slots: usize,
    sparse: BTreeMap<usize, T>,
    occupied: usize,
    page_mode: PrepMode,
    page_live: Vec<u16>,
}

impl<T> Entries<T> {
    pub fn new(count: usize, dense: bool) -> Self {
        static MODE: OnceLock<PrepMode> = OnceLock::new();
        let mode = *MODE.get_or_init(|| PrepMode::read("VICTORY_ENTRIES_PAGE_LIVE"));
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
        }
    }

    #[inline]
    pub fn get(&self, index: &usize) -> Option<&T> {
        if self.occupied == 0 {
            return None;
        }
        match &self.dense {
            Some(d) if *index < self.slots => d.get(*index),
            _ => self.sparse.get(index),
        }
    }

    #[inline]
    pub fn contains_key(&self, index: &usize) -> bool {
        self.get(index).is_some()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.occupied == 0
    }
    pub fn len(&self) -> usize {
        self.occupied
    }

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
        self.occupied += usize::from(old.is_none());
        old
    }

    #[inline]
    pub fn remove(&mut self, index: &usize) -> Option<T> {
        if self.occupied == 0 {
            return None;
        }
        let old = match &mut self.dense {
            Some(d) if *index < self.slots => {
                if let Some(live) = self.page_live.get_mut(*index / PAGE) {
                    if *live == 0 {
                        return None;
                    }
                    let old = d.take(*index);
                    *live -= u16::from(old.is_some());
                    old
                } else {
                    d.take(*index)
                }
            }
            _ => self.sparse.remove(index),
        };
        self.occupied -= usize::from(old.is_some());
        old
    }

    pub fn pages_made(&self) -> usize {
        self.dense.as_ref().map_or(0, |d| d.pages_made())
    }

    #[allow(dead_code)]
    pub fn clear(&mut self) {
        if self.dense.is_some() {
            self.dense = Some(Paged::new(self.slots));
        }
        self.sparse.clear();
        self.occupied = 0;
        self.page_live.fill(0);
    }

    pub fn cursor(&self) -> Cursor<'_, T> {
        Cursor {
            entries: self,
            first: usize::MAX,
            page: None,
        }
    }

    pub fn iter(&self) -> Box<dyn Iterator<Item = (usize, &T)> + '_> {
        let sparse = self.sparse.iter().map(|(&i, v)| (i, v));
        match &self.dense {
            Some(d) if self.occupied != 0 => Box::new(d.iter().chain(sparse)),
            Some(_) => Box::new(std::iter::empty()),
            None => Box::new(sparse),
        }
    }

    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.iter().map(|(_, v)| v)
    }

    pub fn for_each_in(&self, range: Range<usize>, f: impl FnMut(usize, &T)) {
        match self.page_mode {
            PrepMode::Off => self.walk(range, false, f),
            PrepMode::On => self.walk(range, true, f),
            PrepMode::Check => verify_walk(self, range, f),
        }
    }

    fn walk<'a>(&'a self, range: Range<usize>, skip_empty: bool, mut f: impl FnMut(usize, &'a T)) {
        if self.occupied == 0 {
            return;
        }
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
                            if let Some(v) = slot {
                                f(first + i, v);
                            }
                        }
                    }
                    first = next;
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

#[cold]
fn verify_walk<'a, T>(entries: &'a Entries<T>, range: Range<usize>, mut f: impl FnMut(usize, &'a T)) {
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);
    let (mut reference, mut candidate) = (Vec::new(), Vec::new());
    entries.walk(range.clone(), false, |i, v| reference.push((i, v as *const T)));
    entries.walk(range.clone(), true, |i, v| candidate.push((i, v as *const T)));
    if reference != candidate {
        prep_mode::warn_mismatch("VICTORY_ENTRIES_PAGE_LIVE", &MISMATCHES, || {
            format!(
                "page walk differed from the reference range={range:?} reference={} candidate={}",
                reference.len(),
                candidate.len()
            )
        });
        #[cfg(target_os = "macos")]
        victory_metal::frame_time::count(victory_metal::frame_time::Metric::EntriesPageLiveMismatch, 1);
    }
    for (i, _) in reference {
        if let Some(v) = entries.get(&i) {
            f(i, v);
        }
    }
}

pub struct Cursor<'a, T> {
    entries: &'a Entries<T>,
    first: usize,
    page: Option<&'a [Option<T>]>,
}

impl<'a, T> Cursor<'a, T> {
    #[inline]
    pub fn get(&mut self, index: usize) -> Option<&'a T> {
        let entries = self.entries;
        if entries.occupied == 0 {
            return None;
        }
        let Some(dense) = entries.dense.as_ref().filter(|_| index < entries.slots) else {
            return entries.sparse.get(&index);
        };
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
    fn index(&self, index: &usize) -> &T {
        self.get(index).expect("occupied entry")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let i = match seed % 8 {
                0..4 => 4090 + (seed >> 8) as usize % 12,
                4 => N + (seed >> 8) as usize % 3,
                _ => (seed >> 8) as usize % N,
            };
            match (seed >> 40) % 3 {
                0 => assert_eq!(dense.remove(&i), sparse.remove(&i)),
                _ => assert_eq!(dense.insert(i, n), sparse.insert(i, n)),
            }
            assert_eq!(
                (dense.get(&i), dense.len(), dense.is_empty()),
                (sparse.get(&i), sparse.len(), sparse.is_empty())
            );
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
        for mode in [PrepMode::Off, PrepMode::On, PrepMode::Check] {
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
            assert_eq!(
                visits,
                [
                    (PAGE - 1, PAGE - 1),
                    (3 * PAGE, 3 * PAGE),
                    (3 * PAGE + 1, 3 * PAGE + 1)
                ]
            );
        }
    }
}
