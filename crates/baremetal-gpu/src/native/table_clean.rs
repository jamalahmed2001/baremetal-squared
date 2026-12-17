//! Clean tables are valid only while preparing one submission. Plain title stores have no
//! notification; the next submission must read the records again, even with unchanged epochs.
//! Entries found clean are kept as ranges, so a table overlapping earlier ones reads only the rest.
use baremetal_core::fast_hash::{HashMap, HashSet};
use std::{cell::{Cell, RefCell, RefMut}, collections::{hash_map::Entry, BTreeMap}, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dependencies {
    pub memory: u64,
    pub resources: u64,
    pub spans: u64,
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
}
