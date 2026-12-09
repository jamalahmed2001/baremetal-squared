//! Clean tables: a bound table's records cannot have changed when the host
//! knows they were not written. Within one submission the scan's own marks say
//! so (kept as ranges, so a table overlapping earlier ones reads only the rest).
//! Across submissions, `BAREMETAL_DESC_SITES` (#536) adds the record-time
//! write announces of the title's instrumented store sites
//! (`baremetal_core::desc_writes`): a table marked with the write generations
//! of its span stays clean while they hold, and a device-side write, a mapping
//! or resource change, or a released heap drops it again. Without the
//! announces, plain title stores give no notification, so the entries stay
//! within one submission and the next rescans as before.
use baremetal_core::fast_hash::FxHashMap;
use std::{
    cell::{Cell, RefCell, RefMut},
    collections::BTreeMap,
    ops::Range,
};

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
    written: Option<FxHashMap<(usize, usize), Written>>,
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
    entries: RefCell<FxHashMap<Heap, Clean>>,
    /// Tables the ordered (batched) path read only in part: the slots it still has to settle.
    partial: RefCell<FxHashMap<Table, (Dependencies, Range<usize>)>>,
    scratch: RefCell<Vec<(usize, usize)>>,
    /// Clean marks that survive submissions (#536): each holds the write
    /// generations its span was scanned under, and a later submission re-uses
    /// it only while they still hold.
    across: RefCell<FxHashMap<Table, Across>>,
    /// How many submissions have begun: bounds how long an `across` mark lives
    /// ([`crate::native::desc_sites::RESCAN_EVERY`]).
    submissions: Cell<u64>,
    /// Whether submissions may skip a table whose generations hold
    /// (`BAREMETAL_DESC_SITES=1`; `check` scans to compare).
    skips: Cell<bool>,
}

/// A clean mark that survives submissions: what it was scanned under.
#[derive(Clone, Debug)]
pub(super) struct Across {
    dependencies: Dependencies,
    /// The submission count when it was marked.
    marked: u64,
    /// The write generations of its span, read before its records.
    writes: super::desc_sites::SpanGens,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.entries.borrow_mut().clear();
        self.0.partial.borrow_mut().clear();
    }
}

impl CleanTables {
    pub fn begin(&self, enabled: bool, skips_scans: bool) -> Preparation<'_> {
        self.entries.borrow_mut().clear();
        self.partial.borrow_mut().clear();
        self.active.set(enabled);
        self.skips.set(skips_scans);
        self.submissions.set(self.submissions.get() + 1);
        Preparation(self)
    }

    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        // Recycle the scratch Vec gaps() took so the next hot call reuses its capacity
        // (`BAREMETAL_DESC_SITES=off` never reaches the across HashMap below).
        let gaps = self.gaps(table, dependencies);
        let empty = gaps.is_empty();
        self.recycle(gaps);
        if empty {
            return true;
        }
        if !self.skips.get() {
            return false;
        }
        self.across_holds(table, dependencies)
    }

    /// Across-submission clean mark still valid for `table` under `dependencies`.
    #[inline]
    pub fn across_holds(&self, table: Table, dependencies: Dependencies) -> bool {
        self.across.borrow().get(&table).is_some_and(|a| {
            a.dependencies == dependencies
                && self.submissions.get().saturating_sub(a.marked) < super::desc_sites::RESCAN_EVERY
                && a.writes.current()
        })
    }

    /// The parts of `table` not known clean under `dependencies`, in order. Give the vector back
    /// to [`Self::recycle`] when done. Across-submission skips (`BAREMETAL_DESC_SITES=1`) are
    /// checked by [`Self::contains`], not here: gaps stay within one submission's range marks.
    pub fn gaps(&self, (addr, id, first, end): Table, dependencies: Dependencies) -> Vec<(usize, usize)> {
        let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
        gaps.clear();
        if first >= end {
            return gaps;
        }
        let entries = self.entries.borrow();
        let clean = entries
            .get(&(addr, id))
            .filter(|c| self.active.get() && c.dependencies == Some(dependencies));
        let Some(clean) = clean else {
            gaps.push((first, end));
            return gaps;
        };
        let mut from = first;
        // The range starting at or before `first` may reach into the table; then those after it.
        let before = clean.ranges.range(..=first).next_back().map(|(&a, &b)| (a, b));
        for (a, b) in before
            .into_iter()
            .chain(clean.ranges.range(first + 1..end).map(|(&a, &b)| (a, b)))
        {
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
        *self.scratch.borrow_mut() = gaps;
    }

    /// Marks `table` clean under `dependencies`. When `writes` is `Some`, the mark also survives
    /// submissions while those generations hold (`BAREMETAL_DESC_SITES=1`).
    pub fn mark(
        &self,
        (addr, id, first, end): Table,
        dependencies: Dependencies,
        writes: Option<super::desc_sites::SpanGens>,
    ) {
        if !self.active.get() || first >= end {
            return;
        }
        self.partial.borrow_mut().remove(&(addr, id, first, end));
        let mut entries = self.entries.borrow_mut();
        let clean = entries.entry((addr, id)).or_default();
        if clean.dependencies != Some(dependencies) {
            clean.ranges.clear();
            clean.written = None;
            clean.dependencies = Some(dependencies);
        }
        let (mut a, mut b) = (first, end);
        // Merge every range that overlaps or touches [a, b). Prefer a tiny stack buffer —
        // tables usually touch ≤2 neighbours; spill to heap only when denser.
        let mut stack = [0usize; 8];
        let mut n = 0usize;
        let mut spilled: Option<Vec<usize>> = None;
        for (&s, _) in clean
            .ranges
            .range(..=b)
            .rev()
            .take_while(|&(_, &e)| e >= a)
        {
            if n < stack.len() && spilled.is_none() {
                stack[n] = s;
                n += 1;
            } else {
                let v = spilled.get_or_insert_with(|| stack[..n].to_vec());
                v.push(s);
            }
        }
        let touching = spilled.as_deref().unwrap_or(&stack[..n]);
        for &s in touching {
            let e = clean.ranges.remove(&s).expect("listed");
            a = a.min(s);
            b = b.max(e);
        }
        clean.ranges.insert(a, b);
        drop(entries);
        if let Some(writes) = writes {
            self.across.borrow_mut().insert(
                (addr, id, first, end),
                Across {
                    dependencies,
                    marked: self.submissions.get(),
                    writes,
                },
            );
        }
    }

    pub fn written(
        &self,
        (addr, id, first, end): Table,
        dependencies: Dependencies,
    ) -> Option<RefMut<'_, Written>> {
        if !self.active.get() {
            return None;
        }
        RefMut::filter_map(self.entries.borrow_mut(), |entries| {
            let clean = entries.get_mut(&(addr, id))?;
            if clean.dependencies != Some(dependencies)
                || !clean
                    .ranges
                    .range(..=first)
                    .next_back()
                    .is_some_and(|(_, &e)| e >= end)
            {
                return None;
            }
            Some(
                clean
                    .written
                    .get_or_insert_with(FxHashMap::default)
                    .entry((first, end))
                    .or_default(),
            )
        })
        .ok()
    }

    /// Takes `table` out of the clean ranges and notes the `ordered` slots the batched path settled.
    pub fn mark_partial(&self, table: Table, dependencies: Dependencies, ordered: Range<usize>) {
        if !self.active.get() {
            return;
        }
        let (addr, id, first, end) = table;
        if let Some(clean) = self.entries.borrow_mut().get_mut(&(addr, id)) {
            Self::cut(clean, first, end);
        }
        self.partial.borrow_mut().insert(table, (dependencies, ordered));
    }

    /// The table's surviving clean mark's write generations, read before this
    /// scan compares itself against them (`check`, #536).
    pub fn across_gens(&self, table: Table) -> Option<super::desc_sites::SpanGens> {
        self.across.borrow().get(&table).map(|a| a.writes.clone())
    }

    pub fn ordered_slots(&self, table: Table, dependencies: Dependencies) -> Option<Range<usize>> {
        match self.partial.borrow().get(&table) {
            Some((saved, ordered)) if self.active.get() && *saved == dependencies => Some(ordered.clone()),
            _ => None,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.get()
    }

    pub fn invalidate(&self, heap: u64, first: usize, end: usize) {
        if self.active.get() {
            for (&(addr, _), clean) in self.entries.borrow_mut().iter_mut() {
                if addr == heap {
                    Self::cut(clean, first, end);
                }
            }
            self.partial
                .borrow_mut()
                .retain(|&(h, _, a, b), _| h != heap || end <= a || b <= first);
        }
        // Device-side writes and releases happen between submissions too, where
        // the per-submission entries are empty (#536): a surviving mark that
        // covers one of these entries must not survive it.
        if !self.across.borrow().is_empty() {
            self.across
                .borrow_mut()
                .retain(|&(h, _, a, b), _| h != heap || end <= a || b <= first);
        }
    }

    fn cut(clean: &mut Clean, first: usize, end: usize) {
        if let Some(written) = &mut clean.written {
            written.retain(|&(a, b), _| end <= a || b <= first);
        }
        // Same stack-then-spill pattern as `mark`: single-slot invalidates touch ≤1 neighbour.
        let mut stack = [(0usize, 0usize); 8];
        let mut n = 0usize;
        let mut spilled: Option<Vec<(usize, usize)>> = None;
        for (&s, &e) in clean
            .ranges
            .range(..end)
            .rev()
            .take_while(|&(_, &e)| e > first)
        {
            if n < stack.len() && spilled.is_none() {
                stack[n] = (s, e);
                n += 1;
            } else {
                let v = spilled.get_or_insert_with(|| stack[..n].to_vec());
                v.push((s, e));
            }
        }
        let hit = spilled.as_deref().unwrap_or(&stack[..n]);
        for &(s, e) in hit {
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
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        clean.mark(table, deps, None);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true, false);
            clean.mark(table, deps, None);
            assert!(clean.contains(table, deps));
            assert!(!clean.contains((100, heap, 4, 17), deps));
            assert!(!clean.contains((101, heap, 4, 16), deps));
            assert!(!clean.contains((100, std::ptr::null(), 4, 16), deps));
            for changed in [
                Dependencies { memory: 2, ..deps },
                Dependencies {
                    resources: 3,
                    ..deps
                },
                Dependencies { spans: 4, ..deps },
            ] {
                assert!(!clean.contains(table, changed));
            }
            for range in [(100, 0, 4), (100, 16, 20), (101, 4, 16)] {
                clean.invalidate(range.0, range.1, range.2);
                assert!(clean.contains(table, deps));
            }
            for range in [(3, 5), (15, 17), (5, 6), (0, 20)] {
                clean.mark(table, deps, None);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps, None);
            clean.mark_partial(table, deps, 2..3);
            assert!(!clean.contains(table, deps));
            assert_eq!(clean.ordered_slots(table, deps), Some(2..3));
            assert_eq!(
                clean.ordered_slots(table, Dependencies { memory: 2, ..deps }),
                None
            );
            clean.invalidate(100, 8, 9);
            assert_eq!(clean.ordered_slots(table, deps), None);
            clean.mark(table, deps, None);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true, false);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn overlapping_tables_leave_only_the_unread_part() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let _scope = clean.begin(true, false);
        let h = std::ptr::dangling::<()>();
        assert_eq!(clean.gaps((7, h, 10, 26), deps), [(10, 26)]);
        clean.mark((7, h, 10, 26), deps, None);
        assert_eq!(clean.gaps((7, h, 14, 30), deps), [(26, 30)]);
        assert_eq!(clean.gaps((7, h, 4, 12), deps), [(4, 10)]);
        assert_eq!(clean.gaps((7, h, 4, 40), deps), [(4, 10), (26, 40)]);
        assert!(clean.gaps((7, h, 12, 20), deps).is_empty());
        assert_eq!(clean.gaps((8, h, 12, 20), deps), [(12, 20)]);
        clean.mark((7, h, 30, 40), deps, None);
        clean.mark((7, h, 26, 30), deps, None);
        assert!(clean.gaps((7, h, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert_eq!(clean.gaps((7, h, 10, 40), deps), [(20, 22)]);
        assert!(
            clean.gaps((7, h, 10, 20), deps).is_empty() && clean.gaps((7, h, 22, 40), deps).is_empty()
        );
        let other = Dependencies { spans: 4, ..deps };
        assert_eq!(clean.gaps((7, h, 10, 12), other), [(10, 12)]);
        clean.mark((7, h, 10, 12), other, None);
        assert_eq!(
            clean.gaps((7, h, 10, 40), deps),
            [(10, 40)],
            "marks under other dependencies replace the old"
        );
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false, false);
        let deps = Dependencies {
            memory: 1,
            resources: 1,
            spans: 1,
        };
        let h = std::ptr::dangling::<()>();
        clean.mark((1, h, 0, 16), deps, None);
        assert!(!clean.contains((1, h, 0, 16), deps));
    }

    /// `contains` returns the gaps Vec to the scratch so `DESC_SITES=off` (skips false) does not
    /// reallocate on every remirror probe.
    #[test]
    fn contains_recycles_gaps_scratch_when_skips_off() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let h = std::ptr::dangling::<()>();
        let _scope = clean.begin(true, false);
        clean.mark((1, h, 0, 8), deps, None);
        let mut gaps = clean.gaps((1, h, 0, 64), deps);
        assert_eq!(gaps, [(8, 64)]);
        let cap = gaps.capacity();
        clean.recycle(gaps);
        assert!(clean.contains((1, h, 0, 8), deps));
        assert!(!clean.contains((1, h, 0, 64), deps));
        gaps = clean.gaps((1, h, 0, 64), deps);
        assert!(
            gaps.capacity() >= cap,
            "contains must recycle so the next gaps() reuses capacity"
        );
        clean.recycle(gaps);
    }

    #[test]
    fn a_mark_survives_submissions_while_its_generations_hold() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (0x600_0000, heap, 0, 64);
        let range = baremetal_core::desc_writes::register(0x600_0000, 0x600_0000 + 8 * 4096)
            .expect("a free slot");
        let writes =
            super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
        {
            let _begin = clean.begin(true, true);
            clean.mark(table, deps, Some(writes.clone()));
        }
        // The next submission: still clean while nothing announced itself...
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps));
        }
        // ...a write into the span ends that, and a scan under it re-marks.
        baremetal_core::desc_writes::note_range((0x600_0000 + 32) as usize, 32);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
            // The re-read sees the announce against the mark it carries.
            let now =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            assert_eq!(
                clean
                    .across_gens(table)
                    .as_ref()
                    .map(|marked| now.announced_since(marked)),
                Some(1)
            );
            let re_read =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            clean.mark(table, deps, Some(re_read));
        }
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps));
        }
        // `check` scans even a table whose generations hold.
        {
            let _begin = clean.begin(true, false);
            assert!(!clean.contains(table, deps));
        }
        // A device-side write between submissions drops the mark.
        clean.invalidate(0x600_0000, 2, 3);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
        }
        // A mark holds at most RESCAN_EVERY submissions: rescan again.
        {
            let _begin = clean.begin(true, true);
            let fresh =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            clean.mark(table, deps, Some(fresh));
        }
        for _ in 1..super::super::desc_sites::RESCAN_EVERY {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps), "clean until the rescan bound");
        }
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps), "the rescan bound reached");
        }
        baremetal_core::desc_writes::unregister(range, 0x600_0000);
    }

    #[test]
    fn a_mark_without_generations_stays_within_one_submission() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        {
            let _begin = clean.begin(true, true);
            clean.mark(table, deps, None);
            assert!(clean.contains(table, deps));
        }
        // No generations to prove the span unchanged: the next submission rescans.
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
        }
    }
}
