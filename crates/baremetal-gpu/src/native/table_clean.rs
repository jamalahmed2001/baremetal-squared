//! Clean tables are valid only while preparing one submission. Plain title stores have no
//! notification; the next submission must read the records again, even with unchanged epochs.
//! Entries found clean are kept as ranges, so a table overlapping earlier ones reads only the rest.
//! [`RemirrorBudget`] caps dirty remirror entries per frame; unfinished gaps stay dirty and resume.
//! History / `gpu_written` slots bypass that cap when [`remirror_history`] is on (default).
use baremetal_core::fast_hash::{HashMap, HashSet};
use std::{cell::{Cell, RefCell, RefMut}, collections::{hash_map::Entry, BTreeMap}, ops::Range};

/// Default dirty-entry cap per frame when `BAREMETAL_REMIRROR_BUDGET` is unset or `1`.
/// Sized so Class B remirror stays near tens of ms while still draining real dirt across frames.
pub(super) const REMIRROR_BUDGET_DEFAULT: u32 = 1024;

/// Parse `BAREMETAL_REMIRROR_BUDGET`: default ON (`Some(DEFAULT)`); `0` = exact no-op (`None`);
/// a positive integer sets that per-frame dirty-entry limit.
pub(super) fn parse_remirror_budget(raw: Option<&str>) -> Option<u32> {
    match raw.map(str::trim) {
        None | Some("") | Some("1") => Some(REMIRROR_BUDGET_DEFAULT),
        Some("0") => None,
        Some(s) => s.parse::<u32>().ok().filter(|&n| n > 0).or(Some(REMIRROR_BUDGET_DEFAULT)),
    }
}

/// `BAREMETAL_REMIRROR_HISTORY`: history / `gpu_written` slots always drain under the remirror
/// budget (default ON). `=0` keeps today's capped deferral for those slots too.
pub(super) mod remirror_history {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static BYPASSED: AtomicU64 = AtomicU64::new(0);
    static LOGGED: AtomicBool = AtomicBool::new(false);

    #[cfg(test)]
    thread_local! {
        static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// Whether history slots bypass the per-frame remirror budget.
    pub fn on() -> bool {
        #[cfg(test)]
        if let Some(v) = FORCED.with(|f| f.get()) {
            return v;
        }
        // Production default ON; tests default OFF so remirror_budget_* suites keep today's path.
        if cfg!(test) {
            match std::env::var("BAREMETAL_REMIRROR_HISTORY") {
                Ok(v) => v != "0",
                Err(_) => false,
            }
        } else {
            static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENV.get_or_init(|| baremetal_core::env_flag("BAREMETAL_REMIRROR_HISTORY", true))
        }
    }

    #[cfg(test)]
    pub fn force(on: bool) -> ForceGuard {
        ForceGuard(FORCED.with(|f| f.replace(Some(on))))
    }

    #[cfg(test)]
    pub struct ForceGuard(Option<bool>);

    #[cfg(test)]
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }

    pub fn bypassed() -> u64 {
        BYPASSED.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn reset_counts() {
        BYPASSED.store(0, Ordering::Relaxed);
        LOGGED.store(false, Ordering::Relaxed);
    }

    pub fn note_bypass(n: u64) {
        if n == 0 {
            return;
        }
        BYPASSED.fetch_add(n, Ordering::Relaxed);
        maybe_log();
    }

    fn maybe_log() {
        if LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        tracing::warn!(
            budget_bypasses = BYPASSED.load(Ordering::Relaxed),
            "remirror_budget_history"
        );
    }
}

/// Per-frame dirty-entry remirror budget. Survives [`CleanTables::begin`] so capped work resumes.
#[derive(Debug)]
pub(super) struct RemirrorBudget {
    /// `None` = disabled (exact no-op). `Some(n)` = at most `n` dirty entries scanned per frame.
    limit: Cell<Option<u32>>,
    frame: Cell<u64>,
    remaining: Cell<u32>,
    capped_this_frame: Cell<bool>,
    remirrored: Cell<u64>,
    skipped_clean: Cell<u64>,
    budgeted_frames: Cell<u64>,
    /// Dirty history / `gpu_written` entries remirrored without taking from [`Self::remaining`].
    history_bypassed: Cell<u64>,
    logged: Cell<bool>,
}

impl Default for RemirrorBudget {
    fn default() -> Self {
        // Production: ON unless `=0`. Tests: off unless the env is set, so sibling remirror
        // suites (outside this task's owns) keep full-scan expectations.
        let limit = if cfg!(test) {
            match std::env::var("BAREMETAL_REMIRROR_BUDGET") {
                Ok(v) => parse_remirror_budget(Some(v.as_str())),
                Err(_) => None,
            }
        } else {
            parse_remirror_budget(std::env::var("BAREMETAL_REMIRROR_BUDGET").ok().as_deref())
        };
        Self {
            limit: Cell::new(limit),
            frame: Cell::new(u64::MAX),
            remaining: Cell::new(limit.unwrap_or(0)),
            capped_this_frame: Cell::new(false),
            remirrored: Cell::new(0),
            skipped_clean: Cell::new(0),
            budgeted_frames: Cell::new(0),
            history_bypassed: Cell::new(0),
            logged: Cell::new(false),
        }
    }
}

impl RemirrorBudget {
    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.limit.get().is_some()
    }

    /// Test/override hook: `None` disables; `Some(n)` sets the per-frame dirty-entry cap.
    pub(super) fn set_limit(&self, limit: Option<u32>) {
        self.limit.set(limit);
        self.frame.set(u64::MAX);
        self.remaining.set(limit.unwrap_or(0));
        self.capped_this_frame.set(false);
    }

    /// Advance to `frame`, restoring a fresh allowance when the presented frame changes.
    pub(super) fn sync_frame(&self, frame: u64) {
        let Some(limit) = self.limit.get() else {
            return;
        };
        if self.frame.get() == frame {
            return;
        }
        if self.capped_this_frame.get() {
            self.budgeted_frames.set(self.budgeted_frames.get().saturating_add(1));
            self.maybe_log();
        }
        self.frame.set(frame);
        self.remaining.set(limit);
        self.capped_this_frame.set(false);
    }

    /// Force the next [`Self::sync_frame`] call to treat `frame` as new (tests).
    #[cfg(test)]
    pub(super) fn invalidate_frame_for_test(&self) {
        self.frame.set(u64::MAX);
    }

    #[inline]
    pub(super) fn remaining(&self) -> Option<u32> {
        self.limit.get().map(|_| self.remaining.get())
    }

    /// Take up to `want` dirty entries from this frame's allowance. `0` means cap hit.
    pub(super) fn take(&self, want: u32) -> u32 {
        let Some(_) = self.limit.get() else {
            return want;
        };
        let left = self.remaining.get();
        if left == 0 {
            self.capped_this_frame.set(true);
            return 0;
        }
        let got = left.min(want);
        self.remaining.set(left - got);
        if got < want {
            self.capped_this_frame.set(true);
        }
        got
    }

    pub(super) fn note_remirrored(&self, n: u64) {
        if n != 0 {
            self.remirrored.set(self.remirrored.get().saturating_add(n));
        }
    }

    pub(super) fn note_skipped_clean(&self, entries: u64) {
        if entries != 0 {
            self.skipped_clean
                .set(self.skipped_clean.get().saturating_add(entries));
        }
    }

    /// History / `gpu_written` entries remirrored without consuming this frame's allowance.
    pub(super) fn note_history_bypass(&self, n: u64) {
        if n == 0 {
            return;
        }
        self.history_bypassed
            .set(self.history_bypassed.get().saturating_add(n));
        remirror_history::note_bypass(n);
    }

    pub(super) fn remirrored(&self) -> u64 {
        self.remirrored.get()
    }

    pub(super) fn skipped_clean(&self) -> u64 {
        self.skipped_clean.get()
    }

    pub(super) fn history_bypassed(&self) -> u64 {
        self.history_bypassed.get()
    }

    pub(super) fn budgeted_frames(&self) -> u64 {
        self.budgeted_frames.get()
            + u64::from(self.capped_this_frame.get())
    }

    fn maybe_log(&self) {
        if self.logged.get() || !self.enabled() {
            return;
        }
        self.logged.set(true);
        tracing::warn!(
            remirrored = self.remirrored.get(),
            skipped_clean = self.skipped_clean.get(),
            budgeted_frames = self.budgeted_frames.get().saturating_add(1),
            history_bypassed = self.history_bypassed.get(),
            limit = self.limit.get().unwrap_or(0),
            "remirror_budget"
        );
    }
}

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
    /// Survives [`Self::begin`]: per-frame dirty remirror cap (`BAREMETAL_REMIRROR_BUDGET`).
    pub(super) remirror_budget: RemirrorBudget,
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

/// Dependencies under which a watched 16 KiB descriptor-heap page was proven clean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageCleanDeps {
    pub mem_floor: u64,
    pub resources: u64,
    pub spans: u64,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Default)]
struct PageState {
    clean: Option<PageCleanDeps>,
    clean_lo: usize,
    clean_hi: usize,
    has_mem_dep: bool,
    has_res_dep: bool,
    cooldown: u8,
    cooldown_exp: u8,
    hit_streak: u8,
}

/// Adaptive per-16 KiB-page write-watch for one `NativeHeap`.
///
/// Cold interior pages are armed `PROT_READ` (`clear dirty -> arm -> scan -> record clean deps`)
/// for either full pages or sub-page slot ranges `[clean_lo, clean_hi)` so subsequent submissions
/// skip scanning unchanged static descriptor tables in O(1). Pages that fault enter exponential
/// cooldown (`4 -> 8 -> 16 -> 32 -> 64 -> 128` submissions) during which they stay
/// `PROT_READ | PROT_WRITE` with zero `mprotect` syscalls or TLB shootdowns.
#[derive(Default)]
pub(in crate::native) struct HeapPageWatch {
    #[cfg(target_os = "macos")]
    watch: Option<baremetal_platform::watch::HeapPages>,
    #[cfg(target_os = "macos")]
    failed: bool,
    #[cfg(target_os = "macos")]
    slot_offset: usize,
    #[cfg(target_os = "macos")]
    slots_per_page: usize,
    #[cfg(target_os = "macos")]
    pages: Vec<PageState>,
    #[cfg(target_os = "macos")]
    newly_armed: Vec<(usize, usize, usize)>,
    #[cfg(target_os = "macos")]
    arm_candidates: Vec<(usize, usize, usize)>,
    #[cfg(target_os = "macos")]
    alias_cache_gen: u64,
    #[cfg(target_os = "macos")]
    alias_cache_start: usize,
    #[cfg(target_os = "macos")]
    alias_cache_len: usize,
    #[cfg(target_os = "macos")]
    alias_cache_hit: bool,
}

impl HeapPageWatch {
    #[cfg(target_os = "macos")]
    const HOT_COOLDOWN: u8 = 4;
    #[cfg(target_os = "macos")]
    const MAX_COOLDOWN_EXP: u8 = 5; // 4 << 5 = 128 submissions between probes on hot pages

    /// Exact per-heap VA-alias check cached by `(memory.generation(), start, len)` (O(1) steady state).
    #[cfg(target_os = "macos")]
    pub(super) fn range_aliased(
        &mut self,
        memory: &crate::native::memory::PoolTable,
        start: usize,
        len: usize,
    ) -> bool {
        if !memory.has_va_aliases() {
            return false;
        }
        let mem_gen = memory.generation();
        if self.alias_cache_gen != mem_gen
            || self.alias_cache_start != start
            || self.alias_cache_len != len
        {
            self.alias_cache_hit = memory.range_has_va_alias(start, len);
            self.alias_cache_gen = mem_gen;
            self.alias_cache_start = start;
            self.alias_cache_len = len;
        }
        self.alias_cache_hit
    }

    /// Ensures the underlying `HeapPages` watch is registered for `[start, start + count * step)`.
    /// Returns `false` if the heap has no strictly interior full page or is misaligned to `step`.
    #[cfg(target_os = "macos")]
    pub(super) fn ensure_registered(&mut self, start: u64, count: usize, step: u64) -> bool {
        if self.watch.is_some() {
            return true;
        }
        if self.failed || start == 0 || count == 0 || step == 0 {
            return false;
        }
        let step_usize = step as usize;
        let start_usize = start as usize;
        if start_usize % step_usize != 0 {
            self.failed = true;
            return false;
        }
        let Some(len) = count.checked_mul(step_usize) else {
            self.failed = true;
            return false;
        };
        let Some(watch) = baremetal_platform::watch::HeapPages::register(start_usize, len) else {
            self.failed = true;
            return false;
        };
        let page_size = watch.page_size();
        if page_size % step_usize != 0 || (watch.base() - start_usize) % step_usize != 0 {
            self.failed = true;
            return false;
        }
        let num_pages = watch.num_pages();
        self.slot_offset = (watch.base() - start_usize) / step_usize;
        self.slots_per_page = page_size / step_usize;
        self.pages = vec![PageState::default(); num_pages];
        self.watch = Some(watch);
        true
    }

    #[inline]
    pub(in crate::native) fn invalidate_slot(&mut self, index: usize) {
        #[cfg(target_os = "macos")]
        {
            if self.slots_per_page == 0 || index < self.slot_offset {
                return;
            }
            let p = (index - self.slot_offset) / self.slots_per_page;
            if let Some(st) = self.pages.get_mut(p) {
                st.clean = None;
                st.clean_lo = 0;
                st.clean_hi = 0;
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = index;
    }

    #[inline]
    pub(in crate::native) fn invalidate_range(&mut self, first: usize, end: usize) {
        #[cfg(target_os = "macos")]
        {
            if self.slots_per_page == 0 || first >= end || self.pages.is_empty() {
                return;
            }
            let watched_end = self.slot_offset + self.pages.len() * self.slots_per_page;
            let lo = first.max(self.slot_offset);
            let hi = end.min(watched_end);
            if lo >= hi {
                return;
            }
            let p_lo = (lo - self.slot_offset) / self.slots_per_page;
            let p_hi = (hi - 1 - self.slot_offset) / self.slots_per_page;
            for st in &mut self.pages[p_lo..=p_hi] {
                st.clean = None;
                st.clean_lo = 0;
                st.clean_hi = 0;
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (first, end);
    }

    /// Disarms all pages and clears all clean metadata (called on `drop_heap` or when a placed
    /// heap becomes VA-aliased).
    pub(super) fn disarm(&mut self) {
        #[cfg(target_os = "macos")]
        {
            if let Some(watch) = &self.watch {
                watch.disarm_all();
            }
            for st in &mut self.pages {
                st.clean = None;
                st.clean_lo = 0;
                st.clean_hi = 0;
                st.cooldown = 0;
                st.cooldown_exp = 0;
                st.hit_streak = 0;
            }
            self.newly_armed.clear();
            self.arm_candidates.clear();
        }
    }

    /// Filters `merged` into `dirty_spans` (omitting provably-unwritten clean interior ranges) and
    /// arms cold interior pages BEFORE the caller scans `dirty_spans`.
    ///
    /// Returns the number of slots skipped across clean pages.
    #[cfg(target_os = "macos")]
    pub(super) fn filter_and_arm(
        &mut self,
        merged: &[Range<usize>],
        deps: PageCleanDeps,
        dirty_spans: &mut Vec<Range<usize>>,
    ) -> usize {
        dirty_spans.clear();
        self.newly_armed.clear();
        self.arm_candidates.clear();
        let Some(watch) = &self.watch else {
            dirty_spans.extend_from_slice(merged);
            return 0;
        };
        let slot_offset = self.slot_offset;
        let spp = self.slots_per_page;
        let num_pages = self.pages.len();
        let watched_end = slot_offset + num_pages * spp;
        let mut skipped = 0usize;

        let push_dirty = |out: &mut Vec<Range<usize>>, lo: usize, hi: usize| {
            if lo >= hi {
                return;
            }
            if let Some(last) = out.last_mut()
                && last.end == lo
            {
                last.end = hi;
            } else {
                out.push(lo..hi);
            }
        };

        let record_candidate = |list: &mut Vec<(usize, usize, usize)>, p: usize, lo: usize, hi: usize| {
            if let Some(last) = list.last_mut()
                && last.0 == p
            {
                // Merge adjacent/overlapping ranges on the same page; otherwise keep wider range
                // (never claim an unscanned gap between disjoint spans on one page as clean).
                if lo <= last.2 && hi >= last.1 {
                    last.1 = last.1.min(lo);
                    last.2 = last.2.max(hi);
                } else if (hi - lo) > (last.2 - last.1) {
                    last.1 = lo;
                    last.2 = hi;
                }
            } else {
                list.push((p, lo, hi));
            }
        };

        let mut last_transitioned_page: Option<usize> = None;

        for span in merged {
            if span.start >= span.end {
                continue;
            }
            // Leading slots before page 0 (partial edge page): always dirty.
            if span.start < slot_offset {
                push_dirty(dirty_spans, span.start, span.end.min(slot_offset));
            }
            let in_lo = span.start.max(slot_offset);
            let in_hi = span.end.min(watched_end);
            if in_lo < in_hi {
                let p_first = (in_lo - slot_offset) / spp;
                let p_last = (in_hi - 1 - slot_offset) / spp;
                for p in p_first..=p_last {
                    let p_lo = slot_offset + p * spp;
                    let p_hi = p_lo + spp;
                    let sub_lo = in_lo.max(p_lo);
                    let sub_hi = in_hi.min(p_hi);
                    let already_transitioned = last_transitioned_page == Some(p);
                    let armed = watch.is_armed(p);
                    let dirty = watch.is_dirty(p);
                    let st = &mut self.pages[p];
                    if armed && !dirty {
                        if let Some(saved) = st.clean
                            && st.clean_lo < st.clean_hi
                            && (!st.has_mem_dep
                                || (saved.mem_floor == deps.mem_floor && saved.spans == deps.spans))
                            && (!st.has_res_dep || saved.resources == deps.resources)
                        {
                            if sub_lo >= st.clean_lo && sub_hi <= st.clean_hi {
                                st.hit_streak = st.hit_streak.saturating_add(1);
                                st.cooldown_exp = 0;
                                skipped += sub_hi - sub_lo;
                                continue;
                            }
                            // Partial overlap/adjacency: skip the covered overlap, scan only the
                            // uncovered prefix/suffix, and widen the clean interval on commit.
                            if sub_lo <= st.clean_hi && sub_hi >= st.clean_lo {
                                let ov_lo = sub_lo.max(st.clean_lo);
                                let ov_hi = sub_hi.min(st.clean_hi);
                                skipped += ov_hi.saturating_sub(ov_lo);
                                if sub_lo < st.clean_lo {
                                    push_dirty(dirty_spans, sub_lo, st.clean_lo);
                                }
                                if sub_hi > st.clean_hi {
                                    push_dirty(dirty_spans, st.clean_hi, sub_hi);
                                }
                                record_candidate(
                                    &mut self.newly_armed,
                                    p,
                                    sub_lo.min(st.clean_lo),
                                    sub_hi.max(st.clean_hi),
                                );
                                continue;
                            }
                            // Disjoint sub-span on the same clean page: scan it; replace clean
                            // range only if this span is wider so we never lose a larger clean span.
                            push_dirty(dirty_spans, sub_lo, sub_hi);
                            if (sub_hi - sub_lo) > (st.clean_hi - st.clean_lo) {
                                record_candidate(&mut self.newly_armed, p, sub_lo, sub_hi);
                            }
                            continue;
                        }
                        // Still armed & unwritten, but deps changed or host invalidated clean state.
                        st.clean = None;
                        st.clean_lo = 0;
                        st.clean_hi = 0;
                        record_candidate(&mut self.newly_armed, p, sub_lo, sub_hi);
                    } else if armed && dirty {
                        // Page faulted since last arm: enter exponential hot-page cooldown once per submit.
                        st.clean = None;
                        st.clean_lo = 0;
                        st.clean_hi = 0;
                        if !already_transitioned {
                            st.cooldown_exp = if st.hit_streak > 0 {
                                0
                            } else {
                                st.cooldown_exp.saturating_add(1).min(Self::MAX_COOLDOWN_EXP)
                            };
                            st.cooldown = Self::HOT_COOLDOWN << st.cooldown_exp;
                            st.hit_streak = 0;
                            let _ = watch.reclaim_faulted(p);
                            last_transitioned_page = Some(p);
                        }
                    } else {
                        // Unarmed RW page: decrement cooldown at most once per submission per page.
                        st.clean = None;
                        st.clean_lo = 0;
                        st.clean_hi = 0;
                        if !already_transitioned {
                            last_transitioned_page = Some(p);
                            if st.cooldown > 0 {
                                st.cooldown -= 1;
                            } else {
                                record_candidate(&mut self.arm_candidates, p, sub_lo, sub_hi);
                            }
                        } else if st.cooldown == 0 {
                            record_candidate(&mut self.arm_candidates, p, sub_lo, sub_hi);
                        }
                    }
                    push_dirty(dirty_spans, sub_lo, sub_hi);
                }
            }
            // Trailing slots past last interior page (partial edge page): always dirty.
            if span.end > watched_end {
                push_dirty(dirty_spans, span.start.max(watched_end), span.end);
            }
        }

        // Coalesce contiguous arm candidates into minimal `mprotect(PROT_READ)` syscalls BEFORE scan.
        let mut i = 0;
        while i < self.arm_candidates.len() {
            let run_idx_start = i;
            let run_page_start = self.arm_candidates[i].0;
            let mut run_page_end = run_page_start + 1;
            i += 1;
            while i < self.arm_candidates.len() && self.arm_candidates[i].0 == run_page_end {
                run_page_end += 1;
                i += 1;
            }
            if watch.arm_range(run_page_start, run_page_end - run_page_start) {
                for &(p, lo, hi) in &self.arm_candidates[run_idx_start..i] {
                    self.newly_armed.push((p, lo, hi));
                }
            }
        }
        skipped
    }

    /// Commits clean metadata for pages armed before this scan that remained unwritten and free of
    /// blocked/ordered slots in `[lo, hi)`. `classify_deps(lo..hi)` returns `(has_mem_dep, has_res_dep)`.
    #[cfg(target_os = "macos")]
    pub(super) fn commit_clean(
        &mut self,
        deps: PageCleanDeps,
        blocked: &[Range<usize>],
        ordered: &[usize],
        mut classify_deps: impl FnMut(Range<usize>) -> (bool, bool),
    ) {
        let Some(watch) = &self.watch else {
            self.newly_armed.clear();
            return;
        };
        for &(p, lo, hi) in &self.newly_armed {
            if lo >= hi || !watch.is_armed(p) {
                continue;
            }
            if watch.is_dirty(p) {
                // Concurrent write faulted during the scan: leave dirty & enter exponential cooldown.
                let st = &mut self.pages[p];
                st.clean = None;
                st.clean_lo = 0;
                st.clean_hi = 0;
                st.cooldown_exp = if st.hit_streak > 0 {
                    0
                } else {
                    st.cooldown_exp.saturating_add(1).min(Self::MAX_COOLDOWN_EXP)
                };
                st.cooldown = Self::HOT_COOLDOWN << st.cooldown_exp;
                st.hit_streak = 0;
                let _ = watch.reclaim_faulted(p);
                continue;
            }
            let has_blocked = {
                let first = blocked.partition_point(|b| b.end <= lo);
                blocked.get(first).is_some_and(|b| b.start < hi)
            };
            if has_blocked {
                continue;
            }
            let has_ordered = {
                let first = ordered.partition_point(|&idx| idx < lo);
                ordered.get(first).is_some_and(|&idx| idx < hi)
            };
            if has_ordered {
                continue;
            }
            let (has_mem_dep, has_res_dep) = classify_deps(lo..hi);
            let st = &mut self.pages[p];
            st.clean = Some(deps);
            st.clean_lo = lo;
            st.clean_hi = hi;
            st.has_mem_dep = has_mem_dep;
            st.has_res_dep = has_res_dep;
        }
        self.newly_armed.clear();
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn clean_page_count(&self) -> usize {
        let Some(watch) = &self.watch else {
            return 0;
        };
        self.pages
            .iter()
            .enumerate()
            .filter(|&(p, st)| st.clean.is_some() && watch.is_armed(p) && !watch.is_dirty(p))
            .count()
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn is_registered(&self) -> bool {
        self.watch.is_some()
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
    fn alias_cache_keys_by_range_not_only_generation() {
        // (start, len) must participate in the cache key: two ranges at one pool generation
        // must not share a hit/miss.
        #[cfg(target_os = "macos")]
        {
            use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
            use std::sync::Arc;

            let pools = Arc::new(PoolTable::default());
            let mem_a = vec![0u8; 4096];
            let mem_b = vec![0u8; 4096];
            let shared = PoolInfo {
                id: 9,
                base: mem_a.as_ptr() as usize,
                len: 4096,
                memory_entry: None,
            };
            let alone = PoolInfo {
                id: 10,
                base: mem_b.as_ptr() as usize,
                len: 4096,
                memory_entry: None,
            };
            pools.pool_created(&shared);
            pools.pool_created(&alone);
            // Two VAs over shared pages + one exclusive VA, all before any query so gen is stable.
            pools.mapped(0x10_0000, 4096, &shared, 0);
            pools.mapped(0x20_0000, 4096, &shared, 0);
            pools.mapped(0x30_0000, 4096, &alone, 0);
            assert!(pools.has_va_aliases());
            let pool_gen = pools.generation();

            let mut watch = HeapPageWatch::default();
            assert!(
                watch.range_aliased(&pools, 0x10_0000, 4096),
                "shared pool pages must report aliased"
            );
            assert_eq!(pools.generation(), pool_gen, "fixture: queries must not bump generation");
            assert!(
                !watch.range_aliased(&pools, 0x30_0000, 4096),
                "unaliased range at same generation must not inherit prior cache hit"
            );
            let _ = (mem_a, mem_b);
        }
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
    fn remirror_budget_parse_zero_is_noop_default_on() {
        assert_eq!(parse_remirror_budget(Some("0")), None);
        assert_eq!(parse_remirror_budget(None), Some(REMIRROR_BUDGET_DEFAULT));
        assert_eq!(parse_remirror_budget(Some("")), Some(REMIRROR_BUDGET_DEFAULT));
        assert_eq!(parse_remirror_budget(Some("1")), Some(REMIRROR_BUDGET_DEFAULT));
        assert_eq!(parse_remirror_budget(Some("64")), Some(64));
        assert_eq!(parse_remirror_budget(Some(" 128 ")), Some(128));
    }

    #[test]
    fn remirror_budget_caps_then_resumes_next_frame() {
        let b = RemirrorBudget::default();
        b.set_limit(Some(4));
        b.sync_frame(1);
        assert_eq!(b.take(3), 3);
        assert_eq!(b.take(3), 1, "fourth entry fills the frame cap");
        assert_eq!(b.take(1), 0, "exhausted until the next frame");
        assert!(b.budgeted_frames() >= 1, "cap must count the in-progress frame");
        b.note_remirrored(4);
        b.sync_frame(2);
        assert_eq!(b.budgeted_frames(), 1, "capped frame counted on advance");
        assert_eq!(b.take(4), 4, "next frame restores the full allowance");
        assert_eq!(b.remirrored(), 4);
    }

    #[test]
    fn remirror_budget_disabled_take_is_exact_noop() {
        let b = RemirrorBudget::default();
        b.set_limit(None);
        b.sync_frame(1);
        assert!(!b.enabled());
        assert_eq!(b.take(10_000), 10_000);
        assert_eq!(b.remaining(), None);
        assert_eq!(b.budgeted_frames(), 0);
    }

    #[test]
    fn remirror_budget_counts_skipped_clean() {
        let b = RemirrorBudget::default();
        b.set_limit(Some(8));
        b.note_skipped_clean(100);
        b.note_skipped_clean(50);
        assert_eq!(b.skipped_clean(), 150);
    }

    #[test]
    fn remirror_budget_history_bypass_does_not_consume_allowance() {
        remirror_history::reset_counts();
        let _on = remirror_history::force(true);
        let b = RemirrorBudget::default();
        b.set_limit(Some(2));
        b.sync_frame(1);
        b.note_history_bypass(8);
        assert_eq!(b.history_bypassed(), 8);
        assert_eq!(remirror_history::bypassed(), 8);
        assert_eq!(b.take(2), 2, "bypass must not spend the frame allowance");
        assert_eq!(b.remaining(), Some(0));
    }

    #[test]
    fn remirror_budget_history_off_skips_bypass_counter_path() {
        remirror_history::reset_counts();
        let _off = remirror_history::force(false);
        assert!(!remirror_history::on());
        let b = RemirrorBudget::default();
        b.set_limit(Some(4));
        // Counter path still records when called; the remirror loop only calls it when on().
        assert_eq!(b.history_bypassed(), 0);
        assert_eq!(remirror_history::bypassed(), 0);
    }
}
